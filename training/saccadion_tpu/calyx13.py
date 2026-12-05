"""Saccadion 13 "One Calyx" (`SACCALY1`) — Exact JAX Model, STE-QAT, NumPy Integer Reference, & Exporter.

Matches `crates/saccadion-nn/src/calyx.rs` bit-for-bit:
  1. Bilateral HalfKA INT8 feature rows -> INT16 accumulator [N] per hemisphere (White=0, Black=1).
  2. APL Global Inhibition Gate:
       o_q = floor(beta * sum(max(acc, 0)) * 256 / N)
       active <=> (acc - thr_q) > (o_q >> 8)
       a_q = LUT[((acc - thr_q) << 8) - o_q] in 1..=127  where LUT[e] = round(127 * clamp(scale*e/256, 0, 1)^2)
  3. Ipsilateral Sparse MBON Readout: [S, N, M] INT8 -> push-pull SCReLU (E = 0..M/2, I = M/2..M).
  4. Bilateral Convergence: [S, H, 2M] INT8 (inhibitory columns sign-folded!) -> SCReLU -> WDL [S, 3, H].
  5. Low-Rank Policy Head: z = Wp_z * h_q [S, R, 2M] -> from/to piece-square tables [384, R] in mover's
     king-bucket mirror frame (`pc * 64 + rel_sq_mirrored`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import jax
    import jax.numpy as jnp
except ImportError:
    jax = None  # type: ignore
    jnp = None  # type: ignore

HALFKA_DIM = 16 * 768  # 12,288
CALYX_MAGIC = b"SACCALY1"
CALYX_FORMAT = 1
POLICY_SQ_TABLE = 6 * 64  # 384
ACT_GRID = 127.0


@dataclass(frozen=True)
class Calyx13Config:
    acc_dim: int = 1024
    mbon_dim: int = 64
    h2_dim: int = 64
    stacks: int = 8
    policy_rank: int = 32

    @classmethod
    def tiny(cls) -> "Calyx13Config":
        return cls(acc_dim=64, mbon_dim=32, h2_dim=32, stacks=8, policy_rank=8)

    @classmethod
    def pro(cls) -> "Calyx13Config":
        return cls(acc_dim=1024, mbon_dim=64, h2_dim=64, stacks=8, policy_rank=32)

    @classmethod
    def apex(cls) -> "Calyx13Config":
        return cls(acc_dim=1536, mbon_dim=64, h2_dim=64, stacks=8, policy_rank=32)


def _ste_round(x: Any) -> Any:
    return x + jax.lax.stop_gradient(jnp.round(x) - x)


def _ste_floor(x: Any) -> Any:
    return x + jax.lax.stop_gradient(jnp.floor(x) - x)


def _screlu_jax(x: Any) -> Any:
    c = jnp.clip(x, 0.0, 1.0)
    return c * c


def _screlu_np(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, 0.0, 1.0)
    return c * c


def init_calyx13_params(cfg: Calyx13Config, seed: int = 202613) -> Dict[str, Any]:
    """Initializes float32 JAX parameters on calibrated scales for clean APL ~10% initial activity."""
    rng = np.random.default_rng(seed)
    n, m, h, s, r = cfg.acc_dim, cfg.mbon_dim, cfg.h2_dim, cfg.stacks, cfg.policy_rank
    m2 = 2 * m

    # HalfKA features (~24-32 active pieces/position): std ~ 0.14 gives pre-gate std ~ 0.75
    ft_w = rng.normal(0.0, 0.14, size=(HALFKA_DIM, n)).astype(np.float32)
    # Thresholds initialized mildly positive so initial APL active fraction sits near 12-18%
    thr = rng.uniform(0.10, 0.45, size=(n,)).astype(np.float32)
    apl_beta = np.array([0.85, 0.85], dtype=np.float32)

    # Ipsilateral sparse MBON readout [S, N, M] (only ~10% of N active -> scale by 1/sqrt(0.12*N))
    mbon_std = 1.0 / np.sqrt(max(16.0, 0.12 * n))
    mbon_w = rng.normal(0.0, mbon_std, size=(s, n, m)).astype(np.float32)
    mbon_b = np.zeros((s, m), dtype=np.float32)

    # Bilateral convergence [S, H, 2M]
    w2 = rng.normal(0.0, np.sqrt(2.0 / m2), size=(s, h, m2)).astype(np.float32)
    b2 = np.zeros((s, h), dtype=np.float32)

    # WDL value head [S, 3, H]
    wv = rng.normal(0.0, np.sqrt(1.0 / h), size=(s, 3, h)).astype(np.float32)
    bv = np.zeros((s, 3), dtype=np.float32)

    params: Dict[str, Any] = {
        "ft_w": jnp.asarray(ft_w),
        "thr": jnp.asarray(thr),
        "apl_beta": jnp.asarray(apl_beta),
        "mbon_w": jnp.asarray(mbon_w),
        "mbon_b": jnp.asarray(mbon_b),
        "w2": jnp.asarray(w2),
        "b2": jnp.asarray(b2),
        "wv": jnp.asarray(wv),
        "bv": jnp.asarray(bv),
    }
    if r > 0:
        params["wp_z"] = jnp.asarray(rng.normal(0.0, np.sqrt(1.0 / m2), size=(s, r, m2)).astype(np.float32))
        params["zfrom"] = jnp.asarray(rng.normal(0.0, 1.0 / np.sqrt(r), size=(POLICY_SQ_TABLE, r)).astype(np.float32))
        params["bfrom"] = jnp.zeros((POLICY_SQ_TABLE,), dtype=jnp.float32)
        params["zto"] = jnp.asarray(rng.normal(0.0, 1.0 / np.sqrt(r), size=(POLICY_SQ_TABLE, r)).astype(np.float32))
        params["bto"] = jnp.zeros((POLICY_SQ_TABLE,), dtype=jnp.float32)
    return params


def _quantize_sym_i8_ste(w: Any, axis: Optional[int] = None) -> Tuple[Any, Any]:
    """Symmetric INT8 [-127, 127] STE quantization returning (w_dequant_ste, step)."""
    max_abs = jnp.max(jnp.abs(w), axis=axis, keepdims=True)
    step = jnp.maximum(max_abs / 127.0, 1e-6)
    q = jnp.clip(_ste_round(w / step), -127.0, 127.0)
    return q * step, step


def forward_calyx13_jax(
    params: Dict[str, Any],
    cfg: Calyx13Config,
    feat_w: Any,       # [B, 32] int32 HalfKA indices for White perspective (-1 padded)
    feat_b: Any,       # [B, 32] int32 HalfKA indices for Black perspective (-1 padded)
    stm: Any,          # [B] int32 (0=White, 1=Black)
    stack_idx: Any,    # [B] int32 in 0..S-1
    qat: bool = False,
) -> Dict[str, Any]:
    """Differentiable forward pass matching `calyx.rs` semantics (and exact integer grid when `qat=True`)."""
    n, m, h, s, r = cfg.acc_dim, cfg.mbon_dim, cfg.h2_dim, cfg.stacks, cfg.policy_rank
    bsz = feat_w.shape[0]
    row = jnp.arange(bsz)

    ft_w = params["ft_w"]  # [HALFKA_DIM, N]
    thr = params["thr"]    # [N]
    beta = jnp.clip(params["apl_beta"], 0.0, 1.0)  # [2]

    if qat:
        ft_scale = jnp.clip(jnp.max(jnp.abs(ft_w)) / 127.0, 1.0 / 256.0, 1.0)
        ft_q_ste = jnp.clip(_ste_round(ft_w / ft_scale), -127.0, 127.0)
        ft_eff = ft_q_ste * ft_scale
        thr_eff = _ste_round(thr / ft_scale) * ft_scale
    else:
        ft_eff = ft_w
        thr_eff = thr

    # Gather & sum HalfKA rows per hemisphere (pad row 0 masked by valid)
    valid_w = (feat_w >= 0).astype(jnp.float32)[:, :, None]
    valid_b = (feat_b >= 0).astype(jnp.float32)[:, :, None]
    acc_w = jnp.sum(ft_eff[jnp.maximum(feat_w, 0)] * valid_w, axis=1)  # [B, N]
    acc_b = jnp.sum(ft_eff[jnp.maximum(feat_b, 0)] * valid_b, axis=1)  # [B, N]

    # APL lateral inhibition gate per hemisphere
    o_w = beta[0] * jnp.mean(jnp.maximum(acc_w, 0.0), axis=-1, keepdims=True)
    o_b = beta[1] * jnp.mean(jnp.maximum(acc_b, 0.0), axis=-1, keepdims=True)
    raw_w = acc_w - thr_eff[None, :] - o_w
    raw_b = acc_b - thr_eff[None, :] - o_b
    a_w = _screlu_jax(raw_w)
    a_b = _screlu_jax(raw_b)
    if qat:
        a_w = _ste_floor(a_w * ACT_GRID + 0.5) / ACT_GRID
        a_b = _ste_floor(a_b * ACT_GRID + 0.5) / ACT_GRID

    active_frac = 0.5 * (
        jnp.mean((raw_w > 0.0).astype(jnp.float32)) + jnp.mean((raw_b > 0.0).astype(jnp.float32))
    )

    # Order hemispheres as [stm, opp]
    is_black = (stm == 1)[:, None]
    a_stm = jnp.where(is_black, a_b, a_w)
    a_opp = jnp.where(is_black, a_w, a_b)

    # Ipsilateral MBON readout selected by stack_idx [B]
    mbon_w = params["mbon_w"]  # [S, N, M]
    mbon_b = params["mbon_b"]  # [S, M]
    if qat:
        mbon_w_eff, _ = _quantize_sym_i8_ste(mbon_w, axis=1)
    else:
        mbon_w_eff = mbon_w

    mw_b = mbon_w_eff[stack_idx]  # [B, N, M]
    mb_b = mbon_b[stack_idx]      # [B, M]
    hs = _screlu_jax(jnp.einsum("bn,bnm->bm", a_stm, mw_b) + mb_b)
    ho = _screlu_jax(jnp.einsum("bn,bnm->bm", a_opp, mw_b) + mb_b)
    if qat:
        hs = _ste_floor(hs * ACT_GRID + 0.5) / ACT_GRID
        ho = _ste_floor(ho * ACT_GRID + 0.5) / ACT_GRID

    # Push-pull sign vector: +1 for excitatory [0..M/2), -1 for inhibitory [M/2..M)
    half_m = m // 2
    pp_sign = jnp.concatenate([jnp.ones((half_m,), dtype=jnp.float32), -jnp.ones((m - half_m,), dtype=jnp.float32)])
    h_cat = jnp.concatenate([hs * pp_sign[None, :], ho * pp_sign[None, :]], axis=-1)  # [B, 2M]

    # Bilateral convergence [S, H, 2M]
    w2 = params["w2"]
    if qat:
        w2_eff, _ = _quantize_sym_i8_ste(w2, axis=2)
    else:
        w2_eff = w2
    h2 = _screlu_jax(jnp.einsum("bm,bhm->bh", h_cat, w2_eff[stack_idx]) + params["b2"][stack_idx])

    # WDL value logits [B, 3]
    wdl_logits = jnp.einsum("bh,bkh->bk", h2, params["wv"][stack_idx]) + params["bv"][stack_idx]
    wdl_probs = jax.nn.softmax(wdl_logits, axis=-1)
    e = jnp.clip(wdl_probs[:, 0] - wdl_probs[:, 2], -0.999, 0.999)
    pred_cp = jnp.clip(155.0 * jnp.log((1.0 + e) / (1.0 - e)), -2500.0, 2500.0)

    out: Dict[str, Any] = {
        "wdl_logits": wdl_logits,
        "wdl_probs": wdl_probs,
        "pred_cp": pred_cp,
        "active_frac": active_frac,
        "raw_gate_w": raw_w,
        "raw_gate_b": raw_b,
        "h_cat": h_cat,
    }
    if r > 0:
        wp_z = params["wp_z"]
        if qat:
            wp_z_eff, _ = _quantize_sym_i8_ste(wp_z, axis=2)
        else:
            wp_z_eff = wp_z
        z = jnp.einsum("bm,brm->br", h_cat, wp_z_eff[stack_idx])  # [B, R]
        out["z"] = z
    return out


def score_policy_moves_jax(
    params: Dict[str, Any],
    z: Any,           # [B, R]
    from_idx: Any,    # [B, K] int32 in 0..383
    to_idx: Any,      # [B, K] int32 in 0..383
) -> Any:
    """Scores K candidate moves per position: returns [B, K] policy logits."""
    zf = params["zfrom"][from_idx]  # [B, K, R]
    bf = params["bfrom"][from_idx]  # [B, K]
    zt = params["zto"][to_idx]      # [B, K, R]
    bt = params["bto"][to_idx]      # [B, K]
    return jnp.einsum("br,bkr->bk", z, zf + zt) + bf + bt


# =====================================================================================
# Exact SACCALY1 Quantizer, Exporter, Loader, & Integer NumPy Reference
# =====================================================================================


def export_calyx13_bytes(params: Dict[str, Any], cfg: Calyx13Config) -> bytes:
    """Quantizes float32 JAX/NumPy params into exact `SACCALY1` binary format matching `CalyxNet::from_bytes`."""
    n, m, h, s, r = cfg.acc_dim, cfg.mbon_dim, cfg.h2_dim, cfg.stacks, cfg.policy_rank
    m2 = 2 * m
    half_m = m // 2

    def _np(k: str) -> np.ndarray:
        return np.asarray(params[k], dtype=np.float32)

    ft_w = _np("ft_w")
    assert ft_w.shape == (HALFKA_DIM, n)
    ft_scale = float(np.clip(np.max(np.abs(ft_w)) / 127.0, 1.0 / 256.0, 1.0))
    ft_q = np.clip(np.round(ft_w / ft_scale), -127.0, 127.0).astype(np.int8)

    thr = _np("thr")
    thr_q = np.clip(np.round(thr / ft_scale), -32767.0, 32767.0).astype(np.int16)
    apl_beta = np.clip(_np("apl_beta"), 0.0, 1.0).astype(np.float32)

    mbon_w = _np("mbon_w")  # [S, N, M]
    mbon_b = _np("mbon_b")  # [S, M]
    w2 = _np("w2")          # [S, H, 2M]
    b2 = _np("b2")          # [S, H]
    wv = _np("wv")          # [S, 3, H]
    bv = _np("bv")          # [S, 3]

    # Push-pull column sign mask folded into w2 and wp_z (matches calyx.rs lines 238-247 & 1032-1033!)
    col_sign = np.ones((m2,), dtype=np.float32)
    col_sign[half_m:m] = -1.0
    col_sign[m + half_m : m2] = -1.0

    chunks: List[bytes] = []
    chunks.append(CALYX_MAGIC)
    chunks.append(struct.pack("<7I", CALYX_FORMAT, n, m, h, s, r, 0))
    chunks.append(struct.pack("<3f", ft_scale, float(apl_beta[0]), float(apl_beta[1])))
    chunks.append(thr_q.astype("<i2").tobytes())
    chunks.append(ft_q.tobytes())

    wp_z = _np("wp_z") if r > 0 else None
    for st in range(s):
        # MBON [N, M]: per-column INT8 quantization; mbon_scale absorbs 1/127 of a_q!
        mw = mbon_w[st]  # [N, M]
        mw_step = np.maximum(np.max(np.abs(mw), axis=0) / 127.0, 1e-6).astype(np.float32)  # [M]
        mw_q = np.clip(np.round(mw / mw_step[None, :]), -127.0, 127.0).astype(np.int8)
        mbon_scale = (mw_step / ACT_GRID).astype("<f4")
        chunks.append(mw_q.tobytes())
        chunks.append(mbon_scale.tobytes())
        chunks.append(mbon_b[st].astype("<f4").tobytes())

        # W2 [H, 2M]: fold inhibitory column sign, per-row INT8 quantization; w2_scale absorbs 1/127 of hq!
        w2_s = w2[st] * col_sign[None, :]
        w2_step = np.maximum(np.max(np.abs(w2_s), axis=1) / 127.0, 1e-6).astype(np.float32)  # [H]
        w2_q = np.clip(np.round(w2_s / w2_step[:, None]), -127.0, 127.0).astype(np.int8)
        w2_scale = (w2_step / ACT_GRID).astype("<f4")
        chunks.append(w2_q.tobytes())
        chunks.append(w2_scale.tobytes())
        chunks.append(b2[st].astype("<f4").tobytes())

        # Value head [3, H] & [3]
        chunks.append(wv[st].astype("<f4").tobytes())
        chunks.append(bv[st].astype("<f4").tobytes())

        # Policy latent [R, 2M]
        if r > 0 and wp_z is not None:
            wz_s = wp_z[st] * col_sign[None, :]
            wz_step = np.maximum(np.max(np.abs(wz_s), axis=1) / 127.0, 1e-6).astype(np.float32)
            wz_q = np.clip(np.round(wz_s / wz_step[:, None]), -127.0, 127.0).astype(np.int8)
            wz_scale = (wz_step / ACT_GRID).astype("<f4")
            chunks.append(wz_q.tobytes())
            chunks.append(wz_scale.tobytes())

    if r > 0:
        chunks.append(_np("zfrom").astype("<f4").tobytes())
        chunks.append(_np("bfrom").astype("<f4").tobytes())
        chunks.append(_np("zto").astype("<f4").tobytes())
        chunks.append(_np("bto").astype("<f4").tobytes())

    return b"".join(chunks)


def save_calyx13(params: Dict[str, Any], cfg: Calyx13Config, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(export_calyx13_bytes(params, cfg))
    return path


def load_calyx13_bytes(buf: bytes) -> Dict[str, Any]:
    """Parses `SACCALY1` bytes into exact quantized NumPy tensors (mirroring `CalyxNet::from_bytes`)."""
    assert buf[:8] == CALYX_MAGIC, "Invalid SACCALY1 magic"
    fmt, n, m, h, s, r, flags = struct.unpack_from("<7I", buf, 8)
    assert fmt == CALYX_FORMAT and flags == 0
    pos = 36
    ft_scale, beta0, beta1 = struct.unpack_from("<3f", buf, pos)
    pos += 12

    def _take(dtype: Any, count: int) -> np.ndarray:
        nonlocal pos
        dt = np.dtype(dtype)
        nbytes = count * dt.itemsize
        arr = np.frombuffer(buf, dtype=dt, count=count, offset=pos).copy()
        pos += nbytes
        return arr

    thr_q = _take("<i2", n)
    ft_q = _take(np.int8, HALFKA_DIM * n).reshape(HALFKA_DIM, n)
    m2 = 2 * m
    mbon_q = np.empty((s, n, m), dtype=np.int8)
    mbon_scale = np.empty((s, m), dtype=np.float32)
    mbon_bias = np.empty((s, m), dtype=np.float32)
    w2_q = np.empty((s, h, m2), dtype=np.int8)
    w2_scale = np.empty((s, h), dtype=np.float32)
    b2 = np.empty((s, h), dtype=np.float32)
    wv = np.empty((s, 3, h), dtype=np.float32)
    bv = np.empty((s, 3), dtype=np.float32)
    wp_z_q = np.empty((s, r, m2), dtype=np.int8) if r > 0 else np.empty((s, 0, m2), dtype=np.int8)
    wp_z_scale = np.empty((s, r), dtype=np.float32) if r > 0 else np.empty((s, 0), dtype=np.float32)

    for st in range(s):
        mbon_q[st] = _take(np.int8, n * m).reshape(n, m)
        mbon_scale[st] = _take("<f4", m)
        mbon_bias[st] = _take("<f4", m)
        w2_q[st] = _take(np.int8, h * m2).reshape(h, m2)
        w2_scale[st] = _take("<f4", h)
        b2[st] = _take("<f4", h)
        wv[st] = _take("<f4", 3 * h).reshape(3, h)
        bv[st] = _take("<f4", 3)
        if r > 0:
            wp_z_q[st] = _take(np.int8, r * m2).reshape(r, m2)
            wp_z_scale[st] = _take("<f4", r)

    if r > 0:
        zfrom = _take("<f4", POLICY_SQ_TABLE * r).reshape(POLICY_SQ_TABLE, r)
        bfrom = _take("<f4", POLICY_SQ_TABLE)
        zto = _take("<f4", POLICY_SQ_TABLE * r).reshape(POLICY_SQ_TABLE, r)
        bto = _take("<f4", POLICY_SQ_TABLE)
    else:
        zfrom = bfrom = zto = bto = np.empty((0,), dtype=np.float32)

    assert pos == len(buf), f"Trailing bytes: {len(buf) - pos}"
    e_max = int(np.floor(256.0 / ft_scale))
    e_arr = np.arange(e_max + 1, dtype=np.float32)
    c_arr = np.clip(ft_scale * e_arr / 256.0, 0.0, 1.0)
    act_lut = np.clip(np.floor(c_arr * c_arr * ACT_GRID + 0.5), 0.0, 127.0).astype(np.uint8)

    return {
        "cfg": Calyx13Config(acc_dim=n, mbon_dim=m, h2_dim=h, stacks=s, policy_rank=r),
        "ft_scale": np.float32(ft_scale),
        "apl_beta": np.array([beta0, beta1], dtype=np.float32),
        "thr_q": thr_q,
        "ft_q": ft_q,
        "mbon_q": mbon_q,
        "mbon_scale": mbon_scale,
        "mbon_bias": mbon_bias,
        "w2_q": w2_q,
        "w2_scale": w2_scale,
        "b2": b2,
        "wv": wv,
        "bv": bv,
        "wp_z_q": wp_z_q,
        "wp_z_scale": wp_z_scale,
        "zfrom": zfrom,
        "bfrom": bfrom,
        "zto": zto,
        "bto": bto,
        "act_lut": act_lut,
    }


def eval_calyx13_numpy_exact(
    qnet: Dict[str, Any],
    feat_w: List[int],
    feat_b: List[int],
    stm: int,
    stack_i: int,
) -> Dict[str, Any]:
    """Bit-exact integer NumPy reference matching `calyx::calyx_eval` + `calyx_policy_prepare`."""
    cfg: Calyx13Config = qnet["cfg"]
    n, m, r = cfg.acc_dim, cfg.mbon_dim, cfg.policy_rank
    ft_q = qnet["ft_q"]
    thr_q = qnet["thr_q"].astype(np.int32)
    lut = qnet["act_lut"]
    e_max = len(lut) - 1

    mbon_acc = [np.zeros((m,), dtype=np.int32), np.zeros((m,), dtype=np.int32)]
    active_total = 0
    rows = qnet["mbon_q"][stack_i].astype(np.int32)

    for pi, feats in enumerate((feat_w, feat_b)):
        acc = np.zeros((n,), dtype=np.int16)
        for fi in feats:
            acc = (acc.astype(np.int32) + ft_q[fi].astype(np.int32)).astype(np.int16)
        acc32 = acc.astype(np.int32)
        pos_sum = int(np.sum(np.maximum(acc32, 0)))
        o_scale = np.float32(qnet["apl_beta"][pi]) * np.float32(256.0) / np.float32(n)
        o_q = int(np.floor(float(o_scale) * float(pos_sum)))
        flo = o_q >> 8
        d = acc32 - thr_q
        mask = d > flo
        idxs = np.flatnonzero(mask)
        for i in idxs:
            e = min((int(d[i]) << 8) - o_q, e_max)
            q = int(lut[e])
            if q > 0:
                active_total += 1
                mbon_acc[pi] += q * rows[i]

    s_i, o_i = stm, 1 - stm
    mscale = qnet["mbon_scale"][stack_i]
    mbias = qnet["mbon_bias"][stack_i]
    hs = _screlu_np(mbon_acc[s_i].astype(np.float32) * mscale + mbias)
    ho = _screlu_np(mbon_acc[o_i].astype(np.float32) * mscale + mbias)
    hq = np.concatenate([
        np.floor(hs * ACT_GRID + 0.5).astype(np.uint8),
        np.floor(ho * ACT_GRID + 0.5).astype(np.uint8),
    ])

    pre2 = qnet["w2_q"][stack_i].astype(np.int32) @ hq.astype(np.int32)
    h2 = _screlu_np(pre2.astype(np.float32) * qnet["w2_scale"][stack_i] + qnet["b2"][stack_i])
    logits = qnet["wv"][stack_i] @ h2 + qnet["bv"][stack_i]
    logits = logits - np.max(logits)
    ex = np.exp(logits)
    wdl = (ex / np.sum(ex)).astype(np.float32)
    e_val = float(np.clip(wdl[0] - wdl[2], -0.999, 0.999))
    cp = int(np.round(np.clip(155.0 * np.log((1.0 + e_val) / (1.0 - e_val)), -2500.0, 2500.0)))

    z = np.zeros((r,), dtype=np.float32)
    if r > 0:
        pre_z = qnet["wp_z_q"][stack_i].astype(np.int32) @ hq.astype(np.int32)
        z = pre_z.astype(np.float32) * qnet["wp_z_scale"][stack_i]

    return {"cp": cp, "wdl": wdl, "active": active_total, "stack": stack_i, "hq": hq, "z": z}
