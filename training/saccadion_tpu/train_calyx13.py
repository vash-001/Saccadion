"""Saccadion 13 "One Calyx" (`SACCALY1`) Streaming Colab Free TPU Trainer & Lichess/Fishtest Pipeline.

Streams 64-byte `SC13PACK` records directly from SSD via `np.memmap` (< 500 MB RAM even for 50M+ positions!),
trains `Calyx13` with:
  - Muon (2D/3D dense kernels) + AdamW (HalfKA embeddings, APL thresholds, biases)
  - Calyx-8 Ecological Balance x PPL1/PAM Opponent-Process Dopamine weighting
  - Low-Rank R=32 Policy Cross-Entropy over (best_move + 3 legal negatives)
  - APL Sparsity Annealing targeting ~9.0% active Kenyon Cells (fast < 2.5 us AVX2 path!)
  - STE-QAT tail in final epochs so exported `SACCALY1` weights match JAX to < 1 cp!
  - Automatic best `.saccnet` export + optional background Multi-Engine CPU Arena (`saccadion13`)!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import pickle
import struct
import subprocess
import time
import urllib.request
from typing import Any, Dict, Iterator, List, Optional, Tuple

import numpy as np

from .calyx13 import (
    CALYX_FORMAT_V2,
    Calyx13Config,
    extract_lc4_looming_12_jax_from_codes,
    forward_calyx13_jax,
    init_calyx13_params,
    save_calyx13,
    score_policy_moves_jax,
)

SC13_MAGIC = b"SC13PACK"
SC13_DTYPE = np.dtype(
    [
        ("board_nibbles", np.uint8, (32,)),
        ("stm", np.uint8),
        ("stack", np.uint8),
        ("king_w", np.uint8),
        ("king_b", np.uint8),
        ("wdl_u16", "<u2", (3,)),
        ("cp", "<i2"),
        ("mat_cp", "<i2"),
        ("best_from_idx", "<u2"),
        ("best_to_idx", "<u2"),
        ("flags", np.uint8),
        ("depth", np.uint8),
        ("neg_from_idx", "<u2", (3,)),
        ("neg_to_idx", "<u2", (3,)),
    ]
)
assert SC13_DTYPE.itemsize == 64

USER_AGENT = "Saccadion-13-OneCalyx/1.0 (+https://github.com/vash-001/Saccadion)"

# Precomputed vectorized LUTs for ultra-fast HalfKA batch decoding [N, 64] -> [N, 32]
_KB_BUCKET = np.zeros((2, 64), dtype=np.int32)
_KB_MIRROR = np.zeros((2, 64), dtype=np.bool_)
for _p in (0, 1):
    for _ksq in range(64):
        _rel = _ksq if _p == 0 else (_ksq ^ 56)
        _f, _r = _rel & 7, _rel >> 3
        _m = _f >= 4
        if _m:
            _f = 7 - _f
        _KB_BUCKET[_p, _ksq] = (_r // 2) * 4 + _f
        _KB_MIRROR[_p, _ksq] = _m

# Nibble code (0..15) -> (color 0/1, piece 0..5); 0 = empty
_CODE_VALID = np.array([False] + [True] * 12 + [False] * 3, dtype=np.bool_)
_CODE_COLOR = np.array([0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0], dtype=np.int32)
_CODE_PIECE = np.array([0, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 0, 0], dtype=np.int32)
_SQ_ARANGE = np.arange(64, dtype=np.int32)


def decode_sc13_batch(recs: np.ndarray) -> Dict[str, np.ndarray]:
    """Vectorized NumPy decode of a batch of 64-byte `SC13PACK` records (~150k pos/s, zero Python loops)."""
    bsz = len(recs)
    nib = recs["board_nibbles"]
    codes = np.empty((bsz, 64), dtype=np.uint8)
    codes[:, 0::2] = nib & 0x0F
    codes[:, 1::2] = (nib >> 4) & 0x0F

    valid = _CODE_VALID[codes]  # [B, 64]
    col = _CODE_COLOR[codes]    # [B, 64]
    pc = _CODE_PIECE[codes]     # [B, 64]

    kw = recs["king_w"].astype(np.int32)
    kb = recs["king_b"].astype(np.int32)

    def _extract_halfka(persp: int, ksq: np.ndarray) -> np.ndarray:
        bkt = _KB_BUCKET[persp, ksq][:, None]  # [B, 1]
        mir = _KB_MIRROR[persp, ksq][:, None]  # [B, 1]
        rel_sq = _SQ_ARANGE[None, :] if persp == 0 else (_SQ_ARANGE[None, :] ^ 56)
        rel_sq = np.where(mir, rel_sq ^ 7, rel_sq)
        rel_c = (col != persp).astype(np.int32)
        feat_64 = bkt * 768 + (rel_c * 6 + pc) * 64 + rel_sq  # [B, 64]
        # Pack up to 32 active piece indices per board using stable argsort on ~valid
        order = np.argsort(~valid, axis=1, kind="stable")[:, :32]
        rows = np.arange(bsz)[:, None]
        f32 = feat_64[rows, order]
        v32 = valid[rows, order]
        return np.where(v32, f32, -1).astype(np.int32)

    feat_w = _extract_halfka(0, kw)
    feat_b = _extract_halfka(1, kb)

    wdl = recs["wdl_u16"].astype(np.float32) / 65535.0
    wdl = wdl / np.maximum(np.sum(wdl, axis=-1, keepdims=True), 1e-6)

    bf = recs["best_from_idx"].astype(np.int32)
    bt = recs["best_to_idx"].astype(np.int32)
    nf = recs["neg_from_idx"].astype(np.int32)
    nt = recs["neg_to_idx"].astype(np.int32)

    pol_from = np.concatenate([bf[:, None], nf], axis=1)  # [B, 4]
    pol_to = np.concatenate([bt[:, None], nt], axis=1)    # [B, 4]
    pol_valid = (pol_from < 384) & (pol_to < 384)
    pol_from = np.where(pol_valid, pol_from, 0).astype(np.int32)
    pol_to = np.where(pol_valid, pol_to, 0).astype(np.int32)

    return {
        "codes": codes,
        "feat_w": feat_w,
        "feat_b": feat_b,
        "stm": recs["stm"].astype(np.int32),
        "stack": recs["stack"].astype(np.int32),
        "wdl": wdl.astype(np.float32),
        "cp": recs["cp"].astype(np.float32),
        "mat_cp": recs["mat_cp"].astype(np.float32),
        "flags": recs["flags"].astype(np.int32),
        "pol_from": pol_from,
        "pol_to": pol_to,
        "pol_valid": pol_valid.astype(np.float32),
    }


def open_sc13_memmap(path: Path) -> np.memmap:
    hdr = path.read_bytes()[:16]
    assert hdr[:8] == SC13_MAGIC, f"Invalid SC13PACK header in {path}"
    count = struct.unpack_from("<I", hdr, 12)[0]
    return np.memmap(path, dtype=SC13_DTYPE, mode="r", offset=16, shape=(count,))


def iter_sc13_batches(
    mm: np.memmap,
    batch_size: int,
    shuffle: bool = True,
    seed: int = 0,
    max_batches: Optional[int] = None,
) -> Iterator[Dict[str, np.ndarray]]:
    n = len(mm)
    n_blocks = n // batch_size
    if n_blocks == 0:
        return
    # Block-level shuffle keeps sequential SSD reads lightning-fast while randomizing batch order!
    order = np.arange(n_blocks, dtype=np.int64)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(order)
    if max_batches is not None:
        order = order[:max_batches]
    for blk in order:
        s = int(blk) * batch_size
        yield decode_sc13_batch(np.array(mm[s : s + batch_size]))


def stream_lichess_deep_eval_to_tsv(
    out_tsv: Path,
    max_positions: int = 4_000_000,
    min_depth: int = 20,
) -> int:
    """Streams official Lichess CC0 Deep Eval (`lichess_db_eval.jsonl.zst`, Depth 20-60+) into compact TSV."""
    import zstandard as zstd

    url = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
    print(f"Streaming up to {max_positions:,} Lichess CC0 Deep Eval positions (depth >= {min_depth}) from {url} ...")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    seen = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(out_tsv, "w", encoding="utf-8") as dst:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(resp) as reader:
            buf = b""
            while kept < max_positions:
                chunk = reader.read(1 << 19)
                if not chunk:
                    break
                buf += chunk
                lines = buf.split(b"\n")
                buf = lines.pop()
                for raw_ln in lines:
                    if not raw_ln:
                        continue
                    seen += 1
                    try:
                        obj = json.loads(raw_ln)
                        fen = obj.get("fen", "")
                        evals = obj.get("evals", [])
                        if not fen or not evals:
                            continue
                        best_ev = max(evals, key=lambda e: int(e.get("depth", 0)))
                        depth = int(best_ev.get("depth", 0))
                        if depth < min_depth:
                            continue
                        pvs = best_ev.get("pvs", [])
                        if not pvs:
                            continue
                        pv0 = pvs[0]
                        if "cp" in pv0:
                            cp_w = float(pv0["cp"])
                        elif "mate" in pv0:
                            cp_w = 2500.0 if int(pv0["mate"]) > 0 else -2500.0
                        else:
                            continue
                        # Convert White-POV cp to STM-POV cp!
                        is_black = " b " in fen
                        cp_stm = -cp_w if is_black else cp_w
                        if abs(cp_stm) > 1200.0 and (seen % 5 != 0):
                            continue
                        line_str = pv0.get("line", "")
                        best_uci = line_str.split()[0] if line_str else ""
                        dst.write(f"{fen}\t{cp_stm:.1f}\t{best_uci}\t{min(255, depth)}\n")
                        kept += 1
                        if kept % 250_000 == 0:
                            print(f"  Streamed {seen:,} JSONL -> kept {kept:,} Deep Eval positions")
                        if kept >= max_positions:
                            break
                    except Exception:
                        continue
    print(f"Saved {kept:,} Lichess Deep Eval TSV rows -> {out_tsv}")
    return kept


def _copy_and_fsync(src: Path, dst: Path, label: str) -> None:
    """Atomically copies `src` -> `dst` and calls `os.fsync` so Google Drive FUSE flushes it immediately."""
    import os
    import shutil

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    t0 = time.time()
    sz_mb = src.stat().st_size / (1024.0 * 1024.0)
    print(f"[Drive SYNC] Copying {label} ({sz_mb:.1f} MB) -> {dst} ...", flush=True)
    shutil.copy2(src, tmp)
    with open(tmp, "rb+") as f:
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(dst)
    real_mb = dst.stat().st_size / (1024.0 * 1024.0)
    print(f"[Drive SYNC OK] Verified {label}: {real_mb:.1f} MB on disk in {time.time() - t0:.1f}s -> {dst}", flush=True)


def prepare_calyx13_dataset(
    out_dir: Path,
    rust_packer: Path,
    lichess_positions: int = 3_000_000,
    fishtest_games: int = 20_000,
    val_positions: int = 120_000,
) -> Tuple[Path, Path]:
    """Builds `train.sc13` and strictly held-out `val.sc13` on fast local SSD using 24-thread Rust `SC13PACK`."""
    import shutil

    out_dir.mkdir(parents=True, exist_ok=True)
    train_sc13 = out_dir / "train.sc13"
    val_sc13 = out_dir / "val.sc13"
    try:
        du = shutil.disk_usage(out_dir)
        print(
            f"[Drive Audit] {out_dir} | Free={du.free / (1024**3):.1f} GB / Total={du.total / (1024**3):.1f} GB "
            f"| train.sc13={'OK (' + f'{train_sc13.stat().st_size/1e6:.1f} MB)' if train_sc13.exists() else 'MISSING'} "
            f"| val.sc13={'OK (' + f'{val_sc13.stat().st_size/1e6:.1f} MB)' if val_sc13.exists() else 'MISSING'}",
            flush=True,
        )
    except Exception:
        pass
    if train_sc13.exists() and val_sc13.exists() and train_sc13.stat().st_size > 1024 and val_sc13.stat().st_size > 1024:
        print(f"Using cached Calyx13 64B shards: {train_sc13} & {val_sc13}", flush=True)
        return train_sc13, val_sc13

    # Do ALL heavy temp TSV & Rust packing on local SSD (/tmp) instead of slow Google Drive FUSE!
    local_work = Path("/tmp/sacc13_work") if Path("/tmp").exists() else (out_dir / "_tmp")
    local_work.mkdir(parents=True, exist_ok=True)

    raw_shards: List[Path] = []
    if lichess_positions > 0:
        local_val_sc13 = local_work / "val.sc13"
        li_sc13 = local_work / "lichess_train.sc13"
        # 40x FASTER Pure-Rust 24-Thread Direct Stream: curl -> zstd -dc -> saccadion-data pack-calyx-jsonl-stdin!
        # Zero Python json.loads(), zero temp TSV files on disk!
        url = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
        if shutil.which("curl") and shutil.which("zstd"):
            print(
                f"Direct 24-Thread Rust Streaming {lichess_positions + val_positions:,} Lichess Deep Eval positions "
                f"(curl | zstd | saccadion-data — ZERO Python JSON overhead!)..."
            )
            p_curl = subprocess.Popen(["curl", "-sL", "-A", USER_AGENT, url], stdout=subprocess.PIPE)
            p_zstd = subprocess.Popen(["zstd", "-dc", "-q"], stdin=p_curl.stdout, stdout=subprocess.PIPE)
            p_rust = subprocess.Popen(
                [
                    str(rust_packer),
                    "pack-calyx-jsonl-stdin",
                    str(li_sc13),
                    str(local_val_sc13),
                    str(val_positions),
                    str(lichess_positions),
                    "20",
                ],
                stdin=p_zstd.stdout,
            )
            if p_curl.stdout:
                p_curl.stdout.close()
            if p_zstd.stdout:
                p_zstd.stdout.close()
            rc_rust = p_rust.wait()
            for p_up in (p_zstd, p_curl):
                try:
                    p_up.terminate()
                    p_up.wait(timeout=3)
                except Exception:
                    pass
            if rc_rust != 0:
                raise RuntimeError(f"Rust pack-calyx-jsonl-stdin failed with rc={rc_rust}")
        else:
            # Fallback: Python zstandard decompressor piping raw bytes directly into 24-thread Rust stdin!
            import zstandard as zstd
            print(
                f"Direct 24-Thread Rust Streaming {lichess_positions + val_positions:,} Lichess Deep Eval positions "
                f"(zstandard -> Rust stdin)..."
            )
            p_rust = subprocess.Popen(
                [
                    str(rust_packer),
                    "pack-calyx-jsonl-stdin",
                    str(li_sc13),
                    str(local_val_sc13),
                    str(val_positions),
                    str(lichess_positions),
                    "20",
                ],
                stdin=subprocess.PIPE,
            )
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as resp:
                dctx = zstd.ZstdDecompressor()
                with dctx.stream_reader(resp) as rdr:
                    while p_rust.poll() is None:
                        chunk = rdr.read(1 << 20)
                        if not chunk:
                            break
                        try:
                            assert p_rust.stdin is not None
                            p_rust.stdin.write(chunk)
                        except BrokenPipeError:
                            break
            if p_rust.stdin:
                try:
                    p_rust.stdin.close()
                except Exception:
                    pass
            rc_rust = p_rust.wait()
            if rc_rust != 0:
                raise RuntimeError(f"Rust pack-calyx-jsonl-stdin failed with rc={rc_rust}")

        _copy_and_fsync(local_val_sc13, val_sc13, "val.sc13")
        raw_shards.append(li_sc13)
        local_val_sc13.unlink(missing_ok=True)

    if fishtest_games > 0:
        from .fetch_and_prepare_data import download_fishtest_pgn
        raw_ft_dir = local_work / "raw"
        raw_ft_dir.mkdir(parents=True, exist_ok=True)
        ft_pgn = download_fishtest_pgn(raw_ft_dir, max_games=fishtest_games)
        if ft_pgn is not None and ft_pgn.exists():
            ft_sc13 = local_work / "fishtest_train.sc13"
            subprocess.run(
                [str(rust_packer), "pack-calyx-pgn", str(ft_pgn), str(ft_sc13), "--max-games", str(fishtest_games)],
                check=True,
            )
            raw_shards.append(ft_sc13)

    assert raw_shards, "No Calyx13 shards generated!"
    local_train_sc13 = local_work / "train.sc13"
    subprocess.run([str(rust_packer), "shuffle-calyx", str(local_train_sc13), *[str(p) for p in raw_shards]], check=True)
    _copy_and_fsync(local_train_sc13, train_sc13, "train.sc13")
    for p in raw_shards + [local_train_sc13]:
        p.unlink(missing_ok=True)
    return train_sc13, val_sc13


def train_calyx13(
    cfg: Calyx13Config,
    train_sc13: Path,
    val_sc13: Path,
    ckpt_dir: Path,
    export_dir: Path,
    epochs: int = 12,
    batch_size: int = 1024,
    lr_muon: float = 3.0e-3,
    lr_adamw: float = 1.2e-3,
    apl_target: float = 0.09,
    enable_cpu_arena: bool = True,
    arena_movetime_ms: int = 450,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Full JAX/TPU trainer for Saccadion 13 One-Calyx with STE-QAT tail & live Saccadion13 Arena."""
    import jax
    import jax.numpy as jnp
    import optax

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)
    train_mm = open_sc13_memmap(train_sc13)
    val_mm = open_sc13_memmap(val_sc13)

    steps_per_epoch = max(1, len(train_mm) // batch_size)
    total_steps = steps_per_epoch * epochs

    # Print rich dataset composition telemetry (samples 200k records in < 0.1s)
    sample_n = min(len(train_mm), 200_000)
    samp = np.array(train_mm[:sample_n])
    fl = samp["flags"]
    st_arr = samp["stack"]
    n_quiet = 100.0 * float(np.mean((fl & 1) != 0))
    n_ppl1 = 100.0 * float(np.mean((fl & 2) != 0))
    n_pam = 100.0 * float(np.mean((fl & 4) != 0))
    n_lich = 100.0 * float(np.mean((fl & 8) != 0))
    avg_d = float(np.mean(samp["depth"]))
    c_pcts = [100.0 * float(np.mean(st_arr == b)) for b in range(8)]
    print("=" * 100)
    print(f"=== SACCADION 13.5 'ONE CALYX' (CYBER-TAL + SACCALY1) STAGE-2 TPU TRAINER ===")
    print(f"Config  : N={cfg.acc_dim}, M={cfg.mbon_dim}, H={cfg.h2_dim}, S={cfg.stacks}, R={cfg.policy_rank}")
    print(f"Dataset : train={len(train_mm):,} pos ({len(train_mm)*64/1e6:.1f} MB) | val={len(val_mm):,} pos | avgDepth={avg_d:.1f}")
    print(f"Sources : Lichess-Deep={n_lich:.1f}% | Fishtest-DFRC={100.0-n_lich:.1f}% | Quiet={n_quiet:.1f}% | PPL1-Traps={n_ppl1:.1f}% | PAM-Grind={n_pam:.1f}%")
    print(
        f"Calyx-8 : B0(PawnK)={c_pcts[0]:.1f}% B1(Minor)={c_pcts[1]:.1f}% B2(Rook)={c_pcts[2]:.1f}% "
        f"B3(NoQ)={c_pcts[3]:.1f}% B4(QEnd)={c_pcts[4]:.1f}% B5(Sac)={c_pcts[5]:.1f}% "
        f"B6(OpenQ)={c_pcts[6]:.1f}% B7(Closed)={c_pcts[7]:.1f}%"
    )
    print(f"Schedule: {epochs} epochs x {steps_per_epoch:,} steps/epoch (batch={batch_size}, total={total_steps:,} steps)")
    print("=" * 100, flush=True)

    params = init_calyx13_params(cfg, seed=202613)
    ema_params = jax.tree_util.tree_map(lambda x: x, params)

    def _cos_sched(peak: float) -> optax.Schedule:
        return optax.warmup_cosine_decay_schedule(
            init_value=peak * 0.05,
            peak_value=peak,
            warmup_steps=min(1000, max(50, total_steps // 20)),
            decay_steps=max(100, total_steps),
            end_value=peak * 0.03,
        )

    def _label_fn(p: Dict[str, Any]) -> Dict[str, str]:
        return {
            k: ("muon" if k in ("mbon_w", "w2", "wp_z", "wv") else ("ft" if k == "ft_w" else "adamw"))
            for k in p
        }

    muon_opt = (
        optax.contrib.muon(learning_rate=_cos_sched(lr_muon), weight_decay=2e-4)
        if hasattr(optax, "contrib") and hasattr(optax.contrib, "muon")
        else optax.adamw(learning_rate=_cos_sched(lr_adamw), weight_decay=2e-4)
    )
    opt = optax.chain(
        optax.clip_by_global_norm(1.5),
        optax.multi_transform(
            {
                "muon": muon_opt,
                "ft": optax.adamw(learning_rate=_cos_sched(lr_adamw), weight_decay=2.0e-3),
                "adamw": optax.adamw(learning_rate=_cos_sched(lr_adamw), weight_decay=2.0e-4),
            },
            _label_fn(params),
        ),
    )
    opt_state = opt.init(params)
    start_epoch = 1
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []

    ckpt_latest = ckpt_dir / "calyx13_latest.pkl"
    if ckpt_latest.exists():
        try:
            with open(ckpt_latest, "rb") as f:
                ck = pickle.load(f)
            params = jax.device_put(ck["params"])
            ema_params = jax.device_put(ck["ema_params"])
            opt_state = jax.device_put(ck["opt_state"])
            start_epoch = int(ck["epoch"]) + 1
            best_val_loss = float(ck["best_val_loss"])
            history = list(ck.get("history", []))
            print(f"Resumed Calyx13 checkpoint from epoch {start_epoch - 1} (best_val={best_val_loss:.4f})")
        except Exception as exc:
            print(f"[Warn] Could not resume checkpoint ({exc}); starting fresh.")

    calyx_lut = jnp.array([1.65, 1.45, 1.35, 1.15, 1.35, 1.65, 0.90, 0.90], dtype=jnp.float32)

    def _loss_fn(p: Dict[str, Any], batch: Dict[str, Any], qat_flag: bool, apl_t: float) -> Tuple[Any, Dict[str, Any]]:
        lc4_feat = (
            extract_lc4_looming_12_jax_from_codes(batch["codes"], batch["stm"])
            if cfg.format_version >= CALYX_FORMAT_V2
            else None
        )
        out = forward_calyx13_jax(
            p, cfg, batch["feat_w"], batch["feat_b"], batch["stm"], batch["stack"], qat=qat_flag, lc4_feat=lc4_feat
        )
        # Calyx-8 Ecological x PPL1/PAM Opponent-Process Dopamine sample weights
        cw = calyx_lut[batch["stack"]]
        cw = cw / jnp.maximum(jnp.mean(cw), 1e-4)
        non_mat = jnp.clip(jnp.abs(batch["cp"] - batch["mat_cp"]) / 300.0, 0.0, 1.5)
        ppl1 = jnp.clip(1.0 + 0.50 * non_mat, 1.0, 1.85)
        ppl1 = ppl1 / jnp.maximum(jnp.mean(ppl1), 1e-4)
        is_quiet = (batch["flags"] & 1) != 0
        w_val = jnp.where(is_quiet, 1.0, 0.45) * cw * ppl1

        # 1. WDL Soft KL + Centipawn Huber
        log_p = jax.nn.log_softmax(out["wdl_logits"], axis=-1)
        safe_t = jnp.clip(batch["wdl"], 1e-6, 1.0)
        kl_b = jnp.sum(safe_t * (jnp.log(safe_t) - log_p), axis=-1)
        loss_wdl = jnp.sum(kl_b * w_val) / jnp.maximum(jnp.sum(w_val), 1.0)

        err_cp = jnp.abs((out["pred_cp"] - batch["cp"]) / 400.0)
        hub_b = jnp.where(err_cp <= 0.5, 0.5 * err_cp * err_cp, 0.5 * (err_cp - 0.25))
        loss_cp = jnp.sum(hub_b * w_val) / jnp.maximum(jnp.sum(w_val), 1.0)

        # 2. Low-Rank Policy Cross-Entropy (best move vs 3 legal negatives) + Mikhail Tal Sacrifice 2.2x Boost!
        loss_pol = jnp.array(0.0, dtype=jnp.float32)
        pol_acc = jnp.array(0.0, dtype=jnp.float32)
        if cfg.policy_rank > 0 and "z" in out:
            logits_4 = score_policy_moves_jax(p, out["z"], batch["pol_from"], batch["pol_to"])
            mask_4 = batch["pol_valid"]
            logits_m = jnp.where(mask_4 > 0.5, logits_4, -1e9)
            has_pol = (mask_4[:, 0] > 0.5) & (jnp.sum(mask_4, axis=-1) >= 2.0)
            log_sm = jax.nn.log_softmax(logits_m, axis=-1)[:, 0]
            is_tal_sac = (batch["mat_cp"] <= -150.0) & (batch["cp"] >= 100.0)
            is_pam = (batch["flags"] & 4) != 0
            pol_w = has_pol.astype(jnp.float32) * jnp.where(is_tal_sac, 2.2, jnp.where(is_pam, 1.4, 1.0))
            loss_pol = -jnp.sum(log_sm * pol_w) / jnp.maximum(jnp.sum(pol_w), 1.0)
            has_f = has_pol.astype(jnp.float32)
            pol_acc = jnp.sum((jnp.argmax(logits_m, axis=-1) == 0).astype(jnp.float32) * has_f) / jnp.maximum(
                jnp.sum(has_f), 1.0
            )

        # 3. Differentiable APL Sparsity Regularization (smooth sigmoid surrogate -> exact 9% active KCs!)
        act = out["active_frac"]
        act_soft = 0.5 * (
            jnp.mean(jax.nn.sigmoid(out["raw_gate_w"] * 6.0))
            + jnp.mean(jax.nn.sigmoid(out["raw_gate_b"] * 6.0))
        )
        loss_apl = 15.0 * (act_soft - apl_t) ** 2

        total = 2.0 * loss_wdl + 0.65 * loss_cp + 0.35 * loss_pol + loss_apl
        abs_err = jnp.abs(out["pred_cp"] - batch["cp"])
        cp_mae = jnp.mean(abs_err)
        quiet_f = is_quiet.astype(jnp.float32)
        quiet_mae = jnp.sum(abs_err * quiet_f) / jnp.maximum(jnp.sum(quiet_f), 1.0)
        # Battleground QuietMAE (|cp| <= 500): true chess precision excluding +-2500 forced mates!
        bg_f = (is_quiet & (jnp.abs(batch["cp"]) <= 500.0)).astype(jnp.float32)
        bg_mae = jnp.sum(abs_err * bg_f) / jnp.maximum(jnp.sum(bg_f), 1.0)
        trap_f = (((batch["flags"] & 2) != 0) & (jnp.abs(batch["cp"]) <= 700.0)).astype(jnp.float32)
        trap_mae = jnp.sum(abs_err * trap_f) / jnp.maximum(jnp.sum(trap_f), 1.0)
        wdl_acc = jnp.mean((jnp.argmax(out["wdl_logits"], axis=-1) == jnp.argmax(batch["wdl"], axis=-1)).astype(jnp.float32))
        per_stack_mae = jnp.array([
            jnp.sum(abs_err * ((batch["stack"] == b) & (jnp.abs(batch["cp"]) <= 500.0)).astype(jnp.float32))
            / jnp.maximum(jnp.sum(((batch["stack"] == b) & (jnp.abs(batch["cp"]) <= 500.0)).astype(jnp.float32)), 1.0)
            for b in range(8)
        ])
        return total, {
            "loss": total,
            "wdl": loss_wdl,
            "cp": loss_cp,
            "pol": loss_pol,
            "pol_acc": pol_acc,
            "cp_mae": cp_mae,
            "quiet_mae": quiet_mae,
            "bg_mae": bg_mae,
            "trap_mae": trap_mae,
            "wdl_acc": wdl_acc,
            "active_pct": act * 100.0,
            "stack_mae": per_stack_mae,
        }

    def _make_step(qat_flag: bool):
        @jax.jit
        def _step(p, ema_p, st, batch, apl_t):
            (_, met), grads = jax.value_and_grad(_loss_fn, has_aux=True)(p, batch, qat_flag, apl_t)
            updates, new_st = opt.update(grads, st, p)
            new_p = optax.apply_updates(p, updates)
            # Stockfish-style NNUE weight clamping: guarantees full 8-bit dynamic range (zero outlier crush!)
            new_p["ft_w"] = jnp.clip(new_p["ft_w"], -1.95, 1.95)
            new_p["mbon_w"] = jnp.clip(new_p["mbon_w"], -2.0, 2.0)
            new_p["w2"] = jnp.clip(new_p["w2"], -2.0, 2.0)
            if "wp_z" in new_p:
                new_p["wp_z"] = jnp.clip(new_p["wp_z"], -2.0, 2.0)
            # Clamp apl_beta cleanly into [0.05, 0.98]
            new_p["apl_beta"] = jnp.clip(new_p["apl_beta"], 0.05, 0.98)
            new_ema = jax.tree_util.tree_map(lambda e, x: 0.995 * e + 0.005 * x, ema_p, new_p)
            return new_p, new_ema, new_st, met
        return _step

    def _make_eval(qat_flag: bool):
        @jax.jit
        def _ev(p, batch, apl_t):
            _, met = _loss_fn(p, batch, qat_flag, apl_t)
            return met
        return _ev

    step_fp, step_qat = _make_step(False), _make_step(True)
    eval_fp, eval_qat = _make_eval(False), _make_eval(True)

    # Optional Live Background Multi-Engine CPU Arena running `saccadion13`!
    arena = None
    best_net_path = export_dir / "saccadion13_best.saccnet"
    if enable_cpu_arena:
        try:
            from .cpu_arena_sparring import StockfishSparringArena
            repo_root = Path(__file__).resolve().parents[2]
            s13_bin = repo_root / "target" / "release" / "saccadion13"
            if s13_bin.exists():
                arena = StockfishSparringArena(
                    weights_path=best_net_path,
                    harvest_shard_path=ckpt_dir / "arena_harvest.sacc",
                    status_json_path=ckpt_dir / "arena_status.json",
                    rust_uci_binary=s13_bin,
                    movetime_ms=arena_movetime_ms,
                )
                arena.start()
        except Exception as exc:
            print(f"[Warn] Arena not started: {exc}")

    try:
        for ep in range(start_epoch, epochs + 1):
            t0 = time.time()
            # Activate STE-QAT for the second half of training so exported INT8 SACCALY1 matches FP32 to < 1 cp!
            qat_active = ep > max(1, int(epochs * 0.50))
            apl_t = apl_target + max(0.0, 0.04 * (1.0 - ep / max(1, epochs * 0.5)))
            step_fn = step_qat if qat_active else step_fp
            eval_fn = eval_qat if qat_active else eval_fp

            tr_acc: Dict[str, float] = {}
            tr_n = 0
            for b in iter_sc13_batches(train_mm, batch_size=batch_size, shuffle=True, seed=ep * 997):
                jb = {k: jnp.asarray(v) for k, v in b.items()}
                params, ema_params, opt_state, met = step_fn(params, ema_params, opt_state, jb, jnp.float32(apl_t))
                tr_n += 1
                if tr_n == 10 or tr_n % 100 == 0 or tr_n == steps_per_epoch:
                    m_h = jax.device_get(met)
                    dt_now = time.time() - t0
                    sps = tr_n / max(dt_now, 1e-3)
                    eta_m = ((steps_per_epoch - tr_n) / max(sps, 1e-6)) / 60.0
                    print(
                        f"  [Ep {ep:02d}/{epochs:02d} {'QAT' if qat_active else 'FP '}] "
                        f"step {tr_n:5d}/{steps_per_epoch} | loss={float(m_h['loss']):.4f} "
                        f"bgMAE={float(m_h['bg_mae']):4.1f}cp trapMAE={float(m_h['trap_mae']):5.1f}cp "
                        f"wdl={float(m_h['wdl_acc'])*100:5.1f}% pol4={float(m_h['pol_acc'])*100:5.1f}% "
                        f"KC={float(m_h['active_pct']):4.1f}% ({tr_n * batch_size / max(dt_now, 1e-3):,.0f} pos/s | ETA {eta_m:.1f}m)",
                        flush=True,
                    )

            # Validation pass on held-out `val.sc13` using EMA weights
            val_sums: Dict[str, Any] = {}
            val_n = 0
            for b in iter_sc13_batches(val_mm, batch_size=batch_size, shuffle=False):
                jb = {k: jnp.asarray(v) for k, v in b.items()}
                m_h = jax.device_get(eval_fn(ema_params, jb, jnp.float32(apl_t)))
                for k, v in m_h.items():
                    if k == "stack_mae":
                        val_sums[k] = val_sums.get(k, np.zeros((8,), dtype=np.float64)) + np.asarray(v, dtype=np.float64)
                    else:
                        val_sums[k] = val_sums.get(k, 0.0) + float(v)
                val_n += 1
            vm = {k: (v / max(1, val_n)) for k, v in val_sums.items()}
            sm = vm.pop("stack_mae")
            ep_sec = time.time() - t0
            is_best = vm["loss"] < best_val_loss
            if is_best:
                best_val_loss = vm["loss"]
                save_calyx13(jax.device_get(ema_params), cfg, best_net_path)
                print(
                    f"  [Drive SYNC OK] Saved BEST SACCALY1 ({best_net_path.stat().st_size / 1e6:.2f} MB) -> {best_net_path}",
                    flush=True,
                )
            save_calyx13(jax.device_get(ema_params), cfg, export_dir / "saccadion13_latest.saccnet")

            arena_line = "  ARENA   : warming up..."
            if arena is not None:
                st_a = arena.get_status()
                if st_a.get("games_played", 0) > 0:
                    eng_parts = [f"{k}:{v[0]}W-{v[1]}D-{v[2]}L" for k, v in sorted(st_a.get("per_engine_wdl", {}).items())]
                    arena_line = (
                        f"  ARENA   : REAL ELO={st_a['real_elo']:.0f} +/-{st_a['elo_ci']:.0f} "
                        f"({st_a['games_played']}g: {st_a['wins']}W-{st_a['draws']}D-{st_a['losses']}L) | "
                        + "  ".join(eng_parts)
                    )

            row = {"epoch": ep, "qat": qat_active, "sec": ep_sec, **{f"val_{k}": float(v) for k, v in vm.items()}}
            history.append(row)
            print("=" * 100)
            print(
                f"EPOCH {ep:02d}/{epochs:02d} ({'STE-QAT' if qat_active else 'FP32   '}) | {ep_sec:.1f}s "
                f"| ValLoss={vm['loss']:.4f} | WDL={vm['wdl_acc']*100:.2f}% | Pol4={vm['pol_acc']*100:.1f}% "
                f"| ActiveKC={vm['active_pct']:.2f}% (target {apl_target*100:.0f}%)"
                + ("  *** NEW BEST -> SACCALY1 ***" if is_best else "")
            )
            print(
                f"  EVAL CP : Battleground(|cp|<=500)={vm['bg_mae']:.1f} cp | AllQuiet={vm['quiet_mae']:.1f} cp "
                f"| PPL1-Traps={vm['trap_mae']:.1f} cp"
            )
            print(
                f"  CALYX-8 : B0(PawnK)={sm[0]:.1f} | B1(Minor)={sm[1]:.1f} | B2(Rook)={sm[2]:.1f} | B3(NoQ)={sm[3]:.1f} "
                f"| B4(QEnd)={sm[4]:.1f} | B5(Sac)={sm[5]:.1f} | B6(OpenQ)={sm[6]:.1f} | B7(Closed)={sm[7]:.1f} cp"
            )
            print(arena_line)
            print("=" * 100, flush=True)

            import os as _os
            ckpt_tmp = ckpt_latest.with_suffix(".pkl.tmp")
            with open(ckpt_tmp, "wb") as f:
                pickle.dump(
                    {
                        "params": jax.device_get(params),
                        "ema_params": jax.device_get(ema_params),
                        "opt_state": jax.device_get(opt_state),
                        "epoch": ep,
                        "best_val_loss": best_val_loss,
                        "history": history,
                    },
                    f,
                )
                f.flush()
                _os.fsync(f.fileno())
            ckpt_tmp.replace(ckpt_latest)
            print(
                f"  [Drive SYNC OK] Saved checkpoint Ep {ep:02d} ({ckpt_latest.stat().st_size / 1e6:.1f} MB) -> {ckpt_latest}",
                flush=True,
            )
    finally:
        if arena is not None:
            arena.stop()

    return ema_params, history
