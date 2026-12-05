"""Automated Bit-Exact Parity Verification: Python (NumPy/JAX) `calyx13.py` vs Pure-Rust `saccadion13`.

Exports a full PRO (`N=1024, M=64, H=64, S=8, R=32`) `SACCALY1` network, invokes
`target/release/saccadion13 --weights <tmp> parity <fens...>`, and asserts:
  - Exact Calyx stack bucket match (0 diff)
  - Exact active Kenyon Cell count match (0 diff)
  - Exact integer centipawn match (0 cp diff)
  - WDL probability match (< 1e-5)
  - Every legal move policy logit match (< 1e-4)
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import chess
import numpy as np

# Allow running standalone: `python training/saccadion_tpu/test_calyx13_parity.py`
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "training") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "training"))

from saccadion_tpu.calyx13 import (
    CALYX_FORMAT_V2,
    Calyx13Config,
    LC4_LOOMING_DIM,
    eval_calyx13_numpy_exact,
    export_calyx13_bytes,
    load_calyx13_bytes,
    HALFKA_DIM,
    POLICY_SQ_TABLE,
)
from saccadion_tpu.dataset import halfka_index, king_bucket

TEST_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R b KQ - 1 8",
    "3r2k1/5ppp/8/8/8/8/5PPP/3RR1K1 b - - 0 1",
]

PIECE_TO_IDX = {
    chess.PAWN: 0,
    chess.KNIGHT: 1,
    chess.BISHOP: 2,
    chess.ROOK: 3,
    chess.QUEEN: 4,
    chess.KING: 5,
}


def calyx_regime_bucket_py(board: chess.Board) -> int:
    """Exact mirror of `Position::calyx_regime_bucket` in `crates/saccadion-chess/src/position.rs`."""
    w_p = len(board.pieces(chess.PAWN, chess.WHITE))
    b_p = len(board.pieces(chess.PAWN, chess.BLACK))
    w_n = len(board.pieces(chess.KNIGHT, chess.WHITE))
    b_n = len(board.pieces(chess.KNIGHT, chess.BLACK))
    w_b = len(board.pieces(chess.BISHOP, chess.WHITE))
    b_b = len(board.pieces(chess.BISHOP, chess.BLACK))
    w_r = len(board.pieces(chess.ROOK, chess.WHITE))
    b_r = len(board.pieces(chess.ROOK, chess.BLACK))
    w_q = len(board.pieces(chess.QUEEN, chess.WHITE))
    b_q = len(board.pieces(chess.QUEEN, chess.BLACK))

    queens = w_q + b_q
    rooks = w_r + b_r
    minors = w_n + b_n + w_b + b_b
    pawns = w_p + b_p

    if queens == 0:
        if rooks == 0:
            return 0 if minors == 0 else 1
        return 2 if minors == 0 else 3
    rm = rooks + minors
    if rm <= 2:
        return 4
    w_np = 3 * (w_n + w_b) + 5 * w_r + 9 * w_q
    b_np = 3 * (b_n + b_b) + 5 * b_r + 9 * b_q
    if abs(w_np - b_np) >= 3 or w_q != b_q:
        return 5
    return 6 if (rm <= 6 or pawns <= 10) else 7


def extract_lc4_looming_12_py(board: chess.Board) -> np.ndarray:
    """Bit-exact Python mirror of `extract_lc4_looming_12` in `crates/saccadion-chess/src/features.rs`."""
    stm = board.turn
    opp = not stm
    stm_atk = 0
    opp_atk = 0
    for sq, pc in board.piece_map().items():
        m = board.attacks_mask(sq)
        if pc.color == stm:
            stm_atk |= m
        else:
            opp_atk |= m

    def _kr(ksq: int) -> int:
        return (1 << ksq) | int(chess.BB_KING_ATTACKS[ksq])

    stm_kr = _kr(board.king(stm))
    opp_kr = _kr(board.king(opp))
    stm_p = int(board.pieces_mask(chess.PAWN, stm))
    opp_p = int(board.pieces_mask(chess.PAWN, opp))
    stm_min = int(board.pieces_mask(chess.KNIGHT, stm) | board.pieces_mask(chess.BISHOP, stm))
    opp_min = int(board.pieces_mask(chess.KNIGHT, opp) | board.pieces_mask(chess.BISHOP, opp))
    stm_maj = int(board.pieces_mask(chess.ROOK, stm) | board.pieces_mask(chess.QUEEN, stm))
    opp_maj = int(board.pieces_mask(chess.ROOK, opp) | board.pieces_mask(chess.QUEEN, opp))
    stm_adv = 0x00FF_FF00_0000_0000 if stm == chess.WHITE else 0x0000_0000_00FF_FF00
    opp_adv = 0x0000_0000_00FF_FF00 if stm == chess.WHITE else 0x00FF_FF00_0000_0000

    return np.array(
        [
            min((stm_p & opp_atk & ~stm_atk).bit_count() / 4.0, 1.0),
            min((opp_p & stm_atk & ~opp_atk).bit_count() / 4.0, 1.0),
            min((stm_min & opp_atk & ~stm_atk).bit_count() / 2.0, 1.0),
            min((opp_min & stm_atk & ~opp_atk).bit_count() / 2.0, 1.0),
            min((stm_maj & opp_atk).bit_count() / 2.0, 1.0),
            min((opp_maj & stm_atk).bit_count() / 2.0, 1.0),
            min((stm_kr & opp_atk).bit_count() / 8.0, 1.0),
            min((opp_kr & stm_atk).bit_count() / 8.0, 1.0),
            1.0 if len(board.pieces(chess.BISHOP, stm)) >= 2 else 0.0,
            1.0 if len(board.pieces(chess.BISHOP, opp)) >= 2 else 0.0,
            min((stm_p & stm_adv).bit_count() / 3.0, 1.0),
            min((opp_p & opp_adv).bit_count() / 3.0, 1.0),
        ],
        dtype=np.float32,
    )


def _init_random_numpy_params(cfg: Calyx13Config, seed: int = 202613) -> dict:
    rng = np.random.default_rng(seed)
    n, m, h, s, r = cfg.acc_dim, cfg.mbon_dim, cfg.h2_dim, cfg.stacks, cfg.policy_rank
    m2 = 2 * m
    p = {
        "ft_w": rng.normal(0.0, 0.14, size=(HALFKA_DIM, n)).astype(np.float32),
        "thr": rng.uniform(0.10, 0.45, size=(n,)).astype(np.float32),
        "apl_beta": np.array([0.85, 0.85], dtype=np.float32),
        "mbon_w": rng.normal(0.0, 1.0 / np.sqrt(max(16.0, 0.12 * n)), size=(s, n, m)).astype(np.float32),
        "mbon_b": rng.normal(0.0, 0.15, size=(s, m)).astype(np.float32),
        "w2": rng.normal(0.0, np.sqrt(2.0 / m2), size=(s, h, m2)).astype(np.float32),
        "b2": rng.normal(0.0, 0.15, size=(s, h)).astype(np.float32),
        "wv": rng.normal(0.0, np.sqrt(1.0 / h), size=(s, 3, h)).astype(np.float32),
        "bv": rng.normal(0.0, 0.10, size=(s, 3)).astype(np.float32),
        "wp_z": rng.normal(0.0, np.sqrt(1.0 / m2), size=(s, r, m2)).astype(np.float32),
        "zfrom": rng.normal(0.0, 1.0 / np.sqrt(r), size=(POLICY_SQ_TABLE, r)).astype(np.float32),
        "bfrom": rng.normal(0.0, 0.10, size=(POLICY_SQ_TABLE,)).astype(np.float32),
        "zto": rng.normal(0.0, 1.0 / np.sqrt(r), size=(POLICY_SQ_TABLE, r)).astype(np.float32),
        "bto": rng.normal(0.0, 0.10, size=(POLICY_SQ_TABLE,)).astype(np.float32),
    }
    if cfg.format_version >= CALYX_FORMAT_V2:
        p["w_lc4"] = rng.normal(0.0, 0.25, size=(s, h, LC4_LOOMING_DIM)).astype(np.float32)
    return p


def _policy_sq_py(stm: int, mirror: bool, pc_idx: int, sq: int) -> int:
    rel = sq if stm == 0 else (sq ^ 56)
    if mirror:
        rel ^= 7
    return pc_idx * 64 + rel


def run_parity() -> None:
    bin_path = REPO_ROOT / "target" / "release" / ("saccadion13.exe" if sys.platform == "win32" else "saccadion13")
    if not bin_path.exists():
        raise FileNotFoundError(f"Build saccadion13 first: {bin_path}")

    cfg = Calyx13Config.pro()
    params = _init_random_numpy_params(cfg, seed=202613)
    raw = export_calyx13_bytes(params, cfg)
    qnet = load_calyx13_bytes(raw)

    with tempfile.TemporaryDirectory() as td:
        net_path = Path(td) / "test_pro.saccnet"
        net_path.write_bytes(raw)

        res = subprocess.run(
            [str(bin_path), "--weights", str(net_path), "parity", *TEST_FENS],
            capture_output=True,
            text=True,
            check=True,
        )
        rust_rows = [json.loads(line) for line in res.stdout.strip().splitlines() if line.strip()]
        assert len(rust_rows) == len(TEST_FENS)

        for fen, rr in zip(TEST_FENS, rust_rows):
            b = chess.Board(fen)
            stm = 0 if b.turn == chess.WHITE else 1
            ksq_w = b.king(chess.WHITE)
            ksq_b = b.king(chess.BLACK)
            assert ksq_w is not None and ksq_b is not None
            feat_w = []
            feat_b = []
            for sq, pc in b.piece_map().items():
                c_i = 0 if pc.color == chess.WHITE else 1
                p_i = PIECE_TO_IDX[pc.piece_type]
                feat_w.append(halfka_index(0, ksq_w, c_i, p_i, sq))
                feat_b.append(halfka_index(1, ksq_b, c_i, p_i, sq))

            st = calyx_regime_bucket_py(b)
            lc4_v = extract_lc4_looming_12_py(b)
            py_ev = eval_calyx13_numpy_exact(qnet, feat_w, feat_b, stm, st, lc4_feat=lc4_v)

            assert py_ev["stack"] == rr["stack"], f"stack mismatch on {fen}: {py_ev['stack']} vs {rr['stack']}"
            assert py_ev["active"] == rr["active"], f"active KC mismatch on {fen}: {py_ev['active']} vs {rr['active']}"
            assert py_ev["cp"] == rr["cp"], f"cp mismatch on {fen}: {py_ev['cp']} vs {rr['cp']}"
            wdl_err = float(np.max(np.abs(py_ev["wdl"] - np.array(rr["wdl"], dtype=np.float32))))
            assert wdl_err < 1e-5, f"WDL mismatch on {fen}: {wdl_err}"

            _, mirror = king_bucket(ksq_w if stm == 0 else ksq_b, stm)
            z = py_ev["z"]
            max_pol_err = 0.0
            for uci_s, rust_l in rr["policy"]:
                mv = chess.Move.from_uci(uci_s)
                pc = b.piece_at(mv.from_square)
                assert pc is not None
                p_i = PIECE_TO_IDX[pc.piece_type]
                fi = _policy_sq_py(stm, mirror, p_i, mv.from_square)
                ti = _policy_sq_py(stm, mirror, p_i, mv.to_square)
                py_l = float(
                    qnet["bfrom"][fi]
                    + qnet["bto"][ti]
                    + np.dot(z, qnet["zfrom"][fi])
                    + np.dot(z, qnet["zto"][ti])
                )
                max_pol_err = max(max_pol_err, abs(py_l - rust_l))
            assert max_pol_err < 1e-4, f"policy mismatch on {fen}: {max_pol_err}"
            print(
                f"  [PASS] stack={rr['stack']} active={rr['active']:4d} cp={rr['cp']:+5d} "
                f"wdl_err={wdl_err:.2e} pol_err={max_pol_err:.2e} | {fen[:36]}"
            )

    print("ALL 5 FENS BIT-EXACT PARITY PASSED (Python SACCALY1 == Pure-Rust AVX2 saccadion13)!")


if __name__ == "__main__":
    run_parity()
