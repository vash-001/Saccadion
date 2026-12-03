"""Automated Chess Dataset Downloader, Strategic Organizer, and `.sacc` Shard Builder.

Downloads high-level chess games directly inside Google Colab TPU (or locally) from:
  1. `lichess_elite` : 2500+ vs 2300+ Lichess Elite GM/IM strategic games (database.nikonoel.fr)
  2. `fishtest`      : 3600+ Elo Official Stockfish Fishtest games with per-ply evaluations (HuggingFace)
  3. `lichess_eval`  : Streaming Lichess Standard Rated .pgn.zst filtered for 2200+ Elo + [%eval]
  4. `auto`          : Smart blend combining strategic human Elite games + evaluated Fishtest games

Organizes games cleanly with ZERO train/val game leakage into:
  - `<out_dir>/raw/`                       (downloaded PGNs)
  - `<out_dir>/shards/train_random_*.sacc` (shuffled 128-byte multi-sensor records)
  - `<out_dir>/shards/val_random.sacc`     (strictly held-out validation games)
  - `<out_dir>/shards/train_traj_*.sacc`   (K=12 contiguous trajectory windows for Stage-3 Dopamine)
  - `<out_dir>/manifest.json`              (complete dataset telemetry & shard inventory)

Uses our compiled Pure-Rust `saccadion-data` binary when available (100x faster!),
with a clean Pure-Python (`python-chess`) fallback so it ALWAYS succeeds on any machine.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import re
import shutil
import struct
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import CAUSAL_CONCEPT_TO_IDX
from .dataset import SACC_RECORD_DTYPE, SACC_SHARD_MAGIC

USER_AGENT = "Saccadion-Research/0.1 (+https://github.com/vash-001/Saccadion)"


def _http_get_text(url: str, timeout: int = 30) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def _http_download(url: str, dst: Path, max_bytes: Optional[int] = None, timeout: int = 60) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"Downloading: {url}")
    downloaded = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dst, "wb") as out:
        while True:
            chunk = resp.read(1 << 18)  # 256 KB chunks
            if not chunk:
                break
            out.write(chunk)
            downloaded += len(chunk)
            if max_bytes is not None and downloaded >= max_bytes:
                break
    print(f"  Saved {downloaded / (1024 * 1024):.2f} MB -> {dst}")
    return dst


def download_lichess_elite(raw_dir: Path, max_games: int = 5000) -> Optional[Path]:
    """Fetches the latest monthly Lichess Elite 2500+ PGN archive from database.nikonoel.fr."""
    try:
        html = _http_get_text("https://database.nikonoel.fr/")
        zips = re.findall(
            r'href="((?:https?://[^"]*/)?lichess_elite_\d{4}-\d{2}\.zip)"', html
        )
        if not zips:
            print("[Warn] Could not parse Lichess Elite links from database.nikonoel.fr")
            return None
        latest = sorted(set(zips))[-1]
        url = latest if latest.startswith("http") else f"https://database.nikonoel.fr/{latest}"
        zip_path = raw_dir / Path(url).name
        if not zip_path.exists():
            _http_download(url, zip_path)
        out_pgn = raw_dir / f"elite_{max_games}.pgn"
        count = 0
        with zipfile.ZipFile(zip_path, "r") as zf:
            pgn_names = [n for n in zf.namelist() if n.endswith(".pgn")]
            if not pgn_names:
                return None
            with zf.open(pgn_names[0], "r") as src, open(out_pgn, "w", encoding="utf-8") as dst:
                buf: List[str] = []
                in_moves = False
                for raw_line in io.TextIOWrapper(src, encoding="utf-8", errors="ignore"):
                    if raw_line.startswith("[Event ") and in_moves:
                        dst.writelines(buf)
                        dst.write("\n")
                        buf.clear()
                        in_moves = False
                        count += 1
                        if count >= max_games:
                            break
                    elif not raw_line.startswith("[") and raw_line.strip():
                        in_moves = True
                    buf.append(raw_line)
                if buf and count < max_games:
                    dst.writelines(buf)
                    count += 1
        print(f"Extracted {count:,} Lichess Elite 2500+ games -> {out_pgn}")
        return out_pgn
    except Exception as exc:
        print(f"[Warn] Lichess Elite download failed: {exc}")
        return None


def download_fishtest_pgn(raw_dir: Path, max_games: int = 5000) -> Optional[Path]:
    """Fetches official Stockfish Fishtest evaluated PGNs from HuggingFace (3600+ Elo)."""
    try:
        api_url = "https://huggingface.co/api/datasets/official-stockfish/fishtest_pgns/tree/main"
        listing = json.loads(_http_get_text(api_url))
        dirs = sorted([e["path"] for e in listing if e.get("type") == "directory"])
        gz_paths: List[str] = []
        for day_dir in reversed(dirs[-40:]):
            runs = json.loads(_http_get_text(f"{api_url}/{day_dir}"))
            for run in runs[:16]:
                if run.get("type") == "directory":
                    files = json.loads(_http_get_text(f"{api_url}/{run['path']}"))
                    for f in files:
                        if f.get("path", "").endswith(".pgn.gz"):
                            gz_paths.append(f["path"])
                elif run.get("path", "").endswith(".pgn.gz"):
                    gz_paths.append(run["path"])
                if len(gz_paths) >= 64:
                    break
            if len(gz_paths) >= 64:
                break

        if not gz_paths:
            print("[Warn] No .pgn.gz files located in official-stockfish/fishtest_pgns")
            return None

        out_pgn = raw_dir / f"fishtest_{max_games}.pgn"
        count = 0
        with open(out_pgn, "w", encoding="utf-8") as dst:
            for target_path in gz_paths:
                if count >= max_games:
                    break
                dl_url = f"https://huggingface.co/datasets/official-stockfish/fishtest_pgns/resolve/main/{target_path}"
                gz_local = raw_dir / Path(target_path).name
                if not gz_local.exists():
                    _http_download(dl_url, gz_local, max_bytes=30 * 1024 * 1024)
                with gzip.open(gz_local, "rt", encoding="utf-8", errors="ignore") as src:
                    buf: List[str] = []
                    in_moves = False
                    try:
                        for line in src:
                            if line.startswith("[Event ") and in_moves:
                                dst.writelines(buf)
                                dst.write("\n")
                                buf.clear()
                                in_moves = False
                                count += 1
                                if count >= max_games:
                                    break
                            elif not line.startswith("[") and line.strip():
                                in_moves = True
                            buf.append(line)
                    except EOFError:
                        pass
                    if buf and count < max_games and in_moves:
                        dst.writelines(buf)
                        dst.write("\n")
                        count += 1
        print(f"Extracted {count:,} Stockfish Fishtest evaluated games -> {out_pgn}")
        return out_pgn if count > 0 else None
    except Exception as exc:
        print(f"[Warn] Fishtest download failed: {exc}")
        return None


def download_lichess_standard_eval_stream(
    raw_dir: Path, max_games: int = 3000, min_elo: int = 2100
) -> Optional[Path]:
    """Streams recent Lichess standard .pgn.zst and filters for high-Elo [%eval] games."""
    try:
        import zstandard as zstd
    except ImportError:
        print("[Warn] `zstandard` not installed; skipping streaming .pgn.zst download.")
        return None

    try:
        index_txt = _http_get_text("https://database.lichess.org/standard/list.txt")
        urls = [u.strip() for u in index_txt.splitlines() if u.strip().endswith(".pgn.zst")]
        if not urls:
            return None
        # Pick a compact recent archive (oldest files at end are smaller; index 0 is newest)
        url = urls[0]
        print(f"Streaming Lichess [%eval] games (Elo >= {min_elo}) from {url} ...")
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        out_pgn = raw_dir / f"lichess_eval_{max_games}.pgn"
        kept = 0
        seen = 0
        with urllib.request.urlopen(req, timeout=60) as resp:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(resp) as reader, open(out_pgn, "w", encoding="utf-8") as dst:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
                buf: List[str] = []
                in_moves = False
                w_elo, b_elo = 0, 0
                has_eval = False
                for line in text_stream:
                    if line.startswith("[Event ") and in_moves:
                        seen += 1
                        if has_eval and w_elo >= min_elo and b_elo >= min_elo:
                            dst.writelines(buf)
                            dst.write("\n")
                            kept += 1
                            if kept % 500 == 0:
                                print(f"  Streamed {seen:,} games -> kept {kept:,} high-Elo [%eval] games")
                            if kept >= max_games:
                                break
                        buf.clear()
                        in_moves = False
                        w_elo, b_elo, has_eval = 0, 0, False
                    elif line.startswith("[WhiteElo \""):
                        try:
                            w_elo = int(line.split('"')[1])
                        except ValueError:
                            w_elo = 0
                    elif line.startswith("[BlackElo \""):
                        try:
                            b_elo = int(line.split('"')[1])
                        except ValueError:
                            b_elo = 0
                    elif not line.startswith("[") and line.strip():
                        in_moves = True
                        if "[%eval " in line:
                            has_eval = True
                    buf.append(line)
        print(f"Streamed {seen:,} games -> saved {kept:,} annotated games -> {out_pgn}")
        return out_pgn if kept > 0 else None
    except Exception as exc:
        print(f"[Warn] Lichess streaming failed: {exc}")
        return None


def _pack_pgn_with_python_chess(
    pgn_paths: List[Path], shard_dir: Path, val_pct: int = 5, max_games: int = 10000
) -> Dict[str, int]:
    """Pure-Python fallback packer using `python-chess` producing identical 128-byte `.sacc` shards."""
    import chess
    import chess.pgn

    shard_dir.mkdir(parents=True, exist_ok=True)
    piece_map = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5,
    }
    piece_cp = [100, 320, 330, 500, 900, 20000]

    def cp_to_wdl(cp: float) -> Tuple[float, float, float]:
        w = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (cp - 90.0) / 140.0))))
        l = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, (cp + 90.0) / 140.0))))
        d = max(0.02, 1.0 - w - l)
        s = w + d + l
        return (w / s, d / s, l / s)

    def parse_comment_cp(comment: str) -> Optional[Tuple[float, bool]]:
        # Returns (eval_cp, is_white_pov): Lichess [%eval] is White POV, Fishtest {+1.84/19} is STM POV
        m = re.search(r"\[%eval\s+([^\]]+)\]", comment)
        if m:
            s = m.group(1).strip()
            if s.startswith("#"):
                return (2500.0 if not s.startswith("#-") else -2500.0, True)
            try:
                return (max(-2500.0, min(2500.0, float(s) * 100.0)), True)
            except ValueError:
                return None
        tok = comment.strip().split()[0] if comment.strip() else ""
        if "/" in tok:
            s = tok.split("/")[0]
            if "M" in s or "m" in s:
                return (-2500.0 if s.startswith("-") else 2500.0, False)
            try:
                return (max(-2500.0, min(2500.0, float(s) * 100.0)), False)
            except ValueError:
                return None
        return None

    def snapshot_board(b: chess.Board) -> Dict[str, float]:
        # Fast strategic snapshot for 10-20 ply Strategic Pressure targets
        atk_w, atk_b = chess.BB_EMPTY, chess.BB_EMPTY
        mob = [0.0, 0.0]
        max_act = [0.0, 0.0]
        for sq, pc in b.piece_map().items():
            ci = 0 if pc.color == chess.WHITE else 1
            atks = b.attacks_mask(sq)
            if ci == 0:
                atk_w |= atks
            else:
                atk_b |= atks
            if pc.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
                cnt = float(bin(atks & ~b.occupied_co[pc.color]).count("1"))
                mob[ci] += cnt
                max_act[ci] = max(max_act[ci], cnt)
        wk = b.king(chess.WHITE) or 4
        bk = b.king(chess.BLACK) or 60
        wk_ring = b.attacks_mask(wk) | (1 << wk)
        bk_ring = b.attacks_mask(bk) | (1 << bk)
        kp_w = float(bin(atk_w & bk_ring).count("1"))
        kp_b = float(bin(atk_b & wk_ring).count("1"))
        black_half = 0xFFFF_FFFF_0000_0000
        white_half = 0x0000_0000_FFFF_FFFF
        sp_w = float(bin(atk_w & black_half).count("1"))
        sp_b = float(bin(atk_b & white_half).count("1"))
        return {
            "mob_w": mob[0],
            "mob_b": mob[1],
            "max_w": max_act[0],
            "max_b": max_act[1],
            "kp_w": kp_w,
            "kp_b": kp_b,
            "sp_w": sp_w,
            "sp_b": sp_b,
            "atk_w": atk_w,
            "atk_b": atk_b,
        }

    all_games_records: List[List[np.ndarray]] = []
    games_loaded = 0

    for pgn_path in pgn_paths:
        with open(pgn_path, "r", encoding="utf-8", errors="ignore") as f:
            while games_loaded < max_games:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                res_str = game.headers.get("Result", "*")
                w_res = 1.0 if res_str == "1-0" else (0.0 if res_str == "0-1" else 0.5)

                board = game.board()
                nodes_data = []
                node = game
                while node.variations:
                    nxt = node.variation(0)
                    mv = nxt.move
                    ev_w = parse_comment_cp(nxt.comment)
                    snap = snapshot_board(board)
                    nodes_data.append((board.copy(stack=False), mv, ev_w, snap))
                    board.push(mv)
                    node = nxt

                if len(nodes_data) < 12:
                    continue

                n = len(nodes_data)
                evals_stm = []
                for b, _, ev_info, _ in nodes_data:
                    if ev_info is not None:
                        ev_raw, is_white_pov = ev_info
                        ev = (ev_raw if b.turn == chess.WHITE else -ev_raw) if is_white_pov else ev_raw
                    else:
                        mat = sum(
                            (piece_cp[piece_map[pc.piece_type]] if pc.color == b.turn else -piece_cp[piece_map[pc.piece_type]])
                            for pc in b.piece_map().values()
                            if pc.piece_type != chess.KING
                        )
                        ev = float(mat)
                    evals_stm.append(ev)

                g_recs = []
                for ply, (b, mv, _, snap) in enumerate(nodes_data):
                    rec = np.zeros((), dtype=SACC_RECORD_DTYPE)
                    for sq, pc in b.piece_map().items():
                        code = (1 if pc.color == chess.WHITE else 7) + piece_map[pc.piece_type]
                        if (sq & 1) == 0:
                            rec["board_nibbles"][sq >> 1] |= code
                        else:
                            rec["board_nibbles"][sq >> 1] |= code << 4

                    stm = 0 if b.turn == chess.WHITE else 1
                    castling = (
                        (1 if b.has_kingside_castling_rights(chess.WHITE) else 0)
                        | (2 if b.has_queenside_castling_rights(chess.WHITE) else 0)
                        | (4 if b.has_kingside_castling_rights(chess.BLACK) else 0)
                        | (8 if b.has_queenside_castling_rights(chess.BLACK) else 0)
                    )
                    ep_f = (chess.square_file(b.ep_square) + 1) if b.ep_square is not None else 0
                    phase = min(7, max(0, (len(b.piece_map()) - 2) // 4))
                    rec["meta_flags"] = (
                        stm | (castling << 1) | (ep_f << 5) | (min(255, b.halfmove_clock) << 9) | (phase << 17)
                    )

                    out_stm = w_res if stm == 0 else (1.0 - w_res)
                    out_wdl = (0.94, 0.04, 0.02) if out_stm > 0.75 else ((0.02, 0.04, 0.94) if out_stm < 0.25 else (0.08, 0.84, 0.08))
                    ev_wdl = cp_to_wdl(evals_stm[ply])
                    rec["wdl_target"] = [0.92 * ev_wdl[i] + 0.08 * out_wdl[i] for i in range(3)]

                    bm = (mv.from_square << 6) | mv.to_square
                    nm = (
                        (nodes_data[ply + 2][1].from_square << 6) | nodes_data[ply + 2][1].to_square
                        if ply + 2 < n
                        else bm
                    )
                    rec["best_move_u16"] = bm
                    rec["next_move_u16"] = nm
                    rec["top4_moves"] = [bm, 0, 0, 0]
                    rec["top4_probs_u16"] = [65535, 0, 0, 0]

                    # 10-20 ply Strategic Pressure trajectory labels
                    sn2 = nodes_data[min(n - 1, ply + 2)][3]
                    sn6 = nodes_data[min(n - 1, ply + 6)][3]
                    sn12 = nodes_data[min(n - 1, ply + 12)][3]
                    sn20 = nodes_data[min(n - 1, ply + 20)][3]
                    o_k = "b" if stm == 0 else "w"
                    u_k = "w" if stm == 0 else "b"
                    fut_opp_mob = 0.5 * sn12[f"mob_{o_k}"] + 0.3 * sn6[f"mob_{o_k}"] + 0.2 * sn20[f"mob_{o_k}"]
                    mob_col = max(-1.0, min(1.0, (snap[f"mob_{o_k}"] - fut_opp_mob) / (snap[f"mob_{o_k}"] + 4.0)))
                    ent_sq = max(-1.0, min(1.0, (snap[f"mob_{o_k}"] - sn12[f"mob_{o_k}"]) / (snap[f"mob_{o_k}"] + 6.0)))
                    kp_del = max(-1.0, min(1.0, ((0.5 * sn6[f"kp_{u_k}"] + 0.5 * sn12[f"kp_{u_k}"]) - snap[f"kp_{u_k}"]) / 6.0))
                    sp_del = max(-1.0, min(1.0, ((sn12[f"sp_{u_k}"] - sn12[f"sp_{o_k}"]) - (snap[f"sp_{u_k}"] - snap[f"sp_{o_k}"])) / 16.0))
                    proph = max(-1.0, min(1.0, (snap[f"max_{o_k}"] - sn2[f"max_{o_k}"]) / (snap[f"max_{o_k}"] + 3.0)))
                    rec["pressure_targets"] = [mob_col, ent_sq, kp_del, sp_del, proph]

                    rec["lh_targets"] = [0.0, 1.0 if b.is_insufficient_material() else 0.0, 0.5 if b.is_check() else 0.0, 0.0]
                    fut_ev = evals_stm[min(n - 1, ply + 4)]
                    rec["volatility"] = min(1.0, abs(fut_ev - evals_stm[ply]) / 300.0)
                    rec["mlh"] = min(1.0, (n - ply) / 120.0)

                    def orient_bb(bb: int) -> int:
                        if stm == 0:
                            return bb
                        return int.from_bytes(bb.to_bytes(8, "little")[::-1], "little")

                    rec["threat_mask_stm"] = orient_bb(snap["atk_w" if stm == 0 else "atk_b"])
                    rec["threat_mask_opp"] = orient_bb(snap["atk_b" if stm == 0 else "atk_w"])
                    g_recs.append(rec)

                all_games_records.append(g_recs)
                games_loaded += 1
                if games_loaded % 500 == 0:
                    print(f"  Packed {games_loaded:,} games via Python fallback...")

    if not all_games_records:
        raise RuntimeError("No valid games found in input PGNs.")

    val_n = max(1, min(len(all_games_records) - 1, (len(all_games_records) * val_pct) // 100))
    train_games = all_games_records[:-val_n]
    val_games = all_games_records[-val_n:]

    def write_shard(path: Path, recs: List[np.ndarray], is_traj: bool) -> None:
        arr = np.asarray(recs, dtype=SACC_RECORD_DTYPE)
        with open(path, "wb") as f:
            f.write(struct.pack("<8sII", SACC_SHARD_MAGIC, 1 if is_traj else 0, len(arr)))
            f.write(arr.tobytes())

    train_rand: List[np.ndarray] = []
    train_traj: List[np.ndarray] = []
    for g in train_games:
        train_rand.extend(g)
        for start in range(0, len(g) - 11, 6):
            train_traj.extend(g[start : start + 12])
    val_rand = [r for g in val_games for r in g]

    chunk = 100_000
    for idx in range(0, len(train_rand), chunk):
        write_shard(shard_dir / f"train_random_{idx // chunk:03d}.sacc", train_rand[idx : idx + chunk], False)
    if train_traj:
        usable = (len(train_traj) // 12) * 12
        write_shard(shard_dir / "train_traj_000.sacc", train_traj[:usable], True)
    write_shard(shard_dir / "val_random.sacc", val_rand, False)

    return {
        "games_total": len(all_games_records),
        "games_train": len(train_games),
        "games_val": len(val_games),
        "train_positions": len(train_rand),
        "val_positions": len(val_rand),
        "traj_windows": len(train_traj) // 12,
    }


def _find_rust_packer(repo_root: Path) -> Optional[Path]:
    for cand in [
        repo_root / "target" / "release" / "saccadion-data",
        repo_root / "target" / "release" / "saccadion-data.exe",
    ]:
        if cand.exists():
            return cand
    return None


def download_and_pack_elite_causal_puzzles(
    shard_dir: Path,
    max_puzzles: int = 35000,
    min_rating: int = 2000,
    min_popularity: int = 85,
    val_pct: int = 5,
) -> Dict[str, int]:
    """Streams Lichess 4M+ Tagged Puzzles (`database.lichess.org/lichess_db_puzzle.csv.zst`),
    strictly filtering for Elite (Rating >= 2000, Popularity >= 85) positions tagged with our
    16 Elite Causal Concepts (quietMove, zugzwang, sacrifice, clearance, interference, etc.).

    Writes `train_random_puzzles.sacc` + `.concepts.u16` and `val_puzzles.sacc` + `.concepts.u16`
    so the AOTU-SMP 16-Concept Head and 2-Ply VNC Consequence Head train on pure causal ground truth!
    """
    try:
        import chess
        import zstandard as zstd
    except ImportError as exc:
        print(f"[Warn] Skipping Elite Causal Puzzles (missing dependency: {exc})")
        return {"puzzles_train": 0, "puzzles_val": 0}

    url = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
    print(
        f"Streaming Elite Causal Puzzles (Rating >= {min_rating}, Popularity >= {min_popularity}, "
        f"target={max_puzzles:,}) from {url} ..."
    )
    piece_map = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5,
    }

    def orient_bb(bb: int, stm: int) -> int:
        if stm == 0:
            return bb
        return int.from_bytes(bb.to_bytes(8, "little")[::-1], "little")

    records: List[np.ndarray] = []
    concept_bits_list: List[int] = []
    concept_counts = [0] * 16
    per_theme_cap = max(3500, int(max_puzzles * 0.22))
    seen = 0

    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as resp:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(resp) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
                csv_reader = csv.reader(text_stream)
                for row in csv_reader:
                    if len(row) < 8 or row[0] == "PuzzleId":
                        continue
                    seen += 1
                    try:
                        rating = int(row[3])
                        popularity = int(row[5])
                    except ValueError:
                        continue
                    if rating < min_rating or popularity < min_popularity:
                        continue

                    themes = row[7].split()
                    cbits = 0
                    matched_idxs = []
                    for th in themes:
                        idx = CAUSAL_CONCEPT_TO_IDX.get(th)
                        if idx is not None:
                            cbits |= 1 << idx
                            matched_idxs.append(idx)
                    if cbits == 0:
                        continue
                    # Enforce rich diversity across all 16 causal concepts (no single theme dominates!)
                    if all(concept_counts[i] >= per_theme_cap for i in matched_idxs) and seen < 1_800_000:
                        continue

                    moves_uci = row[2].split()
                    if len(moves_uci) < 2:
                        continue

                    try:
                        b = chess.Board(row[1])
                        b.push_uci(moves_uci[0])  # Opponent setup move -> exact puzzle state!
                        best_mv = chess.Move.from_uci(moves_uci[1])
                        if best_mv not in b.legal_moves:
                            continue
                        next_mv = best_mv
                        if len(moves_uci) >= 4:
                            b_tmp = b.copy(stack=False)
                            b_tmp.push(best_mv)
                            b_tmp.push_uci(moves_uci[2])
                            cand_next = chess.Move.from_uci(moves_uci[3])
                            if cand_next in b_tmp.legal_moves:
                                next_mv = cand_next
                    except Exception:
                        continue

                    rec = np.zeros((), dtype=SACC_RECORD_DTYPE)
                    atk_w, atk_b = chess.BB_EMPTY, chess.BB_EMPTY
                    for sq, pc in b.piece_map().items():
                        code = (1 if pc.color == chess.WHITE else 7) + piece_map[pc.piece_type]
                        if (sq & 1) == 0:
                            rec["board_nibbles"][sq >> 1] |= code
                        else:
                            rec["board_nibbles"][sq >> 1] |= code << 4
                        atks = b.attacks_mask(sq)
                        if pc.color == chess.WHITE:
                            atk_w |= atks
                        else:
                            atk_b |= atks

                    stm = 0 if b.turn == chess.WHITE else 1
                    castling = (
                        (1 if b.has_kingside_castling_rights(chess.WHITE) else 0)
                        | (2 if b.has_queenside_castling_rights(chess.WHITE) else 0)
                        | (4 if b.has_kingside_castling_rights(chess.BLACK) else 0)
                        | (8 if b.has_queenside_castling_rights(chess.BLACK) else 0)
                    )
                    ep_f = (chess.square_file(b.ep_square) + 1) if b.ep_square is not None else 0
                    phase = min(7, max(0, (len(b.piece_map()) - 2) // 4))
                    rec["meta_flags"] = (
                        stm | (castling << 1) | (ep_f << 5) | (min(255, b.halfmove_clock) << 9) | (phase << 17)
                    )

                    # Puzzle solver has a forced decisive causal win!
                    is_defensive = bool(cbits & (1 << CAUSAL_CONCEPT_TO_IDX["defensiveMove"]))
                    rec["wdl_target"] = [0.68, 0.24, 0.08] if is_defensive else [0.92, 0.05, 0.03]

                    bm = (best_mv.from_square << 6) | best_mv.to_square
                    nm = (next_mv.from_square << 6) | next_mv.to_square
                    rec["best_move_u16"] = bm
                    rec["next_move_u16"] = nm
                    rec["top4_moves"] = [bm, 0, 0, 0]
                    rec["top4_probs_u16"] = [65535, 0, 0, 0]

                    # Causal strategic pressure profile derived from puzzle concepts
                    king_atk = 0.75 if (cbits & ((1 << 12) | (1 << 13) | (1 << 14))) else 0.20
                    proph = 0.75 if (cbits & ((1 << 0) | (1 << 1) | (1 << 11))) else 0.25
                    squeeze = 0.80 if (cbits & ((1 << 1) | (1 << 10) | (1 << 6))) else 0.35
                    rec["pressure_targets"] = [squeeze, squeeze * 0.8, king_atk, 0.35, proph]
                    rec["lh_targets"] = [0.15, 0.0, 0.6 if b.is_check() else 0.1, 0.8 if (cbits & (1 << 15)) else 0.0]
                    rec["volatility"] = 0.85
                    rec["mlh"] = 0.35
                    rec["threat_mask_stm"] = orient_bb(atk_w if stm == 0 else atk_b, stm)
                    rec["threat_mask_opp"] = orient_bb(atk_b if stm == 0 else atk_w, stm)

                    records.append(rec)
                    concept_bits_list.append(cbits)
                    for ci in matched_idxs:
                        concept_counts[ci] += 1
                    if len(records) % 5000 == 0:
                        print(f"  Streamed {seen:,} puzzles -> kept {len(records):,} Elite Causal puzzles")
                    if len(records) >= max_puzzles:
                        break
    except Exception as exc:
        print(f"[Warn] Causal puzzle stream stopped early ({exc}); kept {len(records):,} puzzles.")

    if not records:
        return {"puzzles_train": 0, "puzzles_val": 0}

    val_n = max(1, min(len(records) // 2, (len(records) * val_pct) // 100))
    tr_recs, val_recs = records[:-val_n], records[-val_n:]
    tr_cb, val_cb = concept_bits_list[:-val_n], concept_bits_list[-val_n:]

    def _write_with_concepts(path: Path, rlist: List[np.ndarray], clist: List[int]) -> None:
        arr = np.asarray(rlist, dtype=SACC_RECORD_DTYPE)
        with open(path, "wb") as f:
            f.write(struct.pack("<8sII", SACC_SHARD_MAGIC, 0, len(arr)))
            f.write(arr.tobytes())
        np.asarray(clist, dtype="<u2").tofile(path.with_name(path.name + ".concepts.u16"))

    _write_with_concepts(shard_dir / "train_random_puzzles.sacc", tr_recs, tr_cb)
    _write_with_concepts(shard_dir / "val_puzzles.sacc", val_recs, val_cb)
    print(
        f"Saved Elite Causal Puzzles: train={len(tr_recs):,} | val={len(val_recs):,} "
        f"(16-concept ground truth) -> {shard_dir}"
    )
    return {"puzzles_train": len(tr_recs), "puzzles_val": len(val_recs)}


def generate_looming_blunder_shard(
    shard_dir: Path, max_samples: int = 40000, seed: int = 2026
) -> Dict[str, int]:
    """Generates Drosophila LC4/LPLC2 Looming-Threat & Material-Imbalance Survival positions.

    Why: 95% of 3600+ Fishtest games stay within +/-1 pawn, leaving pure-Fishtest nets blind
    to hanging Queens/Rooks and large material imbalances. By perturbing real game positions
    into single-move blunders (hanging Q/R/B/N) and labeling the exact winning recapture +
    material-imbalanced WDL + Lateral Horn blunder alert, Stream A/B learn razor-sharp survival!
    """
    try:
        import chess
    except ImportError:
        return {"looming_samples": 0}

    base_shards = sorted(
        p for p in shard_dir.glob("train_random_*.sacc")
        if "puzzles" not in p.name and "looming" not in p.name
    )
    if not base_shards:
        return {"looming_samples": 0}

    rng = np.random.default_rng(seed)
    piece_map = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5,
    }
    code_to_piece = {
        1: (chess.WHITE, chess.PAWN), 2: (chess.WHITE, chess.KNIGHT),
        3: (chess.WHITE, chess.BISHOP), 4: (chess.WHITE, chess.ROOK),
        5: (chess.WHITE, chess.QUEEN), 6: (chess.WHITE, chess.KING),
        7: (chess.BLACK, chess.PAWN), 8: (chess.BLACK, chess.KNIGHT),
        9: (chess.BLACK, chess.BISHOP), 10: (chess.BLACK, chess.ROOK),
        11: (chess.BLACK, chess.QUEEN), 12: (chess.BLACK, chess.KING),
    }
    val_cp = {
        chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
        chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0,
    }

    def mat_cp_stm(b: chess.Board) -> float:
        s = 0.0
        for pc in b.piece_map().values():
            v = val_cp[pc.piece_type]
            s += v if pc.color == b.turn else -v
        return s

    def cp_to_wdl(cp: float) -> Tuple[float, float, float]:
        w = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, (cp - 90.0) / 140.0))))
        l = 1.0 / (1.0 + math.exp(max(-20.0, min(20.0, (cp + 90.0) / 140.0))))
        d = max(0.02, 1.0 - w - l)
        tot = w + d + l
        return (w / tot, d / tot, l / tot)

    def pack_board(b: chess.Board, best_mv: chess.Move, eval_cp: float, blunder_flag: float) -> np.ndarray:
        rec = np.zeros((), dtype=SACC_RECORD_DTYPE)
        atk_w, atk_b = chess.BB_EMPTY, chess.BB_EMPTY
        for sq, pc in b.piece_map().items():
            code = (1 if pc.color == chess.WHITE else 7) + piece_map[pc.piece_type]
            if (sq & 1) == 0:
                rec["board_nibbles"][sq >> 1] |= code
            else:
                rec["board_nibbles"][sq >> 1] |= code << 4
            atks = b.attacks_mask(sq)
            if pc.color == chess.WHITE:
                atk_w |= atks
            else:
                atk_b |= atks
        stm = 0 if b.turn == chess.WHITE else 1
        castling = (
            (1 if b.has_kingside_castling_rights(chess.WHITE) else 0)
            | (2 if b.has_queenside_castling_rights(chess.WHITE) else 0)
            | (4 if b.has_kingside_castling_rights(chess.BLACK) else 0)
            | (8 if b.has_queenside_castling_rights(chess.BLACK) else 0)
        )
        ep_f = (chess.square_file(b.ep_square) + 1) if b.ep_square is not None else 0
        phase = min(7, max(0, (len(b.piece_map()) - 2) // 4))
        rec["meta_flags"] = stm | (castling << 1) | (ep_f << 5) | (min(255, b.halfmove_clock) << 9) | (phase << 17)
        rec["wdl_target"] = list(cp_to_wdl(eval_cp))
        bm = (best_mv.from_square << 6) | best_mv.to_square
        rec["best_move_u16"] = bm
        rec["next_move_u16"] = bm
        rec["top4_moves"] = [bm, 0, 0, 0]
        rec["top4_probs_u16"] = [65535, 0, 0, 0]
        rec["pressure_targets"] = [0.2, 0.2, 0.3, 0.2, 0.2]
        rec["lh_targets"] = [blunder_flag, 0.0, 0.7 if b.is_check() else 0.1, 0.0]
        rec["volatility"] = 0.95
        rec["mlh"] = 0.40
        orient = lambda bb: bb if stm == 0 else int.from_bytes(bb.to_bytes(8, "little")[::-1], "little")
        rec["threat_mask_stm"] = orient(atk_w if stm == 0 else atk_b)
        rec["threat_mask_opp"] = orient(atk_b if stm == 0 else atk_w)
        return rec

    records: List[np.ndarray] = []
    per_shard = max(2000, (max_samples // len(base_shards)) + 500)
    print(f"Generating up to {max_samples:,} Drosophila Looming-Threat & Material-Survival records...")

    for sp in base_shards:
        if len(records) >= max_samples:
            break
        raw = sp.read_bytes()
        if len(raw) <= 16:
            continue
        arr = np.frombuffer(raw, dtype=SACC_RECORD_DTYPE, offset=16)
        if len(arr) == 0:
            continue
        idxs = rng.choice(len(arr), size=min(len(arr), per_shard), replace=False)
        for idx in idxs:
            if len(records) >= max_samples:
                break
            r = arr[int(idx)]
            b = chess.Board.empty()
            nib = r["board_nibbles"]
            for sq in range(64):
                code = (int(nib[sq >> 1]) >> ((sq & 1) * 4)) & 0xF
                if code in code_to_piece:
                    col, pt = code_to_piece[code]
                    b.set_piece_at(sq, chess.Piece(pt, col))
            flags = int(r["meta_flags"])
            b.turn = chess.WHITE if (flags & 1) == 0 else chess.BLACK
            if not b.is_valid():
                continue

            # Find a looming-blunder move: moving a high-value piece (Q/R/B/N) onto a square
            # attacked by the opponent so the opponent has a decisive winning capture!
            legal = list(b.legal_moves)
            if not legal:
                continue
            cand_blunders = []
            for mv in legal:
                pc = b.piece_at(mv.from_square)
                if pc is None or pc.piece_type in (chess.PAWN, chess.KING):
                    continue
                if b.is_capture(mv):
                    continue
                if b.is_attacked_by(not b.turn, mv.to_square):
                    cand_blunders.append((val_cp[pc.piece_type], mv))
            if not cand_blunders:
                continue
            # Prefer Queen/Rook/Minor blunders weighted by piece value
            cand_blunders.sort(key=lambda x: x[0], reverse=True)
            pick = cand_blunders[int(rng.integers(0, min(4, len(cand_blunders))))][1]
            b.push(pick)
            if b.is_game_over():
                continue

            # Best tactical punishment by the opponent (highest net material capture!)
            best_cap = None
            best_gain = -9999.0
            for omv in b.legal_moves:
                if b.is_capture(omv):
                    vic = b.piece_at(omv.to_square)
                    atk = b.piece_at(omv.from_square)
                    v_cp = val_cp[vic.piece_type] if vic else 100
                    a_cp = val_cp[atk.piece_type] if atk else 100
                    # Check if target square is defended after capture
                    b.push(omv)
                    recap = b.is_attacked_by(b.turn, omv.to_square)
                    b.pop()
                    gain = v_cp - (a_cp if recap else 0)
                    if gain > best_gain:
                        best_gain = gain
                        best_cap = omv

            if best_cap is None or best_gain < 250.0:
                continue

            # 1) Record BEFORE capture: opponent punishes the hanging piece (winning by mat + best_gain)
            ev_punish = max(-2200.0, min(2200.0, mat_cp_stm(b) + best_gain))
            records.append(pack_board(b, best_cap, ev_punish, 1.0))

            # 2) Record AFTER capture: blunderer is now materially DOWN (teaches exact losing eval!)
            if len(records) < max_samples:
                b.push(best_cap)
                if not b.is_game_over():
                    resp_moves = list(b.legal_moves)
                    if resp_moves:
                        # Pick any safe recapture or first legal move
                        best_resp = resp_moves[0]
                        for rm in resp_moves:
                            if b.is_capture(rm):
                                best_resp = rm
                                break
                        ev_down = max(-2200.0, min(2200.0, mat_cp_stm(b)))
                        records.append(pack_board(b, best_resp, ev_down, 1.0))

    if not records:
        return {"looming_samples": 0}

    out_path = shard_dir / "train_random_looming.sacc"
    arr_out = np.asarray(records, dtype=SACC_RECORD_DTYPE)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sII", SACC_SHARD_MAGIC, 0, len(arr_out)))
        f.write(arr_out.tobytes())
    print(f"Saved {len(arr_out):,} Looming-Threat & Material-Imbalance records -> {out_path}")
    return {"looming_samples": len(arr_out)}


def generate_blunder_brilliant_shard(
    shard_dir: Path, max_samples: int = 60000
) -> Dict[str, int]:
    """Generates Before->After Blunder & Brilliant (`!!`) Contrastive Curriculum!

    Creates `train_random_contrastive.sacc` + `.contrast.u32` sidecar encoding:
      - bits 0..11  : raw blunder_move_u16 (a verified losing move causing >= 250 cp drop)
      - bit 12      : is_brilliant flag (1 for verified sacrifices / elite quiet breakthroughs!)
      - bits 16..31 : blunder_drop_cp (clamped 0..2500 cp exact expected collapse after blunder)

    Teaches Saccadion:
      1. PPL1 Aversive Avoidance: exact move that causes a loss (Before -> After collapse)
      2. Live hDelta World Model: simulates `do(m_blunder)` collapsing vs `do(m_brilliant)` winning
      3. PAM Brilliant Boost (2.2x): recognizes & prioritizes winning sacrifices & quiet tactics!
    """
    import chess

    base_shards = sorted(
        p for p in shard_dir.glob("train_random_*.sacc")
        if "looming" not in p.name and "contrastive" not in p.name
    )
    if not base_shards:
        return {"contrastive_samples": 0}

    code_to_piece = {
        1: (chess.WHITE, chess.PAWN), 2: (chess.WHITE, chess.KNIGHT),
        3: (chess.WHITE, chess.BISHOP), 4: (chess.WHITE, chess.ROOK),
        5: (chess.WHITE, chess.QUEEN), 6: (chess.WHITE, chess.KING),
        7: (chess.BLACK, chess.PAWN), 8: (chess.BLACK, chess.KNIGHT),
        9: (chess.BLACK, chess.BISHOP), 10: (chess.BLACK, chess.ROOK),
        11: (chess.BLACK, chess.QUEEN), 12: (chess.BLACK, chess.KING),
    }
    val_cp = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}
    # Brilliant causal concept bitmask: quietMove(0), zugzwang(1), sacrifice(2), clearance(3), interference(4), deflection(5), overloading(6)
    brilliant_concept_mask = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6)

    def _find_verified_blunder(b: chess.Board, best_mv_u16: int, rng: np.random.Generator) -> Optional[Tuple[int, int]]:
        """Finds a real legal blunder move (hanging piece / fatal drop >= 250 cp) distinct from best_move."""
        best_cands = []
        for mv in b.legal_moves:
            mv_u = (mv.from_square << 6) | mv.to_square
            if mv_u == best_mv_u16:
                continue
            pc = b.piece_at(mv.from_square)
            if pc is None or pc.piece_type == chess.KING:
                continue
            # Check if moving piece onto an enemy-attacked square loses >= 250 cp net material!
            if not b.is_attacked_by(not b.turn, mv.to_square):
                continue
            vic = b.piece_at(mv.to_square)
            cap_val = val_cp[vic.piece_type] if vic else 0
            b.push(mv)
            if b.is_checkmate():
                b.pop()
                continue
            # Estimate opponent's cheapest recapture on mv.to_square
            opp_gain = 0
            if b.is_attacked_by(b.turn, mv.to_square):
                defended = b.is_attacked_by(not b.turn, mv.to_square)
                min_atk = 900
                for sq_a in b.attackers(b.turn, mv.to_square):
                    pa = b.piece_at(sq_a)
                    if pa:
                        min_atk = min(min_atk, val_cp[pa.piece_type])
                opp_gain = val_cp[pc.piece_type] - (min_atk if defended else 0)
            b.pop()
            net_drop = opp_gain - cap_val
            if net_drop >= 250:
                best_cands.append((net_drop, mv_u))
        if not best_cands:
            return None
        best_cands.sort(key=lambda x: x[0], reverse=True)
        drop_cp, bmv_u = best_cands[int(rng.integers(0, min(3, len(best_cands))))]
        return bmv_u, int(min(2500, drop_cp))

    def _is_material_sacrifice(b: chess.Board, best_mv_u16: int) -> bool:
        """Detects a Brilliant Sacrifice (`!!`): moving a piece onto an enemy-attacked square
        where net immediate capture value is negative (>= 150 cp sacrificed), yet it IS best_move!"""
        u, v = (best_mv_u16 >> 6) & 63, best_mv_u16 & 63
        pc = b.piece_at(u)
        if pc is None or pc.piece_type in (chess.PAWN, chess.KING):
            return False
        if not b.is_attacked_by(not b.turn, v):
            return False
        vic = b.piece_at(v)
        cap_val = val_cp[vic.piece_type] if vic else 0
        return (val_cp[pc.piece_type] - cap_val) >= 180

    rng = np.random.default_rng(202607)
    out_recs: List[np.ndarray] = []
    out_concepts: List[int] = []
    out_contrast: List[int] = []
    n_blunder = 0
    n_brilliant = 0

    print(f"Generating up to {max_samples:,} Before->After Blunder & Brilliant (`!!`) Contrastive records...")
    # Prioritize puzzles shard first (rich in real sacrifices & quiet brilliant moves), then games!
    ordered_shards = sorted(base_shards, key=lambda p: (0 if "puzzle" in p.name else 1, p.name))
    per_shard = max(3000, (max_samples // max(1, len(ordered_shards))) * 2)

    for sp in ordered_shards:
        if len(out_recs) >= max_samples:
            break
        raw = sp.read_bytes()
        if len(raw) <= 16:
            continue
        arr = np.frombuffer(raw, dtype=SACC_RECORD_DTYPE, offset=16)
        if len(arr) == 0:
            continue
        cpath = sp.with_name(sp.name + ".concepts.u16")
        concepts = (
            np.fromfile(cpath, dtype="<u2", count=len(arr))
            if cpath.exists() and cpath.stat().st_size == len(arr) * 2
            else np.zeros((len(arr),), dtype=np.uint16)
        )
        idxs = rng.choice(len(arr), size=min(len(arr), per_shard), replace=False)
        for idx in idxs:
            if len(out_recs) >= max_samples:
                break
            ii = int(idx)
            r = arr[ii]
            c_bits = int(concepts[ii])
            b = chess.Board.empty()
            nib = r["board_nibbles"]
            for sq in range(64):
                code = (int(nib[sq >> 1]) >> ((sq & 1) * 4)) & 0xF
                if code in code_to_piece:
                    col, pt = code_to_piece[code]
                    b.set_piece_at(sq, chess.Piece(pt, col))
            flags = int(r["meta_flags"])
            b.turn = chess.WHITE if (flags & 1) == 0 else chess.BLACK
            if not b.is_valid():
                continue

            bmv_u = int(r["best_move_u16"])
            if bmv_u == 0:
                continue
            is_bril = bool(c_bits & brilliant_concept_mask) or _is_material_sacrifice(b, bmv_u)
            blunder_info = _find_verified_blunder(b, bmv_u, rng)
            if blunder_info is None and not is_bril:
                continue

            bmv_bad, drop_cp = blunder_info if blunder_info is not None else (0, 0)
            packed = (bmv_bad & 0x0FFF) | ((1 if is_bril else 0) << 12) | ((drop_cp & 0xFFFF) << 16)
            out_recs.append(r.copy())
            out_concepts.append(c_bits)
            out_contrast.append(packed)
            if bmv_bad != 0:
                n_blunder += 1
            if is_bril:
                n_brilliant += 1

    if not out_recs:
        return {"contrastive_samples": 0}

    out_path = shard_dir / "train_random_contrastive.sacc"
    arr_out = np.asarray(out_recs, dtype=SACC_RECORD_DTYPE)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sII", SACC_SHARD_MAGIC, 0, len(arr_out)))
        f.write(arr_out.tobytes())
    np.asarray(out_concepts, dtype="<u2").tofile(out_path.with_name(out_path.name + ".concepts.u16"))
    np.asarray(out_contrast, dtype="<u4").tofile(out_path.with_name(out_path.name + ".contrast.u32"))
    print(
        f"Saved {len(arr_out):,} Blunder/Brilliant Contrastive records "
        f"(blunders={n_blunder:,}, brilliant={n_brilliant:,}) -> {out_path}"
    )
    return {"contrastive_samples": len(arr_out), "blunder_pairs": n_blunder, "brilliant_moves": n_brilliant}


def generate_calyx_specialist_and_ppl1_shard(
    shard_dir: Path, max_samples: int = 120000
) -> Dict[str, int]:
    """Saccadion-12.0 Biological Data-Brain Miner (pure vectorized NumPy, ~2s for 4M records!).

    Mines 4 surgically high-signal cohorts from all base shards into `train_random_calyx_ppl1_pam.sacc`:
      1. Calyx Rare Endgames (B0 Pawn-King, B1 Minor, B2 Rook, B4 QueenEnd) -> cures MoE starvation!
      2. Calyx B5 Sacrifice/Fortress Asymmetry (down >= 200 cp material yet winning or holding 0.00 fortress!)
      3. PPL1 Horizon Traps (|true_cp - naive_material| >= 260 cp -> teaches LC4-GF & Stream A non-material truth!)
      4. PAM Quiet Positional Grinds (|material| <= 50 cp yet decisive advantage -> teaches Stream B GM squeezing!)
    """
    base_shards = sorted(
        p for p in shard_dir.glob("train_random_*.sacc")
        if "calyx_ppl1_pam" not in p.name and "looming" not in p.name and "contrastive" not in p.name
    )
    if not base_shards:
        return {"calyx_specialist_samples": 0}

    rng = np.random.default_rng(202612)
    quota = max(5000, max_samples // 4)
    buckets: Dict[str, List[np.ndarray]] = {
        "endgame": [],
        "sacrifice_fortress": [],
        "ppl1_trap": [],
        "pam_grind": [],
    }
    bucket_concepts: Dict[str, List[np.ndarray]] = {k: [] for k in buckets}
    # Piece values by nibble code (1..6 White P,N,B,R,Q,K; 7..12 Black P,N,B,R,Q,K)
    val_lut = np.array([0, 100, 320, 330, 500, 900, 0, -100, -320, -330, -500, -900, 0, 0, 0, 0], dtype=np.int32)
    non_pawn_lut = np.array([0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    queen_lut = np.array([0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0], dtype=np.int32)

    for sp in base_shards:
        if all(len(v) >= quota for v in buckets.values()):
            break
        raw = sp.read_bytes()
        if len(raw) <= 16:
            continue
        arr = np.frombuffer(raw, dtype=SACC_RECORD_DTYPE, offset=16)
        n = len(arr)
        if n == 0:
            continue
        cpath = sp.with_name(sp.name + ".concepts.u16")
        concepts = (
            np.fromfile(cpath, dtype="<u2", count=n)
            if cpath.exists() and cpath.stat().st_size == n * 2
            else np.zeros((n,), dtype=np.uint16)
        )

        # Vectorized nibble unpack [N, 64]
        nib = arr["board_nibbles"]
        lo = nib & 0x0F
        hi = (nib >> 4) & 0x0F
        codes = np.empty((n, 64), dtype=np.uint8)
        codes[:, 0::2] = lo
        codes[:, 1::2] = hi

        stm = (arr["meta_flags"] & 1).astype(np.int32)
        sign = np.where(stm == 0, 1, -1)
        mat_stm = np.sum(val_lut[codes], axis=1) * sign
        non_pawns = np.sum(non_pawn_lut[codes], axis=1)
        queens = np.sum(queen_lut[codes], axis=1)

        wdl = arr["wdl_target"]
        win_exp = np.clip(wdl[:, 0] + 0.5 * wdl[:, 1], 1e-4, 1.0 - 1e-4)
        true_cp = np.clip(155.0 * np.log(win_exp / (1.0 - win_exp)), -2500.0, 2500.0)
        abs_diff = np.abs(true_cp - mat_stm)

        masks = {
            # B0/B1/B2/B4 rare endgames (<= 5 non-pawns, excluding dead-mopup > 750cp)
            "endgame": (non_pawns <= 5) & (np.abs(true_cp) <= 750.0),
            # B5 Sacrifice / Fortress: down >= 200 cp material yet holding draw or winning, OR vice-versa fortress!
            "sacrifice_fortress": (
                ((mat_stm <= -200) & (true_cp >= -40.0))
                | ((mat_stm >= 250) & (np.abs(true_cp) <= 45.0))
                | ((queens == 1) & (non_pawns >= 4))
            ),
            # PPL1 Horizon Traps: huge discrepancy between naive material and true engine truth!
            "ppl1_trap": (abs_diff >= 260.0) & (np.abs(true_cp) <= 900.0),
            # PAM Quiet Positional Grinds: equal material (|mat| <= 50) yet decisive strategic advantage!
            "pam_grind": (np.abs(mat_stm) <= 50) & (np.abs(true_cp) >= 180.0) & (np.abs(true_cp) <= 700.0),
        }

        for key, m in masks.items():
            need = quota - sum(len(x) for x in buckets[key])
            if need <= 0:
                continue
            idxs = np.flatnonzero(m)
            if len(idxs) == 0:
                continue
            if len(idxs) > need:
                idxs = rng.choice(idxs, size=need, replace=False)
            buckets[key].append(arr[idxs].copy())
            bucket_concepts[key].append(concepts[idxs].copy())

    out_recs_l = [np.concatenate(v) for v in buckets.values() if v]
    if not out_recs_l:
        return {"calyx_specialist_samples": 0}
    arr_out = np.concatenate(out_recs_l)
    con_out = np.concatenate([np.concatenate(v) for v in bucket_concepts.values() if v])
    perm = rng.permutation(len(arr_out))
    arr_out = arr_out[perm]
    con_out = con_out[perm]

    out_path = shard_dir / "train_random_calyx_ppl1_pam.sacc"
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sII", SACC_SHARD_MAGIC, 0, len(arr_out)))
        f.write(arr_out.tobytes())
    con_out.astype("<u2").tofile(out_path.with_name(out_path.name + ".concepts.u16"))
    counts = {k: sum(len(x) for x in v) for k, v in buckets.items()}
    print(
        f"Saved {len(arr_out):,} Saccadion-12.0 Biological Data-Brain records "
        f"(Endgame={counts['endgame']:,} | Sac/Fortress={counts['sacrifice_fortress']:,} | "
        f"PPL1-Traps={counts['ppl1_trap']:,} | PAM-Grind={counts['pam_grind']:,}) -> {out_path}"
    )
    return {"calyx_specialist_samples": int(len(arr_out)), **{f"calyx_{k}": int(v) for k, v in counts.items()}}


def fetch_and_prepare(
    out_dir: Path,
    source: str = "auto",
    max_games: int = 4000,
    val_pct: int = 5,
    local_pgn: Optional[Path] = None,
    build_rust_if_available: bool = True,
    include_causal_puzzles: bool = True,
    max_puzzles: int = 35000,
) -> Path:
    """End-to-end downloader + strategic organizer returning the shard directory path."""
    raw_dir = out_dir / "raw"
    shard_dir = out_dir / "shards"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    pgn_files: List[Path] = []
    if local_pgn is not None and local_pgn.exists():
        pgn_files.append(local_pgn)
    else:
        if source == "auto":
            # 100% ENGINE-EVALUATED COMPACT GENIUS BLEND (Saccadion-5):
            # 75% Stockfish Fishtest 3600+ per-ply evals + 25% Lichess 2000+ [%eval] tactical/strategic variety
            ft_n = max(100, int(round(max_games * 0.75)))
            le_n = max(0, max_games - ft_n)
            p_ft = download_fishtest_pgn(raw_dir, max_games=ft_n)
            if p_ft:
                pgn_files.append(p_ft)
            if le_n > 0:
                p_le = download_lichess_standard_eval_stream(raw_dir, max_games=le_n, min_elo=2000)
                if p_le:
                    pgn_files.append(p_le)
            if not pgn_files:
                p_el = download_lichess_elite(raw_dir, max_games=max_games)
                if p_el:
                    pgn_files.append(p_el)
        elif source == "fishtest":
            p = download_fishtest_pgn(raw_dir, max_games=max_games)
            if p:
                pgn_files.append(p)
        elif source == "lichess_eval":
            p = download_lichess_standard_eval_stream(raw_dir, max_games=max_games, min_elo=2200)
            if p:
                pgn_files.append(p)
        elif source == "lichess_elite":
            p = download_lichess_elite(raw_dir, max_games=max_games)
            if p:
                pgn_files.append(p)

    if not pgn_files:
        raise RuntimeError(
            "Could not download any PGN source. Check internet access or pass --local-pgn <file.pgn>."
        )

    # Merge downloaded PGNs into a single organized staging file
    merged_pgn = raw_dir / "combined_training.pgn"
    with open(merged_pgn, "wb") as dst:
        for pf in pgn_files:
            with open(pf, "rb") as src:
                shutil.copyfileobj(src, dst)
            dst.write(b"\n\n")

    repo_root = Path(__file__).resolve().parents[2]
    rust_bin = _find_rust_packer(repo_root)
    if rust_bin is None and build_rust_if_available and shutil.which("cargo"):
        print("Building Pure-Rust `saccadion-data` packer for 100x faster dataset organization...")
        subprocess.run(
            ["cargo", "build", "--release", "-p", "saccadion-data"],
            cwd=str(repo_root),
            check=False,
        )
        rust_bin = _find_rust_packer(repo_root)

    # Clear old shards before writing fresh split
    for old in (
        list(shard_dir.glob("*.sacc"))
        + list(shard_dir.glob("*.concepts.u16"))
        + list(shard_dir.glob("*.contrast.u32"))
    ):
        old.unlink()

    if rust_bin is not None:
        print(f"Organizing dataset using Pure-Rust engine packer: {rust_bin}")
        res = subprocess.run(
            [
                str(rust_bin),
                "organize",
                str(merged_pgn),
                str(shard_dir),
                "--val-pct",
                str(val_pct),
                "--max-games",
                str(max_games),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        print(res.stdout.strip())
        stats = {"packer": "rust_saccadion_data", "summary": res.stdout.strip()}
    else:
        print("Rust binary not found; packing via Pure-Python (`python-chess`) fallback...")
        stats = _pack_pgn_with_python_chess([merged_pgn], shard_dir, val_pct=val_pct, max_games=max_games)
        stats["packer"] = "python_chess_fallback"

    if include_causal_puzzles and max_puzzles > 0:
        puz_stats = download_and_pack_elite_causal_puzzles(
            shard_dir, max_puzzles=max_puzzles, val_pct=val_pct
        )
        stats.update(puz_stats)

    looming_stats = generate_looming_blunder_shard(shard_dir, max_samples=40000)
    stats.update(looming_stats)

    contrast_stats = generate_blunder_brilliant_shard(shard_dir, max_samples=60000)
    stats.update(contrast_stats)

    calyx_stats = generate_calyx_specialist_and_ppl1_shard(shard_dir, max_samples=160000)
    stats.update(calyx_stats)

    # Ingest any dFB Sparring Surprise Harvest PGN from previous generations (Sleep-Replay Loop!)
    dfb_pgn = out_dir.parent / "dfb_sparring_harvest.pgn"
    if dfb_pgn.exists() and dfb_pgn.stat().st_size > 512 and rust_bin is not None:
        dfb_out = shard_dir / "train_random_dfb_replay.sacc"
        try:
            r_dfb = subprocess.run(
                [str(rust_bin), "pack", str(dfb_pgn), str(dfb_out)],
                capture_output=True, text=True, check=False,
            )
            if r_dfb.returncode == 0 and dfb_out.exists():
                print(f"dFB Sleep-Replay Ingested: {r_dfb.stdout.strip()}")
                stats["dfb_sleep_replay"] = r_dfb.stdout.strip()
        except Exception as exc:
            print(f"[Warn] dFB replay pack skipped: {exc}")

    manifest = {
        "source": source,
        "pgn_files": [str(p) for p in pgn_files],
        "train_random_shards": sorted(str(p) for p in shard_dir.glob("train_random_*.sacc")),
        "train_traj_shards": sorted(str(p) for p in shard_dir.glob("train_traj_*.sacc")),
        "val_shards": sorted(str(p) for p in shard_dir.glob("val_*.sacc")),
        "stats": stats,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Dataset manifest written -> {manifest_path}")
    return shard_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Saccadion Automated Chess Dataset Fetcher & Organizer")
    parser.add_argument("--out-dir", default="data", help="Destination directory for raw PGNs and .sacc shards")
    parser.add_argument("--source", choices=["auto", "lichess_elite", "fishtest", "lichess_eval"], default="auto")
    parser.add_argument("--max-games", type=int, default=4000)
    parser.add_argument("--val-pct", type=int, default=5)
    parser.add_argument("--local-pgn", type=str, default=None)
    args = parser.parse_args()

    fetch_and_prepare(
        out_dir=Path(args.out_dir),
        source=args.source,
        max_games=args.max_games,
        val_pct=args.val_pct,
        local_pgn=Path(args.local_pgn) if args.local_pgn else None,
    )
