"""One-Paste Google Colab Free TPU Launcher for Saccadion 13 "One Calyx" (`SACCALY1`).

Copy-paste into a single Google Colab TPU code cell, or run:
    %run /content/Saccadion/training/colab_calyx13.py

What it does automatically:
  1. Mounts Google Drive & clones/updates Saccadion.
  2. Compiles Pure-Rust `saccadion-data` (64-byte `SC13PACK`) + `saccadion13` (AVX2 One-Calyx UCI) and caches on Drive.
  3. Streams Lichess CC0 Deep Eval (Depth 20-60+) + Stockfish Fishtest DFRC/UHO into compact 64-byte `SC13PACK` shards
     (< 500 MB RAM even for 10M-50M positions!).
  4. Runs JAX/TPU `Calyx13` training with Muon + AdamW, Calyx-8 x PPL1/PAM weighting, APL ~9% sparsity annealing,
     STE-QAT tail, bit-exact `SACCALY1` export, and live Multi-Engine CPU Arena (`saccadion13`).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

# ======================== SACCADION 16.0 STAGE-3 CONFIGURATION ========================
REPO_URL = "https://github.com/vash-001/Saccadion.git"
CALYX_TIER = "apex30m"           # "pro" (13.2M) | "apex" (19.8M) | "apex30m" (~27.8M Stockfish-scale!)
LICHESS_DEEP_POS = 16_000_000    # Reuses cached 19.68M dataset on Drive in 0.0 seconds!
FISHTEST_GAMES = 30_000
VAL_POSITIONS = 150_000
EPOCHS = 6                       # Gen 0: 6 epochs x 19.68M = 118M pos-views (last 3 epochs STE-QAT!)
BATCH_SIZE = 1024
LR_MUON = 3.0e-3
LR_ADAMW = 1.2e-3
APL_TARGET = 0.085               # 8.5% active KCs (ultra-fast AVX2 + deep sparsity!)
SELFPLAY_GENERATIONS = 2         # Stage 3: Autonomous Pure-Rust 24-Thread Self-Play Evolution (Gen 1..2)!
SELFPLAY_GAMES_PER_GEN = 1200    # 1,200 sharp Mikhail-Tal games (~100k Hard-Negative Top-3 Policy pos/gen!)
SELFPLAY_NODES = 5000            # 5,000 nodes/move (~Depth 10-12 tactical self-play on 24 cores!)
ENABLE_CPU_ARENA = True          # Live Multi-Engine Zero-Glitch Arena (Stockfish, Berserk, Weiss, FairySF)
ARENA_MOVETIME_MS = int(os.environ.get("SACC_ARENA_MS", "500"))  # Deeper tournament Arena matches (500ms/move!)
USE_GOOGLE_DRIVE = True
# ======================================================================================


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _ensure_calyx13_binaries(work_root: Path, drive_bin_dir: Path) -> Path:
    target_rel = work_root / "target" / "release"
    target_rel.mkdir(parents=True, exist_ok=True)
    bins = ["saccadion-data", "saccadion13"]
    if drive_bin_dir.exists() and all((drive_bin_dir / b).exists() for b in bins):
        for b in bins:
            dst = target_rel / b
            shutil.copy2(drive_bin_dir / b, dst)
            os.chmod(dst, 0o755)
        print(f"Restored cached Saccadion-13 Pure-Rust binaries from {drive_bin_dir}")
        return target_rel / "saccadion-data"

    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    if not Path(cargo).exists():
        print("Installing minimal Rust toolchain...")
        subprocess.run(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
            shell=True,
            check=True,
        )
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.cargo' / 'bin'}:{env.get('PATH', '')}"
    env["RUSTFLAGS"] = "-C target-cpu=native"
    print("Building Pure-Rust `saccadion-data` + `saccadion13` (AVX2 One-Calyx) in --release...")
    subprocess.run(
        [cargo, "build", "--release", "-p", "saccadion-data", "--bin", "saccadion-data"],
        cwd=str(work_root), env=env, check=True,
    )
    subprocess.run(
        [cargo, "build", "--release", "-p", "saccadion-uci", "--bin", "saccadion13"],
        cwd=str(work_root), env=env, check=True,
    )
    drive_bin_dir.mkdir(parents=True, exist_ok=True)
    for b in bins:
        src = target_rel / b
        if src.exists():
            shutil.copy2(src, drive_bin_dir / b)
    print(f"Cached Saccadion-13 binaries -> {drive_bin_dir}")
    return target_rel / "saccadion-data"


def main() -> None:
    in_colab = "google.colab" in sys.modules or Path("/content").exists()
    work_root = Path("/content/Saccadion") if in_colab else Path.cwd()

    if in_colab and USE_GOOGLE_DRIVE:
        if not Path("/content/drive/MyDrive").exists():
            from google.colab import drive
            drive.mount("/content/drive")
        persist_root = Path("/content/drive/MyDrive/Saccadion_TPU")
    else:
        persist_root = work_root / "tpu_runs"
    persist_root.mkdir(parents=True, exist_ok=True)

    if in_colab:
        if not work_root.exists():
            _run(["git", "clone", REPO_URL, str(work_root)])
        else:
            _run(["git", "pull", "--ff-only"], cwd=work_root)
        _run([sys.executable, "-m", "pip", "install", "-q", "optax", "python-chess", "zstandard"])
        subprocess.run(["apt-get", "install", "-y", "-qq", "zstd"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Auto-detect T4 GPU / CUDA vs TPU so T4 never OOMs and gets deeper Arena thinking time!
    eff_batch = int(os.environ.get("SACC_BATCH_SIZE", str(BATCH_SIZE)))
    eff_arena_ms = ARENA_MOVETIME_MS
    try:
        import jax
        backend = jax.default_backend().lower()
        if backend == "gpu":
            eff_batch = min(eff_batch, 512)
            eff_arena_ms = max(eff_arena_ms, 600)
            print(f"[Hardware] Detected {backend.upper()} (T4/CUDA) -> batch={eff_batch}, arena_movetime={eff_arena_ms}ms")
        else:
            print(f"[Hardware] Detected {backend.upper()} -> batch={eff_batch}, arena_movetime={eff_arena_ms}ms")
    except Exception:
        pass

    packer = _ensure_calyx13_binaries(work_root, persist_root / "bin_calyx16_v2")
    sacc13_bin = work_root / "target" / "release" / "saccadion13"

    train_pkg_root = str(work_root / "training")
    if train_pkg_root not in sys.path:
        sys.path.insert(0, train_pkg_root)
    for m in list(sys.modules):
        if m == "saccadion_tpu" or m.startswith("saccadion_tpu."):
            del sys.modules[m]

    from saccadion_tpu.calyx13 import Calyx13Config
    from saccadion_tpu.train_calyx13 import prepare_calyx13_dataset, train_calyx13

    cfg = {
        "tiny": Calyx13Config.tiny,
        "pro": Calyx13Config.pro,
        "apex": Calyx13Config.apex,
        "apex30m": Calyx13Config.apex30m,
    }[CALYX_TIER]()
    data_dir = persist_root / "data_calyx13_stage2_20m"
    train_sc13, val_sc13 = prepare_calyx13_dataset(
        out_dir=data_dir,
        rust_packer=packer,
        lichess_positions=LICHESS_DEEP_POS,
        fishtest_games=FISHTEST_GAMES,
        val_positions=VAL_POSITIONS,
    )

    ckpt_dir = persist_root / f"checkpoints_calyx16_{CALYX_TIER}"
    export_dir = persist_root / f"exports_calyx16_{CALYX_TIER}"
    train_calyx13(
        cfg=cfg,
        train_sc13=train_sc13,
        val_sc13=val_sc13,
        ckpt_dir=ckpt_dir,
        export_dir=export_dir,
        epochs=EPOCHS,
        batch_size=eff_batch,
        lr_muon=LR_MUON,
        lr_adamw=LR_ADAMW,
        apl_target=APL_TARGET,
        enable_cpu_arena=ENABLE_CPU_ARENA,
        arena_movetime_ms=eff_arena_ms,
    )

    # Stage 3: Autonomous Pure-Rust 24-Thread Self-Play Evolution Loop (Gen 1 -> Gen N)!
    best_net = export_dir / "saccadion13_best.saccnet"
    local_work = Path("/tmp/sacc16_sp") if Path("/tmp").exists() else (data_dir / "_sp")
    local_work.mkdir(parents=True, exist_ok=True)
    for gen in range(1, SELFPLAY_GENERATIONS + 1):
        if not best_net.exists() or not sacc13_bin.exists():
            break
        sp_shard = data_dir / f"selfplay_gen{gen}.sc13"
        print(f"\n================ STAGE 3 SELF-PLAY GENERATION {gen}/{SELFPLAY_GENERATIONS} ================")
        _run([
            str(sacc13_bin),
            "--weights", str(best_net),
            "selfplay",
            "--out", str(sp_shard),
            "--games", str(SELFPLAY_GAMES_PER_GEN),
            "--nodes", str(SELFPLAY_NODES),
            "--threads", str(os.cpu_count() or 8),
        ])
        if sp_shard.exists() and sp_shard.stat().st_size > 1024:
            # Fine-tune on pure Hard-Negative Self-Play + 2x STE-QAT polish (closing Saccadion's own blind spots!)
            train_calyx13(
                cfg=cfg,
                train_sc13=sp_shard,
                val_sc13=val_sc13,
                ckpt_dir=ckpt_dir,
                export_dir=export_dir,
                epochs=EPOCHS + gen * 2,
                batch_size=min(eff_batch, 512),
                lr_muon=LR_MUON * 0.25,
                lr_adamw=LR_ADAMW * 0.25,
                apl_target=APL_TARGET,
                enable_cpu_arena=ENABLE_CPU_ARENA,
                arena_movetime_ms=eff_arena_ms,
            )

    print("\nSaccadion 16 Finished! Download your SACCALY1 v2 weights from:")
    print(" ", export_dir / "saccadion13_best.saccnet")


if __name__ == "__main__":
    main()
