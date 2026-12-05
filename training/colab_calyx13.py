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

# ======================== SACCADION 13.5 STAGE-2 CONFIGURATION ========================
REPO_URL = "https://github.com/vash-001/Saccadion.git"
CALYX_TIER = "pro"               # "pro" (N=1024, M=64, H=64, R=32) | "apex" (Stage 3: N=1536!)
LICHESS_DEEP_POS = 16_000_000    # Stage 2: 16M UNIQUE Lichess CC0 Depth 20-60+ positions (~976 MB!)
FISHTEST_GAMES = 30_000          # + ~3M Stockfish Fishtest DFRC/UHO positions (~185 MB!) => ~19M unique pos!
VAL_POSITIONS = 150_000          # Strictly held-out Lichess Deep Eval validation set
EPOCHS = 6                       # 6 epochs x 19M = 114M position-views (~13 min total; last 2 epochs STE-QAT!)
BATCH_SIZE = 1024                # ~149,000 pos/s on Colab TPU!
LR_MUON = 3.0e-3
LR_ADAMW = 1.2e-3
APL_TARGET = 0.09                # Smoothly annealed to 9.0% active KCs (< 2.5 us AVX2 eval!)
ENABLE_CPU_ARENA = True          # Live Multi-Engine Arena (Stockfish, Berserk, Weiss, FairySF, Fruit)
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

    packer = _ensure_calyx13_binaries(work_root, persist_root / "bin_calyx13_v7")

    train_pkg_root = str(work_root / "training")
    if train_pkg_root not in sys.path:
        sys.path.insert(0, train_pkg_root)
    for m in list(sys.modules):
        if m == "saccadion_tpu" or m.startswith("saccadion_tpu."):
            del sys.modules[m]

    from saccadion_tpu.calyx13 import Calyx13Config
    from saccadion_tpu.train_calyx13 import prepare_calyx13_dataset, train_calyx13

    cfg = {"tiny": Calyx13Config.tiny, "pro": Calyx13Config.pro, "apex": Calyx13Config.apex}[CALYX_TIER]()
    data_dir = persist_root / "data_calyx13_stage2_20m"
    train_sc13, val_sc13 = prepare_calyx13_dataset(
        out_dir=data_dir,
        rust_packer=packer,
        lichess_positions=LICHESS_DEEP_POS,
        fishtest_games=FISHTEST_GAMES,
        val_positions=VAL_POSITIONS,
    )

    ckpt_dir = persist_root / f"checkpoints_calyx13_stage2_{CALYX_TIER}"
    export_dir = persist_root / f"exports_calyx13_stage2_{CALYX_TIER}"
    train_calyx13(
        cfg=cfg,
        train_sc13=train_sc13,
        val_sc13=val_sc13,
        ckpt_dir=ckpt_dir,
        export_dir=export_dir,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        lr_muon=LR_MUON,
        lr_adamw=LR_ADAMW,
        apl_target=APL_TARGET,
        enable_cpu_arena=ENABLE_CPU_ARENA,
    )
    print("\nSaccadion 13 Finished! Download your SACCALY1 weights from:")
    print(" ", export_dir / "saccadion13_best.saccnet")


if __name__ == "__main__":
    main()
