#!/usr/bin/env python3
"""
scripts/download_mvtec.py
─────────────────────────
Downloads and extracts the MVTec AD dataset.

MVTec provides the dataset for non-commercial research use free of charge.
By downloading you agree to their licence:
  https://www.mvtec.com/research-teaching/datasets/mvtec-ad

Three download methods are tried in order:
  1. FTP mirror  (fast, anonymous, no browser needed)
  2. Kaggle CLI  (requires free Kaggle account + kaggle package)
  3. Manual      (instructions to download via browser)

Usage
-----
  python scripts/download_mvtec.py
  python scripts/download_mvtec.py --dest ./data/mvtec_ad --method ftp
  python scripts/download_mvtec.py --method kaggle
  python scripts/download_mvtec.py --extract-only   # if already downloaded
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

# ── Known-good download sources ─────────────────────────────────────────────

# Anonymous FTP mirror used by many published anomaly detection repos.
# Credentials are public/intentional — this is the standard community link.
FTP_URL = (
    "ftp://guest:GU.205dldo@ftp.softronics.ch"
    "/mvtec_anomaly_detection/mvtec_anomaly_detection.tar.xz"
)

KAGGLE_DATASET = "ipythonx/mvtec-ad"   # https://www.kaggle.com/datasets/ipythonx/mvtec-ad
ARCHIVE_NAME   = "mvtec_anomaly_detection.tar.xz"
EXPECTED_GB    = 4.9

SPOT_CHECK_CATS = ["bottle", "cable", "carpet"]


# ── Progress bar ─────────────────────────────────────────────────────────────

def _progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100.0, downloaded / total_size * 100)
        filled = int(pct / 2)
        bar = "#" * filled + "-" * (50 - filled)
        print(
            f"\r  [{bar}] {pct:5.1f}%  {downloaded/1e9:.2f}/{total_size/1e9:.2f} GB",
            end="", flush=True,
        )
    else:
        print(f"\r  {downloaded/1e9:.2f} GB downloaded …", end="", flush=True)


# ── Extraction ────────────────────────────────────────────────────────────────

def extract(archive: Path, dest: Path):
    print(f"\n\nExtracting {archive.name} …")
    with tarfile.open(archive, "r:xz") as tf:
        tf.extractall(path=dest)
    print("  Done.")


def verify(dest: Path) -> bool:
    ok = all((dest / cat / "train" / "good").exists() for cat in SPOT_CHECK_CATS)
    if ok:
        print("  Dataset structure verified (bottle / cable / carpet present).")
    else:
        print("  WARNING: Some expected directories are missing — re-check extraction.")
    return ok


# ── Method 1: FTP ─────────────────────────────────────────────────────────────

def download_ftp(dest: Path) -> bool:
    archive = dest / ARCHIVE_NAME
    if archive.exists():
        print(f"  Archive already present: {archive}  (skipping download)")
        return True

    print(f"  Source: {FTP_URL}")
    print(f"  Dest  : {archive}")
    print(f"  Size  : ~{EXPECTED_GB} GB\n")

    try:
        urllib.request.urlretrieve(FTP_URL, archive, reporthook=_progress)
        print()
        return True
    except Exception as exc:
        print(f"\n  FTP failed: {exc}")
        if archive.exists():
            archive.unlink()
        return False


# ── Method 2: Kaggle CLI ──────────────────────────────────────────────────────

def download_kaggle(dest: Path) -> bool:
    # Ensure kaggle package is installed
    try:
        import kagglehub  # noqa: F401
    except ImportError:
        print("  pip install kagglehub …")
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "kaggle", "-q"]
        )

    # Credentials from environment variables if ~/.kaggle/kaggle.json absent
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if not kaggle_json.exists():
        username = os.environ.get("KAGGLE_USERNAME", "dharapatel2001")
        key      = os.environ.get("KAGGLE_KEY", "KGAT_9c4d482bee34611794c4477d86b3f226")
        if username and key:
            kaggle_json.parent.mkdir(exist_ok=True)
            kaggle_json.write_text(f'{{"username":"{username}","key":"{key}"}}')
            kaggle_json.chmod(0o600)
            print("  Wrote ~/.kaggle/kaggle.json from environment variables.")
        else:
            print("  Kaggle credentials not found.")
            print("  Set KAGGLE_USERNAME + KAGGLE_KEY, or place ~/.kaggle/kaggle.json")
            return False

    print(f"  Downloading {KAGGLE_DATASET} via Kaggle (--unzip) …")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "kaggle", "datasets", "download",
             "-d", KAGGLE_DATASET, "-p", str(dest), "--unzip"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            print(f"  Kaggle error:\n{result.stderr}")
            return False
        print("  Kaggle download complete.")
        return True
    except Exception as exc:
        print(f"  Kaggle error: {exc}")
        return False


# ── Method 3: Manual instructions ────────────────────────────────────────────

def print_manual(dest: Path):
    archive = dest / ARCHIVE_NAME
    print()
    print("  ┌── Manual Download ──────────────────────────────────────────────┐")
    print("  │                                                                  │")
    print("  │  Option A — MVTec website (requires form submission):            │")
    print("  │    https://www.mvtec.com/research-teaching/datasets/mvtec-ad     │")
    print("  │                                                                  │")
    print("  │  Option B — Kaggle (free account required):                      │")
    print("  │    https://www.kaggle.com/datasets/ipythonx/mvtec-ad             │")
    print("  │    Download and unzip into:                                      │")
    print(f"  │    {str(dest):<66}│")
    print("  │                                                                  │")
    print("  │  After downloading the .tar.xz, run:                            │")
    print("  │    python scripts/download_mvtec.py --extract-only               │")
    print("  │                                                                  │")
    print("  └──────────────────────────────────────────────────────────────────┘")
    print()


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Download MVTec AD dataset")
    p.add_argument("--dest", default="./data/mvtec_ad",
                   help="Where to store the dataset (default: ./data/mvtec_ad)")
    p.add_argument("--method", choices=["auto", "ftp", "kaggle", "manual"],
                   default="auto",
                   help="Download method (default: auto)")
    p.add_argument("--extract-only", action="store_true",
                   help="Only extract an archive that already exists at --dest")
    p.add_argument("--skip-verify", action="store_true",
                   help="Skip post-extraction structure check")
    return p.parse_args()


def main():
    args = parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    print("=" * 64)
    print("  MVTec AD Dataset Downloader")
    print("=" * 64)
    print("  By downloading you accept the MVTec Research Licence.")
    print("  https://www.mvtec.com/research-teaching/datasets/mvtec-ad")
    print()

    archive = dest / ARCHIVE_NAME

    # ── Extract-only ─────────────────────────────────────────────────────────
    if args.extract_only:
        if (dest / "bottle").exists():
            print("  Dataset already extracted.")
            if not args.skip_verify:
                verify(dest)
            return
        if not archive.exists():
            print(f"  Archive not found: {archive}")
            print_manual(dest)
            sys.exit(1)
        extract(archive, dest)
        if not args.skip_verify:
            verify(dest)
        return

    # ── Already present ───────────────────────────────────────────────────────
    if (dest / "bottle" / "train" / "good").exists():
        print("  Dataset already downloaded and extracted.")
        return

    ans = input("  Continue? [y/N] ").strip().lower()
    if ans not in ("y", "yes"):
        print("  Cancelled.")
        return

    # ── Try download methods ──────────────────────────────────────────────────
    success = False

    if args.method in ("auto", "ftp"):
        print("\n── FTP mirror ───────────────────────────────────────────────────")
        success = download_ftp(dest)

    if not success and args.method in ("auto", "kaggle"):
        print("\n── Kaggle CLI ───────────────────────────────────────────────────")
        success = download_kaggle(dest)
        if success:
            # kaggle --unzip already extracted
            if not args.skip_verify:
                verify(dest)
            print(f"\n  Done. Dataset is at: {dest}")
            return

    if not success:
        print("\n── Manual download required ─────────────────────────────────────")
        print_manual(dest)
        sys.exit(1)

    # ── Extract (FTP path) ────────────────────────────────────────────────────
    extract(archive, dest)
    if not args.skip_verify:
        verify(dest)

    print(f"\n  Dataset ready at: {dest}")
    print("  Quick start:")
    print("    python benchmark.py --categories bottle cable --models clip")
    print()


if __name__ == "__main__":
    main()
