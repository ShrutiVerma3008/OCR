#!/usr/bin/env python3
"""
download_layout_model.py — Download DocLayout-YOLO weights
============================================================
Downloads the DocStructBench-trained DocLayout-YOLO model weights from
HuggingFace and places them in the expected models directory.

Usage:
    python scripts/download_layout_model.py
"""

import sys
from pathlib import Path

# Project root on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DEST = PROJECT_ROOT / "models" / "doclayout_yolo" / "doclayout_yolo_docstructbench_imgsz1024.pt"
HF_REPO   = "juliozhao/DocLayout-YOLO-DocStructBench"
HF_FILE   = "doclayout_yolo_docstructbench_imgsz1024.pt"


def main() -> None:
    if DEST.exists():
        print(f"✓ Weights already present at:\n  {DEST}")
        return

    DEST.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading DocLayout-YOLO weights from HuggingFace...")
    print(f"  Repo : {HF_REPO}")
    print(f"  File : {HF_FILE}")
    print(f"  Dest : {DEST}")
    print()

    try:
        from huggingface_hub import hf_hub_download
        downloaded = hf_hub_download(
            repo_id=HF_REPO,
            filename=HF_FILE,
            local_dir=str(DEST.parent),
        )
        print(f"\n✓ Downloaded to: {downloaded}")

    except ImportError:
        print("huggingface_hub not installed — falling back to wget/curl")
        _download_with_requests()

    # Verify
    if DEST.exists():
        size_mb = DEST.stat().st_size / 1_048_576
        print(f"✓ Weights ready — {size_mb:.1f} MB at {DEST}")
    else:
        print("✗ Download appears to have failed. Check output above.")
        sys.exit(1)


def _download_with_requests() -> None:
    """Fallback: download via requests with progress bar."""
    import urllib.request

    url = (
        f"https://huggingface.co/{HF_REPO}/resolve/main/{HF_FILE}"
    )
    print(f"Downloading from: {url}")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        downloaded = block_num * block_size
        pct = downloaded / total_size * 100 if total_size > 0 else 0
        mb_done = downloaded / 1_048_576
        mb_total = total_size / 1_048_576
        print(f"\r  {pct:5.1f}%  {mb_done:.0f}/{mb_total:.0f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, str(DEST), reporthook=_progress)
    print()  # newline after progress


if __name__ == "__main__":
    main()
