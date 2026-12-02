"""Download and verify pretrained model weights for AI Image Enhancer Studio.

Usage:
    python scripts/download_weights.py [--all | --realesrgan | --lama | --det] [--force]
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "ai_img_studio" / "weights"

MODELS = {
    "realesrgan": {
        "name": "RealESRGAN_x4plus.pth",
        "path": WEIGHTS_DIR / "RealESRGAN_x4plus.pth",
        "urls": [
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        ],
        "min_bytes": 60_000_000,  # ~67 MB
    },
    "lama": {
        "name": "big-lama.pt",
        "path": WEIGHTS_DIR / "big-lama.pt",
        "urls": [
            "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt",
            "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
        ],
        "min_bytes": 180_000_000,  # ~196 MB
    },
    "det": {
        "name": "ch_PP-OCRv4_det_infer.onnx",
        "path": WEIGHTS_DIR / "det_model" / "ch_PP-OCRv4_det_infer.onnx",
        "urls": [
            "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
            "https://github.com/RapidAI/RapidOCR/releases/download/v1.1.0/ch_PP-OCRv4_det_infer.onnx",
        ],
        "min_bytes": 4_000_000,  # ~4.7 MB
    },
}


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100.0, downloaded * 100.0 / total_size)
        mb_done = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        sys.stdout.write(f"\r  Downloading: {pct:5.1f}% ({mb_done:.1f} / {mb_total:.1f} MB)")
    else:
        mb_done = downloaded / (1024 * 1024)
        sys.stdout.write(f"\r  Downloading: {mb_done:.1f} MB")
    sys.stdout.flush()


def download_model(key: str, force: bool = False) -> bool:
    info = MODELS[key]
    dest: Path = info["path"]
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and not force:
        size = dest.stat().st_size
        if size >= info["min_bytes"]:
            print(f"[SKIP] {info['name']} already exists ({size / (1024 * 1024):.1f} MB)")
            return True
        print(f"[WARN] {info['name']} looks incomplete ({size} bytes), re-downloading...")

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    for url in info["urls"]:
        print(f"[GET]  {info['name']} <- {url}")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ai-img-studio/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as out:
                total = int(resp.headers.get("Content-Length", "0") or 0)
                downloaded = 0
                chunk_size = 1024 * 256
                block_num = 0
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    block_num += 1
                    _progress_hook(block_num, chunk_size, total)
            print()
            if tmp_path.stat().st_size < info["min_bytes"]:
                print(f"[WARN] Downloaded file too small ({tmp_path.stat().st_size} bytes), trying next mirror...")
                tmp_path.unlink(missing_ok=True)
                continue
            tmp_path.replace(dest)
            print(f"[OK]   Saved {dest} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
            return True
        except Exception as exc:
            print(f"\n[ERR]  Failed from {url}: {exc}")
            tmp_path.unlink(missing_ok=True)

    print(f"[FAIL] Could not download {info['name']} from any mirror.")
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download pretrained weights for AI Image Enhancer Studio.")
    parser.add_argument("--realesrgan", action="store_true", help="Download RealESRGAN_x4plus.pth")
    parser.add_argument("--lama", action="store_true", help="Download big-lama.pt")
    parser.add_argument("--det", action="store_true", help="Download ch_PP-OCRv4_det_infer.onnx")
    parser.add_argument("--all", action="store_true", help="Download all model weights (default)")
    parser.add_argument("--force", action="store_true", help="Overwrite existing weights")
    args = parser.parse_args()

    selected = []
    if args.realesrgan:
        selected.append("realesrgan")
    if args.lama:
        selected.append("lama")
    if args.det:
        selected.append("det")
    if not selected or args.all:
        selected = ["det", "realesrgan", "lama"]

    ok = True
    for key in selected:
        if not download_model(key, force=args.force):
            ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
