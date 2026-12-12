"""Restore one image or a folder of images (no ground truth needed).

python infer.py --input path/to/images --out restored
"""
import argparse
from pathlib import Path

import torchvision.transforms.functional as TF
from PIL import Image

from hgcnet.data import VALID_EXTS
from hgcnet.utils import DEFAULT_CKPT, infer_full, load_model, save_image


def main():
    ap = argparse.ArgumentParser(description="HGC-Net inference")
    ap.add_argument("--input", required=True, help="image file or folder")
    ap.add_argument("--out", default="restored")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    args = ap.parse_args()

    model = load_model(args.ckpt)
    src = Path(args.input)
    files = [src] if src.is_file() else [p for p in sorted(src.iterdir()) if p.suffix.lower() in VALID_EXTS]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in files:
        x = TF.to_tensor(Image.open(p).convert("RGB")).unsqueeze(0)
        target = out / f"{p.stem}.png"
        save_image(infer_full(model, x), target)
        print(f"saved {target}")


if __name__ == "__main__":
    main()
