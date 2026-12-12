"""Paired underwater image dataset."""
from pathlib import Path
from typing import Dict, List

import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_images(folder: str) -> Dict[str, str]:
    p = Path(folder)
    if not p.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")
    return {f.stem: str(f) for f in sorted(p.iterdir()) if f.is_file() and f.suffix.lower() in VALID_EXTS}


def build_pairs(input_dir: str, gt_dir: str) -> Dict[str, Dict[str, str]]:
    a, b = collect_images(input_dir), collect_images(gt_dir)
    if set(a) != set(b):
        raise ValueError(
            f"Input/GT mismatch. Only in input: {sorted(set(a) - set(b))[:10]} | "
            f"only in GT: {sorted(set(b) - set(a))[:10]}"
        )
    return {k: {"input": a[k], "gt": b[k]} for k in sorted(a)}


class PairedDataset(Dataset):
    def __init__(self, pairs: Dict[str, Dict[str, str]], names: List[str], patch_size: int, train: bool):
        self.pairs, self.names, self.patch, self.train = pairs, names, patch_size, train

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        x = Image.open(self.pairs[name]["input"]).convert("RGB")
        y = Image.open(self.pairs[name]["gt"]).convert("RGB")
        if x.size != y.size:
            raise ValueError(f"Size mismatch for {name}: {x.size} vs {y.size}")
        if self.train:
            w, h = x.size
            if w < self.patch or h < self.patch:
                pw, ph = max(0, self.patch - w), max(0, self.patch - h)
                x = TF.pad(x, [0, 0, pw, ph], padding_mode="reflect")
                y = TF.pad(y, [0, 0, pw, ph], padding_mode="reflect")
                w, h = x.size
            top = torch.randint(0, h - self.patch + 1, (1,)).item()
            left = torch.randint(0, w - self.patch + 1, (1,)).item()
            x = TF.crop(x, top, left, self.patch, self.patch)
            y = TF.crop(y, top, left, self.patch, self.patch)
            if torch.rand(1).item() < 0.5:
                x, y = TF.hflip(x), TF.hflip(y)
        return TF.to_tensor(x), TF.to_tensor(y), name
