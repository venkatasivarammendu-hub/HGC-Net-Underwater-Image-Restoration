"""Evaluate a checkpoint on a paired test set.

python test.py --test-input data/UIEB/valA --test-gt data/UIEB/valB --out results/uieb_test
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from hgcnet import count_params
from hgcnet.data import PairedDataset, build_pairs
from hgcnet.metrics import Metrics
from hgcnet.utils import DEFAULT_CKPT, DEVICE, infer_full, load_model, save_image, save_json


def main():
    ap = argparse.ArgumentParser(description="Test HGC-Net")
    ap.add_argument("--test-input", required=True)
    ap.add_argument("--test-gt", required=True)
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--out", default="results/uieb_test")
    args = ap.parse_args()

    model = load_model(args.ckpt)
    pairs = build_pairs(args.test_input, args.test_gt)
    loader = DataLoader(PairedDataset(pairs, sorted(pairs), 256, False), batch_size=1)
    metrics = Metrics(DEVICE)
    out = Path(args.out)
    (out / "test_outputs").mkdir(parents=True, exist_ok=True)

    rows, t0 = [], time.time()
    for x, y, name in loader:
        pred = infer_full(model, x)
        rows.append({"name": name[0], **metrics(pred, y.to(DEVICE))})
        save_image(pred, out / "test_outputs" / f"{name[0]}.png")

    keys = [k for k in rows[0] if k != "name"]
    avg = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    avg.update(Params_M=count_params(model) / 1e6, num_test_images=len(rows), seconds=time.time() - t0)
    with open(out / "test_metrics_per_image.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name"] + keys)
        writer.writeheader()
        writer.writerows(rows)
    save_json(out / "test_summary.json", avg)
    print("\nTEST RESULTS")
    for k, v in avg.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
