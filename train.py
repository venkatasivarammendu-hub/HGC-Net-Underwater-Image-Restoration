"""Train HGC-Net.

python train.py --train-input data/UIEB/trainA --train-gt data/UIEB/trainB --out runs/uieb
"""
import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from hgcnet import build_model, count_params
from hgcnet.data import PairedDataset, build_pairs
from hgcnet.losses import HGCLoss
from hgcnet.utils import DEFAULT_CONFIG, DEVICE, infer_full, load_config, save_json, seed_everything


@torch.no_grad()
def validate(model, loader, criterion):
    model.eval()
    total, n = 0.0, 0
    for x, y, _ in loader:
        loss, _ = criterion(infer_full(model, x), y.to(DEVICE))
        total += loss.item()
        n += 1
    return total / max(1, n)


def main():
    ap = argparse.ArgumentParser(description="Train HGC-Net")
    ap.add_argument("--train-input", required=True, help="degraded training images")
    ap.add_argument("--train-gt", required=True, help="reference training images")
    ap.add_argument("--out", default="runs/uieb")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fresh", action="store_true", help="ignore last.pth and start from scratch")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    pairs = build_pairs(args.train_input, args.train_gt)
    names = sorted(pairs)
    shuffled = names[:]
    random.Random(cfg["seed"]).shuffle(shuffled)
    n_val = max(1, int(round(len(names) * cfg["val_fraction"])))
    val_names, tr_names = sorted(shuffled[:n_val]), sorted(shuffled[n_val:])
    print(f"Split: {len(tr_names)} train + {len(val_names)} validation")
    save_json(out / "split.json", {"train": tr_names, "val": val_names})
    save_json(out / "config.json", {**cfg, "device": str(DEVICE)})

    train_loader = DataLoader(PairedDataset(pairs, tr_names, cfg["patch_size"], True),
                              batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=args.workers, pin_memory=DEVICE.type == "cuda")
    val_loader = DataLoader(PairedDataset(pairs, val_names, cfg["patch_size"], False), batch_size=1)

    model = build_model(cfg).to(DEVICE)
    print(f"Parameters: {count_params(model) / 1e6:.3f} M | device: {DEVICE}")
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"], eta_min=cfg["min_lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    criterion = HGCLoss(cfg["edge_weight"], cfg["fft_weight"]).to(DEVICE)

    start_epoch, best_val = 0, float("inf")
    last_path, best_path = out / "last.pth", out / "best.pth"
    if last_path.exists() and not args.fresh:
        ck = torch.load(last_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        start_epoch, best_val = ck["epoch"] + 1, ck["best_val_loss"]
        print(f"Resumed from epoch {start_epoch}")

    def state(epoch):
        return {"epoch": epoch, "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(), "scheduler_state_dict": sched.state_dict(),
                "best_val_loss": best_val, "config": cfg}

    hist = out / "train_history.csv"
    new = start_epoch == 0 or not hist.exists()
    with open(hist, "w" if new else "a", newline="") as fh:
        wr = csv.writer(fh)
        if new:
            wr.writerow(["epoch", "train_loss", "char", "edge", "fft", "val_loss", "lr", "best"])
        for epoch in range(start_epoch, cfg["epochs"]):
            model.train()
            t0, total, comp, nb = time.time(), 0.0, np.zeros(3), 0
            for x, y, _ in train_loader:
                x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=DEVICE.type, enabled=DEVICE.type == "cuda"):
                    pred = model(x)
                loss, parts = criterion(pred, y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.item()
                comp += np.array(parts)
                nb += 1
            sched.step()
            val_loss = validate(model, val_loader, criterion)
            improved = val_loss < best_val
            if improved:
                best_val = val_loss
                torch.save(state(epoch), best_path)
            torch.save(state(epoch), last_path)
            lr = opt.param_groups[0]["lr"]
            wr.writerow([epoch + 1, total / nb, *(comp / nb), val_loss, lr, int(improved)])
            fh.flush()
            print(f"Epoch {epoch + 1:03d}/{cfg['epochs']} | train {total / nb:.5f} | val {val_loss:.5f} | "
                  f"lr {lr:.2e} | {time.time() - t0:.0f}s{' *' if improved else ''}")
    print(f"Done. Best checkpoint: {best_path}")


if __name__ == "__main__":
    main()
