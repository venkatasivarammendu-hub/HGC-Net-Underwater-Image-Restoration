"""Parameters, MACs, latency and peak memory at several resolutions.

python benchmark.py
"""
import argparse
import time

import torch

from hgcnet import count_params
from hgcnet.utils import DEFAULT_CKPT, DEVICE, load_model


def main():
    ap = argparse.ArgumentParser(description="Profile HGC-Net")
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--resolutions", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=30)
    args = ap.parse_args()

    print(f"Params: {count_params(load_model(args.ckpt)) / 1e6:.3f} M | device: {DEVICE}")
    try:
        from thop import profile as thop_profile
    except ImportError:
        thop_profile = None
        print("[info] thop not installed; skipping MACs")

    for res in args.resolutions:
        x = torch.randn(1, 3, res, res, device=DEVICE)
        macs = None
        if thop_profile:
            # separate model instance: thop adds buffers to the modules it profiles
            macs, _ = thop_profile(load_model(args.ckpt), inputs=(x,), verbose=False)
        model = load_model(args.ckpt)
        if DEVICE.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            for _ in range(args.warmup):
                model(x)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(args.repeats):
                model(x)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
        ms = (time.perf_counter() - t) / args.repeats * 1000
        mem = f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB" if DEVICE.type == "cuda" else "n/a"
        macs_s = "n/a" if macs is None else f"{macs / 1e9:.2f} G"
        print(f"{res}x{res}: MACs {macs_s} | {ms:.1f} ms | {1000 / ms:.2f} FPS | peak mem {mem}")


if __name__ == "__main__":
    main()
