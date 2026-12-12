"""Full-reference metrics: PSNR and SSIM always; LPIPS and FSIM if installed."""
import numpy as np
import torch


class Metrics:
    def __init__(self, device):
        from skimage.metrics import peak_signal_noise_ratio, structural_similarity

        self.psnr, self.ssim = peak_signal_noise_ratio, structural_similarity
        self.lpips = None
        self.piq = None
        try:
            import lpips

            self.lpips = lpips.LPIPS(net="alex").to(device).eval()
        except Exception as e:
            print(f"[info] LPIPS unavailable: {e}")
        try:
            import piq

            self.piq = piq
        except Exception as e:
            print(f"[info] FSIM (piq) unavailable: {e}")

    @staticmethod
    def _np(x):
        return x[0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy().astype(np.float32)

    def __call__(self, pred, gt):
        p, g = self._np(pred), self._np(gt)
        out = {
            "PSNR": float(self.psnr(g, p, data_range=1.0)),
            "SSIM": float(self.ssim(g, p, channel_axis=-1, data_range=1.0)),
        }
        with torch.no_grad():
            if self.lpips is not None:
                out["LPIPS"] = float(self.lpips(pred * 2 - 1, gt * 2 - 1).mean().item())
            if self.piq is not None:
                out["FSIM"] = float(self.piq.fsim(pred.clamp(0, 1), gt.clamp(0, 1), data_range=1.0).mean().item())
        return out
