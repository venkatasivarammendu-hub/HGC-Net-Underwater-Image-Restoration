"""Charbonnier + Laplacian edge + FFT training objective."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, x, y):
        d = x - y
        return torch.mean(torch.sqrt(d * d + self.eps ** 2))


class EdgeLoss(nn.Module):
    def __init__(self):
        super().__init__()
        k = torch.tensor([[0.05, 0.25, 0.40, 0.25, 0.05]])
        self.register_buffer("kernel", (k.t() @ k).unsqueeze(0).repeat(3, 1, 1, 1))
        self.char = CharbonnierLoss()

    def gauss(self, img):
        return F.conv2d(F.pad(img, (2, 2, 2, 2), mode="replicate"), self.kernel, groups=img.shape[1])

    def laplacian(self, img):
        f = self.gauss(img)
        up = torch.zeros_like(f)
        up[:, :, ::2, ::2] = f[:, :, ::2, ::2] * 4.0
        return img - self.gauss(up)

    def forward(self, x, y):
        return self.char(self.laplacian(x), self.laplacian(y))


class FFTLoss(nn.Module):
    def forward(self, x, y):
        return torch.mean(torch.abs(torch.fft.fft2(x) - torch.fft.fft2(y)))


class HGCLoss(nn.Module):
    def __init__(self, edge_w, fft_w):
        super().__init__()
        self.char, self.edge, self.fft = CharbonnierLoss(), EdgeLoss(), FFTLoss()
        self.edge_w, self.fft_w = edge_w, fft_w

    def forward(self, pred, gt):
        pred, gt = pred.float(), gt.float()  # losses (especially FFT) in fp32
        lc, le, lf = self.char(pred, gt), self.edge(pred, gt), self.fft(pred, gt)
        return lc + self.edge_w * le + self.fft_w * lf, (lc.item(), le.item(), lf.item())
