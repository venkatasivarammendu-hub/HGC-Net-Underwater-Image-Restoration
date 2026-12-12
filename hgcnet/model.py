"""HGC-Net architecture: SCTA attention, Gated Residual Block and a 3-level encoder-decoder."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        x = rearrange(x, "b c h w -> b (h w) c")
        x = self.norm(x)
        return rearrange(x, "b (h w) c -> b c h w", h=h, w=w)


class SCTA(nn.Module):
    """Spatially Constrained Transposed Attention.

    Q = DWConv(Conv1x1(X)) * G,  G = sigmoid(Conv1x1(DWConv3x3(X)))
    Channel attention: softmax(alpha * Q K^T) V, then a 1x1 output projection.
    Q and K are L2-normalised over the token dimension before the dot product.
    """

    def __init__(self, dim, num_heads, kernel=3, bias=False):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.q_proj = nn.Conv2d(dim, dim, 1, bias=bias)
        self.k_proj = nn.Conv2d(dim, dim, 1, bias=bias)
        self.v_proj = nn.Conv2d(dim, dim, 1, bias=bias)
        self.q_dw = nn.Conv2d(dim, dim, kernel, padding=kernel // 2, groups=dim, bias=bias)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim, bias=bias),
            nn.Conv2d(dim, dim, 1, bias=bias),
            nn.Sigmoid(),
        )
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):
        h, w = x.shape[-2:]
        q = self.q_dw(self.q_proj(x)) * self.spatial_gate(x)
        k, v = self.k_proj(x), self.v_proj(x)
        split = "b (head c) h w -> b head c (h w)"
        q, k, v = (rearrange(t, split, head=self.num_heads) for t in (q, k, v))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(dim=-1)
        out = rearrange(attn @ v, "b head c (h w) -> b (head c) h w", head=self.num_heads, h=h, w=w)
        return self.project_out(out)


class GRB(nn.Module):
    """Gated Residual Block: 1x1 expand, 3x3 depthwise conv, split, GELU(X1) * X2, 1x1 project.

    The residual connection is applied once, in LFRBlock.
    """

    def __init__(self, dim, expansion=2.66, bias=False):
        super().__init__()
        hidden = int(dim * expansion)
        self.project_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dw = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=bias)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dw(self.project_in(x)).chunk(2, dim=1)
        return self.project_out(F.gelu(x1) * x2)


class LFRBlock(nn.Module):
    """Latent Feature Refinement block: pre-norm SCTA followed by pre-norm GRB."""

    def __init__(self, dim, heads, kernel=3, expansion=2.66):
        super().__init__()
        self.norm1, self.attn = LayerNorm2d(dim), SCTA(dim, heads, kernel)
        self.norm2, self.grb = LayerNorm2d(dim), GRB(dim, expansion)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.grb(self.norm2(x))


class HGCNet(nn.Module):
    def __init__(self, dim=48, depths=(2, 3, 3), heads=(1, 2, 4), attn_kernel=3, expansion=2.66):
        super().__init__()

        def stage(d, h, n):
            return nn.Sequential(*[LFRBlock(d, h, attn_kernel, expansion) for _ in range(n)])

        self.patch_embed = nn.Conv2d(3, dim, 3, padding=1)
        self.encoder1 = stage(dim, heads[0], depths[0])
        self.down1 = nn.Conv2d(dim, dim * 2, 4, stride=2, padding=1)
        self.encoder2 = stage(dim * 2, heads[1], depths[1])
        self.down2 = nn.Conv2d(dim * 2, dim * 4, 4, stride=2, padding=1)
        self.encoder3 = stage(dim * 4, heads[2], depths[2])
        self.bottleneck = stage(dim * 4, heads[2], depths[2])
        self.up3 = nn.ConvTranspose2d(dim * 4, dim * 2, 2, stride=2)
        self.decoder2 = stage(dim * 2, heads[1], depths[1])
        self.up2 = nn.ConvTranspose2d(dim * 2, dim, 2, stride=2)
        self.decoder1 = stage(dim, heads[0], depths[0])
        self.output = nn.Conv2d(dim, 3, 3, padding=1)

    def forward(self, inp):
        f1 = self.encoder1(self.patch_embed(inp))
        f2 = self.encoder2(self.down1(f1))
        f3 = self.encoder3(self.down2(f2))
        b = self.bottleneck(f3)
        d2 = self.decoder2(self.up3(b) + f2)
        d1 = self.up2(d2)
        if d1.shape[-2:] != f1.shape[-2:]:
            d1 = F.interpolate(d1, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.decoder1(d1 + f1)
        return self.output(d1) + inp  # global residual learning


def build_model(cfg) -> HGCNet:
    return HGCNet(cfg["dim"], tuple(cfg["depths"]), tuple(cfg["heads"]), cfg["attn_kernel"], cfg["expansion"])


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
