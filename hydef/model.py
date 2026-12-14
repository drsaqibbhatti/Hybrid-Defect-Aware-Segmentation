"""HyDef networks.

HyDefNet       one network, two exits, stride chosen from the smallest defect (the default; supports the adaptive mode)
UNetBackbone   "HyDef-U": the same prior and loss on a U-Net backbone (most accurate in the paper, no adaptive mode)

HyDefNet:

    input  [B, 1 + 3, H, W]   image and the three pattern-reference prior maps
      |
    stem (stride s_f, normally 1)  ---------------------------------------------+
      |                                                                         |
    space-to-depth x4  (no information is dropped)                              |
      |                                                                         |
    context stream: residual stages at 4, 8, 16 x s_f, merged top-down          |
      |                                |                                        |
    COARSE EXIT                        +-- 1x1, upsample x4 --> concat with stem features
    one logit per 4x4 cell                                      |
    "is there a defect in this cell?"                           fine stream (never downsampled)
                                                                |
                                                             FINE EXIT: one logit per pixel

The coarse exit is cheap because it works at a quarter of the resolution. It does not depend on the fine stream, so
at inference the fine stream needs to run only where the coarse exit is suspicious (see hydef.infer).

`fine_stride` is the stride of the stem. The rule `stride_for_defect` keeps it at or below half the smallest defect.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CTX_FACTOR = 4          # the context stream starts at 4x the fine stride


def stride_for_defect(min_defect_px: float) -> int:
    """Largest power-of-two stride that still gives the smallest defect two samples: s <= d_min / 2."""
    s = 1
    while s * 2 <= min_defect_px / 2 and s < 8:
        s *= 2
    return s


def conv_bn(cin, cout, k=3, stride=1, dilation=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, stride, padding=dilation * (k // 2), dilation=dilation, bias=False), nn.BatchNorm2d(cout)]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class ResBlock(nn.Module):
    def __init__(self, ch, dilation=1):
        super().__init__()
        self.a = conv_bn(ch, ch, dilation=dilation); self.b = conv_bn(ch, ch, dilation=dilation, act=False)

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)), inplace=True)


class HyDefNet(nn.Module):
    def __init__(self, in_ch=4, stem_ch=16, fine_ch=16, fine_dilations=(1, 2, 1), ctx_ch=(32, 64, 96), fine_stride=1):
        super().__init__()
        assert fine_stride in (1, 2, 4, 8)
        self.cfg = dict(in_ch=in_ch, stem_ch=stem_ch, fine_ch=fine_ch, fine_dilations=tuple(fine_dilations), ctx_ch=tuple(ctx_ch), fine_stride=fine_stride)
        self.fine_stride = fine_stride
        # stem
        layers, c, s = [], in_ch, fine_stride
        while s > 1:
            layers.append(conv_bn(c, stem_ch, stride=2)); c = stem_ch; s //= 2
        layers.append(conv_bn(c, stem_ch))
        if fine_stride == 1:
            layers.append(conv_bn(stem_ch, stem_ch))
        self.stem = nn.Sequential(*layers)
        # context stream
        self.ctx_in = conv_bn(stem_ch * CTX_FACTOR ** 2, ctx_ch[0], k=1)
        self.stages = nn.ModuleList(); self.downs = nn.ModuleList(); self.lats = nn.ModuleList(); self.merges = nn.ModuleList()
        for i, ch in enumerate(ctx_ch):
            if i > 0:
                self.downs.append(conv_bn(ctx_ch[i - 1], ch, stride=2))
                self.lats.append(conv_bn(ch, ctx_ch[i - 1], k=1)); self.merges.append(conv_bn(ctx_ch[i - 1], ctx_ch[i - 1]))
            self.stages.append(nn.Sequential(ResBlock(ch), ResBlock(ch, dilation=2 if i == len(ctx_ch) - 1 and i > 0 else 1)))
        self.coarse_head = nn.Sequential(conv_bn(ctx_ch[0], ctx_ch[0]), nn.Conv2d(ctx_ch[0], 1, 1))
        # fine stream
        self.ctx_proj = conv_bn(ctx_ch[0], stem_ch, k=1)
        self.fuse = conv_bn(2 * stem_ch, fine_ch)
        self.fine_blocks = nn.Sequential(*[ResBlock(fine_ch, d) for d in fine_dilations])
        self.fine_head = nn.Sequential(conv_bn(fine_ch, fine_ch), nn.Conv2d(fine_ch, 1, 1))
        self.fine_radius = 1 + 2 * sum(fine_dilations) + 1          # receptive-field radius of the fine stream (stem pixels)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        for head in (self.coarse_head, self.fine_head):             # start from "no defect"
            nn.init.normal_(head[-1].weight, std=1e-3); nn.init.constant_(head[-1].bias, -4.0)

    # ---- the three parts, callable separately (the cascade needs that)
    def run_stem(self, x):
        return self.stem(x)

    def run_context(self, s):
        """Stem features -> (context features at 1/4 of the stem resolution, coarse logits)."""
        f = self.ctx_in(F.pixel_unshuffle(s, CTX_FACTOR)); feats = []
        for i, stage in enumerate(self.stages):
            if i > 0:
                f = self.downs[i - 1](f)
            f = stage(f); feats.append(f)
        for i in range(len(feats) - 1, 0, -1):
            up = F.interpolate(self.lats[i - 1](feats[i]), size=feats[i - 1].shape[-2:], mode="bilinear", align_corners=False)
            feats[i - 1] = self.merges[i - 1](feats[i - 1] + up)
        return feats[0], self.coarse_head(feats[0])

    def run_fine(self, s, ctx_up):
        """Stem features and projected, upsampled context features (same size) -> fine logits."""
        return self.fine_head(self.fine_blocks(self.fuse(torch.cat([s, ctx_up], 1))))

    def upsample_context(self, ctx):
        return F.interpolate(self.ctx_proj(ctx), scale_factor=CTX_FACTOR, mode="bilinear", align_corners=False)

    def forward(self, x):
        """Dense pass. Returns fine logits [B,1,H,W] and coarse logits [B,1,H/(4 s_f),W/(4 s_f)]."""
        s = self.run_stem(x); ctx, coarse = self.run_context(s)
        fine = self.run_fine(s, self.upsample_context(ctx))
        if self.fine_stride > 1:
            fine = F.interpolate(fine, scale_factor=self.fine_stride, mode="bilinear", align_corners=False)
        return fine, coarse

    @property
    def cell(self):
        """Size in pixels of one coarse-exit cell."""
        return CTX_FACTOR * self.fine_stride


class UNetBackbone(nn.Module):
    """HyDef-U: the HyDef prior and loss on a U-Net backbone (four poolings, full-resolution skip connection).

    One exit only, so there is no coarse exit and no adaptive mode: the whole network runs on every pixel. In the
    paper this variant is the most accurate one and the two-exit HyDefNet the cheapest one.
    """
    fine_stride = 1

    def __init__(self, in_ch=4, base=16, depth=4):
        super().__init__()
        self.cfg = dict(in_ch=in_ch, base=base, depth=depth)
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([nn.Sequential(conv_bn(in_ch if i == 0 else ch[i - 1], ch[i]), conv_bn(ch[i], ch[i])) for i in range(depth + 1)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2) for i in range(depth)])
        self.dec = nn.ModuleList([nn.Sequential(conv_bn(2 * ch[i], ch[i]), conv_bn(ch[i], ch[i])) for i in range(depth)])
        self.head = nn.Conv2d(base, 1, 1)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.head.weight, std=1e-3); nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x):
        feats = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2)); feats.append(x)
        for i in range(len(self.up) - 1, -1, -1):
            x = self.dec[i](torch.cat([feats[i], self.up[i](x)], 1))
        return self.head(x)


BACKBONES = {"two_exit": HyDefNet, "unet": UNetBackbone}


def count_parameters(m):
    return sum(p.numel() for p in m.parameters())


def save_model(model, path, extra=None):
    arch = "unet" if isinstance(model, UNetBackbone) else "two_exit"
    torch.save({"arch": arch, "cfg": model.cfg, "state": model.state_dict(), "extra": extra or {}}, path)


def load_model(path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    m = BACKBONES[ck.get("arch", "two_exit")](**ck["cfg"]); m.load_state_dict(ck["state"]); m.eval()
    return m, ck.get("extra", {})
