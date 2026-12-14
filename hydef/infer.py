"""Inference.

predict_dense     the fine stream runs on every pixel.
predict_adaptive  defect-adaptive stride: the stem and the context stream run on the whole frame (stride 4), and the
                  fine stream (stride 1) runs only on boxes around the cells that the coarse exit finds suspicious.
                  Inside those boxes the result is identical to the dense result, because every box carries a halo at
                  least as wide as the receptive field of the fine stream. Outside them the output is "no defect".
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .model import CTX_FACTOR, HyDefNet


def _forward_any(model, x):
    out = model(x)
    return out if isinstance(out, tuple) else (out, None)


@torch.no_grad()
def predict_dense(model, x: torch.Tensor, batch: int = 16):
    """x [N,C,H,W] -> (fine probability [N,H,W] float32, coarse probability [N,h,w] or None)."""
    model.eval(); fine, coarse = [], []
    for i in range(0, len(x), batch):
        f, c = _forward_any(model, x[i:i + batch])
        fine.append(torch.sigmoid(f[:, 0]).numpy())
        if c is not None:
            coarse.append(torch.sigmoid(c[:, 0]).numpy())
    return np.concatenate(fine), (np.concatenate(coarse) if coarse else None)


@torch.no_grad()
def predict_adaptive(model: HyDefNet, x: torch.Tensor, t_coarse: float = 0.05, grow: int = 1, batch: int = 16):
    """Returns (probability [N,H,W], coarse probability [N,h,w], stats: share of pixels given to the fine stream, boxes)."""
    assert model.fine_stride == 1, "adaptive inference is implemented for fine_stride = 1"
    model.eval(); c4 = CTX_FACTOR
    halo = int(np.ceil(model.fine_radius / c4))                       # halo of the fine stream, in cells
    n, _, h, w = x.shape; out = np.zeros((n, h, w), np.float32); coarse_all = []; fine_px = 0; n_box = 0
    for i0 in range(0, n, batch):
        xb = x[i0:i0 + batch]
        s = model.run_stem(xb); ctx, coarse = model.run_context(s); proj = model.ctx_proj(ctx)
        pc = torch.sigmoid(coarse[:, 0]); coarse_all.append(pc.numpy())
        act = (F.max_pool2d((pc > t_coarse).float().unsqueeze(1), 2 * grow + 1, 1, grow)[:, 0] > 0).numpy().astype(np.uint8) if grow else (pc > t_coarse).numpy().astype(np.uint8)
        hc, wc = act.shape[1:]
        for b in range(len(xb)):
            if not act[b].any():
                continue
            k, _, stats, _ = cv2.connectedComponentsWithStats(act[b], connectivity=8)
            for j in range(1, k):
                bx, by, bw, bh = stats[j, :4]; y0, y1, x0, x1 = by, by + bh, bx, bx + bw                # write region, in cells
                ey0, ey1, ex0, ex1 = max(0, y0 - halo), min(hc, y1 + halo), max(0, x0 - halo), min(wc, x1 + halo)   # fine region
                cy0, cy1, cx0, cx1 = max(0, ey0 - 1), min(hc, ey1 + 1), max(0, ex0 - 1), min(wc, ex1 + 1)           # + 1 cell for the upsampling
                up = F.interpolate(proj[b:b + 1, :, cy0:cy1, cx0:cx1], scale_factor=c4, mode="bilinear", align_corners=False)
                up = up[:, :, (ey0 - cy0) * c4:(ey0 - cy0) * c4 + (ey1 - ey0) * c4, (ex0 - cx0) * c4:(ex0 - cx0) * c4 + (ex1 - ex0) * c4]
                logit = model.run_fine(s[b:b + 1, :, ey0 * c4:ey1 * c4, ex0 * c4:ex1 * c4], up)[0, 0]
                p = torch.sigmoid(logit[(y0 - ey0) * c4:(y1 - ey0) * c4, (x0 - ex0) * c4:(x1 - ex0) * c4]).numpy()
                tgt = out[i0 + b, y0 * c4:y1 * c4, x0 * c4:x1 * c4]; np.maximum(tgt, p, out=tgt)
                fine_px += (ey1 - ey0) * (ex1 - ex0) * c4 * c4; n_box += 1
    return out, np.concatenate(coarse_all), {"fine_share": fine_px / float(n * h * w), "boxes_per_tile": n_box / float(n)}
