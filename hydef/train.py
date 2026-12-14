"""Training loop. `fit` trains any segmentation network that returns fine logits or (fine logits, coarse logits)."""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from .data import TileSet
from .infer import predict_dense
from .loss import hydef_loss, plain_loss
from .metrics import GroundTruth, best_threshold


def _val_subset(val: TileSet, n: int):
    idx = np.linspace(0, len(val) - 1, min(n, len(val))).round().astype(int)
    return idx, GroundTruth(val.labels[idx], [val.meta[i] for i in idx])


def fit(model, train: TileSet, val: TileSet, iters=2500, batch=8, crop=96, lr=2e-3, weight_decay=1e-4, warmup=100, loss_mode="size_aware",
        p_defect=0.6, with_prior=True, seed=0, eval_every=250, val_tiles=60, cell=4, log=print, lam_inst=0.5, lam_coarse=0.5, w_max=6.0):
    """Returns the training history: list of dicts(iter, train_loss, val_loss, val_f1, val_escape, val_fa, seconds)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, i / iters))))
    vidx, vgt = _val_subset(val, val_tiles); vx = val.inputs(vidx, with_prior); vt = torch.as_tensor((val.labels[vidx] > 0).astype(np.float32))
    hist, run, t0 = [], [], time.time()
    for it in range(1, iters + 1):
        model.train()
        x, inst = train.sample(rng, batch, crop, p_defect, with_prior)
        out = model(x); fine, coarse = out if isinstance(out, tuple) else (out, None)
        loss, _ = hydef_loss(fine, coarse, inst, cell=cell, mode=loss_mode, lam_inst=lam_inst, lam_coarse=lam_coarse, w_max=w_max)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); sched.step()
        run.append(float(loss.detach()))
        if it % eval_every == 0 or it == iters:
            prob, _ = predict_dense(model, vx)
            p = torch.as_tensor(prob).clamp(1e-6, 1 - 1e-6)
            vloss = float(plain_loss(torch.log(p / (1 - p)), vt))        # the same plain focal + Dice for every model, for comparison
            b = best_threshold(vgt.sweep(prob))
            hist.append({"iter": it, "train_loss": float(np.mean(run)), "val_loss": vloss, "val_f1": b["f1"], "val_escape": b["escape"], "val_fa": b["fa_per_tile"], "val_iou": b["iou"], "seconds": time.time() - t0})
            log(f"  it {it:5d}  train {np.mean(run):.4f}  val loss {vloss:.4f}  val F1 {b['f1']:.3f}  escape {b['escape']:.3f}  FA/tile {b['fa_per_tile']:.2f}  IoU {b['iou']:.3f}  [{time.time() - t0:.0f}s]")
            run = []
    model.eval()
    return hist
