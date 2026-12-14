"""Losses.

Defect pixels are about one in a thousand, so the base loss for every network is the focal loss (Lin et al. 2017)
divided by the number of defect pixels, plus a Dice term.

plain        focal + Dice. Every defect pixel has the same weight, so a 4-pixel defect weighs 1/100 of a 400-pixel one.
size_aware   the HyDef loss:
               * the focal term weights defect pixels by sqrt(A_ref / area), so small defects are not outvoted
               * Dice on the whole batch
               * a per-defect recall term: every defect counts once, whatever its area
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    return 1.0 - (2.0 * (p * target).sum() + eps) / (p.sum() + target.sum() + eps)


def focal_loss(logits, target, weight=None, gamma=2.0, alpha=0.5, min_pos=32.0):
    """Sum of alpha_t (1 - p_t)^gamma BCE over all pixels, divided by the (weighted) number of defect pixels."""
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits); pt = p * target + (1 - p) * (1 - target)
    loss = (alpha * target + (1 - alpha) * (1 - target)) * (1 - pt).pow(gamma) * bce
    if weight is not None:
        loss = loss * weight
    return loss.sum() / torch.clamp(target.sum(), min=min_pos)


def plain_loss(logits, target):
    return focal_loss(logits, target) + dice_loss(logits, target)


def size_weights(inst, a_ref=64.0, w_max=6.0):
    """Per-pixel weight: 1 on background, sqrt(a_ref / area of the defect the pixel belongs to) on defects (1..w_max)."""
    ids, inv, counts = torch.unique(inst, return_inverse=True, return_counts=True)
    area = counts[inv].float()
    w = torch.clamp(torch.sqrt(a_ref / area), 1.0, w_max)
    return torch.where(inst > 0, w, torch.ones_like(w)), ids, inv


def instance_recall_loss(logits, inst, ids, inv):
    """Mean over defects of (1 - soft recall of that defect)."""
    if ids.numel() == 0 or (ids.numel() == 1 and ids[0] == 0):
        return logits.sum() * 0.0
    p = torch.sigmoid(logits).reshape(-1); inv = inv.reshape(-1)
    s = torch.zeros(ids.numel(), device=p.device).scatter_add_(0, inv, p)
    n = torch.zeros(ids.numel(), device=p.device).scatter_add_(0, inv, torch.ones_like(p))
    keep = ids > 0
    return (1.0 - s[keep] / n[keep]).mean()


def hydef_loss(fine, coarse, inst, cell=4, mode="size_aware", lam_inst=0.5, lam_coarse=0.5, w_max=6.0):
    """fine [B,1,H,W] logits, coarse [B,1,H/cell,W/cell] logits or None, inst [B,H,W] instance ids (0 background, unique per defect)."""
    target = (inst > 0).float().unsqueeze(1)
    parts = {}
    if mode == "size_aware":
        w, ids, inv = size_weights(inst, w_max=w_max)
        parts["focal"] = focal_loss(fine, target, w.unsqueeze(1))
        parts["dice"] = dice_loss(fine, target)
        parts["inst"] = lam_inst * instance_recall_loss(fine.squeeze(1), inst, ids, inv)
    else:
        parts["focal"] = focal_loss(fine, target); parts["dice"] = dice_loss(fine, target)
    if coarse is not None:
        tc = F.max_pool2d(target, cell)                              # a cell is positive when any of its pixels is
        parts["coarse"] = lam_coarse * (focal_loss(coarse, tc, alpha=0.75 if mode == "size_aware" else 0.5) + dice_loss(coarse, tc))
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}
