"""Tiles in memory, the cached pattern prior, network inputs and the training crop sampler."""
from __future__ import annotations

import os

import numpy as np
import torch

from .prior import pattern_prior, quantise
from .synth.dataset import load_split

IMG_MEAN, IMG_STD = 0.4, 0.25


def compute_priors(images: np.ndarray, log=None) -> np.ndarray:
    out = np.zeros((len(images), 3) + images.shape[1:], np.int8)
    for i, im in enumerate(images):
        out[i] = quantise(pattern_prior(im)[0])
        if log and (i + 1) % 200 == 0:
            log(f"  prior {i + 1}/{len(images)}")
    return out


def make_input(image_u8, prior_q=None) -> torch.Tensor:
    """uint8 image [..., H, W] and int8 prior [..., 3, H, W] -> float input [..., 1 or 4, H, W]."""
    img = (torch.as_tensor(image_u8).float() / 255.0 - IMG_MEAN) / IMG_STD
    if prior_q is None:
        return img.unsqueeze(-3)
    p = torch.as_tensor(prior_q).float() / 8.0
    z_lat = torch.clamp(p[..., 0, :, :] / 4.0, -3, 3); u = torch.clamp(p[..., 1, :, :] / 4.0, 0, 3); z_ring = torch.clamp(p[..., 2, :, :] / 4.0, -3, 3)
    return torch.stack([img, z_lat, u, z_ring], dim=-3)


class TileSet:
    """One split held in memory: images uint8 [N,H,W], labels uint8 [N,H,W], prior int8 [N,3,H,W], meta list."""

    def __init__(self, root, split, with_prior=True, limit=None, log=None):
        self.images, self.labels, self.meta = load_split(root, split)
        if limit:
            self.images, self.labels, self.meta = self.images[:limit], self.labels[:limit], self.meta[:limit]
        self.prior = None
        if with_prior:
            path = os.path.join(root, split, "prior.npy")
            if os.path.exists(path):
                self.prior = np.load(path)[:len(self.images)]
            if self.prior is None or len(self.prior) < len(self.images):
                self.prior = compute_priors(self.images, log)
                if not limit:
                    np.save(path, self.prior)
        self.defects = [(i, d["id"], (d["bbox"][1] + d["bbox"][3]) // 2, (d["bbox"][0] + d["bbox"][2]) // 2) for i, m in enumerate(self.meta) for d in m["defects"]]

    def __len__(self):
        return len(self.images)

    def inputs(self, idx, with_prior=True) -> torch.Tensor:
        idx = np.asarray(idx)
        return make_input(self.images[idx], self.prior[idx] if (with_prior and self.prior is not None) else None)

    def sample(self, rng, batch=8, crop=96, p_defect=0.6, with_prior=True, augment=True):
        """Training batch: x [B,C,crop,crop] float, inst [B,crop,crop] long (0 background, ids unique within the batch)."""
        n, h, w = self.images.shape
        imgs = np.zeros((batch, crop, crop), np.uint8); labs = np.zeros((batch, crop, crop), np.int64)
        pri = np.zeros((batch, 3, crop, crop), np.int8) if (with_prior and self.prior is not None) else None
        for b in range(batch):
            if self.defects and rng.random() < p_defect:
                i, _, cy, cx = self.defects[int(rng.integers(len(self.defects)))]
                # the defect may sit anywhere in the crop: a defect that is always near the centre would be a cue to cheat with
                y0 = int(np.clip(cy - rng.integers(4, crop - 4), 0, h - crop)); x0 = int(np.clip(cx - rng.integers(4, crop - 4), 0, w - crop))
            else:
                i = int(rng.integers(n)); y0 = int(rng.integers(0, h - crop + 1)); x0 = int(rng.integers(0, w - crop + 1))
            im = self.images[i, y0:y0 + crop, x0:x0 + crop]; lb = self.labels[i, y0:y0 + crop, x0:x0 + crop].astype(np.int64)
            pr = self.prior[i, :, y0:y0 + crop, x0:x0 + crop] if pri is not None else None
            if augment:
                k = int(rng.integers(4)); fl = rng.random() < 0.5
                im = np.rot90(im, k); lb = np.rot90(lb, k)
                if pr is not None:
                    pr = np.rot90(pr, k, axes=(1, 2))
                if fl:
                    im = im[:, ::-1]; lb = lb[:, ::-1]
                    if pr is not None:
                        pr = pr[:, :, ::-1]
            imgs[b] = im; labs[b] = np.where(lb > 0, lb + 256 * (b + 1), 0)
            if pri is not None:
                pri[b] = pr
        x = make_input(imgs, pri)
        if augment:                                                   # small gain and offset change of the image channel only
            g = torch.as_tensor(rng.uniform(0.9, 1.1, (batch, 1, 1))).float(); o = torch.as_tensor(rng.uniform(-0.12, 0.12, (batch, 1, 1))).float()
            x[:, 0] = x[:, 0] * g + o
        return x, torch.as_tensor(labs)
