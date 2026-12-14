"""Write and read datasets of synthetic tiles.

Layout of one split:   <root>/<split>/tiles.npz   images [N,H,W] uint8, labels [N,H,W] uint8 (0 background, k = defect k)
                       <root>/<split>/meta.json   one record per tile (family, noise, list of defects)
                       <root>/<split>/png/...     optional PNG export for viewing
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

from .scene import TRAIN_FAMILIES, UNSEEN_FAMILIES, make_tile


def build_split(root, split, families, n_per_family, size=256, seed=0, png=False, snr_min=8.0):
    rng = np.random.default_rng(seed); out = os.path.join(root, split); os.makedirs(out, exist_ok=True)
    images, labels, meta = [], [], []
    for i in range(n_per_family):
        for fam in families:
            t = make_tile(fam, rng, size, snr_min=snr_min)
            t["meta"]["name"] = f"{len(images):05d}"
            images.append(t["image"]); labels.append(t["label"]); meta.append(t["meta"])
    np.savez_compressed(os.path.join(out, "tiles.npz"), images=np.stack(images), labels=np.stack(labels))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f)
    if png:
        for sub in ("image", "mask"):
            os.makedirs(os.path.join(out, "png", sub), exist_ok=True)
        for im, lb, m in zip(images, labels, meta):
            cv2.imwrite(os.path.join(out, "png", "image", m["name"] + ".png"), im)
            cv2.imwrite(os.path.join(out, "png", "mask", m["name"] + ".png"), (lb > 0).astype(np.uint8) * 255)
    return len(images)


def build_dataset(root, n_train=200, n_val=40, n_test=100, n_unseen=100, size=256, seed=2026, png=False):
    """Six training families in train / val / test, and two held-out families in `unseen`. Counts are per family.
    The defaults and the seed give exactly the dataset of the paper (1200 / 240 / 600 / 200 tiles)."""
    counts = {
        "train": build_split(root, "train", TRAIN_FAMILIES, n_train, size, seed + 1, png),
        "val": build_split(root, "val", TRAIN_FAMILIES, n_val, size, seed + 2, png),
        "test": build_split(root, "test", TRAIN_FAMILIES, n_test, size, seed + 3, png),
    }
    if n_unseen:
        counts["unseen"] = build_split(root, "unseen", UNSEEN_FAMILIES, n_unseen, size, seed + 4, png)
    with open(os.path.join(root, "README.txt"), "w") as f:
        f.write("SYNTHETIC semiconductor inspection tiles made by hydef.synth. Not real wafer images.\n" + json.dumps(counts) + "\n")
    return counts


def load_split(root, split):
    z = np.load(os.path.join(root, split, "tiles.npz"))
    with open(os.path.join(root, split, "meta.json")) as f:
        meta = json.load(f)
    return z["images"], z["labels"], meta
