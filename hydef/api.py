"""High-level use: load a trained HyDef model and segment any grayscale inspection image.

    from hydef.api import HyDef
    det = HyDef.load("pretrained/hydef.pt")
    result = det.predict(image)            # image: uint8 [H, W]; result.mask, result.prob, result.defects
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
import torch

from .data import make_input
from .infer import predict_adaptive, predict_dense
from .model import HyDefNet, load_model
from .prior import pattern_prior, quantise


@dataclass
class Result:
    prob: np.ndarray                       # [H, W] probability of "defect"
    mask: np.ndarray                       # [H, W] bool
    defects: list = field(default_factory=list)   # one dict per blob: bbox (x0, y0, x1, y1), area, score
    info: dict = field(default_factory=dict)      # prior info (period found, noise level) and cascade statistics

    @property
    def reject(self) -> bool:
        return len(self.defects) > 0


class HyDef:
    def __init__(self, model, thr: float = 0.5, t_coarse: float = 0.05, with_prior: bool = True):
        self.model, self.thr, self.t_coarse, self.with_prior = model.eval(), thr, t_coarse, with_prior

    @classmethod
    def load(cls, path: str):
        model, extra = load_model(path)
        return cls(model, extra.get("thr", 0.5), extra.get("t_coarse", 0.05), extra.get("with_prior", True))

    def predict(self, image: np.ndarray, adaptive: bool = True, thr: float | None = None) -> Result:
        """image: uint8 [H, W]. Height and width are padded (reflection) to a multiple of 16 and cropped back."""
        assert image.ndim == 2 and image.dtype == np.uint8, "expected one uint8 grayscale image"
        h, w = image.shape; ph, pw = (-h) % 16, (-w) % 16
        img = np.pad(image, ((0, ph), (0, pw)), mode="reflect") if (ph or pw) else image
        info = {}
        if self.with_prior:
            prior, info = pattern_prior(img); x = make_input(img[None], quantise(prior)[None])
        else:
            x = make_input(img[None])
        if adaptive and isinstance(self.model, HyDefNet) and self.model.fine_stride == 1:
            prob, _, stats = predict_adaptive(self.model, x, self.t_coarse); info.update(stats)
        else:
            prob, _ = predict_dense(self.model, x)
        prob = prob[0, :h, :w]; thr = self.thr if thr is None else thr; mask = prob > thr
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        defects = [{"bbox": (int(s[0]), int(s[1]), int(s[0] + s[2]), int(s[1] + s[3])), "area": int(s[4]), "score": float(prob[lab == j].max())} for j, s in enumerate(stats) if j > 0]
        return Result(prob, mask, defects, info)
