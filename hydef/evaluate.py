"""Evaluation protocol: thresholds are chosen on the validation split and then applied, unchanged, to the test split."""
from __future__ import annotations

import time

import numpy as np
import torch

from .data import TileSet
from .infer import predict_adaptive, predict_dense
from .metrics import SIZES, THRESHOLDS, GroundTruth, at_overkill, best_threshold


def choose_thresholds(model, val: TileSet, with_prior=True, max_extra_escape=0.005):
    """Fine threshold: best defect-level F1 on validation. Coarse threshold (two-exit models): the largest one that
    loses at most `max_extra_escape` of the validation defects that the dense fine exit finds."""
    gt = GroundTruth(val.labels, val.meta)
    prob, coarse = predict_dense(model, val.inputs(np.arange(len(val)), with_prior))
    sweep = gt.sweep(prob); best = best_threshold(sweep); thr = best["thr"]
    out = {"thr": thr, "val": best, "thr_overkill5": at_overkill(sweep, 0.05)["thr"], "thr_overkill1": at_overkill(sweep, 0.01)["thr"]}
    if coarse is not None:
        cell = prob.shape[-1] // coarse.shape[-1]
        grown = torch.nn.functional.max_pool2d(torch.as_tensor(coarse).unsqueeze(1), 3, 1, 1)[:, 0].numpy()   # the cascade grows active cells by one
        cover = gt.instance_scores(np.repeat(np.repeat(grown, cell, 1), cell, 2))
        found = gt.detect(prob > thr)[0]
        t_coarse = 0.005
        for t in (0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.075, 0.05, 0.03, 0.02, 0.01, 0.005):
            if (found & (cover <= t)).sum() <= max_extra_escape * max(1, found.sum()):
                t_coarse = t; break
        out["t_coarse"] = t_coarse
    return out


def evaluate(model, data: TileSet, thr: float, with_prior=True, t_coarse=None, adaptive=False, extra_thresholds=None, sweep=True):
    """Full report of one model on one split at fixed thresholds. Returns (dict, probability maps)."""
    gt = GroundTruth(data.labels, data.meta); x = data.inputs(np.arange(len(data)), with_prior)
    t0 = time.time()
    if adaptive:
        prob, coarse, stats = predict_adaptive(model, x, t_coarse)
    else:
        (prob, coarse), stats = predict_dense(model, x), {}
    seconds = time.time() - t0
    res = report(gt, prob, thr, extra_thresholds, sweep)
    res.update(ms_per_tile=1000 * seconds / len(data), **stats)
    return res, prob


def report(gt: GroundTruth, prob: np.ndarray, thr: float, extra_thresholds=None, sweep=True) -> dict:
    res = gt.evaluate(prob, thr); det = gt.details(prob, thr); det["hits"] = det.pop("hit").astype(int).tolist()   # one 0/1 per labelled defect
    res.update(ap=gt.average_precision(prob), **det)
    if sweep:
        res["sweep"] = gt.sweep(prob, THRESHOLDS)
    for name, t in (extra_thresholds or {}).items():
        r = gt.evaluate(prob, t); res[name] = {k: r[k] for k in ("thr", "escape", "overkill", "fa_per_tile", "f1", "iou") + tuple(f"escape_{s}" for s in SIZES)}
    return res
