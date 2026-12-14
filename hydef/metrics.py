"""Metrics for small-defect segmentation, in the terms an inspection line uses.

  pixel level     IoU, Dice, precision, recall, accuracy, average precision
  defect level    a labelled defect is DETECTED when a predicted blob touches it (or its 1-pixel border) and that blob
                  is not oversized: its area is at most 4 x the area of the defects it touches + 16 pixels. The size
                  limit stops a detector from "finding" every defect by marking the whole tile.
                  escape rate   = missed defects / all defects                (also per size class)
                  a predicted blob is a FALSE ALARM when it has no pixel within 2 pixels of any labelled defect, or
                  when it is oversized
                  false alarms per tile, defect-level precision and F1
  tile level      a tile is REJECTED when it contains any predicted blob
                  overkill rate = rejected defect-free tiles / defect-free tiles
                  tile escape   = defective tiles that are not rejected / defective tiles
"""
from __future__ import annotations

import cv2
import numpy as np

from .synth.scene import SIZE_BINS

SIZES = tuple(n for n, _, _ in SIZE_BINS)
THRESHOLDS = np.array([0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999])
OVERSIZE_FACTOR, OVERSIZE_EXTRA = 4.0, 16.0


class GroundTruth:
    """Labels of one split, pre-processed once so that many thresholds and many models can be scored quickly."""

    def __init__(self, labels: np.ndarray, metas: list):
        self.labels = labels; self.gt = labels > 0; self.n = len(labels)
        k3, k5 = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)
        self.near = np.stack([cv2.dilate(g.astype(np.uint8), k5) > 0 for g in self.gt])
        self.family = [m["family"] for m in metas]
        self.has_defect = np.array([len(m["defects"]) > 0 for m in metas])
        self.inst = []; self.foot_id = np.zeros(labels.shape, np.int32); areas = []
        for i, m in enumerate(metas):
            for d in m["defects"]:
                x0, y0, x1, y1 = d["bbox"]; y0, x0 = max(0, y0 - 1), max(0, x0 - 1); y1, x1 = min(labels.shape[1], y1 + 1), min(labels.shape[2], x1 + 1)
                foot = cv2.dilate((labels[i, y0:y1, x0:x1] == d["id"]).astype(np.uint8), k3) > 0
                self.inst.append({"tile": i, "id": d["id"], "family": m["family"], "type": d["type"], "size": d["size"], "area": d["area"], "snr": d["snr"], "box": (y0, y1, x0, x1), "foot": foot})
                self.foot_id[i, y0:y1, x0:x1][foot] = len(self.inst); areas.append(int(foot.sum()))
        self.foot_area = np.array(areas, float)
        self.inst_size = np.array([r["size"] for r in self.inst])

    def instance_scores(self, score: np.ndarray) -> np.ndarray:
        """Highest value of `score` on (or within 1 pixel of) every labelled defect."""
        out = np.zeros(len(self.inst), np.float32)
        for j, r in enumerate(self.inst):
            y0, y1, x0, x1 = r["box"]; out[j] = score[r["tile"], y0:y1, x0:x1][r["foot"]].max()
        return out

    def detect(self, pred: np.ndarray):
        """pred: bool [N,H,W]. Returns (hit per labelled defect, false alarms per tile, matched blobs, rejected tiles)."""
        hit = np.zeros(len(self.inst), bool); fa = np.zeros(self.n, int); flagged = np.zeros(self.n, bool); n_match = 0
        for i in np.nonzero(pred.reshape(self.n, -1).any(1))[0]:
            n, lab, stats, _ = cv2.connectedComponentsWithStats(pred[i].astype(np.uint8), connectivity=8)
            flagged[i] = True; area = stats[:, cv2.CC_STAT_AREA]
            ok_near = np.zeros(n, bool); ok_near[np.unique(lab[self.near[i] & pred[i]])] = True
            m = pred[i] & (self.foot_id[i] > 0); touched = {}
            if m.any():
                for code in np.unique(lab[m].astype(np.int64) * 1_000_000 + self.foot_id[i][m]):
                    touched.setdefault(int(code // 1_000_000), []).append(int(code % 1_000_000) - 1)
            for c in range(1, n):
                ids = touched.get(c)
                if ids:
                    if area[c] <= OVERSIZE_FACTOR * self.foot_area[ids].sum() + OVERSIZE_EXTRA:
                        hit[ids] = True; n_match += 1
                    else:
                        fa[i] += 1                                    # a blob far larger than the defects under it
                elif not ok_near[c]:
                    fa[i] += 1
        return hit, fa, n_match, flagged

    def evaluate(self, prob: np.ndarray, thr: float) -> dict:
        pred = prob > thr
        tp = int((pred & self.gt).sum()); fp = int((pred & ~self.gt).sum()); fn = int((~pred & self.gt).sum()); tn = pred.size - tp - fp - fn
        hit, fa, n_match, flagged = self.detect(pred)
        n_fa = int(fa.sum()); n_inst = len(self.inst); rec = float(hit.mean()) if n_inst else 0.0
        prec = n_match / max(1, n_match + n_fa); good = ~self.has_defect
        res = {
            "thr": float(thr),
            "iou": tp / max(1, tp + fp + fn), "dice": 2 * tp / max(1, 2 * tp + fp + fn), "pix_precision": tp / max(1, tp + fp), "pix_recall": tp / max(1, tp + fn),
            "pix_accuracy": (tp + tn) / pred.size,
            "recall": rec, "escape": 1.0 - rec, "precision": prec, "f1": 2 * prec * rec / max(1e-9, prec + rec),
            "fa_per_tile": n_fa / self.n, "n_false_alarms": n_fa, "n_defects": n_inst, "n_detected": int(hit.sum()),
            "overkill": float(flagged[good].mean()) if good.any() else 0.0,
            "tile_escape": float((~flagged[self.has_defect]).mean()) if self.has_defect.any() else 0.0,
        }
        for s in SIZES:
            sel = self.inst_size == s
            res[f"escape_{s}"] = float(1.0 - hit[sel].mean()) if sel.any() else float("nan")
            res[f"n_{s}"] = int(sel.sum())
        self._last = (float(thr), hit, fa, flagged)
        return res

    def sweep(self, prob: np.ndarray, thresholds=THRESHOLDS) -> list:
        return [self.evaluate(prob, float(t)) for t in thresholds]

    def details(self, prob: np.ndarray, thr: float) -> dict:
        """Break-down of one operating point: escape per family / defect type / SNR band, false alarms per family."""
        hit, fa, _, flagged = self.detect(prob > thr)
        out = {}
        for key in ("family", "type"):
            vals = np.array([r[key] for r in self.inst])
            out["by_" + key] = {v: {"n": int((vals == v).sum()), "escape": float(1.0 - hit[vals == v].mean())} for v in sorted(set(vals))}
        snr = np.array([r["snr"] for r in self.inst]); out["by_snr"] = {}
        for lo, hi in ((8, 12), (12, 18), (18, 30), (30, 60), (60, 10 ** 6)):
            sel = (snr >= lo) & (snr < hi)
            out["by_snr"][f"{lo}-{hi if hi < 10 ** 6 else 'up'}"] = {"n": int(sel.sum()), "escape": float(1.0 - hit[sel].mean()) if sel.any() else float("nan")}
        fam = np.array(self.family); out["fa_by_family"] = {}
        for f in sorted(set(self.family)):
            sel = fam == f; good = sel & ~self.has_defect
            out["fa_by_family"][f] = {"fa_per_tile": float(fa[sel].mean()), "overkill": float(flagged[good].mean()) if good.any() else 0.0, "tiles": int(sel.sum())}
        out["hit"] = hit
        return out

    def average_precision(self, prob: np.ndarray, bins: int = 2000) -> float:
        """Pixel-level average precision from a histogram of the scores."""
        q = np.clip((prob * bins).astype(np.int32), 0, bins - 1)
        pos = np.bincount(q[self.gt], minlength=bins)[::-1].cumsum(); allp = np.bincount(q.ravel(), minlength=bins)[::-1].cumsum()
        prec = pos / np.maximum(allp, 1); rec = pos / max(1, int(self.gt.sum()))
        return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def best_threshold(sweep: list, key: str = "f1") -> dict:
    return max(sweep, key=lambda r: r[key])


def at_overkill(sweep: list, limit: float) -> dict:
    """Lowest-escape operating point whose tile-level overkill does not exceed `limit`."""
    ok = [r for r in sweep if r["overkill"] <= limit]
    return min(ok, key=lambda r: (r["escape"], r["thr"])) if ok else max(sweep, key=lambda r: r["thr"])
