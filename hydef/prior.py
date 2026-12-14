"""Pattern-reference prior: a training-free estimate of what every pixel should look like, taken from the image itself.

Inspection tools compare a cell with its neighbours (cell-to-cell) because most patterns repeat. This module does the
same without any reference image:

  1. find the lag vectors at which the image repeats (peaks of its autocorrelation)
  2. build a reference as the pixel-wise median of the image shifted by those lags (a defect does not repeat, so the
     median rejects it)
  3. return the residual and its reliability, both in units of the noise level

      z_lat   (image - lattice reference) / sigma       large where the image differs from its own repetition
      u_lat   spread of the shifted copies / sigma      about 1 where the pattern really repeats, large where it does not
      z_ring  (image - ring reference) / sigma          reference from 8 neighbours at a fixed distance (local background)

When no repetition is found (bare film, random routing) the lattice reference falls back to the ring reference.
The three maps are extra input channels of the network; `prior_score` turns them into a classical detector.
"""
from __future__ import annotations

import cv2
import numpy as np

RING = [(0.0, 5.0), (5.0, 0.0), (4.0, 4.0), (4.0, -4.0)]            # (dy, dx); the negatives are added automatically
_ORDER8 = 1.704                                                    # E[x(7) - x(2)] of 8 standard normal samples


def estimate_sigma(img: np.ndarray) -> float:
    """Robust noise level from the diagonal Haar detail (median absolute deviation)."""
    h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
    a = img[0:h:2, 0:w:2]; b = img[0:h:2, 1:w:2]; c = img[1:h:2, 0:w:2]; d = img[1:h:2, 1:w:2]
    hh = (a - b - c + d) / 2.0
    return float(1.4826 * np.median(np.abs(hh - np.median(hh)))) + 1e-6


def find_lags(img: np.ndarray, max_lag: int = 48, n_lags: int = 4, min_lag: float = 4.0, thresh: float = 0.5):
    """Lag vectors (dy, dx) at which the image repeats, strongest first, and their autocorrelation values (0..1)."""
    h, w = img.shape
    g = cv2.GaussianBlur(img, (0, 0), 1.0); g = g - cv2.GaussianBlur(g, (0, 0), 12.0)          # drop white noise and illumination
    g = g - g.mean()
    f = np.fft.rfft2(g, s=(2 * h, 2 * w)); acf = np.fft.irfft2(f * np.conj(f), s=(2 * h, 2 * w))
    L = min(max_lag, h // 3, w // 3)
    acf = np.fft.fftshift(acf)[h - L:h + L + 1, w - L:w + L + 1]
    yy, xx = np.mgrid[-L:L + 1, -L:L + 1]
    a = acf / ((h - np.abs(yy)) * (w - np.abs(xx)))                                           # unbiased: divide by the overlap
    a = a / (a[L, L] + 1e-12)
    rad = np.hypot(yy, xx)
    ok = ((yy > 0) | ((yy == 0) & (xx > 0))) & (rad >= min_lag) & (a >= thresh)               # half plane: -v comes for free
    lags, vals = [], []
    cand = np.argwhere(ok)
    if len(cand):
        cand = cand[np.argsort(-(a[ok] - 0.1 * rad[ok] / L))]                                 # strong first, short lags preferred
        for iy, ix in cand:
            dy, dx = float(iy - L), float(ix - L)
            if any(min(np.hypot(dy - py, dx - px), np.hypot(dy + py, dx + px)) < min_lag for py, px in lags):
                continue
            if sum(abs(dy * py + dx * px) > 0.97 * np.hypot(dy, dx) * np.hypot(py, px) for py, px in lags) >= 2:
                continue                                                                      # at most two lags per direction
            if 0 < iy < 2 * L and 0 < ix < 2 * L:                                             # sub-pixel refinement (parabola)
                c0 = a[iy, ix]
                for axis in (0, 1):
                    m, p = (a[iy - 1, ix], a[iy + 1, ix]) if axis == 0 else (a[iy, ix - 1], a[iy, ix + 1])
                    den = m - 2 * c0 + p
                    off = float(np.clip(0.5 * (m - p) / den, -0.5, 0.5)) if den < -1e-9 else 0.0
                    if axis == 0:
                        dy += off
                    else:
                        dx += off
            lags.append((dy, dx)); vals.append(float(a[iy, ix]))
            if len(lags) >= n_lags:
                break
    return lags, vals


def _shift(img, dy, dx):
    """img sampled at (y + dy, x + dx); NaN where that falls outside the image."""
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=float("nan"))


def _reference(img, lags):
    """Median and spread of the image shifted by +-v for every lag v. Near a border the missing copy is replaced by 2v."""
    copies = []
    for dy, dx in lags:
        p, n = _shift(img, dy, dx), _shift(img, -dy, -dx)
        bad_n, bad_p = np.isnan(n), np.isnan(p)
        if bad_n.any():
            p2 = _shift(img, 2 * dy, 2 * dx); n = np.where(bad_n, np.where(np.isnan(p2), p, p2), n)
        if bad_p.any():
            n2 = _shift(img, -2 * dy, -2 * dx); p = np.where(bad_p, np.where(np.isnan(n2), n, n2), p)
        copies += [np.where(np.isnan(p), img, p), np.where(np.isnan(n), img, n)]
    s = _sort8(copies)
    return 0.5 * (s[3] + s[4]), (s[6] - s[1]) / _ORDER8


_NET8 = ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (1, 2), (5, 6), (0, 4), (3, 7), (1, 5), (2, 6), (1, 4), (3, 6), (2, 4), (3, 5), (3, 4))


def _sort8(a):
    """Sort eight arrays element-wise with a 19-comparator network (much faster than np.sort on a short axis)."""
    a = list(a)
    for i, j in _NET8:
        lo = np.minimum(a[i], a[j]); a[j] = np.maximum(a[i], a[j]); a[i] = lo
    return a


def pattern_prior(img_u8: np.ndarray, max_lag: int = 48):
    """Returns (prior [3,H,W] float32 = z_lat, u_lat, z_ring; info dict). Input: uint8 or float image, any size."""
    img = img_u8.astype(np.float32) / (255.0 if img_u8.dtype == np.uint8 else 1.0)
    sigma = estimate_sigma(img)
    lags, vals = find_lags(img, max_lag=max_lag)
    ring_med, ring_spread = _reference(img, RING)
    if lags:
        n0 = len(lags)
        while len(lags) < 4:                                       # fewer than four lags found: add their multiples
            m = len(lags) // n0 + 1; lags.append((m * lags[len(lags) % n0][0], m * lags[len(lags) % n0][1]))
        med, spread = _reference(img, lags[:4])
    else:
        med, spread = ring_med, ring_spread
    z_lat = (img - med) / sigma; u_lat = spread / sigma; z_ring = (img - ring_med) / sigma
    info = {"sigma": sigma * 255.0, "periodic": bool(vals), "lags": [(round(a, 2), round(b, 2)) for a, b in lags[:4]], "acf": [round(v, 3) for v in vals]}
    return np.stack([z_lat, u_lat, z_ring]).astype(np.float32), info


def quantise(prior: np.ndarray) -> np.ndarray:
    """int8 storage: steps of 1/8 sigma, range +-15.9 sigma."""
    return np.clip(np.round(prior * 8.0), -127, 127).astype(np.int8)


def prior_score(prior: np.ndarray, smooth: float = 0.8) -> np.ndarray:
    """Classical detector built from the prior alone: smoothed |z_lat|, discounted where the reference is unreliable."""
    z = prior[0] / np.maximum(prior[1], 1.0)
    return np.abs(cv2.GaussianBlur(z, (0, 0), smooth)) if smooth > 0 else np.abs(z)
