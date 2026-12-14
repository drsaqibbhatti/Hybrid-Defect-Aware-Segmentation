"""Synthetic semiconductor inspection tiles with small defects.

Every tile is SYNTHETIC. Nothing here is a real wafer image.

A tile is built in four steps:

  1. layout     a binary pattern drawn at 4x resolution (lines, holes, routing, memory cells, bumps, ...)
  2. defects    geometric defects edit the layout (bridge, open, mouse bite, spur, pinhole, island, missing or
                undersized element); photometric defects are added to the image (particle, scratch, stain)
  3. imaging    SEM-style (edge brightening), optical bright-field or dark-field rendering, texture, illumination
  4. noise      shot noise (Poisson) plus read noise (Gaussian)

The label of a defect is the set of pixels where that defect changes the noise-free image by at least half of its
peak change (its full-width-at-half-maximum footprint) and by at least 0.035 on the 0..1 scale. A defect is kept only when it is detectable in principle:
its matched-filter signal-to-noise ratio at the noise level of the tile must be at least `snr_min`, and its peak change
must be at least six times the standard deviation of the surface texture (grain), so that texture is not a defect.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

SS = 4                      # layout supersampling
SIZE_BINS = (("tiny", 0, 16), ("small", 17, 64), ("medium", 65, 256), ("large", 257, 10 ** 9))   # area in px^2: fits in a 4x4, 8x8, 16x16 cell, or larger


def size_class(area: int) -> str:
    for name, lo, hi in SIZE_BINS:
        if lo <= area <= hi:
            return name
    return "tiny"


# ------------------------------------------------------------------------------------------------ helpers
def _field(rng, shape, corr, amp):
    """Smooth random field with standard deviation `amp` and correlation length `corr` (pixels)."""
    if amp <= 0:
        return np.zeros(shape, np.float32)
    k = max(1, int(corr // 3))                                   # build at low resolution when corr is large
    small = (max(4, shape[0] // k + 2), max(4, shape[1] // k + 2))
    f = cv2.GaussianBlur(rng.normal(0, 1, small).astype(np.float32), (0, 0), max(corr / k, 0.6))
    if k > 1:
        f = cv2.resize(f, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    else:
        f = f[:shape[0], :shape[1]]
    return (f * (amp / (float(f.std()) + 1e-9))).astype(np.float32)


def _rough(rng, n, sigma, corr):
    r = ndi.gaussian_filter1d(rng.normal(0, 1, n + 8 * int(corr + 1)), max(corr, 0.5))[4 * int(corr + 1):][:n]
    return (r / (r.std() + 1e-9) * sigma).astype(np.float32)


def _canvas(h, w):
    return np.zeros((h * SS, w * SS), np.uint8)


def _pt(x, y):
    return int(round(x * SS)), int(round(y * SS))


def _disc(c, x, y, r, val, ecc=0.0, ang=0.0):
    cv2.ellipse(c, _pt(x, y), (max(1, int(round(r * (1 + ecc) * SS))), max(1, int(round(r * (1 - ecc) * SS)))), ang, 0, 360, int(val), -1)


def _bar(c, x, y, nx, ny, half_len, half_wid, val):
    """Filled rectangle centred at (x, y), long axis along the unit vector (nx, ny)."""
    tx, ty = -ny, nx
    pts = [(x + sx * nx * half_len + sy * tx * half_wid, y + sx * ny * half_len + sy * ty * half_wid) for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    cv2.fillPoly(c, [np.array([_pt(px, py) for px, py in pts], np.int32)], int(val))


# ------------------------------------------------------------------------------------------------ layouts
def layout_lines(rng, h, w, angle=None):
    pitch = rng.uniform(10, 24); cd = pitch * rng.uniform(0.42, 0.55)
    ler, corr = rng.uniform(0.2, 0.45), rng.uniform(5, 12)
    big = int(np.ceil(1.5 * max(h, w))) if angle is not None else max(h, w)
    c = _canvas(big, big)
    ys = np.arange(-4, big + 5, 2, dtype=np.float32)
    x = rng.uniform(-pitch, 0)
    while x < big + pitch:
        le = x - cd / 2 + _rough(rng, len(ys), ler, corr / 2); ri = x + cd / 2 + _rough(rng, len(ys), ler, corr / 2)
        pts = np.concatenate([np.stack([le, ys], 1), np.stack([ri, ys], 1)[::-1]])
        cv2.fillPoly(c, [np.round(pts * SS).astype(np.int32)], 255)
        x += pitch
    if angle is None:
        return np.ascontiguousarray(c.T) if rng.random() < 0.5 else c
    m = cv2.getRotationMatrix2D((big * SS / 2, big * SS / 2), angle, 1.0)
    c = cv2.warpAffine(c, m, (big * SS, big * SS), flags=cv2.INTER_LINEAR)
    o = (big - h) // 2 * SS
    return np.ascontiguousarray((c[o:o + h * SS, o:o + w * SS] > 127).astype(np.uint8) * 255)


def layout_diag(rng, h, w):
    return layout_lines(rng, h, w, angle=float(rng.uniform(15, 75) * rng.choice([-1, 1])))


def _dots(rng, h, w, pitch, fill, hexa, cdu=0.03, jitter=0.3):
    r0 = pitch * fill; c = _canvas(h, w)
    dy = pitch * (0.866 if hexa else 1.0)
    y = rng.uniform(-pitch, 0); row = 0; x0 = rng.uniform(-pitch, 0)
    while y < h + pitch:
        x = x0 + (pitch / 2 if (hexa and row % 2) else 0.0)
        while x < w + pitch:
            _disc(c, x + rng.normal(0, jitter), y + rng.normal(0, jitter), r0 * (1 + rng.normal(0, cdu)), 255, ecc=float(np.clip(rng.normal(0, 0.03), -0.05, 0.05)), ang=float(rng.uniform(0, 180)))
            x += pitch
        y += dy; row += 1
    return c


def layout_holes(rng, h, w):
    return _dots(rng, h, w, rng.uniform(12, 24), rng.uniform(0.24, 0.32), hexa=rng.random() < 0.4)


def layout_pillars(rng, h, w):
    return _dots(rng, h, w, rng.uniform(10, 18), rng.uniform(0.26, 0.34), hexa=True)


def layout_bumps(rng, h, w):
    return _dots(rng, h, w, rng.uniform(26, 44), rng.uniform(0.27, 0.36), hexa=rng.random() < 0.3, cdu=0.02, jitter=0.2)


def layout_memory(rng, h, w):
    px, py = rng.uniform(7, 11), rng.uniform(10, 16)
    ew, eh = px * rng.uniform(0.5, 0.62) / 2, py * rng.uniform(0.55, 0.7) / 2
    tilt = float(rng.uniform(-20, 20)); c = _canvas(h, w)
    y = rng.uniform(-py, 0); row = 0; x0 = rng.uniform(-px, 0)
    while y < h + py:
        x = x0 + (px / 2 if row % 2 else 0.0)
        while x < w + px:
            cv2.ellipse(c, _pt(x, y), (max(1, int(round(ew * SS))), max(1, int(round(eh * SS)))), tilt, 0, 360, 255, -1)
            x += px
        y += py; row += 1
    return np.ascontiguousarray(c.T) if rng.random() < 0.5 else c


def layout_logic(rng, h, w):
    t = rng.uniform(10, 16); wd = t * rng.uniform(0.42, 0.55); c = _canvas(h, w)
    tracks = []; y = rng.uniform(-t, 0)
    while y < h + t:
        segs = []; x = rng.uniform(-30, 10)
        while x < w + 10:
            ln = rng.uniform(18, 110)
            cv2.rectangle(c, _pt(x, y - wd / 2), _pt(x + ln, y + wd / 2), 255, -1)
            if rng.random() < 0.25:                                   # landing pad at the end of a wire
                s = wd * rng.uniform(0.75, 0.95)
                cv2.rectangle(c, _pt(x + ln - 2 * s, y - s), _pt(x + ln, y + s), 255, -1)
            segs.append((x, x + ln)); x += ln + rng.uniform(wd + 3, 34)
        tracks.append((y, segs)); y += t
    for _ in range(int(len(tracks) * rng.uniform(1.0, 2.2))):         # vertical jogs between neighbouring tracks
        j = int(rng.integers(0, len(tracks) - 1)); (ya, sa), (yb, sb) = tracks[j], tracks[j + 1]
        both = [(max(a0, b0), min(a1, b1)) for a0, a1 in sa for b0, b1 in sb if min(a1, b1) - max(a0, b0) > wd + 2]
        if both:
            lo, hi = both[int(rng.integers(len(both)))]; x = rng.uniform(lo, hi - wd)
            cv2.rectangle(c, _pt(x, ya), _pt(x + wd, yb), 255, -1)
    return np.ascontiguousarray(c.T) if rng.random() < 0.5 else c


def layout_film(rng, h, w):
    return _canvas(h, w)


# ------------------------------------------------------------------------------------------------ imaging
def _edge(m, s=0.8):
    mb = cv2.GaussianBlur(m, (0, 0), s)
    gx = cv2.Sobel(mb, cv2.CV_32F, 1, 0, ksize=3) / 8.0; gy = cv2.Sobel(mb, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return np.clip(np.sqrt(gx * gx + gy * gy) * (2.5 * s), 0, 1.2)


def image_sem(m, st):
    body = m if st["pol"] > 0 else 1.0 - m
    img = st["lo"] + (st["hi"] - st["lo"]) * body + st["rim"] * _edge(m)
    return cv2.GaussianBlur(img, (0, 0), st["blur"])


def image_bright(m, st):
    body = m if st["pol"] > 0 else 1.0 - m
    return st["lo"] + (st["hi"] - st["lo"]) * cv2.GaussianBlur(body, (0, 0), st["blur"])


def image_bump(m, st):
    d = cv2.distanceTransform((m > 0.5).astype(np.uint8), cv2.DIST_L2, 5)
    r = max(float(d.max()), 2.0)
    core = np.clip((d - 0.45 * r) / (0.25 * r), 0, 1)
    img = st["lo"] + (st["hi"] - st["lo"]) * m - st["rim"] * _edge(m, 1.0) + st["spec"] * core
    return cv2.GaussianBlur(img, (0, 0), st["blur"])


def image_dark(m, st):
    return np.full(m.shape, st["lo"], np.float32)


def _style(rng, mode, pol=None):
    lo = rng.uniform(0.16, 0.30); hi = rng.uniform(0.46, 0.62)
    st = {"mode": mode, "lo": float(lo), "hi": float(hi), "pol": 1.0 if pol is None else float(pol)}
    if mode == "sem":
        st.update(rim=float(rng.uniform(0.15, 0.32)), blur=float(rng.uniform(0.7, 1.1)), grain_f=float(rng.uniform(0.006, 0.02)), grain_b=float(rng.uniform(0.004, 0.012)), grain_corr=float(rng.uniform(1.0, 1.6)), warp=0.25)
    elif mode == "bright":
        st.update(lo=float(rng.uniform(0.25, 0.4)), hi=float(rng.uniform(0.55, 0.75)), blur=float(rng.uniform(0.9, 1.4)), grain_f=float(rng.uniform(0.004, 0.012)), grain_b=float(rng.uniform(0.004, 0.012)), grain_corr=float(rng.uniform(1.5, 2.5)), warp=0.2)
    elif mode == "bump":
        st.update(lo=float(rng.uniform(0.22, 0.36)), hi=float(rng.uniform(0.5, 0.62)), rim=float(rng.uniform(0.08, 0.2)), spec=float(rng.uniform(0.12, 0.3)), blur=float(rng.uniform(0.9, 1.3)), grain_f=float(rng.uniform(0.006, 0.015)), grain_b=float(rng.uniform(0.01, 0.025)), grain_corr=float(rng.uniform(1.5, 3.0)), warp=0.25)
    else:
        st.update(lo=float(rng.uniform(0.2, 0.45)), blur=0.6, grain_f=0.0, grain_b=float(rng.uniform(0.006, 0.015)), grain_corr=float(rng.uniform(1.0, 1.6)), warp=0.0, haze=float(rng.uniform(0.015, 0.05)))
    return st


_IMAGERS = {"sem": image_sem, "bright": image_bright, "bump": image_bump, "dark": image_dark}

# family -> (layout, imaging mode, feature polarity, geometric defect weights, photometric defect weights, share of photometric)
FAMILIES = {
    "sem_lines":    (layout_lines,   "sem",    1,  {"bridge": 2, "open": 1.5, "bite": 2.5, "spur": 2.5, "pinhole": 2, "island": 2},                       {"particle": 1}, 0.15),
    "sem_holes":    (layout_holes,   "sem",   -1,  {"bridge": 1.5, "missing": 1.5, "shrink": 1.5, "island": 3, "spur": 1.5, "bite": 1.5},                        {"particle": 1}, 0.2),
    "logic_metal":  (layout_logic,   "sem",    1,  {"bridge": 2, "open": 2, "bite": 2.5, "spur": 2.5, "pinhole": 2, "island": 2},                       {"particle": 1}, 0.12),
    "memory_array": (layout_memory,  "bright", 0,  {"missing": 3, "bridge": 2, "island": 1.5},                                                         {"particle": 3, "scratch": 1.5, "stain": 1.5}, 0.5),
    "bare_film":    (layout_film,    "dark",   1,  {},                                                                                                 {"particle": 5, "scratch": 2.5, "stain": 1.5}, 1.0),
    "bump_array":   (layout_bumps,   "bump",   1,  {"missing": 0.8, "shrink": 1, "bridge": 1, "island": 2.5, "pinhole": 2.5, "bite": 1.5},              {"particle": 1, "scratch": 1}, 0.3),
    # held out: never used for training
    "sem_pillars":  (layout_pillars, "sem",    1,  {"missing": 2, "bridge": 2, "shrink": 1.5, "island": 1.5},                                           {"particle": 1}, 0.3),
    "diag_lines":   (layout_diag,    "sem",    1,  {"bridge": 2.5, "open": 2, "bite": 1.5, "spur": 1.5},                                                {"particle": 1}, 0.25),
}
TRAIN_FAMILIES = ("sem_lines", "sem_holes", "logic_metal", "memory_array", "bare_film", "bump_array")
UNSEEN_FAMILIES = ("sem_pillars", "diag_lines")


# ------------------------------------------------------------------------------------------------ scene
class Scene:
    """One tile: layout, imaging style and the fixed texture fields. `image(canvas, photo)` renders a noise-free image."""

    def __init__(self, family: str, rng, size: int = 256):
        layout, mode, pol, self.geo_w, self.pho_w, self.pho_share = FAMILIES[family]
        self.family, self.h, self.w, self.rng = family, size, size, rng
        self.canvas = layout(rng, size, size)
        self.st = _style(rng, mode, pol if pol != 0 else rng.choice([-1, 1]))
        st = self.st
        if st["warp"] > 0:                                             # small edge wander (not a defect)
            yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
            self.map_x = xx + _field(rng, (size, size), 6.0, st["warp"]); self.map_y = yy + _field(rng, (size, size), 6.0, st["warp"])
        else:
            self.map_x = self.map_y = None
        self.tex_f = _field(rng, (size, size), st["grain_corr"], st["grain_f"]); self.tex_b = _field(rng, (size, size), st["grain_corr"], st["grain_b"])
        self.haze = _field(rng, (size, size), 30.0, st.get("haze", 0.0))
        self.illum = 1.0 + _field(rng, (size, size), 80.0, float(rng.uniform(0, 0.05)))

    def mask(self, canvas, warp=True):
        m = cv2.resize(canvas, (self.w, self.h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if warp and self.map_x is not None:
            m = cv2.remap(m, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return m

    def image(self, canvas, photo=None):
        m = self.mask(canvas)
        img = _IMAGERS[self.st["mode"]](m, self.st) + m * self.tex_f + (1 - m) * self.tex_b + self.haze
        if photo is not None:
            img = img + photo
        return np.clip(img * self.illum, 0, 1).astype(np.float32)


# ------------------------------------------------------------------------------------------------ geometric defects
def _geo(scene: Scene, canvas, kind, rng):
    """Edit `canvas` in place with one geometric defect. Returns False when the layout offers no place for it."""
    feat = scene.mask(canvas, warp=False) > 0.5
    b = 10; inner = np.zeros_like(feat); inner[b:-b, b:-b] = True

    def pick(cand):
        ys, xs = np.nonzero(cand & inner)
        if len(ys) == 0:
            return None
        i = int(rng.integers(len(ys))); return int(ys[i]), int(xs[i])

    if kind in ("bridge", "spur", "island"):
        d, idx = ndi.distance_transform_edt(~feat, return_indices=True)
    else:
        d, idx = ndi.distance_transform_edt(feat, return_indices=True)

    if kind in ("bridge", "open"):
        lim = 9.0 if kind == "bridge" else 8.0
        p = pick((d >= ndi.maximum_filter(d, 3) - 1e-4) & (d >= 1.2) & (d <= lim))
        if p is None:
            return False
        y, x = p; qy, qx = idx[0, y, x], idx[1, y, x]; n = np.hypot(qx - x, qy - y) + 1e-6
        wid = rng.uniform(1.2, 3.6) if kind == "bridge" else rng.uniform(1.2, 4.0)
        _bar(canvas, x + 0.5, y + 0.5, (qx - x) / n, (qy - y) / n, d[y, x] + 1.5, wid / 2, 255 if kind == "bridge" else 0)
    elif kind in ("bite", "spur"):
        p = pick((d > 0) & (d <= 1.0))                               # centred on the edge, so the notch is as deep as its radius
        if p is None:
            return False
        _disc(canvas, p[1] + 0.5, p[0] + 0.5, rng.uniform(1.5, 2.8), 0 if kind == "bite" else 255, ecc=float(rng.uniform(0, 0.2)), ang=float(rng.uniform(0, 180)))
    elif kind in ("pinhole", "island"):
        r = rng.uniform(0.7, 1.9)
        p = pick(d >= r + (1.0 if kind == "pinhole" else 1.5))
        if p is None:
            r = 0.7; p = pick(d >= r + 0.8)
        if p is None:
            return False
        _disc(canvas, p[1] + 0.5 + rng.uniform(-0.4, 0.4), p[0] + 0.5 + rng.uniform(-0.4, 0.4), r, 0 if kind == "pinhole" else 255, ecc=float(rng.uniform(0, 0.2)), ang=float(rng.uniform(0, 180)))
    elif kind in ("missing", "shrink"):
        lab, n = ndi.label(feat)
        if n == 0:
            return False
        sl = ndi.find_objects(lab); ok = []
        for i, s in enumerate(sl):
            area = int((lab[s] == i + 1).sum())
            if s[0].start >= b and s[1].start >= b and s[0].stop <= scene.h - b and s[1].stop <= scene.w - b and 6 <= area <= 900:
                ok.append((i + 1, area))
        if not ok:
            return False
        i, area = ok[int(rng.integers(len(ok)))]
        comp = cv2.dilate(cv2.resize((lab == i).astype(np.uint8), None, fx=SS, fy=SS, interpolation=cv2.INTER_NEAREST), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * SS + 1, 2 * SS + 1))) > 0
        if kind == "missing":
            canvas[comp] = 0
        else:
            rad = np.sqrt(area / np.pi); e = rng.uniform(max(1.0, 0.25 * rad), max(1.2, 0.45 * rad)); k = int(round(e * SS))   # well beyond the size variation
            ys, xs = np.nonzero(comp); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            sub = np.where(comp[y0:y1, x0:x1], canvas[y0:y1, x0:x1], 0).astype(np.uint8)
            sub = cv2.erode(sub, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
            canvas[y0:y1, x0:x1][comp[y0:y1, x0:x1]] = sub[comp[y0:y1, x0:x1]]
    else:
        raise ValueError(kind)
    return True


# ------------------------------------------------------------------------------------------------ photometric defects
def _photo(scene: Scene, base, kind, rng):
    """Additive intensity change of one photometric defect (same shape as the image)."""
    h, w = scene.h, scene.w; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = rng.uniform(10, h - 10), rng.uniform(10, w - 10)
    local = float(base[int(cy), int(cx)])
    sign = (1.0 if local < 0.45 else -1.0) * (1.0 if rng.random() < 0.75 else -1.0)
    if scene.st["mode"] == "dark" and rng.random() < 0.8:
        sign = 1.0                                                     # scatterers are bright in dark field
    if kind == "particle":
        r = float(np.exp(rng.uniform(np.log(0.6), np.log(2.8)))); q = rng.uniform(0.7, 1.0); th = rng.uniform(0, np.pi)
        u = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th); v = -(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)
        d = np.exp(-np.power(np.hypot(u / r, v / (r * q)), rng.uniform(2, 4)))
        return (sign * rng.uniform(0.10, 0.35) * cv2.GaussianBlur(d, (0, 0), 0.5)).astype(np.float32)
    if kind == "scratch":
        c = np.zeros((h * SS, w * SS), np.uint8); ln = rng.uniform(12, 60); th = rng.uniform(0, np.pi); bend = rng.uniform(-0.25, 0.25)
        t = np.linspace(-0.5, 0.5, 24); px = cx + ln * t * np.cos(th) - bend * ln * (t ** 2) * np.sin(th); py = cy + ln * t * np.sin(th) + bend * ln * (t ** 2) * np.cos(th)
        cv2.polylines(c, [np.array([_pt(a, b_) for a, b_ in zip(px, py)], np.int32)], False, 255, thickness=max(2, int(round(rng.uniform(0.8, 1.6) * SS))), lineType=cv2.LINE_AA)
        d = cv2.GaussianBlur(cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0, (0, 0), 0.5)
        return (sign * rng.uniform(0.09, 0.24) * d).astype(np.float32)
    if kind == "stain":
        r = rng.uniform(5, 12); q = rng.uniform(0.6, 1.0); th = rng.uniform(0, np.pi)
        u = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th); v = -(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)
        ang = np.arctan2(v, u); rho = np.hypot(u / r, v / (r * q)) / (1 + 0.12 * np.cos(3 * ang + rng.uniform(0, 6.28)) + 0.08 * np.cos(5 * ang + rng.uniform(0, 6.28)))
        return (sign * rng.uniform(0.05, 0.11) / (1 + np.exp((rho - 1) * r / 1.2))).astype(np.float32)
    raise ValueError(kind)


def _choice(rng, weights: dict):
    k = list(weights); p = np.array([weights[i] for i in k], float)
    return k[int(rng.choice(len(k), p=p / p.sum()))]


# ------------------------------------------------------------------------------------------------ one tile
def make_tile(family: str, rng, size: int = 256, n_defects: int | None = None, snr_min: float = 8.0, peak=None):
    """Returns dict(image uint8, label uint8 instance map, clean float, bg float, meta dict)."""
    sc = Scene(family, rng, size)
    peak = float(np.exp(rng.uniform(np.log(80), np.log(1500)))) if peak is None else float(peak)
    read = float(rng.uniform(0.005, 0.015))
    if n_defects is None:
        n_defects = int(rng.choice([0, 1, 2, 3, 4], p=[0.25, 0.30, 0.25, 0.12, 0.08]))
    canvas = sc.canvas.copy(); photo = np.zeros((size, size), np.float32)
    cur = sc.image(canvas); bg = cur.copy()
    label = np.zeros((size, size), np.uint8); defects = []; tries = 0
    grain = max(sc.st["grain_f"], sc.st["grain_b"])
    while len(defects) < n_defects and tries < 14 * max(1, n_defects):
        tries += 1
        use_photo = (not sc.geo_w) or (rng.random() < sc.pho_share)
        kind = _choice(rng, sc.pho_w if use_photo else sc.geo_w)
        c2, p2 = canvas, photo
        if use_photo:
            p2 = photo + _photo(sc, cur, kind, rng)
        else:
            c2 = canvas.copy()
            if not _geo(sc, c2, kind, rng):
                continue
        new = sc.image(c2, p2); diff = np.abs(new - cur); pk = float(diff.max())
        if pk < max(0.07, 6.0 * grain):                               # clearly above the texture of the surface
            continue
        m = diff >= max(0.035, 0.5 * pk)
        area = int(m.sum())
        if area < 2 or (label[cv2.dilate(m.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0] > 0).any():
            continue
        sig = float(np.sqrt(max(float(new[m].mean()), 0.02) / peak + read ** 2))
        snr = float(np.sqrt((diff[m] ** 2).sum()) / sig)
        if snr < snr_min:
            continue
        canvas, photo, cur = c2, p2, new
        k = len(defects) + 1; label[m] = k
        ys, xs = np.nonzero(m)
        defects.append({"id": k, "type": kind, "area": area, "size": size_class(area), "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                        "contrast": round(pk, 4), "snr": round(snr, 2)})
    noisy = rng.poisson(cur * peak).astype(np.float32) / peak + rng.normal(0, read, cur.shape).astype(np.float32)
    image = np.round(np.clip(noisy, 0, 1) * 255).astype(np.uint8)
    sigma = float(np.sqrt(float(cur.mean()) / peak + read ** 2))
    meta = {"family": family, "peak": round(peak, 1), "read": round(read, 4), "sigma": round(sigma * 255, 3), "defects": defects}
    return {"image": image, "label": label, "clean": cur, "bg": bg, "meta": meta}
