"""Small drawing helpers (OpenCV only): overlays for predictions and labels."""
from __future__ import annotations

import cv2
import numpy as np


def overlay(image_u8: np.ndarray, pred: np.ndarray | None = None, label: np.ndarray | None = None, scale: int = 2) -> np.ndarray:
    """Gray image with the label outline in green and the predicted outline in red. Returns a BGR image."""
    img = cv2.cvtColor(cv2.resize(image_u8, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    for mask, colour in ((label, (60, 200, 60)), (pred, (40, 40, 255))):
        if mask is None:
            continue
        m = cv2.resize((mask > 0).astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, contours, -1, colour, 1)
    return img


def boxes(image_u8: np.ndarray, mask: np.ndarray, pad: int = 4, scale: int = 2, colour=(40, 40, 255)) -> np.ndarray:
    """Gray image with a box around every blob of `mask`."""
    img = cv2.cvtColor(cv2.resize(image_u8, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    for j in range(1, n):
        x, y, w, h = stats[j, :4]
        cv2.rectangle(img, ((x - pad) * scale, (y - pad) * scale), ((x + w + pad) * scale, (y + h + pad) * scale), colour, 1)
    return img


def heat(prob: np.ndarray, scale: int = 2) -> np.ndarray:
    return cv2.applyColorMap(cv2.resize(np.clip(prob * 255, 0, 255).astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST), cv2.COLORMAP_INFERNO)
