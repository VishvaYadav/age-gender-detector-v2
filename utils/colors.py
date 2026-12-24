"""Dominant-colour detection (KMeans clustering) and colour naming.

Used by Task 1 (car colour) and Task 3 (dress colour).
"""
from __future__ import annotations

import cv2
import numpy as np

# Display colours (BGR) for each colour name, used in the UI swatches
SWATCH_BGR = {
    "Black": (30, 30, 30), "White": (245, 245, 245), "Gray": (128, 128, 128), "Silver": (192, 192, 192),
    "Red": (40, 40, 220), "Orange": (0, 140, 255), "Yellow": (0, 220, 240), "Green": (60, 170, 60),
    "Blue": (210, 110, 30), "Navy": (110, 40, 20), "Purple": (150, 50, 130), "Pink": (180, 120, 255),
    "Brown": (40, 70, 120), "Beige": (170, 205, 225), "Maroon": (40, 20, 120), "Teal": (130, 130, 0),
}


def name_hsv(h: float, s: float, v: float) -> str:
    """Name a colour from OpenCV HSV (h 0-180, s/v 0-255)."""
    if v < 50:
        return "Black"
    if s < 40:
        if v > 200:
            return "White"
        return "Silver" if v > 140 else "Gray"
    if s < 80 and v > 170 and (h < 25 or h > 165):
        return "Beige" if h < 25 else "Pink"
    if h < 8 or h >= 170:
        return "Maroon" if v < 110 else "Red"
    if h < 20:
        return "Brown" if v < 150 or s < 120 else "Orange"
    if h < 33:
        return "Brown" if v < 120 else "Yellow"
    if h < 80:
        return "Green"
    if h < 95:
        return "Teal"
    if h < 131:
        return "Navy" if v < 100 else "Blue"
    if h < 150:
        return "Purple"
    return "Pink"


def dominant_colors(bgr: np.ndarray, k: int = 3, max_pixels: int = 4000) -> list[tuple[np.ndarray, float]]:
    """KMeans on the pixels -> [(hsv_centre, share_of_pixels), ...] largest first."""
    if bgr is None or bgr.size == 0:
        return []
    pixels = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    if len(pixels) > max_pixels:                                         # subsample for speed
        pixels = pixels[np.random.default_rng(0).choice(len(pixels), max_pixels, replace=False)]
    k = min(k, len(pixels))
    if k < 1:
        return []
    # hue is circular: cluster on (cos, sin) of hue weighted by saturation, plus s and v
    ang = pixels[:, 0] * (2 * np.pi / 180)
    feats = np.stack([np.cos(ang) * pixels[:, 1], np.sin(ang) * pixels[:, 1], pixels[:, 1], pixels[:, 2]], 1)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, _ = cv2.kmeans(feats, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    out = []
    for c in range(k):
        m = labels.ravel() == c
        if m.any():
            p = pixels[m]
            hue = (np.degrees(np.arctan2(np.sin(p[:, 0] * np.pi / 90).mean(), np.cos(p[:, 0] * np.pi / 90).mean())) / 2) % 180
            out.append((np.array([hue, np.median(p[:, 1]), np.median(p[:, 2])]), m.mean()))
    return sorted(out, key=lambda t: -t[1])


def main_color(bgr: np.ndarray, prefer_colorful: bool = True) -> tuple[str, float]:
    """Name of the main colour of an image region and the share of pixels it covers.

    prefer_colorful: if a clearly coloured cluster covers a good share, choose it over grey/black
    clusters (on a car, windows, tyres and shadows are grey/black; the paint is the colourful part).
    """
    clusters = dominant_colors(bgr)
    if not clusters:
        return "Unknown", 0.0
    if prefer_colorful:
        for hsv, share in clusters:
            if hsv[1] >= 70 and hsv[2] >= 60 and share >= 0.22:
                return name_hsv(*hsv), share
    hsv, share = clusters[0]
    return name_hsv(*hsv), share


def swatch_hex(name: str) -> str:
    b, g, r = SWATCH_BGR.get(name, (128, 128, 128))
    return f"#{r:02x}{g:02x}{b:02x}"
