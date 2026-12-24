"""Task 4 - Long hair identification.

Rule (from the task):
  * age 20-30   -> long hair  => "Female",  short hair => "Male"   (even if that is not their real gender)
  * other ages  -> the real gender predicted by the base model

Hair length is measured with image processing around the detected face:
  1. GrabCut separates the person (head, hair, shoulders) from the background.
  2. The hair colour is learned from the area just above the forehead (pixels that are not skin).
  3. Hair pixels = person pixels close to that hair colour (CIELAB colour distance).
  4. Long hair = a real amount of hair BESIDE the jaw and BELOW the chin (where short hair never reaches).
"""
from __future__ import annotations

import cv2
import numpy as np

from utils.face_utils import FaceAnalyzer

AGE_MIN, AGE_MAX = 20, 30
LONG_THRESHOLD = 0.20          # share of the below-jaw zones covered by hair


def _clip(a, lo, hi):
    return int(max(lo, min(hi, a)))


def hair_length(bgr: np.ndarray, box) -> dict:
    """-> {'length': 'Long'|'Short', 'score': 0-1, 'mask': hair mask (full image), 'visible': bool}"""
    H, W = bgr.shape[:2]
    x, y, w, h = box
    # region of interest: head + shoulders
    rx0, rx1 = _clip(x - 1.0 * w, 0, W), _clip(x + 2.0 * w, 0, W)
    ry0, ry1 = _clip(y - 0.7 * h, 0, H), _clip(y + 2.4 * h, 0, H)
    roi = bgr[ry0:ry1, rx0:rx1]
    scale = min(1.0, 220 / max(roi.shape[:2]))                    # small = fast GrabCut
    small = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else roi.copy()
    sh, sw = small.shape[:2]
    fx, fy, fw, fh = [int(v * scale) for v in (x - rx0, y - ry0, w, h)]

    # 1) GrabCut: definite person = the face; probable person = head + shoulders shape
    mask = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    cv2.ellipse(mask, (fx + fw // 2, fy + fh // 2), (int(fw * 0.85), int(fh * 1.0)), 0, 0, 360, cv2.GC_PR_FGD, -1)
    cv2.rectangle(mask, (fx - fw // 2, fy + int(fh * 0.9)), (fx + int(fw * 1.5), sh), cv2.GC_PR_FGD, -1)
    cv2.rectangle(mask, (fx + fw // 5, fy + fh // 5), (fx + fw * 4 // 5, fy + fh * 4 // 5), cv2.GC_FGD, -1)
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(small, mask, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
        person = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))
    except cv2.error:
        person = np.ones((sh, sw), bool)

    # 2) skin and hair colours in CIELAB
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    cheeks = lab[fy + int(fh * 0.45): fy + int(fh * 0.75), fx + int(fw * 0.2): fx + int(fw * 0.8)].reshape(-1, 3)
    skin = np.median(cheeks, 0) if len(cheeks) else np.array([160, 140, 140], np.float32)
    # hair samples: above the forehead and beside the temples (person pixels that are not skin)
    regions = [(fy - int(fh * 0.35), fy + int(fh * 0.12), fx + fw // 6, fx + fw * 5 // 6),
               (fy + int(fh * 0.05), fy + int(fh * 0.6), fx - int(fw * 0.25), fx + int(fw * 0.08)),
               (fy + int(fh * 0.05), fy + int(fh * 0.6), fx + int(fw * 0.92), fx + int(fw * 1.25))]
    cand = []
    for y0, y1, x0, x1 in regions:
        y0, y1, x0, x1 = max(0, y0), min(sh, y1), max(0, x0), min(sw, x1)
        if y1 > y0 and x1 > x0:
            px, pp = lab[y0:y1, x0:x1].reshape(-1, 3), person[y0:y1, x0:x1].ravel()
            cand.append(px[pp & (np.linalg.norm(px - skin, axis=1) > 22)])
    cand = np.concatenate(cand) if cand else np.empty((0, 3), np.float32)
    if len(cand) < 15:                         # nothing but skin around the face -> bald / very short
        return {"length": "Short", "score": 0.0, "mask": np.zeros((H, W), bool), "visible": True}
    # cluster the samples and take the DARKEST sizeable cluster: hair is darker than hats, walls and skin
    k = min(3, len(cand))
    _, lbl, centers = cv2.kmeans(cand.astype(np.float32), k, None,
                                 (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0), 2, cv2.KMEANS_PP_CENTERS)
    shares = np.bincount(lbl.ravel(), minlength=k) / len(lbl)
    sizeable = [i for i in range(k) if shares[i] >= 0.15] or [int(shares.argmax())]
    hair_ref = centers[min(sizeable, key=lambda i: centers[i][0])]

    # 3) hair pixels
    d_hair = np.linalg.norm(lab - hair_ref, axis=2)
    d_skin = np.linalg.norm(lab - skin, axis=2)
    hair = person & (d_hair < 24) & (d_skin > 16)
    hair = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)

    # 4) zones beside the jaw and below the chin, outside the face
    zones = []
    for zx0, zx1 in ((fx - int(fw * 0.6), fx + int(fw * 0.1)), (fx + int(fw * 0.9), fx + int(fw * 1.6))):
        zy0, zy1 = fy + int(fh * 0.8), fy + int(fh * 1.75)
        zx0, zx1, zy0, zy1 = max(0, zx0), min(sw, zx1), max(0, zy0), min(sh, zy1)
        if zx1 - zx0 > 2 and zy1 - zy0 > 2:
            zones.append(hair[zy0:zy1, zx0:zx1])
    visible = sum(z.size for z in zones) > 0.25 * (fw * fh)
    score = float(np.mean([z.mean() for z in zones])) if zones else 0.0

    full = np.zeros((H, W), bool)
    full[ry0:ry1, rx0:rx1] = cv2.resize(hair.astype(np.uint8), (rx1 - rx0, ry1 - ry0),
                                        interpolation=cv2.INTER_NEAREST).astype(bool)
    return {"length": "Long" if score >= LONG_THRESHOLD else "Short", "score": score, "mask": full, "visible": visible}


def apply_rule(age: int, hair: str, model_gender: str) -> tuple[str, str]:
    """-> (predicted gender, explanation)."""
    if AGE_MIN <= age <= AGE_MAX:
        g = "Female" if hair == "Long" else "Male"
        return g, f"Age {age} is in {AGE_MIN}–{AGE_MAX}: gender decided by hair length ({hair.lower()} hair → {g})."
    return model_gender, f"Age {age} is outside {AGE_MIN}–{AGE_MAX}: real gender predicted by the model ({model_gender})."


class LongHairAnalyzer:
    def __init__(self, face_analyzer: FaceAnalyzer):
        self.faces = face_analyzer

    def analyze(self, bgr: np.ndarray) -> list[dict]:
        out = []
        for p in self.faces.analyze(bgr):
            hl = hair_length(bgr, p["box"])
            gender, why = apply_rule(p["age"], hl["length"], p["gender"])
            out.append({"box": p["box"], "age": p["age"], "model_gender": p["gender"], "hair": hl["length"],
                        "hair_score": hl["score"], "hair_visible": hl["visible"], "mask": hl["mask"],
                        "gender": gender, "reason": why, "rule_applied": AGE_MIN <= p["age"] <= AGE_MAX})
        return out

    @staticmethod
    def overlay(bgr: np.ndarray, results: list[dict]) -> np.ndarray:
        """Tint the detected hair purple so the user can see what was measured."""
        out = bgr.copy()
        for r in results:
            m = r["mask"]
            out[m] = (0.45 * out[m] + 0.55 * np.array([200, 60, 160])).astype(np.uint8)
        return out
