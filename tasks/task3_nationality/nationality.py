"""Task 3 - Nationality detection with emotion, age and dress colour.

Nationality comes from the base model's ethnicity output (trained on UTKFace), mapped to groups:
    Indian -> Indian,  White -> United States,  Black -> African,  Asian / Others -> Other
What is shown depends on the nationality, as the task requires:
    Indian         : nationality, emotion, age, dress colour
    United States  : nationality, emotion, age
    African        : nationality, emotion, dress colour
    Other          : nationality, emotion
Note: appearance cannot truly reveal nationality; this is an ethnicity-based approximation.
"""
from __future__ import annotations

import numpy as np

from utils.colors import main_color
from utils.emotion import EmotionPredictor, tight_crop
from utils.face_utils import FaceAnalyzer

NATIONALITY_OF = {"Indian": "Indian", "White": "United States", "Black": "African", "Asian": "Other", "Others": "Other"}

SHOW = {  # which extra fields each nationality gets
    "Indian": {"age", "dress"},
    "United States": {"age"},
    "African": {"dress"},
    "Other": set(),
}


def nationality_probs(ethnicity_probs: dict) -> dict:
    out = {"Indian": 0.0, "United States": 0.0, "African": 0.0, "Other": 0.0}
    for eth, p in ethnicity_probs.items():
        out[NATIONALITY_OF.get(eth, "Other")] += p
    return out


def torso_region(bgr: np.ndarray, box) -> np.ndarray | None:
    """The clothing area under the face: from the neck down ~2 face-heights, ~2 face-widths wide."""
    x, y, w, h = box
    H, W = bgr.shape[:2]
    y0, y1 = int(y + 1.35 * h), int(y + 3.2 * h)
    x0, x1 = int(x - 0.5 * w), int(x + 1.5 * w)
    y0, y1, x0, x1 = max(0, y0), min(H, y1), max(0, x0), min(W, x1)
    if y1 - y0 < 0.35 * h or x1 - x0 < 0.5 * w:
        return None                        # clothes are not in the photo
    return bgr[y0:y1, x0:x1]


class NationalityAnalyzer:
    def __init__(self, face_analyzer: FaceAnalyzer, emotion: EmotionPredictor):
        self.faces, self.emotion = face_analyzer, emotion

    def analyze(self, bgr: np.ndarray) -> list[dict]:
        people = self.faces.analyze(bgr)
        emotions = self.emotion.predict([tight_crop(bgr, p["box"]) for p in people])
        out = []
        for p, e in zip(people, emotions):
            probs = nationality_probs(p["ethnicity_probs"])
            nat = max(probs, key=probs.get)
            r = {"box": p["box"], "nationality": nat, "nationality_conf": probs[nat],
                 "nationality_probs": probs, "ethnicity": p["ethnicity"], "emotion": e["emotion"],
                 "emotion_icon": e["icon"], "emotion_conf": e["confidence"], "shows": sorted(SHOW[nat])}
            if "age" in SHOW[nat]:
                r["age"] = p["age"]
            if "dress" in SHOW[nat]:
                region = torso_region(bgr, p["box"])
                r["dress_color"] = main_color(region, prefer_colorful=False)[0] if region is not None else "Not visible"
            out.append(r)
        return out

    @staticmethod
    def label(r: dict) -> str:
        parts = [r["nationality"], r["emotion"]]
        if "age" in r:
            parts.append(f"{r['age']}y")
        if "dress_color" in r:
            parts.append(f"{r['dress_color']} dress")
        return " | ".join(parts)
