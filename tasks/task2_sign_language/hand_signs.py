"""Task 2 - hand signs to words with MediaPipe hand landmarks (no training needed).

MediaPipe's Hand Landmarker (a pretrained Google model) finds 21 points on the hand:
    0 wrist | thumb 1-4 | index 5-8 | middle 9-12 | ring 13-16 | pinky 17-20
Our own logic then decides which fingers are straight and turns the pattern into a word:

    all five fingers out          -> Hello          index + middle           -> Peace
    fist                          -> Yes            thumb + index + pinky    -> I love you
    thumb up only                 -> Good           thumb + pinky            -> Call me
    thumb down only               -> Bad            index + pinky            -> Rock on
    index only                    -> One            thumb touches index tip,
    four fingers, thumb tucked    -> Stop             other three out        -> OK

The rules use distances measured from the wrist, so they work whether the hand is tilted,
left or right, near or far.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from utils.face_utils import MODELS_DIR

HAND_MODEL = MODELS_DIR / "hand_landmarker.task"
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
                  "float16/latest/hand_landmarker.task")

TIPS, PIPS = (8, 12, 16, 20), (6, 10, 14, 18)
CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
               (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
WORDS = ["Hello", "Yes", "Good", "Bad", "One", "Peace", "I love you", "Call me", "Rock on", "Stop", "OK"]


# --------------------------------------------------------------------------- the rules (pure numpy, tested)
def finger_states(pts: np.ndarray) -> dict:
    """pts: (21, 2) landmark x, y (y grows downward). -> which fingers are extended, plus helpers."""
    d = lambda a, b: float(np.linalg.norm(pts[a] - pts[b]))
    palm = max(d(0, 9), 1e-6)                                    # wrist -> middle knuckle = hand size
    ext = {name: d(0, tip) > 1.15 * d(0, pip) for name, tip, pip in
           zip(("index", "middle", "ring", "pinky"), TIPS, PIPS)}
    ext["thumb"] = d(4, 5) > 0.5 * palm and d(4, 9) > 0.6 * palm   # thumb tip held away from the palm
    others_y = pts[[i for i in range(21) if i not in (1, 2, 3, 4)], 1]
    return {"ext": ext, "palm": palm, "pinch": d(4, 8) / palm,
            "thumb_up": pts[4, 1] < others_y.min(),        # thumb tip above every other point
            "thumb_down": pts[4, 1] > others_y.max()}      # thumb tip below every other point


def sign_from_landmarks(pts: np.ndarray) -> str | None:
    s = finger_states(pts)
    e = s["ext"]
    fingers = tuple(e[k] for k in ("index", "middle", "ring", "pinky"))
    if s["pinch"] < 0.35 and fingers[1:] == (True, True, True):
        return "OK"
    if all(fingers):
        return "Hello" if e["thumb"] else "Stop"
    if not any(fingers):
        if e["thumb"] and s["thumb_up"]:
            return "Good"
        if e["thumb"] and s["thumb_down"]:
            return "Bad"
        return "Yes"                                              # closed fist
    pattern = {(True, False, False, False): "One", (True, True, False, False): "Peace",
               (True, False, False, True): "I love you" if e["thumb"] else "Rock on",
               (False, False, False, True): "Call me" if e["thumb"] else None}
    return pattern.get(fingers)


# --------------------------------------------------------------------------- MediaPipe wrapper
def ensure_hand_model() -> Path:
    """Download Google's hand landmark model (about 8 MB) the first time it is needed."""
    if not HAND_MODEL.exists():
        HAND_MODEL.parent.mkdir(parents=True, exist_ok=True)
        tmp = HAND_MODEL.with_suffix(".part")
        urllib.request.urlretrieve(HAND_MODEL_URL, tmp)
        tmp.replace(HAND_MODEL)
    return HAND_MODEL


class HandSignReader:
    """Same interface as the trained SignClassifier: predict(bgr) -> {'word', 'confidence', 'top', ...}."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        opts = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(ensure_hand_model())),
                                            num_hands=1, min_hand_detection_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self.words = {w: w for w in WORDS}

    def landmarks(self, bgr: np.ndarray):
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        result = self.landmarker.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if not result.hand_landmarks:
            return None, 0.0
        hand = result.hand_landmarks[0]
        score = float(result.handedness[0][0].score) if result.handedness else 1.0
        return np.array([[p.x, p.y] for p in hand], dtype=np.float32), score

    def predict(self, bgr: np.ndarray, top_k: int = 3) -> dict:
        pts, score = self.landmarks(bgr)
        if pts is None:
            return {"word": "No hand found", "confidence": 0.0, "top": [], "landmarks": None, "found": False}
        h, w = bgr.shape[:2]
        word = sign_from_landmarks(pts * (w, h))                   # rules work in pixel units
        return {"word": word or "Unknown sign", "confidence": score if word else 0.3, "top": [],
                "landmarks": pts, "found": True, "known": word is not None}

    @staticmethod
    def draw(bgr: np.ndarray, pts) -> np.ndarray:
        out = bgr.copy()
        if pts is None:
            return out
        h, w = out.shape[:2]
        p = (pts * (w, h)).astype(int)
        t = max(2, int(min(h, w) / 250))
        for a, b in CONNECTIONS:
            cv2.line(out, tuple(p[a]), tuple(p[b]), (234, 91, 47), t, cv2.LINE_AA)
        for q in p:
            cv2.circle(out, tuple(q), t + 2, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, tuple(q), t + 2, (61, 33, 20), 1, cv2.LINE_AA)
        return out
