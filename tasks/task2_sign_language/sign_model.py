"""Task 2 - Sign language detection (hand-sign words), only active from 6 PM to 10 PM.

Model: MobileNetV2 fine-tuned on hand-gesture images (notebooks/03_sign_language.ipynb).
Each gesture class maps to a word (palm -> "Hello", thumbs-up -> "Good", fist -> "Yes", ...).
"""
from __future__ import annotations

import json
import os
from collections import Counter, deque
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from utils.face_utils import MODELS_DIR

SIGN_MODEL = MODELS_DIR / "sign_language.keras"
SIGN_LABELS = MODELS_DIR / "sign_labels.json"

TIMEZONE = ZoneInfo("Asia/Kolkata")
START, END = time(18, 0), time(22, 0)          # 6 PM - 10 PM


def now_local() -> datetime:
    return datetime.now(TIMEZONE)


def is_operational(at: datetime | None = None) -> bool:
    """True between 6 PM and 10 PM India time.

    Set the environment variable SIGN_ALWAYS_ON=1 to bypass this while developing.
    """
    if os.environ.get("SIGN_ALWAYS_ON") == "1":
        return True
    t = (at or now_local()).time()
    return START <= t < END


def time_until_open(at: datetime | None = None) -> str:
    at = at or now_local()
    opens = at.replace(hour=START.hour, minute=0, second=0, microsecond=0)
    if at.time() >= END:
        from datetime import timedelta
        opens += timedelta(days=1)
    mins = int((opens - at).total_seconds() // 60)
    return f"{mins // 60} h {mins % 60} min"


class SignClassifier:
    def __init__(self, model_path: Path = SIGN_MODEL, labels_path: Path = SIGN_LABELS):
        import tensorflow as tf
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Sign model not found at {model_path}. Run notebooks/03_sign_language.ipynb on "
                                    "Kaggle and put sign_language.keras and sign_labels.json in models/.")
        self.model = tf.keras.models.load_model(model_path, compile=False)
        labels = json.loads(Path(labels_path).read_text())
        self.size = int(labels["img_size"])
        self.classes = labels["classes"]
        self.words = labels["words"]

    def _prep(self, bgr: np.ndarray) -> np.ndarray:
        """Resize keeping the aspect ratio and pad to a square, exactly like training (resize_with_pad)."""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        s = self.size / max(h, w)
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        canvas = np.zeros((self.size, self.size, 3), np.float32)
        y0, x0 = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
        return canvas

    def predict(self, bgr: np.ndarray, top_k: int = 3) -> dict:
        p = np.asarray(self.model(self._prep(bgr)[None], training=False))[0]
        order = p.argsort()[::-1][:top_k]
        cls = self.classes[order[0]]
        return {"class": cls, "word": self.words.get(cls, cls), "confidence": float(p[order[0]]),
                "top": [(self.words.get(self.classes[i], self.classes[i]), float(p[i])) for i in order]}


class Smoother:
    """Majority vote over the last few video predictions so the word doesn't flicker."""

    def __init__(self, n: int = 7, min_conf: float = 0.5):
        self.buf, self.min_conf = deque(maxlen=n), min_conf

    def add(self, pred: dict) -> str | None:
        self.buf.append(pred["word"] if pred["confidence"] >= self.min_conf else None)
        votes = Counter(w for w in self.buf if w)
        if not votes:
            return None
        word, n = votes.most_common(1)[0]
        return word if n >= max(2, len(self.buf) // 2) else None
