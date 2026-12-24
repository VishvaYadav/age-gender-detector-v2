"""Facial emotion prediction with the FER-2013 model (notebooks/02_emotion_fer2013.ipynb)."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from utils.face_utils import MODELS_DIR

EMOTION_MODEL = MODELS_DIR / "emotion_fer2013.keras"
EMOTION_LABELS = MODELS_DIR / "emotion_labels.json"
ICON = {"Angry": "sentiment_extremely_dissatisfied", "Disgust": "sick", "Fear": "sentiment_stressed",
        "Happy": "sentiment_very_satisfied", "Neutral": "sentiment_neutral", "Sad": "sentiment_dissatisfied",
        "Surprise": "sentiment_excited"}   # Material Symbols names


class EmotionPredictor:
    def __init__(self, model_path: Path = EMOTION_MODEL, labels_path: Path = EMOTION_LABELS):
        import tensorflow as tf
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Emotion model not found at {model_path}. Run notebooks/02_emotion_fer2013.ipynb "
                                    "on Kaggle and put emotion_fer2013.keras and emotion_labels.json in models/.")
        self.model = tf.keras.models.load_model(model_path, compile=False)
        labels = json.loads(Path(labels_path).read_text())
        self.size = int(labels.get("img_size", 48))
        self.classes = labels["classes"]

    def predict(self, face_crops: list[np.ndarray]) -> list[dict]:
        """Face crops (BGR, tight around the face) -> [{'emotion', 'confidence', 'probs'}]."""
        if not face_crops:
            return []
        batch = []
        for f in face_crops:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if f.ndim == 3 else f
            g = cv2.resize(g, (self.size, self.size), interpolation=cv2.INTER_AREA)   # same as training: gray, 48x48, 0-1
            batch.append(g.astype("float32")[..., None] / 255.0)
        probs = np.asarray(self.model(np.stack(batch), training=False))
        out = []
        for p in probs:
            i = int(p.argmax())
            out.append({"emotion": self.classes[i], "confidence": float(p[i]),
                        "icon": ICON.get(self.classes[i], "mood"),
                        "probs": {c: float(v) for c, v in zip(self.classes, p)}})
        return out


def tight_crop(bgr: np.ndarray, box, margin: float = 0.08) -> np.ndarray:
    x, y, w, h = box
    H, W = bgr.shape[:2]
    mx, my = int(w * margin), int(h * margin)
    return bgr[max(0, y - my):min(H, y + h + my), max(0, x - mx):min(W, x + w + mx)]
