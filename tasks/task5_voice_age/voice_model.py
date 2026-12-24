"""Task 5 - Age and emotion from a voice note (male voices only).

  female voice   -> rejected: "Upload male voice."
  male, age > 60 -> "Senior citizen" + age + emotion
  male, age <= 60 -> age only
Models: three small networks on audio features (notebooks/05_voice_models.ipynb).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tasks.task5_voice_age.features import features_from_file
from utils.face_utils import MODELS_DIR

SENIOR_AGE = 60
ICON = {"Angry": "sentiment_extremely_dissatisfied", "Disgust": "sick", "Fearful": "sentiment_stressed",
        "Happy": "sentiment_very_satisfied", "Neutral": "sentiment_neutral", "Sad": "sentiment_dissatisfied",
        "Surprised": "sentiment_excited"}   # Material Symbols names


class VoiceAnalyzer:
    def __init__(self, models_dir: Path = MODELS_DIR):
        import tensorflow as tf
        files = ["voice_gender.keras", "voice_age.keras", "voice_emotion.keras", "voice_labels.json"]
        missing = [f for f in files if not (models_dir / f).exists()]
        if missing:
            raise FileNotFoundError(f"Missing voice model files {missing}. Run notebooks/05_voice_models.ipynb on "
                                    "Kaggle and put the files in models/.")
        load = lambda f: tf.keras.models.load_model(models_dir / f, compile=False)
        self.gender, self.age, self.emotion = load(files[0]), load(files[1]), load(files[2])
        self.labels = json.loads((models_dir / files[3]).read_text())

    @staticmethod
    def _run(model, x):
        return np.asarray(model(x, training=False))[0]

    def analyze(self, audio_path) -> dict:
        x = features_from_file(audio_path)[None].astype(np.float32)
        p_female = float(self._run(self.gender, x)[0])
        if p_female > 0.5:
            return {"accepted": False, "gender": "Female", "gender_conf": p_female,
                    "message": "Upload male voice."}
        age_p = self._run(self.age, x)
        mids = np.array(self.labels["age_midpoints"], dtype=float)
        age = float((age_p * mids).sum())                         # expected age from the age-group probabilities
        group = self.labels["age_classes"][int(age_p.argmax())]
        res = {"accepted": True, "gender": "Male", "gender_conf": 1 - p_female, "age": int(round(age)),
               "age_group": group, "age_probs": dict(zip(self.labels["age_classes"], map(float, age_p))),
               "is_senior": age > SENIOR_AGE}
        if res["is_senior"]:
            e = self._run(self.emotion, x)
            i = int(e.argmax())
            res.update(emotion=self.labels["emotions"][i], emotion_conf=float(e[i]),
                       emotion_icon=ICON.get(self.labels["emotions"][i], "mood"),
                       emotion_probs=dict(zip(self.labels["emotions"], map(float, e))))
        return res
