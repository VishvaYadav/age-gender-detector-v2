"""Audio feature extraction for Task 5 (age, gender and emotion from voice).

The SAME code runs in notebooks/05_voice_models.ipynb (training) and in the app (prediction),
so the models always see features computed exactly the way they were trained on.

Each clip becomes one fixed-length vector of 144 numbers describing the voice:
  * MFCC mean + std (40 + 40)  - timbre / shape of the vocal tract
  * MFCC delta mean (40)        - how the timbre changes over time
  * chroma mean (12)            - pitch-class energy
  * spectral centroid, bandwidth, roll-off, zero-crossing rate, loudness (7)
  * pitch statistics (5)        - median / mean / spread of the fundamental frequency;
                                  the strongest single cue for male vs female voices
"""
import numpy as np
import librosa

SR = 16000            # every clip is resampled to 16 kHz mono
MAX_SECONDS = 8       # only the first 8 s are used (enough for a voice note, keeps it fast)
N_MFCC = 40
FEATURE_SIZE = 144


def load_audio(path, sr: int = SR, max_seconds: float = MAX_SECONDS) -> np.ndarray:
    """Load an audio file as mono float32 at `sr`, trim leading/trailing silence."""
    y, _ = librosa.load(path, sr=sr, mono=True, duration=max_seconds)
    if y.size == 0:
        raise ValueError("The audio file is empty.")
    trimmed, _ = librosa.effects.trim(y, top_db=30)
    y = trimmed if trimmed.size > sr * 0.3 else y
    if y.size < sr // 2:                                    # pad very short clips to 0.5 s
        y = np.pad(y, (0, sr // 2 - y.size))
    return y.astype(np.float32)


def pitch_stats(y: np.ndarray, sr: int = SR) -> np.ndarray:
    f0 = librosa.yin(y, fmin=60, fmax=400, sr=sr, frame_length=1024)
    voiced = f0[(f0 > 65) & (f0 < 390)]
    if voiced.size < 5:
        return np.zeros(5, dtype=np.float32)
    return np.array([np.median(voiced), voiced.mean(), voiced.std(),
                     np.percentile(voiced, 10), np.percentile(voiced, 90)], dtype=np.float32)


def extract_features(y: np.ndarray, sr: int = SR) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
    delta = librosa.feature.delta(mfcc)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)
    rms = librosa.feature.rms(y=y)
    feats = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1), delta.mean(axis=1), chroma.mean(axis=1),
        [centroid.mean(), centroid.std(), bandwidth.mean(), rolloff.mean(), zcr.mean(), rms.mean(), rms.std()],
        pitch_stats(y, sr),
    ]).astype(np.float32)
    assert feats.shape == (FEATURE_SIZE,), feats.shape
    return np.nan_to_num(feats)


def features_from_file(path) -> np.ndarray:
    return extract_features(load_audio(path))
