# Task 5 – Age and emotion from voice

**Goal:** detect a person's age from a voice note. **Male voices only**: a female voice is rejected with "Upload male voice." Over 60 → mark as **senior citizen** and detect **emotion**; under 60 → age only. GUI included.

**Status:** ✅ done (`features.py`, `voice_model.py`, page `app_pages/task5_voice_age.py`, training `notebooks/05_voice_models.ipynb`)

## How it works
- **Features** (`features.py`, identical code in the notebook): 16 kHz mono, silence trimmed, first 8 s → 144 numbers: MFCC mean/std, MFCC deltas, chroma, spectral centroid/bandwidth/roll-off, zero-crossing rate, loudness and **pitch statistics** (the strongest male/female cue).
- **Gender model:** MLP trained on Mozilla Common Voice (balanced male/female).
- **Age model:** MLP trained on **male** Common Voice speakers in age groups (teens … seventies+). The estimated age is the probability-weighted average of the group mid-points, so it's a number, not just a group.
- **Emotion model:** MLP trained on RAVDESS (calm merged into neutral → 7 emotions), only used for seniors.
- Standardisation is a `Normalization` layer inside each model, so no separate scaler file is needed.

Input: upload WAV/MP3/OGG/FLAC (WhatsApp voice notes work) or record in the browser.
