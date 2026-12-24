# Task 2 – Sign language detection

**Goal:** recognise known words from hand signs, from an uploaded image or real-time video. The model must only work between **6 PM and 10 PM**.

**Status:** ✅ done (`hand_signs.py`, page `app_pages/task2_sign_language.py`)

## Words
| Sign | Word |
|---|---|
| open hand, all fingers out | Hello |
| closed fist | Yes |
| thumb up | Good |
| thumb down | Bad |
| index finger up | One |
| index + middle (V) | Peace |
| thumb + index + pinky | I love you |
| thumb + pinky | Call me |
| index + pinky | Rock on |
| four fingers up, thumb tucked | Stop |
| thumb touching index tip, other fingers up | OK |

## How it works
1. **Hand landmarks:** MediaPipe's pretrained Hand Landmarker (Google) finds 21 points on the hand. The model file `models/hand_landmarker.task` (8 MB) downloads automatically the first time the page is used.
2. **Sign logic (my own):** a finger is straight when its tip is more than 1.15× farther from the wrist than its middle joint; the thumb is out when its tip is away from the index and middle knuckles. The pattern of straight fingers (and whether the thumb tip is above or below the whole hand) is mapped to a word.
3. Measuring everything from the wrist, relative to hand size, makes it work for left and right hands, tilted hands and any distance. Unit-tested on all 11 signs at three tilts, two sizes and both hands.
4. **Live video:** every second frame is analysed and the word shown is a majority vote over the last 7 results, so it doesn't flicker.

## Time window
`is_operational()` checks India time (Asia/Kolkata): the page only works from 6 PM to 10 PM and shows when it opens otherwise.
For testing or recording the demo at other times, start the app with **`run_app_anytime.bat`** (sets `SIGN_ALWAYS_ON=1`). The normal `run_app.bat` keeps the 6–10 PM rule.

## Install
MediaPipe asks for a second copy of OpenCV (version 5) that breaks the face and car detectors, so install it without its dependencies:
```
pip install --no-deps mediapipe
pip install absl-py sounddevice flatbuffers
```

## Alternative: train your own classifier
`notebooks/03_sign_language.ipynb` trains a MobileNetV2 classifier on HaGRID hand-gesture photos. If MediaPipe is not installed and `models/sign_language.keras` exists, the app uses that model instead.
