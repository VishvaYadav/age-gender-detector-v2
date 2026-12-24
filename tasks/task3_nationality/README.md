# Task 3 – Nationality detection

**Goal:** predict nationality and emotion from an uploaded image.
- **Indian:** + age + dress colour
- **United States:** + age
- **African:** + dress colour
- **Other nationalities:** nationality + emotion only

GUI with image preview and an output section.

**Status:** ✅ done (`nationality.py`, page `app_pages/task3_nationality.py`, emotion training `notebooks/02_emotion_fer2013.ipynb`)

## How it builds on the base model
- **Nationality** comes from the base model's **ethnicity** head (trained on UTKFace): the ethnicity probabilities are summed into groups (Indian → Indian, White → United States, Black → African, Asian + Others → Other).
- **Age** comes from the base model's **age** head.
- **Emotion:** a CNN trained on FER-2013 (48×48 grayscale faces, 7 emotions), `utils/emotion.py`. The included `models/emotion_fer2013.keras` uses the FER-2013 weights published by the open-source [DeepFace](https://github.com/serengil/deepface) project (MIT licence), rebuilt for Keras 3. To use a model you trained yourself, run `notebooks/02_emotion_fer2013.ipynb` on Kaggle and replace the two `emotion_*` files.
- **Dress colour:** the region under the face (from the neck, about two face-heights tall and two face-widths wide) is clustered with KMeans and the main colour is named (`utils/colors.py`). If the clothes are not in the photo it says "Not visible".

## Limitation
A face cannot reveal someone's nationality. This is an ethnicity-based approximation, done as the task specifies.
