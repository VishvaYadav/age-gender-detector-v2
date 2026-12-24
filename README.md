# Age & Gender Detector — Internship Extensions

A face-based **age, gender and ethnicity detector** trained on the [UTKFace](https://www.kaggle.com/datasets/jangedoo/utkface-new) dataset (my training project), extended with six internship tasks that reuse and build on the same pipeline, all in one Streamlit app.

## Run it
```bash
git clone https://github.com/VishvaYadav/age-gender-detector.git
cd age-gender-detector
python -m venv venv
venv\Scripts\activate            # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
pip install --no-deps mediapipe            # sign language (see tasks/task2_sign_language)
pip install absl-py sounddevice flatbuffers
streamlit run app.py
```
On Windows you can also double-click **`run_app.bat`**, or **`run_app_anytime.bat`** to keep the sign language page open outside 6–10 PM for testing.
The app opens on a **Start here** page with a card for every tool. Each tool page works the same way: **1. add a photo, video or voice note → 2. see the result** next to it.

## Base model
One shared network with three outputs: **gender** (male/female), **ethnicity** (White, Black, Asian, Indian, Others) and **age** in years.

| Version | Notebook | Approach |
|---|---|---|
| v1 | [`notebooks/01_base_model_training.ipynb`](notebooks/01_base_model_training.ipynb) | custom 5-block CNN, 128×128 grayscale |
| v2 | [`notebooks/01b_base_model_transfer.ipynb`](notebooks/01b_base_model_transfer.ipynb) | EfficientNetB0 pretrained on ImageNet, colour, strong augmentation, two-stage fine-tuning: much better on real phone and webcam photos |

Both save the same file names (`models/base_age_gender_ethnicity.keras` + `models/labels.json`); `labels.json` tells the app which preprocessing to use, so the app works with either.

**Pipeline** (`utils/face_utils.py`): OpenCV DNN face detector (res10 SSD) → each face box widened by 25% to match UTKFace framing → preprocessing from `labels.json` → one batched prediction for all faces.

## Internship tasks
| # | Task | How it builds on the project | Models |
|---|---|---|---|
| 1 | [Car colour at a traffic signal](tasks/task1_car_colour) | same detect → crop → classify pipeline, applied to vehicles | YOLOv4-tiny (COCO, pretrained) + KMeans colour clustering |
| 2 | [Sign language words, 6–10 PM only](tasks/task2_sign_language) | same detect-then-classify pipeline, applied to hands | MediaPipe hand landmarks + my sign rules (optional trained classifier: [notebook 03](notebooks/03_sign_language.ipynb)) |
| 3 | [Nationality + emotion (+ age, dress colour)](tasks/task3_nationality) | nationality from the base model's **ethnicity** head; age from its **age** head | base model + FER-2013 emotion CNN (DeepFace weights, or my own from [notebook 02](notebooks/02_emotion_fer2013.ipynb)) + KMeans |
| 4 | [Long hair rule for ages 20–30](tasks/task4_long_hair) | age and real gender from the base model | base model + GrabCut / CIELAB hair segmentation |
| 5 | [Age and emotion from a male voice](tasks/task5_voice_age) | the age/gender idea moved from faces to voices | 3 MLPs on MFCC + pitch features ([notebook 05](notebooks/05_voice_models.ipynb)) |
| 6 | [Senior citizens in a store video](tasks/task6_senior_citizen) | base model on every face in every frame + visitor tracking | base model + IoU tracker, CSV log |

## Project structure
```
age-gender-detector/
├── app.py                 # Streamlit app (navigation + style)
├── app_pages/             # start page (overview.py), one page per tool, shared UI kit (common.py)
├── utils/                 # shared code
│   ├── face_utils.py      #   face detection + base-model prediction
│   ├── emotion.py         #   facial emotion (FER-2013 model)
│   ├── colors.py          #   KMeans dominant colour + colour names
│   └── demo.py            #   python -m utils.demo photo.jpg
├── tasks/                 # the logic of each task (no UI code)
├── notebooks/             # Kaggle training notebooks (01, 01b, 02, 03, 05)
├── models/                # trained models + pretrained detectors
└── .streamlit/config.toml # app theme
```

## Training the models (Kaggle)
| Notebook | Kaggle inputs | Settings | Output files → `models/` |
|---|---|---|---|
| 01b base model v2 | UTKFace (jangedoo/utkface-new) | GPU, Internet on | `base_age_gender_ethnicity.keras`, `labels.json` |
| 02 emotion | FER-2013 (train/test folders) | GPU | `emotion_fer2013.keras`, `emotion_labels.json` |
| 03 sign language | a HaGRID dataset with one folder per gesture | GPU, Internet on | `sign_language.keras`, `sign_labels.json` |
| 05 voice | Common Voice (with age/gender CSVs) + RAVDESS | CPU is fine | `voice_gender.keras`, `voice_age.keras`, `voice_emotion.keras`, `voice_labels.json` |

Every notebook finds its dataset files automatically and saves small, optimizer-free model files.

## Notes and limitations
- Appearance cannot reveal nationality; Task 3 maps ethnicity groups to nationalities as the task asks, and this is an approximation.
- Hair length (Task 4) needs the shoulders in the photo; very dark backgrounds that match hair colour can confuse it.
- Ages over 60 are rarer in UTKFace and Common Voice, so senior predictions near 60 are less certain.
- Live webcam video uses `streamlit-webrtc`. It is imported before TensorFlow in `app.py` because importing it afterwards crashes some systems.
