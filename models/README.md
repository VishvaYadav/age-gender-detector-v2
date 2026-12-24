# models/

## Trained by me on Kaggle (download from each notebook's Output tab)
| File | Notebook | Used by |
|---|---|---|
| `base_age_gender_ethnicity.keras`, `labels.json` | 01 (v1) or 01b (v2) | every face task |
| `emotion_fer2013.keras`, `emotion_labels.json` | included: FER-2013 weights from [DeepFace](https://github.com/serengil/deepface) (MIT); or train your own with notebook 02 | Task 3 |
| `sign_language.keras`, `sign_labels.json` | 03 | Task 2 |
| `voice_gender.keras`, `voice_age.keras`, `voice_emotion.keras`, `voice_labels.json` | 05 | Task 5 |

## Pretrained detectors (included)
| File | Source | Used by |
|---|---|---|
| `face_detector/deploy.prototxt`, `face_detector/res10_300x300_ssd_iter_140000_fp16.caffemodel` | [OpenCV](https://github.com/opencv/opencv/tree/4.x/samples/dnn/face_detector) | face detection |
| `hand_landmarker.task` (downloads automatically on first use) | [Google MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) | Task 2 |
| `yolo/yolov4-tiny.cfg`, `yolo/yolov4-tiny.weights`, `yolo/coco.names` | [AlexeyAB/darknet](https://github.com/AlexeyAB/darknet) | Task 1 |
