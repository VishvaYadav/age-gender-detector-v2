"""Task 1 - Car colour detection at a traffic signal.

* YOLOv4-tiny (pretrained on the 80 COCO classes, run with OpenCV DNN - no PyTorch needed) finds
  cars and people.
* Each car's colour comes from KMeans clustering of its body pixels (utils/colors.py).
* Blue cars get a RED box, every other car a BLUE box; people get a green box and are counted.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from utils.colors import main_color
from utils.face_utils import MODELS_DIR

YOLO_DIR = MODELS_DIR / "yolo"
CAR_CLASSES = {"car", "truck", "bus"}         # 4-wheel vehicles count as cars at a signal
RED, BLUE, GREEN = (0, 0, 255), (255, 0, 0), (0, 200, 0)


@dataclass
class Detection:
    label: str
    box: tuple          # x, y, w, h
    confidence: float
    color: str = ""


class TrafficAnalyzer:
    def __init__(self, conf: float = 0.35, nms: float = 0.45, input_size: int = 416):
        cfg, weights = YOLO_DIR / "yolov4-tiny.cfg", YOLO_DIR / "yolov4-tiny.weights"
        if not weights.exists():
            raise FileNotFoundError(f"YOLO weights missing: {weights}")
        self.net = cv2.dnn.readNetFromDarknet(str(cfg), str(weights))
        self.names = (YOLO_DIR / "coco.names").read_text().strip().split("\n")
        self.out_layers = self.net.getUnconnectedOutLayersNames()
        self.conf, self.nms, self.size = conf, nms, input_size

    def detect(self, bgr: np.ndarray) -> list[Detection]:
        H, W = bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(bgr, 1 / 255.0, (self.size, self.size), swapRB=True, crop=False)
        self.net.setInput(blob)
        boxes, scores, classes = [], [], []
        for out in self.net.forward(self.out_layers):
            for d in out:
                s = d[5:]
                c = int(np.argmax(s))
                name = self.names[c]
                if s[c] < self.conf or (name not in CAR_CLASSES and name != "person"):
                    continue
                cx, cy, w, h = d[:4] * (W, H, W, H)
                boxes.append([int(cx - w / 2), int(cy - h / 2), int(w), int(h)])
                scores.append(float(s[c]))
                classes.append(name)
        keep = cv2.dnn.NMSBoxes(boxes, scores, self.conf, self.nms)
        dets = []
        for i in np.array(keep).flatten():
            x, y, w, h = boxes[i]
            x, y = max(0, x), max(0, y)
            dets.append(Detection(classes[i], (x, y, min(w, W - x), min(h, H - y)), scores[i]))
        return dets

    @staticmethod
    def car_body(bgr, box):
        """Middle band of the car box: mostly paint, avoids roof-top background, windows and road."""
        x, y, w, h = box
        return bgr[y + int(h * 0.35): y + int(h * 0.85), x + int(w * 0.1): x + int(w * 0.9)]

    def analyze(self, bgr: np.ndarray) -> dict:
        dets = self.detect(bgr)
        cars = [d for d in dets if d.label in CAR_CLASSES]
        people = [d for d in dets if d.label == "person"]
        for d in cars:
            d.color, _ = main_color(self.car_body(bgr, d.box))
        return {"cars": cars, "people": people,
                "blue_cars": sum(d.color in ("Blue", "Navy") for d in cars)}

    @staticmethod
    def draw(bgr: np.ndarray, result: dict) -> np.ndarray:
        out = bgr.copy()
        t = max(2, int(min(out.shape[:2]) / 300))
        fs = max(0.45, min(out.shape[:2]) / 1100)

        min_label_w = out.shape[1] * 0.09          # smaller (distant) boxes are drawn without a label

        def box(d, color, text):
            x, y, w, h = d.box
            cv2.rectangle(out, (x, y), (x + w, y + h), color, t if w >= min_label_w else max(1, t - 1))
            if w < min_label_w:
                return
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            ty = y if y - th - 6 > 0 else y + th + 6
            cv2.rectangle(out, (x, ty - th - 6), (x + tw + 6, ty), color, -1)
            cv2.putText(out, text, (x + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)

        for d in result["people"]:
            box(d, GREEN, "Person")
        for d in result["cars"]:
            is_blue = d.color in ("Blue", "Navy")
            box(d, RED if is_blue else BLUE, d.color)
        return out
