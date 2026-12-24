# Task 1 – Car colour detection

**Goal:** predict the colour of each car at a traffic signal and count the cars. Blue cars get a **red** rectangle, other cars a **blue** rectangle. If people are present, show how many. GUI with a preview of the input image.

**Status:** ✅ done (`car_detector.py`, page `app_pages/task1_car_colour.py`)

## How it works
1. **Detection:** YOLOv4-tiny, pretrained on COCO (80 object classes), run with OpenCV's DNN module (`models/yolo/`). No PyTorch needed, about 0.2 s per photo on a laptop CPU. Cars, buses and trucks count as cars; people are counted separately.
2. **Colour:** the middle band of each car box (mostly paint, avoiding windows, roof background and road) is clustered with **KMeans** in HSV colour space (`utils/colors.py`). If a clearly coloured cluster covers at least 22% it wins over grey/black clusters from glass and tyres. The cluster's hue/saturation/brightness is then named (Blue, Navy, Red, White, Silver, Black…).
3. **Drawing:** blue or navy → red box, other colours → blue box, people → green box.

## Output
Counts (cars, blue cars, other cars, people), annotated image, colour breakdown.

## Limitations
Very small or heavily shadowed cars can get a grey/black colour; night photos are hard for both detection and colour.
