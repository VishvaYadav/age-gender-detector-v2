"""Task 1: car colour and counts at a traffic signal."""
from collections import Counter

import streamlit as st

from app_pages.common import (chips, empty_state, get_traffic, how_it_works, image_input, page_header, readout, step,
                              verdict)
from utils.colors import swatch_hex
from utils.face_utils import bgr_to_rgb

page_header("directions_car", "Car colours at a signal",
            "Counts cars and people in a traffic photo and names each car's colour. "
            "Blue cars get a red box, other cars a blue box, people a green box.", task="Task 1")
traffic = get_traffic()

step(1, "Add a traffic photo")
bgr, _ = image_input("task1", label="Drop a photo of a road or junction", allow_camera=False)

step(2, "Result")
if bgr is None:
    empty_state("traffic", "Upload a photo of a road or junction. Cars, buses and trucks all count as cars.")
else:
    with st.spinner("Detecting cars and people…"):
        result = traffic.analyze(bgr)
    cars, people = result["cars"], result["people"]
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.image(bgr_to_rgb(traffic.draw(bgr, result)), width="stretch")
        chips([("Blue car", "#D64545"), ("Other car", "#2F5BEA"), ("Person", "#1F9D8B")])
    with right:
        readout([("cars", len(cars), "blue"), ("blue cars", result["blue_cars"], "red"),
                 ("other cars", len(cars) - result["blue_cars"], "ink"), ("people", len(people), "teal")])
        if not cars and not people:
            verdict("Nothing detected", "Try a clearer photo where the cars are not tiny or blurred.", "amber", "search_off")
        if cars:
            st.subheader("Cars by colour")
            chips([(f"{c}: {n}", swatch_hex(c)) for c, n in Counter(d.color for d in cars).most_common()])
            if len(people):
                verdict(f"{len(people)} {'person' if len(people) == 1 else 'people'} at the signal", "", "teal", "directions_walk")

how_it_works("""
- **Detection:** YOLOv4-tiny, pretrained on the COCO dataset, run with OpenCV's DNN module. Only cars, buses, trucks and people are kept.
- **Colour:** the middle band of each car (mostly paint, avoiding windows and road) is clustered with **KMeans** in HSV colour space; a clearly coloured cluster wins over grey glass and tyres, and its hue is named.
- **Boxes:** blue or navy → red, every other colour → blue. Small, distant cars get a box without a label to keep the image readable.
""")
