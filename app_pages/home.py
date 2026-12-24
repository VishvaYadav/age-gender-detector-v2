"""Age, gender & ethnicity: the base model on its own."""
import streamlit as st

from app_pages.common import (dim, empty_state, get_analyzer, how_it_works, icon, image_input, page_header, pct, readout,
                              step, subject, verdict)
from utils.face_utils import bgr_to_rgb, draw_results

page_header("face", "Age, gender & ethnicity",
            "Finds every face in a photo and predicts age, gender and ethnicity with the model trained on UTKFace.",
            task="Base model")
analyzer = get_analyzer()

step(1, "Add a photo")
bgr, _ = image_input("home")

step(2, "Result")
if bgr is None:
    empty_state("add_photo_alternate", "Upload a photo or take one with the camera. Group photos work too.")
else:
    with st.spinner("Finding faces…"):
        results = analyzer.analyze(bgr)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.image(bgr_to_rgb(draw_results(bgr, results)), width="stretch")
    with right:
        if not results:
            verdict("No face found", "Try a brighter photo where the face is larger and looks at the camera.", "amber", "search_off")
        else:
            readout([("faces", len(results), "blue"),
                     ("female", sum(r["gender"] == "Female" for r in results), "teal"),
                     ("male", sum(r["gender"] == "Male" for r in results), "ink")])
            for i, r in enumerate(results, 1):
                subject(f"Face {i}",
                        [("Gender", f"{icon('female' if r['gender'] == 'Female' else 'male')}{r['gender']} {dim(pct(r['gender_conf']))}"),
                         ("Age", f"{icon('cake')}{r['age']} years"),
                         ("Ethnicity", f"{icon('diversity_3')}{r['ethnicity']} {dim(pct(r['ethnicity_conf']))}")],
                        tone="amber" if r["is_senior"] else "blue", badge="Over 60" if r["is_senior"] else None)

p = analyzer.predictor
how_it_works(f"""
- **Face detection:** OpenCV's DNN face detector (res10 SSD) finds every face.
- **Crop:** each face box is widened by 25% to match how UTKFace photos are framed.
- **Model in use:** {p.version}, input {p.img_size}×{p.img_size} {p.color_mode}.
- **Outputs:** gender, ethnicity (White, Black, Asian, Indian, Others) and age, from one network with three heads.
- **Training:** `notebooks/01_base_model_training.ipynb` (custom CNN) and `notebooks/01b_base_model_transfer.ipynb` (EfficientNetB0 transfer learning).
""")
