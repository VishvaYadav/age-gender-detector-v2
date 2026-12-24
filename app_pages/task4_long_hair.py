"""Task 4: long hair -> female, short hair -> male, but only for ages 20-30."""
import streamlit as st

from app_pages.common import empty_state, get_analyzer, how_it_works, icon, image_input, page_header, step, subject, verdict
from tasks.task4_long_hair.hair import AGE_MAX, AGE_MIN, LongHairAnalyzer
from utils.face_utils import bgr_to_rgb, draw_results

page_header("face_3", "Long hair rule",
            f"Between ages {AGE_MIN} and {AGE_MAX}, gender is decided by hair length alone: long hair → female, "
            "short hair → male. Anyone younger or older gets their real gender.", task="Task 4")
analyzer = LongHairAnalyzer(get_analyzer())

step(1, "Add a photo")
bgr, _ = image_input("task4", label="Drop a photo showing head and shoulders")

step(2, "Result")
if bgr is None:
    empty_state("add_a_photo", "Include the shoulders so it can see whether the hair falls below the chin.")
else:
    with st.spinner("Measuring hair length…"):
        people = analyzer.analyze(bgr)
    left, right = st.columns([3, 2], gap="large")
    with left:
        show_hair = st.toggle("Show detected hair", value=True)
        base = analyzer.overlay(bgr, people) if show_hair else bgr
        st.image(bgr_to_rgb(draw_results(base, people, label_fn=lambda r: f"{r['gender']}, {r['age']}",
                                         color_fn=lambda r: (45, 155, 227) if r["rule_applied"] else (61, 33, 20))),
                 width="stretch")
    with right:
        if not people:
            verdict("No face found", "Try a clearer, front-facing photo.", "amber", "search_off")
        for i, r in enumerate(people, 1):
            subject(f"Person {i}",
                    [("Predicted gender", f"{icon('female' if r['gender'] == 'Female' else 'male')}<b>{r['gender']}</b>"),
                     ("Age", f"{icon('cake')}{r['age']} years"),
                     ("Hair", f"{icon('content_cut')}{r['hair']}"),
                     ("Model's gender", r["model_gender"])],
                    tone="amber" if r["rule_applied"] else "ink",
                    badge="Hair rule used" if r["rule_applied"] else "Real gender",
                    note=r["reason"] + ("" if r["hair_visible"] else
                                        " The area below the chin isn't in the photo, so hair length is less reliable."))

how_it_works("""
1. **GrabCut** separates the person (head, hair, shoulders) from the background, starting from the detected face.
2. The **hair colour** is learned from pixels above the forehead and beside the temples, clustered with KMeans; the darkest sizeable cluster is hair.
3. **Hair pixels** are person pixels close to that colour in CIELAB space (purple in the preview).
4. **Long hair** = hair covers at least 20% of the zones beside the jaw and below the chin.
5. **Age** and the real gender come from the base model; then the 20–30 rule is applied.
""")
