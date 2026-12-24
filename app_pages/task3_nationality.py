"""Task 3: nationality and emotion, with age and dress colour depending on the nationality."""
import streamlit as st

from app_pages.common import (dim, empty_state, get_analyzer, get_emotion, how_it_works, icon, image_input, page_header,
                              pct, step, subject, swatch, verdict)
from tasks.task3_nationality.nationality import NationalityAnalyzer
from utils.face_utils import bgr_to_rgb, draw_results

page_header("public", "Nationality & emotion",
            "Predicts each person's nationality and emotion. Indians also get age and dress colour, people from the "
            "United States get age, and Africans get dress colour.", task="Task 3")
analyzer = NationalityAnalyzer(get_analyzer(), get_emotion())
TONE = {"Indian": "amber", "United States": "blue", "African": "teal", "Other": "gray"}

step(1, "Add a photo")
bgr, _ = image_input("task3", label="Drop a photo (include the shirt or dress for dress colour)")

step(2, "Output")
if bgr is None:
    empty_state("person_search", "A photo showing the face and upper body works best.")
else:
    with st.spinner("Analysing…"):
        people = analyzer.analyze(bgr)
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.image(bgr_to_rgb(draw_results(bgr, people, label_fn=NationalityAnalyzer.label, color=(234, 91, 47))),
                 width="stretch")
    with right:
        if not people:
            verdict("No face found", "Try a clearer photo where the face looks at the camera.", "amber", "search_off")
        for i, r in enumerate(people, 1):
            rows = [("Nationality", f"{icon('flag')}{r['nationality']} {dim(pct(r['nationality_conf']))}"),
                    ("Emotion", f"{icon(r['emotion_icon'])}{r['emotion']} {dim(pct(r['emotion_conf']))}")]
            if "age" in r:
                rows.append(("Age", f"{icon('cake')}{r['age']} years"))
            if "dress_color" in r:
                rows.append(("Dress colour", swatch(r["dress_color"]) if r["dress_color"] != "Not visible"
                             else "Not in the photo"))
            subject(f"Person {i}", rows, tone=TONE[r["nationality"]], badge=r["nationality"])

with st.expander("What each nationality shows", icon=":material/rule:"):
    st.markdown("""
| Nationality | Shown |
|---|---|
| Indian | nationality, emotion, age, dress colour |
| United States | nationality, emotion, age |
| African | nationality, emotion, dress colour |
| Other | nationality, emotion |
""")
how_it_works("""
- **Nationality:** the base model's ethnicity output (UTKFace) mapped to groups: Indian → Indian, White → United States, Black → African, Asian and Others → Other. A face can't truly reveal nationality, so this is an approximation.
- **Emotion:** a CNN trained on FER-2013 (7 emotions) in `notebooks/02_emotion_fer2013.ipynb`.
- **Dress colour:** the area under the face is clustered with KMeans and the main colour is named.
""")
