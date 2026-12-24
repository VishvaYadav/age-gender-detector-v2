"""Age & Gender Detector - main Streamlit app.

Run locally:   streamlit run app.py
A start page lists every tool; each internship task is its own page and builds on the base model
in utils/face_utils.py.
"""
# streamlit-webrtc (live video) must be imported BEFORE TensorFlow: importing it after TensorFlow
# makes their native libraries clash and the app crashes. Optional - the app works without it.
try:
    import streamlit_webrtc  # noqa: F401
except Exception:
    pass

import streamlit as st

from app_pages.common import apply_style, icon

st.set_page_config(page_title="Age & Gender Detector", page_icon=":material/face:", layout="wide")
apply_style()

PAGES = {
    "overview": st.Page("app_pages/overview.py", title="Start here", icon=":material/apps:", default=True),
    "face": st.Page("app_pages/home.py", title="Age, gender & ethnicity", icon=":material/face:"),
    "nationality": st.Page("app_pages/task3_nationality.py", title="Nationality & emotion", icon=":material/public:"),
    "hair": st.Page("app_pages/task4_long_hair.py", title="Long hair rule", icon=":material/face_3:"),
    "senior": st.Page("app_pages/task6_senior_citizen.py", title="Senior citizens", icon=":material/elderly:"),
    "cars": st.Page("app_pages/task1_car_colour.py", title="Car colours", icon=":material/directions_car:"),
    "sign": st.Page("app_pages/task2_sign_language.py", title="Sign language", icon=":material/sign_language:"),
    "voice": st.Page("app_pages/task5_voice_age.py", title="Age from voice", icon=":material/mic:"),
}
st.session_state["_pages"] = PAGES          # the start page links to these

with st.sidebar:
    st.html(f'<div class="sb-brand">{icon("center_focus_strong")}Age &amp; Gender Detector</div>'
            '<div class="sb-sub">Face, traffic and voice tools built on one UTKFace model</div>')

nav = st.navigation({
    "": [PAGES["overview"]],
    "Faces": [PAGES["face"], PAGES["nationality"], PAGES["hair"], PAGES["senior"]],
    "Traffic, hands & voice": [PAGES["cars"], PAGES["sign"], PAGES["voice"]],
})
nav.run()
