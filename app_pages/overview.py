"""Start page: every tool as a card with one button to open it."""
import streamlit as st

from app_pages.common import icon, page_header

page_header("center_focus_strong", "Age & Gender Detector",
            "Choose a tool below. Each one takes a photo, video or voice note and shows the result right next to it.")

PAGES = st.session_state.get("_pages", {})
TOOLS = [
    ("face", "face", "Age, gender & ethnicity", "Find every face in a photo and predict age, gender and ethnicity.", "Base model"),
    ("nationality", "public", "Nationality & emotion", "Nationality and emotion, plus age and dress colour where the rules ask for them.", "Task 3"),
    ("hair", "face_3", "Long hair rule", "For ages 20–30, decide gender from hair length; otherwise the real gender.", "Task 4"),
    ("senior", "elderly", "Senior citizens", "Count store visitors, flag anyone over 60, and save a visit log (CSV).", "Task 6"),
    ("cars", "directions_car", "Car colours", "Count cars and people at a signal; blue cars get a red box.", "Task 1"),
    ("sign", "sign_language", "Sign language", "Turn hand signs into words from a photo or live video, 6–10 PM.", "Task 2"),
    ("voice", "mic", "Age from voice", "Estimate age from a male voice; over 60 also gets emotion.", "Task 5"),
]

for row in range(0, len(TOOLS), 3):
    cols = st.columns(3, gap="medium")
    for col, (key, ic, name, desc, task) in zip(cols, TOOLS[row:row + 3]):
        with col, st.container(border=True, height="stretch"):
            st.html(f'<div class="tool">{icon(ic)}<div><p class="tool-name">{name}</p>'
                    f'<p class="tool-desc">{desc}</p><div class="tool-task">{task}</div></div></div>')
            if key in PAGES:
                st.page_link(PAGES[key], label=f"Open {name.lower()}", icon=":material/open_in_new:")

