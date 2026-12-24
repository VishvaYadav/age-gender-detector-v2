"""Task 6: senior citizen identification on a store video, live webcam or photo."""
import tempfile
import threading
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from app_pages.common import (chips, empty_state, get_analyzer, get_image, how_it_works, input_picker, page_header, readout,
                              step, verdict)
from tasks.task6_senior_citizen.senior_tracker import CSV_COLUMNS, SeniorCitizenTracker, process_video
from utils.face_utils import SENIOR_AGE, bgr_to_rgb

LOG_PATH = Path("outputs/visits.csv")

page_header("elderly", "Senior citizens in a store",
            f"Finds every visitor in a store video or live webcam, predicts age and gender, marks anyone over {SENIOR_AGE} "
            "as a senior citizen, and saves age, gender and time of visit to a CSV file.", task="Task 6")
analyzer = get_analyzer()
st.session_state.setdefault("visit_log", [])


def add_to_log(records):
    """Number records after the existing log, keep them in the session and append them to the CSV."""
    start = len(st.session_state.visit_log)
    for k, r in enumerate(records, 1):
        r["visitor_id"] = start + k
    st.session_state.visit_log.extend(records)
    LOG_PATH.parent.mkdir(exist_ok=True)
    pd.DataFrame(records, columns=CSV_COLUMNS).to_csv(LOG_PATH, mode="a", index=False, header=not LOG_PATH.exists())


def summary(records):
    if not records:
        verdict("No visitors found", "Faces need to be visible and not too small. Try a closer video.", "amber", "search_off")
        return
    df = pd.DataFrame(records, columns=CSV_COLUMNS)
    readout([("visitors", len(df), "blue"), ("senior citizens", int((df.senior_citizen == "Yes").sum()), "red"),
             ("male", int((df.gender == "Male").sum()), "ink"), ("female", int((df.gender == "Female").sum()), "teal")])


step(1, "Choose a source")
mode = input_picker("task6", ("video", "live", "upload"))
chips([("Senior citizen", "#D64545"), ("Other visitor", "#1F9D8B")])

if mode == "video":
    video = st.file_uploader("Drop a store video (MP4, AVI, MOV, MKV)", type=["mp4", "avi", "mov", "mkv"])
    every_n = st.select_slider("Speed", options=[2, 5, 10], value=5,
                               format_func={2: "Most accurate", 5: "Balanced", 10: "Fastest"}.get,
                               help="How many frames to skip between checks.")
    step(2, "Result")
    if video is None:
        empty_state("movie", "Upload a short video of people walking past, with faces visible.")
    elif st.button("Analyse video", type="primary", icon=":material/play_arrow:"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(video.name).suffix) as tmp:
            tmp.write(video.read())
        preview, progress = st.empty(), st.progress(0.0, text="Analysing video…")

        def on_frame(frame, p):
            preview.image(bgr_to_rgb(frame), width="stretch")
            progress.progress(p, text=f"Analysing video… {p:.0%}")

        tracker = process_video(tmp.name, analyzer, every_n_frames=every_n, start_time=datetime.now(), on_frame=on_frame)
        progress.progress(1.0, text="Done")
        Path(tmp.name).unlink(missing_ok=True)
        add_to_log(tracker.records)
        st.session_state.last_video_records = tracker.records
    if video is not None and st.session_state.get("last_video_records") is not None:
        summary(st.session_state.last_video_records)

elif mode == "live":
    try:
        import av
        from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
    except ImportError:
        verdict("Live webcam needs one more package", "Run <code>pip install streamlit-webrtc</code>, then restart the app.",
                "amber", "extension")
    else:
        class LiveVisitors(VideoProcessorBase):
            def __init__(self):
                self.tracker = SeniorCitizenTracker(analyzer, max_missing=20)
                self.lock, self.n, self.last = threading.Lock(), 0, []

            def recv(self, frame):
                img = frame.to_ndarray(format="bgr24")
                self.n += 1
                with self.lock:
                    if self.n % 4 == 0:
                        self.last = self.tracker.update(img, datetime.now())
                    out = SeniorCitizenTracker.draw(img, self.last)
                return av.VideoFrame.from_ndarray(out, format="bgr24")

        st.caption("Press Start and allow camera access. When you're done, press 'Save visitors to the log'.")
        ctx = webrtc_streamer(key="senior-live", video_processor_factory=LiveVisitors,
                              media_stream_constraints={"video": True, "audio": False},
                              rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
        step(2, "Result")
        if st.button("Save visitors to the log", type="primary", icon=":material/save:", disabled=ctx.video_processor is None):
            with ctx.video_processor.lock:
                records = ctx.video_processor.tracker.finish()
                ctx.video_processor.tracker = SeniorCitizenTracker(analyzer, max_missing=20)
            add_to_log(records)
            summary(records)

else:
    bgr = get_image("task6", "upload", "Drop a photo of visitors")
    step(2, "Result")
    if bgr is None:
        empty_state("groups", "Upload a photo with one or more people. Each face is logged as a visit.")
    else:
        tracker = SeniorCitizenTracker(analyzer, min_frames=1)
        results = tracker.update(bgr, datetime.now())
        st.image(bgr_to_rgb(tracker.draw(bgr, results)), width="stretch")
        key = hash(bgr.tobytes())
        if st.session_state.get("last_photo_key") != key:          # log each photo once
            st.session_state.last_photo_key = key
            st.session_state.last_photo_records = tracker.finish()
            add_to_log(st.session_state.last_photo_records)
        summary(st.session_state.last_photo_records)

st.subheader("Visit log")
log = st.session_state.visit_log
if log:
    df = pd.DataFrame(log, columns=CSV_COLUMNS)
    st.dataframe(df.style.apply(lambda row: ["background-color:#FBE3E3"] * len(row) if row.senior_citizen == "Yes"
                                else [""] * len(row), axis=1), hide_index=True, width="stretch")
    c1, c2 = st.columns([1, 1])
    c1.download_button("Download CSV", df.to_csv(index=False), "visits.csv", "text/csv", type="primary",
                       icon=":material/download:")
    if c2.button("Clear log", icon=":material/delete:"):
        st.session_state.visit_log = []
        st.session_state.pop("last_video_records", None)
        st.rerun()
else:
    st.caption("Nothing logged yet. Visits from videos, the webcam and photos appear here.")

how_it_works(f"""
- Faces come from the shared detector; the base model gives age and gender.
- **Tracking:** each face is matched to the same visitor across frames by box overlap and distance, so a person is logged **once**, with their age averaged (median) over all frames they appear in.
- Faces seen in fewer than 3 checked frames are ignored as false detections.
- Over {SENIOR_AGE} → senior citizen (red box). The CSV has visitor id, time of visit, age, gender, senior status and frames seen.
""")
