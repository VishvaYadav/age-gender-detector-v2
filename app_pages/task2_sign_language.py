"""Task 2: sign language words from a photo or live video, only between 6 PM and 10 PM."""
import cv2
import streamlit as st

from app_pages.common import (chips, empty_state, get_image, get_sign, how_it_works, input_picker, page_header, pct, step,
                              verdict)
from tasks.task2_sign_language.sign_model import Smoother, is_operational, now_local, time_until_open
from utils.face_utils import bgr_to_rgb

page_header("sign_language", "Sign language to words",
            "Show a hand sign to the camera or upload a photo of one, and the matching word appears. "
            "Works between 6 PM and 10 PM (India time).", task="Task 2")

now = now_local()
if not is_operational(now):
    verdict("Closed right now", f"It is {now:%I:%M %p}. Sign detection runs from 6:00 PM to 10:00 PM, "
                                f"so it opens in {time_until_open(now)}.", "amber", "schedule")
    st.caption("Testing outside these hours? Start the app with run_app_anytime.bat instead of run_app.bat.")
    st.stop()

verdict("Open now", f"It is {now:%I:%M %p}. Sign detection runs until 10:00 PM.", "teal", "check_circle")
reader = get_sign()
draw = getattr(reader, "draw", None)                       # the MediaPipe reader can draw the hand skeleton
st.caption("Signs it knows")
chips([(w, None) for w in dict.fromkeys(reader.words.values())])

step(1, "Show a sign")
mode = input_picker("task2", ("upload", "camera", "live"))

if mode == "live":
    try:
        import av
        from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
    except ImportError:
        verdict("Live video needs one more package", "Run <code>pip install streamlit-webrtc</code>, then restart the app.",
                "amber", "extension")
    else:
        class SignVideo(VideoProcessorBase):
            def __init__(self):
                self.n, self.word, self.pts, self.smooth = 0, None, None, Smoother(n=7, min_conf=0.45)

            def recv(self, frame):
                img = frame.to_ndarray(format="bgr24")
                self.n += 1
                if self.n % 2 == 0:                         # analyse every 2nd frame -> smooth video
                    pred = reader.predict(img)
                    self.pts = pred.get("landmarks")
                    self.word = self.smooth.add(pred)
                if draw is not None:
                    img = draw(img, self.pts)
                h, w = img.shape[:2]
                cv2.rectangle(img, (0, h - 70), (w, h), (61, 33, 20), -1)
                cv2.putText(img, self.word or "Show a sign...", (20, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                            (255, 255, 255), 3, cv2.LINE_AA)
                return av.VideoFrame.from_ndarray(img, format="bgr24")

        st.caption("Press Start and allow camera access. Hold each sign steady for about a second; the word appears at the bottom.")
        webrtc_streamer(key="sign-live", video_processor_factory=SignVideo,
                        media_stream_constraints={"video": True, "audio": False},
                        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
else:
    bgr = get_image("task2", mode, "Drop a photo of a hand sign")
    step(2, "Result")
    if bgr is None:
        empty_state("back_hand", "Upload or take a photo of one hand making a sign, with the whole hand in view.")
    else:
        pred = reader.predict(bgr)
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.image(bgr_to_rgb(draw(bgr, pred.get("landmarks")) if draw else bgr), width="stretch")
        with right:
            if pred.get("found") is False:
                verdict("No hand found", "Make sure the whole hand is in the photo, in good light.", "amber", "search_off")
            elif pred.get("known") is False or pred["confidence"] < 0.4:
                verdict("Sign not recognised", "Try one of the signs listed above, held clearly towards the camera.",
                        "amber", "help")
            else:
                st.html(f'<div class="big-word">{pred["word"]}</div>')
                st.caption(f"Hand detection confidence {pct(pred['confidence'])}")
                for word, p in pred.get("top", []):
                    st.progress(p, text=f"{word}  {pct(p)}")

how_it_works("""
- **Hand landmarks:** MediaPipe's pretrained Hand Landmarker (Google) finds 21 points on the hand: wrist, knuckles and finger joints.
- **Our sign logic:** a finger counts as straight when its tip is clearly farther from the wrist than its middle joint; the thumb counts as out when its tip is away from the palm. The pattern of straight fingers (and where the thumb points) gives the word: open hand → *Hello*, fist → *Yes*, thumb up → *Good*, thumb down → *Bad*, index → *One*, V → *Peace*, thumb + index + pinky → *I love you*, thumb + pinky → *Call me*, index + pinky → *Rock on*, four fingers with thumb tucked → *Stop*, thumb touching index tip → *OK*.
- Measuring from the wrist makes it work for left or right hands, tilted hands and any distance.
- **Live video:** every second frame is analysed and the word shown is a majority vote over the last few frames, so it doesn't flicker.
- **Time window:** checked against India time on every page load; outside 6–10 PM nothing runs.
""")
