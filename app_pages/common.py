"""Shared look (CSS + small HTML components), input widgets and cached model loaders for every page."""
from __future__ import annotations

import html

import streamlit as st
from PIL import Image, ImageOps

from utils.face_utils import FaceAnalyzer, pil_to_bgr

TONES = {"ink": "#14213D", "blue": "#2F5BEA", "red": "#D64545", "amber": "#E39B2D", "teal": "#1F9D8B",
         "gray": "#7A8699"}

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root { --ink:#1E1B3A; --mist:#F5F4FB; --line:#E6E3F3; --paper:#FFFFFF; --cobalt:#5B3FD0; --cobalt-soft:#EEEAFB;
        --red:#D9434B; --amber:#E08A1E; --teal:#16A085; --muted:#6B6785; --shadow:0 4px 18px rgba(60,40,140,.07); }

.stApp { background: var(--mist); }
.stApp, .stMarkdown, p, li, label, input, textarea, button, [data-testid="stMarkdownContainer"] { font-family: 'Inter', system-ui, sans-serif; }
[data-testid="stIconMaterial"], .material-symbols-rounded, span[translate="no"] { font-family: 'Material Symbols Rounded' !important; }
h1, h2, h3, .hd-title, .tool-name, .subject-t, .ro-v, .verdict b { font-family: 'Inter', system-ui, sans-serif !important; letter-spacing: -0.015em; color: var(--ink); }
h2 { font-size: 1.25rem !important; font-weight: 700 !important; } h3 { font-size: 1.05rem !important; font-weight: 600 !important; }
.block-container { padding-top: 2.6rem; padding-bottom: 4rem; max-width: 1180px; }
header[data-testid="stHeader"] { background: transparent; }

/* material icon inside our own HTML */
.mi { font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; line-height: 1; display: inline-block;
      font-feature-settings: 'liga'; -webkit-font-smoothing: antialiased; font-size: 1.25em; vertical-align: -0.22em; }

/* sidebar: white panel, purple active item */
section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a { border-radius: 10px; color: var(--ink); font-weight: 500; }
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] { background: var(--cobalt-soft); color: var(--cobalt); font-weight: 600; }
.sb-brand { display: flex; align-items: center; gap: .55rem; font-weight: 700; font-size: 1.05rem; color: var(--ink); line-height: 1.2; }
.sb-brand .mi { color: #fff; background: var(--cobalt); font-size: 1.3rem; padding: .35rem; border-radius: 10px; }
.sb-sub { color: var(--muted); font-size: .84rem; margin: .25rem 0 .2rem; }

/* page header: soft card with an icon tile */
.hd { position: relative; display: flex; gap: 1rem; align-items: center; padding: 1.2rem 1.4rem; margin: 0 0 1.3rem;
      background: var(--paper); border-radius: 16px; box-shadow: var(--shadow); }
.hd .c { display: none; }
.hd-icon { flex: 0 0 auto; width: 52px; height: 52px; border-radius: 14px; background: var(--cobalt); color: #fff;
           display: grid; place-items: center; }
.hd-icon .mi { font-size: 28px; vertical-align: 0; }
.hd-title { font-size: clamp(1.4rem, 3vw, 1.9rem); font-weight: 700; line-height: 1.15; margin: 0; }
.hd-task { font-size: .76rem; font-weight: 600; color: var(--cobalt); background: var(--cobalt-soft);
           padding: .15rem .55rem; border-radius: 999px; margin-left: .6rem; vertical-align: .3em; }
.hd-lead { color: var(--muted); font-size: .97rem; line-height: 1.55; max-width: 70ch; margin: .3rem 0 0; }

/* step labels: 1 = give input, 2 = see result */
.step { display: flex; align-items: center; gap: .55rem; font-weight: 600; color: var(--ink); margin: .3rem 0 .6rem; font-size: 1rem; }
.step .n { width: 1.6rem; height: 1.6rem; border-radius: 50%; background: var(--cobalt); color: #fff; display: grid; place-items: center;
           font-size: .82rem; font-weight: 700; }

/* empty state */
.empty { background: var(--paper); border: 1.5px dashed #C9C2EA; border-radius: 16px; padding: 2.4rem 1.2rem; text-align: center; color: var(--muted); }
.empty .mi { font-size: 2.6rem; color: #A99CE0; display: block; margin: 0 auto .5rem; }

/* readout: measured values as tiles */
.readout { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: .7rem; margin: 0 0 1rem; }
.ro { background: var(--paper); border-radius: 14px; box-shadow: var(--shadow); padding: .8rem 1rem .85rem; border-left: 4px solid var(--tone); }
.ro-v { font-size: 1.55rem; font-weight: 700; color: var(--ink); line-height: 1.15; }
.ro-l { font-size: .84rem; color: var(--muted); margin-top: .15rem; }

/* subject: one detected person / car / voice */
.subject { background: var(--paper); border-radius: 16px; box-shadow: var(--shadow); padding: 1rem 1.1rem .9rem; margin-bottom: .8rem;
           border-top: 4px solid var(--tone); }
.subject-h { display: flex; justify-content: space-between; align-items: center; gap: .5rem; flex-wrap: wrap; margin-bottom: .6rem; }
.subject-t { font-weight: 700; font-size: 1.05rem; color: var(--ink); }
.badge { font-size: .76rem; font-weight: 600; padding: .18rem .6rem; border-radius: 999px; color: #fff; background: var(--tone); }
/* key-value rows: label on the left, value on the right, like a results list */
.kv { display: grid; grid-template-columns: 1fr auto; gap: .45rem 1rem; margin: 0; padding: 0; font-size: .95rem; }
.subject dl.kv { margin: 0 !important; padding: 0 !important; padding-inline-start: 0 !important; margin-inline-start: 0 !important; width: 100%; }
.kv dt, .kv dd { margin: 0; padding: .55rem .75rem; background: var(--mist); }
.kv dt { color: var(--muted); border-radius: 10px 0 0 10px; }
.kv dd { color: var(--ink); font-weight: 600; text-align: right; border-radius: 0 10px 10px 0; }
.kv dd .mi { color: var(--tone); margin-right: .25rem; }
.sub { color: var(--muted); font-weight: 400; }
.note { color: var(--muted); font-size: .86rem; margin-top: .55rem; line-height: 1.5; }

/* verdict banner: tinted card */
.verdict { display: flex; gap: .8rem; align-items: flex-start; background: var(--paper); border-radius: 14px; box-shadow: var(--shadow);
           padding: .9rem 1.1rem; margin: 0 0 1rem; color: var(--ink); border-left: 5px solid var(--tone); }
.verdict > .mi { color: var(--tone); font-size: 1.7rem; vertical-align: 0; }
.verdict b { font-size: 1.1rem; display: block; margin-bottom: .1rem; }

/* chips + colour swatches */
.chips { display: flex; flex-wrap: wrap; gap: .45rem; margin: .1rem 0 .9rem; }
.chip { display: inline-flex; align-items: center; gap: .4rem; background: var(--paper); border: 1px solid var(--line);
        border-radius: 999px; padding: .2rem .7rem; font-size: .86rem; color: var(--ink); }
.dot { width: .72rem; height: .72rem; border-radius: 50%; display: inline-block; border: 1px solid rgba(30,27,58,.2); vertical-align: -.05em; }
.big-word { font-size: clamp(2.2rem, 7vw, 3.2rem); font-weight: 700; color: var(--cobalt); line-height: 1.05; margin: .1rem 0 .35rem; }

/* overview tool cards */
.tool { display: flex; gap: .9rem; align-items: flex-start; }
.tool .mi { font-size: 26px; color: var(--cobalt); background: var(--cobalt-soft); border-radius: 12px; padding: 10px; vertical-align: 0; }
.tool-name { font-weight: 700; font-size: 1.02rem; margin: 0 0 .15rem; }
.tool-desc { color: var(--muted); font-size: .9rem; line-height: 1.45; margin: 0; }
.tool-task { font-size: .76rem; color: var(--muted); margin-top: .35rem; }
[data-testid="stVerticalBlockBorderWrapper"] { background: var(--paper); }
[data-testid="stVerticalBlockBorderWrapper"] > div > div > [data-testid="stVerticalBlock"] { gap: .6rem; }

/* streamlit widgets */
[data-testid="stImage"] img { border-radius: 14px; }
[data-testid="stFileUploaderDropzone"] { background: var(--paper); border: 1.5px dashed #C9C2EA; border-radius: 14px; }
.stButton > button, .stDownloadButton > button, [data-testid="stPageLink"] a { border-radius: 10px; font-weight: 600; }
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] { background: var(--cobalt); border-color: var(--cobalt); }
button:focus-visible, a:focus-visible, [role="tab"]:focus-visible { outline: 3px solid #B9A8FF !important; outline-offset: 2px; }

@media (max-width: 640px) {
  .block-container { padding-left: .9rem; padding-right: .9rem; padding-top: 2.8rem; }
  .hd { padding: 1rem; gap: .8rem; } .hd-icon { width: 44px; height: 44px; } .hd-icon .mi { font-size: 24px; }
  .kv { grid-template-columns: 1fr; gap: .2rem; } .kv dt { border-radius: 10px 10px 0 0; } .kv dd { border-radius: 0 0 10px 10px; text-align: left; }
}
"""


def apply_style():
    st.html(f"<style>{CSS}</style>")


def _e(x) -> str:
    return html.escape(str(x))


def icon(name: str) -> str:
    """HTML for a Material Symbols icon (the icon font Streamlit already loads)."""
    return f'<span class="mi" aria-hidden="true">{_e(name)}</span>'


# --------------------------------------------------------------------------- layout pieces
def page_header(icon_name: str, title: str, lead: str, task: str | None = None):
    t = f'<span class="hd-task">{_e(task)}</span>' if task else ""
    st.html(f'<div class="hd"><i class="c tl"></i><i class="c tr"></i><i class="c bl"></i><i class="c br"></i>'
            f'<div class="hd-icon">{icon(icon_name)}</div><div><h1 class="hd-title">{_e(title)}{t}</h1>'
            f'<p class="hd-lead">{lead}</p></div></div>')


def step(n: int, text: str):
    st.html(f'<div class="step"><span class="n">{n}</span>{_e(text)}</div>')


def empty_state(icon_name: str, text: str):
    st.html(f'<div class="empty">{icon(icon_name)}{_e(text)}</div>')


def readout(items):
    """items: [(label, value, tone)]"""
    cells = "".join(f'<div class="ro" style="--tone:{TONES.get(t, t)}"><div class="ro-v">{_e(v)}</div>'
                    f'<div class="ro-l">{_e(l)}</div></div>' for l, v, t in items)
    st.html(f'<div class="readout">{cells}</div>')


def subject(title: str, rows, tone: str = "blue", badge: str | None = None, note: str | None = None):
    """rows: [(label, value_html)] - values may contain trusted HTML (icons, swatches)."""
    color = TONES.get(tone, tone)
    b = f'<span class="badge">{_e(badge)}</span>' if badge else ""
    kv = "".join(f"<dt>{_e(k)}</dt><dd>{v}</dd>" for k, v in rows)
    n = f'<div class="note">{note}</div>' if note else ""
    st.html(f'<div class="subject" style="--tone:{color}"><div class="subject-h"><span class="subject-t">{_e(title)}</span>'
            f'{b}</div><dl class="kv">{kv}</dl>{n}</div>')


def verdict(title: str, body: str = "", tone: str = "blue", icon_name: str = "info"):
    st.html(f'<div class="verdict" style="--tone:{TONES.get(tone, tone)}">{icon(icon_name)}'
            f'<div><b>{_e(title)}</b>{body}</div></div>')


def chips(items):
    """items: [(text, hex_color_or_None)]"""
    out = "".join(f'<span class="chip">{f"<span class=dot style=background:{c}></span>" if c else ""}{_e(t)}</span>'
                  for t, c in items)
    st.html(f'<div class="chips">{out}</div>')


def swatch(name: str) -> str:
    from utils.colors import swatch_hex
    return f'<span class="dot" style="background:{swatch_hex(name)}"></span>&nbsp;{_e(name)}'


def dim(text: str) -> str:
    return f'<span class="sub">({_e(text)})</span>'


def pct(x: float) -> str:
    return f"{x:.0%}"


def how_it_works(markdown: str):
    with st.expander("How it works", icon=":material/info:"):
        st.markdown(markdown)


# --------------------------------------------------------------------------- inputs
MODES = {"upload": ":material/upload: Upload", "camera": ":material/photo_camera: Camera",
         "live": ":material/videocam: Live video", "video": ":material/movie: Video file"}


def input_picker(key: str, modes=("upload", "camera")) -> str:
    """One clear switch for how the user gives input. Returns the chosen mode."""
    if len(modes) == 1:                       # nothing to choose
        return modes[0]
    return st.segmented_control("Input", list(modes), default=modes[0], format_func=MODES.get, required=True,
                                key=f"{key}_mode", label_visibility="collapsed")


def get_image(key: str, mode: str, label: str = "Drop a photo here"):
    """Upload or camera snapshot -> BGR array, or None until the user gives one."""
    if mode == "camera":
        file = st.camera_input("Take a photo", key=f"{key}_camera", label_visibility="collapsed")
    else:
        file = st.file_uploader(label, type=["jpg", "jpeg", "png", "webp"], key=f"{key}_upload")
    if file is None:
        return None
    pil = ImageOps.exif_transpose(Image.open(file))          # respect phone photo rotation
    pil.thumbnail((1600, 1600))                              # big photos -> faster, same result
    return pil_to_bgr(pil)


def image_input(key: str, label: str = "Drop a photo here", allow_camera: bool = True):
    """Picker + image in one call -> (BGR or None, mode)."""
    mode = input_picker(key, ("upload", "camera") if allow_camera else ("upload",))
    return get_image(key, mode, label), mode


# --------------------------------------------------------------------------- model loaders
def _load(factory, what: str):
    try:
        return factory()
    except FileNotFoundError as e:
        verdict(f"{what} needs its model file", f"<div class='note'>{_e(e)}</div>", "amber", "download")
        st.stop()


@st.cache_resource(show_spinner="Loading the face model…")
def _faces():
    return FaceAnalyzer()


@st.cache_resource(show_spinner="Loading the emotion model…")
def _emotion():
    from utils.emotion import EmotionPredictor
    return EmotionPredictor()


@st.cache_resource(show_spinner="Loading the traffic detector…")
def _traffic():
    from tasks.task1_car_colour.car_detector import TrafficAnalyzer
    return TrafficAnalyzer()


@st.cache_resource(show_spinner="Loading the hand-sign reader (first time: downloads an 8 MB hand model)…")
def _sign():
    """MediaPipe hand landmarks + our sign rules; falls back to a trained Keras sign model if MediaPipe is missing."""
    try:
        from tasks.task2_sign_language.hand_signs import HandSignReader
        return HandSignReader()
    except ImportError:
        from tasks.task2_sign_language.sign_model import SIGN_MODEL, SignClassifier
        if SIGN_MODEL.exists():
            return SignClassifier()
        raise FileNotFoundError("MediaPipe is not installed. In the project folder run:  "
                                "pip install --no-deps mediapipe   then   pip install absl-py sounddevice flatbuffers")
    except OSError as e:          # the hand model could not be downloaded
        raise FileNotFoundError(f"Could not download the hand model ({e}). Check your internet connection and reload.")


@st.cache_resource(show_spinner="Loading the voice models…")
def _voice():
    from tasks.task5_voice_age.voice_model import VoiceAnalyzer
    return VoiceAnalyzer()


def get_analyzer():          return _load(_faces, "Face analysis")
def load_analyzer_or_stop(): return get_analyzer()
def get_emotion():           return _load(_emotion, "Emotion detection")
def get_traffic():           return _load(_traffic, "Car detection")
def get_sign():              return _load(_sign, "Sign language")
def get_voice():             return _load(_voice, "Voice analysis")
