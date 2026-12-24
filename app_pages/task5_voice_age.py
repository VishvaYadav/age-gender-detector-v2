"""Task 5: age (and emotion for seniors) from a male voice note."""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from app_pages.common import (dim, empty_state, get_voice, how_it_works, icon, page_header, pct, readout, step, subject,
                              verdict)

page_header("mic", "Age from voice",
            "Estimates age from a few seconds of a male voice. Over 60, the speaker is marked as a senior citizen and "
            "their emotion is detected too. Female voices are not accepted.", task="Task 5")
voice = get_voice()

step(1, "Add a voice note")
mode = st.segmented_control("Input", ["upload", "record"], default="upload", required=True, label_visibility="collapsed",
                            format_func={"upload": ":material/upload: Upload", "record": ":material/mic: Record"}.get)
if mode == "record":
    audio = st.audio_input("Record 3–8 seconds of speech")
else:
    audio = st.file_uploader("Drop a voice note (WAV, MP3, OGG, FLAC, OPUS)", type=["wav", "mp3", "ogg", "flac", "opus"])

step(2, "Result")
if audio is None:
    empty_state("graphic_eq", "Upload or record 3–8 seconds of clear speech. WhatsApp voice notes work too.")
else:
    suffix = Path(getattr(audio, "name", "") or "rec.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio.getvalue())
    try:
        with st.spinner("Listening…"):
            r = voice.analyze(tmp.name)
    except Exception as e:
        verdict("This audio could not be read", f"Upload a WAV or MP3 file instead. ({type(e).__name__})", "red", "error")
        st.stop()
    finally:
        Path(tmp.name).unlink(missing_ok=True)

    if not r["accepted"]:
        verdict(r["message"], f"This sounds like a female voice ({pct(r['gender_conf'])} sure). "
                              "Age detection only works on male voices.", "red", "block")
    else:
        items = [("estimated age", r["age"], "blue"), ("age group", r["age_group"], "ink")]
        if r["is_senior"]:
            items.append(("emotion", r["emotion"], "amber"))
        readout(items)
        if r["is_senior"]:
            verdict("Senior citizen", f"Estimated age {r['age']} is over 60, so emotion was detected too: "
                                      f"{r['emotion']} ({pct(r['emotion_conf'])}).", "amber", "elderly")
        else:
            verdict("Not a senior citizen", f"Estimated age {r['age']} is 60 or under, so only the age is shown.",
                    "blue", "person")
        left, right = st.columns(2, gap="large")
        with left:
            rows = [("Gender", f"{icon('male')}Male {dim(pct(r['gender_conf']))}"),
                    ("Age group", f"{icon('groups')}{r['age_group']}"), ("Estimated age", f"{icon('cake')}{r['age']} years")]
            if r["is_senior"]:
                rows.append(("Emotion", f"{icon(r['emotion_icon'])}{r['emotion']} {dim(pct(r['emotion_conf']))}"))
            subject("Voice", rows, tone="amber" if r["is_senior"] else "blue",
                    badge="Senior citizen" if r["is_senior"] else None)
        with right:
            st.caption("How likely each age group is")
            st.bar_chart(pd.Series(r["age_probs"]), height=230, color="#2F5BEA")

how_it_works("""
- **Features:** each clip becomes 144 numbers: MFCCs (shape of the voice), their change over time, pitch, spectral shape and loudness (`tasks/task5_voice_age/features.py`).
- **Gender:** trained on Mozilla Common Voice; female voices are rejected with "Upload male voice."
- **Age:** trained on male Common Voice speakers in age groups; the estimated age is the probability-weighted average of the groups' middle ages.
- **Emotion:** trained on the RAVDESS emotional speech dataset; only used for over-60s.
""")
