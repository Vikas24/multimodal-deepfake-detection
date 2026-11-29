"""Dashboard: overview cards, session counters and this session's real activity."""
from __future__ import annotations

import streamlit as st

from detector.config import AUDIO, IMAGE, VIDEO

from .. import html as H
from .. import state
from ..components import render


def _models_loaded() -> int:
    """How many detectors are already in memory (reads the existing lru_cache; loads nothing)."""
    from detector.audio import get_audio_detector
    from detector.image import get_image_detector

    return int(get_image_detector.cache_info().currsize) + int(get_audio_detector.cache_info().currsize)


def render_page() -> None:
    render(H.page_header("Dashboard", "Detection dashboard",
                         "Pick a modality to start. Everything on this page reflects your current browser session only."))

    kept = sum(1 for ws in st.session_state["ws"].values() if ws.get("bytes") is not None)
    c1, c2, c3 = st.columns(3)
    c1.metric("Analyses run this session", len(st.session_state["history"]))
    c2.metric("Files ready to analyse", kept)
    c3.metric("Models loaded in memory", f"{_models_loaded()} of 2")

    render('<div style="height:.6rem"></div>')
    cards = [
        ("Image", "image", "blue", "Image detection", "Upload a photo for a REAL or FAKE output from the image model.",
         ["JPG, PNG, BMP, WebP", f"Model: {IMAGE.model_id}", f"Threshold {IMAGE.threshold:.2f}"]),
        ("Audio", "audio", "violet", "Audio detection", "Upload speech for a calibrated REAL or FAKE output from the audio model.",
         ["WAV, MP3, M4A, FLAC, OGG", f"Model: {AUDIO.model_id}", f"Threshold {AUDIO.threshold:.2f}, first {AUDIO.max_seconds:.0f} s"]),
        ("Video", "video", "cyan", "Video analysis", "Frame-based screening with a separate result for the soundtrack.",
         ["MP4, MOV, AVI, MKV, WebM", f"Up to {VIDEO.max_frames} frames + audio track", f"Up to {VIDEO.max_upload_mb} MB"]),
    ]
    for column, (mode, icon_name, tone, title, text, meta) in zip(st.columns(3, gap="medium"), cards):
        with column:
            render(H.modality_card(icon_name, tone, title, text, meta))
            st.button(f"Open {mode.lower()} detection", key=f"dash_{mode}", type="primary",
                      on_click=state.go, args=("Detect",), kwargs={"mode": mode})

    render(H.section_header("Recent activity", "This session",
                            "Real analyses you ran since opening the page. This list is not saved and disappears when the session ends."))
    history = st.session_state["history"]
    if history:
        render(H.activity_table(history))
    else:
        render(H.empty_state("No analyses yet. Open a detection page and analyse a file; the result will be listed here."))

    render(H.section_header("Quick navigation", "Learn more"))
    columns = st.columns(4)
    for column, (page, label) in zip(columns, [("Technology", "How it works"), ("Blog", "Read the blog"), ("About Us", "About the project"), ("Contact", "Contact & feedback")]):
        column.button(label, key=f"quick_{page}", on_click=state.go, args=(page,))
