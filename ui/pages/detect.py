"""Detect page: one workspace per modality (image, audio, video) with kept uploads and results.

Analysis calls go through ui.engine, which forwards to the unchanged detector package.
"""
from __future__ import annotations

import importlib
import mimetypes

import streamlit as st

from .. import components as C
from .. import html as H
from .. import state
from ..components import render

FIRST_RUN_NOTE = "The first analysis downloads the model from Hugging Face, so it can take a minute."


def _image_summary(result):
    return result.predicted_label, f"P(fake) {result.p_fake:.3f}"


def _audio_summary(result):
    return result.predicted_label, f"P(fake) {result.fake_probability:.3f}"


def _video_summary(result):
    audio = result.audio
    audio_text = f"audio {audio.prediction.predicted_label} (P(fake) {audio.prediction.fake_probability:.3f})" if audio.analysed else f"audio: {audio.status}"
    # No single label for video: the two streams are never merged.
    return None, f"visual {result.visual.label} (mean P(fake) {result.visual.mean_p_fake:.3f}); {audio_text}"


MODES = {
    "Image": dict(
        title="Image detection", icon="image", engine="run_image", show=C.show_image_result, summary=_image_summary,
        types=["jpg", "jpeg", "png", "bmp", "webp"], formats="JPG, JPEG, PNG, BMP, WebP",
        lead="Upload a photo. The image model returns probabilities for REAL and FAKE.",
    ),
    "Audio": dict(
        title="Audio detection", icon="audio", engine="run_audio", show=C.show_audio_result, summary=_audio_summary,
        types=["wav", "mp3", "m4a", "flac", "ogg"], formats="WAV, MP3, M4A, FLAC, OGG",
        lead="Upload speech. The audio model scores the first four seconds and returns calibrated probabilities.",
    ),
    "Video": dict(
        title="Video analysis", icon="video", engine="run_video", show=C.show_video_result, summary=_video_summary,
        types=["mp4", "mov", "avi", "mkv", "webm"], formats="MP4, MOV, AVI, MKV, WebM",
        lead="Frame-based screening. Frames are scored by the image model and the soundtrack by the audio model, shown separately.",
    ),
}


def _preview(mode: str, name: str, data: bytes) -> None:
    mime = mimetypes.guess_type(name)[0]
    if mode == "Image":
        st.image(data, width=340)
    elif mode == "Audio":
        st.audio(data, format=mime or "audio/wav")
    else:
        st.video(data, format=mime or "video/mp4")


def _workspace(mode: str, cfg: dict) -> None:
    ws = state.workspace(mode)
    view = ("Detect", mode)
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        with st.container(border=True):
            render('<div class="df-eyebrow">1 · Upload</div>')
            upload = st.file_uploader(f"{mode} file", type=cfg["types"], key=state.uploader_key(mode), label_visibility="collapsed")
            render(H.note(f"Supported formats: {cfg['formats']}."))

            if upload is not None:
                state.store_upload(mode, upload.name, upload.getvalue())
            elif ws["bytes"] is not None:
                if ws["seen_uploader"] and state.last_view() == view:
                    state.clear_workspace(mode)  # the file was removed with the uploader's close button
                else:
                    ws["seen_uploader"] = False  # we came back from another page: keep the file
            ws = state.workspace(mode)

            if ws["bytes"] is not None:
                _preview(mode, ws["name"], ws["bytes"])
                kb = len(ws["bytes"]) / 1024
                size = f"{kb / 1024:.1f} MB" if kb >= 1024 else f"{kb:.0f} KB"
                st.caption(f"{ws['name']} · {size}" + ("" if upload is not None else " · kept from earlier in this session"))
                st.button("Remove file", key=f"rm_{mode}", on_click=state.clear_workspace, args=(mode,))

            run = st.button(f"Analyse {mode.lower()}", key=f"run_{mode}", type="primary", disabled=ws["bytes"] is None)

    if run and ws["bytes"] is not None:
        with right, st.spinner(f"Running the {mode.lower()} analysis. {FIRST_RUN_NOTE}"):
            try:
                engine = importlib.import_module("ui.engine")  # loads detectors only when needed
                result = getattr(engine, cfg["engine"])(ws["bytes"], ws["name"])
                ws["result"], ws["error"] = result, None
                label, detail = cfg["summary"](result)
                state.add_history(mode, ws["name"], label, detail)
            except Exception as exc:  # noqa: BLE001  (shown to the user, never hidden)
                ws["result"], ws["error"] = None, f"{type(exc).__name__}: {exc}"

    with right:
        render('<div class="df-eyebrow">2 · Result</div>')
        if ws["error"]:
            st.error(ws["error"])
        elif ws["result"] is not None:
            cfg["show"](ws["result"])
        else:
            render(H.empty_state("The model's output and probabilities will appear here after you analyse a file."))


def render_page() -> None:
    render(H.page_header("Detect", "Run a detection", "Choose a media type, upload a file and analyse it. Your file and result stay available while you move around the site."))

    if "detect_mode_w" not in st.session_state:
        st.session_state["detect_mode_w"] = st.session_state["detect_mode"]
    st.radio("Media type", list(MODES), index=None, key="detect_mode_w", horizontal=True,
             label_visibility="collapsed", on_change=state.on_mode_change)
    mode = st.session_state["detect_mode"]
    cfg = MODES[mode]
    render(f'<h2 class="df-h2" style="margin:.8rem 0 .3rem">{cfg["title"]}</h2>' + H.lead(cfg["lead"]))
    _workspace(mode, cfg)
