"""Streamlit rendering helpers shared by the pages (navigation bar, footer, result displays)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from . import html as H
from . import state, theme
from .content import NAV, REPO_URL
from .icons import icon


def render(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def inject_css() -> None:
    st.markdown(f"<style>{theme.css()}</style>", unsafe_allow_html=True)


def top_nav() -> None:
    brand, nav, account = st.columns([2.3, 7.2, 2.5], vertical_alignment="center")
    with brand:
        render(
            f'<div class="df-brand"><div class="mark">{icon("shield", 20)}</div>'
            '<div>Deepfake Detection<small>Multimodal screening</small></div></div>'
        )
    with nav:
        st.radio("Navigation", NAV, index=None, key="nav_page", horizontal=True, label_visibility="collapsed", on_change=state.on_nav_change)
    with account:
        if st.session_state.get("demo_user"):
            who, out = st.columns([1.2, 1])
            who.caption("Demo session")
            out.button("Log out", key="nav_logout", on_click=state.logout)
        else:
            login, signup = st.columns(2)
            login.button("Log in", key="nav_login", on_click=state.open_overlay, args=("login",))
            signup.button("Sign up", key="nav_signup", type="primary", on_click=state.open_overlay, args=("signup",))


def footer() -> None:
    render(
        H.footer(
            REPO_URL,
            [
                "Final-year B.Tech project. Results are estimates from pretrained models, not proof that media is real or fake.",
                "Models: dima806/deepfake_vs_real_image_detection and Tamarillo/voice-deepfake-guard-tiny-en (Hugging Face).",
            ],
        )
    )


# ---------------------------------------------------------------- results
ESTIMATE_NOTE = (
    "This is a model estimate, not a verdict. Scores near the threshold mean the model is unsure, and the model can be "
    "wrong, especially on content unlike its training data."
)


def show_error(exc: Exception) -> None:
    st.error(f"{type(exc).__name__}: {exc}")


def show_image_result(result) -> None:
    render(
        H.verdict(result.predicted_label, f"Model output: {result.predicted_label}",
                  f"P(fake) {result.p_fake:.3f} against a decision threshold of {result.threshold:.2f}.")
        + H.prob_pair(result.p_fake, result.p_real, result.threshold)
    )
    render(H.note(ESTIMATE_NOTE))
    st.caption(f"Model: {result.model_name}")
    with st.expander("Raw model output"):
        st.json(result.to_dict())


def show_audio_result(result) -> None:
    render(
        H.verdict(result.predicted_label, f"Model output: {result.predicted_label}",
                  f"Calibrated P(fake) {result.fake_probability:.3f} against a threshold of {result.threshold:.2f}. "
                  f"Analysed the first {result.analysed_seconds:.1f} s.")
        + H.prob_pair(result.fake_probability, result.real_probability, result.threshold)
    )
    render(H.note(ESTIMATE_NOTE))
    st.caption(f"Model: {result.model_name}")
    with st.expander("Raw model output"):
        st.json(result.to_dict())


AUDIO_STATUS_TEXT = {
    "no_audio_track": "This video has no audio track, so there is no audio result.",
    "empty": "The audio track is empty, so there is no audio result.",
}


def show_video_result(result) -> None:
    info, visual, audio = result.info, result.visual, result.audio
    duration = f"{info.duration_seconds:.1f} s" if info.duration_seconds is not None else "unknown length"
    st.caption(
        f"{info.width}x{info.height}, {duration}, {info.frame_count} frames. "
        f"Scored {len(visual.frames)} evenly spaced frames, and the audio track separately."
    )
    left, right = st.columns(2, gap="large")

    with left:
        render('<div class="df-eyebrow">Visual analysis · image model</div>')
        render(
            H.verdict(visual.label, f"Frames: {visual.label}",
                      f"Mean frame P(fake) {visual.mean_p_fake:.3f} against a threshold of {visual.threshold:.2f}. "
                      f"{visual.flagged_frames} of {len(visual.frames)} frames flagged.")
            + H.prob_bar("Mean P(fake) across frames", visual.mean_p_fake, "fake", visual.threshold)
        )
        st.caption(f"Model: {visual.model_name}")

    with right:
        render('<div class="df-eyebrow">Audio analysis · audio model</div>')
        if audio.analysed:
            pred = audio.prediction
            render(
                H.verdict(pred.predicted_label, f"Soundtrack: {pred.predicted_label}",
                          f"Calibrated P(fake) {pred.fake_probability:.3f} against a threshold of {pred.threshold:.2f}. "
                          f"Analysed the first {pred.analysed_seconds:.1f} s.")
                + H.prob_pair(pred.fake_probability, pred.real_probability, pred.threshold)
            )
            st.caption(f"Model: {pred.model_name}")
        else:
            render(H.note(AUDIO_STATUS_TEXT.get(audio.status, f"Audio was not analysed: {audio.status}"), warn=audio.status not in AUDIO_STATUS_TEXT))

    render(H.note("The visual and audio results come from different models with different calibrations and thresholds, "
                  "so they are shown separately and are not combined into one score. " + ESTIMATE_NOTE))

    st.markdown("**Per-frame image-model scores** (bar height = that frame's P(fake))")
    render(H.frame_bars([(f.frame_index, f.timestamp_seconds, f.p_fake) for f in visual.frames], visual.threshold))
    table = pd.DataFrame(
        {
            "Frame": [f.frame_index for f in visual.frames],
            "Time (s)": [None if f.timestamp_seconds is None else round(f.timestamp_seconds, 2) for f in visual.frames],
            "P(fake)": [round(f.p_fake, 4) for f in visual.frames],
            "Label": [f.predicted_label for f in visual.frames],
        }
    )
    st.dataframe(table, hide_index=True)
    with st.expander("Raw output"):
        st.json(result.to_dict())
