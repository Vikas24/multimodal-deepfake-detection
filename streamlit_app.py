"""Multimodal Deepfake Detection: Streamlit front end (image, audio, frame-based video screening)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from detector.audio import AudioPrediction, get_audio_detector
from detector.config import AUDIO, IMAGE, VIDEO
from detector.image import ImagePrediction, get_image_detector
from detector.video import VideoResult, analyse_video

st.set_page_config(page_title="Multimodal Deepfake Detection", layout="wide")

FIRST_RUN_NOTE = "The first analysis downloads the model from Hugging Face, so it can take a minute."


def show_error(exc: Exception) -> None:
    st.error(f"{type(exc).__name__}: {exc}")


def verdict(label: str, detail: str) -> None:
    """One coloured line with the model's output. FAKE is red, REAL is green."""
    message = f"Model output: **{label}**  \n{detail}"
    (st.error if label == "FAKE" else st.success)(message)


def render_image(result: ImagePrediction) -> None:
    left, right = st.columns([1, 2])
    left.metric("P(fake)", f"{result.p_fake:.3f}")
    with right:
        verdict(result.predicted_label, f"P(fake) {result.p_fake:.3f} vs threshold {result.threshold:.2f}")
        st.caption(f"Model: {result.model_name}")
    with st.expander("Raw model output"):
        st.json(result.to_dict())


def render_audio(result: AudioPrediction) -> None:
    left, right = st.columns([1, 2])
    left.metric("P(fake), calibrated", f"{result.fake_probability:.3f}")
    with right:
        verdict(
            result.predicted_label,
            f"P(fake) {result.fake_probability:.3f} vs threshold {result.threshold:.2f}. "
            f"Analysed the first {result.analysed_seconds:.1f} s.",
        )
        st.caption(f"Model: {result.model_name}")
    with st.expander("Raw model output"):
        st.json(result.to_dict())


def render_video(result: VideoResult) -> None:
    info = result.info
    duration = f"{info.duration_seconds:.1f} s" if info.duration_seconds is not None else "unknown length"
    st.caption(f"{info.width}x{info.height}, {duration}, {info.frame_count} frames. "
               f"Scored {len(result.visual.frames)} evenly spaced frames and the audio track separately.")

    visual_col, audio_col = st.columns(2)

    with visual_col:
        visual = result.visual
        st.markdown("#### Visual (frames)")
        verdict(
            visual.label,
            f"Mean frame P(fake) {visual.mean_p_fake:.3f} vs threshold {visual.threshold:.2f}. "
            f"{visual.flagged_frames} of {len(visual.frames)} frames flagged.",
        )
        st.caption(f"Image model: {visual.model_name}")

    with audio_col:
        st.markdown("#### Audio (soundtrack)")
        audio = result.audio
        if audio.analysed:
            render_audio_summary(audio.prediction)
        elif audio.status == "no_audio_track":
            st.info("This video has no audio track, so there is no audio result.")
        else:
            st.warning(f"Audio was not analysed: {audio.status}")

    st.caption("The visual and audio results come from different models and are shown separately. "
               "They are not combined into a single score.")

    frames = pd.DataFrame(
        {
            "Frame": [f.frame_index for f in result.visual.frames],
            "Time (s)": [None if f.timestamp_seconds is None else round(f.timestamp_seconds, 2) for f in result.visual.frames],
            "P(fake)": [round(f.p_fake, 4) for f in result.visual.frames],
            "Label": [f.predicted_label for f in result.visual.frames],
        }
    )
    st.markdown("**Per-frame image-model scores**")
    st.line_chart(frames.set_index("Frame")["P(fake)"], height=200)
    st.dataframe(frames, hide_index=True)
    with st.expander("Raw output"):
        st.json(result.to_dict())


def render_audio_summary(result: AudioPrediction) -> None:
    verdict(
        result.predicted_label,
        f"Calibrated P(fake) {result.fake_probability:.3f} vs threshold {result.threshold:.2f}. "
        f"Analysed the first {result.analysed_seconds:.1f} s.",
    )
    st.caption(f"Audio model: {result.model_name}")


st.title("Multimodal Deepfake Detection")
st.caption(
    "Screening with two independently pretrained models from Hugging Face: an image model and a "
    "speech model. Outputs are model scores, not proof that media is real or fake."
)

tab_image, tab_audio, tab_video = st.tabs(["Image", "Audio", "Video"])

# ---------------------------------------------------------------- image
with tab_image:
    st.subheader("Image")
    upload = st.file_uploader("Image file", type=["jpg", "jpeg", "png", "bmp", "webp"], key="image_upload")
    if upload is not None:
        st.image(upload, width=360)
        if st.button("Analyse image", key="image_run"):
            with st.spinner(f"Running image model. {FIRST_RUN_NOTE}"):
                try:
                    render_image(get_image_detector().predict_bytes(upload.getvalue(), upload.name))
                except Exception as exc:  # noqa: BLE001  (shown to the user, not hidden)
                    show_error(exc)

# ---------------------------------------------------------------- audio
with tab_audio:
    st.subheader("Audio")
    upload = st.file_uploader("Audio file", type=["wav", "mp3", "m4a", "flac", "ogg"], key="audio_upload")
    if upload is not None:
        st.audio(upload)
        if st.button("Analyse audio", key="audio_run"):
            with st.spinner(f"Running audio model. {FIRST_RUN_NOTE}"):
                try:
                    render_audio(get_audio_detector().predict_bytes(upload.getvalue(), upload.name))
                except Exception as exc:  # noqa: BLE001
                    show_error(exc)

# ---------------------------------------------------------------- video
with tab_video:
    st.subheader("Video: frame-based screening")
    st.write(
        f"Up to {VIDEO.max_frames} evenly spaced frames are scored by the image model, and the soundtrack "
        "is scored separately by the audio model. There is no lip-sync check."
    )
    upload = st.file_uploader("Video file", type=["mp4", "mov", "avi", "mkv", "webm"], key="video_upload")
    if upload is not None:
        st.video(upload)
        if st.button("Analyse video", key="video_run"):
            with st.spinner(f"Running models. {FIRST_RUN_NOTE}"):
                try:
                    render_video(analyse_video(upload.getvalue(), upload.name))
                except Exception as exc:  # noqa: BLE001
                    show_error(exc)

# ---------------------------------------------------------------- notes
with st.expander("Models, method and limits"):
    st.markdown(
        f"""
**Models** (both declare the Apache-2.0 licence on Hugging Face; see `THIRD_PARTY_NOTICES.md`)
- Image: `{IMAGE.model_id}`. Decision: FAKE when P(fake) >= {IMAGE.threshold:.2f}.
- Audio: `{AUDIO.model_id}` (ONNX, CPU). Probabilities are temperature-calibrated
  (T = {AUDIO.temperature}). Decision: FAKE when P(fake) >= {AUDIO.threshold:.2f}.
  Only the first {AUDIO.max_seconds:.0f} s of audio are scored.

**Video.** Frames are scored one by one by the image model. The audio track is scored separately by
the audio model. The two results are never merged, because they come from different models with
different thresholds.

**Limits**
- Scores are model outputs, not proof. Values near the threshold mean the model is unsure.
- The models were trained by their authors on data this project has not checked. Results on other
  kinds of fakes, compression, low light or short clips may be unreliable.
- This project has not measured the accuracy of either model.
"""
    )
