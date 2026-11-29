"""Technology page: architecture diagram and the models and libraries actually used."""
from __future__ import annotations

import streamlit as st

from detector.config import AUDIO, IMAGE, VIDEO

from .. import html as H
from ..components import render
from ..content import STACK
from ..config_view import AUDIO_RULE, IMAGE_RULE, VIDEO_RULE


def render_page() -> None:
    render(H.page_header("Technology", "How the system works",
                         "The pipeline below describes what the code in this project actually does."))

    branches = [
        ("image", "blue", "Image detection model",
         f"{IMAGE.model_id}. Transformers + PyTorch on CPU, using the model's own preprocessing. {IMAGE_RULE}."),
        ("audio", "violet", "Audio detection model",
         f"{AUDIO.model_id}. ONNX Runtime on CPU. Audio decoded to {AUDIO.sample_rate // 1000} kHz mono, first {AUDIO.max_seconds:.0f} s, normalised. {AUDIO_RULE}."),
        ("video", "cyan", "Video frame + audio analysis",
         f"{VIDEO_RULE}. Each part is scored by its own model."),
    ]
    render(H.architecture_diagram(branches))

    render(H.section_header("Pretrained models", "Two independent models, used as published"))
    st.dataframe(
        [
            {"Task": "Image", "Model": IMAGE.model_id, "Runtime": "PyTorch (Transformers)", "Declared licence": "Apache-2.0", "Decision rule": IMAGE_RULE},
            {"Task": "Audio", "Model": AUDIO.model_id, "Runtime": "ONNX Runtime", "Declared licence": "Apache-2.0", "Decision rule": AUDIO_RULE},
        ],
        hide_index=True,
    )
    render(H.note("Both models were trained by their authors. This project did not train or fine-tune them and has not measured their accuracy."))

    render(H.section_header("Libraries", "What is installed", "Every entry below is listed in requirements.txt."))
    render(H.chips(STACK))

    render(H.section_header("Design decisions", "Choices that keep the results honest"))
    cards = [
        H.feature_card("shield", "blue", "No score fusion",
                       "Image and audio probabilities come from different models and thresholds, so they are shown separately and never averaged."),
        H.feature_card("scan", "violet", "Labels read from the model",
                       "The image model's FAKE class is found from its own label names, and loading fails clearly if they are ambiguous."),
        H.feature_card("audio", "cyan", "Calibrated audio probabilities",
                       f"The audio model's scores are converted with the temperature published on its model card ({AUDIO.temperature})."),
        H.feature_card("upload", "blue", "Upload safety limits",
                       f"Video uploads are limited to {VIDEO.max_upload_mb} MB and a configurable maximum length; very large frames are scaled down; temporary files are deleted."),
    ]
    render(H.card_grid(cards, "two"))

    render(H.section_header("Hosting", "Where it runs"))
    render(H.note("A single Streamlit application on Streamlit Community Cloud, CPU only. No database or separate backend is used. "
                  "Models are downloaded from Hugging Face on first use and then kept in memory."))
