"""Landing page."""
from __future__ import annotations

import streamlit as st

from .. import html as H
from .. import state
from ..components import render
from ..content import FEATURES, HERO_SUBTITLE, HERO_TITLE, HIGHLIGHTS, HOW_IT_WORKS, STACK
from ..config_view import MODELS


def render_page() -> None:
    left, right = st.columns([1.15, 1], gap="large", vertical_alignment="center")
    with left:
        render(H.hero_text(HERO_TITLE[0], HERO_TITLE[1], HERO_SUBTITLE, "Multimodal deepfake screening"))
        a, b, _ = st.columns([1.1, 1.2, 1])
        a.button("Start Detection", key="home_start", type="primary", on_click=state.go, args=("Detect",))
        b.button("Explore Technology", key="home_tech", on_click=state.go, args=("Technology",))
    with right:
        render(H.hero_visual())

    render(H.section_header("Capabilities", "Three ways to check digital media",
                            "Each modality is handled by a model suited to it, and each result is shown on its own."))
    render(H.card_grid([H.feature_card(*item) for item in FEATURES]))

    render(H.section_header("How it works", "From upload to result in four steps"))
    render(H.card_grid([H.step_card(i + 1, title, text) for i, (title, text) in enumerate(HOW_IT_WORKS)], "four"))

    render(H.section_header("Technology", "Built on open-source tools and pretrained models",
                            "The detection models were published by their authors on Hugging Face. This project uses them as they are."))
    render(H.chips(STACK))
    render(H.card_grid([H.feature_card("cpu", "blue", name, text) for name, text in MODELS], "two"))

    render(H.section_header("Project highlights", "What this project is, and is not"))
    render(H.card_grid([H.feature_card(*item) for item in HIGHLIGHTS], "four"))

    render('<div style="height:2.4rem"></div>')
    render(H.cta("Try it on your own media",
                 "Upload an image, an audio clip or a video and see the model's output with the probabilities behind it."))
    _, middle, _ = st.columns([2, 1.3, 2])
    middle.button("Start Detection", key="home_cta", type="primary", on_click=state.go, args=("Detect",))
