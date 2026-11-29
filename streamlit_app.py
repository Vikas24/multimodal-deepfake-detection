"""Multimodal Deepfake Detection: Streamlit entry point (navigation + routing only).

All pages live in ui/pages/ and are imported only when opened. All detection goes through ui/engine.py to the
unchanged `detector` package. The previous single-page version is kept in backup/.
"""
from __future__ import annotations

import importlib

import streamlit as st

st.set_page_config(page_title="Multimodal Deepfake Detection", page_icon="🛡️", layout="wide", initial_sidebar_state="collapsed")

from ui import components, state  # noqa: E402  (after set_page_config)
from ui.content import PAGE_MODULES  # noqa: E402

state.init()
components.inject_css()
components.top_nav()

overlay = st.session_state["overlay"]
page = st.session_state["nav_page"]

if overlay:
    importlib.import_module("ui.pages.auth").render_page()
    view = ("account", overlay)
else:
    importlib.import_module(f"ui.pages.{PAGE_MODULES[page]}").render_page()
    view = (page, st.session_state["detect_mode"] if page == "Detect" else None)

components.footer()
state.mark_view(view)
