"""Session-state helpers: navigation, kept uploads/results and the in-session activity list.

Everything lives in `st.session_state` (temporary, per browser session). Nothing is written to disk or a database.
Navigation callbacks run before the next script run, so they may set widget keys safely.
"""
from __future__ import annotations

from datetime import datetime

import streamlit as st

from .content import NAV

MODES = ("Image", "Audio", "Video")
MAX_HISTORY = 25


def init() -> None:
    defaults = {
        "nav_page": "Home",       # key of the navigation radio
        "overlay": None,          # None | "login" | "signup" | "forgot" (demo account screens)
        "blog_slug": None,        # open article, if any
        "detect_mode": "Image",   # remembered Detect sub-page
        "demo_user": None,        # None, or "Demo user" after the demo sign-in form is submitted
        "history": [],            # real analyses run in this session
        "ws": {},                 # kept upload + result per modality
        "nonce": {m: 0 for m in MODES},
        "_last_view": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if st.session_state["nav_page"] not in NAV:
        st.session_state["nav_page"] = "Home"


# ---------------------------------------------------------------- navigation callbacks
def go(page: str, mode: str | None = None, slug: str | None = None) -> None:
    """Button callback: jump to a page (optionally a Detect mode or a blog article)."""
    st.session_state["nav_page"] = page
    st.session_state["overlay"] = None
    st.session_state["blog_slug"] = slug if page == "Blog" else None
    if mode in MODES:
        st.session_state["detect_mode"] = mode
        st.session_state["detect_mode_w"] = mode


def on_nav_change() -> None:
    """The user clicked the navigation bar: leave any account screen or open article."""
    st.session_state["overlay"] = None
    st.session_state["blog_slug"] = None


def open_overlay(name: str) -> None:
    st.session_state["overlay"] = name


def demo_sign_in() -> None:
    st.session_state["demo_user"] = "Demo user"


def logout() -> None:
    """Demo logout: clears the demo label only. Kept uploads and results stay, since they belong to the session."""
    st.session_state["demo_user"] = None
    st.session_state["overlay"] = None


def on_mode_change() -> None:
    st.session_state["detect_mode"] = st.session_state["detect_mode_w"]


# ---------------------------------------------------------------- kept uploads + results
def workspace(kind: str) -> dict:
    return st.session_state["ws"].setdefault(kind, {"name": None, "bytes": None, "result": None, "error": None, "seen_uploader": False})


def clear_workspace(kind: str) -> None:
    st.session_state["ws"][kind] = {"name": None, "bytes": None, "result": None, "error": None, "seen_uploader": False}
    st.session_state["nonce"][kind] += 1  # new uploader key resets the widget


def store_upload(kind: str, name: str, data: bytes) -> None:
    ws = workspace(kind)
    if ws["name"] != name or ws["bytes"] is None or len(ws["bytes"]) != len(data):
        ws.update(name=name, bytes=data, result=None, error=None)  # a different file invalidates the old result
    ws["seen_uploader"] = True


def uploader_key(kind: str) -> str:
    return f"up_{kind}_{st.session_state['nonce'][kind]}"


def mark_view(view) -> None:
    st.session_state["_last_view"] = view


def last_view():
    return st.session_state.get("_last_view")


# ---------------------------------------------------------------- activity
def add_history(kind: str, name: str, label: str | None, detail: str) -> None:
    entry = {"time": datetime.now().strftime("%H:%M:%S"), "kind": kind, "name": name, "label": label, "detail": detail}
    st.session_state["history"] = ([entry] + st.session_state["history"])[:MAX_HISTORY]
