"""Streamlit AppTest smoke test: every page and account screen renders without an exception.

Skipped when streamlit is not installed or too old for AppTest. Detectors are never loaded here, because no
analysis button is pressed, so no model download happens.
"""
from pathlib import Path

import pytest

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

from ui.content import ARTICLES, NAV  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def run(**state):
    at = AppTest.from_file(APP, default_timeout=60)
    for key, value in state.items():
        at.session_state[key] = value
    at.run()
    return at


@pytest.mark.parametrize("page", NAV)
def test_each_page_renders(page):
    at = run(nav_page=page)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("mode", ["Image", "Audio", "Video"])
def test_each_detect_mode_renders(mode):
    at = run(nav_page="Detect", detect_mode=mode, detect_mode_w=mode)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("slug", [a["slug"] for a in ARTICLES])
def test_each_article_renders(slug):
    at = run(nav_page="Blog", blog_slug=slug)
    assert not at.exception, [e.value for e in at.exception]


@pytest.mark.parametrize("screen", ["login", "signup", "forgot"])
def test_account_demo_screens_render(screen):
    at = run(overlay=screen)
    assert not at.exception, [e.value for e in at.exception]
