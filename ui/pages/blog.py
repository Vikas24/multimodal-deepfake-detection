"""Blog: article cards and readable article pages (educational content)."""
from __future__ import annotations

import streamlit as st

from .. import html as H
from .. import state
from ..components import render
from ..content import ARTICLES, article_by_slug, reading_minutes


def _list() -> None:
    render(H.page_header("Blog", "Insights",
                         "Educational articles about deepfakes and how they are detected. They explain general concepts and are not results from experiments run in this project."))
    for start in range(0, len(ARTICLES), 3):
        for column, article in zip(st.columns(3, gap="medium"), ARTICLES[start:start + 3]):
            with column:
                render(H.blog_card(article["tag"], article["title"], article["summary"], reading_minutes(article)))
                st.button("Read article", key=f"read_{article['slug']}", on_click=state.go, args=("Blog",), kwargs={"slug": article["slug"]})


def _article(article: dict) -> None:
    st.button("Back to all articles", key="blog_back", on_click=state.go, args=("Blog",))
    render(
        f'<span class="df-tag edu">Educational article</span> <span class="df-tag">{H.esc(article["tag"])}</span>'
        + H.page_header("", article["title"]).replace('<div class="df-eyebrow"></div>', "")
    )
    st.caption(f"{reading_minutes(article)} min read")
    render(H.note("General educational writing. It describes how deepfakes and detectors work and does not report experiments or accuracy figures from this project."))
    render(H.article_body(article["intro"], article["sections"], H.flow(article["diagram"])))

    render(H.section_header("Keep reading", "Related articles"))
    for column, slug in zip(st.columns(3, gap="medium"), article["related"]):
        related = article_by_slug(slug)
        if related is None:
            continue
        with column:
            render(H.blog_card(related["tag"], related["title"], related["summary"], reading_minutes(related)))
            st.button("Read article", key=f"rel_{slug}", on_click=state.go, args=("Blog",), kwargs={"slug": slug})


def render_page() -> None:
    article = article_by_slug(st.session_state.get("blog_slug") or "")
    if article is None:
        _list()
    else:
        _article(article)
