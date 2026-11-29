"""Contact / feedback. There is no backend: forms prepare text and a pre-filled GitHub issue link."""
from __future__ import annotations

from urllib.parse import quote

import streamlit as st

from .. import html as H
from ..components import render
from ..content import REPO_URL

MAX_FIELD = 2000


def issue_url(title: str, body: str) -> str:
    return f"{REPO_URL}/issues/new?title={quote(title)}&body={quote(body[:MAX_FIELD * 2])}"


def _draft_block(draft: dict | None, key: str) -> None:
    if not draft or draft["kind"] != key:
        return
    render(H.note("Nothing has been sent. This site has no server-side storage or email. Use the button to open a pre-filled "
                  "GitHub issue, which you submit with your own GitHub account, or copy the text below."))
    st.link_button("Open pre-filled GitHub issue", issue_url(draft["title"], draft["body"]))
    st.code(f"{draft['title']}\n\n{draft['body']}", language="text")


def render_page() -> None:
    render(H.page_header("Contact", "Feedback and enquiries",
                         "Tell us what worked, what did not, or ask about the project."))
    left, right = st.columns([1.5, 1], gap="large")

    with left:
        feedback, enquiry = st.tabs(["Feedback", "Project enquiry"])
        with feedback:
            with st.form("feedback_form"):
                about = st.selectbox("What is your feedback about?", ["Image detection", "Audio detection", "Video analysis", "Website design", "Something else"])
                message = st.text_area("Your feedback", max_chars=MAX_FIELD, height=140)
                if st.form_submit_button("Prepare feedback", type="primary") and message.strip():
                    st.session_state["contact_draft"] = {"kind": "feedback", "title": f"Feedback: {about}", "body": message.strip()}
            _draft_block(st.session_state.get("contact_draft"), "feedback")
        with enquiry:
            with st.form("enquiry_form"):
                name = st.text_input("Name (optional)", max_chars=100)
                topic = st.text_input("Topic", max_chars=120)
                message = st.text_area("Your question", max_chars=MAX_FIELD, height=140)
                if st.form_submit_button("Prepare enquiry", type="primary") and message.strip():
                    who = f"From: {name.strip()}\n\n" if name.strip() else ""
                    st.session_state["contact_draft"] = {"kind": "enquiry", "title": f"Enquiry: {topic.strip() or 'Project question'}", "body": who + message.strip()}
            _draft_block(st.session_state.get("contact_draft"), "enquiry")

    with right:
        render(H.feature_card("github", "violet", "GitHub repository",
                              "Source code, documentation and the issue tracker are public."))
        st.link_button("Open the repository", REPO_URL)
        render('<div style="height:.8rem"></div>')
        render(H.note("No email address or phone number has been published for this project, so GitHub issues are the contact route."))
