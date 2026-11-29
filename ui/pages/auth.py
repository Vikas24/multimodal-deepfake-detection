"""Log in / Sign up / Forgot password: a visual DEMONSTRATION only.

No accounts exist. Entered values are never read, checked, stored or sent. A demo sign-in only sets a label in
the browser session so the interface can show how a signed-in state would look. All detection features work
without signing in.
"""
from __future__ import annotations

import streamlit as st

from .. import html as H
from .. import state
from ..components import render

VIEWS = {"login": "Log in", "signup": "Sign up", "forgot": "Forgot password"}
LABEL_TO_VIEW = {label: key for key, label in VIEWS.items()}

DEMO_NOTICE = ("Demonstration interface only. No accounts exist: nothing you type here is checked, saved or sent anywhere, "
               "and nobody is actually signed in. All detection features work without an account.")


def _switch() -> None:
    st.session_state["overlay"] = LABEL_TO_VIEW[st.session_state["auth_view_w"]]


def render_page() -> None:
    view = st.session_state["overlay"]
    render(H.page_header("Account", VIEWS[view], "A preview of how account screens would look."))
    render(H.demo_banner(DEMO_NOTICE))
    render('<div style="height:.8rem"></div>')

    st.session_state["auth_view_w"] = VIEWS[view]
    st.radio("Account screen", list(VIEWS.values()), index=None, key="auth_view_w", horizontal=True,
             label_visibility="collapsed", on_change=_switch)

    left, _ = st.columns([1.2, 1], gap="large")
    with left:
        if st.session_state.get("demo_user") and view in ("login", "signup"):
            st.success("Demo session started. No account was created and nothing was stored.")
            st.button("Go to the dashboard", key="auth_dash", type="primary", on_click=state.go, args=("Dashboard",))
            st.button("Log out of the demo", key="auth_logout", on_click=state.logout)
            return
        if view == "login":
            with st.form("demo_login"):
                st.text_input("Email")
                st.text_input("Password", type="password")
                st.form_submit_button("Log in (demo)", type="primary", on_click=state.demo_sign_in)
            st.button("Forgot password?", key="auth_to_forgot", on_click=state.open_overlay, args=("forgot",))
        elif view == "signup":
            with st.form("demo_signup"):
                st.text_input("Full name")
                st.text_input("Email")
                st.text_input("Password", type="password")
                st.text_input("Confirm password", type="password")
                st.form_submit_button("Create account (demo)", type="primary", on_click=state.demo_sign_in)
        else:
            with st.form("demo_forgot"):
                st.text_input("Email")
                sent = st.form_submit_button("Send reset link (demo)", type="primary")
            if sent:
                st.info("Demo only: no email was sent, because no accounts exist.")
