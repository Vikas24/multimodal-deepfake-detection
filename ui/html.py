"""Pure HTML-string builders (no Streamlit import, so they can be unit-tested).

Rules followed here:
  * every returned string is a single line with no blank lines (Streamlit's markdown renderer ends an
    HTML block at a blank line and treats 4-space-indented lines as code);
  * every piece of user-supplied or model-supplied text goes through `esc`;
  * numbers shown in result widgets are only ever formatted from values passed in by the caller. Nothing
    in this module computes, estimates or invents a prediction.
"""
from __future__ import annotations

import html as _html
from typing import Iterable, Sequence

from .icons import icon


def esc(value: object) -> str:
    return _html.escape(str(value), quote=True)


def one_line(markup: str) -> str:
    """Collapse a multi-line HTML snippet into one line without blank lines."""
    return "".join(line.strip() for line in markup.splitlines())


# ---------------------------------------------------------------- generic blocks
def section_header(eyebrow: str, title: str, lead: str = "") -> str:
    lead_html = f'<p class="df-lead">{esc(lead)}</p>' if lead else ""
    return one_line(
        f'<div class="df-section"><div class="df-eyebrow">{esc(eyebrow)}</div><h2 class="df-h2">{esc(title)}</h2>{lead_html}</div>'
    )


def page_header(eyebrow: str, title: str, lead: str = "") -> str:
    lead_html = f'<p class="df-lead">{esc(lead)}</p>' if lead else ""
    return one_line(
        f'<div style="margin:1.4rem 0 1.2rem"><div class="df-eyebrow">{esc(eyebrow)}</div>'
        f'<h1 style="font-size:clamp(1.8rem,4vw,2.6rem);font-weight:800;margin:0 0 .5rem;letter-spacing:-.03em">{esc(title)}</h1>{lead_html}</div>'
    )


def lead(text: str) -> str:
    return f'<p class="df-lead" style="margin:0 0 1rem">{esc(text)}</p>'


def feature_card(icon_name: str, tone: str, title: str, text: str) -> str:
    return (
        f'<div class="df-card"><div class="df-ico {esc(tone)}">{icon(icon_name, 22)}</div>'
        f"<h3>{esc(title)}</h3><p>{esc(text)}</p></div>"
    )


def card_grid(cards: Iterable[str], kind: str = "") -> str:
    return one_line(f'<div class="df-grid {esc(kind)}">{"".join(cards)}</div>')


def step_card(number: int, title: str, text: str) -> str:
    return (
        f'<div class="df-card df-step static"><div class="num">STEP {number:02d}</div>'
        f"<h3>{esc(title)}</h3><p>{esc(text)}</p></div>"
    )


def chips(items: Sequence[tuple[str, str]]) -> str:
    """items: (name, role). Rendered as small pills."""
    parts = "".join(f'<span class="df-chip">{esc(name)} <em>{esc(role)}</em></span>' for name, role in items)
    return one_line(f"<div>{parts}</div>")


def note(text: str, warn: bool = False) -> str:
    return one_line(f'<div class="df-note{" warn" if warn else ""}">{esc(text)}</div>')


def demo_banner(text: str) -> str:
    return one_line(f'<div class="df-demo">{icon("alert", 16)} {esc(text)}</div>')


def empty_state(text: str) -> str:
    return one_line(f'<div class="df-empty">{esc(text)}</div>')


def cta(title: str, text: str) -> str:
    return one_line(f'<div class="df-cta"><h2>{esc(title)}</h2><p>{esc(text)}</p></div>')


def modality_card(icon_name: str, tone: str, title: str, text: str, meta: Sequence[str]) -> str:
    meta_html = "".join(f'<div class="df-small">{esc(line)}</div>' for line in meta)
    return one_line(
        f'<div class="df-card"><div class="df-ico {esc(tone)}">{icon(icon_name, 22)}</div>'
        f'<h3>{esc(title)}</h3><p>{esc(text)}</p><div style="margin-top:.8rem">{meta_html}</div></div>'
    )


# ---------------------------------------------------------------- hero
def hero_text(title_plain: str, title_accent: str, subtitle: str, pill: str) -> str:
    return one_line(
        f'<div class="df-hero"><div class="pill">{icon("shield", 15)} {esc(pill)}</div>'
        f'<h1>{esc(title_plain)} <span>{esc(title_accent)}</span></h1><p>{esc(subtitle)}</p></div>'
    )


def hero_visual() -> str:
    """Abstract CSS-only visual. Shows modality names only, no scores or statistics."""
    return one_line(
        '<div class="df-visual"><div class="ring r2"></div><div class="ring"></div><div class="orb"></div><div class="grid"></div>'
        '<div class="scan"></div>'
        f'<div class="tag t1">{icon("image", 15)} Image</div>'
        f'<div class="tag t2">{icon("audio", 15)} Audio</div>'
        f'<div class="tag t3">{icon("video", 15)} Video</div></div>'
    )


# ---------------------------------------------------------------- results
def verdict(label: str, headline: str, detail: str) -> str:
    """label is the detector's own output string ("FAKE" or "REAL")."""
    tone = "fake" if label == "FAKE" else "real"
    return one_line(
        f'<div class="df-verdict {tone}"><div class="lab">{esc(label)}</div>'
        f'<div><div class="head">{esc(headline)}</div><div class="sub">{esc(detail)}</div></div></div>'
    )


def prob_bar(title: str, value: float, tone: str, threshold: float | None = None) -> str:
    """One horizontal bar. `value` and `threshold` are probabilities in 0..1 supplied by the detector."""
    clamped = max(0.0, min(1.0, float(value)))
    marker = ""
    if threshold is not None:
        marker = f'<span class="df-marker" style="left:{max(0.0, min(1.0, float(threshold))) * 100:.2f}%"></span>'
    return one_line(
        f'<div class="df-prob"><div class="row"><span>{esc(title)}</span><strong>{clamped:.1%}</strong></div>'
        f'<div class="df-track"><div class="df-fill {esc(tone)}" style="width:{clamped * 100:.2f}%"></div>{marker}</div></div>'
    )


def prob_pair(p_fake: float, p_real: float, threshold: float, fake_title: str = "Fake probability") -> str:
    legend = f'<div class="df-legend">White marker = decision threshold ({threshold:.2f}). FAKE is output when P(fake) is at or above it.</div>'
    return prob_bar(fake_title, p_fake, "fake", threshold) + prob_bar("Real probability", p_real, "real") + legend


def frame_bars(frames: Sequence[tuple[int, float | None, float]], threshold: float) -> str:
    """frames: (frame_index, timestamp_seconds or None, p_fake). Bar height = that frame's P(fake)."""
    bars = []
    for index, seconds, p_fake in frames:
        clamped = max(0.0, min(1.0, float(p_fake)))
        tone = "fake" if clamped >= threshold else "real"
        when = f" at {seconds:.2f} s" if seconds is not None else ""
        tip = esc(f"Frame {index}{when}: P(fake) {clamped:.3f}")
        bars.append(f'<div class="f {tone}" style="height:{max(4.0, clamped * 100):.1f}%" title="{tip}"></div>')
    return one_line(f'<div class="df-frames">{"".join(bars)}</div>')


def status_pill(label: str | None) -> str:
    if label == "FAKE":
        return '<span class="df-pill fake">FAKE</span>'
    if label == "REAL":
        return '<span class="df-pill real">REAL</span>'
    return '<span class="df-pill na">n/a</span>'


def activity_table(rows: Sequence[dict]) -> str:
    """rows: dicts with time, kind, name, label, detail (all from real analyses in this session)."""
    head = "<tr><th>Time</th><th>Type</th><th>File</th><th>Output</th><th>Details</th></tr>"
    body = "".join(
        f"<tr><td>{esc(r['time'])}</td><td>{esc(r['kind'])}</td><td>{esc(r['name'])}</td>"
        f"<td>{status_pill(r.get('label'))}</td><td>{esc(r['detail'])}</td></tr>"
        for r in rows
    )
    return one_line(f'<div style="overflow-x:auto"><table class="df-table">{head}{body}</table></div>')


# ---------------------------------------------------------------- diagrams
def flow(nodes: Sequence[tuple[str, str]]) -> str:
    """Horizontal (wrapping) flow of (title, subtitle) boxes joined by arrows."""
    parts = []
    for position, (title, subtitle) in enumerate(nodes):
        if position:
            parts.append(f'<div class="arrow">{icon("arrow-right", 18)}</div>')
        sub = f"<small>{esc(subtitle)}</small>" if subtitle else ""
        parts.append(f'<div class="df-node">{esc(title)}{sub}</div>')
    return one_line(f'<div class="df-flow">{"".join(parts)}</div>')


def architecture_diagram(branches: Sequence[tuple[str, str, str, str]]) -> str:
    """branches: (icon_name, tone, title, description). Matches the real pipeline in detector/."""
    down = f'<div class="down">{icon("arrow-down", 20)}</div>'
    branch_html = "".join(
        f'<div class="branch"><div class="df-ico {esc(tone)}">{icon(name, 20)}</div><h4>{esc(title)}</h4><p>{esc(text)}</p></div>'
        for name, tone, title, text in branches
    )
    return one_line(
        '<div class="df-arch">'
        f'<div class="node">User upload<small>Image, audio or video file chosen in the browser</small></div>{down}'
        f'<div class="node">Media processing<small>Decode the file; for video, extract frames and the audio track</small></div>{down}'
        f'<div class="node accent">Modality selection<small>Each modality goes to its own model</small></div>{down}'
        f'<div class="branches">{branch_html}</div>{down}'
        f'<div class="node">Separate prediction results<small>One result per model. Image and audio scores are never merged</small></div>{down}'
        f'<div class="node accent">Result visualisation<small>Verdict, probabilities and per-frame scores</small></div>'
        "</div>"
    )


def footer(repo_url: str, lines: Sequence[str]) -> str:
    body = "<br>".join(esc(line) for line in lines)
    return one_line(
        f'<div class="df-footer"><b>Multimodal Deepfake Detection</b><br>{body}<br>'
        f'<a href="{esc(repo_url)}" target="_blank" rel="noopener">{icon("github", 14)} Source on GitHub</a></div>'
    )


def article_body(intro: str, sections: Sequence[tuple[str, Sequence[str]]], diagram_html: str = "") -> str:
    parts = [f'<p class="intro">{esc(intro)}</p>']
    for position, (heading, paragraphs) in enumerate(sections):
        parts.append(f"<h2>{esc(heading)}</h2>")
        parts.extend(f"<p>{esc(p)}</p>" for p in paragraphs)
        if position == 0 and diagram_html:
            parts.append(diagram_html)
    return one_line(f'<div class="df-article">{"".join(parts)}</div>')


def blog_card(tag: str, title: str, summary: str, minutes: int) -> str:
    return one_line(
        f'<div class="df-card"><span class="df-tag edu">{esc(tag)}</span>'
        f'<h3>{esc(title)}</h3><p>{esc(summary)}</p><div class="df-small" style="margin-top:.8rem">{minutes} min read · educational article</div></div>'
    )
