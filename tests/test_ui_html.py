"""Checks on the pure HTML builders in ui/html.py (no Streamlit needed)."""
import pytest

from ui import html as H
from ui.icons import icon
from ui.theme import css


def balanced(markup: str) -> bool:
    return markup.count("<div") == markup.count("</div>")


def test_all_snippets_are_single_line_and_balanced():
    pieces = [
        H.section_header("e", "t", "lead"), H.page_header("e", "t", "l"), H.feature_card("image", "blue", "T", "x"),
        H.card_grid([H.step_card(1, "a", "b")]), H.chips([("A", "b")]), H.note("n"), H.demo_banner("d"), H.empty_state("e"),
        H.cta("t", "x"), H.hero_text("a", "b", "c", "d"), H.hero_visual(),
        H.verdict("FAKE", "h", "d"), H.prob_pair(0.7, 0.3, 0.5), H.frame_bars([(0, 0.0, 0.2), (10, None, 0.9)], 0.5),
        H.flow([("a", "b"), ("c", "")]), H.architecture_diagram([("image", "blue", "T", "d")]),
        H.footer("https://x.y", ["l1"]), H.article_body("i", [("h", ["p"])], H.flow([("a", "")])),
        H.blog_card("t", "T", "s", 3), H.activity_table([{"time": "1", "kind": "Image", "name": "a", "label": None, "detail": "d"}]),
    ]
    for markup in pieces:
        assert "\n" not in markup and balanced(markup)


def test_user_text_is_escaped():
    evil = '<script>alert(1)</script>"x"'
    for markup in (H.note(evil), H.verdict("REAL", evil, evil), H.blog_card("t", evil, evil, 1),
                   H.activity_table([{"time": "t", "kind": evil, "name": evil, "label": "REAL", "detail": evil}])):
        assert "<script" not in markup


def test_prob_bar_shows_exactly_the_value_given():
    markup = H.prob_bar("Fake probability", 0.8123, "fake", 0.5)
    assert "81.2%" in markup and "width:81.23%" in markup and "left:50.00%" in markup


@pytest.mark.parametrize("value", [-1, 2, 5.0])
def test_prob_bar_clamps_out_of_range_values_instead_of_overflowing(value):
    markup = H.prob_bar("x", value, "fake")
    assert "width:0.00%" in markup or "width:100.00%" in markup


def test_verdict_class_follows_the_label_only():
    assert "df-verdict fake" in H.verdict("FAKE", "a", "b")
    assert "df-verdict real" in H.verdict("REAL", "a", "b")


def test_frame_bars_use_the_given_threshold():
    markup = H.frame_bars([(0, 0.0, 0.2), (1, 0.5, 0.31)], 0.31)
    assert markup.count('class="f real"') == 1 and markup.count('class="f fake"') == 1


def test_hero_visual_contains_no_numbers_or_scores():
    markup = H.hero_visual()
    assert "%" not in markup
    assert "FAKE" not in markup and "REAL" not in markup


def test_unknown_icon_falls_back_and_all_icons_are_svg():
    assert icon("does-not-exist").startswith("<svg")
    for name in ("image", "audio", "video", "shield", "upload", "layers", "cpu", "scan", "github"):
        assert icon(name).startswith("<svg") and icon(name).endswith("</svg>")


def test_css_is_one_line_and_has_responsive_and_motion_rules():
    sheet = css()
    assert "\n" not in sheet
    assert "@media (max-width:768px)" in sheet and "prefers-reduced-motion" in sheet
