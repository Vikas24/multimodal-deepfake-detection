"""Checks on the website text: structure, links, and that no statistics or contact details were invented."""
import re

from ui.content import ARTICLES, LIMITATIONS, NAV, PAGE_MODULES, REPO_URL, article_by_slug, reading_minutes


def all_text():
    parts = []
    for a in ARTICLES:
        parts += [a["title"], a["summary"], a["intro"]] + [h for h, _ in a["sections"]] + [p for _, ps in a["sections"] for p in ps]
    return "\n".join(parts)


def test_six_articles_with_unique_slugs_and_required_titles():
    assert len(ARTICLES) == 6
    assert len({a["slug"] for a in ARTICLES}) == 6
    titles = {a["title"] for a in ARTICLES}
    for required in (
        "What Are Deepfakes and How Are They Created?",
        "Deepfake Detection Using Artificial Intelligence",
        "Image-Based Deepfake Detection Explained",
        "Voice Cloning and Audio Deepfakes",
        "Why Multimodal Deepfake Detection Matters",
        "The Challenges of Detecting AI-Generated Content",
    ):
        assert required in titles


def test_articles_are_complete_and_related_links_resolve():
    for a in ARTICLES:
        assert a["intro"] and a["summary"] and a["sections"] and a["diagram"]
        assert 2 <= len(a["related"]) <= 3
        for slug in a["related"]:
            assert article_by_slug(slug) is not None and slug != a["slug"]
        assert reading_minutes(a) >= 1


def test_no_percentages_or_invented_statistics_in_articles():
    text = all_text()
    assert "%" not in text
    assert not re.search(r"\b\d+(\.\d+)?\s*(times|x)\b", text)
    assert not re.search(r"accura", text, re.I)  # articles make no accuracy claims


def test_no_email_addresses_or_phone_numbers_anywhere():
    text = all_text() + "\n".join(LIMITATIONS)
    assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)
    assert not re.search(r"\+?\d[\d\s().-]{8,}\d", text)


def test_navigation_matches_required_pages():
    assert NAV == ["Home", "Dashboard", "Detect", "Technology", "Blog", "About Us", "Contact"]
    assert set(PAGE_MODULES) == set(NAV)


def test_repo_url_is_the_supplied_one():
    assert REPO_URL == "https://github.com/Vikas24/multimodal-deepfake-detection"


def test_limitations_state_accuracy_was_not_measured():
    assert any("not been measured" in item for item in LIMITATIONS)
