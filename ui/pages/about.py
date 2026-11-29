"""About page: what the project is, why it exists and what it cannot do."""
from __future__ import annotations

from .. import html as H
from ..components import render
from ..content import LIMITATIONS, OBJECTIVES, REPO_URL, STACK


def render_page() -> None:
    render(H.page_header("About us", "Multimodal Deepfake Detection",
                         "A final-year B.Tech CSE project that screens images, audio and video for signs of AI manipulation using pretrained models."))

    cards = [
        H.feature_card("scan", "blue", "What are deepfakes?",
                       "Images, audio or video generated or altered with deep learning so that they appear to show a real person doing or saying something they did not."),
        H.feature_card("shield", "violet", "Why detection matters",
                       "Convincing synthetic media can be used for fraud, disinformation and harassment. Tools that estimate whether media is synthetic help people decide what to verify further."),
        H.feature_card("layers", "cyan", "Why multimodal?",
                       "A video has pictures and sound, and either can be manipulated. Checking each stream with a suitable model covers more than checking one alone."),
    ]
    render(H.card_grid(cards))

    render(H.section_header("How it works", "How each modality is analysed"))
    render(H.card_grid([
        H.feature_card("image", "blue", "Image",
                       "The picture is converted to RGB and prepared with the model's own preprocessing. A pretrained image classifier outputs probabilities for real and fake."),
        H.feature_card("audio", "violet", "Audio",
                       "The clip is decoded to 16 kHz mono and the first four seconds are scored by a pretrained audio model, with calibrated probabilities."),
        H.feature_card("video", "cyan", "Video",
                       "Up to eight evenly spaced frames are scored by the image model and the soundtrack by the audio model. The two results are kept separate."),
    ]))

    render(H.section_header("Objectives", "What the project set out to do"))
    render('<ul>' + "".join(f"<li>{H.esc(o)}</li>" for o in OBJECTIVES) + "</ul>")

    render(H.section_header("Architecture", "Honest summary",
                            "One Streamlit application. Detection code lives in a separate detector package, and this website layer only displays its results."))
    render(H.chips(STACK))

    render(H.section_header("Limitations", "What to keep in mind"))
    render(H.note(" ".join(LIMITATIONS[:2]), warn=True))
    render('<ul>' + "".join(f"<li>{H.esc(item)}</li>" for item in LIMITATIONS[2:]) + "</ul>")

    render(H.section_header("Open source", "Source code",
                            f"The code is public at {REPO_URL}. Model credits and licences are listed in THIRD_PARTY_NOTICES.md."))
