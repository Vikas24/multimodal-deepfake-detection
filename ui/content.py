"""Static text for the website pages: navigation, feature copy and the educational blog articles.

Everything here is explanatory text. There are no performance figures, accuracy claims or invented results.
The articles are general educational writing, not findings from experiments run in this project.
"""
from __future__ import annotations

REPO_URL = "https://github.com/Vikas24/multimodal-deepfake-detection"

NAV = ["Home", "Dashboard", "Detect", "Technology", "Blog", "About Us", "Contact"]
PAGE_MODULES = {
    "Home": "home",
    "Dashboard": "dashboard",
    "Detect": "detect",
    "Technology": "technology",
    "Blog": "blog",
    "About Us": "about",
    "Contact": "contact",
}

HERO_TITLE = ("Detect the Invisible.", "Verify the Digital.")
HERO_SUBTITLE = (
    "An AI-powered multimodal deepfake detection platform that analyzes images, audio and video "
    "to help identify manipulated digital media."
)

# (icon, tone, title, text)
FEATURES = [
    ("image", "blue", "Image Detection",
     "Upload a photo and an image-classification model returns a REAL or FAKE output with its fake and real probabilities."),
    ("audio", "violet", "Audio Detection",
     "Upload speech and an audio model scores the first four seconds, using calibrated probabilities and its documented threshold."),
    ("video", "cyan", "Video Analysis",
     "Frame-based screening: evenly spaced frames go to the image model and the soundtrack goes to the audio model, reported separately."),
]

HOW_IT_WORKS = [
    ("Upload", "Choose an image, an audio clip or a video. The app saves nothing between sessions."),
    ("Prepare", "The file is decoded and converted to the format each model expects. Videos are split into frames and an audio track."),
    ("Analyse", "Pretrained models score the media. Each modality uses its own model and threshold."),
    ("Review", "See the REAL or FAKE output, the probabilities behind it, and notes on how far to trust it."),
]

HIGHLIGHTS = [
    ("layers", "violet", "Three modalities", "Image, audio and video in one interface."),
    ("shield", "blue", "Separate results", "Visual and audio scores for a video are never merged into one number."),
    ("cpu", "cyan", "Pretrained models", "Two open models from Hugging Face, running on CPU. Nothing was trained for this project."),
    ("lock", "violet", "No accounts, no database", "The app has no database and saves nothing between sessions."),
]

# (name, role): every entry is a dependency that is actually listed in requirements.txt
STACK = [
    ("Streamlit", "web interface"),
    ("PyTorch", "image model runtime"),
    ("Transformers", "image model + preprocessing"),
    ("ONNX Runtime", "audio model runtime"),
    ("huggingface_hub", "model download"),
    ("OpenCV (headless)", "video frame reading"),
    ("imageio-ffmpeg", "bundled ffmpeg for audio/video decoding"),
    ("NumPy", "array maths"),
    ("pandas", "tables"),
    ("Pillow", "image handling"),
]

OBJECTIVES = [
    "Build a working screening tool that accepts images, audio and video in one web application.",
    "Use independently pretrained, openly licensed models instead of training new ones.",
    "Keep each modality's result separate and show the probabilities behind every output.",
    "State plainly what the system can and cannot tell you.",
]

LIMITATIONS = [
    "Scores are model outputs, not proof that media is real or fake.",
    "The accuracy of the two pretrained models has not been measured in this project, and no accuracy figure is claimed.",
    "The models were trained by their authors on data this project has not audited; unfamiliar generators, compression, low light or short clips can give unreliable results.",
    "The audio model scores only the first four seconds and is labelled English (-en).",
    "Video screening samples at most eight frames, so a brief manipulated segment can be missed.",
    "There is no lip-sync or audio-visual consistency check.",
    "Thresholds are starting values (0.50 image, 0.31 audio), not tuned on this project's own data.",
]


# ---------------------------------------------------------------- blog
# Each article: slug, title, tag, summary, intro, sections [(heading, [paragraphs])], diagram [(title, subtitle)], related [slugs]
ARTICLES = [
    {
        "slug": "what-are-deepfakes",
        "title": "What Are Deepfakes and How Are They Created?",
        "tag": "Fundamentals",
        "summary": "A plain-language tour of the term, the main generation techniques and why they matter.",
        "intro": (
            "A deepfake is an image, audio clip or video that has been generated or altered with deep learning so that it "
            "appears to show a real person doing or saying something they did not."
        ),
        "sections": [
            ("Where the term comes from", [
                "The word appeared around late 2017, when an online community began sharing face-swapped videos made with "
                "deep-learning tools. Today it is used more broadly for synthetic media of this kind, including content that is "
                "generated from scratch rather than edited from a real recording.",
            ]),
            ("Common creation techniques", [
                "Face swapping is often built on autoencoders. A shared encoder compresses faces into a compact representation and "
                "a separate decoder is trained for each identity; decoding one person's representation with the other person's "
                "decoder produces the swap.",
                "Generative adversarial networks pair a generator, which produces images, with a discriminator, which tries to tell "
                "them from real ones. Training pushes the generator toward outputs the discriminator cannot reject. Diffusion models "
                "work differently: they learn to remove noise step by step, so an image can be produced by starting from noise and "
                "repeatedly denoising it, often guided by a text prompt.",
                "Other techniques include facial reenactment, which transfers expressions and head motion from a driving video to a "
                "target face, and lip-sync models, which alter mouth movement to match a different audio track.",
            ]),
            ("Legitimate and harmful uses", [
                "The same technology supports film effects, dubbing, accessibility tools and creative work. It also enables fraud, "
                "disinformation, harassment and non-consensual imagery, which is why tools that help people check media are useful. "
                "Detection tools give an estimate to inform a judgement. They do not replace verification from other sources.",
            ]),
        ],
        "diagram": [("Source data", "photos, video, voice"), ("Model training", "autoencoder, GAN or diffusion"),
                    ("Generation", "synthetic face or voice"), ("Post-processing", "blending, compression")],
        "related": ["deepfake-detection-ai", "detection-challenges", "image-detection-explained"],
    },
    {
        "slug": "deepfake-detection-ai",
        "title": "Deepfake Detection Using Artificial Intelligence",
        "tag": "Detection",
        "summary": "How detectors turn media into a probability, and why a score is an estimate rather than a verdict.",
        "intro": (
            "Most AI-based detectors treat the problem as classification: given a piece of media, estimate how likely it is to be "
            "synthetic or manipulated."
        ),
        "sections": [
            ("Detection as classification", [
                "A detector is trained on labelled examples of real and synthetic media. At prediction time the media is prepared "
                "in the same way as the training data and passed through a neural network, which outputs one raw score per class. "
                "A softmax function turns those scores into probabilities that add up to one, and a decision threshold converts the "
                "probability of the fake class into a REAL or FAKE label.",
            ]),
            ("What detectors learn to notice", [
                "Depending on the model, cues can include fine texture and frequency patterns left behind by image upsampling, "
                "visible seams where a swapped face was blended into its surroundings, inconsistent lighting or geometry, flicker "
                "between video frames and irregularities in an audio spectrum. Early work also used physiological cues such as "
                "blinking, but generators later learned to imitate them, so no single cue stays reliable.",
            ]),
            ("Benchmarks and generalisation", [
                "Public datasets such as FaceForensics++ and the Deepfake Detection Challenge data for video, and the ASVspoof "
                "challenges for speech, allow researchers to compare methods. A model usually performs best on data that resembles "
                "what it was trained on and can be less reliable on generators it has never seen. This is a main reason a detector's "
                "output should be read as an estimate.",
            ]),
            ("From score to decision", [
                "Choosing the threshold is a trade-off. A lower threshold catches more fakes but flags more genuine media; a higher "
                "one does the opposite. Well-calibrated probabilities make that choice easier to reason about.",
            ]),
        ],
        "diagram": [("Input media", "image, audio, video"), ("Preprocessing", "match training format"), ("Neural network", "raw class scores"),
                    ("Probabilities", "softmax"), ("Threshold", "REAL or FAKE")],
        "related": ["image-detection-explained", "multimodal-detection", "detection-challenges"],
    },
    {
        "slug": "image-detection-explained",
        "title": "Image-Based Deepfake Detection Explained",
        "tag": "Images",
        "summary": "From a pixel grid to a REAL/FAKE output: the steps an image detector follows.",
        "intro": (
            "An image detector looks simple from the outside, a picture goes in and a label comes out, but several careful steps "
            "happen in between."
        ),
        "sections": [
            ("The pipeline", [
                "The file is decoded and converted to RGB. It is then resized and normalised to exactly the size and value range the "
                "model was trained with. A vision model, built from convolutional layers or transformer blocks, turns the pixels into "
                "two raw scores, one per class. Softmax converts them to probabilities of real and fake.",
            ]),
            ("Why preprocessing must match training", [
                "A model only makes sense of inputs prepared the way it was trained. If the normalisation or size differs, the numbers "
                "it receives are different from anything it has learned, and its output stops being meaningful. For that reason this "
                "project loads the preprocessing configuration published with the image model instead of writing its own.",
            ]),
            ("Reading the output", [
                "The two probabilities add up to one. A value close to the decision threshold means the model is unsure, while a value "
                "far above it means the model strongly leans toward fake. Neither is a certificate: the model can be confidently wrong "
                "on content unlike its training data.",
            ]),
            ("What can go wrong", [
                "Screenshots, heavy compression, resizing and filters change or remove the traces a detector relies on. Unusual "
                "crops, images without faces and pictures from generators newer than the model's training data are also hard cases. "
                "These are practical reasons to treat a single score with caution.",
            ]),
        ],
        "diagram": [("Upload", "JPG, PNG, BMP, WebP"), ("RGB conversion", ""), ("Resize + normalise", "model's own settings"),
                    ("Image model", "two class scores"), ("Softmax", "P(real), P(fake)")],
        "related": ["deepfake-detection-ai", "detection-challenges", "what-are-deepfakes"],
    },
    {
        "slug": "voice-cloning-audio-deepfakes",
        "title": "Voice Cloning and Audio Deepfakes",
        "tag": "Audio",
        "summary": "How synthetic speech is produced and how anti-spoofing models try to spot it.",
        "intro": (
            "Synthetic speech has improved quickly, and a cloned voice can be convincing to a listener who knows the real speaker."
        ),
        "sections": [
            ("How synthetic speech is made", [
                "Text-to-speech systems convert text into acoustic features and then into a waveform using a component called a vocoder. "
                "Voice conversion starts from real speech and transforms it so that it sounds like another speaker. Voice cloning "
                "builds a model of a particular speaker, often by extracting a speaker embedding or fine-tuning on recordings of that "
                "person, and modern systems can work from comparatively little reference audio.",
            ]),
            ("Why listening is not enough", [
                "Phone-line compression, background noise and a familiar-sounding voice make it hard to judge authenticity by ear. "
                "Cloned voices have been used in social-engineering attempts, where a caller impersonates someone the target trusts.",
            ]),
            ("How detection works", [
                "Anti-spoofing models analyse the waveform or a spectrogram for traces that synthesis leaves behind, such as artefacts "
                "from the vocoder. Research challenges like ASVspoof provide shared data for comparing such systems.",
            ]),
            ("How this project handles audio", [
                "Audio is decoded to 16 kHz mono and only the first four seconds are used, as the audio model expects. The model "
                "returns two scores, which are converted to probabilities with a temperature calibration published on its model card, "
                "and a clip is flagged as FAKE when the fake probability reaches 0.31, the card's suggested threshold. The model is "
                "labelled English, so other languages may behave differently.",
            ]),
        ],
        "diagram": [("Audio file", "WAV, MP3, M4A, FLAC, OGG"), ("Decode", "16 kHz mono"), ("First 4 seconds", ""),
                    ("Audio model", "two class scores"), ("Calibration", "temperature softmax")],
        "related": ["deepfake-detection-ai", "multimodal-detection", "detection-challenges"],
    },
    {
        "slug": "multimodal-detection",
        "title": "Why Multimodal Deepfake Detection Matters",
        "tag": "Multimodal",
        "summary": "Why looking at pictures and sound separately gives a fuller view than either alone.",
        "intro": (
            "A video carries at least two streams, pictures and sound, and a manipulation can touch either one or both."
        ),
        "sections": [
            ("One media type, several signals", [
                "A detector that looks only at frames can say nothing about a replaced voice, and a voice detector cannot notice a "
                "swapped face. Analysing each stream with a model suited to it covers more ground than relying on one signal.",
            ]),
            ("Ways to combine modalities", [
                "There are three broad approaches. Streams can be analysed independently and reported side by side. Their scores can "
                "be fused into a single number, which only makes sense when the models are calibrated against each other and the "
                "fusion rule has been evaluated on suitable data. Or a system can check consistency between streams, for example whether "
                "lip movement matches the speech.",
            ]),
            ("The approach taken in this project", [
                "This project analyses the streams separately. Up to eight evenly spaced frames are scored by the image model, and "
                "the soundtrack is scored by the audio model. The two results are shown next to each other and are deliberately not "
                "combined, because the models use different calibrations and thresholds. No lip-sync check is performed.",
            ]),
            ("When the results disagree", [
                "If the frames look genuine but the voice is flagged, or the other way around, that is useful information. It suggests "
                "looking closer at the source of the file, not drawing a firm conclusion from either score.",
            ]),
        ],
        "diagram": [("Video file", ""), ("Frames + audio track", "extracted separately"), ("Image model | Audio model", "independent scores"),
                    ("Two separate results", "never averaged")],
        "related": ["deepfake-detection-ai", "image-detection-explained", "voice-cloning-audio-deepfakes"],
    },
    {
        "slug": "detection-challenges",
        "title": "The Challenges of Detecting AI-Generated Content",
        "tag": "Challenges",
        "summary": "Why detection is hard: moving targets, degraded media, costly mistakes and the limits of guessing.",
        "intro": (
            "Detecting AI-generated media is not a problem that gets solved once. Several difficulties are built into it."
        ),
        "sections": [
            ("A moving target", [
                "Generators keep improving, and a detector trained on yesterday's methods can struggle with today's. Detectors "
                "and generators evolve against each other, so evaluation on familiar data can look better than real-world performance.",
            ]),
            ("Real-world degradation", [
                "Media shared online is usually compressed, resized, re-encoded or screenshotted. Each step can erase the faint traces "
                "a detector depends on. Low light, motion blur and very short clips make the task harder still.",
            ]),
            ("Mistakes have consequences", [
                "A false positive labels genuine media as fake, which can damage trust in real evidence. A false negative lets a "
                "fake pass. Where the threshold sits decides the balance, and automated scores work best as one input to human review.",
            ]),
            ("Beyond detection", [
                "Another approach is provenance: attaching verifiable information to media when it is created. Content credentials, "
                "such as those defined by the C2PA standard, and watermarking aim to show where a file came from instead of guessing "
                "afterwards. These methods depend on wide adoption and do not help with media that carries no such information.",
            ]),
        ],
        "diagram": [("New generator", "released"), ("Unfamiliar traces", "detector has not seen them"), ("Scores less reliable", ""),
                    ("Retrain", "on new examples")],
        "related": ["deepfake-detection-ai", "multimodal-detection", "what-are-deepfakes"],
    },
]


def article_by_slug(slug: str) -> dict | None:
    return next((a for a in ARTICLES if a["slug"] == slug), None)


def reading_minutes(article: dict) -> int:
    """Reading time from the real word count (about 200 words per minute, at least 1)."""
    words = len(article["intro"].split()) + sum(len(p.split()) for _, paras in article["sections"] for p in paras)
    return max(1, round(words / 200))
