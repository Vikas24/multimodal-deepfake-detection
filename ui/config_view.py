"""Read-only descriptions of the configured models, built from detector.config (values are never changed here)."""
from __future__ import annotations

from detector.config import AUDIO, IMAGE, VIDEO

MODELS = [
    ("Image model", f"{IMAGE.model_id}. Declared Apache-2.0. Run with Transformers and PyTorch on CPU."),
    ("Audio model", f"{AUDIO.model_id}. Declared Apache-2.0. ONNX file run with ONNX Runtime on CPU."),
]

IMAGE_RULE = f"FAKE when P(fake) is at or above {IMAGE.threshold:.2f}"
AUDIO_RULE = f"FAKE when calibrated P(fake) is at or above {AUDIO.threshold:.2f} (temperature {AUDIO.temperature})"
VIDEO_RULE = f"Up to {VIDEO.max_frames} evenly spaced frames to the image model, the soundtrack to the audio model"
