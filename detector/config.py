"""Settings and constants shared by the detector modules.

Every value can be overridden with an environment variable, so no code change is needed to
try another threshold or a pinned model revision. Nothing here loads a model.

Label conventions
  * Class names used in results are the strings FAKE and REAL.
  * Audio model (Tamarillo/voice-deepfake-guard-tiny-en, model card): logit index 0 = fake, 1 = real.
  * Image model (dima806/deepfake_vs_real_image_detection): the fake class is looked up by NAME in
    the model's own id2label (never by a guessed index). IMAGE_FAKE_LABEL can force the label name.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

FAKE = "FAKE"
REAL = "REAL"


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    return default if raw is None or not raw.strip() else raw.strip()


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a whole number, got {raw!r}.") from exc


@dataclass(frozen=True)
class ImageSettings:
    model_id: str = _env_str("IMAGE_MODEL_ID", "dima806/deepfake_vs_real_image_detection")
    revision: str = _env_str("IMAGE_REVISION", "")  # "" = latest; pin a commit hash for reproducibility
    threshold: float = _env_float("IMAGE_THRESHOLD", 0.5)  # FAKE when P(fake) >= threshold
    fake_label_override: str = _env_str("IMAGE_FAKE_LABEL", "")  # name of the fake class, if auto-detection fails
    max_pixels: int = _env_int("IMAGE_MAX_PIXELS", 40_000_000)  # reject larger images (memory safety)
    num_threads: int = _env_int("TORCH_NUM_THREADS", 2)
    batch_size: int = _env_int("IMAGE_BATCH_SIZE", 4)


@dataclass(frozen=True)
class AudioSettings:
    model_id: str = _env_str("AUDIO_MODEL_ID", "Tamarillo/voice-deepfake-guard-tiny-en")
    revision: str = _env_str("AUDIO_REVISION", "")
    onnx_file: str = _env_str("AUDIO_ONNX_FILE", "onnx/model_quantized.onnx")  # model card
    threshold: float = _env_float("AUDIO_THRESHOLD", 0.31)  # FAKE when P(fake) >= threshold (model card)
    temperature: float = 1.9134  # model card calibration
    fake_index: int = 0  # model card: logit 0 = fake
    real_index: int = 1  # model card: logit 1 = real
    sample_rate: int = 16_000
    max_seconds: float = 4.0
    min_seconds: float = 1.0


@dataclass(frozen=True)
class VideoSettings:
    max_frames: int = _env_int("VIDEO_MAX_FRAMES", 8)  # up to 8 evenly spaced frames
    max_upload_mb: int = _env_int("VIDEO_MAX_UPLOAD_MB", 100)


IMAGE = ImageSettings()
AUDIO = AudioSettings()
VIDEO = VideoSettings()
