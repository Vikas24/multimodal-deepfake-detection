"""Image deepfake detection with dima806/deepfake_vs_real_image_detection (transformers + PyTorch, CPU).

How this module follows the model:
  * The model and its preprocessing (resize, normalisation) are loaded together with
    AutoModelForImageClassification / AutoImageProcessor, so preprocessing always matches the weights.
  * Which output is "fake" is read from the model's own id2label by NAME. If the names are not
    unambiguous, loading fails with a clear message (set IMAGE_FAKE_LABEL to the fake class name).
  * P(fake) = softmax(logits)[fake_index]. No temperature calibration is applied: the model card
    gives none, so none is invented.
  * Decision: FAKE when P(fake) >= settings.threshold (default 0.5).

The detector accepts RGB PIL images, which is what detector.media produces for video frames.
"""
from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageOps

from .config import FAKE, IMAGE, REAL, ImageSettings


class ImageInputError(ValueError):
    """The image is empty, undecodable, too large or not an image."""


class ImageModelLoadError(RuntimeError):
    """The model could not be loaded, or its labels are not usable."""


class ImageInferenceError(RuntimeError):
    """The model ran but did not return a usable result."""


@dataclass(frozen=True)
class ImagePrediction:
    predicted_label: str  # "FAKE" or "REAL"
    p_fake: float
    p_real: float
    model_name: str
    threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- helpers
def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax in float64 (numerically stable)."""
    values = np.asarray(logits, dtype=np.float64)
    values = values - values.max(axis=-1, keepdims=True)
    exponentials = np.exp(values)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def resolve_fake_index(id2label: dict, override: str = "") -> int:
    """Find the index of the fake class from the model's id2label. Raise ImageModelLoadError if unclear."""
    labels = {int(index): str(name) for index, name in dict(id2label).items()}
    if len(labels) != 2 or set(labels) != {0, 1}:
        raise ImageModelLoadError(f"Expected a 2-class model with labels 0 and 1, got {labels}.")
    if override:
        wanted = override.strip().lower()
        matches = [index for index, name in labels.items() if name.strip().lower() == wanted]
        if len(matches) != 1:
            raise ImageModelLoadError(f"IMAGE_FAKE_LABEL={override!r} does not match exactly one label in {labels}.")
        return matches[0]
    negated = ("not", "non", "no_", "no ", "un")
    candidates = [
        index for index, name in labels.items()
        if "fake" in name.lower() and not name.strip().lower().startswith(negated)
    ]
    if len(candidates) != 1:
        raise ImageModelLoadError(
            f"Cannot tell which class means FAKE from the model labels {labels}. "
            "Set IMAGE_FAKE_LABEL to the exact name of the fake class."
        )
    return candidates[0]


def load_image(data: bytes, settings: ImageSettings = IMAGE) -> Image.Image:
    """Decode uploaded bytes into an RGB PIL image (EXIF rotation applied)."""
    if not data:
        raise ImageInputError("The uploaded image is empty.")
    try:
        with Image.open(io.BytesIO(data)) as opened:
            width, height = opened.size
            if width * height > settings.max_pixels:
                raise ImageInputError(
                    f"The image is {width}x{height} pixels, above the limit of {settings.max_pixels:,} pixels."
                )
            image = ImageOps.exif_transpose(opened)
            return image.convert("RGB")
    except ImageInputError:
        raise
    except Exception as exc:  # noqa: BLE001  (PIL raises several different error types)
        raise ImageInputError("The file could not be decoded as an image (JPG, PNG, BMP or WebP expected).") from exc


def _validate_images(images: Sequence[Image.Image], settings: ImageSettings) -> list[Image.Image]:
    if not images:
        raise ImageInputError("No images were provided.")
    checked: list[Image.Image] = []
    for image in images:
        if not isinstance(image, Image.Image):
            raise ImageInputError(f"Expected PIL images, got {type(image).__name__}.")
        if image.width < 1 or image.height < 1 or image.width * image.height > settings.max_pixels:
            raise ImageInputError(f"Unusable image size {image.width}x{image.height}.")
        checked.append(image if image.mode == "RGB" else image.convert("RGB"))
    return checked


# ---------------------------------------------------------------- model
class ImageDetector:
    """`model` and `processor` can be injected for testing; normally they are loaded from settings.model_id."""

    def __init__(self, settings: ImageSettings = IMAGE, model: Any = None, processor: Any = None) -> None:
        self.settings = settings
        if not 0.0 <= settings.threshold <= 1.0:
            raise ImageModelLoadError(f"The image threshold must be between 0 and 1, got {settings.threshold}.")
        if settings.batch_size < 1:
            raise ImageModelLoadError("batch_size must be at least 1.")
        if model is None or processor is None:
            model, processor = self._load(settings)
        self._model = model
        self._processor = processor
        self._model.eval()
        self.fake_index = resolve_fake_index(self._model.config.id2label, settings.fake_label_override)
        self.real_index = 1 - self.fake_index

    @staticmethod
    def _load(settings: ImageSettings) -> tuple[Any, Any]:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageClassification
        except ImportError as exc:
            raise ImageModelLoadError("torch and transformers are required for image detection. See requirements.txt.") from exc
        revision = settings.revision or None
        try:
            torch.set_num_threads(max(1, settings.num_threads))
            processor = AutoImageProcessor.from_pretrained(settings.model_id, revision=revision)
            model = AutoModelForImageClassification.from_pretrained(settings.model_id, revision=revision)
        except Exception as exc:  # noqa: BLE001
            raise ImageModelLoadError(
                f"Could not load {settings.model_id!r}: {type(exc).__name__}: {exc}. "
                "Check the internet connection (first run downloads the model) or the model name."
            ) from exc
        return model, processor

    # -- inference
    def predict_images(self, images: Sequence[Image.Image]) -> list[ImagePrediction]:
        """Score RGB PIL images. Returns one ImagePrediction per image, in the same order."""
        checked = _validate_images(images, self.settings)
        try:
            import torch
        except ImportError as exc:
            raise ImageInferenceError("torch is required for image detection.") from exc

        results: list[ImagePrediction] = []
        for start in range(0, len(checked), self.settings.batch_size):
            batch = checked[start:start + self.settings.batch_size]
            try:
                inputs = self._processor(images=batch, return_tensors="pt")
                with torch.inference_mode():
                    logits = self._model(**inputs).logits
            except Exception as exc:  # noqa: BLE001
                raise ImageInferenceError(f"The image model failed during inference: {type(exc).__name__}: {exc}") from exc
            results.extend(self._to_predictions(logits.detach().cpu().numpy(), expected=len(batch)))
        return results

    def predict_image(self, image: Image.Image) -> ImagePrediction:
        return self.predict_images([image])[0]

    def predict_bytes(self, data: bytes, filename: str | None = None) -> ImagePrediction:
        """Decode an uploaded image file and score it. (`filename` is accepted for symmetry with the audio API.)"""
        return self.predict_image(load_image(data, self.settings))

    def _to_predictions(self, logits: np.ndarray, expected: int) -> list[ImagePrediction]:
        logits = np.asarray(logits, dtype=np.float64)
        if logits.shape != (expected, 2):
            raise ImageInferenceError(f"Expected logits of shape ({expected}, 2), got {logits.shape}.")
        if not np.all(np.isfinite(logits)):
            raise ImageInferenceError("The model returned non-finite logits.")
        probabilities = softmax(logits)
        predictions = []
        for row in probabilities:
            p_fake = float(row[self.fake_index])
            p_real = float(row[self.real_index])
            predictions.append(
                ImagePrediction(
                    predicted_label=FAKE if p_fake >= self.settings.threshold else REAL,
                    p_fake=p_fake,
                    p_real=p_real,
                    model_name=self.settings.model_id,
                    threshold=self.settings.threshold,
                )
            )
        return predictions


@lru_cache(maxsize=1)
def get_image_detector() -> ImageDetector:
    """Load the model once per process and reuse it."""
    return ImageDetector(IMAGE)
