"""Audio deepfake detection with Tamarillo/voice-deepfake-guard-tiny-en (ONNX Runtime, CPU).

Everything here follows the model card of that model:
  * ONNX file: AUDIO.onnx_file (card: onnx/model_quantized.onnx, INT8, 50.6 MB)
  * input tensor "input_values", float32, shape (1, samples)
  * audio: 16 kHz mono, at most 4.0 s, normalised as (x - mean) / sqrt(var + 1e-7)
  * output: logits for 2 classes, index 0 = fake, index 1 = real
  * calibrated probabilities: softmax(logits / 1.9134)
  * decision: FAKE when P(fake) >= threshold (card: 0.31 gives about 5% false alarms)

The file name, input name and output shape are checked against the real ONNX file when
the model loads and when it runs. If they differ from the card, a clear error is raised
instead of guessing.
"""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .config import AUDIO, FAKE, REAL, AudioSettings

INPUT_NAME = "input_values"  # model card
INPUT_TYPE = "tensor(float)"  # float32
_VARIANCE_EPSILON = 1e-7  # model card
_SILENCE_PEAK = 1e-4  # below this peak amplitude the clip is treated as silent
_DECODE_TIMEOUT_SECONDS = 60
_ALLOWED_SUFFIX_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789")


class AudioInputError(ValueError):
    """The audio is empty, undecodable, silent or too short."""


class AudioModelLoadError(RuntimeError):
    """The ONNX model file or ONNX Runtime could not be loaded or does not match the model card."""


class AudioInferenceError(RuntimeError):
    """The model ran but did not return a usable result."""


class AudioBackendError(RuntimeError):
    """The audio decoder (ffmpeg) is not available."""


@dataclass(frozen=True)
class AudioPrediction:
    predicted_label: str  # "FAKE" or "REAL"
    real_probability: float
    fake_probability: float
    model_name: str
    threshold: float
    analysed_seconds: float

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- preprocessing
def normalize_waveform(samples: np.ndarray) -> np.ndarray:
    """Model-card normalisation: (x - mean) / sqrt(var + 1e-7)."""
    clip = np.asarray(samples, dtype=np.float32)
    return ((clip - clip.mean()) / np.sqrt(clip.var() + _VARIANCE_EPSILON)).astype(np.float32)


def softmax_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = np.asarray(logits, dtype=np.float64).reshape(-1) / temperature
    scaled = scaled - scaled.max()
    exponentials = np.exp(scaled)
    return exponentials / exponentials.sum()


def _safe_suffix(filename: str | None) -> str:
    suffix = Path(filename).suffix.lower() if filename else ""
    body = suffix[1:]
    if 0 < len(body) <= 5 and set(body) <= _ALLOWED_SUFFIX_CHARS:
        return suffix
    return ".bin"


def decode_audio(data: bytes, filename: str | None = None, settings: AudioSettings = AUDIO) -> np.ndarray:
    """Decode WAV, MP3 (or any ffmpeg-readable audio) to mono float32 at the model sample rate.

    Only the first `settings.max_seconds` are decoded, because the model scores at most
    that much audio.
    """
    if not data:
        raise AudioInputError("The uploaded audio is empty.")
    try:
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        raise AudioBackendError(f"The audio decoder (ffmpeg via imageio-ffmpeg) is not available: {exc}") from exc

    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / f"input{_safe_suffix(filename)}"
        source.write_bytes(data)
        command = [
            ffmpeg, "-nostdin", "-v", "error", "-i", str(source),
            "-vn", "-ac", "1", "-ar", str(settings.sample_rate),
            "-t", f"{settings.max_seconds}", "-f", "f32le", "pipe:1",
        ]
        try:
            process = subprocess.run(command, capture_output=True, timeout=_DECODE_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as exc:
            raise AudioInputError("Decoding the audio took too long. Try a shorter file.") from exc

    if process.returncode != 0 or not process.stdout:
        raise AudioInputError("The file could not be decoded as audio (WAV or MP3 expected), or it has no audio track.")
    usable = len(process.stdout) // 4 * 4
    return np.frombuffer(process.stdout[:usable], dtype="<f4").astype(np.float32)


def validate_waveform(samples: np.ndarray, settings: AudioSettings = AUDIO) -> np.ndarray:
    """Check a 16 kHz mono waveform and crop it to the model's maximum duration."""
    clip = np.asarray(samples, dtype=np.float32)
    if clip.ndim != 1:
        raise AudioInputError(f"Expected a mono waveform (1-D), got shape {clip.shape}.")
    minimum = int(settings.min_seconds * settings.sample_rate)
    if clip.size < minimum:
        raise AudioInputError(
            f"The audio is too short ({clip.size / settings.sample_rate:.2f} s). "
            f"At least {settings.min_seconds:.1f} s is needed."
        )
    if not np.all(np.isfinite(clip)):
        raise AudioInputError("The audio contains invalid (NaN or infinite) samples.")
    if float(np.max(np.abs(clip))) < _SILENCE_PEAK:
        raise AudioInputError("The audio is silent, so there is nothing to analyse.")
    return clip[: int(settings.max_seconds * settings.sample_rate)]


# ---------------------------------------------------------------- model
class AudioDetector:
    """ONNX Runtime wrapper. `session` can be injected for testing; normally it is built from the model file."""

    def __init__(self, settings: AudioSettings = AUDIO, session: Any = None) -> None:
        self.settings = settings
        if {settings.fake_index, settings.real_index} != {0, 1}:
            raise AudioModelLoadError("fake_index and real_index must be 0 and 1 in some order.")
        if not 0.0 <= settings.threshold <= 1.0:
            raise AudioModelLoadError(f"The audio threshold must be between 0 and 1, got {settings.threshold}.")
        self._session = session if session is not None else self._create_session(settings)
        self._check_session(self._session)

    # -- loading
    @staticmethod
    def _resolve_model_path(settings: AudioSettings) -> Path:
        local = Path(settings.model_id)
        if local.is_dir():  # a local copy of the model repository
            path = local / settings.onnx_file
            if not path.is_file():
                present = sorted(str(p.relative_to(local)) for p in local.rglob("*.onnx"))
                raise AudioModelLoadError(
                    f"Model file {settings.onnx_file!r} not found in {local}. ONNX files present: {present}. "
                    "Set AUDIO_ONNX_FILE to one of them."
                )
            return path

        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise AudioModelLoadError("huggingface_hub is required to download the audio model.") from exc
        revision = settings.revision or None
        try:
            return Path(hf_hub_download(repo_id=settings.model_id, filename=settings.onnx_file, revision=revision))
        except Exception as exc:  # noqa: BLE001
            detail = f"{type(exc).__name__}: {exc}"
            try:  # show what the repository really contains, so the file name is never guessed
                from huggingface_hub import HfApi

                files = HfApi().list_repo_files(settings.model_id, revision=revision)
            except Exception:  # noqa: BLE001
                raise AudioModelLoadError(
                    f"Could not download {settings.onnx_file!r} from {settings.model_id!r}: {detail}"
                ) from exc
            if settings.onnx_file not in files:
                onnx_files = sorted(name for name in files if name.endswith(".onnx"))
                raise AudioModelLoadError(
                    f"{settings.model_id!r} has no file {settings.onnx_file!r}. ONNX files in the repository: "
                    f"{onnx_files}. Set AUDIO_ONNX_FILE to one of them."
                ) from exc
            raise AudioModelLoadError(
                f"Could not download {settings.onnx_file!r} from {settings.model_id!r}: {detail}"
            ) from exc

    @classmethod
    def _create_session(cls, settings: AudioSettings) -> Any:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise AudioModelLoadError("onnxruntime is required for audio detection. See requirements.txt.") from exc
        path = cls._resolve_model_path(settings)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        try:
            return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        except Exception as exc:  # noqa: BLE001
            raise AudioModelLoadError(f"ONNX Runtime could not open {path}: {exc}") from exc

    @staticmethod
    def _check_session(session: Any) -> None:
        inputs = list(session.get_inputs())
        names = [item.name for item in inputs]
        if INPUT_NAME not in names:
            raise AudioModelLoadError(f"Expected an input named {INPUT_NAME!r} (model card), but the ONNX file has inputs {names}.")
        spec = next(item for item in inputs if item.name == INPUT_NAME)
        if spec.type != INPUT_TYPE:
            raise AudioModelLoadError(f"Input {INPUT_NAME!r} should be {INPUT_TYPE}, but the ONNX file declares {spec.type}.")

    # -- inference
    def predict_waveform(self, samples: np.ndarray) -> AudioPrediction:
        """Score a mono 16 kHz waveform (float32, range about -1..1)."""
        clip = validate_waveform(samples, self.settings)
        feed = {INPUT_NAME: normalize_waveform(clip)[None, :]}
        try:
            outputs = self._session.run(None, feed)
        except Exception as exc:  # noqa: BLE001
            raise AudioInferenceError(f"ONNX Runtime failed during inference: {exc}") from exc

        logits = self._read_logits(outputs)
        probabilities = softmax_with_temperature(logits, self.settings.temperature)
        fake_probability = float(probabilities[self.settings.fake_index])
        real_probability = float(probabilities[self.settings.real_index])
        if not (np.isfinite(fake_probability) and np.isfinite(real_probability)):
            raise AudioInferenceError("The model produced non-finite probabilities.")
        if not (0.0 <= fake_probability <= 1.0 and 0.0 <= real_probability <= 1.0):
            raise AudioInferenceError("The model produced probabilities outside the range 0 to 1.")
        if abs(fake_probability + real_probability - 1.0) > 1e-6:
            raise AudioInferenceError("The model probabilities do not sum to 1.")

        return AudioPrediction(
            predicted_label=FAKE if fake_probability >= self.settings.threshold else REAL,
            real_probability=real_probability,
            fake_probability=fake_probability,
            model_name=self.settings.model_id,
            threshold=self.settings.threshold,
            analysed_seconds=len(clip) / self.settings.sample_rate,
        )

    def predict_bytes(self, data: bytes, filename: str | None = None) -> AudioPrediction:
        """Decode an uploaded WAV or MP3 file and score its first 4 seconds."""
        return self.predict_waveform(decode_audio(data, filename, self.settings))

    @staticmethod
    def _read_logits(outputs: Any) -> np.ndarray:
        if not outputs:
            raise AudioInferenceError("The model returned no outputs.")
        logits = np.asarray(outputs[0], dtype=np.float64)
        if logits.shape != (1, 2):
            raise AudioInferenceError(f"Expected logits of shape (1, 2) for one clip, got {logits.shape}.")
        if not np.all(np.isfinite(logits)):
            raise AudioInferenceError("The model returned non-finite logits.")
        return logits[0]


@lru_cache(maxsize=1)
def get_audio_detector() -> AudioDetector:
    """Load the model once per process and reuse it."""
    return AudioDetector(AUDIO)
