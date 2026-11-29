"""Frame-based video screening.

A video is screened in two independent parts:
  * VISUAL: up to 8 evenly spaced frames are scored one by one by the image detector.
  * AUDIO : the first 4 s of the soundtrack are scored by the audio detector.

The two results are kept apart. They come from different models with different calibration and
different thresholds, so their probabilities are NEVER averaged or otherwise merged into one score.
There is no lip-sync or audio-visual consistency check.

Failure policy: if frames cannot be read or the image model fails, an exception is raised, because
there is no visual result to show. If only the audio part fails (no track, too short, silent, model
error) the video is still reported, with `audio.status` saying exactly what happened.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .audio import (
    AudioBackendError,
    AudioDetector,
    AudioInferenceError,
    AudioInputError,
    AudioModelLoadError,
    AudioPrediction,
    get_audio_detector,
)
from .config import FAKE, REAL
from .image import ImageDetector, ImagePrediction, get_image_detector
from .media import ExtractedFrame, VideoInfo, extract_media

AUDIO_OK = "ok"


@dataclass(frozen=True)
class FrameResult:
    frame_index: int  # frame number in the video
    timestamp_seconds: float | None
    p_fake: float
    predicted_label: str  # "FAKE" or "REAL", from the image threshold


@dataclass(frozen=True)
class VisualAnalysis:
    """Per-frame image-model results plus simple descriptive statistics over those frames."""
    frames: list[FrameResult]
    model_name: str
    threshold: float
    mean_p_fake: float  # mean over frames of the image model's P(fake)
    max_p_fake: float
    flagged_frames: int  # frames with P(fake) >= threshold
    label: str  # FAKE if mean_p_fake >= threshold else REAL (screening rule, not a validated verdict)


@dataclass(frozen=True)
class AudioAnalysis:
    status: str  # "ok", "no_audio_track", "empty", "decode_failed: ...", "not_analysed: ...", "error: ..."
    prediction: AudioPrediction | None  # None unless status == "ok"

    @property
    def analysed(self) -> bool:
        return self.status == AUDIO_OK and self.prediction is not None


@dataclass(frozen=True)
class VideoResult:
    info: VideoInfo
    visual: VisualAnalysis
    audio: AudioAnalysis
    # Deliberately no combined / fused field: visual and audio are reported separately.

    def to_dict(self) -> dict:
        data: dict[str, Any] = {
            "info": asdict(self.info),
            "visual": asdict(self.visual),
            "audio": {"status": self.audio.status,
                      "prediction": self.audio.prediction.to_dict() if self.audio.prediction else None},
        }
        return data


# ---------------------------------------------------------------- pieces
def analyse_frames(frames: list[ExtractedFrame], detector: ImageDetector) -> VisualAnalysis:
    """Score frames with the image detector and summarise them (visual stream only)."""
    predictions: list[ImagePrediction] = detector.predict_images([frame.image for frame in frames])
    if len(predictions) != len(frames):
        raise RuntimeError(f"The image detector returned {len(predictions)} results for {len(frames)} frames.")
    results = [
        FrameResult(frame.index, frame.timestamp_seconds, prediction.p_fake, prediction.predicted_label)
        for frame, prediction in zip(frames, predictions)
    ]
    threshold = predictions[0].threshold
    scores = [r.p_fake for r in results]
    mean_score = sum(scores) / len(scores)
    return VisualAnalysis(
        frames=results,
        model_name=predictions[0].model_name,
        threshold=threshold,
        mean_p_fake=mean_score,
        max_p_fake=max(scores),
        flagged_frames=sum(1 for r in results if r.predicted_label == FAKE),
        label=FAKE if mean_score >= threshold else REAL,
    )


def analyse_audio(samples, status: str, detector: AudioDetector | None) -> AudioAnalysis:
    """Score extracted audio. Never raises for audio problems: the reason is returned in `status`."""
    if status != AUDIO_OK or samples is None:
        return AudioAnalysis(status=status, prediction=None)
    try:
        detector = detector or get_audio_detector()
        return AudioAnalysis(status=AUDIO_OK, prediction=detector.predict_waveform(samples))
    except AudioInputError as exc:
        return AudioAnalysis(status=f"not_analysed: {exc}", prediction=None)
    except (AudioModelLoadError, AudioInferenceError, AudioBackendError) as exc:
        return AudioAnalysis(status=f"error: {exc}", prediction=None)


# ---------------------------------------------------------------- main entry point
def analyse_video(
    data: bytes,
    filename: str | None = None,
    image_detector: ImageDetector | None = None,
    audio_detector: AudioDetector | None = None,
    max_frames: int | None = None,
) -> VideoResult:
    """Screen an uploaded video. Detectors are loaded lazily when not supplied (they can be injected for tests)."""
    extraction = extract_media(data, filename, max_frames=max_frames)  # raises VideoInputError etc. on bad video
    visual = analyse_frames(extraction.frames, image_detector or get_image_detector())
    audio = analyse_audio(extraction.audio, extraction.audio_status, audio_detector)
    return VideoResult(info=extraction.info, visual=visual, audio=audio)
