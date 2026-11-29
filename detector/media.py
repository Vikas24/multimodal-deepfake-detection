"""Media helpers for the video detector: frames and audio from an uploaded video.

This module only prepares inputs. It never runs a model.
  * frames  -> list of RGB PIL images, accepted by ImageDetector.predict_images()
  * audio   -> mono 16 kHz float32 numpy array, accepted by AudioDetector.predict_waveform()

Safety limits (all configurable through MediaLimits):
  * upload size       (VIDEO.max_upload_mb, default 100 MB)
  * video duration    (VIDEO_MAX_SECONDS, default 300 s)
  * processing time   (VIDEO_PROCESSING_TIMEOUT, default 60 s of frame reading)
  * frame size        (frames larger than 1280 px on the long side are scaled down)
Temporary files live in a TemporaryDirectory and are removed on success and on error.
OpenCV capture objects are always released.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image

from .config import AUDIO, VIDEO, AudioSettings

_ALLOWED_SUFFIX_CHARS = set("abcdefghijklmnopqrstuvwxyz0123456789")
_MAX_PLAUSIBLE_FRAME_COUNT = 10_000_000
_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")
_INVALID_MARKERS = ("Invalid data found when processing input", "moov atom not found")


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


class VideoInputError(ValueError):
    """The video is empty, too large, too long, corrupt or unsupported."""


class MediaBackendError(RuntimeError):
    """OpenCV or ffmpeg is not available."""


class MediaTimeoutError(RuntimeError):
    """Reading the video exceeded the processing time limit."""


@dataclass(frozen=True)
class MediaLimits:
    max_upload_bytes: int = VIDEO.max_upload_mb * 1024 * 1024
    max_video_seconds: float = _env_float("VIDEO_MAX_SECONDS", 300.0)
    max_processing_seconds: float = _env_float("VIDEO_PROCESSING_TIMEOUT", 60.0)
    max_frame_side: int = 1280
    ffmpeg_timeout_seconds: float = 60.0


LIMITS = MediaLimits()


@dataclass(frozen=True)
class MediaProbe:
    """What ffmpeg reports about the container."""
    duration_seconds: float | None
    has_video: bool
    has_audio: bool


@dataclass(frozen=True)
class VideoInfo:
    duration_seconds: float | None
    fps: float  # 0.0 if unknown
    frame_count: int
    width: int
    height: int
    has_audio: bool


@dataclass(frozen=True)
class ExtractedFrame:
    image: Image.Image  # RGB
    index: int  # frame number in the video
    timestamp_seconds: float | None


@dataclass(frozen=True)
class MediaExtraction:
    frames: list[ExtractedFrame]
    info: VideoInfo
    audio: np.ndarray | None  # mono 16 kHz float32, or None
    audio_status: str  # "ok", "no_audio_track", "empty" or "decode_failed: <reason>"


# ---------------------------------------------------------------- small pure helpers
def check_video_size(data: bytes, limits: MediaLimits = LIMITS) -> None:
    if not data:
        raise VideoInputError("The uploaded video is empty.")
    if len(data) > limits.max_upload_bytes:
        raise VideoInputError(
            f"The video is {len(data) / 1024 / 1024:.1f} MB. The limit is {limits.max_upload_bytes / 1024 / 1024:.0f} MB."
        )


def select_frame_indices(frame_count: int, max_frames: int) -> list[int]:
    """Pick up to `max_frames` evenly spaced frame numbers (the centres of equal segments)."""
    if frame_count <= 0:
        raise VideoInputError("The video has no frames.")
    if max_frames <= 0:
        raise ValueError("max_frames must be at least 1.")
    count = min(max_frames, frame_count)
    indices = np.floor((np.arange(count) + 0.5) * frame_count / count).astype(int)
    return [int(i) for i in np.unique(np.clip(indices, 0, frame_count - 1))]


def bgr_to_pil(frame: np.ndarray, max_side: int = LIMITS.max_frame_side) -> Image.Image:
    """OpenCV BGR frame -> RGB PIL image, scaled down if its long side exceeds `max_side`."""
    cv2 = _cv2()
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    height, width = frame.shape[:2]
    scale = max_side / max(height, width)
    if scale < 1.0:
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def parse_probe_output(text: str) -> MediaProbe:
    """Read the stream list ffmpeg prints for `ffmpeg -i file`."""
    if any(marker in text for marker in _INVALID_MARKERS) or "Input #0" not in text:
        raise VideoInputError("The file is not a readable video (it may be corrupt, truncated or an unsupported format).")
    has_video = has_audio = False
    for line in text.splitlines():
        if "Stream #" not in line:
            continue
        if ": Video:" in line and "attached pic" not in line:
            has_video = True
        if ": Audio:" in line:
            has_audio = True
    match = _DURATION_RE.search(text)
    duration = None
    if match:
        hours, minutes, seconds = int(match.group(1)), int(match.group(2)), float(match.group(3))
        duration = hours * 3600 + minutes * 60 + seconds
    return MediaProbe(duration_seconds=duration, has_video=has_video, has_audio=has_audio)


def _safe_suffix(filename: str | None) -> str:
    suffix = Path(filename).suffix.lower() if filename else ""
    body = suffix[1:]
    if 0 < len(body) <= 5 and set(body) <= _ALLOWED_SUFFIX_CHARS:
        return suffix
    return ".bin"


def _valid_fps(value: float) -> float:
    return float(value) if math.isfinite(value) and 0 < value <= 1000 else 0.0


def _valid_count(value: float) -> int:
    return int(value) if math.isfinite(value) and 0 < value <= _MAX_PLAUSIBLE_FRAME_COUNT else 0


def _check_deadline(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise MediaTimeoutError("Reading the video took too long. Try a shorter or smaller file.")


# ---------------------------------------------------------------- backends
def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:
        raise MediaBackendError("OpenCV is required to read video frames (opencv-python-headless).") from exc
    return cv2


def _ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001
        raise MediaBackendError(f"ffmpeg (via imageio-ffmpeg) is not available: {exc}") from exc


def _probe_media(path: Path, limits: MediaLimits) -> MediaProbe:
    try:
        process = subprocess.run(
            [_ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(path)],
            capture_output=True, timeout=limits.ffmpeg_timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        raise VideoInputError("Reading the video header took too long.") from exc
    return parse_probe_output(process.stderr.decode("utf-8", errors="replace"))


@contextmanager
def _capture(path: Path) -> Iterator[Any]:
    cv2 = _cv2()
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise VideoInputError("The video could not be opened. Its format or codec may be unsupported.")
        yield capture
    finally:
        capture.release()


# ---------------------------------------------------------------- video file
class VideoFile:
    """An uploaded video stored in a temporary file. Create it with open_video()."""

    def __init__(self, path: Path, probe: MediaProbe, limits: MediaLimits) -> None:
        self.path = path
        self.probe = probe
        self.limits = limits

    def extract_frames(self, max_frames: int | None = None) -> tuple[list[ExtractedFrame], VideoInfo]:
        """Return up to `max_frames` evenly spaced RGB frames (never more than VIDEO.max_frames)."""
        if not self.probe.has_video:
            raise VideoInputError("The file has no video stream.")
        requested = VIDEO.max_frames if max_frames is None else max_frames
        if requested < 1:
            raise ValueError("max_frames must be at least 1.")
        wanted = min(requested, VIDEO.max_frames)
        cv2 = _cv2()
        deadline = time.monotonic() + self.limits.max_processing_seconds

        with _capture(self.path) as capture:
            fps = _valid_fps(capture.get(cv2.CAP_PROP_FPS))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            frame_count = _valid_count(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if frame_count == 0:
                frame_count = self._count_frames(capture, fps, deadline)

            duration = self.probe.duration_seconds
            if duration is None and fps:
                duration = frame_count / fps
            if duration is not None and duration > self.limits.max_video_seconds:
                raise VideoInputError(
                    f"The video is {duration:.0f} s long. The limit is {self.limits.max_video_seconds:.0f} s."
                )

            indices = select_frame_indices(frame_count, wanted)
            frames = self._read_frames(capture, indices, fps, deadline)

        if not frames:
            raise VideoInputError("No frames could be decoded from the video.")
        info = VideoInfo(duration, fps, frame_count, width, height, self.probe.has_audio)
        return frames, info

    def extract_audio(self, start_seconds: float = 0.0, settings: AudioSettings = AUDIO) -> np.ndarray | None:
        """Decode up to settings.max_seconds of the first audio track as mono float32 at settings.sample_rate.

        Returns None when the video has no audio track (or nothing is left after `start_seconds`).
        """
        if start_seconds < 0:
            raise ValueError("start_seconds cannot be negative.")
        if not self.probe.has_audio:
            return None
        command = [
            _ffmpeg_exe(), "-nostdin", "-v", "error", "-ss", f"{start_seconds:.3f}", "-i", str(self.path),
            "-vn", "-map", "0:a:0", "-ac", "1", "-ar", str(settings.sample_rate),
            "-t", f"{settings.max_seconds}", "-f", "f32le", "pipe:1",
        ]
        try:
            process = subprocess.run(command, capture_output=True, timeout=self.limits.ffmpeg_timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            raise VideoInputError("Decoding the audio track took too long.") from exc
        if process.returncode != 0:
            raise VideoInputError("The audio track could not be decoded.")
        usable = len(process.stdout) // 4 * 4
        if usable == 0:
            return None
        return np.frombuffer(process.stdout[:usable], dtype="<f4").astype(np.float32)

    # -- frame reading internals
    def _count_frames(self, capture: Any, fps: float, deadline: float) -> int:
        cv2 = _cv2()
        limit = int(self.limits.max_video_seconds * (fps or 30.0)) + 1
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        count = 0
        while capture.grab():
            count += 1
            if count > limit:
                raise VideoInputError(f"The video is longer than the {self.limits.max_video_seconds:.0f} s limit.")
            _check_deadline(deadline)
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return count

    def _make_frame(self, frame: np.ndarray, index: int, fps: float) -> ExtractedFrame:
        return ExtractedFrame(
            image=bgr_to_pil(frame, self.limits.max_frame_side),
            index=index,
            timestamp_seconds=(index / fps) if fps else None,
        )

    def _read_frames(self, capture: Any, indices: list[int], fps: float, deadline: float) -> list[ExtractedFrame]:
        cv2 = _cv2()
        frames: list[ExtractedFrame] = []
        for index in indices:  # fast path: seek to each frame
            _check_deadline(deadline)
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or frame is None:
                return self._read_sequential(capture, indices, fps, deadline)
            frames.append(self._make_frame(frame, index, fps))
        return frames

    def _read_sequential(self, capture: Any, indices: list[int], fps: float, deadline: float) -> list[ExtractedFrame]:
        """Slower but exact: decode from the start and keep only the wanted frames."""
        cv2 = _cv2()
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        wanted = set(indices)
        found: dict[int, ExtractedFrame] = {}
        for position in range(max(indices) + 1):
            _check_deadline(deadline)
            if not capture.grab():
                break
            if position in wanted:
                ok, frame = capture.retrieve()
                if ok and frame is not None:
                    found[position] = self._make_frame(frame, position, fps)
        return [found[i] for i in indices if i in found]


@contextmanager
def open_video(data: bytes, filename: str | None = None, limits: MediaLimits = LIMITS) -> Iterator[VideoFile]:
    """Store the upload in a temporary file, check it, and clean up afterwards (also on error)."""
    check_video_size(data, limits)
    with tempfile.TemporaryDirectory(prefix="deepfake_media_") as directory:
        path = Path(directory) / f"upload{_safe_suffix(filename)}"
        path.write_bytes(data)
        probe = _probe_media(path, limits)
        if probe.duration_seconds is not None and probe.duration_seconds > limits.max_video_seconds:
            raise VideoInputError(
                f"The video is {probe.duration_seconds:.0f} s long. The limit is {limits.max_video_seconds:.0f} s."
            )
        yield VideoFile(path, probe, limits)


# ---------------------------------------------------------------- one-call helpers
def extract_frames(
    data: bytes, filename: str | None = None, max_frames: int | None = None, limits: MediaLimits = LIMITS
) -> tuple[list[ExtractedFrame], VideoInfo]:
    with open_video(data, filename, limits) as video:
        return video.extract_frames(max_frames)


def extract_audio(
    data: bytes, filename: str | None = None, start_seconds: float = 0.0,
    settings: AudioSettings = AUDIO, limits: MediaLimits = LIMITS,
) -> np.ndarray | None:
    with open_video(data, filename, limits) as video:
        return video.extract_audio(start_seconds, settings)


def extract_media(
    data: bytes, filename: str | None = None, max_frames: int | None = None,
    settings: AudioSettings = AUDIO, limits: MediaLimits = LIMITS,
) -> MediaExtraction:
    """Frames plus audio from one temporary copy of the video.

    Frame problems raise. An audio problem does not: the audio is returned as None and the
    reason is stored in `audio_status`, so a video can still be analysed visually.
    """
    with open_video(data, filename, limits) as video:
        frames, info = video.extract_frames(max_frames)
        if not video.probe.has_audio:
            return MediaExtraction(frames, info, None, "no_audio_track")
        try:
            audio = video.extract_audio(0.0, settings)
        except VideoInputError as exc:
            return MediaExtraction(frames, info, None, f"decode_failed: {exc}")
        if audio is None:
            return MediaExtraction(frames, info, None, "empty")
        return MediaExtraction(frames, info, audio, "ok")
