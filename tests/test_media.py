"""Tests for detector/media.py, in two clearly separated groups.

A. MOCKED MEDIA. OpenCV's VideoCapture, the ffmpeg probe and the ffmpeg audio command are
   replaced by fakes. These tests check our logic: frame selection, limits, fallbacks,
   resource release, temp-file cleanup, error handling. No real video file is involved.

B. REAL VIDEO FILES. MP4 files are generated with the bundled ffmpeg (H.264 video, AAC
   audio) and processed by the real ffmpeg and the real OpenCV. The frames are solid
   grey with brightness that increases with the frame number, so the tests can verify
   that the extracted frames really are the evenly spaced ones. Two tests at the end
   feed the output to the real ImageDetector and AudioDetector classes, using a toy
   image model and a fake audio session (no pretrained weights).

No test here runs a pretrained model.
"""
from __future__ import annotations

import subprocess
import tempfile
import wave
import io
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")
imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")

import detector.media as media  # noqa: E402
from detector.audio import INPUT_NAME, AudioDetector, validate_waveform  # noqa: E402
from detector.config import AUDIO, VIDEO  # noqa: E402
from detector.media import (  # noqa: E402
    LIMITS,
    MediaBackendError,
    MediaLimits,
    MediaProbe,
    MediaTimeoutError,
    VideoInputError,
    bgr_to_pil,
    check_video_size,
    extract_audio,
    extract_frames,
    extract_media,
    parse_probe_output,
    select_frame_indices,
)


# ================================================================ A. MOCKED MEDIA
def install_fake_capture(monkeypatch, *, frames=30, fps=10.0, width=64, height=48, opened=True,
                         report_count=True, break_seek=False, break_read=False):
    """Replace cv2.VideoCapture. Frame i is a uniform image with value 10 + i."""
    instances = []

    class FakeCapture:
        def __init__(self, path):
            self.path, self.pos, self.last, self.released = path, 0, None, False
            instances.append(self)

        def isOpened(self):
            return opened

        def get(self, prop):
            return {
                cv2.CAP_PROP_FPS: fps,
                cv2.CAP_PROP_FRAME_COUNT: float(frames) if report_count else 0.0,
                cv2.CAP_PROP_FRAME_WIDTH: float(width),
                cv2.CAP_PROP_FRAME_HEIGHT: float(height),
            }.get(prop, 0.0)

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_POS_FRAMES:
                self.pos = int(value)
            return True

        def _frame(self, index):
            return np.full((height, width, 3), 10 + index, np.uint8)

        def read(self):
            if break_read or (break_seek and self.pos > 0) or self.pos >= frames:
                return False, None
            frame = self._frame(self.pos)
            self.pos += 1
            return True, frame

        def grab(self):
            if self.pos >= frames:
                return False
            self.last = self.pos
            self.pos += 1
            return True

        def retrieve(self):
            if break_read:
                return False, None
            return True, self._frame(self.last)

        def release(self):
            self.released = True

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    return instances


def fake_probe(monkeypatch, duration=3.0, has_video=True, has_audio=True, seen=None):
    def probe(path, limits):
        if seen is not None:
            seen.append(path.exists())
        return MediaProbe(duration, has_video, has_audio)

    monkeypatch.setattr(media, "_probe_media", probe)


def pixel_value(frame):
    return int(np.asarray(frame.image)[0, 0, 0])


class TestMockedMedia:
    # -- frame selection (pure)
    def test_eight_evenly_spaced_indices(self):
        indices = select_frame_indices(100, 8)
        assert indices == [6, 18, 31, 43, 56, 68, 81, 93]  # centres of 8 equal segments
        assert len(indices) == 8 and indices == sorted(set(indices))
        gaps = np.diff(indices)
        assert gaps.max() - gaps.min() <= 1
        # the frames must cover the whole video, not just its beginning
        assert indices[0] < 100 / 8 and indices[-1] >= 100 - 100 / 8

    def test_short_videos_return_every_frame(self):
        assert select_frame_indices(5, 8) == [0, 1, 2, 3, 4]
        assert select_frame_indices(1, 8) == [0]

    def test_invalid_frame_selection_arguments(self):
        with pytest.raises(VideoInputError):
            select_frame_indices(0, 8)
        with pytest.raises(ValueError):
            select_frame_indices(10, 0)

    # -- conversion to the image format used by ImageDetector
    def test_bgr_frame_becomes_rgb_pil_image(self):
        blue_bgr = np.zeros((10, 20, 3), np.uint8)
        blue_bgr[:, :, 0] = 255
        image = bgr_to_pil(blue_bgr)
        assert isinstance(image, Image.Image) and image.mode == "RGB" and image.size == (20, 10)
        assert image.getpixel((0, 0)) == (0, 0, 255)

    def test_large_frames_are_scaled_down_keeping_aspect(self):
        image = bgr_to_pil(np.zeros((1000, 2000, 3), np.uint8), max_side=500)
        assert image.size == (500, 250)

    def test_grayscale_frames_are_accepted(self):
        assert bgr_to_pil(np.full((8, 8), 100, np.uint8)).mode == "RGB"

    # -- probe parsing (pure, with ffmpeg-style text)
    def test_probe_parsing(self):
        both = (
            "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'upload.mp4':\n"
            "  Duration: 00:01:06.50, start: 0.000000, bitrate: 52 kb/s\n"
            "  Stream #0:0[0x1](und): Video: h264 (High), yuv420p, 160x120, 10 fps\n"
            "  Stream #0:1[0x2](und): Audio: aac (LC), 44100 Hz, mono, fltp\n"
            "At least one output file must be specified\n"
        )
        assert parse_probe_output(both) == MediaProbe(66.5, True, True)
        video_only = both.replace("Audio: aac", "Subtitle: none")
        assert parse_probe_output(video_only) == MediaProbe(66.5, True, False)
        audio_only = both.replace("Video: h264", "Data: none")
        assert parse_probe_output(audio_only) == MediaProbe(66.5, False, True)
        cover_art = both.replace("Video: h264 (High), yuv420p, 160x120, 10 fps", "Video: mjpeg, yuvj420p (attached pic)")
        assert parse_probe_output(cover_art).has_video is False
        assert parse_probe_output(both.replace("00:01:06.50", "N/A")).duration_seconds is None

    @pytest.mark.parametrize("text", [
        "upload.mp4: Invalid data found when processing input",
        "[mov,mp4] moov atom not found\nupload.mp4: Invalid data found when processing input",
        "something unrelated",
        "",
    ])
    def test_unreadable_probe_output_is_rejected(self, text):
        with pytest.raises(VideoInputError):
            parse_probe_output(text)

    # -- size limit
    def test_size_limits(self):
        small = replace(LIMITS, max_upload_bytes=100)
        with pytest.raises(VideoInputError, match="empty"):
            check_video_size(b"", small)
        with pytest.raises(VideoInputError, match="limit"):
            check_video_size(b"x" * 101, small)
        check_video_size(b"x" * 100, small)

    def test_oversize_upload_is_rejected_before_anything_is_written(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        with pytest.raises(VideoInputError):
            extract_frames(b"x" * 101, "a.mp4", limits=replace(LIMITS, max_upload_bytes=100))
        assert list(tmp_path.iterdir()) == []

    # -- frame extraction through the fake capture
    def test_extracts_the_evenly_spaced_frames_and_releases_the_capture(self, monkeypatch):
        fake_probe(monkeypatch)
        captures = install_fake_capture(monkeypatch, frames=30)
        frames, info = extract_frames(b"x", "clip.mp4")
        expected = select_frame_indices(30, 8)
        assert expected == [1, 5, 9, 13, 16, 20, 24, 28]
        assert [f.index for f in frames] == expected
        assert [pixel_value(f) for f in frames] == [10 + i for i in expected]  # the right frames were read
        assert all(f.image.mode == "RGB" for f in frames)
        assert frames[0].timestamp_seconds == pytest.approx(expected[0] / 10.0)
        assert (info.frame_count, info.fps, info.width, info.height, info.has_audio) == (30, 10.0, 64, 48, True)
        assert len(captures) == 1 and captures[0].released

    def test_never_more_than_the_configured_maximum(self, monkeypatch):
        fake_probe(monkeypatch)
        install_fake_capture(monkeypatch, frames=30)
        frames, _ = extract_frames(b"x", max_frames=50)
        assert len(frames) == min(VIDEO.max_frames, 30)

    def test_broken_seeking_falls_back_to_sequential_decoding(self, monkeypatch):
        fake_probe(monkeypatch)
        install_fake_capture(monkeypatch, frames=30, break_seek=True)
        frames, _ = extract_frames(b"x")
        expected = select_frame_indices(30, 8)
        assert [pixel_value(f) for f in frames] == [10 + i for i in expected]

    def test_unknown_frame_count_is_counted(self, monkeypatch):
        fake_probe(monkeypatch)
        install_fake_capture(monkeypatch, frames=30, report_count=False)
        frames, info = extract_frames(b"x")
        assert info.frame_count == 30 and len(frames) == min(VIDEO.max_frames, 30)

    def test_capture_is_released_when_the_video_cannot_be_opened(self, monkeypatch):
        fake_probe(monkeypatch)
        captures = install_fake_capture(monkeypatch, opened=False)
        with pytest.raises(VideoInputError, match="could not be opened"):
            extract_frames(b"x")
        assert captures[0].released

    def test_capture_is_released_when_no_frame_can_be_decoded(self, monkeypatch):
        fake_probe(monkeypatch)
        captures = install_fake_capture(monkeypatch, break_read=True)
        with pytest.raises(VideoInputError, match="No frames"):
            extract_frames(b"x")
        assert captures[0].released

    def test_video_without_a_video_stream_is_rejected(self, monkeypatch):
        fake_probe(monkeypatch, has_video=False)
        captures = install_fake_capture(monkeypatch)
        with pytest.raises(VideoInputError, match="no video stream"):
            extract_frames(b"x")
        assert captures == []

    # -- duration and time limits
    def test_container_duration_over_the_limit_is_rejected_early(self, monkeypatch):
        fake_probe(monkeypatch, duration=1000.0)
        captures = install_fake_capture(monkeypatch)
        with pytest.raises(VideoInputError, match="limit"):
            extract_frames(b"x", limits=replace(LIMITS, max_video_seconds=300.0))
        assert captures == []

    def test_duration_is_also_checked_from_the_frame_count(self, monkeypatch):
        fake_probe(monkeypatch, duration=None)
        captures = install_fake_capture(monkeypatch, frames=100_000, fps=10.0)  # 10 000 s
        with pytest.raises(VideoInputError, match="limit"):
            extract_frames(b"x", limits=replace(LIMITS, max_video_seconds=300.0))
        assert captures[0].released

    def test_processing_time_limit(self, monkeypatch):
        fake_probe(monkeypatch)
        captures = install_fake_capture(monkeypatch)
        with pytest.raises(MediaTimeoutError):
            extract_frames(b"x", limits=replace(LIMITS, max_processing_seconds=0.0))
        assert captures[0].released

    # -- temp-file cleanup
    def test_temp_files_are_removed_after_success_and_after_errors(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        seen = []
        fake_probe(monkeypatch, seen=seen)
        install_fake_capture(monkeypatch)
        extract_frames(b"x", "clip.mp4")
        assert seen == [True]  # the temp file existed while it was needed
        assert list(tmp_path.iterdir()) == []

        install_fake_capture(monkeypatch, break_read=True)
        with pytest.raises(VideoInputError):
            extract_frames(b"x", "clip.mp4")
        assert list(tmp_path.iterdir()) == []

        def failing_probe(path, limits):
            raise VideoInputError("corrupt")

        monkeypatch.setattr(media, "_probe_media", failing_probe)
        with pytest.raises(VideoInputError):
            extract_frames(b"x", "clip.mp4")
        assert list(tmp_path.iterdir()) == []

    # -- audio through a fake ffmpeg
    def test_audio_command_and_decoding(self, monkeypatch):
        fake_probe(monkeypatch)
        monkeypatch.setattr(media, "_ffmpeg_exe", lambda: "ffmpeg")
        waveform = np.linspace(-0.5, 0.5, 16_000).astype("<f4")
        calls = []

        def fake_run(command, **kwargs):
            calls.append(command)
            return subprocess.CompletedProcess(command, 0, stdout=waveform.tobytes(), stderr=b"")

        monkeypatch.setattr(media.subprocess, "run", fake_run)
        samples = extract_audio(b"x", "clip.mp4", start_seconds=2.5)
        command = calls[0]
        assert samples.dtype == np.float32 and samples.ndim == 1
        np.testing.assert_array_equal(samples, waveform)
        for flag, value in (("-ss", "2.500"), ("-t", "4.0"), ("-ar", "16000"), ("-ac", "1"), ("-f", "f32le"), ("-map", "0:a:0")):
            assert command[command.index(flag) + 1] == value, flag
        assert "-vn" in command

    def test_video_without_audio_returns_none_without_running_ffmpeg(self, monkeypatch):
        fake_probe(monkeypatch, has_audio=False)

        def must_not_run(*args, **kwargs):
            raise AssertionError("ffmpeg must not be started for a video without audio")

        monkeypatch.setattr(media.subprocess, "run", must_not_run)
        assert extract_audio(b"x", "clip.mp4") is None

    def test_audio_decode_failure_and_timeout_are_input_errors(self, monkeypatch):
        fake_probe(monkeypatch)
        monkeypatch.setattr(media, "_ffmpeg_exe", lambda: "ffmpeg")
        monkeypatch.setattr(media.subprocess, "run", lambda c, **k: subprocess.CompletedProcess(c, 1, b"", b"error"))
        with pytest.raises(VideoInputError, match="could not be decoded"):
            extract_audio(b"x")

        def slow(command, **kwargs):
            raise subprocess.TimeoutExpired(command, 1)

        monkeypatch.setattr(media.subprocess, "run", slow)
        with pytest.raises(VideoInputError, match="too long"):
            extract_audio(b"x")

    def test_empty_audio_output_returns_none_and_negative_start_is_rejected(self, monkeypatch):
        fake_probe(monkeypatch)
        monkeypatch.setattr(media, "_ffmpeg_exe", lambda: "ffmpeg")
        monkeypatch.setattr(media.subprocess, "run", lambda c, **k: subprocess.CompletedProcess(c, 0, b"", b""))
        assert extract_audio(b"x") is None
        with pytest.raises(ValueError):
            extract_audio(b"x", start_seconds=-1.0)

    def test_extract_media_keeps_frames_when_audio_fails(self, monkeypatch):
        fake_probe(monkeypatch)
        install_fake_capture(monkeypatch)
        monkeypatch.setattr(media, "_ffmpeg_exe", lambda: "ffmpeg")
        monkeypatch.setattr(media.subprocess, "run", lambda c, **k: subprocess.CompletedProcess(c, 1, b"", b"boom"))
        result = extract_media(b"x", "clip.mp4")
        assert len(result.frames) == min(VIDEO.max_frames, 30)
        assert result.audio is None and result.audio_status.startswith("decode_failed")

    def test_extract_media_reports_a_missing_audio_track(self, monkeypatch):
        fake_probe(monkeypatch, has_audio=False)
        install_fake_capture(monkeypatch)
        result = extract_media(b"x")
        assert result.audio is None and result.audio_status == "no_audio_track"
        assert result.info.has_audio is False

    def test_missing_ffmpeg_is_a_backend_error(self, monkeypatch):
        def broken():
            raise RuntimeError("no binary")

        monkeypatch.setattr(imageio_ffmpeg, "get_ffmpeg_exe", broken)
        with pytest.raises(MediaBackendError, match="no binary"):
            extract_frames(b"x", "clip.mp4")


# ================================================================ B. REAL VIDEO FILES
def brightness(index: int) -> int:
    return 20 + 3 * index


def encode_video(path, seconds=6.0, fps=10, with_audio=True, size=(160, 120)):
    """Create a real MP4 with the bundled ffmpeg. Frame i is solid grey of value brightness(i)."""
    width, height = size
    count = int(round(seconds * fps))
    raw = b"".join(np.full((height, width, 3), brightness(i), np.uint8).tobytes() for i in range(count))
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for codec in ("libx264", "mpeg4"):
        command = [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                   "-r", str(fps), "-i", "pipe:0"]
        if with_audio:
            command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}"]
        command += ["-c:v", codec, "-pix_fmt", "yuv420p"]
        command += ["-c:a", "aac", "-shortest"] if with_audio else ["-an"]
        command += [str(path)]
        done = subprocess.run(command, input=raw, capture_output=True)
        if done.returncode == 0 and path.exists():
            return path.read_bytes()
    pytest.skip("The bundled ffmpeg cannot encode MP4 test videos.")


@pytest.fixture(scope="module")
def video_with_audio(tmp_path_factory):
    return encode_video(tmp_path_factory.mktemp("v1") / "with_audio.mp4", seconds=6.0, with_audio=True)


@pytest.fixture(scope="module")
def video_without_audio(tmp_path_factory):
    return encode_video(tmp_path_factory.mktemp("v2") / "silent_track_free.mp4", seconds=6.0, with_audio=False)


@pytest.fixture(scope="module")
def tiny_video(tmp_path_factory):
    return encode_video(tmp_path_factory.mktemp("v3") / "tiny.mp4", seconds=0.3, with_audio=False)


def wav_bytes(seconds=2.0, sample_rate=16_000):
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    pcm = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


class TestRealVideoFiles:
    def test_eight_evenly_spaced_frames_from_a_real_mp4(self, video_with_audio):
        frames, info = extract_frames(video_with_audio, "with_audio.mp4")
        assert info.frame_count == pytest.approx(60, abs=1)
        assert info.fps == pytest.approx(10.0, abs=0.1)
        assert info.duration_seconds == pytest.approx(6.0, abs=0.3)
        assert (info.width, info.height, info.has_audio) == (160, 120, True)

        assert len(frames) == 8
        assert [f.index for f in frames] == select_frame_indices(info.frame_count, 8)
        # the 8 frames must be spread over the whole 6 s video
        assert frames[0].timestamp_seconds < 1.0 and frames[-1].timestamp_seconds > 5.0
        assert frames[-1].index >= info.frame_count * 0.85 and frames[0].index <= info.frame_count * 0.15
        for frame in frames:
            assert isinstance(frame.image, Image.Image) and frame.image.mode == "RGB" and frame.image.size == (160, 120)
            measured = float(np.asarray(frame.image).mean())
            assert measured == pytest.approx(brightness(frame.index), abs=10), frame.index  # right frame, not just any frame
            assert frame.timestamp_seconds == pytest.approx(frame.index / 10.0, abs=0.11)
        assert [f.timestamp_seconds for f in frames] == sorted(f.timestamp_seconds for f in frames)

    def test_short_video_returns_every_frame(self, tiny_video):
        frames, info = extract_frames(tiny_video, "tiny.mp4")
        assert info.frame_count == pytest.approx(3, abs=1)
        assert 2 <= len(frames) <= 3

    def test_audio_from_a_real_mp4_is_ready_for_the_audio_detector(self, video_with_audio):
        samples = extract_audio(video_with_audio, "with_audio.mp4")
        assert samples.dtype == np.float32 and samples.ndim == 1
        assert samples.size == pytest.approx(4 * 16_000, abs=800)  # first 4 s of a 6 s video
        assert float(np.max(np.abs(samples))) > 0.05
        assert validate_waveform(samples).size == samples.size  # accepted by detector.audio

    def test_audio_start_offset(self, video_with_audio):
        samples = extract_audio(video_with_audio, "with_audio.mp4", start_seconds=5.0)
        assert samples.size == pytest.approx(1 * 16_000, abs=1_600)  # about 1 s left after 5 s

    def test_video_without_audio_still_gives_frames(self, video_without_audio):
        assert extract_audio(video_without_audio, "a.mp4") is None
        result = extract_media(video_without_audio, "a.mp4")
        assert len(result.frames) == 8
        assert result.audio is None and result.audio_status == "no_audio_track"

    def test_extract_media_with_audio(self, video_with_audio):
        result = extract_media(video_with_audio, "a.mp4")
        assert len(result.frames) == 8 and result.audio_status == "ok"
        assert result.audio.dtype == np.float32

    # -- corrupt and unsupported input
    @pytest.mark.parametrize("data, name", [
        (b"", "empty.mp4"),
        (b"this is definitely not a video", "text.mp4"),
        (np.random.default_rng(0).bytes(5000), "random.mp4"),
    ])
    def test_corrupt_files_are_rejected(self, data, name):
        with pytest.raises(VideoInputError):
            extract_frames(data, name)
        with pytest.raises(VideoInputError):
            extract_audio(data, name)

    def test_truncated_mp4_is_rejected(self, video_with_audio):
        with pytest.raises(VideoInputError):
            extract_frames(video_with_audio[:300], "cut.mp4")

    def test_audio_only_file_is_not_accepted_as_video(self):
        with pytest.raises(VideoInputError, match="no video stream"):
            extract_frames(wav_bytes(), "sound.wav")

    # -- limits
    def test_real_video_over_the_duration_limit_is_rejected(self, video_with_audio):
        with pytest.raises(VideoInputError, match="limit"):
            extract_frames(video_with_audio, "a.mp4", limits=replace(LIMITS, max_video_seconds=2.0))

    def test_real_video_over_the_size_limit_is_rejected(self, video_with_audio):
        with pytest.raises(VideoInputError, match="limit"):
            extract_frames(video_with_audio, "a.mp4", limits=replace(LIMITS, max_upload_bytes=1_000))

    def test_real_video_processing_time_limit(self, video_with_audio):
        with pytest.raises(MediaTimeoutError):
            extract_frames(video_with_audio, "a.mp4", limits=MediaLimits(max_processing_seconds=0.0))

    def test_large_real_frames_are_scaled_down(self, video_with_audio):
        frames, _ = extract_frames(video_with_audio, "a.mp4", limits=replace(LIMITS, max_frame_side=80))
        assert frames[0].image.size == (80, 60)

    def test_temp_files_are_removed(self, video_with_audio, monkeypatch, tmp_path):
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        extract_media(video_with_audio, "a.mp4")
        assert list(tmp_path.iterdir()) == []
        with pytest.raises(VideoInputError):
            extract_frames(b"not a video", "a.mp4")
        assert list(tmp_path.iterdir()) == []

    # -- compatibility with the detector modules (no pretrained weights involved)
    def test_frames_are_accepted_by_the_real_image_detector_class(self, video_with_audio, tmp_path):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")
        from detector.config import ImageSettings
        from detector.image import ImageDetector

        config = transformers.ViTConfig(
            image_size=224, patch_size=16, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=64, num_labels=2, id2label={0: "Real", 1: "Fake"}, label2id={"Real": 0, "Fake": 1},
        )
        model = transformers.ViTForImageClassification(config)  # TOY model with random weights
        model.save_pretrained(tmp_path)
        transformers.ViTImageProcessor().save_pretrained(tmp_path)
        settings = ImageSettings(model_id=str(tmp_path), revision="", threshold=0.5, fake_label_override="",
                                 max_pixels=1_000_000, num_threads=1, batch_size=4)
        frames, _ = extract_frames(video_with_audio, "a.mp4")
        predictions = ImageDetector(settings).predict_images([f.image for f in frames])
        assert len(predictions) == len(frames) == 8
        assert all(0.0 <= p.p_fake <= 1.0 for p in predictions)

    def test_audio_is_accepted_by_the_real_audio_detector_class(self, video_with_audio):
        class Spec:
            name, type = INPUT_NAME, "tensor(float)"

        class FakeSession:  # stands in for the ONNX model
            fed = None

            def get_inputs(self):
                return [Spec()]

            def run(self, names, feed):
                FakeSession.fed = feed[INPUT_NAME]
                return [np.array([[3.0, 0.0]], np.float32)]

        samples = extract_audio(video_with_audio, "a.mp4")
        result = AudioDetector(AUDIO, session=FakeSession()).predict_waveform(samples)
        assert FakeSession.fed.shape == (1, 64_000) and FakeSession.fed.dtype == np.float32
        assert result.analysed_seconds == pytest.approx(4.0)
