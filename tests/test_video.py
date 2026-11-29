"""Tests for detector/video.py.

A. MOCKED LOGIC     Stand-in detectors and hand-made extractions. Checks summaries, label rules, audio
                    status handling and, above all, that visual and audio results are never merged.
B. REAL MP4 FILES   MP4 files are generated with the bundled ffmpeg and decoded for real (OpenCV + ffmpeg).
                    The IMAGE model is a stand-in that scores a frame by its brightness, so the order of
                    frames and scores can be checked. The AUDIO model is the real AudioDetector class
                    fed by a fake ONNX session. No pretrained weights are used in A or B.
C. TOY VIT          Whole pipeline with a tiny ViT with RANDOM weights. Tests plumbing, not detection quality.
D. REAL PRETRAINED  Real dima806 + Tamarillo models. Skipped unless RUN_REAL_MODEL_TESTS=1 (needs internet).
                    Prints what the models report; asserts structure only.
"""
from __future__ import annotations

import os
import subprocess
from dataclasses import fields

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cv2")
imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")

from detector.audio import INPUT_NAME, AudioDetector, AudioInputError, AudioInferenceError  # noqa: E402
from detector.config import AUDIO, VIDEO  # noqa: E402
from detector.image import ImagePrediction  # noqa: E402
from detector.media import ExtractedFrame, MediaExtraction, VideoInfo, VideoInputError  # noqa: E402
import detector.video as video_module  # noqa: E402
from detector.video import (  # noqa: E402
    AudioAnalysis,
    VideoResult,
    analyse_audio,
    analyse_frames,
    analyse_video,
)

IMAGE_THRESHOLD = 0.5


# ---------------------------------------------------------------- stand-ins
def prediction(p_fake: float, threshold: float = IMAGE_THRESHOLD) -> ImagePrediction:
    return ImagePrediction("FAKE" if p_fake >= threshold else "REAL", p_fake, 1 - p_fake, "stand-in-image-model", threshold)


class ScriptedImageDetector:
    """Returns the given P(fake) values, in order."""

    def __init__(self, scores):
        self.scores, self.calls = list(scores), []

    def predict_images(self, images):
        self.calls.append(len(images))
        return [prediction(s) for s in self.scores[: len(images)]]


class BrightnessImageDetector:
    """Stand-in image model: P(fake) = mean pixel value / 255 of each frame."""

    def predict_images(self, images):
        return [prediction(float(np.asarray(image, dtype=np.float64).mean() / 255.0)) for image in images]


class _Spec:
    name, type = INPUT_NAME, "tensor(float)"


class FakeSession:
    def __init__(self, logits=((3.0, 0.0),), error=None):
        self.logits, self.error, self.fed = logits, error, []

    def get_inputs(self):
        return [_Spec()]

    def run(self, names, feed):
        if self.error:
            raise self.error
        self.fed.append(feed[INPUT_NAME])
        return [np.asarray(self.logits, dtype=np.float32)]


def audio_detector(logits=((3.0, 0.0),), error=None):  # logits [fake, real]; (3, 0) means clearly FAKE
    return AudioDetector(AUDIO, session=FakeSession(logits, error))


def tone(seconds=3.0):
    t = np.arange(int(seconds * 16_000)) / 16_000
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def frames_of(n):
    return [ExtractedFrame(Image.new("RGB", (16, 16), (i, i, i)), index=i * 10, timestamp_seconds=i * 0.5) for i in range(n)]


INFO = VideoInfo(duration_seconds=4.0, fps=10.0, frame_count=40, width=16, height=16, has_audio=True)


# ================================================================ A. MOCKED LOGIC
class TestAnalyseFrames:
    def test_summary_statistics(self):
        result = analyse_frames(frames_of(4), ScriptedImageDetector([0.1, 0.2, 0.9, 0.7]))
        assert [f.p_fake for f in result.frames] == [0.1, 0.2, 0.9, 0.7]
        assert result.mean_p_fake == pytest.approx(0.475)
        assert result.max_p_fake == 0.9
        assert result.flagged_frames == 2
        assert result.label == "REAL"  # mean 0.475 < 0.5

    def test_label_follows_mean_against_threshold(self):
        assert analyse_frames(frames_of(3), ScriptedImageDetector([0.6, 0.6, 0.3])).label == "FAKE"
        assert analyse_frames(frames_of(3), ScriptedImageDetector([0.5, 0.5, 0.5])).label == "FAKE"  # equal -> FAKE

    def test_frame_metadata_is_preserved(self):
        result = analyse_frames(frames_of(3), ScriptedImageDetector([0.1, 0.2, 0.3]))
        assert [f.frame_index for f in result.frames] == [0, 10, 20]
        assert [f.timestamp_seconds for f in result.frames] == [0.0, 0.5, 1.0]
        assert result.model_name == "stand-in-image-model" and result.threshold == IMAGE_THRESHOLD

    def test_frame_labels_come_from_the_image_detector(self):
        result = analyse_frames(frames_of(2), ScriptedImageDetector([0.49, 0.5]))
        assert [f.predicted_label for f in result.frames] == ["REAL", "FAKE"]

    def test_detector_returning_wrong_count_is_an_error(self):
        class Short:
            def predict_images(self, images):
                return [prediction(0.5)]

        with pytest.raises(RuntimeError, match="results for 3 frames"):
            analyse_frames(frames_of(3), Short())


class TestAnalyseAudio:
    def test_ok(self):
        result = analyse_audio(tone(), "ok", audio_detector())
        assert result.analysed and result.status == "ok"
        assert result.prediction.predicted_label == "FAKE" and result.prediction.fake_probability > 0.8

    @pytest.mark.parametrize("status", ["no_audio_track", "empty", "decode_failed: broken"])
    def test_statuses_from_media_pass_through(self, status):
        result = analyse_audio(None, status, audio_detector())
        assert result.status == status and result.prediction is None and not result.analysed

    def test_too_short_audio_is_reported_not_raised(self):
        result = analyse_audio(tone(0.4), "ok", audio_detector())
        assert result.prediction is None and result.status.startswith("not_analysed:") and "too short" in result.status

    def test_silent_audio_is_reported_not_raised(self):
        result = analyse_audio(np.zeros(32_000, np.float32), "ok", audio_detector())
        assert result.status.startswith("not_analysed:") and "silent" in result.status

    def test_model_error_is_reported_not_raised(self):
        result = analyse_audio(tone(), "ok", audio_detector(error=RuntimeError("onnx exploded")))
        assert result.status.startswith("error:") and "onnx exploded" in result.status and result.prediction is None

    def test_audio_model_load_failure_is_reported_not_raised(self, monkeypatch):
        from detector.audio import AudioModelLoadError

        def broken():
            raise AudioModelLoadError("no internet")

        monkeypatch.setattr(video_module, "get_audio_detector", broken)
        result = analyse_audio(tone(), "ok", None)
        assert result.status.startswith("error:") and "no internet" in result.status


class TestVisualAndAudioAreNeverMerged:
    @pytest.fixture
    def patched(self, monkeypatch):
        def install(visual_scores, audio_logits):
            extraction = MediaExtraction(frames_of(len(visual_scores)), INFO, tone(), "ok")
            monkeypatch.setattr(video_module, "extract_media", lambda *a, **k: extraction)
            return analyse_video(b"x", "a.mp4", ScriptedImageDetector(visual_scores), audio_detector(audio_logits))

        return install

    def test_result_has_exactly_info_visual_audio(self, patched):
        result = patched([0.9, 0.9], ((0.0, 3.0),))
        assert {f.name for f in fields(VideoResult)} == {"info", "visual", "audio"}
        assert set(result.to_dict()) == {"info", "visual", "audio"}

    def test_visual_fake_and_audio_real_stay_separate(self, patched):
        result = patched([0.95, 0.9, 0.85], ((0.0, 4.0),))  # frames clearly fake, audio clearly real
        assert result.visual.label == "FAKE"
        assert result.audio.prediction.predicted_label == "REAL"

    def test_visual_real_and_audio_fake_stay_separate(self, patched):
        result = patched([0.05, 0.1], ((4.0, 0.0),))
        assert result.visual.label == "REAL"
        assert result.audio.prediction.predicted_label == "FAKE"

    def test_audio_numbers_do_not_depend_on_visual_scores(self, patched):
        a = patched([0.01, 0.02], ((1.0, 0.5),))
        b = patched([0.98, 0.99], ((1.0, 0.5),))
        assert a.audio.prediction.fake_probability == b.audio.prediction.fake_probability
        assert a.visual.mean_p_fake != b.visual.mean_p_fake

    def test_no_audio_leaves_visual_result_intact(self, monkeypatch):
        extraction = MediaExtraction(frames_of(2), INFO, None, "no_audio_track")
        monkeypatch.setattr(video_module, "extract_media", lambda *a, **k: extraction)
        result = analyse_video(b"x", "a.mp4", ScriptedImageDetector([0.2, 0.8]), audio_detector())
        assert result.audio.status == "no_audio_track" and result.audio.prediction is None
        assert result.visual.mean_p_fake == pytest.approx(0.5)

    def test_audio_detector_is_not_even_loaded_without_audio(self, monkeypatch):
        extraction = MediaExtraction(frames_of(1), INFO, None, "no_audio_track")
        monkeypatch.setattr(video_module, "extract_media", lambda *a, **k: extraction)

        def must_not_load():
            raise AssertionError("audio model loaded for a video without audio")

        monkeypatch.setattr(video_module, "get_audio_detector", must_not_load)
        analyse_video(b"x", "a.mp4", ScriptedImageDetector([0.2]))

    def test_image_failure_is_raised_because_no_visual_result_exists(self, monkeypatch):
        extraction = MediaExtraction(frames_of(2), INFO, tone(), "ok")
        monkeypatch.setattr(video_module, "extract_media", lambda *a, **k: extraction)

        class Broken:
            def predict_images(self, images):
                raise RuntimeError("image model down")

        with pytest.raises(RuntimeError, match="image model down"):
            analyse_video(b"x", "a.mp4", Broken(), audio_detector())

    def test_to_dict_is_json_serialisable(self, patched):
        import json

        text = json.dumps(patched([0.3, 0.6], ((0.0, 1.0),)).to_dict())
        assert "fake_probability" in text and "mean_p_fake" in text


# ================================================================ B. REAL MP4 FILES (stand-in models)
def brightness(index):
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
    return encode_video(tmp_path_factory.mktemp("v1") / "with_audio.mp4", with_audio=True)


@pytest.fixture(scope="module")
def video_without_audio(tmp_path_factory):
    return encode_video(tmp_path_factory.mktemp("v2") / "no_audio.mp4", with_audio=False)


class TestRealVideoFiles:
    def test_full_pipeline_with_audio(self, video_with_audio):
        session = FakeSession(((3.0, 0.0),))
        result = analyse_video(video_with_audio, "clip.mp4", BrightnessImageDetector(), AudioDetector(AUDIO, session=session))
        assert len(result.visual.frames) == min(VIDEO.max_frames, 60) == 8
        scores = [f.p_fake for f in result.visual.frames]
        assert scores == sorted(scores) and scores[0] < scores[-1]  # frames brighten through the clip
        indices = [f.frame_index for f in result.visual.frames]
        assert indices == sorted(set(indices))
        times = [f.timestamp_seconds for f in result.visual.frames]
        assert times == sorted(times) and times[-1] < 6.0
        assert result.audio.analysed
        assert session.fed[0].shape == (1, 64_000)  # exactly 4 s at 16 kHz went to the audio model
        assert result.audio.prediction.analysed_seconds == pytest.approx(4.0)
        assert result.info.has_audio and result.info.frame_count == 60

    def test_frame_scores_track_actual_frame_brightness(self, video_with_audio):
        result = analyse_video(video_with_audio, "clip.mp4", BrightnessImageDetector(), audio_detector())
        for frame in result.visual.frames:
            expected = brightness(frame.frame_index) / 255.0
            assert frame.p_fake == pytest.approx(expected, abs=0.05)  # allows for video compression error

    def test_max_frames_argument(self, video_with_audio):
        result = analyse_video(video_with_audio, "clip.mp4", BrightnessImageDetector(), audio_detector(), max_frames=3)
        assert len(result.visual.frames) == 3

    def test_video_without_audio_track(self, video_without_audio):
        result = analyse_video(video_without_audio, "silent.mp4", BrightnessImageDetector(), audio_detector())
        assert result.audio.status == "no_audio_track" and result.audio.prediction is None
        assert len(result.visual.frames) == 8

    @pytest.mark.parametrize("data", [b"", b"this is not a video"])
    def test_bad_files_raise_video_input_error(self, data):
        with pytest.raises(VideoInputError):
            analyse_video(data, "bad.mp4", BrightnessImageDetector(), audio_detector())


# ================================================================ C. TOY VIT (random weights)
class TestToyVitPipeline:
    def test_pipeline_with_randomly_initialised_image_model(self, video_with_audio, tmp_path):
        torch = pytest.importorskip("torch")
        transformers = pytest.importorskip("transformers")
        from dataclasses import replace

        from detector.config import IMAGE
        from detector.image import ImageDetector

        config = transformers.ViTConfig(
            image_size=224, patch_size=16, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=64, num_labels=2, id2label={0: "Real", 1: "Fake"}, label2id={"Real": 0, "Fake": 1},
        )
        torch.manual_seed(0)
        transformers.ViTForImageClassification(config).save_pretrained(tmp_path)  # RANDOM weights
        transformers.ViTImageProcessor().save_pretrained(tmp_path)
        detector = ImageDetector(replace(IMAGE, model_id=str(tmp_path), revision="", num_threads=1))

        result = analyse_video(video_with_audio, "clip.mp4", detector, audio_detector())
        assert len(result.visual.frames) == 8
        assert all(0.0 <= f.p_fake <= 1.0 for f in result.visual.frames)
        assert result.audio.analysed


# ================================================================ D. REAL PRETRAINED MODELS (opt-in)
real_models = pytest.mark.skipif(
    os.getenv("RUN_REAL_MODEL_TESTS") != "1",
    reason="Set RUN_REAL_MODEL_TESTS=1 to download and run the real models (needs internet).",
)


@real_models
class TestRealPretrainedModels:
    def test_real_models_on_a_generated_video(self, video_with_audio):
        result = analyse_video(video_with_audio, "clip.mp4")  # real detectors, downloaded on first use
        print(f"\nREAL visual : {result.visual.label} mean={result.visual.mean_p_fake:.3f} "
              f"flagged={result.visual.flagged_frames}/{len(result.visual.frames)}")
        print(f"REAL audio  : status={result.audio.status} prediction={result.audio.prediction}")
        print("(a synthetic grey video and a sine tone are NOT meaningful deepfake samples)")
        assert len(result.visual.frames) == 8
        assert all(0.0 <= f.p_fake <= 1.0 for f in result.visual.frames)
        assert result.audio.status == "ok"
        p = result.audio.prediction
        assert 0.0 <= p.fake_probability <= 1.0 and p.fake_probability + p.real_probability == pytest.approx(1.0)

    def test_user_supplied_video(self):
        path = os.getenv("REAL_VIDEO_SAMPLE")
        if not path:
            pytest.skip("Set REAL_VIDEO_SAMPLE to the path of a video you want screened.")
        with open(path, "rb") as handle:
            result = analyse_video(handle.read(), os.path.basename(path))
        print(f"\nREAL models on {path}:\n{result.to_dict()}")
