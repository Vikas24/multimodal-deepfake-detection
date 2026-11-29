"""Tests for detector/audio.py, in three clearly separated groups.

A. MOCKED MODEL. A fake ONNX session returns fixed logits. These tests check our code:
   preprocessing, the input sent to the model, temperature calibration, label mapping,
   threshold behaviour, probability validation, error handling, caching.

B. REAL ONNX RUNTIME, TOY GRAPH. Real onnxruntime and real ffmpeg decoding of real WAV
   and MP3 bytes, but the ONNX graph is a tiny hand-built one that outputs fixed logits.
   It is NOT the pretrained model. It proves the plumbing works with a real runtime.

C. REAL PRETRAINED MODEL. Downloads Tamarillo/voice-deepfake-guard-tiny-en and runs it.
   Skipped unless RUN_REAL_MODEL_TESTS=1 (needs internet access to huggingface.co).

None of these tests measure the accuracy of the pretrained model.
"""
from __future__ import annotations

import io
import math
import os
import subprocess
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import detector.audio as audio_module
from detector.audio import (
    INPUT_NAME,
    AudioDetector,
    AudioInferenceError,
    AudioInputError,
    AudioModelLoadError,
    decode_audio,
    get_audio_detector,
    normalize_waveform,
    softmax_with_temperature,
    validate_waveform,
)
from detector.config import AUDIO

TEMPERATURE = 1.9134  # model card
SAMPLE_RATE = 16_000


# ---------------------------------------------------------------- helpers
def expected_fake_probability(logits, temperature=TEMPERATURE) -> float:
    """Independent calculation (plain math) of the documented calibrated P(fake) for logits [fake, real]."""
    fake = math.exp(logits[0] / temperature)
    real = math.exp(logits[1] / temperature)
    return fake / (fake + real)


def make_settings(**overrides):
    values = dict(threshold=0.31, fake_index=0, real_index=1, temperature=TEMPERATURE)
    values.update(overrides)
    return replace(AUDIO, **values)


def noise_clip(seconds=6.0, seed=0):
    return np.random.default_rng(seed).normal(0.0, 0.1, int(seconds * SAMPLE_RATE)).astype(np.float32)


def wav_bytes(seconds=2.0, sample_rate=44_100, channels=2, frequency=440.0, amplitude=0.3):
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    tone = (amplitude * np.sin(2 * np.pi * frequency * t) * 32767).astype("<i2")
    interleaved = np.repeat(tone[:, None], channels, axis=1).reshape(-1)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(interleaved.tobytes())
    return buffer.getvalue()


@pytest.fixture()
def ffmpeg_exe():
    imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
    return imageio_ffmpeg.get_ffmpeg_exe()


def mp3_bytes(ffmpeg_exe, tmp_path, seconds=2.0):
    source = tmp_path / "tone.wav"
    target = tmp_path / "tone.mp3"
    source.write_bytes(wav_bytes(seconds))
    done = subprocess.run(
        [ffmpeg_exe, "-y", "-v", "error", "-i", str(source), "-codec:a", "libmp3lame", str(target)],
        capture_output=True,
    )
    if done.returncode != 0 or not target.exists():
        pytest.skip("This ffmpeg build cannot encode MP3, so no MP3 test file can be created.")
    return target.read_bytes()


class _Spec:
    def __init__(self, name, type_):
        self.name = name
        self.type = type_


class FakeSession:
    """Stands in for onnxruntime.InferenceSession. Returns fixed logits and records what it was sent."""

    def __init__(self, logits=((3.0, 0.0),), error=None, input_name=INPUT_NAME, input_type="tensor(float)"):
        self.logits = logits
        self.error = error
        self.input_name = input_name
        self.input_type = input_type
        self.calls = []

    def get_inputs(self):
        return [_Spec(self.input_name, self.input_type)]

    def run(self, output_names, feed):
        self.calls.append((output_names, feed))
        if self.error is not None:
            raise self.error
        if self.logits is None:
            return []
        return [np.asarray(self.logits, dtype=np.float32)]


def detector_with(logits=((3.0, 0.0),), **settings_overrides):
    session = FakeSession(logits=logits)
    return AudioDetector(make_settings(**settings_overrides), session=session), session


# ================================================================ A. MOCKED MODEL
class TestMockedModel:
    # -- documented constants
    def test_documented_settings(self):
        if os.getenv("AUDIO_THRESHOLD"):
            pytest.skip("AUDIO_THRESHOLD is set in the environment, so the default cannot be checked.")
        assert AUDIO.threshold == 0.31
        assert AUDIO.temperature == 1.9134
        assert (AUDIO.fake_index, AUDIO.real_index) == (0, 1)
        assert AUDIO.sample_rate == 16_000
        assert AUDIO.max_seconds == 4.0

    # -- preprocessing
    def test_normalisation_follows_the_model_card_formula(self):
        clip = noise_clip(2.0, seed=1) * 3.0 + 0.5
        out = normalize_waveform(clip)
        manual = (clip - clip.mean()) / np.sqrt(clip.var() + 1e-7)
        assert out.dtype == np.float32
        np.testing.assert_allclose(out, manual, rtol=1e-4, atol=1e-5)
        assert abs(float(out.mean())) < 1e-4
        assert float(out.var()) == pytest.approx(1.0, abs=1e-3)

    def test_crop_to_four_seconds_and_short_clip_untouched(self):
        assert validate_waveform(noise_clip(6.0), make_settings()).size == 64_000
        assert validate_waveform(noise_clip(2.5), make_settings()).size == 40_000

    def test_session_receives_the_documented_input(self):
        detector, session = detector_with()
        detector.predict_waveform(noise_clip(6.0))
        assert len(session.calls) == 1
        output_names, feed = session.calls[0]
        assert output_names is None
        assert list(feed) == [INPUT_NAME] == ["input_values"]
        tensor = feed[INPUT_NAME]
        assert tensor.dtype == np.float32
        assert tensor.shape == (1, 64_000)
        assert abs(float(tensor.mean())) < 1e-4
        assert float(tensor.var()) == pytest.approx(1.0, abs=1e-3)

    # -- calibration, labels, threshold
    def test_softmax_uses_the_temperature(self):
        calibrated = softmax_with_temperature(np.array([1.0, 0.0]), TEMPERATURE)
        plain = softmax_with_temperature(np.array([1.0, 0.0]), 1.0)
        assert calibrated[0] == pytest.approx(expected_fake_probability([1.0, 0.0]))
        assert calibrated[0] != pytest.approx(plain[0], abs=1e-3)
        assert calibrated.sum() == pytest.approx(1.0)

    def test_prediction_applies_temperature_calibration(self):
        detector, _ = detector_with(logits=((0.0, 0.5),))
        result = detector.predict_waveform(noise_clip(3.0))
        uncalibrated = math.exp(0.0) / (math.exp(0.0) + math.exp(0.5))
        assert result.fake_probability == pytest.approx(expected_fake_probability([0.0, 0.5]))
        assert result.fake_probability != pytest.approx(uncalibrated, abs=1e-2)

    def test_index_0_is_fake_and_index_1_is_real(self):
        fake_detector, _ = detector_with(logits=((3.0, 0.0),))
        real_detector, _ = detector_with(logits=((0.0, 3.0),))
        fake = fake_detector.predict_waveform(noise_clip(3.0))
        real = real_detector.predict_waveform(noise_clip(3.0))
        assert fake.predicted_label == "FAKE" and fake.fake_probability > 0.8
        assert fake.real_probability == pytest.approx(1.0 - fake.fake_probability)
        assert real.predicted_label == "REAL" and real.real_probability > 0.8
        assert real.fake_probability == pytest.approx(expected_fake_probability([0.0, 3.0]))

    def test_threshold_changes_the_label_not_the_probabilities(self):
        logits = ((0.0, 0.5),)  # calibrated P(fake) is about 0.435
        low, _ = detector_with(logits=logits, threshold=0.31)
        high, _ = detector_with(logits=logits, threshold=0.50)
        a = low.predict_waveform(noise_clip(3.0))
        b = high.predict_waveform(noise_clip(3.0))
        assert a.fake_probability == pytest.approx(b.fake_probability)
        assert a.predicted_label == "FAKE" and b.predicted_label == "REAL"
        assert (a.threshold, b.threshold) == (0.31, 0.50)

    def test_threshold_is_inclusive(self):
        p = expected_fake_probability([0.0, 0.5])
        detector, _ = detector_with(logits=((0.0, 0.5),), threshold=p)
        assert detector.predict_waveform(noise_clip(3.0)).predicted_label == "FAKE"

    @pytest.mark.parametrize("threshold", [-0.1, 1.5])
    def test_invalid_threshold_is_rejected(self, threshold):
        with pytest.raises(AudioModelLoadError):
            AudioDetector(make_settings(threshold=threshold), session=FakeSession())

    def test_invalid_label_indices_are_rejected(self):
        with pytest.raises(AudioModelLoadError):
            AudioDetector(make_settings(fake_index=0, real_index=0), session=FakeSession())

    # -- output validation
    @pytest.mark.parametrize("logits", [(0.0, 0.0), (50.0, -50.0), (-30.0, 30.0), (1e-3, 2e-3), (700.0, 0.0)])
    def test_probabilities_are_valid(self, logits):
        detector, _ = detector_with(logits=(logits,))
        result = detector.predict_waveform(noise_clip(3.0))
        assert 0.0 <= result.fake_probability <= 1.0
        assert 0.0 <= result.real_probability <= 1.0
        assert result.fake_probability + result.real_probability == pytest.approx(1.0)
        assert result.predicted_label in {"FAKE", "REAL"}

    def test_prediction_fields(self):
        detector, _ = detector_with()
        result = detector.predict_waveform(noise_clip(6.0))
        data = result.to_dict()
        assert set(data) == {
            "predicted_label", "real_probability", "fake_probability",
            "model_name", "threshold", "analysed_seconds",
        }
        assert data["model_name"] == AUDIO.model_id
        assert data["analysed_seconds"] == pytest.approx(4.0)

    @pytest.mark.parametrize(
        "logits",
        [((float("nan"), 0.0),), ((0.0, float("inf")),), ((1.0, 2.0, 3.0),), ((1.0,),), (1.0, 2.0), (((1.0, 2.0),),), None],
    )
    def test_malformed_model_output_is_an_inference_error(self, logits):
        detector, _ = detector_with(logits=logits)
        with pytest.raises(AudioInferenceError):
            detector.predict_waveform(noise_clip(3.0))

    def test_runtime_failure_is_an_inference_error(self):
        detector = AudioDetector(make_settings(), session=FakeSession(error=RuntimeError("boom")))
        with pytest.raises(AudioInferenceError, match="boom"):
            detector.predict_waveform(noise_clip(3.0))

    # -- invalid audio
    def test_too_short_silent_or_malformed_waveforms_are_rejected(self):
        detector, session = detector_with()
        for bad in (noise_clip(0.5), np.zeros(32_000, np.float32), np.full(32_000, np.nan, np.float32), np.zeros((2, 32_000), np.float32)):
            with pytest.raises(AudioInputError):
                detector.predict_waveform(bad)
        assert session.calls == []  # the model is never run on invalid audio

    # -- model session checks
    def test_wrong_input_name_is_reported_with_the_real_names(self):
        with pytest.raises(AudioModelLoadError, match="'x'"):
            AudioDetector(make_settings(), session=FakeSession(input_name="x"))

    def test_wrong_input_type_is_rejected(self):
        with pytest.raises(AudioModelLoadError):
            AudioDetector(make_settings(), session=FakeSession(input_type="tensor(double)"))

    # -- missing model files
    def test_missing_local_model_file_is_reported(self, tmp_path):
        (tmp_path / "onnx").mkdir()
        (tmp_path / "onnx" / "other.onnx").write_bytes(b"x")
        settings = make_settings(model_id=str(tmp_path), onnx_file="onnx/model_quantized.onnx")
        with pytest.raises(AudioModelLoadError) as error:
            AudioDetector(settings)
        assert "model_quantized.onnx" in str(error.value) and "other.onnx" in str(error.value)

    def test_wrong_filename_on_the_hub_lists_the_real_files(self, monkeypatch):
        hub = pytest.importorskip("huggingface_hub")

        def refuse(**kwargs):
            raise OSError("entry not found")

        monkeypatch.setattr(hub, "hf_hub_download", refuse)
        monkeypatch.setattr(hub.HfApi, "list_repo_files", lambda self, repo_id, revision=None, **kw: ["README.md", "onnx/model.onnx"])
        settings = make_settings(model_id="owner/not-a-local-folder", onnx_file="onnx/model_quantized.onnx")
        with pytest.raises(AudioModelLoadError) as error:
            AudioDetector(settings)
        assert "onnx/model.onnx" in str(error.value) and "AUDIO_ONNX_FILE" in str(error.value)

    def test_download_failure_is_reported(self, monkeypatch):
        hub = pytest.importorskip("huggingface_hub")

        def refuse(**kwargs):
            raise OSError("network unreachable")

        def refuse_listing(self, *args, **kwargs):
            raise OSError("network unreachable")

        monkeypatch.setattr(hub, "hf_hub_download", refuse)
        monkeypatch.setattr(hub.HfApi, "list_repo_files", refuse_listing)
        with pytest.raises(AudioModelLoadError, match="network unreachable"):
            AudioDetector(make_settings(model_id="owner/not-a-local-folder"))

    # -- caching
    def test_detector_is_loaded_once(self, monkeypatch):
        created = []

        class Counting:
            def __init__(self, settings):
                created.append(settings)

        monkeypatch.setattr(audio_module, "AudioDetector", Counting)
        get_audio_detector.cache_clear()
        try:
            assert get_audio_detector() is get_audio_detector()
            assert len(created) == 1
        finally:
            get_audio_detector.cache_clear()


# ================================================================ B. REAL ONNX RUNTIME, TOY GRAPH
def build_toy_onnx(path: Path, logits, input_name=INPUT_NAME):
    """Write a tiny ONNX file that outputs fixed logits for any (batch, samples) input. Not the pretrained model."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    x = helper.make_tensor_value_info(input_name, TensorProto.FLOAT, ["batch", "samples"])
    y = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", len(logits)])
    nodes = [
        helper.make_node("ReduceMean", [input_name], ["mean"], axes=[1], keepdims=1),
        helper.make_node("Mul", ["mean", "zero"], ["zeroed"]),
        helper.make_node("Add", ["zeroed", "bias"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes, "toy_audio_head", [x], [y],
        initializer=[
            numpy_helper.from_array(np.zeros((1,), np.float32), "zero"),
            numpy_helper.from_array(np.array([logits], np.float32), "bias"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


def toy_detector(tmp_path, logits, **overrides):
    pytest.importorskip("onnxruntime")
    build_toy_onnx(tmp_path / "onnx" / "model_quantized.onnx", logits)
    settings = make_settings(model_id=str(tmp_path), onnx_file="onnx/model_quantized.onnx", **overrides)
    return AudioDetector(settings)


class TestRealRuntimeToyGraph:
    def test_stereo_44k_wav_becomes_mono_16k(self, ffmpeg_exe):
        samples = decode_audio(wav_bytes(2.0, sample_rate=44_100, channels=2), "tone.wav", make_settings())
        assert samples.dtype == np.float32 and samples.ndim == 1
        assert abs(samples.size - 2 * SAMPLE_RATE) <= 160
        assert float(np.max(np.abs(samples))) > 0.1

    def test_mp3_is_decoded(self, ffmpeg_exe, tmp_path):
        samples = decode_audio(mp3_bytes(ffmpeg_exe, tmp_path), "tone.mp3", make_settings())
        assert samples.dtype == np.float32 and samples.ndim == 1
        assert abs(samples.size - 2 * SAMPLE_RATE) <= 3_200  # MP3 encoders add a little padding
        assert float(np.max(np.abs(samples))) > 0.1

    def test_only_the_first_four_seconds_are_decoded(self, ffmpeg_exe):
        samples = decode_audio(wav_bytes(6.0), "long.wav", make_settings())
        assert abs(samples.size - 4 * SAMPLE_RATE) <= 160

    def test_wav_and_mp3_end_to_end_label_fake(self, ffmpeg_exe, tmp_path):
        detector = toy_detector(tmp_path, (3.0, 0.0))
        for name, data in (("tone.wav", wav_bytes(2.0)), ("tone.mp3", mp3_bytes(ffmpeg_exe, tmp_path))):
            result = detector.predict_bytes(data, name)
            assert result.predicted_label == "FAKE", name
            assert result.fake_probability == pytest.approx(expected_fake_probability([3.0, 0.0]))
            assert result.analysed_seconds == pytest.approx(2.0, abs=0.25)

    def test_end_to_end_label_real(self, ffmpeg_exe, tmp_path):
        detector = toy_detector(tmp_path, (0.0, 3.0))
        result = detector.predict_bytes(wav_bytes(3.0), "tone.wav")
        assert result.predicted_label == "REAL"
        assert result.real_probability == pytest.approx(1.0 - expected_fake_probability([0.0, 3.0]))

    def test_end_to_end_threshold(self, ffmpeg_exe, tmp_path):
        logits = (0.0, 0.5)
        low = toy_detector(tmp_path / "low", logits, threshold=0.31).predict_bytes(wav_bytes(2.0), "a.wav")
        high = toy_detector(tmp_path / "high", logits, threshold=0.50).predict_bytes(wav_bytes(2.0), "a.wav")
        assert (low.predicted_label, high.predicted_label) == ("FAKE", "REAL")

    @pytest.mark.parametrize(
        "data, name",
        [
            (b"", "empty.wav"),
            (b"this is not audio at all", "garbage.wav"),
            (b"RIFF\x00\x00\x00\x00WAVEfmt ", "truncated.wav"),
            (b"plain text renamed to mp3", "text.mp3"),
        ],
    )
    def test_corrupt_audio_is_rejected(self, ffmpeg_exe, tmp_path, data, name):
        detector = toy_detector(tmp_path, (3.0, 0.0))
        with pytest.raises(AudioInputError):
            detector.predict_bytes(data, name)

    def test_silent_and_too_short_files_are_rejected(self, ffmpeg_exe, tmp_path):
        detector = toy_detector(tmp_path, (3.0, 0.0))
        with pytest.raises(AudioInputError, match="silent"):
            detector.predict_bytes(wav_bytes(2.0, amplitude=0.0), "silent.wav")
        with pytest.raises(AudioInputError, match="too short"):
            detector.predict_bytes(wav_bytes(0.4), "short.wav")

    def test_onnx_with_the_wrong_input_name_is_rejected(self, tmp_path):
        pytest.importorskip("onnxruntime")
        build_toy_onnx(tmp_path / "onnx" / "model_quantized.onnx", (3.0, 0.0), input_name="x")
        settings = make_settings(model_id=str(tmp_path), onnx_file="onnx/model_quantized.onnx")
        with pytest.raises(AudioModelLoadError, match="'x'"):
            AudioDetector(settings)

    def test_onnx_with_three_outputs_is_an_inference_error(self, ffmpeg_exe, tmp_path):
        detector = toy_detector(tmp_path, (1.0, 2.0, 3.0))
        with pytest.raises(AudioInferenceError):
            detector.predict_bytes(wav_bytes(2.0), "tone.wav")

    def test_corrupt_onnx_file_is_a_load_error(self, tmp_path):
        pytest.importorskip("onnxruntime")
        (tmp_path / "onnx").mkdir()
        (tmp_path / "onnx" / "model_quantized.onnx").write_bytes(b"not an onnx model")
        settings = make_settings(model_id=str(tmp_path), onnx_file="onnx/model_quantized.onnx")
        with pytest.raises(AudioModelLoadError):
            AudioDetector(settings)

    def test_session_runs_on_cpu_only(self, tmp_path):
        detector = toy_detector(tmp_path, (3.0, 0.0))
        assert detector._session.get_providers() == ["CPUExecutionProvider"]


# ================================================================ C. REAL PRETRAINED MODEL (opt-in)
real_model = pytest.mark.skipif(
    os.getenv("RUN_REAL_MODEL_TESTS") != "1",
    reason="Set RUN_REAL_MODEL_TESTS=1 to download and run the real Tamarillo model (needs internet).",
)


@pytest.fixture(scope="module")
def real_detector():
    return AudioDetector(AUDIO)  # downloads the real ONNX file from Hugging Face


@real_model
class TestRealPretrainedModel:
    def test_onnx_file_matches_the_model_card(self, real_detector):
        session = real_detector._session
        inputs = [(i.name, i.type, i.shape) for i in session.get_inputs()]
        outputs = [(o.name, o.type, o.shape) for o in session.get_outputs()]
        print(f"\nREAL ONNX inputs : {inputs}\nREAL ONNX outputs: {outputs}\nproviders: {session.get_providers()}")
        assert INPUT_NAME in [name for name, _, _ in inputs]
        assert outputs, "the model has no outputs"
        assert outputs[0][2][-1] == 2, f"first output should have 2 classes, got shape {outputs[0][2]}"

    def test_runs_on_cpu_and_returns_valid_probabilities(self, real_detector):
        assert real_detector._session.get_providers() == ["CPUExecutionProvider"]
        t = np.arange(3 * SAMPLE_RATE) / SAMPLE_RATE
        signal = (0.2 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.random.default_rng(0).normal(size=t.size)).astype(np.float32)
        result = real_detector.predict_waveform(signal)  # a tone is not speech; only validity is asserted
        print(f"\nREAL model on a synthetic tone: {result}")
        assert 0.0 <= result.fake_probability <= 1.0
        assert result.fake_probability + result.real_probability == pytest.approx(1.0)
        assert result.analysed_seconds == pytest.approx(3.0)

    def test_known_real_and_fake_samples_rank_correctly(self, real_detector):
        real_path, fake_path = os.getenv("REAL_AUDIO_SAMPLE"), os.getenv("FAKE_AUDIO_SAMPLE")
        if not (real_path and fake_path):
            pytest.skip("Set REAL_AUDIO_SAMPLE and FAKE_AUDIO_SAMPLE to paths of a known real and a known fake clip.")
        real = real_detector.predict_bytes(Path(real_path).read_bytes(), real_path)
        fake = real_detector.predict_bytes(Path(fake_path).read_bytes(), fake_path)
        print(f"\nknown real -> {real}\nknown fake -> {fake}")
        assert fake.fake_probability > real.fake_probability  # one pair is weak evidence, not an accuracy measure
