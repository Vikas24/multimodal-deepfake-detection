"""Tests for detector/image.py.

A. PURE LOGIC       No model at all (label resolution, softmax, image decoding, validation).
B. MOCKED MODEL     A stand-in model returns fixed logits. Checks the maths, label mapping,
                    thresholds, batching and error handling. Needs torch only for tensors.
C. TOY VIT          A tiny ViT with RANDOM weights saved to a temporary folder and loaded through the
                    real from_pretrained path. Tests the loading code, NOT detection quality.
D. REAL PRETRAINED  Downloads dima806/deepfake_vs_real_image_detection. Skipped unless
                    RUN_REAL_MODEL_TESTS=1 (needs internet). It prints what the real model reports and
                    asserts only structure, never that a particular picture is real or fake.
"""
from __future__ import annotations

import io
import math
import os
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from detector.config import IMAGE, ImageSettings
from detector.image import (
    ImageDetector,
    ImageInferenceError,
    ImageInputError,
    ImageModelLoadError,
    load_image,
    resolve_fake_index,
    softmax,
)

REAL_LABELS = {0: "Real", 1: "Fake"}
FAKE_FIRST_LABELS = {0: "Fake", 1: "Real"}


def png_bytes(size=(32, 24), mode="RGB", color=(200, 50, 50)) -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, color if mode == "RGB" else 128).save(buffer, format="PNG")
    return buffer.getvalue()


def rgb(size=(32, 24)) -> Image.Image:
    return Image.new("RGB", size, (10, 120, 200))


def settings_with(**overrides) -> ImageSettings:
    values = dict(threshold=0.5, fake_label_override="", batch_size=4, num_threads=1)
    values.update(overrides)
    return replace(IMAGE, **values)


# ================================================================ A. PURE LOGIC
class TestPureLogic:
    def test_default_settings(self):
        assert IMAGE.model_id == "dima806/deepfake_vs_real_image_detection" or os.getenv("IMAGE_MODEL_ID")

    def test_softmax_sums_to_one_and_is_stable(self):
        result = softmax(np.array([[1000.0, 0.0], [0.0, 0.0], [-5.0, 5.0]]))
        assert np.allclose(result.sum(axis=1), 1.0)
        assert np.isfinite(result).all()
        assert result[1].tolist() == [0.5, 0.5]

    def test_softmax_matches_plain_math(self):
        p = softmax(np.array([[0.2, 1.4]]))[0]
        assert p[1] == pytest.approx(math.exp(1.4) / (math.exp(0.2) + math.exp(1.4)))

    @pytest.mark.parametrize("labels, expected", [(REAL_LABELS, 1), (FAKE_FIRST_LABELS, 0), ({0: "REAL", 1: "FAKE"}, 1),
                                                  ({0: "deepfake", 1: "real"}, 0)])
    def test_fake_index_is_read_from_label_names(self, labels, expected):
        assert resolve_fake_index(labels) == expected

    def test_label_override(self):
        assert resolve_fake_index({0: "class_a", 1: "class_b"}, override="Class_B") == 1

    @pytest.mark.parametrize("labels", [{0: "LABEL_0", 1: "LABEL_1"}, {0: "fake_a", 1: "fake_b"}, {0: "not_fake", 1: "real"},
                                        {0: "a", 1: "b", 2: "c"}, {1: "Real", 2: "Fake"}])
    def test_ambiguous_labels_raise_instead_of_guessing(self, labels):
        with pytest.raises(ImageModelLoadError):
            resolve_fake_index(labels)

    def test_override_that_matches_nothing_raises(self):
        with pytest.raises(ImageModelLoadError, match="IMAGE_FAKE_LABEL"):
            resolve_fake_index(REAL_LABELS, override="synthetic")

    def test_load_image_returns_rgb(self):
        for mode in ("RGB", "L"):
            image = load_image(png_bytes(mode=mode))
            assert image.mode == "RGB" and image.size == (32, 24)

    @pytest.mark.parametrize("data", [b"", b"not an image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 10])
    def test_bad_bytes_raise_input_error(self, data):
        with pytest.raises(ImageInputError):
            load_image(data)

    def test_oversized_image_is_rejected(self):
        with pytest.raises(ImageInputError, match="limit"):
            load_image(png_bytes((100, 100)), settings_with(max_pixels=1000))


# ================================================================ B. MOCKED MODEL
try:
    import torch
except ImportError:  # the pure-logic tests above still run without torch
    torch = None
needs_torch = pytest.mark.skipif(torch is None, reason="torch is not installed")


class _Config:
    def __init__(self, id2label):
        self.id2label = id2label


class FakeOutput:
    def __init__(self, logits):
        self.logits = logits


class FakeModel:
    """Returns the next fixed logits row for every image it is given (cycling), and records batch sizes."""

    def __init__(self, rows=((0.0, 2.0),), id2label=None, error=None, shape_override=None):
        self.config = _Config(id2label or REAL_LABELS)
        self.rows, self.error, self.shape_override = list(rows), error, shape_override
        self.batches, self.eval_called, self._next = [], False, 0

    def eval(self):
        self.eval_called = True
        return self

    def __call__(self, pixel_values):
        if self.error:
            raise self.error
        n = pixel_values.shape[0]
        self.batches.append(n)
        chosen = [self.rows[(self._next + i) % len(self.rows)] for i in range(n)]
        self._next += n
        logits = torch.tensor(chosen, dtype=torch.float32)
        return FakeOutput(logits[:, :1] if self.shape_override == "one_column" else logits)


class FakeProcessor:
    def __init__(self):
        self.seen = []

    def __call__(self, images, return_tensors):
        assert return_tensors == "pt"
        self.seen.append(list(images))
        return {"pixel_values": torch.zeros(len(images), 3, 4, 4)}


def detector(rows=((0.0, 2.0),), id2label=None, **overrides):
    model = FakeModel(rows, id2label)
    processor = FakeProcessor()
    return ImageDetector(settings_with(**overrides), model=model, processor=processor), model, processor


@needs_torch
class TestMockedModel:
    def test_probability_matches_independent_calculation(self):
        d, *_ = detector(rows=((0.0, 2.0),))  # labels: 1 = Fake
        result = d.predict_image(rgb())
        expected = math.exp(2.0) / (math.exp(0.0) + math.exp(2.0))
        assert result.p_fake == pytest.approx(expected)
        assert result.p_real == pytest.approx(1 - expected)
        assert result.predicted_label == "FAKE"

    def test_label_mapping_follows_id2label_both_orders(self):
        high_on_index_0 = ((3.0, 0.0),)
        real_first, *_ = detector(rows=high_on_index_0, id2label=REAL_LABELS)       # index 0 = Real
        fake_first, *_ = detector(rows=high_on_index_0, id2label=FAKE_FIRST_LABELS)  # index 0 = Fake
        assert real_first.predict_image(rgb()).predicted_label == "REAL"
        assert fake_first.predict_image(rgb()).predicted_label == "FAKE"
        assert fake_first.predict_image(rgb()).p_fake > 0.9 > 0.1 > real_first.predict_image(rgb()).p_fake

    def test_threshold_is_applied_to_p_fake(self):
        reference, *_ = detector(rows=((0.0, 0.5),))
        p = reference.predict_image(rgb()).p_fake  # about 0.622, exactly what the detector computes
        below, *_ = detector(rows=((0.0, 0.5),), threshold=p + 0.01)
        at, *_ = detector(rows=((0.0, 0.5),), threshold=p)
        assert below.predict_image(rgb()).predicted_label == "REAL"
        assert at.predict_image(rgb()).predicted_label == "FAKE"

    def test_results_keep_order_and_batches_are_respected(self):
        rows = tuple((0.0, float(i)) for i in range(5))
        d, model, processor = detector(rows=rows, batch_size=2)
        results = d.predict_images([rgb() for _ in range(5)])
        assert model.batches == [2, 2, 1]
        fake = [r.p_fake for r in results]
        assert fake == sorted(fake) and len(results) == 5

    def test_non_rgb_images_are_converted(self):
        d, _, processor = detector()
        d.predict_images([Image.new("L", (8, 8))])
        assert processor.seen[0][0].mode == "RGB"

    def test_to_dict_has_expected_keys(self):
        d, *_ = detector()
        data = d.predict_image(rgb()).to_dict()
        assert set(data) == {"predicted_label", "p_fake", "p_real", "model_name", "threshold"}
        assert data["model_name"] == IMAGE.model_id

    def test_model_is_put_in_eval_mode(self):
        _, model, _ = detector()
        assert model.eval_called

    def test_predict_bytes_decodes_the_file(self):
        d, *_ = detector()
        assert d.predict_bytes(png_bytes(), "x.png").predicted_label in ("FAKE", "REAL")
        with pytest.raises(ImageInputError):
            d.predict_bytes(b"junk", "x.png")

    @pytest.mark.parametrize("bad", [[], ["not an image"], [np.zeros((4, 4, 3))]])
    def test_invalid_inputs(self, bad):
        d, *_ = detector()
        with pytest.raises(ImageInputError):
            d.predict_images(bad)

    def test_inference_errors_are_wrapped(self):
        model = FakeModel(error=RuntimeError("boom"))
        d = ImageDetector(settings_with(), model=model, processor=FakeProcessor())
        with pytest.raises(ImageInferenceError, match="boom"):
            d.predict_image(rgb())

    def test_wrong_output_shape_is_an_error(self):
        model = FakeModel(shape_override="one_column")
        d = ImageDetector(settings_with(), model=model, processor=FakeProcessor())
        with pytest.raises(ImageInferenceError, match="shape"):
            d.predict_image(rgb())

    @pytest.mark.parametrize("rows", [((float("nan"), 0.0),), ((float("inf"), 0.0),)])
    def test_non_finite_logits_are_an_error(self, rows):
        d, *_ = detector(rows=rows)
        with pytest.raises(ImageInferenceError, match="non-finite"):
            d.predict_image(rgb())

    @pytest.mark.parametrize("threshold", [-0.1, 1.5])
    def test_bad_threshold_is_rejected(self, threshold):
        with pytest.raises(ImageModelLoadError):
            ImageDetector(settings_with(threshold=threshold), model=FakeModel(), processor=FakeProcessor())

    def test_ambiguous_model_labels_fail_at_load(self):
        with pytest.raises(ImageModelLoadError):
            ImageDetector(settings_with(), model=FakeModel(id2label={0: "LABEL_0", 1: "LABEL_1"}), processor=FakeProcessor())

    def test_missing_model_gives_a_load_error(self, tmp_path):
        with pytest.raises(ImageModelLoadError, match="Could not load"):
            ImageDetector(settings_with(model_id=str(tmp_path / "does-not-exist")))


# ================================================================ C. TOY VIT (random weights)
try:
    import transformers
except ImportError:
    transformers = None
needs_transformers = pytest.mark.skipif(torch is None or transformers is None, reason="torch/transformers not installed")


@pytest.fixture(scope="module")
def toy_model_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp("toy_vit")
    config = transformers.ViTConfig(
        image_size=224, patch_size=16, hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, num_labels=2, id2label=REAL_LABELS, label2id={"Real": 0, "Fake": 1},
    )
    torch.manual_seed(0)
    transformers.ViTForImageClassification(config).save_pretrained(folder)  # RANDOM weights
    transformers.ViTImageProcessor().save_pretrained(folder)
    return folder


@needs_transformers
class TestToyViT:
    def test_loads_through_from_pretrained_and_runs(self, toy_model_dir):
        d = ImageDetector(settings_with(model_id=str(toy_model_dir)))
        assert d.fake_index == 1
        results = d.predict_images([rgb((64, 48)), rgb((300, 200)), Image.new("L", (50, 50))])
        assert len(results) == 3
        for r in results:
            assert 0.0 <= r.p_fake <= 1.0 and r.p_fake + r.p_real == pytest.approx(1.0)
            assert r.predicted_label in ("FAKE", "REAL")

    def test_is_deterministic(self, toy_model_dir):
        d = ImageDetector(settings_with(model_id=str(toy_model_dir)))
        assert d.predict_image(rgb()).p_fake == d.predict_image(rgb()).p_fake

    def test_batching_does_not_change_results(self, toy_model_dir):
        images = [Image.new("RGB", (40, 40), (i * 40, 30, 90)) for i in range(5)]
        one = ImageDetector(settings_with(model_id=str(toy_model_dir), batch_size=1)).predict_images(images)
        many = ImageDetector(settings_with(model_id=str(toy_model_dir), batch_size=5)).predict_images(images)
        assert [r.p_fake for r in one] == pytest.approx([r.p_fake for r in many], abs=1e-5)


# ================================================================ D. REAL PRETRAINED MODEL (opt-in)
real_model = pytest.mark.skipif(
    os.getenv("RUN_REAL_MODEL_TESTS") != "1",
    reason="Set RUN_REAL_MODEL_TESTS=1 to download and run the real dima806 model (needs internet).",
)


@pytest.fixture(scope="module")
def real_detector():
    return ImageDetector(IMAGE)  # downloads from Hugging Face


@real_model
@needs_transformers
class TestRealPretrainedModel:
    def test_real_labels_are_resolved_from_the_model(self, real_detector):
        labels = real_detector._model.config.id2label
        print(f"\nREAL model id2label: {labels}  -> fake_index={real_detector.fake_index}")
        assert labels[real_detector.fake_index].lower().find("fake") != -1

    def test_real_model_returns_valid_probabilities(self, real_detector):
        rng = np.random.default_rng(0)
        noise = Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8))
        result = real_detector.predict_image(noise)
        print(f"\nREAL model on random noise (not a meaningful test image): {result}")
        assert 0.0 <= result.p_fake <= 1.0 and result.p_fake + result.p_real == pytest.approx(1.0)

    def test_user_supplied_samples(self, real_detector):
        real_path, fake_path = os.getenv("REAL_IMAGE_SAMPLE"), os.getenv("FAKE_IMAGE_SAMPLE")
        if not (real_path and fake_path):
            pytest.skip("Set REAL_IMAGE_SAMPLE and FAKE_IMAGE_SAMPLE to a known real and a known fake image.")
        for label, path in (("real", real_path), ("fake", fake_path)):
            with open(path, "rb") as handle:
                print(f"\nREAL model on your {label} sample {path}: {real_detector.predict_bytes(handle.read())}")
