"""The ONLY place where the UI calls the detectors.

These three functions forward to the existing, unchanged detector entry points with the same arguments the
previous front end used. They add no logic: no thresholds, no preprocessing, no post-processing.
"""
from __future__ import annotations

from detector.audio import get_audio_detector
from detector.image import get_image_detector
from detector.video import analyse_video


def run_image(data: bytes, name: str):
    return get_image_detector().predict_bytes(data, name)


def run_audio(data: bytes, name: str):
    return get_audio_detector().predict_bytes(data, name)


def run_video(data: bytes, name: str):
    return analyse_video(data, name)
