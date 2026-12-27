"""Tests for common.detector."""

from __future__ import annotations

import unittest
from typing import Any

from common.detector import DetectorConfig, YOLODetector


class DummyResult:
    boxes = None
    names = {}


class RecordingModel:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, _frame: Any, **kwargs: Any) -> list[DummyResult]:
        self.calls.append(kwargs)
        return [DummyResult()]


class DetectorTests(unittest.TestCase):
    def test_detector_passes_quantize_instead_of_deprecated_half(self) -> None:
        model = RecordingModel()
        cfg = DetectorConfig.from_dict({"quantize": 16, "classes": [0, 62]})
        detector = YOLODetector(cfg, model=model)
        detector.detect(frame="dummy")

        self.assertEqual(len(model.calls), 1)
        self.assertEqual(model.calls[0]["quantize"], 16)
        self.assertNotIn("half", model.calls[0])

    def test_detector_config_legacy_half_maps_to_quantize(self) -> None:
        self.assertEqual(DetectorConfig.from_dict({"half": True}).quantize, 16)
        self.assertIsNone(DetectorConfig.from_dict({"half": False}).quantize)


if __name__ == "__main__":
    unittest.main()
