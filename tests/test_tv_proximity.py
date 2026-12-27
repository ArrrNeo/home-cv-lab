"""Tests for pipelines.tv_proximity."""

from __future__ import annotations

import unittest
from typing import Any

from common.alerts import AlertChannel, AlertDispatcher, AlertEvent
from common.detector import Detection, DetectionResult
from ingest.rtsp_reader import FramePacket, RTSPConfig
from pipelines.tv_proximity.pipeline import (
    PERSON_CLASS_ID,
    TV_CLASS_ID,
    TVProximityConfig,
    TVProximityPipeline,
    estimate_min_distance_ft,
)


class SequenceDetector:
    def __init__(self, results: list[DetectionResult]) -> None:
        self._results = list(results)
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def detect(self, _frame: Any) -> DetectionResult:
        return self._results.pop(0)


class RecordingChannel(AlertChannel):
    def __init__(self) -> None:
        self.events: list[AlertEvent] = []

    def send(self, event: AlertEvent) -> None:
        self.events.append(event)


class FakeRawPlot:
    def plot(self) -> str:
        return "annotated-image"


class TVProximityTests(unittest.TestCase):
    def test_estimate_distance_picks_widest_valid_tv(self) -> None:
        # Real TV: width=330px -> 330/66 = 5 px/in -> 60 px/ft
        # Tiny false-positive TV: width=80px (below 120px)
        # Person bottom center is 240px away -> 4.0 ft
        detections = [
            Detection(TV_CLASS_ID, "tv", 0.9, (0, 0, 80, 50)),
            Detection(TV_CLASS_ID, "tv", 0.85, (100, 100, 430, 280)),  # cx=265, by=280, w=330
            Detection(PERSON_CLASS_ID, "person", 0.9, (215, 200, 315, 520)),  # cx=265, by=520
        ]
        dist_ft, tv_box, people = estimate_min_distance_ft(
            detections,
            tv_width_in=66.0,
            min_tv_width_px=120.0,
        )
        self.assertIsNotNone(tv_box)
        self.assertEqual(tv_box.width, 330.0)
        self.assertEqual(len(people), 1)
        self.assertAlmostEqual(dist_ft, 4.0, places=4)

    def test_hold_timer_resets_when_person_moves_away_and_alerts_after_hold(self) -> None:
        tv = Detection(TV_CLASS_ID, "tv", 0.9, (100, 100, 430, 280))  # 60 px/ft
        close_person = Detection(PERSON_CLASS_ID, "person", 0.9, (215, 200, 315, 460))  # 3.0 ft
        far_person = Detection(PERSON_CLASS_ID, "person", 0.9, (215, 200, 315, 760))    # 8.0 ft

        detector = SequenceDetector([
            DetectionResult([tv, close_person], raw=FakeRawPlot()),  # t=0.0 (start hold, saves debug)
            DetectionResult([tv, close_person]),                     # t=8.0 (still < 12s)
            DetectionResult([tv, far_person]),                       # t=10.0 (resets hold)
            DetectionResult([tv, close_person]),                     # t=20.0 (restarts hold)
            DetectionResult([tv, close_person]),                     # t=32.0 (12s elapsed -> alert!)
        ])

        rec = RecordingChannel()
        now = [0.0]
        dispatcher = AlertDispatcher([rec], cooldown_sec=60.0, clock=lambda: now[0])
        written: list[tuple[str, Any]] = []

        cfg = TVProximityConfig(
            camera=RTSPConfig(url="rtsp://192.168.4.64/ch0"),
            tv_width_in=66.0,
            min_tv_width_px=120.0,
            min_safe_ft=6.0,
            hold_seconds=12.0,
            debug_shot_path="tv_debug.jpg",
        )
        pipeline = TVProximityPipeline(
            cfg,
            detector=detector,
            dispatcher=dispatcher,
            image_writer=lambda path, img: written.append((path, img)) or True,
        )
        pipeline.on_start()
        self.assertTrue(detector.loaded)

        timestamps = [0.0, 8.0, 10.0, 20.0, 32.0]
        states = []
        for idx, ts in enumerate(timestamps, start=1):
            now[0] = ts
            states.append(pipeline.process_frame(FramePacket(frame=None, timestamp=ts, frame_id=idx)))

        self.assertEqual(len(written), 1)
        self.assertEqual(written[0], ("tv_debug.jpg", "annotated-image"))
        self.assertFalse(states[0].alert_triggered)
        self.assertFalse(states[1].alert_triggered)
        self.assertEqual(states[2].close_duration_sec, 0.0)
        self.assertFalse(states[3].alert_triggered)
        self.assertTrue(states[4].alert_triggered)
        self.assertEqual(len(rec.events), 1)
        self.assertEqual(rec.events[0].event_type, "too_close")

    def test_fallback_debug_shot_saved_on_stop_when_no_tv_detected(self) -> None:
        detector = SequenceDetector([DetectionResult([], raw=FakeRawPlot())])
        written: list[tuple[str, Any]] = []
        cfg = TVProximityConfig(
            camera=RTSPConfig(url="rtsp://192.168.4.64/ch0"),
            debug_shot_path="tv_debug_night.jpg",
        )
        pipeline = TVProximityPipeline(
            cfg,
            detector=detector,
            dispatcher=AlertDispatcher([]),
            image_writer=lambda path, img: written.append((path, img)) or True,
        )
        pipeline.process_frame(FramePacket(frame=None, timestamp=0.0, frame_id=1))
        self.assertEqual(written, [])
        pipeline.on_stop()
        self.assertEqual(written, [("tv_debug_night.jpg", "annotated-image")])


if __name__ == "__main__":
    unittest.main()
