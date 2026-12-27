"""Tests for pipelines.tv_proximity."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any

from common.alerts import AlertChannel, AlertDispatcher, AlertEvent
from common.detector import Detection, DetectionResult
from ingest.rtsp_reader import FramePacket, RTSPConfig
from pipelines.tv_proximity.__main__ import apply_cli_overrides, parse_args
from pipelines.tv_proximity.pipeline import (
    PERSON_CLASS_ID,
    TV_CLASS_ID,
    TVProximityConfig,
    TVProximityPipeline,
    estimate_min_distance_ft,
    is_person_inside_tv,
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

    def test_brief_detection_flicker_does_not_reset_hold_timer(self) -> None:
        tv = Detection(TV_CLASS_ID, "tv", 0.9, (100, 100, 430, 280))
        close_person = Detection(PERSON_CLASS_ID, "person", 0.9, (215, 200, 315, 460))

        detector = SequenceDetector([
            DetectionResult([tv, close_person]),  # t=0.0 (start hold)
            DetectionResult([tv]),                # t=5.0 -> t=5.5 miss (gap 0.5s <= 1.5s)
            DetectionResult([tv, close_person]),  # t=6.0 (recovered)
            DetectionResult([tv, close_person]),  # t=12.0 (alert triggers!)
        ])
        rec = RecordingChannel()
        now = [0.0]
        dispatcher = AlertDispatcher([rec], cooldown_sec=60.0, clock=lambda: now[0])
        cfg = TVProximityConfig(
            camera=RTSPConfig(url="rtsp://192.168.4.64/ch0"),
            tv_width_in=66.0,
            min_tv_width_px=120.0,
            min_safe_ft=6.0,
            hold_seconds=12.0,
            grace_seconds=1.5,
            debug_shot_path=None,
        )
        pipeline = TVProximityPipeline(cfg, detector=detector, dispatcher=dispatcher)

        timestamps = [0.0, 0.5, 6.0, 12.0]
        states = []
        for idx, ts in enumerate(timestamps, start=1):
            now[0] = ts
            states.append(pipeline.process_frame(FramePacket(frame=None, timestamp=ts, frame_id=idx)))

        self.assertTrue(states[-1].alert_triggered)
        self.assertEqual(len(rec.events), 1)

    def test_audit_snapshot_saved_with_timestamp_when_enabled(self) -> None:
        tv = Detection(TV_CLASS_ID, "tv", 0.9, (100, 100, 430, 280))  # 60 px/ft
        close_person = Detection(PERSON_CLASS_ID, "person", 0.9, (215, 200, 315, 460))  # 3.0 ft

        detector = SequenceDetector([
            DetectionResult([tv, close_person], raw=FakeRawPlot()),
            DetectionResult([tv, close_person], raw=FakeRawPlot()),
        ])
        written: list[tuple[str, Any]] = []
        now = [0.0]
        dispatcher = AlertDispatcher([], cooldown_sec=60.0, clock=lambda: now[0])
        cfg = TVProximityConfig(
            camera=RTSPConfig(url="rtsp://192.168.4.64/ch0"),
            tv_width_in=66.0,
            min_tv_width_px=120.0,
            min_safe_ft=6.0,
            hold_seconds=12.0,
            debug_shot_path=None,
            save_audit_shots=True,
            audit_dir="debug/audit",
        )
        pipeline = TVProximityPipeline(
            cfg,
            detector=detector,
            dispatcher=dispatcher,
            image_writer=lambda path, img: written.append((path, img)) or True,
            now_fn=lambda: datetime(2026, 12, 26, 23, 5, 9),
        )

        now[0] = 0.0
        s1 = pipeline.process_frame(FramePacket(frame=None, timestamp=0.0, frame_id=1))
        now[0] = 12.0
        s2 = pipeline.process_frame(FramePacket(frame=None, timestamp=12.0, frame_id=2))

        self.assertIsNone(s1.audit_shot_path)
        self.assertEqual(s2.audit_shot_path, "debug/audit/too_close_20261226_230509_3.0ft.jpg")
        self.assertEqual(len(written), 1)
        self.assertEqual(written[0][0], "debug/audit/too_close_20261226_230509_3.0ft.jpg")

    def test_debug_log_level_auto_enables_audit_shots(self) -> None:
        base_cfg = TVProximityConfig(
            camera=RTSPConfig(url="rtsp://192.168.4.64/ch0"),
            save_audit_shots=False,
        )
        debug_args = parse_args(["--config", "configs/tv_proximity.toml", "--log-level", "DEBUG"])
        updated = apply_cli_overrides(base_cfg, debug_args)
        self.assertTrue(updated.save_audit_shots)

        info_args = parse_args(["--config", "configs/tv_proximity.toml", "--log-level", "INFO"])
        unchanged = apply_cli_overrides(base_cfg, info_args)
        self.assertFalse(unchanged.save_audit_shots)

    def test_on_screen_actors_are_filtered_out_while_real_people_kept(self) -> None:
        # TV: (310, 130, 670, 430) -> width=360, height=300
        tv = Detection(TV_CLASS_ID, "tv", 0.9, (310, 130, 670, 430))
        # Actor 100% inside TV
        actor_inside = Detection(PERSON_CLASS_ID, "person", 0.85, (380, 160, 560, 410))
        # Actor slightly overshooting bottom bezel by 15px (5% of tv height), ~93% inside TV
        actor_overshoot = Detection(PERSON_CLASS_ID, "person", 0.80, (400, 200, 580, 445))
        # Real person standing in front of TV whose torso overlaps TV (~55%) but feet extend to y=680
        real_person = Detection(PERSON_CLASS_ID, "person", 0.90, (430, 220, 570, 680))

        self.assertTrue(is_person_inside_tv(actor_inside, tv))
        self.assertTrue(is_person_inside_tv(actor_overshoot, tv))
        self.assertFalse(is_person_inside_tv(real_person, tv))

        dist_ft, tv_box, people = estimate_min_distance_ft(
            [tv, actor_inside, actor_overshoot, real_person],
            tv_width_in=66.0,
            min_tv_width_px=120.0,
        )
        self.assertIsNotNone(tv_box)
        self.assertEqual(people, [real_person])
        self.assertIsNotNone(dist_ft)

    def test_on_start_creates_audit_dir_eagerly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit_path = Path(tmp) / "audit_out"
            cfg = TVProximityConfig(
                camera=RTSPConfig(url="rtsp://192.168.4.64/ch0"),
                save_audit_shots=True,
                audit_dir=str(audit_path),
            )
            detector = SequenceDetector([])
            pipeline = TVProximityPipeline(cfg, detector=detector, dispatcher=AlertDispatcher([]))
            self.assertFalse(audit_path.exists())
            pipeline.on_start()
            self.assertTrue(audit_path.is_dir())


if __name__ == "__main__":
    unittest.main()
