"""Tests for pipelines.room_occupancy."""

from __future__ import annotations

import unittest
from typing import Any

from common.alerts import AlertChannel, AlertDispatcher, AlertEvent
from common.detector import Detection, DetectionResult
from ingest.rtsp_reader import FramePacket, RTSPConfig
from pipelines.room_occupancy.pipeline import (
    PERSON_CLASS_ID,
    RoomOccupancyConfig,
    RoomOccupancyPipeline,
)


class SequenceDetector:
    def __init__(self, counts: list[int]) -> None:
        self._counts = list(counts)

    def load(self) -> None:
        return None

    def detect(self, _frame: Any) -> DetectionResult:
        count = self._counts.pop(0)
        dets = [
            Detection(PERSON_CLASS_ID, "person", 0.9, (0, 0, 100, 200))
            for _ in range(count)
        ]
        return DetectionResult(dets)


class RecordingChannel(AlertChannel):
    def __init__(self) -> None:
        self.events: list[AlertEvent] = []

    def send(self, event: AlertEvent) -> None:
        self.events.append(event)


class RoomOccupancyTests(unittest.TestCase):
    def test_enter_and_leave_debounce(self) -> None:
        detector = SequenceDetector([1, 1, 0, 1, 0, 0])
        rec = RecordingChannel()
        dispatcher = AlertDispatcher([rec])

        cfg = RoomOccupancyConfig(
            camera=RTSPConfig(url="rtsp://192.168.4.64/ch0"),
            room_name="living_room",
            enter_hold_seconds=2.0,
            leave_hold_seconds=10.0,
        )
        pipeline = RoomOccupancyPipeline(cfg, detector=detector, dispatcher=dispatcher)

        timestamps = [0.0, 2.5, 5.0, 8.0, 10.0, 21.0]
        states = [
            pipeline.process_frame(FramePacket(frame=None, timestamp=ts, frame_id=idx))
            for idx, ts in enumerate(timestamps, start=1)
        ]

        self.assertFalse(states[0].occupied)
        self.assertTrue(states[1].occupied)
        self.assertTrue(states[1].state_changed)
        # Brief 0 at t=5.0 does not clear occupancy because person reappears at t=8.0
        self.assertTrue(states[2].occupied)
        self.assertTrue(states[3].occupied)
        # Empty starts at t=10.0; by t=21.0 (>= 10s), room transitions to vacant
        self.assertTrue(states[4].occupied)
        self.assertFalse(states[5].occupied)
        self.assertTrue(states[5].state_changed)
        self.assertEqual([e.event_type for e in rec.events], ["occupied", "vacant"])


if __name__ == "__main__":
    unittest.main()
