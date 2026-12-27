"""Tests for common.pipeline.PipelineRunner."""

from __future__ import annotations

import unittest
from typing import Any

from common.pipeline import BasePipeline, PipelineRunner
from ingest.rtsp_reader import FramePacket, RTSPConfig, ThreadedRTSPReader


class CountingCapture:
    def __init__(self) -> None:
        self._n = 0

    def isOpened(self) -> bool:
        return True

    def read(self) -> tuple[bool, Any]:
        self._n += 1
        return True, f"img-{self._n}"

    def set(self, _prop_id: int, _value: float) -> bool:
        return True

    def release(self) -> None:
        return None


class StopAfterNPipeline(BasePipeline):
    name = "stop_after_n"

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self.started = False
        self.stopped = False
        self.seen: list[int] = []
        self.runner: PipelineRunner | None = None

    def on_start(self) -> None:
        self.started = True

    def process_frame(self, packet: FramePacket) -> None:
        self.seen.append(packet.frame_id)
        if len(self.seen) >= self._limit and self.runner is not None:
            self.runner.stop()

    def on_stop(self) -> None:
        self.stopped = True


class PipelineRunnerTests(unittest.TestCase):
    def test_runner_starts_processes_and_stops_cleanly(self) -> None:
        reader = ThreadedRTSPReader(
            RTSPConfig(url="rtsp://192.168.4.64/ch0"),
            capture_factory=lambda _url: CountingCapture(),
        )
        pipeline = StopAfterNPipeline(limit=3)
        runner = PipelineRunner(pipeline=pipeline, reader=reader, target_fps=100.0)
        pipeline.runner = runner

        runner.run(install_signal_handlers=False)

        self.assertTrue(pipeline.started)
        self.assertTrue(pipeline.stopped)
        self.assertEqual(len(pipeline.seen), 3)
        self.assertEqual(pipeline.seen, sorted(set(pipeline.seen)))

    def test_runner_honors_max_frames(self) -> None:
        reader = ThreadedRTSPReader(
            RTSPConfig(url="rtsp://192.168.4.64/ch0"),
            capture_factory=lambda _url: CountingCapture(),
        )
        pipeline = StopAfterNPipeline(limit=999)
        runner = PipelineRunner(pipeline=pipeline, reader=reader, target_fps=100.0)

        runner.run(install_signal_handlers=False, max_frames=4)

        self.assertEqual(len(pipeline.seen), 4)
        self.assertTrue(pipeline.stopped)


if __name__ == "__main__":
    unittest.main()
