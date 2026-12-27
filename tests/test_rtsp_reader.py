"""Tests for ingest.rtsp_reader."""

from __future__ import annotations

import time
import unittest
from typing import Any

from ingest.rtsp_reader import RTSPConfig, ThreadedRTSPReader, redact_rtsp_url


class FakeCapture:
    def __init__(self, frames: list[tuple[bool, Any]], *, opened: bool = True) -> None:
        self._frames = list(frames)
        self._opened = opened
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, Any]:
        if self._frames:
            return self._frames.pop(0)
        time.sleep(0.01)
        return False, None

    def set(self, _prop_id: int, _value: float) -> bool:
        return True

    def release(self) -> None:
        self.released = True


class RTSPReaderTests(unittest.TestCase):
    def test_redact_rtsp_url_masks_credentials(self) -> None:
        self.assertEqual(
            redact_rtsp_url("rtsp://thingino:secret@192.168.4.64:554/ch0"),
            "rtsp://***@192.168.4.64:554/ch0",
        )
        self.assertEqual(
            redact_rtsp_url("rtsp://192.168.4.64/ch0"),
            "rtsp://192.168.4.64/ch0",
        )

    def test_reader_buffers_latest_frame_and_reconnects(self) -> None:
        captures = [
            FakeCapture([(True, "frame-1"), (False, None)]),
            FakeCapture([(True, "frame-2"), (True, "frame-3")]),
        ]
        created: list[FakeCapture] = []

        def factory(_url: str) -> FakeCapture:
            cap = captures.pop(0) if captures else FakeCapture([], opened=False)
            created.append(cap)
            return cap

        cfg = RTSPConfig(
            url="rtsp://user:pass@192.168.4.64/ch0",
            reconnect_initial_sec=0.05,
            reconnect_max_sec=0.1,
        )

        with ThreadedRTSPReader(cfg, capture_factory=factory) as reader:
            pkt = reader.get_latest(last_frame_id=-1, timeout=1.0)
            self.assertIsNotNone(pkt)

            deadline = time.monotonic() + 2.0
            latest = pkt
            while time.monotonic() < deadline:
                nxt = reader.get_latest(last_frame_id=latest.frame_id, timeout=0.1)
                if nxt is not None:
                    latest = nxt
                    if latest.frame == "frame-3":
                        break

            self.assertEqual(latest.frame, "frame-3")
            stats = reader.stats
            self.assertGreaterEqual(stats.reconnects, 1)
            self.assertGreaterEqual(stats.frames_read, 3)

        self.assertTrue(all(cap.released for cap in created))


if __name__ == "__main__":
    unittest.main()
