"""Base pipeline contract and paced RTSP execution loop."""

from __future__ import annotations

import logging
import signal
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Callable

from ingest.rtsp_reader import FramePacket, ThreadedRTSPReader

logger = logging.getLogger(__name__)


def configure_logging(level: str = "INFO") -> None:
    """Configure consistent console/journald logging for CLI entrypoints."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


class BasePipeline(ABC):
    """Interface implemented by every camera CV pipeline."""

    name: str = "base"

    def on_start(self) -> None:
        """Optional hook called before the main frame loop starts (e.g., load models)."""

    @abstractmethod
    def process_frame(self, packet: FramePacket) -> Any:
        """Process a single decoded frame packet."""

    def on_stop(self) -> None:
        """Optional hook called after the main loop exits."""


class PipelineRunner:
    """Drives a ``BasePipeline`` from a ``ThreadedRTSPReader`` at a target check rate."""

    def __init__(
        self,
        pipeline: BasePipeline,
        reader: ThreadedRTSPReader,
        *,
        target_fps: float = 5.0,
        frame_wait_timeout: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if target_fps <= 0:
            raise ValueError("target_fps must be > 0")
        self._pipeline = pipeline
        self._reader = reader
        self._interval = 1.0 / target_fps
        self._frame_wait_timeout = frame_wait_timeout
        self._clock = clock
        self._stop_event = threading.Event()

    def stop(self) -> None:
        """Request graceful loop shutdown."""
        self._stop_event.set()

    def run(
        self,
        *,
        install_signal_handlers: bool = True,
        max_frames: int | None = None,
    ) -> None:
        """Start ingest, run the paced pipeline loop until stopped, and clean up."""
        previous_handlers: dict[int, Any] = {}
        if install_signal_handlers and threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handle_signal)

        logger.info("Starting pipeline '%s' (interval=%.3fs)", self._pipeline.name, self._interval)
        self._pipeline.on_start()
        self._reader.start()

        last_frame_id = -1
        processed_frames = 0
        try:
            while not self._stop_event.is_set():
                loop_start = self._clock()
                packet = self._reader.get_latest(
                    last_frame_id=last_frame_id,
                    timeout=self._frame_wait_timeout,
                )
                if packet is not None:
                    last_frame_id = packet.frame_id
                    try:
                        self._pipeline.process_frame(packet)
                    except Exception:
                        logger.exception(
                            "Unhandled error in pipeline '%s' on frame %d",
                            self._pipeline.name,
                            packet.frame_id,
                        )
                    processed_frames += 1
                    if max_frames is not None and processed_frames >= max_frames:
                        break

                elapsed = self._clock() - loop_start
                sleep_time = self._interval - elapsed
                if sleep_time > 0:
                    self._stop_event.wait(timeout=sleep_time)
        finally:
            self._reader.stop()
            self._pipeline.on_stop()
            for sig, handler in previous_handlers.items():
                signal.signal(sig, handler)
            logger.info("Stopped pipeline '%s'", self._pipeline.name)

    def _handle_signal(self, signum: int, _frame: Any) -> None:
        logger.info("Received signal %d; stopping pipeline '%s'", signum, self._pipeline.name)
        self.stop()
