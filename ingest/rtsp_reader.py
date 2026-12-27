"""Threaded RTSP reader with latest-frame buffering and exponential reconnect backoff."""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)


class CaptureBackend(Protocol):
    """Minimal protocol matching cv2.VideoCapture for testability."""

    def isOpened(self) -> bool: ...
    def read(self) -> tuple[bool, Any]: ...
    def set(self, prop_id: int, value: float) -> bool: ...
    def release(self) -> None: ...


CaptureFactory = Callable[[str], CaptureBackend]


def redact_rtsp_url(url: str) -> str:
    """Mask userinfo credentials in an RTSP URL before logging."""
    parts = urlsplit(url)
    if "@" not in parts.netloc:
        return url
    _, host_part = parts.netloc.rsplit("@", 1)
    return urlunsplit((parts.scheme, f"***@{host_part}", parts.path, parts.query, parts.fragment))


@dataclass(frozen=True)
class RTSPConfig:
    """Configuration for a single RTSP camera stream."""

    url: str
    transport: str = "tcp"
    reconnect_initial_sec: float = 1.0
    reconnect_max_sec: float = 30.0
    reconnect_backoff_factor: float = 2.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RTSPConfig:
        url = str(data.get("url", "")).strip()
        if not url:
            raise ValueError("camera.url must be a non-empty string")
        return cls(
            url=url,
            transport=str(data.get("transport", "tcp")),
            reconnect_initial_sec=float(data.get("reconnect_initial_sec", 1.0)),
            reconnect_max_sec=float(data.get("reconnect_max_sec", 30.0)),
            reconnect_backoff_factor=float(data.get("reconnect_backoff_factor", 2.0)),
        )


@dataclass(frozen=True)
class FramePacket:
    """A single decoded video frame with monotonic capture timestamp and sequence ID."""

    frame: Any
    timestamp: float
    frame_id: int


@dataclass(frozen=True)
class RTSPStats:
    """Snapshot of reader health and throughput counters."""

    connected: bool
    frames_read: int
    reconnects: int
    last_frame_timestamp: float | None


def _default_capture_factory(transport: str) -> CaptureFactory:
    def _create(url: str) -> CaptureBackend:
        import cv2

        if transport and "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{transport}"
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    return _create


class ThreadedRTSPReader:
    """Continuously drains an RTSP stream on a background thread and exposes only the latest frame.

    Draining continuously prevents FFmpeg/OpenCV frame queue buildup so downstream CV
    pipelines always run inference on the freshest frame available.
    """

    def __init__(
        self,
        config: RTSPConfig,
        *,
        capture_factory: CaptureFactory | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._safe_url = redact_rtsp_url(config.url)
        self._capture_factory = capture_factory or _default_capture_factory(config.transport)
        self._clock = clock

        self._cond = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest: FramePacket | None = None
        self._connected = False
        self._frames_read = 0
        self._reconnects = 0

    @property
    def config(self) -> RTSPConfig:
        return self._config

    @property
    def is_connected(self) -> bool:
        with self._cond:
            return self._connected

    @property
    def stats(self) -> RTSPStats:
        with self._cond:
            return RTSPStats(
                connected=self._connected,
                frames_read=self._frames_read,
                reconnects=self._reconnects,
                last_frame_timestamp=self._latest.timestamp if self._latest else None,
            )

    def start(self) -> None:
        """Start the background capture thread (idempotent)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"rtsp-reader-{self._safe_url}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Signal the capture thread to stop and wait for clean teardown."""
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def __enter__(self) -> ThreadedRTSPReader:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    def get_latest(self, last_frame_id: int = -1, timeout: float = 1.0) -> FramePacket | None:
        """Return the latest frame newer than ``last_frame_id``, waiting up to ``timeout`` seconds."""
        deadline = self._clock() + max(0.0, timeout)
        with self._cond:
            while not self._stop_event.is_set():
                if self._latest is not None and self._latest.frame_id > last_frame_id:
                    return self._latest
                remaining = deadline - self._clock()
                if remaining <= 0:
                    return None
                self._cond.wait(timeout=remaining)
            return None

    def _run_loop(self) -> None:
        backoff = max(0.05, self._config.reconnect_initial_sec)
        max_backoff = max(backoff, self._config.reconnect_max_sec)
        factor = max(1.0, self._config.reconnect_backoff_factor)
        cap: CaptureBackend | None = None

        try:
            while not self._stop_event.is_set():
                if cap is None:
                    logger.info("Connecting to RTSP stream %s", self._safe_url)
                    try:
                        cap = self._capture_factory(self._config.url)
                    except Exception:
                        logger.exception("Failed creating capture for %s", self._safe_url)
                        cap = None

                    if cap is None or not cap.isOpened():
                        self._mark_disconnected()
                        if cap is not None:
                            self._safe_release(cap)
                            cap = None
                        self._wait_backoff(backoff)
                        backoff = min(max_backoff, backoff * factor)
                        continue

                    with self._cond:
                        self._connected = True
                    backoff = max(0.05, self._config.reconnect_initial_sec)
                    logger.info("Connected to RTSP stream %s", self._safe_url)

                try:
                    ok, frame = cap.read()
                except Exception:
                    logger.exception("Error reading frame from %s", self._safe_url)
                    ok, frame = False, None

                if not ok or frame is None:
                    logger.warning(
                        "Lost RTSP stream %s; reconnecting in %.1fs",
                        self._safe_url,
                        backoff,
                    )
                    self._safe_release(cap)
                    cap = None
                    self._mark_disconnected()
                    self._wait_backoff(backoff)
                    backoff = min(max_backoff, backoff * factor)
                    continue

                now = self._clock()
                with self._cond:
                    self._frames_read += 1
                    self._latest = FramePacket(
                        frame=frame,
                        timestamp=now,
                        frame_id=self._frames_read,
                    )
                    self._cond.notify_all()
        finally:
            if cap is not None:
                self._safe_release(cap)
            with self._cond:
                self._connected = False
                self._cond.notify_all()

    def _mark_disconnected(self) -> None:
        with self._cond:
            self._connected = False
            self._reconnects += 1

    def _wait_backoff(self, seconds: float) -> None:
        self._stop_event.wait(timeout=seconds)

    @staticmethod
    def _safe_release(cap: CaptureBackend) -> None:
        try:
            cap.release()
        except Exception:
            logger.debug("Exception while releasing capture", exc_info=True)
