"""Debounced room occupancy detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from common.alerts import AlertDispatcher, AlertEvent
from common.detector import Detector, DetectorConfig, YOLODetector
from common.pipeline import BasePipeline, PipelineRunner
from ingest.rtsp_reader import FramePacket, RTSPConfig, ThreadedRTSPReader

PERSON_CLASS_ID = 0


@dataclass(frozen=True)
class RoomOccupancyConfig:
    """Configuration for the room occupancy pipeline."""

    camera: RTSPConfig
    detector: DetectorConfig = field(
        default_factory=lambda: DetectorConfig(
            model_path="yolo11n.pt",
            device=0,
            imgsz=640,
            quantize=16,
            conf_thresh=0.45,
            classes=(PERSON_CLASS_ID,),
        )
    )
    room_name: str = "room"
    target_fps: float = 2.0
    enter_hold_seconds: float = 2.0
    leave_hold_seconds: float = 15.0
    alerts: dict[str, Any] = field(default_factory=lambda: {"cooldown_sec": 0.0})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoomOccupancyConfig:
        camera = RTSPConfig.from_dict(data.get("camera", {}))

        det_data = dict(data.get("detector", {}))
        det_data.setdefault("classes", [PERSON_CLASS_ID])
        detector = DetectorConfig.from_dict(det_data)

        pipe = data.get("pipeline", {})
        return cls(
            camera=camera,
            detector=detector,
            room_name=str(pipe.get("room_name", "room")),
            target_fps=float(pipe.get("target_fps", 2.0)),
            enter_hold_seconds=float(pipe.get("enter_hold_seconds", 2.0)),
            leave_hold_seconds=float(pipe.get("leave_hold_seconds", 15.0)),
            alerts=dict(data.get("alerts", {"cooldown_sec": 0.0})),
        )


@dataclass(frozen=True)
class RoomOccupancyFrameState:
    """Per-frame evaluation snapshot returned by ``RoomOccupancyPipeline.process_frame``."""

    frame_id: int
    people_count: int
    occupied: bool
    state_changed: bool


class RoomOccupancyPipeline(BasePipeline):
    """Tracks room occupancy with separate enter/leave debounce timers."""

    name = "room_occupancy"

    def __init__(
        self,
        config: RoomOccupancyConfig,
        *,
        detector: Detector | None = None,
        dispatcher: AlertDispatcher | None = None,
    ) -> None:
        self._config = config
        self._detector = detector or YOLODetector(config.detector)
        self._dispatcher = dispatcher or AlertDispatcher.from_config(config.alerts)

        self._occupied = False
        self._present_since: float | None = None
        self._empty_since: float | None = None

    @property
    def occupied(self) -> bool:
        return self._occupied

    def on_start(self) -> None:
        self._detector.load()

    def process_frame(self, packet: FramePacket) -> RoomOccupancyFrameState:
        result = self._detector.detect(packet.frame)
        people_count = len(result.by_class(PERSON_CLASS_ID))
        state_changed = False

        if people_count > 0:
            self._empty_since = None
            if not self._occupied:
                if self._present_since is None:
                    self._present_since = packet.timestamp
                if (packet.timestamp - self._present_since) >= self._config.enter_hold_seconds:
                    self._occupied = True
                    state_changed = True
                    self._emit_transition(occupied=True, people_count=people_count)
        else:
            self._present_since = None
            if self._occupied:
                if self._empty_since is None:
                    self._empty_since = packet.timestamp
                if (packet.timestamp - self._empty_since) >= self._config.leave_hold_seconds:
                    self._occupied = False
                    state_changed = True
                    self._emit_transition(occupied=False, people_count=0)

        return RoomOccupancyFrameState(
            frame_id=packet.frame_id,
            people_count=people_count,
            occupied=self._occupied,
            state_changed=state_changed,
        )

    def _emit_transition(self, *, occupied: bool, people_count: int) -> None:
        status = "occupied" if occupied else "vacant"
        self._dispatcher.emit(
            AlertEvent(
                pipeline=self.name,
                event_type=status,
                message=f"Room '{self._config.room_name}' is now {status}",
                metadata={
                    "room": self._config.room_name,
                    "occupied": occupied,
                    "people_count": people_count,
                },
            )
        )


def build_room_occupancy_runner(config: RoomOccupancyConfig) -> PipelineRunner:
    """Wire up RTSP ingest, detector, alerting, and runner for ``room_occupancy``."""
    reader = ThreadedRTSPReader(config.camera)
    pipeline = RoomOccupancyPipeline(config)
    return PipelineRunner(pipeline=pipeline, reader=reader, target_fps=config.target_fps)
