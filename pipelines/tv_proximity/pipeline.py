"""TV proximity detection pipeline."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from common.alerts import AlertDispatcher, AlertEvent
from common.detector import Detection, Detector, DetectorConfig, YOLODetector
from common.pipeline import BasePipeline, PipelineRunner
from ingest.rtsp_reader import FramePacket, RTSPConfig, ThreadedRTSPReader

logger = logging.getLogger(__name__)

PERSON_CLASS_ID = 0
TV_CLASS_ID = 62


@dataclass(frozen=True)
class TVProximityConfig:
    """Configuration for the TV proximity pipeline."""

    camera: RTSPConfig
    detector: DetectorConfig = field(
        default_factory=lambda: DetectorConfig(
            model_path="yolo11n.pt",
            device=0,
            imgsz=960,
            quantize=16,
            conf_thresh=0.40,
            classes=(PERSON_CLASS_ID, TV_CLASS_ID),
        )
    )
    target_fps: float = 5.0
    tv_width_in: float = 66.0
    min_tv_width_px: float = 120.0
    min_safe_ft: float = 6.0
    hold_seconds: float = 12.0
    grace_seconds: float = 1.5
    debug_shot_path: str | None = "tv_debug.jpg"
    save_audit_shots: bool = False
    audit_dir: str = "debug/audit"
    max_audit_files: int = 200
    alerts: dict[str, Any] = field(default_factory=lambda: {"cooldown_sec": 60.0})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TVProximityConfig:
        camera = RTSPConfig.from_dict(data.get("camera", {}))

        det_data = dict(data.get("detector", {}))
        det_data.setdefault("classes", [PERSON_CLASS_ID, TV_CLASS_ID])
        detector = DetectorConfig.from_dict(det_data)

        pipe = data.get("pipeline", {})
        raw_debug_path = pipe.get("debug_shot_path", "tv_debug.jpg")
        debug_shot_path = str(raw_debug_path) if raw_debug_path else None

        return cls(
            camera=camera,
            detector=detector,
            target_fps=float(pipe.get("target_fps", 5.0)),
            tv_width_in=float(pipe.get("tv_width_in", 66.0)),
            min_tv_width_px=float(pipe.get("min_tv_width_px", 120.0)),
            min_safe_ft=float(pipe.get("min_safe_ft", 6.0)),
            hold_seconds=float(pipe.get("hold_seconds", 12.0)),
            grace_seconds=float(pipe.get("grace_seconds", 1.5)),
            debug_shot_path=debug_shot_path,
            save_audit_shots=bool(pipe.get("save_audit_shots", False)),
            audit_dir=str(pipe.get("audit_dir", "debug/audit")),
            max_audit_files=int(pipe.get("max_audit_files", 200)),
            alerts=dict(data.get("alerts", {"cooldown_sec": 60.0})),
        )


@dataclass(frozen=True)
class TVProximityFrameState:
    """Per-frame evaluation snapshot returned by ``TVProximityPipeline.process_frame``."""

    frame_id: int
    tv_box: Detection | None
    people_count: int
    min_dist_ft: float | None
    close_duration_sec: float
    alert_triggered: bool
    audit_shot_path: str | None = None


def is_person_inside_tv(
    person: Detection,
    tv_box: Detection,
    *,
    min_overlap_ratio: float = 0.80,
    bottom_margin_ratio: float = 0.10,
) -> bool:
    """Return True if ``person`` is likely an actor displayed on the TV screen."""
    if person.area <= 0:
        return False
    inter_x1 = max(person.x1, tv_box.x1)
    inter_y1 = max(person.y1, tv_box.y1)
    inter_x2 = min(person.x2, tv_box.x2)
    inter_y2 = min(person.y2, tv_box.y2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    overlap_ratio = (inter_w * inter_h) / person.area
    max_bottom_y = tv_box.bottom_y + (bottom_margin_ratio * tv_box.height)
    return overlap_ratio >= min_overlap_ratio and person.bottom_y <= max_bottom_y


def estimate_min_distance_ft(
    detections: list[Detection],
    *,
    tv_width_in: float,
    min_tv_width_px: float,
    filter_tv_screen_people: bool = True,
) -> tuple[float | None, Detection | None, list[Detection]]:
    """Estimate minimum person-to-TV distance in feet using the TV width as scale reference.

    Picks the widest detected TV meeting ``min_tv_width_px`` to avoid tiny false positives
    shadowing the actual television, and ignores people rendered inside the TV screen.
    """
    tv_candidates = [
        d for d in detections if d.class_id == TV_CLASS_ID and d.width >= min_tv_width_px
    ]
    tv_box = max(tv_candidates, key=lambda d: d.width) if tv_candidates else None
    people = [d for d in detections if d.class_id == PERSON_CLASS_ID]
    if tv_box is not None and filter_tv_screen_people:
        people = [p for p in people if not is_person_inside_tv(p, tv_box)]

    if tv_box is None or not people:
        return None, tv_box, people

    px_per_inch = tv_box.width / tv_width_in
    if px_per_inch <= 0:
        return None, tv_box, people

    tv_cx, tv_by = tv_box.center_x, tv_box.bottom_y
    min_dist_ft: float | None = None
    for person in people:
        dist_px = math.hypot(person.center_x - tv_cx, person.bottom_y - tv_by)
        dist_ft = dist_px / px_per_inch / 12.0
        min_dist_ft = dist_ft if min_dist_ft is None else min(min_dist_ft, dist_ft)

    return min_dist_ft, tv_box, people


def _default_image_writer(path: str, image: Any) -> bool:
    import cv2

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(path, image))


def _overlay_audit_banner(image: Any, banner_text: str) -> Any:
    """Burn a readable status banner onto BGR numpy frames; no-op for non-array mocks."""
    if not hasattr(image, "shape") or not hasattr(image, "copy"):
        return image
    try:
        import cv2

        out = image.copy()
        height, width = out.shape[:2]
        bar_h = 44
        y1 = max(0, height - bar_h)
        cv2.rectangle(out, (0, y1), (width, height), (0, 0, 0), thickness=-1)
        cv2.putText(
            out,
            banner_text,
            (14, height - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return out
    except Exception:
        logger.debug("Skipping audit banner overlay", exc_info=True)
        return image


def _prune_old_audit_files(audit_dir: Path, max_files: int) -> None:
    if max_files <= 0 or not audit_dir.exists():
        return
    files = sorted(audit_dir.glob("too_close_*.jpg"), key=lambda p: p.stat().st_mtime)
    excess = len(files) - max_files
    for old_file in files[: max(0, excess)]:
        try:
            old_file.unlink()
        except OSError:
            logger.debug("Could not prune old audit file %s", old_file, exc_info=True)


class TVProximityPipeline(BasePipeline):
    """Alerts when a person stays closer than ``min_safe_ft`` to the TV for ``hold_seconds``."""

    name = "tv_proximity"

    def __init__(
        self,
        config: TVProximityConfig,
        *,
        detector: Detector | None = None,
        dispatcher: AlertDispatcher | None = None,
        image_writer: Callable[[str, Any], bool] | None = None,
        now_fn: Callable[[], datetime] = datetime.now,
    ) -> None:
        self._config = config
        self._detector = detector or YOLODetector(config.detector)
        self._dispatcher = dispatcher or AlertDispatcher.from_config(config.alerts)
        self._image_writer = image_writer or _default_image_writer
        self._now_fn = now_fn

        self._close_since: float | None = None
        self._last_close_ts: float | None = None
        self._saved_debug = False
        self._last_result: Any = None

    def on_start(self) -> None:
        self._detector.load()
        if self._config.save_audit_shots:
            audit_dir = Path(self._config.audit_dir)
            audit_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Audit snapshots enabled; saving too-close alerts to %s", audit_dir.resolve())

    def on_stop(self) -> None:
        if (
            not self._saved_debug
            and self._config.debug_shot_path
            and self._last_result is not None
        ):
            annotated = self._last_result.plot()
            if annotated is not None and self._image_writer(self._config.debug_shot_path, annotated):
                logger.info(
                    "Saved fallback calibration frame (no TV detected) to %s",
                    self._config.debug_shot_path,
                )
                self._saved_debug = True

    def process_frame(self, packet: FramePacket) -> TVProximityFrameState:
        result = self._detector.detect(packet.frame)
        self._last_result = result
        min_dist_ft, tv_box, people = estimate_min_distance_ft(
            result.detections,
            tv_width_in=self._config.tv_width_in,
            min_tv_width_px=self._config.min_tv_width_px,
        )

        if tv_box is not None and not self._saved_debug and self._config.debug_shot_path:
            annotated = result.plot()
            if annotated is not None:
                if self._image_writer(self._config.debug_shot_path, annotated):
                    logger.info("Saved calibration frame to %s", self._config.debug_shot_path)
                    self._saved_debug = True

        alert_triggered = False
        audit_shot_path: str | None = None
        close_duration_sec = 0.0

        if min_dist_ft is not None and min_dist_ft < self._config.min_safe_ft:
            if self._close_since is None:
                self._close_since = packet.timestamp
                logger.info(
                    "Person entered close zone (~%.1f ft < %.1f ft); starting %.0fs hold timer",
                    min_dist_ft,
                    self._config.min_safe_ft,
                    self._config.hold_seconds,
                )
            self._last_close_ts = packet.timestamp
            close_duration_sec = max(0.0, packet.timestamp - self._close_since)
            if close_duration_sec >= self._config.hold_seconds:
                event = AlertEvent(
                    pipeline=self.name,
                    event_type="too_close",
                    message=f"Person ~{min_dist_ft:.1f} ft from TV for {close_duration_sec:.0f}s",
                    metadata={
                        "distance_ft": round(min_dist_ft, 2),
                        "min_safe_ft": self._config.min_safe_ft,
                        "hold_seconds": round(close_duration_sec, 2),
                        "people_count": len(people),
                        "tv_width_px": round(tv_box.width, 1) if tv_box else None,
                    },
                )
                alert_triggered = self._dispatcher.emit(event)
                if alert_triggered and self._config.save_audit_shots:
                    audit_shot_path = self._save_audit_snapshot(
                        result=result,
                        min_dist_ft=min_dist_ft,
                        close_duration_sec=close_duration_sec,
                        people_count=len(people),
                        tv_width_px=tv_box.width if tv_box else 0.0,
                    )
        elif self._close_since is not None:
            gap = (
                packet.timestamp - self._last_close_ts
                if self._last_close_ts is not None
                else float("inf")
            )
            if gap > self._config.grace_seconds:
                logger.info("Person moved away from TV; reset hold timer")
                self._close_since = None
                self._last_close_ts = None
            else:
                close_duration_sec = max(0.0, packet.timestamp - self._close_since)

        logger.debug(
            "frame=%d tv_w=%s people=%d min_dist_ft=%s hold=%.1fs",
            packet.frame_id,
            f"{tv_box.width:.0f}px" if tv_box else "none",
            len(people),
            f"{min_dist_ft:.2f}" if min_dist_ft is not None else "n/a",
            close_duration_sec,
        )

        return TVProximityFrameState(
            frame_id=packet.frame_id,
            tv_box=tv_box,
            people_count=len(people),
            min_dist_ft=min_dist_ft,
            close_duration_sec=close_duration_sec,
            alert_triggered=alert_triggered,
            audit_shot_path=audit_shot_path,
        )

    def _save_audit_snapshot(
        self,
        *,
        result: Any,
        min_dist_ft: float,
        close_duration_sec: float,
        people_count: int,
        tv_width_px: float,
    ) -> str | None:
        annotated = result.plot()
        if annotated is None:
            return None
        ts = self._now_fn().strftime("%Y%m%d_%H%M%S")
        audit_dir = Path(self._config.audit_dir)
        out_path = audit_dir / f"too_close_{ts}_{min_dist_ft:.1f}ft.jpg"
        banner = (
            f"AUDIT {ts} | dist={min_dist_ft:.1f}ft (<{self._config.min_safe_ft:.1f}ft) "
            f"| hold={close_duration_sec:.1f}s | people={people_count} | tv_w={tv_width_px:.0f}px"
        )
        stamped = _overlay_audit_banner(annotated, banner)
        if self._image_writer(str(out_path), stamped):
            logger.info("Saved audit snapshot to %s", out_path)
            _prune_old_audit_files(audit_dir, self._config.max_audit_files)
            return str(out_path)
        return None


def build_tv_proximity_runner(config: TVProximityConfig) -> PipelineRunner:
    """Wire up RTSP ingest, detector, alerting, and runner for ``tv_proximity``."""
    reader = ThreadedRTSPReader(config.camera)
    pipeline = TVProximityPipeline(config)
    return PipelineRunner(pipeline=pipeline, reader=reader, target_fps=config.target_fps)
