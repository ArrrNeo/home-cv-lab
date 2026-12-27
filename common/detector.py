"""Object detection (YOLO) and monocular depth estimation interfaces."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Detection:
    """Single 2D bounding-box detection in pixel coordinates."""

    class_id: int
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]

    @property
    def x1(self) -> float:
        return self.xyxy[0]

    @property
    def y1(self) -> float:
        return self.xyxy[1]

    @property
    def x2(self) -> float:
        return self.xyxy[2]

    @property
    def y2(self) -> float:
        return self.xyxy[3]

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def bottom_y(self) -> float:
        return self.y2

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass
class DetectionResult:
    """Result returned by a detector for a single frame."""

    detections: list[Detection] = field(default_factory=list)
    raw: Any = None

    def by_class(self, class_id: int) -> list[Detection]:
        return [d for d in self.detections if d.class_id == class_id]

    def plot(self) -> Any:
        """Return an annotated BGR frame when supported by the underlying backend."""
        if self.raw is not None and hasattr(self.raw, "plot"):
            return self.raw.plot()
        return None


@dataclass(frozen=True)
class DetectorConfig:
    """Configuration for YOLO inference."""

    model_path: str = "yolo11n.pt"
    device: int | str = 0
    imgsz: int = 960
    quantize: int | str | None = 16
    conf_thresh: float = 0.40
    classes: tuple[int, ...] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DetectorConfig:
        raw_classes = data.get("classes")
        classes = tuple(int(c) for c in raw_classes) if raw_classes is not None else None
        if "quantize" in data:
            quantize = data["quantize"]
        elif "half" in data:
            quantize = 16 if bool(data["half"]) else None
        else:
            quantize = 16
        return cls(
            model_path=str(data.get("model_path", "yolo11n.pt")),
            device=data.get("device", 0),
            imgsz=int(data.get("imgsz", 960)),
            quantize=quantize,
            conf_thresh=float(data.get("conf_thresh", 0.40)),
            classes=classes,
        )


class Detector(Protocol):
    """Protocol implemented by object detectors."""

    def load(self) -> None: ...
    def detect(self, frame: Any) -> DetectionResult: ...


class DepthEstimator(Protocol):
    """Protocol for optional monocular depth estimators (e.g., Depth Anything V2)."""

    def load(self) -> None: ...
    def estimate_depth_map(self, frame: Any) -> Any: ...


class YOLODetector:
    """Thin wrapper around ``ultralytics.YOLO`` with lazy model loading."""

    def __init__(self, config: DetectorConfig, *, model: Any | None = None) -> None:
        self._config = config
        self._model = model

    @property
    def config(self) -> DetectorConfig:
        return self._config

    def load(self) -> None:
        """Load the YOLO model weights if not already loaded."""
        if self._model is not None:
            return
        from ultralytics import YOLO

        logger.info(
            "Loading YOLO model %s (device=%s, imgsz=%d, quantize=%s)",
            self._config.model_path,
            self._config.device,
            self._config.imgsz,
            self._config.quantize,
        )
        self._model = YOLO(self._config.model_path)

    def detect(self, frame: Any) -> DetectionResult:
        """Run object detection on a single BGR frame."""
        if self._model is None:
            self.load()

        kwargs: dict[str, Any] = {
            "device": self._config.device,
            "imgsz": self._config.imgsz,
            "conf": self._config.conf_thresh,
            "verbose": False,
        }
        if self._config.quantize is not None:
            kwargs["quantize"] = self._config.quantize
        if self._config.classes is not None:
            kwargs["classes"] = list(self._config.classes)

        res = self._model(frame, **kwargs)[0]

        detections: list[Detection] = []
        boxes = getattr(res, "boxes", None)
        names = getattr(res, "names", {}) or {}
        if boxes is not None and len(boxes) > 0:
            xyxy_arr = boxes.xyxy.cpu().numpy()
            cls_arr = boxes.cls.cpu().numpy().astype(int)
            conf_arr = boxes.conf.cpu().numpy()
            for box, cls_id, conf in zip(xyxy_arr, cls_arr, conf_arr):
                cid = int(cls_id)
                label = str(names.get(cid, cid))
                detections.append(
                    Detection(
                        class_id=cid,
                        label=label,
                        confidence=float(conf),
                        xyxy=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    )
                )

        return DetectionResult(detections=detections, raw=res)
