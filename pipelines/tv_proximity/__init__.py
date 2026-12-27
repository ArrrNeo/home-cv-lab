"""TV proximity monitoring pipeline."""

from pipelines.tv_proximity.pipeline import (
    PERSON_CLASS_ID,
    TV_CLASS_ID,
    TVProximityConfig,
    TVProximityFrameState,
    TVProximityPipeline,
    build_tv_proximity_runner,
    estimate_min_distance_ft,
    is_person_inside_tv,
)

__all__ = [
    "PERSON_CLASS_ID",
    "TV_CLASS_ID",
    "TVProximityConfig",
    "TVProximityFrameState",
    "TVProximityPipeline",
    "build_tv_proximity_runner",
    "estimate_min_distance_ft",
    "is_person_inside_tv",
]
