"""The observation contract: one row per (video, frame, track).

Every layer uses this one schema. Bronze fills the detection columns and leaves
the spatial and kinematic ones null; silver fills them in. Null means "not
known", never zero.
"""

import polars as pl

OBSERVATION_SCHEMA: dict[str, pl.DataType] = {
    "video_id": pl.String,
    "scene_id": pl.Int32,
    "frame_id": pl.Int64,
    "timestamp_ms": pl.Float64,
    "track_id": pl.Int64,  # temporary tracker id, not a verified identity
    "segment_id": pl.Int32,  # continuous stretch of the track; null = not part of a trajectory
    "entity_class": pl.String,
    "group_id": pl.String,  # e.g. team; null until classified
    "bbox_x1": pl.Float32,
    "bbox_y1": pl.Float32,
    "bbox_x2": pl.Float32,
    "bbox_y2": pl.Float32,
    "detection_confidence": pl.Float32,
    "image_x": pl.Float32,  # ground-contact point, pixels
    "image_y": pl.Float32,
    "world_x": pl.Float64,  # field plane, world units of the calibration
    "world_y": pl.Float64,
    "world_x_raw": pl.Float64,  # projected position before smoothing
    "world_y_raw": pl.Float64,
    "calibration_id": pl.String,
    "reprojection_error": pl.Float64,
    "position_source": pl.String,
    "velocity": pl.Float64,
    "acceleration": pl.Float64,
    "movement_direction": pl.Float64,
    "quality_flag": pl.String,
}

POSITION_SOURCES = ("observed", "interpolated")
QUALITY_FLAGS = ("ok", "uncalibrated", "unreliable")

_REQUIRED = [
    "video_id", "scene_id", "frame_id", "timestamp_ms", "track_id", "entity_class",
    "position_source", "quality_flag",
]  # fmt: skip
# Interpolated rows have a position but were never seen, so these may be null there.
_DETECTION = [
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "detection_confidence", "image_x", "image_y",
]  # fmt: skip


def empty_row() -> dict:
    return dict.fromkeys(OBSERVATION_SCHEMA)


def validate(df: pl.DataFrame) -> None:
    """Raise ValueError listing every broken rule. Passing means the frame is safe to persist."""
    if dict(df.schema) != OBSERVATION_SCHEMA:
        missing = OBSERVATION_SCHEMA.keys() - set(df.columns)
        extra = set(df.columns) - OBSERVATION_SCHEMA.keys()
        wrong = {
            c: str(df.schema[c])
            for c in df.columns
            if c in OBSERVATION_SCHEMA and df.schema[c] != OBSERVATION_SCHEMA[c]
        }
        raise ValueError(f"schema mismatch: missing={missing} extra={extra} wrong_dtype={wrong}")

    has_world = pl.col("world_x").is_not_null() & pl.col("world_y").is_not_null()
    rules = {
        "null in required column": pl.any_horizontal(pl.col(_REQUIRED).is_null()),
        "observed row without detection fields": (pl.col("position_source") == "observed")
        & pl.any_horizontal(pl.col(_DETECTION).is_null()),
        "interpolated row without world coordinates": (
            pl.col("position_source") == "interpolated"
        )
        & ~has_world,
        "empty or inverted bbox": (pl.col("bbox_x2") <= pl.col("bbox_x1"))
        | (pl.col("bbox_y2") <= pl.col("bbox_y1")),
        "confidence outside [0, 1]": ~pl.col("detection_confidence").is_between(0, 1),
        "unknown position_source": ~pl.col("position_source").is_in(POSITION_SOURCES),
        "unknown quality_flag": ~pl.col("quality_flag").is_in(QUALITY_FLAGS),
        "duplicate (video_id, frame_id, track_id)": pl.struct(
            "video_id", "frame_id", "track_id"
        ).is_duplicated(),
        # A coordinate is only "ok" if it exists and can be traced to a calibration.
        "quality_flag 'ok' without world coordinates": (pl.col("quality_flag") == "ok")
        & ~has_world,
        "world coordinates without calibration_id": has_world
        & pl.col("calibration_id").is_null(),
    }
    counts = df.select(**{name: expr.fill_null(False).sum() for name, expr in rules.items()}).row(
        0, named=True
    )
    problems = [f"{name}: {n} row(s)" for name, n in counts.items() if n]
    if problems:
        raise ValueError("observation validation failed: " + "; ".join(problems))
