import cv2
import numpy as np
import polars as pl
import pytest

from motionlens.config import load
from motionlens.ingest import frames, probe
from motionlens.schema import OBSERVATION_SCHEMA, empty_row, validate


def _df(*overrides: dict) -> pl.DataFrame:
    base = empty_row() | {
        "video_id": "clip", "scene_id": 0, "frame_id": 0, "timestamp_ms": 0.0, "track_id": 1,
        "entity_class": "person", "bbox_x1": 10, "bbox_y1": 10, "bbox_x2": 20, "bbox_y2": 40,
        "detection_confidence": 0.9, "image_x": 15, "image_y": 40,
        "position_source": "observed", "quality_flag": "uncalibrated",
    }  # fmt: skip
    return pl.DataFrame([base | o for o in overrides or ({},)], schema=OBSERVATION_SCHEMA)


def test_valid_and_empty_frames_pass():
    validate(_df())
    validate(pl.DataFrame([], schema=OBSERVATION_SCHEMA))


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"bbox_x2": 5}, "inverted bbox"),
        ({"detection_confidence": 1.5}, "confidence"),
        ({"track_id": None}, "null in required"),
        ({"position_source": "guessed"}, "position_source"),
        ({"quality_flag": "ok"}, "without world coordinates"),
        ({"world_x": 1.0, "world_y": 2.0}, "without calibration_id"),
    ],
)
def test_broken_rows_are_rejected(override, message):
    with pytest.raises(ValueError, match=message):
        validate(_df(override))


def test_duplicate_track_in_a_frame_is_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        validate(_df({}, {}))


def test_schema_drift_is_rejected():
    with pytest.raises(ValueError, match="schema mismatch"):
        validate(_df().drop("world_x"))


def test_config_rejects_unknown_keys(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("strid: 2\n")
    with pytest.raises(TypeError):
        load(path)


def test_frame_sampling_keeps_source_frame_ids(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    for _ in range(10):
        writer.write(np.zeros((48, 64, 3), np.uint8))
    writer.release()

    meta = probe(path)
    assert (meta.video_id, meta.width, meta.height, meta.fps) == ("clip", 64, 48, 10.0)
    sampled = [(fid, ts) for fid, ts, _ in frames(path, stride=3)]
    assert sampled == [(0, 0.0), (3, 300.0), (6, 600.0), (9, 900.0)]
    assert len(list(frames(path, stride=1, max_frames=4))) == 4
