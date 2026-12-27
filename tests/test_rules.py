"""Calibration rules: save/load, backwards compatibility, and dashboard switching."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import polars as pl

from motionlens import calibrate, registry, soccer, stages, viewer
from motionlens.annotate import landmark_window_title, save_keyframe
from motionlens.config import Config
from motionlens.dashboard import apply_rules, birds_eye_figure, calibration_path, video_calibration
from motionlens.schema import OBSERVATION_SCHEMA, empty_row

VIDEO_ID = "play"
BOUNDS = [0.0, 0.0, 120.0, 53.33]


def _write_play(root: Path, *, rules: str | None = "american_football") -> tuple[Path, Config]:
    """A tiny calibrated clip: identity homography, two groups, enough frames for gold."""
    fps, n = 30.0, 40
    bronze = root / "bronze" / VIDEO_ID
    bronze.mkdir(parents=True)
    clip = bronze / "clip.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), fps, (120, 54))
    frame = np.zeros((54, 120, 3), np.uint8)
    for _ in range(n):
        writer.write(frame)
    writer.release()
    rows = []
    players = (
        (1, "group_0", 50.0, 20.0, 4.0), (2, "group_0", 52.0, 24.0, 4.0),
        (3, "group_1", 70.0, 30.0, -4.0), (4, "group_1", 72.0, 34.0, -4.0),
    )
    for frame_id in range(n):
        moved = max(frame_id / fps - 1.0, 0.0)
        for track_id, group, x, y, vx in players:
            rows.append(empty_row() | {
                "video_id": VIDEO_ID, "scene_id": 0, "frame_id": frame_id,
                "timestamp_ms": frame_id * 1000.0 / fps, "track_id": track_id,
                "entity_class": "person", "group_id": group,
                "bbox_x1": 0.0, "bbox_y1": 0.0, "bbox_x2": 4.0, "bbox_y2": 8.0,
                "detection_confidence": 0.9, "image_x": x + vx * moved, "image_y": y,
                "position_source": "observed", "quality_flag": "uncalibrated",
            })  # fmt: skip
    pl.DataFrame(rows, schema=OBSERVATION_SCHEMA).write_parquet(bronze / "observations.parquet")
    eye = np.eye(3).ravel().tolist()
    pl.DataFrame(
        [{"frame_id": f, "scene_id": 0, "g": None if f == 0 else eye} for f in range(n)],
        schema={"frame_id": pl.Int64, "scene_id": pl.Int32, "g": pl.List(pl.Float64)},
    ).write_parquet(bronze / "camera_motion.parquet")
    colours = []
    kits = {"group_0": (80.0, 160.0, 140.0), "group_1": (80.0, 90.0, 110.0)}
    for frame_id in range(n):
        for track_id, group, *_ in players:
            lab = kits[group]
            colours.append({"frame_id": frame_id, "track_id": track_id,
                            "l": lab[0], "a": lab[1], "b": lab[2]})  # fmt: skip
    pl.DataFrame(
        colours,
        schema={"frame_id": pl.Int64, "track_id": pl.Int64,
                "l": pl.Float64, "a": pl.Float64, "b": pl.Float64},
    ).write_parquet(bronze / "appearance.parquet")
    (bronze / "run.json").write_text(json.dumps({
        "video": {"video_id": VIDEO_ID, "path": str(clip), "fps": fps, "width": 120, "height": 54,
                  "frame_count": n},
        "config": {"stride": 1, "max_frames": n},
    }))  # fmt: skip
    marks = [[0, 0], [60, 0], [120, 0], [0, 53], [60, 53], [120, 53], [30, 26], [90, 26]]
    cal = {
        "calibration_id": VIDEO_ID, "video_id": VIDEO_ID, "units": "yards",
        "bounds": BOUNDS,
        "keyframes": [
            {"frame_id": 0, "image_points": marks, "world_points": marks},
            {"frame_id": n - 1, "image_points": marks, "world_points": marks},
        ],
    }
    if rules is not None:
        cal["rules"] = rules
    path = calibration_path(root, VIDEO_ID)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cal))
    cfg = Config(out_dir=str(root), teams=0, check_lines=False, contact="bottom", smoother="savgol")
    stages.silver(VIDEO_ID, path, cfg)
    stages.gold(VIDEO_ID, cfg)
    return path, cfg


def test_save_and_load_rules_and_missing_rules_still_load(tmp_path):
    path = tmp_path / "clip.json"
    image = [[0, 0], [100, 0], [100, 50], [0, 50], [50, 25]]
    world = [[0, 0], [10, 0], [10, 5], [0, 5], [5, 2.5]]
    save_keyframe(path, "clip", 0, image, world, bounds=[0, 0, 10, 5], rules="soccer")
    loaded = calibrate.load(path)
    assert loaded["rules"] == "soccer"
    assert registry.for_calibration(loaded) is soccer.implementation

    calibrate.save_rules(path, "american_football")
    assert calibrate.load(path)["rules"] == "american_football"

    bare = json.loads(path.read_text())
    del bare["rules"]
    path.write_text(json.dumps(bare))
    loaded = calibrate.load(path)
    assert "rules" not in loaded
    assert registry.for_calibration(loaded) is registry.DEFAULT


def test_switching_rules_reruns_silver_gold_and_redraws_the_field(tmp_path):
    path, cfg = _write_play(tmp_path)
    gold = tmp_path / "gold" / VIDEO_ID
    assert (gold / "routes.parquet").exists()
    before = birds_eye_figure(calibrate.load(path))
    before_labels = {a.text for a in before.layout.annotations}
    assert {"10", "20", "50"} <= before_labels
    before_marks = viewer.payload(tmp_path, VIDEO_ID, cfg)["markings"]

    apply_rules(tmp_path, VIDEO_ID, "soccer", cfg)

    saved = json.loads(path.read_text())
    assert saved["rules"] == "soccer"
    assert calibrate.load(path)["rules"] == "soccer"
    silver_cal = json.loads((tmp_path / "silver" / VIDEO_ID / "run.json").read_text())["calibration"]
    assert silver_cal["rules"] == "soccer"

    gold_files = {p.stem for p in gold.glob("*.parquet")}
    assert "formation" in gold_files and "separation" in gold_files
    assert "routes" not in gold_files
    formation = pl.read_parquet(gold / "formation.parquet")
    assert "shape" in formation.columns

    after = birds_eye_figure(calibrate.load(path))
    after_labels = {a.text for a in after.layout.annotations}
    assert after_labels != before_labels
    payload = viewer.payload(tmp_path, VIDEO_ID, cfg)
    assert payload["markings"] != before_marks
    assert payload["units"] == "yards"  # bounds stay; markings and zones follow the sport
    assert "penalty_area_low_x" in payload["zones"]
    assert "end_zone_low_x" not in payload["zones"]


def test_apply_rules_seeds_the_calibration_file_from_the_last_silver_run(tmp_path):
    path, cfg = _write_play(tmp_path, rules=None)
    path.unlink()
    assert not path.exists()
    assert "rules" not in video_calibration(tmp_path, VIDEO_ID)

    apply_rules(tmp_path, VIDEO_ID, "soccer", cfg)
    assert path.exists()
    assert calibrate.load(path)["rules"] == "soccer"
    assert calibrate.load(path)["keyframes"]


def test_dashboard_sidebar_lists_rules_from_the_registry(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    _write_play(tmp_path)
    monkeypatch.setattr(sys, "argv", ["dashboard.py", str(tmp_path)])
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "src" / "motionlens" / "dashboard.py"),
        default_timeout=30,
    )
    app.run()
    assert not app.exception
    boxes = {box.label: box for box in app.sidebar.selectbox}
    assert "Video" in boxes and "Rules" in boxes
    assert list(boxes["Rules"].options) == [sport.display_name for sport in registry.list_sports()]

    pitch = next(sport.display_name for sport in registry.list_sports() if sport.key == "soccer")
    boxes["Rules"].select(pitch).run()
    assert not app.exception
    assert calibrate.load(calibration_path(tmp_path, VIDEO_ID))["rules"] == "soccer"
    gold = {p.stem for p in (tmp_path / "gold" / VIDEO_ID).glob("*.parquet")}
    assert "routes" not in gold and "formation" in gold


def test_annotate_help_points_to_the_readme_landmark_tables():
    import subprocess

    result = subprocess.run(
        ["motionlens", "annotate", "--help"],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0
    text = result.stdout.lower()
    assert "landmark table" in text
    assert "rules" in text
    assert "line or circle" in text


def test_landmark_window_title_names_the_active_rules(tmp_path):
    missing = tmp_path / "missing.json"
    assert "README landmark tables" in landmark_window_title(missing)

    path = tmp_path / "clip.json"
    path.write_text(json.dumps({"calibration_id": "clip", "keyframes": []}))
    untitled = landmark_window_title(path)
    assert "README landmark tables" in untitled
    assert untitled.startswith("click landmarks")

    for sport in registry.list_sports():
        path.write_text(json.dumps({"rules": sport.key}))
        title = landmark_window_title(path)
        assert sport.display_name in title
        assert "README landmark tables" in title
