"""End to end on the synthetic clip: every stage, checked against known ground truth."""

import json

import numpy as np
import polars as pl
import pytest

from motionlens import stages, track
from motionlens.analytics import trusted
from motionlens.annotate import save_keyframe
from motionlens.config import Config
from motionlens.schema import validate
from motionlens.synthetic import DROPPED_FRAMES, DROPPED_TRACK, make_demo

FPS = 30.0


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    video, calibration, detect, truth = make_demo(root, size=(960, 540), n_frames=120, fps=FPS)
    cfg = Config(out_dir=str(root), domain="football")
    track.run(video, cfg, detect)
    stages.silver("demo", calibration, cfg)
    stages.gold("demo", cfg)
    silver = pl.read_parquet(root / "silver" / "demo" / "observations.parquet")
    return root, silver, truth, cfg


def _error(df, truth, x="world_x", y="world_y"):
    expected = truth[df["frame_id"].to_numpy(), df["track_id"].to_numpy() - 1]
    return np.linalg.norm(df.select(x, y).to_numpy() - expected, axis=1)


def test_panning_camera_positions_match_ground_truth(demo):
    _, silver, truth, _ = demo
    validate(silver)
    ok = trusted(silver)
    assert ok.height > 0.95 * silver.height
    raw = _error(ok.filter(pl.col("position_source") == "observed"), truth,
                 "world_x_raw", "world_y_raw")  # fmt: skip
    assert np.median(raw) < 0.5 and np.percentile(raw, 95) < 1.5  # yards
    assert np.percentile(_error(ok, truth), 95) < 1.5  # smoothing does not make it worse


def test_camera_motion_is_one_scene(demo):
    root, *_ = demo
    motion = pl.read_parquet(root / "bronze" / "demo" / "camera_motion.parquet")
    assert motion["scene_id"].n_unique() == 1
    assert motion["g"].null_count() == 1  # only the first frame has no predecessor


def test_occlusion_gap_is_interpolated_and_labelled(demo):
    _, silver, truth, _ = demo
    gap = silver.filter(
        (pl.col("track_id") == DROPPED_TRACK) & pl.col("frame_id").is_in(list(DROPPED_FRAMES))
    )
    assert gap.height == len(DROPPED_FRAMES)
    assert set(gap["position_source"]) == {"interpolated"}
    assert gap["bbox_x1"].null_count() == gap.height  # never pretends to have seen it
    assert _error(gap, truth).max() < 1.5


def test_speed_matches_ground_truth(demo):
    _, silver, truth, _ = demo
    true_speed = np.linalg.norm(np.gradient(truth, 1 / FPS, axis=0), axis=2)
    moving = trusted(silver).filter(pl.col("frame_id").is_between(50, 100))
    expected = true_speed[moving["frame_id"].to_numpy(), moving["track_id"].to_numpy() - 1]
    assert np.median(np.abs(moving["velocity"].to_numpy() - expected)) < 0.75  # yd/s


def test_colour_groups_split_the_two_lines(demo):
    _, silver, _, _ = demo
    groups = dict(silver.select("track_id", "group_id").unique().iter_rows())
    assert len({groups[i] for i in range(1, 7)}) == 1
    assert len({groups[i] for i in range(7, 13)}) == 1
    assert groups[1] != groups[7]


def test_gold_tables(demo):
    root, *_ = demo
    gold = root / "gold" / "demo"
    summary = pl.read_parquet(gold / "track_summary.parquet")
    assert summary.height == 12
    assert summary["movement_cluster"].n_unique() >= 2

    formation = pl.read_parquet(gold / "formation.parquet")
    assert abs(formation["frame_id"][0] - FPS) <= 6  # the lines start moving at 1 s
    assert abs(formation["line_of_scrimmage_x"][0] - 55) < 1.5

    # The lines start 10 yd apart and run through each other.
    separation = pl.read_parquet(gold / "separation.parquet")
    assert separation.filter(pl.col("frame_id") == 0)["separation"].min() > 8
    assert separation["separation"].min() < 3
    proximity = pl.read_parquet(gold / "proximity.parquet")
    assert proximity.height and proximity["distance"].max() <= 5
    assert pl.read_parquet(gold / "routes.parquet")["seconds_after_snap"].min() == 0
    assert pl.read_parquet(gold / "occupancy.parquet")["seconds"].sum() > 0
    assert pl.read_parquet(gold / "group_shape.parquet")["group_id"].n_unique() == 2


def test_far_from_any_keyframe_is_flagged_not_trusted(demo):
    root, _, _, cfg = demo
    cal = json.loads((root / "demo_calibration.json").read_text())
    cal["keyframes"] = cal["keyframes"][:1]
    one = root / "one_keyframe.json"
    one.write_text(json.dumps(cal))
    strict = Config(out_dir=cfg.out_dir, max_propagate_frames=30)
    df = pl.read_parquet(stages.silver("demo", one, strict) / "observations.parquet")
    late = df.filter(pl.col("frame_id") > 40)
    assert set(late["quality_flag"]) == {"unreliable"}
    assert late["velocity"].null_count() == late.height


def test_bad_landmarks_reject_the_calibration(demo, tmp_path):
    root, *_ = demo
    cal = json.loads((root / "demo_calibration.json").read_text())
    points = np.array(cal["keyframes"][0]["image_points"])
    points += np.random.default_rng(1).normal(0, 60, points.shape)  # careless clicking
    cal["keyframes"][0]["image_points"] = points.tolist()
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(cal))
    with pytest.raises(ValueError, match="rejected"):
        stages.silver("demo", bad, Config(out_dir=str(root)))


def test_save_keyframe_replaces_same_frame(tmp_path):
    path = tmp_path / "c.json"
    image = [[0, 0], [100, 0], [100, 50], [0, 50], [50, 25]]
    world = [[0, 0], [10, 0], [10, 5], [0, 5], [5, 2.5]]
    save_keyframe(path, "clip", 7, image, world, bounds=[0, 0, 10, 5])
    assert save_keyframe(path, "clip", 7, image, world) < 1e-6
    cal = json.loads(path.read_text())
    assert len(cal["keyframes"]) == 1 and cal["bounds"] == [0, 0, 10, 5]
