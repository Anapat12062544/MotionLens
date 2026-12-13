"""End to end on the synthetic clip: every stage, checked against known ground truth."""

import json

import numpy as np
import polars as pl
import pytest

from motionlens import soccer, stages, track
from motionlens.analytics import trusted
from motionlens.annotate import save_keyframe
from motionlens.config import Config
from motionlens.schema import OBSERVATION_SCHEMA, empty_row, validate
from motionlens.synthetic import DROPPED_FRAMES, DROPPED_TRACK, make_demo

FPS = 30.0


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo")
    video, calibration, detect, truth = make_demo(root, size=(960, 540), n_frames=120, fps=FPS)
    cfg = Config(out_dir=str(root))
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
    assert np.median(raw) < 0.5 and np.percentile(raw, 95) < 1.5  # metres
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
    assert np.median(np.abs(moving["velocity"].to_numpy() - expected)) < 0.75  # m/s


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
    assert formation.height == 12 and formation["group_id"].n_unique() == 2
    assert all(sum(map(int, s.split("-"))) == 6 for s in formation["shape"])

    # The lines start 10 m apart and run through each other.
    separation = pl.read_parquet(gold / "separation.parquet")
    assert separation.filter(pl.col("frame_id") == 0)["separation"].min() > 8
    assert separation["separation"].min() < 3
    proximity = pl.read_parquet(gold / "proximity.parquet")
    assert proximity.height and proximity["distance"].max() <= 5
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


def test_formation_reads_lines_from_depth():
    xs = [5, 20, 21, 22, 23, 45, 46, 47, 70, 71, 72]  # keeper, 4, 3, 3
    df = pl.DataFrame({
        "video_id": "v", "frame_id": 0, "group_id": "a", "quality_flag": "ok",
        "track_id": range(len(xs)), "world_x": [float(x) for x in xs], "world_y": 34.0,
    })  # fmt: skip
    out = soccer.formation(df, lines=4)
    assert out["shape"][0] == "1-4-3-3"
    assert out.sort("track_id")["line"].to_list() == [0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3]


def test_viewer_payload_carries_every_row_and_frame(demo):
    from motionlens import viewer

    root, _, _, cfg = demo
    silver = pl.read_parquet(root / "silver" / "demo" / "observations.parquet")  # as on disk now
    data = viewer.payload(root, "demo", cfg)
    assert len(data["rows"]["f"]) == silver.height
    assert len(data["frames"]) == silver["frame_id"].n_unique()
    assert sum(h is not None for h in data["frame"]["h"]) == len(data["frames"])
    assert len(data["markings"]) == 20 and len(data["groups"]) == 2
    page = viewer.page(data, None)
    assert "/*__DATA__*/" not in page and '"video_id":"demo"' in page


def test_auto_keyframes_follow_the_pan_from_one_hand_keyframe(demo):
    from motionlens import autokey

    root, _, truth, cfg = demo
    cal = json.loads((root / "demo_calibration.json").read_text())
    cal["keyframes"] = cal["keyframes"][:1]
    path = root / "auto.json"
    path.write_text(json.dumps(cal))
    added = autokey.run("demo", path, root, stages.markings(cal), step=10)
    after = json.loads(path.read_text())["keyframes"]
    assert after[0] == cal["keyframes"][0]  # the hand keyframe is untouched
    assert len(added) >= 6 and max(added) >= 100
    assert all(k["source"] == "auto" for k in after[1:])
    # Carried at most 12 frames from a keyframe, positions still match the truth.
    strict = Config(out_dir=cfg.out_dir, max_propagate_frames=12)
    df = trusted(pl.read_parquet(stages.silver("demo", path, strict) / "observations.parquet"))
    assert df["frame_id"].max() >= 100
    assert np.percentile(_error(df, truth), 95) < 1.0
    # A second run rebuilds the auto keyframes instead of piling them up.
    assert autokey.run("demo", path, root, stages.markings(cal), step=10) == added


def test_officials_and_goalkeepers_are_not_put_in_a_team():
    """Two kits of 6, a referee and an assistant in a third colour, a goalkeeper in a fourth."""
    from motionlens import soccer
    from motionlens.schema import OBSERVATION_SCHEMA, empty_row

    kits = {"red": (120, 190, 170), "dark": (50, 130, 130), "official": (180, 118, 105),
            "keeper": (150, 90, 160)}  # fmt: skip
    people = [("red", 40 + i, 10 + 8 * i) for i in range(6)] + [("dark", 60 + i, 12 + 8 * i) for i in range(6)]
    people += [("official", 50, 30), ("official", 45, -0.5), ("keeper", 4, 34)]
    rows, colours = [], []
    for tid, (kit, x, y) in enumerate(people, 1):
        for f in range(30):
            rows.append(empty_row() | {
                "video_id": "v", "scene_id": 0, "frame_id": f, "timestamp_ms": f * 40.0, "track_id": tid,
                "entity_class": "person", "bbox_x1": 0, "bbox_y1": 0, "bbox_x2": 9, "bbox_y2": 9,
                "detection_confidence": 0.9, "image_x": 5, "image_y": 9, "world_x": x, "world_y": y,
                "calibration_id": "c", "position_source": "observed", "quality_flag": "ok",
            })  # fmt: skip
            colours.append({"frame_id": f, "track_id": tid, "l": kits[kit][0] + f % 3,
                            "a": kits[kit][1], "b": kits[kit][2]})  # fmt: skip
    df = pl.DataFrame(rows, schema=OBSERVATION_SCHEMA)
    df, others = stages.assign_groups(df, pl.DataFrame(colours), Config(teams=2, other_groups=2))
    group = dict(df.select("track_id", "group_id").unique().iter_rows())
    assert len({group[t] for t in range(1, 7)}) == 1 and len({group[t] for t in range(7, 13)}) == 1
    assert group[1] != group[7] and None not in (group[1], group[7])
    assert [group[t] for t in (13, 14, 15)] == [None, None, None]
    assert soccer.roles(df, others, soccer.BOUNDS) == {13: "referee", 14: "referee", 15: "goalkeeper"}
    # A camera operator behind the goal line, dressed like the dark team, is nobody's player.
    camera = df.filter(pl.col("track_id") == 7).with_columns(
        pl.lit(99, pl.Int64).alias("track_id"), pl.lit(-3.0).alias("world_x")
    )
    assert soccer.bystanders(pl.concat([df, camera]), soccer.BOUNDS) == [99]


def test_american_football_gold_tables(tmp_path):
    """Silver to gold with american_football rules.

    Two lines stand still for 1 s, then run through each other. A receiver in
    neither group runs into the near end zone. One track is missing for longer
    than a trajectory will bridge, so that stretch becomes two segments.
    """
    fps, n = 30.0, 120
    video_id = "play"
    bronze = tmp_path / "bronze" / video_id
    bronze.mkdir(parents=True)
    y0 = np.linspace(10, 44, 6)
    players = [(i + 1, "group_0", 50.0, float(y), 5.0) for i, y in enumerate(y0)]
    players += [(i + 7, "group_1", 60.0, float(y) + 2.5, -5.0) for i, y in enumerate(y0)]
    players.append((13, None, 22.0, 26.0, -7.0))  # into the low end zone after the snap
    gap_track, gap = 3, range(50, 80)
    rows = []
    for frame_id in range(n):
        moved = max(frame_id / fps - 1.0, 0.0)
        for track_id, group, x0, y, vx in players:
            if track_id == gap_track and frame_id in gap:
                continue
            rows.append(empty_row() | {
                "video_id": video_id, "scene_id": 0, "frame_id": frame_id,
                "timestamp_ms": frame_id * 1000.0 / fps, "track_id": track_id,
                "entity_class": "person", "group_id": group,
                "bbox_x1": 0.0, "bbox_y1": 0.0, "bbox_x2": 4.0, "bbox_y2": 8.0,
                "detection_confidence": 0.9, "image_x": x0 + vx * moved, "image_y": y,
                "position_source": "observed", "quality_flag": "uncalibrated",
            })  # fmt: skip
    pl.DataFrame(rows, schema=OBSERVATION_SCHEMA).write_parquet(bronze / "observations.parquet")
    eye = np.eye(3).ravel().tolist()
    pl.DataFrame(
        [{"frame_id": f, "scene_id": 0, "g": None if f == 0 else eye} for f in range(n)],
        schema={"frame_id": pl.Int64, "scene_id": pl.Int32, "g": pl.List(pl.Float64)},
    ).write_parquet(bronze / "camera_motion.parquet")
    (bronze / "run.json").write_text(json.dumps({
        "video": {"video_id": video_id, "path": "", "fps": fps, "width": 1, "height": 1,
                  "frame_count": n},
        "config": {"stride": 1},
    }))  # fmt: skip
    marks = [[0, 0], [60, 0], [120, 0], [0, 53], [60, 53], [120, 53], [30, 26], [90, 26]]
    calibration = tmp_path / "play_calibration.json"
    calibration.write_text(json.dumps({
        "calibration_id": "play", "video_id": video_id, "units": "yards",
        "rules": "american_football", "bounds": [0, 0, 120, 53.33],
        "keyframes": [
            {"frame_id": 0, "image_points": marks, "world_points": marks},
            {"frame_id": n - 1, "image_points": marks, "world_points": marks},
        ],
    }))
    # Ground contact is already the image point. Savitzky–Golay leaves the 1 s
    # standstill quiet enough for the snap to land on that second.
    cfg = Config(out_dir=str(tmp_path), teams=0, check_lines=False, contact="bottom",
                 smoother="savgol")  # fmt: skip
    stages.silver(video_id, calibration, cfg)
    stages.gold(video_id, cfg)

    silver = pl.read_parquet(tmp_path / "silver" / video_id / "observations.parquet")
    trusted_rows = silver.filter(pl.col("quality_flag") == "ok")
    assert trusted_rows.height > 0 and trusted_rows["reprojection_error"].null_count() == 0
    split = silver.filter(pl.col("track_id") == gap_track)
    assert split.drop_nulls("segment_id")["segment_id"].n_unique() == 2
    assert not set(gap) & set(split["frame_id"].to_list())

    gold = tmp_path / "gold" / video_id
    formation = pl.read_parquet(gold / "formation.parquet")
    assert abs(formation["frame_id"][0] - fps) <= 6  # the lines start moving at 1 s
    assert abs(formation["line_of_scrimmage_x"][0] - 55) < 1.5
    assert set(formation.drop_nulls("group_id")["group_id"]) == {"group_0", "group_1"}

    separation = pl.read_parquet(gold / "separation.parquet")
    assert separation.filter(pl.col("frame_id") == 0)["separation"].min() > 8
    assert separation["separation"].min() < 3
    assert pl.read_parquet(gold / "routes.parquet")["seconds_after_snap"].min() == 0
    entered = pl.read_parquet(gold / "zone_events.parquet").filter(
        (pl.col("zone") == "end_zone_low_x") & (pl.col("event") == "enter")
    )
    assert entered.height >= 1 and set(entered["track_id"]) == {13}
