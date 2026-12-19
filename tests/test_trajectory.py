"""Trajectory engineering, ground contact, calibration check and overlay masking."""

import cv2
import numpy as np
import polars as pl

from motionlens import american_football, calibrate, soccer, trajectory
from motionlens.camera import static_mask
from motionlens.config import Config
from motionlens.geometry import steady_contact
from motionlens.schema import OBSERVATION_SCHEMA, validate

FPS = 25.0


def _track(xy: np.ndarray, frames: np.ndarray) -> pl.DataFrame:
    n = len(frames)
    rows = {c: [None] * n for c in OBSERVATION_SCHEMA}
    rows |= {
        "video_id": ["v"] * n, "scene_id": [0] * n, "frame_id": frames,
        "timestamp_ms": frames * 1000 / FPS, "track_id": [1] * n, "entity_class": ["person"] * n,
        "bbox_x1": [0.0] * n, "bbox_y1": [0.0] * n, "bbox_x2": [1.0] * n, "bbox_y2": [2.0] * n,
        "detection_confidence": [0.9] * n, "image_x": [0.5] * n, "image_y": [2.0] * n,
        "world_x": xy[:, 0], "world_y": xy[:, 1], "world_x_raw": xy[:, 0], "world_y_raw": xy[:, 1],
        "calibration_id": ["c"] * n, "position_source": ["observed"] * n, "quality_flag": ["ok"] * n,
    }  # fmt: skip
    return pl.DataFrame(rows, schema=OBSERVATION_SCHEMA)


def test_switch_gap_and_outlier_are_handled_not_smoothed_over():
    rng = np.random.default_rng(0)
    f = np.arange(200)
    truth = np.c_[10 + 4 * f / FPS, np.full(200, 30.0)]  # 4 m/s along x
    truth[120:] += [0, 15]  # from frame 120 the id follows another player, 15 m away
    xy = truth + rng.normal(0, 0.1, truth.shape)
    xy[50] += [6, 6]  # one glitched box
    keep = (f < 70) | (f >= 76)  # short occlusion: 6 frames
    keep &= (f < 150) | (f >= 190)  # long occlusion: 40 frames
    out = trajectory.build(_track(xy[keep], f[keep]), Config(), FPS)
    validate(out)
    seg = out.drop_nulls("segment_id")

    # Never one trajectory across the switch or the long gap.
    for _, s in seg.group_by("segment_id"):
        fr = s["frame_id"].to_numpy()
        assert (fr < 120).all() or (fr >= 120).all()
        assert (fr < 150).all() or (fr >= 190).all()
    # The short gap is filled and labelled, the long one is not.
    inter = out.filter(pl.col("position_source") == "interpolated")["frame_id"].to_list()
    assert set(range(70, 76)) <= set(inter) and not set(range(151, 189)) & set(inter)
    # The glitch is rejected (raw kept) and does not bend the trajectory.
    glitch = out.filter(pl.col("frame_id") == 50).row(0, named=True)
    assert glitch["quality_flag"] == "unreliable" and glitch["segment_id"] is None
    near = seg.filter(pl.col("frame_id").is_between(45, 55))
    assert np.abs(near["world_y"].to_numpy() - 30).max() < 0.3
    # Speed comes from the filtered positions: about 4 m/s, not the noise.
    v = seg.filter(pl.col("frame_id").is_between(10, 110))["velocity"].to_numpy()
    assert abs(np.median(v) - 4) < 0.3 and v.max() < 6


def test_standing_still_reads_as_still():
    rng = np.random.default_rng(1)
    f = np.arange(100)
    xy = np.c_[np.full(100, 20.0), np.full(100, 40.0)] + rng.normal(0, [0.1, 0.4], (100, 2))
    out = trajectory.build(_track(xy, f), Config(), FPS)
    assert out["velocity"].median() < 0.3
    assert out.select(pl.col("world_x").std() + pl.col("world_y").std()).item() < 0.15


def test_steady_contact_ignores_a_swinging_bottom_edge():
    n = 60
    y2 = 100 + np.random.default_rng(0).uniform(-4, 4, n)  # legs: bottom edge jumps about
    df = pl.DataFrame({
        "track_id": [1] * n, "frame_id": np.arange(n),
        "bbox_x1": [10.0] * n, "bbox_x2": [20.0] * n, "bbox_y1": [70.0] * n, "bbox_y2": y2,
    }).with_columns(pl.col("^bbox_.*$").cast(pl.Float32))  # fmt: skip
    out = steady_contact(df, frame_height=360)
    assert out["image_y"].std() < 0.6 * float(np.std(y2))  # a running median of 9 frames


def test_line_check_catches_a_drifted_calibration():
    # A synthetic pitch seen by a known camera: the right homography scores a
    # few pixels, one shifted by 3 m scores beyond the default gate.
    size = (960, 540)
    world = np.float32([[30, 66], [75, 66], [70, 2], [35, 2]])
    image = np.float32([[0, 0], [960, 0], [960, 540], [0, 540]])
    W2I = cv2.getPerspectiveTransform(world, image)
    px = np.diag([1 / 10, 1 / 10, 1.0])  # field drawing: 10 px per metre
    field = np.full((681, 1051, 3), (40, 130, 40), np.uint8)
    for m in soccer.markings():
        cv2.polylines(field, [(m * 10).astype(np.int32)], False, (255, 255, 255), 3)
    frame = cv2.warpPerspective(field, W2I @ px, size)
    bins, mask = calibrate.line_map(frame)
    H = np.linalg.inv(W2I)
    good = calibrate.line_error(H, bins, mask, soccer.markings())
    shifted = np.array([[1, 0, 3.0], [0, 1, 0], [0, 0, 1]]) @ H
    bad = calibrate.line_error(shifted, bins, mask, soccer.markings())
    assert good < 2.0 and bad > Config().max_line_error_px


def test_line_check_uses_hashes_and_numbers_to_tell_yard_lines_apart():
    # Parallel yard lines look alike. A 5-yard shift still sits on yard-line
    # paint; hash marks and painted numbers are what make that shift fail.
    size = (960, 540)
    world = np.float32([[20, 50], [100, 50], [95, 4], [25, 4]])
    image = np.float32([[0, 0], [960, 0], [960, 540], [0, 540]])
    W2I = cv2.getPerspectiveTransform(world, image)
    px = np.diag([1 / 8, 1 / 8, 1.0])
    field = np.full((int(53.33 * 8) + 1, 120 * 8 + 1, 3), (40, 130, 40), np.uint8)
    for m in american_football.markings():
        cv2.polylines(field, [(m * 8).astype(np.int32)], False, (255, 255, 255), 2)
    for line in american_football.yard_lines():
        if line["painted_number"] is None:
            continue
        for x, y in line["number_spots"]:
            p = (np.array([x, y]) * 8).astype(int)
            cv2.rectangle(field, (p[0] - 10, p[1] - 8), (p[0] + 10, p[1] + 8), (255, 255, 255), -1)
    frame = cv2.warpPerspective(field, W2I @ px, size)
    bins, mask = calibrate.line_map(frame)
    H = np.linalg.inv(W2I)
    markings = american_football.markings()
    identities = american_football.yard_lines()
    good = calibrate.line_error(H, bins, mask, markings, yard_lines=identities, image=frame)
    shifted = np.array([[1, 0, 5.0], [0, 1, 0], [0, 0, 1]]) @ H
    geometric = calibrate.line_error(shifted, bins, mask, markings)
    bad = calibrate.line_error(shifted, bins, mask, markings, yard_lines=identities, image=frame)
    assert good is not None and good < 3.0
    assert geometric is not None and geometric < Config().max_line_error_px
    assert bad is not None and bad > Config().max_line_error_px


def test_static_overlay_is_masked(tmp_path):
    rng = np.random.default_rng(0)
    texture = rng.integers(0, 255, (240, 800), dtype=np.uint8)
    video = tmp_path / "pan.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 240))
    for i in range(60):
        frame = cv2.cvtColor(texture[:, i * 5 : i * 5 + 320], cv2.COLOR_GRAY2BGR)
        cv2.rectangle(frame, (10, 10), (80, 40), (255, 255, 255), -1)  # score bug
        writer.write(frame)
    writer.release()
    mask = static_mask(video)
    assert mask is not None and mask[25, 45] and not mask[150, 200]


def test_ball_tracker_follows_motion_not_decoys():
    from motionlens import ball

    rows = []
    for f in range(40):
        if 15 <= f < 20:
            continue  # ball hidden for 5 frames
        rows.append((f, 100.0 + 6 * f, 200.0, 8.0, 0.5))  # the ball, rolling right
        rows.append((f, 500.0, 50.0, 8.0, 0.9 if f % 3 else 0.2))  # a still, confident decoy
    cand = pl.DataFrame(rows, schema=ball.CANDIDATES, orient="row")
    out = ball.track(cand)
    assert out.height == 40
    seen = out.filter(pl.col("frame_id") > 2)  # after it locks on
    assert np.allclose(seen["image_y"].to_numpy(), 200.0)
    gap = out.filter(pl.col("frame_id").is_between(15, 19))
    assert set(gap["source"]) == {"interpolated"} and gap.height == 5


def test_goal_needs_the_ball_going_in_and_says_what_it_rests_on():
    # Scoreboard graphic (wide) changes at frame 60; the logo (square) flickers at 20.
    overlay = pl.DataFrame(
        [(f, 1, 75, 24, 105, 33, 18 - abs(f - 60)) for f in range(52, 69)]
        + [(f, 0, 585, 18, 34, 41, 25) for f in range(18, 23)],
        schema={"frame_id": pl.Int64, "region": pl.Int32, "x": pl.Int32, "y": pl.Int32,
                "w": pl.Int32, "h": pl.Int32, "strong_pixels": pl.Int32}, orient="row",
    )  # fmt: skip
    changes = soccer.score_changes(overlay, FPS)
    assert changes == [60]
    # Ball runs at the high-x goal and is last seen 2 m out, moving in, at frame 40.
    f = np.arange(20, 41)
    ball = pl.DataFrame({"frame_id": f, "source": "observed",
                         "world_x": 83.0 + (f - 20), "world_y": 34.0})  # fmt: skip
    obs = pl.DataFrame(schema={"frame_id": pl.Int64, "track_id": pl.Int64, "group_id": pl.String,
                               "world_x": pl.Float64, "world_y": pl.Float64,
                               "quality_flag": pl.String, "entity_class": pl.String})  # fmt: skip
    g = soccer.goals(ball, obs, changes, soccer.BOUNDS, FPS)
    assert g.height == 1 and g["status"][0] == "confirmed"
    assert g["frame_id"][0] == 40 and g["goal_end"][0] == "high_x"
    # The same score change without the ball going in is reported as such.
    away = ball.with_columns(pl.lit(50.0).alias("world_x"))
    assert soccer.goals(away, obs, changes, soccer.BOUNDS, FPS)["status"][0] == "score_change_only"
