"""Line and circle annotations: fitting, save/load, and point-only compatibility."""

import json

import numpy as np
import pytest

from motionlens import american_football, calibrate, soccer
from motionlens.annotate import save_keyframe
from motionlens.geometry import fit_constraints, fit_homography, project
from motionlens.synthetic import _camera, make_demo

# Same broadcast-style camera as tests/test_geometry.py (image -> world).
H_PITCH = np.linalg.inv(
    np.array([[9.0, -4.0, 300.0], [0.5, -6.0, 700.0], [0.0, -0.004, 1.0]])
)
H_GRID = np.linalg.inv(
    np.array([[8.0, -3.5, 280.0], [0.4, -5.5, 620.0], [0.0, -0.003, 1.0]])
)


def _image(H, world):
    return project(np.linalg.inv(H), world)


def _grid_error(H, H_true, xs, ys):
    world = np.array([[x, y] for x in xs for y in ys], dtype=float)
    image = _image(H_true, world)
    return float(np.sqrt(np.mean(np.sum((project(H, image) - world) ** 2, axis=1))))


def _line_obs(marks, samples, H):
    by_id = {m["id"]: m for m in marks}
    obs, annotations = [], []
    for mark_id, world in samples:
        image = _image(H, [world])[0]
        obs.append((image, tuple(by_id[mark_id]["line"])))
        annotations.append({"image_point": image.round(4).tolist(), "marking": mark_id})
    return obs, annotations


def _circle_obs(marks, samples, H):
    by_id = {m["id"]: m for m in marks}
    obs, annotations = [], []
    for mark_id, world in samples:
        image = _image(H, [world])[0]
        mark = by_id[mark_id]
        cx, cy = mark["center"]
        obs.append((image, (cx, cy, mark["radius"])))
        annotations.append({"image_point": image.round(4).tolist(), "marking": mark_id})
    return obs, annotations


PITCH_LINE_SAMPLES = [
    ("touchline_low_y", (12.0, 0.0)), ("touchline_low_y", (48.0, 0.0)),
    ("touchline_low_y", (90.0, 0.0)), ("touchline_high_y", (20.0, 68.0)),
    ("touchline_high_y", (70.0, 68.0)), ("goal_line_low_x", (0.0, 12.0)),
    ("goal_line_low_x", (0.0, 50.0)), ("goal_line_high_x", (105.0, 18.0)),
    ("goal_line_high_x", (105.0, 55.0)), ("halfway", (52.5, 10.0)),
    ("halfway", (52.5, 34.0)), ("halfway", (52.5, 58.0)),
    ("penalty_area_low_x_front", (16.5, 20.0)), ("penalty_area_low_x_front", (16.5, 48.0)),
    ("penalty_area_high_x_front", (88.5, 22.0)), ("penalty_area_high_x_low_y", (96.0, 13.84)),
]  # fmt: skip

_R = 9.15
_D = _R / np.sqrt(2)
_ARC_DY = float(np.sqrt(_R**2 - 6.0**2))
PITCH_CIRCLE_SAMPLES = [
    ("centre_circle", (52.5 + _R, 34.0)), ("centre_circle", (52.5, 34.0 + _R)),
    ("centre_circle", (52.5 - _R, 34.0)), ("centre_circle", (52.5, 34.0 - _R)),
    ("centre_circle", (52.5 + _D, 34.0 + _D)),
    ("penalty_arc_low_x", (11.0 + _R, 34.0)),
    ("penalty_arc_low_x", (11.0 + 6.0, 34.0 + _ARC_DY)),
    ("penalty_arc_high_x", (94.0 - _R, 34.0)),
    ("penalty_arc_high_x", (94.0 - 6.0, 34.0 - _ARC_DY)),
]  # fmt: skip

GRID_LINE_SAMPLES = [
    ("sideline_low_y", (15.0, 0.0)), ("sideline_low_y", (60.0, 0.0)),
    ("sideline_low_y", (100.0, 0.0)), ("sideline_high_y", (25.0, 53.33)),
    ("sideline_high_y", (80.0, 53.33)), ("end_line_low_x", (0.0, 10.0)),
    ("end_line_low_x", (0.0, 40.0)), ("end_line_high_x", (120.0, 12.0)),
    ("end_line_high_x", (120.0, 42.0)), ("goal_line_low_x", (10.0, 8.0)),
    ("goal_line_low_x", (10.0, 45.0)), ("goal_line_high_x", (110.0, 20.0)),
    ("yard_line_40", (40.0, 15.0)), ("yard_line_40", (40.0, 40.0)),
    ("yard_line_60", (60.0, 12.0)), ("yard_line_60", (60.0, 38.0)),
    ("yard_line_80", (80.0, 26.0)), ("hash_row_nfl_low_y", (35.0, 23.58)),
    ("hash_row_nfl_high_y", (75.0, 29.75)),
]  # fmt: skip


def test_both_sports_expose_named_annotation_markings():
    pitch = soccer.implementation.annotation_markings(105.0, 68.0)
    grid = american_football.implementation.annotation_markings(120.0, 53.33)
    assert {m["kind"] for m in pitch} == {"line", "circle"}
    assert {m["kind"] for m in grid} == {"line"}
    assert all(m["id"] and m["label"] for m in pitch + grid)
    assert any(m["id"] == "centre_circle" and m["radius"] == 9.15 for m in pitch)
    assert any(m["id"] == "yard_line_60" for m in grid)
    ids = [m["id"] for m in pitch]
    assert len(ids) == len(set(ids))


def test_clicks_on_too_few_lines_are_rejected():
    marks = soccer.implementation.annotation_markings(105.0, 68.0)
    # Eight clicks, but only one on the right-hand goal line: H is not determined.
    samples = PITCH_LINE_SAMPLES[:8]
    obs, _ = _line_obs(marks, samples, H_PITCH)
    with pytest.raises(ValueError, match="degenerate"):
        fit_constraints(line_obs=obs, bounds=soccer.BOUNDS)


def test_line_only_fit_recovers_the_pitch_homography():
    marks = soccer.implementation.annotation_markings(105.0, 68.0)
    obs, _ = _line_obs(marks, PITCH_LINE_SAMPLES, H_PITCH)
    H, rmse, inliers = fit_constraints(line_obs=obs, bounds=soccer.BOUNDS)
    assert inliers.all() and rmse < 1e-6
    assert _grid_error(H, H_PITCH, range(0, 106, 15), range(0, 69, 17)) < 1e-4


def test_line_only_fit_recovers_the_gridiron_homography():
    marks = american_football.implementation.annotation_markings(120.0, 53.33)
    obs, _ = _line_obs(marks, GRID_LINE_SAMPLES, H_GRID)
    H, rmse, inliers = fit_constraints(line_obs=obs, bounds=american_football.BOUNDS)
    assert inliers.all() and rmse < 1e-6
    assert _grid_error(H, H_GRID, range(0, 121, 20), (0, 13, 26, 40, 53)) < 1e-4


def test_circle_and_mixed_fits_recover_the_pitch_homography():
    marks = soccer.implementation.annotation_markings(105.0, 68.0)
    circle_obs, _ = _circle_obs(marks, PITCH_CIRCLE_SAMPLES, H_PITCH)
    line_obs, _ = _line_obs(marks, PITCH_LINE_SAMPLES[:12], H_PITCH)
    H_mixed, rmse, inliers = fit_constraints(
        line_obs=line_obs, circle_obs=circle_obs, bounds=soccer.BOUNDS
    )
    assert inliers.all() and rmse < 1e-5
    assert _grid_error(H_mixed, H_PITCH, range(0, 106, 15), range(0, 69, 17)) < 1e-3

    # Circle clicks alone still land on their circles; lines resolve the field pose.
    H_circles, circle_rmse, _ = fit_constraints(circle_obs=circle_obs, bounds=soccer.BOUNDS)
    assert circle_rmse < 1e-4
    image = np.array([obs[0] for obs in circle_obs])
    world = project(H_circles, image)
    for (cx, cy, r), (x, y) in zip((obs[1] for obs in circle_obs), world):
        assert abs(np.hypot(x - cx, y - cy) - r) < 1e-3

    world_pts = np.array([[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0]])
    image_pts = _image(H_PITCH, world_pts)
    H_pts, _, _ = fit_constraints(
        image_pts, world_pts, circle_obs=circle_obs, bounds=soccer.BOUNDS
    )
    assert _grid_error(H_pts, H_PITCH, range(0, 106, 15), range(0, 69, 17)) < 1e-3


def test_line_only_keyframe_on_the_synthetic_clip(tmp_path):
    video, _, _, _ = make_demo(tmp_path, size=(640, 360), n_frames=8)
    H_world_to_image = _camera(0, 8, (640, 360))
    H_true = np.linalg.inv(H_world_to_image)
    marks = soccer.implementation.annotation_markings(105.0, 68.0)
    _, annotations = _line_obs(marks, PITCH_LINE_SAMPLES, H_true)
    cal = {
        "calibration_id": "demo", "video_id": "demo", "units": "metres",
        "rules": "soccer", "bounds": [0, 0, 105, 68],
        "keyframes": [{
            "frame_id": 0, "image_points": [], "world_points": [],
            "line_annotations": annotations,
        }],
    }
    path = tmp_path / "line_only.json"
    path.write_text(json.dumps(cal))
    loaded = calibrate.load(path)
    fits = calibrate.fit_keyframes(loaded, max_rmse=1.0)
    H, error = fits[0]
    assert error < 0.05
    assert _grid_error(H, H_true, range(0, 106, 15), range(0, 69, 17)) < 0.05
    assert video.exists()


def test_gridiron_line_and_pitch_mixed_keyframes_pass_quality_checks():
    marks = american_football.implementation.annotation_markings(120.0, 53.33)
    _, lines = _line_obs(marks, GRID_LINE_SAMPLES, H_GRID)
    cal = {
        "calibration_id": "play", "video_id": "play", "rules": "american_football",
        "bounds": [0, 0, 120, 53.33],
        "keyframes": [{"frame_id": 3, "image_points": [], "world_points": [],
                       "line_annotations": lines}],
    }
    H, error = calibrate.fit_keyframes(cal, max_rmse=1.0)[3]
    assert error < 0.05
    assert _grid_error(H, H_GRID, range(0, 121, 20), (0, 26, 53)) < 0.05

    pitch = soccer.implementation.annotation_markings(105.0, 68.0)
    _, pitch_lines = _line_obs(pitch, PITCH_LINE_SAMPLES[:10], H_PITCH)
    _, circles = _circle_obs(pitch, PITCH_CIRCLE_SAMPLES, H_PITCH)
    world = [[0.0, 0.0], [105.0, 68.0]]
    image = _image(H_PITCH, world).tolist()
    mixed = {
        "calibration_id": "demo", "video_id": "demo", "rules": "soccer",
        "bounds": [0, 0, 105, 68],
        "keyframes": [{
            "frame_id": 1, "image_points": image, "world_points": world,
            "line_annotations": pitch_lines, "circle_annotations": circles,
        }],
    }
    H, error = calibrate.fit_keyframes(mixed, max_rmse=1.0)[1]
    assert error < 0.05
    assert _grid_error(H, H_PITCH, range(0, 106, 21), range(0, 69, 17)) < 0.05


def test_old_point_only_calibration_gives_the_same_fit(tmp_path):
    world = np.array([[x, y] for x in (0, 16.5, 52.5, 88.5, 105) for y in (0, 34, 68)], float)
    image = _image(H_PITCH, world)
    H_ref, rmse_ref, in_ref = fit_homography(image, world, ransac_threshold=2.0)
    cal = {
        "calibration_id": "old", "video_id": "old",
        "keyframes": [{"frame_id": 0, "image_points": image.tolist(),
                       "world_points": world.tolist()}],
    }
    path = tmp_path / "old.json"
    path.write_text(json.dumps(cal))
    loaded = calibrate.load(path)
    assert "line_annotations" not in loaded["keyframes"][0]
    H, error = calibrate.fit_keyframes(loaded, max_rmse=1.0)[0]
    assert np.allclose(H, H_ref)
    H2, rmse, inliers = calibrate.fit_keyframe(loaded["keyframes"][0], loaded, 2.0)
    assert np.allclose(H2, H_ref) and rmse == rmse_ref and np.array_equal(inliers, in_ref)
    assert error == pytest.approx(max(rmse_ref, calibrate.leave_one_out(image, world)))


def test_save_and_load_line_and_circle_annotations(tmp_path):
    marks = soccer.implementation.annotation_markings(105.0, 68.0)
    _, lines = _line_obs(marks, PITCH_LINE_SAMPLES, H_PITCH)
    _, circles = _circle_obs(marks, PITCH_CIRCLE_SAMPLES[:5], H_PITCH)
    path = tmp_path / "clip.json"
    rmse = save_keyframe(
        path, "clip", 4, [], [], units="metres", bounds=soccer.BOUNDS, rules="soccer",
        line_annotations=lines, circle_annotations=circles,
    )
    assert rmse < 1e-4
    loaded = calibrate.load(path)
    kf = loaded["keyframes"][0]
    assert kf["frame_id"] == 4
    assert kf["line_annotations"] == lines
    assert kf["circle_annotations"] == circles
    assert kf["image_points"] == [] and kf["world_points"] == []
    H, error = calibrate.fit_keyframes(loaded, max_rmse=1.0)[4]
    assert error < 0.05
    assert _grid_error(H, H_PITCH, range(0, 106, 21), range(0, 69, 17)) < 0.05

    # Replacing the frame keeps a single keyframe and still round-trips.
    save_keyframe(path, "clip", 4, [], [], line_annotations=lines, circle_annotations=circles)
    assert len(calibrate.load(path)["keyframes"]) == 1


def test_point_only_save_keeps_the_old_keyframe_shape(tmp_path):
    path = tmp_path / "c.json"
    image = [[0, 0], [100, 0], [100, 50], [0, 50], [50, 25]]
    world = [[0, 0], [10, 0], [10, 5], [0, 5], [5, 2.5]]
    save_keyframe(path, "clip", 7, image, world, bounds=[0, 0, 10, 5])
    kf = json.loads(path.read_text())["keyframes"][0]
    assert set(kf) == {"frame_id", "image_points", "world_points"}
