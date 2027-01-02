"""Dashboard Debug mode: shared keyframe save path, RMSE, and rejection flags."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from test_rules import VIDEO_ID, _write_play

from motionlens import calibrate, registry
from motionlens.annotate import collect_annotations, constraint_count, save_keyframe
from motionlens.dashboard import (
    calibration_path,
    debug_markings,
    frame_click_xy,
    save_debug_keyframe,
)
from motionlens.geometry import project

H_TRUE = np.linalg.inv(
    np.array([[9.0, -4.0, 300.0], [0.5, -6.0, 700.0], [0.0, -0.004, 1.0]])
)
MAX_RMSE = 1.0


def _image(world):
    return project(np.linalg.inv(H_TRUE), world)


def _landmark_clicks(world):
    image = _image(world)
    return [
        {"image_point": image[i].tolist(), "world": world[i].tolist()}
        for i in range(len(world))
    ]


LANDMARK_WORLD = np.array(
    [[x, y] for x in (0.0, 40.0, 80.0, 120.0) for y in (0.0, 26.0, 53.0)],
    dtype=float,
)


def test_collect_annotations_splits_landmarks_and_markings():
    marks = [
        {"id": "touch", "kind": "line", "label": "touch"},
        {"id": "spot_circle", "kind": "circle", "label": "circle"},
    ]
    identified = [
        {"image_point": [10, 20], "world": [1.5, 2.5]},
        {"image_point": [30, 40], "marking": "touch"},
        {"image_point": [50, 60], "marking": "spot_circle"},
    ]
    image, world, lines, circles = collect_annotations(identified, marks)
    assert image == [[10.0, 20.0]]
    assert world == [[1.5, 2.5]]
    assert lines == [{"image_point": [30.0, 40.0], "marking": "touch"}]
    assert circles == [{"image_point": [50.0, 60.0], "marking": "spot_circle"}]
    assert constraint_count(image, lines, circles) == 4


def test_frame_click_xy_maps_display_coords_back_to_the_frame():
    click = {"x": 160, "y": 90, "width": 320, "height": 180}
    assert frame_click_xy(click, 640, 360) == [320.0, 180.0]
    assert frame_click_xy({"x": 12, "y": 8}, 640, 360) == [12.0, 8.0]


def test_debug_markings_follow_the_active_sport(tmp_path):
    _write_play(tmp_path)
    marks = debug_markings(tmp_path, VIDEO_ID)
    sport = registry.for_calibration(calibrate.load(calibration_path(tmp_path, VIDEO_ID)))
    expected = sport.annotation_markings(*sport.field_size())
    assert [m["id"] for m in marks] == [m["id"] for m in expected]
    assert marks


def test_save_debug_keyframe_writes_through_save_keyframe_and_reports_rmse(tmp_path):
    _write_play(tmp_path)
    path = calibration_path(tmp_path, VIDEO_ID)
    before = json.loads(path.read_text())
    clicks = _landmark_clicks(LANDMARK_WORLD)
    result = save_debug_keyframe(
        tmp_path, VIDEO_ID, 12, clicks, max_rmse=MAX_RMSE, rules=before.get("rules"),
    )
    saved = calibrate.load(path)
    kf = next(k for k in saved["keyframes"] if k["frame_id"] == 12)
    assert kf["image_points"] == [c["image_point"] for c in clicks]
    assert kf["world_points"] == [c["world"] for c in clicks]
    assert result["path"] == str(path)
    assert result["rmse"] < 1e-4
    assert result["save_rmse"] == pytest.approx(result["rmse"])
    assert result["rejected"] is False
    assert result["reason"] is None
    H, error = calibrate.fit_keyframes(saved, MAX_RMSE)[12]
    assert error < 0.05
    assert H.shape == (3, 3)

    # The shared save path writes the same keyframe shape as a direct save_keyframe call.
    other = tmp_path / "direct.json"
    save_keyframe(
        other, VIDEO_ID, 12, kf["image_points"], kf["world_points"],
        units=saved.get("units"), bounds=saved.get("bounds"), rules=saved.get("rules"),
    )
    direct = json.loads(other.read_text())["keyframes"][0]
    assert direct["image_points"] == kf["image_points"]
    assert direct["world_points"] == kf["world_points"]


def _point_on_line(mark: dict, t: float) -> list[float]:
    a, b, c = mark["line"]
    if abs(b) >= abs(a):
        x = 10.0 + 90.0 * t
        return [x, -(a * x + c) / b]
    y = 5.0 + 40.0 * t
    return [-(b * y + c) / a, y]


def test_save_debug_keyframe_accepts_line_and_circle_clicks(tmp_path):
    _write_play(tmp_path)
    path = calibration_path(tmp_path, VIDEO_ID)
    marks = debug_markings(tmp_path, VIDEO_ID)
    identified = []
    for mark in marks:
        if mark["kind"] == "line":
            for t in (0.2, 0.7):
                world = _point_on_line(mark, t)
                identified.append({
                    "image_point": _image([world])[0].tolist(),
                    "marking": mark["id"],
                })
        else:
            cx, cy = mark["center"]
            radius = mark["radius"]
            for ang in (0.0, 1.3, 2.6, 3.9, 5.2):
                world = [cx + radius * np.cos(ang), cy + radius * np.sin(ang)]
                identified.append({
                    "image_point": _image([world])[0].tolist(),
                    "marking": mark["id"],
                })
    # Keep a spread of markings without depending on a sport's full list length.
    identified = identified[:24]
    assert len(identified) >= 8

    result = save_debug_keyframe(tmp_path, VIDEO_ID, 5, identified, max_rmse=MAX_RMSE)
    kf = result["keyframe"]
    assert kf.get("line_annotations") or kf.get("circle_annotations")
    assert result["rejected"] is False
    assert result["rmse"] < 0.05
    loaded = calibrate.load(path)
    saved = next(k for k in loaded["keyframes"] if k["frame_id"] == 5)
    assert saved.get("line_annotations") == kf.get("line_annotations")
    H, error = calibrate.fit_keyframes(
        {**loaded, "keyframes": [saved]}, MAX_RMSE
    )[5]
    assert error < 0.05
    assert H.shape == (3, 3)


def test_rejected_keyframe_is_saved_and_flagged(tmp_path):
    _write_play(tmp_path)
    clicks = _landmark_clicks(LANDMARK_WORLD)
    inconsistent = []
    for i, click in enumerate(clicks):
        world = list(click["world"])
        world[0 if i % 2 == 0 else 1] += 25.0 if i % 2 == 0 else -20.0
        inconsistent.append({"image_point": click["image_point"], "world": world})
    result = save_debug_keyframe(
        tmp_path, VIDEO_ID, 8, inconsistent, max_rmse=MAX_RMSE,
    )
    path = calibration_path(tmp_path, VIDEO_ID)
    saved = calibrate.load(path)
    assert any(k["frame_id"] == 8 for k in saved["keyframes"])
    assert result["rejected"] is True
    assert result["reason"]
    assert "rejected" in result["reason"]
    with pytest.raises(ValueError, match="rejected"):
        calibrate.fit_keyframes(
            {**saved, "keyframes": [k for k in saved["keyframes"] if k["frame_id"] == 8]},
            MAX_RMSE,
        )


def test_too_few_constraints_are_not_saved(tmp_path):
    _write_play(tmp_path)
    path = calibration_path(tmp_path, VIDEO_ID)
    before = path.read_text()
    clicks = _landmark_clicks(LANDMARK_WORLD[:3])
    with pytest.raises(ValueError, match="8 constraints"):
        save_debug_keyframe(tmp_path, VIDEO_ID, 3, clicks, max_rmse=MAX_RMSE)
    assert path.read_text() == before


def test_dashboard_debug_mode_shows_the_frame_selector(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    _write_play(tmp_path)
    monkeypatch.setattr(sys, "argv", ["dashboard.py", str(tmp_path)])
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "src" / "motionlens" / "dashboard.py"),
        default_timeout=30,
    )
    app.run()
    assert not app.exception
    modes = [radio for radio in app.sidebar.radio if radio.label == "Mode"]
    assert modes and list(modes[0].options) == ["Viewer", "Debug"]
    modes[0].set_value("Debug").run()
    assert not app.exception
    frames = [box for box in app.number_input if box.label == "Frame"]
    assert frames
    assert any(btn.label == "Save keyframe" for btn in app.button)
