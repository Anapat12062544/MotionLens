"""Sport interface, registry, and the two implementations."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from motionlens import american_football, registry, soccer, stages
from motionlens.config import Config, load
from motionlens.sport import GoldInputs, Sport

ROOT = Path(__file__).resolve().parents[1]


def _inputs(tmp_path: Path, bounds: list[float]) -> GoldInputs:
    bronze, silver = tmp_path / "bronze", tmp_path / "silver"
    bronze.mkdir(parents=True, exist_ok=True)
    silver.mkdir(parents=True, exist_ok=True)
    return GoldInputs(bounds=bounds, fps=30.0, bronze=bronze, silver=silver)


def _players(frames: list[tuple[int, float]]) -> pl.DataFrame:
    """Two opponents. `frames` is (frame_id, speed). Positions step one yard per frame."""
    rows = []
    for frame_id, speed in frames:
        for track_id, group, x, y in ((1, "a", 40.0, 10.0), (2, "b", 60.0, 40.0)):
            rows.append({
                "video_id": "v", "frame_id": frame_id, "track_id": track_id, "group_id": group,
                "quality_flag": "ok", "world_x": x + frame_id, "world_y": y,
                "velocity": speed, "timestamp_ms": float(frame_id * 100),
            })  # fmt: skip
    return pl.DataFrame(rows)


def test_both_sports_implement_the_interface(tmp_path):
    for sport in (soccer.implementation, american_football.implementation):
        assert isinstance(sport, Sport)
        length, width = sport.field_size()
        assert (length, width) == (sport.bounds[2] - sport.bounds[0], sport.bounds[3] - sport.bounds[1])
        lines = sport.markings(length, width)
        assert len(lines) >= 4
        assert all(m.ndim == 2 and m.shape[1] == 2 and np.isfinite(m).all() for m in lines)
        zones = sport.zones(length, width)
        assert zones
        for box in zones.values():
            x1, y1, x2, y2 = box
            assert x1 < x2 and y1 < y2
            assert x1 >= -1e-6 and y1 >= -1e-6 and x2 <= length + 1e-6 and y2 <= width + 1e-6
        inputs = _inputs(tmp_path / sport.key, list(sport.bounds))
        tables = sport.analyses(_players([(0, 0.0)]), inputs)
        assert tables and all(isinstance(t, pl.DataFrame) for t in tables.values())
        assert sport.events(_players([(0, 0.0)]), inputs) == {}


def test_registry_maps_rules_names_and_falls_back_when_they_are_missing():
    assert registry.get("soccer") is soccer.implementation
    assert registry.get("american_football") is american_football.implementation
    assert registry.get(None) is american_football.implementation
    assert registry.for_calibration({}) is american_football.implementation
    assert registry.for_calibration({"rules": None}) is american_football.implementation
    assert registry.for_calibration({"rules": "soccer"}) is soccer.implementation
    with pytest.raises(ValueError, match="unknown rules"):
        registry.get("curling")
    listed = registry.list_sports()
    assert [sport.key for sport in listed] == ["soccer", "american_football"]
    assert [sport.display_name for sport in listed] == [
        soccer.implementation.display_name, american_football.implementation.display_name,
    ]


def test_config_does_not_name_a_sport():
    assert "domain" not in Config.__dataclass_fields__
    cfg = load(ROOT / "configs" / "default.yaml")
    assert isinstance(cfg, Config)


def test_markings_follow_the_calibration_rules_and_its_origin():
    pitch = stages.markings({"rules": "soccer", "bounds": [0, 0, 105, 68]})
    assert len(pitch) == 20
    # No rules entry: American football, goal line 10 yards in, then shifted to the bounds origin.
    shifted = stages.markings({"bounds": [10, 0, 130, 53.33]})
    assert any(np.allclose(line[:, 0], 20.0) and line[:, 1].max() - line[:, 1].min() > 50 for line in shifted)
    fallback = stages.markings({})
    assert any(np.allclose(line[:, 0], 10.0) and line[:, 1].max() - line[:, 1].min() > 50 for line in fallback)


def test_pitch_defaults_zones_and_analyses(tmp_path):
    sport = soccer.implementation
    assert sport.units == "metres"
    assert sport.bounds == [0.0, 0.0, 105.0, 68.0]
    assert sport.field_size() == (105.0, 68.0)
    zones = sport.zones(105.0, 68.0)
    assert zones["penalty_area_low_x"] == pytest.approx([0.0, 13.84, 16.5, 54.16])
    assert zones["penalty_area_high_x"][0] == pytest.approx(88.5)
    assert zones["third_middle"][0] == pytest.approx(35.0)
    # Three lines, the gaps between them larger than the gaps inside them.
    xs = [20, 21, 22, 23, 45, 46, 47, 70, 71, 72]
    df = pl.DataFrame({
        "video_id": "v", "frame_id": 0, "group_id": "a", "quality_flag": "ok",
        "track_id": range(len(xs)), "world_x": [float(x) for x in xs], "world_y": 34.0,
    })  # fmt: skip
    tables = sport.analyses(df, _inputs(tmp_path, sport.bounds))
    assert set(tables) == {"separation", "formation"}
    assert tables["formation"]["shape"][0] == "4-3-3"


def test_pitch_names_a_goalkeeper_and_a_bystander():
    def rows(track_id, x, group):
        return pl.DataFrame({
            "track_id": [track_id] * 30, "entity_class": ["person"] * 30,
            "group_id": pl.Series([group] * 30, dtype=pl.String), "quality_flag": ["ok"] * 30,
            "world_x": [float(x)] * 30, "world_y": [34.0] * 30,
        })  # fmt: skip

    df = pl.concat([rows(1, 4, None), rows(2, -3, "group_0")])
    out = soccer.implementation.label_others(df, {1: 0, 2: 1}, soccer.BOUNDS, "person", None)
    got = {t: (e, g) for t, e, g in out.select("track_id", "entity_class", "group_id").unique().iter_rows()}
    assert got[1] == ("goalkeeper", None)
    assert got[2] == ("bystander", None)


def test_pitch_events_use_the_ball_and_the_scoreboard(tmp_path):
    inputs = _inputs(tmp_path, soccer.BOUNDS)
    overlay = pl.DataFrame(
        [(f, 1, 75, 24, 105, 33, 18 - abs(f - 60)) for f in range(52, 69)],
        schema={"frame_id": pl.Int64, "region": pl.Int32, "x": pl.Int32, "y": pl.Int32,
                "w": pl.Int32, "h": pl.Int32, "strong_pixels": pl.Int32}, orient="row",
    )  # fmt: skip
    overlay.write_parquet(inputs.bronze / "overlay_changes.parquet")
    frames = np.arange(20, 41)
    pl.DataFrame({"frame_id": frames, "source": "observed",
                  "world_x": 83.0 + (frames - 20), "world_y": 34.0}).write_parquet(
        inputs.silver / "ball.parquet")  # fmt: skip
    obs = pl.DataFrame(schema={"frame_id": pl.Int64, "track_id": pl.Int64, "group_id": pl.String,
                               "world_x": pl.Float64, "world_y": pl.Float64,
                               "quality_flag": pl.String, "entity_class": pl.String})  # fmt: skip
    goals = soccer.implementation.events(obs, inputs)["goals"]
    assert goals.height == 1 and goals["status"][0] == "confirmed"
    assert goals["frame_id"][0] == 40 and goals["goal_end"][0] == "high_x"


def test_gridiron_defaults_and_zones_scale():
    sport = american_football.implementation
    assert sport.units == "yards"
    assert sport.bounds == [0.0, 0.0, 120.0, 53.33]
    assert sport.field_size() == (120.0, 53.33)
    assert american_football.zones() == {
        "end_zone_low_x": [0.0, 0.0, 10.0, 53.33],
        "end_zone_high_x": [110.0, 0.0, 120.0, 53.33],
    }
    assert sport.zones(*sport.field_size()) == american_football.zones()
    assert sport.zones(60.0, 26.665)["end_zone_low_x"][2] == pytest.approx(5.0)
    lines = sport.markings(120.0, 53.33)
    assert any(np.allclose(line[:, 0], 10.0) and line[:, 1].max() - line[:, 1].min() > 50 for line in lines)
    assert any(np.allclose(line[:, 0], 110.0) and line[:, 1].max() - line[:, 1].min() > 50 for line in lines)
    assert sum(np.allclose(line[:, 0], line[0, 0]) and 10 <= line[0, 0] <= 110 for line in lines) == 21


def test_gridiron_marking_geometry_and_yard_line_identity():
    sport = american_football.implementation
    length, width = 120.0, 53.33
    lines = sport.yard_lines(length, width)
    assert [round(line["x"], 5) for line in lines] == [10.0 + 5.0 * i for i in range(21)]
    assert [line["yard_number"] for line in lines] == [
        0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 45, 40, 35, 30, 25, 20, 15, 10, 5, 0,
    ]
    painted = [(line["x"], line["painted_number"]) for line in lines if line["painted_number"]]
    assert painted == [
        (20.0, 10), (30.0, 20), (40.0, 30), (50.0, 40), (60.0, 50),
        (70.0, 40), (80.0, 30), (90.0, 20), (100.0, 10),
    ]
    thirties = [line for line in lines if line["painted_number"] == 30]
    assert [line["x"] for line in thirties] == [40.0, 80.0]
    for line in lines:
        assert line["hash_marks"]["nfl"] == pytest.approx([23.58, 29.75])
        assert line["hash_marks"]["college"] == pytest.approx([20.0, 33.33])
        assert line["number_spots"] == [[line["x"], 12.0], [line["x"], pytest.approx(41.33)]]
    labels = sport.labels(length, width)
    assert [lab["text"] for lab in labels[::2]] == ["10", "20", "30", "40", "50", "40", "30", "20", "10"]
    markings = sport.markings(length, width)
    hash_ys = {round(float(m[0, 1]), 2) for m in markings if np.allclose(m[:, 1], m[0, 1]) and m[:, 0].max() - m[:, 0].min() < 1.0}
    assert {23.58, 29.75, 20.0, 33.33} <= hash_ys
    posts = [m for m in markings if np.allclose(m[:, 0], 0.0) or np.allclose(m[:, 0], 120.0)]
    assert posts
    assert any(np.allclose(m[:, 0], 0.0) and m[:, 1].max() - m[:, 1].min() > 5 for m in markings)
    assert any(np.allclose(m[:, 0], 120.0) and m[:, 1].max() - m[:, 1].min() > 5 for m in markings)
    scaled = sport.yard_lines(60.0, 26.665)
    assert scaled[0]["x"] == pytest.approx(5.0)
    assert scaled[2]["hash_marks"]["nfl"][0] == pytest.approx(11.79)


def test_birds_eye_figure_draws_sport_markings_to_scale():
    from motionlens.dashboard import birds_eye_figure

    fig = birds_eye_figure({"bounds": [0, 0, 120, 53.33]})
    assert fig.layout.yaxis.scaleanchor == "x"
    assert fig.layout.yaxis.scaleratio == 1
    texts = {a.text for a in fig.layout.annotations}
    assert {"10", "20", "30", "40", "50"} <= texts
    paths = [s for s in fig.layout.shapes if s.type == "path"]
    rects = [s for s in fig.layout.shapes if s.type == "rect"]
    assert len(paths) >= 25
    assert len(rects) >= 3  # field plus the two end zones
    yard = [s.path for s in paths if s.path.startswith("M 10.0000,")]
    assert yard
    shifted = birds_eye_figure({"rules": "soccer", "bounds": [0, 0, 105, 68]})
    assert shifted.layout.yaxis.scaleanchor == "x"
    assert shifted.layout.yaxis.scaleratio == 1


def test_gridiron_formation_and_routes_are_measured_from_the_snap(tmp_path):
    df = _players([(0, 0.2), (1, 0.2), (2, 4.0)])
    assert american_football.snap_frame(df) == 1
    formed = american_football.formation(df, 1)
    assert formed["line_of_scrimmage_x"][0] == pytest.approx(51.0)
    assert formed.filter(pl.col("track_id") == 1)["depth"][0] == pytest.approx(-10.0)
    routed = american_football.routes(df, 1)
    at_snap = routed.filter(pl.col("frame_id") == 1)
    assert set(at_snap["seconds_after_snap"]) == {0.0}
    assert at_snap["dx"].abs().max() == pytest.approx(0.0) and at_snap["dy"].abs().max() == pytest.approx(0.0)
    later = routed.filter((pl.col("track_id") == 1) & (pl.col("frame_id") == 2))
    assert later["seconds_after_snap"][0] == pytest.approx(0.1)
    assert later["dx"][0] == pytest.approx(1.0) and later["dy"][0] == pytest.approx(0.0)
    apart = american_football.separation(df).filter(pl.col("frame_id") == 0)
    assert apart["separation"][0] == pytest.approx(np.hypot(20.0, 30.0))
    assert set(apart["nearest_opponent"]) == {1, 2}

    tables = american_football.implementation.analyses(df, _inputs(tmp_path, american_football.BOUNDS))
    assert set(tables) == {"separation", "formation", "routes"}
    # No still-then-move pattern: formation and routes are not invented.
    moving = df.with_columns(pl.lit(4.0).alias("velocity"))
    assert american_football.snap_frame(moving) is None
    assert set(american_football.implementation.analyses(moving, _inputs(tmp_path, american_football.BOUNDS))) == {
        "separation"
    }
    assert american_football.implementation.label_others(
        df, {1: 0}, american_football.BOUNDS, "person", None
    ).equals(df)


def test_synthetic_clip_names_its_rules(tmp_path):
    from motionlens.synthetic import make_demo

    _, calibration, _, _ = make_demo(tmp_path, size=(160, 90), n_frames=3)
    cal = json.loads(Path(calibration).read_text())
    assert registry.for_calibration(cal) is soccer.implementation
    assert cal["rules"] == "soccer"
