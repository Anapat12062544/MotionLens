"""American football, as a sport implementation.

Coordinates: yards. x runs 0-120 along the field (goal lines at 10 and 110),
y runs 0-53.33 across it. A clip's own size goes in its calibration `bounds`;
the constants here are the common default.
"""

import logging

import numpy as np
import polars as pl

from motionlens.analytics import trusted
from motionlens.geometry import line_coefficients
from motionlens.sport import GoldInputs, Sport

log = logging.getLogger("motionlens")

BOUNDS = [0.0, 0.0, 120.0, 53.33]
# README landmark table: NFL hashes 70 ft 9 in from each sideline; college 60 ft.
NFL_HASHES = (23.58, 29.75)
COLLEGE_HASHES = (20.0, 33.33)
HASH_LENGTH = 2.0 / 3.0  # 2 feet, along the field
NUMBER_FROM_SIDELINE = 12.0
GOAL_POST_SPAN = 18.5 / 3.0  # NFL uprights, 18 ft 6 in
GOAL_POST_DEPTH = 1.0


def zones(length: float = 120.0, width: float = 53.33) -> dict[str, list[float]]:
    """Analysis zones as [x1, y1, x2, y2]. End zones stay a 10/120 share of the length."""
    end = 10.0 * length / 120.0
    return {
        "end_zone_low_x": [0.0, 0.0, end, width],
        "end_zone_high_x": [length - end, 0.0, length, width],
    }


ZONES = zones()


def _line_mark(mark_id: str, label: str, p1, p2) -> dict:
    return {"id": mark_id, "kind": "line", "label": label,
            "line": line_coefficients(p1, p2).tolist()}  # fmt: skip


def annotation_markings(length: float = 120.0, width: float = 53.33) -> list[dict]:
    """Lines a click can be assigned to, origin at the low corner. No circles."""
    sx, sy = length / 120.0, width / 53.33
    marks = [
        _line_mark("sideline_low_y", "sideline, low y", (0.0, 0.0), (length, 0.0)),
        _line_mark("sideline_high_y", "sideline, high y", (0.0, width), (length, width)),
        _line_mark("end_line_low_x", "end line, low x", (0.0, 0.0), (0.0, width)),
        _line_mark("end_line_high_x", "end line, high x", (length, 0.0), (length, width)),
        _line_mark("goal_line_low_x", "goal line, low x", (10.0 * sx, 0.0), (10.0 * sx, width)),
        _line_mark("goal_line_high_x", "goal line, high x",
                   (length - 10.0 * sx, 0.0), (length - 10.0 * sx, width)),
        _line_mark("hash_row_nfl_low_y", "NFL hash row, low y",
                   (10.0 * sx, NFL_HASHES[0] * sy), (length - 10.0 * sx, NFL_HASHES[0] * sy)),
        _line_mark("hash_row_nfl_high_y", "NFL hash row, high y",
                   (10.0 * sx, NFL_HASHES[1] * sy), (length - 10.0 * sx, NFL_HASHES[1] * sy)),
        _line_mark("hash_row_college_low_y", "college hash row, low y",
                   (10.0 * sx, COLLEGE_HASHES[0] * sy), (length - 10.0 * sx, COLLEGE_HASHES[0] * sy)),
        _line_mark("hash_row_college_high_y", "college hash row, high y",
                   (10.0 * sx, COLLEGE_HASHES[1] * sy),
                   (length - 10.0 * sx, COLLEGE_HASHES[1] * sy)),
    ]
    for i in range(1, 20):  # 5-yard lines between the goal lines
        x = (10.0 + 5.0 * i) * sx
        marks.append(_line_mark(f"yard_line_{10 + 5 * i}",
                                f"yard line at x={x:.2f}", (x, 0.0), (x, width)))
    return marks


def _scale(length: float, width: float) -> tuple[float, float]:
    return length / 120.0, width / 53.33


def yard_number(x: float, length: float = 120.0) -> int | None:
    """Distance in yards from the nearer goal line, or None outside the playing field."""
    scale = length / 120.0
    goal_low, goal_high = 10.0 * scale, length - 10.0 * scale
    if x < goal_low - 1e-9 or x > goal_high + 1e-9:
        return None
    return round(min(x - goal_low, goal_high - x) / scale)


def yard_lines(length: float = 120.0, width: float = 53.33) -> list[dict]:
    """Every 5-yard line from goal line to goal line, with the marks that identify it.

    Parallel yard lines share the same hash-mark y positions, so the painted
    number (and `x`) is what tells the two "30" lines apart."""
    sx, sy = _scale(length, width)
    hashes = {
        "nfl": [NFL_HASHES[0] * sy, NFL_HASHES[1] * sy],
        "college": [COLLEGE_HASHES[0] * sy, COLLEGE_HASHES[1] * sy],
    }
    number_y = [NUMBER_FROM_SIDELINE * sy, width - NUMBER_FROM_SIDELINE * sy]
    out = []
    for i in range(21):
        x = (10.0 + 5.0 * i) * sx
        number = yard_number(x, length)
        painted = number if number and number % 10 == 0 else None
        out.append({
            "x": x,
            "yard_number": number,
            "painted_number": painted,
            "hash_marks": hashes,
            "number_spots": [[x, y] for y in number_y],
        })
    return out


def labels(length: float = 120.0, width: float = 53.33) -> list[dict]:
    """Yard numbers painted on both sides of the field: 10, 20, 30, 40, 50, 40, 30, 20, 10."""
    return [
        {"text": str(line["painted_number"]), "x": spot[0], "y": spot[1]}
        for line in yard_lines(length, width)
        if line["painted_number"] is not None
        for spot in line["number_spots"]
    ]


def markings(length: float = 120.0, width: float = 53.33, step: float = 1.0) -> list[np.ndarray]:
    """Field markings as world polylines (each (n, 2), points every `step` yards).

    Sidelines, end lines, a yard line every 5 yards from goal line to goal line,
    NFL and college hash marks every yard, and goal posts on the end lines. On
    the default field the goal lines sit 10 yards in from the end lines; a
    different length keeps that proportion."""
    sx, sy = _scale(length, width)

    def seg(a, b):
        n = max(int(np.hypot(b[0] - a[0], b[1] - a[1]) / step), 1) + 1
        return np.linspace(a, b, n)

    out = [seg((0, 0), (length, 0)), seg((length, 0), (length, width)),
           seg((length, width), (0, width)), seg((0, width), (0, 0))]  # fmt: skip
    for i in range(21):  # goal line to goal line, every 5 yards
        x = (10.0 + 5.0 * i) * sx
        out.append(seg((x, 0.0), (x, width)))
    half = HASH_LENGTH * sx / 2
    hash_ys = [y * sy for y in (*NFL_HASHES, *COLLEGE_HASHES)]
    for yard in range(10, 111):  # hash marks every yard, goal line to goal line
        x = yard * sx
        for y in hash_ys:
            out.append(seg((x - half, y), (x + half, y)))
    cy, span = width / 2, GOAL_POST_SPAN * sy / 2
    depth = GOAL_POST_DEPTH * sx
    for x, direction in ((0.0, -1.0), (length, 1.0)):
        y1, y2 = cy - span, cy + span
        out.append(seg((x, y1), (x, y2)))
        out.append(seg((x, y1), (x + direction * depth, y1)))
        out.append(seg((x, y2), (x + direction * depth, y2)))
    return out


def snap_frame(df: pl.DataFrame, still: float = 1.0, moving: float = 2.5) -> int | None:
    """Last frame where the median player speed is below `still` before it first
    exceeds `moving` (yd/s). None if the clip never shows that still-then-move pattern."""
    speed = (
        trusted(df)
        .group_by("frame_id")
        .agg(pl.median("velocity").alias("speed"))
        .drop_nulls()
        .sort("frame_id")
    )
    quiet_before = None
    for frame_id, s in speed.iter_rows():
        if s < still:
            quiet_before = frame_id
        elif s > moving and quiet_before is not None:
            return quiet_before
    return None


def formation(df: pl.DataFrame, snap: int) -> pl.DataFrame:
    """Positions at the snap relative to an estimated line of scrimmage.

    The line is taken as midway between the two group centroids (or the median x
    when groups are unknown). It is an estimate, not a measured ball spot."""
    at = trusted(df).filter(pl.col("frame_id") == snap)
    centroids = at.drop_nulls("group_id").group_by("group_id").agg(pl.mean("world_x"))
    los = centroids["world_x"].mean() if centroids.height == 2 else at["world_x"].median()
    return at.select(
        "video_id", "frame_id", "track_id", "group_id", "world_x", "world_y",
        pl.lit(los).alias("line_of_scrimmage_x"),
        (pl.col("world_x") - los).alias("depth"),
    ).sort("group_id", "world_y")  # fmt: skip


def routes(df: pl.DataFrame, snap: int) -> pl.DataFrame:
    """Each track's path after the snap, relative to where it stood at the snap."""
    d = trusted(df)
    origin = d.filter(pl.col("frame_id") == snap).select(
        "track_id", pl.col("world_x").alias("x0"), pl.col("world_y").alias("y0"),
        pl.col("timestamp_ms").alias("t0"),
    )  # fmt: skip
    return (
        d.filter(pl.col("frame_id") >= snap)
        .join(origin, on="track_id")
        .select(
            "video_id", "frame_id", "track_id", "group_id",
            ((pl.col("timestamp_ms") - pl.col("t0")) / 1000).alias("seconds_after_snap"),
            (pl.col("world_x") - pl.col("x0")).alias("dx"),
            (pl.col("world_y") - pl.col("y0")).alias("dy"),
        )
        .sort("track_id", "frame_id")
    )


def separation(df: pl.DataFrame) -> pl.DataFrame:
    """Distance from each player to the nearest player of another group, per frame."""
    a = (
        trusted(df)
        .drop_nulls("group_id")
        .select("video_id", "frame_id", "track_id", "group_id", "world_x", "world_y")
    )
    return (
        a.join(a, on=["video_id", "frame_id"], suffix="_b")
        .filter(pl.col("group_id") != pl.col("group_id_b"))
        .with_columns(
            (
                (pl.col("world_x") - pl.col("world_x_b")) ** 2
                + (pl.col("world_y") - pl.col("world_y_b")) ** 2
            )
            .sqrt()
            .alias("separation")
        )
        .sort("separation")
        .group_by("video_id", "frame_id", "track_id", "group_id", maintain_order=True)
        .agg(pl.first("track_id_b").alias("nearest_opponent"), pl.first("separation"))
        .sort("frame_id", "track_id")
    )


class AmericanFootball(Sport):
    key = "american_football"
    display_name = "American football"
    units = "yards"
    bounds = BOUNDS

    def markings(self, length: float, width: float) -> list[np.ndarray]:
        return markings(length, width)

    def annotation_markings(self, length: float, width: float) -> list[dict]:
        return annotation_markings(length, width)

    def labels(self, length: float, width: float) -> list[dict]:
        return labels(length, width)

    def yard_lines(self, length: float, width: float) -> list[dict]:
        return yard_lines(length, width)

    def zones(self, length: float, width: float) -> dict[str, list[float]]:
        return zones(length, width)

    def label_others(
        self, df: pl.DataFrame, clusters: dict[int, int], bounds: list[float],
        group_class: str, max_error: float | None,
    ) -> pl.DataFrame:  # fmt: skip
        return df

    def analyses(self, df: pl.DataFrame, inputs: GoldInputs) -> dict[str, pl.DataFrame]:
        tables: dict[str, pl.DataFrame] = {"separation": separation(df)}
        snap = snap_frame(df)
        if snap is None:
            log.warning("no snap found: formation and routes skipped")
        else:
            tables["formation"] = formation(df, snap)
            tables["routes"] = routes(df, snap)
        return tables

    def events(self, df: pl.DataFrame, inputs: GoldInputs) -> dict[str, pl.DataFrame]:
        return {}


implementation = AmericanFootball()
