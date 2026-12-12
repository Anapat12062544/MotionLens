"""American football, as a sport implementation.

Coordinates: yards. x runs 0-120 along the field (goal lines at 10 and 110),
y runs 0-53.33 across it. A clip's own size goes in its calibration `bounds`;
the constants here are the common default.
"""

import logging

import numpy as np
import polars as pl

from motionlens.analytics import trusted
from motionlens.sport import GoldInputs, Sport

log = logging.getLogger("motionlens")

BOUNDS = [0.0, 0.0, 120.0, 53.33]


def zones(length: float = 120.0, width: float = 53.33) -> dict[str, list[float]]:
    """Analysis zones as [x1, y1, x2, y2]. End zones stay a 10/120 share of the length."""
    end = 10.0 * length / 120.0
    return {
        "end_zone_low_x": [0.0, 0.0, end, width],
        "end_zone_high_x": [length - end, 0.0, length, width],
    }


ZONES = zones()


def markings(length: float = 120.0, width: float = 53.33, step: float = 1.0) -> list[np.ndarray]:
    """Field markings as world polylines (each (n, 2), points every `step` yards).

    Sidelines, end lines, and a yard line every 5 yards from goal line to goal
    line. On the default field the goal lines sit 10 yards in from the end lines;
    a different length keeps that proportion."""
    scale = length / 120.0

    def seg(a, b):
        n = max(int(np.hypot(b[0] - a[0], b[1] - a[1]) / step), 1) + 1
        return np.linspace(a, b, n)

    out = [seg((0, 0), (length, 0)), seg((length, 0), (length, width)),
           seg((length, width), (0, width)), seg((0, width), (0, 0))]  # fmt: skip
    for i in range(21):  # goal line to goal line, every 5 yards
        x = (10.0 + 5.0 * i) * scale
        out.append(seg((x, 0.0), (x, width)))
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
    units = "yards"
    bounds = BOUNDS

    def markings(self, length: float, width: float) -> list[np.ndarray]:
        return markings(length, width)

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
