"""American football reference analyses. Everything sport-specific lives here.

Coordinates: yards. x runs 0-120 along the field (goal lines at 10 and 110),
y runs 0-53.33 across it.
"""

import polars as pl

from motionlens.analytics import trusted

BOUNDS = [0.0, 0.0, 120.0, 53.33]
ZONES = {
    "end_zone_low_x": [0.0, 0.0, 10.0, 53.33],
    "end_zone_high_x": [110.0, 0.0, 120.0, 53.33],
}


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
