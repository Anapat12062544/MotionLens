"""Domain-agnostic gold analytics. Every function takes silver observations and
returns a DataFrame; only rows with a trusted world position are used."""

import numpy as np
import polars as pl
from scipy.cluster.vq import kmeans2

_KEY = ["video_id", "track_id"]


def trusted(df: pl.DataFrame) -> pl.DataFrame:
    return df.filter((pl.col("quality_flag") == "ok") & pl.col("world_x").is_not_null())


def track_summary(df: pl.DataFrame, clusters: int = 4) -> pl.DataFrame:
    """One row per track: extent, distance, speed, and a movement-cluster label."""
    step = (pl.col("world_x").diff() ** 2 + pl.col("world_y").diff() ** 2).sqrt()
    s = (
        trusted(df)
        .sort(*_KEY, "frame_id")
        .group_by(_KEY, maintain_order=True)
        .agg(
            pl.first("entity_class"),
            pl.first("group_id"),
            pl.len().alias("frames"),
            (pl.col("position_source") == "interpolated").mean().alias("interpolated_share"),
            ((pl.max("timestamp_ms") - pl.min("timestamp_ms")) / 1000).alias("duration_s"),
            pl.first("world_x").alias("start_x"),
            pl.first("world_y").alias("start_y"),
            pl.last("world_x").alias("end_x"),
            pl.last("world_y").alias("end_y"),
            # Only steps inside one trajectory segment: never across a tracking gap.
            pl.when(pl.col("segment_id").diff() == 0).then(step).sum().alias("distance"),
            pl.mean("velocity").alias("mean_speed"),
            pl.max("velocity").alias("max_speed"),
        )
        .with_columns(
            (
                (pl.col("end_x") - pl.col("start_x")) ** 2
                + (pl.col("end_y") - pl.col("start_y")) ** 2
            )
            .sqrt()
            .alias("net_displacement")
        )
    )
    k = min(clusters, s.height)
    if k < 2:
        return s.with_columns(pl.lit(None, dtype=pl.Int32).alias("movement_cluster"))
    features = s.select(
        pl.col("end_x") - pl.col("start_x"),
        pl.col("end_y") - pl.col("start_y"),
        "distance",
        pl.col("mean_speed").fill_null(0),
    ).to_numpy()
    features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-9)
    _, labels = kmeans2(features, k, minit="++", seed=0)
    return s.with_columns(pl.Series("movement_cluster", labels.astype(np.int32)))


def occupancy(df: pl.DataFrame, cell: float, seconds_per_row: float) -> pl.DataFrame:
    """Time spent per grid cell and group: the data behind heatmaps and density maps."""
    return (
        trusted(df)
        .with_columns(
            ((pl.col("world_x") / cell).floor() * cell).alias("cell_x"),
            ((pl.col("world_y") / cell).floor() * cell).alias("cell_y"),
        )
        .group_by("video_id", "group_id", "cell_x", "cell_y")
        .agg(pl.len().alias("observations"), pl.n_unique("track_id").alias("tracks"))
        .with_columns((pl.col("observations") * seconds_per_row).alias("seconds"))
        .sort("video_id", "group_id", "cell_x", "cell_y")
    )


def proximity(df: pl.DataFrame, radius: float) -> pl.DataFrame:
    """Pairs of entities within `radius` in the same frame, with closing speed
    (positive = approaching)."""
    a = trusted(df).select(
        "video_id", "frame_id", "timestamp_ms", "track_id", "group_id", "world_x", "world_y"
    )
    pair = ["video_id", "track_id", "track_id_b"]
    # ponytail: O(n^2) per frame. Fine for tens of entities; use a KD-tree for crowds.
    return (
        a.join(a, on=["video_id", "frame_id"], suffix="_b")
        .filter(pl.col("track_id") < pl.col("track_id_b"))
        .with_columns(
            (
                (pl.col("world_x") - pl.col("world_x_b")) ** 2
                + (pl.col("world_y") - pl.col("world_y_b")) ** 2
            )
            .sqrt()
            .alias("distance"),
            (pl.col("group_id") == pl.col("group_id_b")).alias("same_group"),
        )
        .filter(pl.col("distance") <= radius)
        .sort(*pair, "frame_id")
        .with_columns(
            (
                -pl.col("distance").diff().over(pair)
                / (pl.col("timestamp_ms").diff().over(pair) / 1000)
            ).alias("closing_speed")
        )
        .select("video_id", "frame_id", "timestamp_ms", "track_id", "track_id_b",
                "same_group", "distance", "closing_speed")
    )


def group_shape(df: pl.DataFrame) -> pl.DataFrame:
    """Per frame and group: centroid, extent, spread and how aligned the members'
    headings are (1 = all moving the same way, 0 = no common direction)."""
    heading = pl.col("movement_direction").radians()
    return (
        trusted(df)
        .filter(pl.col("group_id").is_not_null())
        .group_by("video_id", "frame_id", "timestamp_ms", "group_id")
        .agg(
            pl.len().alias("members"),
            pl.mean("world_x").alias("centroid_x"),
            pl.mean("world_y").alias("centroid_y"),
            (pl.max("world_x") - pl.min("world_x")).alias("extent_x"),
            (pl.max("world_y") - pl.min("world_y")).alias("extent_y"),
            (pl.col("world_x").var(ddof=0) + pl.col("world_y").var(ddof=0)).sqrt().alias("spread"),
            pl.mean("velocity").alias("mean_speed"),
            (heading.cos().mean() ** 2 + heading.sin().mean() ** 2).sqrt().alias(
                "heading_alignment"
            ),
        )
        .sort("video_id", "frame_id", "group_id")
    )


def zone_events(df: pl.DataFrame, zones: dict[str, list[float]]) -> pl.DataFrame:
    """Enter/exit events for rectangular zones {name: [x1, y1, x2, y2]}.
    A track that is first seen inside a zone produces no enter event."""
    d = trusted(df).sort(*_KEY, "frame_id")
    events = [
        d.with_columns(
            (pl.col("world_x").is_between(x1, x2) & pl.col("world_y").is_between(y1, y2)).alias(
                "inside"
            )
        )
        .filter(pl.col("inside") != pl.col("inside").shift().over(_KEY))
        .select(
            "video_id", "frame_id", "timestamp_ms", "track_id",
            pl.lit(name).alias("zone"),
            pl.when("inside").then(pl.lit("enter")).otherwise(pl.lit("exit")).alias("event"),
        )
        for name, (x1, y1, x2, y2) in zones.items()
    ]
    schema = {"video_id": pl.String, "frame_id": pl.Int64, "timestamp_ms": pl.Float64,
              "track_id": pl.Int64, "zone": pl.String, "event": pl.String}  # fmt: skip
    return pl.concat(events).sort("frame_id") if events else pl.DataFrame(schema=schema)
