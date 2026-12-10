"""Association football (soccer) reference analyses. Everything sport-specific lives here.

Coordinates: metres. x runs 0-105 along the pitch (goal lines at 0 and 105),
y runs 0-68 across it. Real pitches vary (100-110 x 64-75 m): a clip's own size
goes in its calibration `bounds`; the constants here are the common default.
"""

import numpy as np
import polars as pl

from motionlens.analytics import trusted

BOUNDS = [0.0, 0.0, 105.0, 68.0]


def zones(length: float = 105.0, width: float = 68.0) -> dict[str, list[float]]:
    """Analysis zones as [x1, y1, x2, y2] for a pitch of the given size."""
    y1, y2 = width / 2 - 20.16, width / 2 + 20.16
    third = length / 3
    return {
        "penalty_area_low_x": [0.0, y1, 16.5, y2],
        "penalty_area_high_x": [length - 16.5, y1, length, y2],
        "third_low_x": [0.0, 0.0, third, width],
        "third_middle": [third, 0.0, 2 * third, width],
        "third_high_x": [2 * third, 0.0, length, width],
    }


ZONES = zones()


def markings(length: float = 105.0, width: float = 68.0, step: float = 0.25) -> list[np.ndarray]:
    """Pitch markings as world polylines (each (n, 2), points every `step` metres).

    Fixed IFAB distances, measured from the goal lines and the centre of the
    width, so a pitch of any length and width draws correctly. Used both to draw
    the bird's-eye view and to lock the calibration onto the visible lines."""
    L, W, cy = length, width, width / 2

    def seg(a, b):
        n = max(int(np.hypot(b[0] - a[0], b[1] - a[1]) / step), 1) + 1
        return np.linspace(a, b, n)

    def arc(cx, cyy, r, t0=0.0, t1=2 * np.pi):
        t = np.linspace(t0, t1, max(int(r * abs(t1 - t0) / step), 8) + 1)
        return np.c_[cx + r * np.cos(t), cyy + r * np.sin(t)]

    def rect(x0, y0, x1, y1):
        return [seg((x0, y0), (x1, y0)), seg((x1, y0), (x1, y1)), seg((x1, y1), (x0, y1))]

    out = [seg((0, 0), (L, 0)), seg((L, 0), (L, W)), seg((L, W), (0, W)), seg((0, W), (0, 0)),
           seg((L / 2, 0), (L / 2, W)), arc(L / 2, cy, 9.15)]  # fmt: skip
    # The penalty arc ("D") is the part of the 9.15 m circle round the spot outside the area.
    t = np.arccos(5.5 / 9.15)
    for gx, d in ((0.0, 1.0), (L, -1.0)):  # goal line x, direction into the pitch
        out += rect(gx, cy - 20.16, gx + d * 16.5, cy + 20.16)
        out += rect(gx, cy - 9.16, gx + d * 5.5, cy + 9.16)
        out.append(arc(gx + d * 11, cy, 9.15, -t, t) if d > 0 else arc(gx - 11, cy, 9.15, np.pi - t, np.pi + t))
    return out


def formation(df: pl.DataFrame, lines: int = 3) -> pl.DataFrame:
    """One row per track: mean position relative to its team's centroid, the line
    it plays in (0 = lowest x) and the team's shape, e.g. "4-3-3".

    ponytail: lines are cut at the largest gaps in mean depth. The shape reads
    from low x to high x because attacking direction is unknown; the goalkeeper
    and any referee clustered into the team are counted; a player whose track
    broke counts once per fragment. Needs identity (re-id) to do better."""
    team = ["video_id", "group_id"]
    frame = ["video_id", "frame_id", "group_id"]
    players = (
        trusted(df)
        .drop_nulls("group_id")
        .with_columns(
            (pl.col("world_x") - pl.mean("world_x").over(frame)).alias("depth"),
            (pl.col("world_y") - pl.mean("world_y").over(frame)).alias("width"),
        )
        .group_by(*team, "track_id")
        .agg(pl.mean("depth"), pl.mean("width"), pl.len().alias("frames"))
        # ponytail: drops short fragments (under a fifth of the team's longest track)
        # so one player is not counted many times. Stitching fragments needs re-id.
        .filter(pl.col("frames") >= 0.2 * pl.max("frames").over(team))
        .sort(*team, "depth")
    )
    parts = []
    for _, t in players.group_by(team, maintain_order=True):
        line = np.zeros(t.height, dtype=np.int32)
        if t.height > lines:
            cuts = np.sort(np.argsort(np.diff(t["depth"].to_numpy()))[-(lines - 1) :])
            line = np.searchsorted(cuts, np.arange(t.height), side="left").astype(np.int32)
        shape = "-".join(str(n) for n in np.bincount(line))
        parts.append(t.with_columns(pl.Series("line", line), pl.lit(shape).alias("shape")))
    if not parts:
        return players.with_columns(
            pl.lit(None, pl.Int32).alias("line"), pl.lit(None, pl.String).alias("shape")
        )
    return pl.concat(parts)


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
