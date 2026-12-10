"""Per-track trajectories: gap filling, smoothing, speed, acceleration, direction."""

import numpy as np
import polars as pl
from scipy.signal import savgol_filter

from motionlens.config import Config
from motionlens.schema import OBSERVATION_SCHEMA


def build(df: pl.DataFrame, cfg: Config, fps: float, stride: int = 1) -> pl.DataFrame:
    """Only rows flagged `ok` take part. world_x/y become the smoothed position;
    world_x_raw/y_raw keep the projected one. Gaps up to cfg.max_gap_frames are
    filled with rows marked `interpolated`; longer gaps split the trajectory."""
    parts = [
        _one_track(t.sort("frame_id"), cfg, fps, stride)
        for _, t in df.group_by("video_id", "track_id", maintain_order=True)
    ]
    return pl.concat(parts).sort("frame_id", "track_id") if parts else df


def _one_track(t: pl.DataFrame, cfg: Config, fps: float, stride: int) -> pl.DataFrame:
    is_ok = pl.col("quality_flag") == "ok"
    good, rest = t.filter(is_ok), t.filter(~is_ok)
    if good.height == 0:
        return t
    f = good["frame_id"].to_numpy()
    x, y = good["world_x_raw"].to_numpy(), good["world_y_raw"].to_numpy()
    n = len(f)
    sx, sy = x.copy(), y.copy()
    v, a, d = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    taken = t["frame_id"].to_numpy()
    filled = []

    breaks = np.flatnonzero(np.diff(f) > cfg.max_gap_frames * stride) + 1
    for seg in np.split(np.arange(n), breaks):
        grid = np.arange(f[seg][0], f[seg][-1] + 1, stride)
        gx, gy = np.interp(grid, f[seg], x[seg]), np.interp(grid, f[seg], y[seg])
        if len(grid) >= 5 and cfg.smooth_window >= 5:
            window = min(cfg.smooth_window, len(grid))
            window -= window % 2 == 0  # must be odd
            gx, gy = savgol_filter(gx, window, 2), savgol_filter(gy, window, 2)
        gv = ga = gd = np.full(len(grid), np.nan)
        if len(grid) >= 2:
            seconds = grid / fps
            vx, vy = np.gradient(gx, seconds), np.gradient(gy, seconds)
            gv = np.hypot(vx, vy)
            ga = np.gradient(gv, seconds)
            gd = np.degrees(np.arctan2(vy, vx))
        at = np.searchsorted(grid, f[seg])
        sx[seg], sy[seg], v[seg], a[seg], d[seg] = gx[at], gy[at], gv[at], ga[at], gd[at]
        new = ~np.isin(grid, taken)
        filled.append((grid[new], gx[new], gy[new], gv[new], ga[new], gd[new]))

    good = good.with_columns(
        pl.Series("world_x", sx),
        pl.Series("world_y", sy),
        pl.Series("velocity", v).fill_nan(None),
        pl.Series("acceleration", a).fill_nan(None),
        pl.Series("movement_direction", d).fill_nan(None),
        # A speed no entity can reach means the track jumped or the projection is off.
        pl.when(pl.Series(v) > cfg.max_speed)
        .then(pl.lit("unreliable"))
        .otherwise("quality_flag")
        .alias("quality_flag"),
    )

    grid, gx, gy, gv, ga, gd = (np.concatenate(c) for c in zip(*filled))
    k = len(grid)
    first = good.row(0, named=True)
    data = {c: [None] * k for c in OBSERVATION_SCHEMA}
    for c in ("video_id", "scene_id", "track_id", "entity_class", "group_id", "calibration_id"):
        data[c] = [first[c]] * k
    data |= {
        "frame_id": grid, "timestamp_ms": grid * 1000.0 / fps,
        "world_x": gx, "world_y": gy, "velocity": gv, "acceleration": ga,
        "movement_direction": gd,
        "position_source": ["interpolated"] * k, "quality_flag": ["ok"] * k,
    }  # fmt: skip
    interpolated = pl.DataFrame(data, schema=OBSERVATION_SCHEMA).with_columns(
        pl.col("velocity", "acceleration", "movement_direction").fill_nan(None)
    )
    return pl.concat([good, interpolated, rest])
