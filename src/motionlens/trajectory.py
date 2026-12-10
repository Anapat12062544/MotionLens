"""Per-track trajectories: validated observations -> segments -> filtered positions -> motion.

    raw positions (world_x_raw/y_raw, kept untouched)
    -> quality: only rows the calibration trusts (`ok`) take part
    -> outliers: a position the motion model cannot explain is rejected
    -> segments: a gap longer than max_gap_frames, or a run of rejections (the
       tracker gave the id to someone else), ends the trajectory; a new one starts
    -> filtering: constant-velocity Kalman filter + RTS smoother (default), or
       Savitzky-Golay, or none
    -> short gaps inside a segment get `interpolated` rows; long ones get nothing
    -> velocity, acceleration, direction from the filtered positions and timestamps

Rows that are part of a trajectory carry its `segment_id`; a viewer must never
draw a line between rows of different segments.
"""

import numpy as np
import polars as pl
from scipy.signal import savgol_filter

from motionlens.config import Config
from motionlens.schema import OBSERVATION_SCHEMA

GATE = 13.8  # chi-square, 2 degrees of freedom, 99.9 %: beyond this a position is an outlier
NOISE = ("_r_xx", "_r_xy", "_r_yy")  # optional per-row measurement covariance, world units^2


def build(df: pl.DataFrame, cfg: Config, fps: float, stride: int = 1) -> pl.DataFrame:
    """world_x/y become the filtered position; world_x_raw/y_raw keep the projected one."""
    parts = [
        _one_track(t.sort("frame_id"), cfg, fps, stride)
        for _, t in df.group_by("video_id", "track_id", maintain_order=True)
    ]
    out = pl.concat(parts, how="diagonal_relaxed") if parts else df
    return out.drop([c for c in NOISE if c in out.columns]).sort("frame_id", "track_id")


def _covariances(good: pl.DataFrame, cfg: Config) -> np.ndarray:
    if all(c in good.columns for c in NOISE):
        xx, xy, yy = (good[c].to_numpy().astype(float) for c in NOISE)
        R = np.stack([np.stack([xx, xy], -1), np.stack([xy, yy], -1)], -2)
        if np.isfinite(R).all():
            return R
    return np.broadcast_to(np.eye(2) * cfg.position_noise**2, (good.height, 2, 2)).copy()


def segment(t: np.ndarray, z: np.ndarray, R: np.ndarray, frames: np.ndarray, cfg: Config,
            stride: int) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(segment number per observation, -1 = rejected outlier; accepted mask).

    A forward constant-velocity Kalman filter predicts each position; one that
    falls outside the gate is rejected. `switch_frames` rejections in a row mean
    the id now follows someone else: the segment ends before the first of them
    and a new one starts there. A gap over max_gap_frames also starts a new one."""
    n = len(t)
    seg = np.full(n, -1)
    current, i = 0, 0
    q = cfg.motion_noise**2
    while i < n:
        x = np.r_[z[i], 0.0, 0.0]
        P = np.diag([R[i, 0, 0], R[i, 1, 1], 100.0, 100.0])
        seg[i] = current
        rejected: list[int] = []
        last = i
        j = i + 1
        while j < n:
            if frames[j] - frames[last] > cfg.max_gap_frames * stride + stride:
                break
            dt = t[j] - t[last]
            F = np.eye(4)
            F[0, 2] = F[1, 3] = dt
            Q = q * np.kron(np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]), np.eye(2))
            xp, Pp = F @ x, F @ P @ F.T + Q
            S = Pp[:2, :2] + R[j]
            nu = z[j] - xp[:2]
            if nu @ np.linalg.solve(S, nu) > GATE and j - i > 1:  # never gate the 2nd point
                rejected.append(j)
                if len(rejected) >= cfg.switch_frames:
                    break
                j += 1
                continue
            for r in rejected:  # isolated outliers: left out, the segment goes on
                seg[r] = -1
            rejected = []
            K = Pp[:, :2] @ np.linalg.inv(S)
            x, P = xp + K @ nu, (np.eye(4) - K[:, :2] @ np.eye(2, 4)) @ Pp
            seg[j], last = current, j
            j += 1
        # Next segment starts at the first rejection of a run, or after the gap.
        nxt = rejected[0] if len(rejected) >= cfg.switch_frames else j
        current += 1
        i = nxt
    return seg, seg >= 0


def _rts(t: np.ndarray, z: np.ndarray, R: np.ndarray, has: np.ndarray, q: float) -> np.ndarray:
    """Kalman filter + Rauch-Tung-Striebel smoother over a time grid. `has` marks
    grid points with a measurement. Returns (n, 4) states: x, y, vx, vy."""
    n = len(t)
    first = np.flatnonzero(has)[0]
    xs, Ps, xp_s, Pp_s, Fs = (np.zeros((n, 4)), np.zeros((n, 4, 4)), np.zeros((n, 4)),
                              np.zeros((n, 4, 4)), np.zeros((n, 4, 4)))  # fmt: skip
    x = np.r_[z[first], 0.0, 0.0]
    P = np.diag([R[first, 0, 0], R[first, 1, 1], 100.0, 100.0])
    for k in range(n):
        dt = t[k] - t[k - 1] if k else 0.0
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        Q = q * np.kron(np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]]), np.eye(2))
        xp, Pp = (F @ x, F @ P @ F.T + Q) if k else (x, P)
        if has[k] and k != first:  # the first measurement is the initial state
            S = Pp[:2, :2] + R[k]
            K = Pp[:, :2] @ np.linalg.inv(S)
            x, P = xp + K @ (z[k] - xp[:2]), Pp - K @ Pp[:2, :]
        else:
            x, P = xp, Pp
        xs[k], Ps[k], xp_s[k], Pp_s[k], Fs[k] = x, P, xp, Pp, F
    for k in range(n - 2, -1, -1):
        C = Ps[k] @ Fs[k + 1].T @ np.linalg.inv(Pp_s[k + 1])
        xs[k] = xs[k] + C @ (xs[k + 1] - xp_s[k + 1])
        Ps[k] = Ps[k] + C @ (Ps[k + 1] - Pp_s[k + 1]) @ C.T
    return xs


def _one_track(t: pl.DataFrame, cfg: Config, fps: float, stride: int) -> pl.DataFrame:
    is_ok = pl.col("quality_flag") == "ok"
    good, rest = t.filter(is_ok), t.filter(~is_ok)
    if good.height == 0:
        return t
    f = good["frame_id"].to_numpy()
    sec = good["timestamp_ms"].to_numpy() / 1000.0
    z = good.select("world_x_raw", "world_y_raw").to_numpy().astype(float)
    R = _covariances(good, cfg)
    seg, accepted = segment(sec, z, R, f, cfg, stride)

    taken = t["frame_id"].to_numpy()
    n = len(f)
    sx, sy = z[:, 0].copy(), z[:, 1].copy()
    v, a, d = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    filled = []
    for s in np.unique(seg[accepted]):
        idx = np.flatnonzero(seg == s)
        grid = np.arange(f[idx[0]], f[idx[-1]] + 1, stride)
        gt = grid / fps  # timestamps of the grid (frame_id / fps, as in ingest)
        at = np.searchsorted(grid, f[idx])
        has = np.zeros(len(grid), bool)
        has[at] = True
        gz = np.full((len(grid), 2), np.nan)
        gz[at] = z[idx]
        gR = np.broadcast_to(np.eye(2), (len(grid), 2, 2)).copy()
        gR[at] = R[idx]
        if cfg.smoother == "kalman" and len(idx) >= 2:
            state = _rts(gt, gz, gR, has, cfg.motion_noise**2)
            gx, gy, vx, vy = state.T
        else:
            gx, gy = np.interp(grid, f[idx], z[idx, 0]), np.interp(grid, f[idx], z[idx, 1])
            if cfg.smoother == "savgol" and len(grid) >= 5 and cfg.smooth_window >= 5:
                w = min(cfg.smooth_window, len(grid))
                w -= w % 2 == 0  # must be odd
                gx, gy = savgol_filter(gx, w, 2), savgol_filter(gy, w, 2)
            vx = np.gradient(gx, gt) if len(grid) >= 2 else np.full(len(grid), np.nan)
            vy = np.gradient(gy, gt) if len(grid) >= 2 else np.full(len(grid), np.nan)
        gv = np.hypot(vx, vy)
        ga = np.gradient(gv, gt) if len(grid) >= 2 else np.full(len(grid), np.nan)
        gd = np.degrees(np.arctan2(vy, vx))
        sx[idx], sy[idx], v[idx], a[idx], d[idx] = gx[at], gy[at], gv[at], ga[at], gd[at]
        new = ~has & ~np.isin(grid, taken)  # never fabricate a row where one was observed
        filled.append(
            (grid[new], gx[new], gy[new], gv[new], ga[new], gd[new], np.full(new.sum(), s))
        )

    seg_col = np.where(accepted, seg, -1)
    good = good.with_columns(
        pl.Series("world_x", sx),
        pl.Series("world_y", sy),
        pl.Series("velocity", v).fill_nan(None),
        pl.Series("acceleration", a).fill_nan(None),
        pl.Series("movement_direction", d).fill_nan(None),
        pl.Series("segment_id", seg_col, pl.Int32).replace(-1, None),
        # Rejected by the motion model; or faster than any entity can move, which
        # means the track jumped or the projection is off.
        pl.when(pl.Series(~accepted) | (pl.Series(v) > cfg.max_speed))
        .then(pl.lit("unreliable"))
        .otherwise("quality_flag")
        .alias("quality_flag"),
    )
    if not filled:
        return pl.concat([good, rest], how="diagonal_relaxed")
    grid, gx, gy, gv, ga, gd, gs = (np.concatenate(c) for c in zip(*filled))
    k = len(grid)
    first = good.row(0, named=True)
    data = {c: [None] * k for c in OBSERVATION_SCHEMA}
    for c in ("video_id", "scene_id", "track_id", "entity_class", "group_id", "calibration_id"):
        data[c] = [first[c]] * k
    data |= {
        "frame_id": grid, "timestamp_ms": grid * 1000.0 / fps, "segment_id": gs,
        "world_x": gx, "world_y": gy, "velocity": gv, "acceleration": ga,
        "movement_direction": gd,
        "position_source": ["interpolated"] * k,
        "quality_flag": np.where(gv > cfg.max_speed, "unreliable", "ok").tolist(),
    }  # fmt: skip
    interpolated = pl.DataFrame(data, schema=OBSERVATION_SCHEMA).with_columns(
        pl.col("velocity", "acceleration", "movement_direction").fill_nan(None)
    )
    return pl.concat([good, interpolated, rest], how="diagonal_relaxed")
