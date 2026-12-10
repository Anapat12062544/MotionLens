"""Image -> world calibration.

A calibration file holds one or more keyframes, each a set of hand-annotated
landmarks. Between keyframes the homography is carried frame to frame using the
camera motion measured in the bronze stage. It never crosses a scene cut.
"""

import json
import logging
from pathlib import Path

import numpy as np
import polars as pl

from motionlens.config import Config
from motionlens.geometry import fit_homography, project

log = logging.getLogger("motionlens")


def load(path: str | Path) -> dict:
    cal = json.loads(Path(path).read_text())
    if not cal.get("calibration_id") or not cal.get("keyframes"):
        raise ValueError(f"{path}: needs 'calibration_id' and at least one keyframe")
    for kf in cal["keyframes"]:
        if not {"frame_id", "image_points", "world_points"} <= kf.keys():
            raise ValueError(f"{path}: keyframe needs frame_id, image_points, world_points")
    return cal


def leave_one_out(image_pts: np.ndarray, world_pts: np.ndarray) -> float:
    """RMS error of each landmark when predicted from all the others."""
    errors = []
    for i in range(len(image_pts)):
        keep = np.arange(len(image_pts)) != i
        try:
            H, _, _ = fit_homography(image_pts[keep], world_pts[keep], ransac_threshold=1e9)
        except ValueError:
            continue
        errors.append(np.linalg.norm(project(H, image_pts[i]) - world_pts[i]))
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan")


def fit_keyframes(cal: dict, max_rmse: float) -> dict[int, tuple[np.ndarray, float]]:
    """frame_id -> (H, error). Raises if any keyframe fails its quality checks."""
    fits = {}
    for kf in cal["keyframes"]:
        image = np.asarray(kf["image_points"], dtype=float)
        world = np.asarray(kf["world_points"], dtype=float)
        H, rmse, inliers = fit_homography(image, world, ransac_threshold=2 * max_rmse)
        # With fewer than 6 landmarks there is nothing left over to cross-check with.
        loo = leave_one_out(image[inliers], world[inliers]) if inliers.sum() >= 6 else None
        if loo is None:
            log.warning("keyframe %s has %d landmarks: its error cannot be cross-checked; "
                        "annotate 6 or more", kf["frame_id"], len(image))  # fmt: skip
        error = max(rmse, loo or 0.0)
        if error > max_rmse or (~inliers).sum() > max(1, len(image) // 4):
            raise ValueError(
                f"keyframe {kf['frame_id']} rejected: fit rmse={rmse:.2f}, leave-one-out="
                f"{loo if loo is None else round(loo, 2)}, outliers={(~inliers).sum()}/{len(image)}"
                f" (limit {max_rmse}). Re-annotate it."
            )
        fits[int(kf["frame_id"])] = (H, error)
    return fits


def frame_homographies(motion: pl.DataFrame, fits: dict) -> dict[int, tuple]:
    """frame_id -> (forward, backward); each is (H, frames_from_keyframe, keyframe_error) or None.

    forward is carried from the previous keyframe, backward from the next one.
    """
    frame_ids = motion["frame_id"].to_numpy()
    n = len(frame_ids)
    if n == 0:
        return {}
    G = [None if g is None else np.array(g).reshape(3, 3) for g in motion["g"].to_list()]
    # A keyframe on a skipped frame (stride > 1) snaps to the nearest processed frame.
    key = {int(np.abs(frame_ids - kf).argmin()): fit for kf, fit in fits.items()}

    fwd, bwd = [None] * n, [None] * n
    for i in range(n):
        if i in key:
            fwd[i] = (key[i][0], 0, key[i][1])
        elif i and G[i] is not None and fwd[i - 1]:
            H, d, e = fwd[i - 1]
            fwd[i] = (H @ np.linalg.inv(G[i]), d + 1, e)
    for i in reversed(range(n)):
        if i in key:
            bwd[i] = (key[i][0], 0, key[i][1])
        elif i + 1 < n and G[i + 1] is not None and bwd[i + 1]:
            H, d, e = bwd[i + 1]
            bwd[i] = (H @ G[i + 1], d + 1, e)
    return {int(f): (fwd[i], bwd[i]) for i, f in enumerate(frame_ids)}


def project_observations(
    obs: pl.DataFrame, motion: pl.DataFrame, cal: dict, cfg: Config
) -> pl.DataFrame:
    """Fill world_x/y, calibration_id, reprojection_error and quality_flag.

    When a frame sits between two keyframes, both carried homographies are
    applied: the position is their distance-weighted blend and their
    disagreement is the row's reprojection_error. With one keyframe only, the
    error is that keyframe's own fit error.
    """
    homographies = frame_homographies(motion, fit_keyframes(cal, cfg.calibration_max_rmse))
    bounds = cal.get("bounds")

    obs = obs.sort("frame_id", "track_id")
    frame_col = obs["frame_id"].to_numpy()
    points = obs.select("image_x", "image_y").to_numpy().astype(float)
    airborne = obs["entity_class"].is_in(list(cfg.airborne_classes)).to_numpy()
    n = obs.height
    world = np.full((n, 2), np.nan)
    error = np.full(n, np.nan)
    flag = np.full(n, "uncalibrated", dtype=object)

    starts = np.flatnonzero(np.r_[True, frame_col[1:] != frame_col[:-1]]) if n else []
    for rows in np.split(np.arange(n), starts[1:]) if n else []:
        f, b = homographies.get(int(frame_col[rows[0]]), (None, None))
        if not (f or b):
            continue
        pts = points[rows]
        if f and b:
            pf, pb = project(f[0], pts), project(b[0], pts)
            w = b[1] / (f[1] + b[1]) if f[1] + b[1] else 1.0
            p = w * pf + (1 - w) * pb
            e = np.maximum(np.linalg.norm(pf - pb, axis=1), max(f[2], b[2]))
            dist = min(f[1], b[1])
        else:
            H, dist, kf_err = f or b
            p = project(H, pts)
            e = np.full(len(rows), kf_err)
        ok = np.isfinite(p).all(axis=1) & (e <= cfg.max_reprojection_error)
        ok &= dist <= cfg.max_propagate_frames
        if bounds:
            x1, y1, x2, y2 = bounds
            m = cfg.bounds_margin
            ok &= (p[:, 0] >= x1 - m) & (p[:, 0] <= x2 + m)
            ok &= (p[:, 1] >= y1 - m) & (p[:, 1] <= y2 + m)
        ok &= ~airborne[rows]
        world[rows], error[rows] = p, e
        flag[rows] = np.where(ok, "ok", "unreliable")

    calibrated = flag != "uncalibrated"
    cal_id = np.where(calibrated, cal["calibration_id"], None)
    return obs.with_columns(
        pl.Series("world_x", world[:, 0]).fill_nan(None),
        pl.Series("world_y", world[:, 1]).fill_nan(None),
        pl.Series("world_x_raw", world[:, 0]).fill_nan(None),
        pl.Series("world_y_raw", world[:, 1]).fill_nan(None),
        pl.Series("reprojection_error", error).fill_nan(None),
        pl.Series("calibration_id", cal_id.tolist(), dtype=pl.String),
        pl.Series("quality_flag", flag.tolist(), dtype=pl.String),
    )
