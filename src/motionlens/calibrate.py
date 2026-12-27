"""Image -> world calibration.

A calibration file holds one or more keyframes, each a set of hand-annotated
landmarks. Between keyframes the homography is carried frame to frame using the
camera motion measured in the bronze stage. It never crosses a scene cut.
"""

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import polars as pl

from motionlens.config import Config
from motionlens.geometry import constraint_residuals, fit_constraints, fit_homography, project

log = logging.getLogger("motionlens")


def _point_only(kf: dict) -> bool:
    return not (kf.get("line_annotations") or kf.get("circle_annotations"))


def load(path: str | Path) -> dict:
    cal = json.loads(Path(path).read_text())
    if not cal.get("calibration_id") or not cal.get("keyframes"):
        raise ValueError(f"{path}: needs 'calibration_id' and at least one keyframe")
    for kf in cal["keyframes"]:
        if "frame_id" not in kf:
            raise ValueError(f"{path}: keyframe needs frame_id")
        has_points = "image_points" in kf or "world_points" in kf
        if has_points and not {"image_points", "world_points"} <= kf.keys():
            raise ValueError(f"{path}: keyframe needs frame_id, image_points, world_points")
        if has_points and len(kf["image_points"]) != len(kf["world_points"]):
            raise ValueError(f"{path}: keyframe image_points and world_points must match")
        n_points = len(kf["image_points"]) if has_points else 0
        n_marks = len(kf.get("line_annotations") or []) + len(kf.get("circle_annotations") or [])
        if n_points == 0 and n_marks == 0:
            raise ValueError(
                f"{path}: keyframe needs image_points/world_points or line/circle annotations"
            )
        if _point_only(kf) and not has_points:
            raise ValueError(f"{path}: keyframe needs frame_id, image_points, world_points")
    # `rules` is optional: a file without it still loads, and the registry falls back.
    return cal


def annotation_markings(cal: dict) -> list[dict]:
    """The sport's named lines and circles in calibration coordinates."""
    from motionlens.registry import for_calibration

    sport = for_calibration(cal)
    x1, y1, x2, y2 = cal.get("bounds") or sport.bounds
    out = []
    for mark in sport.annotation_markings(x2 - x1, y2 - y1):
        item = dict(mark)
        if item["kind"] == "line":
            a, b, c = item["line"]
            item["line"] = [a, b, c - a * x1 - b * y1]
        else:
            cx, cy = item["center"]
            item["center"] = [cx + x1, cy + y1]
        out.append(item)
    return out


def _marking_index(cal: dict) -> dict[str, dict]:
    return {m["id"]: m for m in annotation_markings(cal)}


def _resolve_annotations(kf: dict, cal: dict) -> tuple[list, list]:
    marks = _marking_index(cal)
    line_obs, circle_obs = [], []
    for item in kf.get("line_annotations") or []:
        mark = marks.get(item["marking"])
        if mark is None or mark["kind"] != "line":
            raise ValueError(f"unknown line marking: {item['marking']}")
        line_obs.append((item["image_point"], tuple(mark["line"])))
    for item in kf.get("circle_annotations") or []:
        mark = marks.get(item["marking"])
        if mark is None or mark["kind"] != "circle":
            raise ValueError(f"unknown circle marking: {item['marking']}")
        cx, cy = mark["center"]
        circle_obs.append((item["image_point"], (cx, cy, mark["radius"])))
    return line_obs, circle_obs


def fit_keyframe(
    kf: dict, cal: dict, ransac_threshold: float = 1.0,
) -> tuple[np.ndarray, float, np.ndarray]:  # fmt: skip
    """Fit one keyframe. Point-only keyframes use the original point fitter."""
    if _point_only(kf):
        return fit_homography(kf["image_points"], kf["world_points"], ransac_threshold)
    image = kf.get("image_points") or []
    world = kf.get("world_points") or []
    line_obs, circle_obs = _resolve_annotations(kf, cal)
    bounds = cal.get("bounds")
    return fit_constraints(image, world, line_obs, circle_obs, ransac_threshold, bounds)


def save_rules(path: str | Path, rules: str) -> dict:
    """Write the chosen rules key into an existing calibration file and return it."""
    from motionlens.registry import get

    path = Path(path)
    cal = json.loads(path.read_text())
    cal["rules"] = get(rules).key
    path.write_text(json.dumps(cal, indent=1))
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


def leave_one_out_keyframe(kf: dict, cal: dict) -> float:
    """RMS error of each annotation when the keyframe is refit without it."""
    if _point_only(kf):
        image = np.asarray(kf["image_points"], dtype=float)
        world = np.asarray(kf["world_points"], dtype=float)
        return leave_one_out(image, world)
    image = list(kf.get("image_points") or [])
    world = list(kf.get("world_points") or [])
    lines = list(kf.get("line_annotations") or [])
    circles = list(kf.get("circle_annotations") or [])
    errors = []
    n = len(image) + len(lines) + len(circles)
    for i in range(n):
        reduced = {"frame_id": kf["frame_id"], "image_points": [], "world_points": [],
                   "line_annotations": [], "circle_annotations": []}  # fmt: skip
        if i < len(image):
            reduced["image_points"] = image[:i] + image[i + 1 :]
            reduced["world_points"] = world[:i] + world[i + 1 :]
            reduced["line_annotations"], reduced["circle_annotations"] = lines, circles
            held = ("point", image[i], world[i])
        elif i < len(image) + len(lines):
            j = i - len(image)
            reduced["image_points"], reduced["world_points"] = image, world
            reduced["line_annotations"] = lines[:j] + lines[j + 1 :]
            reduced["circle_annotations"] = circles
            held = ("line", lines[j])
        else:
            j = i - len(image) - len(lines)
            reduced["image_points"], reduced["world_points"] = image, world
            reduced["line_annotations"] = lines
            reduced["circle_annotations"] = circles[:j] + circles[j + 1 :]
            held = ("circle", circles[j])
        try:
            H, _, _ = fit_keyframe(reduced, cal, ransac_threshold=1e9)
            line_obs, circle_obs = _resolve_annotations(
                {"line_annotations": [held[1]] if held[0] == "line" else [],
                 "circle_annotations": [held[1]] if held[0] == "circle" else []},
                cal,
            )  # fmt: skip
            if held[0] == "point":
                err = constraint_residuals(H, [held[1]], [held[2]], [], [])
            elif held[0] == "line":
                err = constraint_residuals(H, [], [], line_obs, [])
            else:
                err = constraint_residuals(H, [], [], [], circle_obs)
        except ValueError:
            continue
        if len(err):
            errors.append(float(err[0]))
    return float(np.sqrt(np.mean(np.square(errors)))) if errors else float("nan")


def fit_keyframes(cal: dict, max_rmse: float) -> dict[int, tuple[np.ndarray, float]]:
    """frame_id -> (H, error). Raises if any keyframe fails its quality checks."""
    fits = {}
    for kf in cal["keyframes"]:
        if _point_only(kf):
            image = np.asarray(kf["image_points"], dtype=float)
            world = np.asarray(kf["world_points"], dtype=float)
            H, rmse, inliers = fit_homography(image, world, ransac_threshold=2 * max_rmse)
            # With fewer than 6 landmarks there is nothing left over to cross-check with.
            loo = leave_one_out(image[inliers], world[inliers]) if inliers.sum() >= 6 else None
            n = len(image)
            if loo is None:
                log.warning("keyframe %s has %d landmarks: its error cannot be cross-checked; "
                            "annotate 6 or more", kf["frame_id"], n)  # fmt: skip
        else:
            H, rmse, inliers = fit_keyframe(kf, cal, ransac_threshold=2 * max_rmse)
            n = len(inliers)
            n_points = len(kf.get("image_points") or [])
            dof = (2 * n_points + len(kf.get("line_annotations") or [])
                   + len(kf.get("circle_annotations") or []))  # fmt: skip
            # Leave-one-out needs enough leftover constraints to refit.
            loo = leave_one_out_keyframe(kf, cal) if n >= 6 and dof >= 10 else None
            if loo is None or not np.isfinite(loo):
                log.warning("keyframe %s has %d annotations: its error cannot be cross-checked; "
                            "annotate more", kf["frame_id"], n)  # fmt: skip
                loo = None
        error = max(rmse, loo or 0.0)
        outliers = int((~inliers).sum())
        if error > max_rmse or outliers > max(1, n // 4):
            raise ValueError(
                f"keyframe {kf['frame_id']} rejected: fit rmse={rmse:.2f}, leave-one-out="
                f"{loo if loo is None else round(loo, 2)}, outliers={outliers}/{n}"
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


def nearest(pair: tuple) -> tuple | None:
    """Of a (forward, backward) pair, the homography carried from the closer keyframe."""
    f, b = pair
    return min((h for h in (f, b) if h), key=lambda h: h[1], default=None)


def project_observations(
    obs: pl.DataFrame, homographies: dict, cal: dict, cfg: Config,
    line_errors: dict[int, float] | None = None,
) -> pl.DataFrame:  # fmt: skip
    """Fill world_x/y, calibration_id, reprojection_error and quality_flag.

    reprojection_error is the row's estimated position error in world units:
    - between two keyframes, the disagreement of the two carried homographies
      (the position is their distance-weighted blend);
    - carried from one keyframe only, that keyframe's fit error plus
      `drift_per_frame` for every frame it was carried (drift is unmeasured
      there, so it is assumed, never taken as zero);
    A frame whose field markings miss their lines by more than max_line_error_px
    (`line_errors`) is flagged unreliable whatever the estimate says: the
    calibration has visibly failed there. (The check is a gate, not a measure:
    at low resolution distant lines are too thin to find, which puts a floor of
    a few pixels under it even on a perfect fit.)
    """
    bounds = cal.get("bounds")
    line_errors = line_errors or {}
    obs = obs.sort("frame_id", "track_id")
    frame_col = obs["frame_id"].to_numpy()
    points = obs.select("image_x", "image_y").to_numpy().astype(float)
    airborne = obs["entity_class"].is_in(list(cfg.airborne_classes)).to_numpy()
    n = obs.height
    world = np.full((n, 2), np.nan)
    error = np.full(n, np.nan)
    flag = np.full(n, "uncalibrated", dtype=object)
    noise = np.full((n, 3), np.nan)

    starts = np.flatnonzero(np.r_[True, frame_col[1:] != frame_col[:-1]]) if n else []
    for rows in np.split(np.arange(n), starts[1:]) if n else []:
        frame = int(frame_col[rows[0]])
        f, b = homographies.get(frame, (None, None))
        if not (f or b):
            continue
        pts = points[rows]
        if f and b:
            pf, pb = project(f[0], pts), project(b[0], pts)
            w = b[1] / (f[1] + b[1]) if f[1] + b[1] else 1.0
            p = w * pf + (1 - w) * pb
            # The blend leans on the nearer keyframe: at a keyframe the far one's
            # drift does not matter, halfway its whole disagreement might.
            share = 2 * min(w, 1 - w)
            e = np.maximum(share * np.linalg.norm(pf - pb, axis=1), max(f[2], b[2]))
            dist = min(f[1], b[1])
        else:
            H, dist, kf_err = f or b
            p = project(H, pts)
            e = np.full(len(rows), kf_err + cfg.drift_per_frame * dist)
        noise[rows] = covariance(nearest((f, b))[0], pts, cfg.contact_noise_px)
        ok = np.isfinite(p).all(axis=1) & (e <= cfg.max_reprojection_error)
        ok &= line_errors.get(frame, 0.0) <= cfg.max_line_error_px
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
        # Measurement covariance for the trajectory stage, which drops these.
        *(
            pl.Series(c, noise[:, i]).fill_nan(None)
            for i, c in enumerate(("_r_xx", "_r_xy", "_r_yy"))
        ),
    )


def covariance(H: np.ndarray, points: np.ndarray, sigma_px: float) -> np.ndarray:
    """(n, 3) world covariance (xx, xy, yy) of a ground point known to sigma_px in the
    image: J S J^T with J the homography's local Jacobian. Far from the camera one
    pixel covers more ground, mostly in depth, so the noise is anisotropic."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    base = project(H, p)
    jx, jy = project(H, p + [1, 0]) - base, project(H, p + [0, 1]) - base
    s2 = sigma_px**2
    return s2 * np.c_[jx[:, 0] ** 2 + jy[:, 0] ** 2, jx[:, 0] * jx[:, 1] + jy[:, 0] * jy[:, 1],
                      jx[:, 1] ** 2 + jy[:, 1] ** 2]  # fmt: skip


def calibration_table(homographies: dict, line_errors: dict[int, float]) -> pl.DataFrame:
    """One row per processed frame: the image -> world homography (the blend of the
    two carried ones between keyframes), how far the nearer one was carried, and
    the field-marking check."""
    rows = []
    for frame, pair in sorted(homographies.items()):
        h, H = nearest(pair), None
        if pair[0] and pair[1]:  # the same distance-weighted blend the positions use
            f, b = pair
            w = b[1] / (f[1] + b[1]) if f[1] + b[1] else 1.0
            H = w * f[0] / f[0][2, 2] + (1 - w) * b[0] / b[0][2, 2]
        elif h is not None:
            H = h[0]
        rows.append({
            "frame_id": frame,
            "h": None if H is None else (H / H[2, 2]).ravel().tolist(),
            "frames_from_keyframe": None if h is None else h[1],
            "two_keyframes": bool(pair[0] and pair[1]),
            "line_error_px": line_errors.get(frame),
        })  # fmt: skip
    return pl.DataFrame(rows, schema={
        "frame_id": pl.Int64, "h": pl.List(pl.Float64), "frames_from_keyframe": pl.Int64,
        "two_keyframes": pl.Boolean, "line_error_px": pl.Float64,
    })  # fmt: skip


# --- calibration check against the field markings ---------------------------
# A homography carried frame to frame with measured camera motion drifts: on a
# 360p broadcast clip the pitch lines were metres off 60 frames from the only
# keyframe while every row still claimed that keyframe's 0.3 m fit error. The
# visible markings measure the actual error of each frame's homography: project
# them and see how far they land from line pixels running the same way.
# (Refining the homography onto the lines was tried: at 360p it latched onto
# wrong lines often enough to make positions worse, so it only measures.)

BINS = 8  # line orientation bins of 22.5 degrees


def line_map(image: np.ndarray, boxes: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(orientation bin of each field-line pixel, 255 elsewhere; field mask) for one frame.

    Line pixels: thin and brighter than the grass around them (top-hat), paler
    than it (compression leaves broadcast lines greenish, so not grey), and on
    grass. Entity boxes are masked so white shirts and socks are not lines."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (30, 40, 30), (95, 255, 255))
    k = max(15, image.shape[0] // 24)
    field = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    t = max(5, image.shape[0] // 72) | 1  # a few line widths
    rect = cv2.getStructuringElement(cv2.MORPH_RECT, (t, t))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, rect)
    sat = cv2.blur(hsv[..., 1], (t * 3, t * 3)).astype(np.int16)
    lines = (tophat > 25) & (field > 0) & (hsv[..., 1].astype(np.int16) < sat - 12)
    if boxes is not None:
        for x1, y1, x2, y2 in np.asarray(boxes).reshape(-1, 4).astype(int):
            lines[max(y1 - 2, 0) : y2 + 3, max(x1 - 2, 0) : x2 + 3] = False
    # A line runs across its brightness gradient.
    soft = cv2.GaussianBlur(tophat.astype(np.float32), (5, 5), 0)
    gx, gy = cv2.Sobel(soft, cv2.CV_32F, 1, 0), cv2.Sobel(soft, cv2.CV_32F, 0, 1)
    angle = (np.arctan2(gy, gx) + np.pi / 2) % np.pi
    bins = np.round(angle / (np.pi / BINS)).astype(np.uint8) % BINS
    return np.where(lines, bins, 255).astype(np.uint8), field


def _visible(H: np.ndarray, points: np.ndarray, field: np.ndarray, grass: bool = True) -> np.ndarray:
    """Image projections of world points in front of the camera, optionally on grass.

    Painted numbers are white, so they drop out of the grass mask; identity checks
    look at those pixels with `grass=False`."""
    h, w = field.shape
    M = np.linalg.inv(H)
    q = project(M, points)
    centre = np.r_[project(H, [[w / 2, h / 2]])[0], 1.0] @ M.T
    hom = np.c_[points, np.ones(len(points))] @ M.T
    seen = hom[:, 2] * centre[2] > 0
    seen &= (q[:, 0] > 1) & (q[:, 0] < w - 2) & (q[:, 1] > 1) & (q[:, 1] < h - 2)
    if grass:
        seen[seen] &= field[q[seen, 1].astype(int), q[seen, 0].astype(int)] > 0
    return seen


def _paint_near(bins: np.ndarray, q: np.ndarray, radius: int = 3) -> bool:
    h, w = bins.shape
    x, y = round(float(q[0])), round(float(q[1]))
    if x < radius or y < radius or x >= w - radius or y >= h - radius:
        return False
    return bool(np.any(bins[y - radius : y + radius + 1, x - radius : x + radius + 1] != 255))


def _number_paint(image: np.ndarray, q: np.ndarray, radius: int = 8) -> float:
    """Share of bright pixels around q. A yard line is thin; a painted number is a blob."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    x, y = round(float(q[0])), round(float(q[1]))
    if x < radius or y < radius or x >= w - radius or y >= h - radius:
        return 0.0
    patch = gray[y - radius : y + radius + 1, x - radius : x + radius + 1]
    return float((patch > 180).mean())


def yard_line_identity_error(
    H: np.ndarray, bins: np.ndarray, field: np.ndarray, yard_lines: list[dict],
    image: np.ndarray | None = None, cap_px: float = 20.0,
) -> float | None:  # fmt: skip
    """Fail the line check when parallel yard lines match the wrong paint.

    Hash marks pin a line across the field; painted numbers tell neighbouring
    yard lines apart. A 5-unit shift can still sit on yard-line paint, but the
    numbered lines then land on unnumbered ones. None if too few lines are seen."""
    if not yard_lines:
        return None
    M = np.linalg.inv(H)
    hash_hits = hash_n = 0
    numbered, plain = [], []
    for line in yard_lines:
        hashes = [y for ys in line["hash_marks"].values() for y in ys]
        spots = np.asarray([[line["x"], y] for y in hashes], dtype=float)
        seen = _visible(H, spots, field)
        if seen.sum() < 2:
            continue
        q = project(M, spots[seen])
        hash_n += len(q)
        hash_hits += sum(_paint_near(bins, p) for p in q)
        if image is None:
            continue
        number_pts = np.asarray(line["number_spots"], dtype=float)
        nseen = _visible(H, number_pts, field, grass=False)
        if not nseen.any():
            continue
        bright = float(np.mean([_number_paint(image, p) for p in project(M, number_pts[nseen])]))
        (numbered if line.get("painted_number") else plain).append(bright)
    if hash_n < 8:
        return None
    hash_score = hash_hits / hash_n
    if hash_score < 0.5:
        return cap_px
    if image is None or len(numbered) < 2 or len(plain) < 2:
        return 0.0 if hash_score >= 0.5 else cap_px
    if float(np.mean(numbered)) < float(np.mean(plain)) + 0.25:
        return cap_px
    return 0.0


def line_error(
    H: np.ndarray, bins: np.ndarray, field: np.ndarray, markings: list[np.ndarray],
    cap_px: float = 20.0, yard_lines: list[dict] | None = None,
    image: np.ndarray | None = None,
) -> float | None:  # fmt: skip
    """Median px distance from the projected markings to line pixels of the same
    orientation, over the markings visible on the grass. None if under 40 marking
    points are visible. A frame is never cleared because its lines could not be
    seen: if most markings find no line within cap_px, missing ones count as cap_px.

    When `yard_lines` is given, hash marks and painted numbers must also agree:
    otherwise a homography shifted onto the next parallel line still scores well."""
    from scipy.ndimage import map_coordinates

    h, w = bins.shape
    world = np.concatenate(markings)
    tan = np.concatenate([np.gradient(m, axis=0) for m in markings])
    M = np.linalg.inv(H)
    hom = np.c_[world, np.ones(len(world))] @ M.T
    q = hom[:, :2] / hom[:, 2:3]
    centre = np.r_[project(H, [[w / 2, h / 2]])[0], 1.0] @ M.T
    seen = hom[:, 2] * centre[2] > 0  # same side of the camera as what it looks at
    seen &= (q[:, 0] > 1) & (q[:, 0] < w - 2) & (q[:, 1] > 1) & (q[:, 1] < h - 2)
    seen[seen] &= field[q[seen, 1].astype(int), q[seen, 0].astype(int)] > 0
    if seen.sum() < 40:
        return None
    q, v = q[seen], project(M, world[seen] + 0.5 * tan[seen]) - q[seen]
    b = np.round((np.arctan2(v[:, 1], v[:, 0]) % np.pi) / (np.pi / BINS)).astype(int) % BINS
    d = np.full(len(q), cap_px)
    for k in np.unique(b):
        near = np.isin(bins, [(k - 1) % BINS, k, (k + 1) % BINS])
        dt = cv2.distanceTransform((~near).astype(np.uint8), cv2.DIST_L2, 3)
        m = b == k
        d[m] = map_coordinates(dt, [q[m, 1], q[m, 0]], order=1, mode="nearest")
    # Markings hidden by players or too faint to detect say nothing about the fit.
    # Score the ones that were found, unless most were not: then the projection
    # may be off by more than cap_px, so stay pessimistic.
    found = d < cap_px
    if found.sum() >= 40 and found.mean() >= 0.5:
        geometric = float(np.median(d[found]))
    else:
        geometric = float(np.median(np.minimum(d, cap_px)))
    if not yard_lines:
        return geometric
    identity = yard_line_identity_error(H, bins, field, yard_lines, image, cap_px)
    if identity is None:
        return geometric
    return max(geometric, identity)


def metres_per_px(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """World distance covered by one pixel at each image point (worst direction)."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    base = project(H, p)
    return np.maximum(np.linalg.norm(project(H, p + [1, 0]) - base, axis=1),
                      np.linalg.norm(project(H, p + [0, 1]) - base, axis=1))  # fmt: skip
