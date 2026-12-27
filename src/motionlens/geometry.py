"""Image plane <-> ground plane. Domain-agnostic: world units are whatever the
landmark coordinates are given in (yards, metres, ...)."""

import cv2
import numpy as np
from scipy.optimize import least_squares


def ground_contact(boxes_xyxy: np.ndarray) -> np.ndarray:
    """(N, 4) xyxy boxes -> (N, 2) bottom-centre points, where a standing entity meets the ground."""
    b = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    return np.column_stack([(b[:, 0] + b[:, 2]) / 2, b[:, 3]])


def project(H: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply homography H to (N, 2) points."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, np.asarray(H, dtype=np.float64)).reshape(-1, 2)


def fit_homography(
    image_pts: np.ndarray, world_pts: np.ndarray, ransac_threshold: float = 1.0
) -> tuple[np.ndarray, float, np.ndarray]:
    """Estimate image -> world homography.

    Returns (H, rmse, inlier_mask). rmse is the reprojection error over inliers,
    in world units. `ransac_threshold` is also in world units. With exactly 4
    points the fit is exact, so rmse is ~0 and says nothing about quality:
    annotate more than 4 landmarks to get a meaningful error.
    """
    src = np.asarray(image_pts, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(world_pts, dtype=np.float64).reshape(-1, 2)
    if len(src) != len(dst):
        raise ValueError(f"point count mismatch: {len(src)} image vs {len(dst)} world")
    if len(src) < 4:
        raise ValueError(f"need at least 4 correspondences, got {len(src)}")
    # OpenCV returns a finite but meaningless H for points on one line, so check first.
    # ponytail: catches all-collinear only. Three-of-four collinear still slips
    # through; leave-one-out validation in the calibration step catches that.
    for name, pts in (("image", src), ("world", dst)):
        s = np.linalg.svd(pts - pts.mean(axis=0), compute_uv=False)
        if s[1] < 1e-6 * s[0]:
            raise ValueError(f"homography estimation failed: {name} landmarks are collinear")

    method = cv2.RANSAC if len(src) > 4 else 0
    H, mask = cv2.findHomography(src, dst, method, ransac_threshold)
    if H is None or not np.all(np.isfinite(H)):
        raise ValueError("homography estimation failed: degenerate landmarks")

    inliers = mask.ravel().astype(bool) if mask is not None else np.ones(len(src), bool)
    err = np.linalg.norm(project(H, src[inliers]) - dst[inliers], axis=1)
    return H, float(np.sqrt(np.mean(err**2))), inliers


def line_coefficients(p1, p2) -> np.ndarray:
    """[a, b, c] for the line through p1 and p2, scaled so a² + b² = 1."""
    x1, y1 = p1
    x2, y2 = p2
    a, b, c = y1 - y2, x2 - x1, x1 * y2 - x2 * y1
    n = float(np.hypot(a, b))
    if n < 1e-12:
        raise ValueError("line endpoints coincide")
    return np.array([a / n, b / n, c / n], dtype=np.float64)


def _as_points(points) -> np.ndarray:
    if points is None:
        return np.zeros((0, 2), dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return pts


def _normalise_h(H: np.ndarray) -> np.ndarray:
    H = np.asarray(H, dtype=np.float64)
    if abs(H[2, 2]) > 1e-12:
        return H / H[2, 2]
    n = np.linalg.norm(H)
    if n < 1e-12 or not np.all(np.isfinite(H)):
        raise ValueError("homography estimation failed: degenerate landmarks")
    return H / n


def _image_normaliser(points: np.ndarray) -> np.ndarray:
    """Hartley transform: centroid at the origin, mean distance √2."""
    if len(points) == 0:
        return np.eye(3)
    mean = points.mean(axis=0)
    dist = np.sqrt(((points - mean) ** 2).sum(axis=1)).mean()
    scale = np.sqrt(2) / dist if dist > 1e-12 else 1.0
    return np.array([[scale, 0.0, -scale * mean[0]],
                     [0.0, scale, -scale * mean[1]],
                     [0.0, 0.0, 1.0]])  # fmt: skip


def _apply_t(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return points
    hom = np.c_[points, np.ones(len(points))] @ T.T
    return hom[:, :2] / hom[:, 2:3]


def constraint_residuals(
    H: np.ndarray, image_pts, world_pts, line_obs, circle_obs,
) -> np.ndarray:  # fmt: skip
    """World-unit error of each annotation: point distance, line distance, circle radial."""
    errors = []
    image_pts, world_pts = _as_points(image_pts), _as_points(world_pts)
    if len(image_pts):
        errors.extend(np.linalg.norm(project(H, image_pts) - world_pts, axis=1))
    if line_obs:
        image = np.array([obs[0] for obs in line_obs], dtype=float)
        world = project(H, image)
        for (a, b, c), (x, y) in zip((obs[1] for obs in line_obs), world):
            errors.append(abs(a * x + b * y + c))
    if circle_obs:
        image = np.array([obs[0] for obs in circle_obs], dtype=float)
        world = project(H, image)
        for (cx, cy, r), (x, y) in zip((obs[1] for obs in circle_obs), world):
            errors.append(abs(np.hypot(x - cx, y - cy) - r))
    return np.asarray(errors, dtype=np.float64)


def _dlt_rows(image_pts, world_pts, line_obs, T: np.ndarray) -> np.ndarray:
    """Linear constraints on H' that maps Hartley-normalised image points to the world."""
    rows = []
    src = _apply_t(T, _as_points(image_pts))
    dst = _as_points(world_pts)
    for (u, v), (x, y) in zip(src, dst):
        rows.append([-u, -v, -1.0, 0.0, 0.0, 0.0, x * u, x * v, x])
        rows.append([0.0, 0.0, 0.0, -u, -v, -1.0, y * u, y * v, y])
    if line_obs:
        src_l = _apply_t(T, np.array([obs[0] for obs in line_obs], dtype=float))
        for (u, v), (a, b, c) in zip(src_l, (obs[1] for obs in line_obs)):
            rows.append([a * u, a * v, a, b * u, b * v, b, c * u, c * v, c])
    return np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, 9))


def _dlt_fit(image_pts, world_pts, line_obs) -> np.ndarray:
    image_pts = _as_points(image_pts)
    line_pts = np.array([obs[0] for obs in line_obs], dtype=float) if line_obs else np.zeros((0, 2))
    T = _image_normaliser(np.vstack([p for p in (image_pts, line_pts) if len(p)]))
    A = _dlt_rows(image_pts, world_pts, line_obs, T)
    if len(A) < 8:
        raise ValueError(f"need at least 8 constraints, got {len(A)}")
    _, s, vt = np.linalg.svd(A)
    if s[-2] < 1e-10 * s[0]:
        raise ValueError("homography estimation failed: degenerate landmarks")
    H = _normalise_h(vt[-1].reshape(3, 3) @ T)
    if not np.all(np.isfinite(H)):
        raise ValueError("homography estimation failed: degenerate landmarks")
    return H


def _bbox_inits(image_pts: np.ndarray, bounds: list[float] | None) -> list[np.ndarray]:
    if bounds is None or len(image_pts) < 2:
        return []
    x1, y1, x2, y2 = bounds
    lo, hi = image_pts.min(axis=0), image_pts.max(axis=0)
    if np.any(hi - lo < 1e-6):
        return []
    src = np.float32([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    corners = [
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        [[x1, y2], [x2, y2], [x2, y1], [x1, y1]],
        [[x2, y1], [x1, y1], [x1, y2], [x2, y2]],
        [[x2, y2], [x1, y2], [x1, y1], [x2, y1]],
    ]
    inits = []
    for dst in corners:
        try:
            inits.append(cv2.getPerspectiveTransform(src, np.float32(dst)))
        except cv2.error:
            continue
    return inits


def _constraint_rank(H: np.ndarray, image_pts, world_pts, line_obs, circle_obs) -> int:
    """Rank of the constraint Jacobian at H. A determined homography needs rank 8."""
    H = _normalise_h(H)
    h0 = H.ravel()[:8]

    def residuals(h):
        Hn = np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])
        out = []
        image_pts_, world_pts_ = _as_points(image_pts), _as_points(world_pts)
        if len(image_pts_):
            out.append((project(Hn, image_pts_) - world_pts_).ravel())
        if line_obs:
            world = project(Hn, np.array([obs[0] for obs in line_obs], dtype=float))
            out.append(np.array([a * x + b * y + c for (a, b, c), (x, y)
                                 in zip((obs[1] for obs in line_obs), world)]))
        if circle_obs:
            world = project(Hn, np.array([obs[0] for obs in circle_obs], dtype=float))
            out.append(np.array([np.hypot(x - cx, y - cy) - r for (cx, cy, r), (x, y)
                                 in zip((obs[1] for obs in circle_obs), world)]))
        return np.concatenate(out) if out else np.zeros(0)

    base = residuals(h0)
    jac = np.zeros((len(base), 8))
    scale = np.maximum(np.abs(h0), 1e-4)
    for i in range(8):
        step = 1e-6 * scale[i]
        dh = h0.copy()
        dh[i] += step
        jac[:, i] = (residuals(dh) - base) / step * scale[i]
    s = np.linalg.svd(jac, compute_uv=False)
    if s[0] < 1e-12:
        return 0
    return int(np.sum(s > 1e-8 * s[0]))


def _refine(H0: np.ndarray, image_pts, world_pts, line_obs, circle_obs) -> np.ndarray:
    H0 = _normalise_h(H0)
    image_pts, world_pts = _as_points(image_pts), _as_points(world_pts)

    def residuals(h):
        H = np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]])
        out = []
        if len(image_pts):
            delta = project(H, image_pts) - world_pts
            out.append(delta.ravel())
        if line_obs:
            world = project(H, np.array([obs[0] for obs in line_obs], dtype=float))
            out.append(np.array([a * x + b * y + c for (a, b, c), (x, y)
                                 in zip((obs[1] for obs in line_obs), world)]))
        if circle_obs:
            world = project(H, np.array([obs[0] for obs in circle_obs], dtype=float))
            out.append(np.array([np.hypot(x - cx, y - cy) - r for (cx, cy, r), (x, y)
                                 in zip((obs[1] for obs in circle_obs), world)]))
        return np.concatenate(out) if out else np.zeros(0)

    sol = least_squares(residuals, H0.ravel()[:8], method="lm", max_nfev=400)
    H = _normalise_h(np.array([[sol.x[0], sol.x[1], sol.x[2]],
                               [sol.x[3], sol.x[4], sol.x[5]],
                               [sol.x[6], sol.x[7], 1.0]]))  # fmt: skip
    if not np.all(np.isfinite(H)):
        raise ValueError("homography estimation failed: degenerate landmarks")
    return H


def fit_constraints(
    image_pts=None, world_pts=None, line_obs=None, circle_obs=None,
    ransac_threshold: float = 1.0, bounds: list[float] | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Image -> world homography from points, line clicks and circle clicks.

    A point correspondence constrains 2 DOF; a click on a known line or circle
    constrains 1. `line_obs` is [(image_xy, (a, b, c)), ...]; `circle_obs` is
    [(image_xy, (cx, cy, radius)), ...]. Point-only input is not handled here:
    callers that need the original point fit keep using `fit_homography`.
    """
    image_pts, world_pts = _as_points(image_pts), _as_points(world_pts)
    if len(image_pts) != len(world_pts):
        raise ValueError(f"point count mismatch: {len(image_pts)} image vs {len(world_pts)} world")
    line_obs = list(line_obs or [])
    circle_obs = list(circle_obs or [])
    n = len(image_pts) + len(line_obs) + len(circle_obs)
    dof = 2 * len(image_pts) + len(line_obs) + len(circle_obs)
    if dof < 8:
        raise ValueError(f"need at least 8 constraints, got {dof}")

    linear_dof = 2 * len(image_pts) + len(line_obs)
    H = None
    if linear_dof >= 8:
        H = _dlt_fit(image_pts, world_pts, line_obs)
    elif len(image_pts) >= 4:
        H, _, _ = fit_homography(image_pts, world_pts, ransac_threshold)

    candidates = []
    if H is not None:
        candidates.append(H)
    clicks = [image_pts]
    if line_obs:
        clicks.append(np.array([obs[0] for obs in line_obs], dtype=float))
    if circle_obs:
        clicks.append(np.array([obs[0] for obs in circle_obs], dtype=float))
    stacked = np.vstack([p for p in clicks if len(p)])
    candidates.extend(_bbox_inits(stacked, bounds))
    if not candidates:
        candidates.append(np.eye(3))

    best = None
    for H0 in candidates:
        try:
            refined = _refine(H0, image_pts, world_pts, line_obs, circle_obs)
        except (ValueError, np.linalg.LinAlgError, cv2.error):
            continue
        err = constraint_residuals(refined, image_pts, world_pts, line_obs, circle_obs)
        if not len(err) or not np.all(np.isfinite(err)):
            continue
        score = float(np.sqrt(np.mean(err**2)))
        if best is None or score < best[0]:
            best = (score, refined, err)
    if best is None:
        raise ValueError("homography estimation failed: degenerate landmarks")

    _, H, err = best
    inliers = err <= ransac_threshold
    if inliers.sum() < n and inliers.sum() >= 1:
        # Drop outliers and refit when enough constraints remain.
        keep_pts = inliers[: len(image_pts)]
        keep_lines = inliers[len(image_pts) : len(image_pts) + len(line_obs)]
        keep_circles = inliers[len(image_pts) + len(line_obs) :]
        remain = (2 * int(keep_pts.sum()) + int(keep_lines.sum()) + int(keep_circles.sum()))
        if remain >= 8 and (~inliers).any():
            try:
                H2, _, _ = fit_constraints(
                    image_pts[keep_pts], world_pts[keep_pts],
                    [obs for obs, k in zip(line_obs, keep_lines) if k],
                    [obs for obs, k in zip(circle_obs, keep_circles) if k],
                    ransac_threshold=1e9, bounds=bounds,
                )  # fmt: skip
                err2 = constraint_residuals(H2, image_pts, world_pts, line_obs, circle_obs)
                inliers = err2 <= ransac_threshold
                H, err = H2, err2
            except ValueError:
                pass
    if _constraint_rank(H, image_pts, world_pts, line_obs, circle_obs) < 8:
        raise ValueError("homography estimation failed: degenerate landmarks")
    rmse = float(np.sqrt(np.mean(err[inliers] ** 2))) if inliers.any() else float("inf")
    return H, rmse, inliers


def steady_contact(obs, frame_height: int, window: int = 9):
    """Re-estimate each observation's ground contact (image_x, image_y) from its track.

    The bottom edge of a person box is the noisiest edge: legs swing, feet blur,
    other players overlap it (on broadcast footage it moved about twice as much
    frame to frame as the top edge). So the contact is the top edge plus the
    track's running median box height. Boxes cut by the bottom of the image are
    left out of that median (their height is wrong) but still get a contact; a
    box cut at the top keeps its bottom edge. Needs the polars observation frame.
    """
    import polars as pl

    height = pl.col("bbox_y2") - pl.col("bbox_y1")
    cut_bottom = pl.col("bbox_y2") >= frame_height - 2
    cut_top = pl.col("bbox_y1") <= 1
    steady = (
        pl.when(cut_bottom | cut_top).then(None).otherwise(height)
        .rolling_median(window, min_samples=1, center=True)
        .over("track_id", order_by="frame_id")
    )  # fmt: skip
    return obs.with_columns(steady.alias("_h")).with_columns(
        pl.col("_h").forward_fill().backward_fill().over("track_id", order_by="frame_id")
    ).with_columns(
        ((pl.col("bbox_x1") + pl.col("bbox_x2")) / 2).cast(pl.Float32).alias("image_x"),
        pl.when(cut_top | pl.col("_h").is_null())
        .then(pl.col("bbox_y2"))
        .otherwise(pl.col("bbox_y1") + pl.col("_h"))
        .cast(pl.Float32)
        .alias("image_y"),
    ).drop("_h")
