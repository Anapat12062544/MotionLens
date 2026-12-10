"""Image plane <-> ground plane. Domain-agnostic: world units are whatever the
landmark coordinates are given in (yards, metres, ...)."""

import cv2
import numpy as np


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
