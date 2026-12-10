"""Camera motion between consecutive processed frames, from background features."""

import cv2
import numpy as np

MIN_POINTS = 20


def interframe(prev_gray: np.ndarray, gray: np.ndarray, boxes=None) -> np.ndarray | None:
    """Homography mapping the previous image onto the current one.

    Returns None when the two frames cannot be related: a scene cut, or too
    little trackable background. The caller starts a new scene there.
    `boxes` are the entity boxes of the previous frame; features inside them are
    ignored so moving entities do not vote on the camera motion.
    """
    h0 = cv2.calcHist([prev_gray], [0], None, [32], [0, 256])
    h1 = cv2.calcHist([gray], [0], None, [32], [0, 256])
    if cv2.compareHist(h0, h1, cv2.HISTCMP_CORREL) < 0.5:
        return None

    mask = np.full(prev_gray.shape, 255, np.uint8)
    if boxes is not None:
        for x1, y1, x2, y2 in np.asarray(boxes).reshape(-1, 4).astype(int):
            mask[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0)] = 0
    # ponytail: static broadcast graphics (score bug) also produce features. RANSAC
    # outvotes them while the field dominates the frame; mask them if it does not.
    p0 = cv2.goodFeaturesToTrack(prev_gray, 500, 0.01, 8, mask=mask)
    if p0 is None or len(p0) < MIN_POINTS:
        return None
    p1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None)
    good = status.ravel() == 1
    if good.sum() < MIN_POINTS:
        return None
    G, inliers = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 3.0)
    if G is None or inliers.sum() < MIN_POINTS:
        return None
    return G
