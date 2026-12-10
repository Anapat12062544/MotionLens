"""Camera motion between consecutive processed frames, from background features."""

import cv2
import numpy as np

MIN_POINTS = 20


def static_mask(video, samples: int = 40) -> np.ndarray | None:
    """Pixels that never change while the camera moves: score bug, channel logo,
    watermark. Features there say "no motion" and drag the estimate (masking them
    halved the drift on a broadcast clip). None if the clip is too short to tell,
    or if most of the picture is still (a fixed camera: nothing to mask)."""
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    grays = []
    for i in np.linspace(0, max(n - 1, 0), min(samples, n)).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, image = cap.read()
        if ok:
            grays.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32))
    cap.release()
    if len(grays) < 10:
        return None
    still = (np.std(grays, axis=0) < 6).astype(np.uint8)
    if still.mean() > 0.3:
        return None
    return cv2.dilate(still, np.ones((7, 7), np.uint8)).astype(bool)


def interframe(
    prev_gray: np.ndarray, gray: np.ndarray, boxes=None, static: np.ndarray | None = None
) -> np.ndarray | None:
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
    if static is not None:
        mask[static] = 0
    p0 = cv2.goodFeaturesToTrack(prev_gray, 800, 0.01, 6, mask=mask)
    if p0 is None or len(p0) < MIN_POINTS:
        return None
    p1, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, winSize=(21, 21), maxLevel=4)
    good = status.ravel() == 1
    if good.sum() < MIN_POINTS:
        return None
    G, inliers = cv2.findHomography(p0[good], p1[good], cv2.RANSAC, 2.0)
    if G is None or inliers.sum() < MIN_POINTS:
        return None
    return G
