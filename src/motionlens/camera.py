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


def overlay_regions(static: np.ndarray | None, min_area: int = 300) -> list[tuple[np.ndarray, tuple]]:
    """Broadcast graphics inside the static mask: (pixel mask, (x, y, w, h)) per
    region. Only regions in the top or bottom quarter of the picture (where
    graphics sit; still grass in mid-picture is not one), eroded back from the
    mask's dilation so they hold only the graphic's own pixels."""
    if static is None:
        return []
    h = static.shape[0]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(static.astype(np.uint8))
    out = []
    for i in range(1, n):
        x, y, w, hh, area = stats[i]
        if area < min_area or (y > h * 0.25 and y + hh < h * 0.75):
            continue
        core = cv2.erode((lab == i).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        if core.sum() >= 50:
            out.append((core, (int(x), int(y), int(w), int(hh))))
    return out


class OverlayWatch:
    """Counts, per frame and graphic, the pixels that changed strongly and stayed
    changed: the mean of the `window` frames after differs from the mean of the
    `window` frames before by more than `level` grey levels. A score update moves
    a digit's pixels by 100+; compression noise and fades stay well below."""

    def __init__(self, regions, window: int = 8, level: float = 60.0):
        self.regions, self.window, self.level = regions, window, level
        self.buffer: list[tuple[int, list[np.ndarray]]] = []
        self.rows: list[tuple] = []

    def add(self, frame_id: int, gray: np.ndarray) -> None:
        if not self.regions:
            return
        self.buffer.append((frame_id, [gray[m].astype(np.float32) for m, _ in self.regions]))
        w = self.window
        if len(self.buffer) < 2 * w:
            return
        f = self.buffer[w][0]
        for r, (_, box) in enumerate(self.regions):
            before = np.mean([b[1][r] for b in self.buffer[:w]], axis=0)
            after = np.mean([b[1][r] for b in self.buffer[w:]], axis=0)
            strong = int((np.abs(after - before) > self.level).sum())
            if strong:
                self.rows.append((f, r, *box, strong))
        self.buffer.pop(0)
