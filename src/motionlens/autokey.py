"""Keyframes without clicking: lock a calibration onto the painted markings.

Start from the hand-annotated keyframes in a calibration file. From each one,
walk the shot by measured camera motion and, every `step` frames, nudge the
carried homography until the domain's markings sit on the line pixels of that
frame. A lock that matches the paint well is saved as a new keyframe (marked
"source": "auto"); two failed locks in a row end the walk.

Limits, found on 1080p broadcast footage:
- It needs paint in view. Panning across a stretch with only touchlines (between
  the centre circle and a penalty area) it either fails or, worse, latches onto
  the wrong line with a moderate score. That is why acceptance is strict
  (`min_found`): a wrong lock usually explains only half of the visible markings.
- It refines, it does not search: the start must be within ~40 px of the truth.
- At 360p distant lines are too thin; expect few accepted locks.
"""

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import polars as pl
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from motionlens.annotate import read_frame
from motionlens.calibrate import BINS, line_map
from motionlens.geometry import fit_homography, project

log = logging.getLogger("motionlens")
CAP = 40.0  # px: how far a marking may be from its line and still be pulled onto it


class Lines:
    """One frame's line pixels, as a distance map per line direction."""

    def __init__(self, image: np.ndarray, boxes: np.ndarray | None, markings: list[np.ndarray]):
        bins, self.field = line_map(image, boxes)
        self.dt = np.stack([
            np.minimum(cv2.distanceTransform(
                (~np.isin(bins, [(k - 1) % BINS, k, (k + 1) % BINS])).astype(np.uint8),
                cv2.DIST_L2, 3), CAP)
            for k in range(BINS)
        ])  # fmt: skip
        self.world = np.concatenate(markings)
        self.tangent = np.concatenate([np.gradient(m, axis=0) for m in markings])

    def distances(self, M: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """M: world -> image. (distance per marking point, 0 where not visible;
        indices of the visible ones)."""
        h, w = self.field.shape
        hom = np.c_[self.world, np.ones(len(self.world))] @ M.T
        q = hom[:, :2] / hom[:, 2:3]
        centre = np.r_[project(np.linalg.inv(M), [[w / 2, h / 2]])[0], 1.0] @ M.T
        seen = hom[:, 2] * centre[2] > 0  # in front of the camera
        seen &= (q[:, 0] > 1) & (q[:, 0] < w - 2) & (q[:, 1] > 1) & (q[:, 1] < h - 2)
        idx = np.flatnonzero(seen)
        idx = idx[self.field[q[idx, 1].astype(int), q[idx, 0].astype(int)] > 0]
        out = np.zeros(len(self.world))
        if len(idx):
            v = project(M, self.world[idx] + 0.5 * self.tangent[idx]) - q[idx]
            b = np.round((np.arctan2(v[:, 1], v[:, 0]) % np.pi) / (np.pi / BINS)).astype(int) % BINS
            for k in np.unique(b):
                m = b == k
                out[idx[m]] = map_coordinates(self.dt[k], [q[idx[m], 1], q[idx[m], 0]], order=1,
                                              mode="nearest")  # fmt: skip
        return out, idx

    def score(self, H: np.ndarray) -> tuple[float, float]:
        """(median px error of the markings that found their line, share that found one).
        (CAP, 0) when fewer than 40 marking points are visible."""
        d, idx = self.distances(np.linalg.inv(H))
        if len(idx) < 40:
            return CAP, 0.0
        found = d[idx] < CAP / 2
        return (float(np.median(d[idx][found])) if found.sum() >= 40 else CAP), float(found.mean())

    def lock(self, H: np.ndarray, rounds: int = 3) -> np.ndarray:
        """H (image -> world) nudged so the markings sit on the line pixels."""
        h, w = self.field.shape
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        M = np.linalg.inv(H)

        def moved(delta):  # the homography that shifts the four image corners by delta
            return cv2.getPerspectiveTransform(corners, corners + delta.reshape(4, 2).astype(np.float32))

        for _ in range(rounds):
            sol = least_squares(lambda d, M=M: self.distances(moved(d) @ M)[0], np.zeros(8),
                                loss="soft_l1", f_scale=3.0, diff_step=0.75, max_nfev=60)  # fmt: skip
            M = moved(sol.x) @ M
        H = np.linalg.inv(M)
        return H / H[2, 2]


def as_keyframe(H: np.ndarray, frame_id: int, shape, bounds, score: float, found: float) -> dict:
    """Point correspondences that reproduce H: a world grid, where it falls in the image."""
    x1, y1, x2, y2 = bounds
    grid = np.array([[x, y] for x in np.linspace(x1, x2, 21) for y in np.linspace(y1, y2, 11)])
    image = project(np.linalg.inv(H), grid)
    ok = (image[:, 0] > 0) & (image[:, 0] < shape[1]) & (image[:, 1] > 0) & (image[:, 1] < shape[0])
    ok &= np.linalg.norm(project(H, image) - grid, axis=1) < 1e-3  # drops points behind the camera
    return {"frame_id": int(frame_id), "image_points": image[ok].round(2).tolist(),
            "world_points": grid[ok].round(3).tolist(), "source": "auto",
            "line_error_px": round(score, 2), "markings_found": round(found, 2)}  # fmt: skip


def run(video_id: str, calibration_path: str | Path, out_dir: str | Path, markings: list[np.ndarray],
        step: int = 10, max_error_px: float = 3.2, min_found: float = 0.8) -> list[int]:  # fmt: skip
    """Add auto keyframes to the calibration file. Returns their frame ids.

    Existing auto keyframes are discarded and rebuilt; hand-annotated ones are
    never changed."""
    if not markings:
        raise ValueError("no field markings for this domain: nothing to lock onto")
    bronze = Path(out_dir) / "bronze" / video_id
    video = json.loads((bronze / "run.json").read_text())["video"]["path"]
    motion = pl.read_parquet(bronze / "camera_motion.parquet")
    frame_ids = motion["frame_id"].to_list()
    G = [None if g is None else np.array(g).reshape(3, 3) for g in motion["g"].to_list()]
    boxes = {f: g.select("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2").to_numpy()
             for (f,), g in pl.read_parquet(bronze / "observations.parquet").group_by("frame_id")}  # fmt: skip

    path = Path(calibration_path)
    cal = json.loads(path.read_text())
    manual = [k for k in cal["keyframes"] if k.get("source") != "auto"]
    if not manual:
        raise ValueError(f"{path}: needs at least one hand-annotated keyframe to start from")
    bounds = cal.get("bounds")
    if not bounds:
        raise ValueError(f"{path}: needs 'bounds' to place the auto keyframes")
    taken = {k["frame_id"] for k in manual}
    auto: dict[int, tuple[dict, np.ndarray]] = {}

    def lock_at(i: int, H: np.ndarray) -> np.ndarray | None:
        f = frame_ids[i]
        if f in auto:  # another walk already locked this frame
            return auto[f][1]
        image = read_frame(video, f)
        lines = Lines(image, boxes.get(f), markings)
        locked = lines.lock(H)
        score, found = lines.score(locked)
        if score > max_error_px or found < min_found:
            log.info("frame %d: no lock (%.1f px, %.0f %% of markings)", f, score, 100 * found)
            return None
        if f not in taken:
            auto[f] = (as_keyframe(locked, f, image.shape, bounds, score, found), locked)
        return locked

    for kf in manual:
        start = int(np.abs(np.array(frame_ids) - kf["frame_id"]).argmin())
        H0, _, _ = fit_homography(kf["image_points"], kf["world_points"], ransac_threshold=1e9)
        for direction in (1, -1):
            H, i, since, fails = H0, start, 0, 0
            while 0 <= i + direction < len(frame_ids) and fails < 2:
                g = G[i + direction] if direction > 0 else G[i]
                if g is None:  # scene cut
                    break
                H = H @ np.linalg.inv(g) if direction > 0 else H @ g
                i, since = i + direction, since + 1
                if frame_ids[i] in taken and i != start:  # reached another hand keyframe
                    break
                if since >= step:
                    locked = lock_at(i, H)
                    fails = 0 if locked is not None else fails + 1
                    H = locked if locked is not None else H
                    since = 0

    cal["keyframes"] = sorted(manual + [k for k, _ in auto.values()], key=lambda k: k["frame_id"])
    path.write_text(json.dumps(cal, indent=1))
    log.info("auto keyframes: %d added to %d hand-annotated in %s", len(auto), len(manual), path)
    return sorted(auto)
