"""A synthetic clip with known ground truth.

Used by the tests and by `motionlens demo` to exercise every stage without real
footage or a detection model: the camera pans and zooms over a textured field
while two groups of coloured boxes move along known world paths.
"""

import json
from pathlib import Path

import cv2
import numpy as np

from motionlens.geometry import project
from motionlens.registry import PITCH_RULES

PX_PER_METRE = 10
DROPPED_TRACK, DROPPED_FRAMES = 3, range(60, 66)  # one simulated occlusion


def _field(rng) -> np.ndarray:
    field = np.full((681, 1051, 3), (40, 130, 40), np.int16)
    field += rng.integers(-30, 30, field.shape[:2])[..., None]  # texture to track
    field = field.clip(0, 255).astype(np.uint8)
    white = (255, 255, 255)
    cv2.rectangle(field, (0, 0), (1050, 680), white, 4)  # touchlines and goal lines
    cv2.line(field, (525, 0), (525, 680), white, 2)  # halfway line
    cv2.circle(field, (525, 340), 92, white, 2)  # centre circle, r = 9.15 m
    for x1, x2 in ((0, 165), (885, 1050)):  # penalty areas
        cv2.rectangle(field, (x1, 138), (x2, 542), white, 2)
    return field


def _camera(i: int, n: int, size: tuple[int, int]) -> np.ndarray:
    """World -> image homography for frame i: pans along x and zooms in slightly."""
    centre = 42 + 20 * i / (n - 1)
    zoom = 1 - 0.15 * i / (n - 1)
    w, h = size
    world = np.float32([
        [centre - 30 * zoom, 66], [centre + 30 * zoom, 66],  # far edge, top of image
        [centre + 18 * zoom, 2], [centre - 18 * zoom, 2],    # near edge, bottom of image
    ])  # fmt: skip
    return cv2.getPerspectiveTransform(world, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))


def _paths(n: int, fps: float, rng) -> np.ndarray:
    """(n, 12, 2) world positions: everyone stands still for 1 s, then the two
    lines run past each other."""
    t = np.clip(np.arange(n) / fps - 1.0, 0, None)[:, None]
    y0 = np.linspace(12, 56, 6)
    speed = rng.uniform(3.5, 7.0, 12)
    drift = rng.uniform(-1.5, 1.5, 12)
    side = np.r_[np.ones(6), -np.ones(6)]
    x = np.r_[np.full(6, 47.5), np.full(6, 57.5)] + side * speed * t
    y = np.r_[y0, y0 + 2.5] + drift * t
    return np.stack([x, y], axis=-1)


def make_demo(
    out_dir: str | Path, size: tuple[int, int] = (1280, 720), n_frames: int = 150,
    fps: float = 30.0, seed: int = 0,
):  # fmt: skip
    """Write `demo.mp4` and `demo_calibration.json` into out_dir.

    Returns (video_path, calibration_path, detect, truth) where `detect` is a
    ground-truth stand-in for the YOLO detector and `truth[frame, track - 1]` is
    the true world position.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    field, truth = _field(rng), _paths(n_frames, fps, rng)
    w, h = size
    to_world_px = np.diag([1 / PX_PER_METRE, 1 / PX_PER_METRE, 1.0])
    colours = [(40, 40, 220)] * 6 + [(230, 90, 30)] * 6  # BGR: red line, blue line

    video = out_dir / "demo.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    detections, cameras = {}, []
    for i in range(n_frames):
        H = _camera(i, n_frames, size)
        cameras.append(H)
        frame = cv2.warpPerspective(field, H @ to_world_px, size)
        feet = project(H, truth[i])
        scale = np.linalg.norm(project(H, truth[i] + [1, 0]) - feet, axis=1)  # px per metre
        boxes, ids = [], []
        for j in np.argsort(-truth[i, :, 1]):  # far players first
            u, v = feet[j]
            box = [u - 0.4 * scale[j], v - 2.0 * scale[j], u + 0.4 * scale[j], v]
            if not (0 <= u < w and 0 <= v < h):
                continue
            cv2.rectangle(frame, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])),
                          colours[j], -1)  # fmt: skip
            if j + 1 == DROPPED_TRACK and i in DROPPED_FRAMES:
                continue  # drawn but "missed" by the detector
            boxes.append(box)
            ids.append(int(j + 1))
        writer.write(frame)
        detections[i] = (np.array(boxes).reshape(-1, 4), ids, ["person"] * len(ids),
                         [0.9] * len(ids))  # fmt: skip
    writer.release()

    def landmarks(i):
        grid = np.array([[x, y] for x in range(0, 106, 5) for y in (4, 24, 44, 64)], float)
        image = project(cameras[i], grid)
        seen = (image[:, 0] > 0) & (image[:, 0] < w) & (image[:, 1] > 0) & (image[:, 1] < h)
        clicked = image[seen] + rng.normal(0, 1.0, (seen.sum(), 2))  # hand-click noise
        return {"frame_id": i, "image_points": clicked.round(1).tolist(),
                "world_points": grid[seen].tolist()}  # fmt: skip

    calibration = out_dir / "demo_calibration.json"
    calibration.write_text(json.dumps({
        "calibration_id": "demo", "video_id": "demo", "units": "metres",
        "rules": PITCH_RULES, "bounds": [0, 0, 105, 68],
        "keyframes": [landmarks(0), landmarks(n_frames - 1)],
    }, indent=1))  # fmt: skip
    return video, calibration, lambda frame_id, image: detections[frame_id], truth
