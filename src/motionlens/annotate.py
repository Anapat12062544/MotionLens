"""Manual landmark annotation: click known points on a frame, then type where
each one is on the ground plane. Adds a keyframe to a calibration file."""

import json
from pathlib import Path

import cv2
import numpy as np

from motionlens.geometry import fit_homography


def read_frame(video: str | Path, frame_id: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"cannot read frame {frame_id} of {video}")
    return image


def landmark_window_title(path: str | Path) -> str:
    """OpenCV title: README landmark tables, plus the active rules display name when set."""
    hint = "README landmark tables"
    path = Path(path)
    name = None
    if path.exists():
        try:
            cal = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            cal = {}
        rules = cal.get("rules")
        if rules:
            from motionlens.registry import get

            try:
                name = get(rules).display_name
            except ValueError:
                name = None
    if name:
        return f"{name} landmarks | {hint} | u = undo | Enter = done"
    return f"click landmarks | {hint} | u = undo | Enter = done"


def click_points(image: np.ndarray, title: str | None = None) -> list[list[float]]:
    points: list[list[float]] = []
    title = title or "click landmarks | README landmark tables | u = undo | Enter = done"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append([float(x), float(y)])

    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(title, on_mouse)
    while True:
        view = image.copy()
        for i, (x, y) in enumerate(points, 1):
            cv2.circle(view, (int(x), int(y)), 5, (0, 255, 255), -1)
            cv2.putText(view, str(i), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)  # fmt: skip
        cv2.imshow(title, view)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u") and points:
            points.pop()
        elif key in (13, 10, ord("q")):
            break
    cv2.destroyAllWindows()
    cv2.waitKey(1)
    return points


def save_keyframe(
    path: str | Path, video_id: str, frame_id: int, image_points, world_points,
    units: str | None = None, bounds: list[float] | None = None,
    rules: str | None = None,
) -> float:  # fmt: skip
    """Add or replace the keyframe for frame_id. Returns the fit RMSE in world units."""
    _, rmse, _ = fit_homography(image_points, world_points)  # fails early on bad input
    path = Path(path)
    cal = (
        json.loads(path.read_text())
        if path.exists()
        else {"calibration_id": path.stem, "video_id": video_id, "keyframes": []}
    )
    if units:
        cal["units"] = units
    if bounds:
        cal["bounds"] = bounds
    if rules is not None:
        from motionlens.registry import get

        cal["rules"] = get(rules).key
    cal["keyframes"] = sorted(
        [k for k in cal["keyframes"] if k["frame_id"] != frame_id]
        + [{"frame_id": frame_id, "image_points": image_points, "world_points": world_points}],
        key=lambda k: k["frame_id"],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cal, indent=1))
    return rmse


def annotate(video, frame_id: int, path, units=None, bounds=None) -> None:
    image_points = click_points(read_frame(video, frame_id), landmark_window_title(path))
    if len(image_points) < 4:
        raise SystemExit(f"need at least 4 landmarks, got {len(image_points)}; nothing saved")
    print("Type the ground-plane position of each numbered point as: x y")
    world_points = []
    for i in range(1, len(image_points) + 1):
        while True:
            try:
                x, y = map(float, input(f"  point {i}: ").replace(",", " ").split())
                break
            except ValueError:
                print("  two numbers please, e.g. 30 0")
        world_points.append([x, y])
    rmse = save_keyframe(path, Path(video).stem, frame_id, image_points, world_points,
                         units, bounds)  # fmt: skip
    print(f"saved keyframe {frame_id} to {path} (fit rmse {rmse:.2f} world units)")
