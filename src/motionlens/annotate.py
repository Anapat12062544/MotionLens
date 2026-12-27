"""Manual landmark annotation: click known points on a frame, then type where
each one is on the ground plane, or pick the line or circle it sits on. Adds a
keyframe to a calibration file."""

import json
from pathlib import Path

import cv2
import numpy as np

from motionlens.calibrate import annotation_markings, fit_keyframe
from motionlens.geometry import fit_homography
from motionlens.registry import for_calibration, get


def read_frame(video: str | Path, frame_id: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"cannot read frame {frame_id} of {video}")
    return image


def _load_or_empty(path: Path, video_id: str) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return {"calibration_id": path.stem, "video_id": video_id, "keyframes": []}
    return {"calibration_id": path.stem, "video_id": video_id, "keyframes": []}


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


def _print_markings(marks: list[dict]) -> None:
    print("Markings (click anywhere on the paint, then pick its number or id):")
    for i, mark in enumerate(marks, 1):
        print(f"  {i:2d}  {mark['kind']:6s}  {mark['id']}  {mark['label']}")
    print("Or type a landmark as: x y")


def identify_clicks(
    image_points: list[list[float]], marks: list[dict],
) -> tuple[list, list, list, list]:
    """Ask what each click is. Returns image_points, world_points, lines, circles."""
    by_id = {m["id"]: m for m in marks}
    points_img, points_world, lines, circles = [], [], [], []
    _print_markings(marks)
    for i, image_point in enumerate(image_points, 1):
        while True:
            raw = input(f"  click {i} at ({image_point[0]:.0f}, {image_point[1]:.0f}): ").strip()
            if not raw:
                print("  type x y, a marking number, or a marking id")
                continue
            mark = None
            if raw in by_id:
                mark = by_id[raw]
            elif raw.isdigit() and 1 <= int(raw) <= len(marks):
                mark = marks[int(raw) - 1]
            if mark is not None:
                item = {"image_point": image_point, "marking": mark["id"]}
                (lines if mark["kind"] == "line" else circles).append(item)
                break
            try:
                x, y = map(float, raw.replace(",", " ").split())
            except ValueError:
                print("  two numbers for a landmark, or a marking number / id")
                continue
            points_img.append(image_point)
            points_world.append([x, y])
            break
    return points_img, points_world, lines, circles


def _constraint_count(image_points, line_annotations, circle_annotations) -> int:
    return 2 * len(image_points) + len(line_annotations) + len(circle_annotations)


def save_keyframe(
    path: str | Path, video_id: str, frame_id: int, image_points, world_points,
    units: str | None = None, bounds: list[float] | None = None,
    rules: str | None = None, line_annotations=None, circle_annotations=None,
) -> float:  # fmt: skip
    """Add or replace the keyframe for frame_id. Returns the fit RMSE in world units."""
    path = Path(path)
    line_annotations = list(line_annotations or [])
    circle_annotations = list(circle_annotations or [])
    image_points = list(image_points or [])
    world_points = list(world_points or [])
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
        cal["rules"] = get(rules).key
    keyframe = {"frame_id": frame_id, "image_points": image_points, "world_points": world_points}
    if line_annotations:
        keyframe["line_annotations"] = line_annotations
    if circle_annotations:
        keyframe["circle_annotations"] = circle_annotations
    if line_annotations or circle_annotations:
        _, rmse, _ = fit_keyframe(keyframe, cal)  # fails early on bad input
    else:
        _, rmse, _ = fit_homography(image_points, world_points)  # fails early on bad input
    cal["keyframes"] = sorted(
        [k for k in cal["keyframes"] if k["frame_id"] != frame_id] + [keyframe],
        key=lambda k: k["frame_id"],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cal, indent=1))
    return rmse


def annotate(video, frame_id: int, path, units=None, bounds=None) -> None:
    path = Path(path)
    clicks = click_points(read_frame(video, frame_id), landmark_window_title(path))
    cal = _load_or_empty(path, Path(video).stem)
    if units:
        cal["units"] = units
    if bounds:
        cal["bounds"] = bounds
    sport = for_calibration(cal)
    if bounds is None and "bounds" not in cal:
        cal["bounds"] = list(sport.bounds)
    marks = annotation_markings(cal)
    print("Identify each click: a landmark x y, or a line/circle from the list.")
    image_points, world_points, lines, circles = identify_clicks(clicks, marks)
    dof = _constraint_count(image_points, lines, circles)
    if dof < 8:
        raise SystemExit(
            f"need at least 8 constraints (a landmark counts 2, a line or circle click 1), "
            f"got {dof}; nothing saved"
        )
    rmse = save_keyframe(
        path, Path(video).stem, frame_id, image_points, world_points, units, bounds,
        line_annotations=lines, circle_annotations=circles,
    )  # fmt: skip
    print(f"saved keyframe {frame_id} to {path} (fit rmse {rmse:.2f} world units)")
