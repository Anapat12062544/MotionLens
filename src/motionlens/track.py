"""Bronze stage: video -> tracked observations, camera motion, appearance, annotated video."""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import polars as pl

from motionlens.ball import CANDIDATES
from motionlens.camera import OverlayWatch, interframe, overlay_regions, static_mask
from motionlens.config import Config
from motionlens.geometry import ground_contact
from motionlens.ingest import frames, probe
from motionlens.schema import OBSERVATION_SCHEMA, empty_row, validate

log = logging.getLogger("motionlens")

# (frame_id, image) -> (boxes xyxy (N, 4), track ids, class names, confidences)
Detector = Callable[[int, np.ndarray], tuple[np.ndarray, list[int], list[str], list[float]]]


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def yolo_detector(cfg: Config, device: str) -> Detector:
    from ultralytics import YOLO  # slow import, keep it out of module load

    model = YOLO(cfg.weights)

    def detect(frame_id, image):
        r = model.track(
            image, persist=True, tracker=cfg.tracker, conf=cfg.conf, imgsz=cfg.imgsz,
            classes=cfg.classes, device=device, verbose=False,
        )[0]  # fmt: skip
        b = r.boxes
        if b.id is None:  # nothing tracked in this frame
            return np.empty((0, 4)), [], [], []
        return (
            b.xyxy.cpu().numpy(),
            b.id.int().tolist(),
            [r.names[int(c)] for c in b.cls],
            b.conf.tolist(),
        )

    return detect


def yolo_ball_finder(cfg: Config, device: str):
    """(image) -> (n, 4) [x, y, size, confidence]: every ball candidate, however weak.
    The ball tracker (ball.py) sorts real from false; the general tracker is too
    strict for an object of a few pixels."""
    from ultralytics import YOLO

    model = YOLO(cfg.weights)

    def find(image):
        b = model.predict(image, classes=[cfg.ball_class], conf=cfg.ball_conf,
                          imgsz=cfg.imgsz, device=device, verbose=False)[0].boxes  # fmt: skip
        if len(b) == 0:
            return np.empty((0, 4))
        xyxy = b.xyxy.cpu().numpy()
        return np.c_[(xyxy[:, 0] + xyxy[:, 2]) / 2, (xyxy[:, 1] + xyxy[:, 3]) / 2,
                     xyxy[:, 2] - xyxy[:, 0], b.conf.cpu().numpy()]  # fmt: skip

    return find


def _torso_colour(image: np.ndarray, box) -> tuple[float, float, float] | None:
    """Median LAB colour of the upper-middle part of a box (roughly the jersey),
    over the pixels that are not grass. A small or leaning player leaves a lot of
    pitch in the crop; averaged in, it made a dark kit and a pale referee look alike.
    A kit that is itself grass-green keeps every pixel (nothing else is left)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = image[
        max(int(y1 + 0.2 * h), 0) : int(y1 + 0.5 * h),
        max(int(x1 + 0.3 * w), 0) : int(x2 - 0.3 * w),
    ]
    if crop.size == 0:
        return None
    grass = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (30, 40, 30), (95, 255, 255)) > 0
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    pixels = lab[~grass] if (~grass).mean() >= 0.25 else lab.reshape(-1, 3)
    return tuple(np.median(pixels, axis=0).tolist())


def run(video: str | Path, cfg: Config, detect: Detector | None = None) -> Path:
    meta = probe(video)
    device = resolve_device(cfg.device) if detect is None else "n/a"
    find_ball = yolo_ball_finder(cfg, device) if detect is None and cfg.ball_conf else None
    detect = detect or yolo_detector(cfg, device)
    out = Path(cfg.out_dir) / "bronze" / meta.video_id
    out.mkdir(parents=True, exist_ok=True)
    log.info("video=%s fps=%.2f size=%dx%d frames=%d device=%s",
             meta.video_id, meta.fps, meta.width, meta.height, meta.frame_count, device)  # fmt: skip

    # ponytail: rows held in memory, fine for clips of a few minutes. For full
    # games, flush per-chunk with pyarrow.parquet.ParquetWriter.
    rows: list[dict] = []
    motion: list[dict] = []
    colours: list[dict] = []
    balls: list[tuple] = []
    writer = None
    prev_gray = prev_boxes = None
    static = static_mask(video)
    overlays = OverlayWatch(overlay_regions(static))
    scene_id = 0
    start = time.perf_counter()

    for frame_id, timestamp_ms, image in frames(video, cfg.stride, cfg.max_frames):
        xyxy, ids, classes, confs = detect(frame_id, image)
        if find_ball is not None:
            balls += [(frame_id, *c) for c in find_ball(image).tolist()]

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        overlays.add(frame_id, gray)
        G = None if prev_gray is None else interframe(prev_gray, gray, prev_boxes, static)
        if G is None and prev_gray is not None:
            scene_id += 1
        motion.append({
            "frame_id": frame_id, "scene_id": scene_id,
            "g": None if G is None else G.ravel().tolist(),
        })  # fmt: skip
        prev_gray, prev_boxes = gray, xyxy

        contact = ground_contact(xyxy)
        for i, track_id in enumerate(ids):
            rows.append(empty_row() | {
                "video_id": meta.video_id,
                "scene_id": scene_id,
                "frame_id": frame_id,
                "timestamp_ms": timestamp_ms,
                "track_id": track_id,
                "entity_class": classes[i],
                "bbox_x1": xyxy[i, 0], "bbox_y1": xyxy[i, 1],
                "bbox_x2": xyxy[i, 2], "bbox_y2": xyxy[i, 3],
                "detection_confidence": confs[i],
                "image_x": contact[i, 0], "image_y": contact[i, 1],
                "position_source": "observed",
                "quality_flag": "uncalibrated",
            })  # fmt: skip
            if (lab := _torso_colour(image, xyxy[i])) is not None:
                colours.append({"frame_id": frame_id, "track_id": track_id,
                                "l": lab[0], "a": lab[1], "b": lab[2]})  # fmt: skip

        if cfg.annotated_video:
            if writer is None:
                writer = cv2.VideoWriter(
                    str(out / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                    meta.fps / cfg.stride, (meta.width, meta.height),
                )  # fmt: skip
            for (x1, y1, x2, y2), track_id in zip(xyxy.astype(int).tolist(), ids):
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(image, str(track_id), (x1, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)  # fmt: skip
            writer.write(image)

    if writer is not None:
        writer.release()
    elapsed = time.perf_counter() - start

    df = pl.DataFrame(rows, schema=OBSERVATION_SCHEMA)
    validate(df)
    df.write_parquet(out / "observations.parquet")
    pl.DataFrame(
        motion, schema={"frame_id": pl.Int64, "scene_id": pl.Int32, "g": pl.List(pl.Float64)}
    ).write_parquet(out / "camera_motion.parquet")
    pl.DataFrame(
        colours,
        schema={"frame_id": pl.Int64, "track_id": pl.Int64,
                "l": pl.Float64, "a": pl.Float64, "b": pl.Float64},
    ).write_parquet(out / "appearance.parquet")  # fmt: skip
    pl.DataFrame(overlays.rows, schema={"frame_id": pl.Int64, "region": pl.Int32, "x": pl.Int32,
                 "y": pl.Int32, "w": pl.Int32, "h": pl.Int32, "strong_pixels": pl.Int32},
                 orient="row").write_parquet(out / "overlay_changes.parquet")  # fmt: skip
    if find_ball is not None:
        pl.DataFrame(balls, schema=CANDIDATES, orient="row").write_parquet(out / "ball_candidates.parquet")

    summary = {
        "video": meta.to_dict(),
        "config": asdict(cfg),
        "device": device,
        "frames_processed": len(motion),
        "scenes": scene_id + 1,
        "observations": df.height,
        "tracks": df["track_id"].n_unique(),
        "frames_per_second": round(len(motion) / elapsed, 2) if elapsed else None,
    }
    (out / "run.json").write_text(json.dumps(summary, indent=2))
    log.info("frames=%d scenes=%d observations=%d tracks=%d fps=%s out=%s", len(motion),
             scene_id + 1, df.height, summary["tracks"], summary["frames_per_second"], out)  # fmt: skip
    return out
