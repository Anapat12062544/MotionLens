"""Video ingestion. A source is anything that yields (frame_id, timestamp_ms, image);
a future live stream is another generator with the same shape."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMeta:
    video_id: str
    path: str
    fps: float
    width: int
    height: int
    frame_count: int

    def to_dict(self) -> dict:
        return asdict(self)


def _open(path: str | Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    if cap.get(cv2.CAP_PROP_FPS) <= 0:
        cap.release()
        raise ValueError(f"video reports no FPS, timestamps would be meaningless: {path}")
    return cap


def probe(path: str | Path) -> VideoMeta:
    cap = _open(path)
    try:
        return VideoMeta(
            video_id=Path(path).stem,
            path=str(path),
            fps=cap.get(cv2.CAP_PROP_FPS),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        cap.release()


def frames(
    path: str | Path, stride: int = 1, max_frames: int | None = None
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_id, timestamp_ms, BGR image) for every `stride`-th frame.

    frame_id is the index in the source video, so it stays comparable across
    runs with different strides.
    """
    cap = _open(path)
    # ponytail: timestamp = frame_id / fps assumes constant frame rate. For
    # variable-frame-rate files switch to CAP_PROP_POS_MSEC or PyAV timestamps.
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_id = emitted = 0
    try:
        while max_frames is None or emitted < max_frames:
            if frame_id % stride:
                if not cap.grab():  # skip without decoding
                    break
            else:
                ok, image = cap.read()
                if not ok:
                    break
                yield frame_id, frame_id * 1000.0 / fps, image
                emitted += 1
            frame_id += 1
    finally:
        cap.release()
