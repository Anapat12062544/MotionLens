from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Config:
    weights: str = "yolo11n.pt"
    device: str = "auto"
    conf: float = 0.25
    imgsz: int = 1280
    classes: list[int] | None = None
    tracker: str = "bytetrack.yaml"
    stride: int = 1
    max_frames: int | None = None
    out_dir: str = "data"
    annotated_video: bool = True

    # --- silver: calibration. Distances are in the calibration's world units. ---
    calibration_max_rmse: float = 1.0  # reject a keyframe whose landmark fit is worse
    max_reprojection_error: float = 1.5  # rows above this are flagged unreliable
    max_propagate_frames: int = 150  # processed frames a homography may be carried from a keyframe
    bounds_margin: float = 5.0  # allowed distance outside the calibration's bounds
    airborne_classes: tuple[str, ...] = ("sports ball",)  # not on the ground plane

    # --- silver: groups and trajectories ---
    teams: int = 2  # colour clusters for group_id; 0 disables
    group_class: str = "person"
    max_gap_frames: int = 10  # longest gap (processed frames) bridged by interpolation
    smooth_window: int = 9  # Savitzky-Golay window in processed frames; < 5 disables
    max_speed: float = 12.0  # world units per second; faster is flagged unreliable

    # --- gold ---
    grid_cell: float = 2.0  # occupancy cell size
    proximity_radius: float = 5.0
    movement_clusters: int = 4
    domain: str | None = None  # "football" adds the football analyses

    def __post_init__(self):
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")
        if self.domain not in (None, "football"):
            raise ValueError(f"unknown domain: {self.domain}")
        if not 0 <= self.conf <= 1:
            raise ValueError(f"conf must be in [0, 1], got {self.conf}")


def load(path: str | Path | None) -> Config:
    """Unknown keys raise TypeError, so a typo in the YAML fails loudly."""
    if path is None:
        return Config()
    return Config(**(yaml.safe_load(Path(path).read_text()) or {}))
