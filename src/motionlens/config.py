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
    ball_class: int = 32  # COCO "sports ball"
    ball_conf: float | None = 0.05  # separate low-threshold ball pass; None skips it
    stride: int = 1
    max_frames: int | None = None
    out_dir: str = "data"
    annotated_video: bool = True

    # --- silver: calibration. Distances are in the calibration's world units. ---
    calibration_max_rmse: float = 1.0  # reject a keyframe whose landmark fit is worse
    max_reprojection_error: float = 1.5  # rows above this are flagged unreliable
    max_propagate_frames: int = 150  # processed frames a homography may be carried from a keyframe
    drift_per_frame: float = 0.05  # assumed error growth per frame carried from one keyframe only
    check_lines: bool = True  # check each frame's calibration against the domain's field markings
    max_line_error_px: float = 8.0  # frames whose markings miss their lines by more are unreliable
    contact: str = "head"  # ground contact: "bottom" of the box, or "head" + steadied box height
    bounds_margin: float = 5.0  # allowed distance outside the calibration's bounds
    airborne_classes: tuple[str, ...] = ("sports ball",)  # not on the ground plane

    # --- silver: groups and trajectories ---
    teams: int = 2  # colour clusters for group_id; 0 disables
    other_groups: int = 0  # extra colour clusters for non-team people; they get no group_id
    group_class: str = "person"
    max_gap_frames: int = 10  # longest gap (processed frames) bridged by interpolation
    smoother: str = "kalman"  # "kalman" (constant velocity + RTS smoother), "savgol" or "none"
    smooth_window: int = 9  # Savitzky-Golay window in processed frames (smoother: savgol)
    motion_noise: float = 4.0  # Kalman: random acceleration, world units / s^2
    position_noise: float = 0.3  # Kalman: position noise when the projection gives none, world units
    contact_noise_px: float = 1.5  # ground-contact noise in pixels; projected per row into world units
    switch_frames: int = 3  # this many unexplainable positions in a row end the trajectory
    max_speed: float = 12.0  # world units per second; faster is flagged unreliable

    # --- gold ---
    grid_cell: float = 2.0  # occupancy cell size
    proximity_radius: float = 5.0
    movement_clusters: int = 4
    domain: str | None = None  # "football" (soccer) adds formation, separation, pitch zones

    def __post_init__(self):
        if self.stride < 1:
            raise ValueError(f"stride must be >= 1, got {self.stride}")
        if self.domain not in (None, "football"):
            raise ValueError(f"unknown domain: {self.domain}")
        if self.smoother not in ("kalman", "savgol", "none"):
            raise ValueError(f"smoother must be kalman, savgol or none, got {self.smoother}")
        if self.contact not in ("bottom", "head"):
            raise ValueError(f"contact must be 'bottom' or 'head', got {self.contact}")
        if not 0 <= self.conf <= 1:
            raise ValueError(f"conf must be in [0, 1], got {self.conf}")


def load(path: str | Path | None) -> Config:
    """Unknown keys raise TypeError, so a typo in the YAML fails loudly."""
    if path is None:
        return Config()
    return Config(**(yaml.safe_load(Path(path).read_text()) or {}))
