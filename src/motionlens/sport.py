"""The sport interface. Callers ask a sport for its field, its events and its
analyses; they never name one."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl


@dataclass(frozen=True)
class GoldInputs:
    """What a sport may read when it builds gold tables, besides the observations."""

    bounds: list[float]
    fps: float
    bronze: Path
    silver: Path


class Sport(ABC):
    """Field geometry plus the events and analyses a sport adds.

    `bounds` is the default field as [x1, y1, x2, y2] in `units`. A calibration
    file may override it.
    """

    key: str
    display_name: str
    units: str
    bounds: list[float]

    def field_size(self) -> tuple[float, float]:
        """Length and width of the default field, in `units`."""
        x1, y1, x2, y2 = self.bounds
        return (x2 - x1, y2 - y1)

    @abstractmethod
    def markings(self, length: float, width: float) -> list[np.ndarray]:
        """Painted lines as world polylines, origin at the field's low corner."""

    def annotation_markings(self, length: float, width: float) -> list[dict]:
        """Named lines and circles a click can be assigned to, origin at the low corner.

        Each entry has `id`, `kind` (`line` or `circle`) and `label`. A line also
        has `line` = [a, b, c] with a x + b y + c = 0 and a² + b² = 1. A circle
        has `center` [x, y] and `radius`. Empty when this sport has none.
        """
        return []

    def labels(self, length: float, width: float) -> list[dict]:
        """Painted text as {text, x, y}, origin at the field's low corner."""
        return []

    def yard_lines(self, length: float, width: float) -> list[dict]:
        """Parallel cross-field lines with the marks that tell them apart.

        Empty when this sport has none. Each entry carries `x`, `yard_number`,
        `painted_number`, `hash_marks` and `number_spots`."""
        return []

    def decorations(self) -> dict:
        """Optional bird's-eye extras the markings do not already draw."""
        return {}

    @abstractmethod
    def zones(self, length: float, width: float) -> dict[str, list[float]]:
        """Named rectangles [x1, y1, x2, y2], origin at the field's low corner."""

    @abstractmethod
    def label_others(
        self, df: pl.DataFrame, clusters: dict[int, int], bounds: list[float],
        group_class: str, max_error: float | None,
    ) -> pl.DataFrame:  # fmt: skip
        """Rename people who are not on a team. Return `df` unchanged if this sport does not."""

    @abstractmethod
    def analyses(self, df: pl.DataFrame, inputs: GoldInputs) -> dict[str, pl.DataFrame]:
        """Tables of positions and shapes, keyed by the gold file name."""

    @abstractmethod
    def events(self, df: pl.DataFrame, inputs: GoldInputs) -> dict[str, pl.DataFrame]:
        """Tables of discrete events, keyed by the gold file name."""
