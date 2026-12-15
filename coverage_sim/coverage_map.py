"""Separate ground-truth and coordinator-belief coverage layers."""

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Sequence, Set, Tuple

import numpy as np
from shapely.geometry import LineString, Point

from .errors import SimulationError
from .geometry import CellIndex, GridGeometry
from .models import Point2D


class CellStatus(IntEnum):
    PENDING = 0
    ASSIGNED = 1
    COVERED = 2
    LOW_CONFIDENCE = 3
    RELEASED = 4


@dataclass(frozen=True)
class CoverageReport:
    cell_confidence: Tuple[Tuple[CellIndex, float], ...]
    released_cells: Tuple[CellIndex, ...]
    timestamp_s: float


class _CoverageLayer:
    def __init__(
        self,
        grid: GridGeometry,
        confidence_threshold: float,
        confidence: np.ndarray,
        status: np.ndarray,
        owner: np.ndarray,
    ) -> None:
        self.grid = grid
        self.confidence_threshold = float(confidence_threshold)
        self.confidence = confidence
        self.status = status
        self.owner = owner
        self.observation_count = np.zeros(confidence.shape, dtype=np.int32)

    @classmethod
    def empty(cls, grid: GridGeometry, confidence_threshold: float):
        shape = grid.free_mask.shape
        return cls(
            grid=grid,
            confidence_threshold=confidence_threshold,
            confidence=np.zeros(shape, dtype=np.float64),
            status=np.full(shape, CellStatus.PENDING, dtype=np.int8),
            owner=np.full(shape, -1, dtype=np.int16),
        )

    def coverage_ratio(self) -> float:
        free_count = int(self.grid.free_mask.sum())
        if free_count == 0:
            return 0.0
        covered = np.logical_and(
            self.grid.free_mask,
            self.confidence >= self.confidence_threshold,
        )
        return float(covered.sum() / free_count)

    def mark_assigned(self, cells: Iterable[CellIndex], owner_index: int) -> None:
        for cell in cells:
            self._require_free_cell(cell)
            self.owner[cell] = owner_index
            if self.status[cell] == CellStatus.PENDING:
                self.status[cell] = CellStatus.ASSIGNED

    def _set_confidence(self, cell: CellIndex, value: float) -> None:
        self._require_free_cell(cell)
        clipped = min(1.0, max(0.0, float(value)))
        self.confidence[cell] = max(float(self.confidence[cell]), clipped)
        if self.confidence[cell] >= self.confidence_threshold:
            self.status[cell] = CellStatus.COVERED
        elif self.confidence[cell] > 0:
            self.status[cell] = CellStatus.LOW_CONFIDENCE

    def _require_free_cell(self, cell: CellIndex) -> None:
        row, col = cell
        if not (
            0 <= row < self.grid.height
            and 0 <= col < self.grid.width
            and self.grid.free_mask[row, col]
        ):
            raise SimulationError(
                "STATE_BOUNDARY_VIOLATION",
                "Coverage update targets a non-free cell",
                {"cell": cell},
            )


class GroundTruthCoverage(_CoverageLayer):
    def observe_track(
        self,
        start: Point2D,
        end: Point2D,
        swath_m: float,
        quality: float,
        *, return_observed: bool = False,
    ) -> Set[CellIndex]:
        if not math.isfinite(swath_m) or swath_m <= 0:
            raise SimulationError("SCENARIO_INVALID", "Sonar swath must be positive")
        if not math.isfinite(quality):
            raise SimulationError("STATE_BOUNDARY_VIOLATION", "Coverage quality must be finite")
        clipped_quality = min(1.0, max(0.0, float(quality)))
        if start == end:
            footprint = Point(start.x, start.y).buffer(swath_m / 2)
        else:
            footprint = LineString([(start.x, start.y), (end.x, end.y)]).buffer(
                swath_m / 2,
            )
        changed: Set[CellIndex] = set()
        observed: Set[CellIndex] = set()
        min_x, min_y, max_x, max_y = footprint.bounds
        min_col = max(0, int(math.floor((min_x - self.grid.origin_x) / self.grid.resolution_m)))
        max_col = min(
            self.grid.width - 1,
            int(math.floor((max_x - self.grid.origin_x) / self.grid.resolution_m)),
        )
        min_row = max(0, int(math.floor((min_y - self.grid.origin_y) / self.grid.resolution_m)))
        max_row = min(
            self.grid.height - 1,
            int(math.floor((max_y - self.grid.origin_y) / self.grid.resolution_m)),
        )
        for row in range(min_row, max_row + 1):
            for col in range(min_col, max_col + 1):
                cell = (row, col)
                if not self.grid.free_mask[cell]:
                    continue
                center = self.grid.cell_center(row, col)
                if not footprint.covers(Point(center.x, center.y)):
                    continue
                observed.add(cell)
                self.observation_count[cell] += 1
                previous = float(self.confidence[cell])
                previous_status = int(self.status[cell])
                self._set_confidence(cell, clipped_quality)
                if previous != self.confidence[cell] or previous_status != self.status[cell]:
                    changed.add(cell)
        return observed if return_observed else changed


class BeliefCoverage(_CoverageLayer):
    def apply_report(self, report: CoverageReport) -> None:
        if not math.isfinite(report.timestamp_s) or report.timestamp_s < 0:
            raise SimulationError("PACKET_INVALID", "Coverage report timestamp is invalid")
        for cell, confidence in report.cell_confidence:
            if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                raise SimulationError("PACKET_INVALID", "Reported confidence is invalid")
            self._require_free_cell(cell)
            self.confidence[cell] = float(confidence)
            self.status[cell] = (
                CellStatus.COVERED
                if confidence >= self.confidence_threshold
                else CellStatus.LOW_CONFIDENCE
            )
        for cell in report.released_cells:
            self._require_free_cell(cell)
            self.confidence[cell] = 0.0
            self.status[cell] = CellStatus.RELEASED
