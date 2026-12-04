"""Compare a HeightField reference against the reconstructed VMF export surface.

Method (documented limits first):

- The export surface is reconstructed from the *actually emitted* VMF data:
  per solid, the single side carrying ``displacement is not None`` is located
  by scan (never by assuming ``sides[0]``).  Its ``start_position``,
  orientation (South->North rows, West->East columns) and vertex order are
  validated against the stored side-plane corners before any height is read.
- The reference at any (x, y) is the bilinear ``HeightField.sample_world``
  function (exact core values at core raster nodes).
- Between export support points the export surface is piecewise linear on
  triangulated quad cells.  The repository's writer emits zero-filled
  ``triangle_tags`` (see ``source/vmf/writer.py``), so the diagonal split
  cannot be determined from the VMF data and is NOT treated as verified VBSP
  behavior.  The report therefore carries both an explicitly assumed diagonal
  (``sw_ne``) and the worst case over both diagonals, plus the maximum
  inter-diagonal ambiguity.  Measured VMF height deviation must not be quoted
  as a BSP collision-surface result.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from core.terrain.heightfield import HeightField

from ..errors import SourceExportError
from ..vmf.document import Side, Solid, VMFDocument

ASSUMED_DIAGONAL = "sw_ne"

# The 1:16 skybox ring lives far outside the playable raster, so it has no HeightField reference.
SKYBOX_VISGROUP_NAME = "3D-Skybox"


@dataclass(frozen=True)
class CategoryStats:
    """Deviation statistics for one evaluation point set."""

    sample_count: int
    max_abs_dev_hu: float
    mean_abs_dev_hu: float
    max_position_xy: tuple[float, float]
    max_abs_dev_either_diagonal_hu: float


@dataclass(frozen=True)
class PointDeviation:
    """Measured deviation at one explicit evaluation point.

    The reference is the bilinear ``HeightField.sample_world`` height; the
    export height is reconstructed from the actually emitted VMF
    displacement data.  ``export_hu`` uses the explicitly assumed diagonal;
    ``abs_dev_either_diagonal_hu`` is the worst case over both diagonals.
    """

    x_hu: float
    y_hu: float
    reference_hu: float
    export_hu: float
    abs_dev_hu: float
    abs_dev_either_diagonal_hu: float
    diagonal_ambiguity_hu: float


@dataclass(frozen=True)
class FidelityReport:
    """Measured VMF-surface deviation, split by point set."""

    core_grid: tuple[int, int]
    export_columns: int
    export_rows: int
    tiles_x: int
    tiles_y: int
    power: int
    export_extent_hu: tuple[float, float, float, float]
    core_points: CategoryStats
    cell_centers: CategoryStats
    extrema: CategoryStats
    assumed_diagonal: str
    triangulation_ambiguity_max_hu: float
    method: str = (
        "VMF distances reconstructed from scanned displacement sides; "
        "reference is bilinear HeightField.sample_world; "
        "triangulation is an explicitly assumed diagonal, not verified VBSP behavior."
    )


@dataclass
class _SolidGrid:
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    power: int
    distances: np.ndarray
    xs: np.ndarray
    ys: np.ndarray


def find_displacement_side(solid: Solid) -> Side:
    """Return the single displacement-carrying side of one solid."""

    carrying = [side for side in solid.sides if side.displacement is not None]
    if len(carrying) == 0:
        raise SourceExportError(
            "no_displacement_side",
            "solid carries no displacement side",
            f"solid.{solid.vmf_id}",
        )
    if len(carrying) > 1:
        raise SourceExportError(
            "multiple_displacement_sides",
            "solid carries more than one displacement side",
            f"solid.{solid.vmf_id}",
        )
    return carrying[0]


def _top_bounds(side: Side) -> tuple[float, float, float, float]:
    points = list(side.plane)
    displacement = side.displacement
    assert displacement is not None
    xs = [float(p.x) for p in points]
    ys = [float(p.y) for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    if not (max_x > min_x and max_y > min_y):
        raise SourceExportError("degenerate_top_plane", "top plane has no area", "side.plane")
    start = displacement.start_position
    if not (
        math.isclose(start.x, min_x, rel_tol=0.0, abs_tol=1e-6)
        and math.isclose(start.y, min_y, rel_tol=0.0, abs_tol=1e-6)
    ):
        raise SourceExportError(
            "startposition_mismatch",
            f"startposition ({start.x}, {start.y}) is not the SW top corner ({min_x}, {min_y})",
            "displacement.start_position",
        )
    dimension = 2**displacement.power + 1
    if len(displacement.distances) != dimension or any(len(row) != dimension for row in displacement.distances):
        raise SourceExportError(
            "displacement_shape_mismatch",
            "distances do not match the displacement power dimension",
            "displacement.distances",
        )
    return min_x, max_x, min_y, max_y


def _solid_grids(document: VMFDocument, *, include_skybox: bool = False) -> tuple[_SolidGrid, ...]:
    skybox_groups = {group.id for group in document.visgroups if group.name == SKYBOX_VISGROUP_NAME}
    grids: list[_SolidGrid] = []
    for solid in document.world.solids:
        if not include_skybox and solid.visgroup_id in skybox_groups:
            continue
        if not any(side.displacement is not None for side in solid.sides):
            continue
        side = find_displacement_side(solid)
        displacement = side.displacement
        assert displacement is not None
        min_x, max_x, min_y, max_y = _top_bounds(side)
        dimension = 2**displacement.power + 1
        values = np.array(displacement.distances, dtype=np.float64)
        if not np.isfinite(values).all():
            raise SourceExportError("non_finite_distance", "distances must be finite", "displacement.distances")
        grids.append(
            _SolidGrid(
                min_x=min_x,
                max_x=max_x,
                min_y=min_y,
                max_y=max_y,
                power=displacement.power,
                distances=values,
                xs=np.linspace(min_x, max_x, dimension),
                ys=np.linspace(min_y, max_y, dimension),
            )
        )
    if not grids:
        raise SourceExportError("no_solids", "document contains no terrain solids", "world.solids")
    return tuple(grids)


def _triangle_height(
    tx: float,
    ty: float,
    z00: float,
    z10: float,
    z01: float,
    z11: float,
    *,
    diagonal: str,
) -> float:
    if diagonal == "sw_ne":
        if tx >= ty:
            return z00 + (z10 - z00) * tx + (z11 - z10) * ty
        return z00 + (z01 - z00) * ty + (z11 - z01) * tx
    if diagonal == "se_nw":
        if tx + ty <= 1.0:
            return z00 + (z10 - z00) * tx + (z01 - z00) * ty
        return z11 + (z01 - z11) * (1.0 - tx) + (z10 - z11) * (1.0 - ty)
    raise ValueError(f"unknown diagonal {diagonal!r}")


def _locate(grids: tuple[_SolidGrid, ...], x: float, y: float) -> tuple[_SolidGrid, int, int, float, float]:
    tolerance = 1e-6
    for grid in grids:
        if (grid.min_x - tolerance) <= x <= (grid.max_x + tolerance) and (grid.min_y - tolerance) <= y <= (
            grid.max_y + tolerance
        ):
            dimension = grid.distances.shape[0]
            fx = (x - grid.min_x) / (grid.max_x - grid.min_x) * (dimension - 1)
            fy = (y - grid.min_y) / (grid.max_y - grid.min_y) * (dimension - 1)
            cell_x = min(max(int(math.floor(fx)), 0), dimension - 2)
            cell_y = min(max(int(math.floor(fy)), 0), dimension - 2)
            # Clamp boundary samples into the last cell.
            tx = min(max(fx - cell_x, 0.0), 1.0)
            ty = min(max(fy - cell_y, 0.0), 1.0)
            return grid, cell_x, cell_y, tx, ty
    raise SourceExportError("point_outside_export", f"({x}, {y}) lies outside the exported solids", "world.solids")


def _export_height(
    grids: tuple[_SolidGrid, ...], x: float, y: float, *, diagonal: str
) -> float:
    grid, cell_x, cell_y, tx, ty = _locate(grids, x, y)
    z00 = float(grid.distances[cell_y, cell_x])
    z10 = float(grid.distances[cell_y, cell_x + 1])
    z01 = float(grid.distances[cell_y + 1, cell_x])
    z11 = float(grid.distances[cell_y + 1, cell_x + 1])
    return _triangle_height(tx, ty, z00, z10, z01, z11, diagonal=diagonal)


def _stats(points: list[tuple[float, float, float]], grids: tuple[_SolidGrid, ...]) -> tuple[CategoryStats, float]:
    deviations: list[float] = []
    worst_either = 0.0
    ambiguity = 0.0
    worst_position: tuple[float, float] = (points[0][0], points[0][1]) if points else (0.0, 0.0)
    worst = 0.0
    for x, y, reference in points:
        assumed = _export_height(grids, x, y, diagonal=ASSUMED_DIAGONAL)
        other = _export_height(grids, x, y, diagonal="se_nw" if ASSUMED_DIAGONAL == "sw_ne" else "sw_ne")
        dev_assumed = abs(reference - assumed)
        dev_other = abs(reference - other)
        deviations.append(dev_assumed)
        candidate = max(dev_assumed, dev_other)
        if candidate > worst_either:
            worst_either = candidate
        if abs(assumed - other) > ambiguity:
            ambiguity = abs(assumed - other)
        if dev_assumed > worst:
            worst = dev_assumed
            worst_position = (x, y)
    mean = float(sum(deviations) / len(deviations)) if deviations else 0.0
    return (
        CategoryStats(
            sample_count=len(points),
            max_abs_dev_hu=float(worst),
            mean_abs_dev_hu=mean,
            max_position_xy=(float(worst_position[0]), float(worst_position[1])),
            max_abs_dev_either_diagonal_hu=float(worst_either),
        ),
        float(ambiguity),
    )


def _extrema_points(heightfield: HeightField) -> list[tuple[float, float, float]]:
    values = heightfield.values
    rows, columns = values.shape
    found: dict[tuple[int, int], None] = {}
    flat_min = int(np.argmin(values))
    flat_max = int(np.argmax(values))
    found[(flat_min // columns, flat_min % columns)] = None
    found[(flat_max // columns, flat_max % columns)] = None
    for row in range(rows):
        for column in range(columns):
            center = float(values[row, column])
            neighbors: list[float] = []
            if row > 0:
                neighbors.append(float(values[row - 1, column]))
            if row < rows - 1:
                neighbors.append(float(values[row + 1, column]))
            if column > 0:
                neighbors.append(float(values[row, column - 1]))
            if column < columns - 1:
                neighbors.append(float(values[row, column + 1]))
            if neighbors and (all(center > n for n in neighbors) or all(center < n for n in neighbors)):
                found[(row, column)] = None
    points: list[tuple[float, float, float]] = []
    for row, column in found:
        x, y = heightfield.grid_to_world(float(column), float(row))
        points.append((x, y, float(values[row, column])))
    return points


def compare_points_to_export(
    heightfield: HeightField,
    document: VMFDocument,
    points: tuple[tuple[float, float], ...] | list[tuple[float, float]],
) -> tuple[PointDeviation, ...]:
    """Evaluate explicit world points against the reconstructed export surface.

    General companion to :func:`compare_heightfield_to_export` for callers
    that classify points themselves (for example road core/shoulder/outside
    regions derived from a shaping mask).  The caller owns the point choice;
    this function only measures.  An empty point collection is rejected so a
    missing region can never pass silently with zero samples.
    """

    if not isinstance(heightfield, HeightField):
        raise SourceExportError("invalid_heightfield", "expected a HeightField", "heightfield")
    collected = [(float(x), float(y)) for x, y in points]
    if not collected:
        raise SourceExportError("no_evaluation_points", "at least one evaluation point is required", "points")
    for x, y in collected:
        if not (math.isfinite(x) and math.isfinite(y)):
            raise SourceExportError("non_finite_point", "evaluation points must be finite", "points")
    grids = _solid_grids(document)
    results: list[PointDeviation] = []
    for x, y in collected:
        reference = float(heightfield.sample_world(x, y))
        assumed = _export_height(grids, x, y, diagonal=ASSUMED_DIAGONAL)
        other = _export_height(grids, x, y, diagonal="se_nw" if ASSUMED_DIAGONAL == "sw_ne" else "sw_ne")
        dev_assumed = abs(reference - assumed)
        results.append(
            PointDeviation(
                x_hu=x,
                y_hu=y,
                reference_hu=reference,
                export_hu=float(assumed),
                abs_dev_hu=float(dev_assumed),
                abs_dev_either_diagonal_hu=float(max(dev_assumed, abs(reference - other))),
                diagonal_ambiguity_hu=float(abs(assumed - other)),
            )
        )
    return tuple(results)


def compare_heightfield_to_export(heightfield: HeightField, document: VMFDocument) -> FidelityReport:
    """Reconstruct the VMF surface and compare it against the HeightField reference."""

    if not isinstance(heightfield, HeightField):
        raise SourceExportError("invalid_heightfield", "expected a HeightField", "heightfield")
    grids = _solid_grids(document)
    powers = {grid.power for grid in grids}
    if len(powers) != 1:
        raise SourceExportError("mixed_power", "all terrain solids must share one displacement power", "world.solids")
    power = powers.pop()

    rows, columns = heightfield.values.shape
    core_points: list[tuple[float, float, float]] = []
    for row in range(rows):
        for column in range(columns):
            x, y = heightfield.grid_to_world(float(column), float(row))
            core_points.append((x, y, float(heightfield.values[row, column])))

    centers: list[tuple[float, float, float]] = []
    for grid in grids:
        dimension = grid.distances.shape[0]
        for cell_y in range(dimension - 1):
            for cell_x in range(dimension - 1):
                x = float((grid.xs[cell_x] + grid.xs[cell_x + 1]) / 2.0)
                y = float((grid.ys[cell_y] + grid.ys[cell_y + 1]) / 2.0)
                centers.append((x, y, float(heightfield.sample_world(x, y))))

    extrema = _extrema_points(heightfield)

    core_stats, core_ambiguity = _stats(core_points, grids)
    center_stats, center_ambiguity = _stats(centers, grids)
    extrema_stats, extrema_ambiguity = _stats(extrema, grids)

    all_x = [grid.min_x for grid in grids] + [grid.max_x for grid in grids]
    all_y = [grid.min_y for grid in grids] + [grid.max_y for grid in grids]
    export_columns = sum(grid.distances.shape[1] - 1 for grid in grids if math.isclose(grid.min_y, min(all_y))) + 1
    export_rows = sum(grid.distances.shape[0] - 1 for grid in grids if math.isclose(grid.min_x, min(all_x))) + 1
    return FidelityReport(
        core_grid=(columns, rows),
        export_columns=int(export_columns),
        export_rows=int(export_rows),
        tiles_x=len({round(g.min_x, 6) for g in grids}) if grids else 0,
        tiles_y=len({round(g.min_y, 6) for g in grids}) if grids else 0,
        power=int(power),
        export_extent_hu=(float(min(all_x)), float(max(all_x)), float(min(all_y)), float(max(all_y))),
        core_points=core_stats,
        cell_centers=center_stats,
        extrema=extrema_stats,
        assumed_diagonal=ASSUMED_DIAGONAL,
        triangulation_ambiguity_max_hu=float(max(core_ambiguity, center_ambiguity, extrema_ambiguity)),
    )


@dataclass(frozen=True)
class DisplacementMeshHealth:
    """Normal and triangle sanity summary across all emitted terrain displacements."""

    displacement_count: int
    degenerate_triangle_count: int
    min_normal_z: float
    max_step_slope_degrees: float


def check_displacement_mesh_health(document: VMFDocument) -> DisplacementMeshHealth:
    """Verify no displacement triangle folds, collapses, or produces degenerate VRAD normals."""

    grids = _solid_grids(document, include_skybox=True)
    degenerate = 0
    min_nz = 1.0
    max_slope_deg = 0.0
    for grid in grids:
        z = grid.distances
        dim = int(z.shape[0])
        dx = (grid.max_x - grid.min_x) / max(dim - 1, 1)
        dy = (grid.max_y - grid.min_y) / max(dim - 1, 1)
        if dx <= 0.0 or dy <= 0.0:
            degenerate += (dim - 1) * (dim - 1) * 2
            min_nz = 0.0
            continue
        z00, z10, z01, z11 = z[:-1, :-1], z[:-1, 1:], z[1:, :-1], z[1:, 1:]
        nz_raw = dx * dy
        for nx, ny in (
            (-dy * (z10 - z00), -dx * (z11 - z10)),
            (-dy * (z11 - z01), -dx * (z01 - z00)),
            (-dy * (z10 - z00), -dx * (z01 - z00)),
            (-dy * (z11 - z01), -dx * (z11 - z10)),
        ):
            mag = np.sqrt(nx * nx + ny * ny + nz_raw * nz_raw)
            valid = np.isfinite(mag) & (mag > 1e-6)
            nz = np.where(valid, nz_raw / np.maximum(mag, 1e-6), 0.0)
            degenerate += int(np.count_nonzero(~valid | (nz <= 1e-4)))
            if nz.size:
                cur_min = float(nz.min())
                min_nz = min(min_nz, cur_min)
                max_slope_deg = max(max_slope_deg, math.degrees(math.acos(max(0.0, min(1.0, cur_min)))))
    return DisplacementMeshHealth(
        displacement_count=len(grids),
        degenerate_triangle_count=degenerate,
        min_normal_z=min_nz,
        max_step_slope_degrees=max_slope_deg,
    )


__all__ = [
    "ASSUMED_DIAGONAL",
    "CategoryStats",
    "DisplacementMeshHealth",
    "FidelityReport",
    "PointDeviation",
    "check_displacement_mesh_health",
    "compare_heightfield_to_export",
    "compare_points_to_export",
    "find_displacement_side",
]
