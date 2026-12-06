"""Procedural cliff & slope weathering overlays (``gm_fork`` ``cliff04a_overlay`` technique).

Projects Empires' verified feathered rock & earth overlays (``maps/emp_mvalley/rock_overlay1..4``,
``mayama/overlaydirt1``) onto steep cliff faces and rocky transitions to break up uniform
displacement tessellation and create natural strata, cracks, and scree pockets.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from core.project_state import ProjectState
from core.terrain.heightfield import HeightField
from core.terrain.noise import _rng

from .vmf.document import Solid, VMFEntity
from .vmf.ids import DeterministicIdAllocator
from .vmf.writer import format_float

MAX_FACES_PER_OVERLAY = 64

# Verified LightmappedGeneric translucent decal materials shipping in Empires VPKs,
# tone-matched per biome so overlays never create pale patches or dark soot blots.
ECOLOGY_CLIFF_OVERLAY_MATERIALS: dict[str, tuple[str, ...]] = {
    "temperate_canyon": (
        "maps/emp_mvalley/rock_overlay4",
        "maps/emp_mvalley/rock_overlay1",
        "mayama/overlaydirt1",
    ),
    "maritime_coast": (
        "maps/emp_mvalley/rock_overlay1",
    ),
    "tropical_archipelago": (
        "maps/emp_mvalley/rock_overlay1",
        "mayama/overlaydirt1",
    ),
    "alpine_highlands": (
        "maps/emp_mvalley/rock_overlay1",
    ),
    "arid_mesa": (
        "maps/emp_mvalley/rock_overlay3",
        "maps/emp_mvalley/rock_overlay2",
        "maps/emp_mvalley/rock_overlay1",
    ),
}


def _displacement_faces(solids: Sequence[Solid]) -> list[tuple[int, float, float, float, float]]:
    faces: list[tuple[int, float, float, float, float]] = []
    for solid in solids:
        for side in solid.sides:
            if side.displacement is not None:
                xs = [pt.x for pt in side.plane]
                ys = [pt.y for pt in side.plane]
                faces.append((side.vmf_id, min(xs), max(xs), min(ys), max(ys)))
    return faces


def build_cliff_overlays(
    state: ProjectState,
    field: HeightField,
    solids: Sequence[Solid],
    ids: DeterministicIdAllocator,
    *,
    ecology: str = "temperate_canyon",
    water_level_hu: float | None = None,
    max_overlays: int = 84,
    min_gap_hu: float = 680.0,
    visgroup_id: int | None = None,
) -> tuple[VMFEntity, ...]:
    """Emit deterministic, point-symmetric cliff weathering ``info_overlay`` stamps on steep faces."""

    budget = max(0, int(max_overlays))
    if budget == 0:
        return ()
    materials = ECOLOGY_CLIFF_OVERLAY_MATERIALS.get(
        ecology, ECOLOGY_CLIFF_OVERLAY_MATERIALS["temperate_canyon"]
    )
    faces = _displacement_faces(solids)
    if not faces:
        return ()

    values = np.asarray(field.values, dtype=np.float64)
    rows, cols = values.shape
    if rows < 5 or cols < 5:
        return ()
    dx = field.world_width_hu / max(cols - 1, 1)
    dy = field.world_height_hu / max(rows - 1, 1)
    gy, gx = np.gradient(values, dy, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    half_w = field.world_width_hu / 2.0
    half_h = field.world_height_hu / 2.0
    xs_grid = np.linspace(-half_w, half_w, cols)
    ys_grid = np.linspace(-half_h, half_h, rows)

    # Candidate steep rock faces cleanly inside map perimeter and above any water plane.
    eligible = (slope_deg >= 26.0) & (slope_deg <= 68.0)
    eligible[:2, :] = eligible[-2:, :] = eligible[:, :2] = eligible[:, -2:] = False
    if water_level_hu is not None:
        eligible &= values >= float(water_level_hu) + 56.0

    # Restrict to one canonical half-plane and mirror point-symmetrically for faction parity.
    coords = np.argwhere(eligible)
    if coords.size == 0:
        return ()

    rng = _rng(int(state.seed), 613)
    order = rng.permutation(len(coords))
    placed_xy: list[tuple[float, float]] = []
    entities: list[VMFEntity] = []
    edge_margin = 420.0

    def _emit_one(cx: float, cy: float, angle_rad: float, half_u: float, half_v: float, mat: str) -> bool:
        ca, sa = math.cos(angle_rad), math.sin(angle_rad)
        ux, uy = ca * half_u, sa * half_u
        vx, vy = -sa * half_v, ca * half_v
        corners = (
            (cx - ux - vx, cy - uy - vy),
            (cx - ux + vx, cy - uy + vy),
            (cx + ux + vx, cy + uy + vy),
            (cx + ux - vx, cy + uy - vy),
        )
        cxs, cys = zip(*corners)
        min_x, max_x = min(cxs), max(cxs)
        min_y, max_y = min(cys), max(cys)
        hit_sides = [
            fid for fid, x0, x1, y0, y1 in faces
            if x0 < max_x and x1 > min_x and y0 < max_y and y1 > min_y
        ]
        if not hit_sides or len(hit_sides) > MAX_FACES_PER_OVERLAY:
            return False
        origin = f"{format_float(cx)} {format_float(cy)} 0"
        props = [
            ("material", mat),
            ("sides", " ".join(str(fid) for fid in hit_sides)),
            ("RenderOrder", "0"),
            ("StartU", "0"),
            ("EndU", "1"),
            ("StartV", "0"),
            ("EndV", "1"),
            ("BasisOrigin", origin),
            ("BasisU", "1 0 0"),
            ("BasisV", "0 1 0"),
            ("BasisNormal", "0 0 1"),
        ]
        for idx, (px, py) in enumerate(corners):
            props.append((f"uv{idx}", f"{format_float(px - cx)} {format_float(py - cy)} 0"))
        props.extend((("fademindist", "14000"), ("fademaxdist", "16500"), ("origin", origin)))
        entities.append(
            VMFEntity(
                entity_id=ids.allocate(),
                classname="info_overlay",
                properties=tuple(props),
                visgroup_id=visgroup_id,
            )
        )
        return True

    for idx in order:
        if len(entities) >= budget:
            break
        r, c = int(coords[idx, 0]), int(coords[idx, 1])
        x = float(xs_grid[c])
        y = float(ys_grid[r])
        if x < 0.0 or (x == 0.0 and y < 0.0):
            continue
        if abs(x) > half_w - edge_margin or abs(y) > half_h - edge_margin:
            continue
        if any(
            math.hypot(x - ox, y - oy) < min_gap_hu or math.hypot(-x - ox, -y - oy) < min_gap_hu
            for ox, oy in placed_xy
        ):
            continue
        # Align overlay U along the cliff contour line (perpendicular to local gradient).
        angle = math.atan2(float(gy[r, c]), float(gx[r, c])) + math.pi * 0.5
        angle += float(rng.uniform(-0.22, 0.22))
        half_u = float(rng.uniform(220.0, 340.0))
        half_v = float(rng.uniform(170.0, 260.0))
        mat = materials[int(rng.integers(0, len(materials)))]

        emitted_a = _emit_one(x, y, angle, half_u, half_v, mat)
        if not emitted_a:
            continue
        placed_xy.append((x, y))
        if len(entities) < budget and math.hypot(2.0 * x, 2.0 * y) >= min_gap_hu:
            if _emit_one(-x, -y, angle + math.pi, half_u, half_v, mat):
                placed_xy.append((-x, -y))

    return tuple(entities)


__all__ = [
    "ECOLOGY_CLIFF_OVERLAY_MATERIALS",
    "build_cliff_overlays",
]
