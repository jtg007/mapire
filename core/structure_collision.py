"""Shared pure-domain 3D collision & walkable-deck queries for ``core.structures`` prefabs.

Single source of truth consumed identically by:
- 3D Play-in-Editor Walk & Drive simulation (``core/playtest_sim.py`` & ``core/playtest_vehicle_physics.py``)
- Deterministic BE vs. NF Rush-Timing & Balance analysis (``core/analysis/rush_timing.py``)

Built directly from ``core.structures.build_structure_geometry`` so drivable bridge decks,
approach ramps, bunker interior floors, rear doorways, guardrails, bridge piers, and retaining
walls match the 2D/3D preview and VMF ``func_detail`` export 1:1.

Strictly pure domain logic: zero Qt and zero Source Engine I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from .structures import (
    StructureKind,
    StructurePrefab,
    StructurePrism,
    build_structure_geometry,
)

if TYPE_CHECKING:
    from .terrain.heightfield import HeightField


_WALKABLE_PRISM_NAMES = frozenset(
    {
        "bridge_deck",
        "bridge_ramp_west",
        "bridge_ramp_east",
        "bunker_foundation",
        "bunker_roof",
    }
)


@dataclass(frozen=True)
class StructureDeckSurface:
    """One planar or X-sloped walkable/drivable deck surface in structure-local space."""

    structure_id: str
    kind: StructureKind
    is_roof: bool
    cx: float
    cy: float
    cos_neg: float
    sin_neg: float
    x0: float
    x1: float
    y0: float
    y1: float
    z_x0: float
    z_x1: float
    z_bot: float
    world_min_x: float
    world_max_x: float
    world_min_y: float
    world_max_y: float

    def eval_z(self, x: float, y: float) -> float | None:
        if x < self.world_min_x or x > self.world_max_x or y < self.world_min_y or y > self.world_max_y:
            return None
        dx = x - self.cx
        dy = y - self.cy
        lx = dx * self.cos_neg - dy * self.sin_neg
        ly = dx * self.sin_neg + dy * self.cos_neg
        if lx < self.x0 or lx > self.x1 or ly < self.y0 or ly > self.y1:
            return None
        span_x = self.x1 - self.x0
        if span_x <= 1e-6:
            return max(self.z_x0, self.z_x1)
        t = (lx - self.x0) / span_x
        return self.z_x0 + (self.z_x1 - self.z_x0) * t


@dataclass(frozen=True)
class StructureWallBox:
    """One oriented 3D solid wall box in structure-local space."""

    structure_id: str
    kind: StructureKind
    cx: float
    cy: float
    cos_pos: float
    sin_pos: float
    cos_neg: float
    sin_neg: float
    x0: float
    x1: float
    y0: float
    y1: float
    z_bot: float
    z_top: float
    world_min_x: float
    world_max_x: float
    world_min_y: float
    world_max_y: float


def _prism_local_bounds(
    prism: StructurePrism,
    cx: float,
    cy: float,
    cos_neg: float,
    sin_neg: float,
) -> tuple[float, float, float, float, float, float, float]:
    """Recover exact local ``(x0, x1, y0, y1, z_bot, z_top_x0, z_top_x1)`` from 8 prism corners."""

    lxs: list[float] = []
    lys: list[float] = []
    for px, py, _pz in prism.corners[:4]:
        dx = px - cx
        dy = py - cy
        lxs.append(dx * cos_neg - dy * sin_neg)
        lys.append(dx * sin_neg + dy * cos_neg)
    x0, x1 = min(lxs), max(lxs)
    y0, y1 = min(lys), max(lys)
    z_bot = min(c[2] for c in prism.corners[:4])
    # Corner 4 is (-x, -y) top; corner 5 is (+x, -y) top.
    z_top_x0 = float(prism.corners[4][2])
    z_top_x1 = float(prism.corners[5][2])
    return x0, x1, y0, y1, float(z_bot), z_top_x0, z_top_x1


class StructureCollisionIndex:
    """Fast, deterministic walkable-deck and wall-collider index for ``StructurePrefab``s."""

    def __init__(
        self,
        decks: tuple[StructureDeckSurface, ...],
        walls: tuple[StructureWallBox, ...],
    ) -> None:
        self.decks = decks
        self.walls = walls

    @classmethod
    def from_structures(
        cls,
        structures: Sequence[StructurePrefab],
        field: "HeightField | None",
        *,
        water_level_hu: float | None = None,
    ) -> "StructureCollisionIndex":
        if not structures:
            return cls((), ())
        decks: list[StructureDeckSurface] = []
        walls: list[StructureWallBox] = []
        for item in structures:
            geom = build_structure_geometry(item, field, water_level_hu=water_level_hu)
            cx = float(item.x)
            cy = float(item.y)
            rad = math.radians(float(item.yaw_degrees) % 360.0)
            cos_p, sin_p = math.cos(rad), math.sin(rad)
            cos_n, sin_n = cos_p, -sin_p
            for prism in geom.prisms:
                x0, x1, y0, y1, z_bot, z_x0, z_x1 = _prism_local_bounds(prism, cx, cy, cos_n, sin_n)
                xs = [c[0] for c in prism.corners]
                ys = [c[1] for c in prism.corners]
                wmin_x, wmax_x = float(min(xs)), float(max(xs))
                wmin_y, wmax_y = float(min(ys)), float(max(ys))
                if prism.name in _WALKABLE_PRISM_NAMES:
                    decks.append(
                        StructureDeckSurface(
                            structure_id=item.structure_id,
                            kind=item.kind,
                            is_roof=(prism.name == "bunker_roof"),
                            cx=cx,
                            cy=cy,
                            cos_neg=cos_n,
                            sin_neg=sin_n,
                            x0=x0,
                            x1=x1,
                            y0=y0,
                            y1=y1,
                            z_x0=z_x0,
                            z_x1=z_x1,
                            z_bot=z_bot,
                            world_min_x=wmin_x,
                            world_max_x=wmax_x,
                            world_min_y=wmin_y,
                            world_max_y=wmax_y,
                        )
                    )
                else:
                    walls.append(
                        StructureWallBox(
                            structure_id=item.structure_id,
                            kind=item.kind,
                            cx=cx,
                            cy=cy,
                            cos_pos=cos_p,
                            sin_pos=sin_p,
                            cos_neg=cos_n,
                            sin_neg=sin_n,
                            x0=x0,
                            x1=x1,
                            y0=y0,
                            y1=y1,
                            z_bot=z_bot,
                            z_top=max(z_x0, z_x1),
                            world_min_x=wmin_x,
                            world_max_x=wmax_x,
                            world_min_y=wmin_y,
                            world_max_y=wmax_y,
                        )
                    )
        return cls(tuple(decks), tuple(walls))

    @property
    def empty(self) -> bool:
        return not self.decks and not self.walls

    def sample_surface_z(
        self,
        x: float,
        y: float,
        terrain_z: float,
        *,
        ref_z: float | None = None,
    ) -> tuple[float, bool]:
        """Return ``(effective_z, on_structure_deck)`` for world ``(x, y)``."""

        best_z = float(terrain_z)
        on_struct = False
        if not self.decks:
            return best_z, False
        fx, fy = float(x), float(y)
        for deck in self.decks:
            dz = deck.eval_z(fx, fy)
            if dz is None:
                continue
            if deck.is_roof:
                # Never teleport an agent walking inside a bunker up onto its roof.
                if ref_z is None or ref_z < deck.z_bot - 24.0:
                    continue
            elif deck.kind is StructureKind.BRIDGE and ref_z is not None:
                # Allow walking underneath a tall canyon bridge without snapping up to the deck,
                # while keeping approach ramps and vehicles on the bridge cleanly supported.
                if ref_z < deck.z_bot - 56.0:
                    continue
            if dz > best_z:
                best_z = dz
                on_struct = True
        return best_z, on_struct

    def camera_surface_z(self, x: float, y: float, terrain_z: float) -> float:
        """Return maximum solid surface Z (terrain + bridge decks + bunker roofs + walls) at ``(x, y)``."""

        best_z = float(terrain_z)
        fx, fy = float(x), float(y)
        for deck in self.decks:
            dz = deck.eval_z(fx, fy)
            if dz is not None and dz > best_z:
                best_z = dz
        for wall in self.walls:
            if fx < wall.world_min_x or fx > wall.world_max_x or fy < wall.world_min_y or fy > wall.world_max_y:
                continue
            dx = fx - wall.cx
            dy = fy - wall.cy
            lx = dx * wall.cos_neg - dy * wall.sin_neg
            ly = dx * wall.sin_neg + dy * wall.cos_neg
            if wall.x0 <= lx <= wall.x1 and wall.y0 <= ly <= wall.y1 and wall.z_top > best_z:
                best_z = wall.z_top
        return best_z

    def resolve_walls_xy(
        self,
        x: float,
        y: float,
        z: float,
        agent_radius_hu: float,
        *,
        agent_height_hu: float = 72.0,
        step_height_hu: float = 18.0,
    ) -> tuple[float, float]:
        """Push circular agent ``(x, y, agent_radius_hu)`` cleanly out of overlapping solid walls."""

        if not self.walls:
            return float(x), float(y)
        px, py = float(x), float(y)
        ar = max(0.0, float(agent_radius_hu))
        z_lo = float(z) + float(step_height_hu)
        z_hi = float(z) + float(agent_height_hu)
        for _ in range(2):
            moved = False
            for wall in self.walls:
                if wall.z_top <= z_lo or wall.z_bot >= z_hi:
                    continue
                if (
                    px < wall.world_min_x - ar
                    or px > wall.world_max_x + ar
                    or py < wall.world_min_y - ar
                    or py > wall.world_max_y + ar
                ):
                    continue
                dx = px - wall.cx
                dy = py - wall.cy
                lx = dx * wall.cos_neg - dy * wall.sin_neg
                ly = dx * wall.sin_neg + dy * wall.cos_neg
                clamped_x = max(wall.x0, min(wall.x1, lx))
                clamped_y = max(wall.y0, min(wall.y1, ly))
                ox = lx - clamped_x
                oy = ly - clamped_y
                dist_sq = ox * ox + oy * oy
                if dist_sq >= ar * ar:
                    continue
                if dist_sq > 1e-9:
                    dist = math.sqrt(dist_sq)
                    push = ar - dist
                    push_lx = (ox / dist) * push
                    push_ly = (oy / dist) * push
                else:
                    # Center lies strictly inside the box: eject along minimum penetration axis.
                    pen_left = (lx - wall.x0) + ar
                    pen_right = (wall.x1 - lx) + ar
                    pen_south = (ly - wall.y0) + ar
                    pen_north = (wall.y1 - ly) + ar
                    best_pen = min(pen_left, pen_right, pen_south, pen_north)
                    if best_pen == pen_left:
                        push_lx, push_ly = -pen_left, 0.0
                    elif best_pen == pen_right:
                        push_lx, push_ly = pen_right, 0.0
                    elif best_pen == pen_south:
                        push_lx, push_ly = 0.0, -pen_south
                    else:
                        push_lx, push_ly = 0.0, pen_north
                px += push_lx * wall.cos_pos - push_ly * wall.sin_pos
                py += push_lx * wall.sin_pos + push_ly * wall.cos_pos
                moved = True
            if not moved:
                break
        return px, py

    def blocks_route_point(
        self,
        x: float,
        y: float,
        z: float,
        unit_radius_hu: float,
        *,
        unit_height_hu: float = 72.0,
        step_height_hu: float = 18.0,
    ) -> bool:
        """True when a unit of ``(unit_radius_hu, unit_height_hu)`` at ``(x, y, z)`` hits a solid wall."""

        if not self.walls:
            return False
        px, py = float(x), float(y)
        ar = max(0.0, float(unit_radius_hu))
        z_lo = float(z) + float(step_height_hu)
        z_hi = float(z) + float(unit_height_hu)
        for wall in self.walls:
            if wall.z_top <= z_lo or wall.z_bot >= z_hi:
                continue
            if (
                px < wall.world_min_x - ar
                or px > wall.world_max_x + ar
                or py < wall.world_min_y - ar
                or py > wall.world_max_y + ar
            ):
                continue
            dx = px - wall.cx
            dy = py - wall.cy
            lx = dx * wall.cos_neg - dy * wall.sin_neg
            ly = dx * wall.sin_neg + dy * wall.cos_neg
            clamped_x = max(wall.x0, min(wall.x1, lx))
            clamped_y = max(wall.y0, min(wall.y1, ly))
            ox = lx - clamped_x
            oy = ly - clamped_y
            if ox * ox + oy * oy < ar * ar:
                return True
        return False


__all__ = [
    "StructureCollisionIndex",
    "StructureDeckSurface",
    "StructureWallBox",
]
