"""Pure-core invisible clip Block Zones geometry, rectangle merging, and collision (Preview = Export).

Zero Qt and zero Source VMF/VPK I/O imports.  Shared by:
- Procedural terrain Block Zones (flat ``tools/toolsclip`` volumes without raising terrain),
- Imported VMF / City-map Block Zones (3D building/roof/alley ``tools/toolsclip`` boxes stored
  non-destructively in ``VmfOverlayDocument.helper_volumes``), and
- Play-in-Editor Walk/Drive Z-aware collision (``core/playtest_sim.py``).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from .layout import Point2D
from .map_zones import (
    DEFAULT_HURT_DAMAGE,
    MapZone,
    MapZoneKind,
    TOOL_MATERIAL_BLOCKBULLETS,
    TOOL_MATERIAL_CLIP,
    TOOL_MATERIAL_NODRAW,
    TOOL_MATERIAL_PLAYERCLIP,
    TOOL_MATERIAL_TRIGGER,
    map_zone_spec,
    map_zone_world_boxes,
    normalize_zone_team,
    parse_map_zone_kind,
    point_in_polygon_2d,
)
from .terrain.heightfield import HeightField
from .terrain.sculpt import _distance_to_polyline
from .terrain_settings import WalkabilityBrushStroke

CLIP_MATERIAL_ALL = TOOL_MATERIAL_CLIP
CLIP_MATERIAL_PLAYER = TOOL_MATERIAL_PLAYERCLIP
CLIP_MATERIAL_BLOCKBULLETS = TOOL_MATERIAL_BLOCKBULLETS
VALID_CLIP_MATERIALS: frozenset[str] = frozenset(
    (CLIP_MATERIAL_ALL, CLIP_MATERIAL_PLAYER, CLIP_MATERIAL_BLOCKBULLETS)
)

# Vertical margins used when turning flat procedural clip zones into world-space AABBs.
CLIP_FLOOR_EMBED_HU = 64.0
CLIP_DEFAULT_HEADROOM_HU = 1024.0
CLIP_ROOF_EMBED_HU = 16.0
CLIP_MIN_XY_SPAN_HU = 16.0
CLIP_MIN_Z_SPAN_HU = 32.0
# Safe Source Engine brush coordinate bound (matches SOURCE_MAX_COORD_HU - HULL_THICKNESS_HU = 16352 - 64).
SOURCE_SAFE_COORD_LIMIT_HU = 16288.0

ClipBox = tuple[float, float, float, float, float, float]  # (min_x, min_y, min_z, max_x, max_y, max_z)


def clamp_source_span(
    min_v: float,
    max_v: float,
    *,
    limit: float = SOURCE_SAFE_COORD_LIMIT_HU,
    min_span: float = CLIP_MIN_Z_SPAN_HU,
) -> tuple[float, float]:
    """Clamp a 1D Source brush coordinate span ``[min_v, max_v]`` strictly inside ``[-limit, +limit]``.

    Guarantees ``-limit <= lo < hi <= +limit`` with ``hi - lo >= min_span`` so VBSP never receives
    out-of-range brush bounds (``> ±16384`` HU) or collapsed zero-thickness solids near world limits.
    """

    lim = max(float(min_span), float(limit))
    span = max(1.0, float(min_span))
    lo = max(-lim, min(lim - span, float(min_v)))
    hi = max(lo + span, min(lim, float(max_v)))
    return float(lo), float(hi)


def normalize_clip_material(material: str | None) -> str:
    """Return canonical lowercase Source clip material (defaults to ``tools/toolsclip``)."""

    if not material:
        return CLIP_MATERIAL_ALL
    clean = str(material).strip().replace("\\", "/").lower()
    if clean in VALID_CLIP_MATERIALS:
        return clean
    if "playerclip" in clean:
        return CLIP_MATERIAL_PLAYER
    if "blockbullets" in clean:
        return CLIP_MATERIAL_BLOCKBULLETS
    if clean == TOOL_MATERIAL_TRIGGER or "toolstrigger" in clean:
        return TOOL_MATERIAL_TRIGGER
    if clean == TOOL_MATERIAL_NODRAW or "toolsnodraw" in clean:
        return TOOL_MATERIAL_NODRAW
    return CLIP_MATERIAL_ALL


@dataclass(frozen=True)
class VmfBlockVolume:
    """One non-destructive zone volume added to a loaded VMF (clip, Empires rule, or bot nav zone)."""

    volume_id: str
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    material: str = CLIP_MATERIAL_ALL
    label: str = "Block Zone"
    zone_kind: str | None = None
    team: str = "ALL"
    damage: int = DEFAULT_HURT_DAMAGE
    nav_tags: str = ""
    points_xy: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        vid = str(self.volume_id).strip()
        if not vid:
            raise ValueError("VmfBlockVolume requires a non-empty volume_id")
        object.__setattr__(self, "volume_id", vid)
        x0, y0, z0 = (float(self.bounds_min[0]), float(self.bounds_min[1]), float(self.bounds_min[2]))
        x1, y1, z1 = (float(self.bounds_max[0]), float(self.bounds_max[1]), float(self.bounds_max[2]))
        if not all(math.isfinite(v) for v in (x0, y0, z0, x1, y1, z1)):
            raise ValueError("VmfBlockVolume bounds must be finite numbers")
        lo_x, hi_x = (x0, x1) if x0 <= x1 else (x1, x0)
        lo_y, hi_y = (y0, y1) if y0 <= y1 else (y1, y0)
        lo_z, hi_z = (z0, z1) if z0 <= z1 else (z1, z0)
        if (hi_x - lo_x) < 1.0 or (hi_y - lo_y) < 1.0 or (hi_z - lo_z) < 1.0:
            raise ValueError("VmfBlockVolume requires positive X, Y, and Z dimensions (>= 1 HU)")
        object.__setattr__(self, "bounds_min", (lo_x, lo_y, lo_z))
        object.__setattr__(self, "bounds_max", (hi_x, hi_y, hi_z))
        resolved_kind = parse_map_zone_kind(self.zone_kind, fallback_material=self.material)
        spec = map_zone_spec(resolved_kind)
        if self.zone_kind is not None:
            object.__setattr__(self, "zone_kind", resolved_kind.value)
            object.__setattr__(self, "material", spec.brush_material)
        else:
            object.__setattr__(self, "material", normalize_clip_material(self.material))
        object.__setattr__(self, "label", str(self.label or spec.label))
        object.__setattr__(self, "team", normalize_zone_team(self.team))
        object.__setattr__(self, "damage", max(1, min(10000, int(self.damage))))
        object.__setattr__(self, "nav_tags", str(self.nav_tags or "").strip())
        if self.points_xy:
            pts = tuple((float(p[0]), float(p[1])) for p in self.points_xy)
            object.__setattr__(self, "points_xy", pts if len(pts) >= 3 else ())
        else:
            object.__setattr__(self, "points_xy", ())

    @property
    def resolved_zone_kind(self) -> MapZoneKind:
        return parse_map_zone_kind(self.zone_kind, fallback_material=self.material)

    @property
    def clip_box(self) -> ClipBox:
        return (
            self.bounds_min[0],
            self.bounds_min[1],
            self.bounds_min[2],
            self.bounds_max[0],
            self.bounds_max[1],
            self.bounds_max[2],
        )

    @property
    def category(self) -> str:
        return map_zone_spec(self.resolved_zone_kind).inspection_category

    def contains_xy(self, x: float, y: float, *, margin_hu: float = 0.0) -> bool:
        m = max(0.0, float(margin_hu))
        px, py = float(x), float(y)
        if not (
            (self.bounds_min[0] - m) <= px <= (self.bounds_max[0] + m)
            and (self.bounds_min[1] - m) <= py <= (self.bounds_max[1] + m)
        ):
            return False
        if self.points_xy:
            poly = tuple(Point2D(ax, ay) for ax, ay in self.points_xy)
            if point_in_polygon_2d(px, py, poly):
                return True
            if m <= 1e-6:
                return False
            m_sq = m * m
            n = len(self.points_xy)
            for idx in range(n):
                ax, ay = self.points_xy[idx]
                bx, by = self.points_xy[(idx + 1) % n]
                dx, dy = bx - ax, by - ay
                seg_sq = dx * dx + dy * dy
                t = 0.0 if seg_sq <= 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_sq))
                cx, cy = ax + dx * t, ay + dy * t
                if (px - cx) ** 2 + (py - cy) ** 2 <= m_sq:
                    return True
            return False
        return True

    def to_helper_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "kind": "block_zone",
            "id": self.volume_id,
            "bounds_min": [round(self.bounds_min[0], 2), round(self.bounds_min[1], 2), round(self.bounds_min[2], 2)],
            "bounds_max": [round(self.bounds_max[0], 2), round(self.bounds_max[1], 2), round(self.bounds_max[2], 2)],
            "material": self.material,
            "label": self.label,
        }
        if self.zone_kind is not None:
            data["zone_kind"] = self.zone_kind
        if self.team != "ALL":
            data["team"] = self.team
        if self.damage != DEFAULT_HURT_DAMAGE:
            data["damage"] = int(self.damage)
        if self.nav_tags:
            data["nav_tags"] = self.nav_tags
        if self.points_xy:
            data["points_xy"] = [[round(px, 2), round(py, 2)] for px, py in self.points_xy]
        return data

    @classmethod
    def from_helper_dict(cls, raw: dict[str, Any]) -> "VmfBlockVolume | None":
        if not isinstance(raw, dict):
            return None
        if str(raw.get("kind") or "").lower() != "block_zone":
            return None
        vid = str(raw.get("id") or raw.get("volume_id") or "").strip()
        bmin = raw.get("bounds_min")
        bmax = raw.get("bounds_max")
        if (
            not vid
            or not isinstance(bmin, (list, tuple))
            or not isinstance(bmax, (list, tuple))
            or len(bmin) != 3
            or len(bmax) != 3
        ):
            return None
        raw_pts = raw.get("points_xy")
        pts_xy: tuple[tuple[float, float], ...] = ()
        if isinstance(raw_pts, (list, tuple)) and len(raw_pts) >= 3:
            try:
                pts_xy = tuple((float(p[0]), float(p[1])) for p in raw_pts if isinstance(p, (list, tuple)) and len(p) == 2)
            except (TypeError, ValueError):
                pts_xy = ()
        try:
            return cls(
                volume_id=vid,
                bounds_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
                bounds_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
                material=str(raw.get("material") or CLIP_MATERIAL_ALL),
                label=str(raw.get("label") or "Block Zone"),
                zone_kind=str(raw["zone_kind"]) if raw.get("zone_kind") else None,
                team=str(raw.get("team") or "ALL"),
                damage=int(raw.get("damage", DEFAULT_HURT_DAMAGE)),
                nav_tags=str(raw.get("nav_tags") or ""),
                points_xy=pts_xy,
            )
        except (TypeError, ValueError):
            return None


def merge_mask_to_rectangles(mask: np.ndarray) -> tuple[tuple[int, int, int, int], ...]:
    """Deterministically decompose a 2D boolean grid into merged axis-aligned rectangles.

    Returns ``((r0, c0, r1, c1), ...)`` with exclusive upper bounds ``r1``, ``c1``.
    Uses greedy horizontal run-expansion followed by maximal vertical extension so
    arbitrary painted shapes export as a small number of convex, VBSP-friendly boxes.
    """

    remaining = np.array(mask, dtype=bool, copy=True)
    if remaining.ndim != 2 or not remaining.any():
        return ()
    rows, cols = remaining.shape
    rects: list[tuple[int, int, int, int]] = []
    for r0 in range(rows):
        row = remaining[r0]
        if not row.any():
            continue
        c = 0
        while c < cols:
            if not row[c]:
                c += 1
                continue
            c0 = c
            while c < cols and row[c]:
                c += 1
            c1 = c
            r1 = r0 + 1
            while r1 < rows and bool(np.all(remaining[r1, c0:c1])):
                r1 += 1
            remaining[r0:r1, c0:c1] = False
            rects.append((r0, c0, r1, c1))
    return tuple(rects)


def rasterize_clip_block_mask(
    heightfield: HeightField,
    strokes: Sequence[WalkabilityBrushStroke],
    *,
    water_level_hu: float | None = None,
) -> np.ndarray:
    """Evaluate flat (``raise_terrain=False``) ``WalkabilityBrushStroke``s into a boolean grid mask."""

    values = np.asarray(heightfield.values, dtype=np.float64)
    rows, cols = values.shape
    mask = np.zeros((rows, cols), dtype=bool)
    if not strokes or rows < 2 or cols < 2:
        return mask
    if not any(s.blocked and not s.raise_terrain for s in strokes):
        return mask

    half_w = float(heightfield.world_width_hu) * 0.5
    half_h = float(heightfield.world_height_hu) * 0.5
    xs = np.linspace(-half_w, half_w, cols, dtype=np.float64)
    ys = np.linspace(-half_h, half_h, rows, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    submerged = (values <= float(water_level_hu) + 6.0) if water_level_hu is not None else None

    for stroke in strokes:
        if not stroke.points or stroke.radius_hu <= 0.0:
            continue
        dist = _distance_to_polyline(gx, gy, stroke.points)
        smask = dist <= float(stroke.radius_hu)
        if not smask.any():
            smask.ravel()[int(np.argmin(dist))] = True
        if submerged is not None:
            smask &= ~submerged
        if stroke.blocked and not stroke.raise_terrain:
            mask |= smask
        else:
            # Both Unblock (-) and raised-cliff strokes supersede flat clip cells.
            mask &= ~smask
    return mask


def procedural_clip_boxes(
    heightfield: HeightField,
    strokes: Sequence[WalkabilityBrushStroke],
    *,
    water_level_hu: float | None = None,
    z_offset_hu: float = 0.0,
    ceiling_z_hu: float | None = None,
    headroom_hu: float = CLIP_DEFAULT_HEADROOM_HU,
    max_coord_hu: float = 16320.0,
) -> tuple[ClipBox, ...]:
    """Convert flat procedural Block-Zone strokes into deterministic merged world-space clip AABBs."""

    mask = rasterize_clip_block_mask(heightfield, strokes, water_level_hu=water_level_hu)
    if not mask.any():
        return ()
    values = np.asarray(heightfield.values, dtype=np.float64)
    rows, cols = values.shape
    half_w = float(heightfield.world_width_hu) * 0.5
    half_h = float(heightfield.world_height_hu) * 0.5
    dx = float(heightfield.world_width_hu) / max(1, cols - 1)
    dy = float(heightfield.world_height_hu) / max(1, rows - 1)
    z_off = float(z_offset_hu)
    global_max_z = float(values.max()) + z_off
    top_cap = float(ceiling_z_hu) if ceiling_z_hu is not None else (global_max_z + float(headroom_hu))
    limit = max(256.0, float(max_coord_hu))

    boxes: list[ClipBox] = []
    for r0, c0, r1, c1 in merge_mask_to_rectangles(mask):
        # Expand each vertex cell by half a grid step so adjacent cells join seamlessly.
        min_x = max(-limit, min(limit, max(-half_w, round(-half_w + (c0 - 0.5) * dx))))
        max_x = max(-limit, min(limit, min(half_w, round(-half_w + (c1 - 0.5) * dx))))
        min_y = max(-limit, min(limit, max(-half_h, round(-half_h + (r0 - 0.5) * dy))))
        max_y = max(-limit, min(limit, min(half_h, round(-half_h + (r1 - 0.5) * dy))))
        if (max_x - min_x) < 1.0 or (max_y - min_y) < 1.0:
            continue
        patch = values[r0:r1, c0:c1]
        raw_min_z = math.floor(float(patch.min()) + z_off - CLIP_FLOOR_EMBED_HU)
        raw_max_z = math.ceil(max(float(patch.max()) + z_off + float(headroom_hu), top_cap))
        min_z, max_z = clamp_source_span(raw_min_z, raw_max_z, limit=limit, min_span=CLIP_MIN_Z_SPAN_HU)
        boxes.append((float(min_x), float(min_y), float(min_z), float(max_x), float(max_y), float(max_z)))
    return tuple(boxes)


def procedural_playtest_clip_boxes(
    heightfield: HeightField,
    strokes: Sequence[WalkabilityBrushStroke],
    map_zones: Sequence[MapZone] = (),
    *,
    water_level_hu: float | None = None,
    include_player_clip: bool = True,
) -> tuple[ClipBox, ...]:
    """Return all active Playtest collision AABBs from painted Block strokes and placed Clip MapZones."""

    boxes: list[ClipBox] = list(
        procedural_clip_boxes(heightfield, strokes, water_level_hu=water_level_hu)
    )
    if map_zones:
        values = np.asarray(heightfield.values, dtype=np.float64)
        min_z = float(values.min()) - CLIP_FLOOR_EMBED_HU
        max_z = float(values.max()) + CLIP_DEFAULT_HEADROOM_HU
        wanted = frozenset(
            k
            for k in MapZoneKind
            if map_zone_spec(k).blocks_vehicles or (include_player_clip and map_zone_spec(k).blocks_infantry)
        )
        for bx0, by0, bz0, bx1, by1, bz1, _zone in map_zone_world_boxes(
            map_zones, default_min_z_hu=min_z, default_max_z_hu=max_z, kinds=wanted
        ):
            boxes.append((bx0, by0, bz0, bx1, by1, bz1))
    return tuple(boxes)


def resolve_clip_boxes_xy(
    x: float,
    y: float,
    z: float,
    agent_radius_hu: float,
    agent_height_hu: float,
    clip_boxes: Sequence[ClipBox],
) -> tuple[float, float]:
    """Push horizontal circle ``(x, y, agent_radius_hu)`` out of Z-overlapping clip AABBs.

    Z-aware: a clip box on a building roof (``z_min = roof_z - 16``) blocks agents on the roof
    without blocking agents walking inside a ground-floor room underneath.
    """

    px, py = float(x), float(y)
    if not clip_boxes:
        return px, py
    ar = max(0.0, float(agent_radius_hu))
    z_lo = float(z)
    z_hi = z_lo + max(1.0, float(agent_height_hu))

    for _ in range(3):
        moved = False
        for bx0, by0, bz0, bx1, by1, bz1 in clip_boxes:
            if z_hi <= bz0 or z_lo >= bz1:
                continue
            # Closest point on AABB XY footprint to (px, py)
            cx = min(max(px, bx0), bx1)
            cy = min(max(py, by0), by1)
            dx = px - cx
            dy = py - cy
            dist_sq = dx * dx + dy * dy
            if dist_sq >= ar * ar:
                continue
            if dist_sq > 1e-9:
                dist = math.sqrt(dist_sq)
                push = ar - dist
                px += (dx / dist) * push
                py += (dy / dist) * push
                moved = True
            else:
                # Center is strictly inside the box footprint: push out along nearest face.
                pen_left = (px - bx0) + ar
                pen_right = (bx1 - px) + ar
                pen_down = (py - by0) + ar
                pen_up = (by1 - py) + ar
                m = min(pen_left, pen_right, pen_down, pen_up)
                if m == pen_left:
                    px = bx0 - ar
                elif m == pen_right:
                    px = bx1 + ar
                elif m == pen_down:
                    py = by0 - ar
                else:
                    py = by1 + ar
                moved = True
        if not moved:
            break
    return px, py


__all__ = [
    "CLIP_DEFAULT_HEADROOM_HU",
    "CLIP_FLOOR_EMBED_HU",
    "CLIP_MATERIAL_ALL",
    "CLIP_MATERIAL_BLOCKBULLETS",
    "CLIP_MATERIAL_PLAYER",
    "CLIP_MIN_XY_SPAN_HU",
    "CLIP_MIN_Z_SPAN_HU",
    "CLIP_ROOF_EMBED_HU",
    "ClipBox",
    "SOURCE_SAFE_COORD_LIMIT_HU",
    "VALID_CLIP_MATERIALS",
    "VmfBlockVolume",
    "clamp_source_span",
    "merge_mask_to_rectangles",
    "normalize_clip_material",
    "procedural_clip_boxes",
    "procedural_playtest_clip_boxes",
    "rasterize_clip_block_mask",
    "resolve_clip_boxes_xy",
]
