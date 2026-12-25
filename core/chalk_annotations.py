"""Pure-core 3D visual annotation & batch chalk-brush store (Mapire 3.0 Schritt 3, Etappe 3A).

Volatile Studio-only annotations connecting human 3D viewport marks directly to
deterministic MCP ``build_recipes``:
- ``ChalkPin`` (fixed 3D world point + normal + optional ``facing_yaw_deg`` arrow)
- ``ChalkBox`` (dimensioned Commander ground frame + 4-corner ``region_polygon_hu``)
- ``ChalkStroke`` (smoothed 3D ``centerline_hu`` + ``valley_side`` OR merged 2D ``region_polygon_hu``)

NEVER serialized into ``.vmf`` exports or ``vbsp.exe`` (0 VIS-splitters, 0 edicts).
Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Callable, Literal, Sequence, Union

import numpy as np

from .chalk_geometry import (
    AABB6, ChalkStrokeKind, DEFAULT_CHALK_BRUSH_RADIUS_HU, GroundSampler,
    MAX_CHALK_BRUSH_RADIUS_HU, MIN_CHALK_BRUSH_RADIUS_HU, ValleySide, Vec2, Vec3,
    build_region_polygon_from_strokes, clamp_chalk_brush_radius, classify_stroke_kind,
    compute_stroke_bounds, convex_hull_2d, detect_valley_side, partition_chalk_batch_ops,
    polyline_length_xy, resample_polyline_3d, simplify_polyline_xy, strokes_overlap_xy,
)

ChalkColor = Literal["red", "blue", "yellow"]
CHALK_COLORS: tuple[ChalkColor, ...] = ("red", "blue", "yellow")
CHALK_COLOR_HEX: dict[ChalkColor, str] = {"red": "#FF4D4D", "blue": "#38BDF8", "yellow": "#FACC15"}
CHALK_COLOR_RGB: dict[ChalkColor, tuple[float, float, float]] = {
    "red": (1.0, 0.302, 0.302), "blue": (0.220, 0.741, 0.973), "yellow": (0.980, 0.800, 0.082),
}
CHALK_KEY_TO_COLOR: dict[int, ChalkColor] = {1: "red", 2: "blue", 3: "yellow"}


def _r2(v: float) -> float: return round(float(v), 2)
def _r3(v: Sequence[float]) -> list[float]: return [_r2(v[0]), _r2(v[1]), _r2(v[2])]
def _r4(v: Sequence[float]) -> list[float]: return [round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4)]


def normalize_chalk_color(raw: str | int | None) -> ChalkColor:
    if isinstance(raw, int) and raw in CHALK_KEY_TO_COLOR:
        return CHALK_KEY_TO_COLOR[raw]
    tok = str(raw or "red").strip().lower()
    if tok in ("2", "b", "blue", "#38bdf8"):
        return "blue"
    if tok in ("3", "y", "yellow", "#facc15"):
        return "yellow"
    return "red"


def _alpha_pin_suffix(index: int) -> str:
    n, chars = max(1, int(index)), []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


@dataclass(frozen=True)
class ChalkPin:
    """Fixed 3D world marker (survives Alt+Tab window switches without shifting)."""

    annotation_id: str
    label: str
    color: ChalkColor
    origin_hu: Vec3
    normal: Vec3 = (0.0, 0.0, 1.0)
    facing_yaw_deg: float | None = None
    note: str = ""

    @property
    def bounds_hu(self) -> AABB6:
        ox, oy, oz = self.origin_hu
        return (ox - 48.0, oy - 48.0, oz - 16.0, ox + 48.0, oy + 48.0, oz + 128.0)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.annotation_id, "kind": "pin", "label": self.label,
            "color": self.color, "hex": CHALK_COLOR_HEX[self.color],
            "origin_hu": _r3(self.origin_hu), "normal": _r4(self.normal),
            "facing_yaw_deg": _r2(self.facing_yaw_deg) if self.facing_yaw_deg is not None else None,
            "bounds_hu": [_r2(v) for v in self.bounds_hu],
        }
        if self.note:
            out["note"] = self.note
        return out


@dataclass(frozen=True)
class ChalkBox:
    """Dimensioned Commander ground rectangle with 4-corner CCW ``region_polygon_hu``."""

    annotation_id: str
    label: str
    color: ChalkColor
    min_hu: Vec3
    max_hu: Vec3
    width_hu: float
    depth_hu: float
    mean_z_hu: float

    @property
    def bounds_hu(self) -> AABB6: return (*self.min_hu, *self.max_hu)

    @property
    def center_hu(self) -> Vec3:
        return (0.5 * (self.min_hu[0] + self.max_hu[0]), 0.5 * (self.min_hu[1] + self.max_hu[1]), self.mean_z_hu)

    @property
    def region_polygon_hu(self) -> tuple[Vec2, Vec2, Vec2, Vec2]:
        x0, y0, x1, y1 = self.min_hu[0], self.min_hu[1], self.max_hu[0], self.max_hu[1]
        return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.annotation_id, "kind": "box", "label": self.label,
            "color": self.color, "hex": CHALK_COLOR_HEX[self.color],
            "min_hu": _r3(self.min_hu), "max_hu": _r3(self.max_hu), "center_hu": _r3(self.center_hu),
            "size_hu": [_r2(self.width_hu), _r2(self.depth_hu)],
            "width_hu": _r2(self.width_hu), "depth_hu": _r2(self.depth_hu), "mean_z_hu": _r2(self.mean_z_hu),
            "region_polygon_hu": [[_r2(x), _r2(y)] for x, y in self.region_polygon_hu],
            "bounds_hu": [_r2(v) for v in self.bounds_hu],
        }


@dataclass(frozen=True)
class ChalkStroke:
    """Classified 3D chalk brush stroke ready for ``expand_recipe`` or prop/route builders."""

    annotation_id: str
    label: str
    color: ChalkColor
    kind: ChalkStrokeKind
    brush_radius_hu: float
    raw_points_hu: tuple[Vec3, ...]
    centerline_hu: tuple[Vec3, ...]
    valley_side: ValleySide
    region_polygon_hu: tuple[Vec2, ...]
    mean_z_hu: float
    bounds_hu: AABB6
    length_hu: float
    source_strokes_hu: tuple[tuple[Vec3, ...], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        base: dict[str, Any] = {
            "id": self.annotation_id, "kind": self.kind, "label": self.label,
            "color": self.color, "hex": CHALK_COLOR_HEX[self.color],
            "brush_radius_hu": _r2(self.brush_radius_hu), "mean_z_hu": _r2(self.mean_z_hu),
            "bounds_hu": [_r2(v) for v in self.bounds_hu],
        }
        if self.kind == "line":
            base["centerline_hu"] = [_r3(p) for p in self.centerline_hu]
            base["valley_side"] = self.valley_side
            base["length_hu"] = _r2(self.length_hu)
        else:
            base["region_polygon_hu"] = [[_r2(x), _r2(y)] for x, y in self.region_polygon_hu]
            base["stroke_count"] = max(1, len(self.source_strokes_hu))
        return base


ChalkAnnotation = Union[ChalkPin, ChalkBox, ChalkStroke]


def finalize_chalk_stroke(
    raw_points_hu: Sequence[Sequence[float]], *, color: ChalkColor,
    brush_radius_hu: float = DEFAULT_CHALK_BRUSH_RADIUS_HU, annotation_id: str, label: str,
    sample_z: GroundSampler | None = None, force_kind: Literal["auto", "line", "region"] = "auto",
) -> ChalkStroke:
    """Convert raw 3D raycast points into a clean, classified :class:`ChalkStroke`."""
    pts = tuple((float(p[0]), float(p[1]), float(p[2]) if len(p) >= 3 else 0.0) for p in raw_points_hu)
    if not pts:
        raise ValueError("ChalkStroke requires at least one 3D point.")
    rad = clamp_chalk_brush_radius(brush_radius_hu)
    kind = classify_stroke_kind(pts, rad, force_kind=force_kind)
    if kind == "line":
        dp = simplify_polyline_xy(pts, epsilon_hu=max(24.0, rad * 0.22))
        centerline = resample_polyline_3d(dp, step_hu=max(128.0, rad * 1.25), sample_z=sample_z)
        valley = detect_valley_side(centerline, sample_z)
        return ChalkStroke(
            annotation_id=annotation_id, label=label, color=color, kind="line", brush_radius_hu=rad,
            raw_points_hu=pts, centerline_hu=centerline, valley_side=valley, region_polygon_hu=(),
            mean_z_hu=float(np.mean([p[2] for p in centerline])),
            bounds_hu=compute_stroke_bounds(centerline, (), rad),
            length_hu=polyline_length_xy(centerline), source_strokes_hu=(pts,),
        )
    poly = build_region_polygon_from_strokes([(pts, rad)])
    return ChalkStroke(
        annotation_id=annotation_id, label=label, color=color, kind="region", brush_radius_hu=rad,
        raw_points_hu=pts, centerline_hu=(), valley_side="flat", region_polygon_hu=poly,
        mean_z_hu=float(np.mean([p[2] for p in pts])),
        bounds_hu=compute_stroke_bounds(pts, poly, rad),
        length_hu=polyline_length_xy(pts), source_strokes_hu=(pts,),
    )


def merge_region_strokes(existing: ChalkStroke, incoming: ChalkStroke) -> ChalkStroke:
    """Merge two overlapping same-color region strokes into one unified numbered region."""
    sources = existing.source_strokes_hu + (incoming.source_strokes_hu or (incoming.raw_points_hu,))
    merged_raw = existing.raw_points_hu + incoming.raw_points_hu
    eff_rad = max(existing.brush_radius_hu, incoming.brush_radius_hu)
    poly = build_region_polygon_from_strokes([(s, eff_rad) for s in sources])
    return ChalkStroke(
        annotation_id=existing.annotation_id, label=existing.label, color=existing.color, kind="region",
        brush_radius_hu=eff_rad, raw_points_hu=merged_raw, centerline_hu=(), valley_side="flat",
        region_polygon_hu=poly, mean_z_hu=float(np.mean([p[2] for p in merged_raw])),
        bounds_hu=compute_stroke_bounds(merged_raw, poly, eff_rad),
        length_hu=existing.length_hu + incoming.length_hu, source_strokes_hu=sources,
    )


@dataclass
class ConsumedChalkArchive:
    """Archive entry binding consumed chalk marks to one committed scene undo step."""

    archive_id: str
    scene_mode: str
    before_history_rev: int
    after_history_rev: int
    after_undo_depth: int
    consumed_items: tuple[ChalkAnnotation, ...]
    active: bool = True


ChalkListener = Callable[["ChalkAnnotationStore"], None]


def _matches_selector(item: ChalkAnnotation, selector: bool | Sequence[str] | None) -> bool:
    if selector is True:
        return True
    if not selector:
        return False
    tokens = {str(s).strip().lower() for s in selector if str(s).strip()}
    return bool(tokens) and (
        item.annotation_id.lower() in tokens or item.label.lower() in tokens or item.color.lower() in tokens
    )


class ChalkAnnotationStore:
    """Qt-free volatile 3D chalk annotation store with local undo & scene-undo restoration."""

    def __init__(self, *, max_local_undo: int = 64) -> None:
        self._max_local_undo = max(8, int(max_local_undo))
        self._items: tuple[ChalkAnnotation, ...] = ()
        self._revision: int = 0
        self._seq_pin = self._seq_box = self._seq_line = self._seq_region = self._seq_archive = 0
        self._local_undo: list[tuple[ChalkAnnotation, ...]] = []
        self._archives: list[ConsumedChalkArchive] = []
        self._listeners: list[ChalkListener] = []

    @property
    def annotations(self) -> tuple[ChalkAnnotation, ...]: return self._items
    @property
    def annotations_revision(self) -> int: return self._revision
    @property
    def count(self) -> int: return len(self._items)

    def subscribe(self, listener: ChalkListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unsubscribe(self, listener: ChalkListener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _emit_changed(self) -> None:
        self._revision += 1
        for fn in tuple(self._listeners):
            fn(self)

    def _push_local_undo(self) -> None:
        self._local_undo.append(self._items)
        if len(self._local_undo) > self._max_local_undo:
            del self._local_undo[: -self._max_local_undo]

    def add_pin(
        self, origin_hu: Sequence[float], *, color: ChalkColor | str | int = "red",
        normal: Sequence[float] = (0.0, 0.0, 1.0), facing_yaw_deg: float | None = None,
        label: str | None = None, note: str = "",
    ) -> ChalkPin:
        self._push_local_undo()
        self._seq_pin += 1
        nrm = (float(normal[0]), float(normal[1]), float(normal[2]))
        nlen = math.sqrt(nrm[0] ** 2 + nrm[1] ** 2 + nrm[2] ** 2) or 1.0
        pin = ChalkPin(
            annotation_id=f"pin_{self._seq_pin}",
            label=str(label).strip() if label else f"Pin {_alpha_pin_suffix(self._seq_pin)}",
            color=normalize_chalk_color(color),
            origin_hu=(float(origin_hu[0]), float(origin_hu[1]), float(origin_hu[2])),
            normal=(nrm[0] / nlen, nrm[1] / nlen, nrm[2] / nlen),
            facing_yaw_deg=(float(facing_yaw_deg) % 360.0) if facing_yaw_deg is not None else None,
            note=str(note or "").strip(),
        )
        self._items = (*self._items, pin)
        self._emit_changed()
        return pin

    def add_box(
        self, corner_a_hu: Sequence[float], corner_b_hu: Sequence[float], *,
        color: ChalkColor | str | int = "blue", mean_z_hu: float | None = None, label: str | None = None,
    ) -> ChalkBox:
        self._push_local_undo()
        self._seq_box += 1
        ax, ay, az = float(corner_a_hu[0]), float(corner_a_hu[1]), float(corner_a_hu[2]) if len(corner_a_hu) >= 3 else 0.0
        bx, by, bz = float(corner_b_hu[0]), float(corner_b_hu[1]), float(corner_b_hu[2]) if len(corner_b_hu) >= 3 else az
        x0, x1, y0, y1, z0, z1 = min(ax, bx), max(ax, bx), min(ay, by), max(ay, by), min(az, bz), max(az, bz)
        mz = float(mean_z_hu) if mean_z_hu is not None else 0.5 * (z0 + z1)
        box = ChalkBox(
            annotation_id=f"box_{self._seq_box}", label=str(label).strip() if label else f"Box {self._seq_box}",
            color=normalize_chalk_color(color), min_hu=(x0, y0, min(z0, mz)), max_hu=(x1, y1, max(z1, mz + 64.0)),
            width_hu=max(1.0, x1 - x0), depth_hu=max(1.0, y1 - y0), mean_z_hu=mz,
        )
        self._items = (*self._items, box)
        self._emit_changed()
        return box

    def add_stroke(
        self, raw_points_hu: Sequence[Sequence[float]], *, color: ChalkColor | str | int = "red",
        brush_radius_hu: float = DEFAULT_CHALK_BRUSH_RADIUS_HU, sample_z: GroundSampler | None = None,
        force_kind: Literal["auto", "line", "region"] = "auto", merge_regions: bool = True,
    ) -> ChalkStroke:
        self._push_local_undo()
        c = normalize_chalk_color(color)
        prelim = finalize_chalk_stroke(
            raw_points_hu, color=c, brush_radius_hu=brush_radius_hu,
            annotation_id="__tmp__", label="__tmp__", sample_z=sample_z, force_kind=force_kind,
        )
        if prelim.kind == "region" and merge_regions:
            overlaps = [
                i for i, it in enumerate(self._items)
                if isinstance(it, ChalkStroke) and it.kind == "region" and it.color == c
                and strokes_overlap_xy(it.bounds_hu, it.raw_points_hu, it.brush_radius_hu, prelim.bounds_hu, prelim.raw_points_hu, prelim.brush_radius_hu)
            ]
            if overlaps:
                merged = merge_region_strokes(self._items[overlaps[0]], prelim)  # type: ignore[arg-type]
                for extra_i in overlaps[1:]:
                    merged = merge_region_strokes(merged, self._items[extra_i])  # type: ignore[arg-type]
                drop = set(overlaps[1:])
                self._items = tuple(merged if idx == overlaps[0] else it for idx, it in enumerate(self._items) if idx not in drop)
                self._emit_changed()
                return merged

        if prelim.kind == "line":
            self._seq_line += 1
            stroke = replace(prelim, annotation_id=f"line_{self._seq_line}", label=f"L{self._seq_line}")
        else:
            self._seq_region += 1
            stroke = replace(prelim, annotation_id=f"region_{self._seq_region}", label=f"R{self._seq_region}")
        self._items = (*self._items, stroke)
        self._emit_changed()
        return stroke

    def undo_last(self) -> bool:
        """Undo the last local chalk marking action (never touches VMF/Project history)."""
        if not self._local_undo:
            return False
        self._items = self._local_undo.pop()
        self._emit_changed()
        return True

    def clear(self, selector: bool | Sequence[str] | None = True) -> list[str]:
        """Clear matching chalk marks (or all when ``selector=True``) and return removed IDs."""
        removed = [it for it in self._items if _matches_selector(it, selector)] if self._items else []
        if not removed:
            return []
        self._push_local_undo()
        removed_ids = {it.annotation_id for it in removed}
        self._items = tuple(it for it in self._items if it.annotation_id not in removed_ids)
        self._emit_changed()
        return [it.annotation_id for it in removed]

    def consume_for_scene_batch(
        self, selector: bool | Sequence[str] | None, *, scene_mode: str,
        before_history_rev: int, after_history_rev: int, after_undo_depth: int,
    ) -> list[str]:
        """Archive matched active chalk marks bound to one committed scene undo step."""
        consumed = tuple(it for it in self._items if _matches_selector(it, selector)) if (selector and self._items) else ()
        if not consumed:
            return []
        self._seq_archive += 1
        consumed_ids = {it.annotation_id for it in consumed}
        self._items = tuple(it for it in self._items if it.annotation_id not in consumed_ids)
        self._archives.append(
            ConsumedChalkArchive(
                archive_id=f"arch_{self._seq_archive}", scene_mode=str(scene_mode),
                before_history_rev=int(before_history_rev), after_history_rev=int(after_history_rev),
                after_undo_depth=int(after_undo_depth), consumed_items=consumed, active=True,
            )
        )
        self._emit_changed()
        return [it.annotation_id for it in consumed]

    def sync_to_scene_history(self, *, scene_mode: str, current_history_rev: int, undo_depth: int) -> bool:
        """Restore consumed chalk when its scene batch is undone, and re-consume on redo."""
        changed, cur_rev, cur_depth = False, int(current_history_rev), int(undo_depth)
        keep_archives: list[ConsumedChalkArchive] = []
        items_list = list(self._items)
        existing_ids = {it.annotation_id for it in items_list}
        for arch in self._archives:
            if arch.scene_mode != scene_mode:
                keep_archives.append(arch)
                continue
            if arch.active:
                if cur_rev == arch.before_history_rev or cur_depth < arch.after_undo_depth:
                    for it in arch.consumed_items:
                        if it.annotation_id not in existing_ids:
                            items_list.append(it)
                            existing_ids.add(it.annotation_id)
                    arch.active = False
                    changed = True
                keep_archives.append(arch)
            elif cur_rev == arch.after_history_rev and cur_depth >= arch.after_undo_depth:
                drop = {it.annotation_id for it in arch.consumed_items}
                items_list = [it for it in items_list if it.annotation_id not in drop]
                existing_ids -= drop
                arch.active = True
                changed = True
                keep_archives.append(arch)
            elif not (cur_depth >= arch.after_undo_depth and cur_rev != arch.before_history_rev):
                keep_archives.append(arch)
        self._archives = keep_archives
        if changed:
            self._items = tuple(items_list)
            self._emit_changed()
        return changed

    def reset_for_new_scene(self) -> None:
        if not self._items and not self._archives and not self._local_undo:
            return
        self._items = ()
        self._local_undo.clear()
        self._archives.clear()
        self._emit_changed()

    def to_context_dict(self) -> dict[str, Any]:
        """Serialize active chalk marks grouped by ``red`` / ``blue`` / ``yellow`` for MCP."""
        grouped: dict[str, dict[str, list[dict[str, Any]]]] = {
            c: {"pins": [], "boxes": [], "lines": [], "regions": []} for c in CHALK_COLORS
        }
        for it in self._items:
            bucket = grouped[it.color]
            if isinstance(it, ChalkPin):
                bucket["pins"].append(it.to_dict())
            elif isinstance(it, ChalkBox):
                bucket["boxes"].append(it.to_dict())
            elif isinstance(it, ChalkStroke):
                bucket["lines" if it.kind == "line" else "regions"].append(it.to_dict())
        return {
            "annotations_revision": int(self._revision),
            "total_count": len(self._items),
            "active_ids": [it.annotation_id for it in self._items],
            "red": grouped["red"], "blue": grouped["blue"], "yellow": grouped["yellow"],
        }


__all__ = [
    "CHALK_COLORS", "CHALK_COLOR_HEX", "CHALK_COLOR_RGB", "CHALK_KEY_TO_COLOR",
    "ChalkAnnotation", "ChalkAnnotationStore", "ChalkBox", "ChalkColor", "ChalkPin",
    "ChalkStroke", "ChalkStrokeKind", "ConsumedChalkArchive", "DEFAULT_CHALK_BRUSH_RADIUS_HU",
    "MAX_CHALK_BRUSH_RADIUS_HU", "MIN_CHALK_BRUSH_RADIUS_HU", "ValleySide",
    "build_region_polygon_from_strokes", "clamp_chalk_brush_radius", "classify_stroke_kind",
    "convex_hull_2d", "detect_valley_side", "finalize_chalk_stroke", "merge_region_strokes",
    "normalize_chalk_color", "partition_chalk_batch_ops", "resample_polyline_3d", "simplify_polyline_xy",
]
