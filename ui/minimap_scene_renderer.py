"""SceneBackend (VMF / decompiled BSP) rasterizer and tactical overlay painter for the Minimap.

Stays strictly below 1,000 lines with zero ``source.*``, ``srctools``, or ``tools.*`` imports
so loaded VMF and BSP scenes support all five interactive minimap views (``Terrain``, ``Topo``,
``Slope``, ``Walkable``, ``Layout``), ``1×–8×`` zoom/pan, tactical markers, and PNG/TGA export.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPen, QPolygonF

from core.scene import (
    InspectionVolume,
    SceneAnchor,
    SceneBackend,
    extract_vmf_instances,
    extract_vmf_structures,
)

from .map_layers import slope_overlay_rgba
from .map_overlay import terrain_shade_rgb
from .minimap_viewport import MinimapViewport
from .topo_map import TopoRenderResult, choose_topo_intervals, render_topo_map
from .topo_painter import draw_topo_peaks, draw_topo_sector_grid

MINIMAP_VIEW_TERRAIN = "terrain"
MINIMAP_VIEW_TOPO = "topo"
MINIMAP_VIEW_SLOPE = "slope"
MINIMAP_VIEW_WALKABLE = "walkable"
MINIMAP_VIEW_LAYOUT = "layout"


def _rgb_to_qimage(rgb: np.ndarray) -> QImage:
    buf = np.ascontiguousarray(rgb, dtype=np.uint8)
    return QImage(buf.data, buf.shape[1], buf.shape[0], buf.strides[0], QImage.Format.Format_RGB888).copy()


def _alpha_blend_rgb(base_rgb: np.ndarray, overlay_rgba: np.ndarray) -> np.ndarray:
    base = base_rgb.astype(np.float32)
    alpha = overlay_rgba[..., 3:4].astype(np.float32) * (1.0 / 255.0)
    blended = base * (1.0 - alpha) + overlay_rgba[..., :3].astype(np.float32) * alpha
    return np.ascontiguousarray(np.clip(blended, 0.0, 255.0).astype(np.uint8))


def _desaturated_relief(rgb: np.ndarray, brightness: float = 0.72) -> np.ndarray:
    lum = (
        rgb[..., 0].astype(np.float32) * 0.299
        + rgb[..., 1].astype(np.float32) * 0.587
        + rgb[..., 2].astype(np.float32) * 0.114
    ) * float(brightness)
    gray = np.clip(lum, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(np.repeat(gray[..., None], 3, axis=-1))


def _visible_volumes(backend: SceneBackend) -> tuple[InspectionVolume, ...]:
    if hasattr(backend, "visible_inspection_volumes"):
        return backend.visible_inspection_volumes()  # type: ignore[no-any-return]
    return backend.inspection_volumes()


def resolve_scene_water_info(
    backend: SceneBackend,
    preview_package: object | None = None,
) -> tuple[float | None, bool, tuple[InspectionVolume, ...]]:
    """Return ``(primary_water_level_hu, tropical, water_volumes)`` for *backend*."""

    water_vols = tuple(v for v in _visible_volumes(backend) if v.category == "water")
    pkg_water = getattr(preview_package, "water", None) if preview_package is not None else None
    if pkg_water is not None:
        return (
            float(pkg_water.water_level_hu),
            bool(getattr(pkg_water, "tropical", False)),
            water_vols,
        )
    if water_vols:
        level = float(max(v.bounds_max[2] for v in water_vols))
        tropical = any("tropic" in (getattr(v, "label", "") or "").lower() for v in water_vols)
        return (level, tropical, water_vols)
    return (None, False, ())


def _build_north_water_depth_grid(
    backend: SceneBackend,
    water_level_hu: float | None,
    water_vols: tuple[InspectionVolume, ...],
) -> np.ndarray | None:
    """Compute north-up positive water depth ``(rows, cols)`` clipped to water brush XY footprints."""

    hf = backend.surface.primary_heightfield
    heights = np.asarray(hf.values, dtype=np.float32)
    if heights.size == 0 or (water_level_hu is None and not water_vols):
        return None
    h_north = heights[::-1, :]
    rows, cols = h_north.shape
    b = backend.surface.bounds

    if not water_vols and water_level_hu is not None:
        depth = float(water_level_hu) - h_north
        return depth if bool(np.any(depth > 0.0)) else None

    surface_z = np.full((rows, cols), -np.inf, dtype=np.float32)
    dx = max(1.0, float(b.width_hu))
    dy = max(1.0, float(b.height_hu))
    for vol in water_vols:
        c0 = max(0, int(math.floor(((float(vol.bounds_min[0]) - float(b.min_x)) / dx) * cols)))
        c1 = min(cols, int(math.ceil(((float(vol.bounds_max[0]) - float(b.min_x)) / dx) * cols)))
        r0 = max(0, int(math.floor(((float(b.max_y) - float(vol.bounds_max[1])) / dy) * rows)))
        r1 = min(rows, int(math.ceil(((float(b.max_y) - float(vol.bounds_min[1])) / dy) * rows)))
        if r1 > r0 and c1 > c0:
            wz = float(vol.bounds_max[2])
            np.maximum(surface_z[r0:r1, c0:c1], wz, out=surface_z[r0:r1, c0:c1])
    valid = np.isfinite(surface_z)
    if not np.any(valid):
        return None
    depth = np.where(valid, surface_z - h_north, -1.0)
    return depth if bool(np.any(depth > 0.0)) else None


def _apply_scene_water_tint(
    rgb: np.ndarray,
    depth_north: np.ndarray | None,
    *,
    tropical: bool = False,
    strength: float = 0.84,
    shoreline: bool = False,
) -> np.ndarray:
    if depth_north is None or depth_north.shape != rgb.shape[:2]:
        return rgb
    submerged = depth_north > 0.0
    if not np.any(submerged):
        return rgb
    out = rgb.astype(np.float32, copy=True)
    d_norm = np.clip(depth_north / 240.0, 0.0, 1.0).astype(np.float32)
    shallow = np.array([46.0, 152.0, 168.0] if tropical else [58.0, 128.0, 164.0], dtype=np.float32)
    deep = np.array([16.0, 62.0, 102.0] if tropical else [22.0, 56.0, 96.0], dtype=np.float32)
    water = shallow * (1.0 - d_norm[..., None]) + deep * d_norm[..., None]
    s = float(strength)
    out[submerged] = out[submerged] * (1.0 - s) + water[submerged] * s
    if shoreline:
        edge = np.zeros_like(submerged)
        edge[:, :-1] |= submerged[:, :-1] != submerged[:, 1:]
        edge[:-1, :] |= submerged[:-1, :] != submerged[1:, :]
        out[edge] = out[edge] * 0.35 + np.array([172.0, 224.0, 238.0], dtype=np.float32) * 0.65
    return np.ascontiguousarray(np.clip(out, 0.0, 255.0).astype(np.uint8))


def _visible_scene_anchors(
    backend: SceneBackend,
) -> tuple[tuple[SceneAnchor, ...], tuple[SceneAnchor, ...], tuple[SceneAnchor, ...]]:
    """Return ``(bases, resources, cap_points)`` filtered by active visgroup visibility."""

    hidden_oids: frozenset[str] = (
        backend.visgroup_hidden_object_ids()  # type: ignore[attr-defined]
        if hasattr(backend, "visgroup_hidden_object_ids")
        else frozenset()
    )
    if not hidden_oids:
        anchors = backend.analysis_anchors()
        return (anchors.bases, anchors.resources, anchors.cap_points)

    bases: list[SceneAnchor] = []
    resources: list[SceneAnchor] = []
    caps: list[SceneAnchor] = []
    for obj in backend.objects.active_objects():
        if obj.object_id in hidden_oids:
            continue
        if obj.kind == "commander":
            fac = obj.faction
            if fac is None:
                cl = obj.classname.lower()
                fac = "BE" if ("imp" in cl or "_be" in cl) else ("NF" if "nf" in cl else None)
            bases.append(
                SceneAnchor(
                    f"commander-{fac or obj.object_id}",
                    "base",
                    float(obj.origin[0]),
                    float(obj.origin[1]),
                    float(obj.origin[2]),
                    faction=fac,
                )
            )
        elif obj.kind == "resource":
            resources.append(
                SceneAnchor(
                    obj.label or obj.object_id,
                    "resource",
                    float(obj.origin[0]),
                    float(obj.origin[1]),
                    float(obj.origin[2]),
                )
            )
        elif obj.classname.lower() == "emp_cap_point":
            caps.append(
                SceneAnchor(
                    obj.label or obj.object_id,
                    "cap_point",
                    float(obj.origin[0]),
                    float(obj.origin[1]),
                    float(obj.origin[2]),
                )
            )
    if not bases:
        for faction_tag in ("BE", "NF"):
            spawns = [
                o
                for o in backend.objects.active_objects()
                if o.object_id not in hidden_oids and o.kind == "spawn" and o.faction == faction_tag
            ]
            if spawns:
                n = float(len(spawns))
                bases.append(
                    SceneAnchor(
                        f"spawns-{faction_tag}",
                        "base",
                        sum(o.origin[0] for o in spawns) / n,
                        sum(o.origin[1] for o in spawns) / n,
                        sum(o.origin[2] for o in spawns) / n,
                        faction=faction_tag,
                    )
                )
    return (tuple(bases), tuple(resources), tuple(caps))


def format_scene_minimap_hint(
    mode: str,
    backend: SceneBackend,
    preview_package: object | None = None,
) -> str:
    """Return the compact rich-text legend/hint string for a loaded VMF or BSP scene."""

    if mode == MINIMAP_VIEW_TOPO:
        vals = np.asarray(backend.surface.primary_heightfield.values, dtype=np.float64)
        if vals.size > 0:
            low = float(np.min(vals))
            high = float(np.max(vals))
            wl, _tropical, _wvols = resolve_scene_water_info(backend, preview_package)
            land_min = float(wl) if (wl is not None and float(wl) > low) else low
            span = (
                max(high - land_min, 0.0)
                if (wl is not None and float(wl) > low and high > float(wl))
                else (high - low)
            )
            minor_hu, major_hu = choose_topo_intervals(span)
            return f"Contours {minor_hu:.0f}/{major_hu:.0f} · {low:.0f}–{high:.0f} HU"
        return "Contours · Adaptive HU"
    if mode == MINIMAP_VIEW_SLOPE:
        return (
            "<span style='color:#40c476;'>●</span> ≤12°&nbsp;&nbsp;"
            "<span style='color:#f2ce44;'>●</span> 25°&nbsp;&nbsp;"
            "<span style='color:#f28030;'>●</span> 40°&nbsp;&nbsp;"
            "<span style='color:#e03a40;'>●</span> Cliff"
        )
    if mode == MINIMAP_VIEW_WALKABLE:
        return (
            "<span style='color:#44c678;'>●</span> Playable&nbsp;&nbsp;"
            "<span style='color:#e03a40;'>●</span> Blocked"
        )
    if mode == MINIMAP_VIEW_LAYOUT:
        return "Tactical grid · Scroll to zoom"
    return "Scroll to zoom"


class MinimapSceneCache:
    """Revision-bound analytical image cache for a loaded VMF / BSP ``SceneBackend``."""

    def __init__(self) -> None:
        self._surface_key: tuple | None = None
        self._relief_rgb: np.ndarray | None = None
        self._depth_north: np.ndarray | None = None
        self._water_level_hu: float | None = None
        self._water_tropical: bool = False
        self._topo_result: TopoRenderResult | None = None
        self._view_images: dict[tuple[str, object], QImage] = {}
        self._last_topdown_backend_id: int | None = None
        self._last_topdown_image: QImage | None = None

    def clear(self) -> None:
        self._surface_key = None
        self._relief_rgb = None
        self._depth_north = None
        self._water_level_hu = None
        self._water_tropical = False
        self._topo_result = None
        self._view_images.clear()
        self._last_topdown_backend_id = None
        self._last_topdown_image = None

    def _sync_surface(self, backend: SceneBackend, preview_package: object | None) -> None:
        disp_rev = int(getattr(backend, "displacement_revision", backend.surface.terrain_revision))
        vg_rev = int(getattr(backend, "visgroup_revision", 0))
        wl, tropical, water_vols = resolve_scene_water_info(backend, preview_package)
        key = (
            id(backend),
            backend.surface.terrain_revision,
            disp_rev,
            vg_rev,
            wl,
            tropical,
            len(water_vols),
        )
        if self._surface_key == key:
            return
        self.clear()
        self._surface_key = key
        self._water_level_hu = wl
        self._water_tropical = tropical
        self._depth_north = _build_north_water_depth_grid(backend, wl, water_vols)

    def _ensure_relief_rgb(self, backend: SceneBackend, preview_package: object | None) -> np.ndarray:
        self._sync_surface(backend, preview_package)
        if self._relief_rgb is None:
            vals = np.asarray(backend.surface.primary_heightfield.values, dtype=np.float64)
            self._relief_rgb = terrain_shade_rgb(vals)
        return self._relief_rgb

    def ensure_topo_result(
        self,
        backend: SceneBackend,
        preview_package: object | None = None,
    ) -> TopoRenderResult:
        self._sync_surface(backend, preview_package)
        if self._topo_result is None:
            self._topo_result = render_topo_map(
                backend.surface.primary_heightfield,
                water_level_hu=self._water_level_hu,
                max_size_px=640,
                include_annotations=True,
            )
        return self._topo_result

    def background_image(
        self,
        mode: str,
        backend: SceneBackend,
        preview_package: object | None = None,
        *,
        topdown_provider: Callable[[SceneBackend], QImage | None] | None = None,
        defer_live_preview: bool = True,
    ) -> QImage | None:
        """Return the cached north-up background ``QImage`` for ``mode`` on ``backend``."""

        if mode == MINIMAP_VIEW_LAYOUT:
            return None
        if mode == MINIMAP_VIEW_TERRAIN and topdown_provider is not None:
            hist = getattr(backend, "history", None)
            in_live_preview = bool(getattr(hist, "has_active_preview", False))
            if (
                defer_live_preview
                and in_live_preview
                and self._last_topdown_backend_id == id(backend)
                and self._last_topdown_image is not None
                and not self._last_topdown_image.isNull()
            ):
                return self._last_topdown_image
            gpu_or_cpu = topdown_provider(backend)
            if gpu_or_cpu is not None and not gpu_or_cpu.isNull():
                self._last_topdown_backend_id = id(backend)
                self._last_topdown_image = gpu_or_cpu
                return gpu_or_cpu

        self._sync_surface(backend, preview_package)
        overlay = getattr(backend, "overlay", None)
        block_vols = overlay.block_volumes() if overlay is not None and hasattr(overlay, "block_volumes") else ()
        sub_key: object = block_vols if mode == MINIMAP_VIEW_WALKABLE else None
        cache_key = (mode, sub_key)
        cached = self._view_images.get(cache_key)
        if cached is not None:
            return cached

        hf = backend.surface.primary_heightfield
        if mode == MINIMAP_VIEW_TOPO:
            rgb = self.ensure_topo_result(backend, preview_package).rgb
        elif mode == MINIMAP_VIEW_SLOPE:
            base = _desaturated_relief(self._ensure_relief_rgb(backend, preview_package), brightness=0.70)
            rgb = _alpha_blend_rgb(base, slope_overlay_rgba(hf))
            rgb = _apply_scene_water_tint(
                rgb,
                self._depth_north,
                tropical=self._water_tropical,
                strength=0.72,
                shoreline=True,
            )
        elif mode == MINIMAP_VIEW_WALKABLE:
            base = _desaturated_relief(self._ensure_relief_rgb(backend, preview_package), brightness=0.76)
            base = _apply_scene_water_tint(
                base,
                self._depth_north,
                tropical=self._water_tropical,
                strength=0.60,
                shoreline=False,
            )
            walkable = np.asarray(backend.surface.walkable_mask(35.0), dtype=bool)[::-1]
            rows, cols = walkable.shape
            rgba = np.zeros((rows, cols, 4), dtype=np.uint8)
            rgba[walkable] = (76, 206, 122, 88)
            rgba[~walkable] = (224, 72, 68, 136)
            if self._depth_north is not None and self._depth_north.shape == (rows, cols):
                rgba[self._depth_north > 8.0] = (46, 134, 210, 104)
            if block_vols and rows > 0 and cols > 0:
                b = backend.surface.bounds
                dx = max(1.0, float(b.width_hu))
                dy = max(1.0, float(b.height_hu))
                for vol in block_vols:
                    c0 = max(0, int(math.floor(((float(vol.bounds_min[0]) - float(b.min_x)) / dx) * cols)))
                    c1 = min(cols, int(math.ceil(((float(vol.bounds_max[0]) - float(b.min_x)) / dx) * cols)))
                    r0 = max(0, int(math.floor(((float(b.max_y) - float(vol.bounds_max[1])) / dy) * rows)))
                    r1 = min(rows, int(math.ceil(((float(b.max_y) - float(vol.bounds_min[1])) / dy) * rows)))
                    if r1 > r0 and c1 > c0:
                        rgba[r0:r1, c0:c1] = (228, 60, 66, 158)
            rgb = _alpha_blend_rgb(base, rgba)
        else:
            relief = self._ensure_relief_rgb(backend, preview_package)
            rgb = _apply_scene_water_tint(
                relief,
                self._depth_north,
                tropical=self._water_tropical,
                strength=0.84,
                shoreline=True,
            )

        img = _rgb_to_qimage(rgb)
        self._view_images[cache_key] = img
        return img


def draw_scene_minimap_overlays(
    painter: QPainter,
    rect: QRectF,
    full_map_rect: QRectF,
    backend: SceneBackend,
    *,
    view_mode: str,
    draw_markers: bool,
    viewport: MinimapViewport,
    scene_cache: MinimapSceneCache,
    preview_package: object | None,
    world_to_mini: Callable[[float, float], QPointF],
) -> None:
    """Paint Layout water/restrictions, Topo grid/peaks, and VMF/BSP tactical markers."""

    b = backend.surface.bounds
    bases, resources, caps = _visible_scene_anchors(backend)
    overlay = getattr(backend, "overlay", None)

    if view_mode == MINIMAP_VIEW_LAYOUT:
        for vol in _visible_volumes(backend):
            if vol.category != "water":
                continue
            tl = world_to_mini(float(vol.bounds_min[0]), float(vol.bounds_max[1]))
            br = world_to_mini(float(vol.bounds_max[0]), float(vol.bounds_min[1]))
            w_rect = QRectF(tl, br).normalized()
            painter.setPen(QPen(QColor(74, 138, 184, 115), 1.0))
            painter.setBrush(QBrush(QColor(30, 74, 112, 108)))
            painter.drawRect(w_rect)
        inset = full_map_rect.adjusted(3.0, 3.0, -3.0, -3.0)
        painter.setPen(QPen(QColor(156, 168, 178, 105), 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(inset)

    if view_mode == MINIMAP_VIEW_TOPO:
        topo = scene_cache.ensure_topo_result(backend, preview_package)
        draw_topo_sector_grid(
            painter,
            full_map_rect,
            world_min_x=b.min_x,
            world_max_y=b.max_y,
            world_width_hu=b.width_hu,
            world_height_hu=b.height_hu,
            show_labels=False,
            visible_rect=rect,
        )
        avoid_pts: list[tuple[float, float]] = []
        if draw_markers:
            for node in (*bases, *resources, *caps):
                pt = world_to_mini(node.x, node.y)
                avoid_pts.append((pt.x(), pt.y()))
        draw_topo_peaks(
            painter,
            topo,
            lambda wx, wy: ((p := world_to_mini(wx, wy)).x(), p.y()),
            rect,
            compact=True,
            avoid_screen_points=avoid_pts,
        )

    if not draw_markers:
        return

    if view_mode == MINIMAP_VIEW_LAYOUT:
        for zone in backend.analysis_anchors().comm_restrictions:
            tl = world_to_mini(zone.min_x, zone.max_y)
            br = world_to_mini(zone.max_x, zone.min_y)
            painter.setPen(QPen(QColor(242, 92, 92, 130), 1.0, Qt.PenStyle.DashLine))
            painter.setBrush(QBrush(QColor(242, 92, 92, 22)))
            painter.drawRect(QRectF(tl, br).normalized())

    if overlay is not None:
        for pzone in getattr(overlay, "procedural_zones", ()):
            if not getattr(pzone, "enabled", True) or len(pzone.polygon) < 3:
                continue
            poly = QPolygonF([world_to_mini(float(px), float(py)) for px, py in pzone.polygon])
            painter.setPen(QPen(QColor(98, 245, 145, 155), 1.1, Qt.PenStyle.DashLine))
            painter.setBrush(QBrush(QColor(72, 224, 118, 24)))
            painter.drawPolygon(poly)

        for route in getattr(overlay, "routes", ()):
            if len(route.points) < 2:
                continue
            poly = QPolygonF([world_to_mini(float(px), float(py)) for px, py in route.points])
            painter.setPen(
                QPen(
                    QColor(15, 17, 20, 185),
                    3.5,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.drawPolyline(poly)
            painter.setPen(
                QPen(
                    QColor("#f0a04b"),
                    2.0,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.drawPolyline(poly)

        px_per_hu_x = rect.width() * viewport.zoom / max(b.width_hu, 1.0)
        px_per_hu_y = rect.height() * viewport.zoom / max(b.height_hu, 1.0)
        for st in extract_vmf_structures(overlay):
            center = world_to_mini(float(st.origin[0]), float(st.origin[1]))
            hl = max(2.2, float(st.length_hu) * 0.5 * px_per_hu_x)
            hw = max(2.2, float(st.width_hu) * 0.5 * px_per_hu_y)
            painter.setPen(QPen(QColor("#e8c87a"), 1.1))
            painter.setBrush(QBrush(QColor(232, 200, 122, 68)))
            painter.drawRect(QRectF(center.x() - hl, center.y() - hw, hl * 2.0, hw * 2.0))
        for inst in extract_vmf_instances(overlay):
            center = world_to_mini(float(inst.origin[0]), float(inst.origin[1]))
            hx = max(2.5, float(inst.bounds_half_extents[0]) * px_per_hu_x)
            hy = max(2.5, float(inst.bounds_half_extents[1]) * px_per_hu_y)
            painter.setPen(QPen(QColor("#ffdf6b"), 1.1))
            painter.setBrush(QBrush(QColor(255, 223, 107, 56)))
            painter.drawRect(QRectF(center.x() - hx, center.y() - hy, hx * 2.0, hy * 2.0))

    for cap in caps:
        pt = world_to_mini(cap.x, cap.y)
        r = 3.4
        painter.setPen(QPen(QColor("#151618"), 1.1))
        painter.setBrush(QBrush(QColor("#eef2f8")))
        painter.drawRect(QRectF(pt.x() - r, pt.y() - r, r * 2.0, r * 2.0))

    for resource in resources:
        pt = world_to_mini(resource.x, resource.y)
        painter.setPen(QPen(QColor("#151618"), 1.0))
        painter.setBrush(QBrush(QColor("#63d69a")))
        painter.drawEllipse(pt, 3.0, 3.0)

    for base in bases:
        color = (
            QColor("#4ea3ff")
            if base.faction == "BE"
            else QColor("#ff6767")
            if base.faction == "NF"
            else QColor("#e2e8f0")
        )
        pt = world_to_mini(base.x, base.y)
        r = 5.0
        painter.setPen(QPen(QColor("#151618"), 1.2))
        painter.setBrush(QBrush(color))
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(pt.x(), pt.y() - r),
                    QPointF(pt.x() + r, pt.y()),
                    QPointF(pt.x(), pt.y() + r),
                    QPointF(pt.x() - r, pt.y()),
                ]
            )
        )


__all__ = [
    "MINIMAP_VIEW_LAYOUT",
    "MINIMAP_VIEW_SLOPE",
    "MINIMAP_VIEW_TERRAIN",
    "MINIMAP_VIEW_TOPO",
    "MINIMAP_VIEW_WALKABLE",
    "MinimapSceneCache",
    "draw_scene_minimap_overlays",
    "format_scene_minimap_hint",
    "resolve_scene_water_info",
]
