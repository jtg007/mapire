"""Pure-core adaptive ``lightmapscale`` optimizer for visible ``ConvexBrush`` faces (Mapire 3.1 Etappe 4.3).

Uses the scene BVH roof/aperture raycaster (shared with :mod:`core.atmosphere_finish` and
:mod:`core.weather_volumes`) plus VBSP's 126-luxel safety clamp (:func:`compute_safe_face_lightmap_scale`)
to assign:
- ``8`` on bunker embrasures & tight infantry interiors (crisp shadow edges)
- ``16`` on standard playable near-range architecture
- ``32`` / ``64`` on large exterior retaining walls & distant foundation plinths (faster ``vrad -hdr``)

Strictly skips every ``tools/*`` and skybox face (leaving their ``lightmap_scale`` untouched).
Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Sequence

import numpy as np

from .atmosphere_finish import _build_procedural_scene_bvhs, _build_vmf_scene_bvhs
from .brush_entities import BrushEntityRecord, brush_entities_map, effective_brush_physics_class
from .convex_brush import ConvexBrush
from .convex_brush_uv import compute_safe_face_lightmap_scale, is_tool_material
from .layout import Point2D, SymmetryMode
from .project_state import ProjectState
from .scene.bvh import TriangleBVH
from .scene.overlay import VmfOverlayDocument
from .scene.vmf_lightmap_opt import projected_lightmap_extents_3d
from .scene.vmf_symmetry import mirror_point_and_yaw
from .symmetry import symmetric_point
from .terrain.generator import TerrainResult
from .weather_volumes import _batch_raycast_sub_bvhs

FINE_INTERIOR_LIGHTMAP_SCALE: int = 8
NORMAL_NEAR_LIGHTMAP_SCALE: int = 16
LARGE_EXTERIOR_LIGHTMAP_SCALE: int = 32
DISTANT_FOUNDATION_LIGHTMAP_SCALE: int = 64

_NON_RENDERED_BRUSH_CLASSES: frozenset[str] = frozenset(
    ("func_precipitation", "game_zone_player", "func_clip_vphysics", "func_occluder", "func_areaportal", "func_areaportalwindow")
)
_FINE_LABEL_TOKENS: tuple[str, ...] = (
    "embrasure", "scharte", "bunker", "interior", "gallery", "portal", "door", "slit", "pillbox", "alcove", "hall",
)
_DISTANT_LABEL_TOKENS: tuple[str, ...] = (
    "foundation", "skirt", "plinth", "sockel", "retaining", "stuetzmauer", "outer_wall", "bedrock", "buttress", "bastion",
)


@dataclass(frozen=True)
class BrushLightmapOptConfig:
    """Deterministic configuration for ``optimize_brush_lightmap_scales``."""

    fine_scale: int = FINE_INTERIOR_LIGHTMAP_SCALE
    near_scale: int = NORMAL_NEAR_LIGHTMAP_SCALE
    large_scale: int = LARGE_EXTERIOR_LIGHTMAP_SCALE
    distant_scale: int = DISTANT_FOUNDATION_LIGHTMAP_SCALE
    fine_max_area_hu2: float = 65536.0
    large_min_area_hu2: float = 98304.0
    distant_min_area_hu2: float = 262144.0
    distant_radius_hu: float = 1536.0
    roof_probe_max_z_hu: float = 320.0
    brush_ids: tuple[str, ...] = ()
    mirror_180: bool = False


@dataclass(frozen=True)
class BrushLightmapOptResult:
    """Deterministic outcome of ``optimize_brush_lightmap_scales``."""

    next_brushes: tuple[ConvexBrush, ...]
    brushes_evaluated: int
    brushes_modified: int
    faces_evaluated: int
    faces_updated: int
    tool_faces_skipped: int
    clamped_faces: int
    counts_by_scale: dict[int, int]
    estimated_luxels_before: int
    estimated_luxels_after: int

    @property
    def luxel_savings_pct(self) -> float:
        if self.estimated_luxels_before <= 0:
            return 0.0
        return round(
            100.0 * (self.estimated_luxels_before - self.estimated_luxels_after) / float(self.estimated_luxels_before),
            2,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "brushes_evaluated": self.brushes_evaluated,
            "brushes_modified": self.brushes_modified,
            "faces_evaluated": self.faces_evaluated,
            "faces_updated": self.faces_updated,
            "tool_faces_skipped": self.tool_faces_skipped,
            "clamped_faces": self.clamped_faces,
            "counts_by_scale": {str(k): int(v) for k, v in sorted(self.counts_by_scale.items())},
            "estimated_luxels_before": self.estimated_luxels_before,
            "estimated_luxels_after": self.estimated_luxels_after,
            "luxel_savings_pct": self.luxel_savings_pct,
        }


def _optimize_brush_lightmaps_core(
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    sub_bvhs: Sequence[TriangleBVH],
    playable_xy: Sequence[tuple[float, float]],
    config: BrushLightmapOptConfig,
    *,
    mirror_xy_fn: Any | None = None,
) -> BrushLightmapOptResult:
    cfg = config
    ent_map = brush_entities_map(brush_entities)
    target_ids: set[str] | None = {str(bid) for bid in cfg.brush_ids} if cfg.brush_ids else None
    if target_ids is not None and cfg.mirror_180 and mirror_xy_fn is not None:
        selected_centers = [b.center_xyz for b in brushes if b.brush_id in target_ids]
        for cx, cy, cz in selected_centers:
            mx, my = mirror_xy_fn(cx, cy)
            for cand_b in brushes:
                if cand_b.brush_id in target_ids:
                    continue
                bx, by, bz = cand_b.center_xyz
                if math.hypot(bx - mx, by - my) <= 64.0 and abs(bz - cz) <= 64.0:
                    target_ids.add(cand_b.brush_id)

    eval_entries: list[tuple[int, ConvexBrush, Any, tuple[float, float, float], float]] = []
    for b_idx, br in enumerate(brushes):
        if target_ids is not None and br.brush_id not in target_ids:
            continue
        ent_rec = ent_map.get(br.brush_entity_id) if br.brush_entity_id else None
        if ent_rec is not None and ent_rec.classname.strip().lower() in _NON_RENDERED_BRUSH_CLASSES:
            continue
        if effective_brush_physics_class(br, ent_map) == "nonsolid":
            continue
        geom = br.geometry()
        for rec in geom.faces:
            spec = br.faces[rec.face_index]
            if is_tool_material(spec.material):
                continue
            fc = rec.vertices.mean(axis=0)
            n = rec.normal
            probe = (float(fc[0] + n[0] * 12.0), float(fc[1] + n[1] * 12.0), float(fc[2] + n[2] * 12.0))
            eval_entries.append((b_idx, br, rec, probe, float(rec.area_hu2)))

    n_vis = len(eval_entries)
    is_roofed = np.zeros((n_vis,), dtype=bool)
    is_tight = np.zeros((n_vis,), dtype=bool)
    if n_vis > 0 and sub_bvhs:
        orig_arr = np.array([e[3] for e in eval_entries], dtype=np.float32)
        up_dir = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (n_vis, 1))
        t_up, _, _ = _batch_raycast_sub_bvhs(sub_bvhs, orig_arr, up_dir, float(cfg.roof_probe_max_z_hu))
        is_roofed = np.isfinite(t_up) & (t_up >= 4.0) & (t_up <= float(cfg.roof_probe_max_z_hu))

        norm_dir = np.array([e[2].normal for e in eval_entries], dtype=np.float32)
        t_opp, _, _ = _batch_raycast_sub_bvhs(sub_bvhs, orig_arr, norm_dir, 256.0)
        is_tight = np.isfinite(t_opp) & (t_opp >= 8.0) & (t_opp <= 256.0)

    face_updates_by_brush: dict[int, dict[int, int]] = {}
    scale_counts: dict[int, int] = {}
    lux_before_total, lux_after_total, clamped_cnt, faces_updated = 0, 0, 0, 0

    for i, (b_idx, br, rec, probe, area) in enumerate(eval_entries):
        spec = br.faces[rec.face_index]
        assert spec.uaxis is not None and spec.vaxis is not None
        tag_text = f"{br.label} {br.group_id}".lower()
        roofed_i = bool(is_roofed[i])
        tight_i = bool(is_tight[i])
        min_play_d = min((math.hypot(probe[0] - px, probe[1] - py) for px, py in playable_xy), default=0.0)
        is_fine_tag = any(tok in tag_text for tok in _FINE_LABEL_TOKENS)
        is_dist_tag = any(tok in tag_text for tok in _DISTANT_LABEL_TOKENS)

        if area <= float(cfg.fine_max_area_hu2) and (
            is_fine_tag
            or (roofed_i and (area <= 49152.0 or tight_i))
            or (tight_i and area <= 16384.0)
        ):
            req_lm = int(cfg.fine_scale)
        elif not roofed_i and (
            (is_dist_tag and area >= 65536.0)
            or area >= 524288.0
            or (area >= float(cfg.distant_min_area_hu2) and min_play_d >= float(cfg.distant_radius_hu))
        ):
            req_lm = int(cfg.distant_scale)
        elif not roofed_i and (
            area >= float(cfg.large_min_area_hu2)
            or is_dist_tag
            or (min_play_d >= float(cfg.distant_radius_hu) and area >= 32768.0)
        ):
            req_lm = int(cfg.large_scale)
        else:
            req_lm = int(cfg.near_scale)

        safe_lm = compute_safe_face_lightmap_scale(rec.vertices, replace(spec, lightmap_scale=req_lm))
        if safe_lm != req_lm:
            clamped_cnt += 1
        lu0, lv0 = projected_lightmap_extents_3d(rec.vertices, spec.uaxis[:3], spec.vaxis[:3], int(spec.lightmap_scale))
        lu1, lv1 = projected_lightmap_extents_3d(rec.vertices, spec.uaxis[:3], spec.vaxis[:3], safe_lm)
        lux_before_total += (lu0 + 1) * (lv0 + 1)
        lux_after_total += (lu1 + 1) * (lv1 + 1)
        scale_counts[safe_lm] = scale_counts.get(safe_lm, 0) + 1
        if safe_lm != int(spec.lightmap_scale):
            face_updates_by_brush.setdefault(b_idx, {})[rec.face_index] = safe_lm
            faces_updated += 1

    tool_skipped = 0
    brushes_evaluated = 0
    next_brushes: list[ConvexBrush] = []
    for b_idx, br in enumerate(brushes):
        if target_ids is None or br.brush_id in target_ids:
            brushes_evaluated += 1
            tool_skipped += sum(1 for f in br.faces if is_tool_material(f.material))
        upd = face_updates_by_brush.get(b_idx)
        if upd:
            new_faces = tuple(replace(f, lightmap_scale=upd[fi]) if fi in upd else f for fi, f in enumerate(br.faces))
            next_brushes.append(replace(br, faces=new_faces))
        else:
            next_brushes.append(br)

    return BrushLightmapOptResult(
        next_brushes=tuple(next_brushes),
        brushes_evaluated=brushes_evaluated,
        brushes_modified=len(face_updates_by_brush),
        faces_evaluated=n_vis,
        faces_updated=faces_updated,
        tool_faces_skipped=tool_skipped,
        clamped_faces=clamped_cnt,
        counts_by_scale=scale_counts,
        estimated_luxels_before=lux_before_total,
        estimated_luxels_after=lux_after_total,
    )


def optimize_brush_lightmap_scales_for_vmf(
    backend: Any,
    doc: VmfOverlayDocument,
    config: BrushLightmapOptConfig | None = None,
    *,
    mirror_axis: Any | None = None,
) -> tuple[VmfOverlayDocument, BrushLightmapOptResult]:
    """Adaptively assign ``lightmapscale`` (8/16/32/64) to visible ``ConvexBrush`` faces in *doc*."""
    cfg = config or BrushLightmapOptConfig()
    b = backend.surface.bounds
    sub_bvhs, _, _, _ = _build_vmf_scene_bvhs(backend, doc)
    playable_xy = [
        (float(o.origin[0]), float(o.origin[1]))
        for o in backend.objects.active_objects()
        if o.kind in ("commander", "spawn", "building", "cap_point", "resource")
    ]
    eff_axis = mirror_axis if mirror_axis is not None else getattr(backend, "mirror_axis", None)
    mirror_fn = None
    if cfg.mirror_180:
        if eff_axis is not None:
            mirror_fn = lambda x, y: mirror_point_and_yaw(x, y, 0.0, eff_axis)[:2]
        else:
            cx, cy = 0.5 * (float(b.min_x) + float(b.max_x)), 0.5 * (float(b.min_y) + float(b.max_y))
            mirror_fn = lambda x, y: (2.0 * cx - x, 2.0 * cy - y)
    res = _optimize_brush_lightmaps_core(doc.convex_brushes, doc.brush_entities, sub_bvhs, playable_xy, cfg, mirror_xy_fn=mirror_fn)
    return doc.with_convex_brushes(res.next_brushes), res


def optimize_brush_lightmap_scales_for_procedural(
    state: ProjectState,
    terrain: TerrainResult | None,
    config: BrushLightmapOptConfig | None = None,
) -> tuple[ProjectState, BrushLightmapOptResult]:
    """Adaptively assign ``lightmapscale`` (8/16/32/64) to visible ``ConvexBrush`` faces in *state*."""
    cfg = config or BrushLightmapOptConfig()
    sub_bvhs, _, _, _ = _build_procedural_scene_bvhs(state, terrain)
    playable_xy = [(float(b.x), float(b.y)) for b in state.bases] + [(float(r.x), float(r.y)) for r in state.resources]
    mirror_fn = (
        (lambda x, y: (pt.x, pt.y) if (pt := symmetric_point(Point2D(x, y), SymmetryMode.POINT_180)) is not None else (-x, -y))
        if (cfg.mirror_180 or state.symmetry_mode is SymmetryMode.POINT_180)
        else None
    )
    res = _optimize_brush_lightmaps_core(state.convex_brushes, state.brush_entities, sub_bvhs, playable_xy, cfg, mirror_xy_fn=mirror_fn)
    return replace(state, convex_brushes=res.next_brushes), res


__all__ = [
    "BrushLightmapOptConfig",
    "BrushLightmapOptResult",
    "DISTANT_FOUNDATION_LIGHTMAP_SCALE",
    "FINE_INTERIOR_LIGHTMAP_SCALE",
    "LARGE_EXTERIOR_LIGHTMAP_SCALE",
    "NORMAL_NEAR_LIGHTMAP_SCALE",
    "optimize_brush_lightmap_scales_for_procedural",
    "optimize_brush_lightmap_scales_for_vmf",
]
