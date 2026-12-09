"""Pure-core adaptive ``lightmapscale`` optimization for VMF displacements with VBSP 126-luxel guard (VMF 5b).

Mirrors the v2.2.0 procedural adaptive lightmapscale heuristic (``playable = 16``,
``steep_cliff = 32``, ``outer_rim_mountain / deep_seabed = 64``) plus the Source 2013
VBSP hard 126-luxel limit clamp (``MAX_DISP_LIGHTMAP_DIM_WITHOUT_BORDER = 126``, kept
safely ``<= 124`` luxels per UV axis via power-of-two step-up) as non-destructive
``side_id`` overrides in ``*.mapire.json``.

Pure Python + NumPy only — zero Qt, ``srctools``, or ``source.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import numpy as np

if TYPE_CHECKING:
    from .overlay import VmfOverlayDocument
    from .vmf_backend import VmfOverlaySceneBackend

DisplacementZoneKind = Literal["playable", "steep_cliff", "outer_rim_mountain", "deep_seabed"]

PLAYABLE_LIGHTMAP_SCALE: int = 16
STEEP_CLIFF_LIGHTMAP_SCALE: int = 32
OUTER_RIM_AND_SEABED_LIGHTMAP_SCALE: int = 64
# Source 2013 VBSP hard limit is 126 luxels per axis on displacements (keep 2-luxel safety margin).
VBSP_MAX_DISP_LIGHTMAP_DIM: int = 124
MIN_LIGHTMAP_SCALE: int = 4
MAX_LIGHTMAP_SCALE: int = 256


@dataclass(frozen=True)
class FaceLightmapOverride:
    """One non-destructive per-``side_id`` displacement ``lightmapscale`` override."""

    side_id: int
    lightmapscale: int
    zone: str = ""
    base_lightmapscale: int | None = None

    def __post_init__(self) -> None:
        sid = int(self.side_id)
        if sid < 0:
            raise ValueError(f"side_id must be non-negative, got {sid}")
        lm = int(self.lightmapscale)
        if lm < MIN_LIGHTMAP_SCALE or lm > MAX_LIGHTMAP_SCALE:
            raise ValueError(
                f"lightmapscale must be between {MIN_LIGHTMAP_SCALE} and {MAX_LIGHTMAP_SCALE}, got {lm}"
            )
        object.__setattr__(self, "side_id", sid)
        object.__setattr__(self, "lightmapscale", lm)
        object.__setattr__(self, "zone", str(self.zone or "").strip())
        if self.base_lightmapscale is not None:
            object.__setattr__(self, "base_lightmapscale", max(1, int(self.base_lightmapscale)))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "side_id": int(self.side_id),
            "lightmapscale": int(self.lightmapscale),
        }
        if self.zone:
            out["zone"] = self.zone
        if self.base_lightmapscale is not None:
            out["base_lightmapscale"] = int(self.base_lightmapscale)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FaceLightmapOverride":
        if not isinstance(data, Mapping):
            raise ValueError("Face lightmap override entry must be a JSON object")
        raw_base = data.get("base_lightmapscale")
        return cls(
            side_id=int(data["side_id"]),
            lightmapscale=int(data["lightmapscale"]),
            zone=str(data.get("zone") or ""),
            base_lightmapscale=int(raw_base) if raw_base is not None else None,
        )


@dataclass(frozen=True)
class DisplacementLightmapRecommendation:
    """Evaluation and recommended ``lightmapscale`` for one VMF displacement ``side_id``."""

    side_id: int
    power: int
    material: str
    zone: DisplacementZoneKind
    base_lightmapscale: int
    current_lightmapscale: int
    recommended_lightmapscale: int
    clamped_for_vbsp_limit: bool
    current_exceeds_vbsp_limit: bool
    luxels_u_before: int
    luxels_v_before: int
    luxels_u_after: int
    luxels_v_after: int
    mean_slope_deg: float
    center_xyz: tuple[float, float, float]

    @property
    def needs_change(self) -> bool:
        return self.recommended_lightmapscale != self.current_lightmapscale

    @property
    def luxels_before(self) -> int:
        return max(1, self.luxels_u_before + 1) * max(1, self.luxels_v_before + 1)

    @property
    def luxels_after(self) -> int:
        return max(1, self.luxels_u_after + 1) * max(1, self.luxels_v_after + 1)


@dataclass(frozen=True)
class VmfLightmapOptimizationPlan:
    """Complete adaptive ``lightmapscale`` optimization plan for all VMF displacements."""

    recommendations: tuple[DisplacementLightmapRecommendation, ...]
    counts_by_scale: tuple[tuple[int, int], ...]
    estimated_luxels_before: int
    estimated_luxels_after: int
    clamped_count: int
    vbsp_violations_before: int

    @property
    def total_displacements(self) -> int:
        return len(self.recommendations)

    @property
    def changed_count(self) -> int:
        return sum(1 for r in self.recommendations if r.needs_change)

    @property
    def luxel_savings_pct(self) -> float:
        if self.estimated_luxels_before <= 0:
            return 0.0
        delta = self.estimated_luxels_before - self.estimated_luxels_after
        return (100.0 * float(delta)) / float(self.estimated_luxels_before)

    def to_overrides(
        self,
        *,
        only_changed: bool = True,
        vbsp_violations_only: bool = False,
    ) -> tuple[FaceLightmapOverride, ...]:
        out: list[FaceLightmapOverride] = []
        for rec in self.recommendations:
            if vbsp_violations_only:
                if not rec.current_exceeds_vbsp_limit:
                    continue
                target_lm = rec.recommended_lightmapscale
                # When fixing VBSP violations only, preserve base scale if safe else use clamped minimum.
                if target_lm == rec.current_lightmapscale:
                    continue
            else:
                if only_changed and rec.recommended_lightmapscale == rec.base_lightmapscale:
                    continue
                target_lm = rec.recommended_lightmapscale
            out.append(
                FaceLightmapOverride(
                    side_id=rec.side_id,
                    lightmapscale=target_lm,
                    zone=rec.zone,
                    base_lightmapscale=rec.base_lightmapscale,
                )
            )
        out.sort(key=lambda ov: ov.side_id)
        return tuple(out)

    def format_summary(self) -> str:
        if self.total_displacements == 0:
            return "No displacements found in this VMF scene."
        scale_desc = ", ".join(f"{s}×{c}" for s, c in self.counts_by_scale)
        parts = [
            f"{self.total_displacements} disps ({self.changed_count} to update · scales {scale_desc})",
            f"luxels {self.luxel_savings_pct:+.1f}%",
        ]
        if self.vbsp_violations_before:
            parts.append(f"{self.vbsp_violations_before} >126-luxel VBSP risk(s) fixed")
        elif self.clamped_count:
            parts.append(f"{self.clamped_count} clamped for VBSP 126-luxel safety")
        return " · ".join(parts)


def _normalize_axis_3d(vec: tuple[float, float, float], fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    vx, vy, vz = float(vec[0]), float(vec[1]), float(vec[2])
    nrm = math.sqrt(vx * vx + vy * vy + vz * vz)
    if not math.isfinite(nrm) or nrm < 1e-6:
        return fallback
    return (vx / nrm, vy / nrm, vz / nrm)


def projected_lightmap_extents_3d(
    points_xyz: np.ndarray,
    uaxis_vec: tuple[float, float, float],
    vaxis_vec: tuple[float, float, float],
    lightmapscale: int,
) -> tuple[int, int]:
    """Compute VBSP-equivalent projected luxel span ``(u_span, v_span)`` for a 3D face/displacement."""
    if points_xyz.size == 0:
        return (0, 0)
    lm = max(1.0, float(lightmapscale))
    ux, uy, uz = _normalize_axis_3d(uaxis_vec, (1.0, 0.0, 0.0))
    vx, vy, vz = _normalize_axis_3d(vaxis_vec, (0.0, -1.0, 0.0))
    pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    u_proj = (pts[:, 0] * ux + pts[:, 1] * uy + pts[:, 2] * uz) / lm
    v_proj = (pts[:, 0] * vx + pts[:, 1] * vy + pts[:, 2] * vz) / lm
    u_span = int(math.ceil(float(u_proj.max())) - math.floor(float(u_proj.min())))
    v_span = int(math.ceil(float(v_proj.max())) - math.floor(float(v_proj.min())))
    return (max(0, u_span), max(0, v_span))


def ensure_vbsp_safe_lightmap_scale_3d(
    points_xyz: np.ndarray,
    uaxis_vec: tuple[float, float, float],
    vaxis_vec: tuple[float, float, float],
    requested_lightmapscale: int,
    *,
    max_lightmap_dim: int = VBSP_MAX_DISP_LIGHTMAP_DIM,
) -> tuple[int, bool]:
    """Step up ``lightmapscale`` by power-of-two multiples until both U/V axes stay ``<= max_lightmap_dim``."""
    lm = max(MIN_LIGHTMAP_SCALE, min(MAX_LIGHTMAP_SCALE, int(requested_lightmapscale)))
    limit = max(8, int(max_lightmap_dim))
    clamped = False
    while lm < MAX_LIGHTMAP_SCALE:
        su, sv = projected_lightmap_extents_3d(points_xyz, uaxis_vec, vaxis_vec, lm)
        if su <= limit and sv <= limit:
            return (lm, clamped)
        lm = min(MAX_LIGHTMAP_SCALE, lm * 2)
        clamped = True
    return (lm, clamped)


def _point_to_box_dist(px: float, py: float, x0: float, x1: float, y0: float, y1: float) -> float:
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def _segment_to_box_dist(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
) -> float:
    seg_len = math.hypot(bx - ax, by - ay)
    steps = max(1, int(math.ceil(seg_len / 256.0)))
    best = float("inf")
    for idx in range(steps + 1):
        t = idx / float(steps)
        d = _point_to_box_dist(ax + (bx - ax) * t, ay + (by - ay) * t, x0, x1, y0, y1)
        if d <= 0.0:
            return 0.0
        if d < best:
            best = d
    return best


def _patch_slope_stats(grid_xyz: np.ndarray) -> tuple[float, float]:
    """Compute ``(p25_slope_deg, mean_slope_deg)`` directly from a ``(size, size, 3)`` displacement grid."""
    if grid_xyz.ndim != 3 or grid_xyz.shape[0] < 2 or grid_xyz.shape[1] < 2:
        return (0.0, 0.0)
    du = grid_xyz[:, 1:, :] - grid_xyz[:, :-1, :]
    dv = grid_xyz[1:, :, :] - grid_xyz[:-1, :, :]
    # Quad face normals via cross product of the two grid tangent directions
    du_q = du[:-1, :, :]
    dv_q = dv[:, :-1, :]
    normals = np.cross(du_q, dv_q)
    nlen = np.linalg.norm(normals, axis=-1)
    valid = nlen > 1e-6
    if not np.any(valid):
        return (0.0, 0.0)
    nz = np.abs(normals[..., 2][valid]) / nlen[valid]
    nz = np.clip(nz, 0.0, 1.0)
    slopes = np.degrees(np.arccos(nz))
    return (float(np.percentile(slopes, 25.0)), float(np.mean(slopes)))


def plan_vmf_displacement_lightmap_optimization(
    backend: "VmfOverlaySceneBackend",
    *,
    playable_scale: int = PLAYABLE_LIGHTMAP_SCALE,
    cliff_scale: int = STEEP_CLIFF_LIGHTMAP_SCALE,
    outer_scale: int = OUTER_RIM_AND_SEABED_LIGHTMAP_SCALE,
    max_lightmap_dim: int = VBSP_MAX_DISP_LIGHTMAP_DIM,
) -> VmfLightmapOptimizationPlan:
    """Evaluate all VMF displacements and recommend adaptive VBSP-safe ``lightmapscale`` values."""
    patches = backend.base_data.displacement_patches
    mesh = backend.surface.triangle_mesh
    if not patches or mesh is None or mesh.vertex_count == 0:
        return VmfLightmapOptimizationPlan((), (), 0, 0, 0, 0)

    bounds = backend.surface.bounds
    scene_w = max(1.0, float(bounds.width_hu))
    scene_h = max(1.0, float(bounds.height_hu))
    scene_min_z = float(bounds.min_z)
    scene_max_z = float(bounds.max_z)
    z_span = max(1.0, scene_max_z - scene_min_z)
    margin_x = min(1536.0, 0.12 * scene_w)
    margin_y = min(1536.0, 0.12 * scene_h)

    # Water elevation (highest water volume top Z)
    water_vols = [v for v in backend.inspection_volumes() if v.category == "water"]
    water_level_hu: float | None = (
        float(max(v.bounds_max[2] for v in water_vols)) if water_vols else None
    )

    # Playable layout points & routes that require crisp playable_scale (16)
    playable_pts: list[tuple[float, float, float]] = []
    anchors = backend.analysis_anchors()
    for b in anchors.bases:
        playable_pts.append((float(b.x), float(b.y), max(1280.0, float(b.radius_hu) + 384.0)))
    for r in anchors.resources:
        playable_pts.append((float(r.x), float(r.y), max(640.0, float(r.radius_hu) + 256.0)))
    for c in anchors.cap_points:
        playable_pts.append((float(c.x), float(c.y), max(768.0, float(c.radius_hu) + 256.0)))
    for obj in backend.objects.active_objects():
        if obj.kind in ("commander", "spawn", "building", "cap_point", "resource", "crate"):
            rad = 960.0 if obj.kind in ("commander", "building") else 512.0
            playable_pts.append((float(obj.origin[0]), float(obj.origin[1]), rad))

    route_segments: list[tuple[float, float, float, float, float]] = []
    for route in backend.overlay.routes:
        margin = max(float(route.width_hu) * 0.5, 256.0) + 320.0
        for a, b_pt in zip(route.points, route.points[1:]):
            route_segments.append((float(a[0]), float(a[1]), float(b_pt[0]), float(b_pt[1]), margin))

    existing_ov_map = {int(ov.side_id): int(ov.lightmapscale) for ov in backend.overlay.face_lightmap_overrides}
    verts = mesh.vertices

    recommendations: list[DisplacementLightmapRecommendation] = []
    scale_counts: dict[int, int] = {}
    luxels_before_total = 0
    luxels_after_total = 0
    clamped_count = 0
    vbsp_violations_before = 0

    for patch in sorted(patches, key=lambda p: p.side_id):
        v0 = int(patch.vertex_start)
        v1 = v0 + int(patch.vertex_count)
        if v0 < 0 or v1 > verts.shape[0]:
            continue
        p_verts = verts[v0:v1]
        grid_xyz = p_verts.reshape(patch.size, patch.size, 3)

        x0, x1 = float(p_verts[:, 0].min()), float(p_verts[:, 0].max())
        y0, y1 = float(p_verts[:, 1].min()), float(p_verts[:, 1].max())
        z0, z1 = float(p_verts[:, 2].min()), float(p_verts[:, 2].max())
        cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)

        touches_playable = False
        for px, py, pr in playable_pts:
            if _point_to_box_dist(px, py, x0, x1, y0, y1) <= pr:
                touches_playable = True
                break
        if not touches_playable:
            for ax, ay, bx, by, rm in route_segments:
                if _segment_to_box_dist(ax, ay, bx, by, x0, x1, y0, y1) <= rm:
                    touches_playable = True
                    break

        p25_deg, mean_deg = _patch_slope_stats(grid_xyz)
        if touches_playable:
            zone: DisplacementZoneKind = "playable"
            req_lm = int(playable_scale)
        elif water_level_hu is not None and z1 <= water_level_hu - 64.0:
            zone = "deep_seabed"
            req_lm = int(outer_scale)
        else:
            is_perimeter = (
                x0 <= bounds.min_x + margin_x
                or x1 >= bounds.max_x - margin_x
                or y0 <= bounds.min_y + margin_y
                or y1 >= bounds.max_y - margin_y
            )
            tile_min_norm = (z0 - scene_min_z) / z_span
            tile_mean_norm = (float(p_verts[:, 2].mean()) - scene_min_z) / z_span
            if is_perimeter and (
                p25_deg >= 18.0
                or mean_deg >= 22.0
                or (z_span >= 256.0 and tile_min_norm >= 0.45 and tile_mean_norm >= 0.55)
            ):
                zone = "outer_rim_mountain"
                req_lm = int(outer_scale)
            elif p25_deg >= 26.0 and mean_deg >= 30.0:
                zone = "steep_cliff"
                req_lm = int(cliff_scale)
            else:
                zone = "playable"
                req_lm = int(playable_scale)

        base_lm = max(MIN_LIGHTMAP_SCALE, int(patch.lightmapscale))
        curr_lm = existing_ov_map.get(patch.side_id, base_lm)

        # Evaluate both current & recommended extents across all patch vertices (covers base corners + relief)
        lu_before, lv_before = projected_lightmap_extents_3d(p_verts, patch.uaxis_vec, patch.vaxis_vec, curr_lm)
        curr_exceeds = lu_before > int(max_lightmap_dim) or lv_before > int(max_lightmap_dim)
        if curr_exceeds:
            vbsp_violations_before += 1

        safe_lm, was_clamped = ensure_vbsp_safe_lightmap_scale_3d(
            p_verts,
            patch.uaxis_vec,
            patch.vaxis_vec,
            req_lm,
            max_lightmap_dim=max_lightmap_dim,
        )
        if was_clamped:
            clamped_count += 1
        lu_after, lv_after = projected_lightmap_extents_3d(p_verts, patch.uaxis_vec, patch.vaxis_vec, safe_lm)

        rec = DisplacementLightmapRecommendation(
            side_id=patch.side_id,
            power=patch.power,
            material=patch.material_name,
            zone=zone,
            base_lightmapscale=base_lm,
            current_lightmapscale=curr_lm,
            recommended_lightmapscale=safe_lm,
            clamped_for_vbsp_limit=was_clamped,
            current_exceeds_vbsp_limit=curr_exceeds,
            luxels_u_before=lu_before,
            luxels_v_before=lv_before,
            luxels_u_after=lu_after,
            luxels_v_after=lv_after,
            mean_slope_deg=mean_deg,
            center_xyz=(cx, cy, cz),
        )
        recommendations.append(rec)
        scale_counts[safe_lm] = scale_counts.get(safe_lm, 0) + 1
        luxels_before_total += rec.luxels_before
        luxels_after_total += rec.luxels_after

    return VmfLightmapOptimizationPlan(
        recommendations=tuple(recommendations),
        counts_by_scale=tuple(sorted(scale_counts.items())),
        estimated_luxels_before=luxels_before_total,
        estimated_luxels_after=luxels_after_total,
        clamped_count=clamped_count,
        vbsp_violations_before=vbsp_violations_before,
    )


def apply_lightmap_overrides_to_overlay(
    overlay: "VmfOverlayDocument",
    overrides: Sequence[FaceLightmapOverride],
    *,
    replace_existing: bool = False,
) -> "VmfOverlayDocument":
    """Merge or replace per-``side_id`` lightmapscale overrides into ``overlay`` (1 Undo)."""
    by_sid: dict[int, FaceLightmapOverride] = (
        {} if replace_existing else {ov.side_id: ov for ov in overlay.face_lightmap_overrides}
    )
    for ov in overrides:
        if ov.base_lightmapscale is not None and ov.lightmapscale == ov.base_lightmapscale:
            by_sid.pop(ov.side_id, None)
        else:
            by_sid[ov.side_id] = ov
    ordered = tuple(by_sid[sid] for sid in sorted(by_sid.keys()))
    return overlay.with_face_lightmap_overrides(ordered)


def clear_lightmap_overrides(overlay: "VmfOverlayDocument") -> "VmfOverlayDocument":
    """Clear all non-destructive displacement ``lightmapscale`` overrides."""
    if not overlay.face_lightmap_overrides:
        return overlay
    return overlay.with_face_lightmap_overrides(())


__all__ = [
    "DisplacementLightmapRecommendation",
    "DisplacementZoneKind",
    "FaceLightmapOverride",
    "MAX_LIGHTMAP_SCALE",
    "MIN_LIGHTMAP_SCALE",
    "OUTER_RIM_AND_SEABED_LIGHTMAP_SCALE",
    "PLAYABLE_LIGHTMAP_SCALE",
    "STEEP_CLIFF_LIGHTMAP_SCALE",
    "VBSP_MAX_DISP_LIGHTMAP_DIM",
    "VmfLightmapOptimizationPlan",
    "apply_lightmap_overrides_to_overlay",
    "clear_lightmap_overrides",
    "ensure_vbsp_safe_lightmap_scale_3d",
    "plan_vmf_displacement_lightmap_optimization",
    "projected_lightmap_extents_3d",
]
