"""Pure-core parametric Arch, Tunnel, Pipe, Silo & Spiral-Ramp ``ConvexBrush`` generator (Etappe 4c.4).

Constructs mathematically watertight ``f64`` convex ring/vault segments (identical under
both ``native`` and ``python`` backends):
- **Zero overlap & zero gaps:** adjacent segments share exact mathematical radial miter
  planes with opposite outward normals, verified by :class:`core.convex_brush.ConvexBrush`
  invariants (``volume > 0``, radial chord thickness ``>= 1.0 HU``).
- **Seamless continuous UV phase:** propagates Valve-220 ``uaxis``/``vaxis`` continuously
  around both inner and outer curved faces segment-to-segment via
  :func:`core.convex_brush_edit.wrap_brush_face_uv`.
- **VVIS protection by default:** ``tie_to_func_detail=True`` groups all segments into one
  ``func_detail`` :class:`BrushEntityRecord` so diagonal arch facets never shatter VVIS.
- Supports ``axis="Z"`` (silos, round towers, spiral ramps with ``step_rise_hu``) and
  ``axis="X"`` / ``axis="Y"`` (avalanche tunnels, bridge arches, industrial pipes).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Literal, Sequence

import numpy as np

from .brush_entities import BrushEntityRecord, next_brush_entity_id
from .convex_brush import BrushTargetClass, ConvexBrush, next_convex_brush_id
from .convex_brush_commands import ReplaceConvexBrushes
from .convex_brush_edit import wrap_brush_face_uv
from .convex_brush_uv import (
    DEFAULT_BRUSH_MATERIAL,
    DEFAULT_LIGHTMAP_SCALE,
    DEFAULT_UV_SCALE,
    TOOL_NODRAW,
    BrushFaceSpec,
    default_valve220_axes,
    is_tool_material,
    normalize_brush_material,
)
from .project_state import ProjectState
from .scene.overlay import VmfOverlayDocument

ArchAxis = Literal["X", "Y", "Z"]

MIN_ARCH_SEGMENTS: int = 3
MAX_ARCH_SEGMENTS: int = 32
MIN_ARCH_ARC_DEG: float = 15.0
MAX_ARCH_ARC_DEG: float = 360.0
MIN_ARCH_THICKNESS_HU: float = 1.0
MIN_ARCH_LENGTH_HU: float = 2.0
MIN_ARCH_INNER_RADIUS_HU: float = 4.0


class ConvexBrushArchError(ValueError):
    """Structured domain validation error for parametric arch/tunnel/silo generation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)


@dataclass(frozen=True)
class ArchBrushSpec:
    """Declarative parameters for a segmented arch, tunnel vault, pipe, silo, or spiral ramp."""

    center_hu: tuple[float, float, float]
    axis: ArchAxis = "Y"
    outer_radius_hu: float = 256.0
    wall_thickness_hu: float = 32.0
    length_hu: float = 512.0
    arc_deg: float = 180.0
    start_angle_deg: float = 0.0
    segments: int = 8
    step_rise_hu: float = 0.0
    material: str = DEFAULT_BRUSH_MATERIAL
    auto_nodraw_caps: bool = True
    tie_to_func_detail: bool = True
    u_scale: float = DEFAULT_UV_SCALE
    v_scale: float = DEFAULT_UV_SCALE
    lightmap_scale: int = DEFAULT_LIGHTMAP_SCALE
    label_prefix: str = "arch"

    def normalized(self) -> "ArchBrushSpec":
        if len(self.center_hu) != 3:
            raise ConvexBrushArchError("INVALID_CENTER", "center_hu must be [x, y, z].")
        center = (float(self.center_hu[0]), float(self.center_hu[1]), float(self.center_hu[2]))
        if not all(math.isfinite(c) for c in center):
            raise ConvexBrushArchError("INVALID_CENTER", "center_hu contains non-finite coordinates.")

        ax = str(self.axis or "Y").strip().upper()
        if ax not in ("X", "Y", "Z"):
            raise ConvexBrushArchError("INVALID_AXIS", f"axis must be 'X', 'Y', or 'Z', got {self.axis!r}.")

        r_out = float(self.outer_radius_hu)
        thick = float(self.wall_thickness_hu)
        length = float(self.length_hu)
        arc = float(self.arc_deg)
        start = float(self.start_angle_deg)
        rise = float(self.step_rise_hu)
        us = float(self.u_scale)
        vs = float(self.v_scale)
        if not all(math.isfinite(v) for v in (r_out, thick, length, arc, start, rise, us, vs)):
            raise ConvexBrushArchError("INVALID_PARAMS", "Numeric arch parameters must be finite.")

        segs = int(self.segments)
        if segs < MIN_ARCH_SEGMENTS or segs > MAX_ARCH_SEGMENTS:
            raise ConvexBrushArchError(
                "INVALID_SEGMENTS",
                f"segments must be in [{MIN_ARCH_SEGMENTS}, {MAX_ARCH_SEGMENTS}], got {segs}.",
            )
        if arc < MIN_ARCH_ARC_DEG - 1e-6 or arc > MAX_ARCH_ARC_DEG + 1e-6:
            raise ConvexBrushArchError(
                "INVALID_ARC",
                f"arc_deg must be in [{MIN_ARCH_ARC_DEG}, {MAX_ARCH_ARC_DEG}], got {arc}.",
            )
        arc = max(MIN_ARCH_ARC_DEG, min(MAX_ARCH_ARC_DEG, arc))
        if length < MIN_ARCH_LENGTH_HU:
            raise ConvexBrushArchError("INVALID_LENGTH", f"length_hu must be >= {MIN_ARCH_LENGTH_HU} HU.")
        if thick < MIN_ARCH_THICKNESS_HU:
            raise ConvexBrushArchError("INVALID_THICKNESS", f"wall_thickness_hu must be >= {MIN_ARCH_THICKNESS_HU} HU.")
        r_in = r_out - thick
        if r_in < MIN_ARCH_INNER_RADIUS_HU:
            raise ConvexBrushArchError(
                "INVALID_RADIUS",
                f"inner radius (outer_radius - wall_thickness = {r_in:.2f} HU) must be >= {MIN_ARCH_INNER_RADIUS_HU} HU.",
            )

        # Ensure radial chord thickness between inner and outer chord planes stays >= 1.0 HU
        dtheta = math.radians(arc) / segs
        chord_thick = thick * math.cos(0.5 * dtheta)
        if chord_thick < MIN_ARCH_THICKNESS_HU:
            raise ConvexBrushArchError(
                "THIN_SEGMENT_CHORD",
                f"Radial chord thickness {chord_thick:.3f} HU < {MIN_ARCH_THICKNESS_HU} HU; increase wall_thickness_hu or segments.",
            )

        mat = normalize_brush_material(self.material or DEFAULT_BRUSH_MATERIAL)
        lbl = str(self.label_prefix or "arch").strip()[:32] or "arch"
        return ArchBrushSpec(
            center_hu=(round(center[0], 4), round(center[1], 4), round(center[2], 4)),
            axis=ax,  # type: ignore[arg-type]
            outer_radius_hu=round(r_out, 4),
            wall_thickness_hu=round(thick, 4),
            length_hu=round(length, 4),
            arc_deg=round(arc, 4),
            start_angle_deg=round(start, 4),
            segments=segs,
            step_rise_hu=round(rise, 4),
            material=mat,
            auto_nodraw_caps=bool(self.auto_nodraw_caps),
            tie_to_func_detail=bool(self.tie_to_func_detail),
            u_scale=us,
            v_scale=vs,
            lightmap_scale=int(self.lightmap_scale),
            label_prefix=lbl,
        )


@dataclass(frozen=True)
class ArchBuildResult:
    """Result of generating a parametric arch / tunnel / pipe / silo brush assembly."""

    brush_ids: tuple[str, ...]
    brush_entity_id: str | None
    brushes: tuple[ConvexBrush, ...]
    axis: ArchAxis
    segments: int
    inner_radius_hu: float
    outer_radius_hu: float
    arc_deg: float
    total_volume_hu3: float
    next_brushes: tuple[ConvexBrush, ...] = ()
    next_brush_entities: tuple[BrushEntityRecord, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "brush_ids": list(self.brush_ids),
            "brush_entity_id": self.brush_entity_id,
            "axis": self.axis,
            "segments": int(self.segments),
            "inner_radius_hu": round(self.inner_radius_hu, 3),
            "outer_radius_hu": round(self.outer_radius_hu, 3),
            "arc_deg": round(self.arc_deg, 3),
            "total_volume_hu3": round(self.total_volume_hu3, 2),
        }


def _arch_basis_vectors(axis: ArchAxis) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(e0, e1, a_hat)`` orthonormal frame for *axis*.

    - ``Z`` (silo/tower/spiral ramp): ``e0=+X``, ``e1=+Y``, ``a_hat=+Z``
    - ``Y`` (N-S tunnel/vault):       ``e0=+X``, ``e1=+Z`` (90°=crown!), ``a_hat=+Y``
    - ``X`` (E-W tunnel/vault):       ``e0=+Y``, ``e1=+Z`` (90°=crown!), ``a_hat=+X``
    """
    if axis == "Z":
        return (
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
        )
    if axis == "Y":
        return (
            np.array([1.0, 0.0, 0.0], dtype=np.float64),
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            np.array([0.0, 1.0, 0.0], dtype=np.float64),
        )
    return (
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )


def _build_plane_face(
    normal_arr: np.ndarray,
    point_on_plane: np.ndarray,
    material: str,
    *,
    u_vec: np.ndarray | None = None,
    v_vec: np.ndarray | None = None,
    anchor_pt: np.ndarray | None = None,
    u_scale: float = DEFAULT_UV_SCALE,
    v_scale: float = DEFAULT_UV_SCALE,
    lightmap_scale: int = DEFAULT_LIGHTMAP_SCALE,
) -> BrushFaceSpec:
    n_len = float(np.linalg.norm(normal_arr))
    n = normal_arr / n_len
    n_tup = (float(n[0]), float(n[1]), float(n[2]))
    dist = float(np.dot(n, point_on_plane))
    if u_vec is not None and v_vec is not None:
        uu = u_vec / float(np.linalg.norm(u_vec))
        vv = v_vec / float(np.linalg.norm(v_vec))
        u_off = -float(np.dot(anchor_pt, uu)) / float(u_scale) if anchor_pt is not None else 0.0
        v_off = -float(np.dot(anchor_pt, vv)) / float(v_scale) if anchor_pt is not None else 0.0
        ua = (float(uu[0]), float(uu[1]), float(uu[2]), u_off)
        va = (float(vv[0]), float(vv[1]), float(vv[2]), v_off)
    else:
        ua, va = default_valve220_axes(n_tup, mode="face")
    return BrushFaceSpec(
        normal=n_tup,
        dist=dist,
        material=material,
        uaxis=ua,
        vaxis=va,
        u_scale=u_scale,
        v_scale=v_scale,
        lightmap_scale=lightmap_scale,
    )


def generate_arch_brushes(
    spec: ArchBrushSpec,
    *,
    existing_brushes: Sequence[ConvexBrush] = (),
    existing_brush_entities: Sequence[BrushEntityRecord] = (),
    group_id: str = "",
) -> ArchBuildResult:
    """Generate zero-overlap, gap-free, UV-continuous ``ConvexBrush`` segments for *spec*."""
    cfg = spec.normalized()
    e0, e1, a_hat = _arch_basis_vectors(cfg.axis)
    center = np.array(cfg.center_hu, dtype=np.float64)
    r_out = float(cfg.outer_radius_hu)
    r_in = r_out - float(cfg.wall_thickness_hu)
    is_closed_ring = abs(cfg.arc_deg - 360.0) <= 1e-3
    has_step_rise = abs(cfg.step_rise_hu) > 1e-4

    theta_start = math.radians(cfg.start_angle_deg)
    dtheta = math.radians(cfg.arc_deg) / cfg.segments
    cos_half = math.cos(0.5 * dtheta)
    base_a0 = -0.5 * cfg.length_hu

    def _radial(th: float) -> np.ndarray:
        return math.cos(th) * e0 + math.sin(th) * e1

    def _tangent(th: float) -> np.ndarray:
        return -math.sin(th) * e0 + math.cos(th) * e1

    cur_brushes = list(existing_brushes)
    cur_bents = list(existing_brush_entities)
    target_cls: BrushTargetClass = "func_detail" if cfg.tie_to_func_detail else "worldspawn"

    detail_ent_id: str | None = None
    if cfg.tie_to_func_detail:
        detail_ent_id = next_brush_entity_id(cur_bents)
        cur_bents.append(BrushEntityRecord(brush_entity_id=detail_ent_id, classname="func_detail"))

    created: list[ConvexBrush] = []
    prev_outer_face: BrushFaceSpec | None = None
    prev_inner_face: BrushFaceSpec | None = None
    total_vol = 0.0
    mat_is_tool = is_tool_material(cfg.material)

    for seg_i in range(cfg.segments):
        th0 = theta_start + seg_i * dtheta
        th1 = theta_start + (seg_i + 1) * dtheta
        th_mid = 0.5 * (th0 + th1)

        r0 = _radial(th0)
        r1 = _radial(th1)
        r_mid = _radial(th_mid)
        t0 = _tangent(th0)
        t1 = _tangent(th1)
        t_mid = _tangent(th_mid)

        a_lo = base_a0 + seg_i * cfg.step_rise_hu
        a_hi = a_lo + cfg.length_hu
        p_out0_lo = center + r0 * r_out + a_hat * a_lo
        p_out0_hi = center + r0 * r_out + a_hat * a_hi
        p_in0_lo = center + r0 * r_in + a_hat * a_lo
        p_in0_hi = center + r0 * r_in + a_hat * a_hi

        # Outer & inner curved faces with continuous Valve-220 UV wrapping around the arc
        raw_outer = _build_plane_face(
            r_mid,
            center + r_mid * (r_out * cos_half),
            cfg.material,
            u_vec=t_mid,
            v_vec=-a_hat,
            anchor_pt=p_out0_lo,
            u_scale=cfg.u_scale,
            v_scale=cfg.v_scale,
            lightmap_scale=cfg.lightmap_scale,
        )
        raw_inner = _build_plane_face(
            -r_mid,
            center + r_mid * (r_in * cos_half),
            cfg.material,
            u_vec=t_mid,
            v_vec=-a_hat,
            anchor_pt=p_in0_lo,
            u_scale=cfg.u_scale,
            v_scale=cfg.v_scale,
            lightmap_scale=cfg.lightmap_scale,
        )
        if prev_outer_face is not None and prev_inner_face is not None:
            outer_face = wrap_brush_face_uv(
                prev_outer_face,
                raw_outer,
                mode="edge_wrap",
                shared_edge_points=(p_out0_lo.tolist(), p_out0_hi.tolist()),
            )
            inner_face = wrap_brush_face_uv(
                prev_inner_face,
                raw_inner,
                mode="edge_wrap",
                shared_edge_points=(p_in0_lo.tolist(), p_in0_hi.tolist()),
            )
        else:
            outer_face = raw_outer
            inner_face = raw_inner

        # Hidden internal miter joints receive tools/toolsnodraw when auto_nodraw_caps=True & non-stepped
        start_is_internal = (is_closed_ring or seg_i > 0) and not has_step_rise
        end_is_internal = (is_closed_ring or seg_i < cfg.segments - 1) and not has_step_rise
        start_mat = TOOL_NODRAW if (cfg.auto_nodraw_caps and start_is_internal and not mat_is_tool) else cfg.material
        end_mat = TOOL_NODRAW if (cfg.auto_nodraw_caps and end_is_internal and not mat_is_tool) else cfg.material

        # Exact shared radial miter planes (n_start = -t0 through center; n_end = +t1 through center)
        miter_start_face = _build_plane_face(
            -t0,
            center + r0 * r_in,
            start_mat,
            u_scale=cfg.u_scale,
            v_scale=cfg.v_scale,
            lightmap_scale=cfg.lightmap_scale,
        )
        miter_end_face = _build_plane_face(
            t1,
            center + r1 * r_in,
            end_mat,
            u_scale=cfg.u_scale,
            v_scale=cfg.v_scale,
            lightmap_scale=cfg.lightmap_scale,
        )

        # Axial front/back cap planes
        cap_hi_face = _build_plane_face(
            a_hat,
            center + a_hat * a_hi,
            cfg.material,
            u_scale=cfg.u_scale,
            v_scale=cfg.v_scale,
            lightmap_scale=cfg.lightmap_scale,
        )
        cap_lo_face = _build_plane_face(
            -a_hat,
            center + a_hat * a_lo,
            cfg.material,
            u_scale=cfg.u_scale,
            v_scale=cfg.v_scale,
            lightmap_scale=cfg.lightmap_scale,
        )

        bid = next_convex_brush_id(cur_brushes)
        brush = ConvexBrush(
            brush_id=bid,
            faces=(outer_face, inner_face, miter_start_face, miter_end_face, cap_hi_face, cap_lo_face),
            target_class=target_cls,
            label=f"{cfg.label_prefix}_{seg_i:02d}",
            group_id=group_id or f"{cfg.label_prefix}_grp",
            auto_nodraw_hidden=False,
            brush_entity_id=detail_ent_id or "",
        )
        # Validate closed manifold & positive volume immediately (3a invariant check!)
        geom = brush.geometry()
        if geom.volume_hu3 <= 1e-3:
            raise ConvexBrushArchError(
                "DEGENERATE_SEGMENT",
                f"Arch segment {seg_i} produced non-positive volume ({geom.volume_hu3:g} HU^3).",
            )
        total_vol += float(geom.volume_hu3)
        cur_brushes.append(brush)
        created.append(brush)
        prev_outer_face = outer_face
        prev_inner_face = inner_face

    return ArchBuildResult(
        brush_ids=tuple(b.brush_id for b in created),
        brush_entity_id=detail_ent_id,
        brushes=tuple(created),
        axis=cfg.axis,
        segments=cfg.segments,
        inner_radius_hu=round(r_in, 4),
        outer_radius_hu=round(r_out, 4),
        arc_deg=cfg.arc_deg,
        total_volume_hu3=total_vol,
        next_brushes=tuple(cur_brushes),
        next_brush_entities=tuple(cur_bents),
    )


def create_arch_brushes_for_vmf(
    doc: VmfOverlayDocument,
    spec: ArchBrushSpec,
    *,
    group_id: str = "",
) -> tuple[VmfOverlayDocument, ArchBuildResult]:
    """Generate a parametric arch/tunnel/pipe/silo on a :class:`VmfOverlayDocument` (1 atomic Undo)."""
    res = generate_arch_brushes(
        spec,
        existing_brushes=doc.convex_brushes,
        existing_brush_entities=doc.brush_entities,
        group_id=group_id,
    )
    return doc.with_brushes_and_entities(res.next_brushes, res.next_brush_entities), res


def create_arch_brushes_for_procedural(
    state: ProjectState,
    spec: ArchBrushSpec,
    *,
    group_id: str = "",
) -> tuple[ReplaceConvexBrushes, ProjectState, ArchBuildResult]:
    """Generate a parametric arch/tunnel/pipe/silo on a procedural :class:`ProjectState` (1 atomic Undo)."""
    res = generate_arch_brushes(
        spec,
        existing_brushes=state.convex_brushes,
        existing_brush_entities=state.brush_entities,
        group_id=group_id,
    )
    cmd = ReplaceConvexBrushes(res.next_brushes, res.next_brush_entities)
    return cmd, cmd.apply(state), res


__all__ = [
    "ArchAxis",
    "ArchBrushSpec",
    "ArchBuildResult",
    "ConvexBrushArchError",
    "MAX_ARCH_ARC_DEG",
    "MAX_ARCH_SEGMENTS",
    "MIN_ARCH_ARC_DEG",
    "MIN_ARCH_INNER_RADIUS_HU",
    "MIN_ARCH_LENGTH_HU",
    "MIN_ARCH_SEGMENTS",
    "MIN_ARCH_THICKNESS_HU",
    "create_arch_brushes_for_procedural",
    "create_arch_brushes_for_vmf",
    "generate_arch_brushes",
]
