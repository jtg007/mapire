"""Pure-core mathematically safe CSG operations for :class:`ConvexBrush` (Etappe 3B.1).

Provides leak-free, sliver-free replacements for Hammer's fragile CSG tools:
- :func:`clip_convex_brush`: exact 3D plane clip (``front`` / ``back`` / ``both``) with
  outside no-op handling and ``< 1.0 HU`` sliver rejection.
- :func:`hollow_convex_brush`: zero-overlap hollowing for boxes (exact 6 butt-jointed slabs)
  and arbitrary convex solids (exact sequential half-space shell peeling, 0 overlapping corners).
- :func:`punch_brush_opening`: splinter-free rectangular Door / Embrasure / Hangar Gate stamp
  decomposing a flat wall into at most 3 (door/gate) or 4 (window/embrasure) orthogonal boxes
  with bit-identical Valve-220 world UV phase across seams.
- :func:`resolve_convex_brushes_obstacles_xy`: exact 3D horizontal-slab convex wall collision
  for :class:`PlaytestWorld` so vehicles/infantry drive under lintels/roofs and up ramps while
  being cleanly blocked by solid walls.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from .convex_brush import (
    CONVEX_BRUSH_MIN_FACE_AREA_HU2,
    CONVEX_BRUSH_MIN_THICKNESS_HU,
    CONVEX_BRUSH_MIN_VOLUME_HU3,
    ConvexBrush,
    _normalize3_arr,
    _polygon_area_3d,
    _reconstruct_faces_native_f64,
    _reconstruct_faces_python_f64,
    next_convex_brush_id,
)
from .convex_brush_edit import (
    BrushEditError,
    resolve_brush_face_index,
    wrap_brush_face_uv,
)
from .convex_brush_uv import (
    TOOL_NODRAW,
    BrushFaceSpec,
    default_valve220_axes,
    is_tool_material,
    normalize_brush_material,
)
from .convex_hull_3d import resolve_convex_brushes_obstacles_xy

ClipKeepMode = Literal["front", "back", "both"]


@dataclass(frozen=True)
class OpeningPreset:
    """Named Empires architectural opening preset for :func:`punch_brush_opening`."""

    preset_id: str
    label: str
    width_hu: float
    height_hu: float
    sill_offset_hu: float = 0.0


OPENING_PRESETS: tuple[OpeningPreset, ...] = (
    OpeningPreset("infantry_door", "Infantry Door (64×112)", 64.0, 112.0, 0.0),
    OpeningPreset("double_door", "Double Door (128×128)", 128.0, 128.0, 0.0),
    OpeningPreset("bunker_embrasure", "Bunker Embrasure (160×48 @ Sill 56)", 160.0, 48.0, 56.0),
    OpeningPreset("hangar_gate", "Heavy Tank Hangar Gate (320×224)", 320.0, 224.0, 0.0),
)

_OPENING_PRESET_MAP: dict[str, OpeningPreset] = {p.preset_id: p for p in OPENING_PRESETS}
_OPENING_PRESET_ALIASES: dict[str, str] = {
    "door": "infantry_door",
    "single_door": "infantry_door",
    "double": "double_door",
    "embrasure": "bunker_embrasure",
    "window": "bunker_embrasure",
    "bunker_window": "bunker_embrasure",
    "gate": "hangar_gate",
    "tank_gate": "hangar_gate",
    "heavy_tank_hangar_gate": "hangar_gate",
    "heavy_hangar_gate": "hangar_gate",
}


def get_opening_preset(preset_id: str) -> OpeningPreset:
    key = str(preset_id or "").strip().lower().replace("-", "_").replace(" ", "_")
    canon = _OPENING_PRESET_ALIASES.get(key, key)
    preset = _OPENING_PRESET_MAP.get(canon)
    if preset is None:
        raise BrushEditError(
            "UNKNOWN_OPENING_PRESET",
            f"Unknown opening preset {preset_id!r}; expected one of {sorted(_OPENING_PRESET_MAP)}.",
        )
    return preset


@dataclass(frozen=True)
class OpeningSpec:
    """Specification for stamping a rectangular opening through a flat wall :class:`ConvexBrush`."""

    face_selector: int | str = "+x"
    width_hu: float = 64.0
    height_hu: float = 112.0
    sill_offset_hu: float = 0.0
    lateral_offset_hu: float = 0.0
    reveal_material: str | None = None

    @classmethod
    def from_preset(
        cls,
        preset_id: str,
        *,
        face_selector: int | str = "+x",
        lateral_offset_hu: float = 0.0,
        reveal_material: str | None = None,
    ) -> "OpeningSpec":
        p = get_opening_preset(preset_id)
        return cls(
            face_selector=face_selector,
            width_hu=p.width_hu,
            height_hu=p.height_hu,
            sill_offset_hu=p.sill_offset_hu,
            lateral_offset_hu=float(lateral_offset_hu),
            reveal_material=reveal_material,
        )


@dataclass(frozen=True)
class BrushClipResult:
    brushes: tuple[ConvexBrush, ...]
    clipped: bool
    note: str = ""


@dataclass(frozen=True)
class BrushHollowResult:
    brushes: tuple[ConvexBrush, ...]
    roles: Mapping[str, str]


@dataclass(frozen=True)
class BrushOpeningResult:
    brushes: tuple[ConvexBrush, ...]
    roles: Mapping[str, str]


def _alloc_unique_id(preferred: str, used: set[str], *, fallback_prefix: str = "brush") -> str:
    cand = str(preferred or "").strip()
    if cand and cand not in used:
        used.add(cand)
        return cand
    idx = 1
    base = cand or fallback_prefix
    while f"{base}_{idx:02d}" in used:
        idx += 1
    out = f"{base}_{idx:02d}"
    used.add(out)
    return out


def _prune_and_build_clipped_brush(
    parent: ConvexBrush,
    candidate_faces: Sequence[BrushFaceSpec],
    *,
    brush_id: str,
    label: str | None = None,
) -> ConvexBrush:
    """Clip all candidate half-spaces, drop strictly eliminated faces, and build a validated ConvexBrush."""
    native_res = _reconstruct_faces_native_f64(candidate_faces)
    if native_res is not None:
        face_polys, _degen = native_res
    else:
        face_polys, _degen = _reconstruct_faces_python_f64(candidate_faces)

    surviving: list[BrushFaceSpec] = []
    for i, fspec in enumerate(candidate_faces):
        entry = face_polys.get(i)
        if entry is None:
            continue
        verts_f64, _uvs = entry
        if verts_f64.shape[0] < 3:
            continue
        area = _polygon_area_3d(verts_f64, fspec.normal)
        if math.isfinite(area) and area >= CONVEX_BRUSH_MIN_FACE_AREA_HU2:
            surviving.append(fspec)

    if len(surviving) < 4:
        raise ValueError(f"Clipped half-space set collapsed to {len(surviving)} surviving face(s).")

    return ConvexBrush(
        brush_id=brush_id,
        faces=tuple(surviving),
        target_class=parent.target_class,
        label=parent.label if label is None else label,
        group_id=parent.group_id,
        auto_nodraw_hidden=parent.auto_nodraw_hidden,
        brush_entity_id=parent.brush_entity_id,
        source_base_solid_id=parent.source_base_solid_id,
    )


def _build_cap_face(
    parent: ConvexBrush,
    normal_out: tuple[float, float, float],
    dist: float,
    *,
    cap_material: str | None = None,
    prefer_visible_material: bool = True,
) -> BrushFaceSpec:
    if cap_material is not None:
        mat = normalize_brush_material(cap_material)
    elif prefer_visible_material:
        mat = parent.primary_material
    else:
        mat = parent.faces[0].material
    ua, va = default_valve220_axes(normal_out, mode="face")
    return BrushFaceSpec(
        normal=normal_out,
        dist=float(dist),
        material=mat,
        uaxis=ua,
        vaxis=va,
    )


# ======================================================================
# 1) 3D Laser Clip
# ======================================================================


def clip_convex_brush_detailed(
    brush: ConvexBrush,
    plane_point: Sequence[float],
    plane_normal: Sequence[float],
    keep: ClipKeepMode = "both",
    cap_material: str | None = None,
    *,
    existing_brushes: Sequence[ConvexBrush] = (),
) -> BrushClipResult:
    """Slice *brush* along an arbitrary 3D plane ``(plane_point, plane_normal)``.

    - ``front`` keeps ``dot(n, x - p) >= 0``; ``back`` keeps ``dot(n, x - p) <= 0``;
      ``both`` splits into two watertight convex pieces ``(front, back)``.
    - If the plane does not intersect the brush interior, returns a clean no-op
      ``BrushClipResult(brushes=(brush,), clipped=False)``.
    - Rejects slivers thinner than ``1.0 HU`` with :class:`BrushEditError`.
    """
    if keep not in ("front", "back", "both"):
        raise BrushEditError("INVALID_CLIP_KEEP", f"Unsupported clip keep={keep!r}; expected 'front', 'back', or 'both'.")

    p0 = np.asarray(plane_point, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(p0)):
        raise BrushEditError("NON_FINITE_COORD", "Clip plane_point contains non-finite values.")
    try:
        n = _normalize3_arr(np.asarray(plane_normal, dtype=np.float64), "plane_normal")
    except ValueError as exc:
        raise BrushEditError("INVALID_CLIP_PLANE", str(exc)) from exc

    d = float(np.dot(n, p0))
    geom = brush.geometry()
    all_verts = np.vstack([rec.vertices for rec in geom.faces])
    signed = (all_verts @ n) - d
    s_min = float(np.min(signed))
    s_max = float(np.max(signed))

    eps_out = 1e-3
    if s_max <= eps_out:
        return BrushClipResult(
            brushes=(brush,),
            clipped=False,
            note="Clip plane lies completely outside brush (entire brush on back side; no-op).",
        )
    if s_min >= -eps_out:
        return BrushClipResult(
            brushes=(brush,),
            clipped=False,
            note="Clip plane lies completely outside brush (entire brush on front side; no-op).",
        )

    front_thick = s_max
    back_thick = -s_min
    if keep in ("front", "both") and front_thick < CONVEX_BRUSH_MIN_THICKNESS_HU - 1e-4:
        raise BrushEditError(
            "CLIP_SLIVER_REJECTED",
            f"Clip would create a front sliver ({front_thick:.3f} HU < {CONVEX_BRUSH_MIN_THICKNESS_HU:g} HU).",
        )
    if keep in ("back", "both") and back_thick < CONVEX_BRUSH_MIN_THICKNESS_HU - 1e-4:
        raise BrushEditError(
            "CLIP_SLIVER_REJECTED",
            f"Clip would create a back sliver ({back_thick:.3f} HU < {CONVEX_BRUSH_MIN_THICKNESS_HU:g} HU).",
        )

    n_back = (float(n[0]), float(n[1]), float(n[2]))
    n_front = (float(-n[0]), float(-n[1]), float(-n[2]))
    used_ids = {b.brush_id for b in existing_brushes if b.brush_id != brush.brush_id}

    pieces: list[ConvexBrush] = []
    try:
        if keep in ("front", "both"):
            cap_front = _build_cap_face(brush, n_front, -d, cap_material=cap_material)
            fid = brush.brush_id if keep == "front" else _alloc_unique_id(brush.brush_id, used_ids)
            pieces.append(_prune_and_build_clipped_brush(brush, (*brush.faces, cap_front), brush_id=fid))
        if keep in ("back", "both"):
            cap_back = _build_cap_face(brush, n_back, d, cap_material=cap_material)
            if keep == "back":
                bid = brush.brush_id
            else:
                bid = _alloc_unique_id(f"{brush.brush_id}_back", used_ids, fallback_prefix=brush.brush_id)
            pieces.append(_prune_and_build_clipped_brush(brush, (*brush.faces, cap_back), brush_id=bid))
    except ValueError as exc:
        raise BrushEditError("CLIP_SLIVER_REJECTED", f"Clip produced an invalid or degenerate sliver: {exc}") from exc

    return BrushClipResult(brushes=tuple(pieces), clipped=True, note=f"Clipped {brush.brush_id} ({keep}).")


def clip_convex_brush(
    brush: ConvexBrush,
    plane_point: Sequence[float],
    plane_normal: Sequence[float],
    keep: ClipKeepMode = "both",
    cap_material: str | None = None,
    *,
    existing_brushes: Sequence[ConvexBrush] = (),
) -> tuple[ConvexBrush, ...]:
    """Slice *brush* along ``(plane_point, plane_normal)`` returning 1 or 2 watertight brushes."""
    return clip_convex_brush_detailed(
        brush,
        plane_point,
        plane_normal,
        keep=keep,
        cap_material=cap_material,
        existing_brushes=existing_brushes,
    ).brushes


# ======================================================================
# 2) Zero-Overlap Hollow
# ======================================================================


def _classify_face_role(normal: tuple[float, float, float], fallback_idx: int) -> tuple[int, str]:
    """Sort & name faces canonically so floor (-z) and roof (+z) peel first, then ±x, ±y, angled."""
    nx, ny, nz = normal
    if nz < -0.95:
        return (0, "floor")
    if nz > 0.95:
        return (1, "roof")
    if nx > 0.95:
        return (2, "wall_pos_x")
    if nx < -0.95:
        return (3, "wall_neg_x")
    if ny > 0.95:
        return (4, "wall_pos_y")
    if ny < -0.95:
        return (5, "wall_neg_y")
    return (10 + fallback_idx, f"shell_{fallback_idx:02d}")


def hollow_convex_brush_detailed(
    brush: ConvexBrush,
    wall_thickness_hu: float,
    *,
    existing_brushes: Sequence[ConvexBrush] = (),
    interior_material: str | None = None,
) -> BrushHollowResult:
    """Hollow *brush* into strictly non-overlapping watertight convex shell brushes (0 corner overlap).

    - For boxes: produces exactly 6 butt-jointed slabs (floor, roof, +x, -x, +y, -y walls)
      with exact volume sum ``V_outer - V_inner`` and zero pairwise AABB interior overlap.
    - For general convex polyhedra: peels each face sequentially against its inward-offset plane,
      mathematically guaranteeing 0 volume overlap and exact shell volume conservation.
    """
    t = float(wall_thickness_hu)
    if not math.isfinite(t) or t < CONVEX_BRUSH_MIN_THICKNESS_HU:
        raise BrushEditError(
            "INVALID_WALL_THICKNESS",
            f"hollow_convex_brush wall_thickness_hu must be >= {CONVEX_BRUSH_MIN_THICKNESS_HU:g} HU, got {wall_thickness_hu!r}.",
        )

    # Validate that the inner cavity itself is a non-degenerate convex volume (>= 1 HU thickness).
    inner_faces = tuple(replace(f, dist=float(f.dist) - t) for f in brush.faces)
    try:
        inner_brush = ConvexBrush(
            brush_id="__hollow_inner_probe__",
            faces=inner_faces,
            target_class=brush.target_class,
        )
    except ValueError as exc:
        raise BrushEditError(
            "HOLLOW_WALL_TOO_THICK",
            f"Wall thickness {t:g} HU leaves no valid interior cavity inside {brush.brush_id!r}: {exc}",
        ) from exc
    if inner_brush.volume_hu3 < CONVEX_BRUSH_MIN_VOLUME_HU3:
        raise BrushEditError(
            "HOLLOW_WALL_TOO_THICK",
            f"Wall thickness {t:g} HU leaves insufficient cavity volume ({inner_brush.volume_hu3:.2f} HU^3).",
        )

    # Order faces canonically: floor -> roof -> +x -> -x -> +y -> -y -> angled faces.
    ordered: list[tuple[int, str, int, BrushFaceSpec]] = []
    for idx, face in enumerate(brush.faces):
        prio, role = _classify_face_role(face.normal, idx)
        ordered.append((prio, role, idx, face))
    ordered.sort(key=lambda item: (item[0], item[2]))

    used_ids = {b.brush_id for b in existing_brushes if b.brush_id != brush.brush_id}
    int_mat_override = normalize_brush_material(interior_material) if interior_material is not None else None
    vis_default = brush.primary_material

    remainder: ConvexBrush = brush
    slabs: list[ConvexBrush] = []
    roles: dict[str, str] = {}

    for _prio, role, _orig_idx, face in ordered:
        n = np.array(face.normal, dtype=np.float64)
        inner_d = float(face.dist) - t
        plane_pt = n * inner_d
        # Pick visible interior material (never nodraw on visible interior cavity surfaces).
        cap_mat = int_mat_override
        if cap_mat is None:
            cap_mat = face.material if face.material != TOOL_NODRAW else vis_default

        # Slab is the FRONT piece (dot(n, x) >= inner_d); remainder is the BACK piece (dot(n, x) <= inner_d).
        n_slab_in = (float(-n[0]), float(-n[1]), float(-n[2]))
        n_rem_out = (float(n[0]), float(n[1]), float(n[2]))
        assert face.uaxis is not None and face.vaxis is not None
        # Inherit outer face's exact UV axes on the parallel interior cap for seamless interior tiling.
        slab_cap = BrushFaceSpec(
            normal=n_slab_in,
            dist=-inner_d,
            material=cap_mat,
            uaxis=face.uaxis,
            vaxis=face.vaxis,
            u_scale=face.u_scale,
            v_scale=face.v_scale,
            rotation=face.rotation,
            lightmap_scale=face.lightmap_scale,
        )
        rem_cap = BrushFaceSpec(
            normal=n_rem_out,
            dist=inner_d,
            material=cap_mat,
            uaxis=face.uaxis,
            vaxis=face.vaxis,
            u_scale=face.u_scale,
            v_scale=face.v_scale,
            rotation=face.rotation,
            lightmap_scale=face.lightmap_scale,
        )

        slab_id = _alloc_unique_id(f"{brush.brush_id}_{role}", used_ids, fallback_prefix=brush.brush_id)
        try:
            slab = _prune_and_build_clipped_brush(
                remainder,
                (*remainder.faces, slab_cap),
                brush_id=slab_id,
                label=f"{brush.label or brush.brush_id} ({role})",
            )
            remainder = _prune_and_build_clipped_brush(
                remainder,
                (*remainder.faces, rem_cap),
                brush_id="__hollow_rem__",
            )
        except ValueError as exc:
            raise BrushEditError(
                "HOLLOW_SLAB_FAILED",
                f"Failed to peel non-overlapping hollow slab {role!r} at thickness {t:g} HU: {exc}",
            ) from exc

        slabs.append(slab)
        roles[role] = slab.brush_id

    return BrushHollowResult(brushes=tuple(slabs), roles=roles)


def hollow_convex_brush(
    brush: ConvexBrush,
    wall_thickness_hu: float,
    *,
    existing_brushes: Sequence[ConvexBrush] = (),
    interior_material: str | None = None,
) -> tuple[ConvexBrush, ...]:
    """Hollow *brush* into strictly non-overlapping watertight convex shell brushes."""
    return hollow_convex_brush_detailed(
        brush,
        wall_thickness_hu,
        existing_brushes=existing_brushes,
        interior_material=interior_material,
    ).brushes


# ======================================================================
# 3) Splinter-Free Orthogonal Opening Stamp (Doors / Embrasures / Hangar Gates)
# ======================================================================


@dataclass(frozen=True)
class _WallFrame:
    front_idx: int
    back_idx: int
    right_idx: int
    left_idx: int
    top_idx: int
    bottom_idx: int
    n_front: np.ndarray  # outward front wall normal
    u_right: np.ndarray  # horizontal right tangent along wall
    v_up: np.ndarray  # vertical up tangent along wall
    u_min: float
    u_max: float
    v_min: float
    v_max: float
    thickness_hu: float


def _extract_orthogonal_wall_frame(brush: ConvexBrush, face_selector: int | str) -> _WallFrame:
    """Strictly verify *brush* is a clean 6-face rectangular wall slab and build its ``(u, v, n)`` frame."""
    if len(brush.faces) != 6:
        raise BrushEditError(
            "NON_RECTANGULAR_WALL",
            f"punch_brush_opening requires a flat 6-face rectangular wall brush; {brush.brush_id!r} has {len(brush.faces)} faces.",
        )
    front_idx = resolve_brush_face_index(brush, face_selector)
    n_front = np.array(brush.faces[front_idx].normal, dtype=np.float64)

    # Locate exact parallel opposite back face.
    back_idx = -1
    for i, f in enumerate(brush.faces):
        if i == front_idx:
            continue
        if float(np.dot(np.array(f.normal, dtype=np.float64), -n_front)) >= 1.0 - 1e-5:
            back_idx = i
            break
    if back_idx < 0:
        raise BrushEditError(
            "NON_RECTANGULAR_WALL",
            f"Brush {brush.brush_id!r} face #{front_idx} has no parallel opposite back face.",
        )

    # Remaining 4 faces must be strictly orthogonal to n_front and form 2 orthogonal parallel pairs.
    rem = [i for i in range(6) if i not in (front_idx, back_idx)]
    for i in rem:
        ni = np.array(brush.faces[i].normal, dtype=np.float64)
        if abs(float(np.dot(ni, n_front))) > 1e-4:
            raise BrushEditError(
                "NON_RECTANGULAR_WALL",
                f"Brush {brush.brush_id!r} face #{i} is skewed relative to wall face #{front_idx}; refusing to create splinters.",
            )

    # Identify vertical "up" pair (prefer +Z alignment; for horizontal ceiling/floor slabs pick +Y).
    up_pref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(float(n_front[2])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    top_idx = max(rem, key=lambda i: float(np.dot(np.array(brush.faces[i].normal, dtype=np.float64), up_pref)))
    v_up = np.array(brush.faces[top_idx].normal, dtype=np.float64)
    bottom_idx = -1
    for i in rem:
        if i == top_idx:
            continue
        if float(np.dot(np.array(brush.faces[i].normal, dtype=np.float64), -v_up)) >= 1.0 - 1e-5:
            bottom_idx = i
            break
    if bottom_idx < 0:
        raise BrushEditError(
            "NON_RECTANGULAR_WALL",
            f"Brush {brush.brush_id!r} lacks parallel top/bottom faces for opening stamp.",
        )

    side_rem = [i for i in rem if i not in (top_idx, bottom_idx)]
    if len(side_rem) != 2:
        raise BrushEditError("NON_RECTANGULAR_WALL", f"Brush {brush.brush_id!r} does not have 2 orthogonal side faces.")
    u_expected = np.cross(v_up, n_front)
    u_len = float(np.linalg.norm(u_expected))
    if u_len < 1e-5:
        raise BrushEditError("NON_RECTANGULAR_WALL", "Degenerate wall frame axes.")
    u_expected /= u_len

    right_idx = max(side_rem, key=lambda i: float(np.dot(np.array(brush.faces[i].normal, dtype=np.float64), u_expected)))
    left_idx = side_rem[0] if side_rem[1] == right_idx else side_rem[1]
    n_right = np.array(brush.faces[right_idx].normal, dtype=np.float64)
    n_left = np.array(brush.faces[left_idx].normal, dtype=np.float64)
    if (
        abs(float(np.dot(n_right, v_up))) > 1e-4
        or float(np.dot(n_right, -n_left)) < 1.0 - 1e-5
    ):
        raise BrushEditError(
            "NON_RECTANGULAR_WALL",
            f"Brush {brush.brush_id!r} side faces are not orthogonal/parallel; refusing skewed opening cut.",
        )

    u_right = n_right
    u_max = float(brush.faces[right_idx].dist)
    u_min = -float(brush.faces[left_idx].dist)
    v_max = float(brush.faces[top_idx].dist)
    v_min = -float(brush.faces[bottom_idx].dist)
    thickness = float(brush.faces[front_idx].dist) + float(brush.faces[back_idx].dist)
    if thickness < CONVEX_BRUSH_MIN_THICKNESS_HU or (u_max - u_min) < 1.0 or (v_max - v_min) < 1.0:
        raise BrushEditError("INVALID_WALL_DIMENSIONS", f"Wall {brush.brush_id!r} has degenerate dimensions.")

    return _WallFrame(
        front_idx=front_idx,
        back_idx=back_idx,
        right_idx=right_idx,
        left_idx=left_idx,
        top_idx=top_idx,
        bottom_idx=bottom_idx,
        n_front=n_front,
        u_right=u_right,
        v_up=v_up,
        u_min=u_min,
        u_max=u_max,
        v_min=v_min,
        v_max=v_max,
        thickness_hu=thickness,
    )


def compute_opening_preview_quad(
    brush: ConvexBrush,
    opening_spec: OpeningSpec,
) -> tuple[np.ndarray, bool, str]:
    """Compute the 4 world-space corners of *opening_spec* on the selected wall face + validity flag.

    Returns ``(corners_4x3_f64, is_valid, message)`` for live 3D viewport preview frames.
    """
    try:
        frame = _extract_orthogonal_wall_frame(brush, opening_spec.face_selector)
    except BrushEditError as exc:
        return np.zeros((0, 3), dtype=np.float64), False, exc.message

    w = float(opening_spec.width_hu)
    h = float(opening_spec.height_hu)
    sill = float(opening_spec.sill_offset_hu)
    lat = float(opening_spec.lateral_offset_hu)
    u_mid = 0.5 * (frame.u_min + frame.u_max)
    op_u0 = u_mid + lat - 0.5 * w
    op_u1 = u_mid + lat + 0.5 * w
    op_v0 = frame.v_min + sill
    op_v1 = op_v0 + h
    d_front = float(brush.faces[frame.front_idx].dist) + 0.5  # slight outward lift for clean GL visibility

    corners = np.vstack(
        [
            frame.n_front * d_front + frame.u_right * op_u0 + frame.v_up * op_v0,
            frame.n_front * d_front + frame.u_right * op_u1 + frame.v_up * op_v0,
            frame.n_front * d_front + frame.u_right * op_u1 + frame.v_up * op_v1,
            frame.n_front * d_front + frame.u_right * op_u0 + frame.v_up * op_v1,
        ]
    )
    try:
        _validate_opening_extents(frame, w, h, sill, lat)
        return corners, True, "Valid opening"
    except BrushEditError as exc:
        return corners, False, exc.message


def _validate_opening_extents(
    frame: _WallFrame,
    w: float,
    h: float,
    sill: float,
    lat: float,
) -> tuple[float, float, float, float]:
    if not (math.isfinite(w) and math.isfinite(h) and math.isfinite(sill) and math.isfinite(lat)):
        raise BrushEditError("INVALID_OPENING_SIZE", "Opening dimensions must be finite.")
    if w < CONVEX_BRUSH_MIN_THICKNESS_HU or h < CONVEX_BRUSH_MIN_THICKNESS_HU:
        raise BrushEditError("INVALID_OPENING_SIZE", f"Opening width ({w:g}) and height ({h:g}) must be >= 1 HU.")
    if sill < -1e-4:
        raise BrushEditError("INVALID_OPENING_SILL", f"Opening sill_offset_hu ({sill:g}) cannot be negative.")
    sill = max(0.0, sill)

    u_mid = 0.5 * (frame.u_min + frame.u_max)
    op_u0 = u_mid + lat - 0.5 * w
    op_u1 = u_mid + lat + 0.5 * w
    op_v0 = frame.v_min + sill
    op_v1 = op_v0 + h
    eps = 1e-3

    if op_u0 < frame.u_min - eps or op_u1 > frame.u_max + eps:
        raise BrushEditError(
            "OPENING_OUT_OF_WALL_BOUNDS",
            f"Opening horizontal span [{op_u0:.1f}, {op_u1:.1f}] exceeds wall span [{frame.u_min:.1f}, {frame.u_max:.1f}].",
        )
    if op_v0 < frame.v_min - eps or op_v1 > frame.v_max + eps:
        raise BrushEditError(
            "OPENING_OUT_OF_WALL_BOUNDS",
            f"Opening vertical span [{op_v0:.1f}, {op_v1:.1f}] exceeds wall span [{frame.v_min:.1f}, {frame.v_max:.1f}].",
        )

    op_u0 = max(frame.u_min, op_u0)
    op_u1 = min(frame.u_max, op_u1)
    op_v0 = max(frame.v_min, op_v0)
    op_v1 = min(frame.v_max, op_v1)

    for lbl, span in (
        ("left_post", op_u0 - frame.u_min),
        ("right_post", frame.u_max - op_u1),
        ("sill", op_v0 - frame.v_min),
        ("lintel", frame.v_max - op_v1),
    ):
        if eps < span < CONVEX_BRUSH_MIN_THICKNESS_HU - 1e-4:
            raise BrushEditError(
                "OPENING_SLIVER_REJECTED",
                f"Opening would leave a {lbl} sliver of {span:.3f} HU (< {CONVEX_BRUSH_MIN_THICKNESS_HU:g} HU).",
            )
    return op_u0, op_u1, op_v0, op_v1


def _build_wall_subbox(
    parent: ConvexBrush,
    frame: _WallFrame,
    *,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    brush_id: str,
    role: str,
    reveal_sides: frozenset[str],
    reveal_material: str | None,
) -> ConvexBrush:
    """Slice *parent* to ``[u0, u1] x [v0, v1]`` preserving bit-exact parent UV world phases."""
    f_front = parent.faces[frame.front_idx]
    f_back = parent.faces[frame.back_idx]
    f_right = parent.faces[frame.right_idx]
    f_left = parent.faces[frame.left_idx]
    f_top = parent.faces[frame.top_idx]
    f_bottom = parent.faces[frame.bottom_idx]

    rev_mat = (
        normalize_brush_material(reveal_material)
        if reveal_material is not None
        else (f_front.material if f_front.material != TOOL_NODRAW else parent.primary_material)
    )

    def _side_face(base: BrushFaceSpec, new_dist: float, side_key: str) -> BrushFaceSpec:
        if side_key in reveal_sides:
            # New interior reveal face: keep base orientation/UV world-phase and apply reveal material.
            return replace(base, dist=float(new_dist), material=rev_mat)
        return replace(base, dist=float(new_dist))

    faces = (
        f_front,
        f_back,
        _side_face(f_right, u1, "right"),
        _side_face(f_left, -u0, "left"),
        _side_face(f_top, v1, "top"),
        _side_face(f_bottom, -v0, "bottom"),
    )
    return ConvexBrush(
        brush_id=brush_id,
        faces=faces,
        target_class=parent.target_class,
        label=f"{parent.label or parent.brush_id} ({role})",
        group_id=parent.group_id,
        auto_nodraw_hidden=parent.auto_nodraw_hidden,
        brush_entity_id=parent.brush_entity_id,
        source_base_solid_id=parent.source_base_solid_id,
    )


def punch_brush_opening_detailed(
    brush: ConvexBrush,
    opening_spec: OpeningSpec,
    *,
    existing_brushes: Sequence[ConvexBrush] = (),
) -> BrushOpeningResult:
    """Stamp a rectangular opening cleanly through a flat rectangular wall *brush*.

    - Produces at most **3** boxes for floor-level doors/gates (``left_post``, ``right_post``,
      ``lintel`` — or 2 at full wall height) and **4** boxes for windows/embrasures with
      ``sill_offset_hu > 0`` (adds ``sill``).
    - Preserves exact parent ``uaxis``/``vaxis`` world phase across all sub-boxes (0 seam jump).
    - Rejects non-rectangular brushes, overhangs, and ``< 1.0 HU`` slivers cleanly.
    """
    frame = _extract_orthogonal_wall_frame(brush, opening_spec.face_selector)
    op_u0, op_u1, op_v0, op_v1 = _validate_opening_extents(
        frame,
        float(opening_spec.width_hu),
        float(opening_spec.height_hu),
        float(opening_spec.sill_offset_hu),
        float(opening_spec.lateral_offset_hu),
    )

    used_ids = {b.brush_id for b in existing_brushes if b.brush_id != brush.brush_id}
    pieces: list[ConvexBrush] = []
    roles: dict[str, str] = {}
    eps = 1e-3

    # 1) Left Post (full height, u in [u_min, op_u0]; right face is inner reveal)
    if op_u0 - frame.u_min >= CONVEX_BRUSH_MIN_THICKNESS_HU - eps:
        bid = _alloc_unique_id(f"{brush.brush_id}_left", used_ids, fallback_prefix=brush.brush_id)
        pieces.append(
            _build_wall_subbox(
                brush,
                frame,
                u0=frame.u_min,
                u1=op_u0,
                v0=frame.v_min,
                v1=frame.v_max,
                brush_id=bid,
                role="left_post",
                reveal_sides=frozenset(("right",)),
                reveal_material=opening_spec.reveal_material,
            )
        )
        roles["left_post"] = bid

    # 2) Right Post (full height, u in [op_u1, u_max]; left face is inner reveal)
    if frame.u_max - op_u1 >= CONVEX_BRUSH_MIN_THICKNESS_HU - eps:
        bid = _alloc_unique_id(f"{brush.brush_id}_right", used_ids, fallback_prefix=brush.brush_id)
        pieces.append(
            _build_wall_subbox(
                brush,
                frame,
                u0=op_u1,
                u1=frame.u_max,
                v0=frame.v_min,
                v1=frame.v_max,
                brush_id=bid,
                role="right_post",
                reveal_sides=frozenset(("left",)),
                reveal_material=opening_spec.reveal_material,
            )
        )
        roles["right_post"] = bid

    # 3) Lintel / Header (between posts, v in [op_v1, v_max]; bottom face is inner reveal)
    if frame.v_max - op_v1 >= CONVEX_BRUSH_MIN_THICKNESS_HU - eps:
        bid = _alloc_unique_id(f"{brush.brush_id}_lintel", used_ids, fallback_prefix=brush.brush_id)
        pieces.append(
            _build_wall_subbox(
                brush,
                frame,
                u0=op_u0,
                u1=op_u1,
                v0=op_v1,
                v1=frame.v_max,
                brush_id=bid,
                role="lintel",
                reveal_sides=frozenset(("bottom",)),
                reveal_material=opening_spec.reveal_material,
            )
        )
        roles["lintel"] = bid

    # 4) Sill / Parapet (between posts, v in [v_min, op_v0]; top face is inner reveal)
    if op_v0 - frame.v_min >= CONVEX_BRUSH_MIN_THICKNESS_HU - eps:
        bid = _alloc_unique_id(f"{brush.brush_id}_sill", used_ids, fallback_prefix=brush.brush_id)
        pieces.append(
            _build_wall_subbox(
                brush,
                frame,
                u0=op_u0,
                u1=op_u1,
                v0=frame.v_min,
                v1=op_v0,
                brush_id=bid,
                role="sill",
                reveal_sides=frozenset(("top",)),
                reveal_material=opening_spec.reveal_material,
            )
        )
        roles["sill"] = bid

    if not pieces:
        raise BrushEditError(
            "OPENING_CONSUMES_ENTIRE_WALL",
            f"Opening ({opening_spec.width_hu:g}×{opening_spec.height_hu:g}) removes the entire wall {brush.brush_id!r}.",
        )
    return BrushOpeningResult(brushes=tuple(pieces), roles=roles)


def punch_brush_opening(
    brush: ConvexBrush,
    opening_spec: OpeningSpec,
    *,
    existing_brushes: Sequence[ConvexBrush] = (),
) -> tuple[ConvexBrush, ...]:
    """Stamp a rectangular opening through flat wall *brush*, returning 1–4 orthogonal sub-brushes."""
    return punch_brush_opening_detailed(brush, opening_spec, existing_brushes=existing_brushes).brushes


__all__ = [
    "BrushClipResult",
    "BrushHollowResult",
    "BrushOpeningResult",
    "ClipKeepMode",
    "OPENING_PRESETS",
    "OpeningPreset",
    "OpeningSpec",
    "clip_convex_brush",
    "clip_convex_brush_detailed",
    "compute_opening_preview_quad",
    "get_opening_preset",
    "hollow_convex_brush",
    "hollow_convex_brush_detailed",
    "punch_brush_opening",
    "punch_brush_opening_detailed",
    "resolve_convex_brushes_obstacles_xy",
]
