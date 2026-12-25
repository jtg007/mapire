"""Deterministic, Undo-capable ``Flatten Pad / Carve Cliff Pocket`` modifier for placed ``.mprefab`` assets.

Provides two tightly unified capabilities in pure Core + NumPy (zero Qt/Source/UI imports):

1. :func:`carve_u_cliff_pocket_on_grid`: smooth C2 quintic flat-pad + U-shaped cliff pocket carving
   on a heightfield grid (zero displacement cracks/seams). Shared directly by both user-triggered
   ``SculptKind.POCKET`` strokes and the pre-carved casemate slots of ``Mountain Fortress``.
2. :func:`build_prefab_pocket_strokes` & :func:`apply_prefab_pocket_stroke`: builds serializable,
   symmetry-aware ``SculptStroke(kind=SculptKind.POCKET, ...)`` entries applied via the existing
   atomic ``AddSculptStrokes`` / ``CompoundCommand`` Undo/Redo pipeline so ``Preview = Export``
   and live Prop/Prefab re-grounding hold identically.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING

import numpy as np

from ..layout import Point2D, SymmetryMode
from ..mprefab import MprefabDefinition, MprefabInstance, mprefab_symmetric_yaw, scale_bounds_hu
from ..terrain_settings import SculptFalloff, SculptKind, SculptStroke
from .heightfield import HeightField

if TYPE_CHECKING:
    from ..project_state import ProjectState


@dataclass(frozen=True)
class PrefabPocketSpec:
    """Geometric specification for one flat pad + U-shaped cliff pocket carved in local prefab space.

    Local coordinates (rotated by ``yaw_degrees`` around ``(center_x, center_y)``):
    - ``+X`` (local length): open front mouth facing the battlefield / valley approach.
    - ``-X``: back cliff wall of the U-pocket.
    - ``±Y`` (local width): left and right side walls of the U-pocket.
    """

    center_x: float
    center_y: float
    yaw_degrees: float
    half_length_hu: float
    half_width_hu: float
    floor_z_hu: float
    skirt_hu: float = 288.0
    front_apron_hu: float = 320.0
    back_wall_run_hu: float = 256.0
    strength: float = 1.0


def _quintic_smoothstep(t: np.ndarray) -> np.ndarray:
    u = np.clip(t, 0.0, 1.0)
    return u * u * u * (u * (6.0 * u - 15.0) + 10.0)


def _sample_bilinear(values: np.ndarray, world_width_hu: float, world_height_hu: float, x: float, y: float) -> float:
    rows, cols = values.shape
    gx = float(np.clip((x + world_width_hu * 0.5) / max(world_width_hu, 1.0) * (cols - 1), 0.0, cols - 1.0))
    gy = float(np.clip((y + world_height_hu * 0.5) / max(world_height_hu, 1.0) * (rows - 1), 0.0, rows - 1.0))
    x0 = min(int(math.floor(gx)), max(0, cols - 2))
    y0 = min(int(math.floor(gy)), max(0, rows - 2))
    x1 = min(x0 + 1, cols - 1)
    y1 = min(y0 + 1, rows - 1)
    fx, fy = gx - x0, gy - y0
    top = float(values[y0, x0]) * (1.0 - fx) + float(values[y0, x1]) * fx
    bot = float(values[y1, x0]) * (1.0 - fx) + float(values[y1, x1]) * fx
    return top * (1.0 - fy) + bot * fy


def carve_u_cliff_pocket_on_grid(
    values: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    spec: PrefabPocketSpec,
) -> np.ndarray:
    """Carve a flat ``Z = floor_z_hu`` pad + smooth U-shaped cliff pocket directly into ``values``.

    - Inside ``|lx| <= half_length_hu`` and ``|ly| <= half_width_hu``: flat level pad at ``floor_z_hu``.
    - Along the open front mouth (``lx > half_length_hu``): wide gentle C2 apron opening cleanly into
      the approach/valley floor so units and vehicles never hit a step or lip.
    - Along the back (``lx < -half_length_hu``) and flanks (``|ly| > half_width_hu``):
      when surrounding terrain is higher (a steep hillside/cliff), carves a clean U-shaped rock pocket
      rising smoothly back into the cliff face with zero displacement tears; when surrounding terrain
      is lower, blends a smooth supporting embankment down to the slope.
    """

    out = np.array(values, dtype=np.float64, copy=True)
    hl = max(24.0, float(spec.half_length_hu))
    hw = max(24.0, float(spec.half_width_hu))
    skirt = max(96.0, float(spec.skirt_hu))
    front_run = max(skirt, float(spec.front_apron_hu))
    back_run = max(96.0, min(skirt, float(spec.back_wall_run_hu)))
    strength = float(np.clip(spec.strength, 0.0, 1.0))
    if strength <= 0.0:
        return out

    rad = math.radians(float(spec.yaw_degrees) % 360.0)
    c, s = math.cos(rad), math.sin(rad)

    # Local bounding radius for fast sparse evaluation on large grids.
    max_reach = math.hypot(hl + max(front_run, back_run), hw + skirt) + 64.0
    dx_all = grid_x - float(spec.center_x)
    dy_all = grid_y - float(spec.center_y)
    near_mask = (np.abs(dx_all) <= max_reach) & (np.abs(dy_all) <= max_reach)
    if not bool(near_mask.any()):
        return out

    ys_idx, xs_idx = np.nonzero(near_mask)
    r0, r1 = int(ys_idx.min()), int(ys_idx.max()) + 1
    c0, c1 = int(xs_idx.min()), int(xs_idx.max()) + 1

    dx = dx_all[r0:r1, c0:c1]
    dy = dy_all[r0:r1, c0:c1]
    lx = dx * c + dy * s
    ly = -dx * s + dy * c

    # Signed box excesses along front (+X), back (-X), and sides (±Y).
    ex_front = np.maximum(0.0, lx - hl)
    ex_back = np.maximum(0.0, -lx - hl)
    ex_side = np.maximum(0.0, np.abs(ly) - hw)

    patch = out[r0:r1, c0:c1]
    floor_z = float(spec.floor_z_hu)
    above_floor = patch > floor_z

    # U-pocket asymmetry:
    # - Back & side walls into higher cliff terrain use crisp rock batter (back_run) so the prefab nests tightly.
    # - Open front mouth (+X) uses a wide gentle approach apron (front_run) opening toward the battlefield.
    # - Supporting embankments into lower terrain use the full smooth skirt radius.
    eff_back_run = np.where(above_floor, back_run, skirt)
    eff_side_run = np.where(above_floor, back_run * 1.15, skirt)

    nx_front = ex_front / front_run
    nx_back = ex_back / eff_back_run
    ny_side = ex_side / eff_side_run

    # Euclidean normalized exterior distance from the rotated flat rectangle -> smooth rounded corners (no crease!).
    norm_dist = np.hypot(np.maximum(nx_front, nx_back), ny_side)

    # Flat core (norm_dist == 0) gets weight 1.0; smooth C2 quintic falloff to 0 at norm_dist >= 1.0.
    w = (1.0 - _quintic_smoothstep(norm_dist)) * strength

    # When carving into a cliff behind the prefab, gently flare the front mouth open slightly wider so
    # steep side cliffs never pinch in front of the casemate firing arc.
    in_front_cone = (lx > hl * 0.35) & (ex_front < front_run)
    if bool(in_front_cone.any()):
        mouth_flare_hw = hw + 0.35 * np.clip(ex_front, 0.0, front_run)
        mouth_ex_y = np.maximum(0.0, np.abs(ly) - mouth_flare_hw)
        mouth_norm = np.hypot(ex_front / front_run, mouth_ex_y / max(skirt, 128.0))
        mouth_w = (1.0 - _quintic_smoothstep(mouth_norm)) * strength * 0.92
        w = np.where(in_front_cone & above_floor, np.maximum(w, mouth_w), w)

    blended = patch * (1.0 - w) + floor_z * w

    # Soft 1-pass anti-crease smoothing strictly in the exterior transition ring (never alters the flat pad!).
    exterior_ring = (w > 0.02) & (w < 0.98)
    if bool(exterior_ring.any()) and blended.shape[0] >= 3 and blended.shape[1] >= 3:
        padded = np.pad(blended, 1, mode="edge")
        smooth = (
            padded[:-2, :-2] + 2.0 * padded[:-2, 1:-1] + padded[:-2, 2:]
            + 2.0 * padded[1:-1, :-2] + 4.0 * padded[1:-1, 1:-1] + 2.0 * padded[1:-1, 2:]
            + padded[2:, :-2] + 2.0 * padded[2:, 1:-1] + padded[2:, 2:]
        ) / 16.0
        blended = np.where(exterior_ring, 0.65 * blended + 0.35 * smooth, blended)

    # Enforce exact flat Z = floor_z inside the core pad (zero drift from float blending).
    if strength >= 0.999:
        core_mask = norm_dist <= 1e-9
        blended = np.where(core_mask, floor_z, blended)

    out[r0:r1, c0:c1] = blended
    return out


# ------------------------------------------------------------------ SculptStroke(SculptKind.POCKET) Bridge


def pocket_spec_from_stroke(
    stroke: SculptStroke,
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
) -> PrefabPocketSpec | None:
    """Decode ``SculptStroke(kind=SculptKind.POCKET)`` points ``(center, front_pt, side_pt)`` into a spec."""

    if stroke.kind is not SculptKind.POCKET or len(stroke.points) < 3:
        return None
    center, front_pt, side_pt = stroke.points[0], stroke.points[1], stroke.points[2]
    fx = float(front_pt.x) - float(center.x)
    fy = float(front_pt.y) - float(center.y)
    half_len = max(24.0, math.hypot(fx, fy))
    yaw_deg = math.degrees(math.atan2(fy, fx)) % 360.0 if half_len > 1e-6 else 0.0
    sx = float(side_pt.x) - float(center.x)
    sy = float(side_pt.y) - float(center.y)
    half_wid = max(24.0, math.hypot(sx, sy))
    floor_z = (
        float(stroke.target_height_hu)
        if stroke.target_height_hu is not None
        else _sample_bilinear(values, world_width_hu, world_height_hu, float(center.x), float(center.y))
    )
    skirt = max(128.0, float(stroke.radius_hu))
    back_run = max(96.0, skirt * (0.72 if stroke.falloff is SculptFalloff.SHARP else 0.88))
    return PrefabPocketSpec(
        center_x=float(center.x),
        center_y=float(center.y),
        yaw_degrees=yaw_deg,
        half_length_hu=half_len,
        half_width_hu=half_wid,
        floor_z_hu=floor_z,
        skirt_hu=skirt,
        front_apron_hu=max(skirt * 1.15, 288.0),
        back_wall_run_hu=back_run,
        strength=float(np.clip(stroke.strength, 0.0, 1.0)),
    )


def apply_prefab_pocket_stroke(
    values: np.ndarray,
    world_width_hu: float,
    world_height_hu: float,
    stroke: SculptStroke,
) -> np.ndarray:
    """Apply one ``SculptStroke(kind=SculptKind.POCKET)`` deterministically to ``values``."""

    spec = pocket_spec_from_stroke(stroke, values, world_width_hu, world_height_hu)
    if spec is None:
        return np.array(values, dtype=np.float64, copy=True)
    rows, cols = values.shape
    if rows < 2 or cols < 2:
        return np.array(values, dtype=np.float64, copy=True)
    xs = np.linspace(-world_width_hu * 0.5, world_width_hu * 0.5, cols, dtype=np.float64)
    ys = np.linspace(-world_height_hu * 0.5, world_height_hu * 0.5, rows, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return carve_u_cliff_pocket_on_grid(values, grid_x, grid_y, spec)


def build_prefab_pocket_stroke(
    instance: MprefabInstance,
    definition: MprefabDefinition,
    field: HeightField,
    *,
    pad_margin_hu: float = 36.0,
    skirt_hu: float | None = None,
    falloff: SculptFalloff = SculptFalloff.SHARP,
) -> SculptStroke:
    """Create a deterministic ``SculptStroke(SculptKind.POCKET)`` tailored to ``instance`` & ``definition``."""

    rad = math.radians(float(instance.yaw_degrees) % 360.0)
    c, s = math.cos(rad), math.sin(rad)
    sc = float(getattr(instance, "scale", 1.0))
    bmin, bmax = scale_bounds_hu(definition.bounds_min_hu, definition.bounds_max_hu, sc)
    lcx = 0.5 * (float(bmin[0]) + float(bmax[0]))
    lcy = 0.5 * (float(bmin[1]) + float(bmax[1]))
    cx = float(instance.x) + lcx * c - lcy * s
    cy = float(instance.y) + lcx * s + lcy * c

    step_x = float(field.world_width_hu) / max(int(field.grid_width) - 1, 1)
    step_y = float(field.world_height_hu) / max(int(field.grid_height) - 1, 1)
    grid_pad = max(step_x, step_y) * 0.75
    margin = max(16.0, float(pad_margin_hu) * sc)
    half_len = max(48.0 * min(1.0, sc), 0.5 * (float(bmax[0]) - float(bmin[0])) + max(margin, grid_pad))
    half_wid = max(48.0 * min(1.0, sc), 0.5 * (float(bmax[1]) - float(bmin[1])) + max(margin, grid_pad))

    # Local +X = forward opening, local +Y = right side half-extent.
    center_pt = Point2D(round(cx, 3), round(cy, 3))
    front_pt = Point2D(round(cx + half_len * c, 3), round(cy + half_len * s, 3))
    side_pt = Point2D(round(cx - half_wid * s, 3), round(cy + half_wid * c, 3))

    hw = float(field.world_width_hu) * 0.5
    hh = float(field.world_height_hu) * 0.5
    ground_z = float(field.sample_world(max(-hw, min(hw, float(instance.x))), max(-hh, min(hh, float(instance.y)))))
    target_z = round(ground_z + float(instance.z_offset_hu), 3)

    eff_skirt = (
        float(skirt_hu)
        if skirt_hu is not None
        else max(128.0, min(1024.0, max(half_len, half_wid) * 1.05))
    )
    return SculptStroke(
        kind=SculptKind.POCKET,
        points=(center_pt, front_pt, side_pt),
        radius_hu=round(eff_skirt, 3),
        strength=1.0,
        target_height_hu=target_z,
        falloff=falloff,
    )


def build_prefab_pocket_strokes(
    state: "ProjectState",
    field: HeightField,
    instance_id: str,
    *,
    symmetry_mode: SymmetryMode = SymmetryMode.OFF,
    pad_margin_hu: float = 36.0,
    skirt_hu: float | None = None,
) -> tuple[tuple[SculptStroke, ...], tuple[MprefabInstance, ...]]:
    """Build atomic ``SculptKind.POCKET`` stroke(s) + grounded instance updates for ``instance_id``.

    When ``symmetry_mode`` is active and matching symmetric ``.mprefab`` partners exist, carves
    matching pockets under those partners in the exact same 1-Undo transaction.
    """

    inst = next((m for m in state.mprefab_instances if m.instance_id == instance_id), None)
    if inst is None:
        return (), ()
    def_map = {d.asset_id: d for d in state.mprefab_definitions}
    defn = def_map.get(inst.asset_id)
    if defn is None:
        return (), ()

    strokes: list[SculptStroke] = [
        build_prefab_pocket_stroke(inst, defn, field, pad_margin_hu=pad_margin_hu, skirt_hu=skirt_hu)
    ]
    regrounded: list[MprefabInstance] = []
    if abs(inst.z_offset_hu) > 1e-4:
        regrounded.append(replace(inst, z_offset_hu=0.0))

    if symmetry_mode is not SymmetryMode.OFF:
        from ..symmetry.mprefabs import find_symmetric_mprefabs, mprefab_symmetric_transforms

        partners = find_symmetric_mprefabs(
            state.mprefab_instances,
            state.mprefab_definitions,
            inst.instance_id,
            symmetry_mode,
        )
        if partners:
            for partner, _sub in partners:
                pdef = def_map.get(partner.asset_id, defn)
                strokes.append(
                    build_prefab_pocket_stroke(
                        partner,
                        pdef,
                        field,
                        pad_margin_hu=pad_margin_hu,
                        skirt_hu=skirt_hu,
                    )
                )
                if abs(partner.z_offset_hu) > 1e-4:
                    regrounded.append(replace(partner, z_offset_hu=0.0))
        else:
            # Mirror the pocket itself onto symmetric terrain side when no partner prefab was placed yet.
            primary_stroke = strokes[0]
            for pt, pyaw, sub in mprefab_symmetric_transforms(Point2D(inst.x, inst.y), inst.yaw_degrees, symmetry_mode):
                ghost_inst = replace(
                    inst,
                    x=pt.x,
                    y=pt.y,
                    yaw_degrees=mprefab_symmetric_yaw(inst.yaw_degrees, sub),
                )
                strokes.append(
                    replace(
                        build_prefab_pocket_stroke(
                            ghost_inst,
                            defn,
                            field,
                            pad_margin_hu=pad_margin_hu,
                            skirt_hu=skirt_hu,
                        ),
                        target_height_hu=primary_stroke.target_height_hu,
                    )
                )

    return tuple(strokes), tuple(regrounded)


__all__ = [
    "PrefabPocketSpec",
    "apply_prefab_pocket_stroke",
    "build_prefab_pocket_stroke",
    "build_prefab_pocket_strokes",
    "carve_u_cliff_pocket_on_grid",
    "pocket_spec_from_stroke",
]
