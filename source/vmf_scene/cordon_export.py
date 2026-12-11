"""Source-layer Region-Compile / Cordon-Box VMF slicer and leak-proof skybox sealer.

Slices an in-memory ``srctools.VMF`` down to a :class:`core.scene.VmfCordonBox` for
~5-second local iteration compiles without ever modifying the original VMF:
- Keeps world solids, displacements, and brush/point entities intersecting the cordon box.
- Preserves essential global atmosphere/Empires controllers (re-anchoring point controllers
  safely inside the sealed interior so VBSP never reports a void leak).
- Enforces Hard Source Engine Rules on ``env_fog_controller`` (``fogenable "1"``,
  ``spawnflags "1"``, explicit positive ``farz >= 49152``) and 1:1 undivided fog on any
  retained ``sky_camera``.
- Seals all 6 faces with 6 non-overlapping integer-snapped convex ``TOOLS/TOOLSSKYBOX``
  slabs (zero gaps, zero overlapping corners).
- Guarantees valid BE & NF test player spawns inside the cordon box so Empires launches
  cleanly straight into the compiled slice.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable

from srctools import Angle, Entity, Keyvalues, Solid, VMF, Vec

from core.scene.vmf_cordon import DEFAULT_CORDON_SKYBOX_THICKNESS_HU, VmfCordonBox
from core.scene.vmf_math import (
    fmt_vec3 as _math_fmt_vec3,
    merge_aabb as _merge_aabb,
    parse_vec3 as _math_parse_vec3,
    parse_vec3_opt as _math_parse_vec3_opt,
    snap_down as _math_snap_down,
    snap_up as _math_snap_up,
)

from ..compiler.lighting import DEFAULT_SAFE_FARZ_HU, compute_safe_farz_hu
from ._locale import c_numeric_locale
from .srctools_adapter import find_or_create_visgroup

VISGROUP_MAPIRE_CORDON = "mapire_cordon_seal"
_VISGROUP_CORDON_RGB = (245, 158, 11)
SKYBOX_MATERIAL = "TOOLS/TOOLSSKYBOX"

CORDON_PRESERVED_GLOBAL_CLASSES: frozenset[str] = frozenset(
    (
        "light_environment",
        "env_fog_controller",
        "env_tonemap_controller",
        "shadow_control",
        "env_sun",
        "emp_info_params",
        "emp_info_map_overview",
        "logic_auto",
        "water_lod_control",
        "color_correction",
    )
)

_BE_SPAWN_CLASSES = frozenset(("emp_info_player_imp", "emp_imp_commander"))
_NF_SPAWN_CLASSES = frozenset(("emp_info_player_nf", "emp_nf_commander"))


@dataclass(frozen=True)
class VmfCordonExportSummary:
    """Structured telemetry describing a Cordon Region VMF slice & skybox seal pass."""

    applied: bool = False
    snapped_min_xyz: tuple[int, int, int] = (0, 0, 0)
    snapped_max_xyz: tuple[int, int, int] = (0, 0, 0)
    kept_world_solids: int = 0
    removed_world_solids: int = 0
    kept_entities: int = 0
    removed_entities: int = 0
    skybox_seal_solids_added: int = 0
    test_spawns_added: int = 0
    visgroup_id: int | None = None
    visgroup_name: str | None = None
    seal_world_solid_ids: tuple[int, ...] = ()
    excluded_instances: int = 0
    reanchored_brush_origins: int = 0


def _solid_bbox(solid: Solid) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    try:
        bmin, bmax = solid.get_bbox()
        return (float(bmin.x), float(bmin.y), float(bmin.z)), (float(bmax.x), float(bmax.y), float(bmax.z))
    except Exception:
        pts: list[Vec] = []
        for side in solid.sides:
            pts.extend(side.planes)
        if not pts:
            return None
        return (
            (min(float(p.x) for p in pts), min(float(p.y) for p in pts), min(float(p.z) for p in pts)),
            (max(float(p.x) for p in pts), max(float(p.y) for p in pts), max(float(p.z) for p in pts)),
        )


def _entity_origin(ent: Entity) -> tuple[float, float, float] | None:
    return _math_parse_vec3_opt(str(ent.get("origin", "")))


def _entity_angles(ent: Entity) -> tuple[float, float, float]:
    return _math_parse_vec3(str(ent.get("angles", "")))


def _fmt_origin(pt: tuple[float, float, float]) -> str:
    return _math_fmt_vec3(pt, decimals=2)


def _transform_local_aabb(
    local_bb: tuple[tuple[float, float, float], tuple[float, float, float]],
    origin: tuple[float, float, float],
    angles: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    ang = Angle(float(angles[0]), float(angles[1]), float(angles[2]))
    orig_v = Vec(float(origin[0]), float(origin[1]), float(origin[2]))
    lmin, lmax = local_bb
    xs = [orig_v.x]
    ys = [orig_v.y]
    zs = [orig_v.z]
    for cx in (lmin[0], lmax[0]):
        for cy in (lmin[1], lmax[1]):
            for cz in (lmin[2], lmax[2]):
                w = (Vec(cx, cy, cz) @ ang) + orig_v
                xs.append(float(w.x))
                ys.append(float(w.y))
                zs.append(float(w.z))
    return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)))


def _resolve_instance_vmf_path(raw_file: str, base_vmf_path: Path | None) -> Path | None:
    cleaned = str(raw_file or "").strip().replace("\\", "/")
    if not cleaned:
        return None
    rel = Path(cleaned)
    variants = [rel] if rel.suffix.lower() == ".vmf" else [rel, Path(f"{cleaned}.vmf")]
    candidates: list[Path] = []
    for var in variants:
        if var.is_absolute():
            candidates.append(var)
        elif base_vmf_path is not None:
            candidates.append(base_vmf_path.parent / var)
            if base_vmf_path.parent.parent != base_vmf_path.parent:
                candidates.append(base_vmf_path.parent.parent / var)
    for cand in candidates:
        try:
            if cand.is_file():
                return cand.resolve()
        except OSError:
            continue
    return None


def _load_instance_local_aabb(
    sub_vmf_path: Path,
    cache: dict[Path, tuple[tuple[float, float, float], tuple[float, float, float]] | None],
    *,
    visited: frozenset[Path] = frozenset(),
    depth: int = 0,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    if sub_vmf_path in cache:
        return cache[sub_vmf_path]
    if sub_vmf_path in visited or depth > 6:
        return None
    try:
        text = sub_vmf_path.read_text(encoding="utf-8", errors="replace")
        with c_numeric_locale():
            sub_vmf = VMF.parse(Keyvalues.parse(text, str(sub_vmf_path)))
    except Exception:
        cache[sub_vmf_path] = None
        return None

    acc: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    for sol in sub_vmf.brushes:
        acc = _merge_aabb(acc, _solid_bbox(sol))
    next_visited = visited | {sub_vmf_path}
    for ent in sub_vmf.entities:
        cls_l = str(ent.get("classname", "")).strip().lower()
        if cls_l == "func_instance":
            nested_bb = _resolve_func_instance_world_bbox(
                ent,
                source_vmf_path=sub_vmf_path,
                cache=cache,
                visited=next_visited,
                depth=depth + 1,
            )
            if nested_bb is None:
                # Unresolvable nested instance: cannot prove containment safely.
                cache[sub_vmf_path] = None
                return None
            acc = _merge_aabb(acc, nested_bb)
            continue
        if ent.solids:
            acc = _merge_aabb(acc, _entity_solids_bbox(ent.solids))
        orig = _entity_origin(ent)
        if orig is not None:
            acc = _merge_aabb(acc, (orig, orig))

    result = acc if acc is not None else ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    cache[sub_vmf_path] = result
    return result


def _resolve_func_instance_world_bbox(
    ent: Entity,
    *,
    source_vmf_path: Path | None,
    cache: dict[Path, tuple[tuple[float, float, float], tuple[float, float, float]] | None],
    visited: frozenset[Path] = frozenset(),
    depth: int = 0,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    orig = _entity_origin(ent)
    if orig is None:
        return None
    sub_path = _resolve_instance_vmf_path(str(ent.get("file", "")), source_vmf_path)
    if sub_path is None:
        return None
    local_bb = _load_instance_local_aabb(sub_path, cache, visited=visited, depth=depth)
    if local_bb is None:
        return None
    return _transform_local_aabb(local_bb, orig, _entity_angles(ent))


def _reanchor_origin_inside_cordon(
    orig: tuple[float, float, float],
    brush_bb: tuple[tuple[float, float, float], tuple[float, float, float]],
    snapped: VmfCordonBox,
    *,
    pad_hu: float = 8.0,
) -> tuple[float, float, float]:
    """Clamp an exterior brush-entity origin strictly inside the sealed cordon interior."""
    coords: list[float] = []
    for axis in range(3):
        lo_in = float(snapped.min_xyz[axis]) + pad_hu
        hi_in = float(snapped.max_xyz[axis]) - pad_hu
        if lo_in > hi_in:
            coords.append(0.5 * (float(snapped.min_xyz[axis]) + float(snapped.max_xyz[axis])))
            continue
        ov_lo = max(lo_in, float(brush_bb[0][axis]))
        ov_hi = min(hi_in, float(brush_bb[1][axis]))
        if ov_lo <= ov_hi:
            coords.append(max(ov_lo, min(ov_hi, float(orig[axis]))))
        else:
            coords.append(max(lo_in, min(hi_in, float(orig[axis]))))
    return (round(coords[0], 1), round(coords[1], 1), round(coords[2], 1))


def _entity_solids_bbox(solids: Iterable[Solid]) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    mins: list[tuple[float, float, float]] = []
    maxs: list[tuple[float, float, float]] = []
    for sol in solids:
        bb = _solid_bbox(sol)
        if bb is not None:
            mins.append(bb[0])
            maxs.append(bb[1])
    if not mins:
        return None
    return (
        (min(m[0] for m in mins), min(m[1] for m in mins), min(m[2] for m in mins)),
        (max(m[0] for m in maxs), max(m[1] for m in maxs), max(m[2] for m in maxs)),
    )


def _snap_down(v: float, grid: int = 16) -> int:
    return int(_math_snap_down(v, grid))


def _snap_up(v: float, grid: int = 16) -> int:
    return int(_math_snap_up(v, grid))


def _clamp_int(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(v)))


def _estimate_interior_spawn_z(
    kept_solids: list[Solid],
    cx: float,
    cy: float,
    z0: int,
    z1: int,
) -> float:
    """Pick a valid interior spawn Z above the highest floor solid near (cx, cy) inside [z0, z1]."""
    best_floor: float | None = None
    for sol in kept_solids:
        bb = _solid_bbox(sol)
        if bb is None:
            continue
        smin, smax = bb
        # Ignore full-height walls/ceilings; look for ground/floor slabs overlapping center
        if smin[0] <= cx + 192.0 and smax[0] >= cx - 192.0 and smin[1] <= cy + 192.0 and smax[1] >= cy - 192.0:
            top_z = float(smax[2])
            if z0 <= top_z <= z1 - 128.0:
                if best_floor is None or top_z > best_floor:
                    best_floor = top_z
    if best_floor is not None:
        return round(min(float(z1 - 96), max(float(z0 + 32), best_floor + 48.0)), 1)
    return round(min(float(z1 - 96), float(z0 + 64)), 1)


def _enforce_hard_fog_rules(
    vmf: VMF,
    interior_origin: str,
    width_hu: float,
    depth_hu: float,
    height_hu: float,
) -> None:
    """Guarantee Hard Source Engine Rules on env_fog_controller and any retained sky_camera."""
    safe_farz = int(max(DEFAULT_SAFE_FARZ_HU, compute_safe_farz_hu(width_hu, depth_hu, height_hu)))
    fog_ent = next(
        (e for e in vmf.entities if str(e.get("classname", "")).strip().lower() == "env_fog_controller"),
        None,
    )
    if fog_ent is None:
        fog_ent = vmf.create_ent(
            classname="env_fog_controller",
            origin=interior_origin,
            fogenable="1",
            spawnflags="1",
            fogstart="2500",
            fogend="14000",
            fogmaxdensity="0.85",
            fogcolor="180 198 214",
            farz=str(safe_farz),
        )
    else:
        fog_ent["fogenable"] = "1"
        try:
            flags = int(round(float(str(fog_ent.get("spawnflags", "0") or "0"))))
        except ValueError:
            flags = 0
        fog_ent["spawnflags"] = str(flags | 1)
        try:
            cur_farz = float(str(fog_ent.get("farz", "-1") or "-1"))
        except ValueError:
            cur_farz = -1.0
        if cur_farz < float(safe_farz):
            fog_ent["farz"] = str(safe_farz)

    # Any retained sky_camera MUST carry 1:1 undivided world-unit fogstart/fogend
    f_start = str(fog_ent.get("fogstart", "2500") or "2500")
    f_end = str(fog_ent.get("fogend", "14000") or "14000")
    for ent in vmf.entities:
        if str(ent.get("classname", "")).strip().lower() == "sky_camera":
            ent["fogenable"] = "1"
            ent["fogstart"] = f_start
            ent["fogend"] = f_end


def apply_cordon_region_to_vmf(
    vmf: VMF,
    cordon: VmfCordonBox,
    *,
    ensure_test_spawns: bool = True,
    source_vmf_path: str | Path | None = None,
) -> VmfCordonExportSummary:
    """Slice *vmf* to *cordon*, seal all 6 faces with leak-proof ``TOOLS/TOOLSSKYBOX``, and ensure spawns."""
    src_vmf = Path(source_vmf_path).resolve() if source_vmf_path is not None else None
    instance_bounds_cache: dict[
        Path, tuple[tuple[float, float, float], tuple[float, float, float]] | None
    ] = {}
    thick = max(32, int(round(cordon.skybox_thickness_hu or DEFAULT_CORDON_SKYBOX_THICKNESS_HU)))
    lim = 16384 - thick - 32
    x0 = _clamp_int(_snap_down(cordon.min_xyz[0], 16), -lim, lim - 512)
    y0 = _clamp_int(_snap_down(cordon.min_xyz[1], 16), -lim, lim - 512)
    z0 = _clamp_int(_snap_down(cordon.min_xyz[2], 16), -lim, lim - 384)
    x1 = _clamp_int(_snap_up(cordon.max_xyz[0], 16), x0 + 512, lim)
    y1 = _clamp_int(_snap_up(cordon.max_xyz[1], 16), y0 + 512, lim)
    z1 = _clamp_int(_snap_up(cordon.max_xyz[2], 16), z0 + 384, lim)

    snapped = VmfCordonBox(
        enabled=True,
        min_xyz=(float(x0), float(y0), float(z0)),
        max_xyz=(float(x1), float(y1), float(z1)),
        skybox_thickness_hu=float(thick),
    )
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    ctrl_z = min(float(z1 - 48), max(float(z0 + 48), 0.5 * (z0 + z1)))
    interior_origin = f"{cx:.0f} {cy:.0f} {ctrl_z:.0f}"

    # 1) Filter world brushes & displacements
    kept_brushes: list[Solid] = []
    removed_world = 0
    for sol in list(vmf.brushes):
        bb = _solid_bbox(sol)
        if bb is not None and snapped.intersects_aabb(bb[0], bb[1]):
            kept_brushes.append(sol)
        else:
            removed_world += 1
    vmf.brushes[:] = kept_brushes

    # 2) Filter entities while preserving global controllers (re-anchored inside sealed hull)
    kept_entities: list[Entity] = []
    removed_entities = 0
    excluded_instances = 0
    reanchored_brush_origins = 0
    has_be_spawn = False
    has_nf_spawn = False

    for ent in list(vmf.entities):
        cls_l = str(ent.get("classname", "")).strip().lower()
        if cls_l in CORDON_PRESERVED_GLOBAL_CLASSES:
            if not ent.solids:
                orig = _entity_origin(ent)
                if orig is None or not snapped.contains_point(orig, pad_hu=-16.0):
                    ent["origin"] = interior_origin
            else:
                bb = _entity_solids_bbox(ent.solids)
                orig = _entity_origin(ent)
                if bb is not None and orig is not None and not snapped.contains_point(orig, pad_hu=-4.0):
                    ent["origin"] = _fmt_origin(_reanchor_origin_inside_cordon(orig, bb, snapped, pad_hu=8.0))
                    reanchored_brush_origins += 1
            kept_entities.append(ent)
            continue

        if cls_l == "sky_camera":
            # Only keep sky_camera if its 3D skybox origin lies inside the sealed cordon box
            orig = _entity_origin(ent)
            if orig is not None and snapped.contains_point(orig, pad_hu=-16.0):
                kept_entities.append(ent)
            else:
                removed_entities += 1
            continue

        if cls_l == "func_instance":
            # Only keep func_instance if its resolved world AABB lies completely inside the sealed hull.
            inst_bb = _resolve_func_instance_world_bbox(
                ent,
                source_vmf_path=src_vmf,
                cache=instance_bounds_cache,
            )
            if (
                inst_bb is not None
                and snapped.contains_point(inst_bb[0], pad_hu=-4.0)
                and snapped.contains_point(inst_bb[1], pad_hu=-4.0)
            ):
                kept_entities.append(ent)
            else:
                removed_entities += 1
                excluded_instances += 1
            continue

        if ent.solids:
            bb = _entity_solids_bbox(ent.solids)
            if bb is not None and snapped.intersects_aabb(bb[0], bb[1]):
                orig = _entity_origin(ent)
                if orig is not None and not snapped.contains_point(orig, pad_hu=-4.0):
                    ent["origin"] = _fmt_origin(_reanchor_origin_inside_cordon(orig, bb, snapped, pad_hu=8.0))
                    reanchored_brush_origins += 1
                kept_entities.append(ent)
            else:
                removed_entities += 1
            continue

        orig = _entity_origin(ent)
        if orig is not None and snapped.contains_point(orig, pad_hu=-4.0):
            kept_entities.append(ent)
            if cls_l in _BE_SPAWN_CLASSES:
                has_be_spawn = True
            elif cls_l in _NF_SPAWN_CLASSES:
                has_nf_spawn = True
        else:
            removed_entities += 1

    vmf.entities[:] = kept_entities

    # 3) Enforce Hard Source Engine Rules on env_fog_controller & sky_camera
    _enforce_hard_fog_rules(vmf, interior_origin, float(x1 - x0), float(y1 - y0), float(z1 - z0))

    # 4) Guarantee valid interior test spawns so Empires launches straight into the region
    spawns_added = 0
    if ensure_test_spawns:
        spawn_z = _estimate_interior_spawn_z(kept_brushes, cx, cy, z0, z1)
        if not has_be_spawn:
            vmf.create_ent(
                classname="emp_info_player_imp",
                origin=f"{cx - 64.0:.0f} {cy:.0f} {spawn_z:.1f}",
                angles="0 0 0",
            )
            spawns_added += 1
        if not has_nf_spawn:
            vmf.create_ent(
                classname="emp_info_player_nf",
                origin=f"{cx + 64.0:.0f} {cy:.0f} {spawn_z:.1f}",
                angles="0 180 0",
            )
            spawns_added += 1

    # 5) Seal all 6 faces with 6 non-overlapping integer-snapped TOOLS/TOOLSSKYBOX slabs
    vg = find_or_create_visgroup(vmf, VISGROUP_MAPIRE_CORDON, _VISGROUP_CORDON_RGB)
    slab_boxes = (
        # Floor & Ceiling span full outer footprint (x0-t..x1+t, y0-t..y1+t)
        ((x0 - thick, y0 - thick, z0 - thick), (x1 + thick, y1 + thick, z0)),
        ((x0 - thick, y0 - thick, z1), (x1 + thick, y1 + thick, z1 + thick)),
        # West (-X) & East (+X) walls span inner Z (z0..z1) and full outer Y (y0-t..y1+t)
        ((x0 - thick, y0 - thick, z0), (x0, y1 + thick, z1)),
        ((x1, y0 - thick, z0), (x1 + thick, y1 + thick, z1)),
        # South (-Y) & North (+Y) walls fit cleanly between West & East walls (x0..x1, z0..z1)
        ((x0, y0 - thick, z0), (x1, y0, z1)),
        ((x0, y1, z0), (x1, y1 + thick, z1)),
    )
    seal_ids: list[int] = []
    for pmin, pmax in slab_boxes:
        prism = vmf.make_prism(Vec(*pmin), Vec(*pmax), mat=SKYBOX_MATERIAL)
        prism.solid.editor_color = Vec(*_VISGROUP_CORDON_RGB)
        prism.solid.visgroup_ids.add(vg.id)
        vmf.add_brush(prism.solid)
        seal_ids.append(int(prism.solid.id))

    return VmfCordonExportSummary(
        applied=True,
        snapped_min_xyz=(x0, y0, z0),
        snapped_max_xyz=(x1, y1, z1),
        kept_world_solids=len(kept_brushes),
        removed_world_solids=removed_world,
        kept_entities=len(kept_entities),
        removed_entities=removed_entities,
        skybox_seal_solids_added=len(seal_ids),
        test_spawns_added=spawns_added,
        visgroup_id=int(vg.id),
        visgroup_name=str(vg.name),
        seal_world_solid_ids=tuple(sorted(seal_ids)),
        excluded_instances=excluded_instances,
        reanchored_brush_origins=reanchored_brush_origins,
    )


__all__ = [
    "CORDON_PRESERVED_GLOBAL_CLASSES",
    "SKYBOX_MATERIAL",
    "VISGROUP_MAPIRE_CORDON",
    "VmfCordonExportSummary",
    "apply_cordon_region_to_vmf",
]
