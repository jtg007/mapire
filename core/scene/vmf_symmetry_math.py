"""Pure-core 2D/3D mirror math, Empires faction swapping, and geometry reflection helpers.

Extracted from :mod:`core.scene.vmf_symmetry` (Etappe 4a.0) with zero behavioral
changes to keep all scene-symmetry modules well below the 1,000-line guardrail.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

import numpy as np

from ..mprefab import (
    MprefabDefinition,
    VmfMprefabInstance,
    resolve_mprefab_counterpart_asset_id,
)
from .vmf_io_types import parse_connection_spec
from .vmf_math import (
    fmt_vec3 as _fmt_vec3,
    matrix_to_source_angles,
    normalize_angle_deg,
    parse_vec3_opt as _parse_vec3_opt,
    source_angles_to_matrix,
)

if TYPE_CHECKING:
    from ..convex_brush import ConvexBrush
    from .overlay import VmfBlockVolume
    from .vmf_balance_audit import VmfMirrorAxis

_SKIP_COPY_KEYS = frozenset({"classname", "origin", "angles", "model", "hammerid"})
ENTITY_LINK_KV_KEYS: frozenset[str] = frozenset(("targetname", "nextkey", "target", "altpath", "parentname"))
PRESERVE_Z_MIRROR_CLASSES: frozenset[str] = frozenset(("move_rope", "keyframe_rope", "path_track"))


def _xy_near(ax: float, ay: float, bx: float, by: float, tol_hu: float) -> bool:
    dx, dy = float(ax) - float(bx), float(ay) - float(by)
    return dx * dx + dy * dy <= float(tol_hu) * float(tol_hu)


def _pts_centroid_xy(pts: Sequence[tuple[float, float]]) -> tuple[float, float]:
    n = float(len(pts))
    return (sum(float(p[0]) for p in pts) / n, sum(float(p[1]) for p in pts) / n)


def _vol_centroid_xy(vol: Any) -> tuple[float, float]:
    if vol.points_xy and len(vol.points_xy) >= 3:
        return _pts_centroid_xy(vol.points_xy)
    return (
        0.5 * (float(vol.bounds_min[0]) + float(vol.bounds_max[0])),
        0.5 * (float(vol.bounds_min[1]) + float(vol.bounds_max[1])),
    )


# ---------------------------------------------------------------------- 2D & 3D Mirror Math


def mirror_point_and_yaw(
    x: float,
    y: float,
    yaw_deg: float,
    axis: VmfMirrorAxis,
) -> tuple[float, float, float]:
    """Mirror a 2D point ``(x, y)`` and Source ``yaw_deg`` across *axis*."""
    cx, cy = float(axis.center_x), float(axis.center_y)
    dx, dy = float(x) - cx, float(y) - cy
    if axis.mode == "mirror_x":
        return (round(cx - dx, 4), round(float(y), 4), round(normalize_angle_deg(180.0 - float(yaw_deg)), 4))
    if axis.mode == "mirror_y":
        return (round(float(x), 4), round(cy - dy, 4), round(normalize_angle_deg(-float(yaw_deg)), 4))
    if axis.mode == "point_180":
        return (round(cx - dx, 4), round(cy - dy, 4), round(normalize_angle_deg(float(yaw_deg) + 180.0), 4))
    ux, uy = axis.axis_direction_xy()
    proj = dx * ux + dy * uy
    rx, ry = 2.0 * proj * ux - dx, 2.0 * proj * uy - dy
    return (round(cx + rx, 4), round(cy + ry, 4), round(normalize_angle_deg(2.0 * float(axis.angle_deg) - float(yaw_deg)), 4))


def _mirror_reflection_matrix_3d(axis: VmfMirrorAxis) -> tuple[np.ndarray, bool]:
    if axis.mode == "point_180":
        return np.diag([-1.0, -1.0, 1.0]), False
    if axis.mode == "mirror_x":
        return np.diag([-1.0, 1.0, 1.0]), True
    if axis.mode == "mirror_y":
        return np.diag([1.0, -1.0, 1.0]), True
    ux, uy = axis.axis_direction_xy()
    n = np.array([-uy, ux, 0.0], dtype=np.float64)
    return (np.eye(3, dtype=np.float64) - 2.0 * np.outer(n, n)), True


def mirror_angles_3d(
    angles_pyr: Sequence[float],
    axis: VmfMirrorAxis,
) -> tuple[float, float, float]:
    """Reflect full 3D Source ``QAngle(pitch, yaw, roll)`` geometrically across *axis* (``det = +1``)."""
    r_mat = source_angles_to_matrix(angles_pyr)
    m_mat, is_refl = _mirror_reflection_matrix_3d(axis)
    r_new = (m_mat @ r_mat @ np.diag([1.0, -1.0, 1.0])) if is_refl else (m_mat @ r_mat)
    return matrix_to_source_angles(r_new)


def mirror_xy_points(
    points_xy: Sequence[tuple[float, float]],
    axis: VmfMirrorAxis,
) -> tuple[tuple[float, float], ...]:
    """Mirror a sequence of 2D points across *axis*."""
    return tuple(
        (mirror_point_and_yaw(px, py, 0.0, axis)[0], mirror_point_and_yaw(px, py, 0.0, axis)[1])
        for px, py in points_xy
    )


# ---------------------------------------------------------------------- Faction & Counterpart Swapping


def swap_faction_code(faction: str | None) -> str | None:
    if faction == "BE":
        return "NF"
    if faction == "NF":
        return "BE"
    return faction


def swap_empires_faction_classname(classname: str) -> str:
    """Swap Brenodi Empire (``imp``) <-> Northern Faction (``nf``) tokens in an Empires classname."""
    c = str(classname or "")
    cl = c.lower()
    if "_imp_" in cl:
        idx = cl.index("_imp_")
        return c[:idx] + "_nf_" + c[idx + 5 :]
    if "_nf_" in cl:
        idx = cl.index("_nf_")
        return c[:idx] + "_imp_" + c[idx + 4 :]
    if cl.endswith("_imp"):
        return c[:-4] + "_nf"
    if cl.endswith("_nf"):
        return c[:-3] + "_imp"
    return c


def swap_empires_faction_model(model: str) -> str:
    """Swap Empires BE <-> NF StudioMDL asset paths cleanly when mirroring faction entities."""
    m = str(model or "")
    if not m:
        return ""
    ml = m.replace("\\", "/").lower()
    if "models/imperial/" in ml:
        return ml.replace("models/imperial/", "models/nf/").replace("/imp_", "/nf_")
    if "models/nf/" in ml:
        return ml.replace("models/nf/", "models/imperial/").replace("/nf_", "/imp_")
    return m


def swap_empires_faction_keyvalues(
    classname: str,
    keyvalues: Sequence[tuple[str, str]],
    *,
    suffix_targetname: bool = True,
) -> tuple[tuple[str, str], ...]:
    """Swap team ownership / targetname suffixes for mirrored Empires entities."""
    cl = classname.strip().lower()
    out: list[tuple[str, str]] = []
    for k, v in keyvalues:
        kl, val = str(k).lower(), str(v)
        if cl == "emp_cap_point" and kl == "teamowner":
            val = "2" if val == "1" else ("1" if val == "2" else val)
        elif suffix_targetname and kl == "targetname" and val:
            val = f"{val}_sym"
        out.append((str(k), val))
    return tuple(out)


def _swap_targetname_faction_token(name: str) -> str:
    raw = str(name or "")
    low = raw.lower()
    for a, b in (("be_", "nf_"), ("nf_", "be_"), ("imp_", "nf_")):
        if low.startswith(a):
            return b + raw[len(a):]
    for a, b in (("_be_", "_nf_"), ("_nf_", "_be_"), ("_imp_", "_nf_")):
        idx = low.find(a)
        if idx >= 0:
            return raw[:idx] + b + raw[idx + len(a):]
    for a, b in (("_be", "_nf"), ("_nf", "_be"), ("_imp", "_nf")):
        if low.endswith(a):
            return raw[: -len(a)] + b
    return raw


def build_mirrored_targetname_map(
    source_names: Iterable[str],
    existing_names: Iterable[str] = (),
    *,
    swap_faction: bool = True,
) -> dict[str, str]:
    """Build deterministic collision-free ``lower(src_name) -> mirrored_name`` map for mirrored chains."""
    used: set[str] = {str(n).strip().lower() for n in existing_names if str(n).strip()}
    ordered: list[str] = []
    seen_src: set[str] = set()
    for raw in source_names:
        s = str(raw or "").strip()
        sl = s.lower()
        if not s or sl in seen_src:
            continue
        seen_src.add(sl)
        used.add(sl)
        ordered.append(s)

    rename_map: dict[str, str] = {}
    for src in ordered:
        cand = _swap_targetname_faction_token(src) if swap_faction else src
        if cand.lower() == src.lower() or cand.lower() in used:
            base = src[:-4] if src.lower().endswith("_sym") else src
            cand = f"{base}_sym"
            idx = 2
            while cand.lower() in used:
                cand = f"{base}_sym{idx}"
                idx += 1
        used.add(cand.lower())
        rename_map[src.lower()] = cand
    return rename_map


def prepare_mirrored_entity_rename_context(
    doc: Any,
    entities: Sequence[tuple[Any, ...]],
    brushes: Sequence[Any],
    *,
    swap_faction: bool,
) -> tuple[dict[str, str], set[str]]:
    """Collect mirrored targetnames + turning ``func_tracktrain`` names across entities & brush entities."""
    src_bents = {e.brush_entity_id: e for e in doc.brush_entities}
    mir_bent_ids = {b.brush_entity_id for b in brushes if b.brush_entity_id and b.brush_entity_id in src_bents}
    src_names: list[str] = [src_bents[eid].targetname for eid in sorted(mir_bent_ids) if src_bents[eid].targetname]
    turning_trains: set[str] = set()
    for eid in mir_bent_ids:
        be = src_bents[eid]
        if be.classname.lower() == "func_tracktrain" and be.targetname:
            try:
                sf = int(round(float(be.get_property("spawnflags", "0") or "0")))
            except ValueError:
                sf = 0
            if not (sf & 2) and be.get_property("orientationtype", "").strip() != "0":
                turning_trains.add(be.targetname.lower())
    for item in entities:
        for k, v in item[5]:
            if str(k).strip().lower() == "targetname" and str(v).strip():
                src_names.append(str(v).strip())
    existing_names = [e.targetname for e in doc.brush_entities if e.targetname]
    for ae in doc.added_entities:
        for k, v in ae.keyvalues:
            if str(k).strip().lower() == "targetname" and str(v).strip():
                existing_names.append(str(v).strip())
    return build_mirrored_targetname_map(src_names, existing_names, swap_faction=swap_faction), turning_trains


def rewrite_mirrored_link_keyvalues(
    keyvalues: Sequence[tuple[str, str]],
    rename_map: Mapping[str, str],
) -> tuple[tuple[str, str], ...]:
    """Rewrite ``targetname``/``NextKey``/``target``/``altpath``/``parentname`` using *rename_map*."""
    if not rename_map or not keyvalues:
        return tuple((str(k), str(v)) for k, v in keyvalues)
    out: list[tuple[str, str]] = []
    for k, v in keyvalues:
        ks, vs = str(k), str(v)
        if ks.strip().lower() in ENTITY_LINK_KV_KEYS:
            mapped = rename_map.get(vs.strip().lower())
            if mapped is not None:
                vs = mapped
        out.append((ks, vs))
    return tuple(out)


def rewrite_mirrored_connections(
    connections: Sequence[tuple[str, str]],
    rename_map: Mapping[str, str],
) -> tuple[tuple[str, str], ...]:
    """Rewrite Entity I/O output targets pointing into *rename_map* so mirrored I/O stays local."""
    if not rename_map or not connections:
        return tuple((str(o), str(s)) for o, s in connections)
    out: list[tuple[str, str]] = []
    for out_name, spec in connections:
        parsed = parse_connection_spec(str(out_name), str(spec))
        if parsed is None:
            out.append((str(out_name), str(spec)))
            continue
        mapped = rename_map.get(parsed.target.strip().lower())
        if mapped is not None:
            out.append(replace(parsed, target=mapped).as_pair())
        else:
            out.append(parsed.as_pair())
    return tuple(out)


def mirror_info_overlay_keyvalues(
    keyvalues: Sequence[tuple[str, str]],
    origin: tuple[float, float, float],
    axis: VmfMirrorAxis,
    mirrored_origin: tuple[float, float, float],
) -> tuple[tuple[str, str], ...]:
    """Reflect ``info_overlay`` basis vectors & 4-corner ``uv0..uv3`` across *axis* and clear stale ``sides``."""
    m_mat, is_refl = _mirror_reflection_matrix_3d(axis)
    kvs_list = list(keyvalues)
    ci = {str(k).strip().lower(): str(v) for k, v in kvs_list}
    basis_n = _parse_vec3_opt(ci.get("basisnormal", ""))
    basis_u = _parse_vec3_opt(ci.get("basisu", ""))
    basis_v = _parse_vec3_opt(ci.get("basisv", ""))

    def _xform_vec(v: tuple[float, float, float]) -> tuple[float, float, float]:
        r = m_mat @ np.array([float(v[0]), float(v[1]), float(v[2])], dtype=np.float64)
        return (float(r[0]), float(r[1]), float(r[2]))

    uv_parsed = [_parse_vec3_opt(ci.get(f"uv{i}", "")) for i in range(4)]
    uv_remapped: dict[str, str] = {}
    if is_refl and all(pt is not None for pt in uv_parsed):
        reflected_uv = [(-pt[0], pt[1], pt[2]) for pt in uv_parsed if pt is not None]
        # Swap (0<->3, 1<->2) to preserve Valve CW winding & continuous +V road ribbon tiling.
        for idx_uv, pt in enumerate((reflected_uv[3], reflected_uv[2], reflected_uv[1], reflected_uv[0])):
            uv_remapped[f"uv{idx_uv}"] = _fmt_vec3(pt, decimals=4)

    out: list[tuple[str, str]] = []
    seen_origin = False
    for k, v in kvs_list:
        kl = str(k).strip().lower()
        if kl == "sides":
            # Force deterministic fresh side-ID binding on export for the mirrored location.
            continue
        if kl == "basisorigin":
            seen_origin = True
            out.append((str(k), _fmt_vec3(mirrored_origin, decimals=4)))
        elif kl == "basisnormal" and basis_n is not None:
            out.append((str(k), _fmt_vec3(_xform_vec(basis_n), decimals=6)))
        elif kl == "basisu" and basis_u is not None:
            ru = _xform_vec(basis_u)
            if is_refl:
                ru = (-ru[0], -ru[1], -ru[2])
            out.append((str(k), _fmt_vec3(ru, decimals=6)))
        elif kl == "basisv" and basis_v is not None:
            out.append((str(k), _fmt_vec3(_xform_vec(basis_v), decimals=6)))
        elif kl in uv_remapped:
            out.append((str(k), uv_remapped[kl]))
        elif kl in ("uv0", "uv1", "uv2", "uv3"):
            uv_pt = _parse_vec3_opt(str(v))
            if uv_pt is not None and is_refl:
                out.append((str(k), _fmt_vec3((-uv_pt[0], uv_pt[1], uv_pt[2]), decimals=4)))
            else:
                out.append((str(k), str(v)))
        else:
            out.append((str(k), str(v)))
    if not seen_origin and (basis_n is not None or basis_u is not None):
        out.append(("BasisOrigin", _fmt_vec3(mirrored_origin, decimals=4)))
    del origin
    return tuple(out)


def swap_mprefab_asset_id_prefix(asset_id: str) -> str:
    """Swap ``be_`` <-> ``nf_`` asset ID prefixes (or return unchanged for neutral assets)."""
    aid = str(asset_id or "")
    low = aid.lower()
    if low.startswith("be_"):
        return "nf_" + aid[3:]
    if low.startswith("nf_"):
        return "be_" + aid[3:]
    return aid


def mprefab_counterpart_candidates(asset_id: str) -> frozenset[str]:
    """Return both original and faction-swapped asset IDs for symmetric partner lookup."""
    aid = str(asset_id or "")
    swapped = swap_mprefab_asset_id_prefix(aid)
    return frozenset((aid, swapped)) if swapped != aid else frozenset((aid,))


def resolve_mirrored_mprefab_asset_id(
    asset_id: str,
    definitions_by_id: Mapping[str, MprefabDefinition] | None,
    *,
    axis: VmfMirrorAxis,
    explicit_counterpart: str = "",
) -> str:
    """Resolve the mirrored ``.mprefab`` asset ID strictly respecting ``axis.swap_faction``."""
    if not axis.swap_faction:
        return str(asset_id)
    if definitions_by_id:
        return resolve_mprefab_counterpart_asset_id(
            asset_id, definitions_by_id, explicit_counterpart=explicit_counterpart
        )
    if explicit_counterpart:
        return str(explicit_counterpart)
    return swap_mprefab_asset_id_prefix(asset_id)


def mirror_mprefab_instance_spec(
    mp: VmfMprefabInstance,
    *,
    new_instance_id: str,
    origin: tuple[float, float, float],
    angles: tuple[float, float, float],
    axis: VmfMirrorAxis,
    definitions_by_id: Mapping[str, MprefabDefinition] | None = None,
) -> VmfMprefabInstance:
    """Construct a mirrored ``VmfMprefabInstance`` honoring ``axis.swap_faction`` and 3D angles."""
    if not axis.swap_faction:
        return replace(mp, instance_id=new_instance_id, origin=origin, angles=angles)
    def_map = definitions_by_id or {}
    src_def = def_map.get(mp.asset_id)
    partner_id = resolve_mirrored_mprefab_asset_id(
        mp.asset_id,
        def_map,
        axis=axis,
        explicit_counterpart=src_def.counterpart_asset_id if src_def is not None else "",
    )
    partner_def = def_map.get(partner_id)
    if partner_def is not None:
        return replace(
            VmfMprefabInstance.from_definition(
                new_instance_id,
                partner_def,
                origin,
                yaw_degrees=angles[1],
                scale=mp.scale,
                skin=mp.skin,
                solid=mp.solid,
                emit_vis_blockers=mp.emit_vis_blockers,
                emit_zones=mp.emit_zones,
                label=mp.label,
            ),
            angles=angles,
        )
    swapped_model = mp.model_path.replace(mp.asset_id, partner_id) if partner_id != mp.asset_id else mp.model_path
    swapped_bundle = mp.bundle_path.replace(mp.asset_id, partner_id) if partner_id != mp.asset_id else mp.bundle_path
    return replace(
        mp,
        instance_id=new_instance_id,
        asset_id=partner_id,
        model_path=swapped_model,
        bundle_path=swapped_bundle,
        origin=origin,
        angles=angles,
    )


def mirror_block_volume_geometry(
    vol: VmfBlockVolume,
    axis: VmfMirrorAxis,
    *,
    new_volume_id: str,
) -> VmfBlockVolume:
    """Mirror a box or polygon :class:`VmfBlockVolume` across *axis*, swapping team iff ``axis.swap_faction``."""
    if vol.points_xy:
        mpts = mirror_xy_points(vol.points_xy, axis)
        xs, ys = [p[0] for p in mpts], [p[1] for p in mpts]
        bmin, bmax = (min(xs), min(ys), vol.bounds_min[2]), (max(xs), max(ys), vol.bounds_max[2])
    else:
        mpts = ()
        c0 = mirror_point_and_yaw(vol.bounds_min[0], vol.bounds_min[1], 0.0, axis)
        c1 = mirror_point_and_yaw(vol.bounds_max[0], vol.bounds_max[1], 0.0, axis)
        bmin = (min(c0[0], c1[0]), min(c0[1], c1[1]), vol.bounds_min[2])
        bmax = (max(c0[0], c1[0]), max(c0[1], c1[1]), vol.bounds_max[2])
    mteam = (swap_faction_code(vol.team) or vol.team) if axis.swap_faction else vol.team
    return replace(vol, volume_id=new_volume_id, bounds_min=bmin, bounds_max=bmax, points_xy=mpts, team=mteam)


def _sample_mirrored_z(
    surface: Any,
    src_xyz: tuple[float, float, float],
    mx: float,
    my: float,
    *,
    ground_snap: bool = True,
    preserve_height_offset: bool = True,
) -> float:
    if not ground_snap:
        return float(src_xyz[2])
    hit = surface.sample_ground(mx, my, ref_z=src_xyz[2])
    if hit is None:
        return float(src_xyz[2])
    if not preserve_height_offset:
        return float(hit.z)
    src_hit = surface.sample_ground(src_xyz[0], src_xyz[1], ref_z=src_xyz[2])
    z_off = (float(src_xyz[2]) - float(src_hit.z)) if src_hit is not None else 0.0
    if not (-128.0 <= z_off <= 128.0):
        z_off = 0.0
    return float(hit.z + z_off)


def _sync_mirrored_light_pitch_kv(
    classname: str,
    angles_pyr: tuple[float, float, float],
    kvs: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, str], ...]:
    """Keep light_spot / light_environment ``pitch`` KV synchronized with mirrored ``angles[0]``."""
    from .vmf_lights import sync_source_light_pitch_kvs

    return sync_source_light_pitch_kvs(classname, angles_pyr, kvs)


def mirror_convex_brush_geometry(
    brush: ConvexBrush,
    axis: VmfMirrorAxis,
    *,
    new_brush_id: str,
) -> ConvexBrush:
    """Reflect a 3D :class:`ConvexBrush` across *axis* preserving closed half-space winding & Texture-Lock."""
    m_mat, _is_refl = _mirror_reflection_matrix_3d(axis)
    pivot = (float(axis.center_x), float(axis.center_y), 0.0)
    return brush.transformed(m_mat, (0.0, 0.0, 0.0), pivot=pivot, texture_lock=True, new_brush_id=new_brush_id)


__all__ = [
    "ENTITY_LINK_KV_KEYS",
    "PRESERVE_Z_MIRROR_CLASSES",
    "_SKIP_COPY_KEYS",
    "_mirror_reflection_matrix_3d",
    "_pts_centroid_xy",
    "_sample_mirrored_z",
    "_sync_mirrored_light_pitch_kv",
    "_vol_centroid_xy",
    "_xy_near",
    "build_mirrored_targetname_map",
    "mirror_angles_3d",
    "mirror_block_volume_geometry",
    "mirror_convex_brush_geometry",
    "mirror_info_overlay_keyvalues",
    "mirror_mprefab_instance_spec",
    "mirror_point_and_yaw",
    "mirror_xy_points",
    "mprefab_counterpart_candidates",
    "prepare_mirrored_entity_rename_context",
    "resolve_mirrored_mprefab_asset_id",
    "rewrite_mirrored_connections",
    "rewrite_mirrored_link_keyvalues",
    "swap_empires_faction_classname",
    "swap_empires_faction_keyvalues",
    "swap_empires_faction_model",
    "swap_faction_code",
    "swap_mprefab_asset_id_prefix",
]
