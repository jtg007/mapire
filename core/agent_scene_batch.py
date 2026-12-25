"""Pure-core ACID all-or-nothing 1-Undo scene batch validator & transaction builder.

Validates every step against a candidate ``VmfOverlayDocument`` (VMF mode) or
candidate ``ProjectState`` (procedural mode via :mod:`core.agent_procedural_batch`)
enforcing all Hard Source Engine Rules:
- Audited banned props rejected (``lighttree04*``, ``palms/palm01..04``, etc.)
- ``rockcliff_cluster*`` ``$ssbump`` skin 0 rejected
- Foliage props enforce ``disableselfshadowing="1"`` and ``ignorenormals="1"``
- ``env_fog_controller`` / atmosphere enforces ``farz >= 49152`` (never ``-1``/``<=0``),
  ``fogenable="1"``, ``spawnflags="1"`` (Master), and undivided ``sky_camera`` fog sync
- Entity I/O rejects ``,`` and ESC (``\\x1b``) delimiters
- Coordinates & zones clamped/validated inside ``±16288 HU`` with 16-HU VIS grid snap

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, Callable, Mapping, Sequence

from .abyss_cloud_ops import ABYSS_AND_SKYBOX_BATCH_OPS, apply_abyss_and_skybox_vmf_step
from .agent_batch_bvh_sync import (
    CandidateBackendView,
    resolve_step_axis_and_mode,
    should_ground_snap_placement,
    sync_candidate_surface_after_step,
)
from .agent_brush_batch import CONVEX_BRUSH_BATCH_OPS, apply_convex_brush_vmf_step
from .agent_brush_entity_batch import (
    BRUSH_ENTITY_AND_THAW_BATCH_OPS,
    apply_brush_entity_or_thaw_vmf_step,
)
from .agent_exclusive_batch import (
    EXCLUSIVE_4A_BATCH_OPS,
    apply_exclusive_4a_vmf_step,
)
from .agent_finish_batch import (
    ATMOSPHERE_FINISH_BATCH_OPS,
    apply_atmosphere_finish_vmf_step,
)
from .agent_guardians import (
    GUARDIAN_4B_BATCH_OPS,
    apply_guardian_4b_vmf_step,
)
from .agent_source_details_batch import (
    SOURCE_DETAILS_4C_BATCH_OPS,
    apply_source_details_4c_vmf_step,
)
from .agent_vmf_mutation_batch import (
    VMF_MUTATION_BATCH_OPS,
    apply_vmf_mutation_step,
)
from .agent_vis_helper_batch import (
    VIS_HELPER_BATCH_OPS,
    apply_vis_helper_vmf_step,
)
from .build_recipes import BUILD_RECIPE_BATCH_OPS, apply_expand_recipe_vmf_step
from .spline_overlay_ribbon import SPLINE_AND_STITCH_BATCH_OPS, apply_spline_and_stitch_vmf_step
from .terrain_alpine_ops import ALPINE_TERRAIN_BATCH_OPS, apply_alpine_terrain_vmf_step
from .terrain_corridor_ops import TERRAIN_SCULPT_BATCH_OPS, apply_terrain_sculpt_vmf_step
from .terrain_material_ops import TERRAIN_MATERIAL_BATCH_OPS, apply_terrain_material_vmf_step
from .agent_procedural_batch import validate_and_build_procedural_batch
from .block_zones import SOURCE_SAFE_COORD_LIMIT_HU
from .map_zones import normalize_zone_team
from .mprefab import (
    MprefabDefinition,
    VmfMprefabInstance,
    next_vmf_mprefab_id,
    upsert_vmf_mprefab,
)
from .mprefab_geometry import resolve_mprefab_world_vis_blockers
from .mprefab_scaling import validate_mprefab_scale
from .multiplayer_opt import auto_populate_prop_static_fade
from .placement_snap import (
    PlacementSnapError,
    parse_placement_snap_options,
    snap_vmf_placement,
)
from .stock_prop_scaling import (
    StockPropScaleError,
    parse_prop_skin_index,
    validate_scalable_stock_prop,
)
from .scene.interfaces import SceneObject
from .scene.overlay import AddedEntity, VmfOverlayDocument
from .scene.vmf_atmosphere import DEFAULT_SAFE_FARZ_HU, resolve_vmf_atmosphere
from .scene.vmf_audit import (
    is_banned_prop_model_path,
    is_foliage_model_path,
    is_rockcliff_cluster_skin0,
)
from .scene.vmf_backend_ops import (
    build_add_overlay_route,
    build_block_volume_box,
)
from .scene.vmf_structures import (
    VmfBrushStructure,
    next_vmf_structure_id,
    normalize_vmf_structure_kind,
    sample_grounded_origin,
    upsert_vmf_structure,
)
from .scene.vmf_symmetry import (
    mirror_angles_3d,
    mirror_mprefab_instance_spec,
    mirror_point_and_yaw,
    mirror_xy_points,
    swap_empires_faction_classname,
    swap_empires_faction_keyvalues,
    swap_empires_faction_model,
    swap_faction_code,
)

_UNSAFE_KV_CHARS = frozenset('"\r\n{}')


class BatchValidationError(ValueError):
    """Structured ACID validation error identifying the exact failing batch step."""

    def __init__(self, step_index: int, op: str, code: str, message: str) -> None:
        super().__init__(f"Step {step_index} ({op}) failed [{code}]: {message}")
        self.step_index = int(step_index)
        self.op = str(op)
        self.code = str(code)
        self.message = str(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error_code": "BATCH_VALIDATION_FAILED",
            "step_index": self.step_index,
            "op": self.op,
            "code": self.code,
            "error": self.message,
        }


def _fail(idx: int, op: str, code: str, msg: str) -> BatchValidationError:
    return BatchValidationError(idx, op, code, msg)


def _check_safe_coord(idx: int, op: str, x: float, y: float, z: float = 0.0) -> None:
    for axis, val in (("x", x), ("y", y), ("z", z)):
        if not math.isfinite(float(val)):
            raise _fail(idx, op, "NON_FINITE_COORD", f"Coordinate {axis}={val!r} is not finite.")
        if abs(float(val)) > SOURCE_SAFE_COORD_LIMIT_HU:
            raise _fail(
                idx,
                op,
                "COORD_OUT_OF_BOUNDS",
                f"Coordinate {axis}={val:g} exceeds Source safe limit ±{SOURCE_SAFE_COORD_LIMIT_HU:g} HU.",
            )


def _check_model_and_kv_rules(
    idx: int,
    op: str,
    *,
    classname: str,
    model: str | None,
    kvs: dict[str, str],
) -> None:
    eff_model = model or kvs.get("model") or ""
    if eff_model and is_banned_prop_model_path(eff_model):
        raise _fail(idx, op, "BANNED_PROP_MODEL", f"Banned broken model is forbidden: {eff_model!r}")
    skin_val = kvs.get("skin", "0")
    if eff_model and is_rockcliff_cluster_skin0(eff_model, skin_val):
        raise _fail(
            idx,
            op,
            "BANNED_ROCKCLIFF_SKIN0",
            f"rockcliff_cluster* skin 0 ($ssbump) is banned for {eff_model!r}; use skin 2.",
        )
    if eff_model and is_foliage_model_path(eff_model):
        for flag in ("disableselfshadowing", "ignorenormals"):
            cur = str(kvs.get(flag, "")).strip()
            if cur == "0":
                raise _fail(
                    idx,
                    op,
                    "FOLIAGE_VRAD_FLAG_VIOLATION",
                    f"Foliage model {eff_model!r} must have {flag}='1' (cannot be '0').",
                )
            kvs[flag] = "1"

    for k, v in kvs.items():
        if any(ch in _UNSAFE_KV_CHARS for ch in str(k)) or any(ch in _UNSAFE_KV_CHARS for ch in str(v)):
            raise _fail(idx, op, "UNSAFE_KV_CHARS", f"Keyvalue {k!r} contains forbidden VMF characters.")

    if classname.strip().lower() == "env_fog_controller":
        for k, v in kvs.items():
            kl = k.lower()
            if kl == "farz":
                try:
                    fz = float(v)
                except ValueError as exc:
                    raise _fail(idx, op, "INVALID_FARZ", f"Invalid farz value {v!r}") from exc
                if fz <= 0.0 or fz < DEFAULT_SAFE_FARZ_HU:
                    raise _fail(
                        idx,
                        op,
                        "UNSAFE_FARZ",
                        f"env_fog_controller farz={v!r} violates Hard Rule (must be >= {DEFAULT_SAFE_FARZ_HU}, never -1).",
                    )
            elif kl == "fogenable" and str(v).strip() == "0":
                raise _fail(idx, op, "UNSAFE_FOGENABLE", "env_fog_controller fogenable must be '1'.")
            elif kl == "spawnflags" and (int(float(v)) & 1) == 0:
                raise _fail(idx, op, "UNSAFE_FOG_MASTER", "env_fog_controller spawnflags must keep bit 1 (Master) set.")


def _resolve_ref_token(raw_id: str, step_ids: Mapping[str, str]) -> str:
    tok = str(raw_id or "").strip()
    if tok.startswith("$") and tok in step_ids:
        return step_ids[tok]
    return tok


def _vec3(raw: Any, idx: int, op: str, field: str, default: tuple[float, float, float] | None = None) -> tuple[float, float, float]:
    if raw is None:
        if default is not None:
            return default
        raise _fail(idx, op, "MISSING_FIELD", f"Missing required 3D vector '{field}'.")
    if isinstance(raw, Mapping):
        try:
            return (float(raw["x"]), float(raw["y"]), float(raw.get("z", 0.0)))
        except (KeyError, TypeError, ValueError) as exc:
            raise _fail(idx, op, "INVALID_VECTOR", f"Invalid '{field}' mapping: {raw!r}") from exc
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        try:
            return (float(raw[0]), float(raw[1]), float(raw[2]) if len(raw) >= 3 else 0.0)
        except (TypeError, ValueError) as exc:
            raise _fail(idx, op, "INVALID_VECTOR", f"Invalid '{field}' vector: {raw!r}") from exc
    raise _fail(idx, op, "INVALID_VECTOR", f"Expected [x, y, z] for '{field}', got {raw!r}")


def _resolve_vmf_object_in_candidate(backend: Any, doc: VmfOverlayDocument, oid: str) -> SceneObject | None:
    added = next((e for e in doc.added_entities if e.entity_id == oid), None)
    if added is not None:
        return SceneObject(
            object_id=added.entity_id,
            classname=added.classname,
            origin=added.origin,
            angles=added.angles,
            kind=added.kind,
            model=added.model,
            kv=added.keyvalues,
            hammer_id=None,
            origin_layer="overlay",
            scale=float(added.scale),
        )
    obj = backend.objects.get(oid)
    if obj is None:
        return None
    if obj.hammer_id is not None and any(ov.hammer_id == obj.hammer_id and ov.op == "delete" for ov in doc.entity_overrides):
        return None
    if obj.hammer_id is not None:
        eff_kv = dict(obj.kv or ())
        eff_model = obj.model
        eff_scale = float(obj.scale)
        for ov in doc.entity_overrides:
            if ov.hammer_id != obj.hammer_id:
                continue
            if ov.op == "set_kv":
                for k, v in ov.values:
                    eff_kv[str(k)] = str(v)
                    if str(k).lower() == "model":
                        eff_model = str(v)
            elif ov.op == "scale" and ov.scale is not None:
                eff_scale = float(ov.scale)
        return replace(obj, model=eff_model, kv=tuple(eff_kv.items()), scale=eff_scale)
    return obj


def validate_and_build_vmf_batch(
    backend: Any,
    operations: Sequence[Mapping[str, Any]],
    *,
    mirror_axis: Any | None = None,
    mprefab_loader: Callable[[str], MprefabDefinition] | None = None,
    definitions_by_id: Mapping[str, MprefabDefinition] | None = None,
    catalog_index: Any | None = None,
    summary: str = "Agent batch",
) -> tuple[VmfOverlayDocument, list[dict[str, Any]]]:
    """Validate and apply *operations* onto a candidate ``VmfOverlayDocument`` (all-or-nothing)."""

    if not isinstance(operations, (list, tuple)) or not operations:
        raise _fail(0, "batch", "EMPTY_BATCH", "operations must be a non-empty list.")

    doc: VmfOverlayDocument = backend.overlay
    surface = backend.surface
    base_by_hid = {o.hammer_id: o for o in backend.base_data.objects if o.hammer_id is not None}
    eff_axis = mirror_axis if mirror_axis is not None else getattr(backend, "mirror_axis", None)
    step_ids: dict[str, str] = {}
    results: list[dict[str, Any]] = []

    for idx, raw_op in enumerate(operations):
        if not isinstance(raw_op, Mapping):
            raise _fail(idx, "unknown", "INVALID_OP", "Each operation must be a JSON object.")
        op = str(raw_op.get("op") or raw_op.get("type") or "").strip().lower()
        if not op:
            raise _fail(idx, "unknown", "MISSING_OP", "Operation missing 'op' field.")
        try:
            step_sym_mode, step_axis = resolve_step_axis_and_mode(raw_op, eff_axis)
        except ValueError as exc:
            raise _fail(idx, op, "INVALID_SYMMETRY_MODE", str(exc)) from exc
        do_mirror = step_axis is not None
        prev_doc = doc
        rebuilt_holder: list[Any] = []
        live_be = CandidateBackendView(backend, surface, doc)

        if op in ("place_entity", "add_entity", "place_prop", "add_prop"):
            classname = str(raw_op.get("classname") or ("prop_static" if "prop" in op else "")).strip()
            if not classname:
                raise _fail(idx, op, "MISSING_CLASSNAME", "Entity placement requires non-empty 'classname'.")
            origin = _vec3(raw_op.get("origin") or raw_op.get("origin_hu"), idx, op, "origin")
            _check_safe_coord(idx, op, *origin)
            if should_ground_snap_placement(raw_op, default_when_zero_z=False):
                origin = sample_grounded_origin(surface, origin[0], origin[1], fallback_z=origin[2])
            angles = _vec3(raw_op.get("angles"), idx, op, "angles", default=(0.0, float(raw_op.get("yaw_degrees", 0.0)), 0.0))
            kvs = {str(k): str(v) for k, v in (raw_op.get("keyvalues") or {}).items()}
            model = str(raw_op.get("model") or kvs.get("model") or "").strip()
            if raw_op.get("skin") is not None:
                kvs["skin"] = str(int(raw_op["skin"]))
            _check_model_and_kv_rules(idx, op, classname=classname, model=model, kvs=kvs)
            ent_scale = 1.0
            if "scale" in raw_op and raw_op["scale"] is not None:
                try:
                    ent_scale = validate_scalable_stock_prop(
                        classname,
                        model,
                        raw_op["scale"],
                        skin=parse_prop_skin_index(kvs.get("skin", "0")),
                        require_model=True,
                        strict_grid=True,
                    )
                except StockPropScaleError as exc:
                    raise _fail(idx, op, exc.code, str(exc)) from exc
            if classname.lower() == "prop_static" and model:
                atm_cur = resolve_vmf_atmosphere(live_be)
                auto_populate_prop_static_fade(
                    kvs,
                    classname=classname,
                    model=model,
                    scale=ent_scale,
                    catalog_index=catalog_index,
                    fog_end_hu=atm_cur.fog_end_hu,
                    fog_max_density=atm_cur.fog_max_density,
                )
            eid = doc.next_added_entity_id()
            kind = "prop" if classname.lower().startswith("prop_") else str(raw_op.get("kind") or "entity")
            snap_receipt: dict[str, Any] | None = None
            try:
                snap_opts = parse_placement_snap_options(raw_op)
                if snap_opts.enabled:
                    snap_out = snap_vmf_placement(
                        live_be, doc, classname=classname, origin=origin,
                        angles=(angles[0], angles[1] % 360.0, angles[2]),
                        options=snap_opts, model_path=model or None, scale=ent_scale, catalog_index=catalog_index,
                    )
                    origin, angles = snap_out.origin, snap_out.angles
                    _check_safe_coord(idx, op, *origin)
                    snap_receipt = snap_out.to_receipt_dict()
            except PlacementSnapError as exc:
                raise _fail(idx, op, exc.code, exc.message) from exc
            ent = AddedEntity(
                entity_id=eid,
                classname=classname,
                origin=origin,
                angles=(angles[0], angles[1] % 360.0, angles[2]),
                model=model,
                keyvalues=tuple(sorted(kvs.items())),
                kind=kind,
                scale=ent_scale,
            )
            doc = doc.with_added_entity(ent)
            created = [eid]
            if do_mirror and step_axis is not None:
                mx, my, _ = mirror_point_and_yaw(origin[0], origin[1], angles[1], step_axis)
                m_ang = mirror_angles_3d(ent.angles, step_axis)
                m_cls = swap_empires_faction_classname(classname) if step_axis.swap_faction else classname
                m_mdl = swap_empires_faction_model(model) if step_axis.swap_faction else model
                m_kvs = swap_empires_faction_keyvalues(classname, ent.keyvalues) if step_axis.swap_faction else ent.keyvalues
                m_orig = (
                    sample_grounded_origin(surface, mx, my, fallback_z=origin[2])
                    if should_ground_snap_placement(raw_op, default_when_zero_z=False)
                    else (mx, my, origin[2])
                )
                if snap_opts.enabled:
                    try:
                        msnap = snap_vmf_placement(
                            live_be, doc, classname=m_cls, origin=m_orig, angles=m_ang,
                            options=snap_opts, model_path=m_mdl or None, scale=ent_scale, catalog_index=catalog_index,
                        )
                        m_orig, m_ang = msnap.origin, msnap.angles
                    except PlacementSnapError as exc:
                        raise _fail(idx, op, exc.code, exc.message) from exc
                _check_safe_coord(idx, op, *m_orig)
                mid = doc.next_added_entity_id()
                doc = doc.with_added_entity(
                    AddedEntity(
                        entity_id=mid, classname=m_cls, origin=m_orig, angles=m_ang,
                        model=m_mdl, keyvalues=m_kvs, kind=kind, scale=ent_scale,
                    )
                )
                created.append(mid)
            step_ids[f"$step_{idx}"] = eid
            step_res: dict[str, Any] = {"step_index": idx, "op": op, "created_ids": created, "ref": {"kind": "entity", "item_id": eid}}
            if snap_receipt is not None:
                step_res["placement_snap"] = snap_receipt
            if classname.strip().lower() == "prop_static":
                step_res["scale"] = ent_scale
                step_res["original_model"] = model
            results.append(step_res)

        elif op in ("place_structure", "add_structure"):
            skind = normalize_vmf_structure_kind(raw_op.get("kind") or raw_op.get("structure_kind"))
            origin = _vec3(raw_op.get("origin") or raw_op.get("origin_hu"), idx, op, "origin")
            _check_safe_coord(idx, op, *origin)
            do_gs = should_ground_snap_placement(raw_op, default_when_zero_z=True)
            if do_gs:
                origin = sample_grounded_origin(surface, origin[0], origin[1], fallback_z=origin[2])
            sid = next_vmf_structure_id(doc)
            st = VmfBrushStructure(
                structure_id=sid,
                kind=skind,
                origin=origin,
                yaw_degrees=float(raw_op.get("yaw_degrees", 0.0)),
                length_hu=float(raw_op.get("length_hu", 0.0)),
                width_hu=float(raw_op.get("width_hu", 0.0)),
                height_hu=float(raw_op.get("height_hu", 0.0)),
                z_offset_hu=float(raw_op.get("z_offset_hu", 0.0)),
                faction=raw_op.get("faction"),
                label=str(raw_op.get("label") or ""),
            )
            doc = upsert_vmf_structure(doc, st)
            created = [sid]
            if do_mirror and step_axis is not None:
                mx, my, myaw = mirror_point_and_yaw(origin[0], origin[1], st.yaw_degrees, step_axis)
                m_orig = sample_grounded_origin(surface, mx, my, fallback_z=origin[2]) if do_gs else (mx, my, origin[2])
                _check_safe_coord(idx, op, *m_orig)
                msid = next_vmf_structure_id(doc)
                doc = upsert_vmf_structure(
                    doc,
                    replace(
                        st,
                        structure_id=msid,
                        origin=m_orig,
                        yaw_degrees=myaw,
                        faction=swap_faction_code(st.faction) if step_axis.swap_faction else st.faction,
                    ),
                )
                created.append(msid)
            step_ids[f"$step_{idx}"] = sid
            results.append({"step_index": idx, "op": op, "created_ids": created, "ref": {"kind": "structure", "item_id": sid}})

        elif op in ("place_mprefab", "add_mprefab"):
            origin = _vec3(raw_op.get("origin") or raw_op.get("origin_hu"), idx, op, "origin")
            _check_safe_coord(idx, op, *origin)
            do_mp_gs = should_ground_snap_placement(raw_op, default_when_zero_z=True)
            if do_mp_gs:
                origin = sample_grounded_origin(surface, origin[0], origin[1], fallback_z=origin[2])
            yaw = float(raw_op.get("yaw_degrees", raw_op.get("yaw", 0.0)))
            skin = int(raw_op.get("skin", 0))
            try:
                mp_scale = validate_mprefab_scale(raw_op.get("scale", 1.0), strict_grid=True)
            except ValueError as exc:
                raise _fail(idx, op, "INVALID_MPREFAB_SCALE", str(exc)) from exc
            bundle_raw = str(raw_op.get("mprefab_path") or raw_op.get("glb_path") or raw_op.get("bundle_path") or "").strip()
            mid = next_vmf_mprefab_id(doc)
            if bundle_raw and mprefab_loader is not None:
                try:
                    defn = mprefab_loader(bundle_raw)
                except Exception as exc:
                    err_code = str(getattr(exc, "code", "") or "MPREFAB_LOAD_FAILED")
                    raise _fail(idx, op, err_code, str(exc)) from exc
                vis_boxes = resolve_mprefab_world_vis_blockers(
                    defn.vis_blockers, origin, yaw, grid_hu=16.0, scale=mp_scale
                )
                if defn.vis_blockers and len(vis_boxes) < len(defn.vis_blockers):
                    raise _fail(idx, op, "VIS_BLOCKER_COLLAPSED", "One or more mprefab 16-HU VIS blockers collapsed at this yaw/scale.")
                mp = VmfMprefabInstance.from_definition(mid, defn, origin, yaw_degrees=yaw, scale=mp_scale, skin=skin)
            else:
                aid = str(raw_op.get("asset_id") or "").strip()
                defn = (definitions_by_id or {}).get(aid) if aid else None
                if defn is not None:
                    vis_boxes = resolve_mprefab_world_vis_blockers(
                        defn.vis_blockers, origin, yaw, grid_hu=16.0, scale=mp_scale
                    )
                    if defn.vis_blockers and len(vis_boxes) < len(defn.vis_blockers):
                        raise _fail(
                            idx,
                            op,
                            "VIS_BLOCKER_COLLAPSED",
                            "One or more mprefab 16-HU VIS blockers collapsed at this yaw/scale.",
                        )
                    mp = VmfMprefabInstance.from_definition(
                        mid, defn, origin, yaw_degrees=yaw, scale=mp_scale, skin=skin
                    )
                else:
                    mpath = str(raw_op.get("model_path") or "").strip()
                    if not aid or not mpath:
                        raise _fail(
                            idx,
                            op,
                            "MISSING_MPREFAB",
                            "place_mprefab requires 'mprefab_path', a registered 'asset_id', or ('asset_id' + 'model_path').",
                        )
                    if is_banned_prop_model_path(mpath):
                        raise _fail(idx, op, "BANNED_PROP_MODEL", f"Banned model in mprefab: {mpath!r}")
                    mp = VmfMprefabInstance(
                        instance_id=mid,
                        asset_id=aid,
                        model_path=mpath,
                        bundle_path=bundle_raw,
                        origin=origin,
                        angles=(0.0, yaw % 360.0, 0.0),
                        scale=mp_scale,
                        skin=skin,
                    )
            snap_mp_receipt: dict[str, Any] | None = None
            try:
                mp_snap_opts = parse_placement_snap_options(raw_op)
                if mp_snap_opts.enabled:
                    mp_bb = (mp.bounds_min_hu, mp.bounds_max_hu) if (mp.bounds_min_hu and mp.bounds_max_hu) else None
                    mp_snap = snap_vmf_placement(
                        live_be, doc, classname="mprefab", origin=mp.origin, angles=mp.angles,
                        options=mp_snap_opts, model_path=mp.model_path or None, scale=mp_scale,
                        mprefab_bounds=mp_bb, catalog_index=catalog_index,
                    )
                    _check_safe_coord(idx, op, *mp_snap.origin)
                    mp = replace(mp, origin=mp_snap.origin, angles=mp_snap.angles)
                    origin = mp_snap.origin
                    snap_mp_receipt = mp_snap.to_receipt_dict()
            except PlacementSnapError as exc:
                raise _fail(idx, op, exc.code, exc.message) from exc
            doc = upsert_vmf_mprefab(doc, mp)
            created = [mid]
            if do_mirror and step_axis is not None:
                mx, my, myaw = mirror_point_and_yaw(origin[0], origin[1], yaw, step_axis)
                m_orig = (
                    sample_grounded_origin(surface, mx, my, fallback_z=origin[2])
                    if do_mp_gs
                    else (mx, my, origin[2])
                )
                m_ang = (0.0, myaw, 0.0)
                if mp_snap_opts.enabled:
                    try:
                        mp_bb = (mp.bounds_min_hu, mp.bounds_max_hu) if (mp.bounds_min_hu and mp.bounds_max_hu) else None
                        msnap = snap_vmf_placement(
                            live_be, doc, classname="mprefab", origin=m_orig, angles=m_ang,
                            options=mp_snap_opts, model_path=mp.model_path or None, scale=mp_scale,
                            mprefab_bounds=mp_bb, catalog_index=catalog_index,
                        )
                        m_orig, m_ang = msnap.origin, msnap.angles
                    except PlacementSnapError as exc:
                        raise _fail(idx, op, exc.code, exc.message) from exc
                _check_safe_coord(idx, op, *m_orig)
                mmid = next_vmf_mprefab_id(doc)
                mirrored = mirror_mprefab_instance_spec(mp, new_instance_id=mmid, origin=m_orig, angles=m_ang, axis=step_axis)
                doc = upsert_vmf_mprefab(doc, mirrored)
                created.append(mmid)
            step_ids[f"$step_{idx}"] = mid
            mp_step_res: dict[str, Any] = {
                "step_index": idx,
                "op": op,
                "created_ids": created,
                "scale": mp_scale,
                "ref": {"kind": "mprefab", "item_id": mid},
            }
            if snap_mp_receipt is not None:
                mp_step_res["placement_snap"] = snap_mp_receipt
            results.append(mp_step_res)

        elif op in ("place_block_volume", "add_zone", "place_zone"):
            zkind_raw = raw_op.get("zone_kind") or raw_op.get("kind") or "clip_all"
            pts_raw = raw_op.get("points_xy") or raw_op.get("points") or ()
            if pts_raw:
                pts_xy = tuple((float(p[0]), float(p[1])) for p in pts_raw)
                for px, py in pts_xy:
                    _check_safe_coord(idx, op, px, py)
                xs, ys = [p[0] for p in pts_xy], [p[1] for p in pts_xy]
                x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
            else:
                bmin = _vec3(raw_op.get("bounds_min"), idx, op, "bounds_min")
                bmax = _vec3(raw_op.get("bounds_max"), idx, op, "bounds_max")
                _check_safe_coord(idx, op, *bmin)
                _check_safe_coord(idx, op, *bmax)
                x0, y0, x1, y1 = bmin[0], bmin[1], bmax[0], bmax[1]
                pts_xy = ()
            vol = build_block_volume_box(
                doc,
                surface,
                x0,
                y0,
                x1,
                y1,
                zone_kind=str(zkind_raw),
                team=normalize_zone_team(str(raw_op.get("team") or "ALL")),
                height_hu=float(raw_op["height_hu"]) if raw_op.get("height_hu") is not None else None,
                label=str(raw_op.get("label") or "") or None,
                points_xy=pts_xy,
            )
            doc = doc.with_block_volumes((vol,))
            step_ids[f"$step_{idx}"] = vol.volume_id
            results.append({"step_index": idx, "op": op, "created_ids": [vol.volume_id], "ref": {"kind": "block_volume", "item_id": vol.volume_id}})

        elif op in ("place_route", "add_route"):
            raw_pts = raw_op.get("points") or ()
            if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) < 2:
                raise _fail(idx, op, "INVALID_ROUTE", "Route requires at least 2 [x, y] points.")
            pts = tuple((float(p[0]), float(p[1])) for p in raw_pts)
            for px, py in pts:
                _check_safe_coord(idx, op, px, py)
            doc, route = build_add_overlay_route(
                doc,
                backend.displacement_engine,
                pts,
                width_hu=float(raw_op.get("width_hu", 512.0)),
                add_decal=bool(raw_op.get("add_decal", True)),
                paint_blend_alpha=False,
                overlay_material=str(raw_op.get("overlay_material") or ""),
            )
            created = [route.route_id]
            if do_mirror and step_axis is not None:
                m_pts = mirror_xy_points(pts, step_axis)
                doc, m_rt = build_add_overlay_route(doc, backend.displacement_engine, m_pts, width_hu=route.width_hu, add_decal=route.add_decal, paint_blend_alpha=False, overlay_material=route.overlay_material)
                created.append(m_rt.route_id)
            step_ids[f"$step_{idx}"] = route.route_id
            results.append({"step_index": idx, "op": op, "created_ids": created, "ref": {"kind": "overlay_route", "item_id": route.route_id}})

        elif op in VMF_MUTATION_BATCH_OPS:
            doc, mut_res = apply_vmf_mutation_step(
                live_be,
                doc,
                raw_op,
                idx,
                op,
                base_by_hid=base_by_hid,
                step_ids=step_ids,
                summary=summary,
                fail_fn=_fail,
                check_safe_coord=_check_safe_coord,
                check_model_and_kv_rules=_check_model_and_kv_rules,
                resolve_ref_token=_resolve_ref_token,
                vec3_fn=_vec3,
                resolve_vmf_object=_resolve_vmf_object_in_candidate,
                catalog_index=catalog_index,
            )
            results.append(mut_res)

        elif op in CONVEX_BRUSH_BATCH_OPS:
            doc, cb_res = apply_convex_brush_vmf_step(
                doc, raw_op, idx, op, mirror_axis=step_axis or eff_axis, step_ids=step_ids, fail_fn=_fail
            )
            results.append(cb_res)

        elif op in BRUSH_ENTITY_AND_THAW_BATCH_OPS:
            doc, be_res = apply_brush_entity_or_thaw_vmf_step(
                live_be, doc, raw_op, idx, op, mirror_axis=step_axis or eff_axis, step_ids=step_ids, fail_fn=_fail
            )
            results.append(be_res)

        elif op in EXCLUSIVE_4A_BATCH_OPS:
            doc, ex_res = apply_exclusive_4a_vmf_step(
                live_be,
                doc,
                raw_op,
                idx,
                op,
                step_ids=step_ids,
                mprefab_loader=mprefab_loader,
                definitions_by_id=definitions_by_id,
                fail_fn=_fail,
            )
            results.append(ex_res)

        elif op in GUARDIAN_4B_BATCH_OPS:
            doc, g_res = apply_guardian_4b_vmf_step(
                live_be, doc, raw_op, idx, op, fail_fn=_fail
            )
            results.append(g_res)

        elif op in SOURCE_DETAILS_4C_BATCH_OPS:
            doc, sd_res = apply_source_details_4c_vmf_step(
                live_be,
                doc,
                raw_op,
                idx,
                op,
                step_ids=step_ids,
                mprefab_loader=mprefab_loader,
                definitions_by_id=definitions_by_id,
                fail_fn=_fail,
            )
            results.append(sd_res)

        elif op in TERRAIN_SCULPT_BATCH_OPS:
            doc, ts_res = apply_terrain_sculpt_vmf_step(
                live_be, doc, raw_op, idx, op,
                fail_fn=_fail, mirror_axis=step_axis or eff_axis,
                surface_override=surface, rebuilt_surface_out=rebuilt_holder,
            )
            results.append(ts_res)

        elif op in ALPINE_TERRAIN_BATCH_OPS:
            doc, alp_res = apply_alpine_terrain_vmf_step(
                live_be, doc, raw_op, idx, op,
                fail_fn=_fail, mirror_axis=step_axis or eff_axis,
                surface_override=surface, rebuilt_surface_out=rebuilt_holder,
            )
            results.append(alp_res)

        elif op in TERRAIN_MATERIAL_BATCH_OPS:
            doc, tm_res = apply_terrain_material_vmf_step(
                live_be, doc, raw_op, idx, op,
                fail_fn=_fail, mirror_axis=step_axis or eff_axis,
                surface_override=surface, rebuilt_surface_out=rebuilt_holder,
            )
            results.append(tm_res)

        elif op in SPLINE_AND_STITCH_BATCH_OPS:
            doc, ss_res = apply_spline_and_stitch_vmf_step(
                live_be, doc, raw_op, idx, op,
                step_ids=step_ids, fail_fn=_fail, mirror_axis=step_axis or eff_axis,
                surface_override=surface, rebuilt_surface_out=rebuilt_holder,
            )
            results.append(ss_res)

        elif op in ABYSS_AND_SKYBOX_BATCH_OPS:
            doc, ab_res = apply_abyss_and_skybox_vmf_step(
                live_be, doc, raw_op, idx, op,
                step_ids=step_ids, mprefab_loader=mprefab_loader, definitions_by_id=definitions_by_id,
                fail_fn=_fail, mirror_axis=step_axis or eff_axis, surface_override=surface,
            )
            results.append(ab_res)

        elif op in BUILD_RECIPE_BATCH_OPS:
            doc, rec_res = apply_expand_recipe_vmf_step(
                live_be,
                doc,
                raw_op,
                idx,
                step_ids=step_ids,
                definitions_by_id=definitions_by_id,
                fail_fn=_fail,
                mirror_axis=step_axis or eff_axis,
                surface_override=surface,
                rebuilt_surface_out=rebuilt_holder,
            )
            results.append(rec_res)

        elif op in VIS_HELPER_BATCH_OPS:
            doc, vh_res = apply_vis_helper_vmf_step(
                doc,
                raw_op,
                idx,
                op,
                mirror_axis=step_axis or eff_axis,
                step_ids=step_ids,
                fail_fn=_fail,
                check_safe_coord=_check_safe_coord,
                resolve_ref_token=_resolve_ref_token,
                vec3_fn=_vec3,
            )
            results.append(vh_res)

        elif op in ATMOSPHERE_FINISH_BATCH_OPS:
            doc, fin_res = apply_atmosphere_finish_vmf_step(
                live_be,
                doc,
                raw_op,
                idx,
                op,
                mirror_axis=step_axis or eff_axis,
                catalog_index=catalog_index,
                fail_fn=_fail,
            )
            results.append(fin_res)

        else:
            raise _fail(idx, op, "UNSUPPORTED_OP", f"Unsupported VMF batch operation {op!r}.")

        surface = sync_candidate_surface_after_step(
            backend,
            surface,
            prev_doc,
            doc,
            rebuilt_surface=rebuilt_holder[-1] if rebuilt_holder else None,
        )

    return doc, results


__all__ = [
    "BatchValidationError",
    "validate_and_build_procedural_batch",
    "validate_and_build_vmf_batch",
]
