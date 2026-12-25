"""Pure-core VMF overlay compilation helpers and fine-grained domain change tracking.

Computes exact ``OverlayChangeMask`` bitmasks and monotonic per-domain revisions on
every overlay compilation so 2D/3D viewports, live lights, I/O graphs, and prop
overlays update ONLY the domains that actually changed.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntFlag
from typing import Any, Mapping, Sequence

from ..mprefab_scaling import is_identity_scale, scale_bounds_hu
from .interfaces import InspectionVolume, SceneObject
from .overlay import AddedEntity, EntityOverride, ProceduralZone, VmfOverlayDocument, merge_kv_case_insensitive
from .procedural_zones import ZoneModelResolver, evaluate_procedural_zone
from .vmf_io_graph import apply_entity_io_overrides
from .vmf_lights import is_vmf_light_classname
from .vmf_math import parse_vec3_opt
from .vmf_surface_store import LayeredObjectStore, MeshSurfaceQuery


class OverlayChangeMask(IntFlag):
    """Fine-grained bitmask describing which scene domains changed between two overlay snapshots."""

    NONE = 0
    LIGHTS_VISUAL = 1 << 0
    IO_TOPOLOGY = 1 << 1
    PROPS_3D = 1 << 2
    VOLUMES_ZONES_ROUTES = 1 << 3
    STRUCTURES_INSTANCES = 1 << 4
    MPREFABS = 1 << 5
    DISPLACEMENTS_BRUSHES = 1 << 6
    WORLD_ATMOSPHERE = 1 << 7
    ENTITIES_METADATA = 1 << 8
    ALL = (1 << 9) - 1


@dataclass(frozen=True)
class OverlayDomainRevisions:
    """Monotonic per-domain revision counters maintained by ``VmfOverlaySceneBackend``."""

    lights_visual: int = 0
    io_topology: int = 0
    props_3d: int = 0
    volumes_zones_routes: int = 0
    structures_instances: int = 0
    mprefabs: int = 0
    displacements_brushes: int = 0
    world_atmosphere: int = 0
    entities_metadata: int = 0

    def advance(self, mask: OverlayChangeMask) -> "OverlayDomainRevisions":
        if not mask:
            return self
        return OverlayDomainRevisions(
            lights_visual=self.lights_visual + (1 if (mask & OverlayChangeMask.LIGHTS_VISUAL) else 0),
            io_topology=self.io_topology + (1 if (mask & OverlayChangeMask.IO_TOPOLOGY) else 0),
            props_3d=self.props_3d + (1 if (mask & OverlayChangeMask.PROPS_3D) else 0),
            volumes_zones_routes=self.volumes_zones_routes + (1 if (mask & OverlayChangeMask.VOLUMES_ZONES_ROUTES) else 0),
            structures_instances=self.structures_instances + (1 if (mask & OverlayChangeMask.STRUCTURES_INSTANCES) else 0),
            mprefabs=self.mprefabs + (1 if (mask & OverlayChangeMask.MPREFABS) else 0),
            displacements_brushes=self.displacements_brushes + (1 if (mask & OverlayChangeMask.DISPLACEMENTS_BRUSHES) else 0),
            world_atmosphere=self.world_atmosphere + (1 if (mask & OverlayChangeMask.WORLD_ATMOSPHERE) else 0),
            entities_metadata=self.entities_metadata + (1 if (mask & OverlayChangeMask.ENTITIES_METADATA) else 0),
        )


class OverlayDomainTracker:
    """Tracks overlay change masks, monotonic domain revisions, and solid-only visibility state."""

    def __init__(self) -> None:
        self.last_doc: VmfOverlayDocument | None = None
        self.last_mask: OverlayChangeMask = OverlayChangeMask.ALL
        self.revisions: OverlayDomainRevisions = OverlayDomainRevisions()
        self.solid_vis_sig: tuple[frozenset[int], frozenset[int] | None] = (frozenset(), None)
        self.solid_visibility_revision: int = 0

    @property
    def has_active_solid_vis_filter(self) -> bool:
        hidden, iso = self.solid_vis_sig
        return bool(hidden) or iso is not None

    def record_overlay(
        self,
        doc: VmfOverlayDocument,
        base_by_hammer_id: Mapping[int, SceneObject],
    ) -> OverlayChangeMask:
        mask = compute_overlay_change_mask(self.last_doc, doc, base_by_hammer_id)
        self.last_doc = doc
        self.last_mask = mask
        self.revisions = self.revisions.advance(mask)
        return mask

    def record_solid_visibility(
        self,
        hidden_side_ids: frozenset[int],
        isolated_side_ids: frozenset[int] | None,
    ) -> bool:
        sig = (hidden_side_ids, isolated_side_ids)
        if sig == self.solid_vis_sig:
            return False
        self.solid_vis_sig = sig
        self.solid_visibility_revision += 1
        return True


LIGHT_VISUAL_KV_KEYS: frozenset[str] = frozenset(
    {
        "_light",
        "_lighthdr",
        "_lightscalehdr",
        "_ambient",
        "_ambienthdr",
        "_ambientscalehdr",
        "_cone",
        "_inner_cone",
        "_exponent",
        "_focus",
        "pitch",
        "_pitch",
        "angles",
        "_constant_attn",
        "_linear_attn",
        "_quadratic_attn",
        "_fifty_percent_distance",
        "_zero_percent_distance",
        "_distance",
        "_hardfalloff",
        "style",
        "pattern",
        "brightness",
        "distance",
        "spotlight_radius",
        "spawnflags",
    }
)

PROP_3D_KV_KEYS: frozenset[str] = frozenset(
    {
        "model",
        "skin",
        "modelscale",
        "scale",
        "rendercolor",
        "renderamt",
        "rendermode",
        "fademindist",
        "fademaxdist",
        "fadescale",
        "solid",
        "disableshadows",
        "disableselfshadowing",
        "ignorenormals",
    }
)

PROP_3D_OBJECT_KINDS: frozenset[str] = frozenset(
    {"prop", "resource_prop", "building", "crate", "commander", "resource", "cap_point"}
)

ATMOSPHERE_ENTITY_CLASSES: frozenset[str] = frozenset(
    {
        "light_environment",
        "env_fog_controller",
        "sky_camera",
        "env_tonemap_controller",
        "shadow_control",
        "worldspawn",
    }
)

_NON_VISUAL_LIGHT_DOMAINS = ~(OverlayChangeMask.LIGHTS_VISUAL | OverlayChangeMask.ENTITIES_METADATA)


def is_light_visual_only_mask(mask: OverlayChangeMask) -> bool:
    """Return True iff *mask* represents purely visual light edits with ZERO I/O, prop, or mesh impact."""
    return bool(mask & OverlayChangeMask.LIGHTS_VISUAL) and not bool(mask & _NON_VISUAL_LIGHT_DOMAINS)


def _effective_override_state(
    base_obj: SceneObject,
    overrides: Sequence[EntityOverride],
) -> tuple[bool, tuple[float, float, float], tuple[float, float, float], dict[str, str], float]:
    """Collapse base entity + its ordered ``EntityOverride`` list into ``(deleted, origin, angles, ci_kv, scale)``."""
    deleted = False
    origin = base_obj.origin
    angles = base_obj.angles
    kv_ci: dict[str, str] = {str(k).lower(): str(v) for k, v in base_obj.kv}
    scale = float(getattr(base_obj, "scale", 1.0))
    for ov in overrides:
        if ov.op == "delete":
            deleted = True
            origin = base_obj.origin
            angles = base_obj.angles
            kv_ci = {str(k).lower(): str(v) for k, v in base_obj.kv}
            scale = float(getattr(base_obj, "scale", 1.0))
        elif ov.op == "move":
            deleted = False
            if ov.origin is not None:
                origin = ov.origin
            if ov.angles is not None:
                angles = ov.angles
        elif ov.op == "set_kv":
            deleted = False
            pairs = ov.values.items() if isinstance(ov.values, Mapping) else ov.values
            for k, v in pairs:
                kl = str(k).lower()
                kv_ci[kl] = str(v)
                if kl == "origin":
                    po = parse_vec3_opt(str(v))
                    if po is not None:
                        origin = po
                elif kl == "angles":
                    pa = parse_vec3_opt(str(v))
                    if pa is not None:
                        angles = pa
        elif ov.op == "scale":
            deleted = False
            if ov.scale is not None:
                scale = float(ov.scale)
    return deleted, origin, angles, kv_ci, scale


def _diff_kv_keys(before_kv: Mapping[str, str], after_kv: Mapping[str, str]) -> set[str]:
    changed: set[str] = set()
    for k in set(before_kv) | set(after_kv):
        if before_kv.get(k) != after_kv.get(k):
            changed.add(k)
    return changed


def _classify_entity_modification(
    *,
    classname: str,
    kind: str,
    before_model: str | None,
    after_model: str | None,
    transform_changed: bool,
    changed_kv_keys: set[str],
) -> OverlayChangeMask:
    mask = OverlayChangeMask.ENTITIES_METADATA
    cl = str(classname or "").strip().lower()

    if "targetname" in changed_kv_keys:
        mask |= OverlayChangeMask.IO_TOPOLOGY

    if is_vmf_light_classname(cl):
        if transform_changed or bool(changed_kv_keys & LIGHT_VISUAL_KV_KEYS):
            mask |= OverlayChangeMask.LIGHTS_VISUAL
        if "model" in changed_kv_keys or before_model != after_model:
            mask |= OverlayChangeMask.PROPS_3D
        extra_non_visual = changed_kv_keys - LIGHT_VISUAL_KV_KEYS - {"targetname", "model"}
        if extra_non_visual:
            # Non-visual light metadata (e.g. parentname/classname) must not silently bypass full sync.
            if "parentname" in extra_non_visual or "classname" in extra_non_visual:
                mask |= OverlayChangeMask.IO_TOPOLOGY
        return mask

    if cl in ATMOSPHERE_ENTITY_CLASSES:
        mask |= OverlayChangeMask.WORLD_ATMOSPHERE

    has_3d_visual = bool(before_model or after_model or kind in PROP_3D_OBJECT_KINDS)
    if has_3d_visual and (transform_changed or before_model != after_model or bool(changed_kv_keys & PROP_3D_KV_KEYS)):
        mask |= OverlayChangeMask.PROPS_3D
    return mask


def _split_prefab_entries(
    prefab_instances: Sequence[dict[str, Any]],
) -> tuple[tuple[dict[str, Any], ...], tuple[dict[str, Any], ...]]:
    mprefabs: list[dict[str, Any]] = []
    other: list[dict[str, Any]] = []
    for item in prefab_instances:
        if isinstance(item, dict) and str(item.get("kind", "")).strip().lower() == "mprefab":
            mprefabs.append(item)
        else:
            other.append(item)
    return tuple(mprefabs), tuple(other)


def compute_overlay_change_mask(
    before_doc: VmfOverlayDocument | None,
    after_doc: VmfOverlayDocument | None,
    base_by_hammer_id: Mapping[int, SceneObject],
) -> OverlayChangeMask:
    """Compute the exact ``OverlayChangeMask`` between ``before_doc`` and ``after_doc``."""
    if before_doc is None or after_doc is None:
        return OverlayChangeMask.ALL
    if before_doc == after_doc:
        return OverlayChangeMask.NONE

    mask = OverlayChangeMask.NONE

    if (
        before_doc.displacement_deltas != after_doc.displacement_deltas
        or before_doc.face_material_overrides != after_doc.face_material_overrides
        or before_doc.face_lightmap_overrides != after_doc.face_lightmap_overrides
        or before_doc.sanitizer_ops != after_doc.sanitizer_ops
        or before_doc.convex_brushes != after_doc.convex_brushes
        or before_doc.brush_entities != after_doc.brush_entities
        or before_doc.replaced_world_solid_ids != after_doc.replaced_world_solid_ids
    ):
        mask |= OverlayChangeMask.DISPLACEMENTS_BRUSHES
    if before_doc.brush_entities != after_doc.brush_entities:
        mask |= OverlayChangeMask.IO_TOPOLOGY | OverlayChangeMask.ENTITIES_METADATA

    if before_doc.world_overrides != after_doc.world_overrides:
        mask |= OverlayChangeMask.WORLD_ATMOSPHERE

    if (
        before_doc.helper_volumes != after_doc.helper_volumes
        or before_doc.routes != after_doc.routes
        or before_doc.vis_helper_volumes != after_doc.vis_helper_volumes
        or before_doc.cordon != after_doc.cordon
    ):
        mask |= OverlayChangeMask.VOLUMES_ZONES_ROUTES

    if before_doc.procedural_zones != after_doc.procedural_zones:
        mask |= (
            OverlayChangeMask.VOLUMES_ZONES_ROUTES
            | OverlayChangeMask.PROPS_3D
            | OverlayChangeMask.ENTITIES_METADATA
        )

    if before_doc.brush_group_ops != after_doc.brush_group_ops:
        mask |= OverlayChangeMask.STRUCTURES_INSTANCES

    if before_doc.prefab_instances != after_doc.prefab_instances:
        b_mp, b_inst = _split_prefab_entries(before_doc.prefab_instances)
        a_mp, a_inst = _split_prefab_entries(after_doc.prefab_instances)
        if b_mp != a_mp:
            mask |= OverlayChangeMask.MPREFABS
        if b_inst != a_inst:
            mask |= OverlayChangeMask.STRUCTURES_INSTANCES

    if before_doc.entity_io_overrides != after_doc.entity_io_overrides:
        mask |= OverlayChangeMask.IO_TOPOLOGY | OverlayChangeMask.ENTITIES_METADATA

    if before_doc.entity_overrides != after_doc.entity_overrides:
        before_ov: dict[int, list[EntityOverride]] = {}
        for ov in before_doc.entity_overrides:
            before_ov.setdefault(int(ov.hammer_id), []).append(ov)
        after_ov: dict[int, list[EntityOverride]] = {}
        for ov in after_doc.entity_overrides:
            after_ov.setdefault(int(ov.hammer_id), []).append(ov)

        for hid in set(before_ov) | set(after_ov):
            b_list = before_ov.get(hid, ())
            a_list = after_ov.get(hid, ())
            if b_list == a_list:
                continue
            mask |= OverlayChangeMask.ENTITIES_METADATA
            base_obj = base_by_hammer_id.get(hid)
            if base_obj is None:
                continue
            b_del, b_orig, b_ang, b_kv, b_sc = _effective_override_state(base_obj, b_list)
            a_del, a_orig, a_ang, a_kv, a_sc = _effective_override_state(base_obj, a_list)
            cl = base_obj.classname.strip().lower()
            if b_del != a_del:
                # Deleting or restoring ANY entity (including lights!) affects I/O topology.
                mask |= OverlayChangeMask.IO_TOPOLOGY
                if is_vmf_light_classname(cl):
                    mask |= OverlayChangeMask.LIGHTS_VISUAL
                if base_obj.model or base_obj.kind in PROP_3D_OBJECT_KINDS:
                    mask |= OverlayChangeMask.PROPS_3D
                if cl in ATMOSPHERE_ENTITY_CLASSES:
                    mask |= OverlayChangeMask.WORLD_ATMOSPHERE
                continue
            changed_kvs = _diff_kv_keys(b_kv, a_kv)
            b_mdl = b_kv.get("model") or base_obj.model
            a_mdl = a_kv.get("model") or base_obj.model
            mask |= _classify_entity_modification(
                classname=base_obj.classname,
                kind=base_obj.kind,
                before_model=b_mdl,
                after_model=a_mdl,
                transform_changed=(b_orig != a_orig or b_ang != a_ang or abs(b_sc - a_sc) > 1e-6),
                changed_kv_keys=changed_kvs,
            )

    if before_doc.added_entities != after_doc.added_entities:
        before_add = {e.entity_id: e for e in before_doc.added_entities}
        after_add = {e.entity_id: e for e in after_doc.added_entities}
        for eid in set(before_add) | set(after_add):
            b_ent = before_add.get(eid)
            a_ent = after_add.get(eid)
            if b_ent == a_ent:
                continue
            mask |= OverlayChangeMask.ENTITIES_METADATA
            if b_ent is None or a_ent is None:
                ent = a_ent if a_ent is not None else b_ent
                assert ent is not None
                # Adding or removing ANY entity (including lights!) affects I/O topology.
                mask |= OverlayChangeMask.IO_TOPOLOGY
                cl = ent.classname.strip().lower()
                if is_vmf_light_classname(cl):
                    mask |= OverlayChangeMask.LIGHTS_VISUAL
                if ent.model or ent.kind in PROP_3D_OBJECT_KINDS:
                    mask |= OverlayChangeMask.PROPS_3D
                if cl in ATMOSPHERE_ENTITY_CLASSES:
                    mask |= OverlayChangeMask.WORLD_ATMOSPHERE
                continue
            if b_ent.connections != a_ent.connections or b_ent.classname.lower() != a_ent.classname.lower():
                mask |= OverlayChangeMask.IO_TOPOLOGY
            b_kv = {str(k).lower(): str(v) for k, v in b_ent.keyvalues}
            a_kv = {str(k).lower(): str(v) for k, v in a_ent.keyvalues}
            changed_kvs = _diff_kv_keys(b_kv, a_kv)
            mask |= _classify_entity_modification(
                classname=a_ent.classname,
                kind=a_ent.kind,
                before_model=b_ent.model or None,
                after_model=a_ent.model or None,
                transform_changed=(
                    b_ent.origin != a_ent.origin
                    or b_ent.angles != a_ent.angles
                    or abs(float(b_ent.scale) - float(a_ent.scale)) > 1e-6
                ),
                changed_kv_keys=changed_kvs,
            )

    return mask


def added_entity_to_scene_object(ent: AddedEntity) -> SceneObject:
    """Convert an overlay ``AddedEntity`` into a live ``SceneObject``."""
    cl = ent.classname.strip().lower()
    fac = "BE" if ("_imp_" in cl or cl.endswith("_imp")) else ("NF" if ("_nf_" in cl or cl.endswith("_nf")) else None)
    r = 32.0 if ent.kind in ("spawn", "crate", "cubemap") else (72.0 if ent.kind in ("resource", "prop", "decal") else 112.0)
    bmin, bmax = (-r, -r, 0.0), (r, r, max(72.0, r * 1.6))
    kvs = dict(ent.keyvalues)
    bsz = kvs.get("_mapire_brush_size", "").split()
    if len(bsz) == 3:
        try:
            hx, hy, hz = float(bsz[0]) * 0.5, float(bsz[1]) * 0.5, max(16.0, float(bsz[2]))
            bmin, bmax = (-hx, -hy, 0.0), (hx, hy, hz)
        except ValueError:
            pass
    short = kvs.get("targetname") or (ent.model.rsplit("/", 1)[-1].replace(".mdl", "") if ent.model else ent.classname)
    sc = float(getattr(ent, "scale", 1.0))
    if not is_identity_scale(sc):
        bmin, bmax = scale_bounds_hu(bmin, bmax, sc)
    return SceneObject(
        object_id=ent.entity_id,
        kind=ent.kind,
        classname=ent.classname,
        origin=ent.origin,
        angles=ent.angles,
        bounds_min=bmin,
        bounds_max=bmax,
        bounds_is_fallback=False,
        origin_layer="added",
        faction=fac,
        model=ent.model or None,
        kv=tuple(ent.keyvalues),
        connections=tuple(ent.connections),
        locked=False,
        hammer_id=None,
        label=short,
        scale=sc,
    )


def compile_manual_overlay_objects(
    doc: VmfOverlayDocument,
    base_by_hammer_id: dict[int, SceneObject],
) -> tuple[list[SceneObject], set[str]]:
    """Resolve base entity overrides, I/O overrides, and added entities into ``(overlay_objs, hidden_base_ids)``."""
    deleted_hids: set[int] = set()
    moved_by_hid: dict[int, tuple[tuple[float, float, float] | None, tuple[float, float, float] | None]] = {}
    kvs_by_hid: dict[int, dict[str, str]] = {}
    scale_by_hid: dict[int, float] = {}

    for ov in doc.entity_overrides:
        if ov.hammer_id not in base_by_hammer_id:
            continue
        if ov.op == "delete":
            deleted_hids.add(ov.hammer_id)
            moved_by_hid.pop(ov.hammer_id, None)
            kvs_by_hid.pop(ov.hammer_id, None)
            scale_by_hid.pop(ov.hammer_id, None)
        elif ov.op == "move":
            deleted_hids.discard(ov.hammer_id)
            prev_o, prev_a = moved_by_hid.get(ov.hammer_id, (None, None))
            moved_by_hid[ov.hammer_id] = (
                ov.origin if ov.origin is not None else prev_o,
                ov.angles if ov.angles is not None else prev_a,
            )
        elif ov.op == "set_kv":
            deleted_hids.discard(ov.hammer_id)
            d = kvs_by_hid.setdefault(ov.hammer_id, {})
            d.update(ov.values)
            prev_o, prev_a = moved_by_hid.get(ov.hammer_id, (None, None))
            upd_o, upd_a = prev_o, prev_a
            for k, v in ov.values:
                kl = str(k).strip().lower()
                if kl == "origin":
                    po = parse_vec3_opt(str(v))
                    if po is not None:
                        upd_o = po
                elif kl == "angles":
                    pa = parse_vec3_opt(str(v))
                    if pa is not None:
                        upd_a = pa
            if upd_o is not prev_o or upd_a is not prev_a:
                moved_by_hid[ov.hammer_id] = (upd_o, upd_a)
        elif ov.op == "scale" and ov.scale is not None:
            deleted_hids.discard(ov.hammer_id)
            scale_by_hid[ov.hammer_id] = float(ov.scale)

    hidden_base_ids: set[str] = set()
    overlay_objs: list[SceneObject] = []

    for hid in deleted_hids:
        hidden_base_ids.add(base_by_hammer_id[hid].object_id)

    io_by_hid: dict[int, list] = {}
    for iov in doc.entity_io_overrides:
        if iov.hammer_id in base_by_hammer_id and iov.hammer_id not in deleted_hids:
            io_by_hid.setdefault(iov.hammer_id, []).append(iov)
    patched_hids = set(moved_by_hid.keys()) | set(kvs_by_hid.keys()) | set(scale_by_hid.keys()) | set(io_by_hid.keys())
    for hid in sorted(patched_hids):
        base_obj = base_by_hammer_id[hid]
        hidden_base_ids.add(base_obj.object_id)
        mo, ma = moved_by_hid.get(hid, (None, None))
        kv_patch = kvs_by_hid.get(hid)
        new_kv_map = merge_kv_case_insensitive(base_obj.kv, kv_patch) if kv_patch else dict(base_obj.kv)
        new_model = base_obj.model
        if kv_patch:
            for k, v in kv_patch.items():
                if k.lower() == "model":
                    new_model = v or None
        io_ops = io_by_hid.get(hid)
        new_conns = apply_entity_io_overrides(base_obj.connections, io_ops) if io_ops else base_obj.connections
        sc = scale_by_hid.get(hid, float(getattr(base_obj, "scale", 1.0)))
        s_bmin, s_bmax = base_obj.bounds_min, base_obj.bounds_max
        if s_bmin is not None and s_bmax is not None and not is_identity_scale(sc):
            s_bmin, s_bmax = scale_bounds_hu(s_bmin, s_bmax, sc)
        overlay_objs.append(
            replace(
                base_obj,
                origin=mo if mo is not None else base_obj.origin,
                angles=ma if ma is not None else base_obj.angles,
                bounds_min=s_bmin,
                bounds_max=s_bmax,
                model=new_model,
                origin_layer="override",
                kv=tuple(new_kv_map.items()),
                connections=new_conns,
                scale=sc,
            )
        )

    for added in doc.added_entities:
        overlay_objs.append(added_entity_to_scene_object(added))

    return overlay_objs, hidden_base_ids


def evaluate_overlay_procedural_zones(
    doc: VmfOverlayDocument,
    *,
    surface: MeshSurfaceQuery,
    objects_store: LayeredObjectStore,
    manual_overlay_objs: Sequence[SceneObject],
    hidden_base_ids: frozenset[str],
    zone_cache: dict[ProceduralZone, tuple[SceneObject, ...]],
    zone_model_resolver: ZoneModelResolver | None,
    base_inspection_volumes: tuple[InspectionVolume, ...],
) -> tuple[SceneObject, ...]:
    """Evaluate active procedural foliage zones using per-zone cache without redundant ``with_overlay`` calls."""
    if not doc.procedural_zones:
        if zone_cache:
            zone_cache.clear()
        return ()

    active_zones = set(doc.procedural_zones)
    for stale in list(zone_cache.keys()):
        if stale not in active_zones:
            del zone_cache[stale]

    # Only construct a temporary manual-only store if at least one zone misses the cache!
    base_plus_manual: LayeredObjectStore | None = None
    water_vols: tuple[InspectionVolume, ...] | None = None
    proc_all: list[SceneObject] = []
    for zone in doc.procedural_zones:
        cached = zone_cache.get(zone)
        if cached is None:
            if base_plus_manual is None:
                base_plus_manual = objects_store.with_overlay(tuple(manual_overlay_objs), hidden_base_ids)
                water_vols = tuple(v for v in base_inspection_volumes if v.category == "water")
            cached = evaluate_procedural_zone(
                zone,
                surface,
                base_plus_manual,
                model_resolver=zone_model_resolver,
                water_volumes=water_vols or (),
            )
            zone_cache[zone] = cached
        proc_all.extend(cached)
    return tuple(proc_all)


__all__ = [
    "ATMOSPHERE_ENTITY_CLASSES",
    "LIGHT_VISUAL_KV_KEYS",
    "OverlayChangeMask",
    "OverlayDomainRevisions",
    "OverlayDomainTracker",
    "PROP_3D_KV_KEYS",
    "PROP_3D_OBJECT_KINDS",
    "added_entity_to_scene_object",
    "compile_manual_overlay_objects",
    "compute_overlay_change_mask",
    "evaluate_overlay_procedural_zones",
    "is_light_visual_only_mask",
]
