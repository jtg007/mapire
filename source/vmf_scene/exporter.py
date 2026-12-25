"""Deterministic non-destructive VMF exporter & roundtrip structure verifier (D-160).

Rules:
- Never overwrites the loaded original VMF (raises ``ValueError`` if paths resolve equally).
- Uses ``srctools.VMF`` so brushes, displacements, entities, entity outputs (``connections``),
  visgroups, and original key/classname casing of unchanged entities are preserved verbatim.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from srctools import Keyvalues, Output, Side, Solid, UVAxis, VMF, Vec

from core.atomic_io import atomic_write_text
from core.block_zones import (
    CLIP_MIN_XY_SPAN_HU,
    CLIP_MIN_Z_SPAN_HU,
    SOURCE_SAFE_COORD_LIMIT_HU,
    clamp_source_span,
)
from core.map_zones import (
    build_zone_entity_keyvalues,
    decompose_polygon_to_convex_2d,
    map_zone_spec,
)
from core.scene.interfaces import SceneObject
from core.scene.overlay import VmfOverlayDocument
from core.scene.vmf_io_graph import parse_connection_spec
from core.scene.vmf_math import fmt_num as _fmt_num, fmt_vec3 as _fmt_vec3
from core.source_paths import normalize_material_name
from core.stock_prop_scaling import (
    is_foliage_prop_model,
    is_identity_prop_scale,
    normalize_canonical_prop_model_path,
    quantize_stock_prop_scale,
)

from ._locale import c_numeric_locale
from .atmosphere_export import apply_world_overrides_to_vmf
from .cordon_export import VmfCordonExportSummary, apply_cordon_region_to_vmf
from .empires_export import (
    apply_entity_io_overrides_to_vmf,
    attach_added_entity_brush_if_needed,
    ensure_added_overlay_sides,
)
from .instance_export import (
    VISGROUP_MAPIRE_INSTANCES,
    VISGROUP_MAPIRE_STRUCTURES,
    export_vmf_instances_to_vmf,
    export_vmf_structures_to_vmf,
)
from .material_export import (
    apply_face_lightmap_overrides_to_vmf,
    apply_face_material_overrides_to_vmf,
)
from .sanitizer_export import apply_sanitizer_to_vmf
from .srctools_adapter import (
    apply_displacement_deltas_to_side,
    export_vmf_text,
    find_or_create_visgroup,
    index_displacement_sides,
)
from .vis_helpers_export import (
    VISGROUP_MAPIRE_VIS_HELPERS,
    export_vis_helper_volumes_to_vmf,
)
from .visgroups import collect_base_world_solid_visgroups
from ..brush_entity_vmf import remove_replaced_world_solids_from_vmf
from ..convex_brush_vmf import (
    VISGROUP_MAPIRE_CONVEX_BRUSHES,
    export_convex_brushes_to_vmf,
)
from ..mprefab_bundle import (
    VISGROUP_MAPIRE_MPREFABS,
    VISGROUP_MAPIRE_MPREFAB_VIS,
    VISGROUP_MAPIRE_MPREFAB_ZONES,
    export_vmf_mprefabs_to_vmf,
)

VISGROUP_MAPIRE_EDITS = "mapire_edits"
VISGROUP_MAPIRE_PROCEDURAL = "mapire_procedural"
VISGROUP_MAPIRE_BLOCK_ZONES = "mapire_block_zones"
DEFAULT_VMF_ROUTE_OVERLAY_MATERIAL = "maps/emp_mvalley/road_overlay"


@dataclass(frozen=True)
class VmfMergeExportReport:
    """Structured summary returned by ``export_vmf_with_overlay``."""

    output_path: Path
    moved_count: int
    kv_edited_count: int
    deleted_count: int
    added_count: int
    procedural_count: int
    skipped_orphaned_ids: tuple[int, ...]
    visgroups_written: tuple[str, ...]
    displacements_edited_count: int = 0
    block_volumes_added_count: int = 0
    atmosphere_changes_count: int = 0
    io_edited_count: int = 0
    faces_material_edited_count: int = 0
    faces_lightmap_edited_count: int = 0
    vis_helpers_added_count: int = 0
    structures_added_count: int = 0
    instances_added_count: int = 0
    mprefabs_added_count: int = 0
    convex_brushes_added_count: int = 0
    replaced_solids_removed_count: int = 0
    sanitizer_changes_count: int = 0
    cordon_applied: bool = False
    cordon_summary: VmfCordonExportSummary | None = None


@dataclass(frozen=True)
class VmfStructureSummary:
    """Structural inventory used to verify lossless roundtrips."""

    world_brushes: int
    entity_brushes: int
    total_brushes: int
    displacements: int
    displacement_powers: tuple[tuple[int, int], ...]
    entities: int
    entity_classnames_exact: tuple[tuple[str, int], ...]
    entity_key_casing_sample: tuple[tuple[int, str, tuple[str, ...]], ...]
    entity_outputs: int
    output_signatures: tuple[tuple[str, str, str, str, float, int], ...]
    visgroups: int


@dataclass(frozen=True)
class VmfRoundtripDiff:
    """Automated comparison between original and exported VMF structures."""

    lost_brushes: int
    lost_displacements: int
    lost_entities: int
    lost_outputs: int
    classname_casing_mismatches: tuple[str, ...]
    key_casing_mismatches: tuple[str, ...]

    @property
    def is_lossless(self) -> bool:
        return (
            self.lost_brushes == 0
            and self.lost_displacements == 0
            and self.lost_entities == 0
            and self.lost_outputs == 0
            and not self.classname_casing_mismatches
            and not self.key_casing_mismatches
        )


def default_mapire_export_path(source_vmf_path: str | Path) -> Path:
    """Return ``<mapname>_mapire.vmf`` next to ``source_vmf_path``."""
    src = Path(source_vmf_path)
    return src.with_name(f"{src.stem}_mapire.vmf")


def parse_vmf_file(path: str | Path) -> VMF:
    """Parse a VMF file read-only via ``srctools``."""
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    with c_numeric_locale():
        kv = Keyvalues.parse(text, str(p))
        return VMF.parse(kv)


def summarize_vmf_structure(path: str | Path) -> VmfStructureSummary:
    """Count brushes, displacements, entities, outputs, and exact key/classname casing."""
    vmf = parse_vmf_file(path)
    w_brushes = len(vmf.brushes)
    e_brushes = sum(len(ent.solids) for ent in vmf.entities)
    disp_powers: Counter[int] = Counter()
    for solid in vmf.brushes:
        for side in solid.sides:
            if side.is_disp:
                disp_powers[int(side.disp_power)] += 1
    for ent in vmf.entities:
        for solid in ent.solids:
            for side in solid.sides:
                if side.is_disp:
                    disp_powers[int(side.disp_power)] += 1

    exact_classes: Counter[str] = Counter()
    key_casing: list[tuple[int, str, tuple[str, ...]]] = []
    outputs_list: list[tuple[str, str, str, str, float, int]] = []

    for ent in vmf.entities:
        cname = str(ent.get("classname", ""))
        exact_classes[cname] += 1
        try:
            eid = int(ent.id)
        except (TypeError, ValueError):
            eid = -1
        key_casing.append((eid, cname, tuple(str(k) for k in ent)))
        for out in ent.outputs:
            outputs_list.append(
                (
                    str(out.output),
                    str(out.target),
                    str(out.input),
                    str(out.params),
                    round(float(out.delay), 4),
                    int(out.times),
                )
            )

    key_casing.sort(key=lambda item: (item[0], item[1]))
    outputs_list.sort()
    return VmfStructureSummary(
        world_brushes=w_brushes,
        entity_brushes=e_brushes,
        total_brushes=w_brushes + e_brushes,
        displacements=sum(disp_powers.values()),
        displacement_powers=tuple(sorted(disp_powers.items())),
        entities=len(vmf.entities),
        entity_classnames_exact=tuple(sorted(exact_classes.items())),
        entity_key_casing_sample=tuple(key_casing),
        entity_outputs=len(outputs_list),
        output_signatures=tuple(outputs_list),
        visgroups=len(vmf.vis_tree),
    )


def compare_vmf_structure(original_path: str | Path, exported_path: str | Path) -> VmfRoundtripDiff:
    """Compare original vs. exported VMF and report any lost geometry, entities, outputs, or casing drift."""
    a = summarize_vmf_structure(original_path)
    b = summarize_vmf_structure(exported_path)

    lost_brushes = max(0, a.total_brushes - b.total_brushes)
    lost_displacements = max(0, a.displacements - b.displacements)
    lost_entities = max(0, a.entities - b.entities)
    lost_outputs = max(0, a.entity_outputs - b.entity_outputs)

    a_cls = dict(a.entity_classnames_exact)
    b_cls = dict(b.entity_classnames_exact)
    cls_mismatches = tuple(
        f"{k}: orig={cnt}, exported={b_cls.get(k, 0)}"
        for k, cnt in sorted(a_cls.items())
        if b_cls.get(k, 0) < cnt
    )

    a_keys_by_id = {(eid, cname): keys for eid, cname, keys in a.entity_key_casing_sample if eid >= 0}
    b_keys_by_id = {(eid, cname): keys for eid, cname, keys in b.entity_key_casing_sample if eid >= 0}
    key_mismatches: list[str] = []
    for key_id, orig_keys in a_keys_by_id.items():
        exp_keys = b_keys_by_id.get(key_id)
        if exp_keys is None:
            key_mismatches.append(f"entity {key_id} missing")
            continue
        if set(orig_keys) != set(exp_keys):
            diff_missing = sorted(set(orig_keys) - set(exp_keys))
            if diff_missing:
                key_mismatches.append(f"entity {key_id} keys changed: {diff_missing[:5]}")
                if len(key_mismatches) >= 10:
                    break

    return VmfRoundtripDiff(
        lost_brushes=lost_brushes,
        lost_displacements=lost_displacements,
        lost_entities=lost_entities,
        lost_outputs=lost_outputs,
        classname_casing_mismatches=cls_mismatches,
        key_casing_mismatches=tuple(key_mismatches),
    )


def export_vmf_readonly_roundtrip(
    source_vmf_path: str | Path,
    output_vmf_path: str | Path | None = None,
) -> Path:
    """Export ``source_vmf_path`` deterministically via ``srctools`` to a NEW VMF file.

    In Wave 1 (empty overlay) this produces a lossless copy preserving original
    brushes, displacements, entities, outputs, visgroups, and exact key/classname
    casing without touching the original file.
    """
    src = Path(source_vmf_path).resolve()
    out = (
        default_mapire_export_path(src)
        if output_vmf_path is None
        else Path(output_vmf_path)
    ).resolve()
    if out == src:
        raise ValueError("Non-destructive export refuses to overwrite the original VMF file")

    with c_numeric_locale():
        vmf = parse_vmf_file(src)
        base_world_vgs = collect_base_world_solid_visgroups(vmf)
        exported_text = export_vmf_text(
            vmf,
            world_solid_visgroups=base_world_vgs or None,
            inc_version=False,
        )
    return atomic_write_text(out, exported_text, encoding="utf-8", newline="\n")


def export_vmf_with_overlay(
    source_vmf_path: str | Path,
    overlay: VmfOverlayDocument,
    *,
    procedural_objects: Iterable[SceneObject] = (),
    output_vmf_path: str | Path | None = None,
    road_overlay_material: str = DEFAULT_VMF_ROUTE_OVERLAY_MATERIAL,
    apply_cordon: bool = False,
    scaled_mprefab_models: Mapping[tuple[str, float], str] | None = None,
    scaled_stock_props: Mapping[tuple[str, float], str] | None = None,
) -> VmfMergeExportReport:
    """Deterministically merge ``overlay`` + ``procedural_objects`` onto read-only ``source_vmf_path``.

    Guarantees:
    - Refuses to overwrite ``source_vmf_path``.
    - Preserves all untouched brushes, displacements, entities, outputs, visgroups, and exact
      original key/classname casing verbatim.
    - Tags modified/added entities with Visgroup ``mapire_edits`` and procedural-zone entities
      with Visgroup ``mapire_procedural``.
    - Deterministic output: identical inputs always produce byte-identical ``<name>_mapire.vmf``.
    """
    src = Path(source_vmf_path).resolve()
    out = (
        default_mapire_export_path(src)
        if output_vmf_path is None
        else Path(output_vmf_path)
    ).resolve()
    if out == src:
        raise ValueError("Non-destructive export refuses to overwrite the original VMF file")

    proc_list = sorted(procedural_objects, key=lambda o: o.object_id)

    moved_count = 0
    kv_edited_count = 0
    deleted_count = 0
    added_count = 0
    procedural_count = 0
    displacements_edited_count = 0
    block_volumes_added_count = 0
    atmosphere_changes_count = 0
    io_edited_count = 0
    faces_material_edited_count = 0
    faces_lightmap_edited_count = 0
    vis_helpers_added_count = 0
    structures_added_count = 0
    instances_added_count = 0
    mprefabs_added_count = 0
    sanitizer_changes_count = 0
    skipped_orphans: list[int] = []
    visgroups_written: list[str] = []

    with c_numeric_locale():
        vmf = parse_vmf_file(src)
        base_world_vgs = collect_base_world_solid_visgroups(vmf)

        # Index base entities by integer Hammer ID
        ent_by_id: dict[int, object] = {}
        for ent in list(vmf.entities):
            try:
                ent_by_id[int(ent.id)] = ent
            except (TypeError, ValueError):
                continue

        # Pre-check whether we need mapire_edits / mapire_procedural visgroups
        has_world_overrides = (
            overlay.world_overrides is not None and not overlay.world_overrides.is_empty
        )
        has_valid_edits = (
            any(
                ov.op in ("move", "set_kv", "scale") and ov.hammer_id in ent_by_id
                for ov in overlay.entity_overrides
            )
            or any(iov.hammer_id in ent_by_id for iov in overlay.entity_io_overrides)
            or bool(overlay.added_entities)
            or has_world_overrides
        )
        has_proc = bool(proc_list)
        block_vols = sorted(overlay.block_volumes(), key=lambda v: v.volume_id)

        vg_edits = None
        vg_proc = None
        vg_blocks = None
        if has_valid_edits:
            vg_edits = find_or_create_visgroup(vmf, VISGROUP_MAPIRE_EDITS, (82, 184, 255))
            visgroups_written.append(vg_edits.name)
        if has_proc:
            vg_proc = find_or_create_visgroup(vmf, VISGROUP_MAPIRE_PROCEDURAL, (108, 224, 132))
            visgroups_written.append(vg_proc.name)
        if block_vols:
            vg_blocks = find_or_create_visgroup(vmf, VISGROUP_MAPIRE_BLOCK_ZONES, (220, 75, 110))
            visgroups_written.append(vg_blocks.name)

        # 1) Apply entity_overrides deterministically (sorted by hammer_id, then op)
        # Group overrides per hammer_id so move + set_kv compose cleanly and delete wins.
        grouped: dict[int, list] = {}
        for ov in overlay.entity_overrides:
            grouped.setdefault(int(ov.hammer_id), []).append(ov)

        for hid in sorted(grouped.keys()):
            ent = ent_by_id.get(hid)
            if ent is None:
                skipped_orphans.append(hid)
                continue
            ops = grouped[hid]
            if any(o.op == "delete" for o in ops):
                vmf.remove_ent(ent)
                deleted_count += 1
                continue
            did_move = False
            did_kv = False
            scale_val: float | None = None
            for o in ops:
                if o.op == "move":
                    if o.origin is not None:
                        ent["origin"] = _fmt_vec3(o.origin)
                    if o.angles is not None:
                        ent["angles"] = _fmt_vec3(o.angles)
                    did_move = True
                elif o.op == "set_kv":
                    for k, v in sorted(o.values):
                        if str(k).startswith("_mapire_"):
                            continue
                        ent[str(k)] = str(v)
                    did_kv = True
                elif o.op == "scale" and o.scale is not None:
                    scale_val = float(o.scale)
            if scale_val is not None and not is_identity_prop_scale(scale_val):
                orig_mdl = str(ent.get("model", "") or "").strip()
                norm_orig = normalize_canonical_prop_model_path(orig_mdl)
                q_scale = quantize_stock_prop_scale(scale_val)
                baked = scaled_stock_props.get((norm_orig, q_scale)) if scaled_stock_props else None
                if baked:
                    ent["model"] = baked
                for stale_key in ("uniformscale", "modelscale"):
                    if stale_key in ent:
                        del ent[stale_key]
                if is_foliage_prop_model(orig_mdl):
                    ent["disableselfshadowing"] = "1"
                    ent["ignorenormals"] = "1"
                did_kv = True
            if did_move:
                moved_count += 1
            if did_kv:
                kv_edited_count += 1
            if (did_move or did_kv) and vg_edits is not None:
                ent.visgroup_ids.add(vg_edits.id)

        # 1b) Apply non-destructive Entity I/O overrides onto remaining base entities (VMF 4c)
        if overlay.entity_io_overrides:
            live_ent_by_id = {
                hid: ent for hid, ent in ent_by_id.items() if hid not in overlay.deleted_hammer_ids()
            }
            io_edited_count, io_orphans = apply_entity_io_overrides_to_vmf(
                live_ent_by_id,
                overlay.entity_io_overrides,
                visgroup_id=vg_edits.id if vg_edits is not None else None,
            )
            for hid in io_orphans:
                if hid not in skipped_orphans:
                    skipped_orphans.append(hid)

        # 1c) Prevent duplicate sky_camera / stacked 3D-skybox cloud sea when overlay replaces them.
        if any(e.classname.strip().lower() == "sky_camera" for e in overlay.added_entities):
            for base_ent in list(vmf.entities):
                if str(base_ent.get("classname", "")).strip().lower() == "sky_camera":
                    vmf.remove_ent(base_ent)
        if any(
            str(getattr(b, "group_id", "") or "").strip().lower() == "skybox_3d"
            and str(getattr(b, "label", "") or "").strip().lower() == "cloud_abyss_deck"
            for b in overlay.convex_brushes
        ):
            for base_ent in list(vmf.entities):
                if (
                    str(base_ent.get("classname", "")).strip().lower() == "func_brush"
                    and str(base_ent.get("targetname", "")).strip().lower().startswith("tg_cloud_sea_sky_")
                ):
                    vmf.remove_ent(base_ent)

        # 2) Append manually added entities (sorted by entity_id for determinism)
        added_overlay_ents: list[Any] = []
        for added in sorted(overlay.added_entities, key=lambda e: e.entity_id):
            ent = vmf.create_ent(
                classname=added.classname,
                origin=_fmt_vec3(added.origin),
                angles=_fmt_vec3(added.angles),
            )
            if added.model and added.classname.strip().lower() not in ("emp_imp_commander", "emp_nf_commander"):
                export_mdl = added.model
                added_sc = float(getattr(added, "scale", 1.0))
                if not is_identity_prop_scale(added_sc) and scaled_stock_props:
                    norm_orig = normalize_canonical_prop_model_path(added.model)
                    baked = scaled_stock_props.get((norm_orig, quantize_stock_prop_scale(added_sc)))
                    if baked:
                        export_mdl = baked
                ent["model"] = export_mdl
            if added.classname.lower() == "prop_static" and not any(
                k.lower() == "solid" for k, _ in added.keyvalues
            ):
                ent["solid"] = "6"
            for k, v in sorted(added.keyvalues):
                kl = str(k).lower()
                if str(k).startswith("_mapire_"):
                    continue
                if added.classname.lower() == "prop_static" and kl in ("uniformscale", "modelscale"):
                    continue
                ent[str(k)] = str(v)
            if added.classname.strip().lower() in ("light", "light_spot"):
                # Source 2007/Empires VRAD -hdr emits "unknown light specifier type -" when _lightHDR is absent/empty (D-104).
                if not str(ent.get("_lightHDR") or "").strip():
                    ent["_lightHDR"] = "-1 -1 -1 1"
                if not str(ent.get("_lightscaleHDR") or "").strip():
                    ent["_lightscaleHDR"] = "1"
            if (
                added.classname.lower() == "prop_static"
                and not is_identity_prop_scale(float(getattr(added, "scale", 1.0)))
                and is_foliage_prop_model(added.model)
            ):
                ent["disableselfshadowing"] = "1"
                ent["ignorenormals"] = "1"
            for out_name, out_spec in added.connections:
                parsed_out = parse_connection_spec(str(out_name), str(out_spec))
                if parsed_out is not None:
                    ent.add_out(
                        Output(
                            parsed_out.output,
                            parsed_out.target,
                            parsed_out.input_name,
                            parsed_out.params,
                            float(parsed_out.delay),
                            times=int(parsed_out.times),
                            comma_sep=True,
                        )
                    )
            attach_added_entity_brush_if_needed(vmf, ent, added)
            if added.classname.strip().lower() == "info_overlay":
                added_overlay_ents.append(ent)
            if vg_edits is not None:
                ent.visgroup_ids.add(vg_edits.id)
            added_count += 1

        # 3) Append evaluated procedural-zone props (sorted by object_id for determinism)
        for obj in proc_list:
            ent = vmf.create_ent(
                classname=obj.classname,
                origin=_fmt_vec3(obj.origin),
                angles=_fmt_vec3(obj.angles),
            )
            if obj.model:
                ent["model"] = obj.model
            for k, v in sorted(obj.kv):
                if str(k).startswith("_mapire_"):
                    continue
                ent[str(k)] = str(v)
            if obj.classname.lower() == "prop_static" and "solid" not in ent:
                ent["solid"] = "6"
            if vg_proc is not None:
                ent.visgroup_ids.add(vg_proc.id)
            procedural_count += 1

        # 4) Apply non-destructive displacement Z & blend-alpha deltas (Wave 3, sorted by side_id)
        if overlay.displacement_deltas:
            disp_sides_by_id = index_displacement_sides(vmf)
            sorted_deltas = sorted(
                (d for d in overlay.displacement_deltas if isinstance(d, dict) and "side_id" in d),
                key=lambda item: int(item["side_id"]),
            )
            for delta_entry in sorted_deltas:
                sid = int(delta_entry["side_id"])
                side = disp_sides_by_id.get(sid)
                if side is None:
                    continue
                if apply_displacement_deltas_to_side(
                    side,
                    dz_by_index=delta_entry.get("dz") if isinstance(delta_entry.get("dz"), dict) else None,
                    d_alpha_by_index=(
                        delta_entry.get("d_alpha") if isinstance(delta_entry.get("d_alpha"), dict) else None
                    ),
                ):
                    displacements_edited_count += 1
            if displacements_edited_count > 0:
                from .skybox_sync import sync_sculpted_cloud_abyss_skybox_on_vmf

                sync_sculpted_cloud_abyss_skybox_on_vmf(vmf)

        # 5) Emit non-destructive overlay road decals (info_overlay) for VMF overlay routes
        if overlay.routes:
            import math as _math

            disp_boxes: list[tuple[int, float, float, float, float, float]] = []
            for solid in list(vmf.brushes) + [s for e in vmf.entities for s in e.solids]:
                for side in solid.sides:
                    if not side.is_disp:
                        continue
                    try:
                        sid = int(side.id)
                    except (TypeError, ValueError):
                        continue
                    pts_xyz = [
                        (float(v.x), float(v.y), float(v.z))
                        for v in (side.planes or ())
                    ]
                    if not pts_xyz:
                        continue
                    xs = [p[0] for p in pts_xyz]
                    ys = [p[1] for p in pts_xyz]
                    zs = [p[2] for p in pts_xyz]
                    disp_boxes.append((sid, min(xs), max(xs), min(ys), max(ys), sum(zs) / len(zs)))

            for route in sorted(overlay.routes, key=lambda r: r.route_id):
                if not route.add_decal or len(route.points) < 2 or not disp_boxes:
                    continue
                hw = max(16.0, float(route.width_hu) * 0.5)
                pts = route.points
                for seg_i in range(len(pts) - 1):
                    x0, y0 = float(pts[seg_i][0]), float(pts[seg_i][1])
                    x1, y1 = float(pts[seg_i + 1][0]), float(pts[seg_i + 1][1])
                    dx = x1 - x0
                    dy = y1 - y0
                    total_len = _math.hypot(dx, dy)
                    if total_len < 8.0:
                        continue
                    tx = dx / total_len
                    ty = dy / total_len
                    px = -ty
                    py = tx
                    n_chunks = max(1, int(_math.ceil(total_len / 512.0)))
                    chunk_len = total_len / n_chunks
                    hl = chunk_len * 0.5
                    for c_i in range(n_chunks):
                        t_mid = (c_i + 0.5) / n_chunks
                        mx = x0 + dx * t_mid
                        my = y0 + dy * t_mid
                        pad = max(hl, hw) + 64.0
                        matched = [
                            (sid, avg_z)
                            for sid, bx0, bx1, by0, by1, avg_z in disp_boxes
                            if bx1 >= (mx - pad) and bx0 <= (mx + pad) and by1 >= (my - pad) and by0 <= (my + pad)
                        ]
                        if not matched:
                            continue
                        mz = sum(z for _, z in matched) / len(matched)
                        side_ids = sorted({sid for sid, _ in matched})
                        ov_ent = vmf.create_ent(
                            classname="info_overlay",
                            origin=_fmt_vec3((mx, my, mz)),
                            angles="0 0 0",
                        )
                        route_mat = (
                            normalize_material_name(route.overlay_material)
                            if getattr(route, "overlay_material", "")
                            else ""
                        )
                        ov_ent["material"] = (
                            route_mat
                            or normalize_material_name(road_overlay_material)
                            or DEFAULT_VMF_ROUTE_OVERLAY_MATERIAL
                        )
                        ov_ent["sides"] = " ".join(str(sid) for sid in side_ids)
                        ov_ent["BasisOrigin"] = _fmt_vec3((mx, my, mz))
                        ov_ent["BasisNormal"] = "0 0 1"
                        ov_ent["BasisU"] = _fmt_vec3((tx, ty, 0.0))
                        ov_ent["BasisV"] = _fmt_vec3((px, py, 0.0))
                        ov_ent["uv0"] = _fmt_vec3((-hl, -hw, 0.0))
                        ov_ent["uv1"] = _fmt_vec3((-hl, hw, 0.0))
                        ov_ent["uv2"] = _fmt_vec3((hl, hw, 0.0))
                        ov_ent["uv3"] = _fmt_vec3((hl, -hw, 0.0))
                        ov_ent["StartU"] = "0"
                        ov_ent["EndU"] = f"{max(0.5, chunk_len / max(route.width_hu, 64.0)):.3f}"
                        ov_ent["StartV"] = "0"
                        ov_ent["EndV"] = "1"
                        ov_ent["RenderOrder"] = "0"
                        ov_ent["fademindist"] = "-1"
                        ov_ent["fademaxdist"] = "0"
                        if vg_edits is not None:
                            ov_ent.visgroup_ids.add(vg_edits.id)
                        added_count += 1

        # 6) Emit non-destructive world clip brushes & Empires/Bot brush entities
        #    for Mapire Zones (box or polygon footprints, sorted deterministically by ID).
        coord_limit = SOURCE_SAFE_COORD_LIMIT_HU
        added_block_solid_ids: set[int] = set()
        for bvol in block_vols:
            spec = map_zone_spec(bvol.resolved_zone_kind)
            mat = bvol.material if spec.is_world_clip else spec.brush_material
            col_rgb = spec.editor_rgb_255
            z0, z1 = clamp_source_span(
                bvol.bounds_min[2],
                bvol.bounds_max[2],
                limit=coord_limit,
                min_span=CLIP_MIN_Z_SPAN_HU,
            )
            solids_for_vol: list[Solid] = []
            if bvol.points_xy and len(bvol.points_xy) >= 3:
                clamped_xy = [
                    (
                        max(-coord_limit, min(coord_limit, float(px))),
                        max(-coord_limit, min(coord_limit, float(py))),
                    )
                    for px, py in bvol.points_xy
                ]
                for ring in decompose_polygon_to_convex_2d(clamped_xy):
                    rxs = [p[0] for p in ring]
                    rys = [p[1] for p in ring]
                    rmin_x, rmax_x = min(rxs), max(rxs)
                    rmin_y, rmax_y = min(rys), max(rys)
                    sides: list[Side] = [
                        Side(
                            vmf,
                            (
                                Vec(rmin_x, rmax_y, z1),
                                Vec(rmax_x, rmax_y, z1),
                                Vec(rmax_x, rmin_y, z1),
                            ),
                            mat=mat,
                            uaxis=UVAxis(1, 0, 0, 0, 0.25),
                            vaxis=UVAxis(0, -1, 0, 0, 0.25),
                        ),
                        Side(
                            vmf,
                            (
                                Vec(rmin_x, rmin_y, z0),
                                Vec(rmax_x, rmin_y, z0),
                                Vec(rmax_x, rmax_y, z0),
                            ),
                            mat=mat,
                            uaxis=UVAxis(1, 0, 0, 0, 0.25),
                            vaxis=UVAxis(0, -1, 0, 0, 0.25),
                        ),
                    ]
                    k = len(ring)
                    for i in range(k):
                        ax, ay = ring[i]
                        bx, by = ring[(i + 1) % k]
                        e = Vec(bx - ax, by - ay, 0.0).norm()
                        if e.mag_sq() < 1e-6:
                            e = Vec(1.0, 0.0, 0.0)
                        sides.append(
                            Side(
                                vmf,
                                (Vec(bx, by, z0), Vec(ax, ay, z0), Vec(ax, ay, z1)),
                                mat=mat,
                                uaxis=UVAxis(e.x, e.y, 0.0, 0.0, 0.25),
                                vaxis=UVAxis(0.0, 0.0, -1.0, 0.0, 0.25),
                            )
                        )
                    sol = Solid(vmf, sides=sides)
                    sol.editor_color = Vec(col_rgb[0], col_rgb[1], col_rgb[2])
                    solids_for_vol.append(sol)
            if not solids_for_vol:
                bx0, bx1 = clamp_source_span(
                    bvol.bounds_min[0],
                    bvol.bounds_max[0],
                    limit=coord_limit,
                    min_span=CLIP_MIN_XY_SPAN_HU,
                )
                by0, by1 = clamp_source_span(
                    bvol.bounds_min[1],
                    bvol.bounds_max[1],
                    limit=coord_limit,
                    min_span=CLIP_MIN_XY_SPAN_HU,
                )
                prism = vmf.make_prism(
                    Vec(bx0, by0, z0),
                    Vec(bx1, by1, z1),
                    mat=mat,
                )
                prism.solid.editor_color = Vec(col_rgb[0], col_rgb[1], col_rgb[2])
                solids_for_vol.append(prism.solid)

            if spec.is_world_clip:
                for sol in solids_for_vol:
                    if vg_blocks is not None:
                        sol.visgroup_ids.add(vg_blocks.id)
                    vmf.add_brush(sol)
                    added_block_solid_ids.add(int(sol.id))
            else:
                assert spec.classname is not None
                kvs = build_zone_entity_keyvalues(
                    bvol.resolved_zone_kind,
                    team=bvol.team,
                    damage=bvol.damage,
                    nav_tags=bvol.nav_tags,
                )
                ent = vmf.create_ent(classname=spec.classname)
                for k, v in kvs.items():
                    if v != "":
                        ent[k] = v
                for sol in solids_for_vol:
                    ent.solids.append(sol)
                if vg_blocks is not None:
                    ent.visgroup_ids.add(vg_blocks.id)
            block_volumes_added_count += 1

        # 7) Apply non-destructive atmosphere, skybox, fog, sky_camera & tonemap overrides (VMF 2a)
        if has_world_overrides:
            atm_summary = apply_world_overrides_to_vmf(
                vmf,
                overlay.world_overrides,
                visgroup_id=vg_edits.id if vg_edits is not None else None,
            )
            atmosphere_changes_count = atm_summary.changed_count

        # 8) Apply non-destructive face material & displacement lightmapscale overrides (VMF 5a/5b)
        if overlay.face_material_overrides:
            mat_summary = apply_face_material_overrides_to_vmf(vmf, overlay.face_material_overrides)
            faces_material_edited_count = mat_summary.total_faces_changed
        if overlay.face_lightmap_overrides:
            lm_summary = apply_face_lightmap_overrides_to_vmf(vmf, overlay.face_lightmap_overrides)
            faces_lightmap_edited_count = lm_summary.sides_changed

        # 9) Emit non-destructive VIS-helper volumes (toolsnodraw blockers, toolshint planes, func_viscluster)
        vis_helper_summary = export_vis_helper_volumes_to_vmf(vmf, overlay.vis_helper_volumes)
        vis_helpers_added_count = vis_helper_summary.total_volumes_added
        if vis_helper_summary.visgroup_name is not None:
            visgroups_written.append(vis_helper_summary.visgroup_name)

        # 10) Emit non-destructive VMF Structures (func_detail) & func_instance references (VMF 6b)
        struct_summary = export_vmf_structures_to_vmf(vmf, overlay.structures())
        structures_added_count = struct_summary.structures_added
        if struct_summary.visgroup_name is not None:
            visgroups_written.append(struct_summary.visgroup_name)
        inst_summary = export_vmf_instances_to_vmf(vmf, overlay.prefab_instance_items())
        instances_added_count = inst_summary.instances_added
        if inst_summary.visgroup_name is not None:
            visgroups_written.append(inst_summary.visgroup_name)
        mprefab_summary = export_vmf_mprefabs_to_vmf(
            vmf,
            overlay.mprefab_instances(),
            scaled_model_paths=scaled_mprefab_models,
        )
        mprefabs_added_count = mprefab_summary.instances_added
        for vg_name in mprefab_summary.visgroup_names:
            if vg_name not in visgroups_written:
                visgroups_written.append(vg_name)

        # 10a) Strip thawed/replaced base solids (& empty brush entities) before emitting overlay replacements (Etappe 3C.2)
        replaced_removal = remove_replaced_world_solids_from_vmf(
            vmf,
            getattr(overlay, "replaced_world_solid_ids", ()),
        )
        replaced_solids_removed_count = replaced_removal.total_solids_removed

        # 10b) Emit non-destructive 3D ConvexBrush solids & Multi-Solid FGD Brush Entities (Etappe 3A.2 / 3C.1)
        convex_brush_summary = export_convex_brushes_to_vmf(
            vmf,
            overlay.convex_brushes,
            cordon=overlay.cordon if (apply_cordon and overlay.cordon is not None) else None,
            brush_entities=getattr(overlay, "brush_entities", ()),
        )
        convex_brushes_added_count = convex_brush_summary.brushes_added
        if (
            convex_brush_summary.visgroup_name is not None
            and convex_brush_summary.visgroup_name not in visgroups_written
        ):
            visgroups_written.append(convex_brush_summary.visgroup_name)

        # 11) Apply optional non-destructive BSPSource-Decompile-Sanitizer rules at export time (VMF 6c)
        if overlay.sanitizer_ops is not None and not overlay.sanitizer_ops.is_empty:
            san_summary = apply_sanitizer_to_vmf(vmf, overlay.sanitizer_ops)
            sanitizer_changes_count = san_summary.total_changes

        # 12) Optional Region-Compile Cordon Box slicing & leak-proof skybox hull seal (Fast Region Compile)
        cordon_summary: VmfCordonExportSummary | None = None
        if apply_cordon and overlay.cordon is not None:
            cordon_summary = apply_cordon_region_to_vmf(
                vmf,
                overlay.cordon,
                ensure_test_spawns=True,
                source_vmf_path=src,
            )
            if cordon_summary.visgroup_name is not None and cordon_summary.visgroup_name not in visgroups_written:
                visgroups_written.append(cordon_summary.visgroup_name)

        # 12b) Deterministically bind info_overlay 'sides' AFTER ConvexBrush, replaced-solid & Cordon edits (<= 64 sides)
        from ..overlay_vmf import rebind_info_overlay_sides_in_srctools_vmf

        rebind_info_overlay_sides_in_srctools_vmf(
            vmf,
            target_entities=added_overlay_ents or None,
            prune_empty_in_cordon=bool(cordon_summary is not None and cordon_summary.applied),
        )

        # Preserve original base worldspawn solid visgroups + attach Mapire world-solid visgroups
        surviving_world_ids = {int(sol.id) for sol in vmf.brushes}
        merged_world_vgs: dict[int, list[int]] = {}
        for sid, vgs in base_world_vgs.items():
            if sid in surviving_world_ids:
                merged_world_vgs[sid] = list(vgs)
        if vg_blocks is not None and added_block_solid_ids:
            for sid in sorted(added_block_solid_ids):
                if sid in surviving_world_ids:
                    merged_world_vgs.setdefault(sid, []).append(int(vg_blocks.id))
        if vis_helper_summary.visgroup_id is not None and vis_helper_summary.world_solid_ids:
            for sid in vis_helper_summary.world_solid_ids:
                if sid in surviving_world_ids:
                    merged_world_vgs.setdefault(int(sid), []).append(int(vis_helper_summary.visgroup_id))
        if mprefab_summary.vis_blocker_visgroup_id is not None and mprefab_summary.vis_blocker_world_solid_ids:
            for sid in mprefab_summary.vis_blocker_world_solid_ids:
                if sid in surviving_world_ids:
                    merged_world_vgs.setdefault(int(sid), []).append(int(mprefab_summary.vis_blocker_visgroup_id))
        if mprefab_summary.zone_clip_visgroup_id is not None and mprefab_summary.zone_clip_world_solid_ids:
            for sid in mprefab_summary.zone_clip_world_solid_ids:
                if sid in surviving_world_ids:
                    merged_world_vgs.setdefault(int(sid), []).append(int(mprefab_summary.zone_clip_visgroup_id))
        if convex_brush_summary.visgroup_id is not None and convex_brush_summary.world_solid_ids:
            for sid in convex_brush_summary.world_solid_ids:
                if sid in surviving_world_ids:
                    merged_world_vgs.setdefault(int(sid), []).append(int(convex_brush_summary.visgroup_id))
        if cordon_summary is not None and cordon_summary.visgroup_id is not None and cordon_summary.seal_world_solid_ids:
            for sid in cordon_summary.seal_world_solid_ids:
                if sid in surviving_world_ids:
                    merged_world_vgs.setdefault(int(sid), []).append(int(cordon_summary.visgroup_id))
        world_solid_visgroups = (
            {sid: tuple(vgs) for sid, vgs in sorted(merged_world_vgs.items())}
            if merged_world_vgs
            else None
        )
        exported_text = export_vmf_text(
            vmf,
            world_solid_visgroups=world_solid_visgroups,
            inc_version=False,
        )

    atomic_write_text(out, exported_text, encoding="utf-8", newline="\n")

    return VmfMergeExportReport(
        output_path=out,
        moved_count=moved_count,
        kv_edited_count=kv_edited_count,
        deleted_count=deleted_count,
        added_count=added_count,
        procedural_count=procedural_count,
        skipped_orphaned_ids=tuple(skipped_orphans),
        visgroups_written=tuple(visgroups_written),
        displacements_edited_count=displacements_edited_count,
        block_volumes_added_count=block_volumes_added_count,
        atmosphere_changes_count=atmosphere_changes_count,
        io_edited_count=io_edited_count,
        faces_material_edited_count=faces_material_edited_count,
        faces_lightmap_edited_count=faces_lightmap_edited_count,
        vis_helpers_added_count=vis_helpers_added_count,
        structures_added_count=structures_added_count,
        instances_added_count=instances_added_count,
        mprefabs_added_count=mprefabs_added_count,
        convex_brushes_added_count=convex_brushes_added_count,
        replaced_solids_removed_count=replaced_solids_removed_count,
        sanitizer_changes_count=sanitizer_changes_count,
        cordon_applied=bool(cordon_summary is not None and cordon_summary.applied),
        cordon_summary=cordon_summary,
    )


__all__ = [
    "VISGROUP_MAPIRE_BLOCK_ZONES",
    "VISGROUP_MAPIRE_EDITS",
    "VISGROUP_MAPIRE_INSTANCES",
    "VISGROUP_MAPIRE_PROCEDURAL",
    "VISGROUP_MAPIRE_STRUCTURES",
    "VISGROUP_MAPIRE_VIS_HELPERS",
    "VmfMergeExportReport",
    "VmfRoundtripDiff",
    "VmfStructureSummary",
    "compare_vmf_structure",
    "default_mapire_export_path",
    "export_vmf_readonly_roundtrip",
    "export_vmf_with_overlay",
    "parse_vmf_file",
    "summarize_vmf_structure",
]
