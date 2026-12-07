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
from typing import Iterable

from srctools import Keyvalues, Output, VMF, Vec

from core.scene.interfaces import SceneObject
from core.scene.overlay import VmfOverlayDocument

from ._locale import c_numeric_locale

VISGROUP_MAPIRE_EDITS = "mapire_edits"
VISGROUP_MAPIRE_PROCEDURAL = "mapire_procedural"
VISGROUP_MAPIRE_BLOCK_ZONES = "mapire_block_zones"


def _fmt_num(val: float) -> str:
    if abs(val) < 1e-6:
        return "0"
    rounded = round(float(val), 4)
    if abs(rounded - round(rounded)) < 1e-6:
        return str(int(round(rounded)))
    return f"{rounded:.4f}".rstrip("0").rstrip(".")


def _fmt_vec3(v: tuple[float, float, float]) -> str:
    return f"{_fmt_num(v[0])} {_fmt_num(v[1])} {_fmt_num(v[2])}"


def _find_or_create_visgroup(vmf: VMF, name: str, color_rgb: tuple[int, int, int]):
    for vg in vmf.vis_tree:
        if vg.name.lower() == name.lower():
            return vg
    return vmf.create_visgroup(name, color=Vec(color_rgb[0], color_rgb[1], color_rgb[2]))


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
        exported_text = vmf.export(inc_version=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".vmf.tmp")
    tmp.write_text(exported_text, encoding="utf-8", newline="\n")
    tmp.replace(out)
    return out


def _attach_world_solid_visgroup(vmf_text: str, solid_ids: set[int], visgroup_id: int) -> str:
    """Work around srctools ``Entity.export`` omitting ``visgroupid`` on worldspawn solids.

    Only touches ``editor`` blocks belonging to the newly added Mapire block-zone solid IDs.
    """
    if not solid_ids:
        return vmf_text
    target_id_lines = {f'"id" "{sid}"' for sid in solid_ids}
    lines = vmf_text.splitlines(keepends=True)
    out: list[str] = []
    in_world = False
    depth = 0
    in_target_solid = False
    solid_depth = 0
    in_editor = False
    inserted_for_solid = False
    prev_stripped = ""
    for line in lines:
        s = line.strip()
        if s == "{":
            if depth == 0 and prev_stripped == "world":
                in_world = True
            elif in_world and depth == 1 and prev_stripped == "solid":
                in_target_solid = False
                solid_depth = depth + 1
                inserted_for_solid = False
            elif in_target_solid and depth == solid_depth and prev_stripped == "editor":
                in_editor = True
            depth += 1
            out.append(line)
            prev_stripped = s
            continue
        if s == "}":
            depth -= 1
            if in_editor and depth == solid_depth:
                in_editor = False
            if in_target_solid and depth < solid_depth:
                in_target_solid = False
            if in_world and depth == 0:
                in_world = False
            out.append(line)
            prev_stripped = s
            continue
        if in_world and depth == solid_depth and s in target_id_lines:
            in_target_solid = True
        out.append(line)
        if in_editor and not inserted_for_solid and s.startswith('"color"'):
            indent = line[: len(line) - len(line.lstrip())]
            out.append(f'{indent}"visgroupid" "{visgroup_id}"\n')
            inserted_for_solid = True
        prev_stripped = s
    return "".join(out)


def export_vmf_with_overlay(
    source_vmf_path: str | Path,
    overlay: VmfOverlayDocument,
    *,
    procedural_objects: Iterable[SceneObject] = (),
    output_vmf_path: str | Path | None = None,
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
    skipped_orphans: list[int] = []
    visgroups_written: list[str] = []

    with c_numeric_locale():
        vmf = parse_vmf_file(src)

        # Index base entities by integer Hammer ID
        ent_by_id: dict[int, object] = {}
        for ent in list(vmf.entities):
            try:
                ent_by_id[int(ent.id)] = ent
            except (TypeError, ValueError):
                continue

        # Pre-check whether we need mapire_edits / mapire_procedural visgroups
        has_valid_edits = any(
            ov.op in ("move", "set_kv") and ov.hammer_id in ent_by_id
            for ov in overlay.entity_overrides
        ) or bool(overlay.added_entities)
        has_proc = bool(proc_list)
        block_vols = sorted(overlay.block_volumes(), key=lambda v: v.volume_id)

        vg_edits = None
        vg_proc = None
        vg_blocks = None
        if has_valid_edits:
            vg_edits = _find_or_create_visgroup(vmf, VISGROUP_MAPIRE_EDITS, (82, 184, 255))
            visgroups_written.append(vg_edits.name)
        if has_proc:
            vg_proc = _find_or_create_visgroup(vmf, VISGROUP_MAPIRE_PROCEDURAL, (108, 224, 132))
            visgroups_written.append(vg_proc.name)
        if block_vols:
            vg_blocks = _find_or_create_visgroup(vmf, VISGROUP_MAPIRE_BLOCK_ZONES, (220, 75, 110))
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
            if did_move:
                moved_count += 1
            if did_kv:
                kv_edited_count += 1
            if (did_move or did_kv) and vg_edits is not None:
                ent.visgroup_ids.add(vg_edits.id)

        # 2) Append manually added entities (sorted by entity_id for determinism)
        for added in sorted(overlay.added_entities, key=lambda e: e.entity_id):
            ent = vmf.create_ent(
                classname=added.classname,
                origin=_fmt_vec3(added.origin),
                angles=_fmt_vec3(added.angles),
            )
            if added.model:
                ent["model"] = added.model
            if added.classname.lower() == "prop_static" and not any(
                k.lower() == "solid" for k, _ in added.keyvalues
            ):
                ent["solid"] = "6"
            for k, v in sorted(added.keyvalues):
                if str(k).startswith("_mapire_"):
                    continue
                ent[str(k)] = str(v)
            for out_name, out_spec in added.connections:
                parts = [p.strip() for p in str(out_spec).split(",")]
                if len(parts) >= 2:
                    targ = parts[0]
                    inp = parts[1]
                    param = parts[2] if len(parts) >= 3 else ""
                    try:
                        delay = float(parts[3]) if len(parts) >= 4 and parts[3] else 0.0
                    except ValueError:
                        delay = 0.0
                    try:
                        times = int(parts[4]) if len(parts) >= 5 and parts[4] else -1
                    except ValueError:
                        times = -1
                    ent.add_out(Output(str(out_name), targ, inp, param, delay, times=times, comma_sep=True))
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
            disp_sides_by_id: dict[int, object] = {}
            for solid in vmf.brushes:
                for side in solid.sides:
                    if side.is_disp and side._disp_verts:
                        try:
                            disp_sides_by_id[int(side.id)] = side
                        except (TypeError, ValueError):
                            pass
            for ent in vmf.entities:
                for solid in ent.solids:
                    for side in solid.sides:
                        if side.is_disp and side._disp_verts:
                            try:
                                disp_sides_by_id[int(side.id)] = side
                            except (TypeError, ValueError):
                                pass

            sorted_deltas = sorted(
                (d for d in overlay.displacement_deltas if isinstance(d, dict) and "side_id" in d),
                key=lambda item: int(item["side_id"]),
            )
            for delta_entry in sorted_deltas:
                sid = int(delta_entry["side_id"])
                side = disp_sides_by_id.get(sid)
                if side is None:
                    continue
                verts_list = side._disp_verts
                if not verts_list:
                    continue
                vcnt = len(verts_list)
                side_modified = False

                raw_dz = delta_entry.get("dz")
                if isinstance(raw_dz, dict):
                    for k_str in sorted(raw_dz.keys(), key=lambda s: int(s)):
                        try:
                            li = int(k_str)
                            dz = float(raw_dz[k_str])
                        except (TypeError, ValueError):
                            continue
                        if 0 <= li < vcnt and abs(dz) >= 1e-6:
                            dv = verts_list[li]
                            vec = dv.normal * float(dv.distance) + Vec(0.0, 0.0, dz)
                            mag = float(vec.mag())
                            if mag > 1e-6:
                                dv.normal = vec / mag
                                dv.distance = mag
                            else:
                                dv.normal = Vec(0.0, 0.0, 1.0)
                                dv.distance = 0.0
                            side_modified = True

                raw_da = delta_entry.get("d_alpha")
                if isinstance(raw_da, dict):
                    for k_str in sorted(raw_da.keys(), key=lambda s: int(s)):
                        try:
                            li = int(k_str)
                            da = float(raw_da[k_str])
                        except (TypeError, ValueError):
                            continue
                        if 0 <= li < vcnt and abs(da) >= 1e-6:
                            dv = verts_list[li]
                            dv.alpha = max(0.0, min(255.0, float(dv.alpha) + da * 255.0))
                            side_modified = True

                if side_modified:
                    displacements_edited_count += 1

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
                        ov_ent["material"] = "maps/emp_mvalley/road_overlay"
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

        # 6) Emit non-destructive invisible clip brushes (tools/toolsclip / tools/toolsplayerclip)
        #    for Mapire Block Zones (roof/building/area blockers, sorted deterministically by ID).
        added_block_solid_ids: set[int] = set()
        for bvol in block_vols:
            prism = vmf.make_prism(
                Vec(bvol.bounds_min[0], bvol.bounds_min[1], bvol.bounds_min[2]),
                Vec(bvol.bounds_max[0], bvol.bounds_max[1], bvol.bounds_max[2]),
                mat=bvol.material,
            )
            prism.solid.editor_color = Vec(220, 75, 110)
            if vg_blocks is not None:
                prism.solid.visgroup_ids.add(vg_blocks.id)
            vmf.add_brush(prism.solid)
            added_block_solid_ids.add(int(prism.solid.id))
            block_volumes_added_count += 1

        exported_text = vmf.export(inc_version=False)
        if vg_blocks is not None and added_block_solid_ids:
            exported_text = _attach_world_solid_visgroup(
                exported_text, added_block_solid_ids, int(vg_blocks.id)
            )

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".vmf.tmp")
    tmp.write_text(exported_text, encoding="utf-8", newline="\n")
    tmp.replace(out)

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
    )


__all__ = [
    "VISGROUP_MAPIRE_BLOCK_ZONES",
    "VISGROUP_MAPIRE_EDITS",
    "VISGROUP_MAPIRE_PROCEDURAL",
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
