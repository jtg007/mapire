"""Comprehensive VMF 6 tests: Base Visgroups (6a), Structures/func_instance (6b),
BSPSource-Decompile-Sanitizer (6c) & Hammer++ Smart Rebase (6d).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QApplication
from srctools import Keyvalues, VMF

from core.scene import (
    EntityFingerprint,
    EntityIoOverride,
    EntityOverride,
    VmfBrushStructure,
    VmfOverlayDocument,
    VmfPrefabInstance,
    VmfSanitizerConfig,
    apply_vmf_rebase,
    build_vmf_structure_geometry,
    extract_vmf_instances,
    extract_vmf_structures,
    load_overlay_sidecar,
    plan_vmf_rebase,
    save_overlay_sidecar,
    upsert_vmf_instance,
    upsert_vmf_structure,
)
from source.vmf_scene import (
    VISGROUP_MAPIRE_INSTANCES,
    VISGROUP_MAPIRE_STRUCTURES,
    analyze_vmf_sanitizer_dry_run,
    audit_vmf_scene,
    export_vmf_readonly_roundtrip,
    export_vmf_with_overlay,
    inspect_instance_vmf_file,
    load_vmf_scene,
    parse_vmf_file,
)
from core import ProjectState
from ui.project_controller import ProjectController
from ui.main_window import MainWindow
from ui.tools import EditorTool
from ui.vmf_io_overlay_2d import draw_vmf_structures_and_instances_2d
from ui.vmf_structures_overlay_3d import build_vmf_structures_overlay_mesh


class _SimpleTransform:
    def world_to_screen(self, pt):
        return type("P", (), {"x": 128.0 + float(pt.x) * 0.05, "y": 128.0 - float(pt.y) * 0.05})()


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def _box_solid_vmf(
    solid_id: int,
    side_start: int,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    *,
    mat: str = "DEV/DEV_MEASUREGENERIC01",
    visgroup_ids: tuple[int, ...] = (),
    disp_power: int | None = None,
    disp_z_bump: float = 0.0,
) -> str:
    vg_lines = "".join(f'\t\t\t"visgroupid" "{v}"\n' for v in visgroup_ids)
    disp_block = ""
    if disp_power is not None:
        size = (2 ** disp_power) + 1
        norm_rows = []
        dist_rows = []
        off_rows = []
        off_n_rows = []
        alpha_rows = []
        tag_rows = []
        for y in range(size):
            norm_rows.append(f'\t\t\t\t\t"row{y}" "{" ".join("0 0 1" for _ in range(size))}"')
            dists = []
            for x in range(size):
                # Deterministic smooth hill so corner/midpoints are verifiable across P4 -> P3
                val = disp_z_bump * (1.0 - abs((x / (size - 1)) - 0.5) - abs((y / (size - 1)) - 0.5))
                dists.append(f"{max(0.0, val):.2f}")
            dist_rows.append(f'\t\t\t\t\t"row{y}" "{" ".join(dists)}"')
            off_rows.append(f'\t\t\t\t\t"row{y}" "{" ".join("0 0 0" for _ in range(size))}"')
            off_n_rows.append(f'\t\t\t\t\t"row{y}" "{" ".join("0 0 1" for _ in range(size))}"')
            alpha_rows.append(f'\t\t\t\t\t"row{y}" "{" ".join("0" for _ in range(size))}"')
        for y in range(size - 1):
            tag_rows.append(f'\t\t\t\t\t"row{y}" "{" ".join("9 9" for _ in range(size - 1))}"')
        disp_block = (
            f'\t\t\tdispinfo\n\t\t\t{{\n'
            f'\t\t\t\t"power" "{disp_power}"\n'
            f'\t\t\t\t"startposition" "[{x0} {y1} {z1}]"\n'
            f'\t\t\t\t"flags" "0"\n'
            f'\t\t\t\t"elevation" "0"\n'
            f'\t\t\t\t"subdiv" "0"\n'
            f'\t\t\t\tnormals\n\t\t\t\t{{\n' + "\n".join(norm_rows) + '\n\t\t\t\t}\n'
            f'\t\t\t\tdistances\n\t\t\t\t{{\n' + "\n".join(dist_rows) + '\n\t\t\t\t}\n'
            f'\t\t\t\toffsets\n\t\t\t\t{{\n' + "\n".join(off_rows) + '\n\t\t\t\t}\n'
            f'\t\t\t\toffset_normals\n\t\t\t\t{{\n' + "\n".join(off_n_rows) + '\n\t\t\t\t}\n'
            f'\t\t\t\talphas\n\t\t\t\t{{\n' + "\n".join(alpha_rows) + '\n\t\t\t\t}\n'
            f'\t\t\t\ttriangle_tags\n\t\t\t\t{{\n' + "\n".join(tag_rows) + '\n\t\t\t\t}\n'
            f'\t\t\t\tallowed_verts\n\t\t\t\t{{\n\t\t\t\t\t"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"\n\t\t\t\t}}\n'
            f'\t\t\t}}\n'
        )
    sides = [
        (side_start + 0, f"({x0} {y1} {z1}) ({x1} {y1} {z1}) ({x1} {y0} {z1})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25", disp_block),
        (side_start + 1, f"({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25", ""),
        (side_start + 2, f"({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25", ""),
        (side_start + 3, f"({x1} {y0} {z0}) ({x1} {y0} {z1}) ({x1} {y1} {z1})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25", ""),
        (side_start + 4, f"({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25", ""),
        (side_start + 5, f"({x1} {y0} {z0}) ({x0} {y0} {z0}) ({x0} {y0} {z1})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25", ""),
    ]
    sides_txt = []
    for sid, plane, uax, vax, extra in sides:
        sides_txt.append(
            f'\t\tside\n\t\t{{\n'
            f'\t\t\t"id" "{sid}"\n'
            f'\t\t\t"plane" "{plane}"\n'
            f'\t\t\t"material" "{mat}"\n'
            f'\t\t\t"uaxis" "{uax}"\n'
            f'\t\t\t"vaxis" "{vax}"\n'
            f'\t\t\t"rotation" "0"\n'
            f'\t\t\t"lightmapscale" "16"\n'
            f'\t\t\t"smoothing_groups" "0"\n'
            f'{extra}\t\t}}'
        )
    return (
        f'\tsolid\n\t{{\n'
        f'\t\t"id" "{solid_id}"\n'
        + "\n".join(sides_txt)
        + f'\n\t\teditor\n\t\t{{\n\t\t\t"color" "0 180 0"\n{vg_lines}\t\t\t"visgroupshown" "1"\n\t\t}}\n\t}}'
    )


def _write_vmf6_fixture(
    path: Path,
    *,
    include_power4: bool = False,
    include_bspsource_issues: bool = False,
    shift_ids_offset: int = 0,
    prop_shift_xy: tuple[float, float] = (0.0, 0.0),
    drop_third_prop: bool = False,
) -> Path:
    solids = [
        # Floor brush (unassigned to any visgroup)
        _box_solid_vmf(
            2, 10, -1024, -1024, -64, 1024, 1024, 0,
            mat="COMMON/GROUND/DIRT01",
            disp_power=4 if include_power4 else 3,
            disp_z_bump=64.0 if include_power4 else 16.0,
        ),
        # Roof brush in visgroup 1 ("Roofs")
        _box_solid_vmf(3, 20, -256, -256, 256, 256, 256, 288, mat="COMMON/METAL/METALWALL01", visgroup_ids=(1,)),
        # Clip brush in visgroup 3 ("Clips")
        _box_solid_vmf(4, 30, 300, 300, 0, 500, 500, 256, mat="TOOLS/TOOLSPLAYERCLIP", visgroup_ids=(3,)),
    ]
    if include_bspsource_issues:
        # < 1 HU micro-brush (0.5 x 0.5 x 0.5 HU)
        solids.append(_box_solid_vmf(5, 40, 10.0, 10.0, 10.0, 10.5, 10.5, 10.5, mat="DEV/DEV_MEASUREGENERIC01"))
        # Degenerate collinear solid (zero-area planes)
        degen_sides = []
        for sid, plane in (
            (50, "(0 0 0) (0 0 0) (0 0 0)"),
            (51, "(0 0 0) (1 0 0) (2 0 0)"),
            (52, "(0 0 0) (1 0 0) (2 0 0)"),
            (53, "(0 0 0) (1 0 0) (2 0 0)"),
        ):
            degen_sides.append(
                f'\t\tside\n\t\t{{\n'
                f'\t\t\t"id" "{sid}"\n'
                f'\t\t\t"plane" "{plane}"\n'
                f'\t\t\t"material" "DEV/DEV_MEASUREGENERIC01"\n'
                f'\t\t\t"uaxis" "[1 0 0 0] 0.25"\n'
                f'\t\t\t"vaxis" "[0 -1 0 0] 0.25"\n'
                f'\t\t\t"rotation" "0"\n'
                f'\t\t\t"lightmapscale" "16"\n'
                f'\t\t\t"smoothing_groups" "0"\n'
                f'\t\t}}'
            )
        solids.append(
            '\tsolid\n\t{\n\t\t"id" "6"\n'
            + "\n".join(degen_sides)
            + '\n\t\teditor\n\t\t{\n\t\t\t"color" "0 180 0"\n\t\t\t"visgroupshown" "1"\n\t\t}\n\t}'
        )

    dx, dy = prop_shift_xy
    id1 = 100 + shift_ids_offset
    id2 = 101 + shift_ids_offset
    id3 = 102 + shift_ids_offset
    id_detail = 110 + shift_ids_offset

    entities = [
        # func_detail in child visgroup 2 ("Roof Details" under "Roofs")
        (
            f'entity\n{{\n\t"id" "{id_detail}"\n\t"classname" "func_detail"\n'
            + _box_solid_vmf(20, 60, -128, -128, 288, 128, 128, 320, mat="COMMON/STENE/CONCRETEWALL002")
            + '\n\teditor\n\t{\n\t\t"color" "220 30 220"\n\t\t"visgroupid" "2"\n\t\t"visgroupshown" "1"\n\t}\n}'
        ),
        # Prop 1 in visgroup 2 ("Roof Details")
        (
            f'entity\n{{\n\t"id" "{id1}"\n\t"classname" "prop_static"\n'
            f'\t"origin" "{100.0 + dx:g} {100.0 + dy:g} 0"\n'
            f'\t"angles" "0 45 0"\n'
            f'\t"model" "models/common/props_general/concretebarrier.mdl"\n'
            f'\t"targetname" "barrier_alpha"\n'
            f'\teditor\n\t{{\n\t\t"color" "255 255 0"\n\t\t"visgroupid" "2"\n\t\t"visgroupshown" "1"\n\t}}\n}}'
        ),
        # Prop 2 (unassigned visgroup)
        (
            f'entity\n{{\n\t"id" "{id2}"\n\t"classname" "prop_static"\n'
            f'\t"origin" "{-200.0 + dx:g} {200.0 + dy:g} 0"\n'
            f'\t"angles" "0 90 0"\n'
            f'\t"model" "models/props/czechhedgehog.mdl"\n'
            f'\teditor\n\t{{\n\t\t"color" "255 255 0"\n\t\t"visgroupshown" "1"\n\t}}\n}}'
        ),
    ]
    if not drop_third_prop:
        entities.append(
            f'entity\n{{\n\t"id" "{id3}"\n\t"classname" "prop_static"\n'
            f'\t"origin" "400 -400 0"\n'
            f'\t"angles" "0 0 0"\n'
            f'\t"model" "models/props/pallet.mdl"\n'
            f'\teditor\n\t{{\n\t\t"color" "255 255 0"\n\t\t"visgroupshown" "1"\n\t}}\n}}'
        )

    if include_bspsource_issues:
        # Banned lighttree04a, rockcliff_cluster01b skin 0, and floating prop (+64 HU above ground)
        entities.extend(
            [
                (
                    'entity\n{\n\t"id" "120"\n\t"classname" "prop_static"\n'
                    '\t"origin" "-400 -400 0"\n\t"angles" "0 0 0"\n'
                    '\t"model" "models/common/props_foliage/trees/lighttree04a.mdl"\n'
                    '\teditor\n\t{\n\t\t"color" "255 255 0"\n\t\t"visgroupshown" "1"\n\t}\n}'
                ),
                (
                    'entity\n{\n\t"id" "121"\n\t"classname" "prop_static"\n'
                    '\t"origin" "-500 -400 0"\n\t"angles" "0 0 0"\n'
                    '\t"model" "models/canyonrocks/rockcliff_cluster01b.mdl"\n'
                    '\t"skin" "0"\n'
                    '\teditor\n\t{\n\t\t"color" "255 255 0"\n\t\t"visgroupshown" "1"\n\t}\n}'
                ),
                (
                    'entity\n{\n\t"id" "122"\n\t"classname" "prop_static"\n'
                    '\t"origin" "0 0 140"\n\t"angles" "0 0 0"\n'
                    '\t"model" "models/props/pallet.mdl"\n'
                    '\teditor\n\t{\n\t\t"color" "255 255 0"\n\t\t"visgroupshown" "1"\n\t}\n}'
                ),
            ]
        )

    vmf_text = (
        'versioninfo\n{\n\t"editorversion" "400"\n\t"formatversion" "100"\n}\n'
        'visgroups\n{\n'
        '\tvisgroup\n\t{\n'
        '\t\t"name" "Roofs"\n'
        '\t\t"visgroupid" "1"\n'
        '\t\t"color" "210 95 60"\n'
        '\t\tvisgroup\n\t\t{\n'
        '\t\t\t"name" "Roof Details"\n'
        '\t\t\t"visgroupid" "2"\n'
        '\t\t\t"color" "240 165 80"\n'
        '\t\t}\n'
        '\t}\n'
        '\tvisgroup\n\t{\n'
        '\t\t"name" "Clips"\n'
        '\t\t"visgroupid" "3"\n'
        '\t\t"color" "220 75 140"\n'
        '\t}\n'
        '}\n'
        'world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n'
        + "\n".join(solids)
        + '\n}\n'
        + "\n".join(entities)
        + "\n"
    )
    path.write_text(vmf_text, encoding="utf-8", newline="\n")
    return path


# ---------------------------------------------------------------------------
# 6a · Base-VMF Hammer Visgroups (Hierarchical Hide, Isolate & Lossless Export)
# ---------------------------------------------------------------------------


def test_vmf6a_hierarchical_visgroups_hide_isolate_and_preserve_export(tmp_path: Path) -> None:
    vmf_path = _write_vmf6_fixture(tmp_path / "emp_visgroups.vmf")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False)

    vg_idx = backend.base_data.visgroups
    assert vg_idx is not None and not vg_idx.is_empty
    by_id = vg_idx.nodes_by_id()
    assert set(by_id.keys()) == {1, 2, 3}
    assert by_id[1].name == "Roofs"
    assert by_id[1].child_ids == (2,)
    assert by_id[2].parent_id == 1
    assert by_id[2].name == "Roof Details"
    assert by_id[3].name == "Clips"
    # Subtree counts roll up child func_detail solid + child prop entity into parent Roofs
    roof_solids, roof_ents = vg_idx.subtree_counts(1)
    assert roof_solids >= 2
    assert roof_ents >= 1

    base_tris = backend.surface.triangle_mesh.triangle_count
    assert base_tris > 0
    assert len(backend.visible_inspection_volumes()) >= 1

    # Hiding parent visgroup 1 ("Roofs") recursively hides Roofs solid + Roof Details func_detail + prop #100
    assert backend.set_visgroup_filter(hidden_ids={1}) is True
    assert backend.visgroup_filter_active is True
    filtered_tris = backend.surface.triangle_mesh.triangle_count
    assert filtered_tris < base_tris
    # BVH stays untouched while display mesh is filtered
    assert backend.surface.bvh.triangle_count == base_tris
    hidden_oids = backend.visgroup_hidden_object_ids()
    assert "vmf:100" in hidden_oids
    assert "vmf:101" not in hidden_oids

    # Isolate Clips (visgroup 3): hides terrain/roofs/props and keeps ONLY Clip volume visible
    assert backend.set_visgroup_filter(hidden_ids=(), isolated_id=3) is True
    assert backend.surface.triangle_mesh.triangle_count == 0
    assert "vmf:100" in backend.visgroup_hidden_object_ids()
    assert "vmf:101" in backend.visgroup_hidden_object_ids()
    vis_vols = backend.visible_inspection_volumes()
    assert any(v.category == "playerclip" for v in vis_vols)

    # Export while visgroup filter is active MUST leave all original Hammer visgroups & world solid visgroupids intact!
    out_path = tmp_path / "emp_visgroups_mapire.vmf"
    export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out_path)
    exported_vmf = parse_vmf_file(out_path)
    assert any(vg.name == "Roofs" and any(ch.name == "Roof Details" for ch in vg.child_groups) for vg in exported_vmf.vis_tree)
    solid_vgs = {int(s.id): set(s.visgroup_ids) for s in exported_vmf.brushes}
    assert 1 in solid_vgs[3]
    assert 3 in solid_vgs[4]

    # Readonly roundtrip also preserves world solid visgroupids
    rt_path = tmp_path / "emp_visgroups_rt.vmf"
    export_vmf_readonly_roundtrip(vmf_path, rt_path)
    rt_vmf = parse_vmf_file(rt_path)
    rt_solid_vgs = {int(s.id): set(s.visgroup_ids) for s in rt_vmf.brushes}
    assert 1 in rt_solid_vgs[3]

    # Reset restores full display mesh and objects
    assert backend.reset_visgroup_filter() is True
    assert backend.surface.triangle_mesh.triangle_count == base_tris
    assert not backend.visgroup_hidden_object_ids()


# ---------------------------------------------------------------------------
# 6b · Structures (func_detail: bridge/bunker/wall/ramp) & func_instance
# ---------------------------------------------------------------------------


def test_vmf6b_structures_and_func_instance_sidecar_preview_export_and_audit(tmp_path: Path) -> None:
    vmf_path = _write_vmf6_fixture(tmp_path / "emp_struct_base.vmf")
    # Write a sub-VMF for func_instance inspection
    inst_dir = tmp_path / "instances"
    inst_dir.mkdir()
    sub_vmf = inst_dir / "cover_bunker.vmf"
    sub_vmf.write_text(
        'versioninfo\n{\n\t"editorversion" "400"\n}\n'
        'world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n'
        + _box_solid_vmf(2, 10, -120, -80, 0, 120, 80, 160)
        + '\n}\n'
        'entity\n{\n\t"id" "5"\n\t"classname" "logic_relay"\n\t"targetname" "$relay_name"\n'
        '\t"StartDisabled" "$disabled"\n}\n',
        encoding="utf-8",
    )

    insp = inspect_instance_vmf_file(sub_vmf)
    assert insp.solid_count == 1
    assert insp.bounds_half_extents == (120.0, 80.0, 80.0)
    assert insp.fixup_params == ("$disabled", "$relay_name")

    backend = load_vmf_scene(vmf_path, use_disk_cache=False)
    # Seed unknown forward-compat dicts in reserved slots to guarantee zero data loss
    doc = backend.overlay
    doc = VmfOverlayDocument(
        source_vmf=doc.source_vmf,
        source_vmf_sha256=doc.source_vmf_sha256,
        brush_group_ops=({"op": "future_custom_op", "foo": 1},),
        prefab_instances=({"kind": "future_custom_prefab", "bar": 2},),
    )

    bridge = VmfBrushStructure("vstruct_001", "bridge", (0.0, 0.0, 16.0), yaw_degrees=30.0)
    bunker = VmfBrushStructure("vstruct_002", "bunker", (320.0, -200.0, 16.0), yaw_degrees=90.0, material_override="common/stene/concretewall002")
    wall = VmfBrushStructure("vstruct_003", "retaining_wall", (-320.0, 200.0, 16.0), yaw_degrees=180.0)
    ramp = VmfBrushStructure("vstruct_004", "ramp", (200.0, 320.0, 16.0), yaw_degrees=45.0, include_accent_props=True)
    for st in (bridge, bunker, wall, ramp):
        doc = upsert_vmf_structure(doc, st)

    inst = VmfPrefabInstance(
        instance_id="inst_001",
        file="instances/cover_bunker.vmf",
        origin=(-150.0, -150.0, 16.0),
        angles=(0.0, 135.0, 0.0),
        fixup_style=1,
        targetname="cover_north",
        replace_params=(("$relay_name", "bunker_relay"), ("$disabled", "0")),
        bounds_half_extents=insp.bounds_half_extents,
    )
    doc = upsert_vmf_instance(doc, inst)
    backend.apply_overlay(doc, record_history=True)

    # Sidecar JSON roundtrip preserves typed structures/instances AND unknown dicts
    sc_path = tmp_path / "emp_struct_base.mapire.json"
    save_overlay_sidecar(backend.overlay, sc_path)
    reloaded = load_overlay_sidecar(sc_path)
    assert len(extract_vmf_structures(reloaded)) == 4
    assert len(extract_vmf_instances(reloaded)) == 1
    assert any(d.get("op") == "future_custom_op" for d in reloaded.brush_group_ops)
    assert any(d.get("kind") == "future_custom_prefab" for d in reloaded.prefab_instances)
    assert extract_vmf_instances(reloaded)[0].replace_keyvalues() == (
        ("replace01", "$relay_name bunker_relay"),
        ("replace02", "$disabled 0"),
    )

    # 3D overlay mesh & 2D painter smoke verification (Preview = Export geometry)
    mesh3d = build_vmf_structures_overlay_mesh(
        extract_vmf_structures(reloaded),
        extract_vmf_instances(reloaded),
        selected_structure_id="vstruct_004",
        selected_instance_id="inst_001",
    )
    assert mesh3d.has_geometry
    assert mesh3d.solid_tris.shape[0] > 0
    assert mesh3d.translucent_tris.shape[0] > 0

    _qapp()
    img = QImage(256, 256, QImage.Format.Format_ARGB32)
    img.fill(0)
    painter = QPainter(img)
    tr = _SimpleTransform()
    draw_vmf_structures_and_instances_2d(
        painter, tr, extract_vmf_structures(reloaded), extract_vmf_instances(reloaded),
        selected_structure_id="vstruct_001", selected_instance_id="inst_001",
    )
    painter.end()

    # Deterministic VMF export: 4 func_detail entities with exact prism solid counts + 1 func_instance
    out_a = tmp_path / "emp_struct_a_mapire.vmf"
    out_b = tmp_path / "emp_struct_b_mapire.vmf"
    rep_a = export_vmf_with_overlay(vmf_path, reloaded, output_vmf_path=out_a)
    rep_b = export_vmf_with_overlay(vmf_path, reloaded, output_vmf_path=out_b)
    assert rep_a.structures_added_count == 4
    assert rep_a.instances_added_count == 1
    assert VISGROUP_MAPIRE_STRUCTURES in rep_a.visgroups_written
    assert VISGROUP_MAPIRE_INSTANCES in rep_a.visgroups_written
    assert out_a.read_bytes() == out_b.read_bytes()

    exp_vmf = parse_vmf_file(out_a)
    expected_new_solids = sum(len(build_vmf_structure_geometry(s).prisms) for s in (bridge, bunker, wall, ramp))
    detail_ents = [e for e in exp_vmf.entities if e["classname"].lower() == "func_detail"]
    # 1 base func_detail (1 solid) + 4 added structure func_details
    assert len(detail_ents) == 5
    assert sum(len(e.solids) for e in detail_ents) == 1 + expected_new_solids

    inst_ents = [e for e in exp_vmf.entities if e["classname"].lower() == "func_instance"]
    assert len(inst_ents) == 1
    ie = inst_ents[0]
    assert ie["file"] == "instances/cover_bunker.vmf"
    assert ie["fixup_style"] == "1"
    assert ie["targetname"] == "cover_north"
    raw_out = out_a.read_text(encoding="utf-8")
    assert '"replace01" "$relay_name bunker_relay"' in raw_out
    assert '"replace02" "$disabled 0"' in raw_out
    assert ie.fixup["$relay_name"] == "bunker_relay"
    assert ie.fixup["$disabled"] == "0"

    # Pre-compile audit counts added structure brushes & func_instance
    audit_rep = audit_vmf_scene(backend, game_dir=None)
    brush_meter = next(m for m in audit_rep.meters if m.key == "brushes")
    assert brush_meter.used >= 3 + expected_new_solids


# ---------------------------------------------------------------------------
# 6c · 1-Click BSPSource-Decompile-Sanitizer (Dry-Run + Export-Time Execution)
# ---------------------------------------------------------------------------


def test_vmf6c_bspsource_sanitizer_power4_banned_props_snap_and_micro_brushes(tmp_path: Path) -> None:
    vmf_path = _write_vmf6_fixture(
        tmp_path / "emp_decompiled.vmf",
        include_power4=True,
        include_bspsource_issues=True,
    )
    orig_bytes = vmf_path.read_bytes()
    backend = load_vmf_scene(vmf_path, use_disk_cache=False)

    # Empty sanitizer omits sanitizer_ops from sidecar JSON (100% legacy compatible)
    assert "sanitizer_ops" not in backend.overlay.to_dict()

    cfg = VmfSanitizerConfig(
        downsample_power4_displacements=True,
        replace_banned_props=True,
        banned_prop_action="replace",
        patch_rockcliff_skin0=True,
        rockcliff_safe_skin=2,
        snap_floating_buried_props=True,
        float_threshold_hu=12.0,
        buried_threshold_hu=24.0,
        max_snap_distance_hu=256.0,
        filter_micro_brushes=True,
        micro_brush_threshold_hu=1.0,
        filter_degenerate_faces=True,
    )
    dry = analyze_vmf_sanitizer_dry_run(backend, cfg)
    assert dry.power4_count == 1
    assert dry.banned_prop_count == 1
    assert dry.rockcliff_skin0_count == 1
    assert dry.snap_prop_count >= 1
    assert dry.micro_brush_count == 1
    assert dry.degenerate_solid_count == 1
    assert any(hid == 122 for hid, _z in dry.computed_snap_targets)

    # Save sanitizer config with computed snap targets to sidecar & roundtrip JSON
    armed_cfg = VmfSanitizerConfig(
        downsample_power4_displacements=True,
        replace_banned_props=True,
        banned_prop_action="replace",
        patch_rockcliff_skin0=True,
        rockcliff_safe_skin=2,
        snap_floating_buried_props=True,
        float_threshold_hu=12.0,
        buried_threshold_hu=24.0,
        max_snap_distance_hu=256.0,
        filter_micro_brushes=True,
        micro_brush_threshold_hu=1.0,
        filter_degenerate_faces=True,
        snap_targets=dry.computed_snap_targets,
    )
    backend.apply_overlay(backend.overlay.with_sanitizer_ops(armed_cfg), record_history=True)
    sc_path = tmp_path / "emp_decompiled.mapire.json"
    save_overlay_sidecar(backend.overlay, sc_path)
    loaded_ov = load_overlay_sidecar(sc_path)
    assert loaded_ov.sanitizer_ops == armed_cfg

    # Export applies all sanitizer rules without modifying the original base VMF!
    out_path = tmp_path / "emp_decompiled_mapire.vmf"
    report = export_vmf_with_overlay(vmf_path, loaded_ov, output_vmf_path=out_path)
    assert vmf_path.read_bytes() == orig_bytes  # Original base VMF untouched!
    assert report.sanitizer_changes_count >= 6

    exp = parse_vmf_file(out_path)
    # 1) Micro-brush (#5) & degenerate solid (#6) removed; valid brushes (#2, #3, #4) preserved
    world_ids = {int(s.id) for s in exp.brushes}
    assert {2, 3, 4}.issubset(world_ids)
    assert 5 not in world_ids
    assert 6 not in world_ids

    # 2) Power-4 displacement downsampled cleanly to Power-3 (9x9) with center peak preserved (64 HU)
    disp_sides = [side for solid in exp.brushes for side in solid.sides if side.is_disp]
    assert len(disp_sides) == 1
    dside = disp_sides[0]
    assert int(dside.disp_power) == 3
    assert int(dside.disp_size) == 9
    assert abs(float(dside[4, 4].distance) - 64.0) < 0.05
    assert abs(float(dside[0, 0].distance) - 0.0) < 0.05

    # 3) Banned lighttree04a replaced with verified tree_orex_static + VRAD foliage flags
    ents_by_id = {int(e.id): e for e in exp.entities}
    assert ents_by_id[120]["model"] == "models/common/props_foliage/trees/tree_orex_static.mdl"
    assert ents_by_id[120]["disableselfshadowing"] == "1"
    assert ents_by_id[120]["ignorenormals"] == "1"

    # 4) rockcliff_cluster01b skin 0 patched to skin 2
    assert ents_by_id[121]["skin"] == "2"

    # 5) Floating prop (#122) snapped from Z=140 onto ~64 HU displacement peak
    snapped_z = float(ents_by_id[122]["origin"].split()[2])
    assert snapped_z < 80.0 and snapped_z >= 50.0


# ---------------------------------------------------------------------------
# 6d · Hammer++ Smart Rebase (VMF_SHA256_MISMATCH + Orphaned Hammer-ID Re-Match)
# ---------------------------------------------------------------------------


def test_vmf6d_hammer_smart_rebase_matches_shifted_ids_and_updates_hash(tmp_path: Path) -> None:
    vmf_v1 = _write_vmf6_fixture(tmp_path / "emp_rebase.vmf", shift_ids_offset=0)
    be_v1 = load_vmf_scene(vmf_v1, use_disk_cache=False)

    # Perform move + KV + I/O + delete edits on base entities #100, #101, #102
    assert be_v1.set_object_kv("vmf:100", {"fademaxdist": "8000"}) is not None
    assert be_v1.move_object("vmf:101", origin=(-195.0, 205.0, 0.0), record_history=True) is not None
    assert be_v1.delete_object("vmf:102", record_history=True) is True
    io_ov = EntityIoOverride(hammer_id=100, op="add", output="OnTrigger", target="door_1", input_name="Open")
    be_v1.apply_overlay(be_v1.overlay.with_entity_io_overrides((io_ov,)), record_history=True)

    # Fingerprints were automatically captured for all touched base entities
    fp_ids = {fp.hammer_id for fp in be_v1.overlay.entity_fingerprints}
    assert {100, 101, 102}.issubset(fp_ids)

    sc_path = tmp_path / "emp_rebase.mapire.json"
    save_overlay_sidecar(be_v1.overlay, sc_path)

    # Simulate Hammer++ re-saving the VMF with shifted IDs (+500), slight 12-HU nudge on props, and #102 deleted
    _write_vmf6_fixture(
        vmf_v1,
        shift_ids_offset=500,
        prop_shift_xy=(10.0, 6.0),
        drop_third_prop=True,
    )
    be_v2 = load_vmf_scene(vmf_v1, use_disk_cache=False, load_sidecar=True)

    # Reconciliation flags VMF_SHA256_MISMATCH and orphaned Hammer IDs
    assert be_v2.reconciliation.sha256_matches is False
    assert {c.hammer_id for c in be_v2.reconciliation.conflicts} == {100, 101, 102}

    # Smart Rebase proposes 100 -> 600, 101 -> 601 (within 32 HU), and leaves deleted 102 unmatched!
    plan = plan_vmf_rebase(
        be_v2.overlay,
        be_v2.base_data.objects,
        base_sha256=be_v2.base_data.source_vmf_sha256,
        search_radius_hu=32.0,
        require_classname_match=True,
        require_model_match=True,
    )
    assert plan.sha256_matches is False
    assert plan.orphan_count == 3
    assert plan.matched_count == 2
    assert plan.unmatched_count == 1
    by_old = {p.old_hammer_id: p for p in plan.proposals}
    assert by_old[100].suggested_hammer_id == 600
    assert by_old[101].suggested_hammer_id == 601
    assert by_old[102].suggested_hammer_id is None

    # Tightening radius below the 11.66 HU nudge drops matches cleanly
    tight_plan = plan_vmf_rebase(
        be_v2.overlay,
        be_v2.base_data.objects,
        base_sha256=be_v2.base_data.source_vmf_sha256,
        search_radius_hu=5.0,
    )
    assert tight_plan.matched_count == 0

    # Apply confirmed decisions + SHA-256 update atomically in 1 Undo step
    decisions: dict[int, int | str] = {100: 600, 101: 601, 102: "discard"}
    updated_doc, res = apply_vmf_rebase(
        be_v2.overlay,
        decisions,  # type: ignore[arg-type]
        base_objects=be_v2.base_data.objects,
        new_sha256=be_v2.base_data.source_vmf_sha256,
        update_sha256=True,
    )
    assert res.rematched_count == 2
    assert res.discarded_count == 1
    assert res.sha256_updated is True

    be_v2.apply_overlay(updated_doc, record_history=True)
    assert be_v2.reconciliation.sha256_matches is True
    assert not be_v2.reconciliation.conflicts
    obj600 = be_v2.objects.get("vmf:600")
    assert obj600 is not None
    assert dict(obj600.kv).get("fademaxdist") == "8000"
    assert any(out == "OnTrigger" for out, _spec in obj600.connections)

    # 1-Undo reverts rebase cleanly
    assert be_v2.undo() is True
    assert be_v2.reconciliation.sha256_matches is False
    assert len(be_v2.reconciliation.conflicts) == 3

    # Legacy sidecar compatibility (without entity_fingerprints) still matches via move.origin
    legacy_ov = VmfOverlayDocument(
        source_vmf="emp_rebase.vmf",
        source_vmf_sha256="deadbeef" * 8,
        entity_overrides=(EntityOverride(hammer_id=101, op="move", origin=(-195.0, 205.0, 0.0)),),
    )
    legacy_plan = plan_vmf_rebase(
        legacy_ov,
        be_v2.base_data.objects,
        base_sha256=be_v2.base_data.source_vmf_sha256,
        search_radius_hu=32.0,
    )
    assert legacy_plan.matched_count == 1
    assert legacy_plan.proposals[0].suggested_hammer_id == 601


# ---------------------------------------------------------------------------
# Offscreen Qt End-to-End Integration (Visgroups, Structures/U, Sanitizer, Rebase)
# ---------------------------------------------------------------------------


def test_vmf6_offscreen_qt_end_to_end(tmp_path: Path) -> None:
    app = _qapp()
    vmf_path = _write_vmf6_fixture(
        tmp_path / "emp_vmf6_gui.vmf",
        include_power4=True,
        include_bspsource_issues=True,
    )
    win = MainWindow(
        ProjectController(ProjectState(map_name="vmf6_gui", map_width_hu=8192.0, map_height_hu=8192.0)),
        settings=None,
        game_dir=None,
    )
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        pres = win._vmf_presenter
        wf_pres = pres.workflow_presenter
        wf_svc = win.workspace.vmf_editing.workflow
        be = win.workspace.scene_controller.vmf_backend
        assert be is not None

        # 6a: Visgroups widget populated & interactive hide/isolate/reset works
        vg_w = win.vmf_inspector_panel.visgroups_widget
        assert vg_w.tree.topLevelItemCount() == 2
        base_tris = be.surface.triangle_mesh.triangle_count
        roof_item = vg_w.tree.topLevelItem(0)
        assert roof_item is not None
        roof_item.setCheckState(0, Qt.CheckState.Unchecked)
        app.processEvents()
        assert be.surface.triangle_mesh.triangle_count < base_tris
        vg_w.show_all_btn.click()
        app.processEvents()
        assert be.surface.triangle_mesh.triangle_count == base_tris

        # 6b: Structure tool (U) unlocked, 2D U-tool click & Structures/Instances dialog work end-to-end
        assert EditorTool.STRUCTURE in (win.workspace.session.allowed_editor_tools() or frozenset())
        wf_pres.open_structures_dialog(0)
        app.processEvents()
        sdlg = wf_pres.structures_dialog
        assert sdlg is not None
        sdlg.place_center_btn.click()
        app.processEvents()
        assert len(wf_svc.structures()) == 1
        # Activate U tool from dialog and click in 2D MapEditor to place a second structure
        wf_pres.on_activate_structure_tool("ramp", 45.0)
        app.processEvents()
        assert win.map_editor.current_tool is EditorTool.STRUCTURE
        from PySide6.QtCore import QPointF
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtCore import QEvent
        win.map_editor.resize(512, 512)
        app.processEvents()
        center_pt = QPointF(win.map_editor.width() * 0.5, win.map_editor.height() * 0.5)
        press_ev = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            center_pt,
            center_pt,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.map_editor.mousePressEvent(press_ev)
        app.processEvents()
        assert len(wf_svc.structures()) == 2
        assert wf_svc.structures()[-1].kind == "ramp"
        assert abs(wf_svc.structures()[-1].yaw_degrees - 45.0) < 0.1
        # Place func_instance via dialog
        sdlg.open_tab(1)
        sdlg.new_inst_file.setText("instances/bunker_cover.vmf")
        sdlg.add_inst_btn.click()
        app.processEvents()
        assert len(wf_svc.instances()) == 1

        # 6c: Sanitizer dialog runs async dry-run off-main-thread & saves rules in 1-Undo
        wf_pres.open_sanitizer_dialog()
        app.processEvents()
        san_dlg = wf_pres.sanitizer_dialog
        assert san_dlg is not None
        san_dlg.power4_cb.setChecked(True)
        san_dlg.banned_cb.setChecked(True)
        san_dlg.rockcliff_cb.setChecked(True)
        san_dlg.dry_run_btn.click()
        wf_pres.wait_for_bg()
        app.processEvents()
        assert san_dlg.findings_table.rowCount() >= 3
        san_dlg.save_rules_btn.click()
        app.processEvents()
        assert be.overlay.sanitizer_ops is not None
        assert be.overlay.sanitizer_ops.downsample_power4_displacements is True

        # 6d: Rebase dialog opens, scans & applies SHA-256 update cleanly
        be.apply_overlay(
            VmfOverlayDocument(
                source_vmf=be.overlay.source_vmf,
                source_vmf_sha256="0" * 64,
                entity_overrides=(EntityOverride(hammer_id=9999, op="set_kv", values=(("skin", "1"),)),),
                entity_fingerprints=(EntityFingerprint(hammer_id=9999, classname="prop_static", origin=(100.0, 100.0, 0.0)),),
            ),
            record_history=True,
        )
        wf_pres.open_rebase_dialog()
        app.processEvents()
        rb_dlg = wf_pres.rebase_dialog
        assert rb_dlg is not None
        assert rb_dlg.table.rowCount() == 1
        rb_dlg.apply_btn.click()
        app.processEvents()
        assert be.reconciliation.sha256_matches is True
        assert not be.reconciliation.conflicts
        assert dict(be.objects.get("vmf:100").kv).get("skin") == "1"  # type: ignore[union-attr]

        # Undo reverts rebase cleanly
        assert win.workspace.undo() is True
        app.processEvents()
        assert be.reconciliation.sha256_matches is False
    finally:
        win._vmf_presenter.shutdown()
        win.close()
        app.processEvents()
