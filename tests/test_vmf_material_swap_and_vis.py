"""Domain & headless GUI tests for VMF 5:
- 5a: Material Inventory (MaterialCatalog + MISSING/MISSING VTF), Global & Per-Side Swap, 3D Face Pick, Live Preview & Export
- 5b: Adaptive Displacement lightmapscale optimization (16/32/64 + VBSP 126-luxel guard) & non-destructive export
- 5c: VIS-Helper volumes (buried toolsnodraw blockers, horizontal toolshint plane, upper-air func_viscluster in mapire_vis_helpers)
      & Auto-env_cubemap placement via source/cubemaps.py + VMF 3D BVH
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from srctools import UVAxis, VMF, Vec

from core.block_zones import VmfBlockVolume
from core.scene import (
    FaceLightmapOverride,
    FaceMaterialOverride,
    VBSP_MAX_DISP_LIGHTMAP_DIM,
    VmfOverlayDocument,
    VmfVisHelperVolume,
    apply_auto_cubemap_plan_to_overlay,
    apply_face_material_overrides_to_mesh,
    apply_lightmap_overrides_to_overlay,
    clear_auto_cubemaps_from_overlay,
    ensure_vbsp_safe_lightmap_scale_3d,
    load_overlay_sidecar,
    pick_face_from_backend,
    plan_vmf_displacement_lightmap_optimization,
    plan_vmf_vis_helpers,
    projected_lightmap_extents_3d,
    resolve_effective_face_material,
    save_overlay_sidecar,
    upsert_global_material_swap,
    upsert_side_material_override,
    upsert_vis_helper_volumes,
)
from source.vmf_scene import (
    VISGROUP_MAPIRE_BLOCK_ZONES,
    VISGROUP_MAPIRE_VIS_HELPERS,
    audit_vmf_scene,
    collect_vmf_material_inventory,
    export_vmf_with_overlay,
    load_vmf_scene,
    parse_vmf_file,
    plan_vmf_auto_cubemaps,
    refresh_vmf_preview_materials,
)
from ui.vmf_vis_overlay_3d import build_vmf_vis_overlay_mesh


def _write_fake_game_dir(root: Path) -> Path:
    """Create a tiny valid Empires-like game_dir with complete, incomplete, and catalog materials."""
    gd = root / "empires"
    mat_dir = gd / "materials"
    (mat_dir / "nature").mkdir(parents=True)
    (mat_dir / "concrete").mkdir(parents=True)

    # Complete material: nature/grass_ok (VMT + VTF)
    (mat_dir / "nature" / "grass_ok.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "nature/grass_ok"\n}\n',
        encoding="utf-8",
    )
    (mat_dir / "nature" / "grass_ok.vtf").write_bytes(b"VTF\x00" + b"\x00" * 64)

    # Complete replacement material: concrete/wall_clean (VMT + VTF)
    (mat_dir / "concrete" / "wall_clean.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "concrete/wall_clean"\n}\n',
        encoding="utf-8",
    )
    (mat_dir / "concrete" / "wall_clean.vtf").write_bytes(b"VTF\x00" + b"\x00" * 64)

    # Incomplete material: nature/broken_vtf (VMT exists, referenced VTF missing)
    (mat_dir / "nature" / "broken_vtf.vmt").write_text(
        '"LightmappedGeneric"\n{\n\t"$basetexture" "nature/does_not_exist"\n}\n',
        encoding="utf-8",
    )
    return gd


def _disp_solid_vmf_text(
    solid_id: int,
    side_base: int,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    z_base: float,
    *,
    mat: str,
    power: int = 2,
    lightmapscale: int = 16,
    uaxis: str = "[1 0 0 0] 0.25",
    vaxis: str = "[0 -1 0 0] 0.25",
    z_func=None,
) -> tuple[str, int]:
    size = (1 << int(power)) + 1
    z_bot = z_base - 64.0
    n_rows, d_rows, o_rows, a_rows = [], [], [], []
    for r in range(size):
        vy = y0 + (y1 - y0) * (r / float(size - 1))
        dists = []
        for c in range(size):
            vx = x0 + (x1 - x0) * (c / float(size - 1))
            dz = float(z_func(vx, vy)) if z_func is not None else 0.0
            dists.append(f"{dz:g}")
        n_rows.append(f'\t\t\t\t"row{r}" "{" ".join(["0 0 1"] * size)}"')
        d_rows.append(f'\t\t\t\t"row{r}" "{" ".join(dists)}"')
        o_rows.append(f'\t\t\t\t"row{r}" "{" ".join(["0 0 0"] * size)}"')
        a_rows.append(f'\t\t\t\t"row{r}" "{" ".join(["0"] * size)}"')
    top_sid = side_base
    text = f"""\tsolid
\t{{
\t\t"id" "{solid_id}"
\t\tside
\t\t{{
\t\t\t"id" "{top_sid}"
\t\t\t"plane" "({x0:g} {y1:g} {z_base:g}) ({x1:g} {y1:g} {z_base:g}) ({x1:g} {y0:g} {z_base:g})"
\t\t\t"material" "{mat}"
\t\t\t"uaxis" "{uaxis}"
\t\t\t"vaxis" "{vaxis}"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "{int(lightmapscale)}"
\t\t\t"smoothing_groups" "0"
\t\t\tdispinfo
\t\t\t{{
\t\t\t\t"power" "{int(power)}"
\t\t\t\t"startposition" "[{x0:g} {y0:g} {z_base:g}]"
\t\t\t\t"elevation" "0"
\t\t\t\t"subdiv" "0"
\t\t\t\tnormals
\t\t\t\t{{
{chr(10).join(n_rows)}
\t\t\t\t}}
\t\t\t\tdistances
\t\t\t\t{{
{chr(10).join(d_rows)}
\t\t\t\t}}
\t\t\t\toffsets
\t\t\t\t{{
{chr(10).join(o_rows)}
\t\t\t\t}}
\t\t\t\toffset_normals
\t\t\t\t{{
{chr(10).join(n_rows)}
\t\t\t\t}}
\t\t\t\talphas
\t\t\t\t{{
{chr(10).join(a_rows)}
\t\t\t\t}}
\t\t\t\tallowed_verts
\t\t\t\t{{
\t\t\t\t\t"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"
\t\t\t\t}}
\t\t\t}}
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 1}"
\t\t\t"plane" "({x0:g} {y0:g} {z_bot:g}) ({x1:g} {y0:g} {z_bot:g}) ({x1:g} {y1:g} {z_bot:g})"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 2}"
\t\t\t"plane" "({x0:g} {y1:g} {z_base:g}) ({x0:g} {y0:g} {z_base:g}) ({x0:g} {y0:g} {z_bot:g})"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 3}"
\t\t\t"plane" "({x1:g} {y0:g} {z_base:g}) ({x1:g} {y1:g} {z_base:g}) ({x1:g} {y1:g} {z_bot:g})"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 4}"
\t\t\t"plane" "({x1:g} {y1:g} {z_base:g}) ({x0:g} {y1:g} {z_base:g}) ({x0:g} {y1:g} {z_bot:g})"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 5}"
\t\t\t"plane" "({x0:g} {y0:g} {z_base:g}) ({x1:g} {y0:g} {z_base:g}) ({x1:g} {y0:g} {z_bot:g})"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t}}"""
    return text, top_sid


def _box_solid_vmf_text(
    solid_id: int,
    side_base: int,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    *,
    mat: str,
    top_mat: str | None = None,
) -> tuple[str, dict[str, int]]:
    tmat = top_mat or mat
    text = f"""\tsolid
\t{{
\t\t"id" "{solid_id}"
\t\tside
\t\t{{
\t\t\t"id" "{side_base}"
\t\t\t"plane" "({x0:g} {y1:g} {z1:g}) ({x1:g} {y1:g} {z1:g}) ({x1:g} {y0:g} {z1:g})"
\t\t\t"material" "{tmat}"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 1}"
\t\t\t"plane" "({x0:g} {y0:g} {z0:g}) ({x1:g} {y0:g} {z0:g}) ({x1:g} {y1:g} {z0:g})"
\t\t\t"material" "{mat}"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 2}"
\t\t\t"plane" "({x0:g} {y1:g} {z1:g}) ({x0:g} {y0:g} {z1:g}) ({x0:g} {y0:g} {z0:g})"
\t\t\t"material" "{mat}"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 3}"
\t\t\t"plane" "({x1:g} {y0:g} {z1:g}) ({x1:g} {y1:g} {z1:g}) ({x1:g} {y1:g} {z0:g})"
\t\t\t"material" "{mat}"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 4}"
\t\t\t"plane" "({x1:g} {y1:g} {z1:g}) ({x0:g} {y1:g} {z1:g}) ({x0:g} {y1:g} {z0:g})"
\t\t\t"material" "{mat}"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t\tside
\t\t{{
\t\t\t"id" "{side_base + 5}"
\t\t\t"plane" "({x0:g} {y0:g} {z1:g}) ({x1:g} {y0:g} {z1:g}) ({x1:g} {y0:g} {z0:g})"
\t\t\t"material" "{mat}"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}}
\t}}"""
    return text, {"top": side_base, "north": side_base + 4}


def _build_vmf5_fixture(tmp_path: Path) -> tuple[Path, dict[str, int]]:
    """Build a multi-feature test VMF with brushes, displacements (flat/cliff/rim/wide-rotated/seabed),
    water, BE/NF bases, resource nodes, and one existing env_cubemap.
    """
    solids: list[str] = []
    side_ids: dict[str, int] = {}

    t1, side_ids["disp_playable"] = _disp_solid_vmf_text(
        10, 100, -3072, -1536, -1536, 0, 128.0, mat="nature/grass_ok", power=2, lightmapscale=16,
    )
    solids.append(t1)

    t2, side_ids["disp_cliff"] = _disp_solid_vmf_text(
        11, 110, -1024, 256, 512, 1792, 128.0, mat="nature/broken_vtf", power=2, lightmapscale=16,
        z_func=lambda x, y: max(0.0, (x + 1024.0) * 0.72),
    )
    solids.append(t2)

    s2 = math.sqrt(0.5)
    t3, side_ids["disp_wide_diag"] = _disp_solid_vmf_text(
        12, 120, 0, -1536, 2560, 1024, 128.0, mat="nature/grass_ok", power=2, lightmapscale=16,
        uaxis=f"[{s2:.6f} {s2:.6f} 0 0] 0.25",
        vaxis=f"[{-s2:.6f} {s2:.6f} 0 0] 0.25",
    )
    solids.append(t3)

    t4, side_ids["disp_outer_rim"] = _disp_solid_vmf_text(
        13, 130, 2560, 1536, 4096, 3072, 640.0, mat="nature/missing_rock", power=2, lightmapscale=16,
        z_func=lambda x, y: 512.0 + 0.35 * ((x - 2560.0) + (y - 1536.0)) * 0.5,
    )
    solids.append(t4)

    t5, side_ids["disp_seabed"] = _disp_solid_vmf_text(
        14, 140, -3072, 1536, -1536, 3072, -256.0, mat="nature/grass_ok", power=2, lightmapscale=16,
    )
    solids.append(t5)

    tw, _ = _box_solid_vmf_text(
        15, 150, -3072, 1536, -64, -1536, 3072, 64,
        mat="tools/toolsnodraw", top_mat="nature/water_canals_water2",
    )
    solids.append(tw)

    tb1, b1_sids = _box_solid_vmf_text(
        16, 160, -2048, 256, 128, -1792, 512, 384, mat="custom/missing_wall",
    )
    solids.append(tb1)
    side_ids["brush_missing_top"] = b1_sids["top"]
    side_ids["brush_missing_north"] = b1_sids["north"]

    tb2, b2_sids = _box_solid_vmf_text(
        17, 170, -1024, 256, 128, -768, 512, 384, mat="concrete/wall_clean",
    )
    solids.append(tb2)
    side_ids["brush_clean_top"] = b2_sids["top"]

    vmf_text = f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "8419"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}}
visgroups
{{
}}
world
{{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "sky_day01_01"
{chr(10).join(solids)}
}}
entity
{{
\t"id" "500"
\t"classname" "emp_imp_commander"
\t"angles" "0 0 0"
\t"origin" "-2304 -768 144"
}}
entity
{{
\t"id" "501"
\t"classname" "emp_nf_commander"
\t"angles" "0 180 0"
\t"origin" "1792 -1024 144"
}}
entity
{{
\t"id" "502"
\t"classname" "emp_resource_point"
\t"angles" "0 0 0"
\t"origin" "-2048 -1024 144"
}}
entity
{{
\t"id" "503"
\t"classname" "env_cubemap"
\t"cubemapsize" "0"
\t"origin" "-2304 -768 240"
}}
"""
    vmf_path = tmp_path / "emp_vmf5_test.vmf"
    vmf_path.write_text(vmf_text, encoding="utf-8")
    return vmf_path, side_ids


# ------------------------------------------------------------------ 5a: Material Inventory & Swap Tests


def test_vmf5a_material_inventory_missing_detection_swap_and_export(tmp_path: Path) -> None:
    gd = _write_fake_game_dir(tmp_path)
    vmf_path, sids = _build_vmf5_fixture(tmp_path)
    orig_bytes = vmf_path.read_bytes()

    backend = load_vmf_scene(vmf_path, game_dir=gd, use_disk_cache=False, load_sidecar=False)
    inv = collect_vmf_material_inventory(backend, game_dir=gd)

    assert inv.catalog_available is True
    by_mat = {e.material: e for e in inv.entries}
    assert by_mat["nature/grass_ok"].status == "ok"
    assert by_mat["concrete/wall_clean"].status == "ok"
    assert by_mat["custom/missing_wall"].status == "missing"
    assert by_mat["nature/missing_rock"].status == "missing"
    assert by_mat["nature/broken_vtf"].status == "missing_textures"
    assert "nature/does_not_exist" in by_mat["nature/broken_vtf"].missing_textures
    assert by_mat["tools/toolsnodraw"].status == "tool"
    assert "concrete/wall_clean" in inv.available_catalog_materials
    assert inv.missing_count >= 2

    # 3D face pick resolves exact base material for a clicked side_id
    picked = pick_face_from_backend(
        backend,
        side_id=sids["brush_missing_top"],
        hit_xyz=(-1920.0, 384.0, 384.0),
        surface_kind="world_brush",
    )
    assert picked is not None
    assert picked.base_material == "custom/missing_wall"
    assert picked.effective_material == "custom/missing_wall"

    # Global swap custom/missing_wall -> concrete/wall_clean + per-side override on one face -> nature/grass_ok
    doc = upsert_global_material_swap(backend.overlay, "custom/missing_wall", "concrete/wall_clean")
    doc = upsert_side_material_override(
        doc,
        sids["brush_missing_top"],
        "nature/grass_ok",
        source_material="custom/missing_wall",
    )
    rev_before = backend.material_revision
    backend.apply_overlay(doc, record_history=True)
    assert backend.material_revision == rev_before + 1

    # Per-side override takes precedence over global swap
    assert resolve_effective_face_material(
        "custom/missing_wall", sids["brush_missing_top"], backend.overlay.face_material_overrides
    ) == "nature/grass_ok"
    assert resolve_effective_face_material(
        "custom/missing_wall", sids["brush_missing_north"], backend.overlay.face_material_overrides
    ) == "concrete/wall_clean"

    # Live mesh material projection reflects both global and per-side overrides without rebuilding BVH
    live_mesh = backend.surface.triangle_mesh
    assert live_mesh is not None and live_mesh.material_ids is not None
    top_tris = np.nonzero(live_mesh.source_ids == sids["brush_missing_top"])[0]
    north_tris = np.nonzero(live_mesh.source_ids == sids["brush_missing_north"])[0]
    assert top_tris.size > 0 and north_tris.size > 0
    assert live_mesh.material_names[int(live_mesh.material_ids[top_tris[0]])] == "nature/grass_ok"
    assert live_mesh.material_names[int(live_mesh.material_ids[north_tris[0]])] == "concrete/wall_clean"

    # Refresh preview material batches uses the overridden TriangleMeshData
    pkg = refresh_vmf_preview_materials(backend, None, game_dir=gd, max_texture_px=64)
    assert pkg is not None
    batch_mats = {b.material_name for b in pkg.material_batches}
    assert "custom/missing_wall" not in batch_mats
    assert "concrete/wall_clean" in batch_mats

    # Pre-Compile Audit sees custom/missing_wall replaced (no longer flagged missing!)
    audit_rep = audit_vmf_scene(backend, game_dir=gd, use_disk_cache=False)
    missing_issues = [i.detail for i in audit_rep.issues if i.code == "MISSING_MATERIALS"]
    assert all("custom/missing_wall" not in d for d in missing_issues)

    # Sidecar JSON roundtrip (backward compatible schema_version=1)
    sidecar_path = tmp_path / "emp_vmf5_test.mapire.json"
    save_overlay_sidecar(backend.overlay, sidecar_path)
    reloaded = load_overlay_sidecar(sidecar_path)
    assert reloaded.face_material_overrides == backend.overlay.face_material_overrides

    # Deterministic non-destructive VMF merge export
    out_a = tmp_path / "out_a.vmf"
    out_b = tmp_path / "out_b.vmf"
    rep_a = export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out_a)
    rep_b = export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out_b)
    assert rep_a.faces_material_edited_count == 6  # 5 global sides + 1 per-side override
    assert out_a.read_bytes() == out_b.read_bytes()
    assert vmf_path.read_bytes() == orig_bytes

    exported_vmf = parse_vmf_file(out_a)
    side_mats = {int(side.id): str(side.mat).lower() for solid in exported_vmf.brushes for side in solid.sides}
    assert side_mats[sids["brush_missing_top"]] == "nature/grass_ok"
    assert side_mats[sids["brush_missing_north"]] == "concrete/wall_clean"
    assert side_mats[sids["brush_clean_top"]] == "concrete/wall_clean"


# ------------------------------------------------------------------ 5b: Displacement Lightmap Optimization Tests


def test_vmf5b_adaptive_lightmapscale_vbsp_126_luxel_clamp_and_export(tmp_path: Path) -> None:
    vmf_path, sids = _build_vmf5_fixture(tmp_path)
    orig_bytes = vmf_path.read_bytes()
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    # Unit check on 3D luxel projection & power-of-two clamping
    wide_quad = np.array(
        [[0.0, 0.0, 0.0], [2560.0, 0.0, 0.0], [2560.0, 2560.0, 0.0], [0.0, 2560.0, 0.0]],
        dtype=np.float64,
    )
    diag_u = (math.sqrt(0.5), math.sqrt(0.5), 0.0)
    diag_v = (-math.sqrt(0.5), math.sqrt(0.5), 0.0)
    lu16, lv16 = projected_lightmap_extents_3d(wide_quad, diag_u, diag_v, 16)
    assert max(lu16, lv16) > VBSP_MAX_DISP_LIGHTMAP_DIM
    safe_lm, was_clamped = ensure_vbsp_safe_lightmap_scale_3d(wide_quad, diag_u, diag_v, 16)
    assert was_clamped is True
    assert safe_lm in (32, 64)
    lu_s, lv_s = projected_lightmap_extents_3d(wide_quad, diag_u, diag_v, safe_lm)
    assert lu_s <= VBSP_MAX_DISP_LIGHTMAP_DIM and lv_s <= VBSP_MAX_DISP_LIGHTMAP_DIM

    plan = plan_vmf_displacement_lightmap_optimization(backend)
    assert plan.total_displacements == 5
    by_sid = {r.side_id: r for r in plan.recommendations}

    assert by_sid[sids["disp_playable"]].zone == "playable"
    assert by_sid[sids["disp_playable"]].recommended_lightmapscale == 16

    assert by_sid[sids["disp_cliff"]].zone == "steep_cliff"
    assert by_sid[sids["disp_cliff"]].recommended_lightmapscale == 32

    assert by_sid[sids["disp_outer_rim"]].zone == "outer_rim_mountain"
    assert by_sid[sids["disp_outer_rim"]].recommended_lightmapscale == 64

    assert by_sid[sids["disp_seabed"]].zone == "deep_seabed"
    assert by_sid[sids["disp_seabed"]].recommended_lightmapscale == 64

    # Oversized diagonal playable tile MUST be clamped above 16 to avoid VBSP Bad surface extents
    rec_diag = by_sid[sids["disp_wide_diag"]]
    assert rec_diag.current_exceeds_vbsp_limit is True
    assert rec_diag.clamped_for_vbsp_limit is True
    assert rec_diag.recommended_lightmapscale >= 32
    assert rec_diag.luxels_u_after <= VBSP_MAX_DISP_LIGHTMAP_DIM
    assert rec_diag.luxels_v_after <= VBSP_MAX_DISP_LIGHTMAP_DIM
    assert plan.vbsp_violations_before >= 1

    # Apply overrides in 1 Undo step, verify sidecar roundtrip & VMF export
    ovs = plan.to_overrides(only_changed=True)
    doc = apply_lightmap_overrides_to_overlay(backend.overlay, ovs, replace_existing=True)
    backend.apply_overlay(doc, record_history=True)
    assert len(backend.overlay.face_lightmap_overrides) == len(ovs)

    sidecar_path = tmp_path / "lm_test.mapire.json"
    save_overlay_sidecar(backend.overlay, sidecar_path)
    assert load_overlay_sidecar(sidecar_path).face_lightmap_overrides == backend.overlay.face_lightmap_overrides

    out_vmf = tmp_path / "lm_exported.vmf"
    rep = export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out_vmf)
    assert rep.faces_lightmap_edited_count == len(ovs)
    assert vmf_path.read_bytes() == orig_bytes

    exported = parse_vmf_file(out_vmf)
    lm_by_sid = {int(side.id): int(side.lightmap) for solid in exported.brushes for side in solid.sides if side.is_disp}
    assert lm_by_sid[sids["disp_playable"]] == 16
    assert lm_by_sid[sids["disp_cliff"]] == 32
    assert lm_by_sid[sids["disp_outer_rim"]] == 64
    assert lm_by_sid[sids["disp_seabed"]] == 64
    assert lm_by_sid[sids["disp_wide_diag"]] == rec_diag.recommended_lightmapscale


# ------------------------------------------------------------------ 5c: VIS Helpers & Auto-Cubemaps Tests


def test_vmf5c_vis_helpers_mapire_vis_helpers_visgroup_and_auto_cubemaps(tmp_path: Path) -> None:
    vmf_path, _sids = _build_vmf5_fixture(tmp_path)
    orig_bytes = vmf_path.read_bytes()
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    # 1) Plan buried blockers + horizontal toolshint + upper-air func_viscluster
    vis_plan = plan_vmf_vis_helpers(
        backend,
        include_blockers=True,
        include_hint_plane=True,
        include_visclusters=True,
        blocker_clearance_hu=32.0,
        blocker_min_relief_hu=192.0,
    )
    assert vis_plan.blocker_count >= 1
    assert vis_plan.hint_count == 1
    assert vis_plan.viscluster_count >= 1
    assert vis_plan.min_blocker_clearance_hu is not None and vis_plan.min_blocker_clearance_hu >= 32.0 - 1e-3

    # Verify NO buried blocker pokes above the local terrain surface at its sample points
    hf = backend.surface.primary_heightfield
    for vol in vis_plan.volumes:
        if vol.kind == "vis_blocker":
            cx, cy, _ = vol.center_xyz
            ground_z = float(hf.sample_world(cx, cy))
            assert vol.bounds_max[2] <= ground_z - 16.0
        elif vol.kind == "func_viscluster":
            assert vis_plan.hint_plane_z_hu is not None
            assert vol.bounds_min[2] >= vis_plan.hint_plane_z_hu + 64.0

    # Verify 3D VIS overlay mesh builder produces all three buffer categories
    mesh_3d = build_vmf_vis_overlay_mesh(vis_plan.volumes)
    assert mesh_3d.has_geometry is True
    assert mesh_3d.blocker_fill.shape[0] > 0
    assert mesh_3d.hint_fill.shape[0] > 0
    assert mesh_3d.cluster_fill.shape[0] > 0

    # 2) Auto-env_cubemap planning via source/cubemaps.py + VMF 3D BVH
    cube_plan = plan_vmf_auto_cubemaps(backend, max_cubemaps=10, avoid_existing_cubemaps=True)
    assert cube_plan.count >= 1
    assert cube_plan.existing_cubemap_count == 1
    assert cube_plan.skipped_near_existing >= 1  # skips right on top of existing BE base cubemap
    for prop in cube_plan.proposals:
        assert prop.z >= prop.surface_z_hu + 16.0

    # Combine VIS helpers, a Block Zone (to test coexisting worldspawn visgroups!), and Auto-Cubemaps
    doc = upsert_vis_helper_volumes(backend.overlay, vis_plan.volumes, replace_existing=True)
    doc = doc.with_block_volumes(
        (
            VmfBlockVolume(
                volume_id="block_001",
                bounds_min=(-256.0, -256.0, 128.0),
                bounds_max=(256.0, 256.0, 512.0),
                zone_kind="playerclip",
            ),
        )
    )
    doc, created_cube_ids = apply_auto_cubemap_plan_to_overlay(doc, cube_plan, replace_previous_auto=True)
    assert len(created_cube_ids) == cube_plan.count
    backend.apply_overlay(doc, record_history=True)

    # Sidecar roundtrip preserves vis_helper_volumes & added cubemaps
    sc_path = tmp_path / "vis_cube.mapire.json"
    save_overlay_sidecar(backend.overlay, sc_path)
    reloaded = load_overlay_sidecar(sc_path)
    assert reloaded.vis_helper_volumes == backend.overlay.vis_helper_volumes

    # Deterministic merge export with mapire_vis_helpers + mapire_block_zones + env_cubemap
    out_a = tmp_path / "vis_out_a.vmf"
    out_b = tmp_path / "vis_out_b.vmf"
    rep_a = export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out_a)
    rep_b = export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out_b)
    assert rep_a.vis_helpers_added_count == len(vis_plan.volumes)
    assert VISGROUP_MAPIRE_VIS_HELPERS in rep_a.visgroups_written
    assert VISGROUP_MAPIRE_BLOCK_ZONES in rep_a.visgroups_written
    assert out_a.read_bytes() == out_b.read_bytes()
    assert vmf_path.read_bytes() == orig_bytes

    vmf_text = out_a.read_text(encoding="utf-8")
    exported = parse_vmf_file(out_a)
    vg_by_name = {vg.name: int(vg.id) for vg in exported.vis_tree}
    assert VISGROUP_MAPIRE_VIS_HELPERS in vg_by_name
    vis_vg_id = vg_by_name[VISGROUP_MAPIRE_VIS_HELPERS]

    # Verify func_viscluster entities with tools/toolstrigger in mapire_vis_helpers
    visclusters = [e for e in exported.entities if str(e.get("classname", "")).lower() == "func_viscluster"]
    assert len(visclusters) == vis_plan.viscluster_count
    for vc in visclusters:
        assert vis_vg_id in vc.visgroup_ids
        assert len(vc.solids) == 1
        assert all(str(s.mat).lower() == "tools/toolstrigger" for s in vc.solids[0].sides)

    # Verify horizontal toolshint/toolsskip brush exists & worldspawn visgroupid was stamped
    hint_solids = [
        sol for sol in exported.brushes
        if any(str(s.mat).lower() == "tools/toolshint" for s in sol.sides)
    ]
    assert len(hint_solids) == 1
    assert sum(1 for s in hint_solids[0].sides if str(s.mat).lower() == "tools/toolshint") == 1
    assert sum(1 for s in hint_solids[0].sides if str(s.mat).lower() == "tools/toolsskip") == 5
    assert f'"visgroupid" "{vis_vg_id}"' in vmf_text

    # Verify exported env_cubemaps (1 base + N auto) and no internal _mapire_* keys leaked
    cubemaps = [e for e in exported.entities if str(e.get("classname", "")).lower() == "env_cubemap"]
    assert len(cubemaps) == 1 + cube_plan.count
    assert "_mapire_auto_cubemap" not in vmf_text

    # Clearing auto-cubemaps leaves the original base VMF cubemap untouched
    doc_cleared, removed = clear_auto_cubemaps_from_overlay(backend.overlay)
    assert removed == cube_plan.count
    backend.apply_overlay(doc_cleared, record_history=True)
    remaining_cubes = [o for o in backend.objects.active_objects() if o.classname.lower() == "env_cubemap"]
    assert len(remaining_cubes) == 1

    # Empty overlay export must NOT emit mapire_vis_helpers visgroup
    empty_out = tmp_path / "empty_out.vmf"
    empty_doc = VmfOverlayDocument(
        source_vmf=vmf_path.name,
        source_vmf_sha256=backend.base_data.source_vmf_sha256,
    )
    rep_empty = export_vmf_with_overlay(vmf_path, empty_doc, output_vmf_path=empty_out)
    assert VISGROUP_MAPIRE_VIS_HELPERS not in rep_empty.visgroups_written


# ------------------------------------------------------------------ End-to-End Offscreen Qt GUI Test


def test_vmf5_gui_dialog_async_inventory_swap_lightmap_vis_and_undo(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication
    from core.project_state import ProjectState
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController

    app = QApplication.instance() or QApplication([])
    gd = _write_fake_game_dir(tmp_path)
    vmf_path, sids = _build_vmf5_fixture(tmp_path)

    win = MainWindow(
        ProjectController(ProjectState(map_name="emp_gui_vmf5", map_width_hu=8192.0, map_height_hu=8192.0)),
        game_dir=gd,
    )
    try:
        assert win._vmf_presenter.open_vmf_scene(vmf_path, use_disk_cache=False)
        win._vmf_presenter.wait_for_io()
        app.processEvents()

        opt_pres = win._vmf_presenter.optimization_presenter
        opt_pres.open_dialog(0)
        opt_pres.wait_for_bg()
        app.processEvents()

        dlg = opt_pres.dialog
        assert dlg is not None
        assert dlg.mat_table.rowCount() >= 3

        # Trigger global swap via dialog -> async preview refresh -> Undo restores
        opt_pres.on_global_material_swap("custom/missing_wall", "concrete/wall_clean")
        opt_pres.wait_for_bg()
        app.processEvents()
        be = win.workspace.scene_controller.vmf_backend
        assert be is not None
        assert len(be.overlay.face_material_overrides) == 1

        # Simulate 3D face pick (Eyedropper -> Paint)
        opt_pres.on_face_pick_mode_changed("eyedropper")
        opt_pres.on_face_picked_3d(sids["brush_missing_top"], -1920.0, 384.0, 384.0, "world_brush")
        assert dlg.replace_face_btn.isEnabled()

        # Apply adaptive displacement lightmap optimization
        plan_lm = win.workspace.vmf_editing.optimization.plan_displacement_lightmap_optimization()
        assert plan_lm is not None
        opt_pres.on_apply_lightmap_plan(plan_lm, False)
        assert len(be.overlay.face_lightmap_overrides) >= 3

        # Auto-generate VIS helpers
        opt_pres.on_generate_vis_helpers(
            {"include_blockers": True, "include_hint_plane": True, "include_visclusters": True}
        )
        assert len(be.overlay.vis_helper_volumes) >= 3

        # Async Auto-Cubemap planning & placement
        assert opt_pres.on_plan_auto_cubemaps({"max_cubemaps": 6, "avoid_existing_cubemaps": True})
        opt_pres.wait_for_bg()
        app.processEvents()
        added_cubes = [e for e in be.overlay.added_entities if e.classname == "env_cubemap"]
        assert len(added_cubes) >= 1

        # 1-Undo removes the auto-cubemaps atomically
        assert win.workspace.undo()
        assert [e for e in be.overlay.added_entities if e.classname == "env_cubemap"] == []
    finally:
        win.close()
        app.processEvents()


def test_vmf5_edge_cases_sidecar_compat_ceiling_cubemap_and_vbsp_only(tmp_path: Path) -> None:
    # 1) Legacy schema_version=1 sidecar without VMF 5 keys loads cleanly and omits empty VMF 5 slots
    legacy_payload = {
        "schema_version": 1,
        "source_vmf": "emp_legacy.vmf",
        "source_vmf_sha256": "deadbeef",
        "entity_overrides": [],
        "added_entities": [],
        "procedural_zones": [],
        "displacement_deltas": [],
        "brush_group_ops": [],
        "prefab_instances": [],
        "helper_volumes": [],
    }
    doc = VmfOverlayDocument.from_dict(legacy_payload)
    assert doc.is_empty is True
    assert doc.face_material_overrides == ()
    assert doc.face_lightmap_overrides == ()
    assert doc.vis_helper_volumes == ()
    serialized = doc.to_dict()
    assert "face_material_overrides" not in serialized
    assert "face_lightmap_overrides" not in serialized
    assert "vis_helper_volumes" not in serialized

    # 2) VBSP-violations-only mode fixes ONLY >126-luxel displacements and leaves compliant ones untouched
    vmf_path, sids = _build_vmf5_fixture(tmp_path)
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)
    plan = plan_vmf_displacement_lightmap_optimization(backend)
    vbsp_only_ovs = plan.to_overrides(vbsp_violations_only=True)
    assert [ov.side_id for ov in vbsp_only_ovs] == [sids["disp_wide_diag"]]
    assert vbsp_only_ovs[0].lightmapscale >= 32

    # 3) Low bridge ceiling over BE base clamps Auto-env_cubemap strictly below ceiling
    floor_s, _ = _box_solid_vmf_text(20, 200, -1024, -1024, -64, 1024, 1024, 0, mat="concrete/wall_clean")
    ceil_s, _ = _box_solid_vmf_text(21, 210, -256, -256, 72, 256, 256, 128, mat="concrete/wall_clean")
    bridge_vmf = tmp_path / "bridge_cubemap.vmf"
    bridge_vmf.write_text(
        f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "8419"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}}
world
{{
\t"id" "1"
\t"classname" "worldspawn"
{floor_s}
{ceil_s}
}}
entity
{{
\t"id" "600"
\t"classname" "emp_imp_commander"
\t"origin" "0 0 8"
}}
""",
        encoding="utf-8",
    )
    bridge_be = load_vmf_scene(bridge_vmf, use_disk_cache=False, load_sidecar=False)
    cube_plan = plan_vmf_auto_cubemaps(bridge_be, height_offset_hu=96.0, max_cubemaps=4)
    base_props = [p for p in cube_plan.proposals if p.label == "be_base"]
    assert len(base_props) == 1
    # Floor is Z=0, ceiling bottom is Z=72 -> cubemap Z must be clamped strictly below ceiling (not Z=96!)
    assert 16 <= base_props[0].z < 72

