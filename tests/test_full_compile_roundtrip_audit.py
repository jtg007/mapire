"""Stage 4 Red-Team Full Wine Compiler Pipeline & BSP Decompiler Roundtrip Audit.

Exercises the complete Source 2013 compiler chain (``vbsp.exe -> vvis.exe -fast -> vrad.exe -hdr``
+ ``pack_custom_assets``) on a single combined VMF-Overlay scene integrating every Etappe 1–3
feature simultaneously:

- Scaled Asset-Forge ``.mprefab`` (1.25x ``nf_wall_large_01.mprefab``),
- Direct watertight PBR ``.glb`` compiled via real ``studiomdl.exe`` (3 PBR VTFs + VMT, placed at 1.15x),
- Scaled VPK stock ``prop_static`` models (1.35x multi-skin rock + 1.50x nonsolid foliage),
- Modeled ``ConvexBrush`` architecture: zero-overlap ``Hollow``, ``Punch Opening``, 45° ``Bevel``,
  and ``Alt+RMB`` UV edge-wrap,
- Multi-solid ``BrushEntity`` records: 2-solid ``trigger_multiple`` + ``func_door`` with sanitized
  Entity I/O (``OnOpen -> gate_relay,Trigger,,0.25,-1``),
- Thawed Base-VMF world solid (``#10``) with a punched Hangar Gate opening.

Verifies:
1. All 3 compilers (VBSP, VVIS -fast, VRAD -hdr) execute and return ``rc == 0``.
2. Compiler logs have 0 Leaks (``.lin`` absent, ``.prt`` valid & non-empty), 0 ``Bad surface extents``,
   and 0 ``degenerate`` / ``microbrush`` errors.
3. Binary ``.bsp`` & ``LUMP_PAKFILE`` audit via ``bsp_budget.py`` / ``bsp_lumps.py`` / ``pakfile.py``:
   all baked ``.glb`` PBR VTF/VMTs, scaled ``.mprefab`` and stock-prop ``.mdl``/``.phy`` files packed,
   0 duplicated official VPK textures, ``env_fog_controller`` ``farz >= 49152`` + ``spawnflags=1`` +
   ``fogenable=1``, ``sky_camera`` exact undivided fog distances, and 0 writes inside ``empires/``.
4. Direct BSP-Decompiler roundtrip via ``decompile_bsp_to_vmf`` and ``VmfSceneIoService.import_bsp_scene``:
   geometry, multi-solid ``trigger_multiple``, ``func_door`` + Entity I/O, scaled ``prop_static``
   models, and extracted pakfile assets reconstruct without error.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import zipfile

import numpy as np
from PIL import Image
import pytest
from srctools.bsp import BSP, BSP_LUMPS
from srctools.vmf import VMF

from core import (
    BrushEntityRecord,
    OpeningSpec,
    VmfMprefabInstance,
    bevel_brush_edge,
    hollow_convex_brush_detailed,
    make_box_brush,
    punch_brush_opening_detailed,
    upsert_vmf_mprefab,
    wrap_brush_face_uv_on_brush,
)
from core.scene import VmfOverlayDocument
from source.bsp_budget import measure_bsp, read_bsp_lump_lengths
from source.compiler import (
    CompileProfile,
    LightingCompileService,
    VBSPCompileService,
    current_host_platform,
    resolve_vbsp_launcher,
)
from source.export_and_compile_service import (
    ExportAndCompileService,
    VmfSceneCompilePrepRequest,
)
from source.game_paths import (
    find_empires_game_dir,
    find_lighting_executables,
    find_vbsp_executable,
    is_empires_game_dir,
)
from source.glb_compile import compile_glb_to_mprefab
from source.material_catalog import read_vpk_directory
from source.mprefab_bundle import list_mprefab_game_files, load_mprefab_bundle
from source.compiler.launcher import find_studiomdl_executable
from source.vmf_scene import BspDecompileOptions, decompile_bsp_to_vmf, load_vmf_scene
from source.vmf_scene._locale import c_numeric_locale
from source.vmf_scene_io_service import VmfSceneIoService
from source.vmf_scene_io_types import BspSceneImportRequest

STOCK_CONCRETE_A = "COMMON/CONCRETE/CONCRETEWALL03"
STOCK_CONCRETE_B = "COMMON/CONCRETE/CONCRETEWALL04"
STOCK_CONCRETE_C = "COMMON/CONCRETE/CONCRETEWALL05"
STOCK_SKYNAME = "empsky_day1"
ROCK_MODEL = "models/canyonrocks/rockcliff_cluster01b.mdl"
BUSH_MODEL = "models/common/props_foliage/shrubs/bigbush2a.mdl"
FORGE_WALL_MPREFAB = (
    Path(__file__).resolve().parents[2]
    / "mapire-asset-forge"
    / "dist"
    / "nf_wall_large_01.mprefab"
)


# ======================================================================
# Helpers: Watertight PBR .glb generator, Sealed Base VMF, empires/ guard
# ======================================================================


def _png_bytes(rgb: tuple[int, int, int], size: int = 32) -> bytes:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[:, :] = rgb
    for i in range(0, size, 8):
        arr[i : i + 2, :] = np.clip(np.array(rgb, dtype=np.int32) + 24, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _build_watertight_pbr_glb_bytes() -> bytes:
    """Build a valid glTF 2.0 binary (.glb) with 3 PBR PNG textures + watertight UCX collision hull."""
    # Visual box: 1.6m x 0.8m x 2.4m (in glTF Y-up meters -> ~83 x 42 x 125 HU at source_52)
    hx, hy, hz = 0.8, 1.2, 0.4
    faces = [
        ((0, 0, 1), [(-hx, 0, hz), (hx, 0, hz), (hx, 2 * hy, hz), (-hx, 2 * hy, hz)]),
        ((0, 0, -1), [(hx, 0, -hz), (-hx, 0, -hz), (-hx, 2 * hy, -hz), (hx, 2 * hy, -hz)]),
        ((1, 0, 0), [(hx, 0, hz), (hx, 0, -hz), (hx, 2 * hy, -hz), (hx, 2 * hy, hz)]),
        ((-1, 0, 0), [(-hx, 0, -hz), (-hx, 0, hz), (-hx, 2 * hy, hz), (-hx, 2 * hy, -hz)]),
        ((0, 1, 0), [(-hx, 2 * hy, hz), (hx, 2 * hy, hz), (hx, 2 * hy, -hz), (-hx, 2 * hy, -hz)]),
        ((0, -1, 0), [(-hx, 0, -hz), (hx, 0, -hz), (hx, 0, hz), (-hx, 0, hz)]),
    ]
    pos_list: list[list[float]] = []
    nrm_list: list[list[float]] = []
    uv_list: list[list[float]] = []
    idx_list: list[int] = []
    for nrm, quad in faces:
        base = len(pos_list)
        for pt, uv in zip(quad, ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))):
            pos_list.append(list(pt))
            nrm_list.append(list(nrm))
            uv_list.append(list(uv))
        idx_list.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    pos = np.asarray(pos_list, dtype=np.float32)
    nrm = np.asarray(nrm_list, dtype=np.float32)
    uv = np.asarray(uv_list, dtype=np.float32)
    idx = np.asarray(idx_list, dtype=np.uint16)

    # Watertight 8-vertex closed convex hull for UCX_audit_pbr_monolith_01
    ucx_pos = np.asarray(
        [
            [-hx, 0.0, -hz], [hx, 0.0, -hz], [hx, 2 * hy, -hz], [-hx, 2 * hy, -hz],
            [-hx, 0.0, hz], [hx, 0.0, hz], [hx, 2 * hy, hz], [-hx, 2 * hy, hz],
        ],
        dtype=np.float32,
    )
    ucx_idx = np.asarray(
        [
            4, 5, 6, 4, 6, 7,
            1, 0, 3, 1, 3, 2,
            5, 1, 2, 5, 2, 6,
            0, 4, 7, 0, 7, 3,
            7, 6, 2, 7, 2, 3,
            0, 1, 5, 0, 5, 4,
        ],
        dtype=np.uint16,
    )

    albedo_png = _png_bytes((212, 134, 48))
    normal_png = _png_bytes((128, 128, 255))
    mr_png = _png_bytes((0, 118, 195))

    bin_buf = bytearray()
    views: list[dict[str, int]] = []

    def _add_view(raw: bytes, target: int | None = None) -> int:
        while len(bin_buf) % 4:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(raw)
        entry: dict[str, int] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            entry["target"] = target
        views.append(entry)
        return len(views) - 1

    bv_pos = _add_view(pos.tobytes(), 34962)
    bv_nrm = _add_view(nrm.tobytes(), 34962)
    bv_uv = _add_view(uv.tobytes(), 34962)
    bv_idx = _add_view(idx.tobytes(), 34963)
    bv_ucx_pos = _add_view(ucx_pos.tobytes(), 34962)
    bv_ucx_idx = _add_view(ucx_idx.tobytes(), 34963)
    bv_alb = _add_view(albedo_png)
    bv_norm = _add_view(normal_png)
    bv_mr = _add_view(mr_png)
    while len(bin_buf) % 4:
        bin_buf.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "MapireStage4Audit"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [
            {"name": "audit_pbr_monolith", "mesh": 0},
            {"name": "UCX_audit_pbr_monolith_01", "mesh": 1},
        ],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": views,
        "accessors": [
            {
                "bufferView": bv_pos, "componentType": 5126, "count": len(pos), "type": "VEC3",
                "min": pos.min(axis=0).tolist(), "max": pos.max(axis=0).tolist(),
            },
            {"bufferView": bv_nrm, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": bv_uv, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": bv_idx, "componentType": 5123, "count": len(idx), "type": "SCALAR"},
            {
                "bufferView": bv_ucx_pos, "componentType": 5126, "count": len(ucx_pos), "type": "VEC3",
                "min": ucx_pos.min(axis=0).tolist(), "max": ucx_pos.max(axis=0).tolist(),
            },
            {"bufferView": bv_ucx_idx, "componentType": 5123, "count": len(ucx_idx), "type": "SCALAR"},
        ],
        "images": [
            {"bufferView": bv_alb, "mimeType": "image/png", "name": "albedo"},
            {"bufferView": bv_norm, "mimeType": "image/png", "name": "normal"},
            {"bufferView": bv_mr, "mimeType": "image/png", "name": "mr"},
        ],
        "textures": [{"source": 0}, {"source": 1}, {"source": 2}],
        "materials": [
            {
                "name": "audit_steel_orange",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 2},
                    "metallicFactor": 0.6,
                    "roughnessFactor": 0.4,
                },
                "normalTexture": {"index": 1},
            }
        ],
        "meshes": [
            {
                "name": "audit_pbr_mesh",
                "primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0}],
            },
            {
                "name": "UCX_audit_pbr_monolith_01",
                "primitives": [{"attributes": {"POSITION": 4}, "indices": 5}],
            },
        ],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    j_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    b_chunk = struct.pack("<II", len(bin_buf), 0x004E4942) + bytes(bin_buf)
    return header + j_chunk + b_chunk


def _box_solid_vmf(
    solid_id: int,
    side_start: int,
    bmin: tuple[int, int, int],
    bmax: tuple[int, int, int],
    mat: str,
) -> str:
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    sides = [
        (side_start + 0, f"({x0} {y1} {z1}) ({x1} {y1} {z1}) ({x1} {y0} {z1})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        (side_start + 1, f"({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        (side_start + 2, f"({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        (side_start + 3, f"({x1} {y1} {z0}) ({x1} {y0} {z0}) ({x1} {y0} {z1})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        (side_start + 4, f"({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
        (side_start + 5, f"({x1} {y0} {z0}) ({x0} {y0} {z0}) ({x0} {y0} {z1})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
    ]
    lines = ["\tsolid", "\t{", f'\t\t"id" "{solid_id}"']
    for sid, plane, uax, vax in sides:
        lines.extend(
            [
                "\t\tside",
                "\t\t{",
                f'\t\t\t"id" "{sid}"',
                f'\t\t\t"plane" "{plane}"',
                f'\t\t\t"material" "{mat}"',
                f'\t\t\t"uaxis" "{uax}"',
                f'\t\t\t"vaxis" "{vax}"',
                '\t\t\t"rotation" "0"',
                '\t\t\t"lightmapscale" "16"',
                '\t\t\t"smoothing_groups" "0"',
                "\t\t}",
            ]
        )
    lines.append("\t}")
    return "\n".join(lines)


def _build_sealed_stage4_base_vmf() -> str:
    """Build a 100% leak-proof sealed room + sealed 3D skybox shell with valid Empires VPK materials."""
    # Main arena enclosure: interior [-1024..1024, -1024..1024, 0..768], walls 64 HU thick (no overlap!)
    floor = _box_solid_vmf(2, 100, (-1088, -1088, -64), (1088, 1088, 0), STOCK_CONCRETE_A)
    ceil = _box_solid_vmf(3, 110, (-1088, -1088, 768), (1088, 1088, 832), "TOOLS/TOOLSSKYBOX")
    wall_w = _box_solid_vmf(4, 120, (-1088, -1024, 0), (-1024, 1024, 768), "TOOLS/TOOLSSKYBOX")
    wall_e = _box_solid_vmf(5, 130, (1024, -1024, 0), (1088, 1024, 768), "TOOLS/TOOLSSKYBOX")
    wall_s = _box_solid_vmf(6, 140, (-1088, -1088, 0), (1088, -1024, 768), "TOOLS/TOOLSSKYBOX")
    wall_n = _box_solid_vmf(7, 150, (-1088, 1024, 0), (1088, 1088, 768), "TOOLS/TOOLSSKYBOX")

    # Free interior Base-VMF wall #10 (will be thawed & punched with a Hangar Gate opening!)
    thaw_wall = _box_solid_vmf(10, 200, (-768, -288, 0), (-736, 288, 320), STOCK_CONCRETE_B)

    # Sealed 3D skybox mini-enclosure around sky_camera at (0, 0, -1024)
    sky_floor = _box_solid_vmf(11, 210, (-256, -256, -1280), (256, 256, -1216), "TOOLS/TOOLSSKYBOX")
    sky_ceil = _box_solid_vmf(12, 220, (-256, -256, -832), (256, 256, -768), "TOOLS/TOOLSSKYBOX")
    sky_w = _box_solid_vmf(13, 230, (-256, -192, -1216), (-192, 192, -832), "TOOLS/TOOLSSKYBOX")
    sky_e = _box_solid_vmf(14, 240, (192, -192, -1216), (256, 192, -832), "TOOLS/TOOLSSKYBOX")
    sky_s = _box_solid_vmf(15, 250, (-256, -256, -1216), (256, -192, -832), "TOOLS/TOOLSSKYBOX")
    sky_n = _box_solid_vmf(16, 260, (-256, 192, -1216), (256, 256, -832), "TOOLS/TOOLSSKYBOX")

    return "\n".join(
        [
            'versioninfo\n{\n\t"editorversion" "400"\n\t"editorbuild" "8419"\n\t"mapversion" "1"\n\t"formatversion" "100"\n\t"prefab" "0"\n}',
            f'world\n{{\n\t"id" "1"\n\t"mapversion" "1"\n\t"classname" "worldspawn"\n\t"skyname" "{STOCK_SKYNAME}"',
            floor, ceil, wall_w, wall_e, wall_s, wall_n, thaw_wall,
            sky_floor, sky_ceil, sky_w, sky_e, sky_s, sky_n,
            "}",
            'entity\n{\n\t"id" "30"\n\t"classname" "light_environment"\n\t"origin" "0 0 640"\n\t"angles" "0 135 0"\n\t"pitch" "-45"\n\t"_light" "255 245 225 550"\n\t"_lightHDR" "-1 -1 -1 1"\n\t"_ambient" "135 155 185 210"\n\t"_ambientHDR" "-1 -1 -1 1"\n}',
            'entity\n{\n\t"id" "31"\n\t"classname" "env_fog_controller"\n\t"origin" "0 0 512"\n\t"fogenable" "1"\n\t"spawnflags" "1"\n\t"fogstart" "2048"\n\t"fogend" "16384"\n\t"farz" "65536"\n\t"fogcolor" "165 182 204"\n\t"fogmaxdensity" "0.85"\n}',
            'entity\n{\n\t"id" "32"\n\t"classname" "sky_camera"\n\t"origin" "0 0 -1024"\n\t"scale" "16"\n\t"fogenable" "1"\n\t"fogstart" "2048"\n\t"fogend" "16384"\n\t"fogcolor" "165 182 204"\n}',
            'entity\n{\n\t"id" "33"\n\t"classname" "emp_info_player_imp"\n\t"origin" "-256 -704 32"\n\t"angles" "0 90 0"\n}',
            'entity\n{\n\t"id" "34"\n\t"classname" "emp_info_player_nf"\n\t"origin" "256 -704 32"\n\t"angles" "0 90 0"\n}',
            'entity\n{\n\t"id" "35"\n\t"classname" "info_player_start"\n\t"origin" "0 -704 32"\n\t"angles" "0 90 0"\n}',
            'entity\n{\n\t"id" "36"\n\t"classname" "logic_relay"\n\t"targetname" "gate_relay"\n\t"origin" "0 -480 64"\n}',
            'entity\n{\n\t"id" "37"\n\t"classname" "env_cubemap"\n\t"origin" "0 0 128"\n}',
            f'entity\n{{\n\t"id" "40"\n\t"classname" "prop_static"\n\t"model" "{ROCK_MODEL}"\n\t"origin" "-544 640 0"\n\t"angles" "0 20 0"\n\t"skin" "2"\n\t"solid" "6"\n}}',
            f'entity\n{{\n\t"id" "41"\n\t"classname" "prop_static"\n\t"model" "{BUSH_MODEL}"\n\t"origin" "640 640 0"\n\t"angles" "0 45 0"\n\t"solid" "0"\n\t"disableselfshadowing" "1"\n\t"ignorenormals" "1"\n}}',
        ]
    )


def _snapshot_tree(root: Path) -> dict[str, tuple[int, int]]:
    snap: dict[str, tuple[int, int]] = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        dp = Path(dirpath)
        for fn in filenames:
            p = dp / fn
            try:
                st = p.stat()
            except OSError:
                continue
            snap[str(p.relative_to(root))] = (int(st.st_mtime_ns), int(st.st_size))
    return snap


def _collect_official_vpk_material_paths(game_dir: Path) -> set[str]:
    official: set[str] = set()
    for vpk_path in sorted(game_dir.glob("*_dir.vpk")):
        try:
            idx = read_vpk_directory(vpk_path)
        except Exception:
            continue
        for key in idx.entries:
            norm = key.replace("\\", "/").lstrip("/").lower()
            if norm.startswith("materials/") and norm.endswith((".vtf", ".vmt")):
                official.add(norm)
    return official


# ======================================================================
# Stage 4 Full Wine Pipeline + Lump/Pakfile Audit + BSP Decompile Roundtrip
# ======================================================================


def test_stage4_full_wine_vbsp_vvis_vrad_pakfile_and_bsp_decompiler_roundtrip(tmp_path: Path) -> None:
    """Run VBSP -> VVIS -fast -> VRAD -hdr + pakfile + BSP lump audit + BSP decompiler roundtrip."""
    game_dir = find_empires_game_dir()
    if game_dir is None or not is_empires_game_dir(game_dir):
        pytest.skip("Empires game_dir not installed in this environment")
    vbsp_exe = find_vbsp_executable(game_dir)
    if vbsp_exe is None:
        pytest.skip("vbsp.exe not installed in this environment")
    vvis_exe, vrad_exe = find_lighting_executables(vbsp_exe, game_dir)
    studiomdl_exe = find_studiomdl_executable(game_dir=game_dir)
    if vvis_exe is None or vrad_exe is None or studiomdl_exe is None:
        pytest.skip("vvis.exe, vrad.exe, or studiomdl.exe not installed in this environment")
    launcher = resolve_vbsp_launcher(vbsp_exe, host_platform=current_host_platform())
    if not launcher.available:
        pytest.skip(f"Source tool launcher unavailable: {launcher.diagnostic_message}")

    # Snapshot entire empires/ directory BEFORE any compilation to prove 0 writes in empires/.
    empires_before = _snapshot_tree(game_dir)

    # 1) Compile a direct watertight PBR .glb -> .mprefab via real Wine studiomdl.exe (3 PBR VTFs + VMT)
    glb_dir = tmp_path / "glb_src"
    glb_dir.mkdir(parents=True, exist_ok=True)
    glb_path = glb_dir / "audit_pbr_monolith.glb"
    glb_path.write_bytes(_build_watertight_pbr_glb_bytes())
    glb_compile = compile_glb_to_mprefab(
        glb_path,
        asset_id="audit_pbr_monolith",
        cache_root=tmp_path / "glb_cache",
        scale_preset="source_52",
        collision_mode="ucx",
        game_dir=game_dir,
        studiomdl_executable=studiomdl_exe,
        configured_launcher=launcher.launcher,
        host_platform=current_host_platform(),
    )
    assert glb_compile.bundle_path.is_file()
    glb_bundle = load_mprefab_bundle(glb_compile.bundle_path)
    glb_files = list_mprefab_game_files(glb_compile.bundle_path)
    glb_vtf_entries = [k for k in glb_files if k.lower().endswith(".vtf")]
    glb_vmt_entries = [k for k in glb_files if k.lower().endswith(".vmt")]
    assert len(glb_vtf_entries) >= 2, f"Expected PBR VTFs in compiled .glb bundle, got {glb_vtf_entries}"
    assert len(glb_vmt_entries) >= 1, f"Expected VMT in compiled .glb bundle, got {glb_vmt_entries}"

    # Also use real Asset-Forge nf_wall_large_01.mprefab when present (or a second compiled .mprefab fallback)
    if FORGE_WALL_MPREFAB.is_file():
        wall_mp_path = FORGE_WALL_MPREFAB
    else:
        wall_compile = compile_glb_to_mprefab(
            glb_path,
            asset_id="audit_forge_wall",
            cache_root=tmp_path / "glb_cache_wall",
            scale_preset="source_52",
            collision_mode="ucx",
            game_dir=game_dir,
            studiomdl_executable=studiomdl_exe,
            configured_launcher=launcher.launcher,
            host_platform=current_host_platform(),
        )
        wall_mp_path = wall_compile.bundle_path
    wall_bundle = load_mprefab_bundle(wall_mp_path)

    # 2) Write sealed Base VMF and load it so thaw_base_world_solid reads the exact Base VMF solid #10
    base_vmf_path = tmp_path / "emp_stage4_audit.vmf"
    base_vmf_path.write_text(_build_sealed_stage4_base_vmf(), encoding="utf-8")
    vmf_sha = hashlib.sha256(base_vmf_path.read_bytes()).hexdigest()
    be = load_vmf_scene(base_vmf_path, game_dir=game_dir, use_disk_cache=False, load_sidecar=False)

    # 3) Build combined Etappe 1-3 architecture on the overlay:
    # 3a) Hollow zero-overlap concrete bunker (32 HU wall thickness)
    bunker_src = make_box_brush(
        "s4_bunker_raw",
        (384.0, -384.0, 0.0),
        (704.0, -64.0, 192.0),
        material=STOCK_CONCRETE_A,
        target_class="func_detail",
        auto_nodraw_hidden=True,
    )
    hollow_res = hollow_convex_brush_detailed(bunker_src, wall_thickness_hu=32.0)
    assert len(hollow_res.brushes) == 6

    # 3b) Modeled ConvexBrush wall with Punch Opening (double door)
    opening_wall_src = make_box_brush(
        "s4_open_wall",
        (-256.0, 64.0, 0.0),
        (128.0, 96.0, 224.0),
        material=STOCK_CONCRETE_B,
        target_class="func_detail",
        auto_nodraw_hidden=True,
    )
    open_res = punch_brush_opening_detailed(
        opening_wall_src,
        OpeningSpec(face_selector="-y", width_hu=128.0, height_hu=128.0, sill_offset_hu=0.0, lateral_offset_hu=0.0),
    )
    assert len(open_res.brushes) >= 3

    # 3c) 45-degree Bevel + Alt+RMB UV Edge-Wrap concrete cover block
    bevel_src = make_box_brush(
        "s4_bevel_cover",
        (-192.0, -256.0, 0.0),
        (0.0, -128.0, 128.0),
        material=STOCK_CONCRETE_A,
        target_class="func_detail",
        auto_nodraw_hidden=True,
    )
    beveled = bevel_brush_edge(bevel_src, 0, 24.0)
    # Apply Alt+RMB UV Edge-Wrap from face 0 to face 2 (preserving clean valid Valve-220 axes)
    wrapped = wrap_brush_face_uv_on_brush(beveled, 0, beveled, 2, mode="edge_wrap")

    # 3d) Thaw Base-VMF world solid #10 & punch a Hangar Gate opening cleanly through it!
    thaw_res = be.thaw_base_solid(10, record_history=False)
    thawed_10 = thaw_res.brush
    thaw_gate_res = punch_brush_opening_detailed(
        thawed_10,
        OpeningSpec(face_selector="+x", width_hu=224.0, height_hu=192.0, sill_offset_hu=0.0, lateral_offset_hu=0.0),
    )
    assert len(thaw_gate_res.brushes) >= 3

    # 3e) Multi-solid 2-brush trigger_multiple + func_door with sanitized Entity I/O
    trig_rec = BrushEntityRecord(
        brush_entity_id="be_audit_trig",
        classname="trigger_multiple",
        properties=(("targetname", "audit_zone_trig"), ("wait", "1")),
    )
    trig_a = replace(
        make_box_brush(
            "s4_trig_a",
            (-448.0, -448.0, 0.0),
            (-320.0, -320.0, 128.0),
            material="TOOLS/TOOLSTRIGGER",
            target_class="func_detail",
            auto_nodraw_hidden=False,
        ),
        brush_entity_id=trig_rec.brush_entity_id,
    )
    trig_b = replace(
        make_box_brush(
            "s4_trig_b",
            (-288.0, -448.0, 0.0),
            (-160.0, -320.0, 128.0),
            material="TOOLS/TOOLSTRIGGER",
            target_class="func_detail",
            auto_nodraw_hidden=False,
        ),
        brush_entity_id=trig_rec.brush_entity_id,
    )
    door_rec = BrushEntityRecord(
        brush_entity_id="be_audit_door",
        classname="func_door",
        properties=(
            ("targetname", "audit_hangar_door"),
            ("movedir", "0 0 90"),
            ("speed", "100"),
            ("wait", "4"),
        ),
        connections=(("OnOpen", "gate_relay,Trigger,,0.25,-1"),),
    )
    door_brush = replace(
        make_box_brush(
            "s4_door_leaf",
            (192.0, 64.0, 0.0),
            (320.0, 88.0, 144.0),
            material=STOCK_CONCRETE_C,
            target_class="func_detail",
            auto_nodraw_hidden=False,
        ),
        brush_entity_id=door_rec.brush_entity_id,
    )

    all_brushes = (
        *hollow_res.brushes,
        *open_res.brushes,
        wrapped,
        *thaw_gate_res.brushes,
        trig_a,
        trig_b,
        door_brush,
    )

    # 3f) Placed scaled .mprefab (1.25x) + scaled direct PBR .glb (1.15x) + scaled VPK stock props (1.35x & 1.50x)
    wall_def = wall_bundle.definition
    glb_def = glb_bundle.definition
    mp_wall_inst = VmfMprefabInstance.from_definition(
        "mp_s4_wall",
        wall_def,
        (-128.0, 576.0, 0.0),
        yaw_degrees=0.0,
        scale=1.25,
    )
    mp_glb_inst = VmfMprefabInstance.from_definition(
        "mp_s4_glb",
        glb_def,
        (256.0, 576.0, 0.0),
        yaw_degrees=30.0,
        scale=1.15,
    )

    overlay = replace(
        be.overlay,
        convex_brushes=all_brushes,
        brush_entities=(trig_rec, door_rec),
    )
    overlay = overlay.with_entity_scale(40, 1.35).with_entity_scale(41, 1.50)
    overlay = upsert_vmf_mprefab(overlay, mp_wall_inst)
    overlay = upsert_vmf_mprefab(overlay, mp_glb_inst)

    # 4) Stage & execute full Wine pipeline: VBSP -> VVIS -fast -> VRAD -hdr -> pack_custom_assets (0 deploy!)
    svc = ExportAndCompileService()
    prep = svc.prepare_vmf_scene_compile(
        VmfSceneCompilePrepRequest(
            scene_name="emp_stage4_audit",
            source_vmf_path=base_vmf_path,
            overlay=overlay,
            compiler_executable=vbsp_exe,
            game_dir=game_dir,
            compile_profile=CompileProfile.QUICK_HDR,
            staging_base_dir=tmp_path / "stage_full",
            configured_launcher=launcher.launcher,
            host_platform=current_host_platform(),
        )
    )
    assert prep.success is True and prep.job is not None, f"prepare_vmf_scene_compile failed: {prep}"
    assert prep.job.lighting_request is not None, "Expected VVIS + VRAD lighting stage for QUICK_HDR"
    assert prep.job.pak_request is not None, "Expected PakRequest for QUICK_HDR"

    # Enforce strict leak rejection AND deploy_config=None (0 writes in empires/)
    job = replace(
        prep.job,
        vbsp_request=replace(prep.job.vbsp_request, reject_leaks=True),
        deploy_config=None,
    )

    # Spy wrappers that invoke the 100% REAL compilers while capturing individual stage return codes
    stage_rcs: dict[str, int | None] = {}
    stage_logs: dict[str, str] = {}

    class _RecordingVBSP(VBSPCompileService):
        def compile(self, request, **kwargs):
            res = super().compile(request, **kwargs)
            stage_rcs["vbsp"] = res.return_code
            stage_logs["vbsp"] = f"{res.stdout}\n{res.stderr}"
            return res

    class _RecordingLighting(LightingCompileService):
        def compile(self, request, **kwargs):
            res = super().compile(request, **kwargs)
            for st in res.stages:
                stage_rcs[st.stage.value] = st.return_code
                stage_logs[st.stage.value] = f"{st.stdout}\n{st.stderr}"
            return res

    executed = svc.execute_compile_job(
        job,
        vbsp_service=_RecordingVBSP(),
        lighting_service=_RecordingLighting(),
    )
    comp = executed.compile_result
    assert comp.success is True, (
        f"Full compile pipeline failed at {comp.stage.value} (rc={comp.return_code}):\n"
        f"diagnostics={comp.diagnostics}\n{comp.stdout[-4000:]}\n{comp.stderr[-2000:]}"
    )

    # 4a) Assert ALL 3 compilers ran and exited with rc == 0!
    assert stage_rcs.get("vbsp") == 0, f"VBSP rc={stage_rcs.get('vbsp')}"
    assert stage_rcs.get("vvis") == 0, f"VVIS rc={stage_rcs.get('vvis')}"
    assert stage_rcs.get("vrad") == 0, f"VRAD rc={stage_rcs.get('vrad')}"
    assert executed.pak_result is not None and executed.pak_result.success is True

    bsp_path = comp.output_bsp_path
    assert bsp_path is not None and bsp_path.is_file()
    prt_path = bsp_path.with_suffix(".prt")
    lin_path = bsp_path.with_suffix(".lin")

    # 4b) Compiler log audit: 0 Leaks, 0 Bad surface extents, 0 degenerate/microbrush errors, valid .prt
    assert not lin_path.exists(), f"Leak pointfile generated: {lin_path}"
    assert prt_path.is_file() and prt_path.stat().st_size > 0, "Missing or empty .prt portal file"
    assert prt_path.read_text(encoding="utf-8", errors="replace").startswith("PRT1")

    combined_compiler_log = "\n".join(stage_logs[k] for k in ("vbsp", "vvis", "vrad")).lower()
    assert "*** leaked ***" not in combined_compiler_log, f"VBSP reported leak:\n{stage_logs['vbsp']}"
    assert "bad surface extents" not in combined_compiler_log, f"Bad surface extents in log:\n{stage_logs['vbsp']}"
    assert "degenerate" not in combined_compiler_log, f"Degenerate brush/face in log:\n{stage_logs['vbsp']}"
    assert "microbrush" not in combined_compiler_log, f"Microbrush error in log:\n{stage_logs['vbsp']}"
    assert "error loading" not in combined_compiler_log, f"Model/material error in log:\n{combined_compiler_log}"

    # 5) Binary .bsp & Pakfile Lump Audit
    bsp_report = measure_bsp(bsp_path)
    assert bsp_report.over_limit == (), f"BSP exceeded limit: {bsp_report.over_limit}"
    assert bsp_report.ok is True, f"BSP budget warnings: {bsp_report.warnings()}"

    bsp_ver, lump_lengths = read_bsp_lump_lengths(bsp_path)
    assert bsp_ver == 20
    assert int(lump_lengths[4]) > 0, "LUMP_VISIBILITY is empty (VVIS -fast did not write visdata)"
    assert int(lump_lengths[53]) > 0, "LUMP_LIGHTING_HDR is empty (VRAD -hdr did not write HDR lighting)"
    assert int(lump_lengths[40]) > 0, "LUMP_PAKFILE is empty"

    # Inspect pakfile + entity lump + static props using srctools BSP
    bsp_obj = BSP(bsp_path)
    pak = bsp_obj.pakfile
    assert pak is not None
    pak_names = sorted(n.replace("\\", "/").lstrip("/").lower() for n in pak.namelist() if not n.endswith("/"))

    # 5a) Baked .glb PBR VTFs + VMT + scaled .mdl/.phy packed
    glb_pak_vtfs = [n for n in pak_names if "audit_pbr_monolith" in n and n.endswith(".vtf")]
    glb_pak_vmts = [n for n in pak_names if "audit_pbr_monolith" in n and n.endswith(".vmt")]
    glb_pak_mdls = [n for n in pak_names if "audit_pbr_monolith" in n and n.endswith(".mdl")]
    glb_pak_phys = [n for n in pak_names if "audit_pbr_monolith" in n and n.endswith(".phy")]
    assert len(glb_pak_vtfs) >= 2, f"Missing baked .glb VTFs in pakfile: {pak_names}"
    assert len(glb_pak_vmts) >= 1, f"Missing baked .glb VMT in pakfile: {pak_names}"
    assert len(glb_pak_mdls) >= 1 and len(glb_pak_phys) >= 1, f"Missing scaled .glb MDL/PHY in pakfile: {pak_names}"

    # 5b) Scaled .mprefab .mdl/.phy packed
    wall_stem_key = wall_def.asset_id.lower()[:12]
    wall_pak_mdls = [n for n in pak_names if n.startswith("models/mapire_scaled/") and wall_stem_key[:8] in n and n.endswith(".mdl")]
    if not wall_pak_mdls:
        # Fallback: hashed short scaled path under models/mapire_scaled/
        wall_pak_mdls = [n for n in pak_names if n.startswith("models/mapire_scaled/") and n.endswith(".mdl")]
    # We placed 4 scaled models (mprefab 1.25x, glb 1.15x, stock rock 1.35x, stock foliage 1.50x):
    scaled_mdls = [n for n in pak_names if n.startswith("models/mapire_scaled/") and n.endswith(".mdl")]
    scaled_phys = [n for n in pak_names if n.startswith("models/mapire_scaled/") and n.endswith(".phy")]
    assert len(scaled_mdls) >= 4, f"Expected >=4 scaled .mdl files in pakfile (mprefab+glb+rock+bush), got {scaled_mdls}"
    # 3 solid scaled models (mprefab, glb, rock) have .phy; nonsolid foliage has NO .phy!
    assert len(scaled_phys) == 3, f"Expected exactly 3 scaled .phy files (mprefab+glb+rock, 0 for foliage), got {scaled_phys}"

    # 5c) ZERO duplicated official VPK textures in LUMP_PAKFILE
    official_vpk_mats = _collect_official_vpk_material_paths(game_dir)
    assert len(official_vpk_mats) > 1000
    duplicated_vpk = [
        n for n in pak_names
        if n.startswith("materials/")
        and not n.startswith("materials/maps/")
        and n in official_vpk_mats
    ]
    assert duplicated_vpk == [], f"Duplicated official VPK textures packed into BSP: {duplicated_vpk}"

    # 5d) Hard Source Engine Rules in BSP entity lump: env_fog_controller & sky_camera
    bsp_ents = list(bsp_obj.ents.entities)
    fog_ents = [e for e in bsp_ents if e["classname"].lower() == "env_fog_controller"]
    sky_ents = [e for e in bsp_ents if e["classname"].lower() == "sky_camera"]
    assert len(fog_ents) == 1
    assert len(sky_ents) == 1
    fog_ent = fog_ents[0]
    sky_ent = sky_ents[0]
    assert fog_ent["fogenable"] == "1"
    assert (int(fog_ent["spawnflags"]) & 1) == 1
    assert int(float(fog_ent["farz"])) >= 49152
    assert sky_ent["fogstart"] == fog_ent["fogstart"]
    assert sky_ent["fogend"] == fog_ent["fogend"]

    # 5e) ZERO writes inside empires/ directory!
    empires_after = _snapshot_tree(game_dir)
    created_in_empires = sorted(set(empires_after) - set(empires_before))
    deleted_in_empires = sorted(set(empires_before) - set(empires_after))
    modified_in_empires = sorted(
        k for k in (set(empires_before) & set(empires_after)) if empires_before[k] != empires_after[k]
    )
    assert created_in_empires == [], f"Files created inside empires/: {created_in_empires}"
    assert deleted_in_empires == [], f"Files deleted inside empires/: {deleted_in_empires}"
    assert modified_in_empires == [], f"Files modified inside empires/: {modified_in_empires}"

    # 6) BSP Decompiler Roundtrip via decompile_bsp_to_vmf + VmfSceneIoService.import_bsp_scene
    decompiled_vmf_path = tmp_path / "roundtrip_decompiled.vmf"
    decomp = decompile_bsp_to_vmf(
        bsp_path,
        output_vmf_path=decompiled_vmf_path,
        options=BspDecompileOptions(extract_pakfile_assets=True),
    )
    assert decomp.output_vmf_path.is_file()
    assert decomp.stats.world_brushes > 0
    assert decomp.stats.entity_brushes >= 3  # 2 trigger solids + 1 door solid
    assert decomp.stats.static_props >= 4  # scaled mprefab + scaled glb + scaled rock + scaled bush
    assert decomp.stats.pakfile_assets_extracted > 0
    assert decomp.extracted_assets_dir is not None and decomp.extracted_assets_dir.is_dir()

    # Verify extracted pakfile assets on disk
    extracted_rel = sorted(
        str(p.relative_to(decomp.extracted_assets_dir)).replace("\\", "/").lower()
        for p in decomp.extracted_assets_dir.rglob("*")
        if p.is_file()
    )
    assert any("audit_pbr_monolith" in p and p.endswith(".vtf") for p in extracted_rel)
    assert any("audit_pbr_monolith" in p and p.endswith(".vmt") for p in extracted_rel)
    assert len([p for p in extracted_rel if p.startswith("models/mapire_scaled/") and p.endswith(".mdl")]) >= 4

    # Parse decompiled VMF and verify entities, multi-solid trigger, func_door + I/O, fog & static props
    with c_numeric_locale():
        parsed_vmf = VMF.parse(decompiled_vmf_path)

    trig_ents = [e for e in parsed_vmf.by_class["trigger_multiple"] if e["targetname"] == "audit_zone_trig"]
    assert len(trig_ents) == 1
    assert len(trig_ents[0].solids) == 2, f"Expected 2-solid trigger_multiple after BSP decompile, got {len(trig_ents[0].solids)}"

    door_ents = [e for e in parsed_vmf.by_class["func_door"] if e["targetname"] == "audit_hangar_door"]
    assert len(door_ents) == 1
    assert len(door_ents[0].solids) == 1
    door_outputs = list(door_ents[0].outputs)
    assert any(
        o.output.lower() == "onopen" and o.target == "gate_relay" and o.input.lower() == "trigger"
        for o in door_outputs
    ), f"func_door OnOpen I/O connection lost in BSP roundtrip: {door_outputs}"

    decomp_fog = list(parsed_vmf.by_class["env_fog_controller"])
    assert len(decomp_fog) == 1
    assert int(float(decomp_fog[0]["farz"])) >= 49152
    assert decomp_fog[0]["fogenable"] == "1"
    assert (int(decomp_fog[0]["spawnflags"]) & 1) == 1

    decomp_sky = list(parsed_vmf.by_class["sky_camera"])
    assert len(decomp_sky) == 1
    assert decomp_sky[0]["fogstart"] == decomp_fog[0]["fogstart"]
    assert decomp_sky[0]["fogend"] == decomp_fog[0]["fogend"]

    decomp_props = list(parsed_vmf.by_class["prop_static"])
    assert len(decomp_props) >= 4
    decomp_models = {e["model"].replace("\\", "/").lower() for e in decomp_props}
    assert len([m for m in decomp_models if m.startswith("models/mapire_scaled/")]) >= 4
    bush_props = [e for e in decomp_props if "bigbush2a" in e["model"].lower()]
    assert len(bush_props) == 1
    assert bush_props[0]["disableselfshadowing"] == "1"
    assert bush_props[0]["ignorenormals"] == "1"
    assert bush_props[0]["solid"] == "0"

    # Also verify full VmfSceneIoService.import_bsp_scene loads the compiled BSP into a clean backend
    io_svc = VmfSceneIoService()
    imported = io_svc.import_bsp_scene(
        BspSceneImportRequest(
            bsp_path=bsp_path,
            output_vmf_path=tmp_path / "service_roundtrip.vmf",
            game_dir=game_dir,
            use_disk_cache=False,
            load_sidecar=False,
            build_preview_package=False,
            extract_pakfile_assets=True,
        )
    )
    assert imported.backend.base_data.stats.triangles > 0
    assert imported.backend.base_data.stats.entities >= 10
    assert imported.backend.base_data.stats.props >= 4
    assert imported.backend.base_data.stats.degenerate_faces_skipped == 0
    assert imported.backend.base_data.stats.micro_brushes_skipped == 0
    assert imported.analysis_report is not None
    assert _snapshot_tree(game_dir) == empires_before

    print(
        f"[STAGE4-COMPILE] VBSP/VVIS/VRAD rc=0/0/0 · BSP={bsp_path.stat().st_size:,} B · "
        f"HDR_light={int(lump_lengths[53]):,} B · VIS={int(lump_lengths[4]):,} B · "
        f"Pak={int(lump_lengths[40]):,} B ({len(pak_names)} files, 0 dup VPK) · "
        f"Decompile: {decomp.stats.world_brushes} world, {decomp.stats.detail_brushes} detail, "
        f"{decomp.stats.entity_brushes} ent brushes, {decomp.stats.static_props} props, "
        f"{decomp.stats.pakfile_assets_extracted} assets extracted · 0 writes in empires/"
    )
