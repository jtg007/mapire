"""End-to-end dual-backend & real Wine/StudioMDL test suite for Stage A `.mprefab` True Scaling.

Covers every requirement of Etappe 2A.4 (`docs/glb_import_and_true_scaling_spec.md`):
- Discrete `0.05`-grid quantization `[0.25, 4.00]`, strict validation, `scale == 1.0` zero-overhead fast-path.
- 100% byte-identical legacy save digests when `scale == 1.0` (both Procedural & VMF overlays).
- Content-addressed SHA-256 bake cache hit (`cache_hit=True`) & automatic invalidation on source mutation.
- `f64` Convexity guard rejecting concave, degenerate, open-mesh, and >32-hull collisions before StudioMDL
  and repairing inverted winding cleanly.
- Scale + yaw rotation BEFORE conservative 16-HU inward world VIS-blocker snap (0 protrusion, micro collapse).
- Proportional `Carve Cliff Pocket` (Procedural + VMF), embedded Empires zones, and build obstacles.
- Symmetry mirroring (`Fix Sym`, live mirror, VMF `BE <-> NF` counterpart swap) & Copy/Paste preserving `scale`.
- 3D picking (`build_non_entity_pick_index_3d` / `pick_mprefab_3d`), `VmfCollisionGhost`, and Walk/Drive
  playtest collision across all 14 Empires vehicles (`EMPIRES_VEHICLES`) in Procedural & VMF worlds.
- Studio UI `preview -> commit` (exact 1 Undo) and `Esc` / FocusOut -> `cancel_preview()` in Procedural & VMF.
- Coexistence of `0.75` & `1.35` variants of the same `.mprefab` in Export, Staging, `FAST_REGION_CORDON`,
  and BSP Pakfile (0 path collisions, 0 `uniformscale`, N-instance dedup, 0 writes into `empires/`).
- Live MCP & headless warm roundtrip (`place_or_hot_reload_mprefab`, `apply_scene_batch` with `scale` &
  `scale_mprefab` + `INVALID_MPREFAB_SCALE` ACID rollback, `get_live_context`, `get_scene_and_pockets`,
  and `"Copy Agent Scene Dossier"` with 0 main-thread disk I/O).
- Real End-to-End Wine + `studiomdl.exe` bake in `tmp_path` verifying `.mdl`/`.vvd`/`.dx90.vtx`/`.phy`
  artifacts, checksum/bounds/hull fidelity, and second-call cache hit.

Run under both backends:
  MAPIRE_BACKEND=native QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_mprefab_true_scaling.py -v
  MAPIRE_BACKEND=python QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_mprefab_true_scaling.py -v
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import struct
import zipfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication
import pytest

from core import (
    MPREFAB_BAKE_RECIPE_VERSION,
    MPREFAB_SCALE_DEFAULT,
    MPREFAB_SCALE_MAX,
    MPREFAB_SCALE_MIN,
    MPREFAB_SCALE_STEP,
    Base,
    Faction,
    HeightField,
    MprefabDefinition,
    MprefabInstance,
    MprefabVisBlocker,
    MprefabZone,
    Point2D,
    ProjectState,
    Resource,
    SymmetryMode,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    VmfMprefabInstance,
    deserialize_project,
    extract_vmf_mprefabs,
    inscribed_world_vis_aabb,
    is_identity_scale,
    quantize_mprefab_scale,
    resolve_mprefab_world_vis_blockers,
    scaled_mprefab_model_path,
    serialize_project,
    transform_mprefab_zone_to_world,
    upsert_vmf_mprefab,
    validate_mprefab_scale,
)
from core.mprefab_geometry import (
    collect_mprefab_build_obstacles,
    collect_mprefab_playtest_obbs,
    collect_vmf_mprefab_build_obstacles,
    collect_vmf_mprefab_playtest_obbs,
)
from core.playtest_sim import (
    EMPIRES_VEHICLES,
    INFANTRY_RADIUS_HU,
    PlaytestMode,
    PlaytestWorld,
    create_playtest_state,
)
from core.scene.overlay import VmfCordonBox, VmfOverlayDocument
from core.scene.vmf_balance_audit import VmfMirrorAxis
from core.scene.vmf_collision_ghost import evaluate_vmf_entity_placement_hull
from core.scene.vmf_mprefab import (
    build_vmf_mprefab_pocket_spec,
    place_vmf_mprefab_in_overlay,
)
from core.scene.vmf_non_entity_pick_index import build_non_entity_pick_index_3d
from core.scene.vmf_selection import VmfSelectionRef
from core.symmetry import SymmetryFixOptions, SymmetryStrategy, fix_symmetry
from core.terrain.prefab_pocket import build_prefab_pocket_stroke, pocket_spec_from_stroke
from source.compiler.launcher import (
    current_host_platform,
    find_studiomdl_executable,
    resolve_source_tool_launcher,
)
from source.compiler.pakfile import (
    BSP_IDENT,
    HEADER_LUMPS,
    HEADER_SIZE,
    LUMP_ENTITIES,
    LUMP_PAKFILE,
    PakRequest,
    pack_custom_assets,
)
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE, build_empires_starter_document
from source.export_and_compile_service import ExportAndCompileService, StarterCompilePrepRequest
from source.mprefab_bundle import find_asset_forge_dist_dir, load_mprefab_bundle, stage_isolated_compile_game_dir
from source.mprefab_scale_bake import (
    MprefabScaleBakeError,
    bake_scaled_mprefab,
    compute_bundle_source_sha256,
    get_mprefab_bake_status_registry,
    is_scaled_mprefab_cached,
    resolve_scaled_mprefab_variants_for_procedural,
    resolve_scaled_mprefab_variants_for_vmf,
)
from source.mprefab_scale_extract import (
    ExtractedCollisionGeometry,
    ExtractedVisualGeometry,
    scale_and_audit_mprefab_geometry,
)
from source.vmf.writer import VMFWriter
from source.vmf_scene.exporter import export_vmf_with_overlay
from source.vmf_scene.loader import load_vmf_scene
from tools.mapire_mcp import MapireMcpServer
from ui.main_window import MainWindow
from ui.mprefab_inline_editor import MprefabInlineEditor
from ui.mprefab_service import get_mprefab_bake_status
from ui.mprefab_viewport_bridge import build_mprefab_placed_render_3d, pick_mprefab_3d
from ui.procedural_selection_card import ProceduralSelectionCard
from ui.project_controller import ProjectController
from ui.scrub_slider import ScrubSlider
from ui.studio_controls import AxisScrubField
from ui.tools import Selection, SelectionKind
from ui.vmf_mprefab_card import VmfMprefabInspectorCard
from ui.vmf_selection_service import VmfSelectionService

FORGE_DIST_DIR = find_asset_forge_dist_dir()

_MINIMAL_VMF = """versioninfo
{
\t"editorversion" "400"
\t"editorbuild" "8419"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}
world
{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "sky_day01_05"
\tsolid
\t{
\t\t"id" "2"
\t\tside
\t\t{
\t\t\t"id" "1"
\t\t\t"plane" "(-1024 1024 0) (1024 1024 0) (1024 -1024 0)"
\t\t\t"material" "NATURE/DIRTFLOOR001A"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "2"
\t\t\t"plane" "(-1024 -1024 -64) (1024 -1024 -64) (1024 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "3"
\t\t\t"plane" "(-1024 1024 0) (-1024 -1024 0) (-1024 -1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "4"
\t\t\t"plane" "(1024 1024 -64) (1024 -1024 -64) (1024 -1024 0)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "5"
\t\t\t"plane" "(1024 1024 0) (-1024 1024 0) (-1024 1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "6"
\t\t\t"plane" "(-1024 -1024 0) (1024 -1024 0) (1024 -1024 -64)"
\t\t\t"material" "TOOLS/TOOLSNODRAW"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "16"
\t\t\t"smoothing_groups" "0"
\t\t}
\t}
}
"""


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _flat_state(
    *,
    defs: tuple[MprefabDefinition, ...] = (),
    insts: tuple[MprefabInstance, ...] = (),
    symmetry: SymmetryMode = SymmetryMode.POINT_180,
) -> tuple[ProjectState, TerrainResult]:
    grid = np.full((33, 33), 64.0, dtype=np.float32)
    hf = HeightField(grid, world_width_hu=8192.0, world_height_hu=8192.0)
    terrain = TerrainResult(
        heightfield=hf,
        style=TerrainStyle.HIGHLANDS,
        metadata=TerrainMetadata(min_height_hu=64.0, max_height_hu=64.0),
    )
    state = ProjectState(
        map_name="emp_scale_test",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=42,
        be_base=Base(Faction.BE, -2400.0, 0.0, 64.0),
        nf_base=Base(Faction.NF, 2400.0, 0.0, 64.0),
        resources=(
            Resource("res_be_1", -1400.0, 800.0, radius_hu=512.0),
            Resource("res_nf_1", 1400.0, -800.0, radius_hu=512.0),
        ),
        symmetry_mode=symmetry,
        terrain_settings=TerrainSettings(style=TerrainStyle.HIGHLANDS),
        terrain_result=terrain,
        mprefab_definitions=defs,
        mprefab_instances=insts,
    )
    return state, terrain


def _unit_box_mesh(
    min_xyz: tuple[float, float, float] = (-64.0, -48.0, 0.0),
    max_xyz: tuple[float, float, float] = (64.0, 48.0, 96.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, y0, z0 = min_xyz
    x1, y1, z1 = max_xyz
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    # Outward CCW triangles for a closed convex AABB
    tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],  # -Z
            [4, 5, 6],
            [4, 6, 7],  # +Z
            [0, 1, 5],
            [0, 5, 4],  # -Y
            [2, 3, 7],
            [2, 7, 6],  # +Y
            [0, 4, 7],
            [0, 7, 3],  # -X
            [1, 2, 6],
            [1, 6, 5],  # +X
        ],
        dtype=np.int32,
    )
    norms = verts - verts.mean(axis=0, keepdims=True)
    norms /= np.linalg.norm(norms, axis=1, keepdims=True).clip(min=1e-6)
    return verts, norms.astype(np.float32), tris


def _make_valid_mdl_bundle_binaries(
    model_stem_posix: str,
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    *,
    checksum: int = 0x5A1E2026,
    include_phy: bool = True,
) -> dict[str, bytes]:
    """Synthesize structurally valid Source v48 `.mdl`, `.vvd`, `.dx90.vtx`, and `.phy` binaries."""

    # 1) Minimal v48 MDL header (408 bytes) with 1 texture, 1 cdmaterials, 1 bodypart/model/mesh
    bp_off_mdl = 512
    model_off_mdl = bp_off_mdl + 16
    mesh_off_mdl = model_off_mdl + 148
    mdl = bytearray(mesh_off_mdl + 116)
    mdl[0:4] = b"IDST"
    struct.pack_into("<i", mdl, 4, 48)
    struct.pack_into("<i", mdl, 8, checksum)
    name_bytes = f"{model_stem_posix}.mdl".encode("ascii")[:63]
    mdl[12 : 12 + len(name_bytes)] = name_bytes
    struct.pack_into("<i", mdl, 76, len(mdl))
    # hull_min (104), hull_max (116)
    struct.pack_into("<3f", mdl, 104, *bmin)
    struct.pack_into("<3f", mdl, 116, *bmax)
    # view_bbmin (128), view_bbmax (140)
    struct.pack_into("<3f", mdl, 128, *bmin)
    struct.pack_into("<3f", mdl, 140, *bmax)
    # flags (152)
    struct.pack_into("<i", mdl, 152, 0x10)
    # numtextures=1 at 204, textureindex=416 at 208
    struct.pack_into("<2i", mdl, 204, 1, 416)
    # numcdtextures=1 at 212, cdtextureindex=480 at 216
    struct.pack_into("<2i", mdl, 212, 1, 480)
    # numskinref=1, numskinfamilies=1, skinindex=488 at 220..228
    struct.pack_into("<3i", mdl, 220, 1, 1, 488)
    # numbodyparts=1 at 232, bodypartindex=512 at 236
    struct.pack_into("<2i", mdl, 232, 1, bp_off_mdl)
    # mstudiotexture_t at 416 (64 bytes): sznameindex relative to 416 -> 492 - 416 = 76
    struct.pack_into("<i", mdl, 416, 492 - 416)
    # cdtexture offset at 480 -> points to 500
    struct.pack_into("<i", mdl, 480, 500)
    # skin table at 488: short 0
    struct.pack_into("<h", mdl, 488, 0)
    mdl[492:499] = b"testmat"
    mdl[500:509] = b"models/t/"
    # mstudiobodyparts_t at 512 (16B): sznameindex, nummodels=1, base=1, modelindex=16
    struct.pack_into("<4i", mdl, bp_off_mdl, 0, 1, 1, model_off_mdl - bp_off_mdl)
    # mstudiomodel_t at model_off_mdl (148B): nummeshes=1, meshindex=148, numvertices=8, vertexindex=0 at +72
    struct.pack_into("<4i", mdl, model_off_mdl + 72, 1, mesh_off_mdl - model_off_mdl, 8, 0)
    # mstudiomesh_t at mesh_off_mdl (116B): material=0, modelindex=0, numvertices=8, vertexoffset=0
    struct.pack_into("<4i", mdl, mesh_off_mdl, 0, 0, 8, 0)

    # 2) Minimal v4 VVD with 8 box corners
    verts_f64, norms_f32, tris = _unit_box_mesh(bmin, bmax)
    vvd_hdr = bytearray(64)
    vvd_hdr[0:4] = b"IDSV"
    struct.pack_into("<2i", vvd_hdr, 4, 4, checksum)
    struct.pack_into("<i", vvd_hdr, 12, 1)  # numLODs
    struct.pack_into("<i", vvd_hdr, 16, verts_f64.shape[0])  # numLODVertexes[0]
    struct.pack_into("<3i", vvd_hdr, 48, 0, 64, 64)
    vvd_verts = bytearray()
    for i in range(verts_f64.shape[0]):
        # 16B bone weights + 12B pos + 12B norm + 8B uv = 48B
        vvd_verts.extend(struct.pack("<3f3BB", 1.0, 0.0, 0.0, 0, 0, 0, 1))
        vvd_verts.extend(struct.pack("<3f", float(verts_f64[i, 0]), float(verts_f64[i, 1]), float(verts_f64[i, 2])))
        vvd_verts.extend(struct.pack("<3f", float(norms_f32[i, 0]), float(norms_f32[i, 1]), float(norms_f32[i, 2])))
        vvd_verts.extend(struct.pack("<2f", 0.25, 0.75))
    vvd = bytes(vvd_hdr) + bytes(vvd_verts)

    # 3) Minimal v7 DX90 VTX (checkSum at byte offset 16!)
    # FileHeader (36B) -> BodyPart (8B) -> Model (8B) -> ModelLOD (12B) -> Mesh (9B) -> StripGroup (25B) -> Strip (27B)
    # Build complete valid VTX with 12 triangles = 36 indices
    vtx = bytearray()
    # Reserve offsets
    bp_off = 36
    mod_off = bp_off + 8
    lod_off = mod_off + 8
    mesh_off = lod_off + 12
    sg_off = mesh_off + 9
    vert_off = sg_off + 25
    idx_off = vert_off + verts_f64.shape[0] * 9
    strip_off = idx_off + tris.size * 2

    # FileHeader_t (36B): version(0)=7, vertCacheSize(4)=0, maxBonesPerStrip(8)=0, maxBonesPerTri(10)=0,
    # maxBonesPerVert(12)=3, checkSum(16), numLODs(20)=1, matReplaceOff(24)=0, numBodyParts(28)=1, bpOff(32)=36
    vtx.extend(struct.pack("<iihhiiiiii", 7, 0, 0, 0, 3, checksum, 1, 0, 1, bp_off))
    # BodyPartHeader_t (8B): numModels=1, modelOffset=8
    vtx.extend(struct.pack("<2i", 1, mod_off - bp_off))
    # ModelHeader_t (8B): numLODs=1, lodOffset=8
    vtx.extend(struct.pack("<2i", 1, lod_off - mod_off))
    # ModelLODHeader_t (12B): numMeshes=1, meshOffset=12, switchPoint=0.0
    vtx.extend(struct.pack("<2if", 1, mesh_off - lod_off, 0.0))
    # MeshHeader_t (9B): numStripGroups=1, stripGroupHeaderOffset=9, flags=0
    vtx.extend(struct.pack("<2iB", 1, sg_off - mesh_off, 0))
    # StripGroupHeader_t (25B): numVerts, vertOff, numIndices, idxOff, numStrips, stripOff, flags
    vtx.extend(
        struct.pack(
            "<6iB",
            verts_f64.shape[0],
            vert_off - sg_off,
            tris.size,
            idx_off - sg_off,
            1,
            strip_off - sg_off,
            0,
        )
    )
    # Vertex_t (9B each): boneWeightIndex[3], numBones, origMeshVertID(H), boneID[3]
    for i in range(verts_f64.shape[0]):
        vtx.extend(struct.pack("<4BH3B", 0, 0, 0, 1, i, 0, 0, 0))
    # Indices (H each)
    for vi in tris.reshape(-1):
        vtx.extend(struct.pack("<H", int(vi)))
    # StripHeader_t (27B): numIndices, idxOff, numVerts, vertOff, numBones(h), flags(B), numBoneStateChanges, boneStateOff
    vtx.extend(struct.pack("<4ihB2i", tris.size, 0, verts_f64.shape[0], 0, 1, 1, 0, 0))

    files: dict[str, bytes] = {
        f"{model_stem_posix}.mdl": bytes(mdl),
        f"{model_stem_posix}.vvd": vvd,
        f"{model_stem_posix}.dx90.vtx": bytes(vtx),
    }

    if include_phy:
        # Build minimal valid VPHY + 1 IVPS compact ledge box matching bmin..bmax
        # HL = (ivp_x, ivp_z, -ivp_y) / 0.0254 -> ivp = (hl_x * 0.0254, -hl_z * 0.0254, hl_y * 0.0254)
        inv = 0.0254
        ivp_verts = np.stack(
            [verts_f64[:, 0] * inv, -verts_f64[:, 2] * inv, verts_f64[:, 1] * inv],
            axis=1,
        ).astype(np.float32)
        # Compact surface (48B) + ledgetree root node (32B) + compact ledge (16B) + 12 triangles (192B) + 8 verts (128B)
        # Compact surface starts at cs_off = 32 (relative to solid start after 4B solid_size -> pos+32, cs starts at +28 inside solid)
        # Look at parse_phy_convex_hulls layout:
        # phy_header (16B): size=16, id=0, solidCount=1, checkSum
        # solid_size (4B) at off 16
        # compactsurfaceheader_t (28B): vphysicsID="VPHY" (4B) + version(2B) + modelType(2B) + surfaceSize(4B) + dragAxisAreas(12B) + axisMapSize(4B)
        # IVP_Compact_Surface (48B) at off 16+4+28 = 48 (actually pos=16 -> cs_off=pos+32=48!):
        #   mass_center(12) + rotation_inertia(12) + upper_limit_radius(4) + bitfield(4) + offset_ledgetree_root(4) + dummy(8) + "IVPS"(4)
        # Ledgetree node at cs_off + 48 (offset_ledgetree_root = 48):
        #   offset_right_node=0, offset_compact_ledge=32, center(12), radius(4), box_sizes(3), free_0(1)
        # Compact ledge at node_off + 32:
        #   c_point_offset (from ledge start to points = 16 + 12*16 = 208), userdata(4), magic_v_n(4: b'IVP\0' or 0), n_triangles(2) at +12, for_future(2)
        # Triangles (12 * 16B): each tri = 4B header + 3 * (H start_point_index + h opposite_index)
        # Points (8 * 16B): 4 floats each (x, y, z, pad)
        tri_bytes = bytearray()
        for t in tris:
            tri_bytes.extend(struct.pack("<I", 0))
            for vi in t:
                tri_bytes.extend(struct.pack("<Hh", int(vi), 0))
        pts_bytes = bytearray()
        for p in ivp_verts:
            pts_bytes.extend(struct.pack("<4f", float(p[0]), float(p[1]), float(p[2]), 0.0))

        ledge_off_rel_node = 28
        c_point_offset = 16 + len(tri_bytes)
        ledge_bytes = struct.pack("<iiiHH", c_point_offset, 0, 0, int(tris.shape[0]), 0) + bytes(tri_bytes) + bytes(pts_bytes)
        node_bytes = struct.pack("<ii3ff4B", 0, ledge_off_rel_node, 0.0, 0.0, 0.0, 10.0, 1, 1, 1, 0)
        cs_bytes = struct.pack("<3f3ffii8s4s", 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 10.0, 0, 48, b"\x00" * 8, b"IVPS")
        surf_body = cs_bytes + node_bytes + ledge_bytes
        surf_hdr = struct.pack("<4sHHi3fi", b"VPHY", 0x0100, 0, len(surf_body), 1.0, 1.0, 1.0, 0)
        solid_payload = surf_hdr + surf_body
        kv_text = b'solid {\n"index" "0"\n"surfaceprop" "concrete"\n}\n\x00'
        phy = (
            struct.pack("<4i", 16, 0, 1, checksum)
            + struct.pack("<i", len(solid_payload))
            + solid_payload
            + kv_text
        )
        files[f"{model_stem_posix}.phy"] = phy

    return files


def _build_synthetic_mprefab_archive(
    out_path: Path,
    *,
    asset_id: str = "test_scaled_bunker",
    bmin: tuple[float, float, float] = (-96.0, -64.0, 0.0),
    bmax: tuple[float, float, float] = (96.0, 64.0, 128.0),
    extra_manifest_note: str = "",
) -> Path:
    """Create a real, self-contained `.mprefab` zip archive with valid MDL/VVD/VTX/PHY binaries."""

    model_stem = f"models/mapire_custom/{asset_id}/{asset_id}"
    bins = _make_valid_mdl_bundle_binaries(model_stem, bmin, bmax, checksum=0x11223344)
    manifest = {
        "schema_version": 1,
        "asset_id": asset_id,
        "kind": "prefab",
        "model_path": f"{model_stem}.mdl",
        "bounds_hu": {"min": list(bmin), "max": list(bmax)},
        "collision_solid_count": 1,
        "vis_blockers": [
            {
                "name": "core_wall",
                "aabb": {
                    "min": [bmin[0] + 8.0, bmin[1] + 8.0, bmin[2]],
                    "max": [bmax[0] - 8.0, bmax[1] - 8.0, bmax[2] - 8.0],
                },
                "material": "TOOLS/TOOLSNODRAW",
            }
        ],
        "zones": [
            {
                "name": "comm_block",
                "zone_type": "comm_restrict",
                "aabb": {
                    "min": [bmin[0], bmin[1], bmin[2]],
                    "max": [bmax[0], bmax[1], bmax[2]],
                },
            }
        ],
        "pak_files": sorted(bins.keys()),
        "note": extra_manifest_note,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, sort_keys=True))
        for rel, data in sorted(bins.items()):
            zf.writestr(f"game/{rel}", data)
    return out_path


def _make_mock_compile_runner(call_log: list[tuple[str, float]]):
    """Return a deterministic offline `compile_runner` producing valid binaries from `ScaledMprefabGeometry`."""

    def _runner(qc_modelname: str, variant_id: str, geom: object) -> dict[str, bytes]:
        sc = float(getattr(geom, "scale"))
        call_log.append((qc_modelname, sc))
        verts = getattr(geom, "visual_vertices_f32")
        bmin = tuple(float(v) for v in verts.min(axis=0))
        bmax = tuple(float(v) for v in verts.max(axis=0))
        stem = f"models/{qc_modelname[:-4]}" if qc_modelname.endswith(".mdl") else f"models/{qc_modelname}"
        chk = int.from_bytes(hashlib.sha256(variant_id.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF
        return _make_valid_mdl_bundle_binaries(
            stem,
            bmin,  # type: ignore[arg-type]
            bmax,  # type: ignore[arg-type]
            checksum=chk,
            include_phy=getattr(geom, "collision_vertices_f32", None) is not None,
        )

    return _runner


def _make_minimal_bsp(path: Path, entities_text: str = '{\n"classname" "worldspawn"\n}\n') -> Path:
    ent_bytes = entities_text.encode("latin-1") + b"\x00"
    lumps = bytearray(HEADER_LUMPS * 16)
    struct.pack_into("<iiii", lumps, LUMP_ENTITIES * 16, HEADER_SIZE, len(ent_bytes), 0, 0)
    header = struct.pack("<4si", BSP_IDENT, 20) + bytes(lumps) + struct.pack("<i", 1)
    path.write_bytes(header + ent_bytes)
    return path


# ---------------------------------------------------------------------- 1. Quantization & Bounds


def test_scale_grid_quantization_bounds_and_identity_fast_path() -> None:
    assert MPREFAB_SCALE_MIN == pytest.approx(0.25)
    assert MPREFAB_SCALE_MAX == pytest.approx(4.00)
    assert MPREFAB_SCALE_STEP == pytest.approx(0.05)
    assert MPREFAB_SCALE_DEFAULT == pytest.approx(1.00)

    assert quantize_mprefab_scale(1.0) == 1.0
    assert quantize_mprefab_scale(0.74) == 0.75
    assert quantize_mprefab_scale(1.326) == 1.35
    assert quantize_mprefab_scale(0.01) == 0.25
    assert quantize_mprefab_scale(9.99) == 4.00

    assert is_identity_scale(1.0)
    assert is_identity_scale(1.0000001)
    assert not is_identity_scale(0.95)
    assert not is_identity_scale(1.05)

    assert validate_mprefab_scale(0.75, strict_grid=True) == 0.75
    assert validate_mprefab_scale(1.35, strict_grid=True) == 1.35
    with pytest.raises(ValueError):
        validate_mprefab_scale(1.13, strict_grid=True)
    with pytest.raises(ValueError):
        validate_mprefab_scale(0.10, strict_grid=True)
    with pytest.raises(ValueError):
        validate_mprefab_scale(4.50, strict_grid=True)

    # studiohdr_t.name[64] limit check even on very long asset_ids
    long_path = scaled_mprefab_model_path("super_extremely_long_alpine_fortress_bunker_asset_name_01", 1.35, "a1b2c3d4e5f60718")
    assert long_path.startswith("models/")
    assert long_path.endswith(".mdl")
    assert len(long_path) <= 63


# ---------------------------------------------------------------------- 2. Backward-Compatible Save Digest


def test_legacy_save_digest_unchanged_at_scale_one_and_roundtrip_scaled() -> None:
    defn = MprefabDefinition(
        asset_id="arch_bunker_demo",
        model_path="models/mapire_custom/arch_bunker_demo/arch_bunker_demo.mdl",
        bundle_path="",
        bounds_min_hu=(-96.0, -64.0, 0.0),
        bounds_max_hu=(96.0, 64.0, 128.0),
    )
    inst_1x = MprefabInstance("mp_1", "arch_bunker_demo", 128.0, -256.0, yaw_degrees=45.0, scale=1.0)
    assert "scale" not in inst_1x.to_dict()

    state_1x, _ = _flat_state(defs=(defn,), insts=(inst_1x,))
    raw_1x = serialize_project(state_1x)
    parsed = json.loads(raw_1x)
    assert "scale" not in parsed["mprefab_instances"][0]
    # Re-serializing after stripping any hypothetical scale key must yield bit-exact SHA-256
    digest_1x = hashlib.sha256(raw_1x.encode("utf-8")).hexdigest()
    restored_1x = deserialize_project(raw_1x)
    assert restored_1x.mprefab_instances[0].scale == 1.0
    assert hashlib.sha256(serialize_project(restored_1x).encode("utf-8")).hexdigest() == digest_1x

    # Scaled procedural instance persists & roundtrips
    inst_scaled = MprefabInstance("mp_2", "arch_bunker_demo", 512.0, 256.0, yaw_degrees=90.0, scale=1.35)
    assert inst_scaled.to_dict()["scale"] == 1.35
    state_sc, _ = _flat_state(defs=(defn,), insts=(inst_1x, inst_scaled))
    restored_sc = deserialize_project(serialize_project(state_sc))
    assert restored_sc.mprefab_instances[0].scale == 1.0
    assert restored_sc.mprefab_instances[1].scale == 1.35

    # VMF overlay JSON omits scale at 1.0 and preserves exact digest
    vmp_1x = VmfMprefabInstance.from_definition("vmp_1", defn, (100.0, 200.0, 0.0), yaw_degrees=30.0, scale=1.0)
    assert "scale" not in vmp_1x.to_prefab_dict()
    doc_1x = upsert_vmf_mprefab(VmfOverlayDocument(source_vmf="test.vmf", source_vmf_sha256="0" * 64), vmp_1x)
    json_1x = json.dumps(doc_1x.to_dict(), sort_keys=True)
    assert '"scale"' not in json_1x
    assert json.dumps(VmfOverlayDocument.from_dict(json.loads(json_1x)).to_dict(), sort_keys=True) == json_1x

    vmp_sc = VmfMprefabInstance.from_definition("vmp_2", defn, (-100.0, 200.0, 0.0), yaw_degrees=30.0, scale=0.75)
    assert vmp_sc.to_prefab_dict()["scale"] == 0.75
    doc_sc = upsert_vmf_mprefab(doc_1x, vmp_sc)
    loaded_sc = extract_vmf_mprefabs(VmfOverlayDocument.from_dict(doc_sc.to_dict()))
    assert [round(m.scale, 2) for m in loaded_sc] == [1.0, 0.75]


# ---------------------------------------------------------------------- 3. SHA-256 Cache Hit & Source Invalidation


def test_sha256_bake_cache_hit_and_source_invalidation(tmp_path: Path) -> None:
    bundle = _build_synthetic_mprefab_archive(tmp_path / "bunker.mprefab", extra_manifest_note="v1")
    cache_root = tmp_path / "baked_cache"
    calls: list[tuple[str, float]] = []
    runner = _make_mock_compile_runner(calls)

    # Initially unbaked
    assert not is_scaled_mprefab_cached(bundle, 0.75, cache_root=cache_root)

    # First bake -> cache miss, runs compiler once
    res1 = bake_scaled_mprefab(bundle, 0.75, cache_root=cache_root, compile_runner=runner)
    assert not res1.cache_hit
    assert len(calls) == 1
    assert res1.hull_count == 1
    assert res1.bounds_min_hu == pytest.approx((-72.0, -48.0, 0.0), abs=0.25)
    assert res1.bounds_max_hu == pytest.approx((72.0, 48.0, 96.0), abs=0.25)
    assert get_mprefab_bake_status(bundle, 0.75) == "cached"
    assert is_scaled_mprefab_cached(bundle, 0.75, cache_root=cache_root)

    # Second call -> cache hit, compiler NOT invoked
    res2 = bake_scaled_mprefab(bundle, 0.75, cache_root=cache_root, compile_runner=runner)
    assert res2.cache_hit
    assert len(calls) == 1
    assert res2.cache_key == res1.cache_key
    assert res2.model_path == res1.model_path
    assert res2.checksum == res1.checksum

    # Mutate source `.mprefab` archive -> SHA-256 changes -> automatic cache invalidation!
    sha_before = compute_bundle_source_sha256(bundle)
    _build_synthetic_mprefab_archive(bundle, extra_manifest_note="v2-modified-source")
    sha_after = compute_bundle_source_sha256(bundle)
    assert sha_after != sha_before

    res3 = bake_scaled_mprefab(bundle, 0.75, cache_root=cache_root, compile_runner=runner)
    assert not res3.cache_hit
    assert len(calls) == 2
    assert res3.cache_key != res1.cache_key
    assert MPREFAB_BAKE_RECIPE_VERSION >= 1


# ---------------------------------------------------------------------- 4. f64 Convexity Guard


def test_f64_convexity_guard_rejects_defective_hulls_and_repairs_winding() -> None:
    verts, norms, tris = _unit_box_mesh((-48.0, -48.0, 0.0), (48.0, 48.0, 96.0))
    uvs = np.zeros((verts.shape[0], 2), dtype=np.float32)
    vis = ExtractedVisualGeometry(
        vertices_f32=verts.astype(np.float32),
        normals_f32=norms,
        uvs_f32=uvs,
        submeshes=(("testmat", tris),),
        cd_materials=("models/test/",),
        skin_families=(("testmat",),),
    )

    # a) Valid convex box -> passes cleanly & scales accurately
    col_ok = ExtractedCollisionGeometry(verts, tris, (0, len(tris)), surfaceprop="concrete", concave=False)
    scaled_ok = scale_and_audit_mprefab_geometry(vis, col_ok, 1.50)
    assert scaled_ok.collision_audit is not None and scaled_ok.collision_audit.valid_for_vphysics
    assert scaled_ok.visual_vertices_f32.max(axis=0) == pytest.approx([72.0, 72.0, 144.0], abs=1e-3)

    # b) Inverted winding (inside-out cube) -> repaired cleanly
    inv_tris = tris[:, [0, 2, 1]].copy()
    col_inv = ExtractedCollisionGeometry(verts, inv_tris, (0, len(inv_tris)), surfaceprop="concrete")
    scaled_inv = scale_and_audit_mprefab_geometry(vis, col_inv, 0.75)
    assert scaled_inv.collision_audit is not None and scaled_inv.collision_audit.valid_for_vphysics

    # c) Open mesh (missing 1 face) -> rejected BEFORE StudioMDL
    col_open = ExtractedCollisionGeometry(verts, tris[:-2], (0, len(tris) - 2))
    with pytest.raises(MprefabScaleBakeError, match="open-mesh"):
        scale_and_audit_mprefab_geometry(vis, col_open, 1.25)

    # d) Zero-volume flattened degenerate hull -> rejected BEFORE StudioMDL
    flat_verts = verts.copy()
    flat_verts[:, 2] = 0.0
    col_zero = ExtractedCollisionGeometry(flat_verts, tris, (0, len(tris)))
    with pytest.raises(MprefabScaleBakeError, match="zero-volume"):
        scale_and_audit_mprefab_geometry(vis, col_zero, 1.25)

    # e) Concave mesh (dent top center inward) -> rejected BEFORE StudioMDL
    # Build a closed prism with a 2D concave L-profile extruded from z=0 to z=64
    poly = np.array(
        [[0.0, 0.0], [64.0, 0.0], [64.0, 32.0], [32.0, 32.0], [32.0, 64.0], [0.0, 64.0]],
        dtype=np.float64,
    )
    n = len(poly)
    l_verts = np.vstack([np.column_stack([poly, np.zeros(n)]), np.column_stack([poly, np.full(n, 64.0)])])
    l_tris_list: list[list[int]] = [
        # Bottom (-Z, CW from above -> CCW from below)
        [0, 2, 1],
        [0, 3, 2],
        [0, 4, 3],
        [0, 5, 4],
        # Top (+Z, CCW from above)
        [n + 0, n + 1, n + 2],
        [n + 0, n + 2, n + 3],
        [n + 0, n + 3, n + 4],
        [n + 0, n + 4, n + 5],
    ]
    for i in range(n):
        j = (i + 1) % n
        l_tris_list.append([i, j, n + j])
        l_tris_list.append([i, n + j, n + i])
    l_tris = np.array(l_tris_list, dtype=np.int32)
    col_concave = ExtractedCollisionGeometry(l_verts, l_tris, (0, len(l_tris)))
    with pytest.raises(MprefabScaleBakeError, match="concave"):
        scale_and_audit_mprefab_geometry(vis, col_concave, 1.25)

    # f) > 32 VPhysics hulls -> rejected BEFORE StudioMDL
    many_v = []
    many_t = []
    offsets = [0]
    for h_idx in range(33):
        v_h, _, t_h = _unit_box_mesh((h_idx * 32.0, 0.0, 0.0), (h_idx * 32.0 + 16.0, 16.0, 16.0))
        base_v = h_idx * v_h.shape[0]
        many_v.append(v_h)
        many_t.append(t_h + base_v)
        offsets.append(offsets[-1] + t_h.shape[0])
    col_33 = ExtractedCollisionGeometry(np.vstack(many_v), np.vstack(many_t), tuple(offsets), concave=True)
    with pytest.raises(MprefabScaleBakeError, match="VPhysics limit"):
        scale_and_audit_mprefab_geometry(vis, col_33, 1.05)


# ---------------------------------------------------------------------- 5. 16-HU Inward VIS-Blocker Snap


def test_scaled_vis_blockers_16hu_inward_snap_never_protrudes() -> None:
    blocker = MprefabVisBlocker("core", (-80.0, -48.0, 0.0), (80.0, 48.0, 112.0))
    origin = (133.0, -77.0, 19.0)

    for sc in (0.55, 0.75, 1.00, 1.35, 2.15):
        for yaw in (0.0, 37.0, 90.0, 143.0):
            snapped = inscribed_world_vis_aabb(blocker.min_hu, blocker.max_hu, origin, yaw, grid_hu=16.0, scale=sc)
            assert snapped is not None
            # Every snapped world coordinate MUST lie strictly on the 16-HU grid
            for coord in (*snapped.min_hu, *snapped.max_hu):
                assert abs(coord % 16.0) < 1e-6 or abs((coord % 16.0) - 16.0) < 1e-6

            # Every snapped corner MUST stay strictly inside the scaled + rotated local blocker box!
            rad = math.radians(yaw)
            c, s = math.cos(rad), math.sin(rad)
            lmin = (blocker.min_hu[0] * sc, blocker.min_hu[1] * sc, blocker.min_hu[2] * sc)
            lmax = (blocker.max_hu[0] * sc, blocker.max_hu[1] * sc, blocker.max_hu[2] * sc)
            for wx in (snapped.min_hu[0], snapped.max_hu[0]):
                for wy in (snapped.min_hu[1], snapped.max_hu[1]):
                    for wz in (snapped.min_hu[2], snapped.max_hu[2]):
                        dx, dy, dz = wx - origin[0], wy - origin[1], wz - origin[2]
                        lx = dx * c + dy * s
                        ly = -dx * s + dy * c
                        assert lmin[0] - 1e-4 <= lx <= lmax[0] + 1e-4
                        assert lmin[1] - 1e-4 <= ly <= lmax[1] + 1e-4
                        assert lmin[2] - 1e-4 <= dz <= lmax[2] + 1e-4

    # Micro-blocker at 0.25x collapses cleanly instead of producing a <16 HU sliver
    tiny = MprefabVisBlocker("sliver", (-24.0, -24.0, 0.0), (24.0, 24.0, 24.0))
    assert resolve_mprefab_world_vis_blockers((tiny,), (5.0, 5.0, 5.0), 0.0, grid_hu=16.0, scale=0.25) == ()


# ---------------------------------------------------------------------- 6. Proportional Pocket, Zones & Obstacles


def test_proportional_cliff_pocket_embedded_zones_and_build_obstacles() -> None:
    defn = MprefabDefinition(
        asset_id="alpine_casemate",
        model_path="models/mapire_custom/alpine_casemate/alpine_casemate.mdl",
        bundle_path="",
        bounds_min_hu=(-160.0, -120.0, 0.0),
        bounds_max_hu=(160.0, 120.0, 192.0),
        zones=(MprefabZone("no_build", "comm_restrict", (-160.0, -120.0, 0.0), (160.0, 120.0, 192.0)),),
    )
    # Use a 513x513 heightfield (16 HU cell -> grid_pad=12 HU < 36 HU * scale) so pocket pad scales proportionally
    hf = HeightField(np.full((513, 513), 64.0, dtype=np.float32), world_width_hu=8192.0, world_height_hu=8192.0)

    # Procedural Carve Cliff Pocket proportionality
    inst_1x = MprefabInstance("p1", "alpine_casemate", 0.0, 0.0, yaw_degrees=30.0, scale=1.0)
    inst_2x = MprefabInstance("p2", "alpine_casemate", 0.0, 0.0, yaw_degrees=30.0, scale=2.0)
    inst_half = MprefabInstance("p3", "alpine_casemate", 0.0, 0.0, yaw_degrees=30.0, scale=0.5)
    sp_1 = pocket_spec_from_stroke(build_prefab_pocket_stroke(inst_1x, defn, hf), hf.values, hf.world_width_hu, hf.world_height_hu)
    sp_2 = pocket_spec_from_stroke(build_prefab_pocket_stroke(inst_2x, defn, hf), hf.values, hf.world_width_hu, hf.world_height_hu)
    sp_h = pocket_spec_from_stroke(build_prefab_pocket_stroke(inst_half, defn, hf), hf.values, hf.world_width_hu, hf.world_height_hu)
    assert sp_1 is not None and sp_2 is not None and sp_h is not None
    assert sp_2.half_length_hu == pytest.approx(sp_1.half_length_hu * 2.0, rel=1e-2)
    assert sp_2.half_width_hu == pytest.approx(sp_1.half_width_hu * 2.0, rel=1e-2)
    assert sp_h.half_length_hu == pytest.approx(sp_1.half_length_hu * 0.5, rel=1e-2)
    assert sp_h.half_width_hu == pytest.approx(sp_1.half_width_hu * 0.5, rel=1e-2)

    # VMF Carve Cliff Pocket proportionality
    v1 = VmfMprefabInstance.from_definition("v1", defn, (0.0, 0.0, 0.0), yaw_degrees=0.0, scale=1.0)
    v2 = VmfMprefabInstance.from_definition("v2", defn, (0.0, 0.0, 0.0), yaw_degrees=0.0, scale=1.5)
    vs1 = build_vmf_mprefab_pocket_spec(v1)
    vs2 = build_vmf_mprefab_pocket_spec(v2)
    assert vs2.half_length_hu == pytest.approx(vs1.half_length_hu * 1.5, rel=1e-3)
    assert vs2.half_width_hu == pytest.approx(vs1.half_width_hu * 1.5, rel=1e-3)

    # Embedded Empires zone & build obstacle proportionality
    z1 = transform_mprefab_zone_to_world(defn.zones[0], (0.0, 0.0, 64.0), 0.0, scale=1.0)
    z2 = transform_mprefab_zone_to_world(defn.zones[0], (0.0, 0.0, 64.0), 0.0, scale=1.5)
    assert z1 is not None and z2 is not None
    assert (z2.bounds_aabb.max_hu[2] - z2.bounds_aabb.min_hu[2]) == pytest.approx(
        (z1.bounds_aabb.max_hu[2] - z1.bounds_aabb.min_hu[2]) * 1.5, rel=1e-3
    )
    obbs_1, _ = collect_mprefab_build_obstacles((defn,), (inst_1x,), lambda _x, _y: 64.0)
    obbs_2, _ = collect_mprefab_build_obstacles((defn,), (inst_2x,), lambda _x, _y: 64.0)
    assert obbs_2[0][5] == pytest.approx(obbs_1[0][5] * 2.0, rel=1e-3)
    assert obbs_2[0][6] == pytest.approx(obbs_1[0][6] * 2.0, rel=1e-3)
    vobbs_1, _ = collect_vmf_mprefab_build_obstacles((v1,))
    vobbs_2, _ = collect_vmf_mprefab_build_obstacles((v2,))
    assert vobbs_2[0][5] == pytest.approx(vobbs_1[0][5] * 1.5, rel=1e-3)


# ---------------------------------------------------------------------- 7. Symmetry, BE<->NF Swap & Clipboard


def test_symmetry_mirroring_fix_sym_counterpart_swap_and_clipboard_preserve_scale(tmp_path: Path) -> None:
    be_def = MprefabDefinition(
        asset_id="be_guard_tower",
        model_path="models/mapire_custom/be_guard_tower/be_guard_tower.mdl",
        bundle_path="",
        bounds_min_hu=(-64.0, -64.0, 0.0),
        bounds_max_hu=(64.0, 64.0, 160.0),
        counterpart_asset_id="nf_guard_tower",
    )
    nf_def = MprefabDefinition(
        asset_id="nf_guard_tower",
        model_path="models/mapire_custom/nf_guard_tower/nf_guard_tower.mdl",
        bundle_path="",
        bounds_min_hu=(-64.0, -64.0, 0.0),
        bounds_max_hu=(64.0, 64.0, 160.0),
        counterpart_asset_id="be_guard_tower",
    )
    state, _ = _flat_state(defs=(be_def, nf_def), symmetry=SymmetryMode.POINT_180)
    ctrl = ProjectController(state)

    # Procedural live mirror preserves scale=1.35 and swaps BE -> NF
    ctrl.add_mprefab_instance("be_guard_tower", -1200.0, 400.0, yaw_degrees=30.0, scale=1.35, symmetry_mode=SymmetryMode.POINT_180)
    assert len(ctrl.state.mprefab_instances) == 2
    by_asset = {m.asset_id: m for m in ctrl.state.mprefab_instances}
    assert set(by_asset) == {"be_guard_tower", "nf_guard_tower"}
    assert by_asset["be_guard_tower"].scale == 1.35
    assert by_asset["nf_guard_tower"].scale == 1.35

    # Procedural Fix Sym on unmatched scaled instance mirrors with exact scale=0.75
    unmatched = replace(
        state,
        mprefab_instances=(MprefabInstance("mp_solo", "be_guard_tower", -900.0, 200.0, yaw_degrees=15.0, scale=0.75),),
    )
    fixed = fix_symmetry(
        unmatched,
        SymmetryFixOptions(mode=SymmetryMode.POINT_180, strategy=SymmetryStrategy.MIRROR_BE_TO_NF),
    )
    assert len(fixed.state.mprefab_instances) == 2
    assert all(m.scale == 0.75 for m in fixed.state.mprefab_instances)
    assert {m.asset_id for m in fixed.state.mprefab_instances} == {"be_guard_tower", "nf_guard_tower"}

    # VMF symmetry mirror (BE <-> NF swap) & Copy/Paste preserve scale
    vmf_path = tmp_path / "sym.vmf"
    vmf_path.write_text(_MINIMAL_VMF, encoding="utf-8")
    from ui.editor_session import EditorSession

    session = EditorSession(ctrl)
    session.scene_controller.open_vmf_scene(vmf_path, use_disk_cache=False)
    be = session.scene_controller.vmf_backend
    assert be is not None
    axis = VmfMirrorAxis(enabled=True, mode="point_180", center_x=0.0, center_y=0.0, swap_faction=True)
    doc, placed = place_vmf_mprefab_in_overlay(
        be,
        be_def,
        (-400.0, 200.0, 0.0),
        yaw_degrees=25.0,
        scale=1.35,
        mirror_axis=axis,
        definitions_by_id={"be_guard_tower": be_def, "nf_guard_tower": nf_def},
    )
    assert len(placed) == 2
    assert {p.asset_id for p in placed} == {"be_guard_tower", "nf_guard_tower"}
    assert all(p.scale == 1.35 for p in placed)

    be.apply_overlay(doc, record_history=True)
    svc = VmfSelectionService(session)
    svc.select_ref(VmfSelectionRef("mprefab", placed[0].instance_id))
    snap = svc.copy_active_selection()
    assert snap is not None and not snap.is_empty
    pasted = svc.paste_clipboard_at((128.0, -128.0, 0.0), ground_snap=False)
    assert len(pasted) == 1 and pasted[0].kind == "mprefab"
    pasted_mp = next(m for m in extract_vmf_mprefabs(be.overlay) if m.instance_id == pasted[0].item_id)
    assert pasted_mp.scale == 1.35


# ---------------------------------------------------------------------- 8. 3D Picking, Collision Ghost & 14-Vehicle Playtest


def test_3d_picking_collision_ghost_and_14_vehicle_playtest_use_scaled_bounds(tmp_path: Path) -> None:
    assert len(EMPIRES_VEHICLES) == 14

    defn = MprefabDefinition(
        asset_id="test_blockhouse",
        model_path="models/mapire_custom/test_blockhouse/test_blockhouse.mdl",
        bundle_path="",
        bounds_min_hu=(-64.0, -64.0, 0.0),
        bounds_max_hu=(64.0, 64.0, 128.0),
    )

    # a) Procedural 3D picking: ray downward at x=96 misses 0.50x (half=32) and hits 2.00x (half=128)
    st_small, tr_small = _flat_state(
        defs=(defn,),
        insts=(MprefabInstance("m_s", "test_blockhouse", 0.0, 0.0, scale=0.50),),
    )
    st_big, tr_big = _flat_state(
        defs=(defn,),
        insts=(MprefabInstance("m_b", "test_blockhouse", 0.0, 0.0, scale=2.00),),
    )
    _, _, boxes_small = build_mprefab_placed_render_3d(st_small, tr_small.heightfield, selected_ids=frozenset(), has_cached_fn=None)
    _, _, boxes_big = build_mprefab_placed_render_3d(st_big, tr_big.heightfield, selected_ids=frozenset(), has_cached_fn=None)
    ray_o = np.array([96.0, 0.0, 500.0], dtype=np.float64)
    ray_d = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    assert pick_mprefab_3d(boxes_small, ray_o, ray_d) is None
    hit_big = pick_mprefab_3d(boxes_big, ray_o, ray_d)
    assert hit_big is not None and hit_big.object_id == "m_b"

    # b) VMF 3D non-entity pick index & Collision Ghost respect scaled OBB
    vmf_path = tmp_path / "pick.vmf"
    vmf_path.write_text(_MINIMAL_VMF, encoding="utf-8")
    be = load_vmf_scene(vmf_path, use_disk_cache=False)

    empty_ov = VmfOverlayDocument(source_vmf="pick.vmf", source_vmf_sha256="0" * 64)
    be.apply_overlay(upsert_vmf_mprefab(empty_ov, VmfMprefabInstance.from_definition("vm_s", defn, (0.0, 0.0, 0.0), scale=0.50)), record_history=False)
    idx_s = build_non_entity_pick_index_3d(be.overlay)
    assert idx_s.pick_ray((96.0, 0.0, 500.0), (0.0, 0.0, -1.0)) is None
    ghost_s = evaluate_vmf_entity_placement_hull(be, classname="prop_static", origin_xyz=(104.0, 0.0, 0.0))
    assert ghost_s.ok

    be.apply_overlay(upsert_vmf_mprefab(empty_ov, VmfMprefabInstance.from_definition("vm_b", defn, (0.0, 0.0, 0.0), scale=2.00)), record_history=False)
    idx_b = build_non_entity_pick_index_3d(be.overlay)
    picked_b = idx_b.pick_ray((96.0, 0.0, 500.0), (0.0, 0.0, -1.0))
    assert picked_b == VmfSelectionRef("mprefab", "vm_b")
    ghost_b = evaluate_vmf_entity_placement_hull(be, classname="prop_static", origin_xyz=(104.0, 0.0, 0.0))
    assert not ghost_b.ok

    # c) Walk + all 14 Empires vehicles playtest in Procedural AND VMF PlaytestWorld
    proc_obbs_big, proc_clips_big = collect_mprefab_playtest_obbs(
        st_big.mprefab_definitions, st_big.mprefab_instances, lambda _x, _y: 64.0
    )
    proc_world_big = PlaytestWorld.from_heightfield(
        tr_big.heightfield, solid_obbs=proc_obbs_big, clip_boxes=proc_clips_big
    )
    vmf_obbs_big, vmf_clips_big = collect_vmf_mprefab_playtest_obbs(be.overlay.mprefab_instances())
    vmf_world_big = PlaytestWorld(
        sample_z=lambda _x, _y: 0.0,
        bounds_xy=(-1024.0, 1024.0, -1024.0, 1024.0),
        solid_obbs=vmf_obbs_big,
        clip_boxes=vmf_clips_big,
    )

    # Scaled 2.00x half-extent is 128 HU; spawning at x=110 must push Infantry + every vehicle out to >= 128 + radius!
    for world in (proc_world_big, vmf_world_big):
        inf_state = create_playtest_state(world, PlaytestMode.WALK, 110.0, 0.0)
        assert abs(inf_state.x) >= 128.0 + INFANTRY_RADIUS_HU - 1.5
        for vspec in EMPIRES_VEHICLES:
            vstate = create_playtest_state(world, PlaytestMode.TANK, 110.0, 0.0, vehicle_id=vspec.vehicle_id)
            assert abs(vstate.x) >= 128.0 + vspec.radius_hu - 2.0, (
                f"Vehicle {vspec.vehicle_id} was not pushed outside 2.0x scaled OBB (x={vstate.x:.1f})"
            )


# ---------------------------------------------------------------------- 9. UI Preview -> 1-Undo Commit & Esc Cancel


def test_ui_preview_commit_1_undo_and_esc_cancel_preview(tmp_path: Path) -> None:
    _app()

    # a) Low-level scrub controls: Esc emits cancellation cleanly
    scrub = AxisScrubField("×", minimum=0.25, maximum=4.0, step=0.05, decimals=2, suffix="×", default_value=1.0)
    scrub.setValue(1.0)
    scrub_cancelled: list[float] = []
    scrub.valueCancelled.connect(lambda v: scrub_cancelled.append(v))
    scrub._pressed = True
    scrub._did_drag = True
    scrub._press_start_value = 1.0
    scrub._value = 1.50
    scrub.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    assert scrub_cancelled == [1.0]
    assert scrub.value() == pytest.approx(1.0)

    slider = ScrubSlider()
    slider.setRange(5, 80)
    slider.setValue(20)
    slider_cancelled: list[int] = []
    slider.sliderCancelled.connect(lambda v: slider_cancelled.append(v))
    slider.setSliderDown(True)
    slider._did_drag = True
    slider._press_value = 20
    slider.setValue(30)
    slider.keyPressEvent(QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    assert slider_cancelled == [20]
    assert slider.value() == 20

    # b) Procedural: preview -> commit = exact 1 Undo; preview -> Esc cancel = 0 Undo
    defn = MprefabDefinition(
        asset_id="ui_bunker",
        bundle_path="",
        model_path="models/mapire_custom/ui_bunker/ui_bunker.mdl",
        bounds_min_hu=(-64.0, -64.0, 0.0),
        bounds_max_hu=(64.0, 64.0, 96.0),
    )
    state, _ = _flat_state(
        defs=(defn,),
        insts=(MprefabInstance("mp_ui", "ui_bunker", 0.0, 0.0, scale=1.0),),
        symmetry=SymmetryMode.OFF,
    )
    ctrl = ProjectController(state)
    card = ProceduralSelectionCard(ctrl)
    card.set_selections((Selection(SelectionKind.MPREFAB, "mp_ui"),), symmetry_mode=SymmetryMode.OFF)

    # Preview updates draft_state on the active preview transaction without pushing committed Undo entries
    card._on_mprefab_scale_previewed(1.35)
    assert ctrl.draft_state.mprefab_instances[0].scale == 1.35
    assert ctrl._history.has_active_preview
    assert len(ctrl._history._undo_stack) == 0

    # Esc / cancel reverts draft_state with 0 Undo steps
    card._on_mprefab_scale_cancelled(1.0)
    assert ctrl.draft_state.mprefab_instances[0].scale == 1.0
    assert not ctrl._history.has_active_preview
    assert not ctrl.can_undo

    # Multiple preview steps followed by commit push EXACTLY 1 Undo step
    card._on_mprefab_scale_previewed(1.20)
    card._on_mprefab_scale_previewed(1.35)
    card._on_mprefab_scale_committed(1.35)
    assert ctrl.state.mprefab_instances[0].scale == 1.35
    assert not ctrl._history.has_active_preview
    assert ctrl._history.undo_depth == 1
    assert ctrl.can_undo
    ctrl.undo()
    assert ctrl.state.mprefab_instances[0].scale == 1.0
    assert not ctrl.can_undo

    # Inline editor also reflects scale & 1.0x reset
    inline = MprefabInlineEditor()
    inline.set_mprefab(replace(ctrl.state.mprefab_instances[0], scale=1.35), defn)
    inline_commits: list[float] = []
    inline.scale_committed.connect(lambda v: inline_commits.append(v))
    inline.scale_reset_btn.click()
    assert inline_commits == [1.0]

    # c) VMF: preview -> commit = exact 1 Undo; preview -> cancel = 0 Undo
    vmf_path = tmp_path / "ui_vmf.vmf"
    vmf_path.write_text(_MINIMAL_VMF, encoding="utf-8")
    from ui.editor_session import EditorSession

    session = EditorSession(ctrl)
    session.scene_controller.open_vmf_scene(vmf_path, use_disk_cache=False)
    be = session.scene_controller.vmf_backend
    assert be is not None
    vmp = VmfMprefabInstance.from_definition("vmp_ui", defn, (0.0, 0.0, 0.0), scale=1.0)
    be.apply_overlay(
        upsert_vmf_mprefab(VmfOverlayDocument(source_vmf="ui_vmf.vmf", source_vmf_sha256="0" * 64), vmp),
        record_history=True,
    )
    base_undo_depth = be.history.undo_depth
    vsvc = VmfSelectionService(session)
    vmf_card = VmfMprefabInspectorCard()
    vmf_card.set_mprefabs((vmp,))

    assert vsvc.preview_mprefab_scale(("vmp_ui",), 0.75)
    assert extract_vmf_mprefabs(be.overlay)[0].scale == 0.75
    assert be.history.has_active_preview
    assert vsvc.cancel_mprefab_scale_preview()
    assert extract_vmf_mprefabs(be.overlay)[0].scale == 1.0
    assert not be.history.has_active_preview
    assert be.history.undo_depth == base_undo_depth

    assert vsvc.preview_mprefab_scale(("vmp_ui",), 1.25)
    assert vsvc.preview_mprefab_scale(("vmp_ui",), 1.35)
    updated = vsvc.commit_mprefab_scale_preview(("vmp_ui",), 1.35)
    assert len(updated) == 1 and updated[0].scale == 1.35
    assert not be.history.has_active_preview
    assert be.history.undo_depth == base_undo_depth + 1
    be.undo()
    assert extract_vmf_mprefabs(be.overlay)[0].scale == 1.0
    assert be.history.undo_depth == base_undo_depth


# ---------------------------------------------------------------------- 10. Dual-Scale Coexistence, Dedup, Pakfile & Cordon


def test_dual_scale_coexistence_075_and_135_export_pakfile_and_cordon(tmp_path: Path) -> None:
    bundle = _build_synthetic_mprefab_archive(tmp_path / "coexist.mprefab", asset_id="coexist_bunker")
    loaded = load_mprefab_bundle(bundle)
    defn = loaded.definition
    cache_root = tmp_path / "baked_cache"
    fake_game_dir = tmp_path / "empires_readonly"
    fake_game_dir.mkdir()
    (fake_game_dir / "gameinfo.txt").write_text('"GameInfo" {}\n', encoding="utf-8")
    before_game_files = sorted(p.relative_to(fake_game_dir).as_posix() for p in fake_game_dir.rglob("*"))

    calls: list[tuple[str, float]] = []
    runner = _make_mock_compile_runner(calls)

    # 2x at 0.75, 2x at 1.35, 1x at 1.00 fast-path -> ONLY 2 variants baked (automatic dedup!)
    insts = (
        MprefabInstance("i_1x", defn.asset_id, -1000.0, 0.0, scale=1.00),
        MprefabInstance("i_075_a", defn.asset_id, -400.0, 200.0, scale=0.75),
        MprefabInstance("i_075_b", defn.asset_id, -400.0, -200.0, scale=0.75),
        MprefabInstance("i_135_a", defn.asset_id, 400.0, 200.0, scale=1.35),
        MprefabInstance("i_135_b", defn.asset_id, 400.0, -200.0, scale=1.35),
    )
    batch = resolve_scaled_mprefab_variants_for_procedural(
        (defn,), insts, cache_root=cache_root, compile_runner=runner
    )
    assert len(calls) == 2
    assert len(batch.results) == 2
    path_075 = batch.model_path_overrides[(defn.asset_id, 0.75)]
    path_135 = batch.model_path_overrides[(defn.asset_id, 1.35)]
    assert path_075 != path_135
    assert path_075 != defn.model_path and path_135 != defn.model_path
    assert len(path_075) <= 63 and len(path_135) <= 63

    # Procedural VMF export references all 3 model paths with ZERO `uniformscale` and ZERO `prop_dynamic`
    state, terrain = _flat_state(defs=(defn,), insts=insts, symmetry=SymmetryMode.OFF)
    doc = build_empires_starter_document(
        state,
        terrain,
        profile=DEFAULT_EMPIRES_STARTER_PROFILE,
        scaled_mprefab_models=batch.model_path_overrides,
    )
    vmf_text = VMFWriter().to_text(doc.document)
    assert "uniformscale" not in vmf_text.lower()
    assert '"classname" "prop_dynamic"' not in vmf_text.lower()
    assert vmf_text.count(f'"{defn.model_path}"') == 1
    assert vmf_text.count(f'"{path_075}"') == 2
    assert vmf_text.count(f'"{path_135}"') == 2

    # Isolated compile staging + BSP Pakfile packs BOTH 0.75 and 1.35 without collision & 0 writes into game_dir
    bsp_path = _make_minimal_bsp(tmp_path / "emp_coexist.bsp")
    pak_res = pack_custom_assets(
        PakRequest(
            bsp_path=bsp_path,
            game_path=fake_game_dir,
            mprefab_bundles=(bundle,),
            extra_pak_entries=tuple(batch.extra_pak_files.items()),
        )
    )
    assert pak_res.success
    raw_bsp = bsp_path.read_bytes()
    pak_off, pak_len = struct.unpack_from("<ii", raw_bsp, 8 + LUMP_PAKFILE * 16)
    with zipfile.ZipFile(io.BytesIO(raw_bsp[pak_off : pak_off + pak_len]), "r") as zf:
        packed_names = set(zf.namelist())
    assert defn.model_path in packed_names
    assert path_075 in packed_names
    assert path_135 in packed_names
    assert path_075.replace(".mdl", ".phy") in packed_names
    assert path_135.replace(".mdl", ".phy") in packed_names

    # VMF overlay + FAST_REGION_CORDON export also references scaled model paths cleanly
    vmf_in = tmp_path / "cordon_in.vmf"
    vmf_in.write_text(_MINIMAL_VMF, encoding="utf-8")
    v_075 = VmfMprefabInstance.from_definition("vm_075", defn, (-200.0, 0.0, 0.0), scale=0.75)
    v_135 = VmfMprefabInstance.from_definition("vm_135", defn, (200.0, 0.0, 0.0), scale=1.35)
    v_doc = upsert_vmf_mprefab(
        upsert_vmf_mprefab(VmfOverlayDocument(source_vmf="cordon_in.vmf", source_vmf_sha256="0" * 64), v_075),
        v_135,
    )
    v_doc = replace(v_doc, cordon=VmfCordonBox(enabled=True, min_xyz=(-512.0, -512.0, -128.0), max_xyz=(512.0, 512.0, 512.0)))
    v_batch = resolve_scaled_mprefab_variants_for_vmf(v_doc.mprefab_instances(), cache_root=cache_root, compile_runner=runner)
    # Cache hit for both already-baked variants!
    assert all(r.cache_hit for r in v_batch.results)
    assert len(calls) == 2

    vmf_out = tmp_path / "cordon_out.vmf"
    export_vmf_with_overlay(
        vmf_in,
        v_doc,
        output_vmf_path=vmf_out,
        apply_cordon=True,
        scaled_mprefab_models=v_batch.model_path_overrides,
    )
    vmf_out_text = vmf_out.read_text(encoding="utf-8")
    assert "uniformscale" not in vmf_out_text.lower()
    assert path_075 in vmf_out_text
    assert path_135 in vmf_out_text

    # Isolated compile staging embeds BOTH 0.75 and 1.35 into temp -game dir with 0 writes into fake_game_dir
    staged = stage_isolated_compile_game_dir(
        real_game_dir=fake_game_dir,
        staging_game_dir=tmp_path / "stage_out",
        bundle_paths=(bundle,),
        extra_game_files=batch.extra_pak_files,
    )
    staged_game_dir = staged.staging_game_dir
    assert staged_game_dir != fake_game_dir
    assert (staged_game_dir / defn.model_path).is_file()
    assert (staged_game_dir / path_075).is_file()
    assert (staged_game_dir / path_135).is_file()
    assert (staged_game_dir / path_075.replace(".mdl", ".phy")).is_file()
    assert (staged_game_dir / path_135.replace(".mdl", ".phy")).is_file()
    after_game_files = sorted(p.relative_to(fake_game_dir).as_posix() for p in fake_game_dir.rglob("*"))
    assert after_game_files == before_game_files


# ---------------------------------------------------------------------- 11. Live MCP Batch Roundtrip & Zero Main-Thread I/O


def test_live_mcp_scale_roundtrip_acid_rollback_dossier_and_zero_main_thread_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _app()
    bundle = _build_synthetic_mprefab_archive(tmp_path / "mcp_bunker.mprefab", asset_id="mcp_bunker")
    sessions_dir = tmp_path / "live_sessions"
    sessions_dir.mkdir()
    monkeypatch.setenv("MAPIRE_LIVE_SESSIONS_DIR", str(sessions_dir))

    state, _ = _flat_state(symmetry=SymmetryMode.OFF)
    ctrl = ProjectController(state)
    win = MainWindow(ctrl, settings=None, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    server = MapireMcpServer(sessions_dir=sessions_dir)
    try:
        # 1) Place scaled .mprefab via live mapire_place_or_hot_reload_mprefab
        placed = win.live_bridge.dispatch_method(
            "place_or_hot_reload_mprefab",
            {
                "mprefab_path": str(bundle),
                "x": 256.0,
                "y": -128.0,
                "yaw": 45.0,
                "scale": 1.35,
                "mirror": False,
                "carve_pocket": False,
            },
        )
        assert placed["ok"] is True
        assert placed["scale"] == 1.35
        assert placed["size_hu"] == pytest.approx([192.0 * 1.35, 128.0 * 1.35, 128.0 * 1.35], abs=0.1)
        assert placed["bake_cache_status"] in ("unbaked", "baking", "cached", "failed")
        iid = placed["primary_instance_id"]

        # 2) Mutate scale via ACID mapire_apply_scene_batch (exact 1 Undo)
        res_scale = win.live_bridge.dispatch_method(
            "apply_scene_batch",
            {
                "summary": "Scale bunker to 0.75x",
                "operations": [{"op": "scale_mprefab", "item_id": iid, "scale": 0.75}],
            },
        )
        assert res_scale["ok"] is True
        assert res_scale["undo_steps_added"] == 1
        assert ctrl.state.mprefab_instances[0].scale == 0.75

        # 3) Off-grid scale rejected atomically with INVALID_MPREFAB_SCALE (zero state mutation)
        raw_bad = win.live_bridge.handle_request_line(
            json.dumps(
                {
                    "id": 99,
                    "auth_token": win.live_bridge.auth_token,
                    "method": "apply_scene_batch",
                    "params": {
                        "summary": "Invalid scale",
                        "operations": [{"op": "scale_mprefab", "item_id": iid, "scale": 1.13}],
                    },
                }
            ).encode("utf-8")
        )
        assert raw_bad["ok"] is False
        assert raw_bad["error_code"] == "INVALID_MPREFAB_SCALE"
        assert ctrl.state.mprefab_instances[0].scale == 0.75

        # Wait for any background prewarm thread triggered above to finish before trapping main-thread disk I/O
        win._mprefab_prefetcher.wait_for_idle(5000)

        # 4) Select mprefab and verify get_live_context, get_scene_and_pockets, & Copy Agent Scene Dossier
        #    output `scale` + `bake_cache_status` with ZERO disk stat/open calls!
        win.map_editor._set_selection(Selection(SelectionKind.MPREFAB, iid))
        get_mprefab_bake_status_registry().set(bundle, 0.75, "cached", model_path="models/test/cached.mdl")

        real_stat = Path.stat
        disk_touches: list[str] = []

        def _guarded_stat(self_p: Path, *args: object, **kwargs: object):
            if "baked_models" in str(self_p) or str(self_p).endswith(".mprefab"):
                disk_touches.append(str(self_p))
            return real_stat(self_p, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(Path, "stat", _guarded_stat)
        ctx = win.live_bridge.get_live_context()
        scene_pockets = win.live_bridge.dispatch_method("get_scene_and_pockets", {})
        dossier = win.live_bridge.build_agent_scene_dossier_text()
        monkeypatch.setattr(Path, "stat", real_stat)

        assert disk_touches == [], f"Unexpected synchronous main-thread disk I/O: {disk_touches}"
        assert ctx["selected_refs"][0]["scale"] == 0.75
        assert ctx["selected_refs"][0]["bake_cache_status"] == "cached"
        assert scene_pockets["scene"]["placed_mprefabs"][0]["scale"] == 0.75
        assert scene_pockets["scene"]["placed_mprefabs"][0]["bake_cache_status"] == "cached"
        assert '"scale": 0.75' in dossier
        assert '"bake_cache_status": "cached"' in dossier

        # 5) Headless router parity for VMF batch scaling + INVALID_MPREFAB_SCALE
        vmf_path = tmp_path / "mcp_vmf.vmf"
        vmf_path.write_text(_MINIMAL_VMF, encoding="utf-8")
        hl_open = server.router.call_tool("mapire_load_or_generate", {"project_path": str(vmf_path), "execution_mode": "headless"})
        assert hl_open["ok"] is True and hl_open["workflow"] == "vmf_overlay"
        hl_place = server.router.call_tool(
            "mapire_apply_scene_batch",
            {
                "execution_mode": "headless",
                "summary": "Place & scale VMF bunker",
                "operations": [
                    {"op": "place_mprefab", "mprefab_path": str(bundle), "origin": [64.0, 64.0, 0.0], "scale": 0.75},
                ],
            },
        )
        assert hl_place["ok"] is True
        vmp_id = hl_place["results"][0]["ref"]["item_id"]
        hl_mut = server.router.call_tool(
            "mapire_apply_scene_batch",
            {
                "execution_mode": "headless",
                "summary": "Scale VMF bunker to 1.35x",
                "operations": [{"op": "scale_mprefab", "item_id": vmp_id, "scale": 1.35}],
            },
        )
        assert hl_mut["ok"] is True
        hl_bad = server.router.call_tool(
            "mapire_apply_scene_batch",
            {
                "execution_mode": "headless",
                "summary": "Reject off-grid scale",
                "operations": [{"op": "scale_mprefab", "item_id": vmp_id, "scale": 1.07}],
            },
        )
        assert hl_bad["ok"] is False and hl_bad["code"] == "INVALID_MPREFAB_SCALE"
        hl_scene = server.router.call_tool("mapire_get_scene_and_pockets", {"execution_mode": "headless"})
        assert hl_scene["scene"]["placed_mprefabs"][0]["scale"] == 1.35
    finally:
        server.dispose()
        win.close()


# ---------------------------------------------------------------------- 12. Real Wine + studiomdl.exe End-to-End Bake


def test_real_wine_studiomdl_end_to_end_bake_and_cache_hit(tmp_path: Path) -> None:
    """Real end-to-end `studiomdl.exe` rebake under Wine (or native Windows) proving artifacts & cache-hit."""

    detected_game_dir = ExportAndCompileService().find_empires_game_dir()
    studiomdl = find_studiomdl_executable(game_dir=detected_game_dir)
    if studiomdl is None:
        pytest.skip("Real Empires studiomdl.exe not installed on this host")
    launch = resolve_source_tool_launcher(
        studiomdl,
        host_platform=current_host_platform(),
        tool_name="StudioMDL",
    )
    if not launch.available:
        pytest.skip(launch.display_text)
    if FORGE_DIST_DIR is None:
        pytest.skip("Sibling ../mapire-asset-forge/dist not present")

    bundle = FORGE_DIST_DIR / "arch_bunker_demo.mprefab"
    if not bundle.is_file():
        pytest.skip(f"Reference .mprefab bundle missing: {bundle}")

    loaded = load_mprefab_bundle(bundle)
    src_bmin = loaded.definition.bounds_min_hu
    src_bmax = loaded.definition.bounds_max_hu
    cache_root = tmp_path / "real_wine_bake_cache"

    # Real bake at 0.75x + cache hit
    r075 = bake_scaled_mprefab(bundle, 0.75, cache_root=cache_root, studiomdl_executable=studiomdl)
    assert not r075.cache_hit
    assert r075.hull_count >= 1
    assert len(r075.model_path) <= 63
    stem_075 = r075.model_path[:-4]
    for suf in (".mdl", ".vvd", ".dx90.vtx", ".phy"):
        assert f"{stem_075}{suf}" in r075.pak_files
        assert len(r075.pak_files[f"{stem_075}{suf}"]) > 64
    for i in range(3):
        assert r075.bounds_min_hu[i] == pytest.approx(src_bmin[i] * 0.75, abs=1.0)
        assert r075.bounds_max_hu[i] == pytest.approx(src_bmax[i] * 0.75, abs=1.0)

    r075_hit = bake_scaled_mprefab(bundle, 0.75, cache_root=cache_root, studiomdl_executable=studiomdl)
    assert r075_hit.cache_hit
    assert r075_hit.cache_key == r075.cache_key
    assert r075_hit.checksum == r075.checksum

    # Real bake at 1.35x coexists cleanly with 0.75x in the same cache
    r135 = bake_scaled_mprefab(bundle, 1.35, cache_root=cache_root, studiomdl_executable=studiomdl)
    assert not r135.cache_hit
    assert r135.model_path != r075.model_path
    assert r135.hull_count == r075.hull_count
    for i in range(3):
        assert r135.bounds_min_hu[i] == pytest.approx(src_bmin[i] * 1.35, abs=1.0)
        assert r135.bounds_max_hu[i] == pytest.approx(src_bmax[i] * 1.35, abs=1.0)

    r135_hit = bake_scaled_mprefab(bundle, 1.35, cache_root=cache_root, studiomdl_executable=studiomdl)
    assert r135_hit.cache_hit
    assert r135_hit.checksum == r135.checksum

    print(
        f"\n[REAL STUDIOMDL BAKE] 0.75x bake={r075.bake_duration_seconds * 1000:.1f}ms "
        f"hit={r075_hit.bake_duration_seconds * 1000:.2f}ms (hulls={r075.hull_count}) | "
        f"1.35x bake={r135.bake_duration_seconds * 1000:.1f}ms "
        f"hit={r135_hit.bake_duration_seconds * 1000:.2f}ms"
    )
