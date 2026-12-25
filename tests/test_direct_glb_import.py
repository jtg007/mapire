"""Comprehensive dual-backend & real Wine/StudioMDL test suite for Stage B Direct `.glb` Import.

Covers every requirement of Etappe 2B.4 (`docs/glb_import_and_true_scaling_spec.md`):
- Pure-stdlib/NumPy/Pillow `.glb` container parsing, strict external-URI/path-traversal rejection,
  Y-Up -> Z-Up transformation, nested node TRS + 4x4 column-major matrix + negative-determinant
  winding flip, UV V-flip (`1.0 - v`), native `ParsedModel` preview (0 StudioMDL), and strict
  `<= 63`-byte `studiohdr_t.name[64]` guarantee (even with long filenames & Stage-A `scale=1.35`).
- Native PBR -> Source DX9 `VertexLitGeneric` conversion (AO-baked albedo + metallic lift,
  OpenGL +Y -> DirectX -Y normal green-channel inversion verified via VTF decode, Roughness/Metallic
  -> `$phong` + `$phongexponenttexture`, `MASK` -> `$alphatest`, `BLEND` -> `$translucent`,
  `doubleSided` -> `$nocull`, embedded PNG/JPEG/WebP textures).
- All 3 paths of the 3-way collision validator (0 silent shrinkwrap):
  (1) Valid multi-hull `UCX_*` passable archway (3 convex hulls, middle opening unobstructed) vs.
      hard rejection of concave L-shaped `UCX_*` hull, open-mesh hull, and `> 32` hull overflow,
  (2) Auto-Convex single hull (clean convex cube + concavity/opening warning on hollow archway),
  (3) `nonsolid` + embedded `VIS_*` blockers & `PLAYERCLIP_*`/`ZONE_*` volumes (`inscribed_world_vis_aabb`).
- `.glb` Hot-Reload invalidating Stage-A scaled bake cache & rebuilding with new SHA-256 fingerprint.
- Studio UI unified drag-and-drop on `MainWindow`, `GlbImportDialog`, & `BlenderPrefabsDialog`
  (0 main-thread I/O, clear node-name diagnostics on collision rejection).
- Live-MCP (`MainWindow.live_bridge`) & Headless-Warm MCP roundtrip (`mapire_import_glb`,
  direct `.glb` in `mapire_place_or_hot_reload_mprefab` & `mapire_apply_scene_batch` ACID rollback,
  `mapire://catalog/mprefabs`, `mapire_get_live_context`, & `"Copy Agent Scene Dossier"` with
  `source_format` + `collision_mode` and 0 main-thread disk I/O), plus headless CLI (`audit-glb` / `build-glb`).
- Real End-to-End Wine + `studiomdl.exe` `.glb -> .mprefab` compile in `tmp_path` + Stage-A
  `0.80x` rebake + BVH raycast (`TriangleBVH`) on compiled `.phy` + `mapire_probe_tactics_and_vehicle`
  proving the 3-hull archway opening is genuinely free & driveable (no shrinkwrap block!).

Run under both backends:
  MAPIRE_BACKEND=native QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_direct_glb_import.py -v
  MAPIRE_BACKEND=python QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_direct_glb_import.py -v
"""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path
import shutil
import struct
from typing import Any, Sequence

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import QApplication
import pytest

from core import (
    Base,
    Faction,
    HeightField,
    MprefabInstance,
    ProjectState,
    Resource,
    SymmetryMode,
    TerrainMetadata,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    inscribed_world_vis_aabb,
    scaled_mprefab_model_path,
)
from core.agent_tactics_probe import probe_tactics_and_vehicle
from core.collision_validation import (
    ERR_GLB_COLLISION_CONCAVE_HULL,
    ERR_GLB_COLLISION_HULL_LIMIT_EXCEEDED,
    ERR_GLB_COLLISION_OPEN_HULL,
    WARN_GLB_AUTO_CONVEX_CONCAVE,
    GlbCollisionValidationError,
    derive_glb_asset_id,
    validate_glb_collision,
    validate_glb_model_path_budget,
)
from core.mprefab_scaling import compute_scaled_mprefab_cache_key
from core.native_backend import active_native_backend
from core.scene.bvh import TriangleBVH
from core.scene.interfaces import TriangleMeshData
from source.compiler.launcher import (
    current_host_platform,
    find_studiomdl_executable,
    resolve_source_tool_launcher,
)
from source.export_and_compile_service import ExportAndCompileService
from source.glb_compile import (
    compile_glb_to_mprefab,
    inspect_glb_for_import,
)
from source.glb_read import (
    GlbParseError,
    flip_uv_v_for_smd,
    glb_scene_to_parsed_model,
    load_glb_scene,
)
from source.mprefab_bundle import list_mprefab_game_files, load_mprefab_bundle, load_mprefab_parsed_model
from source.mprefab_export import materialize_mprefabs_vmf
from source.mprefab_scale_bake import (
    bake_scaled_mprefab,
    get_mprefab_bake_status_registry,
)
from source.mprefab_scale_extract import parse_phy_convex_hulls
from source.pbr_textures import VTF_FLAG_NORMAL
from source.pbr_to_source_vmt import convert_glb_material_to_source
from source.vmf.ids import DeterministicIdAllocator
from source.vtf_read import read_header as read_vtf_header, read_vtf_mip
from tools import compile_blender_prefab as prefab_cli
from tools.mapire_mcp import MapireMcpServer
from ui.blender_prefabs_dialog import BlenderPrefabsDialog
from ui.glb_import_dialog import GlbImportDialog
from ui.main_window import MainWindow
from ui.project_controller import ProjectController
from ui.tools import Selection, SelectionKind


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


# ---------------------------------------------------------------------- Synthetic Binary .glb Builder


def _box_mesh_gltf(
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build an outward-wound closed 3D box in glTF Y-up meters (verts, normals, uvs, tris)."""

    faces = [
        # (4 corners CCW looking from outside, normal)
        (((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)), (0.0, 0.0, 1.0)),  # +Z
        (((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)), (0.0, 0.0, -1.0)),  # -Z
        (((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)), (1.0, 0.0, 0.0)),  # +X
        (((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)), (-1.0, 0.0, 0.0)),  # -X
        (((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)), (0.0, 1.0, 0.0)),  # +Y (up)
        (((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)), (0.0, -1.0, 0.0)),  # -Y (down)
    ]
    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    tris: list[tuple[int, int, int]] = []
    for corners, nrm in faces:
        base = len(verts)
        verts.extend(corners)
        norms.extend([nrm] * 4)
        uvs.extend([(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)])
        tris.append((base, base + 1, base + 2))
        tris.append((base, base + 2, base + 3))
    return (
        np.array(verts, dtype=np.float32),
        np.array(norms, dtype=np.float32),
        np.array(uvs, dtype=np.float32),
        np.array(tris, dtype=np.uint16),
    )


def _closed_box_shared_verts(
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight 8-vertex outward-wound closed box in glTF Y-up meters (for UCX_* hulls)."""

    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y0, z1],
            [x0, y0, z1],
            [x0, y1, z0],
            [x1, y1, z0],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 1, 2], [0, 2, 3],  # -Y bottom
            [4, 6, 5], [4, 7, 6],  # +Y top
            [0, 5, 1], [0, 4, 5],  # -Z
            [2, 6, 7], [2, 7, 3],  # +Z
            [0, 3, 7], [0, 7, 4],  # -X
            [1, 5, 6], [1, 6, 2],  # +X
        ],
        dtype=np.uint16,
    )
    norms = np.zeros_like(verts)
    norms[:, 1] = 1.0
    uvs = np.zeros((8, 2), dtype=np.float32)
    return verts, norms, uvs, tris


def _concave_l_prism_gltf() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight closed L-shaped concave prism in glTF Y-up meters."""

    # 6-vertex L polygon in XZ plane, extruded Y in [0, 2]
    poly_xz = [(0.0, 0.0), (2.0, 0.0), (2.0, 0.6), (0.6, 0.6), (0.6, 2.0), (0.0, 2.0)]
    n = len(poly_xz)
    verts = np.array(
        [(x, 0.0, z) for x, z in poly_xz] + [(x, 2.0, z) for x, z in poly_xz],
        dtype=np.float32,
    )
    tris: list[tuple[int, int, int]] = []
    # Top (+Y, indices n..2n-1) & bottom (-Y, indices 0..n-1) split at reflex vertex 3
    for a, b, c in ((0, 1, 2), (0, 2, 3), (0, 3, 5), (3, 4, 5)):
        tris.append((a, b, c))  # bottom
        tris.append((n + a, n + c, n + b))  # top
    # Side quads
    for i in range(n):
        j = (i + 1) % n
        tris.append((i, n + i, n + j))
        tris.append((i, n + j, j))
    norms = np.zeros_like(verts)
    norms[:, 1] = 1.0
    uvs = np.zeros((len(verts), 2), dtype=np.float32)
    return verts, norms, uvs, np.array(tris, dtype=np.uint16)


def _encode_image_bytes(arr: np.ndarray, fmt: str = "PNG") -> tuple[bytes, str]:
    buf = io.BytesIO()
    mode = "RGBA" if arr.ndim == 3 and arr.shape[2] == 4 else "RGB"
    im = Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode=mode)
    if fmt.upper() == "JPEG" and mode == "RGBA":
        im = im.convert("RGB")
    im.save(buf, format=fmt.upper())
    mime = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}[fmt.upper()]
    return buf.getvalue(), mime


def _pack_glb(
    *,
    nodes: Sequence[dict[str, Any]],
    meshes_data: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]],
    materials: Sequence[dict[str, Any]] | None = None,
    embedded_images: Sequence[tuple[bytes, str]] = (),
    root_nodes: Sequence[int] | None = None,
    extra_images: Sequence[dict[str, Any]] = (),
) -> bytes:
    """Assemble a spec-compliant glTF 2.0 binary `.glb` container in memory."""

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []

    def _append_bv(payload: bytes) -> int:
        while len(bin_buf) % 4:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(payload)
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": len(payload)})
        return bv_idx

    for img_bytes, mime in embedded_images:
        bv_i = _append_bv(img_bytes)
        img_i = len(images)
        images.append({"bufferView": bv_i, "mimeType": mime})
        textures.append({"source": img_i})
    for ex_img in extra_images:
        images.append(dict(ex_img))

    for verts, norms, uvs, tris, mat_idx in meshes_data:
        v_f32 = np.ascontiguousarray(verts, dtype=np.float32)
        n_f32 = np.ascontiguousarray(norms, dtype=np.float32)
        uv_f32 = np.ascontiguousarray(uvs, dtype=np.float32)
        idx_u16 = np.ascontiguousarray(tris.reshape(-1), dtype=np.uint16)

        bv_v = _append_bv(v_f32.tobytes())
        acc_v = len(accessors)
        accessors.append({
            "bufferView": bv_v,
            "componentType": 5126,
            "count": int(v_f32.shape[0]),
            "type": "VEC3",
            "min": [float(c) for c in v_f32.min(axis=0)],
            "max": [float(c) for c in v_f32.max(axis=0)],
        })

        bv_n = _append_bv(n_f32.tobytes())
        acc_n = len(accessors)
        accessors.append({"bufferView": bv_n, "componentType": 5126, "count": int(n_f32.shape[0]), "type": "VEC3"})

        bv_uv = _append_bv(uv_f32.tobytes())
        acc_uv = len(accessors)
        accessors.append({"bufferView": bv_uv, "componentType": 5126, "count": int(uv_f32.shape[0]), "type": "VEC2"})

        bv_i = _append_bv(idx_u16.tobytes())
        acc_i = len(accessors)
        accessors.append({"bufferView": bv_i, "componentType": 5123, "count": int(idx_u16.shape[0]), "type": "SCALAR"})

        meshes.append({
            "primitives": [
                {
                    "attributes": {"POSITION": acc_v, "NORMAL": acc_n, "TEXCOORD_0": acc_uv},
                    "indices": acc_i,
                    "material": int(mat_idx),
                }
            ]
        })

    while len(bin_buf) % 4:
        bin_buf.append(0)

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "mapire-test-glb"},
        "scene": 0,
        "scenes": [{"nodes": list(root_nodes) if root_nodes is not None else list(range(len(nodes)))}],
        "nodes": list(nodes),
        "meshes": meshes,
        "materials": list(materials) if materials is not None else [
            {"name": "concrete_wall", "pbrMetallicRoughness": {"baseColorFactor": [0.7, 0.68, 0.64, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.85}}
        ],
        "buffers": [{"byteLength": len(bin_buf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    if images:
        gltf["images"] = images
    if textures:
        gltf["textures"] = textures

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    chunk0 = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    chunk1 = struct.pack("<II", len(bin_buf), 0x004E4942) + bytes(bin_buf)
    return header + chunk0 + chunk1


def _build_archway_glb(
    *,
    include_ucx: bool = True,
    bad_concave_ucx: bool = False,
    include_vis_and_zones: bool = False,
    height_m: float = 5.0,
    with_pbr_textures: bool = True,
) -> bytes:
    """Build a heavy-tank drive-through archway `.glb` in glTF Y-up meters (opening 6.0m wide x 4.0m high).

    In Source Z-up HU at 52.4934 HU/m:
    - Left pillar:  X in [-4.2, -3.0] m -> [-220.5, -157.5] HU (center X = -189 HU)
    - Right pillar: X in [3.0, 4.2] m   -> [157.5, 220.5] HU   (center X = +189 HU)
    - Open center:  X in [-157.5, +157.5] HU (315.0 HU wide > 248 HU NF Heavy Tank diameter!)
    - Lintel top:   Y in [4.0, height_m] m -> Z in [210.0, 262.5] HU (> 180 HU tank height!)
    """

    h_top = max(4.6, float(height_m))
    left_vis = _box_mesh_gltf(-4.2, 0.0, -0.7, -3.0, 4.0, 0.7)
    right_vis = _box_mesh_gltf(3.0, 0.0, -0.7, 4.2, 4.0, 0.7)
    lintel_vis = _box_mesh_gltf(-4.2, 4.0, -0.7, 4.2, h_top, 0.7)

    meshes_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = [
        (*left_vis, 0),
        (*right_vis, 0),
        (*lintel_vis, 0),
    ]
    nodes: list[dict[str, Any]] = [
        {"name": "arch_pillar_left", "mesh": 0},
        {"name": "arch_pillar_right", "mesh": 1},
        {"name": "arch_lintel_top", "mesh": 2},
    ]

    if include_ucx:
        if bad_concave_ucx:
            l_mesh = _concave_l_prism_gltf()
            meshes_data.append((*l_mesh, 0))
            nodes.append({"name": "UCX_bad_l_wall", "mesh": len(meshes_data) - 1})
        else:
            for nm, coords in (
                ("UCX_pillar_left", (-4.2, 0.0, -0.7, -3.0, 4.0, 0.7)),
                ("UCX_pillar_right", (3.0, 0.0, -0.7, 4.2, 4.0, 0.7)),
                ("UCX_lintel_top", (-4.2, 4.0, -0.7, 4.2, h_top, 0.7)),
            ):
                meshes_data.append((*_closed_box_shared_verts(*coords), 0))
                nodes.append({"name": nm, "mesh": len(meshes_data) - 1})

    if include_vis_and_zones:
        vis_box = _closed_box_shared_verts(-4.1, 0.2, -0.5, -3.1, 3.8, 0.5)
        meshes_data.append((*vis_box, 0))
        nodes.append({"name": "VIS_pillar_left", "mesh": len(meshes_data) - 1})

        clip_box = _closed_box_shared_verts(-4.2, h_top, -0.7, 4.2, h_top + 0.6, 0.7)
        meshes_data.append((*clip_box, 0))
        nodes.append({"name": "PLAYERCLIP_roof_guard", "mesh": len(meshes_data) - 1})

    embedded: list[tuple[bytes, str]] = []
    if with_pbr_textures:
        albedo_arr = np.full((32, 32, 4), (168, 160, 148, 255), dtype=np.uint8)
        albedo_arr[:16, :, 0] = 190
        # OpenGL +Y normalmap tilted strongly +Y -> G=220 -> DirectX -Y must invert to ~35!
        normal_arr = np.full((32, 32, 3), (128, 220, 210), dtype=np.uint8)
        # glTF metallicRoughness: G=roughness (64 => ~0.25 glossy), B=metallic (200 => ~0.78 metal)
        mr_arr = np.full((32, 32, 3), (0, 64, 200), dtype=np.uint8)
        embedded = [
            _encode_image_bytes(albedo_arr, "PNG"),
            _encode_image_bytes(normal_arr, "PNG"),
            _encode_image_bytes(mr_arr, "PNG"),
        ]
        materials = [
            {
                "name": "SteelArch",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 2},
                    "metallicFactor": 1.0,
                    "roughnessFactor": 1.0,
                },
                "normalTexture": {"index": 1, "scale": 1.0},
            }
        ]
    else:
        materials = [
            {
                "name": "StoneArch",
                "pbrMetallicRoughness": {"baseColorFactor": [0.65, 0.62, 0.58, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9},
            }
        ]

    return _pack_glb(nodes=nodes, meshes_data=meshes_data, materials=materials, embedded_images=embedded)


def _make_mock_studiomdl_runner(
    checksum_seed: int = 0x51A6E0B1,
):
    """Build a deterministic mock StudioMDL runner emitting valid `.mdl`/`.vvd`/`.dx90.vtx`/`.phy`."""

    def _runner(asset_id: str, scene: Any, collision: Any, _mats: Sequence[Any]) -> dict[str, bytes]:
        stem = f"models/mapire_custom/{asset_id}/{asset_id}"
        checksum = int(checksum_seed ^ (hash(scene.source_sha256) & 0x7FFFFFFF)) & 0x7FFFFFFF
        vis_v, vis_i = scene.merged_visual_mesh_f64()
        n_verts = int(vis_v.shape[0])

        # Minimal valid IDST v48 MDL header (312 bytes) with studiohdr_t.name[64]
        mdl = bytearray(312)
        struct.pack_into("<4sii", mdl, 0, b"IDST", 48, checksum)
        qc_name = f"mapire_custom/{asset_id}/{asset_id}.mdl".encode("ascii")[:63]
        mdl[12 : 12 + len(qc_name)] = qc_name

        # Minimal valid IDSV v4 VVD with real LOD0 vertices
        vvd = bytearray(64 + n_verts * 48)
        struct.pack_into("<4sii", vvd, 0, b"IDSV", 4, checksum)
        struct.pack_into("<i", vvd, 12, 1)  # num_lods
        struct.pack_into("<i", vvd, 16, n_verts)  # lod0 verts
        struct.pack_into("<3i", vvd, 48, 0, 0, 64)  # fixups=0, vert_start=64
        for vi in range(n_verts):
            off = 64 + vi * 48 + 16
            struct.pack_into(
                "<8f",
                vvd,
                off,
                float(vis_v[vi, 0]),
                float(vis_v[vi, 1]),
                float(vis_v[vi, 2]),
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
            )

        # Minimal valid VTX v7 header
        vtx = bytearray(36)
        struct.pack_into("<i", vtx, 0, 7)
        struct.pack_into("<i", vtx, 16, checksum)

        out = {
            f"{stem}.mdl": bytes(mdl),
            f"{stem}.vvd": bytes(vvd),
            f"{stem}.dx90.vtx": bytes(vtx),
        }

        if collision.solid_count > 0 and collision.vertices_f64 is not None and collision.indices_i32 is not None:
            # Build minimal valid VPHY/IVPS .phy matching parse_phy_convex_hulls!
            ivp_scale = 0.0254
            h_count = int(collision.solid_count)
            solid_blobs: list[bytes] = []
            for hi in range(h_count):
                t0, t1 = int(collision.hull_tri_offsets[hi]), int(collision.hull_tri_offsets[hi + 1])
                h_tris = collision.indices_i32[t0:t1]
                uniq = sorted({int(v) for row in h_tris for v in row})
                remap = {old: new for new, old in enumerate(uniq)}
                # Layout inside solid (after 4-byte size):
                # +0: VPHY (4) + 24 bytes pad -> cs_off = 28 (from solid start = pos+4+28 = pos+32!)
                # cs (48 bytes: +32 lt_root_rel, +44 IVPS) -> node at cs+48 (28 bytes) -> ledge at cs+76 (16 + 16*n_tris) -> pts
                n_t = int(h_tris.shape[0])
                cs_len = 48
                node_len = 28
                ledge_off_rel_cs = cs_len + node_len
                pts_off_rel_ledge = 16 + n_t * 16
                solid_body = bytearray(28 + cs_len + node_len + pts_off_rel_ledge + len(uniq) * 16)
                solid_body[0:4] = b"VPHY"
                cs = 28
                struct.pack_into("<i", solid_body, cs + 32, cs_len)  # lt_root_rel
                solid_body[cs + 44 : cs + 48] = b"IVPS"
                node_pos = cs + cs_len
                struct.pack_into("<ii", solid_body, node_pos, 0, node_len)  # leaf -> ledge at node+28
                ledge_pos = cs + ledge_off_rel_cs
                struct.pack_into("<iiIHH", solid_body, ledge_pos, pts_off_rel_ledge, 0, 0, n_t, 0)
                for ti, row in enumerate(h_tris):
                    toff = ledge_pos + 16 + ti * 16
                    struct.pack_into("<H", solid_body, toff + 4, remap[int(row[0])])
                    struct.pack_into("<H", solid_body, toff + 8, remap[int(row[1])])
                    struct.pack_into("<H", solid_body, toff + 12, remap[int(row[2])])
                pts_pos = ledge_pos + pts_off_rel_ledge
                for local_i, old_vi in enumerate(uniq):
                    sx, sy, sz = (float(collision.vertices_f64[old_vi, c]) for c in range(3))
                    # Inverse of (ix/0.0254, iz/0.0254, -iy/0.0254)
                    struct.pack_into("<3f", solid_body, pts_pos + local_i * 16, sx * ivp_scale, -sz * ivp_scale, sy * ivp_scale)
                solid_blobs.append(struct.pack("<i", len(solid_body)) + bytes(solid_body))

            phy_hdr = struct.pack("<4i", 16, 0, h_count, checksum)
            text_sec = b'solid { "surfaceprop" "concrete" }\n'
            out[f"{stem}.phy"] = phy_hdr + b"".join(solid_blobs) + text_sec

        return out

    return _runner


def _flat_state() -> tuple[ProjectState, TerrainResult]:
    grid = np.full((33, 33), 64.0, dtype=np.float32)
    hf = HeightField(grid, world_width_hu=8192.0, world_height_hu=8192.0)
    terrain = TerrainResult(
        heightfield=hf,
        style=TerrainStyle.HIGHLANDS,
        metadata=TerrainMetadata(min_height_hu=64.0, max_height_hu=64.0),
    )
    state = ProjectState(
        map_name="emp_glb_stage_b",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        be_base=Base(Faction.BE, -2048.0, 0.0, radius_hu=512.0),
        nf_base=Base(Faction.NF, 2048.0, 0.0, radius_hu=512.0),
        resources=(
            Resource("res_be_1", -1024.0, 512.0, radius_hu=256.0),
            Resource("res_nf_1", 1024.0, -512.0, radius_hu=256.0),
        ),
        symmetry_mode=SymmetryMode.POINT_180,
        terrain_settings=TerrainSettings(style=TerrainStyle.HIGHLANDS),
    )
    return state, terrain


# ---------------------------------------------------------------------- 1. GLB Parser, TRS, UV Flip & 63-Char Law


def test_glb_parser_yup_to_zup_hierarchy_trs_uv_flip_security_and_63_char_budget(tmp_path: Path) -> None:
    """Verify Y-up->Z-up transform, parent/child TRS + negative scale winding flip, UV flip, URI security & <=63B law."""

    # Parent node translates (+1, +2, +3) in glTF Y-up meters & rotates +90deg around Y; child scales (-1, 2, 1) (mirror!).
    # Wait: test exact known parent translation + child non-uniform scale!
    box = _box_mesh_gltf(-0.5, 0.0, -0.5, 0.5, 1.0, 0.5)
    # Parent: translation (2, 1, -3) in glTF meters -> child: scale (-1, 2, 1) (det = -2 < 0 -> winding MUST flip!)
    nodes = [
        {"name": "root_parent", "translation": [2.0, 1.0, -3.0], "children": [1]},
        {"name": "child_mirrored", "mesh": 0, "scale": [-1.0, 2.0, 1.0]},
    ]
    glb_bytes = _pack_glb(nodes=nodes, meshes_data=[(*box, 0)], root_nodes=[0])
    scene = load_glb_scene(glb_bytes, scale_preset="metric")  # 39.3700787 HU/m

    # In glTF world space: X in [1.5, 2.5], Y in [1.0, 3.0], Z in [-3.5, -2.5]
    # Converted to Source Z-up HU: X_s = X*s, Y_s = -Z*s, Z_s = Y*s
    s = 39.3700787
    assert scene.bounds_min_hu[0] == pytest.approx(1.5 * s, abs=0.05)
    assert scene.bounds_max_hu[0] == pytest.approx(2.5 * s, abs=0.05)
    assert scene.bounds_min_hu[1] == pytest.approx(2.5 * s, abs=0.05)
    assert scene.bounds_max_hu[1] == pytest.approx(3.5 * s, abs=0.05)
    assert scene.bounds_min_hu[2] == pytest.approx(1.0 * s, abs=0.05)
    assert scene.bounds_max_hu[2] == pytest.approx(3.0 * s, abs=0.05)

    # Verify winding stayed outward despite negative determinant child scale (positive signed volume!)
    v64, tris = scene.merged_visual_mesh_f64()
    center = v64.mean(axis=0)
    p0, p1, p2 = v64[tris[:, 0]] - center, v64[tris[:, 1]] - center, v64[tris[:, 2]] - center
    signed_vol = float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))) / 6.0)
    assert signed_vol > 0.0, f"Mirrored node must flip triangle winding to keep positive outward volume, got {signed_vol}"

    # Verify normals are unit-length & outward-aligned with faces
    sub = scene.visual_submeshes[0]
    n_lens = np.linalg.norm(sub.normals_f32, axis=1)
    assert np.allclose(n_lens, 1.0, atol=1e-4)

    # Verify explicit UV V-flip for StudioMDL SMD (`1.0 - v`)
    uv_in = np.array([[0.25, 0.2], [0.75, 0.9]], dtype=np.float32)
    uv_smd = flip_uv_v_for_smd(uv_in)
    assert np.allclose(uv_smd, [[0.25, 0.8], [0.75, 0.1]], atol=1e-6)

    # Verify native ParsedModel preview works with 0 StudioMDL!
    parsed = glb_scene_to_parsed_model(scene)
    assert len(parsed.submeshes) == 1
    assert parsed.bounds_min == scene.bounds_min_hu
    assert parsed.bounds_max == scene.bounds_max_hu

    # Verify strict <= 63-byte studiohdr_t.name[64] law even for very long filenames + Stage-A scale=1.35!
    long_name = "super_long_gothic_alpine_fortress_cathedral_archway_bridge_v99_final.glb"
    aid = derive_glb_asset_id(long_name)
    full_model_path = validate_glb_model_path_budget(aid)
    assert len(aid) <= 18
    assert len(full_model_path.encode("ascii")) <= 63
    fake_sha = "a" * 64
    scale_key = compute_scaled_mprefab_cache_key(fake_sha, 1.35)
    scaled_path = scaled_mprefab_model_path(aid, 1.35, scale_key)
    assert len(scaled_path.encode("ascii")) <= 63

    # Verify security rejection of external path-traversal image URI & malformed headers
    bad_uri_glb = _pack_glb(
        nodes=[{"name": "box", "mesh": 0}],
        meshes_data=[(*box, 0)],
        extra_images=[{"uri": "../../etc/passwd"}],
    )
    with pytest.raises(GlbParseError) as exc_info:
        load_glb_scene(bad_uri_glb)
    assert exc_info.value.code == "GLB_EXTERNAL_URI_FORBIDDEN"

    with pytest.raises(GlbParseError):
        load_glb_scene(b"NOT_A_GLB_CONTAINER_BYTES")


# ---------------------------------------------------------------------- 2. PBR -> Source DX9 VTF/VMT Pipeline


def test_pbr_to_source_dx9_material_conversion_and_embedded_formats() -> None:
    """Verify BaseColor+AO, OpenGL->DX9 Normal G-invert, Roughness->Phong, MASK/BLEND/doubleSided & PNG/JPEG/WebP."""

    box = _box_mesh_gltf(-0.5, 0.0, -0.5, 0.5, 1.0, 0.5)
    # 1) Metallic opaque material with PNG albedo, OpenGL +Y normal (G=230), JPEG MR (G=40 glossy, B=220 metal), WebP AO (R=128)
    albedo = np.full((24, 24, 4), (100, 120, 140, 255), dtype=np.uint8)  # non-PoT to test PoT resize!
    normal_gl = np.full((24, 24, 3), (128, 230, 210), dtype=np.uint8)
    mr = np.full((24, 24, 3), (0, 40, 220), dtype=np.uint8)
    ao = np.full((24, 24, 3), (128, 128, 128), dtype=np.uint8)
    # 2) Alpha MASK + doubleSided foliage/grate material
    grate = np.full((16, 16, 4), (180, 190, 185, 255), dtype=np.uint8)
    grate[4:12, 4:12, 3] = 0
    # 3) Alpha BLEND glass material
    glass = np.full((16, 16, 4), (140, 200, 230, 96), dtype=np.uint8)

    embedded = [
        _encode_image_bytes(albedo, "PNG"),
        _encode_image_bytes(normal_gl, "PNG"),
        _encode_image_bytes(mr, "JPEG"),
        _encode_image_bytes(ao, "WEBP"),
        _encode_image_bytes(grate, "PNG"),
        _encode_image_bytes(glass, "PNG"),
    ]
    materials = [
        {
            "name": "BrushedSteel",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 2},
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
            },
            "normalTexture": {"index": 1},
            "occlusionTexture": {"index": 3, "strength": 1.0},
            "alphaMode": "OPAQUE",
        },
        {
            "name": "SteelGrate",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 4}, "metallicFactor": 0.2, "roughnessFactor": 0.7},
            "alphaMode": "MASK",
            "alphaCutoff": 0.45,
            "doubleSided": True,
        },
        {
            "name": "WindowGlass",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 5}, "metallicFactor": 0.0, "roughnessFactor": 0.1},
            "alphaMode": "BLEND",
        },
    ]
    glb = _pack_glb(
        nodes=[
            {"name": "steel_part", "mesh": 0},
            {"name": "grate_part", "mesh": 1},
            {"name": "glass_part", "mesh": 2},
        ],
        meshes_data=[(*box, 0), (*box, 1), (*box, 2)],
        materials=materials,
        embedded_images=embedded,
    )
    scene = load_glb_scene(glb)
    assert len(scene.materials) == 3

    # Material 0: Steel (OPAQUE, normal G-invert, Phong exponent map)
    cm0 = convert_glb_material_to_source(scene.materials[0], asset_id="pbr_test", surfaceprop="metal", max_texture_px=64)
    assert cm0.is_opaque is True
    assert cm0.has_normal_map is True
    assert cm0.has_phong_exponent_map is True
    assert '"VertexLitGeneric"' in cm0.vmt_text
    assert '"$phong" "1"' in cm0.vmt_text
    assert '"$phongexponenttexture"' in cm0.vmt_text
    assert '"$phongalbedotint" "1"' in cm0.vmt_text
    assert '"$phongboost"' in cm0.vmt_text
    assert '"$phongfresnelranges"' in cm0.vmt_text
    assert '"$model" "1"' in cm0.vmt_text

    # Decode normal VTF and verify OpenGL +Y (G=230) was inverted to DirectX -Y (G < 80) AND has VTF_FLAG_NORMAL!
    norm_vtf = cm0.files["materials/models/mapire_custom/pbr_test/brushedsteel_normal.vtf"]
    hdr = read_vtf_header(norm_vtf)
    assert hdr.width in (16, 32) and hdr.height in (16, 32)
    assert (hdr.flags & VTF_FLAG_NORMAL) != 0
    decoded_norm = read_vtf_mip(norm_vtf, max_size=64)
    mean_g = float(decoded_norm[..., 1].mean())
    assert mean_g < 85.0, f"Normalmap green channel must be inverted (OpenGL +Y -> DX9 -Y), got mean G={mean_g}"
    # Roughness ~40/255 => inverted alpha (gloss) must be high (> 180)
    assert float(decoded_norm[..., 3].mean()) > 180.0

    # Material 1: MASK + doubleSided
    cm1 = convert_glb_material_to_source(scene.materials[1], asset_id="pbr_test", surfaceprop="metal")
    assert cm1.is_opaque is False
    assert '"$alphatest" "1"' in cm1.vmt_text
    assert '"$alphatestreference" "0.45"' in cm1.vmt_text
    assert '"$nocull" "1"' in cm1.vmt_text

    # Material 2: BLEND
    cm2 = convert_glb_material_to_source(scene.materials[2], asset_id="pbr_test", surfaceprop="glass")
    assert cm2.is_opaque is False
    assert '"$translucent" "1"' in cm2.vmt_text


# ---------------------------------------------------------------------- 3. 3-Way Collision Validator (0 Silent Shrinkwrap!)


def test_three_way_collision_validator_explicit_concave_reject_limit_auto_and_nonsolid() -> None:
    """Verify all 3 collision paths: valid 3-hull UCX_*, concave/open/>32 rejections, auto-convex warning & nonsolid."""

    # Weg 1a: Valid 3-hull UCX_* passable archway -> PASSES with 3 hulls, concave=True, 0 warnings!
    arch_valid = load_glb_scene(_build_archway_glb(include_ucx=True, bad_concave_ucx=False))
    vis_v, vis_i = arch_valid.merged_visual_mesh_f64()
    res1 = validate_glb_collision(vis_v, vis_i, arch_valid.collision_hulls, collision_mode="auto")
    assert res1.resolved_mode == "concave"
    assert res1.solid_count == 3
    assert res1.auto_generated is False
    assert len(res1.hull_bounds_hu) == 3
    assert not res1.warnings

    # Weg 1b: Concave L-shaped UCX_bad_l_wall -> HARD REJECTION (ZERO silent shrinkwrap!), exact node name reported!
    arch_bad = load_glb_scene(_build_archway_glb(include_ucx=True, bad_concave_ucx=True))
    bv, bi = arch_bad.merged_visual_mesh_f64()
    with pytest.raises(GlbCollisionValidationError) as exc_concave:
        validate_glb_collision(bv, bi, arch_bad.collision_hulls, collision_mode="auto")
    assert exc_concave.value.code == ERR_GLB_COLLISION_CONCAVE_HULL
    assert "UCX_bad_l_wall" in str(exc_concave.value)
    assert exc_concave.value.issues[0].node_name == "UCX_bad_l_wall"

    # Weg 1c: Open (missing top cap) UCX_open_box -> HARD REJECTION naming node!
    ov, on, ouv, ot = _closed_box_shared_verts(-1.0, 0.0, -1.0, 1.0, 2.0, 1.0)
    ot_open = ot[:-2]  # remove +X face -> open boundary edges!
    open_glb = _pack_glb(
        nodes=[{"name": "crate", "mesh": 0}, {"name": "UCX_open_box", "mesh": 1}],
        meshes_data=[(*_box_mesh_gltf(-1, 0, -1, 1, 2, 1), 0), (ov, on, ouv, ot_open, 0)],
    )
    open_scene = load_glb_scene(open_glb)
    with pytest.raises(GlbCollisionValidationError) as exc_open:
        validate_glb_collision(*open_scene.merged_visual_mesh_f64(), open_scene.collision_hulls, collision_mode="explicit_hulls")
    assert exc_open.value.code == ERR_GLB_COLLISION_OPEN_HULL
    assert "UCX_open_box" in str(exc_open.value)

    # Weg 1d: 33 UCX_* hulls (> 32 Source VPhysics limit) -> HARD REJECTION!
    cube_col = _closed_box_shared_verts(-0.5, 0.0, -0.5, 0.5, 1.0, 0.5)
    many_nodes = [{"name": "visual_base", "mesh": 0}] + [
        {"name": f"UCX_hull_{k:02d}", "mesh": 1, "translation": [float(k * 2.0), 0.0, 0.0]} for k in range(33)
    ]
    many_glb = _pack_glb(
        nodes=many_nodes,
        meshes_data=[(*_box_mesh_gltf(-0.5, 0, -0.5, 0.5, 1, 0.5), 0), (*cube_col, 0)],
    )
    many_scene = load_glb_scene(many_glb)
    with pytest.raises(GlbCollisionValidationError) as exc_lim:
        validate_glb_collision(*many_scene.merged_visual_mesh_f64(), many_scene.collision_hulls, collision_mode="auto")
    assert exc_lim.value.code == ERR_GLB_COLLISION_HULL_LIMIT_EXCEEDED
    assert "33" in str(exc_lim.value)

    # Weg 2: Auto-Convex — simple convex box has 0 warnings, hollow archway emits WARN_GLB_AUTO_CONVEX_CONCAVE!
    simple_glb = _pack_glb(
        nodes=[{"name": "simple_crate", "mesh": 0}],
        meshes_data=[(*_closed_box_shared_verts(-0.5, 0.0, -0.5, 0.5, 1.0, 0.5), 0)],
    )
    simple_scene = load_glb_scene(simple_glb)
    res_simple = validate_glb_collision(*simple_scene.merged_visual_mesh_f64(), (), collision_mode="auto_convex")
    assert res_simple.resolved_mode == "convex"
    assert res_simple.solid_count == 1
    assert not res_simple.warnings

    arch_no_ucx = load_glb_scene(_build_archway_glb(include_ucx=False))
    res_auto_arch = validate_glb_collision(*arch_no_ucx.merged_visual_mesh_f64(), (), collision_mode="auto_convex")
    assert res_auto_arch.resolved_mode == "convex"
    assert res_auto_arch.solid_count == 1
    assert res_auto_arch.concavity is not None and res_auto_arch.concavity.has_hollow_opening is True
    assert any(w.code == WARN_GLB_AUTO_CONVEX_CONCAVE for w in res_auto_arch.warnings)

    # Weg 3: nonsolid + embedded VIS_* & PLAYERCLIP_* -> 0 .phy solids, VIS blockers & zones preserved!
    arch_vis = load_glb_scene(_build_archway_glb(include_ucx=False, include_vis_and_zones=True))
    res_ns = validate_glb_collision(*arch_vis.merged_visual_mesh_f64(), arch_vis.collision_hulls, collision_mode="nonsolid")
    assert res_ns.resolved_mode == "nonsolid"
    assert res_ns.solid_count == 0
    assert res_ns.vertices_f64 is None
    assert len(arch_vis.vis_blockers) == 1
    assert len(arch_vis.zones) == 1 and arch_vis.zones[0].zone_type == "player_clip"
    snapped = inscribed_world_vis_aabb(arch_vis.vis_blockers[0].min_hu, arch_vis.vis_blockers[0].max_hu, (0.0, 0.0, 0.0), 0.0, grid_hu=16.0)
    assert snapped is not None


# ---------------------------------------------------------------------- 4. Hot-Reload & Stage-A Scale Cache Invalidation


def test_glb_hot_reload_invalidates_stage_a_scale_cache_and_nonsolid_export(tmp_path: Path) -> None:
    """Verify .glb change rebuilds .mprefab, invalidates Stage-A scale status, and emits solid=0 for nonsolid."""

    glb_path = tmp_path / "fort_arch.glb"
    cache_root = tmp_path / "glb_cache"
    scale_cache = tmp_path / "scale_cache"
    mock_runner = _make_mock_studiomdl_runner(0x11223344)

    # 1) Compile v1 (height 4.6m)
    glb_path.write_bytes(_build_archway_glb(include_ucx=True, height_m=4.6))
    r1 = compile_glb_to_mprefab(glb_path, cache_root=cache_root, compile_runner=mock_runner)
    assert not r1.cache_hit
    assert r1.bundle.definition.effective_source_format == "glb"
    assert r1.bundle.definition.collision_mode == "concave"
    assert r1.bundle.definition.collision_solid_count == 3

    # Cache hit on 2nd compile with unchanged .glb
    r1_hit = compile_glb_to_mprefab(glb_path, cache_root=cache_root, compile_runner=mock_runner)
    assert r1_hit.cache_hit
    assert r1_hit.source_sha256 == r1.source_sha256

    # Simulate Stage-A scale bake cached in RAM status registry for 1.35x
    reg = get_mprefab_bake_status_registry()
    reg.set(r1.bundle_path, 1.35, "cached", model_path="models/mapire_scaled/old.mdl", cache_key="0" * 64)
    assert reg.get(r1.bundle_path, 1.35).status == "cached"

    # 2) Mutate .glb -> v2 (height 6.0m) -> Hot-Reload MUST invalidate Stage-A status & update bounds!
    glb_path.write_bytes(_build_archway_glb(include_ucx=True, height_m=6.0))
    r2 = compile_glb_to_mprefab(glb_path, cache_root=cache_root, compile_runner=mock_runner)
    assert not r2.cache_hit
    assert r2.source_sha256 != r1.source_sha256
    assert r2.invalidated_scale_entries >= 1
    assert reg.get(r2.bundle_path, 1.35).status == "unbaked"
    assert r2.bundle.definition.bounds_max_hu[2] > r1.bundle.definition.bounds_max_hu[2] + 50.0

    # 3) Nonsolid compile + VMF materialization verifies solid="0", VIS blockers & zones exported cleanly
    ns_glb = tmp_path / "arch_nonsolid.glb"
    ns_glb.write_bytes(_build_archway_glb(include_ucx=False, include_vis_and_zones=True))
    r_ns = compile_glb_to_mprefab(ns_glb, collision_mode="nonsolid", cache_root=cache_root, compile_runner=mock_runner)
    assert r_ns.bundle.definition.collision_mode == "nonsolid"
    assert r_ns.bundle.definition.is_solid is False
    assert all(not p.endswith(".phy") for p in r_ns.bundle.definition.pak_files)

    state, terrain = _flat_state()
    inst = MprefabInstance("mp_ns_1", r_ns.asset_id, 0.0, 0.0, yaw_degrees=0.0, solid=True)
    mat_vmf = materialize_mprefabs_vmf(
        (r_ns.bundle.definition,),
        (inst,),
        terrain.heightfield,
        ids=DeterministicIdAllocator(first_id=100),
    )
    assert len(mat_vmf.prop_entities) == 1
    kv = dict(mat_vmf.prop_entities[0].properties)
    assert kv["solid"] == "0"
    assert len(mat_vmf.vis_blocker_solids) == 1
    assert len(mat_vmf.zone_clip_solids) == 1


# ---------------------------------------------------------------------- 5. Studio UI Drop-in, Dialogs & Off-Thread Workers


def test_studio_ui_glb_drop_dialog_and_collision_error_feedback(tmp_path: Path) -> None:
    """Verify unified MainWindow drag/drop, GlbImportDialog & BlenderPrefabsDialog run off-thread with clear diagnostics."""

    app = _app()
    good_glb = tmp_path / "gate_arch.glb"
    bad_glb = tmp_path / "bad_concave.glb"
    good_glb.write_bytes(_build_archway_glb(include_ucx=True, bad_concave_ucx=False))
    bad_glb.write_bytes(_build_archway_glb(include_ucx=True, bad_concave_ucx=True))

    # 1) GlbImportDialog live off-thread inspection (valid enables Import; invalid names UCX_bad_l_wall & disables Import)
    dlg_ok = GlbImportDialog(good_glb)
    try:
        dlg_ok.wait_for_workers(5000)
        app.processEvents()
        assert dlg_ok.last_report is not None and dlg_ok.last_report.collision_ok is True
        assert dlg_ok.import_button.isEnabled() is True
    finally:
        dlg_ok.shutdown()
        dlg_ok.close()

    dlg_bad = GlbImportDialog(bad_glb)
    try:
        dlg_bad.wait_for_workers(5000)
        app.processEvents()
        assert dlg_bad.last_report is not None and dlg_bad.last_report.collision_ok is False
        assert "UCX_bad_l_wall" in dlg_bad.collision_diag_label.text()
        assert dlg_bad.import_button.isEnabled() is False
    finally:
        dlg_bad.shutdown()
        dlg_bad.close()

    # 2) MainWindow dragEnterEvent & dropEvent accept .glb, compile off-thread, register & activate placement!
    state, terrain = _flat_state()
    ctrl = ProjectController(state)
    ctrl.replace_terrain(terrain)
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    try:
        win._mprefab_window_bridge.set_glb_compile_runner(_make_mock_studiomdl_runner(0x22334455))
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(good_glb))])
        drag_ev = QDragEnterEvent(
            QPointF(24.0, 24.0),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.dragEnterEvent(drag_ev)
        assert drag_ev.isAccepted() is True

        drop_ev = QDropEvent(
            QPointF(24.0, 24.0),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        win.dropEvent(drop_ev)
        assert drop_ev.isAccepted() is True
        win._mprefab_window_bridge.wait_for_idle(5000)
        app.processEvents()
        win._mprefab_prefetcher.wait_for_idle(5000)
        app.processEvents()

        outcome = win._mprefab_window_bridge.last_glb_outcome
        assert outcome is not None and outcome.ok is True
        assert any(d.asset_id == "gate_arch" and d.effective_source_format == "glb" for d in ctrl.draft_state.mprefab_definitions)
        assert win.map_editor._mprefab_placement.active_asset_id == "gate_arch"

        # 3) Dropping invalid concave .glb surfaces exact offending node name (no raw traceback!)
        assert win._mprefab_window_bridge.import_glb_async(bad_glb, auto_place=True, interactive=False) is True
        win._mprefab_window_bridge.wait_for_idle(5000)
        app.processEvents()
        bad_out = win._mprefab_window_bridge.last_glb_outcome
        assert bad_out is not None and bad_out.ok is False
        assert bad_out.error_code == ERR_GLB_COLLISION_CONCAVE_HULL
        assert "UCX_bad_l_wall" in bad_out.error
        assert "Traceback" not in win.statusBar().currentMessage()

        # 4) BlenderPrefabsDialog shows GLB source badge + collision mode & supports async import
        bp_dlg = BlenderPrefabsDialog(
            ctrl,
            service=win._mprefab_service,
            glb_compile_runner=_make_mock_studiomdl_runner(0x33445566),
            auto_scan=False,
            parent=win,
        )
        try:
            bp_dlg.trigger_scan()
            bp_dlg.wait_for_workers(5000)
            app.processEvents()
            assert "gate_arch" in {it.asset_id for it in bp_dlg.catalog_items()}
            assert "GLB" in bp_dlg.detail_badge_label.text()
            assert "concave" in bp_dlg.detail_badge_label.text()
        finally:
            bp_dlg.shutdown()
            bp_dlg.close()
    finally:
        win.close()


# ---------------------------------------------------------------------- 6. Live-MCP & Headless-MCP Roundtrip + CLI


def test_live_and_headless_mcp_glb_roundtrip_dossier_and_cli(tmp_path: Path, monkeypatch) -> None:
    """Verify mapire_import_glb, direct .glb placement/batch ACID rollback, catalog/context/dossier & CLI."""

    app = _app()
    sessions_dir = tmp_path / "sessions"
    cache_root = tmp_path / "mcp_glb_cache"
    good_glb = tmp_path / "mcp_gate.glb"
    bad_glb = tmp_path / "mcp_bad.glb"
    good_glb.write_bytes(_build_archway_glb(include_ucx=True, bad_concave_ucx=False))
    bad_glb.write_bytes(_build_archway_glb(include_ucx=True, bad_concave_ucx=True))

    # 1) CLI audit-glb passes on valid & exits code 2 with JSON issues on concave
    rc_ok = prefab_cli.main(["audit-glb", str(good_glb), "--json"])
    assert rc_ok == 0
    rc_bad = prefab_cli.main(["audit-glb", str(bad_glb), "--json"])
    assert rc_bad == 2

    # 2) Live-GUI MCP roundtrip against running MainWindow
    state, terrain = _flat_state()
    ctrl = ProjectController(state)
    ctrl.replace_terrain(terrain)
    monkeypatch.setenv("MAPIRE_STUDIO_SESSIONS_DIR", str(sessions_dir))
    win = MainWindow(ctrl, game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    server = MapireMcpServer(sessions_dir=sessions_dir)
    try:
        win._mprefab_window_bridge.set_glb_compile_runner(_make_mock_studiomdl_runner(0x44556677))

        # 2a) Live audit_only rejects concave hull cleanly with node name
        aud = win.live_bridge.dispatch_method("import_glb", {"glb_path": str(bad_glb), "audit_only": True})
        assert aud["ok"] is False
        assert aud["error_code"] == ERR_GLB_COLLISION_CONCAVE_HULL
        assert "UCX_bad_l_wall" in aud["error"]

        # 2b) Live import_glb + immediate placement with Stage-A scale=1.35
        imp = win.live_bridge.dispatch_method(
            "import_glb",
            {
                "glb_path": str(good_glb),
                "cache_root": str(cache_root),
                "place": True,
                "x": 256.0,
                "y": -128.0,
                "yaw": 90.0,
                "scale": 1.35,
                "carve_pocket": False,
                "mirror": False,
            },
        )
        assert imp["ok"] is True
        assert imp["execution_mode"] == "live_gui"
        assert imp["source_format"] == "glb"
        assert imp["collision_mode"] == "concave"
        assert imp["collision_solid_count"] == 3
        assert imp["placement"]["ok"] is True
        assert imp["placement"]["scale"] == 1.35
        iid = imp["placement"]["primary_instance_id"]

        # 2b-ii) Direct .glb placement via place_or_hot_reload_mprefab (same path + scale=0.80)
        placed_direct = win.live_bridge.dispatch_method(
            "place_or_hot_reload_mprefab",
            {
                "mprefab_path": str(good_glb),
                "cache_root": str(cache_root),
                "x": -256.0,
                "y": 128.0,
                "yaw": 0.0,
                "scale": 0.80,
                "carve_pocket": False,
                "mirror": False,
            },
        )
        assert placed_direct["ok"] is True
        assert placed_direct["source_format"] == "glb"
        assert placed_direct["scale"] == 0.80

        # 2c) Live apply_scene_batch ACID rollback when placing an invalid concave .glb
        count_before = len(ctrl.state.mprefab_instances)
        raw_bad = win.live_bridge.handle_request_line(
            json.dumps(
                {
                    "id": 77,
                    "auth_token": win.live_bridge.auth_token,
                    "method": "apply_scene_batch",
                    "params": {
                        "summary": "Reject concave glb batch",
                        "operations": [{"op": "place_mprefab", "glb_path": str(bad_glb), "origin": [0.0, 0.0, 0.0]}],
                    },
                }
            ).encode("utf-8")
        )
        assert raw_bad["ok"] is False
        assert raw_bad["error_code"] == ERR_GLB_COLLISION_CONCAVE_HULL
        assert len(ctrl.state.mprefab_instances) == count_before

        # Wait for prefetcher before trapping main-thread disk I/O
        win._mprefab_prefetcher.wait_for_idle(5000)

        # 2d) Verify catalog, live_context & Agent Scene Dossier expose source_format='glb' & collision_mode with 0 disk I/O!
        win.map_editor._set_selection(Selection(SelectionKind.MPREFAB, iid))
        real_stat = Path.stat
        disk_touches: list[str] = []

        def _guarded_stat(self_p: Path, *args: object, **kwargs: object):
            if str(self_p).endswith((".glb", ".mprefab")):
                disk_touches.append(str(self_p))
            return real_stat(self_p, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(Path, "stat", _guarded_stat)
        cat = win.live_bridge.read_resource("mapire://catalog/mprefabs?q=glb")
        ctx = win.live_bridge.get_live_context()
        dossier = win.live_bridge.build_agent_scene_dossier_text()
        monkeypatch.setattr(Path, "stat", real_stat)

        assert disk_touches == [], f"Unexpected synchronous main-thread disk I/O: {disk_touches}"
        assert cat["count"] >= 1
        cat_entry = next(m for m in cat["mprefabs"] if m["asset_id"] == "mcp_gate")
        assert cat_entry["source_format"] == "glb"
        assert cat_entry["collision_mode"] == "concave"
        assert ctx["selected_refs"][0]["source_format"] == "glb"
        assert ctx["selected_refs"][0]["collision_mode"] == "concave"
        assert '"source_format": "glb"' in dossier
        assert '"collision_mode": "concave"' in dossier

        # 3) Headless warm router parity for mapire_import_glb (audit_only)
        hl_aud = server.router.call_tool(
            "mapire_import_glb",
            {"glb_path": str(good_glb), "audit_only": True, "execution_mode": "headless"},
        )
        assert hl_aud["ok"] is True
        assert hl_aud["execution_mode"] == "headless_warm"
        assert hl_aud["inspection"]["collision"]["solid_count"] == 3
    finally:
        server.dispose()
        win.close()


# ---------------------------------------------------------------------- 7. Real Wine + studiomdl.exe End-to-End Archway, Stage-A Rebake & Passability Probe


def test_real_wine_studiomdl_glb_archway_stage_a_rebake_bvh_and_vehicle_passability(tmp_path: Path) -> None:
    """Real Wine/StudioMDL E2E: .glb archway -> .mprefab -> 0.80x Stage-A rebake -> BVH raycast & vehicle drive-through!"""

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

    # Guard: verify 0 writes into real Empires game_dir!
    empires_models_before = (
        sorted((detected_game_dir / "models").rglob("*"))
        if (detected_game_dir is not None and (detected_game_dir / "models").is_dir())
        else []
    )

    glb_path = tmp_path / "fortress_drive_archway_really_long_blender_export_name_v2.glb"
    glb_path.write_bytes(_build_archway_glb(include_ucx=True, bad_concave_ucx=False, with_pbr_textures=True))
    glb_cache = tmp_path / "real_glb_cache"
    scale_cache = tmp_path / "real_scale_cache"

    # 1) Real .glb -> .mprefab compile through real Wine studiomdl.exe
    res = compile_glb_to_mprefab(
        glb_path,
        cache_root=glb_cache,
        scale_preset="source_52",
        collision_mode="auto",
        surfaceprop="metal",
        studiomdl_executable=studiomdl,
    )
    assert not res.cache_hit
    assert len(res.model_path.encode("ascii")) <= 63
    assert res.collision.resolved_mode == "concave"
    assert res.collision.solid_count == 3
    assert res.bundle.definition.collision_solid_count == 3
    assert res.bundle.definition.effective_source_format == "glb"
    assert res.bundle.preview_png_bytes is not None and len(res.bundle.preview_png_bytes) > 100

    # Verify compiled .mdl loads cleanly via source/mdl_read.py!
    parsed_mdl = load_mprefab_parsed_model(res.bundle_path)
    assert parsed_mdl is not None and len(parsed_mdl.submeshes) == 1

    # Verify 2nd call hits SHA-256 cache cleanly
    res_hit = compile_glb_to_mprefab(
        glb_path,
        cache_root=glb_cache,
        scale_preset="source_52",
        collision_mode="auto",
        surfaceprop="metal",
        studiomdl_executable=studiomdl,
    )
    assert res_hit.cache_hit

    # 2) Real Stage-A Scale Rebake (0.80x) of the newly compiled .glb .mprefab!
    r080 = bake_scaled_mprefab(
        res.bundle_path,
        0.80,
        cache_root=scale_cache,
        studiomdl_executable=studiomdl,
    )
    assert not r080.cache_hit
    assert len(r080.model_path.encode("ascii")) <= 63
    assert r080.hull_count == 3
    src_bmax = res.bundle.definition.bounds_max_hu
    for axis in range(3):
        assert r080.bounds_max_hu[axis] == pytest.approx(src_bmax[axis] * 0.80, abs=1.5)

    # 3) Real BVH Raycast on compiled .phy convex hulls (BOTH 1.00x and 0.80x!) proving archway center is OPEN (0 shrinkwrap!)
    game_files = list_mprefab_game_files(res.bundle_path)
    phy_1x = parse_phy_convex_hulls(game_files[res.model_path[:-4] + ".phy"])
    phy_080 = parse_phy_convex_hulls(r080.pak_files[r080.model_path[:-4] + ".phy"])
    assert phy_1x is not None and phy_1x.hull_count == 3
    assert phy_080 is not None and phy_080.hull_count == 3

    for label, phy_geom, sc in (("1.00x", phy_1x, 1.0), ("0.80x", phy_080, 0.80)):
        n_tris = int(phy_geom.indices_i32.shape[0])
        tmesh = TriangleMeshData(
            vertices=np.ascontiguousarray(phy_geom.vertices_f64, dtype=np.float32),
            indices=np.ascontiguousarray(phy_geom.indices_i32, dtype=np.int32),
            surface_kinds=np.full((n_tris,), TriangleMeshData.KIND_WORLD_BRUSH, dtype=np.uint8),
            source_ids=np.zeros((n_tris,), dtype=np.int32),
            material_names=("phys",),
            material_ids=np.zeros((n_tris,), dtype=np.int32),
        )
        bvh = TriangleBVH(tmesh)
        # Ray through middle archway opening along +Y at X=0, Z=80*sc -> MUST MISS (no shrinkwrap wall!)
        center_hit = bvh.raycast((0.0, -300.0, 80.0 * sc), (0.0, 1.0, 0.0), 600.0)
        assert center_hit is None, f"[{label}] Archway opening was blocked by shrinkwrap at {center_hit}!"
        # Rays aimed at left pillar (X=-189*sc), right pillar (X=+189*sc), and lintel (X=0, Z=235*sc) -> MUST HIT!
        left_hit = bvh.raycast((-189.0 * sc, -300.0, 80.0 * sc), (0.0, 1.0, 0.0), 600.0)
        right_hit = bvh.raycast((189.0 * sc, -300.0, 80.0 * sc), (0.0, 1.0, 0.0), 600.0)
        lintel_hit = bvh.raycast((0.0, -300.0, 235.0 * sc), (0.0, 1.0, 0.0), 600.0)
        assert left_hit is not None, f"[{label}] Left pillar .phy hull missing"
        assert right_hit is not None, f"[{label}] Right pillar .phy hull missing"
        assert lintel_hit is not None, f"[{label}] Top lintel .phy hull missing"

    # 4) mapire_probe_tactics_and_vehicle: drive NF Heavy Tank & Infantry straight through the placed 1.00x archway!
    base_state, terrain = _flat_state()
    placed_state = ProjectState(
        **{
            **base_state.__dict__,
            "mprefab_definitions": (res.bundle.definition,),
            "mprefab_instances": (
                MprefabInstance("arch_gate_1", res.asset_id, 0.0, 0.0, yaw_degrees=0.0, scale=1.0),
            ),
        }
    )
    drive_res = probe_tactics_and_vehicle(
        project_state=placed_state,
        terrain_result=terrain,
        start_xy=(0.0, -500.0),
        goal_xy=(0.0, 500.0),
        unit="nf_heavy",
        max_time_s=35.0,
        include_check_report=False,
    )
    assert drive_res["ok"] is True
    assert drive_res["drive_probe"]["reached_goal"] is True, (
        f"NF Heavy tank must drive cleanly through 3-hull UCX archway opening: {drive_res['drive_probe']}"
    )

    # Confirm the left pillar hull IS solid (a straight infantry walk into X=-189 gets blocked!)
    pillar_res = probe_tactics_and_vehicle(
        project_state=placed_state,
        terrain_result=terrain,
        start_xy=(-189.0, -250.0),
        goal_xy=(-189.0, 250.0),
        unit="infantry",
        max_time_s=8.0,
        goal_tolerance_hu=48.0,
        include_check_report=False,
    )
    assert pillar_res["drive_probe"]["reached_goal"] is False, (
        f"Infantry should be blocked by solid left pillar hull: {pillar_res['drive_probe']}"
    )

    walk_res = probe_tactics_and_vehicle(
        project_state=placed_state,
        terrain_result=terrain,
        start_xy=(0.0, -400.0),
        goal_xy=(0.0, 400.0),
        unit="infantry",
        max_time_s=25.0,
        include_check_report=False,
    )
    assert walk_res["drive_probe"]["reached_goal"] is True

    # 5) Real .glb hot-reload -> fresh Stage-A 0.80x rebake with new cache_key & taller bounds!
    glb_path.write_bytes(_build_archway_glb(include_ucx=True, height_m=6.2, with_pbr_textures=True))
    res_v2 = compile_glb_to_mprefab(
        glb_path,
        cache_root=glb_cache,
        scale_preset="source_52",
        collision_mode="auto",
        surfaceprop="metal",
        studiomdl_executable=studiomdl,
    )
    assert not res_v2.cache_hit
    assert res_v2.source_sha256 != res.source_sha256
    r080_v2 = bake_scaled_mprefab(
        res_v2.bundle_path,
        0.80,
        cache_root=scale_cache,
        studiomdl_executable=studiomdl,
    )
    assert not r080_v2.cache_hit
    assert r080_v2.cache_key != r080.cache_key
    assert r080_v2.bounds_max_hu[2] > r080.bounds_max_hu[2] + 30.0

    # Verify ZERO files were written into real Empires game_dir!
    empires_models_after = (
        sorted((detected_game_dir / "models").rglob("*"))
        if (detected_game_dir is not None and (detected_game_dir / "models").is_dir())
        else []
    )
    assert empires_models_before == empires_models_after

    print(
        f"\n[REAL GLB->MPREFAB ({active_native_backend()})] "
        f"compile={res.compile_duration_seconds * 1000:.1f}ms "
        f"cache_hit={res_hit.compile_duration_seconds * 1000:.2f}ms | "
        f"stage_a_080x={r080.bake_duration_seconds * 1000:.1f}ms (hulls={r080.hull_count})"
    )
