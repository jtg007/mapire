"""Stage 2 Red-Team Kitchen-Sink Full-System Torture Audit (Etappe 1–3 combined).

Exercises EVERY major Mapire subsystem simultaneously in BOTH workflows
(1x Procedural with TerrainStyle.MOUNTAIN_FORTRESS + Cliff Pockets,
 1x VMF-Overlay on a leak-proof Base VMF with displacements & Areaportal)
under BOTH ``MAPIRE_BACKEND=native`` AND ``MAPIRE_BACKEND=python``:

1. Combined scene:
   - Terrain/Displacement sculpt + Alpha paint + Carve Cliff Pocket,
   - Scaled ``.mprefab`` (0.85x & 1.25x incl. 16-HU VIS blocker & embedded zone),
   - Directly imported 3-hull archway ``.glb`` (PBR PNG textures + 1.15x Stage-A scale),
   - Scaled VPK ``prop_static`` (1.35x multi-skin rock + 1.50x nonsolid foliage),
   - Modeled ``ConvexBrush`` architecture (Push/Pull + Texture-Lock, edge ramp,
     45-deg bevel, Shift+X split, zero-overlap Hollow, Punch Opening Hangar Gate
     + Embrasure, Alt+RMB UV edge-wrap),
   - Multi-solid ``BrushEntity`` (Ctrl+T: 2-solid ``trigger_multiple`` + ``func_door``
     with sanitized I/O + rotating ``func_door_rotating`` with hinge ``origin_hu``),
   - VMF mode: thawed Base-VMF world solid with punched Hangar Gate + Areaportal
     sealer protection shield on a neighboring wall.
2. Hard cross-system invariants:
   - Symmetry (``fix_symmetry`` / ``VmfSymmetry``) & Clipboard (``StudioClipboard`` /
     ``VmfClipboard``) across all object types including multi-solid BrushEntities
     and thawed solids (zero leaked ``source_base_solid_id`` / shared entity IDs).
   - 20+-step full Undo -> 0 -> Redo invariance: canonical State JSON,
     ``CompositeBVH`` triangle count, ``replaced_world_solid_ids``, and
     ``EMPIRES_INGAME`` buildability matrix are 100% bit-/value-identical.
   - Cold-start persistence to disk & fresh ``EditorSession`` reload with 100%
     lossless parity.
   - Live-MCP TCP bridge fuzzing: mixed 10-op ACID rollback batch (error in Op 10
     -> 0 mutations), valid Etappe 1–3 combined batch (exact 1 Undo + 1x Ctrl+Z),
     all 6 ``mapire://`` resources, ``Copy Agent Scene Dossier``, and continuous
     ``nf_heavy`` tank drive (``mapire_probe_tactics_and_vehicle``) through the
     3-hull ``.glb`` archway, over the ``ConvexBrush`` wedge ramp, through the
     2-solid ``trigger_multiple``, and through the punched gate in the thawed
     Base-VMF wall.
"""

from __future__ import annotations

from dataclasses import replace
import io
import json
import math
import os
from pathlib import Path
import struct
import threading
import time
from typing import Any, Callable, Sequence, TypeVar

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication
import pytest

from core import (
    AddConvexBrushes,
    AddManualProp,
    AddMprefabInstance,
    AddSculptStrokes,
    AddWalkabilityBrushStrokes,
    Base,
    BrushEntityError,
    BrushEntityRecord,
    ConvexBrush,
    Faction,
    FixSymmetry,
    GridSampling,
    ManualProp,
    MprefabDefinition,
    MprefabInstance,
    MprefabVisBlocker,
    MprefabZone,
    Point2D,
    ProjectState,
    RegisterMprefabDefinition,
    ReplaceConvexBrushes,
    ReplaceTerrain,
    Resource,
    ScaleManualProps,
    SculptKind,
    SculptStroke,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    TieBrushesToEntity,
    VmfMprefabInstance,
    WalkabilityBrushStroke,
    WallShape,
    bevel_brush_edge,
    clip_convex_brush_detailed,
    deform_brush_edge_delta,
    ensure_valid,
    generate_terrain,
    hollow_convex_brush_detailed,
    inscribed_world_vis_aabb,
    load_project,
    make_box_brush,
    punch_brush_opening_detailed,
    push_pull_brush_face,
    save_project,
    serialize_project,
    tie_brushes_to_entity,
    wrap_brush_face_uv_on_brush,
)
from core.agent_context import format_agent_scene_dossier
from core.agent_resources import RESOURCE_URIS
from core.agent_tactics_probe import build_playtest_world_from_procedural, probe_tactics_and_vehicle
from core.collision_validation import validate_glb_collision
from core.convex_brush import next_convex_brush_id, remove_convex_brushes, upsert_convex_brush
from core.convex_brush_csg_safe import OpeningSpec
from core.convex_brush_uv import TOOL_TRIGGER
from core.empires_build_catalog import BuildingKind, BuildRuleProfile
from core.empires_build_rules import EmpiresBuildContext, evaluate_placement_grid
from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR
from core.native_backend import active_native_backend, reset_native_backend_cache
from core.scene.overlay import AddedEntity, VmfOverlayDocument
from core.scene.vmf_balance_audit import VmfMirrorAxis
from core.scene.vmf_batch_ops import scale_objects_in_overlay
from core.scene.vmf_clipboard import copy_vmf_selection_to_clipboard, paste_vmf_clipboard_at
from core.scene.vmf_mprefab import build_vmf_mprefab_pocket_spec, place_vmf_mprefab_in_overlay
from core.scene.vmf_selection import VmfSelectionRef
from core.scene.vmf_symmetry import mirror_selection_in_overlay
from core.scene.vmf_world_brush_thaw import WorldBrushThawError, thaw_base_vmf_solid
from core.symmetry import SymmetryFixOptions, SymmetryStrategy, fix_symmetry
from core.terrain.prefab_pocket import build_prefab_pocket_stroke
from source.glb_compile import inspect_glb_for_import
from source.glb_read import load_glb_scene
from source.pbr_to_source_vmt import convert_glb_material_to_source
from source.vmf_scene.loader import load_vmf_scene
from source.vmf_scene_io_service import (
    VmfSceneIoService,
    VmfSceneLoadRequest,
    VmfSidecarSaveRequest,
)
from tools.mapire_mcp import MapireMcpServer
from ui.editor_session import EditorSession
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
from ui.scene_controller import SceneController
from ui.studio_clipboard import copy_procedural_selection, paste_procedural_clipboard_at
from ui.tools import Selection

T = TypeVar("T")

ROCK_MODEL = "models/canyonrocks/rockcliff_cluster01b.mdl"
BUSH_MODEL = "models/common/props_foliage/shrubs/bigbush2a.mdl"
CONCRETE_MAT = "CONCRETE/CONCRETEWALL001A"


# ---------------------------------------------------------------------- Backend & Qt helpers


def _activate_backend(backend_mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MAPIRE_REQUIRE_NATIVE", raising=False)
    monkeypatch.setenv("MAPIRE_BACKEND", backend_mode)
    reset_native_backend_cache()
    if backend_mode == "native":
        assert active_native_backend() == "native"
    else:
        assert active_native_backend() == "python"


def _app() -> QApplication:
    inst = QApplication.instance()
    return inst if isinstance(inst, QApplication) else QApplication([])


def _run_while_pumping_qt(app: QApplication, fn: Callable[[], T], *, timeout_s: float = 30.0) -> T:
    box: dict[str, Any] = {}
    done = threading.Event()

    def _worker() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc
        finally:
            done.set()

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    deadline = time.monotonic() + float(timeout_s)
    while not done.is_set():
        app.processEvents()
        time.sleep(0.005)
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for Qt live bridge RPC")
    app.processEvents()
    if "error" in box:
        raise box["error"]
    return box["result"]


# ---------------------------------------------------------------------- Synthetic Fixtures


def _closed_box_gltf(
    x0: float, y0: float, z0: float, x1: float, y1: float, z1: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1],
            [x0, y1, z0], [x1, y1, z0], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 5, 1], [0, 4, 5],
            [2, 6, 7], [2, 7, 3],
            [0, 3, 7], [0, 7, 4],
            [1, 5, 6], [1, 6, 2],
        ],
        dtype=np.uint16,
    )
    norms = np.zeros_like(verts)
    norms[:, 1] = 1.0
    uvs = np.zeros((8, 2), dtype=np.float32)
    return verts, norms, uvs, tris


def _build_driveable_archway_glb() -> bytes:
    """Build a valid glTF 2.0 binary `.glb` 3-hull archway with embedded PNG PBR textures.

    In glTF Y-up meters (52.5 HU/m):
    - X (depth along drive axis): [-0.6, +0.6] m (~63 HU)
    - Z (lateral across drive axis): left pillar [-4.6, -3.2] m, right pillar [+3.2, +4.6] m
      -> clear center opening is 6.4 m = ~336 HU wide (386 HU at 1.15x!) -> nf_heavy drives straight through!
    - Y (height): pillars [0.0, 4.4] m, lintel [4.4, 5.4] m (~231 HU clear height!).
    """
    albedo = np.full((32, 32, 4), (156, 138, 122, 255), dtype=np.uint8)
    albedo[4:28, 4:28, 0] = 188
    normal = np.full((32, 32, 3), (128, 180, 255), dtype=np.uint8)
    mr = np.full((32, 32, 3), (255, 192, 48), dtype=np.uint8)

    images_raw: list[tuple[bytes, str]] = []
    for arr in (albedo, normal, mr):
        buf = io.BytesIO()
        mode = "RGBA" if arr.shape[2] == 4 else "RGB"
        Image.fromarray(arr, mode=mode).save(buf, format="PNG")
        images_raw.append((buf.getvalue(), "image/png"))

    pillars = (
        (-0.6, 0.0, -4.6, 0.6, 4.4, -3.2),
        (-0.6, 0.0, 3.2, 0.6, 4.4, 4.6),
        (-0.6, 4.4, -4.6, 0.6, 5.4, 4.6),
    )
    meshes_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
    nodes: list[dict[str, Any]] = []
    for idx, box in enumerate(pillars):
        v, n, uv, t = _closed_box_gltf(*box)
        meshes_data.append((v, n, uv, t, 0))
        nodes.append({"name": f"ArchVisual_{idx}", "mesh": len(meshes_data) - 1})
    for idx, box in enumerate(pillars):
        v, n, uv, t = _closed_box_gltf(*box)
        meshes_data.append((v, n, uv, t, 0))
        nodes.append({"name": f"UCX_ArchHull_{idx}", "mesh": len(meshes_data) - 1})

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    meshes: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []

    def _bv(payload: bytes) -> int:
        while len(bin_buf) % 4:
            bin_buf.append(0)
        off = len(bin_buf)
        bin_buf.extend(payload)
        idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": len(payload)})
        return idx

    for raw_bytes, mime in images_raw:
        bv_i = _bv(raw_bytes)
        img_i = len(images)
        images.append({"bufferView": bv_i, "mimeType": mime})
        textures.append({"source": img_i})

    for v, n, uv, t, mat_i in meshes_data:
        vf = np.ascontiguousarray(v, dtype=np.float32)
        nf = np.ascontiguousarray(n, dtype=np.float32)
        uvf = np.ascontiguousarray(uv, dtype=np.float32)
        idx_u16 = np.ascontiguousarray(t.reshape(-1), dtype=np.uint16)
        bv_v, bv_n, bv_uv, bv_i = _bv(vf.tobytes()), _bv(nf.tobytes()), _bv(uvf.tobytes()), _bv(idx_u16.tobytes())
        acc_v = len(accessors)
        accessors.append({
            "bufferView": bv_v, "componentType": 5126, "count": int(vf.shape[0]), "type": "VEC3",
            "min": [float(c) for c in vf.min(axis=0)], "max": [float(c) for c in vf.max(axis=0)],
        })
        acc_n = len(accessors)
        accessors.append({"bufferView": bv_n, "componentType": 5126, "count": int(nf.shape[0]), "type": "VEC3"})
        acc_uv = len(accessors)
        accessors.append({"bufferView": bv_uv, "componentType": 5126, "count": int(uvf.shape[0]), "type": "VEC2"})
        acc_i = len(accessors)
        accessors.append({"bufferView": bv_i, "componentType": 5123, "count": int(idx_u16.size), "type": "SCALAR"})
        meshes.append({
            "primitives": [{"attributes": {"POSITION": acc_v, "NORMAL": acc_n, "TEXCOORD_0": acc_uv}, "indices": acc_i, "material": mat_i}]
        })

    while len(bin_buf) % 4:
        bin_buf.append(0)
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [
            {
                "name": "arch_concrete",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 2},
                    "metallicFactor": 0.25,
                    "roughnessFactor": 0.72,
                },
                "normalTexture": {"index": 1},
            }
        ],
        "textures": textures,
        "images": images,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    c_json = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    c_bin = struct.pack("<II", len(bin_buf), 0x004E4942) + bytes(bin_buf)
    return header + c_json + c_bin


def _import_glb_as_mprefab_def(tmp_path: Path, asset_id: str = "glb_arch_gate_01") -> MprefabDefinition:
    glb_path = tmp_path / f"{asset_id}.glb"
    glb_path.write_bytes(_build_driveable_archway_glb())
    scene = load_glb_scene(glb_path, scale_preset="source_52")
    assert len(scene.visual_submeshes) >= 1 and scene.triangle_count == 36
    assert len(scene.collision_hulls) == 3
    report = inspect_glb_for_import(glb_path, asset_id=asset_id, scale_preset="source_52", collision_mode="auto")
    assert report.collision is not None
    assert report.collision.resolved_mode == "concave"
    assert report.collision.solid_count == 3
    assert not report.collision_error_code
    # Verify PBR -> Source VMT/VTF conversion runs cleanly under active backend!
    converted = convert_glb_material_to_source(scene.materials[0], asset_id=asset_id)
    assert converted.vmt_text and "$basetexture" in converted.vmt_text
    assert converted.has_normal_map is True
    assert any(k.endswith(".vtf") and v.startswith(b"VTF\x00") for k, v in converted.files.items())

    hull_boxes: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for cm in scene.collision_hulls:
        bmin = tuple(float(x) for x in cm.vertices_f64.min(axis=0))
        bmax = tuple(float(x) for x in cm.vertices_f64.max(axis=0))
        hull_boxes.append((bmin, bmax))
    all_min = tuple(min(hb[0][i] for hb in hull_boxes) for i in range(3))
    all_max = tuple(max(hb[1][i] for hb in hull_boxes) for i in range(3))
    return MprefabDefinition(
        asset_id=asset_id,
        kind="prefab",
        model_path=f"models/mapire_custom/{asset_id}/{asset_id}.mdl",
        bounds_min_hu=all_min,
        bounds_max_hu=all_max,
        collision_solid_count=3,
        bundle_path=str(glb_path),
        source_format="glb",
        collision_mode="ucx",
        collision_hull_bounds_hu=tuple(hull_boxes),
    )


def _make_fortress_mprefab_def(asset_id: str = "be_bunker_wall_01") -> MprefabDefinition:
    return MprefabDefinition(
        asset_id=asset_id,
        kind="prefab",
        model_path=f"models/mapire_custom/{asset_id}/{asset_id}.mdl",
        bundle_path=f"synthetic/{asset_id}.mprefab",
        bounds_min_hu=(-128.0, -96.0, 0.0),
        bounds_max_hu=(128.0, 96.0, 160.0),
        collision_solid_count=1,
        vis_blockers=(
            MprefabVisBlocker(name="vis_core", min_hu=(-112.0, -80.0, 0.0), max_hu=(112.0, 80.0, 144.0)),
        ),
        zones=(
            MprefabZone(
                name="nobuild",
                zone_type="comm_restrict",
                min_hu=(-128.0, -96.0, 0.0),
                max_hu=(128.0, 96.0, 160.0),
            ),
        ),
    )


def _box_solid_vmf(
    solid_id: int, side_start: int, bmin: tuple[int, int, int], bmax: tuple[int, int, int], mat: str,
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
        lines.extend([
            "\t\tside", "\t\t{",
            f'\t\t\t"id" "{sid}"',
            f'\t\t\t"plane" "{plane}"',
            f'\t\t\t"material" "{mat}"',
            f'\t\t\t"uaxis" "{uax}"',
            f'\t\t\t"vaxis" "{vax}"',
            '\t\t\t"rotation" "0"',
            '\t\t\t"lightmapscale" "16"',
            '\t\t\t"smoothing_groups" "0"',
            "\t\t}",
        ])
    lines.append("\t}")
    return "\n".join(lines)


def _disp_floor_solid_vmf(solid_id: int, side_start: int, bmin: tuple[int, int, int], bmax: tuple[int, int, int]) -> str:
    """Power-2 (5x5) flat displacement floor solid at Z=0 so VMF sculpt, alpha paint & Cliff Pocket all run live."""
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    norm_rows = "\n".join(f'\t\t\t\t\t"row{r}" "' + " ".join("0 0 1" for _ in range(5)) + '"' for r in range(5))
    off_rows = "\n".join(f'\t\t\t\t\t"row{r}" "' + " ".join("0 0 0" for _ in range(5)) + '"' for r in range(5))
    dist_rows = "\n".join(f'\t\t\t\t\t"row{r}" "0 0 0 0 0"' for r in range(5))
    alpha_rows = "\n".join(f'\t\t\t\t\t"row{r}" "0 0 0 0 0"' for r in range(5))
    tag_rows = "\n".join(f'\t\t\t\t\t"row{r}" "' + " ".join("0" for _ in range(8)) + '"' for r in range(4))
    top_side = "\n".join([
        "\t\tside", "\t\t{",
        f'\t\t\t"id" "{side_start}"',
        f'\t\t\t"plane" "({x0} {y1} {z1}) ({x1} {y1} {z1}) ({x1} {y0} {z1})"',
        '\t\t\t"material" "NATURE/BLENDDIRTGRASS001A"',
        '\t\t\t"uaxis" "[1 0 0 0] 0.25"',
        '\t\t\t"vaxis" "[0 -1 0 0] 0.25"',
        '\t\t\t"rotation" "0"',
        '\t\t\t"lightmapscale" "16"',
        '\t\t\t"smoothing_groups" "0"',
        "\t\t\tdispinfo", "\t\t\t{",
        '\t\t\t\t"power" "2"',
        f'\t\t\t\t"startposition" "[{x0} {y0} {z1}]"',
        '\t\t\t\t"flags" "0"',
        '\t\t\t\t"elevation" "0"',
        '\t\t\t\t"subdiv" "0"',
        "\t\t\t\tnormals", "\t\t\t\t{", norm_rows, "\t\t\t\t}",
        "\t\t\t\tdistances", "\t\t\t\t{", dist_rows, "\t\t\t\t}",
        "\t\t\t\toffsets", "\t\t\t\t{", off_rows, "\t\t\t\t}",
        "\t\t\t\toffset_normals", "\t\t\t\t{", norm_rows, "\t\t\t\t}",
        "\t\t\t\talphas", "\t\t\t\t{", alpha_rows, "\t\t\t\t}",
        "\t\t\t\ttriangle_tags", "\t\t\t\t{", tag_rows, "\t\t\t\t}",
        '\t\t\t\tallowed_verts\n\t\t\t\t{\n\t\t\t\t\t"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"\n\t\t\t\t}',
        "\t\t\t}",
        "\t\t}",
    ])
    other_sides = [
        (side_start + 1, f"({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0})", "[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        (side_start + 2, f"({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        (side_start + 3, f"({x1} {y1} {z0}) ({x1} {y0} {z0}) ({x1} {y0} {z1})", "[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        (side_start + 4, f"({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
        (side_start + 5, f"({x1} {y0} {z0}) ({x0} {y0} {z0}) ({x0} {y0} {z1})", "[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
    ]
    lines = ["\tsolid", "\t{", f'\t\t"id" "{solid_id}"', top_side]
    for sid, plane, uax, vax in other_sides:
        lines.extend([
            "\t\tside", "\t\t{",
            f'\t\t\t"id" "{sid}"', f'\t\t\t"plane" "{plane}"',
            '\t\t\t"material" "TOOLS/TOOLSNODRAW"',
            f'\t\t\t"uaxis" "{uax}"', f'\t\t\t"vaxis" "{vax}"',
            '\t\t\t"rotation" "0"', '\t\t\t"lightmapscale" "16"', '\t\t\t"smoothing_groups" "0"',
            "\t\t}",
        ])
    lines.append("\t}")
    return "\n".join(lines)


def _build_torture_base_vmf() -> str:
    """Build a leak-proof Base VMF combining:
    - Solid floor (#2, -1024..1024, -1024..1024, -64..0)
    - Displacement flank patch (#3, -1024..0, 512..1024, 0) for sculpt, alpha-paint & Cliff Pocket
    - Free worldspawn wall (#10, -16..16, -320..320, 0..320) across the X=0 drive lane (for thaw + Hangar Gate!)
    - Sealed side bunker with Areaportal jamb (#20) bordered at 0 HU by func_areaportal (#21)
    - Skybox roof (#30), VPK rock prop (#40), VPK nonsolid foliage (#41), valid fog/light/spawns.
    """
    floor = _box_solid_vmf(2, 100, (-1536, -1536, -64), (1536, 1536, 0), CONCRETE_MAT)
    disp_patch = _disp_floor_solid_vmf(3, 120, (-1024, 512, -64), (0, 1024, 0))
    free_wall = _box_solid_vmf(10, 200, (-16, -320, 0), (16, 320, 320), CONCRETE_MAT)
    ap_wall = _box_solid_vmf(20, 300, (512, 512, 0), (544, 576, 256), CONCRETE_MAT)
    ap_jamb_n = _box_solid_vmf(22, 310, (512, 704, 0), (544, 768, 256), CONCRETE_MAT)
    ap_lintel = _box_solid_vmf(23, 320, (512, 576, 192), (544, 704, 256), CONCRETE_MAT)
    ap_south = _box_solid_vmf(24, 330, (544, 512, 0), (704, 544, 256), CONCRETE_MAT)
    ap_north = _box_solid_vmf(25, 340, (544, 736, 0), (704, 768, 256), CONCRETE_MAT)
    ap_back = _box_solid_vmf(26, 350, (672, 544, 0), (704, 736, 256), CONCRETE_MAT)
    ap_roof = _box_solid_vmf(27, 360, (512, 512, 256), (704, 768, 288), CONCRETE_MAT)
    sky_roof = _box_solid_vmf(30, 400, (-1536, -1536, 512), (1536, 1536, 576), "TOOLS/TOOLSSKYBOX")
    ap_solid = _box_solid_vmf(21, 500, (520, 576, 0), (536, 704, 192), "TOOLS/TOOLSAREAPORTAL")

    return "\n".join([
        'versioninfo\n{\n\t"editorversion" "400"\n\t"editorbuild" "8419"\n\t"mapversion" "1"\n\t"formatversion" "100"\n\t"prefab" "0"\n}',
        'world\n{\n\t"id" "1"\n\t"mapversion" "1"\n\t"classname" "worldspawn"\n\t"skyname" "sky_day01_05"',
        floor, disp_patch, free_wall, ap_wall, ap_jamb_n, ap_lintel, ap_south, ap_north, ap_back, ap_roof, sky_roof,
        "}",
        f'entity\n{{\n\t"id" "210"\n\t"classname" "func_areaportal"\n\t"portalversion" "1"\n\t"StartOpen" "1"\n{ap_solid}\n}}',
        f'entity\n{{\n\t"id" "40"\n\t"classname" "prop_static"\n\t"model" "{ROCK_MODEL}"\n\t"origin" "-900 -1120 0"\n\t"angles" "0 15 0"\n\t"skin" "2"\n\t"solid" "6"\n}}',
        f'entity\n{{\n\t"id" "41"\n\t"classname" "prop_static"\n\t"model" "{BUSH_MODEL}"\n\t"origin" "-520 -1120 0"\n\t"angles" "0 30 0"\n\t"solid" "0"\n\t"disableselfshadowing" "1"\n\t"ignorenormals" "1"\n}}',
        'entity\n{\n\t"id" "42"\n\t"classname" "env_fog_controller"\n\t"origin" "0 0 256"\n\t"fogenable" "1"\n\t"spawnflags" "1"\n\t"fogstart" "2048"\n\t"fogend" "16384"\n\t"farz" "65536"\n\t"fogcolor" "180 190 205"\n}',
        'entity\n{\n\t"id" "43"\n\t"classname" "light_environment"\n\t"origin" "0 0 320"\n\t"angles" "0 225 0"\n\t"pitch" "-45"\n\t"_light" "255 245 225 400"\n\t"_ambient" "120 135 155 120"\n}',
        'entity\n{\n\t"id" "44"\n\t"classname" "emp_info_player_imp"\n\t"origin" "-800 -800 16"\n\t"angles" "0 0 0"\n}',
        'entity\n{\n\t"id" "45"\n\t"classname" "emp_info_player_nf"\n\t"origin" "800 800 16"\n\t"angles" "0 180 0"\n}',
    ]) + "\n"


def _sample_buildability_matrix(
    ctx: EmpiresBuildContext,
    xs: Sequence[float],
    ys: Sequence[float],
) -> tuple[tuple[bool, ...], tuple[bool, ...]]:
    """Evaluate a deterministic EMPIRES_INGAME buildability matrix for Barracks & Vehicle Factory."""
    gx = np.asarray(xs, dtype=np.float64)
    gy = np.asarray(ys, dtype=np.float64)
    r_rax = evaluate_placement_grid(ctx, Faction.BE, BuildingKind.BARRACKS, xs=gx, ys=gy, profile=BuildRuleProfile.EMPIRES_INGAME)
    r_vf = evaluate_placement_grid(ctx, Faction.BE, BuildingKind.VEHICLE_FACTORY, xs=gx, ys=gy, profile=BuildRuleProfile.EMPIRES_INGAME)
    return (
        tuple(bool(v) for v in r_rax.fits_mask.ravel()),
        tuple(bool(v) for v in r_vf.fits_mask.ravel()),
    )


def _assert_brushes_lossless_equal(actual: Sequence[ConvexBrush], expected: Sequence[ConvexBrush]) -> None:
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert a.brush_id == b.brush_id
        assert a.target_class == b.target_class
        assert a.brush_entity_id == b.brush_entity_id
        assert a.source_base_solid_id == b.source_base_solid_id
        assert a.auto_nodraw_hidden == b.auto_nodraw_hidden
        assert len(a.faces) == len(b.faces)
        for fa, fb in zip(a.faces, b.faces):
            assert fa.material == fb.material
            assert fa.lightmap_scale == fb.lightmap_scale
            assert fa.dist == pytest.approx(fb.dist, abs=1e-5)
            assert fa.normal == pytest.approx(fb.normal, abs=1e-5)
            assert fa.uaxis == pytest.approx(fb.uaxis, abs=1e-5)
            assert fa.vaxis == pytest.approx(fb.vaxis, abs=1e-5)
            assert fa.u_scale == pytest.approx(fb.u_scale, abs=1e-5)
            assert fa.v_scale == pytest.approx(fb.v_scale, abs=1e-5)
            assert fa.rotation == pytest.approx(fb.rotation, abs=1e-5)


def _assert_zero_pairwise_overlap(brushes: Sequence[ConvexBrush], tol: float = 1e-3) -> None:
    for i in range(len(brushes)):
        a0, a1 = brushes[i].bounds_min, brushes[i].bounds_max
        for j in range(i + 1, len(brushes)):
            b0, b1 = brushes[j].bounds_min, brushes[j].bounds_max
            ov_x = min(a1[0], b1[0]) - max(a0[0], b0[0])
            ov_y = min(a1[1], b1[1]) - max(a0[1], b0[1])
            ov_z = min(a1[2], b1[2]) - max(a0[2], b0[2])
            assert not (ov_x > tol and ov_y > tol and ov_z > tol), (
                f"Hollow slabs {brushes[i].brush_id} and {brushes[j].brush_id} overlap by ({ov_x:.3f}, {ov_y:.3f}, {ov_z:.3f})"
            )


# ======================================================================
# 1) Procedural Kitchen-Sink Torture Audit (Mountain Fortress + 20+ Undo/Redo + Cold Reload)
# ======================================================================


@pytest.mark.parametrize("backend_mode", ["native", "python"])
def test_procedural_kitchen_sink_torture_audit(
    backend_mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _activate_backend(backend_mode, monkeypatch)

    base_state = ensure_valid(
        ProjectState(
            map_name="emp_torture_proc",
            seed=77,
            map_width_hu=8192.0,
            map_height_hu=8192.0,
            symmetry_mode=SymmetryMode.POINT_180,
            be_base=Base(Faction.BE, -2800.0, -2400.0, radius_hu=640.0),
            nf_base=Base(Faction.NF, 2800.0, 2400.0, radius_hu=640.0),
            resources=(
                Resource("res_be_1", -1600.0, -1600.0),
                Resource("res_nf_1", 1600.0, 1600.0),
            ),
            terrain_settings=TerrainSettings(
                style=TerrainStyle.MOUNTAIN_FORTRESS,
                terrain_height_hu=640.0,
                wall_shape=WallShape.CLIFF,
            ),
        )
    )
    terrain0 = generate_terrain(base_state, sampling=GridSampling(65, 65))
    init_state = replace(base_state, terrain_result=terrain0)
    ctrl = ProjectController(init_state)

    step0_json = json.dumps(serialize_project(ctrl.state), sort_keys=True)
    assert ctrl.history.undo_depth == 0

    fort_def = _make_fortress_mprefab_def("be_fort_wall_01")
    glb_def = _import_glb_as_mprefab_def(tmp_path, "glb_arch_proc_01")

    # --- Execute 24 distinct committed commands covering EVERY Etappe 1-3 subsystem ---
    # 1) Terrain sculpt stroke
    ctrl.execute(AddSculptStrokes((SculptStroke(SculptKind.RAISE, (Point2D(-600.0, -400.0),), radius_hu=420.0, strength=96.0),)))
    # 2) Walkability brush stroke
    ctrl.execute(
        AddWalkabilityBrushStrokes(
            (WalkabilityBrushStroke(points=(Point2D(-1200.0, 800.0), Point2D(-900.0, 800.0)), radius_hu=180.0, blocked=True),)
        )
    )
    # 3) Register .mprefab def
    ctrl.execute(RegisterMprefabDefinition(fort_def))
    # 4) Place scaled .mprefab @ 0.85x
    mp_085 = MprefabInstance("mp_085", fort_def.asset_id, -900.0, -300.0, yaw_degrees=30.0, scale=0.85)
    ctrl.execute(AddMprefabInstance(mp_085))
    # 5) Place scaled .mprefab @ 1.25x (with VIS blocker & embedded zone)
    mp_125 = MprefabInstance("mp_125", fort_def.asset_id, -450.0, -750.0, yaw_degrees=0.0, scale=1.25)
    ctrl.execute(AddMprefabInstance(mp_125))
    vis_125 = inscribed_world_vis_aabb(
        fort_def.vis_blockers[0].min_hu, fort_def.vis_blockers[0].max_hu,
        (-450.0, -750.0, 0.0), 0.0, grid_hu=16.0, scale=1.25,
    )
    assert vis_125 is not None
    for v in (*vis_125.min_hu, *vis_125.max_hu):
        assert math.isclose(v % 16.0, 0.0, abs_tol=1e-6)
    # 6) Carve Cliff Pocket for the 1.25x .mprefab
    pocket_stroke = build_prefab_pocket_stroke(mp_125, fort_def, terrain0.heightfield)
    ctrl.execute(AddSculptStrokes((pocket_stroke,)))
    # 7) Register 3-hull .glb archway .mprefab def
    ctrl.execute(RegisterMprefabDefinition(glb_def))
    # 8) Place .glb archway @ 1.15x Stage-A scale
    mp_glb = MprefabInstance("mp_glb_115", glb_def.asset_id, -500.0, 0.0, yaw_degrees=0.0, scale=1.15)
    ctrl.execute(AddMprefabInstance(mp_glb))
    # 9) Add VPK multi-skin rock prop & scale to 1.35x (canonical original model untouched!)
    ctrl.execute(AddManualProp(ManualProp("prop_rock_1", "rock_large", -1100.0, -900.0, 15.0, model_path=ROCK_MODEL)))
    ctrl.execute(ScaleManualProps(("prop_rock_1",), 1.35))
    rock_now = next(p for p in ctrl.state.manual_props if p.prop_id == "prop_rock_1")
    assert rock_now.model_path == ROCK_MODEL and rock_now.scale == pytest.approx(1.35)
    # 10) Add VPK nonsolid foliage & scale to 1.50x
    ctrl.execute(AddManualProp(ManualProp("prop_bush_1", "bush", -950.0, -900.0, 45.0, model_path=BUSH_MODEL)))
    ctrl.execute(ScaleManualProps(("prop_bush_1",), 1.50))
    # 11) Create ConvexBrush #1 + Push/Pull with Texture-Lock
    b_pp = make_box_brush("brush_pp", (-300.0, 400.0, 0.0), (-100.0, 600.0, 128.0), material=CONCRETE_MAT, auto_nodraw_hidden=False)
    ctrl.execute(AddConvexBrushes((b_pp,)))
    b_pp_pulled = push_pull_brush_face(b_pp, "+x", 32.0, texture_lock=True)
    ctrl.execute(ReplaceConvexBrushes(upsert_convex_brush(ctrl.state.convex_brushes, b_pp_pulled), ctrl.state.brush_entities))
    # 12) ConvexBrush edge ramp (5-face wedge!)
    b_ramp_raw = make_box_brush("brush_ramp", (-240.0, -96.0, 0.0), (0.0, 96.0, 48.0), material=CONCRETE_MAT, auto_nodraw_hidden=False)
    b_ramp = deform_brush_edge_delta(b_ramp_raw, ("+z", "-x"), (0.0, 0.0, -48.0))
    assert len(b_ramp.faces) == 5
    ctrl.execute(AddConvexBrushes((b_ramp,)))
    # 13) 45-degree edge bevel (7 faces!)
    b_bev = bevel_brush_edge(
        make_box_brush("brush_bevel", (200.0, 400.0, 0.0), (456.0, 528.0, 128.0), material=CONCRETE_MAT, auto_nodraw_hidden=False),
        ("+z", "+x"), 24.0,
    )
    assert len(b_bev.faces) == 7
    ctrl.execute(AddConvexBrushes((b_bev,)))
    # 14) Shift+X 3D split (volume conservation!)
    split_src = make_box_brush("brush_split", (520.0, 400.0, 0.0), (776.0, 528.0, 128.0), material=CONCRETE_MAT, auto_nodraw_hidden=False)
    split_res = clip_convex_brush_detailed(split_src, (648.0, 464.0, 0.0), (1.0, 0.25, 0.0), keep="both", existing_brushes=ctrl.state.convex_brushes)
    assert len(split_res.brushes) == 2
    assert abs(sum(b.volume_hu3 for b in split_res.brushes) - split_src.volume_hu3) < 1e-2
    ctrl.execute(AddConvexBrushes(split_res.brushes))
    # 15) Zero-overlap Hollow (6 slabs)
    bunker_blk = make_box_brush("brush_bunker", (400.0, -640.0, 0.0), (1040.0, 0.0, 320.0), material=CONCRETE_MAT, auto_nodraw_hidden=True)
    hollow_res = hollow_convex_brush_detailed(bunker_blk, 32.0, existing_brushes=ctrl.state.convex_brushes)
    assert len(hollow_res.brushes) == 6
    _assert_zero_pairwise_overlap(hollow_res.brushes)
    ctrl.execute(AddConvexBrushes(hollow_res.brushes))
    # 16) Punch Opening: Hangar Gate on east slab + Embrasure/Scharte on north slab
    east_slab = next(b for b in ctrl.state.convex_brushes if b.brush_id == hollow_res.roles["wall_pos_x"])
    north_slab = next(b for b in ctrl.state.convex_brushes if b.brush_id == hollow_res.roles["wall_pos_y"])
    gate_res = punch_brush_opening_detailed(
        east_slab, OpeningSpec(face_selector="+x", width_hu=288.0, height_hu=192.0, sill_offset_hu=0.0),
        existing_brushes=ctrl.state.convex_brushes,
    )
    nxt_b = remove_convex_brushes(ctrl.state.convex_brushes, (east_slab.brush_id,))
    for p in gate_res.brushes:
        nxt_b = upsert_convex_brush(nxt_b, p)
    ctrl.execute(ReplaceConvexBrushes(nxt_b, ctrl.state.brush_entities))
    emb_res = punch_brush_opening_detailed(
        north_slab, OpeningSpec(face_selector="+y", width_hu=96.0, height_hu=48.0, sill_offset_hu=48.0),
        existing_brushes=ctrl.state.convex_brushes,
    )
    nxt_b2 = remove_convex_brushes(ctrl.state.convex_brushes, (north_slab.brush_id,))
    for p in emb_res.brushes:
        nxt_b2 = upsert_convex_brush(nxt_b2, p)
    ctrl.execute(ReplaceConvexBrushes(nxt_b2, ctrl.state.brush_entities))
    # 17) Alt+RMB UV Edge-Wrap on beveled brush
    wrapped = wrap_brush_face_uv_on_brush(b_bev, "+z", b_bev, "+x", mode="edge_wrap")
    ctrl.execute(ReplaceConvexBrushes(upsert_convex_brush(ctrl.state.convex_brushes, wrapped), ctrl.state.brush_entities))
    # 18) Multi-solid 2-brush trigger_multiple (Ctrl+T -> TOOLS/TOOLSTRIGGER, nonsolid)
    t1 = make_box_brush("brush_trig_a", (-160.0, -120.0, 0.0), (-80.0, 120.0, 160.0), material=CONCRETE_MAT, auto_nodraw_hidden=False)
    t2 = make_box_brush("brush_trig_b", (-80.0, -120.0, 0.0), (0.0, 120.0, 160.0), material=CONCRETE_MAT, auto_nodraw_hidden=False)
    ctrl.execute(AddConvexBrushes((t1, t2)))
    ctrl.execute(TieBrushesToEntity(("brush_trig_a", "brush_trig_b"), classname="trigger_multiple", properties=(("targetname", "trig_gate_zone"), ("wait", "1")), apply_tool_material=True))
    trig_ent = next(e for e in ctrl.state.brush_entities if e.classname == "trigger_multiple")
    trig_members = [b for b in ctrl.state.convex_brushes if b.brush_entity_id == trig_ent.brush_entity_id]
    assert len(trig_members) == 2
    assert all(all(f.material == TOOL_TRIGGER for f in b.faces) for b in trig_members)
    # 19) func_door with sanitized Entity I/O (and verify , / \x1b rejection!)
    b_door = make_box_brush("brush_door_1", (-640.0, 320.0, 0.0), (-576.0, 448.0, 160.0), material=CONCRETE_MAT, auto_nodraw_hidden=False)
    ctrl.execute(AddConvexBrushes((b_door,)))
    with pytest.raises(BrushEntityError):
        tie_brushes_to_entity(ctrl.state.convex_brushes, ctrl.state.brush_entities, ("brush_door_1",), classname="func_door", connections=(("OnOpen", "bad,comma\x1bvalue"),))
    ctrl.execute(TieBrushesToEntity(
        ("brush_door_1",),
        classname="func_door",
        properties=(("targetname", "hangar_door_east"), ("speed", "120")),
        connections=(("OnOpen", "gate_relay,Trigger,,0.25,-1"),),
    ))
    # 20) Rotating brush entity with explicit hinge origin_hu
    b_rot = make_box_brush("brush_rot_1", (-640.0, 520.0, 0.0), (-512.0, 544.0, 160.0), material=CONCRETE_MAT, auto_nodraw_hidden=False)
    ctrl.execute(AddConvexBrushes((b_rot,)))
    ctrl.execute(TieBrushesToEntity(
        ("brush_rot_1",),
        classname="func_door_rotating",
        properties=(("targetname", "hinge_gate_1"), ("distance", "90")),
        origin_hu=(-640.0, 532.0, 80.0),
    ))
    # 21) StudioClipboard Copy/Paste across ALL object types (prop + scaled mprefab + ConvexBrush + 2-solid trigger + rotating door!)
    clip_sels = (
        Selection.prop("prop_rock_1"),
        Selection.mprefab("mp_085"),
        Selection.convex_brush("brush_bevel"),
        Selection.convex_brush("brush_trig_a"),
        Selection.convex_brush("brush_trig_b"),
        Selection.convex_brush("brush_rot_1"),
    )
    snap = copy_procedural_selection(ctrl, clip_sels)
    assert snap is not None and len(snap.convex_brushes) == 4 and len(snap.brush_entities) == 2
    pasted_sels = paste_procedural_clipboard_at(ctrl, snap, Point2D(-1600.0, 1100.0), symmetry_mode=SymmetryMode.OFF)
    assert len(pasted_sels) == 6
    # Verify cloned BrushEntityRecords got fresh IDs & translated origin_hu!
    rot_ents = [e for e in ctrl.state.brush_entities if e.classname == "func_door_rotating"]
    assert len(rot_ents) == 2
    assert rot_ents[0].brush_entity_id != rot_ents[1].brush_entity_id
    assert rot_ents[0].origin_hu != rot_ents[1].origin_hu
    assert all(b.source_base_solid_id is None for b in ctrl.state.convex_brushes)

    # 22) Fix Sym across entire procedural scene (including BrushEntities!)
    sym_opts = SymmetryFixOptions(mode=SymmetryMode.POINT_180, strategy=SymmetryStrategy.BALANCE_BOTH)
    ctrl.execute(FixSymmetry(sym_opts))
    # Every BrushEntityRecord has >= 1 member brush (0 orphans) and mirrored doors did NOT share 1 entity!
    active_eids = {b.brush_entity_id for b in ctrl.state.convex_brushes if b.brush_entity_id}
    assert {e.brush_entity_id for e in ctrl.state.brush_entities} == active_eids
    assert len([e for e in ctrl.state.brush_entities if e.classname == "func_door_rotating"]) >= 4

    # Re-generate terrain snapshot once so Playtest/BuildContext reflect final sculpts cleanly
    terrain_final = generate_terrain(ctrl.state, sampling=GridSampling(65, 65))
    ctrl.execute(ReplaceTerrain(terrain_final))

    total_steps = ctrl.history.undo_depth
    assert total_steps >= 22, f"Expected >= 22 undo steps, got {total_steps}"

    # --- Snapshot final state: JSON, Brush BVH triangles, EMPIRES_INGAME buildability matrix ---
    final_json = json.dumps(serialize_project(ctrl.state), sort_keys=True)
    pw_before = build_playtest_world_from_procedural(ctrl.state, terrain_final)
    bvh_tris_before = pw_before.brush_bvh.triangle_count if pw_before.brush_bvh is not None else 0
    assert bvh_tris_before > 0
    grid_pts = [-1600.0, -800.0, 0.0, 800.0, 1600.0]
    bctx_before = EmpiresBuildContext(ctrl.state, terrain_final.heightfield, water_level_hu=terrain_final.water_level_hu)
    matrix_before = _sample_buildability_matrix(bctx_before, grid_pts, grid_pts)

    # --- 20+-Step Undo ALL the way to 0, then Redo ALL the way back ---
    for _ in range(total_steps):
        assert ctrl.can_undo is True
        ctrl.undo()
    assert ctrl.history.undo_depth == 0
    assert json.dumps(serialize_project(ctrl.state), sort_keys=True) == step0_json

    for _ in range(total_steps):
        assert ctrl.can_redo is True
        ctrl.redo()
    assert ctrl.history.undo_depth == total_steps
    assert json.dumps(serialize_project(ctrl.state), sort_keys=True) == final_json

    pw_after = build_playtest_world_from_procedural(ctrl.state, ctrl.state.terrain_result)
    bvh_tris_after = pw_after.brush_bvh.triangle_count if pw_after.brush_bvh is not None else 0
    assert bvh_tris_after == bvh_tris_before
    bctx_after = EmpiresBuildContext(ctrl.state, ctrl.state.terrain_result.heightfield, water_level_hu=ctrl.state.terrain_result.water_level_hu)
    assert _sample_buildability_matrix(bctx_after, grid_pts, grid_pts) == matrix_before

    # --- Cold-start persistence to disk & fresh EditorSession reload ---
    proj_path = tmp_path / f"torture_proc_{backend_mode}.json"
    save_project(ctrl.state, proj_path)
    fresh_state = load_project(proj_path)
    fresh_session = EditorSession(ProjectController(fresh_state))
    try:
        assert json.dumps(serialize_project(fresh_session.project_controller.state), sort_keys=True) == final_json
        assert any(p.model_path == ROCK_MODEL and p.scale == pytest.approx(1.35) for p in fresh_state.manual_props)
        assert any(p.model_path == BUSH_MODEL and p.scale == pytest.approx(1.50) for p in fresh_state.manual_props)
        assert any(m.asset_id == glb_def.asset_id and m.scale == pytest.approx(1.15) for m in fresh_state.mprefab_instances)
        _assert_brushes_lossless_equal(fresh_state.convex_brushes, ctrl.state.convex_brushes)
        assert fresh_state.brush_entities == ctrl.state.brush_entities
    finally:
        fresh_session.dispose()


# ======================================================================
# 2) VMF-Overlay Kitchen-Sink Torture Audit (Thaw + Sealer + 20+ Undo/Redo + Cold Reload)
# ======================================================================


@pytest.mark.parametrize("backend_mode", ["native", "python"])
def test_vmf_overlay_kitchen_sink_torture_audit(
    backend_mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _activate_backend(backend_mode, monkeypatch)

    vmf_path = tmp_path / f"torture_base_{backend_mode}.vmf"
    vmf_path.write_text(_build_torture_base_vmf(), encoding="utf-8", newline="\n")
    be = load_vmf_scene(vmf_path)
    assert be.displacement_engine.has_displacements
    assert be.history.undo_depth == 0

    step0_json = json.dumps(be.overlay.to_dict(), sort_keys=True)
    step0_bvh_tris = be.surface.bvh.triangle_count
    step0_static_tris = be.surface.bvh.static_bvh.triangle_count

    fort_def = _make_fortress_mprefab_def("be_fort_wall_01")
    glb_def = _import_glb_as_mprefab_def(tmp_path, "glb_arch_vmf_01")
    def_map = {fort_def.asset_id: fort_def, glb_def.asset_id: glb_def}

    # --- Execute 23 distinct committed overlay steps ---
    # 1) VMF Displacement Sculpt (raise)
    assert be.displacement_engine.apply_brush("raise", -512.0, 768.0, radius_hu=280.0, strength=48.0) is True
    be.apply_overlay(replace(be.overlay, displacement_deltas=be.displacement_engine.to_overlay_deltas()), record_history=True)
    # 2) VMF Displacement Alpha Paint
    assert be.displacement_engine.apply_brush("alpha_raise", -512.0, 768.0, radius_hu=260.0, strength=140.0) is True
    be.apply_overlay(replace(be.overlay, displacement_deltas=be.displacement_engine.to_overlay_deltas()), record_history=True)
    # 3) Scaled .mprefab @ 0.85x
    doc_mp1, placed_mp1 = place_vmf_mprefab_in_overlay(be, fort_def, (-640.0, 768.0, 0.0), yaw_degrees=0.0, scale=0.85)
    mp_085 = placed_mp1[0]
    be.apply_overlay(doc_mp1, record_history=True)
    # 4) Scaled .mprefab @ 1.25x
    doc_mp2, placed_mp2 = place_vmf_mprefab_in_overlay(be, fort_def, (-384.0, 768.0, 0.0), yaw_degrees=0.0, scale=1.25)
    mp_125 = placed_mp2[0]
    be.apply_overlay(doc_mp2, record_history=True)
    # 5) Carve Cliff Pocket on VMF displacement for 1.25x .mprefab
    pspec = build_vmf_mprefab_pocket_spec(mp_125)
    assert be.displacement_engine.apply_cliff_pocket(pspec) > 0
    be.apply_overlay(replace(be.overlay, displacement_deltas=be.displacement_engine.to_overlay_deltas()), record_history=True)
    # 6) Place 3-hull .glb archway @ 1.15x
    doc_glb, placed_glb = place_vmf_mprefab_in_overlay(be, glb_def, (-480.0, 0.0, 0.0), yaw_degrees=0.0, scale=1.15)
    mp_glb = placed_glb[0]
    be.apply_overlay(doc_glb, record_history=True)
    assert len(mp_glb.collision_hull_bounds_hu) == 3
    # 7) Scale VPK prop_static #40 (multi-skin rock) -> 1.35x (original model untouched!)
    rock_obj = next(o for o in be.objects.active_objects() if o.hammer_id == 40)
    assert scale_objects_in_overlay(be, (rock_obj.object_id,), 1.35, record_history=True).changed_count == 1
    rock_after = be.objects.get(rock_obj.object_id)
    assert rock_after is not None and rock_after.model == ROCK_MODEL and rock_after.scale == pytest.approx(1.35)
    # 8) Scale VPK prop_static #41 (nonsolid foliage) -> 1.50x
    bush_obj = next(o for o in be.objects.active_objects() if o.hammer_id == 41)
    assert scale_objects_in_overlay(be, (bush_obj.object_id,), 1.50, record_history=True).changed_count == 1
    # 9) ConvexBrush + Push/Pull with Texture-Lock
    b_pp = make_box_brush("brush_pp", (-400.0, -560.0, 0.0), (-200.0, -400.0, 128.0), material=CONCRETE_MAT, auto_nodraw_hidden=False)
    be.apply_overlay(be.overlay.with_convex_brush(b_pp), record_history=True)
    b_pp2 = push_pull_brush_face(b_pp, "+x", 32.0, texture_lock=True)
    be.apply_overlay(be.overlay.with_convex_brush(b_pp2), record_history=True)
    # 10) ConvexBrush wedge ramp (5 faces)
    b_ramp = deform_brush_edge_delta(
        make_box_brush("brush_ramp", (-260.0, -96.0, 0.0), (-40.0, 96.0, 40.0), material=CONCRETE_MAT, auto_nodraw_hidden=False),
        ("+z", "-x"), (0.0, 0.0, -40.0),
    )
    be.apply_overlay(be.overlay.with_convex_brush(b_ramp), record_history=True)
    # 11) 45-deg Bevel (7 faces)
    b_bev = bevel_brush_edge(
        make_box_brush("brush_bevel", (260.0, -560.0, 0.0), (480.0, -400.0, 128.0), material=CONCRETE_MAT, auto_nodraw_hidden=False),
        ("+z", "+x"), 24.0,
    )
    be.apply_overlay(be.overlay.with_convex_brush(b_bev), record_history=True)
    # 12) Shift+X split
    sp_res = clip_convex_brush_detailed(
        make_box_brush("brush_sp", (520.0, -560.0, 0.0), (740.0, -400.0, 128.0), material=CONCRETE_MAT, auto_nodraw_hidden=False),
        (630.0, -480.0, 0.0), (1.0, 0.3, 0.0), keep="both", existing_brushes=be.overlay.convex_brushes,
    )
    doc_sp = be.overlay
    for sb in sp_res.brushes:
        doc_sp = doc_sp.with_convex_brush(sb)
    be.apply_overlay(doc_sp, record_history=True)
    # 13) Zero-overlap Hollow (6 slabs)
    hol_res = hollow_convex_brush_detailed(
        make_box_brush("brush_bunker", (320.0, -240.0, 0.0), (768.0, 208.0, 256.0), material=CONCRETE_MAT, auto_nodraw_hidden=True),
        32.0, existing_brushes=be.overlay.convex_brushes,
    )
    _assert_zero_pairwise_overlap(hol_res.brushes)
    doc_h = be.overlay
    for hb in hol_res.brushes:
        doc_h = doc_h.with_convex_brush(hb)
    be.apply_overlay(doc_h, record_history=True)
    # 14) Punch Embrasure/Scharte into north bunker slab + Alt+RMB UV edge-wrap on beveled brush
    n_slab = next(b for b in be.overlay.convex_brushes if b.brush_id == hol_res.roles["wall_pos_y"])
    emb_res = punch_brush_opening_detailed(n_slab, OpeningSpec(face_selector="+y", width_hu=96.0, height_hu=48.0, sill_offset_hu=48.0), existing_brushes=be.overlay.convex_brushes)
    nxt_b = remove_convex_brushes(be.overlay.convex_brushes, (n_slab.brush_id,))
    for ep in emb_res.brushes:
        nxt_b = upsert_convex_brush(nxt_b, ep)
    be.apply_overlay(be.overlay.with_brushes_and_entities(nxt_b, be.overlay.brush_entities), record_history=True)
    wrapped = wrap_brush_face_uv_on_brush(b_bev, "+z", b_bev, "+x", mode="edge_wrap")
    be.apply_overlay(be.overlay.with_convex_brush(wrapped), record_history=True)
    # 15) Multi-solid 2-brush trigger_multiple
    tr_a = make_box_brush("brush_tr_a", (-160.0, -120.0, 0.0), (-80.0, 120.0, 160.0), material=CONCRETE_MAT, auto_nodraw_hidden=False)
    tr_b = make_box_brush("brush_tr_b", (-80.0, -120.0, 0.0), (0.0, 120.0, 160.0), material=CONCRETE_MAT, auto_nodraw_hidden=False)
    be.apply_overlay(be.overlay.with_convex_brush(tr_a).with_convex_brush(tr_b), record_history=True)
    tb_b, tb_e, trig_rec = tie_brushes_to_entity(
        be.overlay.convex_brushes, be.overlay.brush_entities, ("brush_tr_a", "brush_tr_b"),
        classname="trigger_multiple", properties=(("targetname", "vmf_trig_lane"),), apply_tool_material=True,
    )
    be.apply_overlay(be.overlay.with_brushes_and_entities(tb_b, tb_e), record_history=True)
    # 16) func_door with sanitized Entity I/O
    d_br = make_box_brush("brush_door_vmf", (-700.0, -320.0, 0.0), (-640.0, -192.0, 160.0), material=CONCRETE_MAT, auto_nodraw_hidden=False)
    be.apply_overlay(be.overlay.with_convex_brush(d_br), record_history=True)
    db_b, db_e, door_rec = tie_brushes_to_entity(
        be.overlay.convex_brushes, be.overlay.brush_entities, ("brush_door_vmf",),
        classname="func_door", properties=(("targetname", "vmf_hangar_door"),),
        connections=(("OnOpen", "relay_gate,Trigger,,0.25,-1"),),
    )
    be.apply_overlay(be.overlay.with_brushes_and_entities(db_b, db_e), record_history=True)
    # 17) func_door_rotating with explicit hinge origin_hu
    r_br = make_box_brush("brush_rot_vmf", (-700.0, -120.0, 0.0), (-576.0, -96.0, 160.0), material=CONCRETE_MAT, auto_nodraw_hidden=False)
    be.apply_overlay(be.overlay.with_convex_brush(r_br), record_history=True)
    rb_b, rb_e, rot_rec = tie_brushes_to_entity(
        be.overlay.convex_brushes, be.overlay.brush_entities, ("brush_rot_vmf",),
        classname="func_door_rotating", properties=(("targetname", "vmf_hinge"),),
        origin_hu=(-700.0, -108.0, 80.0),
    )
    be.apply_overlay(be.overlay.with_brushes_and_entities(rb_b, rb_e), record_history=True)
    # 18) Areaportal Sealer Shield on neighbor wall #20 -> MUST REJECT!
    with pytest.raises(WorldBrushThawError) as exc_ap:
        thaw_base_vmf_solid(be, 20)
    assert exc_ap.value.code == "AREAPORTAL_SEALER_PROTECTED"
    # 19) Thaw free Base-VMF wall #10 + punch Hangar Gate into it!
    thaw_res = thaw_base_vmf_solid(be, 10)
    be.apply_overlay(thaw_res.doc, record_history=True)
    assert 10 in be.overlay.replaced_world_solid_ids
    assert be.surface.bvh.static_bvh.triangle_count < step0_static_tris
    punched_thaw = punch_brush_opening_detailed(
        thaw_res.brush,
        OpeningSpec(face_selector="+x", width_hu=320.0, height_hu=224.0, sill_offset_hu=0.0),
        existing_brushes=be.overlay.convex_brushes,
    )
    nxt_th = remove_convex_brushes(be.overlay.convex_brushes, (thaw_res.brush.brush_id,))
    for piece in punched_thaw.brushes:
        nxt_th = upsert_convex_brush(nxt_th, piece)
    be.apply_overlay(be.overlay.with_brushes_and_entities(nxt_th, be.overlay.brush_entities), record_history=True)

    # 20) VmfSymmetry across ALL types (scaled prop, scaled mprefab, multi-solid trigger, rotating door, thawed piece!)
    axis = VmfMirrorAxis(enabled=True, mode="point_180", center_x=0.0, center_y=0.0, swap_faction=True)
    sym_refs = (
        VmfSelectionRef("entity", rock_obj.object_id),
        VmfSelectionRef("mprefab", mp_085.instance_id),
        VmfSelectionRef("convex_brush", "brush_tr_a"),
        VmfSelectionRef("convex_brush", "brush_tr_b"),
        VmfSelectionRef("convex_brush", "brush_rot_vmf"),
        VmfSelectionRef("convex_brush", punched_thaw.brushes[0].brush_id),
    )
    doc_sym, created_sym = mirror_selection_in_overlay(be, sym_refs, axis, definitions_by_id=def_map, return_refs=True)
    assert len(created_sym) >= 5
    be.apply_overlay(doc_sym, record_history=True)
    # Mirrored rotating door has distinct BrushEntityRecord with mirrored origin_hu, and mirrored thawed brush cleared source_base_solid_id!
    mir_rots = [e for e in be.overlay.brush_entities if e.classname == "func_door_rotating"]
    assert len(mir_rots) == 2
    assert mir_rots[0].brush_entity_id != mir_rots[1].brush_entity_id
    mir_thaw_id = created_sym[-1].item_id
    mir_thaw_br = next(b for b in be.overlay.convex_brushes if b.brush_id == mir_thaw_id)
    assert mir_thaw_br.source_base_solid_id is None

    # 21) VmfClipboard Copy/Paste across ALL types (scaled prop + scaled mprefab + thawed wall piece + 2-solid trigger + rotating door!)
    clip_snap = copy_vmf_selection_to_clipboard(be, sym_refs)
    assert clip_snap is not None and len(clip_snap.convex_brushes) == 4 and len(clip_snap.brush_entities) == 2
    pasted_refs = paste_vmf_clipboard_at(be, clip_snap, (-760.0, 260.0, 0.0), ground_snap=False, record_history=True)
    assert len(pasted_refs) == 6
    assert len([e for e in be.overlay.brush_entities if e.classname == "func_door_rotating"]) == 3
    pasted_thaw_ref = pasted_refs[-1]
    pasted_thaw_br = next(b for b in be.overlay.convex_brushes if b.brush_id == pasted_thaw_ref.item_id)
    assert pasted_thaw_br.source_base_solid_id is None

    total_steps = be.history.undo_depth
    assert total_steps >= 22, f"Expected >= 22 VMF undo steps, got {total_steps}"

    # --- Snapshot final state: JSON, CompositeBVH triangles, replaced_world_solid_ids, EMPIRES_INGAME matrix ---
    final_json = json.dumps(be.overlay.to_dict(), sort_keys=True)
    final_replaced = be.overlay.replaced_world_solid_ids
    final_bvh_tuple = (
        be.surface.bvh.triangle_count,
        be.surface.bvh.static_bvh.triangle_count,
        be.surface.bvh.displacement_bvh.triangle_count,
        be.surface.bvh.brush_bvh.triangle_count if be.surface.bvh.brush_bvh is not None else 0,
    )
    assert final_replaced == (10,)
    assert final_bvh_tuple[3] > 0
    grid_xy = [-768.0, -384.0, 0.0, 384.0, 768.0]
    matrix_before = _sample_buildability_matrix(EmpiresBuildContext(None, None, scene_backend=be), grid_xy, grid_xy)

    # --- 20+-Step Undo ALL the way back to 0, then Redo ALL the way forward ---
    for _ in range(total_steps):
        assert be.undo() is True
    assert be.history.undo_depth == 0
    assert be.overlay.replaced_world_solid_ids == ()
    assert be.surface.bvh.triangle_count == step0_bvh_tris
    assert be.surface.bvh.static_bvh.triangle_count == step0_static_tris
    assert json.dumps(be.overlay.to_dict(), sort_keys=True) == step0_json

    for _ in range(total_steps):
        assert be.redo() is True
    assert be.history.undo_depth == total_steps
    assert json.dumps(be.overlay.to_dict(), sort_keys=True) == final_json
    assert be.overlay.replaced_world_solid_ids == final_replaced
    assert (
        be.surface.bvh.triangle_count,
        be.surface.bvh.static_bvh.triangle_count,
        be.surface.bvh.displacement_bvh.triangle_count,
        be.surface.bvh.brush_bvh.triangle_count if be.surface.bvh.brush_bvh is not None else 0,
    ) == final_bvh_tuple
    assert _sample_buildability_matrix(EmpiresBuildContext(None, None, scene_backend=be), grid_xy, grid_xy) == matrix_before

    # --- Cold-start persistence (.mapire.json sidecar) -> fresh EditorSession reload ---
    io_svc = VmfSceneIoService()
    sidecar_res = io_svc.save_sidecar(VmfSidecarSaveRequest(source_vmf_path=vmf_path, overlay=be.overlay))
    assert sidecar_res.saved_path.is_file()
    reloaded = io_svc.load_scene(VmfSceneLoadRequest(vmf_path=vmf_path, load_sidecar=True))
    fresh_pc = ProjectController(new_project_state())
    fresh_sc = SceneController(fresh_pc)
    fresh_sess = EditorSession(fresh_pc, fresh_sc)
    try:
        fresh_sc.commit_loaded_vmf_scene(reloaded)
        fresh_be = fresh_sc.vmf_backend
        assert fresh_be is not None
        assert fresh_sess.is_vmf_overlay_mode is True
        assert json.dumps(fresh_be.overlay.to_dict(), sort_keys=True) == final_json
        assert fresh_be.overlay.replaced_world_solid_ids == final_replaced
        _assert_brushes_lossless_equal(fresh_be.overlay.convex_brushes, be.overlay.convex_brushes)
        assert fresh_be.overlay.brush_entities == be.overlay.brush_entities
        assert (
            fresh_be.surface.bvh.triangle_count,
            fresh_be.surface.bvh.static_bvh.triangle_count,
            fresh_be.surface.bvh.displacement_bvh.triangle_count,
            fresh_be.surface.bvh.brush_bvh.triangle_count if fresh_be.surface.bvh.brush_bvh is not None else 0,
        ) == final_bvh_tuple
        reloaded_rock = next(o for o in fresh_be.objects.active_objects() if o.hammer_id == 40)
        assert reloaded_rock.model == ROCK_MODEL and reloaded_rock.scale == pytest.approx(1.35)
    finally:
        fresh_sess.dispose()


# ======================================================================
# 3) Live-MCP Fuzzing, ACID 10-Op Rollback, 6 Resources, Dossier & nf_heavy Drive-Through
# ======================================================================


@pytest.mark.parametrize("backend_mode", ["native", "python"])
def test_live_mcp_fuzzing_acid_resources_dossier_and_nf_heavy_drive(
    backend_mode: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _activate_backend(backend_mode, monkeypatch)
    sessions_dir = tmp_path / f"live_sessions_{backend_mode}"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))

    vmf_path = tmp_path / f"live_torture_{backend_mode}.vmf"
    vmf_path.write_text(_build_torture_base_vmf(), encoding="utf-8", newline="\n")
    glb_def = _import_glb_as_mprefab_def(tmp_path, "glb_arch_live_01")

    app = _app()
    win = MainWindow(ProjectController(new_project_state()))
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    server = MapireMcpServer(sessions_dir=sessions_dir)
    try:
        assert win.live_bridge is not None and win.live_bridge.is_listening
        # Load VMF cleanly into running MainWindow & register 3-hull .glb archway definition
        assert win.open_workspace_file(vmf_path, check_dirty=False) is True
        win.wait_for_pending_io()
        app.processEvents()
        be = win.scene_controller.vmf_backend
        assert be is not None
        win.project_controller.execute(RegisterMprefabDefinition(glb_def))
        app.processEvents()

        def rpc(method: str, params: dict[str, Any], rid: int) -> dict[str, Any]:
            resp = _run_while_pumping_qt(
                app, lambda: server.handle_message({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            )
            assert resp is not None
            return resp

        # Confirm live bridge sees active VMF window
        st_resp = rpc("tools/call", {"name": "mapire_bridge_status", "arguments": {}}, 1)
        assert st_resp["result"]["isError"] is False
        assert st_resp["result"]["structuredContent"]["execution_mode"] == "live_gui"

        pre_json = json.dumps(be.overlay.to_dict(), sort_keys=True)
        pre_undo = be.history.undo_depth
        rock_obj = next(o for o in be.objects.active_objects() if o.hammer_id == 40)
        bush_obj = next(o for o in be.objects.active_objects() if o.hammer_id == 41)

        # --- 3a) Mixed 10-Op Fuzzing Batch with deliberate error in Op 10 -> 0 mutations! ---
        fuzz_ops_10 = [
            {"op": "add_entity", "classname": "info_target", "origin": [-640.0, 200.0, 16.0], "keyvalues": {"targetname": "fuzz_t1"}},
            {"op": "scale_prop", "object_id": rock_obj.object_id, "scale": 1.35},
            {"op": "scale_prop", "object_id": bush_obj.object_id, "scale": 1.50},
            {"op": "create_convex_brush", "shape": "box", "bounds_min": [-300.0, 250.0, 0.0], "bounds_max": [-180.0, 370.0, 96.0], "material": CONCRETE_MAT},
            {"op": "push_pull_brush_face", "brush_id": "$step_3", "face": "+x", "delta_hu": 32.0, "texture_lock": True},
            {"op": "bevel_brush_edge", "brush_id": "$step_3", "edge": ["+z", "+x"], "inset_hu": 16.0},
            {"op": "create_convex_brush", "shape": "box", "bounds_min": [-300.0, -350.0, 0.0], "bounds_max": [-180.0, -250.0, 96.0], "material": CONCRETE_MAT},
            {"op": "tie_brushes_to_entity", "brush_ids": ["$step_6"], "classname": "func_door", "properties": {"targetname": "fuzz_door"}},
            {"op": "thaw_base_vmf_solid", "solid_id": 10},
            # Op 10 (index 9): DELIBERATE ERROR -> Areaportal Sealer Protected wall #20!
            {"op": "thaw_base_vmf_solid", "solid_id": 20},
        ]
        fuzz_resp = rpc("tools/call", {"name": "mapire_apply_scene_batch", "arguments": {"operations": fuzz_ops_10}}, 2)
        fuzz_data = fuzz_resp["result"]["structuredContent"]
        assert fuzz_data["ok"] is False
        assert fuzz_data["step_index"] == 9, f"Unexpected fuzz_data: {fuzz_data}"
        assert fuzz_data["code"] == "AREAPORTAL_SEALER_PROTECTED"
        assert json.dumps(be.overlay.to_dict(), sort_keys=True) == pre_json
        assert be.history.undo_depth == pre_undo
        assert be.overlay.replaced_world_solid_ids == ()

        # --- 3b) Valid Combined Batch across Etappe 1-3 -> 1 atomic Undo + 1x Ctrl+Z rollback ---
        # Layout along Y=0 drive corridor from X=-760 -> X=+640:
        # - X=-500: 3-hull .glb archway @ 1.15x (clear center lane |y| < 180 HU)
        # - X=-320..-120: gentle driveable ConvexBrush wedge ramp (0 -> 24 HU up, 24 HU deck, 24 -> 0 HU down)
        # - X=-120..-40: 2-solid trigger_multiple (nonsolid TOOLS/TOOLSTRIGGER) right across Y=0 lane!
        # - X=0: Thawed Base-VMF wall #10 (-16..16, -320..320, 0..320) punched with 320x224 Hangar Gate!
        combo_ops = [
            {"op": "scale_prop", "object_id": rock_obj.object_id, "scale": 1.35},
            {"op": "scale_prop", "object_id": bush_obj.object_id, "scale": 1.50},
            {"op": "place_mprefab", "asset_id": glb_def.asset_id, "origin": [-500.0, 0.0, 0.0], "yaw": 0.0, "scale": 1.15},
            {"op": "create_convex_brush", "shape": "box", "bounds_min": [-340.0, -144.0, 0.0], "bounds_max": [-220.0, 144.0, 24.0], "material": CONCRETE_MAT},
            {"op": "deform_brush_edge_or_vertices", "brush_id": "$step_3", "edge_faces": ["+z", "-x"], "delta_xyz": [0.0, 0.0, -24.0]},
            {"op": "create_convex_brush", "shape": "box", "bounds_min": [-220.0, -144.0, 0.0], "bounds_max": [-100.0, 144.0, 24.0], "material": CONCRETE_MAT},
            {"op": "deform_brush_edge_or_vertices", "brush_id": "$step_5", "edge_faces": ["+z", "+x"], "delta_xyz": [0.0, 0.0, -24.0]},
            {"op": "create_convex_brush", "shape": "box", "bounds_min": [-100.0, -144.0, 0.0], "bounds_max": [-60.0, 144.0, 160.0], "material": CONCRETE_MAT},
            {"op": "create_convex_brush", "shape": "box", "bounds_min": [-60.0, -144.0, 0.0], "bounds_max": [-20.0, 144.0, 160.0], "material": CONCRETE_MAT},
            {"op": "tie_brushes_to_entity", "brush_ids": ["$step_7", "$step_8"], "classname": "trigger_multiple", "properties": {"targetname": "drive_trigger"}, "apply_tool_material": True},
            {"op": "create_convex_brush", "shape": "box", "bounds_min": [240.0, -480.0, 0.0], "bounds_max": [304.0, -352.0, 160.0], "material": CONCRETE_MAT},
            {"op": "tie_brushes_to_entity", "brush_ids": ["$step_10"], "classname": "func_door", "properties": {"targetname": "side_door"}, "connections": [["OnOpen", "relay_ok,Trigger,,0.1,-1"]]},
            {"op": "thaw_base_vmf_solid", "solid_id": 10},
            {"op": "punch_brush_opening", "brush_id": "$step_12", "face": "+x", "width_hu": 320.0, "height_hu": 224.0, "sill_offset_hu": 0.0},
        ]
        ok_resp = rpc("tools/call", {"name": "mapire_apply_scene_batch", "arguments": {"operations": combo_ops}}, 3)
        assert ok_resp["result"]["isError"] is False, f"combo_ops failed: {ok_resp}"
        ok_data = ok_resp["result"]["structuredContent"]
        assert ok_data["ok"] is True
        assert be.history.undo_depth == pre_undo + 1
        assert 10 in be.overlay.replaced_world_solid_ids

        # 1x Ctrl+Z -> exact pre-batch state, then redo back!
        post_combo_json = json.dumps(be.overlay.to_dict(), sort_keys=True)
        assert be.undo() is True
        assert json.dumps(be.overlay.to_dict(), sort_keys=True) == pre_json
        assert be.overlay.replaced_world_solid_ids == ()
        assert be.redo() is True
        assert json.dumps(be.overlay.to_dict(), sort_keys=True) == post_combo_json

        # --- 3c) Verify ALL 6 mapire:// resources ---
        for idx_r, uri in enumerate(RESOURCE_URIS, start=10):
            r_resp = rpc("resources/read", {"uri": uri}, idx_r)
            assert "result" in r_resp and "contents" in r_resp["result"], f"Resource failed: {uri} -> {r_resp}"
            text_payload = r_resp["result"]["contents"][0]["text"]
            parsed = json.loads(text_payload)
            assert isinstance(parsed, dict) and len(parsed) >= 1, f"Empty resource payload for {uri}"

        # --- 3d) Focus camera onto drive corridor & verify Copy Agent Scene Dossier ---
        foc_resp = rpc(
            "tools/call",
            {
                "name": "mapire_focus_or_select",
                "arguments": {"origin_hu": [-500.0, 0.0, 80.0], "distance_hu": 640.0, "switch_to_3d": True},
            },
            19,
        )
        assert foc_resp["result"]["isError"] is False
        ctx_resp = rpc("tools/call", {"name": "mapire_get_live_context", "arguments": {"nearby_radius_hu": 1200.0}}, 20)
        assert ctx_resp["result"]["isError"] is False
        live_ctx = ctx_resp["result"]["structuredContent"]
        assert live_ctx["replaced_world_solid_ids"] == [10]
        dossier = win.live_bridge.build_agent_scene_dossier_text()
        assert glb_def.asset_id in dossier
        assert "trigger_multiple" in dossier
        assert "func_door" in dossier
        assert "10" in dossier

        # --- 3e) nf_heavy continuous drive through .glb archway + ConvexBrush ramp + trigger_multiple + thawed wall gate! ---
        drive_resp = rpc(
            "tools/call",
            {
                "name": "mapire_probe_tactics_and_vehicle",
                "arguments": {
                    "start_xy": [-740.0, 0.0],
                    "waypoints": [[-500.0, 0.0], [-220.0, 0.0], [-60.0, 0.0], [0.0, 0.0], [220.0, 0.0]],
                    "goal_xy": [520.0, 0.0],
                    "unit": "nf_heavy",
                    "max_time_s": 45.0,
                    "include_check_report": True,
                },
            },
            21,
        )
        assert drive_resp["result"]["isError"] is False
        dp = drive_resp["result"]["structuredContent"]["drive_probe"]
        assert dp["reached_goal"] is True, f"nf_heavy failed obstacle course: {dp}"
        assert dp["stuck"] is False
        assert dp["min_belly_clearance_hu"] > 0.0
        assert dp["max_slope_deg"] > 2.0, f"Expected nf_heavy to actually climb the ConvexBrush ramp: {dp}"

        # Negative collision proof: driving straight into solid unpunched wing of thawed wall #10 at Y=+240 MUST NOT teleport through!
        blocked_resp = rpc(
            "tools/call",
            {
                "name": "mapire_probe_tactics_and_vehicle",
                "arguments": {
                    "start_xy": [-260.0, 240.0],
                    "goal_xy": [260.0, 240.0],
                    "unit": "nf_heavy",
                    "max_time_s": 12.0,
                },
            },
            22,
        )
        assert blocked_resp["result"]["isError"] is False
        bp = blocked_resp["result"]["structuredContent"]["drive_probe"]
        assert bp["reached_goal"] is False, f"Solid wing of thawed wall #10 failed to block nf_heavy: {bp}"
    finally:
        server.dispose()
        win.close()
        win.deleteLater()
        app.processEvents()
