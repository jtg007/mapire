"""Wave-1 tests for core/scene BVH, multi-level queries, emp_comm_restrict, and boundaries (D-160)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from core.analysis import analyze_scene, measure_build_areas_scene
from core.scene import (
    ObjectStore,
    ProceduralSceneBackend,
    RestrictionZone2D,
    SceneAnchor,
    SceneAnchors,
    SceneBackend,
    SceneBounds,
    SurfaceQuery,
    TriangleBVH,
    TriangleMeshData,
    VmfBaseSceneData,
    VmfLoadStats,
    VmfOverlaySceneBackend,
)
from core.serialization import load_project
from core.terrain.generator import generate_terrain


def _quad_mesh(z: float, half: float = 512.0, kind: int = TriangleMeshData.KIND_WORLD_BRUSH, sid: int = 1):
    verts = np.array(
        [
            [-half, -half, z],
            [half, -half, z],
            [half, half, z],
            [-half, half, z],
        ],
        dtype=np.float32,
    )
    idx = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    kinds = np.full((2,), kind, dtype=np.uint8)
    sids = np.full((2,), sid, dtype=np.int32)
    return verts, idx, kinds, sids


def test_core_scene_has_no_qt_or_srctools_or_source_imports():
    import ast

    scene_dir = Path("core/scene")
    for py_file in sorted(scene_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in ("PySide6", "srctools", "source"), f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in ("PySide6", "srctools", "source"), f"Forbidden from-import {node.module} in {py_file}"


def test_bvh_multi_level_bridge_and_3d_line_of_sight():
    # Ground floor at z=0 (-1024..1024) + bridge deck at z=256 (-256..256) + vertical wall at x=400
    v_g, i_g, k_g, s_g = _quad_mesh(0.0, half=1024.0, kind=TriangleMeshData.KIND_DISPLACEMENT, sid=10)
    v_b, i_b, k_b, s_b = _quad_mesh(256.0, half=256.0, kind=TriangleMeshData.KIND_DETAIL_BRUSH, sid=20)
    # Vertical blocking wall at x=500, y in [-200, 200], z in [0, 200]
    v_w = np.array(
        [[500, -200, 0], [500, 200, 0], [500, 200, 200], [500, -200, 200]],
        dtype=np.float32,
    )
    i_w = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    k_w = np.full((2,), TriangleMeshData.KIND_WORLD_BRUSH, dtype=np.uint8)
    s_w = np.full((2,), 30, dtype=np.int32)

    verts = np.vstack([v_g, v_b, v_w])
    idx = np.vstack([i_g, i_b + 4, i_w + 8])
    kinds = np.concatenate([k_g, k_b, k_w])
    sids = np.concatenate([s_g, s_b, s_w])
    mesh = TriangleMeshData(verts, idx, kinds, sids)

    bvh = TriangleBVH(mesh)
    layers_center = bvh.sample_layers_at(0.0, 0.0)
    assert len(layers_center) == 2
    assert abs(layers_center[0].z - 256.0) < 1e-3
    assert abs(layers_center[1].z - 0.0) < 1e-3

    # ref_z near ground selects under-bridge floor; ref_z on bridge selects upper deck
    under = bvh.sample_ground(0.0, 0.0, ref_z=10.0)
    over = bvh.sample_ground(0.0, 0.0, ref_z=260.0)
    assert under is not None and abs(under.z - 0.0) < 1e-3
    assert over is not None and abs(over.z - 256.0) < 1e-3

    # 3D LOS blocked by vertical wall at x=500 at z=64, but clear over the wall at z=240
    hit = bvh.line_of_sight((100.0, 0.0, 64.0), (800.0, 0.0, 64.0))
    assert hit is not None
    assert abs(hit.x - 500.0) < 1.0
    clear = bvh.line_of_sight((100.0, 0.0, 240.0), (800.0, 0.0, 240.0))
    assert clear is None


def test_build_areas_scene_respects_emp_comm_restrict():
    # Completely flat 4096x4096 terrain with BE base at (0, 0)
    v_g, i_g, k_g, s_g = _quad_mesh(0.0, half=2048.0, kind=TriangleMeshData.KIND_DISPLACEMENT, sid=1)
    mesh = TriangleMeshData(v_g, i_g, k_g, s_g)
    bvh = TriangleBVH(mesh)
    bounds = SceneBounds(-2048.0, 2048.0, -2048.0, 2048.0, 0.0, 0.0)
    hf = bvh.derive_primary_heightfield(bounds, grid_width=65, grid_height=65)

    base_anchor = SceneAnchor("base-BE", "base", 0.0, 0.0, 0.0, faction="BE")
    free_backend = VmfOverlaySceneBackend(
        VmfBaseSceneData(
            scene_name="free_flat",
            source_vmf_path="free.vmf",
            source_vmf_sha256="0" * 64,
            bounds=bounds,
            mesh=mesh,
            primary_heightfield=hf,
            objects=(),
            anchors=SceneAnchors(bases=(base_anchor,)),
            inspection_volumes=(),
            warnings=(),
            stats=VmfLoadStats(),
            bvh=bvh,
        )
    )
    restricted_backend = VmfOverlaySceneBackend(
        VmfBaseSceneData(
            scene_name="restricted_flat",
            source_vmf_path="restricted.vmf",
            source_vmf_sha256="0" * 64,
            bounds=bounds,
            mesh=mesh,
            primary_heightfield=hf,
            objects=(),
            anchors=SceneAnchors(
                bases=(base_anchor,),
                comm_restrictions=(
                    RestrictionZone2D("cr1", "comm_restrict", -1500.0, 1500.0, -1500.0, 1500.0, -64.0, 256.0),
                ),
            ),
            inspection_volumes=(),
            warnings=(),
            stats=VmfLoadStats(),
            bvh=bvh,
        )
    )

    rep_free, cnt_free = measure_build_areas_scene(free_backend, base_radius_hu=1500.0)
    rep_res, cnt_res = measure_build_areas_scene(restricted_backend, base_radius_hu=1500.0)
    assert cnt_free == 0
    assert cnt_res > 0
    assert rep_free.bases[0].side_hu > rep_res.bases[0].side_hu
    assert rep_free.bases[0].side_hu > 2000.0


def test_procedural_scene_backend_conforms_to_shared_protocol():
    state = load_project("examples/canyon_paths.project.json")
    terrain = generate_terrain(state)
    backend = ProceduralSceneBackend(state, terrain)
    assert isinstance(backend, SceneBackend)
    assert isinstance(backend.surface, SurfaceQuery)
    assert isinstance(backend.objects, ObjectStore)
    assert backend.capabilities.supports_procedural_generation is True
    report = analyze_scene(backend)
    assert report.relief.elevation_range_hu > 0.0
    assert len(report.build_areas.bases) == 2
