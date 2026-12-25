"""Tests for Single-Source-of-Truth dynamic effective VMF bounds (Blank VMF Stage 1A)."""

from __future__ import annotations

import numpy as np

from core.convex_brush import make_box_brush
from core.scene.bvh_composite import CompositeBVH
from core.scene.interfaces import SceneAnchors, SceneBounds, TriangleMeshData
from core.scene.overlay import AddedEntity, VmfOverlayDocument
from core.scene.vmf_backend import VmfOverlaySceneBackend
from core.scene.vmf_empires_params import read_vmf_empires_overview
from core.scene.vmf_surface_store import VmfBaseSceneData, VmfLoadStats


def _empty_mesh() -> TriangleMeshData:
    return TriangleMeshData(
        vertices=np.zeros((0, 3), dtype=np.float32),
        indices=np.zeros((0, 3), dtype=np.int32),
        surface_kinds=np.zeros((0,), dtype=np.uint8),
        source_ids=np.zeros((0,), dtype=np.int32),
        face_colors=np.zeros((0, 3), dtype=np.float32),
        vertex_normals=np.zeros((0, 3), dtype=np.float32),
        vertex_uvs=np.zeros((0, 2), dtype=np.float32),
        vertex_alphas=np.zeros((0,), dtype=np.float32),
        material_ids=np.zeros((0,), dtype=np.int32),
        material_names=(),
    )


def _make_blank_base(name: str = "emp_blank_test") -> VmfBaseSceneData:
    mesh = _empty_mesh()
    bvh = CompositeBVH.from_mesh(mesh)
    bounds = SceneBounds(-1024.0, 1024.0, -1024.0, 1024.0, 0.0, 0.0)
    hf = bvh.derive_primary_heightfield(bounds, grid_width=33, grid_height=33)
    return VmfBaseSceneData(
        scene_name=name,
        source_vmf_path=f"/virtual/{name}.vmf",
        source_vmf_sha256="0" * 64,
        bounds=bounds,
        mesh=mesh,
        primary_heightfield=hf,
        objects=(),
        anchors=SceneAnchors(),
        inspection_volumes=(),
        warnings=(),
        stats=VmfLoadStats(),
        bvh=bvh,
    )


def _make_populated_base(name: str = "emp_full_test") -> VmfBaseSceneData:
    verts = np.array(
        [
            [-1024.0, -1024.0, 0.0],
            [1024.0, -1024.0, 0.0],
            [1024.0, 1024.0, 0.0],
            [-1024.0, 1024.0, 0.0],
        ],
        dtype=np.float32,
    )
    idxs = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    mesh = TriangleMeshData(
        vertices=verts,
        indices=idxs,
        surface_kinds=np.array([TriangleMeshData.KIND_WORLD_BRUSH, TriangleMeshData.KIND_WORLD_BRUSH], dtype=np.uint8),
        source_ids=np.array([1, 1], dtype=np.int32),
        face_colors=np.full((2, 3), 0.5, dtype=np.float32),
        vertex_normals=np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (4, 1)),
        vertex_uvs=np.zeros((4, 2), dtype=np.float32),
        vertex_alphas=np.zeros((4,), dtype=np.float32),
        material_ids=np.zeros((2,), dtype=np.int32),
        material_names=("concrete/concretefloor001a",),
    )
    bvh = CompositeBVH.from_mesh(mesh)
    bounds = bvh.bounds
    hf = bvh.derive_primary_heightfield(bounds, grid_width=33, grid_height=33)
    return VmfBaseSceneData(
        scene_name=name,
        source_vmf_path=f"/virtual/{name}.vmf",
        source_vmf_sha256="1" * 64,
        bounds=bounds,
        mesh=mesh,
        primary_heightfield=hf,
        objects=(),
        anchors=SceneAnchors(),
        inspection_volumes=(),
        warnings=(),
        stats=VmfLoadStats(world_brushes=1, triangles=2),
        bvh=bvh,
    )


def test_blank_base_bounds_heightfield_and_empires_overview_grow_dynamically() -> None:
    base = _make_blank_base()
    be = VmfOverlaySceneBackend(base)

    # Truly empty blank VMF keeps fallback bounds.
    assert be.effective_bounds == SceneBounds(-1024.0, 1024.0, -1024.0, 1024.0, 0.0, 0.0)
    assert be.surface.bounds == be.effective_bounds

    # Add a floor and a skybox ceiling spanning [-2048..2048, -1536..1536, -64..512].
    floor = make_box_brush(
        "brush_floor",
        (-2048.0, -1536.0, -64.0),
        (2048.0, 1536.0, 0.0),
        material="concrete/concretefloor001a",
        target_class="worldspawn",
    )
    ceiling = make_box_brush(
        "brush_sky",
        (-2048.0, -1536.0, 448.0),
        (2048.0, 1536.0, 512.0),
        material="tools/toolsskybox",
        target_class="worldspawn",
    )
    doc = be.overlay.with_convex_brushes((floor, ceiling))
    be.apply_overlay(doc)

    assert be.surface.bounds == SceneBounds(-2048.0, 2048.0, -1536.0, 1536.0, -64.0, 512.0)
    assert be.effective_bounds == be.surface.bounds

    # Primary heightfield must have re-derived to cover the grown playable bounds.
    hf = be.surface.primary_heightfield
    assert hf.min_x_hu == -2048.0
    assert hf.max_x_hu == 2048.0
    assert hf.min_y_hu == -1536.0
    assert hf.max_y_hu == 1536.0

    # Empires Commander Overview auto-bounds must automatically cover the grown arena.
    ov = read_vmf_empires_overview(be)
    assert ov.min_bounds_x <= -2048.0
    assert ov.max_bounds_x >= 2048.0
    assert ov.min_bounds_y >= 1536.0
    assert ov.max_bounds_y <= -1536.0


def test_blank_base_initial_overlay_restores_bounds_on_reload() -> None:
    base = _make_blank_base()
    room = make_box_brush(
        "brush_room",
        (0.0, 0.0, 0.0),
        (512.0, 512.0, 256.0),
        material="concrete/concretewall001a",
        target_class="worldspawn",
    )
    saved_overlay = VmfOverlayDocument(
        source_vmf="emp_blank_test.vmf",
        source_vmf_sha256=base.source_vmf_sha256,
        convex_brushes=(room,),
    )
    reloaded = VmfOverlaySceneBackend(base, initial_overlay=saved_overlay)
    assert reloaded.surface.bounds == SceneBounds(0.0, 512.0, 0.0, 512.0, 0.0, 256.0)
    assert reloaded.surface.primary_heightfield.min_x_hu == 0.0
    assert reloaded.surface.primary_heightfield.max_x_hu == 512.0


def test_skybox_3d_group_and_sky_camera_do_not_pollute_playable_bounds() -> None:
    base = _make_blank_base()
    be = VmfOverlaySceneBackend(base)

    arena = make_box_brush(
        "brush_arena",
        (-512.0, -512.0, 0.0),
        (512.0, 512.0, 256.0),
        material="concrete/concretefloor001a",
        target_class="worldspawn",
    )
    sky3d = make_box_brush(
        "brush_sky3d",
        (8000.0, 8000.0, 4000.0),
        (9000.0, 9000.0, 5000.0),
        material="tools/toolsskybox",
        target_class="worldspawn",
        group_id="skybox_3d",
    )
    sky_cam = AddedEntity(
        entity_id="ent_skycam",
        classname="sky_camera",
        origin=(8500.0, 8500.0, 4500.0),
    )
    doc = be.overlay.with_convex_brushes((arena, sky3d)).with_added_entity(sky_cam)
    be.apply_overlay(doc)

    # Note: brush_sky3d is excluded from playable bounds because group_id=="skybox_3d"
    # and skybox tool brushes do not enter solid collision BVH.
    assert be.surface.bounds == SceneBounds(-512.0, 512.0, -512.0, 512.0, 0.0, 256.0)


def test_blank_base_entity_only_uses_padded_bounds_until_geometry_added() -> None:
    base = _make_blank_base()
    be = VmfOverlaySceneBackend(base)

    spawn = AddedEntity(
        entity_id="ent_spawn",
        classname="emp_info_player_imp",
        origin=(2048.0, -1024.0, 64.0),
    )
    be.apply_overlay(be.overlay.with_added_entity(spawn))
    assert be.surface.bounds == SceneBounds(1792.0, 2304.0, -1280.0, -768.0, 64.0, 64.0)

    floor = make_box_brush(
        "brush_floor",
        (1536.0, -1536.0, 0.0),
        (2560.0, -512.0, 64.0),
        target_class="worldspawn",
    )
    be.apply_overlay(be.overlay.with_convex_brushes((floor,)))
    assert be.surface.bounds == SceneBounds(1536.0, 2560.0, -1536.0, -512.0, 0.0, 64.0)


def test_populated_base_keeps_bounds_for_interior_brushes_and_expands_for_exterior() -> None:
    base = _make_populated_base()
    be = VmfOverlaySceneBackend(base)
    assert be.surface.bounds == SceneBounds(-1024.0, 1024.0, -1024.0, 1024.0, 0.0, 0.0)

    interior = make_box_brush("brush_in", (-128.0, -128.0, 0.0), (128.0, 128.0, 0.0 + 16.0))
    be.apply_overlay(be.overlay.with_convex_brushes((interior,)))
    assert be.surface.bounds == SceneBounds(-1024.0, 1024.0, -1024.0, 1024.0, 0.0, 16.0)

    exterior = make_box_brush("brush_out", (1024.0, -256.0, 0.0), (2048.0, 256.0, 256.0))
    be.apply_overlay(be.overlay.with_convex_brushes((interior, exterior)))
    assert be.surface.bounds == SceneBounds(-1024.0, 2048.0, -1024.0, 1024.0, 0.0, 256.0)
