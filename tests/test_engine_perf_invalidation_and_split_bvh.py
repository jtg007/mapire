"""Wave 2 performance, domain invalidation, split CompositeBVH, and async safety regressions.

Covers:
1. 500-ray deterministic equivalence (`CompositeBVH == monolithic TriangleBVH`) across raycast
   (with `max_z`, `skip_source_ids`, `allow_source_ids`, `ignore_water`), `sample_layers_at`,
   `sample_ground`, `query_aabb_obstructions`, `_query_slanted_obb_solid_and_water`, 5-ray
   enclosed check (`surface_kind` + normals), and `derive_primary_heightfield` before/after
   displacement sculpt & undo, plus zero-rebuild alpha-paint fast-path.
2. Stale-worker revision protection (Spur B P1-5): edit while async BSP-Rescue runs never
   stamps stale result onto the newer revision, runs off-main-thread on a frozen snapshot,
   never blocks with `prev.wait()`, and shares `BalanceAuditReport` without re-auditing on
   pure selection changes.
3. Light-Fast-Path I/O safety (Spur B P1-8) & typed `SceneOverlaySyncKey`: visual-only light
   edits take the fast path, while light add/delete, `targetname` rename, or connection edits
   invalidate `IO_TOPOLOGY` and update broken outputs immediately.
4. Zero TopDown CPU/cutaway rebuilds on light/entity/KV/I/O/volume/zone/route edits and
   deferred minimap TopDown FBO readbacks during active 3D live preview.
5. Single-compile mirrored spray cluster (`apply_overlay` 1×, `undo` 0×) and deep-copy
   immutability in `VmfOverlayDocument.from_dict()` / `to_dict()`.
6. Synthetic 3,500-entity frame-budget test for vectorized 3D entity hover picking, `O(N+E)`
   I/O graph build, live preview compile, and virtualized `VmfOutlinerPanel`.
"""

from __future__ import annotations

from pathlib import Path
from threading import Event
import time
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from core import ProjectState
from core.scene import (
    AddedEntity,
    CompositeBVH,
    EntityIoOverride,
    EntityOutputEntry,
    OverlayChangeMask,
    PlaceableCatalogEntry,
    ProceduralZone,
    SceneAnchors,
    SceneBounds,
    SceneObject,
    TriangleBVH,
    TriangleMeshData,
    VmfBaseSceneData,
    VmfDisplacementPatch,
    VmfLoadStats,
    VmfMirrorAxis,
    VmfOverlayDocument,
    VmfOverlayRoute,
    VmfOverlaySceneBackend,
    VmfRescueAnalysisSnapshot,
    add_entity_output_to_overlay,
    build_vmf_io_graph,
    commit_displacement_preview_with_reground,
    compute_overlay_change_mask,
    get_entity_pick_index_3d,
    is_light_only_overlay_diff,
    preview_displacement_stroke_on_backend,
)
from core.scene.vmf_collision_ghost import _query_slanted_obb_solid_and_water
from core.block_zones import VmfBlockVolume
from ui.project_controller import ProjectController
from ui.main_window import MainWindow
from ui.minimap_preview import MinimapPreviewWidget
from ui.viewport_3d_scene_sync import SceneOverlaySyncKey, build_scene_overlay_sync_key
from ui.vmf_live_lights_3d import sync_vmf_light_only_canvas_3d
from ui.vmf_outliner_panel import VmfOutlinerPanel
from ui.vmf_topdown_renderer import VmfTopDownRenderer
from ui.vmf_workflow_service import VmfBspRescueCheckSnapshot


def _qapp() -> QApplication:
    app = QApplication.instance()
    return app if isinstance(app, QApplication) else QApplication([])


def _build_mixed_static_and_disp_mesh() -> tuple[TriangleMeshData, tuple[VmfDisplacementPatch, ...]]:
    """Build a deterministic mesh with static floor, bridge, solid box, water, and a Power-3 displacement."""
    verts: list[list[float]] = []
    indices: list[list[int]] = []
    kinds: list[int] = []
    sids: list[int] = []

    def add_quad(p0, p1, p2, p3, kind: int, sid: int) -> None:
        base = len(verts)
        verts.extend([p0, p1, p2, p3])
        indices.append([base, base + 1, base + 2])
        indices.append([base, base + 2, base + 3])
        kinds.extend([kind, kind])
        sids.extend([sid, sid])

    # Static world brush floor at z=0 covering [-1024..0] x [-1024..1024]
    add_quad([-1024.0, -1024.0, 0.0], [0.0, -1024.0, 0.0], [0.0, 1024.0, 0.0], [-1024.0, 1024.0, 0.0], TriangleMeshData.KIND_WORLD_BRUSH, 10)
    # Multi-level bridge deck above static floor at z=256
    add_quad([-768.0, -256.0, 256.0], [-256.0, -256.0, 256.0], [-256.0, 256.0, 256.0], [-768.0, 256.0, 256.0], TriangleMeshData.KIND_DETAIL_BRUSH, 11)
    # Closed solid bunker box [-640..-384] x [384..640] x [0..192] (outward normals for 5-ray enclosed test)
    x0, x1, y0, y1, z0, z1 = -640.0, -384.0, 384.0, 640.0, 0.0, 192.0
    add_quad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], TriangleMeshData.KIND_WORLD_BRUSH, 12)  # +Z
    add_quad([x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [x1, y0, z0], TriangleMeshData.KIND_WORLD_BRUSH, 13)  # -Z
    add_quad([x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1], TriangleMeshData.KIND_WORLD_BRUSH, 14)  # +X
    add_quad([x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], TriangleMeshData.KIND_WORLD_BRUSH, 15)  # -X
    add_quad([x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], TriangleMeshData.KIND_WORLD_BRUSH, 16)  # +Y
    add_quad([x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [x0, y0, z0], TriangleMeshData.KIND_WORLD_BRUSH, 17)  # -Y
    # Water basin at z=-32 covering [-512..-128] x [-896..-512]
    add_quad([-512.0, -896.0, -32.0], [-128.0, -896.0, -32.0], [-128.0, -512.0, -32.0], [-512.0, -512.0, -32.0], TriangleMeshData.KIND_WATER, 18)

    # Power-3 (9x9) displacement patch covering [0..1024] x [-1024..1024]
    disp_start = len(verts)
    size = 9
    for r in range(size):
        for c in range(size):
            x = 0.0 + (1024.0 * c) / (size - 1)
            y = -1024.0 + (2048.0 * r) / (size - 1)
            z = 24.0 * np.sin(c * 0.6) * np.cos(r * 0.5)
            verts.append([float(x), float(y), float(z)])
    for r in range(size - 1):
        for c in range(size - 1):
            i00 = disp_start + r * size + c
            i10 = i00 + 1
            i01 = i00 + size
            i11 = i01 + 1
            indices.append([i00, i10, i11])
            indices.append([i00, i11, i01])
            kinds.extend([TriangleMeshData.KIND_DISPLACEMENT, TriangleMeshData.KIND_DISPLACEMENT])
            sids.extend([200, 200])

    v_arr = np.asarray(verts, dtype=np.float32)
    i_arr = np.asarray(indices, dtype=np.int32)
    k_arr = np.asarray(kinds, dtype=np.uint8)
    s_arr = np.asarray(sids, dtype=np.int32)
    n_tris = i_arr.shape[0]
    mesh = TriangleMeshData(
        vertices=v_arr,
        indices=i_arr,
        surface_kinds=k_arr,
        source_ids=s_arr,
        face_colors=np.full((n_tris, 3), 0.6, dtype=np.float32),
        vertex_normals=np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (v_arr.shape[0], 1)),
        vertex_uvs=np.zeros((v_arr.shape[0], 2), dtype=np.float32),
        vertex_alphas=np.zeros((v_arr.shape[0],), dtype=np.float32),
        material_ids=np.zeros((n_tris,), dtype=np.int32),
        material_names=("nature/grass",),
    )
    patch = VmfDisplacementPatch(
        side_id=200,
        size=size,
        power=3,
        vertex_start=disp_start,
        base_normal=(0.0, 0.0, 1.0),
        material_name="nature/grass",
    )
    return mesh, (patch,)


def _make_backend_from_mesh(
    mesh: TriangleMeshData,
    patches: tuple[VmfDisplacementPatch, ...],
    objects: tuple[SceneObject, ...] = (),
) -> VmfOverlaySceneBackend:
    bvh = CompositeBVH.from_mesh(mesh)
    bounds = bvh.bounds
    hf = bvh.derive_primary_heightfield(bounds, grid_width=65, grid_height=65)
    base = VmfBaseSceneData(
        scene_name="wave2_test",
        source_vmf_path="wave2_test.vmf",
        source_vmf_sha256="deadbeef",
        bounds=bounds,
        mesh=mesh,
        primary_heightfield=hf,
        objects=objects,
        anchors=SceneAnchors(),
        inspection_volumes=(),
        warnings=(),
        stats=VmfLoadStats(),
        displacement_patches=patches,
        bvh=bvh,
    )
    return VmfOverlaySceneBackend(base)


def _assert_composite_equals_monolithic(comp: CompositeBVH, mono: TriangleBVH, *, seed: int) -> None:
    b = mono.bounds
    rng = np.random.default_rng(seed)

    # 1) 500 deterministic rays covering cutaway max_z, skip/allow_source_ids, ignore_water
    hits_found = 0
    for i in range(500):
        ox = float(rng.uniform(b.min_x - 128.0, b.max_x + 128.0))
        oy = float(rng.uniform(b.min_y - 128.0, b.max_y + 128.0))
        oz = float(rng.uniform(b.min_z - 64.0, b.max_z + 400.0))
        if i % 4 == 0:
            d = (0.0, 0.0, -1.0)
        elif i % 4 == 1:
            d = (0.0, 0.0, 1.0)
        else:
            dv = rng.normal(size=3)
            dv /= max(1e-6, float(np.linalg.norm(dv)))
            d = (float(dv[0]), float(dv[1]), float(dv[2]))
        cut_z = float(rng.uniform(-16.0, 220.0)) if (i % 5 == 0) else None
        skip_s = frozenset({11, 12}) if (i % 7 == 0) else None
        allow_s = frozenset({10, 200}) if (i % 11 == 0) else None
        ign_w = (i % 6 != 0)
        h1 = comp.raycast((ox, oy, oz), d, 8000.0, ignore_water=ign_w, max_z=cut_z, skip_source_ids=skip_s, allow_source_ids=allow_s)
        h2 = mono.raycast((ox, oy, oz), d, 8000.0, ignore_water=ign_w, max_z=cut_z, skip_source_ids=skip_s, allow_source_ids=allow_s)
        assert (h1 is None) == (h2 is None), f"ray {i}: presence mismatch"
        if h1 is not None and h2 is not None:
            hits_found += 1
            assert abs(h1.distance_hu - h2.distance_hu) < 1e-2, f"ray {i}: dist {h1.distance_hu} vs {h2.distance_hu}"
            assert h1.surface_kind == h2.surface_kind, f"ray {i}: kind {h1.surface_kind} vs {h2.surface_kind}"
            assert h1.source_id == h2.source_id, f"ray {i}: sid {h1.source_id} vs {h2.source_id}"
            assert np.allclose(h1.normal, h2.normal, atol=1e-3), f"ray {i}: normal {h1.normal} vs {h2.normal}"
    assert hits_found >= 120

    # 2) 5-ray enclosed check inside solid box (-512, 512, 64) AND above displacement (512, 0, 96)
    for probe in ((-512.0, 512.0, 64.0), (512.0, 0.0, 96.0), (-512.0, 0.0, 64.0)):
        for rdir in ((1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)):
            h1 = comp.raycast(probe, rdir, 4096.0)
            h2 = mono.raycast(probe, rdir, 4096.0)
            assert (h1 is None) == (h2 is None)
            if h1 is not None and h2 is not None:
                assert abs(h1.distance_hu - h2.distance_hu) < 1e-2
                assert h1.surface_kind == h2.surface_kind
                assert np.allclose(h1.normal, h2.normal, atol=1e-3)

    # 3) Multi-level ground & layer sampling
    for px, py, rz in ((-512.0, 0.0, 100.0), (-512.0, 0.0, 300.0), (512.0, 256.0, None), (-300.0, -700.0, None)):
        l1 = comp.sample_layers_at(px, py, include_water=True)
        l2 = mono.sample_layers_at(px, py, include_water=True)
        assert len(l1) == len(l2)
        for a, c in zip(l1, l2):
            assert abs(a.z - c.z) < 1e-2 and a.surface_kind == c.surface_kind
        g1 = comp.sample_ground(px, py, ref_z=rz)
        g2 = mono.sample_ground(px, py, ref_z=rz)
        assert (g1 is None) == (g2 is None)
        if g1 is not None and g2 is not None:
            assert abs(g1.z - g2.z) < 1e-2 and g1.surface_kind == g2.surface_kind

    # 4) AABB & slanted OBB obstruction queries
    for ox, oy, oz, yaw in (
        (-512.0, 512.0, 16.0, 30.0),
        (-320.0, -700.0, -40.0, 45.0),
        (512.0, 0.0, 10.0, 60.0),
        (-512.0, 0.0, 4.0, 15.0),
    ):
        a1 = comp.query_aabb_obstructions(ox - 64, oy - 64, oz + 4, ox + 64, oy + 64, oz + 96, ground_z=oz, origin_x=ox, origin_y=oy)
        a2 = mono.query_aabb_obstructions(ox - 64, oy - 64, oz + 4, ox + 64, oy + 64, oz + 96, ground_z=oz, origin_x=ox, origin_y=oy)
        assert a1 == a2
        o1 = _query_slanted_obb_solid_and_water(
            comp, ox=ox, oy=oy, oz=oz, hx=96.0, hy=48.0, height_hu=96.0, yaw_degrees=yaw,
            ground_z=oz, ground_gx=0.0, ground_gy=0.0, ground_epsilon_hu=2.0, ground_lift_hu=10.0, min_floor_normal_z=0.70,
        )
        o2 = _query_slanted_obb_solid_and_water(
            mono, ox=ox, oy=oy, oz=oz, hx=96.0, hy=48.0, height_hu=96.0, yaw_degrees=yaw,
            ground_z=oz, ground_gx=0.0, ground_gy=0.0, ground_epsilon_hu=2.0, ground_lift_hu=10.0, min_floor_normal_z=0.70,
        )
        assert o1 == o2

    # 5) Primary HeightField exact parity
    hf1 = comp.derive_primary_heightfield(b, grid_width=65, grid_height=65)
    hf2 = mono.derive_primary_heightfield(b, grid_width=65, grid_height=65)
    assert float(np.max(np.abs(hf1.heights - hf2.heights))) < 1e-5


def test_composite_bvh_500_ray_equivalence_sculpt_undo_and_alpha_zero_rebuild() -> None:
    mesh, patches = _build_mixed_static_and_disp_mesh()
    be = _make_backend_from_mesh(mesh, patches)
    comp0 = be.surface.bvh
    assert isinstance(comp0, CompositeBVH)
    static_bvh_id = id(comp0.static_bvh)

    # Initial parity
    _assert_composite_equals_monolithic(comp0, TriangleBVH(mesh), seed=101)

    # Sculpt displacement & commit: static_bvh is NEVER rebuilt!
    preview_displacement_stroke_on_backend(be, "raise", ((512.0, 0.0),), radius_hu=384.0, strength=96.0)
    ok, _res = commit_displacement_preview_with_reground(be, reground_objects=False)
    assert ok is True
    comp1 = be.surface.bvh
    assert isinstance(comp1, CompositeBVH)
    assert id(comp1.static_bvh) == static_bvh_id
    assert id(comp1.displacement_bvh) != id(comp0.displacement_bvh)
    _assert_composite_equals_monolithic(comp1, TriangleBVH(be.displacement_engine.current_mesh()), seed=202)

    # Pure alpha-paint commit: ZERO BVH or HeightField rebuild!
    bvh_before_alpha = be.surface.bvh
    hf_before_alpha = be.surface.primary_heightfield
    preview_displacement_stroke_on_backend(be, "alpha_raise", ((512.0, 0.0),), radius_hu=300.0, strength=80.0)
    ok_a, _res_a = commit_displacement_preview_with_reground(be, reground_objects=False)
    assert ok_a is True
    assert be.surface.bvh is bvh_before_alpha
    assert be.surface.primary_heightfield is hf_before_alpha

    # Undo alpha + undo sculpt: static_bvh still untouched, parity still exact!
    assert be.undo() is True
    assert be.surface.bvh is bvh_before_alpha
    assert be.undo() is True
    comp_undone = be.surface.bvh
    assert isinstance(comp_undone, CompositeBVH)
    assert id(comp_undone.static_bvh) == static_bvh_id
    _assert_composite_equals_monolithic(comp_undone, TriangleBVH(be.displacement_engine.current_mesh()), seed=303)


def test_light_fast_path_respects_io_topology_and_typed_sync_key() -> None:
    mesh, patches = _build_mixed_static_and_disp_mesh()
    light_obj = SceneObject(
        object_id="vmf:100",
        kind="light",
        classname="light",
        origin=(128.0, 128.0, 96.0),
        angles=(0.0, 0.0, 0.0),
        label="lamp_a",
        origin_layer="base",
        hammer_id=100,
        kv=(("targetname", "lamp_a"), ("_light", "255 240 200 300")),
    )
    btn_obj = SceneObject(
        object_id="vmf:101",
        kind="entity",
        classname="func_button",
        origin=(0.0, 0.0, 64.0),
        angles=(0.0, 0.0, 0.0),
        label="btn_1",
        origin_layer="base",
        hammer_id=101,
        kv=(("targetname", "btn_1"),),
        connections=(("OnPressed", "lamp_a,TurnOff,,0,-1"),),
    )
    be = _make_backend_from_mesh(mesh, patches, objects=(light_obj, btn_obj))
    g0 = build_vmf_io_graph(be, scope="all")
    assert len(g0.links) == 1 and g0.broken_count == 0

    # 1) Pure visual light edit -> LIGHTS_VISUAL (no IO_TOPOLOGY / geometry bits), fast-path ALLOWED
    doc0 = be.overlay
    doc_vis = doc0.with_entity_set_kv(100, {"_light": "255 180 90 500"})
    mask_vis = compute_overlay_change_mask(doc0, doc_vis, {100: light_obj, 101: btn_obj})
    assert bool(mask_vis & OverlayChangeMask.LIGHTS_VISUAL)
    assert not bool(mask_vis & OverlayChangeMask.IO_TOPOLOGY)
    assert is_light_only_overlay_diff(be, doc0, doc_vis) is True

    # 2) Renaming light targetname -> sets IO_TOPOLOGY, fast-path REJECTED, I/O graph immediately reports broken target!
    doc_rename = doc0.with_entity_set_kv(100, {"targetname": "lamp_renamed"})
    mask_rename = compute_overlay_change_mask(doc0, doc_rename, {100: light_obj, 101: btn_obj})
    assert bool(mask_rename & OverlayChangeMask.IO_TOPOLOGY)
    assert is_light_only_overlay_diff(be, doc0, doc_rename) is False
    be.apply_overlay(doc_rename, record_history=True)
    g1 = build_vmf_io_graph(be, scope="all")
    assert g1.broken_count == 1

    # 3) Deleting a light -> sets IO_TOPOLOGY, fast-path REJECTED
    doc_del = doc0.with_entity_delete(100)
    assert is_light_only_overlay_diff(be, doc0, doc_del) is False

    # 4) Adding a light -> sets IO_TOPOLOGY, fast-path REJECTED
    doc_add = doc0.with_added_entity(
        AddedEntity(
            entity_id="add_0001",
            classname="light_spot",
            origin=(256.0, 0.0, 128.0),
            kind="light",
            keyvalues=(("_light", "255 255 255 200"),),
        )
    )
    assert is_light_only_overlay_diff(be, doc0, doc_add) is False

    # 5) Editing a light's I/O connections -> sets IO_TOPOLOGY, fast-path REJECTED
    doc_io = add_entity_output_to_overlay(
        be, "vmf:100", EntityOutputEntry(output="OnUser1", target="btn_1", input_name="Press")
    )
    assert doc_io is not None
    assert is_light_only_overlay_diff(be, be.overlay, doc_io) is False

    # 6) Typed SceneOverlaySyncKey updates cleanly via sync_vmf_light_only_canvas_3d
    class _DummyCanvas:
        def __init__(self) -> None:
            self._scene_overlay_key = build_scene_overlay_sync_key(
                be,
                selected_object_id="vmf:100",
                selected_object_ids=("vmf:100",),
                selected_mprefab_id=None,
                inspection_layers=frozenset(),
            )
            self._scene_backend = be
            self._selected_scene_object_id = "vmf:100"
            self._selected_scene_object_ids = ("vmf:100",)
            self._pending_colored: dict[str, object] = {}
            self.gl_updates = 0
            self.scene_light_uploads = 0
            self._accent_lights = type(
                "AL",
                (),
                {
                    "set_live_lights": lambda _s, lights, **_kw: (
                        setattr(self, "scene_light_uploads", self.scene_light_uploads + 1) or len(lights)
                    )
                },
            )()

        def _scene_zones_and_selection_to_colored(self, _be, _sid, _sids):
            return None

        def update(self) -> None:
            self.gl_updates += 1

    dummy = _DummyCanvas()
    assert isinstance(dummy._scene_overlay_key, SceneOverlaySyncKey)
    be.apply_overlay(doc_vis, record_history=True)
    sync_vmf_light_only_canvas_3d(dummy, be, "vmf:100", ("vmf:100",))
    assert isinstance(dummy._scene_overlay_key, SceneOverlaySyncKey)
    assert dummy._scene_overlay_key.overlay_revision == be.objects.overlay_revision
    assert dummy._scene_overlay_key.lights_visual_rev == be.overlay_domain_revisions.lights_visual
    assert dummy.scene_light_uploads == 1
    assert dummy.gl_updates >= 1


def test_topdown_zero_cpu_rebuilds_on_non_geometry_edits_and_minimap_preview_defer() -> None:
    _qapp()
    mesh, patches = _build_mixed_static_and_disp_mesh()
    light_obj = SceneObject(
        object_id="vmf:100",
        kind="light",
        classname="light",
        origin=(128.0, 128.0, 96.0),
        angles=(0.0, 0.0, 0.0),
        label="lamp_a",
        origin_layer="base",
        hammer_id=100,
        kv=(("targetname", "lamp_a"), ("_light", "255 240 200 300")),
    )
    be = _make_backend_from_mesh(mesh, patches, objects=(light_obj,))
    renderer = VmfTopDownRenderer(max_size_px=256)

    # Initial warm renders (normal + cutaway)
    img_norm = renderer.render(be)
    assert img_norm is not None and not img_norm.isNull()
    img_cut = renderer.render(be, cutaway_z=128.0)
    assert img_cut is not None and not img_cut.isNull()

    # Non-geometry edits: light KV preview, move, I/O, block volume, procedural zone, route
    with (
        patch("ui.vmf_topdown_renderer.render_vmf_topdown_cpu", side_effect=AssertionError("CPU topdown rebuilt!")),
        patch("ui.vmf_topdown_renderer.rasterize_cutaway_heightfield_cpu", side_effect=AssertionError("Cutaway rebuilt!")),
    ):
        be.apply_overlay(be.overlay.with_entity_set_kv(100, {"_light": "255 120 80 600"}), record_history=False, preview_key="light")
        assert renderer.render(be, cutaway_z=128.0) is not None
        be.commit_overlay_preview()
        assert renderer.render(be, cutaway_z=128.0) is not None

        be.apply_overlay(be.overlay.with_entity_move(100, (256.0, 256.0, 96.0), (0.0, 45.0, 0.0)), record_history=True)
        assert renderer.render(be, cutaway_z=128.0) is not None

        doc_vol = be.overlay.with_block_volumes(
            (VmfBlockVolume(volume_id="block_001", bounds_min=(0.0, 0.0, 0.0), bounds_max=(128.0, 128.0, 128.0)),)
        )
        be.apply_overlay(doc_vol, record_history=True)
        assert renderer.render(be, cutaway_z=128.0) is not None

        doc_zone = be.overlay.with_procedural_zone(
            ProceduralZone(zone_id="zone_001", polygon=((0.0, 0.0), (256.0, 0.0), (256.0, 256.0)), density=0.1, seed=7)
        )
        be.apply_overlay(doc_zone, record_history=True)
        assert renderer.render(be, cutaway_z=128.0) is not None

        doc_route = be.overlay.with_route(
            VmfOverlayRoute(route_id="route_001", points=((-256.0, 0.0), (256.0, 0.0)), width_hu=192.0)
        )
        be.apply_overlay(doc_route, record_history=True)
        assert renderer.render(be, cutaway_z=128.0) is not None

    # MinimapPreviewWidget defers TopDown FBO readback provider during active live preview and flushes on commit
    mm = MinimapPreviewWidget()
    provider_calls = 0

    def _counting_provider(b):
        nonlocal provider_calls
        provider_calls += 1
        return renderer.render(b)

    try:
        mm.set_scene_topdown_provider(_counting_provider)
        mm.set_scene_backend(be)
        # Force initial render pass so cached topdown image is populated
        assert mm._background_image() is not None
        initial_calls = provider_calls
        assert initial_calls >= 1

        be.apply_overlay(be.overlay.with_entity_move(100, (320.0, 320.0, 96.0), (0.0, 90.0, 0.0)), record_history=False, preview_key="move")
        assert be.history.has_active_preview is True
        mm.set_scene_backend(be)
        assert mm._background_image() is not None
        assert provider_calls == initial_calls  # Deferred during active live preview!

        be.commit_overlay_preview()
        mm.set_scene_backend(be)
        assert mm._background_image() is not None
        assert provider_calls > initial_calls  # Flushed immediately on commit!
    finally:
        mm.deleteLater()


def test_stale_bsp_rescue_worker_revision_protection_and_shared_balance_audit(tmp_path: Path) -> None:
    app = _qapp()
    vmf_path = tmp_path / "emp_stale_rescue.vmf"
    vmf_path.write_text(
        """versioninfo
{
\t"editorversion" "400"
\t"formatversion" "100"
}
world
{
\t"id" "1"
\t"classname" "worldspawn"
\tsolid
\t{
\t\t"id" "2"
\t\tside
\t\t{
\t\t\t"id" "10"
\t\t\t"plane" "(-512 512 0) (512 512 0) (512 -512 0)"
\t\t\t"material" "DEV/DEV_MEASUREGENERIC01"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "11"
\t\t\t"plane" "(-512 -512 -64) (512 -512 -64) (512 512 -64)"
\t\t\t"material" "DEV/DEV_MEASUREGENERIC01"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 -1 0 0] 0.25"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "12"
\t\t\t"plane" "(-512 512 0) (-512 -512 0) (-512 -512 -64)"
\t\t\t"material" "DEV/DEV_MEASUREGENERIC01"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "13"
\t\t\t"plane" "(512 512 -64) (512 -512 -64) (512 -512 0)"
\t\t\t"material" "DEV/DEV_MEASUREGENERIC01"
\t\t\t"uaxis" "[0 1 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "14"
\t\t\t"plane" "(512 512 0) (-512 512 0) (-512 512 -64)"
\t\t\t"material" "DEV/DEV_MEASUREGENERIC01"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t}
\t\tside
\t\t{
\t\t\t"id" "15"
\t\t\t"plane" "(512 -512 -64) (-512 -512 -64) (-512 -512 0)"
\t\t\t"material" "DEV/DEV_MEASUREGENERIC01"
\t\t\t"uaxis" "[1 0 0 0] 0.25"
\t\t\t"vaxis" "[0 0 -1 0] 0.25"
\t\t}
\t}
}
entity
{
\t"id" "20"
\t"classname" "emp_info_player_imp"
\t"origin" "-128 0 -24"
}
entity
{
\t"id" "21"
\t"classname" "emp_info_player_nf"
\t"origin" "128 0 16"
}
entity
{
\t"id" "22"
\t"classname" "env_fog_controller"
\t"origin" "0 0 64"
\t"fogenable" "1"
\t"spawnflags" "1"
\t"farz" "-1"
}
""",
        encoding="utf-8",
    )
    win = MainWindow(ProjectController(ProjectState(map_name="stale_test", map_width_hu=4096.0, map_height_hu=4096.0)), settings=None)
    try:
        win.open_vmf_scene(vmf_path, use_disk_cache=False)
        win.wait_for_pending_io()
        app.processEvents()

        wf_svc = win.workspace.vmf_editing.workflow
        wf_pres = win._vmf_presenter.workflow_presenter
        emp_pres = win._vmf_presenter.empires_presenter
        be = win.workspace.scene_controller.vmf_backend
        assert be is not None

        # Verify sync rescue method is banned & snapshot holds frozen pure-core snapshot (no live backend)
        assert not hasattr(wf_svc, "refresh_bsp_rescue_report_sync")
        snap = wf_svc.capture_bsp_rescue_check_snapshot(job_id=999, silent=True)
        assert isinstance(snap, VmfBspRescueCheckSnapshot)
        assert isinstance(snap.analysis_snapshot, VmfRescueAnalysisSnapshot)
        assert not hasattr(snap, "backend")
        assert snap.analyzed_revision == be.objects.overlay_revision

        # Pure selection change NEVER calls synchronous audit_spawns_and_balance()
        with patch.object(win.workspace.vmf_editing.empires, "audit_spawns_and_balance", side_effect=AssertionError("Sync balance audit on selection!")):
            win._vmf_presenter.on_object_selected("vmf:20")
            win._vmf_presenter.on_object_selected("vmf:21")
            app.processEvents()

        # Simulate Spur B P1-5: edit happens while a rescue worker is in-flight!
        started = Event()
        release = Event()
        real_analyze = VmfBspRescueCheckSnapshot.execute

        def _gated_execute(self_snap: VmfBspRescueCheckSnapshot):
            if not started.is_set():
                started.set()
                release.wait(timeout=3.0)
            return real_analyze(self_snap)

        rev0 = be.objects.overlay_revision
        with patch.object(VmfBspRescueCheckSnapshot, "execute", _gated_execute):
            assert wf_pres.run_bsp_rescue_check_async(silent=True) is True
            assert started.wait(timeout=2.0) is True
            # Advance overlay while worker is still running on rev0
            be.apply_overlay(be.overlay.with_entity_move(20, (-128.0, 0.0, 16.0), (0.0, 0.0, 0.0)), record_history=True)
            rev1 = be.objects.overlay_revision
            assert rev1 > rev0
            release.set()
            # Wait ONLY for the stale worker thread to deliver its queued result (before debounce fires)
            if wf_pres._rescue_thread is not None:
                wf_pres._rescue_thread.wait()
            app.processEvents()
            # Stale rev0 result MUST NOT be stamped as rev1!
            assert wf_svc.last_bsp_rescue_overlay_rev != rev1
            assert wf_pres._rescue_debounce_timer.isActive() is True

        # Draining debounced rerun catches up cleanly to rev1 and shares BalanceAuditReport
        wf_pres.wait_for_bg()
        app.processEvents()
        assert wf_svc.last_bsp_rescue_overlay_rev == rev1
        assert emp_pres._last_balance_key == (id(be), rev1)
    finally:
        win._confirm_discard_if_dirty = lambda: True
        win.close()
        win.deleteLater()
        app.processEvents()


def test_single_compile_mirrored_spray_and_overlay_deep_copy_immutability() -> None:
    mesh, patches = _build_mixed_static_and_disp_mesh()
    be = _make_backend_from_mesh(mesh, patches)

    # 1) Single-compile mirrored spray cluster (apply_overlay 1x, undo 0x)
    from ui.editor_session import EditorSession
    from ui.vmf_empires_service import VmfEmpiresService
    from source.vmf_scene_io_service import VmfSceneIoService

    session = EditorSession(ProjectController(ProjectState(map_name="spray", map_width_hu=4096.0, map_height_hu=4096.0)))
    session.scene_controller._vmf_backend = be
    emp_svc = VmfEmpiresService(session, VmfSceneIoService())
    emp_svc.set_mirror_axis(VmfMirrorAxis(enabled=True, mode="mirror_x", center_x=0.0, center_y=0.0, swap_faction=True))
    entry = PlaceableCatalogEntry(
        entry_id="test_crate",
        label="Crate",
        category="Props",
        classname="prop_static",
        kind="prop",
        model="models/props_c17/oildrum001.mdl",
    )

    apply_calls = 0
    undo_calls = 0
    orig_apply = be.apply_overlay
    orig_undo = be.undo

    def _spy_apply(*args, **kwargs):
        nonlocal apply_calls
        apply_calls += 1
        return orig_apply(*args, **kwargs)

    def _spy_undo(*args, **kwargs):
        nonlocal undo_calls
        undo_calls += 1
        return orig_undo(*args, **kwargs)

    with patch.object(be, "apply_overlay", _spy_apply), patch.object(be, "undo", _spy_undo):
        objs = emp_svc.place_catalog_spray_cluster(entry, 384.0, 128.0, radius_hu=96.0, count=4)
    assert apply_calls == 1
    assert undo_calls == 0
    assert len(objs) == 8  # 4 primary + 4 mirrored in ONE single overlay compile!
    assert be.undo() is True
    assert len(be.overlay.added_entities) == 0

    # 2) Deep-copy snapshot immutability in VmfOverlayDocument.from_dict / to_dict
    raw = {
        "schema_version": 1,
        "source_vmf": "test.vmf",
        "source_vmf_sha256": "abc",
        "displacement_deltas": [{"side_id": 200, "dz": {"0": 12.5}, "d_alpha": {"0": 0.25}}],
        "brush_group_ops": [{"structure_id": "s1", "tags": ["a", "b"], "meta": {"hp": 100}}],
        "prefab_instances": [{"instance_id": "i1", "fixup": {"$team": "2"}, "extents": [64, 64, 64]}],
        "helper_volumes": [{"volume_id": "b1", "bounds_min": [0, 0, 0], "bounds_max": [64, 64, 64]}],
    }
    doc = VmfOverlayDocument.from_dict(raw)
    # Mutate input nested containers after from_dict
    raw["displacement_deltas"][0]["dz"]["0"] = 999.0
    raw["brush_group_ops"][0]["tags"].append("mutated")
    raw["prefab_instances"][0]["fixup"]["$team"] = "9"
    raw["helper_volumes"][0]["bounds_min"].append(999)
    assert doc.displacement_deltas[0]["dz"]["0"] == 12.5
    assert doc.brush_group_ops[0]["tags"] == ["a", "b"]
    assert doc.prefab_instances[0]["fixup"]["$team"] == "2"
    assert doc.helper_volumes[0]["bounds_min"] == [0, 0, 0]

    # Mutate serialized to_dict output nested containers
    dumped = doc.to_dict()
    dumped["displacement_deltas"][0]["dz"]["0"] = -555.0
    dumped["prefab_instances"][0]["extents"][0] = -1
    assert doc.displacement_deltas[0]["dz"]["0"] == 12.5
    assert doc.prefab_instances[0]["extents"] == [64, 64, 64]


def test_synthetic_3500_entity_160fps_budget_pick_io_preview_and_outliner() -> None:
    app = _qapp()
    mesh, patches = _build_mixed_static_and_disp_mesh()
    rng = np.random.default_rng(77)
    objs: list[SceneObject] = []
    for i in range(3500):
        hid = 1000 + i
        x = float(rng.uniform(-900.0, 900.0))
        y = float(rng.uniform(-900.0, 900.0))
        z = float(rng.uniform(0.0, 200.0))
        kind = "light" if i % 25 == 0 else ("prop" if i % 2 == 0 else "entity")
        cls = "light" if kind == "light" else ("prop_static" if kind == "prop" else "logic_relay")
        conns = (
            (("OnTrigger", f"ent_{(i + 1) % 3500},Trigger,,0,-1"),)
            if i % 30 == 0
            else ()
        )
        objs.append(
            SceneObject(
                object_id=f"vmf:{hid}",
                kind=kind,
                classname=cls,
                origin=(x, y, z),
                angles=(0.0, 0.0, 0.0),
                label=f"ent_{i}",
                model="models/props_c17/oildrum001.mdl" if kind == "prop" else "",
                bounds_min=(-24.0, -24.0, 0.0),
                bounds_max=(24.0, 24.0, 64.0),
                origin_layer="base",
                hammer_id=hid,
                kv=(("targetname", f"ent_{i}"),),
                connections=conns,
            )
        )
    be = _make_backend_from_mesh(mesh, patches, objects=tuple(objs))

    # 1) Vectorized 3D entity picking: < 1.5 ms avg over 50 rays on 3,500 entities (typically ~0.07 ms)
    idx = get_entity_pick_index_3d(be)
    assert idx.entity_count > 3000
    pickable = [o for o in objs if o.kind != "light"]
    t0 = time.perf_counter()
    for i in range(50):
        target = pickable[i * 50]
        ro = (target.origin[0] - 500.0, target.origin[1] - 500.0, target.origin[2] + 300.0)
        rd = (target.origin[0] - ro[0], target.origin[1] - ro[1], target.origin[2] + 32.0 - ro[2])
        hit_id = idx.pick_ray(ro, rd)
        assert hit_id is not None
    pick_avg_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    assert pick_avg_ms < 1.5, f"Vectorized 3D pick too slow: {pick_avg_ms:.3f} ms"

    # 2) O(N + E) I/O graph build on 3,500 entities: < 30 ms (typically ~2 ms)
    t1 = time.perf_counter()
    io_g = build_vmf_io_graph(be, scope="all")
    io_ms = (time.perf_counter() - t1) * 1000.0
    assert len(io_g.links) >= 100 and io_g.broken_count == 0
    assert io_ms < 30.0, f"build_vmf_io_graph too slow: {io_ms:.2f} ms"

    # 3) Live preview overlay compile on 3,500 entities: < 3.0 ms avg
    t2 = time.perf_counter()
    for step in range(20):
        be.apply_overlay(
            be.overlay.with_entity_move(1000, (float(step * 4), 10.0, 64.0), (0.0, 0.0, 0.0)),
            record_history=False,
            preview_key="move",
        )
    preview_avg_ms = (time.perf_counter() - t2) * 1000.0 / 20.0
    assert preview_avg_ms < 3.0, f"Live preview compile too slow: {preview_avg_ms:.3f} ms"
    be.cancel_overlay_preview()

    # 4) Virtualized VmfOutlinerPanel: hidden set_scene 0 rebuilds, O(k) selection sync < 2.0 ms
    ol = VmfOutlinerPanel()
    try:
        t3 = time.perf_counter()
        ol.set_scene(be, selected_ids=("vmf:1000",))
        hidden_ms = (time.perf_counter() - t3) * 1000.0
        assert ol._outliner_model_rebuild_count == 0
        assert hidden_ms < 5.0

        ol.show()
        app.processEvents()
        assert ol.entity_list.count() == 3500
        rebuilds_after_show = ol._outliner_model_rebuild_count
        assert rebuilds_after_show == 1

        # Selection-only set_scene triggers ZERO model rebuilds!
        t4 = time.perf_counter()
        for k in range(20):
            ol.set_scene(be, selected_ids=(f"vmf:{1000 + k * 10}",))
        sel_scene_avg_ms = (time.perf_counter() - t4) * 1000.0 / 20.0
        assert ol._outliner_model_rebuild_count == rebuilds_after_show
        assert sel_scene_avg_ms < 2.0, f"Outliner selection-only set_scene too slow: {sel_scene_avg_ms:.3f} ms"
    finally:
        ol.close()
        ol.deleteLater()
        app.processEvents()
