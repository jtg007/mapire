"""Regression & parity tests for Etappe 2.1: NonEntityPickIndex3D, GPU direct mode, and partial streaming."""

from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace

import numpy as np

from core import (
    GridSampling,
    HeightField,
    Point2D,
    ProjectState,
    SculptFalloff,
    SculptKind,
    SculptStroke,
    SymmetryMode,
    generate_terrain,
    symmetric_polylines,
)
from core.block_zones import VmfBlockVolume
from core.mprefab import VmfMprefabInstance, extract_vmf_mprefabs, upsert_vmf_mprefab
from core.scene import (
    VmfOverlayDocument,
    VmfSelectionRef,
    get_non_entity_pick_index_3d,
    hit_test_block_volume_ray_3d,
    hit_test_overlay_route_2d,
    hit_test_procedural_zone_2d,
    hit_test_vmf_instance_ray_3d,
    hit_test_vmf_mprefab_ray_3d,
    hit_test_vmf_non_entity_3d,
    hit_test_vmf_structure_ray_3d,
)
from core.scene.overlay import ProceduralZone, VmfOverlayRoute
from core.scene.vmf_quick_hide import VmfQuickHideState
from core.scene.vmf_structures import (
    VmfBrushStructure,
    VmfPrefabInstance,
    extract_vmf_instances,
    extract_vmf_structures,
    upsert_vmf_instance,
    upsert_vmf_structure,
)
from core.terrain.sculpt import apply_sculpt_strokes
from core.terrain.sculpt_incremental import IncrementalSculptSession
from core.texture_paint import TexturePaintMode, TexturePaintStroke
from ui.gl_buffer_streaming import compute_splat_dirty_rects, upload_2d_texture_subrects
from ui.gl_canvas_surface import GLPresentMode, select_gl_present_mode
from ui.gl_scene_3d import GLVmfMaterialBatch
from ui.mesh_3d import build_terrain_mesh, build_terrain_mesh_row_patch
from ui.prop_brush_tool import build_sculpt_strokes_symmetric
from ui.viewport_3d_vmf_mesh import flush_canvas_uploads_3d


def _reference_hit_test_non_entity_3d(
    overlay: VmfOverlayDocument,
    ro: tuple[float, float, float],
    rd: tuple[float, float, float],
    surface_hit_xyz: tuple[float, float, float] | None = None,
    *,
    max_z: float | None = None,
    quick_hide: VmfQuickHideState | None = None,
) -> VmfSelectionRef | None:
    """Direct unindexed oracle matching pre-Etappe-2.1 hit_test_vmf_non_entity_3d."""
    cut_z = float(max_z) if max_z is not None else None
    cands: list[tuple[float, VmfSelectionRef]] = []
    if overlay.brush_group_ops:
        st_hit = hit_test_vmf_structure_ray_3d(extract_vmf_structures(overlay), ro, rd, max_z=cut_z, quick_hide=quick_hide)
        if st_hit is not None:
            cands.append((st_hit[1], VmfSelectionRef("structure", st_hit[0].structure_id)))
        mp_hit = hit_test_vmf_mprefab_ray_3d(extract_vmf_mprefabs(overlay), ro, rd, max_z=cut_z, quick_hide=quick_hide)
        if mp_hit is not None:
            cands.append((mp_hit[1], VmfSelectionRef("mprefab", mp_hit[0].instance_id)))
    if overlay.prefab_instances:
        inst_hit = hit_test_vmf_instance_ray_3d(extract_vmf_instances(overlay), ro, rd, max_z=cut_z, quick_hide=quick_hide)
        if inst_hit is not None:
            cands.append((inst_hit[1], VmfSelectionRef("instance", inst_hit[0].instance_id)))
    if cands:
        cands.sort(key=lambda pair: pair[0])
        return cands[0][1]

    def _hidden(kind: str, item_id: str) -> bool:
        return bool(quick_hide is not None and quick_hide.is_active and quick_hide.is_ref_hidden(VmfSelectionRef(kind, item_id)))  # type: ignore[arg-type]

    if surface_hit_xyz is not None and (cut_z is None or float(surface_hit_xyz[2]) <= cut_z + 1e-3):
        sx, sy = float(surface_hit_xyz[0]), float(surface_hit_xyz[1])
        if overlay.routes:
            rts = [r for r in overlay.routes if not _hidden("overlay_route", r.route_id)]
            rt = hit_test_overlay_route_2d(rts, sx, sy, tolerance_hu=96.0)
            if rt is not None:
                return VmfSelectionRef("overlay_route", rt.route_id)
        if overlay.helper_volumes:
            vol_ray = hit_test_block_volume_ray_3d(overlay.block_volumes(), ro, rd, max_z=cut_z, quick_hide=quick_hide)
            if vol_ray is not None:
                return VmfSelectionRef("block_volume", vol_ray[0].volume_id)
        if overlay.procedural_zones:
            pzs = [z for z in overlay.procedural_zones if not _hidden("procedural_zone", z.zone_id)]
            pz = hit_test_procedural_zone_2d(pzs, sx, sy)
            if pz is not None:
                return VmfSelectionRef("procedural_zone", pz.zone_id)
    elif overlay.helper_volumes:
        vol_ray = hit_test_block_volume_ray_3d(overlay.block_volumes(), ro, rd, max_z=cut_z, quick_hide=quick_hide)
        if vol_ray is not None:
            return VmfSelectionRef("block_volume", vol_ray[0].volume_id)
    return None


def _build_rich_overlay(*, n_structures: int = 24, n_mprefabs: int = 24, n_instances: int = 12) -> VmfOverlayDocument:
    ov = VmfOverlayDocument(source_vmf="test.vmf", source_vmf_sha256="0" * 64)
    for i in range(n_structures):
        ang = (i * 37.0) % 360.0
        ov = upsert_vmf_structure(
            ov,
            VmfBrushStructure(
                structure_id=f"st_{i:03d}",
                kind="bunker",
                origin=(-3000.0 + (i % 8) * 850.0, -2400.0 + (i // 8) * 900.0, float((i % 3) * 120)),
                yaw_degrees=ang,
                length_hu=320.0,
                width_hu=220.0,
                height_hu=192.0,
            ),
        )
    for i in range(n_mprefabs):
        ov = upsert_vmf_mprefab(
            ov,
            VmfMprefabInstance(
                instance_id=f"mp_{i:03d}",
                asset_id="wall_01",
                bundle_path="dist/wall_01.mprefab",
                model_path="models/mapire/wall_01.mdl",
                origin=(-2600.0 + (i % 6) * 1000.0, -2100.0 + (i // 6) * 1100.0, float((i % 4) * 90)),
                angles=(0.0, float((i * 29) % 360), 0.0),
                bounds_min_hu=(-120.0, -80.0, 0.0),
                bounds_max_hu=(120.0, 80.0, 240.0),
            ),
        )
    for i in range(n_instances):
        ov = upsert_vmf_instance(
            ov,
            VmfPrefabInstance(
                instance_id=f"inst_{i:03d}",
                file="prefabs/tower.vmf",
                origin=(-2000.0 + (i % 4) * 1300.0, -1500.0 + (i // 4) * 1200.0, 50.0),
                angles=(0.0, float((i * 45) % 360), 0.0),
                bounds_half_extents=(110.0, 110.0, 140.0),
            ),
        )
    vols = [
        VmfBlockVolume(
            volume_id=f"vol_{i:02d}",
            zone_kind="infantry_only",
            bounds_min=(-2200.0 + i * 700.0, -400.0, 0.0),
            bounds_max=(-1800.0 + i * 700.0, 400.0, 260.0),
            points_xy=(
                (-2200.0 + i * 700.0, -400.0),
                (-1800.0 + i * 700.0, -360.0),
                (-1840.0 + i * 700.0, 400.0),
                (-2180.0 + i * 700.0, 360.0),
            ),
        )
        for i in range(6)
    ]
    ov = ov.with_block_volumes(vols)
    ov = ov.with_route(
        VmfOverlayRoute(route_id="rt_main", points=((-3500.0, 0.0), (0.0, 200.0), (3500.0, 0.0)), width_hu=512.0)
    )
    ov = ov.with_procedural_zone(
        ProceduralZone(zone_id="pz_forest", polygon=((1000.0, 1200.0), (2600.0, 1200.0), (2600.0, 2600.0), (1000.0, 2600.0)))
    )
    return ov


def test_non_entity_pick_index_revision_caching_and_100pct_parity() -> None:
    """NonEntityPickIndex3D caches by monotonic doc revision and matches reference 100% across all rays."""
    ov = _build_rich_overlay(n_structures=24, n_mprefabs=24, n_instances=12)
    idx1 = get_non_entity_pick_index_3d(ov)
    idx2 = get_non_entity_pick_index_3d(ov)
    assert idx1 is idx2
    assert idx1.doc_revision > 0
    assert idx1.obb_count == 60
    assert idx1.volume_count == 6

    # Mutating overlay produces a strictly newer revision and fresh index.
    ov2 = ov.without_route("rt_main")
    idx3 = get_non_entity_pick_index_3d(ov2)
    assert idx3 is not idx1
    assert idx3.doc_revision > idx1.doc_revision

    # Parity check across 200 deterministic rays (with/without cutaway, quick-hide, surface hit).
    rng = np.random.default_rng(12345)
    qh = VmfQuickHideState(hidden_refs=frozenset({VmfSelectionRef("structure", "st_001"), VmfSelectionRef("mprefab", "mp_002")}))
    for i in range(200):
        tx = float(rng.uniform(-3600.0, 3600.0))
        ty = float(rng.uniform(-2800.0, 2800.0))
        ro = (tx + float(rng.uniform(-400.0, 400.0)), ty + float(rng.uniform(-400.0, 400.0)), 2200.0)
        dx, dy, dz = tx - ro[0], ty - ro[1], -2200.0
        inv = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
        rd = (dx * inv, dy * inv, dz * inv)
        surf = (tx, ty, 0.0) if (i % 2 == 0) else None
        max_z = 160.0 if (i % 3 == 0) else None
        active_qh = qh if (i % 4 == 0) else None

        got = hit_test_vmf_non_entity_3d(ov, ro, rd, surface_hit_xyz=surf, max_z=max_z, quick_hide=active_qh)
        ref = _reference_hit_test_non_entity_3d(ov, ro, rd, surface_hit_xyz=surf, max_z=max_z, quick_hide=active_qh)
        assert got == ref, f"Mismatch on ray {i}: got={got}, ref={ref}"

    # Also verify vectorized broad-phase branch (> 96 OBBs).
    ov_large = _build_rich_overlay(n_structures=60, n_mprefabs=45, n_instances=15)
    assert get_non_entity_pick_index_3d(ov_large).obb_count == 120
    for i in range(60):
        tx = float(rng.uniform(-3600.0, 3600.0))
        ty = float(rng.uniform(-2800.0, 2800.0))
        ro = (tx, ty, 2000.0)
        rd = (0.0, 0.0, -1.0)
        assert hit_test_vmf_non_entity_3d(ov_large, ro, rd) == _reference_hit_test_non_entity_3d(ov_large, ro, rd)


def test_select_gl_present_mode_across_platforms_and_overrides() -> None:
    """Windows & X11 use DIRECT_GPU (no fbo.toImage()); offscreen & Wayland keep bounded OFFSCREEN_FBO."""
    assert select_gl_present_mode("windows", {}) is GLPresentMode.DIRECT_GPU
    assert select_gl_present_mode("xcb", {}) is GLPresentMode.DIRECT_GPU
    assert select_gl_present_mode("offscreen", {}) is GLPresentMode.OFFSCREEN_FBO
    assert select_gl_present_mode("minimal", {}) is GLPresentMode.OFFSCREEN_FBO
    assert select_gl_present_mode("wayland", {}) is GLPresentMode.OFFSCREEN_FBO
    assert select_gl_present_mode("wayland-egl", {}) is GLPresentMode.OFFSCREEN_FBO
    # Explicit env overrides
    assert select_gl_present_mode("windows", {"MAPIRE_GL_PRESENT": "offscreen"}) is GLPresentMode.OFFSCREEN_FBO
    assert select_gl_present_mode("wayland", {"MAPIRE_GL_PRESENT": "direct"}) is GLPresentMode.DIRECT_GPU
    # Headless platforms NEVER switch to DIRECT_GPU even if override is set
    assert select_gl_present_mode("offscreen", {"MAPIRE_GL_PRESENT": "direct"}) is GLPresentMode.OFFSCREEN_FBO


def test_incremental_sculpt_session_is_bit_exact_with_full_apply() -> None:
    """IncrementalSculptSession matches apply_sculpt_strokes to <= 1e-11 HU across kinds & symmetries."""
    state = ProjectState(map_name="inc_sculpt", map_width_hu=8192.0, map_height_hu=8192.0, seed=11)
    hf = generate_terrain(state, sampling=GridSampling(65, 65)).heightfield
    pts = [Point2D(-600.0 + i * 110.0, -350.0 + math.sin(i * 0.4) * 280.0) for i in range(12)]

    cases = [
        (SculptKind.RAISE, SymmetryMode.OFF, SculptFalloff.SOFT, None),
        (SculptKind.LOWER, SymmetryMode.POINT_180, SculptFalloff.LINEAR, None),
        (SculptKind.FLATTEN, SymmetryMode.MIRROR_X, SculptFalloff.SHARP, 220.0),
        (SculptKind.PLATEAU, SymmetryMode.QUAD_XY, SculptFalloff.SOFT, 340.0),
        (SculptKind.SMOOTH, SymmetryMode.OFF, SculptFalloff.SOFT, None),
    ]
    for kind, sym, falloff, target_h in cases:
        sess = IncrementalSculptSession(
            hf.values,
            hf.world_width_hu,
            hf.world_height_hu,
            kind=kind,
            radius_hu=640.0,
            strength=0.65 if kind in (SculptKind.FLATTEN, SculptKind.SMOOTH) else 120.0,
            target_height_hu=target_h,
            falloff=falloff,
        )
        inc_vals = None
        for k in range(1, len(pts) + 1):
            strokes = build_sculpt_strokes_symmetric(
                kind, pts[:k], 640.0, 0.65 if kind in (SculptKind.FLATTEN, SculptKind.SMOOTH) else 120.0, target_h, sym, falloff=falloff
            )
            inc_vals, _step_aabb = sess.apply_incremental(strokes)
        full_strokes = build_sculpt_strokes_symmetric(
            kind, pts, 640.0, 0.65 if kind in (SculptKind.FLATTEN, SculptKind.SMOOTH) else 120.0, target_h, sym, falloff=falloff
        )
        ref_vals = apply_sculpt_strokes(hf.values, hf.world_width_hu, hf.world_height_hu, full_strokes)
        assert inc_vals is not None
        assert np.allclose(inc_vals, ref_vals, atol=1e-11), f"Parity drift for {kind}/{sym}"


def test_terrain_row_patch_matches_full_mesh_bit_for_bit_and_skips_ibo_realloc() -> None:
    """build_terrain_mesh_row_patch matches build_terrain_mesh exactly and flushes via VBO write only."""
    state = ProjectState(map_name="row_patch", map_width_hu=8192.0, map_height_hu=6144.0, seed=5)
    hf = generate_terrain(state, sampling=GridSampling(65, 49)).heightfield
    full = build_terrain_mesh(hf)
    nr, nc = full.grid_shape

    for aabb in (
        (-500.0, -400.0, 500.0, 400.0),          # interior rows
        (-1000.0, -3200.0, 1000.0, -2500.0),     # south border (row 0)
        (-1000.0, 2600.0, 1000.0, 3200.0),       # north border (row nr-1)
    ):
        patch = build_terrain_mesh_row_patch(hf, aabb)
        assert patch is not None
        assert patch.grid_shape == (nr, nc)
        assert patch.row_end - patch.row_start < nr
        expected = full.vertices[patch.row_start * nc : patch.row_end * nc]
        assert np.array_equal(patch.vertices, expected)
        assert patch.byte_offset == patch.row_start * nc * 8 * 4

    # Verify flush_canvas_uploads_3d uses vbo.write() with 0 allocations & 0 IBO writes.
    class _SpyBuf:
        def __init__(self) -> None:
            self.allocs: list[int] = []
            self.writes: list[tuple[int, int]] = []

        def bind(self) -> None:
            pass

        def release(self) -> None:
            pass

        def allocate(self, _ptr: object, nbytes: int) -> None:
            self.allocs.append(nbytes)

        def write(self, offset: int, _ptr: object, nbytes: int) -> None:
            self.writes.append((offset, nbytes))

    vbo, ibo = _SpyBuf(), _SpyBuf()
    patch = build_terrain_mesh_row_patch(hf, (-500.0, -400.0, 500.0, 400.0))
    assert patch is not None
    shadow_dirty = [False]
    fake_canvas = SimpleNamespace(
        _pending_sky_dirty=False,
        _pending_gpu_dirty=False,
        _pending_splat_preview_rgba=None,
        _pending_horizon_mesh=None,
        _pending_water_dirty=False,
        _pending_skybox_bounds_dirty=False,
        _pending_terrain_mesh=None,
        _pending_terrain_row_patches=[patch],
        _terrain_vbo=vbo,
        _terrain_ibo=ibo,
        _terrain_grid_shape=(nr, nc),
        _terrain_ibo_shape=(nr, nc),
        _pending_terrain_mark_shadows_dirty=False,
        _shadow_map=SimpleNamespace(mark_dirty=lambda: shadow_dirty.__setitem__(0, True)),
        _pending_grass_dirty=False,
        _pending_base_rgb=None,
        _pending_overlay_dirty=False,
        _pending_colored={},
        _pending_structure_batches_dirty=False,
        _pending_vmf_batches_dirty=False,
        _pending_vmf_disp_refresh=False,
        _scene_backend=None,
        _vmf_gl_batches=[],
    )
    flush_canvas_uploads_3d(fake_canvas)
    assert vbo.allocs == []
    assert ibo.allocs == []
    assert vbo.writes == [(patch.byte_offset, patch.vertices.nbytes)]
    assert shadow_dirty[0] is False


def test_splat_subrect_streaming_uploads_only_dirty_rects() -> None:
    """Texture-Alpha-Painting computes tight per-stroke rects and streams via glTexSubImage2D."""
    mode0 = next(iter(TexturePaintMode))
    s1 = TexturePaintStroke(mode0, (Point2D(-3000.0, -2000.0),), 512.0, 0.8)
    s2 = TexturePaintStroke(mode0, (Point2D(3000.0, 2000.0),), 512.0, 0.8)
    rects = compute_splat_dirty_rects((s1, s2), 16384.0, 12288.0, 1024, 1024)
    assert len(rects) == 2
    for x0, y0, x1, y1 in rects:
        assert (x1 - x0) < 120 and (y1 - y0) < 120

    sub_calls: list[tuple[int, int, int, int]] = []

    class _SpyGL:
        def glPixelStorei(self, _pname: int, _val: int) -> None:
            pass

        def glTexSubImage2D(self, _tgt, _lvl, x, y, w, h, _fmt, _typ, _ptr) -> None:
            sub_calls.append((int(x), int(y), int(w), int(h)))

    class _SpyTex:
        def __init__(self) -> None:
            self.destroyed = 0

        def isCreated(self) -> bool:
            return True

        def width(self) -> int:
            return 1024

        def height(self) -> int:
            return 1024

        def bind(self) -> None:
            pass

        def release(self) -> None:
            pass

        def destroy(self) -> None:
            self.destroyed += 1

    tex = _SpyTex()
    arr = np.zeros((1024, 1024, 4), dtype=np.uint8)
    ok = upload_2d_texture_subrects(_SpyGL(), tex, arr, rects)  # type: ignore[arg-type]
    assert ok is True
    assert tex.destroyed == 0
    assert len(sub_calls) == 2
    assert all(w < 120 and h < 120 for _x, _y, w, h in sub_calls)


def test_vmf_live_sculpt_dirty_batch_filter_skips_untouched_batches() -> None:
    """Only VMF material batches whose side_id_set intersects dirty_sides are uploaded on live dab."""
    class _SpyVbo:
        def __init__(self) -> None:
            self.writes = 0

        def bind(self) -> None:
            pass

        def release(self) -> None:
            pass

        def write(self, _off: int, _ptr: object, _nbytes: int) -> None:
            self.writes += 1

    b_dirty = GLVmfMaterialBatch(
        vbo=_SpyVbo(),  # type: ignore[arg-type]
        vertex_count=3,
        tex0=None, tex1=None,
        tex0_inv_size=(1.0, 1.0), tex1_inv_size=(1.0, 1.0),
        scale0=1.0, scale1=1.0, seamless_scale=0.0, tint_rgb=(1.0, 1.0, 1.0),
        source_vertex_indices=np.array([0, 1, 2], dtype=np.int32),
        vertices_buf=np.zeros((3, 9), dtype=np.float32),
        source_side_ids=np.array([101, 101, 101], dtype=np.int32),
        side_id_set=frozenset({101}),
    )
    b_clean = GLVmfMaterialBatch(
        vbo=_SpyVbo(),  # type: ignore[arg-type]
        vertex_count=3,
        tex0=None, tex1=None,
        tex0_inv_size=(1.0, 1.0), tex1_inv_size=(1.0, 1.0),
        scale0=1.0, scale1=1.0, seamless_scale=0.0, tint_rgb=(1.0, 1.0, 1.0),
        source_vertex_indices=np.array([3, 4, 5], dtype=np.int32),
        vertices_buf=np.zeros((3, 9), dtype=np.float32),
        source_side_ids=np.array([202, 202, 202], dtype=np.int32),
        side_id_set=frozenset({202}),
    )
    verts = np.ones((6, 3), dtype=np.float32)
    norms = np.ones((6, 3), dtype=np.float32)
    alphas = np.full((6,), 0.5, dtype=np.float32)
    disp_eng = SimpleNamespace(
        current_channels_readonly=lambda: (verts, norms, alphas),
        consume_dirty_side_ids=lambda: frozenset({101}),
    )
    fake_canvas = SimpleNamespace(
        _pending_sky_dirty=False,
        _pending_gpu_dirty=False,
        _pending_splat_preview_rgba=None,
        _pending_horizon_mesh=None,
        _pending_water_dirty=False,
        _pending_skybox_bounds_dirty=False,
        _pending_terrain_mesh=None,
        _pending_terrain_row_patches=[],
        _pending_grass_dirty=False,
        _pending_base_rgb=None,
        _pending_overlay_dirty=False,
        _pending_colored={},
        _pending_structure_batches_dirty=False,
        _pending_vmf_batches_dirty=False,
        _pending_vmf_disp_refresh=True,
        _shadow_map=SimpleNamespace(mark_dirty=lambda: None),
        _scene_backend=SimpleNamespace(
            displacement_engine=disp_eng,
            quick_hide_active=False,
            visgroup_filter_active=False,
            visgroup_revision=0,
        ),
        _vmf_gl_batches=[b_dirty, b_clean],
        _vmf_uploaded_vg_rev=0,
    )
    flush_canvas_uploads_3d(fake_canvas)
    assert b_dirty.vbo.writes == 1  # type: ignore[attr-defined]
    assert b_clean.vbo.writes == 0  # type: ignore[attr-defined]
