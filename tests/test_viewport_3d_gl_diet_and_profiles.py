"""Regression tests for Etappe 2.2: GL program cache, culling, cloud instancing, idle throttle & GPU profiles."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from core import ProjectState, generate_terrain
from core.playtest_sim import PlaytestMode
from ui.camera_3d import OrbitFlyCamera
from ui.cloud_sea_3d import group_sorted_cloud_runs
from ui.gl_graphics_profile import (
    GraphicsProfileMode,
    evaluate_playtest_idle_step,
    is_integrated_gpu_renderer,
    parse_graphics_profile_mode,
    resolve_graphics_profile,
)
from ui.gl_program_cache import (
    GLProgramCache,
    GL_CCW,
    GL_CW,
    aabb_intersects_frustum,
    detect_mesh_winding_cull_mode,
    extract_frustum_planes,
)
from ui.gl_prop_instance_cache import GLPropInstanceCache
from ui.gl_scene_3d import HORIZON_FRAG, TERRAIN_FRAG, VMF_MAT_FRAG
from ui.gl_shadows_3d import GLSL_SHADOW_SAMPLER
from ui.map_layers import MapOverlayFlags
from ui.project_controller import ProjectController
from ui.viewport_3d import TerrainViewport3D


def _ensure_qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class _MockShaderProgram:
    def __init__(self, pid: int) -> None:
        self._pid = pid
        self.uniform_lookup_calls = 0
        self.attrib_lookup_calls = 0
        self.mat4_sets: list[tuple[int, object]] = []

    def programId(self) -> int:
        return self._pid

    def uniformLocation(self, name: str) -> int:
        self.uniform_lookup_calls += 1
        return abs(hash(name)) % 97 + 1

    def attributeLocation(self, name: str) -> int:
        self.attrib_lookup_calls += 1
        return abs(hash(name)) % 15 + 1

    def setUniformValue(self, loc: int, val: object) -> None:
        self.mat4_sets.append((loc, val))


def test_gl_program_cache_zero_string_lookups_on_subsequent_frames() -> None:
    cache = GLProgramCache()
    prog = _MockShaderProgram(42)

    # Frame 1 populates locations
    locs = cache.for_program(prog)
    u_mvp = locs.uniform("uMVP")
    u_z = locs.uniform("uZScale")
    a_pos = locs.attrib("aPos")
    assert prog.uniform_lookup_calls == 2
    assert prog.attrib_lookup_calls == 1

    # Frames 2..50 must do ZERO string lookups
    for _ in range(49):
        locs2 = cache.for_program(prog)
        assert locs2 is locs
        assert locs2.uniform("uMVP") == u_mvp
        assert locs2.uniform("uZScale") == u_z
        assert locs2.attrib("aPos") == a_pos
    assert prog.uniform_lookup_calls == 2
    assert prog.attrib_lookup_calls == 1

    cache.clear()
    locs3 = cache.for_program(prog)
    assert locs3 is not locs
    assert locs3.uniform("uMVP") == u_mvp
    assert prog.uniform_lookup_calls == 3


def test_frustum_culling_accepts_visible_and_rejects_offscreen() -> None:
    cam = OrbitFlyCamera()
    cam.target_x, cam.target_y, cam.target_z = 0.0, 0.0, 0.0
    cam.distance_hu = 4000.0
    cam.pitch_deg = 35.0
    cam.yaw_deg = 0.0
    mvp = cam.mvp_matrix(16.0 / 9.0)
    planes = extract_frustum_planes(mvp)
    assert len(planes) == 6

    # Box right at camera target -> visible
    assert aabb_intersects_frustum(planes, (-256.0, -256.0, -64.0), (256.0, 256.0, 256.0))
    # Box far to the side -> culled
    assert not aabb_intersects_frustum(planes, (50000.0, -100.0, -100.0), (50500.0, 100.0, 100.0))
    # Box far behind camera eye -> culled
    eye = cam.eye()
    behind_dir = eye - np.array([cam.target_x, cam.target_y, cam.target_z])
    behind_pos = eye + behind_dir * 2.0
    assert not aabb_intersects_frustum(
        planes,
        (float(behind_pos[0] - 64.0), float(behind_pos[1] - 64.0), float(behind_pos[2] - 64.0)),
        (float(behind_pos[0] + 64.0), float(behind_pos[1] + 64.0), float(behind_pos[2] + 64.0)),
    )


def test_detect_mesh_winding_cull_mode_ccw_cw_and_mixed() -> None:
    # CCW triangle facing +Z with +Z vertex normals
    ccw_verts = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [10.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
            [0.0, 10.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    idx = np.array([0, 1, 2], dtype=np.uint32)
    assert detect_mesh_winding_cull_mode(ccw_verts, idx) == GL_CCW

    # CW triangle facing +Z with +Z vertex normals (typical Source MDL winding)
    cw_idx = np.array([0, 2, 1], dtype=np.uint32)
    assert detect_mesh_winding_cull_mode(ccw_verts, cw_idx) == GL_CW

    # Mixed CCW + CW -> disable backface culling (returns 0)
    mixed_idx = np.array([0, 1, 2, 0, 2, 1], dtype=np.uint32)
    assert detect_mesh_winding_cull_mode(ccw_verts, mixed_idx) == 0


@pytest.mark.parametrize(
    "renderer,vendor,expected_igpu",
    [
        # Dedicated desktop / workstation GPUs -> ALWAYS Desktop / High
        ("AMD Radeon RX 6700 XT (radeonsi, navi22, LLVM 18.1.8, DRM 3.57)", "AMD", False),
        ("AMD Radeon RX 7900 XTX", "ATI Technologies Inc.", False),
        ("AMD Radeon RX Vega 64", "AMD", False),
        ("NVIDIA GeForce RTX 4070/PCIe/SSE2", "NVIDIA Corporation", False),
        ("NVIDIA GeForce GTX 1660 Ti", "NVIDIA Corporation", False),
        ("Intel(R) Arc(TM) A770 Graphics", "Intel", False),
        ("Intel(R) Arc(TM) B580 Graphics", "Intel", False),
        ("", "", False),
        # Integrated laptop iGPUs & software rasterizers -> Laptop / iGPU
        ("Mesa Intel(R) UHD Graphics 620 (KBL GT2)", "Intel", True),
        ("Intel(R) Iris(R) Xe Graphics", "Intel", True),
        ("Intel(R) Arc(TM) Graphics", "Intel", True),
        ("AMD Radeon(TM) Graphics", "ATI Technologies Inc.", True),
        ("AMD Radeon 780M (radeonsi, phoenix, LLVM 18.1.8)", "AMD", True),
        ("AMD Radeon(TM) RX Vega 8 Graphics", "AMD", True),
        ("AMD Radeon Graphics (radeonsi, raphael_mendocino, LLVM 18.1.8)", "AMD", True),
        ("llvmpipe (LLVM 18.1.8, 256 bits)", "Mesa", True),
    ],
)
def test_graphics_profile_auto_detection_desktop_vs_laptop_igpu(
    renderer: str, vendor: str, expected_igpu: bool
) -> None:
    assert is_integrated_gpu_renderer(renderer, vendor) is expected_igpu
    resolved = resolve_graphics_profile(GraphicsProfileMode.AUTO, renderer=renderer, vendor=vendor)
    assert resolved.is_laptop_igpu is expected_igpu
    if expected_igpu:
        assert resolved.dpr_cap == 1.0
        assert resolved.shadow_map_size == 1024
        assert resolved.shadow_fast_pcf is True
        assert resolved.fast_triplanar is True
    else:
        assert resolved.dpr_cap == 2.0
        assert resolved.shadow_map_size == 2048
        assert resolved.shadow_fast_pcf is False
        assert resolved.fast_triplanar is False


def test_graphics_profile_explicit_override_and_parse() -> None:
    assert parse_graphics_profile_mode("auto") is GraphicsProfileMode.AUTO
    assert parse_graphics_profile_mode("desktop_high") is GraphicsProfileMode.DESKTOP_HIGH
    assert parse_graphics_profile_mode("laptop_igpu") is GraphicsProfileMode.LAPTOP_IGPU
    assert parse_graphics_profile_mode("unknown_value") is GraphicsProfileMode.AUTO

    forced_desktop = resolve_graphics_profile(
        GraphicsProfileMode.DESKTOP_HIGH,
        renderer="Mesa Intel(R) UHD Graphics 620 (KBL GT2)",
    )
    assert not forced_desktop.is_laptop_igpu
    assert forced_desktop.shadow_map_size == 2048

    forced_laptop = resolve_graphics_profile(
        GraphicsProfileMode.LAPTOP_IGPU,
        renderer="NVIDIA GeForce RTX 4090",
    )
    assert forced_laptop.is_laptop_igpu
    assert forced_laptop.dpr_cap == 1.0
    assert forced_laptop.shadow_map_size == 1024


def test_viewport_graphics_profile_persists_and_preserves_preview_equals_export(tmp_path: Path) -> None:
    _ensure_qapp()
    ini_path = tmp_path / "viewport_profile.ini"
    settings = QSettings(str(ini_path), QSettings.Format.IniFormat)
    state = ProjectState(map_name="profile_test", map_width_hu=8192.0, map_height_hu=8192.0, seed=7)
    terrain = generate_terrain(state)
    ctrl = ProjectController(state)

    vp = TerrainViewport3D(ctrl, settings=settings)
    try:
        vp.set_scene(state, terrain, MapOverlayFlags())
        before_heights = vp._terrain.heightfield.values.copy()

        assert vp.graphics_profile_mode is GraphicsProfileMode.AUTO
        resolved = vp.set_graphics_profile_mode(GraphicsProfileMode.LAPTOP_IGPU)
        assert resolved.is_laptop_igpu
        assert vp.canvas._dpr_cap == 1.0
        assert vp.graphics_profile_row.current_mode is GraphicsProfileMode.LAPTOP_IGPU
        assert np.array_equal(vp._terrain.heightfield.values, before_heights)
        settings.sync()
    finally:
        vp.shutdown()
        vp.close()

    # Re-open viewport with same QSettings -> Laptop / iGPU persists
    settings2 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    vp2 = TerrainViewport3D(ctrl, settings=settings2)
    try:
        assert vp2.graphics_profile_mode is GraphicsProfileMode.LAPTOP_IGPU
        assert vp2.resolved_graphics_profile.is_laptop_igpu
        assert vp2.canvas._dpr_cap == 1.0
    finally:
        vp2.shutdown()
        vp2.close()


def test_playtest_idle_throttle_pauses_and_wakes_instantly() -> None:
    _ensure_qapp()
    # Pure policy checks
    assert evaluate_playtest_idle_step(5, has_keys_down=True, has_animated_env=True, is_laptop_profile=True) == (False, 16, False)
    assert evaluate_playtest_idle_step(12, has_keys_down=False, has_animated_env=True, is_laptop_profile=True) == (False, 16, True)
    assert evaluate_playtest_idle_step(12, has_keys_down=False, has_animated_env=False, is_laptop_profile=False) == (False, 16, True)
    assert evaluate_playtest_idle_step(12, has_keys_down=False, has_animated_env=True, is_laptop_profile=False) == (True, 200, False)
    assert evaluate_playtest_idle_step(30, has_keys_down=False, has_animated_env=True, is_laptop_profile=False) == (False, 200, True)

    # Full TerrainViewport3D live playtest idle pause + instant wakeup
    state = ProjectState(map_name="idle_playtest", map_width_hu=8192.0, map_height_hu=8192.0, seed=11)
    terrain = generate_terrain(state)
    ctrl = ProjectController(state)
    vp = TerrainViewport3D(ctrl)
    try:
        vp.set_scene(state, terrain, MapOverlayFlags())
        vp.set_graphics_profile_mode(GraphicsProfileMode.LAPTOP_IGPU)
        vp.set_playtest_mode(PlaytestMode.WALK)
        assert vp._playtest.active
        assert vp._playtest_timer.isActive()
        assert vp._playtest_timer.interval() == 16

        # Simulate stationary ticks until idle pause triggers (no 30 FPS endless polling!)
        for _ in range(30):
            if not vp._playtest_timer.isActive():
                break
            vp._on_playtest_tick()
        assert not vp._playtest_timer.isActive()

        # Key press immediately wakes timer back to 16 ms
        vp._playtest.set_action_pressed("forward", True)
        assert vp._playtest_timer.isActive()
        assert vp._playtest_timer.interval() == 16
        vp._playtest.set_action_pressed("forward", False)

        # Idle pause again, then mouse look immediately wakes timer
        for _ in range(30):
            if not vp._playtest_timer.isActive():
                break
            vp._on_playtest_tick()
        assert not vp._playtest_timer.isActive()
        vp._handle_playtest_look(12.0, -4.0)
        assert vp._playtest_timer.isActive()
        assert vp._playtest_timer.interval() == 16
    finally:
        vp.set_playtest_mode(PlaytestMode.EDITOR)
        vp.shutdown()
        vp.close()


@dataclass(frozen=True)
class _FakeInst:
    x: float
    y: float
    z: float
    scale: float = 1.0
    pitch_degrees: float = 0.0
    yaw_degrees: float = 0.0
    roll_degrees: float = 0.0
    skin: int = 0


def test_group_sorted_cloud_runs_preserves_back_to_front_order() -> None:
    items = [
        ("cloud_a.mdl", _FakeInst(0, 0, 0, skin=0)),
        ("cloud_a.mdl", _FakeInst(1, 0, 0, skin=0)),
        ("cloud_b.mdl", _FakeInst(2, 0, 0, skin=0)),
        ("cloud_a.mdl", _FakeInst(3, 0, 0, skin=0)),
        ("cloud_a.mdl", _FakeInst(4, 0, 0, skin=1)),
        ("cloud_a.mdl", _FakeInst(5, 0, 0, skin=1)),
    ]
    runs = group_sorted_cloud_runs(items)
    assert [(m, s, len(lst)) for m, s, lst in runs] == [
        ("cloud_a.mdl", 0, 2),
        ("cloud_b.mdl", 0, 1),
        ("cloud_a.mdl", 0, 1),
        ("cloud_a.mdl", 1, 2),
    ]
    flattened = [(m, inst) for m, _s, lst in runs for inst in lst]
    assert flattened == items


def test_gl_prop_instance_cache_skin_buckets_and_world_bounds() -> None:
    cache = GLPropInstanceCache()
    i0 = _FakeInst(100.0, 200.0, 50.0, scale=2.0, skin=0)
    i1 = _FakeInst(500.0, -100.0, 80.0, scale=1.0, skin=0)
    i2 = _FakeInst(-300.0, 400.0, 10.0, scale=1.5, skin=1)
    cache.sync_slot("props", {"models/tree.mdl": [i0, i1, i2]})

    buckets = cache.get_skin_buckets("props", "models/tree.mdl", [i0, i1, i2])
    assert set(buckets.keys()) == {0, 1}
    assert len(buckets[0]) == 2
    assert len(buckets[1]) == 1

    wb = cache.get_skin_world_bounds("props", "models/tree.mdl", 0, (-10.0, -10.0, 0.0), (10.0, 10.0, 20.0))
    assert wb is not None
    bmin, bmax = wb
    # Pad >= sqrt(10^2 + 10^2 + 20^2) * 2.0 ~= 48.99
    assert bmin[0] <= 100.0 - 48.0 and bmax[0] >= 500.0 + 48.0
    assert bmin[1] <= -100.0 - 48.0 and bmax[1] >= 200.0 + 48.0


def test_shader_sources_expose_fast_pcf_and_fast_triplanar_uniforms() -> None:
    assert "uniform int uShadowFastPcf;" in GLSL_SHADOW_SAMPLER
    assert "uniform int uFastTriplanar;" in TERRAIN_FRAG
    assert "uniform int uFastTriplanar;" in HORIZON_FRAG
    assert "uniform int uFastTriplanar;" in VMF_MAT_FRAG
