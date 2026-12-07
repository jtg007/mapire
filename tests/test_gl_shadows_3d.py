"""Tests for directional sun shadow map math, near-camera grass builder, and UI toggles."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from core import HeightField, TerrainStyle, generate_terrain
from ui.gl_scene_3d import PROP_FRAG, TERRAIN_FRAG, VMF_MAT_FRAG, WATER_FRAG
from ui.gl_shadows_3d import (
    GRASS_FRAG,
    GRASS_VERT,
    SHADOW_PROP_FRAG,
    SHADOW_PROP_VERT,
    SHADOW_TERRAIN_FRAG,
    SHADOW_TERRAIN_VERT,
    build_grass_tuft_mesh,
    compute_sun_light_mvp,
    grass_palette_for_style,
)
from ui.map_layers import MapOverlayFlags
from ui.project_controller import ProjectController, new_project_state
from ui.viewport_3d import TerrainViewport3D


def test_sun_light_mvp_covers_world_bounds_and_orders_depth() -> None:
    bmin = (-8192.0, -6144.0, -256.0)
    bmax = (8192.0, 6144.0, 1280.0)
    sun_dir = np.array([0.45, -0.55, 0.70], dtype=np.float32)
    mvp = compute_sun_light_mvp(sun_dir, bmin, bmax, z_scale=1.5, shadow_map_size=2048)
    assert mvp.shape == (4, 4)
    assert np.all(np.isfinite(mvp))

    # All 8 world bounding-box corners (scaled by z_scale=1.5) must lie inside NDC [-1, 1]
    for x in (bmin[0], bmax[0]):
        for y in (bmin[1], bmax[1]):
            for z in (bmin[2] * 1.5, bmax[2] * 1.5):
                clip = mvp @ np.array([x, y, z, 1.0], dtype=np.float32)
                ndc = clip[:3] / clip[3]
                assert -1.001 <= float(ndc[0]) <= 1.001
                assert -1.001 <= float(ndc[1]) <= 1.001
                assert -1.001 <= float(ndc[2]) <= 1.001

    # A tall cliff point closer to the sun must have a smaller depth than a point behind it in shadow
    caster = np.array([0.0, 0.0, 900.0, 1.0], dtype=np.float32)
    shadowed = np.array([-450.0, 550.0, 200.0, 1.0], dtype=np.float32)
    c_ndc = (mvp @ caster)[:3]
    s_ndc = (mvp @ shadowed)[:3]
    assert float(c_ndc[2]) < float(s_ndc[2])


def test_sun_light_mvp_handles_vertical_and_degenerate_sun_dir() -> None:
    bmin = (-2048.0, -2048.0, 0.0)
    bmax = (2048.0, 2048.0, 512.0)
    mvp_top = compute_sun_light_mvp((0.0, 0.0, 1.0), bmin, bmax)
    mvp_zero = compute_sun_light_mvp((0.0, 0.0, 0.0), bmin, bmax)
    assert np.all(np.isfinite(mvp_top))
    assert np.all(np.isfinite(mvp_zero))


def test_grass_tuft_mesh_deterministic_and_respects_slope_and_water() -> None:
    # Half flat dry meadow, half steep cliff / submerged basin
    grid = np.zeros((65, 65), dtype=np.float64)
    grid[:, :32] = 120.0      # flat dry west half
    grid[:, 32:] = -80.0      # underwater east half
    hf = HeightField(grid, 8192.0, 8192.0)

    m1 = build_grass_tuft_mesh(hf, style=TerrainStyle.COAST, water_level_hu=0.0, seed=42, max_tufts=400)
    m2 = build_grass_tuft_mesh(hf, style=TerrainStyle.COAST, water_level_hu=0.0, seed=42, max_tufts=400)
    assert m1.vertex_count > 0
    assert m1.vertex_count == m2.vertex_count
    assert np.array_equal(m1.vertices, m2.vertices)
    assert m1.vertices.shape[1] == 8
    # Every grass blade sits above water + 20 HU (no underwater grass!)
    assert float(m1.vertices[:, 2].min()) >= 20.0

    # Steep cliff everywhere -> 0 grass tufts
    ys = np.linspace(0.0, 8192.0, 65)
    cliff = HeightField(np.broadcast_to((ys * 1.4)[:, None], (65, 65)).copy(), 8192.0, 8192.0)
    m_cliff = build_grass_tuft_mesh(cliff, style=TerrainStyle.CANYON, seed=7, max_tufts=400)
    assert m_cliff.vertex_count == 0

    # Distinct biome palettes
    assert grass_palette_for_style(TerrainStyle.MESA) != grass_palette_for_style(TerrainStyle.CANYON)


def test_shadow_and_grass_glsl_shaders_well_formed() -> None:
    for src in (
        SHADOW_TERRAIN_VERT,
        SHADOW_TERRAIN_FRAG,
        SHADOW_PROP_VERT,
        SHADOW_PROP_FRAG,
        GRASS_VERT,
        GRASS_FRAG,
        TERRAIN_FRAG,
        PROP_FRAG,
        WATER_FRAG,
        VMF_MAT_FRAG,
    ):
        assert "#version 330 core" in src
        assert "void main()" in src

    for receiver in (TERRAIN_FRAG, PROP_FRAG, WATER_FRAG, VMF_MAT_FRAG, GRASS_FRAG):
        assert "uShadowMap" in receiver
        assert "uLightMVP" in receiver
        assert "uShadowsEnabled" in receiver
        assert "sampleSunShadowPCF" in receiver


def test_shadow_and_grass_toggles_persist_in_qsettings(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    ini_path = tmp_path / "viewport_settings.ini"
    settings = QSettings(str(ini_path), QSettings.Format.IniFormat)

    state = new_project_state()
    terrain = generate_terrain(state, grid_width=49, grid_height=49)
    controller = ProjectController(state)

    vp1 = TerrainViewport3D(controller, settings=settings)
    vp1.set_scene(state, terrain, MapOverlayFlags())
    assert vp1.toggle_buttons["shadows"].isChecked() is True
    assert vp1.toggle_buttons["grass"].isChecked() is True
    assert vp1.canvas.show_shadows is True
    assert vp1.canvas.show_grass is True

    # Toggle both off -> persisted to QSettings
    vp1.toggle_buttons["shadows"].setChecked(False)
    vp1.toggle_buttons["grass"].setChecked(False)
    assert vp1.canvas.show_shadows is False
    assert vp1.canvas.show_grass is False
    settings.sync()
    vp1.close()

    # New viewport instance restores persisted toggle states
    settings2 = QSettings(str(ini_path), QSettings.Format.IniFormat)
    vp2 = TerrainViewport3D(controller, settings=settings2)
    assert vp2.toggle_buttons["shadows"].isChecked() is False
    assert vp2.toggle_buttons["grass"].isChecked() is False
    assert vp2.canvas.show_shadows is False
    assert vp2.canvas.show_grass is False

    # Re-enabling shadows marks the shadow map dirty for refresh
    vp2.canvas._shadow_map.dirty = False
    vp2.toggle_buttons["shadows"].setChecked(True)
    assert vp2.canvas.show_shadows is True
    assert vp2.canvas._shadow_map.dirty is True

    vp2.close()
    app.processEvents()


def test_focused_sun_frustum_and_grass_exclusions() -> None:
    from core import FoliageEraseStroke, Point2D, PropZone, PropZoneKind, StructureKind, StructurePrefab, point_inside_structure_footprint

    sun = np.array([0.4, 0.3, 0.85], dtype=np.float32)
    full_mvp = compute_sun_light_mvp(sun, (-12000.0, -12000.0, 0.0), (12000.0, 12000.0, 1024.0))
    focused_mvp = compute_sun_light_mvp(
        sun,
        (-12000.0, -12000.0, 0.0),
        (12000.0, 12000.0, 1024.0),
        focus_center_xy=(0.0, 0.0),
        focus_radius_hu=4400.0,
    )
    # Focused frustum magnifies XY projection scale strictly above full-map frustum
    assert float(np.linalg.norm(focused_mvp[0, :3])) > float(np.linalg.norm(full_mvp[0, :3])) * 2.0

    # Grass tuft generator respects structures, exclusion zones, erase strokes & focused local patch
    hf = HeightField(np.full((65, 65), 120.0, dtype=np.float64), 8192.0, 8192.0)
    bunker = StructurePrefab(
        "bk-g", StructureKind.BUNKER, 0.0, 0.0, yaw_degrees=0.0, length_hu=800.0, width_hu=800.0, height_hu=256.0
    )
    excl = PropZone(
        "ex-1",
        PropZoneKind.EXCLUSION,
        (Point2D(1000.0, -400.0), Point2D(2000.0, -400.0), Point2D(2000.0, 400.0), Point2D(1000.0, 400.0)),
    )
    erase = FoliageEraseStroke(points=(Point2D(-1400.0, 0.0),), radius_hu=400.0)
    mesh = build_grass_tuft_mesh(
        hf,
        style=TerrainStyle.HILLS,
        seed=5,
        structures=(bunker,),
        exclusion_zones=(excl,),
        erase_strokes=(erase,),
        focus_center_xy=(0.0, 0.0),
        focus_radius_hu=2400.0,
        max_tufts=1200,
    )
    assert mesh.vertex_count > 0
    xs = mesh.vertices[:, 0]
    ys = mesh.vertices[:, 1]
    # Every vertex must stay outside the bunker footprint and inside focus square (+ slight blade spread)
    for x, y in zip(xs[::18], ys[::18]):
        assert not point_inside_structure_footprint(bunker, float(x), float(y), margin_hu=-24.0)
        assert max(abs(float(x)), abs(float(y))) <= 2460.0


def test_desired_shadow_focus_and_textured_structure_batches(tmp_path: Path) -> None:
    from ui.structure_tool import build_textured_structure_batches
    from core import StructureKind, StructurePrefab

    app = QApplication.instance() or QApplication([])
    state = new_project_state()
    terrain = generate_terrain(state, grid_width=49, grid_height=49)
    controller = ProjectController(state)
    vp = TerrainViewport3D(controller)
    vp.set_scene(state, terrain, MapOverlayFlags())
    try:
        # Overview camera (outside map bounds): no local focus cell
        fc, fr, cell = vp.canvas._desired_shadow_focus()
        assert fc is None and fr is None and cell is None
        # Close zoom: valid snapped focus cell
        vp.canvas.camera.distance_hu = 3200.0
        fc_z, fr_z, cell_z = vp.canvas._desired_shadow_focus()
        assert fc_z is not None and fr_z is not None and cell_z is not None
        # Playtest active: uses camera.eye() without AttributeError
        vp.canvas._playtest_active = True
        fc_p, fr_p, cell_p = vp.canvas._desired_shadow_focus()
        assert fc_p is not None and fr_p == 4400.0 and cell_p is not None
    finally:
        vp.close()
        app.processEvents()

    # build_textured_structure_batches works cleanly with a game_dir (never raises ImportError)
    fake_game = tmp_path / "empires"
    fake_game.mkdir()
    (fake_game / "gameinfo.txt").write_text("gameinfo\n", encoding="utf-8")
    bridge = StructurePrefab("b1", StructureKind.BRIDGE, 0.0, 0.0, 0.0, 1024.0, 384.0, 256.0)
    batches, prop_groups = build_textured_structure_batches((bridge,), terrain.heightfield, fake_game)
    assert len(batches) > 0
    assert all(len(b.tex_inv_size) == 2 and b.tex_inv_size[0] > 0.0 for b in batches)


def test_water_pass_assigns_distinct_sampler_units_when_shadows_disabled() -> None:
    """OpenGL 3.3 Core rejects glDrawArrays with GL_INVALID_OPERATION if samplerCube & sampler2D share unit 0."""

    import ast
    from ui import viewport_3d, vmf_topdown_renderer

    # 1) Runtime check on _GLCanvas3D._draw_gl_scene with shadows disabled and no sky cubemap:
    #    both uSkyCube (samplerCube) and uShadowMap (sampler2D) MUST receive distinct texture units.
    app = QApplication.instance() or QApplication([])
    state = new_project_state()
    controller = ProjectController(state)
    vp = TerrainViewport3D(controller)
    canvas = vp.canvas
    try:
        recorded_uniforms: dict[int, int] = {}
        loc_map = {
            "uSkyCube": 101,
            "uShadowMap": 102,
            "uHasSkyCube": 103,
            "uShadowsEnabled": 104,
        }

        class _DummyProg:
            def bind(self) -> bool:
                return True

            def release(self) -> None:
                return None

            def setUniformValue(self, *_args) -> None:
                return None

            def uniformLocation(self, name: str) -> int:
                return loc_map.get(name, 200)

            def attributeLocation(self, name: str) -> int:
                return 0 if name == "aPos" else 1

            def enableAttributeArray(self, _loc: int) -> None:
                return None

            def disableAttributeArray(self, _loc: int) -> None:
                return None

            def setAttributeBuffer(self, *_args) -> None:
                return None

        class _DummyBuf:
            def bind(self) -> bool:
                return True

            def release(self) -> None:
                return None

        class _DummyGL:
            def __getattr__(self, _name: str):
                return lambda *_a, **_kw: None

            def glUniform1i(self, loc: int, val: int) -> None:
                recorded_uniforms[int(loc)] = int(val)

        canvas._gl_funcs = _DummyGL()
        canvas._vao = _DummyBuf()
        canvas._sky_prog = None
        canvas._horizon_prog = None
        canvas._terrain_prog = None
        canvas._vmf_mat_prog = None
        canvas._prop_prog = None
        canvas._grass_prog = None
        canvas._color_prog = None
        canvas._skybox_bounds_prog = None
        canvas._water_prog = _DummyProg()
        canvas._water_vbo = _DummyBuf()
        canvas._water_vert_count = 6
        canvas._sky_cube_tex = None
        canvas.show_shadows = False

        canvas._draw_gl_scene(640, 360)
        assert recorded_uniforms.get(loc_map["uSkyCube"]) == 0
        assert recorded_uniforms.get(loc_map["uShadowMap"]) == 1
        assert recorded_uniforms[loc_map["uSkyCube"]] != recorded_uniforms[loc_map["uShadowMap"]]
        assert recorded_uniforms.get(loc_map["uHasSkyCube"]) == 0
        assert recorded_uniforms.get(loc_map["uShadowsEnabled"]) == 0
    finally:
        # Clear dummy handles before Qt teardown so _cleanup_gl skips fake GL objects
        canvas._gl_funcs = None
        canvas._vao = None
        canvas._water_prog = None
        canvas._water_vbo = None
        canvas._water_vert_count = 0
        vp.close()
        app.processEvents()

    # 2) Verify vmf_topdown_renderer also binds uSkyCube (0) and uDepthTex (1) unconditionally
    #    at shader compile time and in its water draw pass.
    topdown_src = Path(vmf_topdown_renderer.__file__).read_text(encoding="utf-8")
    tree = ast.parse(topdown_src)
    unconditional_units: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "glUniform1i":
            if (
                len(node.args) == 2
                and isinstance(node.args[0], ast.Call)
                and isinstance(node.args[0].func, ast.Attribute)
                and node.args[0].func.attr == "uniformLocation"
                and node.args[0].args
                and isinstance(node.args[0].args[0], ast.Constant)
                and isinstance(node.args[1], ast.Constant)
            ):
                uname = str(node.args[0].args[0].value)
                if uname in ("uSkyCube", "uDepthTex"):
                    unconditional_units.append((uname, int(node.args[1].value)))
    assert ("uSkyCube", 0) in unconditional_units
    assert ("uDepthTex", 1) in unconditional_units
    # Ensure WATER_FRAG clamps ndv to [0, 1] so pow(1 - ndv, 4.2) never receives a negative base
    assert "clamp(dot(n, viewDir), 0.0, 1.0)" in WATER_FRAG
    assert Path(viewport_3d.__file__).is_file()

