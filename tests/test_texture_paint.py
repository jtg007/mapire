"""Domain and Preview=Export parity tests for non-destructive 2D/3D Texture-Alpha-Painting (Paket 2)."""

from __future__ import annotations

from dataclasses import replace
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    Faction,
    Point2D,
    ProjectState,
    Route,
    RouteEndpoint,
    RouteType,
    SymmetryMode,
    TexturePaintMode,
    TexturePaintStroke,
    TextureSettings,
    apply_texture_paint_strokes,
    apply_texture_paint_to_splat_rgba,
    load_project,
    mirror_texture_paint_strokes,
    save_project,
)
from core.project_state import generation_inputs
from core.terrain.generator import generate_terrain
from source.empires_starter import build_empires_starter_document, starter_surface
from source.vmf.writer import VMFWriter
from source.preview_assets import build_splat_rgba
from source.skybox_assets import gui_starter_profile
from ui.map_editor import MapEditor
from ui.project_controller import ProjectController, new_project_state
from ui.prop_brush_tool import build_paint_strokes_symmetric
from ui.textures_panel import TexturesPanel
from ui.tools import EditorTool
from ui.viewport_3d import TerrainViewport3D


@pytest.fixture(scope="module")
def app():
    existing = QApplication.instance()
    return existing if existing is not None else QApplication([])


def _canyon_state_with_terrain() -> ProjectState:
    base = replace(
        new_project_state(),
        seed=17,
        be_base=Base(Faction.BE, -6400.0, 0.0),
        nf_base=Base(Faction.NF, 6400.0, 0.0),
        routes=(
            Route(
                route_id="route-1",
                route_type=RouteType.MAIN,
                points=(Point2D(-6400.0, 0.0), Point2D(6400.0, 0.0)),
                width_hu=1536.0,
                start_endpoint=RouteEndpoint.base(Faction.BE),
                end_endpoint=RouteEndpoint.base(Faction.NF),
            ),
        ),
    )
    terrain = generate_terrain(base)
    return replace(base, terrain_result=terrain)


def _sample_field_at_world(arr: np.ndarray, width_hu: float, height_hu: float, x: float, y: float) -> float:
    rows, cols = arr.shape
    gx = float(np.clip((x + width_hu / 2.0) / width_hu * (cols - 1), 0.0, cols - 1.0))
    gy = float(np.clip((y + height_hu / 2.0) / height_hu * (rows - 1), 0.0, rows - 1.0))
    return float(arr[int(round(gy)), int(round(gx))])


def test_texture_paint_outside_generation_inputs_and_preserves_terrain():
    state = _canyon_state_with_terrain()
    controller = ProjectController(state)
    initial_terrain = controller.terrain_result
    initial_gen = generation_inputs(controller.state)

    strokes = build_paint_strokes_symmetric(
        TexturePaintMode.CLIFF_ROCK,
        (Point2D(0.0, 0.0), Point2D(512.0, 0.0)),
        radius_hu=640.0,
        strength=0.95,
        hardness=0.4,
        symmetry_mode=SymmetryMode.POINT_180,
    )
    controller.add_texture_paint_strokes(strokes)

    # Painting NEVER invalidates heightfield or generation_inputs!
    assert controller.terrain_result is initial_terrain
    assert not controller.terrain_generation_pending
    assert generation_inputs(controller.state) == initial_gen
    assert controller.state.textures is not None
    assert len(controller.state.textures.paint_strokes) == 2

    # Undo / Redo works atomically
    controller.undo()
    assert controller.state.textures is None or len(controller.state.textures.paint_strokes) == 0
    assert controller.terrain_result is initial_terrain
    controller.redo()
    assert controller.state.textures is not None and len(controller.state.textures.paint_strokes) == 2


def test_all_four_paint_modes_alter_starter_surface_and_erase_restores_baseline():
    state = _canyon_state_with_terrain()
    hf = state.terrain_result.heightfield
    profile = gui_starter_profile(state)
    base_surf = starter_surface(state, hf, profile)

    # Find a flat floor cell (low procedural alpha) and a steep cliff cell (high procedural alpha)
    alpha_arr = base_surf.alpha_mask.values
    rows, cols = alpha_arr.shape
    flat_r, flat_c = np.unravel_index(int(np.argmin(alpha_arr)), alpha_arr.shape)
    steep_r, steep_c = np.unravel_index(int(np.argmax(alpha_arr)), alpha_arr.shape)

    def _rc_to_world(r: int, c: int) -> Point2D:
        x = -hf.world_width_hu / 2.0 + (c / max(cols - 1, 1)) * hf.world_width_hu
        y = -hf.world_height_hu / 2.0 + (r / max(rows - 1, 1)) * hf.world_height_hu
        return Point2D(float(x), float(y))

    flat_pt = _rc_to_world(int(flat_r), int(flat_c))
    steep_pt = _rc_to_world(int(steep_r), int(steep_c))

    # 1) CLIFF_ROCK paints rock onto flat floor
    s_rock = TexturePaintStroke(TexturePaintMode.CLIFF_ROCK, (flat_pt,), radius_hu=640.0, strength=1.0, hardness=0.5)
    st_rock = replace(state, textures=TextureSettings(paint_strokes=(s_rock,)))
    surf_rock = starter_surface(st_rock, hf, profile)
    assert surf_rock.alpha_mask.values[flat_r, flat_c] > 0.95
    assert surf_rock.alpha_mask.values[flat_r, flat_c] > alpha_arr[flat_r, flat_c] + 0.5

    # 2) GRASS_FLOOR restores floor/grass onto cliff wall
    s_grass = TexturePaintStroke(TexturePaintMode.GRASS_FLOOR, (steep_pt,), radius_hu=640.0, strength=1.0, hardness=0.5)
    st_grass = replace(state, textures=TextureSettings(paint_strokes=(s_grass,)))
    surf_grass = starter_surface(st_grass, hf, profile)
    assert surf_grass.alpha_mask.values[steep_r, steep_c] < 0.05

    # 3) DIRT_GRAVEL creates path mask & auto-assigns path_material when unset
    s_dirt = TexturePaintStroke(TexturePaintMode.DIRT_GRAVEL, (flat_pt,), radius_hu=640.0, strength=1.0, hardness=0.5)
    st_dirt = replace(state, textures=TextureSettings(paint_strokes=(s_dirt,)))
    surf_dirt = starter_surface(st_dirt, hf, profile)
    assert surf_dirt.path_material is not None
    assert surf_dirt.path_mask is not None
    assert surf_dirt.path_alpha_mask is not None
    assert surf_dirt.path_mask.values[flat_r, flat_c] > 0.95
    assert surf_dirt.path_alpha_mask.values[flat_r, flat_c] > 0.95

    # 4) ERASE_PAINT restores painted region back to exact procedural baseline
    s_erase = TexturePaintStroke(TexturePaintMode.ERASE_PAINT, (flat_pt,), radius_hu=800.0, strength=1.0, hardness=0.7)
    st_erased = replace(state, textures=TextureSettings(paint_strokes=(s_rock, s_dirt, s_erase)))
    surf_erased = starter_surface(st_erased, hf, profile)
    assert surf_erased.alpha_mask.values[flat_r, flat_c] == pytest.approx(alpha_arr[flat_r, flat_c], abs=1e-4)
    if surf_erased.path_mask is not None:
        base_pm = float(base_surf.path_mask.values[flat_r, flat_c]) if base_surf.path_mask is not None else 0.0
        assert surf_erased.path_mask.values[flat_r, flat_c] == pytest.approx(base_pm, abs=1e-4)


def test_preview_equals_export_vmf_and_gpu_splat_live_parity():
    state = _canyon_state_with_terrain()
    hf = state.terrain_result.heightfield
    profile = gui_starter_profile(state)

    rock_pt = Point2D(-1024.0, 512.0)
    dirt_pt = Point2D(1024.0, -512.0)
    strokes = (
        TexturePaintStroke(TexturePaintMode.CLIFF_ROCK, (rock_pt,), radius_hu=768.0, strength=1.0, hardness=0.6),
        TexturePaintStroke(TexturePaintMode.DIRT_GRAVEL, (dirt_pt,), radius_hu=768.0, strength=1.0, hardness=0.6),
    )
    painted = replace(state, textures=TextureSettings(paint_strokes=strokes))

    # 1) Compare starter_surface() vs build_splat_rgba() vs live GPU apply_texture_paint_to_splat_rgba()
    base_splat = build_splat_rgba(state, hf, profile, control_size_px=256)
    exact_splat = build_splat_rgba(painted, hf, profile, control_size_px=256)
    live_splat = apply_texture_paint_to_splat_rgba(
        base_splat,
        base_splat,
        hf.world_width_hu,
        hf.world_height_hu,
        strokes,
    )

    # Check pixel coordinates (splat is north-up: row 0 = +half_h)
    def _splat_px(splat: np.ndarray, pt: Point2D) -> tuple[float, float, float]:
        h, w = splat.shape[:2]
        col = int(np.clip((pt.x + hf.world_width_hu / 2.0) / hf.world_width_hu * w, 0, w - 1))
        row = int(np.clip((hf.world_height_hu / 2.0 - pt.y) / hf.world_height_hu * h, 0, h - 1))
        px = splat[row, col]
        return float(px[0]) / 255.0, float(px[1]) / 255.0, float(px[2]) / 255.0

    # Rock stroke pushes R -> 1.0 and clears G -> 0.0 identically in exact and live splat
    r_ex, g_ex, _ = _splat_px(exact_splat, rock_pt)
    r_lv, g_lv, _ = _splat_px(live_splat, rock_pt)
    assert r_ex > 0.95 and r_lv > 0.95
    assert g_ex < 0.05 and g_lv < 0.05

    # Dirt stroke pushes G -> 1.0 and B -> 1.0 identically in exact and live splat
    _, g_d_ex, b_d_ex = _splat_px(exact_splat, dirt_pt)
    _, g_d_lv, b_d_lv = _splat_px(live_splat, dirt_pt)
    assert g_d_ex > 0.95 and b_d_ex > 0.95
    assert g_d_lv > 0.95 and b_d_lv > 0.95

    # 2) VMF Export actually changes displacement alpha/material vs unpainted VMF!
    res_base = build_empires_starter_document(state, state.terrain_result, profile=profile)
    res_painted = build_empires_starter_document(painted, painted.terrain_result, profile=profile)
    assert res_base.document is not None and res_painted.document is not None
    writer = VMFWriter()
    vmf_base = writer.to_text(res_base.document)
    vmf_painted = writer.to_text(res_painted.document)
    assert vmf_painted != vmf_base
    surf = starter_surface(painted, hf, profile)
    assert surf.path_material is not None
    assert surf.path_material.lower() in vmf_painted.lower()


def test_texture_paint_all_symmetry_modes_and_serialization_legacy_alias(tmp_path):
    stroke = TexturePaintStroke(
        mode=TexturePaintMode.CLIFF_ROCK,
        points=(Point2D(1200.0, 900.0), Point2D(1500.0, 900.0)),
        radius_hu=512.0,
        strength=0.9,
        hardness=0.35,
    )
    assert len(mirror_texture_paint_strokes(stroke, SymmetryMode.OFF)) == 1
    assert len(mirror_texture_paint_strokes(stroke, SymmetryMode.POINT_180)) == 2
    assert len(mirror_texture_paint_strokes(stroke, SymmetryMode.MIRROR_X)) == 2
    assert len(mirror_texture_paint_strokes(stroke, SymmetryMode.MIRROR_Y)) == 2
    quad = mirror_texture_paint_strokes(stroke, SymmetryMode.QUAD_XY)
    assert len(quad) == 4

    # 4-way painted alpha grid is strictly symmetric in X and Y
    alpha0 = np.zeros((65, 65), dtype=np.float64)
    out_a, _, _, _ = apply_texture_paint_strokes(alpha0, None, None, 8192.0, 8192.0, quad)
    assert np.allclose(out_a, out_a[:, ::-1], atol=1e-6)
    assert np.allclose(out_a, out_a[::-1, :], atol=1e-6)
    assert float(out_a.max()) > 0.85

    # JSON roundtrip + legacy BLEND_TO_SECOND compatibility
    state = replace(new_project_state(), seed=9)
    painted = replace(state, textures=TextureSettings(paint_strokes=quad))
    path = tmp_path / "painted.json"
    save_project(painted, path)
    loaded = load_project(path)
    assert loaded.textures is not None
    assert loaded.textures.paint_strokes == quad

    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["textures"]["paint_strokes"][0]["mode"] = "BLEND_TO_SECOND"
    legacy_path = tmp_path / "painted_legacy.json"
    legacy_path.write_text(json.dumps(raw), encoding="utf-8")
    loaded_legacy = load_project(legacy_path)
    assert loaded_legacy.textures is not None
    assert loaded_legacy.textures.paint_strokes[0].mode is TexturePaintMode.CLIFF_ROCK


def test_textures_panel_preserves_paint_strokes_and_options_bar_handles_paint_reset(app):
    state = _canyon_state_with_terrain()
    stroke = TexturePaintStroke(TexturePaintMode.DIRT_GRAVEL, (Point2D(0.0, 0.0),), radius_hu=512.0, strength=0.8)
    state = replace(state, textures=TextureSettings(paint_strokes=(stroke,)))
    controller = ProjectController(state)

    panel = TexturesPanel(controller)
    assert not hasattr(panel, "open_paint_brush_button")
    assert not hasattr(panel, "paint_tool_requested")

    # Changing a texture blend slider must preserve paint_strokes
    panel.route_wear_slider.setValue(125)
    panel._commit_textures()
    assert controller.state.textures is not None
    assert controller.state.textures.paint_strokes == (stroke,)

    # 2D & 3D editor options bar sync for TEXTURE_PAINT and clear-paint reset
    editor = MapEditor(controller)
    vp = TerrainViewport3D(controller)
    editor.set_tool(EditorTool.TEXTURE_PAINT)
    editor.tool_options_bar._set_texture_paint_mode(TexturePaintMode.DIRT_GRAVEL)
    vp.set_tool(EditorTool.TEXTURE_PAINT, emit=False)
    vp.tool_options_bar.sync_sculpt_options_from(editor.tool_options_bar)
    assert vp.tool_options_bar.texture_paint_mode is TexturePaintMode.DIRT_GRAVEL
    assert editor.tool_options_bar.clear_paint_button.isEnabled() is True
    editor.tool_options_bar.clear_paint_button.click()
    assert controller.state.textures is None or controller.state.textures.paint_strokes == ()
    controller.undo()
    assert controller.state.textures is not None
    assert controller.state.textures.paint_strokes == (stroke,)


def test_texture_paint_reset_preserves_strokes_and_biome_labels(app):
    from core import BUILTIN_TEXTURE_PRESETS, TerrainStyle, TextureSlots
    from ui.map_overlay import texture_paint_labels_for_style

    # Per-biome paint labels adapt cleanly and never mislabel Canyon grass as Desert Sand
    canyon_labels = texture_paint_labels_for_style(TerrainStyle.CANYON)
    mesa_labels = texture_paint_labels_for_style(TerrainStyle.MESA)
    highlands_labels = texture_paint_labels_for_style(TerrainStyle.HIGHLANDS)
    coast_labels = texture_paint_labels_for_style(TerrainStyle.COAST)
    assert "Grass" in canyon_labels[TexturePaintMode.GRASS_FLOOR][0]
    assert "Sand" not in canyon_labels[TexturePaintMode.GRASS_FLOOR][0]
    assert "Sand" in mesa_labels[TexturePaintMode.GRASS_FLOOR][0]
    assert "Snow" in highlands_labels[TexturePaintMode.GRASS_FLOOR][0]
    assert "Beach" in coast_labels[TexturePaintMode.DIRT_GRAVEL][0]

    # Active texture presets & custom materials override style defaults accurately
    presets = {p.key: p for p in BUILTIN_TEXTURE_PRESETS}
    arid = presets["arid_sand_rock"]
    arid_tex = TextureSettings(slots=arid.slots, look=arid.look, atmosphere=arid.atmosphere, preset_key=arid.key)
    canyon_p = presets["canyon_grass"]
    canyon_tex = TextureSettings(
        slots=canyon_p.slots, look=canyon_p.look, atmosphere=canyon_p.atmosphere, preset_key=canyon_p.key
    )
    assert texture_paint_labels_for_style(TerrainStyle.CANYON, arid_tex)[TexturePaintMode.GRASS_FLOOR][0] == "Desert Sand"
    assert texture_paint_labels_for_style(TerrainStyle.MESA, canyon_tex)[TexturePaintMode.GRASS_FLOOR][0] == "Meadow Grass"
    custom_sand = TextureSettings(slots=TextureSlots(main_material="common/terrain/blend_sand02a_rock01a"))
    assert texture_paint_labels_for_style(TerrainStyle.CANYON, custom_sand)[TexturePaintMode.GRASS_FLOOR][0] == "Desert Sand"

    # 2D & 3D toolbars update button labels live when switching texture presets on Canyon
    state = _canyon_state_with_terrain()
    controller = ProjectController(state)
    editor = MapEditor(controller)
    vp = TerrainViewport3D(controller)
    assert editor.tool_options_bar.texture_paint_buttons[TexturePaintMode.GRASS_FLOOR].text() == "Meadow Grass"
    controller.set_textures(arid_tex)
    editor.refresh()
    vp.set_scene(controller.state, controller.terrain_result, editor.overlay_flags)
    assert editor.tool_options_bar.texture_paint_buttons[TexturePaintMode.GRASS_FLOOR].text() == "Desert Sand"
    assert vp.tool_options_bar.texture_paint_buttons[TexturePaintMode.GRASS_FLOOR].text() == "Desert Sand"

    # TexturesPanel._reset_all preserves existing paint_strokes
    stroke = TexturePaintStroke(TexturePaintMode.DIRT_GRAVEL, (Point2D(0.0, 0.0),), radius_hu=512.0, strength=0.8)
    state_p = replace(state, textures=TextureSettings(paint_strokes=(stroke,)))
    controller_p = ProjectController(state_p)
    panel = TexturesPanel(controller_p)
    panel._reset_all()
    assert controller_p.state.textures is not None
    assert controller_p.state.textures.paint_strokes == (stroke,)


def test_painting_on_implicit_biomes_preserves_material_path_and_sky():
    from core import TerrainStyle
    from core.paint_and_zone_commands import AddTexturePaintStrokes
    from source.empires_starter import effective_track_options

    expected = {
        TerrainStyle.MESA: (
            "terrain_generator/blend_mesa_cliff_dirt_seamless",
            "terrain_generator/blend_mesa_dirt_road_seamless",
            "empsky_sunset1",
        ),
        TerrainStyle.HIGHLANDS: (
            "terrain_generator/blend_alpine_snow_rock_seamless",
            "terrain_generator/blend_alpine_snow_road_seamless",
            "empsky_overcast1",
        ),
        TerrainStyle.COAST: (
            "terrain_generator/blend_coast_rock_grass_seamless",
            "terrain_generator/blend_coast_sand_grass_seamless",
            "empsky_day2",
        ),
        TerrainStyle.ISLANDS: (
            "terrain_generator/blend_coast_rock_grass_seamless",
            "terrain_generator/blend_coast_sand_grass_seamless",
            "empsky_day2",
        ),
    }

    base = _canyon_state_with_terrain()
    for style, (exp_main, exp_path, exp_sky) in expected.items():
        st = replace(
            base,
            terrain_settings=replace(base.terrain_settings, style=style),
            textures=None,
            terrain_result=None,
        )
        st = replace(st, terrain_result=generate_terrain(st))
        hf = st.terrain_result.heightfield
        prof_before = gui_starter_profile(st)
        surf_before = starter_surface(st, hf, prof_before)
        tracks_before = effective_track_options(st)
        assert surf_before.material == exp_main
        assert prof_before.skyname == exp_sky

        # Painting Desert Sand / Floor + Worn Dirt on an implicit-preset biome must NOT revert to Canyon grass!
        strokes = (
            TexturePaintStroke(TexturePaintMode.GRASS_FLOOR, (Point2D(0.0, 0.0),), radius_hu=768.0, strength=1.0),
            TexturePaintStroke(TexturePaintMode.DIRT_GRAVEL, (Point2D(1024.0, 0.0),), radius_hu=768.0, strength=1.0),
        )
        painted = AddTexturePaintStrokes(strokes).apply(st)
        prof_after = gui_starter_profile(painted)
        surf_after = starter_surface(painted, hf, prof_after)
        assert surf_after.material == exp_main
        assert surf_after.path_material == exp_path
        assert prof_after.skyname == exp_sky
        assert effective_track_options(painted) == tracks_before


def test_simple_mode_switches_biome_after_paint_only_strokes_and_grass_tufts_respect_sand(app):
    from core import BUILTIN_TEXTURE_PRESETS, TerrainStyle
    from ui.gl_shadows_3d import build_grass_tuft_mesh, grass_palette_for_style
    from ui.simple_mode import SimpleTerrainPanel
    from ui.terrain_panel import TerrainSettingsPanel

    state = _canyon_state_with_terrain()
    stroke = TexturePaintStroke(TexturePaintMode.GRASS_FLOOR, (Point2D(0.0, 0.0),), radius_hu=512.0, strength=0.9)
    controller = ProjectController(replace(state, textures=TextureSettings(paint_strokes=(stroke,))))
    tpanel = TerrainSettingsPanel(controller)
    simple = SimpleTerrainPanel(tpanel)
    try:
        assert simple.apply_look("mesa") is True
        assert controller.draft_state.textures is not None
        assert controller.draft_state.textures.preset_key == "colorado_cliff"
        assert controller.draft_state.textures.slots.main_material == "terrain_generator/blend_mesa_cliff_dirt_seamless"
        assert controller.draft_state.textures.paint_strokes == (stroke,)
    finally:
        simple.close()
        tpanel.close()

    # 3D grass tufts never sprout lush green grass on arid_sand_rock and match Mesa scrub on colorado_cliff
    presets = {p.key: p for p in BUILTIN_TEXTURE_PRESETS}
    arid = presets["arid_sand_rock"]
    arid_tex = TextureSettings(slots=arid.slots, look=arid.look, atmosphere=arid.atmosphere, preset_key=arid.key)
    mesa = presets["colorado_cliff"]
    mesa_tex = TextureSettings(slots=mesa.slots, look=mesa.look, atmosphere=mesa.atmosphere, preset_key=mesa.key)
    hf = state.terrain_result.heightfield

    arid_grass = build_grass_tuft_mesh(hf, style=TerrainStyle.CANYON, seed=7, max_tufts=400, textures=arid_tex)
    assert arid_grass.vertex_count == 0
    mesa_grass = build_grass_tuft_mesh(hf, style=TerrainStyle.CANYON, seed=7, max_tufts=400, textures=mesa_tex)
    assert (mesa_grass.root_rgb, mesa_grass.tip_rgb) == grass_palette_for_style(TerrainStyle.MESA)
