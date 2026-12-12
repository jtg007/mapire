"""Overview assets: image content, VTF bytes, descriptor bounds."""

from __future__ import annotations

import re
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import HeightField
from source.minimap_overview import (
    OverviewPoint,
    overview_txt_text,
    overview_vmt_text,
    render_overview_image,
    write_vtf_72,
)
from tests.fixtures.source import field_from_function


def test_overview_image_marks_road_and_points() -> None:
    field = field_from_function(width=2048.0, height=1024.0, grid_width=33, grid_height=17)
    mask = np.zeros((17, 33))
    mask[:, :17] = 1.0  # west half road
    points = (
        OverviewPoint("be_base", -900.0, 0.0),
        OverviewPoint("resource", 900.0, 0.0),
    )
    image = render_overview_image(field, mask, points, size_px=128)
    pixels = np.array(image)
    assert pixels.shape == (128, 128, 3)
    # Sample the road interior clear of the base marker: (-900, 0) maps
    # to (7, 64), radius 10, so the old x=16 sample was painted blue.
    west = pixels[64, 32].astype(int)
    east = pixels[64, 112].astype(int)
    assert west[0] > west[1] + 20
    assert abs(int(east[0]) - int(east[1])) < 30
    # Prove this probe observes road tint rather than a layout marker or
    # the underlying grayscale terrain. Keep the original color threshold.
    unmarked = np.array(render_overview_image(field, mask, (), size_px=128))
    plain = np.array(render_overview_image(field, None, points, size_px=128))
    assert np.array_equal(west, unmarked[64, 32])
    assert plain[64, 32, 0] == plain[64, 32, 1] == plain[64, 32, 2]
    assert not np.array_equal(west, plain[64, 32])
    # Base marker paints a blue ellipse center at (-900, 0) -> pixel (7, 64).
    assert tuple(pixels[64, 7].tolist()) == (70, 140, 255)
    # Resource marker paints white at (900, 0) -> pixel (120, 64).
    assert tuple(pixels[64, 120].tolist()) == (255, 255, 255)


def test_vtf_72_layout_matches_deployed_format(tmp_path: Path) -> None:
    field = field_from_function()
    image = render_overview_image(field, None, (), size_px=64)
    target = tmp_path / "mini.vtf"
    write_vtf_72(image, target)
    data = target.read_bytes()
    magic, major, minor, header_size = struct.unpack("<4s 2I I", data[:16])
    assert magic == b"VTF\0"
    assert (major, minor, header_size) == (7, 2, 80)
    width, height = struct.unpack("<2H", data[16:20])
    assert (width, height) == (1024, 1024)
    assert len(data) == 80 + 1024 * 1024 * 3


def test_overview_vmt_references_map_material() -> None:
    text = overview_vmt_text("tg_example")
    assert '"UnlitGeneric"' in text
    assert '"$baseTexture" "maps/tg_example"' in text


def test_overview_txt_bounds_are_square_around_the_map_centre() -> None:
    # D-133: like the official descriptors (emp_bush: +-14848 on both axes); side = the longer map side.
    text = overview_txt_text("tg_example", 20480.0, 12288.0)
    assert '"image"\t\t"maps/tg_example"' in text
    assert '"min_bounds_x"\t"-10240"' in text
    assert '"min_bounds_y"\t"10240"' in text
    assert '"max_bounds_x"\t"10240"' in text
    assert '"max_bounds_y"\t"-10240"' in text


def test_overview_is_north_up_and_written_without_row_flip(tmp_path: Path) -> None:
    # A field that is high only in the north half: the top rows of the image are bright, and the first
    # rows stored in the VTF are the same top rows (official overviews store north first, D-133).
    values = np.zeros((17, 33))
    values[9:, :] = 100.0  # rows >= 9 are y > 0 (row 0 = south)
    field = HeightField(values, 2048.0, 2048.0)
    image = render_overview_image(field, None, (), size_px=1024)
    pixels = np.array(image)
    assert pixels[10, 512, 0] > 200 and pixels[1010, 512, 0] < 50
    target = write_vtf_72(image, tmp_path / "north.vtf")
    stored = np.frombuffer(target.read_bytes()[80:], dtype=np.uint8).reshape(1024, 1024, 3)
    assert stored[10, 512, 0] > 200 and stored[1010, 512, 0] < 50


def test_write_overview_assets_writes_the_three_files(tmp_path: Path) -> None:
    from core import generate_terrain, load_project
    from source.minimap_overview import write_overview_assets

    state = load_project("examples/canyon_paths.project.json")
    paths = write_overview_assets(state, generate_terrain(state).heightfield, "tg_overview_test", tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in paths] == [
        "materials/maps/tg_overview_test.vtf", "materials/maps/tg_overview_test.vmt", "resource/maps/tg_overview_test.txt",
    ]
    assert paths[0].stat().st_size == 80 + 1024 * 1024 * 3
    assert '"min_bounds_y"\t"14336"' in paths[2].read_text(encoding="utf-8")  # 28672 x 20480 map -> square side 28672


def test_appearance_overview_preserves_aspect_and_north_up_in_vtf(tmp_path: Path) -> None:
    from core import generate_terrain, load_project
    from source.minimap_overview import OVERVIEW_PADDING_RGB, render_appearance_overview_image, write_overview_assets

    # North half green, south half sandy yellow on a 28672 x 20480 rectangular map.
    rgb = np.zeros((160, 224, 3), dtype=np.uint8)
    rgb[:80, :, :] = (40, 180, 60)
    rgb[80:, :, :] = (210, 170, 70)
    img = render_appearance_overview_image(rgb, 28672.0, 20480.0, size_px=1024)
    arr = np.array(img)
    assert arr.shape == (1024, 1024, 3)
    # Top/bottom letterbox bars outside the rectangular map have padding color.
    assert tuple(arr[10, 512].tolist()) == OVERVIEW_PADDING_RGB
    assert tuple(arr[1010, 512].tolist()) == OVERVIEW_PADDING_RGB
    # North interior is green, south interior is sandy yellow (north-up).
    assert arr[300, 512, 1] > arr[300, 512, 0] + 80
    assert arr[700, 512, 0] > arr[700, 512, 2] + 80

    state = load_project("examples/canyon_paths.project.json")
    field = generate_terrain(state, grid_width=33, grid_height=33).heightfield
    vtf, vmt, txt = write_overview_assets(state, field, "emp_textured_test", tmp_path, appearance_rgb=rgb)
    assert vtf.is_file() and vmt.is_file() and txt.is_file()
    stored_bgr = np.frombuffer(vtf.read_bytes()[80:], dtype=np.uint8).reshape(1024, 1024, 3)
    # BGR888: green channel is index 1, red is index 2.
    assert int(stored_bgr[300, 512, 1]) > int(stored_bgr[300, 512, 2]) + 80


def test_deploy_client_map_bundle_copies_bsp_and_minimap_to_empires_folders(tmp_path: Path) -> None:
    from source.minimap_overview import deploy_client_map_bundle, sanitize_map_name

    assert sanitize_map_name("My.Map-01!") == "my_map_01"
    work = tmp_path / "work"
    game = tmp_path / "Empires" / "empires"
    work.mkdir(parents=True)
    game.mkdir(parents=True)
    bsp = work / "my_map_compile_starter.bsp"
    bsp.write_bytes(b"BSPDATA")
    (work / "materials" / "maps").mkdir(parents=True)
    (work / "resource" / "maps").mkdir(parents=True)
    (work / "materials" / "maps" / "my_map.vtf").write_bytes(b"VTFDATA")
    (work / "materials" / "maps" / "my_map.vmt").write_text('"UnlitGeneric" {}', encoding="utf-8")
    (work / "resource" / "maps" / "my_map.txt").write_text('"my_map" {}', encoding="utf-8")

    deployed = deploy_client_map_bundle(bsp, game, "my_map", overview_source_root=work)
    assert deployed.bsp_path == game / "maps" / "my_map.bsp"
    assert deployed.bsp_path.read_bytes() == b"BSPDATA"
    assert deployed.local_bsp_path == work / "maps" / "my_map.bsp"
    assert deployed.local_bsp_path.read_bytes() == b"BSPDATA"
    assert deployed.local_res_path == work / "maps" / "my_map.res"
    assert deployed.local_res_path.is_file()
    assert deployed.res_path == game / "maps" / "my_map.res"
    assert deployed.vtf_path == game / "materials" / "maps" / "my_map.vtf"
    assert deployed.vmt_path == game / "materials" / "maps" / "my_map.vmt"
    assert deployed.txt_path == game / "resource" / "maps" / "my_map.txt"
    assert all(p.is_file() for p in deployed.all_paths)

    from source.minimap_overview import overview_root_for_vmf
    (game / "gameinfo.txt").write_text("gameinfo\n", encoding="utf-8")
    custom_addon = game / "custom" / "my_addon"
    assert overview_root_for_vmf(custom_addon / "maps" / "my_map.vmf", game) == custom_addon
    res_text = deployed.res_path.read_text(encoding="utf-8")
    assert res_text == (
        '"Resources"\n'
        "{\n"
        '\t"maps/my_map.bsp" "file"\n'
        '\t"maps/my_map.res" "file"\n'
        '\t"materials/maps/my_map.vmt" "file"\n'
        '\t"materials/maps/my_map.vtf" "file"\n'
        '\t"resource/maps/my_map.txt" "file"\n'
        "}\n"
    )


def test_map_res_text_normalizes_paths_and_deduplicates() -> None:
    from source.minimap_overview import map_res_text

    text = map_res_text(
        "Emp.My-Map!",
        extra_files=(r"materials\maps\emp_my_map.vmt", "maps/emp_my_map.nav"),
    )
    assert text == (
        '"Resources"\n'
        "{\n"
        '\t"maps/emp_my_map.bsp" "file"\n'
        '\t"maps/emp_my_map.res" "file"\n'
        '\t"materials/maps/emp_my_map.vmt" "file"\n'
        '\t"materials/maps/emp_my_map.vtf" "file"\n'
        '\t"resource/maps/emp_my_map.txt" "file"\n'
        '\t"maps/emp_my_map.nav" "file"\n'
        "}\n"
    )


def test_vtf_72_flags_match_official_empires_overviews(tmp_path: Path) -> None:
    from source.minimap_overview import VTF_OVERVIEW_FLAGS

    field = field_from_function()
    image = render_overview_image(field, None, (), size_px=64)
    target = write_vtf_72(image, tmp_path / "flags.vtf")
    data = target.read_bytes()
    (flags,) = struct.unpack_from("<I", data, 20)
    assert flags == VTF_OVERVIEW_FLAGS == 0x030C
    # Opaque BGR888 overview must NOT set TEXTUREFLAGS_EIGHTBITALPHA (0x2000).
    assert (flags & 0x2000) == 0
    # Must clamp S/T and disable mipmaps/LOD like official Empires overviews.
    assert (flags & 0x000C) == 0x000C
    assert (flags & 0x0300) == 0x0300


def test_overview_sector_size_and_root_helpers(tmp_path: Path) -> None:
    from source.minimap_overview import overview_root_for_vmf, overview_sector_size_px

    assert overview_sector_size_px(16384.0, 16384.0) == 256
    assert overview_sector_size_px(20480.0, 16384.0) == 256
    assert overview_sector_size_px(22528.0, 16384.0) == 205
    assert overview_sector_size_px(28672.0, 20480.0) == 205
    assert '"sector_width"\t"205"' in overview_txt_text("emp_big", 28672.0, 20480.0)
    assert '"sector_width"\t"256"' in overview_txt_text("emp_med", 16384.0, 16384.0)

    empires = tmp_path / "Empires" / "empires"
    maps_dir = empires / "maps"
    maps_dir.mkdir(parents=True)
    (empires / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    assert overview_root_for_vmf(maps_dir / "my_map.vmf") == empires
    standalone = tmp_path / "work" / "my_map.vmf"
    standalone.parent.mkdir(parents=True)
    assert overview_root_for_vmf(standalone) == standalone.parent


def test_tactical_overview_renders_water_resources_and_is_deterministic() -> None:
    from dataclasses import replace
    from core import TerrainStyle, generate_terrain, load_project
    from source.minimap_overview import render_tactical_overview_image, world_to_pixel

    base = load_project("examples/canyon_paths.project.json")
    coast_state = replace(base, terrain_settings=replace(base.terrain_settings, style=TerrainStyle.COAST))
    coast_terrain = generate_terrain(coast_state, grid_width=65, grid_height=65)

    img_a = render_tactical_overview_image(coast_state, coast_terrain.heightfield, terrain=coast_terrain, size_px=512)
    img_b = render_tactical_overview_image(coast_state, coast_terrain.heightfield, terrain=coast_terrain, size_px=512)
    assert img_a.tobytes() == img_b.tobytes()
    arr = np.asarray(img_a)
    assert arr.shape == (512, 512, 3)

    # Southern ocean on Coast renders clearly blue (B > R).
    ocean_patch = arr[400:430, 200:310].mean(axis=(0, 1))
    assert ocean_patch[2] > ocean_patch[0] + 25.0

    # Resource node rings paint warm gold pixels around each resource coordinate.
    res = coast_state.resources[0]
    rx, ry = world_to_pixel(coast_terrain.heightfield, res.x, res.y, 512)
    ix, iy = int(round(rx)), int(round(ry))
    ring_patch = arr[max(0, iy - 6) : iy + 7, max(0, ix - 6) : ix + 7]
    gold_pixels = (ring_patch[..., 0] > 160) & (ring_patch[..., 1] > 130) & (ring_patch[..., 2] < 130)
    assert int(gold_pixels.sum()) >= 4


@pytest.mark.parametrize(("width", "height", "last"), ((28672.0, 20480.0, 5), (22528.0, 16384.0, 5), (16384.0, 12288.0, 4)))
def test_sector_grid_matches_the_exported_descriptor_and_counts_rows_from_the_south(width, height, last) -> None:
    from source.minimap_overview import overview_sector_grid, overview_txt_text

    grid = overview_sector_grid(width, height)
    values = dict(re.findall(r'"(\w+)"\s+"(-?\d+)"', overview_txt_text("emp_x", width, height)))
    side = int(values["max_bounds_x"]) - int(values["min_bounds_x"])
    assert (grid.left_hu, grid.top_hu) == (int(values["min_bounds_x"]), int(values["min_bounds_y"]))
    assert grid.step_hu == pytest.approx(side * int(values["sector_width"]) / 1024)
    east = "ABCDE"[last - 1]
    x, y = width / 2.0 - 1.0, height / 2.0 - 1.0
    assert grid.code_at(x, y) == f"{east}{last}"
    assert grid.code_at(-x, y) == f"A{last}"
    assert grid.code_at(-x, -y) == "A1"
    assert grid.code_at(x, -y) == f"{east}1"


def test_export_minimap_image_writes_colored_png_and_tga(tmp_path: Path) -> None:
    from PIL import Image

    from core import generate_terrain, load_project
    from source.minimap_overview import export_minimap_image, render_minimap_overview_image

    state = load_project("examples/canyon_paths.project.json")
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    expected = np.asarray(
        render_minimap_overview_image(state, terrain.heightfield, terrain=terrain),
        dtype=np.uint8,
    )

    png_path = export_minimap_image(state, terrain.heightfield, tmp_path / "overview.png", terrain=terrain)
    tga_path = export_minimap_image(state, terrain.heightfield, tmp_path / "overview.tga", terrain=terrain)
    assert png_path.is_file() and png_path.suffix == ".png"
    assert tga_path.is_file() and tga_path.suffix == ".tga"

    with Image.open(png_path) as img_png:
        png_arr = np.asarray(img_png.convert("RGB"), dtype=np.uint8)
    with Image.open(tga_path) as img_tga:
        tga_arr = np.asarray(img_tga.convert("RGB"), dtype=np.uint8)
    assert png_arr.shape == (1024, 1024, 3)
    assert tga_arr.shape == (1024, 1024, 3)
    assert np.array_equal(png_arr, expected)
    assert np.array_equal(tga_arr, expected)
    # Must be genuinely colored (not the legacy grayscale route mask).
    chroma = np.max(png_arr, axis=2) - np.min(png_arr, axis=2)
    assert int((chroma >= 12).sum()) > 10_000


def test_main_window_export_minimap_uses_colored_overview_renderer(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image
    from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

    from core import generate_terrain, load_project
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController

    QApplication.instance() or QApplication([])
    state = load_project("examples/canyon_paths.project.json")
    terrain = generate_terrain(state, grid_width=65, grid_height=65)
    win = MainWindow(ProjectController(state), settings=None, game_dir=tmp_path)
    try:
        win.controller.replace_terrain(terrain)
        out_png = tmp_path / "exported_minimap.png"
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            staticmethod(lambda *args, **kwargs: (str(out_png), "PNG image (*.png)")),
        )
        monkeypatch.setattr(
            QMessageBox,
            "critical",
            staticmethod(lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError(f"Unexpected error dialog: {args}"))),
        )
        win._export_minimap()
        win.wait_for_pending_io()
        assert out_png.is_file()
        assert win.session.artifacts.minimap_path == out_png
        with Image.open(out_png) as img_out:
            arr = np.asarray(img_out.convert("RGB"), dtype=np.uint8)
        assert arr.shape == (1024, 1024, 3)
        chroma = np.max(arr, axis=2) - np.min(arr, axis=2)
        assert int((chroma >= 12).sum()) > 10_000
    finally:
        win._shutdown_background_workers()
        win.deleteLater()


@pytest.mark.parametrize(
    ("width_hu", "height_hu", "grid_count", "sector_1024"),
    (
        (24576.0, 24576.0, 5, 205),
        (16384.0, 16384.0, 4, 256),
    ),
)
def test_tactical_overview_2048_scales_sector_labels_across_full_canvas(
    width_hu: float,
    height_hu: float,
    grid_count: int,
    sector_1024: int,
) -> None:
    """2048x2048 minimap sector labels must span the full canvas rather than clustering in top-left 1024x1024."""

    from core import ProjectState, TerrainSettings, TerrainStyle
    from source.minimap_overview import OVERVIEW_SIZE_PX, render_tactical_overview_image

    size_px = 2048
    state = ProjectState(
        map_name="emp_sector_scale_test",
        map_width_hu=width_hu,
        map_height_hu=height_hu,
        seed=17,
        terrain_settings=TerrainSettings(style=TerrainStyle.CANYON),
    )
    field = field_from_function(width=width_hu, height=height_hu, grid_width=33, grid_height=33)

    with_hud = np.asarray(
        render_tactical_overview_image(state, field, size_px=size_px, include_overlays=True),
        dtype=np.int16,
    )
    without_hud = np.asarray(
        render_tactical_overview_image(state, field, size_px=size_px, include_overlays=False),
        dtype=np.int16,
    )
    diff = np.max(np.abs(with_hud - without_hud), axis=2)

    scale = float(size_px) / float(OVERVIEW_SIZE_PX)
    inset = max(6, int(round(size_px * 0.010)))
    last_scaled = int(round((grid_count - 1) * sector_1024 * scale)) + inset
    last_unscaled = int(round((grid_count - 1) * sector_1024)) + inset

    # All four corner sector labels (A5/A4, E5/D4, A1, E1/D1) must draw in their true 2048px quadrants.
    for cx, cy in (
        (inset, inset),
        (last_scaled, inset),
        (inset, last_scaled),
        (last_scaled, last_scaled),
    ):
        patch = diff[cy : min(size_px, cy + 72), cx : min(size_px, cx + 96)]
        assert int((patch > 25).sum()) >= 20, f"Expected sector label at ({cx}, {cy}) for {grid_count}x{grid_count}"

    # The buggy unscaled 1024px bottom-right label position (near image center) must remain completely clean.
    center_bug_patch = diff[last_unscaled : last_unscaled + 72, last_unscaled : last_unscaled + 96]
    assert int((center_bug_patch > 10).sum()) == 0

