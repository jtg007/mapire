"""Overview assets: image content, VTF bytes, descriptor bounds."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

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
    assert '"min_bounds_y"\t"14336"' in paths[2].read_text()  # 28672 x 20480 map -> square side 28672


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
    assert deployed.vtf_path == game / "materials" / "maps" / "my_map.vtf"
    assert deployed.vmt_path == game / "materials" / "maps" / "my_map.vmt"
    assert deployed.txt_path == game / "resource" / "maps" / "my_map.txt"
    assert all(p.is_file() for p in deployed.all_paths)
