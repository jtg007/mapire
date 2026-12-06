"""Unit tests for automatic env_cubemap placement, procedural fallback VTFs, and DX9 cubemap_builder."""

from __future__ import annotations

from dataclasses import replace
import io
from pathlib import Path
import struct
from threading import Event
import zipfile

import pytest

from core import (
    Base,
    Faction,
    GridSampling,
    Junction,
    Point2D,
    ProjectState,
    Resource,
    Route,
    RouteType,
    TerrainSettings,
    TerrainStyle,
    generate_terrain,
    load_project,
)
from source.compiler.cubemap_builder import (
    CubemapBuildMode,
    TEMP_SCRIPT_PREFIX,
    plan_cubemap_build,
    run_cubemap_build,
)
from source.compiler.pakfile import build_pakfile
from source.compiler.process_runner import ProcessOutcome
from source.cubemaps import (
    DEFAULT_CUBEMAP_HEIGHT_OFFSET_HU,
    MAX_AUTO_CUBEMAPS,
    MIN_AUTO_CUBEMAPS,
    build_auto_cubemaps_bundle,
    build_cubemap_entities,
    build_cubemap_fallback_assets,
    inject_fallback_cubemaps_into_bsp,
    inspect_bsp_packed_cubemaps,
    plan_auto_cubemaps,
    read_bsp_cubemap_origins,
    stage_fallback_cubemaps,
)
from source.vmf.ids import DeterministicIdAllocator
from source.water_cubemap import (
    build_cubemap_pakfile_entries,
    fallback_cubemap_texture_name,
    generate_fallback_cubemap_vtf_bytes,
    generate_water_cubemap_vtf_bytes,
)

_BSP_HEADER_SIZE = 8 + 64 * 16 + 4
_LUMP_PAKFILE = 40
_LUMP_CUBEMAPS = 42


def _make_synthetic_bsp(
    path: Path,
    *,
    cubemap_origins: tuple[tuple[int, int, int], ...] = (),
    pak_entries: dict[str, bytes] | None = None,
) -> Path:
    """Create a minimal valid Source VBSP v20 file with LUMP_CUBEMAPS and optional LUMP_PAKFILE."""

    lumps: list[tuple[int, int, int, int]] = [(0, 0, 0, 0)] * 64
    chunks: list[bytes] = []
    cursor = _BSP_HEADER_SIZE

    if cubemap_origins:
        cube_bytes = b"".join(struct.pack("<3ii", ox, oy, oz, 0) for ox, oy, oz in cubemap_origins)
        lumps[_LUMP_CUBEMAPS] = (cursor, len(cube_bytes), 0, 0)
        chunks.append(cube_bytes)
        cursor += len(cube_bytes)

    if pak_entries is not None:
        pad = (-cursor) % 4
        if pad:
            chunks.append(b"\x00" * pad)
            cursor += pad
        pak_bytes = build_pakfile(pak_entries)
        lumps[_LUMP_PAKFILE] = (cursor, len(pak_bytes), 0, 0)
        chunks.append(pak_bytes)
        cursor += len(pak_bytes)

    header = bytearray(_BSP_HEADER_SIZE)
    struct.pack_into("<4si", header, 0, b"VBSP", 20)
    for idx, (offset, length, ver, fourcc) in enumerate(lumps):
        struct.pack_into("<iiii", header, 8 + idx * 16, offset, length, ver, fourcc)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(header) + b"".join(chunks))
    return path


def _make_sample_state(
    *,
    width_hu: float = 16384.0,
    height_hu: float = 16384.0,
    style: TerrainStyle = TerrainStyle.CANYON,
    auto_cubemaps_enabled: bool = True,
) -> tuple[ProjectState, object]:
    hx = width_hu * 0.34
    hy = height_hu * 0.25
    state = ProjectState(
        map_name="emp_cubemap_test",
        map_width_hu=width_hu,
        map_height_hu=height_hu,
        seed=42,
        be_base=Base(Faction.BE, -hx, 0.0),
        nf_base=Base(Faction.NF, hx, 0.0),
        junctions=(
            Junction("j_center", 0.0, 0.0, radius=640.0),
            Junction("j_north", 0.0, hy, radius=512.0),
        ),
        resources=(
            Resource("res_west", -hx * 0.5, hy),
            Resource("res_east", hx * 0.5, -hy),
            Resource("res_north", 0.0, hy * 1.1),
            Resource("res_south", 0.0, -hy * 1.1),
        ),
        routes=(
            Route(
                "main_mid",
                RouteType.MAIN,
                (Point2D(-hx, 0.0), Point2D(0.0, 0.0), Point2D(hx, 0.0)),
                640.0,
            ),
            Route(
                "flank_north",
                RouteType.SIDE,
                (Point2D(-hx, 0.0), Point2D(0.0, hy), Point2D(hx, 0.0)),
                512.0,
            ),
        ),
        terrain_settings=TerrainSettings(style=style, terrain_height_hu=256.0),
        auto_cubemaps_enabled=auto_cubemaps_enabled,
    )
    terrain = generate_terrain(state, sampling=GridSampling(33, 33))
    return replace(state, terrain_result=terrain), terrain


def _make_fake_game_dir(
    root: Path,
    map_name: str = "emp_test",
    *,
    create_hl2_exe: bool = True,
    cubemap_origins: tuple[tuple[int, int, int], ...] = ((0, 0, 128), (512, 0, 128)),
) -> tuple[Path, Path]:
    empires_root = root / "Empires"
    game_dir = empires_root / "empires"
    game_dir.mkdir(parents=True)
    (game_dir / "gameinfo.txt").write_text('"GameInfo"\n{\n\tgame "Empires"\n}\n', encoding="utf-8")
    if create_hl2_exe:
        (empires_root / "hl2.exe").write_bytes(b"MZstub")
    bsp_path = _make_synthetic_bsp(
        game_dir / "maps" / f"{map_name}.bsp",
        cubemap_origins=cubemap_origins,
    )
    return game_dir, bsp_path


# --------------------------------------------------------------------------- fallback VTF helpers


def test_fallback_cubemap_vtf_is_valid_glare_free_seven_face_dxt1() -> None:
    name = fallback_cubemap_texture_name("174 202 230")
    assert name == "terrain_generator/sky_cubemap_aecae6"
    name_ground = fallback_cubemap_texture_name("174 202 230", ground_color="96 88 74")
    assert name_ground == "terrain_generator/sky_cubemap_aecae6_60584a"

    vtf = generate_fallback_cubemap_vtf_bytes(174, 202, 230)
    assert vtf[:4] == b"VTF\x00"
    ver_maj, ver_min, header_size, width, height, flags = struct.unpack_from("<IIIHHI", vtf, 4)
    assert (ver_maj, ver_min) == (7, 2)
    assert width == 32 and height == 32
    assert (flags & 0x4000) != 0  # TEXTUREFLAGS_ENVMAP
    assert len(vtf) == header_size + 7 * 696

    # Reflectivity stays attenuated (< 0.90) to avoid DX9 HDR glare.
    rx, ry, rz = struct.unpack_from("<3f", vtf, 32)
    assert 0.0 < max(rx, ry, rz) <= 0.90

    # Existing water cubemap remains deterministic and distinct from earthy general fallback.
    water_vtf = generate_water_cubemap_vtf_bytes(174, 202, 230)
    assert len(water_vtf) == len(vtf)
    assert water_vtf != vtf

    entries = build_cubemap_pakfile_entries("Emp Test", [(0, 0, 128), (-256, 512, 96)], fog_color="174 202 230")
    assert set(entries) == {
        "materials/maps/emp_test/cubemapdefault.vtf",
        "materials/maps/emp_test/cubemapdefault.hdr.vtf",
        "materials/maps/emp_test/c0_0_128.vtf",
        "materials/maps/emp_test/c0_0_128.hdr.vtf",
        "materials/maps/emp_test/c-256_512_96.vtf",
        "materials/maps/emp_test/c-256_512_96.hdr.vtf",
    }
    assert all(payload == vtf for payload in entries.values())


# --------------------------------------------------------------------------- env_cubemap planning & entities


def test_plan_auto_cubemaps_is_deterministic_respects_budget_and_applies_z_offset() -> None:
    state, terrain = _make_sample_state(width_hu=16384.0, height_hu=16384.0)
    field = terrain.heightfield

    plan_a = plan_auto_cubemaps(state, field, z_offset_hu=0.0)
    plan_b = plan_auto_cubemaps(state, field, z_offset_hu=0.0)
    assert plan_a == plan_b
    assert plan_a.enabled
    assert MIN_AUTO_CUBEMAPS <= plan_a.count <= MAX_AUTO_CUBEMAPS

    labels = {item.label for item in plan_a.placements}
    assert "be_base" in labels and "nf_base" in labels
    categories = {item.category for item in plan_a.placements}
    assert "base" in categories and "corridor" in categories

    # Bases are placed safely above ground (+96 HU).
    be = next(item for item in plan_a.placements if item.label == "be_base")
    be_ground = field.sample_world(float(be.x), float(be.y))
    assert be.z == int(round(be_ground + DEFAULT_CUBEMAP_HEIGHT_OFFSET_HU))

    # Non-base placements respect minimum deduplication spacing.
    for i, a in enumerate(plan_a.placements):
        for b in plan_a.placements[i + 1 :]:
            dist = ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5
            if a.category == "base" and b.category == "base":
                assert dist >= 128.0
            elif a.category != "landmark" and b.category != "landmark":
                assert dist >= plan_a.min_spacing_hu - 1.0

    # z_offset_hu shifts every single cubemap Z cleanly by exact +1024 HU.
    shifted = plan_auto_cubemaps(state, field, z_offset_hu=1024.0)
    assert shifted.count == plan_a.count
    for base_p, shift_p in zip(plan_a.placements, shifted.placements, strict=True):
        assert (shift_p.x, shift_p.y) == (base_p.x, base_p.y)
        assert shift_p.z == base_p.z + 1024

    # Entity builder produces valid env_cubemap VMF entities with deterministic IDs.
    ids = DeterministicIdAllocator(first_id=900)
    entities = build_cubemap_entities(shifted, ids=ids, visgroup_id=6)
    assert len(entities) == shifted.count
    assert [e.entity_id for e in entities] == list(range(900, 900 + shifted.count))
    for entity, placement in zip(entities, shifted.placements, strict=True):
        assert entity.classname == "env_cubemap"
        assert entity.visgroup_id == 6
        props = dict(entity.properties)
        assert props["origin"] == placement.origin_str
        assert props["cubemapsize"] == "0"


def test_plan_auto_cubemaps_places_water_probes_above_water_and_respects_disabled_flag() -> None:
    project = Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json"
    base_state = load_project(project)
    coast_state = replace(
        base_state,
        terrain_settings=replace(base_state.terrain_settings, style=TerrainStyle.COAST),
        auto_cubemaps_enabled=True,
    )
    coast_terrain = generate_terrain(coast_state, sampling=GridSampling(49, 49))
    assert coast_terrain.water_level_hu is not None

    plan = plan_auto_cubemaps(
        coast_state,
        coast_terrain.heightfield,
        z_offset_hu=512.0,
        water_level_hu=coast_terrain.water_level_hu,
        cubemap_size=7,
    )
    water_probes = [p for p in plan.placements if p.category == "water"]
    assert len(water_probes) >= 2
    min_water_z = int(round(float(coast_terrain.water_level_hu) + DEFAULT_CUBEMAP_HEIGHT_OFFSET_HU + 512.0))
    for probe in water_probes:
        assert probe.z >= min_water_z
        assert probe.cubemap_size == 7

    # Respects ProjectState.auto_cubemaps_enabled == False.
    disabled_state = replace(coast_state, auto_cubemaps_enabled=False)
    ids = DeterministicIdAllocator(first_id=100)
    bundle = build_auto_cubemaps_bundle(
        disabled_state,
        coast_terrain.heightfield,
        ids=ids,
        map_name="emp_coast_test",
        z_offset_hu=512.0,
        water_level_hu=coast_terrain.water_level_hu,
    )
    assert not bundle.plan.enabled
    assert bundle.entities == ()
    assert bundle.fallback is None


def test_cubemap_bundle_bsp_injection_preserves_baked_cubemaps_and_staging(tmp_path: Path) -> None:
    state, terrain = _make_sample_state(width_hu=8192.0, height_hu=8192.0)
    ids = DeterministicIdAllocator(first_id=1)
    bundle = build_auto_cubemaps_bundle(
        state,
        terrain.heightfield,
        ids=ids,
        map_name="emp_bundle_map",
        fog_color="160 190 215",
        z_offset_hu=1024.0,
        visgroup_id=6,
    )
    assert bundle.fallback is not None
    assert len(bundle.entities) == bundle.plan.count
    assert f"materials/maps/emp_bundle_map/{bundle.plan.placements[0].sample_stem}.hdr.vtf" in bundle.fallback.pakfile_entries

    # Loose staging writes all fallback VTF files atomically.
    staged = stage_fallback_cubemaps(tmp_path / "stage", bundle.fallback)
    assert len(staged) == len(bundle.fallback.pakfile_entries)
    assert all(p.is_file() for p in staged)

    # Synthetic BSP with 2 LUMP_CUBEMAPS origins and 1 pre-existing real baked HDR cubemap.
    origins = ((0, 0, 1120), (1024, -512, 1120))
    real_baked_bytes = b"VTF\x00REAL_BAKED_CUBEMAP_PAYLOAD"
    bsp_path = _make_synthetic_bsp(
        tmp_path / "emp_bundle_map.bsp",
        cubemap_origins=origins,
        pak_entries={"materials/maps/emp_bundle_map/c0_0_1120.hdr.vtf": real_baked_bytes},
    )
    assert read_bsp_cubemap_origins(bsp_path) == origins

    added = inject_fallback_cubemaps_into_bsp(
        bsp_path,
        map_name="emp_bundle_map",
        fog_color="160 190 215",
        overwrite_existing=False,
    )
    # 2 origins * 2 (HDR+LDR) + 2 default = 6 total, minus 1 already baked = 5 added.
    assert len(added) == 5
    assert "materials/maps/emp_bundle_map/c0_0_1120.hdr.vtf" not in added

    hdr_entries, ldr_entries = inspect_bsp_packed_cubemaps(bsp_path, map_name="emp_bundle_map")
    assert len(hdr_entries) == 3
    assert len(ldr_entries) == 3

    # Verify the existing baked cubemap was NOT overwritten.
    raw = bsp_path.read_bytes()
    pak_ofs, pak_len, _, _ = struct.unpack_from("<iiii", raw, 8 + _LUMP_PAKFILE * 16)
    with zipfile.ZipFile(io.BytesIO(raw[pak_ofs : pak_ofs + pak_len])) as archive:
        assert archive.read("materials/maps/emp_bundle_map/c0_0_1120.hdr.vtf") == real_baked_bytes

    # Second injection is a no-op.
    assert inject_fallback_cubemaps_into_bsp(bsp_path, map_name="emp_bundle_map", fog_color="160 190 215") == ()


# --------------------------------------------------------------------------- cubemap_builder (Windows & Linux)


def test_plan_cubemap_build_windows_direct_and_steam_fallback(tmp_path: Path) -> None:
    game_dir, bsp_path = _make_fake_game_dir(tmp_path / "win", "emp_arena", create_hl2_exe=True)
    plan = plan_cubemap_build(
        game_dir,
        "emp_arena",
        host_platform="Windows",
        steam_executable="",
    )
    assert plan.available
    assert plan.mode is CubemapBuildMode.WINDOWS_DIRECT
    assert plan.bsp_path == bsp_path
    assert plan.bsp_cubemap_count == 2
    assert len(plan.passes) == 2
    assert [p.label for p in plan.passes] == ["hdr", "ldr"]
    assert [p.hdr_level for p in plan.passes] == [2, 0]

    hdr_pass, ldr_pass = plan.passes
    assert "-novid" in hdr_pass.command and "-sw" in hdr_pass.command
    assert "+mat_specular" in hdr_pass.command and "+mat_hdr_level" in hdr_pass.command
    assert "+exec" in hdr_pass.command and hdr_pass.script_stem in hdr_pass.command
    assert "mat_hdr_level 2\n" in hdr_pass.script_content
    assert "map emp_arena\n" in hdr_pass.script_content
    assert "buildcubemaps\n" in hdr_pass.script_content
    assert hdr_pass.script_content.endswith("quit\n")
    assert "mat_hdr_level 0\n" in ldr_pass.script_content
    assert dict(hdr_pass.env_overrides)["SteamAppId"] == "17740"

    # Windows fallback to steam.exe when hl2.exe is absent.
    game_no_hl2, _ = _make_fake_game_dir(tmp_path / "win_steam", "emp_arena", create_hl2_exe=False)
    fake_steam = tmp_path / "steam.exe"
    fake_steam.write_bytes(b"MZ")
    steam_plan = plan_cubemap_build(
        game_no_hl2,
        "emp_arena",
        host_platform="Windows",
        steam_executable=fake_steam,
    )
    assert steam_plan.available
    assert steam_plan.mode is CubemapBuildMode.STEAM_CLI
    assert "-applaunch" in steam_plan.passes[0].command
    assert steam_plan.warnings


def test_plan_cubemap_build_linux_proton_wine_display_and_gamescope(tmp_path: Path) -> None:
    game_dir, _ = _make_fake_game_dir(tmp_path / "lin", "emp_coast", create_hl2_exe=True)
    fake_proton = tmp_path / "Proton 9" / "proton"
    fake_proton.parent.mkdir()
    fake_proton.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_wine = tmp_path / "wine"
    fake_wine.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_gamescope = tmp_path / "gamescope"
    fake_gamescope.write_text("#!/bin/sh\n", encoding="utf-8")

    # 1. No display & no gamescope -> graceful unavailable diagnostic explaining DX9 requirement.
    no_disp = plan_cubemap_build(
        game_dir,
        "emp_coast",
        host_platform="Linux",
        env={},
        proton_executable=fake_proton,
        gamescope_executable="",
    )
    assert not no_disp.available
    assert no_disp.diagnostic_code == "display_unavailable"
    assert "DX9" in (no_disp.diagnostic_message or "")

    # 2. No display WITH gamescope + Proton -> headless gamescope wrapping Proton.
    gs_plan = plan_cubemap_build(
        game_dir,
        "emp_coast",
        host_platform="Linux",
        env={},
        proton_executable=fake_proton,
        proton_compat_data_path=tmp_path / "compatdata" / "17740",
        steam_client_install_path=tmp_path / "steam",
        gamescope_executable=fake_gamescope,
    )
    assert gs_plan.available
    assert gs_plan.mode is CubemapBuildMode.PROTON
    assert gs_plan.uses_gamescope is True
    assert gs_plan.passes[0].command[0] == str(fake_gamescope)
    assert "proton" in " ".join(gs_plan.passes[0].command)
    env_map = dict(gs_plan.passes[0].env_overrides)
    assert env_map["STEAM_COMPAT_DATA_PATH"].endswith("17740")

    # 3. Active X11 DISPLAY with Wine (Proton explicitly disabled).
    wine_plan = plan_cubemap_build(
        game_dir,
        "emp_coast",
        host_platform="Linux",
        env={"DISPLAY": ":0"},
        proton_executable="",
        wine_executable=fake_wine,
        steam_executable="",
        include_ldr=False,
    )
    assert wine_plan.available
    assert wine_plan.mode is CubemapBuildMode.WINE
    assert wine_plan.uses_gamescope is False
    assert len(wine_plan.passes) == 1 and wine_plan.passes[0].label == "hdr"
    assert wine_plan.passes[0].command[0] == str(fake_wine)
    assert dict(wine_plan.passes[0].env_overrides)["WINEDLLOVERRIDES"] == "d3d9=b;mscoree,mshtml="


def test_plan_cubemap_build_validation_errors(tmp_path: Path) -> None:
    assert plan_cubemap_build(tmp_path, "Bad Name!").diagnostic_code == "invalid_map_name"
    assert plan_cubemap_build(tmp_path, "emp_ok", include_hdr=False, include_ldr=False).diagnostic_code == "no_passes_selected"
    assert plan_cubemap_build(tmp_path, "emp_ok").diagnostic_code == "game_dir_invalid"

    game_dir = tmp_path / "Empires" / "empires"
    game_dir.mkdir(parents=True)
    (game_dir / "gameinfo.txt").write_text("x", encoding="utf-8")
    assert plan_cubemap_build(game_dir, "emp_missing").diagnostic_code == "bsp_missing"

    bad_bsp = game_dir / "maps" / "emp_bad.bsp"
    bad_bsp.parent.mkdir(parents=True)
    bad_bsp.write_bytes(b"NOT_A_VALID_BSP_FILE_HEADER")
    assert plan_cubemap_build(game_dir, "emp_bad").diagnostic_code == "bsp_invalid_header"


def test_run_cubemap_build_dry_run_success_cleanup_timeout_and_cancel(tmp_path: Path) -> None:
    game_dir, bsp_path = _make_fake_game_dir(tmp_path / "run", "emp_bake", create_hl2_exe=True)
    plan = plan_cubemap_build(game_dir, "emp_bake", host_platform="Windows", steam_executable="")
    assert plan.available

    # 1. Dry-run touches no cfg files and spawns no runner.
    called = False

    def _should_not_run(*args, **kwargs):
        nonlocal called
        called = True
        return ProcessOutcome(0, "", "")

    dry = run_cubemap_build(plan, dry_run=True, process_runner=_should_not_run)
    assert dry.success and dry.dry_run and not called
    assert not (game_dir / "cfg").exists()

    # 2. Full two-pass run writes temp scripts before each pass, cleans them up, and counts baked cubemaps.
    seen_scripts: list[tuple[str, str]] = []

    def _mock_success_runner(command, *, cwd, env, timeout_seconds, cancel_event):
        exec_idx = list(command).index("+exec")
        stem = command[exec_idx + 1]
        script = game_dir / "cfg" / f"{stem}.cfg"
        assert script.is_file()
        seen_scripts.append((stem, script.read_text(encoding="utf-8")))
        if stem.endswith("_ldr"):
            # Simulate Empires writing baked HDR + LDR cubemaps into the BSP pakfile.
            inject_fallback_cubemaps_into_bsp(bsp_path, map_name="emp_bake", fog_color="180 200 220")
        return ProcessOutcome(0, "BuildCubemaps done", "")

    res = run_cubemap_build(plan, process_runner=_mock_success_runner)
    assert res.success
    assert res.scripts_cleaned
    assert len(res.pass_results) == 2
    assert len(seen_scripts) == 2
    assert seen_scripts[0][0].startswith(TEMP_SCRIPT_PREFIX) and seen_scripts[0][0].endswith("_hdr")
    assert seen_scripts[1][0].endswith("_ldr")
    assert res.hdr_cubemaps_packed == 3  # 2 origins + cubemapdefault
    assert res.ldr_cubemaps_packed == 3
    assert not list((game_dir / "cfg").glob(f"{TEMP_SCRIPT_PREFIX}*.cfg"))
    assert res.to_dict()["success"] is True

    # 3. Timeout cleans up temp script and stops before LDR pass.
    def _mock_timeout_runner(command, *, cwd, env, timeout_seconds, cancel_event):
        return ProcessOutcome(None, "", "hung", timed_out=True)

    timed = run_cubemap_build(plan, process_runner=_mock_timeout_runner)
    assert not timed.success and timed.timed_out
    assert timed.diagnostic_code == "cubemap_build_timeout"
    assert len(timed.pass_results) == 1
    assert timed.scripts_cleaned
    assert not list((game_dir / "cfg").glob(f"{TEMP_SCRIPT_PREFIX}*.cfg"))

    # 4. Pre-cancelled event aborts cleanly with zero passes run.
    cancel = Event()
    cancel.set()
    cancelled = run_cubemap_build(plan, cancel_event=cancel, process_runner=_should_not_run)
    assert not cancelled.success and cancelled.cancelled
    assert cancelled.diagnostic_code == "cubemap_build_cancelled"
    assert not called

    # 5. Launch OSError cleans up temp script and returns structured failure.
    def _mock_oserror_runner(command, *, cwd, env, timeout_seconds, cancel_event):
        raise OSError("missing binary")

    errored = run_cubemap_build(plan, process_runner=_mock_oserror_runner)
    assert not errored.success
    assert errored.diagnostic_code == "cubemap_build_launch_failed"
    assert errored.scripts_cleaned
    assert not list((game_dir / "cfg").glob(f"{TEMP_SCRIPT_PREFIX}*.cfg"))

    # 6. Non-zero exit code returns structured failure and cleans temp script.
    def _mock_nonzero_runner(command, *, cwd, env, timeout_seconds, cancel_event):
        return ProcessOutcome(1, "", "d3d9 init error")

    failed = run_cubemap_build(plan, process_runner=_mock_nonzero_runner)
    assert not failed.success
    assert failed.diagnostic_code == "cubemap_build_nonzero_exit"
    assert failed.scripts_cleaned


def test_plan_auto_cubemaps_scales_cleanly_across_small_large_and_sparse_maps() -> None:
    for dims in ((4096.0, 2048.0), (16384.0, 16384.0), (32000.0, 32000.0)):
        state, terrain = _make_sample_state(width_hu=dims[0], height_hu=dims[1])
        plan = plan_auto_cubemaps(state, terrain.heightfield)
        assert MIN_AUTO_CUBEMAPS <= plan.count <= MAX_AUTO_CUBEMAPS
        half_w, half_h = dims[0] / 2.0, dims[1] / 2.0
        for p in plan.placements:
            assert -half_w < p.x < half_w
            assert -half_h < p.y < half_h

    # Sparse map without routes, junctions, or resources still gets tidy balanced coverage.
    sparse = ProjectState(
        map_name="emp_sparse",
        map_width_hu=8192.0,
        map_height_hu=8192.0,
        seed=7,
        be_base=Base(Faction.BE, -2500.0, 0.0),
        nf_base=Base(Faction.NF, 2500.0, 0.0),
        terrain_settings=TerrainSettings(style=TerrainStyle.FLAT, terrain_height_hu=0.0),
    )
    sparse_terrain = generate_terrain(sparse, sampling=GridSampling(17, 17))
    sparse_plan = plan_auto_cubemaps(sparse, sparse_terrain.heightfield)
    assert MIN_AUTO_CUBEMAPS <= sparse_plan.count <= MAX_AUTO_CUBEMAPS
    fallback = build_cubemap_fallback_assets(sparse_plan, map_name="emp_sparse", fog_color="190 210 230")
    assert len(fallback.pakfile_entries) == (sparse_plan.count + 1) * 2


def test_plan_cubemap_build_linux_native_steam_fallback_and_zero_cubemap_warning(tmp_path: Path) -> None:
    game_dir, _ = _make_fake_game_dir(
        tmp_path / "native",
        "emp_zero",
        create_hl2_exe=False,
        cubemap_origins=(),
    )
    hl2_sh = game_dir.parent / "hl2.sh"
    hl2_sh.write_text("#!/bin/sh\n", encoding="utf-8")

    native_plan = plan_cubemap_build(
        game_dir,
        "emp_zero",
        host_platform="Linux",
        env={"WAYLAND_DISPLAY": "wayland-0"},
        proton_executable="",
        wine_executable="",
        steam_executable="",
    )
    assert native_plan.available
    assert native_plan.mode is CubemapBuildMode.NATIVE_LINUX
    assert native_plan.bsp_cubemap_count == 0
    assert any("0 env_cubemap" in w for w in native_plan.warnings)

    # Without native binary, falls back to Linux steam CLI cleanly.
    hl2_sh.unlink()
    fake_steam = tmp_path / "steam"
    fake_steam.write_text("#!/bin/sh\n", encoding="utf-8")
    steam_plan = plan_cubemap_build(
        game_dir,
        "emp_zero",
        host_platform="Linux",
        env={"DISPLAY": ":1"},
        proton_executable="",
        wine_executable="",
        steam_executable=fake_steam,
    )
    assert steam_plan.available
    assert steam_plan.mode is CubemapBuildMode.STEAM_CLI
    assert "-applaunch" in steam_plan.passes[0].command

    # Without any launcher at all -> graceful empires_launcher_unavailable diagnostic.
    unavail = plan_cubemap_build(
        game_dir,
        "emp_zero",
        host_platform="Linux",
        env={"DISPLAY": ":1"},
        proton_executable="",
        wine_executable="",
        steam_executable="",
    )
    assert not unavail.available
    assert unavail.diagnostic_code == "empires_launcher_unavailable"
    res = run_cubemap_build(unavail)
    assert not res.success and res.diagnostic_code == "empires_launcher_unavailable"
