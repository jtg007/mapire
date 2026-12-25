"""Tests for VMF 4: Empires Map Setup/Minimap/Config, Prefab/Decal Catalog, Entity I/O & Balance/Symmetry."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import struct

import numpy as np
import pytest
from srctools import Output, VMF, Vec

from core.scene import (
    CAPTURE_POINT_TEMPLATES,
    EMPIRES_BUILDING_SPECS,
    EMPIRES_DECAL_PRESETS,
    EntityIoOverride,
    EntityOutputEntry,
    SPAWN_TARGET_PER_TEAM_32V32,
    VmfEmpiresOverviewSpec,
    VmfEmpiresParams,
    VmfMirrorAxis,
    VmfOverlayDocument,
    add_entity_output_to_overlay,
    apply_empires_overview_to_overlay,
    apply_empires_params_to_overlay,
    audit_vmf_spawns_and_balance,
    auto_detect_mirror_axis,
    build_unstick_spawns_overlay,
    build_vmf_io_graph,
    compute_auto_overview_bounds,
    detect_broken_io_targets,
    load_overlay_sidecar,
    mirror_point_and_yaw,
    mirror_selection_in_overlay,
    place_catalog_entry_or_prefab,
    project_decal_onto_surface,
    read_vmf_empires_map_setup,
    remove_entity_output_from_overlay,
    resolve_entity_connections,
    resolve_incoming_connections,
    restore_base_output_in_overlay,
    save_overlay_sidecar,
    swap_empires_faction_classname,
    swap_empires_faction_model,
    update_entity_output_in_overlay,
)
from source.vmf_scene import (
    VmfMinimapConfigExportRequest,
    build_empires_placeable_catalog,
    detect_vmf_biome_key,
    export_vmf_minimap_and_config,
    export_vmf_with_overlay,
    load_vmf_scene,
    parse_vmf_file,
    render_vmf_minimap_image,
)
from source.vmf_scene._locale import c_numeric_locale
from source.vmf_scene.srctools_adapter import export_vmf_text
from source.vmf_scene_io_service import VmfSceneIoService


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_empires_test_vmf(tmp_path: Path, name: str = "emp_vmf4_arena") -> Path:
    """Create a synthetic Empires VMF with floor brush, wall brush, commanders, spawns, resources, and I/O."""
    with c_numeric_locale():
        vmf = VMF()
        vmf.spawn["skyname"] = "sky_day01_01"

        # Playable floor brush: X[-2048..2048], Y[-1024..1024], Z[-64..0]
        floor = vmf.make_prism(Vec(-2048, -1024, -64), Vec(2048, 1024, 0), mat="nature/grassfloor002a")
        vmf.add_brush(floor.solid)

        # Solid stone wall block at X[-64..64], Y[400..528], Z[0..192] for BVH stuck-spawn test
        wall = vmf.make_prism(Vec(-64, 400, 0), Vec(64, 528, 192), mat="concrete/concretewall001a")
        vmf.add_brush(wall.solid)

        # emp_info_params
        params_ent = vmf.create_ent(
            classname="emp_info_params",
            origin="0 0 128",
            targetname="map_params",
            AllowedTeams="0",
            Skin="1",
            AutoResearch="0",
            ImpReinf="150",
            NFReinf="150",
            ImpRes="300",
            NFRes="300",
        )
        # Base output from params to a logic relay
        relay = vmf.create_ent(
            classname="logic_relay",
            origin="0 64 128",
            targetname="match_start_relay",
        )
        params_ent.add_out(Output("OnPhaseBeginGame", "match_start_relay", "Trigger", "", 1.5, times=-1, comma_sep=True))
        relay.add_out(Output("OnTrigger", "mid_res_prop", "InputEnable", "", 0.0, times=1, comma_sep=True))

        # Commanders (BE west, NF east)
        vmf.create_ent(classname="emp_imp_commander", origin="-1500 0 16", angles="0 0 0", targetname="be_cv")
        vmf.create_ent(classname="emp_nf_commander", origin="1500 0 16", angles="0 180 0", targetname="nf_cv")

        # Resource nodes: 1 closer to BE, 1 contested center, 1 closer to NF
        res_mid = vmf.create_ent(
            classname="emp_resource_point",
            origin="0 0 0",
            targetname="mid_res",
            ResourcesSecond="2",
        )
        res_mid.add_out(Output("OnDisable", "mid_res_prop", "InputDisable", "", 0.0, times=-1, comma_sep=True))
        vmf.create_ent(
            classname="emp_resource_point_prop",
            origin="0 0 0",
            targetname="mid_res_prop",
            model="models/props_wasteland/rockcliff01b.mdl",
        )
        vmf.create_ent(classname="emp_resource_point", origin="-1000 0 0", targetname="be_res")
        vmf.create_ent(classname="emp_resource_point", origin="1000 0 0", targetname="nf_res")

        # Spawns: 1 clear BE, 1 sunken BE, 1 wall-stuck NF, 1 floating NF
        vmf.create_ent(classname="emp_info_player_imp", origin="-1400 -128 8", angles="0 0 0", spawnEnabled="1")
        vmf.create_ent(classname="emp_info_player_imp", origin="-1400 128 -24", angles="0 0 0", spawnEnabled="1")
        vmf.create_ent(classname="emp_info_player_nf", origin="0 464 8", angles="0 180 0", spawnEnabled="1")
        vmf.create_ent(classname="emp_info_player_nf", origin="1400 128 180", angles="0 180 0", spawnEnabled="1")

        out_path = tmp_path / f"{name}.vmf"
        out_path.write_text(export_vmf_text(vmf, inc_version=False), encoding="utf-8")
        return out_path


# ---------------------------------------------------------------------------
# VMF 4a: emp_info_params, emp_info_map_overview & Minimap/Config Export
# ---------------------------------------------------------------------------


def test_vmf4a_empires_params_overview_and_minimap_config_export(tmp_path: Path) -> None:
    vmf_path = _write_empires_test_vmf(tmp_path)
    orig_sha = _sha256(vmf_path)
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    setup = read_vmf_empires_map_setup(backend)
    assert setup.params.has_entity is True
    assert setup.params.be_tickets == 150
    assert setup.params.nf_tickets == 150
    assert setup.params.be_resources == 300
    assert setup.params.be_commander_count == 1
    assert setup.params.nf_commander_count == 1
    assert setup.overview.has_entity is False
    # Auto bounds enclose X[-2048..2048] (side=4096) cleanly without stretching
    assert setup.overview.min_bounds_x == pytest.approx(-2048.0)
    assert setup.overview.max_bounds_x == pytest.approx(2048.0)
    assert setup.overview.min_bounds_y == pytest.approx(2048.0)
    assert setup.overview.max_bounds_y == pytest.approx(-2048.0)
    assert setup.overview.scale == pytest.approx(4.0)

    # Update emp_info_params (1 Undo) + create emp_info_map_overview (1 Undo)
    new_params = VmfEmpiresParams(
        be_tickets=320,
        nf_tickets=280,
        be_resources=650,
        nf_resources=650,
        allowed_teams=0,
        map_theme=3,
        auto_research=True,
        commander_enabled=True,
        time_limit_minutes=45,
        turret_restrict=1,
    )
    backend.apply_overlay(apply_empires_params_to_overlay(backend, new_params), record_history=True)
    auto_ov = compute_auto_overview_bounds(backend.surface.bounds)
    backend.apply_overlay(apply_empires_overview_to_overlay(backend, auto_ov), record_history=True)

    setup2 = read_vmf_empires_map_setup(backend)
    assert setup2.params.be_tickets == 320
    assert setup2.params.nf_tickets == 280
    assert setup2.params.be_resources == 650
    assert setup2.params.auto_research is True
    assert setup2.params.time_limit_minutes == 45
    assert setup2.overview.has_entity is True

    # Non-destructive VMF export writes updated params & new emp_info_map_overview
    out_vmf = tmp_path / "emp_vmf4_arena_mapire.vmf"
    export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out_vmf)
    assert _sha256(vmf_path) == orig_sha
    exported = parse_vmf_file(out_vmf)
    p_ent = next(e for e in exported.entities if e["classname"] == "emp_info_params")
    assert p_ent["ImpReinf"] == "320"
    assert p_ent["NFReinf"] == "280"
    assert p_ent["ImpRes"] == "650"
    assert p_ent["AutoResearch"] == "1"
    assert p_ent["timelimit"] == "45"
    ov_ent = next(e for e in exported.entities if e["classname"] == "emp_info_map_overview")
    assert float(ov_ent["scale"]) == pytest.approx(4.0)

    # Minimap & map config export (via VmfSceneIoService)
    export_root = tmp_path / "out_bundle"
    game_root = tmp_path / "fake_empires"
    svc = VmfSceneIoService()
    res = svc.export_minimap_and_config(
        VmfMinimapConfigExportRequest(
            backend=backend,
            map_name="emp_vmf4_arena",
            output_root=export_root,
            game_dir=game_root,
            also_deploy_to_game_dir=True,
        )
    )
    assert res.vgui_vtf_path == export_root / "materials" / "vgui" / "maps" / "emp_vmf4_arena.vtf"
    assert res.maps_vtf_path == export_root / "materials" / "maps" / "emp_vmf4_arena.vtf"
    assert res.overview_txt_path == export_root / "resource" / "maps" / "emp_vmf4_arena.txt"
    assert res.map_cfg_path == export_root / "cfg" / "maps" / "emp_vmf4_arena.cfg"
    for p in (res.vgui_vtf_path, res.vgui_vmt_path, res.maps_vtf_path, res.maps_vmt_path, res.overview_txt_path, res.map_cfg_path):
        assert p is not None and p.is_file()
    # Verify VTF 7.2 magic + 1024x1024 + official flags (0x030C)
    hdr = res.vgui_vtf_path.read_bytes()[:24]
    magic, v_maj, v_min, hdr_sz, w, h, flags = struct.unpack("<4s2II2HI", hdr)
    assert (magic, v_maj, v_min, w, h, flags) == (b"VTF\0", 7, 2, 1024, 1024, 0x030C)
    ov_txt = res.overview_txt_path.read_text(encoding="utf-8")
    assert '"min_bounds_x"\t"-2048"' in ov_txt
    assert '"min_bounds_y"\t"2048"' in ov_txt
    assert '"max_bounds_x"\t"2048"' in ov_txt
    assert '"max_bounds_y"\t"-2048"' in ov_txt
    cfg_txt = res.map_cfg_path.read_text(encoding="utf-8")
    assert "mp_timelimit 45" in cfg_txt
    assert (game_root / "materials" / "vgui" / "maps" / "emp_vmf4_arena.vtf").is_file()
    assert (game_root / "cfg" / "maps" / "emp_vmf4_arena.cfg").is_file()

    # Undo restores previous params cleanly
    assert backend.undo() is True
    assert backend.undo() is True
    assert read_vmf_empires_map_setup(backend).params.be_tickets == 150


def _write_desert_oasis_vmf(tmp_path: Path, name: str = "emp_desert_oasis_a1", *, skin: str | None = "3") -> Path:
    """Create a desert VMF with sand floor, sandstone compound brush, oasis water, and Empires entities."""
    with c_numeric_locale():
        vmf = VMF()
        vmf.spawn["skyname"] = "sky_dust"

        # Rectangular 4096x2048 desert floor
        floor = vmf.make_prism(Vec(-2048, -1024, -128), Vec(2048, 1024, 0), mat="nature/sandfloor009a")
        vmf.add_brush(floor.solid)

        # Elevated sandstone compound building on the west plateau
        bldg = vmf.make_prism(Vec(-1200, 120, 0), Vec(-700, 560, 224), mat="concrete/sandstone_wall01")
        vmf.add_brush(bldg.solid)

        # Desert oasis water volume on the east side (slightly above floor Z=0 so water sits at Z=16)
        oasis = vmf.make_prism(Vec(480, -420, -64), Vec(1320, 420, 16), mat="nature/water_canals_water2")
        vmf.add_brush(oasis.solid)

        if skin is not None:
            vmf.create_ent(
                classname="emp_info_params",
                origin="0 0 128",
                Skin=skin,
                ImpReinf="200",
                NFReinf="200",
                ImpRes="400",
                NFRes="400",
            )
        vmf.create_ent(classname="emp_imp_commander", origin="-1600 0 16", angles="0 0 0")
        vmf.create_ent(classname="emp_nf_commander", origin="1600 0 16", angles="0 180 0")
        vmf.create_ent(classname="emp_resource_point", origin="0 0 0")
        vmf.create_ent(classname="emp_cap_point", origin="0 512 0")

        out_path = tmp_path / f"{name}.vmf"
        out_path.write_text(export_vmf_text(vmf, inc_version=False), encoding="utf-8")
        return out_path


def test_vmf4a_minimap_biome_detection_and_cpu_desert_quality(tmp_path: Path) -> None:
    from source.minimap_overview import OVERVIEW_PADDING_RGB

    # 1) Explicit emp_info_params Skin=3 -> DESERT; Skin=2 -> SNOW; Skin=4 -> URBAN
    desert_vmf = _write_desert_oasis_vmf(tmp_path, name="emp_oasis_skin", skin="3")
    desert_backend = load_vmf_scene(desert_vmf, use_disk_cache=False, load_sidecar=False)
    assert detect_vmf_biome_key(desert_backend) == "DESERT"
    assert detect_vmf_biome_key(desert_backend, params=VmfEmpiresParams(has_entity=True, map_theme=2)) == "SNOW"
    assert detect_vmf_biome_key(desert_backend, params=VmfEmpiresParams(has_entity=True, map_theme=4)) == "URBAN"

    # 2) Without emp_info_params, sand/desert materials alone still infer DESERT
    no_params_vmf = _write_desert_oasis_vmf(tmp_path, name="emp_custom_map", skin=None)
    no_params_backend = load_vmf_scene(no_params_vmf, use_disk_cache=False, load_sidecar=False)
    assert detect_vmf_biome_key(no_params_backend) == "DESERT"

    # 3) CPU fallback renders warm desert terrain (R > G > B), blue oasis water, and letterbox padding
    img = render_vmf_minimap_image(desert_backend, size_px=256, topdown_rgb=None)
    assert img.size == (256, 256)
    arr = np.asarray(img, dtype=np.uint8)

    # Top letterbox bar outside the 4096x2048 playable band uses clean overview padding
    pad_pixel = tuple(int(c) for c in arr[10, 128])
    assert pad_pixel == OVERVIEW_PADDING_RGB

    # Open desert sand at world (-200, -500) -> px(115, 159) must be warm sand (R > G > B), never olive green
    sand_px = arr[159, 115].astype(np.int32)
    assert sand_px[0] > sand_px[1] > sand_px[2], f"Expected warm desert sand RGB, got {sand_px.tolist()}"
    assert sand_px[0] - sand_px[2] >= 25

    # Oasis center at world (900, 0) -> px(184, 128) must be distinctly cool blue/teal water (B > R)
    water_px = arr[128, 184].astype(np.int32)
    assert water_px[2] > water_px[0] + 15, f"Expected blue oasis water RGB, got {water_px.tolist()}"


def test_vmf4a_minimap_true_to_game_topdown_rgb_and_zoom_alignment(tmp_path: Path) -> None:
    vmf_path = _write_desert_oasis_vmf(tmp_path, name="emp_topdown_test", skin="3")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    # Construct a north-up synthetic true-to-game topdown RGB image with distinct quadrants:
    # NW (top-left) = warm sand (215, 170, 110), NE (top-right) = dusty ochre (195, 130, 85),
    # SW (bottom-left) = slate rock (90, 95, 115), SE (bottom-right) = turquoise water (40, 150, 185).
    topdown = np.zeros((128, 256, 3), dtype=np.uint8)
    topdown[:64, :128] = (215, 170, 110)
    topdown[:64, 128:] = (195, 130, 85)
    topdown[64:, :128] = (90, 95, 115)
    topdown[64:, 128:] = (40, 150, 185)

    # Full auto-fit overview preserves exact north-up quadrant placement
    img = render_vmf_minimap_image(backend, size_px=256, topdown_rgb=topdown, include_overlays=False)
    arr = np.asarray(img, dtype=np.int32)
    # Playable 4096x2048 rect occupies rows [64..192], cols [0..256]
    nw_px = arr[96, 64]
    sw_px = arr[160, 64]
    se_px = arr[160, 192]
    assert nw_px[0] > nw_px[1] > nw_px[2] + 50, f"NW quadrant should stay warm sand, got {nw_px.tolist()}"
    assert sw_px[2] > sw_px[0], f"SW quadrant should stay slate blue-grey, got {sw_px.tolist()}"
    assert se_px[2] > se_px[0] + 60, f"SE quadrant should stay turquoise, got {se_px.tolist()}"

    # Zoomed-in custom overview focused exclusively on the NW quadrant [-2048..0, +1024..0]
    zoomed_ov = VmfEmpiresOverviewSpec(
        min_bounds_x=-2048.0,
        max_bounds_x=0.0,
        min_bounds_y=1024.0,
        max_bounds_y=-1024.0,
        scale=2.0,
        has_entity=True,
    )
    zoomed_img = render_vmf_minimap_image(backend, overview=zoomed_ov, size_px=256, topdown_rgb=topdown, include_overlays=False)
    z_arr = np.asarray(zoomed_img, dtype=np.int32)
    # Upper half of zoomed overview is NW warm sand, lower half is SW slate
    assert z_arr[64, 128, 0] > z_arr[64, 128, 2] + 50
    assert z_arr[192, 128, 2] > z_arr[192, 128, 0]

    # Export bundle records used_topdown_render=True and writes valid 1024x1024 VTFs
    out_root = tmp_path / "topdown_export"
    res = export_vmf_minimap_and_config(
        VmfMinimapConfigExportRequest(
            backend=backend,
            map_name="emp_topdown_test",
            output_root=out_root,
            topdown_rgb=topdown,
        )
    )
    assert res.used_topdown_render is True
    assert "true-to-game" in res.status_message
    assert res.maps_vtf_path.is_file() and res.vgui_vtf_path.is_file()


def test_vmf4a_capture_vmf_topdown_rgb_and_qimage_roundtrip(tmp_path: Path) -> None:
    from PySide6.QtGui import QColor, QImage
    from ui.vmf_topdown_renderer import VmfTopDownRenderer, capture_vmf_topdown_rgb, qimage_to_rgb_array

    # Odd width (13px) exercises 4-byte scanline alignment padding in Format_RGB888
    qimg = QImage(13, 9, QImage.Format.Format_RGB32)
    qimg.fill(QColor(210, 165, 105))
    qimg.setPixelColor(0, 0, QColor(12, 34, 56))
    qimg.setPixelColor(12, 8, QColor(240, 200, 80))

    rgb = qimage_to_rgb_array(qimg)
    assert rgb is not None
    assert rgb.shape == (9, 13, 3)
    assert rgb.dtype == np.uint8
    assert rgb.flags["C_CONTIGUOUS"]
    assert tuple(int(c) for c in rgb[0, 0]) == (12, 34, 56)
    assert tuple(int(c) for c in rgb[8, 12]) == (240, 200, 80)
    assert tuple(int(c) for c in rgb[4, 6]) == (210, 165, 105)
    assert qimage_to_rgb_array(None) is None
    assert qimage_to_rgb_array(QImage()) is None

    vmf_path = _write_desert_oasis_vmf(tmp_path, name="emp_capture_test", skin="3")
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    class _FakePkg:
        material_batches = (object(),)

    class _FakeGpuRenderer:
        def __init__(self, used_gpu: bool) -> None:
            self.last_used_gpu = used_gpu

        def render(self, _backend, _pkg, *, show_props: bool = True) -> QImage:
            assert show_props is True
            return qimg

    # Offscreen/CPU renderer returns None so minimap_bridge falls back to biome-aware CPU shader
    assert capture_vmf_topdown_rgb(_FakeGpuRenderer(False), backend, _FakePkg()) is None  # type: ignore[arg-type]
    # GPU renderer returns detached RGB array
    captured = capture_vmf_topdown_rgb(_FakeGpuRenderer(True), backend, _FakePkg())  # type: ignore[arg-type]
    assert captured is not None and captured.shape == (9, 13, 3)
    assert tuple(int(c) for c in captured[0, 0]) == (12, 34, 56)
    # Real VmfTopDownRenderer in offscreen mode safely returns None without crashing
    real_renderer = VmfTopDownRenderer(max_size_px=256, allow_offscreen_gl=False)
    try:
        assert capture_vmf_topdown_rgb(real_renderer, backend, None) is None
    finally:
        real_renderer.cleanup()


# ---------------------------------------------------------------------------
# VMF 4b: Capture Points, Starter Buildings, Crates, Cubemap & Projected Decals
# ---------------------------------------------------------------------------


def test_vmf4b_catalog_capture_point_prefab_and_projected_decals(tmp_path: Path) -> None:
    catalog = build_empires_placeable_catalog()
    by_id = {e.entry_id: e for e in catalog}

    # Verify full catalog coverage
    for tpl in CAPTURE_POINT_TEMPLATES:
        assert tpl.template_id in by_id
    for spec in EMPIRES_BUILDING_SPECS:
        key = f"bldg:{spec.classname}"
        assert key in by_id
        assert by_id[key].model.endswith(".mdl")
    for dp in EMPIRES_DECAL_PRESETS:
        assert dp.preset_id in by_id
    for required_ent in (
        "ent:emp_info_player_imp",
        "ent:emp_info_player_nf",
        "ent:emp_imp_ammo_crate",
        "ent:emp_imp_health_crate",
        "ent:emp_nf_ammo_crate",
        "ent:emp_nf_health_crate",
        "ent:env_cubemap",
        "prefab:resource_node",
    ):
        assert required_ent in by_id

    vmf_path = _write_empires_test_vmf(tmp_path)
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    # 1) Place coupled Capture Point prefab in 1 Undo step
    cap_res = place_catalog_entry_or_prefab(backend, by_id["prefab:cap_point_neutral"], 256.0, -256.0)
    assert len(cap_res.primary_object_ids) == 2
    cap_obj = backend.objects.get(cap_res.primary_object_ids[0])
    flag_obj = backend.objects.get(cap_res.primary_object_ids[1])
    assert cap_obj is not None and cap_obj.classname == "emp_cap_point"
    assert flag_obj is not None and flag_obj.classname == "emp_cap_model"
    assert flag_obj.model == "models/common/props_system/flagpole01_neutral.mdl"
    # Verify automatic I/O wiring cap -> flagpole
    cap_rows = resolve_entity_connections(backend, cap_obj.object_id)
    assert {r.output for r in cap_rows} == {"OnImpCap", "OnNFCap", "OnNeutral"}
    assert all(not r.is_broken and flag_obj.object_id in r.target_object_ids for r in cap_rows)

    # 2) Place BE Barracks starter building (StudioMDL model attached)
    rax_res = place_catalog_entry_or_prefab(backend, by_id["bldg:emp_building_imp_barracks"], -800.0, -300.0)
    rax_obj = backend.objects.get(rax_res.primary_object_ids[0])
    assert rax_obj is not None
    assert rax_obj.classname == "emp_building_imp_barracks"
    assert rax_obj.faction == "BE"
    assert rax_obj.model == "models/imperial/buildings/barracks/imp_barracks.mdl"

    # 3) Place projected info_overlay & infodecal onto the floor brush side_id
    proj = project_decal_onto_surface(backend, 0.0, -200.0, yaw_deg=45.0)
    assert proj.side_ids, "Expected floor brush side_id to be projected"
    assert proj.normal[2] == pytest.approx(1.0, abs=1e-3)
    ov_res = place_catalog_entry_or_prefab(backend, by_id["decal:overlay_road"], 0.0, -200.0, yaw_deg=30.0)
    ov_obj = backend.objects.get(ov_res.primary_object_ids[0])
    assert ov_obj is not None and ov_obj.classname == "info_overlay"
    ov_kvs = dict(ov_obj.kv)
    assert ov_kvs["sides"].strip() != ""
    assert ov_kvs["material"] == "maps/emp_mvalley/road_overlay"

    dec_res = place_catalog_entry_or_prefab(backend, by_id["decal:infodecal_scorch"], 128.0, -200.0)
    dec_obj = backend.objects.get(dec_res.primary_object_ids[0])
    assert dec_obj is not None and dec_obj.classname == "infodecal"
    assert dict(dec_obj.kv)["texture"] == "decals/scorch1"

    # 4) Export deterministically & verify real trigger Solid brush inside emp_cap_point
    out_a = tmp_path / "exp_a.vmf"
    out_b = tmp_path / "exp_b.vmf"
    export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out_a)
    export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out_b)
    assert out_a.read_bytes() == out_b.read_bytes()

    parsed = parse_vmf_file(out_a)
    cap_ents = [e for e in parsed.entities if e["classname"] == "emp_cap_point"]
    assert len(cap_ents) == 1
    assert len(cap_ents[0].solids) == 1
    assert any("toolstrigger" in s.mat.lower() for s in cap_ents[0].solids[0].sides)
    assert "_mapire_brush_size" not in cap_ents[0]
    assert len(cap_ents[0].outputs) == 3

    # Single Undo removes both coupled capture-point entities cleanly
    for _ in range(3):
        backend.undo()
    assert backend.undo() is True
    assert backend.objects.get(cap_obj.object_id) is None
    assert backend.objects.get(flag_obj.object_id) is None


# ---------------------------------------------------------------------------
# VMF 4c: Entity I/O Overrides, Graph, Broken Targets & 3D Overlay Mesh
# ---------------------------------------------------------------------------


def test_vmf4c_entity_io_overrides_broken_targets_and_export(tmp_path: Path) -> None:
    vmf_path = _write_empires_test_vmf(tmp_path)
    orig_sha = _sha256(vmf_path)
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    params_obj = next(o for o in backend.objects.active_objects() if o.classname == "emp_info_params")
    relay_obj = next(o for o in backend.objects.active_objects() if o.classname == "logic_relay")
    prop_obj = next(o for o in backend.objects.active_objects() if o.classname == "emp_resource_point_prop")

    # Loader extracted base outputs cleanly
    base_rows = resolve_entity_connections(backend, params_obj.object_id)
    assert len(base_rows) == 1
    assert base_rows[0].output == "OnPhaseBeginGame"
    assert base_rows[0].target == "match_start_relay"
    assert not base_rows[0].is_broken
    assert relay_obj.object_id in base_rows[0].target_object_ids

    inc_rows = resolve_incoming_connections(backend, relay_obj.object_id)
    assert len(inc_rows) == 1 and inc_rows[0].source_object_id == params_obj.object_id

    # Initially 0 broken targets
    assert detect_broken_io_targets(backend) == ()

    # Non-destructive add, replace, remove, and restore on base entity
    added_entry = EntityOutputEntry("OnGameEnd", "be_cv", "Kill", "", 2.0, 1)
    doc1 = add_entity_output_to_overlay(backend, params_obj.object_id, added_entry)
    assert doc1 is not None
    backend.apply_overlay(doc1, record_history=True)

    rep_entry = EntityOutputEntry("OnPhaseBeginGame", "match_start_relay", "Trigger", "go", 3.0, -1)
    doc2 = update_entity_output_in_overlay(backend, params_obj.object_id, rep_entry, base_index=0)
    assert doc2 is not None
    backend.apply_overlay(doc2, record_history=True)

    rows_now = resolve_entity_connections(backend, params_obj.object_id)
    assert len(rows_now) == 2
    assert rows_now[0].origin_state == "replaced" and rows_now[0].delay == pytest.approx(3.0)
    assert rows_now[1].origin_state == "added" and rows_now[1].output == "OnGameEnd"

    # Sidecar roundtrip preserves entity_io_overrides cleanly
    sc_path = tmp_path / "io_test.mapire.json"
    save_overlay_sidecar(backend.overlay, sc_path)
    reloaded = load_overlay_sidecar(sc_path)
    assert reloaded == backend.overlay
    assert len(reloaded.entity_io_overrides) == 2

    # Export writes exact patched outputs without modifying untouched entities
    out_vmf = tmp_path / "io_exported.vmf"
    report = export_vmf_with_overlay(vmf_path, backend.overlay, output_vmf_path=out_vmf)
    assert report.io_edited_count == 1
    assert _sha256(vmf_path) == orig_sha
    exp_vmf = parse_vmf_file(out_vmf)
    exp_params = next(e for e in exp_vmf.entities if e["classname"] == "emp_info_params")
    assert len(exp_params.outputs) == 2
    assert exp_params.outputs[0].params == "go"
    assert exp_params.outputs[1].output == "OnGameEnd"

    # Delete target entity -> immediate broken targetname detection with deleted_target_match=True!
    assert backend.delete_object(prop_obj.object_id) is True
    broken = detect_broken_io_targets(backend)
    assert len(broken) == 2  # both relay and mid_res target mid_res_prop
    assert all(b.target == "mid_res_prop" and b.deleted_target_match for b in broken)

    # Build I/O graph & 3D overlay mesh
    from ui.vmf_io_overlay_3d import build_vmf_io_overlay_mesh

    graph = build_vmf_io_graph(backend, selected_object_ids=(params_obj.object_id,), scope="selected")
    assert len(graph.links) == 2
    assert graph.broken_count == 2
    mesh = build_vmf_io_overlay_mesh(graph, mirror_axis=VmfMirrorAxis(enabled=True), scene_bounds=backend.surface.bounds)
    assert mesh.has_geometry
    assert mesh.link_count == 2
    assert mesh.broken_count >= 1
    assert mesh.has_mirror_axis is True

    # Rename targetname -> breaks incoming reference from params_obj
    backend.undo()  # restore mid_res_prop
    backend.set_object_kv(relay_obj.object_id, {"targetname": "renamed_relay"})
    broken_after_rename = detect_broken_io_targets(backend)
    assert len(broken_after_rename) == 1
    assert broken_after_rename[0].target == "match_start_relay"

    # Remove & restore base output roundtrip
    doc_rem = remove_entity_output_from_overlay(backend, params_obj.object_id, base_index=0)
    assert doc_rem is not None
    backend.apply_overlay(doc_rem, record_history=True)
    assert resolve_entity_connections(backend, params_obj.object_id, include_removed=True)[0].origin_state == "removed"
    doc_rest = restore_base_output_in_overlay(backend, params_obj.object_id, base_index=0)
    assert doc_rest is not None
    backend.apply_overlay(doc_rest, record_history=True)
    assert resolve_entity_connections(backend, params_obj.object_id)[0].origin_state == "base"


# ---------------------------------------------------------------------------
# VMF 4d: 3D BVH Stuck Spawns, 32v32 Audit, Distance Balance & Mirror Symmetry
# ---------------------------------------------------------------------------


def test_vmf4d_spawn_bvh_audit_balance_unstick_and_mirror_symmetry(tmp_path: Path) -> None:
    vmf_path = _write_empires_test_vmf(tmp_path)
    backend = load_vmf_scene(vmf_path, use_disk_cache=False, load_sidecar=False)

    rep = audit_vmf_spawns_and_balance(backend)
    assert rep.be_spawn_count == 2
    assert rep.nf_spawn_count == 2
    assert rep.ready_32v32 is False  # < 32 per team + stuck spawns

    statuses = {s.status for s in rep.spawn_items}
    assert "ok" in statuses
    assert "stuck_in_geometry" in statuses  # sunken BE + wall-stuck NF
    assert "floating" in statuses           # floating NF at Z=180

    # Resource distance balance check (1 BE-closer, 1 Contested center, 1 NF-closer)
    assert rep.be_closer_resources == 1
    assert rep.contested_resources == 1
    assert rep.nf_closer_resources == 1
    assert rep.resource_asymmetry_pct == pytest.approx(0.0, abs=0.5)

    # Auto-unstick fixes sunken BE + floating NF in 1 Undo step
    nxt_doc, fixed = build_unstick_spawns_overlay(backend, rep, lift_hu=8.0)
    assert fixed >= 2
    backend.apply_overlay(nxt_doc, record_history=True)
    rep2 = audit_vmf_spawns_and_balance(backend)
    assert not any(s.status == "floating" for s in rep2.spawn_items)

    # Auto-detect mirror axis from BE(-1500, 0) & NF(+1500, 0) -> Mirror X at (0, 0)
    axis = auto_detect_mirror_axis(backend)
    assert axis.enabled is True
    assert axis.mode == "mirror_x"
    assert axis.center_x == pytest.approx(0.0, abs=1.0)
    assert axis.center_y == pytest.approx(0.0, abs=1.0)

    # Math checks across all 4 mirror modes
    assert mirror_point_and_yaw(-500.0, 200.0, 30.0, VmfMirrorAxis(True, "mirror_x", 0.0, 0.0)) == pytest.approx((500.0, 200.0, 150.0))
    assert mirror_point_and_yaw(-500.0, 200.0, 30.0, VmfMirrorAxis(True, "mirror_y", 0.0, 0.0)) == pytest.approx((-500.0, -200.0, -30.0))
    assert mirror_point_and_yaw(-500.0, 200.0, 30.0, VmfMirrorAxis(True, "point_180", 0.0, 0.0)) == pytest.approx((500.0, -200.0, -150.0))
    mx, my, myaw = mirror_point_and_yaw(100.0, 0.0, 0.0, VmfMirrorAxis(True, "custom_line", 0.0, 0.0, angle_deg=45.0))
    assert (mx, my, myaw) == pytest.approx((0.0, 100.0, 90.0), abs=1e-3)

    # Faction swap helpers
    assert swap_empires_faction_classname("emp_info_player_imp") == "emp_info_player_nf"
    assert swap_empires_faction_classname("emp_building_nf_barracks") == "emp_building_imp_barracks"
    assert swap_empires_faction_model("models/imperial/buildings/barracks/imp_barracks.mdl") == "models/nf/buildings/barracks/nf_barracks.mdl"

    # Mirrored placement creates BE + NF barracks simultaneously in 1 Undo step!
    catalog = {e.entry_id: e for e in build_empires_placeable_catalog()}
    mres = place_catalog_entry_or_prefab(
        backend,
        catalog["bldg:emp_building_imp_barracks"],
        -900.0,
        -300.0,
        yaw_deg=15.0,
        mirror_axis=axis,
    )
    assert len(mres.primary_object_ids) == 1
    assert len(mres.mirrored_object_ids) == 1
    p_obj = backend.objects.get(mres.primary_object_ids[0])
    m_obj = backend.objects.get(mres.mirrored_object_ids[0])
    assert p_obj is not None and p_obj.classname == "emp_building_imp_barracks"
    assert m_obj is not None and m_obj.classname == "emp_building_nf_barracks"
    assert m_obj.origin[0] == pytest.approx(900.0, abs=1.0)
    assert m_obj.origin[1] == pytest.approx(-300.0, abs=1.0)
    assert m_obj.angles[1] == pytest.approx(165.0, abs=0.5)
    # 1 Undo removes both!
    assert backend.undo() is True
    assert backend.objects.get(p_obj.object_id) is None
    assert backend.objects.get(m_obj.object_id) is None

    # Mirror existing selection across axis
    be_spawn = next(o for o in backend.objects.active_objects() if o.classname == "emp_info_player_imp")
    mdoc, created_ids = mirror_selection_in_overlay(backend, (be_spawn.object_id,), axis)
    assert len(created_ids) == 1
    backend.apply_overlay(mdoc, record_history=True)
    mirrored_spawn = backend.objects.get(created_ids[0])
    assert mirrored_spawn is not None and mirrored_spawn.classname == "emp_info_player_nf"
    assert mirrored_spawn.origin[0] == pytest.approx(-be_spawn.origin[0], abs=1.0)


# ---------------------------------------------------------------------------
# End-to-End Offscreen Qt GUI Integration (MainWindow + VmfEmpiresPresenter)
# ---------------------------------------------------------------------------


def test_vmf4_gui_end_to_end_setup_io_balance_and_async_export(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication
    from core.project_state import ProjectState
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController

    app = QApplication.instance() or QApplication([])
    vmf_path = _write_empires_test_vmf(tmp_path, name="emp_gui_vmf4")
    win = MainWindow(
        ProjectController(ProjectState(map_name="emp_gui_vmf4", map_width_hu=8192.0, map_height_hu=8192.0)),
        game_dir=None,
    )
    try:
        pres = win._vmf_presenter
        assert pres.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        pres.wait_for_io()
        app.processEvents()

        emp_pres = pres.empires_presenter
        emp_panel = win.vmf_inspector_panel.empires_panel
        io_ed = win.vmf_inspector_panel.io_editor

        # 1) Map Setup form populated and applies zero-Apply live + 1-Undo edit
        assert emp_panel.be_tickets_spin.value() == 150
        undo_before = win._workspace.scene_controller.vmf_backend.history.undo_depth
        emp_panel.be_tickets_spin.setValue(225)
        emp_panel.be_tickets_spin.setValue(250)
        emp_panel.be_tickets_spin.editingFinished.emit()
        app.processEvents()
        assert win._workspace.vmf_editing.empires.read_map_setup().params.be_tickets == 250
        assert win._workspace.scene_controller.vmf_backend.history.undo_depth == undo_before + 1

        # 2) Entity I/O widget adds output and updates 2D/3D overlays
        params_obj = next(
            o for o in win._workspace.scene_controller.vmf_backend.objects.active_objects()
            if o.classname == "emp_info_params"
        )
        pres.on_object_selected(params_obj.object_id)
        app.processEvents()
        assert io_ed.outputs_table.rowCount() == 1
        io_ed.output_combo.setCurrentText("OnGameEnd")
        io_ed.target_combo.setCurrentText("be_cv")
        io_ed.input_combo.setCurrentText("Kill")
        io_ed.add_btn.click()
        app.processEvents()
        assert io_ed.outputs_table.rowCount() == 2
        assert win.map_editor._vmf_io_graph is not None
        assert len(win.map_editor._vmf_io_graph.links) == 2

        # 3) Balance Audit & Auto-Unstick button works end-to-end
        emp_panel.run_balance_btn.click()
        app.processEvents()
        assert emp_panel.unstick_spawns_btn.isEnabled()
        emp_panel.unstick_spawns_btn.click()
        app.processEvents()

        # 4) Auto-Detect Mirror Axis + Mirrored Placement
        emp_panel.auto_detect_axis_btn.click()
        app.processEvents()
        assert win._workspace.vmf_editing.empires.mirror_axis.enabled is True
        assert win.map_editor._vmf_mirror_axis is not None

        # 5) Async 1-click Minimap & Config Export via background QThread worker
        assert emp_pres.on_export_minimap_and_config("emp_gui_vmf4", False) is True
        emp_pres.wait_for_bg()
        app.processEvents()
        assert (tmp_path / "materials" / "vgui" / "maps" / "emp_gui_vmf4.vtf").is_file()
        assert (tmp_path / "resource" / "maps" / "emp_gui_vmf4.txt").is_file()
        assert (tmp_path / "cfg" / "maps" / "emp_gui_vmf4.cfg").is_file()

        # 6) Trigger a real 2D paint pass with active I/O links, broken target badge & mirror axis
        prop_obj = next(
            o for o in win._workspace.scene_controller.vmf_backend.objects.active_objects()
            if o.classname == "emp_resource_point_prop"
        )
        pres.on_object_delete(prop_obj.object_id)
        app.processEvents()
        assert win.map_editor._vmf_io_graph is not None
        assert win.map_editor._vmf_io_graph.broken_count >= 1
        win.map_editor.resize(640, 480)
        win.map_editor.grab()
        app.processEvents()
    finally:
        win._vmf_presenter.shutdown()
        win.close()
        app.processEvents()


def test_vmf_commander_clearance_mirror_snap_and_export(tmp_path: Path) -> None:
    from core.scene import (
        BE_COMMANDER_HEIGHT_HU,
        NF_COMMANDER_HEIGHT_HU,
        VmfMirrorAxis,
        build_empires_prefab_catalog_entries,
        place_catalog_entry_or_prefab,
        snap_to_ground_batch,
    )
    from source.vmf_scene import parse_vmf_file

    vmf_path = _write_empires_test_vmf(tmp_path, name="emp_cv_clearance")
    be = load_vmf_scene(vmf_path, load_sidecar=False)

    # 1) Re-placing existing BE & NF commanders applies safe faction ground clearance (floor is at Z=0)
    moved_be = be.place_faction_commander("BE", -600.0, 128.0)
    moved_nf = be.place_faction_commander("NF", 600.0, 128.0)
    assert moved_be.origin[2] == pytest.approx(BE_COMMANDER_HEIGHT_HU, abs=1.0)
    assert moved_nf.origin[2] == pytest.approx(NF_COMMANDER_HEIGHT_HU, abs=1.0)

    # 3D surface click passes surface Z (e.g. Z=0) and still lifts NF CV by +90 HU
    moved_nf_3d = be.place_faction_commander("NF", 700.0, 200.0, z=12.0)
    assert moved_nf_3d.origin[2] == pytest.approx(12.0 + NF_COMMANDER_HEIGHT_HU, abs=1e-2)

    # 2) Delete NF CV, re-create via place_faction_commander -> +90 HU and no extraneous "model" KV on export
    assert be.delete_object(moved_nf_3d.object_id)
    created_nf = be.place_faction_commander("NF", 800.0, 0.0)
    assert created_nf.origin[2] == pytest.approx(NF_COMMANDER_HEIGHT_HU, abs=1.0)
    assert created_nf.model == "models/nf/vehicles/ground/command/nf_command.mdl"

    # Dragging an overlay-added NF CV with ground_snap=True keeps >= 90 HU clearance
    dragged_nf = be.move_object(created_nf.object_id, origin=(820.0, 40.0, 0.0), ground_snap=True)
    assert dragged_nf is not None
    assert dragged_nf.origin[2] == pytest.approx(NF_COMMANDER_HEIGHT_HU, abs=1.0)

    # Batch snap_to_ground_batch also preserves NF CV >= 90 HU clearance
    snap_res = snap_to_ground_batch(be, [dragged_nf.object_id])
    assert snap_res.changed
    snapped_nf = be.objects.get(dragged_nf.object_id)
    assert snapped_nf is not None and snapped_nf.origin[2] == pytest.approx(NF_COMMANDER_HEIGHT_HU, abs=1.0)

    # 3) Mirrored catalog placement (BE CV -> NF CV) applies each target faction's clearance
    catalog = {e.entry_id: e for e in build_empires_prefab_catalog_entries()}
    assert catalog["ent:emp_nf_commander"].z_offset_hu == pytest.approx(NF_COMMANDER_HEIGHT_HU)
    assert catalog["ent:emp_imp_commander"].z_offset_hu == pytest.approx(BE_COMMANDER_HEIGHT_HU)
    mirror_res = place_catalog_entry_or_prefab(
        be,
        catalog["ent:emp_imp_commander"],
        -400.0,
        -200.0,
        mirror_axis=VmfMirrorAxis(enabled=True, mode="point_180", center_x=0.0, center_y=0.0, swap_faction=True),
    )
    prim_cv = be.objects.get(mirror_res.primary_object_ids[0])
    mirr_cv = be.objects.get(mirror_res.mirrored_object_ids[0])
    assert prim_cv is not None and prim_cv.classname == "emp_imp_commander"
    assert mirr_cv is not None and mirr_cv.classname == "emp_nf_commander"
    assert prim_cv.origin[2] == pytest.approx(BE_COMMANDER_HEIGHT_HU, abs=1.0)
    assert mirr_cv.origin[2] == pytest.approx(NF_COMMANDER_HEIGHT_HU, abs=1.0)

    # 4) Exported VMF omits non-FGD "model" KV on newly added commander entities
    out_vmf = tmp_path / "emp_cv_clearance_mapire.vmf"
    export_vmf_with_overlay(vmf_path, be.overlay, output_vmf_path=out_vmf)
    exported = parse_vmf_file(out_vmf)
    nf_ents = [e for e in exported.entities if str(e["classname"]).lower() == "emp_nf_commander"]
    assert len(nf_ents) >= 1
    assert all("model" not in e for e in nf_ents)


def test_vmf_base_quick_place_bar_and_map_check_panel(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication
    from core import ProjectState
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController
    from ui.tools import EditorTool

    app = QApplication.instance() or QApplication([])
    # Fixture has BE CV at Z=16 and NF CV buried at Z=16 (only 16 HU above Z=0 floor) and NO barracks
    vmf_path = _write_empires_test_vmf(tmp_path, name="emp_base_ux")
    win = MainWindow(
        ProjectController(ProjectState(map_name="emp_base_ux", map_width_hu=8192.0, map_height_hu=8192.0)),
        game_dir=None,
    )
    try:
        pres = win._vmf_presenter
        assert pres.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        pres.wait_for_io()
        app.processEvents()

        # Map check tab displays VMF Empires diagnostics instead of procedural layout warnings
        texts = [text for _sec, _lvl, text in win.map_check_panel.items]
        assert not any("not connected" in t or "Generate the terrain" in t for t in texts)
        assert any("NF Command Vehicle is only" in t for t in texts)
        assert any("emp_info_params set" in t for t in texts)

        # Dedicated Barracks / Refinery / Vehicle Factory buttons live in Bases & Buildings (not under Base!)
        vbo = win.map_editor.tool_options_bar.vmf_base_options
        assert set(win.tool_rail.vmf_building_buttons.keys()) == {"barracks", "refinery", "vehiclefactory"}
        assert not hasattr(vbo, "barracks_button")
        for btn in win.tool_rail.vmf_building_buttons.values():
            assert not btn.isHidden()

        # Switching to NF Base shows VMF live CV/Barracks inventory bar
        win.map_editor.set_tool(EditorTool.NF_BASE)
        app.processEvents()
        assert not vbo.isHidden()
        assert "1 CV · 0 Rax" in vbo.inventory_label.text()

        # Re-placing NF CV via Base tool lifts it to +90 HU and clears the buried-CV warning
        pres.on_base_2d("NF", 512.0, 0.0)
        app.processEvents()
        win._refresh()
        texts_after_cv = [text for _sec, _lvl, text in win.map_check_panel.items]
        assert not any("NF Command Vehicle is only" in t for t in texts_after_cv)

        # Clicking the dedicated Barracks button selects NF Barracks (honoring NF team) and activates Place tool
        win.tool_rail.vmf_building_buttons["barracks"].click()
        app.processEvents()
        assert win.map_editor.current_tool is EditorTool.PROP
        active_entry = win.vmf_inspector_panel.active_catalog_entry()
        assert active_entry is not None
        assert active_entry.entry_id == "bldg:emp_building_nf_barracks"

        # Placing the NF Barracks updates the live CV/Barracks counter to 1 CV · 1 Rax
        pres.on_place_2d(640.0, 128.0)
        app.processEvents()
        assert "1 CV · 1 Rax" in vbo.inventory_label.text()

        # Toggling team back to BE while Barracks is selected switches directly to BE Barracks!
        win.tool_rail.team_buttons["BE"].click()
        app.processEvents()
        be_entry = win.vmf_inspector_panel.active_catalog_entry()
        assert be_entry is not None
        assert be_entry.entry_id == "bldg:emp_building_imp_barracks"

        # Closing VMF scene hides the VMF-only dedicated building buttons cleanly
        win.close_vmf_scene(check_dirty=False)
        app.processEvents()
        for btn in win.tool_rail.vmf_building_buttons.values():
            assert btn.isHidden()
    finally:
        win._vmf_presenter.shutdown()
        win.close()
        app.processEvents()


def test_vmf_scene_compile_stages_minimap_companion_bsp_assets_cubemaps_and_accurate_deploy_status(tmp_path: Path) -> None:
    import zipfile

    from core import ProjectState
    from source.compiler import CompileProfile, CompileResult, CompileStage
    from source.export_and_compile_service import ExportAndCompileService, VmfSceneCompilePrepRequest
    from source.minimap_overview import ClientDeployResult, deploy_client_map_bundle
    from ui.editor_session import EditorSession
    from ui.project_controller import ProjectController
    from ui.scene_controller import SceneController
    from ui.workspace_coordinator import WorkspaceCoordinator

    vmf_path = _write_empires_test_vmf(tmp_path, name="emp_stage_minimap_decompiled")
    be = load_vmf_scene(vmf_path, load_sidecar=False)

    # Create fake game_dir with vbsp/vvis/vrad stubs and gameinfo.txt
    game_dir = tmp_path / "Empires" / "empires"
    bin_dir = tmp_path / "Empires" / "bin"
    game_dir.mkdir(parents=True)
    bin_dir.mkdir(parents=True)
    (game_dir / "gameinfo.txt").write_text('"GameInfo" { FileSystem { SearchPaths { game |gameinfo_path|. } } }\n', encoding="utf-8")
    vbsp_exe = bin_dir / "vbsp.exe"
    vbsp_exe.write_bytes(b"stub")
    (bin_dir / "vvis.exe").write_bytes(b"stub")
    (bin_dir / "vrad.exe").write_bytes(b"stub")

    # Place a custom asset folder beside the VMF so isolated gameinfo mounting is exercised
    assets_dir = tmp_path / f"{vmf_path.stem}_assets"
    (assets_dir / "materials" / "custom").mkdir(parents=True)
    (assets_dir / "materials" / "custom" / "tile.vmt").write_text('"LightmappedGeneric" {}\n', encoding="utf-8")

    svc = ExportAndCompileService()
    prep = svc.prepare_vmf_scene_compile(
        VmfSceneCompilePrepRequest(
            backend=be,
            compiler_executable=vbsp_exe,
            game_dir=game_dir,
            compile_profile=CompileProfile.FAST_DRAFT,
            staging_base_dir=tmp_path / "staging",
            host_platform="Windows",
        )
    )
    assert prep.success and prep.job is not None
    job = prep.job
    clean = job.clean_map_name

    # 1) Minimap assets were staged into overview_root (both materials/maps and materials/vgui/maps + resource/maps)
    assert (job.overview_root / "materials" / "maps" / f"{clean}.vtf").is_file()
    assert (job.overview_root / "materials" / "maps" / f"{clean}.vmt").is_file()
    assert (job.overview_root / "materials" / "vgui" / "maps" / f"{clean}.vtf").is_file()
    assert (job.overview_root / "materials" / "vgui" / "maps" / f"{clean}.vmt").is_file()
    assert (job.overview_root / "resource" / "maps" / f"{clean}.txt").is_file()

    # 2) Custom assets dir was mounted into isolated compile gameinfo.txt AND included in pak search_roots
    assert job.vbsp_request.game_path != game_dir
    gi_text = (job.vbsp_request.game_path / "gameinfo.txt").read_text(encoding="utf-8")
    assert assets_dir.name in gi_text
    assert job.pak_request is not None and assets_dir in job.pak_request.search_roots

    # 3) Offline fallback cubemap seeding is enabled for VMF compiles
    assert job.cubemap_fallback_fog_color is not None

    # 4) deploy_client_map_bundle installs all minimap files + lists them in .res
    fake_bsp = job.overview_root / f"{clean}.bsp"
    fake_bsp.write_bytes(b"VBSP" + b"\x00" * 64)
    bundle = deploy_client_map_bundle(fake_bsp, game_dir, clean, overview_source_root=job.overview_root)
    assert bundle.has_minimap is True
    assert bundle.vtf_path is not None and bundle.vtf_path.is_file()
    assert bundle.vmt_path is not None and bundle.vmt_path.is_file()
    assert bundle.vgui_vtf_path is not None and bundle.vgui_vtf_path.is_file()
    assert bundle.vgui_vmt_path is not None and bundle.vgui_vmt_path.is_file()
    assert bundle.txt_path is not None and bundle.txt_path.is_file()
    assert bundle.res_path is not None
    res_text = bundle.res_path.read_text(encoding="utf-8")
    assert f"materials/maps/{clean}.vtf" in res_text
    assert f"materials/vgui/maps/{clean}.vtf" in res_text
    assert f"resource/maps/{clean}.txt" in res_text

    # 5) WorkspaceCoordinator only claims "(+ minimap)" when minimap files were actually deployed!
    pc = ProjectController(ProjectState(map_name=clean, map_width_hu=8192.0, map_height_hu=8192.0))
    coord = WorkspaceCoordinator(pc)
    coord.record_compile_started(job)
    ok_res = CompileResult(True, CompileStage.VRAD, 0, (), "", "", fake_bsp, 1.0, ())
    summary_with = coord.record_compile_outcome(ok_res, deployed_bundle=bundle)
    assert "(+ minimap)" in summary_with.status_message
    bundle_no_mini = ClientDeployResult(map_name=clean, bsp_path=bundle.bsp_path)
    summary_without = coord.record_compile_outcome(ok_res, deployed_bundle=bundle_no_mini)
    assert "(+ minimap)" not in summary_without.status_message
    assert zipfile.is_zipfile(fake_bsp) is False  # sanity placeholder check


def test_vmf_minimap_snapshot_clips_water_to_submerged_terrain_only() -> None:
    """Water brushes buried under hills must not paint blue boxes across dry terrain."""
    import numpy as np
    from core.scene.vmf_empires_params import VmfEmpiresOverviewSpec
    from source.vmf_scene.compile_staging import VmfMinimapCompileSnapshot, _render_minimap_from_snapshot

    # 64x64 heightfield: left half is elevated hill (Z=200), right half is submerged riverbed (Z=-100)
    heights = np.full((64, 64), 200.0, dtype=np.float32)
    heights[:, 32:] = -100.0
    ov = VmfEmpiresOverviewSpec(min_bounds_x=-1000.0, max_bounds_x=1000.0, min_bounds_y=1000.0, max_bounds_y=-1000.0)
    snap = VmfMinimapCompileSnapshot(
        overview=ov,
        bounds_min_x=-1000.0,
        bounds_max_x=1000.0,
        bounds_min_y=-1000.0,
        bounds_max_y=1000.0,
        heights=heights,
        # Single huge rectangular water brush covering the ENTIRE map at Z=0
        water_rects=((-1000.0, -1000.0, 1000.0, 1000.0, 0.0),),
    )
    img = _render_minimap_from_snapshot(snap, size_px=128)
    arr = np.asarray(img, dtype=np.float32)
    dry_px = arr[64, 16]    # left side (Z=200 > 0) -> dry green/olive terrain (G > B)
    wet_px = arr[64, 112]   # right side (Z=-100 < 0) -> submerged blue water (B > G)
    assert dry_px[1] > dry_px[2] + 15.0, f"Dry hill was painted blue by buried water brush: {dry_px}"
    assert wet_px[2] > wet_px[1] + 15.0, f"Submerged riverbed did not receive water tint: {wet_px}"


def test_vmf_compile_and_play_never_launches_untitled_or_stale_bsp(tmp_path: Path) -> None:
    """Opening a VMF in a fresh 'untitled' Studio session must resolve the VMF's own map stem and recompile on Compile & Play."""
    from dataclasses import replace

    from PySide6.QtWidgets import QApplication
    from core import ProjectState
    from source.compiler import CompileResult, CompileStage
    from ui.main_window import MainWindow
    from ui.project_controller import ProjectController

    app = QApplication.instance() or QApplication([])
    # Build a fake Empires game_dir containing a stale 'untitled.bsp' (from prior procedural session)
    game_dir = tmp_path / "Empires" / "empires"
    maps_dir = game_dir / "maps"
    maps_dir.mkdir(parents=True)
    (game_dir / "gameinfo.txt").write_text(
        '"GameInfo" { FileSystem { SearchPaths { game |gameinfo_path|. } } }\n',
        encoding="utf-8",
    )
    (game_dir.parent / "hl2.exe").write_bytes(b"stub")
    (maps_dir / "untitled.bsp").write_bytes(b"VBSP" + b"\x00" * 64)

    vmf_path = _write_empires_test_vmf(tmp_path, name="emp_donmegel_test")
    win = MainWindow(
        ProjectController(ProjectState(map_name="untitled", map_width_hu=8192.0, map_height_hu=8192.0)),
        game_dir=game_dir,
        host_platform="Windows",
    )
    try:
        pres = win._vmf_presenter
        assert pres.open_vmf_scene(vmf_path, use_disk_cache=False) is True
        pres.wait_for_io()
        app.processEvents()

        # 1) When only untitled.bsp exists on disk, VMF launch plan MUST NOT fall back to 'untitled'
        assert win._workspace.current_empires_launch_plan() is None

        # 2) Even if an old compiled BSP for this VMF already exists on disk, fresh-open Compile & Play
        #    must resolve the VMF stem ('emp_donmegel_test_mapire'), show 'Compile && Play', and trigger compile!
        stale_vmf_bsp = maps_dir / "emp_donmegel_test_mapire.bsp"
        stale_vmf_bsp.write_bytes(b"VBSP" + b"\x00" * 64)
        win._refresh()
        plan = win._workspace.current_empires_launch_plan()
        assert plan is not None and plan.available
        assert plan.map_name == "emp_donmegel_test_mapire"
        assert win._actions["compile_and_play"].text() == "Compile && Play"

        compiled_called = []
        launched_called = []
        win._export_presenter.compile_vmf_scene = lambda: compiled_called.append(True)  # type: ignore[method-assign]
        win._export_presenter.launch_map_in_empires = lambda: launched_called.append(True)  # type: ignore[method-assign]
        win._export_presenter.compile_and_play()
        assert compiled_called == [True]
        assert launched_called == []

        # 3) After an actual compile succeeds in this session (with no edits since), Compile & Play switches
        #    to 'Play in Empires' and launches directly without recompiling!
        ok_res = CompileResult(True, CompileStage.VRAD, 0, (), "", "", stale_vmf_bsp, 1.0, ())
        win._workspace.session.update_artifacts(
            replace(
                win._workspace.session.artifacts,
                starter_compile_result=ok_res,
                deployed_bsp_path=stale_vmf_bsp,
                compile_target="starter",
            )
        )
        win._refresh()
        assert win._actions["compile_and_play"].text() == "Play in Empires"
        win._export_presenter.compile_and_play()
        assert launched_called == [True]
    finally:
        win._vmf_presenter.shutdown()
        win.close()
        app.processEvents()


