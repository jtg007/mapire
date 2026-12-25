"""Comprehensive Dual-Backend (native + python) & Real-Wine Acceptance Suite for Etappe 4b.

Verifies all 3 real-time Compiler & Gameplay Guardians plus Studio UI, Ctrl+K,
Live/Headless MCP, and real Wine ``vbsp.exe`` ground-truth parity:
1. VIS-Splitter Detection & 0-False-Positive Sealer Protection Shield + 1-Click
   ``func_detail`` healing (overlay + base-VMF thaw+tie in 1x Ctrl+Z).
2. Pre-Compile ``func_areaportal`` Seal Guardian (``AREAPORTAL_BYPASS_LEAK`` +
   ``bypass_path_hu`` when doorway post is ``func_detail`` -> ``SEALED_OK`` once
   ``worldspawn``) confirmed 1:1 against real Wine ``vbsp.exe`` in ``tmp_path``.
3. Instant Live Leak Radar vs. Source ``vbsp.exe`` truth: 64x64 floor hole covered
   ONLY by a Displacement or ``func_detail`` lid -> detected immediately with
   ``leak_path_hu`` passing through the hole -> ``has_leak=False`` once plugged with
   ``worldspawn`` — confirmed 1:1 against real Wine ``vbsp.exe`` (``.lin`` before,
   0 leaks after), plus ``ENTITY_OUTSIDE_WORLD``, separate ``sky_camera`` compartment,
   and Cordon 6-slab sealing.
4. Live Empires 2.39 Vehicle Clearance, Ramp Slope & Local ``EMPIRES_INGAME`` Build
   Gauge: 240x180 gate reports exact ``nf_heavy`` deficit (24x16 HU) while ``infantry``
   gets ``PASS``; widening via ``push_pull_brush_face`` to 320x224 immediately flips
   ``nf_heavy`` to ``PASS`` agreeing 1:1 with ``mapire_probe_tactics_and_vehicle``;
   42 deg ramp -> ``TOO_STEEP`` red and 16 deg ramp -> ``PASS`` green.
5. Studio UI (``Check`` tab ``StudioGuardiansCard``), ``Ctrl+K``, Headless Warm &
   Live Studio TCP Bridge ``mapire_run_studio_guardians``, ``mapire://scene/check_report``,
   and ACID ``fix_vis_splitters_to_detail`` (1x Ctrl+Z).
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, TypeVar

import pytest
from PySide6.QtWidgets import QApplication

from core import (
    Base,
    BrushEntityRecord,
    Faction,
    OpeningSpec,
    ProjectState,
    Resource,
    SymmetryMode,
    TerrainSettings,
    TerrainStyle,
    WallShape,
    ensure_valid,
    generate_terrain,
    make_box_brush,
    make_oriented_box_brush,
    make_wedge_brush,
    punch_brush_opening,
    push_pull_brush_face,
)
from core.layout import Point2D
from core.prop_zones import FoliageEraseStroke
from core.agent_tactics_probe import probe_tactics_and_vehicle
from core.clearance_gauge import (
    evaluate_clearance_gauge_for_procedural,
    evaluate_scene_clearance_gauge,
)
from core.live_bridge_protocol import SESSIONS_DIR_ENV_VAR
from core.live_leak_radar import (
    LeakEntitySeed,
    scan_live_leaks,
    scan_live_leaks_for_vmf,
)
from core.native_backend import active_native_backend, reset_native_backend_cache
from core.scene.vmf_cordon import VmfCordonBox
from core.vis_and_portal_guardian import (
    build_fix_vis_splitters_procedural,
    build_fix_vis_splitters_vmf,
    scan_areaportal_seals,
    scan_areaportal_seals_for_vmf,
    scan_vis_splitters,
    scan_vis_splitters_for_vmf,
)
from source.compiler import (
    CompileProfile,
    VBSPCompileService,
    current_host_platform,
    resolve_vbsp_launcher,
)
from source.export_and_compile_service import ExportAndCompileService, VmfSceneCompilePrepRequest
from source.game_paths import find_empires_game_dir, find_vbsp_executable, is_empires_game_dir
from source.vmf_scene import load_vmf_scene
from tools.mapire_mcp import MapireMcpServer
from ui.command_palette_service import CommandPaletteService, PaletteContext, build_studio_builtin_commands
from ui.main_window import MainWindow
from ui.project_controller import ProjectController, new_project_state
from ui.studio_guardians_ops import (
    fix_vis_splitters_ui,
    run_studio_guardians_scan_ui,
    toggle_clearance_gauge_ui,
)

T = TypeVar("T")

STOCK_CONCRETE = "COMMON/CONCRETE/CONCRETEWALL03"
STOCK_SKY = "TOOLS/TOOLSSKYBOX"
STOCK_NODRAW = "TOOLS/TOOLSNODRAW"
STOCK_AREAPORTAL = "TOOLS/TOOLSAREAPORTAL"
STOCK_SKYNAME = "empsky_day1"


@pytest.fixture
def backend_mode(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    mode = str(request.param)
    monkeypatch.setenv("MAPIRE_BACKEND", mode)
    reset_native_backend_cache()
    if mode == "native" and active_native_backend() != "native":
        pytest.skip("Native Rust backend not installed in this environment")
    assert active_native_backend() == mode
    yield mode
    reset_native_backend_cache()


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["mapire-etappe4b-test"])
    assert isinstance(app, QApplication)
    return app


def _run_while_pumping_qt(app: QApplication, fn: Callable[[], T], *, timeout_s: float = 20.0) -> T:
    holder: dict[str, Any] = {}
    done = threading.Event()

    def _worker() -> None:
        try:
            holder["result"] = fn()
        except BaseException as exc:  # noqa: BLE001
            holder["error"] = exc
        finally:
            done.set()

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    deadline = time.monotonic() + timeout_s
    while not done.is_set():
        app.processEvents()
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for Qt live bridge response")
        time.sleep(0.005)
    th.join(timeout=2.0)
    app.processEvents()
    if "error" in holder:
        raise holder["error"]
    return holder["result"]


def _box_solid_vmf(
    solid_id: int,
    side_base: int,
    x0: int,
    y0: int,
    z0: int,
    x1: int,
    y1: int,
    z1: int,
    material: str,
    *,
    top_disp_power: int | None = None,
) -> str:
    planes = (
        f"({x0} {y1} {z1}) ({x1} {y1} {z1}) ({x1} {y0} {z1})",
        f"({x0} {y0} {z0}) ({x1} {y0} {z0}) ({x1} {y1} {z0})",
        f"({x0} {y1} {z1}) ({x0} {y0} {z1}) ({x0} {y0} {z0})",
        f"({x1} {y1} {z0}) ({x1} {y0} {z0}) ({x1} {y0} {z1})",
        f"({x1} {y1} {z1}) ({x0} {y1} {z1}) ({x0} {y1} {z0})",
        f"({x1} {y0} {z0}) ({x0} {y0} {z0}) ({x0} {y0} {z1})",
    )
    axes = (
        ("[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        ("[1 0 0 0] 0.25", "[0 -1 0 0] 0.25"),
        ("[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        ("[0 1 0 0] 0.25", "[0 0 -1 0] 0.25"),
        ("[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
        ("[1 0 0 0] 0.25", "[0 0 -1 0] 0.25"),
    )
    disp_str = ""
    if top_disp_power is not None:
        sz = (1 << top_disp_power) + 1
        t_cells = 1 << top_disp_power
        n_rows = "\n".join(f'\t\t\t\t"row{r}" "{" ".join(["0 0 1"] * sz)}"' for r in range(sz))
        z_rows = "\n".join(f'\t\t\t\t"row{r}" "{" ".join(["0"] * sz)}"' for r in range(sz))
        z3_rows = "\n".join(f'\t\t\t\t"row{r}" "{" ".join(["0 0 0"] * sz)}"' for r in range(sz))
        t_rows = "\n".join(f'\t\t\t\t"row{r}" "{" ".join(["0"] * (2 * t_cells))}"' for r in range(t_cells))
        disp_str = f"""
\t\t\tdispinfo
\t\t\t{{
\t\t\t\t"power" "{top_disp_power}"
\t\t\t\t"startposition" "[{x0} {y0} {z1}]"
\t\t\t\t"elevation" "0"
\t\t\t\t"subdiv" "0"
\t\t\t\tnormals
\t\t\t\t{{
{n_rows}
\t\t\t\t}}
\t\t\t\tdistances
\t\t\t\t{{
{z_rows}
\t\t\t\t}}
\t\t\t\toffsets
\t\t\t\t{{
{z3_rows}
\t\t\t\t}}
\t\t\t\toffset_normals
\t\t\t\t{{
{n_rows}
\t\t\t\t}}
\t\t\t\talphas
\t\t\t\t{{
{z_rows}
\t\t\t\t}}
\t\t\t\ttriangle_tags
\t\t\t\t{{
{t_rows}
\t\t\t\t}}
\t\t\t\tallowed_verts
\t\t\t\t{{
\t\t\t\t\t"10" "-1 -1 -1 -1 -1 -1 -1 -1 -1 -1"
\t\t\t\t}}
\t\t\t}}"""

    sides = []
    for k, (pl, (ua, va)) in enumerate(zip(planes, axes)):
        mat_use = material if (top_disp_power is None or k == 0) else STOCK_NODRAW
        extra = disp_str if (k == 0 and top_disp_power is not None) else ""
        sides.append(
            f"""\t\tside
\t\t{{
\t\t\t"id" "{side_base + k}"
\t\t\t"plane" "{pl}"
\t\t\t"material" "{mat_use}"
\t\t\t"uaxis" "{ua}"
\t\t\t"vaxis" "{va}"
\t\t\t"rotation" "0"
\t\t\t"lightmapscale" "32"
\t\t\t"smoothing_groups" "0"{extra}
\t\t}}"""
        )
    return f"""\tsolid
\t{{
\t\t"id" "{solid_id}"
{chr(10).join(sides)}
\t}}"""


def _write_two_room_areaportal_vmf(
    path: Path,
    *,
    left_post_is_detail: bool,
    with_base_vis_splitter: bool = False,
) -> Path:
    """Write a sealed two-room VMF with a doorway func_areaportal (optional func_detail post & base VIS splitter)."""
    world_solids: list[str] = [
        _box_solid_vmf(10, 100, -512, -512, -32, 512, 512, 0, STOCK_CONCRETE),  # floor
        _box_solid_vmf(11, 110, -512, -512, 256, 512, 512, 288, STOCK_SKY),  # ceiling
        _box_solid_vmf(12, 120, -544, -512, -32, -512, 512, 288, STOCK_CONCRETE),  # west
        _box_solid_vmf(13, 130, 512, -512, -32, 544, 512, 288, STOCK_CONCRETE),  # east
        _box_solid_vmf(14, 140, -512, -544, -32, 512, -512, 288, STOCK_CONCRETE),  # south
        _box_solid_vmf(15, 150, -512, 512, -32, 512, 544, 288, STOCK_CONCRETE),  # north
        # Partition wall at Y in [-16, 0] with doorway X in [-64, 64], Z in [0, 128]
        _box_solid_vmf(16, 160, 64, -16, 0, 512, 0, 256, STOCK_CONCRETE),  # right post (worldspawn)
        _box_solid_vmf(17, 170, -64, -16, 128, 64, 0, 256, STOCK_CONCRETE),  # lintel (worldspawn)
    ]
    entities: list[str] = []

    if left_post_is_detail:
        entities.append(
            f"""entity
{{
\t"id" "501"
\t"classname" "func_detail"
{_box_solid_vmf(18, 180, -512, -16, 0, -64, 0, 256, STOCK_CONCRETE)}
}}"""
        )
    else:
        world_solids.append(_box_solid_vmf(18, 180, -512, -16, 0, -64, 0, 256, STOCK_CONCRETE))

    if with_base_vis_splitter:
        # Small 24x24x128 worldspawn interior decorative pillar (NOT bordering areaportal or outer shell!)
        world_solids.append(_box_solid_vmf(19, 190, -256, 224, 0, -232, 248, 128, STOCK_CONCRETE))

    # func_areaportal filling the doorway X=[-64, 64], Y=[-12, -4], Z=[0, 128]
    entities.append(
        f"""entity
{{
\t"id" "502"
\t"classname" "func_areaportal"
\t"StartOpen" "1"
{_box_solid_vmf(20, 200, -64, -12, 0, 64, -4, 128, STOCK_AREAPORTAL)}
}}"""
    )

    # Interior entities in both rooms + Empires core entities
    entities.append(
        """entity
{
\t"id" "600"
\t"classname" "emp_info_player_imp"
\t"origin" "0 -256 32"
\t"angles" "0 90 0"
}
entity
{
\t"id" "601"
\t"classname" "emp_info_player_nf"
\t"origin" "0 256 32"
\t"angles" "0 270 0"
}
entity
{
\t"id" "602"
\t"classname" "env_fog_controller"
\t"origin" "0 0 192"
\t"fogenable" "1"
\t"spawnflags" "1"
\t"fogstart" "2048"
\t"fogend" "16384"
\t"farz" "65536"
}
entity
{
\t"id" "603"
\t"classname" "light_environment"
\t"origin" "0 0 224"
\t"angles" "0 45 0"
\t"pitch" "-45"
\t"_light" "255 245 225 450"
\t"_ambient" "120 140 175 180"
}"""
    )

    text = f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "8419"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}}
world
{{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "{STOCK_SKYNAME}"
{chr(10).join(world_solids)}
}}
{chr(10).join(entities)}
"""
    path.write_text(text, encoding="utf-8")
    return path


def _write_floor_hole_vmf(
    path: Path,
    *,
    hole_cover: str,  # "displacement" | "func_detail" | "worldspawn"
) -> Path:
    """Write a sealed chamber [-256..256]^2 x [0..256] with a 64x64 floor hole covered by *hole_cover*."""
    world_solids: list[str] = [
        # 4 worldspawn floor slabs surrounding the 64x64 hole X in [-32, 32], Y in [-32, 32], Z in [-16, 0]
        _box_solid_vmf(10, 100, -256, -256, -16, -32, 256, 0, STOCK_CONCRETE),
        _box_solid_vmf(11, 110, 32, -256, -16, 256, 256, 0, STOCK_CONCRETE),
        _box_solid_vmf(12, 120, -32, -256, -16, 32, -32, 0, STOCK_CONCRETE),
        _box_solid_vmf(13, 130, -32, 32, -16, 32, 256, 0, STOCK_CONCRETE),
        # Ceiling & 4 outer walls (16 HU thick)
        _box_solid_vmf(14, 140, -256, -256, 256, 256, 256, 272, STOCK_SKY),
        _box_solid_vmf(15, 150, -272, -256, -16, -256, 256, 272, STOCK_CONCRETE),
        _box_solid_vmf(16, 160, 256, -256, -16, 272, 256, 272, STOCK_CONCRETE),
        _box_solid_vmf(17, 170, -256, -272, -16, 256, -256, 272, STOCK_CONCRETE),
        _box_solid_vmf(18, 180, -256, 256, -16, 256, 272, 272, STOCK_CONCRETE),
    ]
    entities: list[str] = []

    if hole_cover == "displacement":
        world_solids.append(_box_solid_vmf(19, 190, -32, -32, -16, 32, 32, 0, STOCK_CONCRETE, top_disp_power=3))
    elif hole_cover == "func_detail":
        entities.append(
            f"""entity
{{
\t"id" "501"
\t"classname" "func_detail"
{_box_solid_vmf(19, 190, -32, -32, -16, 32, 32, 0, STOCK_CONCRETE)}
}}"""
        )
    elif hole_cover == "worldspawn":
        world_solids.append(_box_solid_vmf(19, 190, -32, -32, -16, 32, 32, 0, STOCK_CONCRETE))

    entities.append(
        """entity
{
\t"id" "600"
\t"classname" "emp_info_player_imp"
\t"origin" "128 128 48"
\t"angles" "0 180 0"
}
entity
{
\t"id" "601"
\t"classname" "env_fog_controller"
\t"origin" "0 0 192"
\t"fogenable" "1"
\t"spawnflags" "1"
\t"fogstart" "2048"
\t"fogend" "16384"
\t"farz" "65536"
}"""
    )

    text = f"""versioninfo
{{
\t"editorversion" "400"
\t"editorbuild" "8419"
\t"mapversion" "1"
\t"formatversion" "100"
\t"prefab" "0"
}}
world
{{
\t"id" "1"
\t"mapversion" "1"
\t"classname" "worldspawn"
\t"skyname" "{STOCK_SKYNAME}"
{chr(10).join(world_solids)}
}}
{chr(10).join(entities)}
"""
    path.write_text(text, encoding="utf-8")
    return path


def _require_wine_vbsp_toolchain() -> tuple[Path, Path, Any]:
    game_dir = find_empires_game_dir()
    if game_dir is None or not is_empires_game_dir(game_dir):
        pytest.skip("Empires game directory not available on this machine")
    vbsp_exe = find_vbsp_executable(game_dir)
    if vbsp_exe is None:
        pytest.skip("vbsp.exe not available")
    launcher = resolve_vbsp_launcher(vbsp_exe, host_platform=current_host_platform())
    if not launcher.available:
        pytest.skip(f"Wine/compiler launcher not ready: {launcher.diagnostic_message}")
    return game_dir, vbsp_exe, launcher


def _run_real_wine_vbsp(
    vmf_path: Path,
    *,
    overlay: Any,
    game_dir: Path,
    vbsp_exe: Path,
    launcher: Any,
    stage_dir: Path,
    scene_name: str,
    reject_leaks: bool = False,
) -> tuple[Any, str, Path | None, Path | None]:
    svc = ExportAndCompileService()
    prep = svc.prepare_vmf_scene_compile(
        VmfSceneCompilePrepRequest(
            scene_name=scene_name,
            source_vmf_path=vmf_path,
            overlay=overlay,
            compiler_executable=vbsp_exe,
            game_dir=game_dir,
            compile_profile=CompileProfile.QUICK_HDR,
            staging_base_dir=stage_dir,
            configured_launcher=launcher.launcher,
            host_platform=current_host_platform(),
        )
    )
    assert prep.success is True and prep.job is not None
    req = replace(prep.job.vbsp_request, reject_leaks=reject_leaks)
    res = VBSPCompileService().compile(req)
    log = f"{res.stdout}\n{res.stderr}"
    bsp = res.output_bsp_path
    prt = bsp.with_suffix(".prt") if bsp is not None else None
    lin = bsp.with_suffix(".lin") if bsp is not None else None
    return res, log, prt, lin


# ======================================================================
# 1. VIS-Splitter Detection, Sealer Shield & 1-Click Healing (Dual-Backend)
# ======================================================================


@pytest.mark.parametrize("backend_mode", ["native", "python"], indirect=True)
def test_vis_splitter_detection_sealer_shield_and_1click_heal_dual_backend(
    backend_mode: str,
    tmp_path: Path,
) -> None:
    """35-deg rotated pillar flagged; skybox/nodraw/areaportal-frame = 0 false positives; 1x Ctrl+Z heals both."""
    vmf = _write_two_room_areaportal_vmf(
        tmp_path / f"vis_test_{backend_mode}.vmf",
        left_post_is_detail=False,
        with_base_vis_splitter=True,
    )
    be = load_vmf_scene(vmf, use_disk_cache=False, load_sidecar=False)

    ang = math.radians(35.0)
    u_vec = (math.cos(ang), math.sin(ang), 0.0)
    v_vec = (-math.sin(ang), math.cos(ang), 0.0)
    w_vec = (0.0, 0.0, 1.0)
    overlay_bad_pillar = make_oriented_box_brush(
        "ov_rotated_pillar",
        (240.0, 224.0, 0.0),
        u_vec,
        v_vec,
        w_vec,
        32.0,
        32.0,
        128.0,
        material=STOCK_CONCRETE,
        target_class="worldspawn",
    )
    nodraw_vis_sealer = make_box_brush(
        "ov_nodraw_vis_sealer",
        (160.0, -256.0, 0.0),
        (176.0, -128.0, 160.0),
        material=STOCK_NODRAW,
        target_class="worldspawn",
    )
    hint_brush = make_box_brush(
        "ov_hint_ctrl",
        (-256.0, -256.0, 192.0),
        (256.0, -240.0, 208.0),
        material="tools/toolshint",
        target_class="worldspawn",
    )
    be.apply_overlay(
        be.overlay.with_brushes_and_entities(
            (overlay_bad_pillar, nodraw_vis_sealer, hint_brush),
            (),
        ),
        record_history=True,
    )

    report = scan_vis_splitters_for_vmf(be)
    flagged_ids = {f.target_id for f in report.findings}
    # Both the 35-deg overlay pillar and the 24x24x128 base-VMF pillar are caught!
    assert flagged_ids == {"ov_rotated_pillar", "base_solid:19"}, f"Unexpected VIS findings: {flagged_ids}"
    # 0 false positives on skybox ceiling (#11), outer walls (#10..15), areaportal frames (#16,#17,#18), nodraw sealer, hint!
    for safe_id in (
        "base_solid:10",
        "base_solid:11",
        "base_solid:16",
        "base_solid:17",
        "base_solid:18",
        "ov_nodraw_vis_sealer",
        "ov_hint_ctrl",
    ):
        assert safe_id not in flagged_ids

    # Attempt to force-fix a protected areaportal frame solid (#16) & skybox (#11) -> MUST BE REFUSED!
    refused = build_fix_vis_splitters_vmf(be, target_ids=("base_solid:16", "base_solid:11", "ov_nodraw_vis_sealer"))
    assert refused.changed is False
    assert set(refused.skipped_protected_ids) == {"base_solid:16", "base_solid:11", "ov_nodraw_vis_sealer"}

    # 1-Click heal ALL flagged splitters (overlay + base-VMF) in 1 atomic Undo step!
    undo_before = be.history.undo_depth
    fix = build_fix_vis_splitters_vmf(be, target_ids="all_flagged")
    assert fix.changed is True and fix.next_doc is not None
    assert fix.converted_brush_ids == ("ov_rotated_pillar",)
    assert fix.thawed_base_solid_ids == (19,)
    be.apply_overlay(fix.next_doc, record_history=True)
    assert be.history.undo_depth == undo_before + 1

    # Re-scan: 0 VIS splitters remain!
    after = scan_vis_splitters_for_vmf(be)
    assert after.splitter_count == 0
    assert 19 in be.overlay.replaced_world_solid_ids
    ov_after = next(b for b in be.overlay.convex_brushes if b.brush_id == "ov_rotated_pillar")
    assert ov_after.target_class == "func_detail"

    # 1x Ctrl+Z Undo restores BOTH overlay splitter and base-VMF solid 1:1!
    assert be.undo() is True
    assert 19 not in be.overlay.replaced_world_solid_ids
    restored = scan_vis_splitters_for_vmf(be)
    assert {f.target_id for f in restored.findings} == {"ov_rotated_pillar", "base_solid:19"}


# ======================================================================
# 2. Areaportal Bypass Leak Proof + Real-Wine vbsp.exe Counter-Proof
# ======================================================================


@pytest.mark.parametrize("backend_mode", ["native", "python"], indirect=True)
def test_areaportal_bypass_leak_and_sealed_dual_backend(backend_mode: str, tmp_path: Path) -> None:
    """func_detail doorframe post -> AREAPORTAL_BYPASS_LEAK + bypass_path_hu; worldspawn -> SEALED_OK."""
    vmf_leaky = _write_two_room_areaportal_vmf(tmp_path / f"ap_leaky_{backend_mode}.vmf", left_post_is_detail=True)
    be_leaky = load_vmf_scene(vmf_leaky, use_disk_cache=False, load_sidecar=False)
    rep_leaky = scan_areaportal_seals_for_vmf(be_leaky)
    assert rep_leaky.portal_count == 1
    assert rep_leaky.leak_count == 1
    f0 = rep_leaky.findings[0]
    assert f0.status == "AREAPORTAL_BYPASS_LEAK"
    assert len(f0.bypass_path_hu) >= 3
    assert "base_solid:18" in f0.offending_detail_ids

    vmf_sealed = _write_two_room_areaportal_vmf(tmp_path / f"ap_sealed_{backend_mode}.vmf", left_post_is_detail=False)
    be_sealed = load_vmf_scene(vmf_sealed, use_disk_cache=False, load_sidecar=False)
    rep_sealed = scan_areaportal_seals_for_vmf(be_sealed)
    assert rep_sealed.portal_count == 1
    assert rep_sealed.all_sealed is True
    assert rep_sealed.findings[0].status == "SEALED_OK"

    # Degenerate one-sided portal embedded inside solid worldspawn -> AREAPORTAL_DEGENERATE_ONE_SIDED
    solid_block = make_box_brush("solid_all", (-256, -256, 0), (256, 256, 256), target_class="worldspawn")
    buried_ap = replace(
        make_box_brush("ap_buried", (-32, -8, 64), (32, 8, 160), material=STOCK_AREAPORTAL, target_class="func_detail"),
        brush_entity_id="be_ap_buried",
    )
    rep_deg = scan_areaportal_seals(
        convex_brushes=(solid_block, buried_ap),
        brush_entities=(BrushEntityRecord("be_ap_buried", "func_areaportal"),),
    )
    assert rep_deg.findings[0].status == "AREAPORTAL_DEGENERATE_ONE_SIDED"


def test_areaportal_guardian_matches_real_wine_vbsp(tmp_path: Path) -> None:
    """Real Wine vbsp.exe counter-proof: func_detail post leaks areaportal; worldspawn post compiles 0 errors + PRT1."""
    game_dir, vbsp_exe, launcher = _require_wine_vbsp_toolchain()

    # 1) Leaky case (left post = func_detail)
    vmf_leaky = _write_two_room_areaportal_vmf(tmp_path / "emp_ap_leaky_wine.vmf", left_post_is_detail=True)
    be_leaky = load_vmf_scene(vmf_leaky, game_dir=game_dir, use_disk_cache=False, load_sidecar=False)
    guardian_leaky = scan_areaportal_seals_for_vmf(be_leaky)
    assert guardian_leaky.findings[0].status == "AREAPORTAL_BYPASS_LEAK"

    _res_l, log_l, _prt_l, _lin_l = _run_real_wine_vbsp(
        vmf_leaky,
        overlay=be_leaky.overlay,
        game_dir=game_dir,
        vbsp_exe=vbsp_exe,
        launcher=launcher,
        stage_dir=tmp_path / "stage_ap_leaky",
        scene_name="emp_ap_leaky_wine",
        reject_leaks=False,
    )
    assert "areaportal" in log_l.lower() and "two areas" in log_l.lower(), (
        f"Expected VBSP areaportal two-areas leak in log:\n{log_l[-2500:]}"
    )

    # 2) Sealed case (left post = worldspawn)
    vmf_sealed = _write_two_room_areaportal_vmf(tmp_path / "emp_ap_sealed_wine.vmf", left_post_is_detail=False)
    be_sealed = load_vmf_scene(vmf_sealed, game_dir=game_dir, use_disk_cache=False, load_sidecar=False)
    guardian_sealed = scan_areaportal_seals_for_vmf(be_sealed)
    assert guardian_sealed.all_sealed is True

    res_s, log_s, prt_s, lin_s = _run_real_wine_vbsp(
        vmf_sealed,
        overlay=be_sealed.overlay,
        game_dir=game_dir,
        vbsp_exe=vbsp_exe,
        launcher=launcher,
        stage_dir=tmp_path / "stage_ap_sealed",
        scene_name="emp_ap_sealed_wine",
        reject_leaks=True,
    )
    assert res_s.return_code == 0 and res_s.success is True, f"VBSP failed:\n{log_s[-2500:]}"
    assert "two areas" not in log_s.lower()
    assert lin_s is not None and not lin_s.exists()
    assert prt_s is not None and prt_s.is_file() and prt_s.read_text(encoding="utf-8", errors="replace").startswith("PRT1")


# ======================================================================
# 3. Instant Live Leak Radar vs. Real-Wine vbsp.exe Truth
# ======================================================================


@pytest.mark.parametrize("backend_mode", ["native", "python"], indirect=True)
def test_live_leak_radar_displacement_detail_cordon_skycam_dual_backend(
    backend_mode: str,
    tmp_path: Path,
) -> None:
    """64x64 floor hole covered ONLY by Displacement or func_detail leaks; worldspawn seals; sky_camera & cordon work."""
    # A) Displacement over 64x64 hole MUST still leak!
    vmf_disp = _write_floor_hole_vmf(tmp_path / f"hole_disp_{backend_mode}.vmf", hole_cover="displacement")
    be_disp = load_vmf_scene(vmf_disp, use_disk_cache=False, load_sidecar=False)
    r_disp = scan_live_leaks_for_vmf(be_disp)
    assert r_disp.has_leak is True and r_disp.code == "VOID_LEAK"
    assert r_disp.leak_exit_hu is not None
    assert -48.0 <= r_disp.leak_exit_hu[0] <= 48.0 and -48.0 <= r_disp.leak_exit_hu[1] <= 48.0
    assert r_disp.to_leak_pointfile() is not None

    # B) func_detail lid over 64x64 hole MUST still leak!
    vmf_det = _write_floor_hole_vmf(tmp_path / f"hole_det_{backend_mode}.vmf", hole_cover="func_detail")
    be_det = load_vmf_scene(vmf_det, use_disk_cache=False, load_sidecar=False)
    r_det = scan_live_leaks_for_vmf(be_det)
    assert r_det.has_leak is True and r_det.code == "VOID_LEAK"
    assert r_det.leak_exit_hu is not None
    assert -48.0 <= r_det.leak_exit_hu[0] <= 48.0 and -48.0 <= r_det.leak_exit_hu[1] <= 48.0

    # C) Plugging with overlay worldspawn slab seals instantly!
    plug = make_box_brush("plug_world", (-32, -32, -16), (32, 32, 0), material=STOCK_CONCRETE, target_class="worldspawn")
    be_det.apply_overlay(be_det.overlay.with_brushes_and_entities((plug,), ()), record_history=True)
    r_plugged = scan_live_leaks_for_vmf(be_det)
    assert r_plugged.has_leak is False and r_plugged.code == "SEALED_OK"

    # D) Active Cordon 6-slab box seals even the un-plugged displacement hole inside Cordon!
    cordon = VmfCordonBox(min_xyz=(-320.0, -320.0, -64.0), max_xyz=(320.0, 320.0, 320.0), enabled=True)
    be_disp.apply_overlay(be_disp.overlay.with_cordon(cordon), record_history=True)
    r_cordon = scan_live_leaks_for_vmf(be_disp)
    assert r_cordon.has_leak is False and r_cordon.cordon_active is True

    # E) Separate sealed sky_camera 3D skybox box treated cleanly as its own compartment!
    sky_room = (
        make_box_brush("sky_fl", (1024, -128, -16), (1280, 128, 0), material=STOCK_SKY, target_class="worldspawn"),
        make_box_brush("sky_ce", (1024, -128, 256), (1280, 128, 272), material=STOCK_SKY, target_class="worldspawn"),
        make_box_brush("sky_w", (1008, -128, -16), (1024, 128, 272), material=STOCK_SKY, target_class="worldspawn"),
        make_box_brush("sky_e", (1280, -128, -16), (1296, 128, 272), material=STOCK_SKY, target_class="worldspawn"),
        make_box_brush("sky_s", (1024, -144, -16), (1280, -128, 272), material=STOCK_SKY, target_class="worldspawn"),
        make_box_brush("sky_n", (1024, 128, -16), (1280, 144, 272), material=STOCK_SKY, target_class="worldspawn"),
    )
    r_comp = scan_live_leaks(
        convex_brushes=(plug, *sky_room),
        base_solids=be_det.base_data.base_solids,
        entities=(
            LeakEntitySeed("sp1", "emp_info_player_imp", (128.0, 128.0, 48.0), compartment="playable"),
            LeakEntitySeed("skycam", "sky_camera", (1152.0, 0.0, 128.0), compartment="sky_camera"),
        ),
    )
    assert r_comp.has_leak is False and r_comp.compartment_count == 2

    # F) Entity strictly outside worldspawn bounds -> ENTITY_OUTSIDE_WORLD
    r_out = scan_live_leaks(
        convex_brushes=(plug,),
        base_solids=be_det.base_data.base_solids,
        entities=(LeakEntitySeed("stray", "light", (1800.0, 0.0, 64.0)),),
    )
    assert r_out.has_leak is True and r_out.code == "ENTITY_OUTSIDE_WORLD"


def test_live_leak_radar_matches_real_wine_vbsp(tmp_path: Path) -> None:
    """Real Wine vbsp.exe counter-proof: Displacement over 64x64 hole writes .lin; worldspawn plug yields 0 leaks."""
    game_dir, vbsp_exe, launcher = _require_wine_vbsp_toolchain()

    vmf_disp = _write_floor_hole_vmf(tmp_path / "emp_hole_disp_wine.vmf", hole_cover="displacement")
    sha_before = hashlib.sha256(vmf_disp.read_bytes()).hexdigest()
    be_disp = load_vmf_scene(vmf_disp, game_dir=game_dir, use_disk_cache=False, load_sidecar=False)

    # Radar catches the leak BEFORE compile
    r_before = scan_live_leaks_for_vmf(be_disp)
    assert r_before.has_leak is True and r_before.code == "VOID_LEAK"

    # Real Wine vbsp.exe confirms the exact leak (.lin written!)
    _res_l, log_l, _prt_l, lin_l = _run_real_wine_vbsp(
        vmf_disp,
        overlay=be_disp.overlay,
        game_dir=game_dir,
        vbsp_exe=vbsp_exe,
        launcher=launcher,
        stage_dir=tmp_path / "stage_leak_before",
        scene_name="emp_hole_disp_wine",
        reject_leaks=False,
    )
    assert "*** leaked ***" in log_l.lower() or (lin_l is not None and lin_l.is_file()), (
        f"Expected VBSP leak / .lin for displacement-covered floor hole:\n{log_l[-2500:]}"
    )

    # Plug hole with a worldspawn ConvexBrush in overlay -> Radar says SEALED_OK -> Wine vbsp.exe exits rc==0 & 0 leaks!
    plug = make_box_brush("plug_ws", (-32, -32, -16), (32, 32, 0), material=STOCK_CONCRETE, target_class="worldspawn")
    be_disp.apply_overlay(be_disp.overlay.with_brushes_and_entities((plug,), ()), record_history=True)
    r_after = scan_live_leaks_for_vmf(be_disp)
    assert r_after.has_leak is False and r_after.code == "SEALED_OK"

    res_ok, log_ok, prt_ok, lin_ok = _run_real_wine_vbsp(
        vmf_disp,
        overlay=be_disp.overlay,
        game_dir=game_dir,
        vbsp_exe=vbsp_exe,
        launcher=launcher,
        stage_dir=tmp_path / "stage_leak_after",
        scene_name="emp_hole_disp_wine",
        reject_leaks=True,
    )
    assert res_ok.return_code == 0 and res_ok.success is True, f"VBSP failed after plug:\n{log_ok[-2500:]}"
    assert "*** leaked ***" not in log_ok.lower()
    assert lin_ok is not None and not lin_ok.exists()
    assert prt_ok is not None and prt_ok.is_file()
    assert hashlib.sha256(vmf_disp.read_bytes()).hexdigest() == sha_before


# ======================================================================
# 4. Tank Clearance, Ramp Slope, Build-Site & Tactics Probe Parity
# ======================================================================


@pytest.mark.parametrize("backend_mode", ["native", "python"], indirect=True)
def test_clearance_gauge_gate_pushpull_ramps_and_tactics_parity_dual_backend(backend_mode: str) -> None:
    """240x180 gate blocks nf_heavy (24x16 deficit) & passes infantry; 320x224 passes & agrees with tactics probe."""
    ts = TerrainSettings(style=TerrainStyle.FLAT, wall_shape=WallShape.CLIFF, base_pad_radius_hu=512.0, cover_density=0.0)
    base_state = ensure_valid(
        ProjectState(
            map_name="emp_clearance_test",
            seed=7,
            map_width_hu=4096.0,
            map_height_hu=4096.0,
            be_base=Base(Faction.BE, -1400.0, 0.0, radius_hu=512.0),
            nf_base=Base(Faction.NF, 1400.0, 0.0, radius_hu=512.0),
            resources=(
                Resource("r_be", -900.0, 700.0, radius_hu=256.0),
                Resource("r_nf", 900.0, -700.0, radius_hu=256.0),
            ),
            symmetry_mode=SymmetryMode.POINT_180,
            terrain_settings=ts,
            foliage_erase_strokes=(FoliageEraseStroke(points=(Point2D(0.0, 768.0),), radius_hu=640.0),),
        )
    )
    terrain = generate_terrain(base_state)
    gz = float(terrain.heightfield.sample_world(0.0, 0.0))

    wall = make_box_brush("gate_wall", (-480.0, -48.0, gz), (480.0, 48.0, gz + 320.0), material=STOCK_CONCRETE)
    gate_240 = punch_brush_opening(wall, OpeningSpec(width_hu=240.0, height_hu=180.0, face_selector="+y"))
    st_narrow = replace(base_state, convex_brushes=tuple(gate_240))

    rep_nf_narrow = evaluate_clearance_gauge_for_procedural(
        st_narrow, terrain, vehicle="nf_heavy", build_check_building="barracks", build_origin_xy=(0.0, 768.0)
    )
    rep_ref_on_node = evaluate_clearance_gauge_for_procedural(
        st_narrow, terrain, vehicle="nf_heavy", build_check_building="refinery", build_origin_xy=(900.0, -700.0)
    )
    rep_inf_narrow = evaluate_clearance_gauge_for_procedural(st_narrow, terrain, vehicle="infantry")
    c_nf = rep_nf_narrow.chokepoints[0]
    c_inf = rep_inf_narrow.chokepoints[0]
    assert c_nf.status == "BLOCKED"
    assert c_nf.clear_width_hu == pytest.approx(240.0, abs=0.5)
    assert c_nf.clear_height_hu == pytest.approx(180.0, abs=0.5)
    assert c_nf.width_deficit_hu == pytest.approx(24.0, abs=0.5)
    assert c_nf.height_deficit_hu == pytest.approx(16.0, abs=0.5)
    assert c_inf.status == "PASS" and c_inf.passable is True
    assert rep_nf_narrow.build_site is not None and rep_nf_narrow.build_site.valid is True
    assert rep_ref_on_node.build_site is not None and rep_ref_on_node.build_site.valid is True

    # Agreement with mapire_probe_tactics_and_vehicle: nf_heavy CANNOT drive through 240x180 gate!
    probe_narrow = probe_tactics_and_vehicle(
        project_state=st_narrow,
        terrain_result=terrain,
        start_xy=(0.0, -320.0),
        goal_xy=(0.0, 320.0),
        unit="nf_heavy",
        max_time_s=12.0,
        include_check_report=False,
    )
    assert probe_narrow["drive_probe"]["reached_goal"] is False

    # Widen opening via push_pull_brush_face to exact Hangar Gate 320x224!
    widened = []
    for br in gate_240:
        if br.brush_id.endswith("_left"):
            fi = next(i for i, f in enumerate(br.faces) if f.normal[0] < -0.9)
            widened.append(push_pull_brush_face(br, fi, -40.0))
        elif br.brush_id.endswith("_right"):
            fi = next(i for i, f in enumerate(br.faces) if f.normal[0] > 0.9)
            widened.append(push_pull_brush_face(br, fi, -40.0))
        elif br.brush_id.endswith("_lintel"):
            fi = next(i for i, f in enumerate(br.faces) if f.normal[2] < -0.9)
            widened.append(push_pull_brush_face(br, fi, -44.0))
        else:
            widened.append(br)
    st_wide = replace(base_state, convex_brushes=tuple(widened))

    rep_nf_wide = evaluate_clearance_gauge_for_procedural(st_wide, terrain, vehicle="nf_heavy")
    cw = rep_nf_wide.chokepoints[0]
    assert cw.status == "PASS" and cw.passable is True
    assert cw.clear_width_hu == pytest.approx(320.0, abs=0.5)
    assert cw.clear_height_hu == pytest.approx(224.0, abs=0.5)
    assert cw.width_deficit_hu == 0.0 and cw.height_deficit_hu == 0.0

    # Agreement with mapire_probe_tactics_and_vehicle: nf_heavy drives cleanly through 320x224 gate!
    probe_wide = probe_tactics_and_vehicle(
        project_state=st_wide,
        terrain_result=terrain,
        start_xy=(0.0, -320.0),
        goal_xy=(0.0, 320.0),
        unit="nf_heavy",
        max_time_s=20.0,
        include_check_report=False,
    )
    assert probe_wide["drive_probe"]["reached_goal"] is True

    # Ramp slope checks: 42 deg -> TOO_STEEP for nf_heavy & be_comm; 16 deg -> PASS!
    ramp_42 = make_wedge_brush(
        "ramp_42", (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), 256.0, 256.0, 256.0 * math.tan(math.radians(42.0)), ramp_dir="+u"
    )
    ramp_16 = make_wedge_brush(
        "ramp_16", (512, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), 256.0, 256.0, 256.0 * math.tan(math.radians(16.0)), ramp_dir="+u"
    )
    for veh in ("nf_heavy", "be_comm"):
        r_rep = evaluate_scene_clearance_gauge(vehicle=veh, convex_brushes=(ramp_42, ramp_16))
        by_id = {r.brush_id: r for r in r_rep.ramps}
        assert by_id["ramp_42"].status == "TOO_STEEP" and by_id["ramp_42"].slope_deg == pytest.approx(42.0, abs=0.5)
        assert by_id["ramp_16"].status == "PASS" and by_id["ramp_16"].slope_deg == pytest.approx(16.0, abs=0.5)


# ======================================================================
# 5. Live & Headless MCP, check_report, Ctrl+K & Check-Tab UI
# ======================================================================


def test_etappe4b_live_and_headless_mcp_check_report_and_studio_ui(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify mapire_run_studio_guardians, fix_vis_splitters_to_detail, check_report, Ctrl+K & Check-tab UI."""
    app = _ensure_qapp()
    sessions_dir = tmp_path / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv(SESSIONS_DIR_ENV_VAR, str(sessions_dir))

    vmf = _write_two_room_areaportal_vmf(
        tmp_path / "emp_mcp_4b.vmf",
        left_post_is_detail=True,
        with_base_vis_splitter=True,
    )

    # 1) Headless Warm MCP verification
    server_hl = MapireMcpServer(sessions_dir=sessions_dir, default_execution_mode="headless")
    try:
        load_res = server_hl.router.call_tool("mapire_load_or_generate", {"project_path": str(vmf)})
        assert load_res["ok"] is True
        g_hl = server_hl.router.call_tool("mapire_run_studio_guardians", {"vehicle": "nf_heavy"})
        assert g_hl["ok"] is True and g_hl["execution_mode"] == "headless_warm"
        assert g_hl["summary"]["vis_splitter_count"] == 1
        assert g_hl["summary"]["areaportal_leak_count"] == 1
        assert g_hl["summary"]["has_void_leak"] is False

        # mapire://scene/check_report summarizes guardians cleanly!
        chk = server_hl.router.read_resource("mapire://scene/check_report", execution_mode="headless")
        assert chk["guardians"]["vis_splitter_count"] == 1
        assert chk["guardians"]["areaportal_leak_count"] == 1
        assert any(i["code"] == "VIS_SPLITTER" for i in chk["issues"])
        assert any(i["code"] == "AREAPORTAL_BYPASS_LEAK" for i in chk["issues"])

        # ACID batch op fix_vis_splitters_to_detail heals base solid #19 in 1 Undo step!
        batch_res = server_hl.router.call_tool(
            "mapire_apply_scene_batch",
            {"operations": [{"op": "fix_vis_splitters_to_detail", "target_ids": "all_flagged"}]},
        )
        assert batch_res["ok"] is True
        assert batch_res["results"][0]["thawed_base_solid_ids"] == [19]
        g_hl_after = server_hl.router.call_tool("mapire_run_studio_guardians", {})
        assert g_hl_after["summary"]["vis_splitter_count"] == 0
    finally:
        server_hl.dispose()

    # 2) Live Studio TCP Bridge + Check-Tab UI + Ctrl+K verification (fresh VMF without saved sidecar)
    vmf_live = _write_two_room_areaportal_vmf(
        tmp_path / "emp_live_mcp_4b.vmf",
        left_post_is_detail=True,
        with_base_vis_splitter=True,
    )
    win = MainWindow(ProjectController(new_project_state(map_name="emp_live_4b")), game_dir=None)
    win._confirm_discard_if_dirty = lambda: True  # type: ignore[method-assign]
    win._confirm_discard_for_mode = lambda _m: True  # type: ignore[method-assign]
    server_live = MapireMcpServer(sessions_dir=sessions_dir, default_execution_mode="live")
    try:
        assert win.open_vmf_scene(vmf_live, use_disk_cache=False) is True
        win._vmf_presenter.wait_for_io()
        app.processEvents()

        g_live = _run_while_pumping_qt(
            app,
            lambda: server_live.router.call_tool(
                "mapire_run_studio_guardians",
                {"vehicle": "nf_heavy", "apply_viewport_overlays": True},
            ),
        )
        assert g_live["ok"] is True and g_live["execution_mode"] == "live_gui"
        assert g_live["summary"]["vis_splitter_count"] == 1
        assert g_live["summary"]["areaportal_leak_count"] == 1

        # UI scan + 1-click fix via StudioGuardiansCard controller
        ui_scan = run_studio_guardians_scan_ui(win, show_overlays=False)
        assert ui_scan["vis_splitters"]["splitter_count"] == 1
        assert win.vmf_inspector_panel.check_tab.guardians_card.fix_vis_btn.isEnabled() is True

        ui_fix = fix_vis_splitters_ui(win, target_ids="all_flagged")
        assert ui_fix["changed"] is True and ui_fix["thawed_base_solid_ids"] == [19]
        assert win.vmf_inspector_panel.check_tab.guardians_card.fix_vis_btn.isEnabled() is False

        # Toggle clearance gauge via UI helper
        tg = toggle_clearance_gauge_ui(win, enabled=True, vehicle_id="be_heavy")
        assert tg["vehicle_id"] == "be_heavy"
        toggle_clearance_gauge_ui(win, enabled=False)

        # Ctrl+K Command Palette exposes all 4 Etappe 4b guardian commands
        svc = CommandPaletteService()
        svc.register_many(
            build_studio_builtin_commands(is_playtest_active=False, quick_hide_active=False, cutaway_enabled=False)
        )
        ctx = PaletteContext(is_vmf_mode=True, is_3d_view=True, has_selection=False)
        all_ids = {m.command.command_id for m in svc.search("guardian", ctx, limit=20)}
        assert {
            "guardian:scan_all",
            "guardian:fix_vis_splitters",
            "guardian:jump_leak_gap",
            "guardian:toggle_clearance_gauge",
        }.issubset(all_ids)
    finally:
        server_live.dispose()
        win.live_bridge.shutdown()
        win.close()
        app.processEvents()
