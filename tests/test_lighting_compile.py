"""VVIS + VRAD stages of the compile service (D-105): structured results, no real tools."""

from __future__ import annotations

from pathlib import Path
import subprocess

import pytest

from source.compiler import (
    CompileRequestError,
    CompileStage,
    LightingCompileRequest,
    LightingCompileService,
)


def _request(tmp_path: Path, **kwargs) -> LightingCompileRequest:
    bsp = tmp_path / "map.bsp"
    bsp.write_bytes(b"BSP-v1")
    for name in ("vvis.exe", "vrad.exe"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    game = tmp_path / "game"
    game.mkdir()
    (game / "gameinfo.txt").write_text('"GameInfo"\n{\n}\n', encoding="utf-8")
    return LightingCompileRequest(
        bsp_path=bsp,
        vvis_executable=tmp_path / "vvis.exe",
        vrad_executable=tmp_path / "vrad.exe",
        game_path=game,
        launcher=("wine",),
        **kwargs,
    )


def _patch_run(monkeypatch, request, behaviours):
    """behaviours: tool name -> (returncode, stdout, rewrite_bsp)."""

    calls: list[list[str]] = []

    def fake_run(arguments, **kwargs):
        calls.append(list(arguments))
        tool = Path(arguments[1]).stem
        code, out, rewrite = behaviours[tool]
        if rewrite:
            request.bsp_path.write_bytes(request.bsp_path.read_bytes() + tool.encode())
        return subprocess.CompletedProcess(arguments, code, out, "")

    monkeypatch.setattr("source.compiler.lighting.subprocess.run", fake_run)
    return calls


def test_both_stages_succeed_in_order(monkeypatch, tmp_path):
    request = _request(tmp_path)
    calls = _patch_run(monkeypatch, request, {"vvis": (0, "ok", True), "vrad": (0, "ok", True)})

    result = LightingCompileService().compile(request)

    assert result.success
    assert [s.stage for s in result.stages] == [CompileStage.VVIS, CompileStage.VRAD]
    assert result.output_bsp_path == request.bsp_path
    assert calls[0] == ["wine", str(request.vvis_executable), "-fast", "-game", str(request.game_path), "map"]
    assert calls[1][1] == str(request.vrad_executable)
    assert "-fast" not in calls[1]  # D-115: VRAD -fast leaves seam lines on displacement tile edges
    assert "-both" in calls[1]
    assert "-StaticPropLighting" in calls[1] and "-StaticPropPolys" in calls[1]
    assert "-textureshadows" in calls[1]
    assert request.timeout_seconds >= 900.0


def test_vvis_failure_skips_vrad(monkeypatch, tmp_path):
    request = _request(tmp_path)
    calls = _patch_run(monkeypatch, request, {"vvis": (1, "boom", False), "vrad": (0, "", True)})

    result = LightingCompileService().compile(request)

    assert not result.success
    assert len(calls) == 1
    assert result.stages[0].stage is CompileStage.VVIS
    assert result.diagnostics[0].code == "vvis_failed"
    assert result.output_bsp_path is None


def test_unknown_light_specifier_fails_vrad(monkeypatch, tmp_path):
    request = _request(tmp_path)
    _patch_run(monkeypatch, request, {
        "vvis": (0, "", True),
        "vrad": (0, "unknown light specifier type - brightnessHDR", True),
    })

    result = LightingCompileService().compile(request)

    assert not result.success
    assert result.diagnostics[0].code == "vrad_unknown_light_specifier"


def test_success_without_rewrite_is_not_trusted(monkeypatch, tmp_path):
    request = _request(tmp_path)
    _patch_run(monkeypatch, request, {"vvis": (0, "", False), "vrad": (0, "", True)})

    result = LightingCompileService().compile(request)

    assert not result.success
    assert result.diagnostics[0].code == "output_bsp_unchanged"


def test_timeout_is_structured(monkeypatch, tmp_path):
    request = _request(tmp_path)

    def fake_run(arguments, **kwargs):
        raise subprocess.TimeoutExpired(arguments, 1.0, output=b"partial")

    monkeypatch.setattr("source.compiler.lighting.subprocess.run", fake_run)
    result = LightingCompileService().compile(request)

    assert not result.success
    assert result.diagnostics[0].code == "timeout"
    assert result.stages[0].stdout == "partial"


def test_preflight_missing_bsp(tmp_path):
    request = _request(tmp_path)
    request.bsp_path.unlink()

    result = LightingCompileService().compile(request)

    assert not result.success
    assert result.stages[0].stage is CompileStage.PREFLIGHT
    assert result.diagnostics[0].code == "input_bsp_missing"


def test_request_validation(tmp_path):
    with pytest.raises(CompileRequestError):
        _request(tmp_path, timeout_seconds=0.0)


def test_synced_atmosphere_fog_light_and_tonemap_entities(tmp_path):
    import numpy as np

    from core.skybox_settings import SkyboxSettings
    from source.compiler.lighting import (
        build_synced_atmosphere_setup,
        build_synced_lighting_entities,
        synchronize_sky_camera_fog,
    )
    from source.vmf.document import VMFEntity
    from source.vmf.ids import DeterministicIdAllocator

    # Simulate a 2D skybox with warm dusty horizon (208, 192, 174).
    faces = {}
    for suffix in ("ft", "bk", "lf", "rt"):
        face = np.zeros((32, 32, 3), dtype=np.uint8)
        face[:10, :, :] = (80, 125, 200)
        face[10:20, :, :] = (208, 192, 174)
        face[20:, :, :] = (65, 60, 50)
        faces[suffix] = face

    settings = SkyboxSettings(
        panorama_path="sky.hdr",
        panorama_sha256="a" * 64,
        skyname="custom_sunset",
        sun_pitch_degrees=-32.0,
        sun_yaw_degrees=140.0,
        sun_light="255 255 255 480",
        ambient_light="180 180 180 165",
        fog_color="100 100 100",
    )
    assert settings.issues() == ()

    setup = build_synced_atmosphere_setup(
        settings.skyname,
        fog_start_hu=4800.0,
        fog_end_hu=32000.0,
        skybox_settings=settings,
        faces=faces,
    )
    assert setup.horizon_fog_color == "208 192 174"
    assert setup.fog_blend is True
    assert setup.sky_fog_start_hu == pytest.approx(4800.0 / 16.0)
    assert setup.sky_fog_end_hu == pytest.approx(32000.0 / 16.0)

    # Warm sun key (R > B) + cooler sky ambient fill (B > R).
    sr, sg, sb, s_bright = (int(v) for v in setup.light_environment_light.split())
    ar, ag, ab, a_bright = (int(v) for v in setup.light_environment_ambient.split())
    assert sr > sb and s_bright == 480
    assert ab > ar and a_bright == 165

    # Subtle tonemap setup avoids blowout.
    assert 0.60 <= setup.tonemap_auto_exposure_min < 1.0
    assert 1.0 < setup.tonemap_auto_exposure_max <= 1.40
    assert 0.10 <= setup.tonemap_bloom_scale <= 0.35
    io_cmds = dict(setup.tonemap_io_commands())
    assert "OnMapSpawn" in io_cmds
    assert len(setup.tonemap_io_commands()) == 5

    ids = DeterministicIdAllocator(first_id=500)
    light_env, fog_ctrl, tonemap_ctrl = build_synced_lighting_entities(setup, ids=ids, visgroup_id=3)
    assert light_env.classname == "light_environment"
    assert fog_ctrl.classname == "env_fog_controller"
    assert tonemap_ctrl.classname == "env_tonemap_controller"

    fog_props = dict(fog_ctrl.properties)
    light_props = dict(light_env.properties)
    assert light_props["SunSpreadAngle"] == "3"
    assert fog_props["fogcolor"] == "208 192 174"
    assert fog_props["fogblend"] == "1"
    assert 0.68 <= float(fog_props["fogmaxdensity"]) <= 0.75
    assert float(fog_props["fogstart"]) == pytest.approx(4800.0)
    assert float(fog_props["fogend"]) == pytest.approx(32000.0)

    raw_cam = VMFEntity(
        entity_id=ids.allocate(),
        classname="sky_camera",
        properties=(
            ("origin", "0 0 -8192"),
            ("scale", "16"),
            ("fogenable", "0"),
            ("fogblend", "0"),
            ("fogcolor", "0 0 0"),
            ("fogcolor2", "0 0 0"),
            ("fogdir", "1 0 0"),
            ("fogstart", "0"),
            ("fogend", "0"),
        ),
        visgroup_id=7,
    )
    synced_cam = synchronize_sky_camera_fog(raw_cam, fog_ctrl)
    cam_props = dict(synced_cam.properties)
    assert cam_props["fogenable"] == "1"
    assert cam_props["fogblend"] == fog_props["fogblend"] == "1"
    assert cam_props["fogcolor"] == fog_props["fogcolor"] == "208 192 174"
    assert cam_props["fogcolor2"] == fog_props["fogcolor2"]
    assert cam_props["fogdir"] == fog_props["fogdir"]
    assert float(cam_props["fogmaxdensity"]) == pytest.approx(float(fog_props["fogmaxdensity"]))
    assert float(cam_props["fogstart"]) == pytest.approx(4800.0 / 16.0)
    assert float(cam_props["fogend"]) == pytest.approx(32000.0 / 16.0)


def test_dynamic_skybox_fog_and_valley_sun_angles():
    import math
    from source.compiler.lighting import (
        build_synced_atmosphere_setup,
        compute_dynamic_skybox_fog_distances,
        compute_valley_sun_angles,
    )

    fog_start, fog_end = compute_dynamic_skybox_fog_distances(28672.0, 20480.0, 36608.0, 32512.0)
    map_diag = math.hypot(28672.0, 20480.0)
    outer_radius = math.hypot(36608.0, 32512.0)
    assert fog_start >= 3500.0
    assert fog_end > 0.5 * map_diag + outer_radius

    pitch, yaw = compute_valley_sun_angles(((-11000.0, 0.0), (11000.0, 0.0)))
    assert -52.0 <= pitch <= -42.0
    # Oblique to the East-West valley axis (not parallel 0/180 and not perpendicular 90/270).
    assert 20.0 <= min(yaw % 180.0, 180.0 - (yaw % 180.0)) <= 65.0

    setup = build_synced_atmosphere_setup(
        "sky20",
        world_width_hu=28672.0,
        world_height_hu=20480.0,
        skybox_outer_half_x_hu=36608.0,
        skybox_outer_half_y_hu=32512.0,
        base_points=((-11000.0, 0.0), (11000.0, 0.0)),
    )
    assert -52.0 <= setup.sun_pitch_degrees <= -42.0
    assert 0.68 <= setup.fog_max_density <= 0.75
    assert setup.fog_end_hu == pytest.approx(fog_end)
    assert setup.sky_fog_end_hu == pytest.approx(fog_end / 16.0)
    amb_parts = [int(v) for v in setup.light_environment_ambient.split()]
    assert amb_parts[2] > amb_parts[0] and amb_parts[3] >= 240
