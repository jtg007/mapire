"""D-141: project skybox state, file cache, starter export and the non-destructive VMF patch."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import numpy as np
from PIL import Image
import pytest

from core import (
    History,
    ReplaceTerrain,
    SerializationError,
    SetSkybox,
    SkyboxSettings,
    StateValidationError,
    generate_terrain,
    load_project,
    project_from_dict,
    project_to_dict,
)
from source import build_empires_starter_document
from source.skybox_2d import (
    SkyboxAtmosphere,
    auto_face_size,
    extract_atmosphere,
    panorama_dimensions,
    render_skybox_faces,
    rotate_panorama,
)
from source.skybox_assets import (
    SkyboxAssetError,
    cache_dir_for,
    cache_is_valid,
    convert_panorama_to_settings,
    ensure_skybox_files,
    panorama_sha256,
    skybox_file_names,
    starter_profile_for_state,
)
from source.vmf_import.parser import parse_vmf_text
from source.vmf_skybox_patch import (
    VMFSkyboxPatchError,
    backup_path_for,
    patch_vmf_skybox_file,
    patch_vmf_skybox_text,
)
from tests.fixtures.project import phase1_project

SHA = "a" * 64


def _settings(**changes: object) -> SkyboxSettings:
    base = SkyboxSettings(
        panorama_path="/data/sky.hdr",
        panorama_sha256=SHA,
        skyname="tg_unit_sky",
        sun_pitch_degrees=-47.87,
        sun_yaw_degrees=145.74,
        sun_light="255 255 255 450",
        ambient_light="171 188 217 170",
        env_sun_color="255 240 200",
        fog_color="189 193 205",
    )
    return replace(base, **changes)


def _panorama(path: Path) -> Path:
    height, width = 64, 128
    rows = np.linspace(255, 40, height, dtype=np.float64)[:, None]
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[..., 0] = rows.astype(np.uint8)
    image[..., 1] = (rows * 0.8).astype(np.uint8)
    image[..., 2] = 230
    image[10:14, 40:44] = 255  # small bright "sun"
    Image.fromarray(image).save(path)
    return path


# ------------------------------------------------------------------ core state
def test_skybox_command_is_undoable_and_keeps_terrain() -> None:
    initial = phase1_project()
    initial = replace(initial, terrain_result=generate_terrain(initial))
    history = History(initial)
    changed = history.execute(SetSkybox(_settings()))
    assert changed.skybox == _settings()
    assert changed.terrain_result is initial.terrain_result
    assert history.undo() == initial
    cleared = history.redo()
    assert history.execute(SetSkybox(None)).skybox is None
    assert cleared.skybox is not None


@pytest.mark.parametrize(
    "changes",
    [
        {"skyname": "bad name"},
        {"face_size_px": 512},
        {"vtf_format": "png"},
        {"panorama_sha256": "xyz"},
        {"sun_pitch_degrees": 120.0},
        {"fog_color": "1 2"},
        {"sun_light": "255 255 255"},
    ],
)
def test_invalid_skybox_settings_are_rejected(changes: dict[str, object]) -> None:
    with pytest.raises(StateValidationError):
        SetSkybox(_settings(**changes)).apply(phase1_project())


def test_skybox_round_trips_and_missing_field_means_no_skybox() -> None:
    state = replace(phase1_project(), skybox=_settings())
    payload = project_to_dict(state)
    assert project_from_dict(payload).skybox == _settings()
    del payload["skybox"]
    assert project_from_dict(payload).skybox is None


def test_unknown_skybox_field_is_rejected() -> None:
    payload = project_to_dict(replace(phase1_project(), skybox=_settings()))
    payload["skybox"]["brightness"] = 3
    with pytest.raises(SerializationError) as error:
        project_from_dict(payload)
    assert error.value.code == "unknown_field"


# --------------------------------------------------------------- starter export
def test_starter_export_uses_stored_skybox_atmosphere() -> None:
    project = load_project(Path(__file__).resolve().parents[1] / "examples" / "canyon_paths.project.json")
    terrain = generate_terrain(project)
    project = ReplaceTerrain(terrain).apply(project)
    default = starter_profile_for_state(project, 0.0)
    assert default.skyname == "sky20"
    state = SetSkybox(_settings()).apply(project)
    profile = starter_profile_for_state(state, 0.0)
    assert profile.skyname == "tg_unit_sky"
    assert profile.env_sun_enabled and profile.fog_enabled
    document = build_empires_starter_document(state, terrain, profile).require_document()
    assert ("skyname", "tg_unit_sky") in document.world.properties
    by_class = {entity.classname: dict(entity.properties) for entity in document.entities}
    assert by_class["light_environment"]["_light"] == "255 255 255 450"
    assert by_class["light_environment"]["angles"] == "-47.87 145.74 0"
    assert by_class["env_sun"]["rendercolor"] == "255 240 200"
    assert by_class["env_fog_controller"]["fogcolor"] == "189 193 205"


def test_export_options_change_light_fog_and_sun_sprite() -> None:
    project = phase1_project()
    bright = starter_profile_for_state(replace(project, skybox=_settings(sun_brightness=900, ambient_brightness=60)), 0.0)
    assert bright.sun_light == "255 255 255 900" and bright.ambient_light == "171 188 217 60"
    sky_only = starter_profile_for_state(replace(project, skybox=_settings(match_atmosphere=False)), 0.0)
    default = starter_profile_for_state(project, 0.0)
    assert sky_only.skyname == "tg_unit_sky"
    assert (sky_only.sun_light, sky_only.sun_yaw_degrees, sky_only.fog_color) == (
        default.sun_light,
        default.sun_yaw_degrees,
        default.fog_color,
    )
    no_sprite = starter_profile_for_state(replace(project, skybox=_settings(env_sun_enabled=False)), 0.0)
    assert not no_sprite.env_sun_enabled and no_sprite.fog_color == "189 193 205"


# ------------------------------------------------------------- sky look options
def test_auto_face_size_follows_panorama_width() -> None:
    assert auto_face_size(8192) == 2048
    assert auto_face_size(4096) == 1024
    assert auto_face_size(16384) == 2048
    assert auto_face_size(2048) == 1024


def test_panorama_dimensions_reads_headers_of_real_8k_and_png(tmp_path: Path) -> None:
    assert panorama_dimensions(_panorama(tmp_path / "small.png")) == (128, 64, False)
    hdr = Path(__file__).resolve().parents[1] / "temp" / "skybox_input" / "kloofendal_48d_partly_cloudy_puresky_8k.hdr"
    if hdr.is_file():
        assert panorama_dimensions(hdr) == (8192, 4096, True)


def _sun_panorama(sun_azimuth_deg: float, elevation_deg: float = 40.0) -> np.ndarray:
    height, width = 180, 360
    pano = np.full((height, width, 3), 0.2, dtype=np.float32)
    column = int(round((0.5 - np.radians(sun_azimuth_deg) / (2 * np.pi)) % 1.0 * width - 0.5)) % width
    row = int(round((0.5 - np.radians(elevation_deg) / np.pi) * height - 0.5))
    pano[row - 1 : row + 2, (column - 1) % width : (column - 1) % width + 3] = 500.0
    return pano


def test_rotation_turns_measured_sun_yaw_by_the_same_angle() -> None:
    pano = _sun_panorama(30.0)
    base = extract_atmosphere(pano, is_hdr=True)
    turned = extract_atmosphere(rotate_panorama(pano, 90.0), is_hdr=True)
    delta = (turned.sun_yaw_degrees - base.sun_yaw_degrees) % 360.0
    assert abs(delta - 90.0) < 1.5
    assert abs(turned.sun_pitch_degrees - base.sun_pitch_degrees) < 0.5
    assert rotate_panorama(pano, 0.0) is pano


def test_exposure_brightens_and_darkens_faces() -> None:
    pano = _sun_panorama(30.0)
    means = {
        ev: float(np.mean(render_skybox_faces(pano, is_hdr=True, face_size=16, dither_strength=0.0, exposure_ev=ev)["ft"]))
        for ev in (-1.0, 0.0, 1.0)
    }
    assert means[-1.0] < means[0.0] < means[1.0]


# ------------------------------------------------------------------ file cache
def test_conversion_settings_and_cache_reuse(tmp_path: Path) -> None:
    pano = _panorama(tmp_path / "sky.png")
    conversion = convert_panorama_to_settings(pano, "tg_cache_sky", tmp_path / "first")
    settings = conversion.settings
    assert settings.issues() == ()
    assert settings.panorama_sha256 == panorama_sha256(pano)
    assert conversion.result.faces is not None and set(conversion.result.faces) == {"ft", "bk", "lf", "rt", "up", "dn"}

    cache_root = tmp_path / "cache"
    files = ensure_skybox_files(settings, cache_root)
    assert [path.name for path in files] == list(skybox_file_names("tg_cache_sky"))
    assert cache_is_valid(settings, cache_dir_for(settings, cache_root))
    # Converted twice from the same input: byte-identical (determinism) and the cache is reused.
    assert (cache_dir_for(settings, cache_root) / "tg_cache_skyft.vtf").read_bytes() == (
        tmp_path / "first" / "tg_cache_skyft.vtf"
    ).read_bytes()
    stamp = files[0].stat().st_mtime_ns
    time.sleep(0.01)
    assert ensure_skybox_files(settings, cache_root) == files
    assert files[0].stat().st_mtime_ns == stamp


def test_cache_refuses_changed_or_missing_panorama(tmp_path: Path) -> None:
    pano = _panorama(tmp_path / "sky.png")
    settings = convert_panorama_to_settings(pano, "tg_guard_sky", tmp_path / "out").settings
    Image.fromarray(np.zeros((64, 128, 3), dtype=np.uint8)).save(pano)
    with pytest.raises(SkyboxAssetError) as changed:
        ensure_skybox_files(settings, tmp_path / "cache")
    assert changed.value.code == "panorama_changed"
    pano.unlink()
    with pytest.raises(SkyboxAssetError) as missing:
        ensure_skybox_files(settings, tmp_path / "cache")
    assert missing.value.code == "panorama_missing"


# -------------------------------------------------------------------- VMF patch
ATMOSPHERE = SkyboxAtmosphere(-47.87, 145.74, "255 255 255 450", "171 188 217 170", "255 240 200", "189 193 205")

HAMMER_VMF = """versioninfo
{
\t"editorversion" "400"
}
world
{
\t"id" "1"
\t"mapversion" "3"
\t"classname" "worldspawn"
\t"skyname" "sky_day01_01"
\tsolid
\t{
\t\t"id" "2"
\t}
}
entity
{
\t"id" "10"
\t"classname" "light_environment"
\t"pitch" "-5"
\t"_light" "237 232 209 70"
\t"_ambient" "122 140 169 60"
\t"angles" "0 200 0"
\t"origin" "0 0 64"
\teditor
\t{
\t\t"color" "220 30 220"
\t}
}
entity
{
\t"id" "11"
\t"classname" "env_fog_controller"
\t"fogcolor" "1 2 3"
\t"fogcolor2" "4 5 6"
\t"fogstart" "1000"
\t"origin" "0 0 96"
}
entity
{
\t"id" "12"
\t"classname" "shadow_control"
\t"angles" "80 30 0"
\t"origin" "0 0 128"
}
entity
{
\t"id" "13"
\t"classname" "info_player_deathmatch"
\t"origin" "512 -256 8"
}
cameras
{
\t"activecamera" "-1"
}
"""


def _values(text: str, classname: str) -> dict[str, str]:
    for block in parse_vmf_text(text).blocks:
        props = {entry.key: entry.value for entry in block.entries if hasattr(entry, "value")}
        if block.name == "world" and classname == "world":
            return props
        if block.name == "entity" and props.get("classname") == classname:
            return props
    raise AssertionError(classname)


def test_patch_changes_only_atmosphere_values_and_adds_env_sun_at_spawn() -> None:
    result = patch_vmf_skybox_text(HAMMER_VMF, "tg_unit_sky", ATMOSPHERE)
    patched = result.text
    assert _values(patched, "world")["skyname"] == "tg_unit_sky"
    light = _values(patched, "light_environment")
    assert light["_light"] == "255 255 255 450" and light["angles"] == "-47.87 145.74 0" and light["pitch"] == "-47.87"
    fog = _values(patched, "env_fog_controller")
    assert fog["fogcolor"] == "189 193 205" and fog["fogenable"] == "1"
    assert fog["spawnflags"] == "1" and int(fog["farz"]) >= 49152
    assert fog["fogblend"] == "1" and fog["fogcolor2"] != fog["fogcolor"]
    assert 0.75 <= float(fog["fogmaxdensity"]) <= 0.88
    assert fog["fogstart"] == "1000"  # distances are map-scale specific and stay untouched
    assert _values(patched, "shadow_control")["angles"] == "80 145.74 0"
    sun = _values(patched, "env_sun")
    assert sun["origin"] == "512 -256 8" and sun["id"] == "14" and sun["use_angles"] == "1"
    assert result.warnings == ()
    # Everything that was not an edited value survives: the editor block, solids, cameras, key order.
    assert '\teditor\n\t{\n\t\t"color" "220 30 220"\n\t}' in patched
    assert patched.index('"fogstart"') > patched.index('"fogcolor2"')
    assert patched.endswith('cameras\n{\n\t"activecamera" "-1"\n}\n')
    # Patching again is a no-op.
    again = patch_vmf_skybox_text(patched, "tg_unit_sky", ATMOSPHERE)
    assert again.text == patched and again.changes == ()


def test_patch_preserves_crlf_and_reports_missing_fog_controller() -> None:
    lines = HAMMER_VMF.split("\n")
    start = lines.index("entity", lines.index('\t"origin" "0 0 64"'))
    end = lines.index("}", start)
    without_fog = "\n".join(lines[:start] + lines[end + 1 :])
    crlf = without_fog.replace("\n", "\r\n")
    result = patch_vmf_skybox_text(crlf, "tg_unit_sky", ATMOSPHERE)
    assert "\n" not in result.text.replace("\r\n", "")
    assert any("env_fog_controller" in warning for warning in result.warnings)


def test_patch_inserts_missing_keys_beside_existing_ones() -> None:
    text = HAMMER_VMF.replace('\t"skyname" "sky_day01_01"\n', "").replace('\t"_ambient" "122 140 169 60"\n', "")
    result = patch_vmf_skybox_text(text, "tg_unit_sky", ATMOSPHERE)
    assert _values(result.text, "world")["skyname"] == "tg_unit_sky"
    assert _values(result.text, "light_environment")["_ambient"] == "171 188 217 170"


def test_patch_sky_only_and_without_env_sun() -> None:
    sky_only = patch_vmf_skybox_text(HAMMER_VMF, "tg_unit_sky", ATMOSPHERE, apply_atmosphere=False)
    assert [change.key for change in sky_only.changes] == ["skyname"]
    assert sky_only.warnings == () and sky_only.added_entities == ()
    no_sun = patch_vmf_skybox_text(HAMMER_VMF, "tg_unit_sky", ATMOSPHERE, include_env_sun=False)
    assert no_sun.added_entities == ()
    assert '"classname" "env_sun"' not in no_sun.text
    assert _values(no_sun.text, "light_environment")["_light"] == "255 255 255 450"


def test_patch_rejects_bad_input_without_changes() -> None:
    with pytest.raises(VMFSkyboxPatchError) as bad_name:
        patch_vmf_skybox_text(HAMMER_VMF, "bad name", ATMOSPHERE)
    assert bad_name.value.code == "invalid_skyname"
    with pytest.raises(VMFSkyboxPatchError) as broken:
        patch_vmf_skybox_text(HAMMER_VMF + "\n{", "tg_unit_sky", ATMOSPHERE)
    assert broken.value.code == "vmf_parse_failed"


def test_file_patch_keeps_first_original_as_backup(tmp_path: Path) -> None:
    vmf = tmp_path / "mymap.vmf"
    vmf.write_text(HAMMER_VMF, encoding="utf-8", newline="")
    first = patch_vmf_skybox_file(vmf, "tg_unit_sky", ATMOSPHERE)
    assert first.backup_path == backup_path_for(vmf)
    assert first.backup_path.read_text(encoding="utf-8") == HAMMER_VMF
    patch_vmf_skybox_file(vmf, "tg_other_sky", ATMOSPHERE)
    assert backup_path_for(vmf).read_text(encoding="utf-8") == HAMMER_VMF
    assert _values(vmf.read_text(encoding="utf-8"), "world")["skyname"] == "tg_other_sky"
    assert not list(tmp_path.glob(".*.tmp"))


# --------------------------------------------------------------------- UI panel
def test_skybox_panel_converts_in_background_and_stores_one_command(tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtWidgets import QApplication

    import source.skybox_assets as assets
    from ui import ProjectController
    from ui.skybox_panel import SkyboxPanel, suggested_skyname

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(assets, "default_cache_root", lambda: tmp_path / "cache")
    controller = ProjectController(phase1_project())
    panel = SkyboxPanel(controller)
    assert panel.skyname_edit.text() == suggested_skyname(controller.state.map_name)
    assert not panel.convert_button.isEnabled()
    panel._set_panorama_path(str(_panorama(tmp_path / "sky.png")))
    assert "128 × 64 px" in panel.image_info_label.text()
    assert panel.resolved_face_size() == 1024  # auto, never below the smallest Source-tested size
    panel.skyname_edit.setText("tg_panel_sky")
    panel.exposure_spin.setValue(0.5)
    panel.rotation_spin.setValue(45.0)
    panel._update_enabled()
    assert panel.convert_selected()
    deadline = time.monotonic() + 60
    while panel.running and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert not panel.running
    assert controller.state.skybox is not None and controller.state.skybox.skyname == "tg_panel_sky"
    assert panel.face_labels["ft"].pixmap() is not None and not panel.face_labels["ft"].pixmap().isNull()
    assert "tg_panel_sky" in panel.atmosphere_label.text()
    stored = controller.state.skybox
    assert (stored.exposure_ev, stored.rotation_degrees, stored.face_size_px) == (0.5, 45.0, 1024)
    assert panel.stale_label.isHidden()
    panel.rotation_spin.setValue(90.0)
    assert not panel.stale_label.isHidden()
    panel.rotation_spin.setValue(45.0)

    # Light options apply immediately as undoable commands; no reconversion.
    panel.sun_brightness_spin.setValue(700)
    panel.sun_brightness_spin.editingFinished.emit()
    assert controller.state.skybox.sun_brightness == 700
    panel.env_sun_check.setChecked(False)
    assert controller.state.skybox.env_sun_enabled is False
    controller.undo()
    controller.undo()
    assert controller.state.skybox == stored
    assert panel.sun_brightness_spin.value() == 450 and panel.env_sun_check.isChecked()

    vmf = tmp_path / "foreign.vmf"
    vmf.write_text(HAMMER_VMF, encoding="utf-8")
    panel.set_vmf_path(vmf)
    assert panel.apply_vmf_button.isEnabled()
    assert panel.apply_to_selected_vmf()
    deadline = time.monotonic() + 60
    while panel.running and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    assert _values(vmf.read_text(encoding="utf-8"), "world")["skyname"] == "tg_panel_sky"
    assert (tmp_path / "materials" / "skybox" / "tg_panel_skyft.vtf").is_file()

    controller.undo()
    assert controller.state.skybox is None
    panel.wait_for_shutdown()


def test_patch_upgrades_legacy_fog_farz_and_master_flag_without_dividing_sky_camera() -> None:
    legacy_vmf = (
        HAMMER_VMF.replace(
            '\t"fogstart" "1000"\n',
            '\t"fogenable" "0"\n\t"spawnflags" "0"\n\t"fogstart" "4000"\n\t"fogend" "32000"\n\t"farz" "14000"\n',
        )
        + 'entity\n{\n\t"id" "19"\n\t"classname" "sky_camera"\n\t"scale" "16"\n\t"fogenable" "0"\n\t"fogstart" "250"\n\t"fogend" "2000"\n\t"origin" "0 0 -1000"\n}\n'
    )
    result = patch_vmf_skybox_text(legacy_vmf, "tg_unit_sky", ATMOSPHERE)
    fog = _values(result.text, "env_fog_controller")
    cam = _values(result.text, "sky_camera")
    assert fog["fogenable"] == "1"
    assert fog["spawnflags"] == "1"
    assert fog["farz"] == "49152"
    # sky_camera must mirror undivided world-unit distances and must NOT inherit farz or spawnflags.
    assert cam["fogenable"] == "1"
    assert cam["fogstart"] == "4000"
    assert cam["fogend"] == "32000"
    assert "farz" not in cam
    assert "spawnflags" not in cam


def test_patch_does_not_enable_sky_camera_fog_without_env_fog_controller() -> None:
    no_fog_vmf = (
        'world\n{\n\t"id" "1"\n\t"classname" "worldspawn"\n\t"skyname" "sky_day01_01"\n}\n'
        'entity\n{\n\t"id" "2"\n\t"classname" "sky_camera"\n\t"scale" "16"\n\t"fogenable" "0"\n\t"origin" "0 0 -1000"\n}\n'
    )
    result = patch_vmf_skybox_text(no_fog_vmf, "tg_unit_sky", ATMOSPHERE, apply_atmosphere=True, include_env_sun=False)
    cam = _values(result.text, "sky_camera")
    assert cam["fogenable"] == "0"
    assert "fogcolor" not in cam
    assert any("no env_fog_controller" in w for w in result.warnings)
