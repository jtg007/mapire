"""Non-destructive VMF atmosphere, skybox, fog, shadow & tonemap exporter (VMF 2a).

Applies :class:`core.scene.VmfWorldOverrides` onto an in-memory ``srctools.VMF``
during ``export_vmf_with_overlay`` while sharing verified Source Engine logic with
:mod:`source.vmf_skybox_patch` and :mod:`source.compiler.lighting`:

- ``world.skyname``
- ``light_environment`` (``pitch``, ``angles``, ``_light``, ``_ambient``)
- ``env_sun`` (``use_angles``, ``pitch``, ``angles``, ``rendercolor``)
- ``shadow_control`` (``angles`` yaw sync or explicit override, ``color``, ``distance``)
- ``env_fog_controller`` (``fogenable``, ``spawnflags`` Master, ``fogcolor``, ``fogcolor2``,
  ``fogblend``, ``fogdir``, ``fogstart``, ``fogend``, ``fogmaxdensity``, ``farz``)
- ``sky_camera`` 1:1 unscaled world-unit fog sync (NEVER divides by 16)
- ``env_tonemap_controller`` + ``logic_auto`` ``OnMapSpawn`` I/O
"""

from __future__ import annotations

from dataclasses import dataclass

from srctools import Output, VMF

from core.scene.vmf_atmosphere import (
    DEFAULT_AMBIENT_LIGHT,
    DEFAULT_ENV_SUN_COLOR,
    DEFAULT_FOG_COLOR,
    DEFAULT_FOG_END_HU,
    DEFAULT_FOG_START_HU,
    DEFAULT_SUN_LIGHT,
    DEFAULT_SUN_PITCH_DEGREES,
    DEFAULT_SUN_YAW_DEGREES,
    VmfWorldOverrides,
    validate_skyname,
)
from core.skybox_settings import (
    DEFAULT_FOG_MAX_DENSITY,
    clamp_fog_max_density,
    derive_secondary_fog_color,
    sun_fog_direction,
)

from ..compiler.lighting import (
    DEFAULT_SAFE_FARZ_HU,
    DEFAULT_SUN_SPREAD_ANGLE,
    compute_safe_farz_hu,
    derive_synced_fog_keyvalues,
)
from ..vmf.writer import format_float


@dataclass(frozen=True)
class VmfAtmosphereExportSummary:
    """Summary of non-destructive atmosphere patches written into the exported VMF."""

    changed_count: int = 0
    added_entities: tuple[str, ...] = ()
    sky_cameras_synced: int = 0
    warnings: tuple[str, ...] = ()


def _find_safe_interior_origin(vmf: VMF) -> str | None:
    """Return the origin of an existing interior point entity so newly created entities never cause leaks."""

    for preferred in (True, False):
        for ent in vmf.entities:
            if ent.solids:
                continue
            cls_l = str(ent.get("classname", "")).strip().lower()
            if cls_l == "sky_camera":
                continue
            if preferred and "player" not in cls_l and "spawn" not in cls_l and "commander" not in cls_l:
                continue
            raw_origin = str(ent.get("origin", "")).strip()
            if len(raw_origin.split()) == 3:
                return raw_origin
    return None


def _parse_float(raw: str | None, default: float) -> float:
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(str(raw).strip())
    except ValueError:
        return default


def _parse_int(raw: str | None, default: int) -> int:
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(round(float(str(raw).strip())))
    except ValueError:
        return default


def _set_if_diff(target: object, key: str, value: str) -> int:
    cur = target.get(key)  # type: ignore[attr-defined]
    if str(cur) == str(value):
        return 0
    target[key] = str(value)  # type: ignore[index]
    return 1


def apply_world_overrides_to_vmf(
    vmf: VMF,
    overrides: VmfWorldOverrides | None,
    *,
    visgroup_id: int | None = None,
    world_bounds_size: tuple[float, float, float] | None = None,
) -> VmfAtmosphereExportSummary:
    """Apply ``overrides`` onto ``vmf`` in-place (caller wraps in ``c_numeric_locale()``)."""

    if overrides is None or overrides.is_empty:
        return VmfAtmosphereExportSummary()

    changes = 0
    added: list[str] = []
    warnings: list[str] = []
    sky_cameras_synced = 0

    by_class: dict[str, list[object]] = {}
    for ent in list(vmf.entities):
        cl = str(ent.get("classname", "")).strip().lower()
        by_class.setdefault(cl, []).append(ent)

    def _tag_visgroup(ent: object) -> None:
        if visgroup_id is not None:
            ent.visgroup_ids.add(visgroup_id)  # type: ignore[attr-defined]

    # 1) world.skyname
    if overrides.skyname is not None:
        valid_sky = validate_skyname(overrides.skyname)
        changes += _set_if_diff(vmf.spawn, "skyname", valid_sky)

    # 2) light_environment
    wants_light = any(
        v is not None
        for v in (overrides.sun_pitch, overrides.sun_yaw, overrides.sun_light, overrides.ambient_light)
    )
    eff_pitch = float(overrides.sun_pitch) if overrides.sun_pitch is not None else DEFAULT_SUN_PITCH_DEGREES
    eff_yaw = float(overrides.sun_yaw) if overrides.sun_yaw is not None else DEFAULT_SUN_YAW_DEGREES
    eff_sun_light = overrides.sun_light or DEFAULT_SUN_LIGHT

    light_ents = by_class.get("light_environment", [])
    if light_ents:
        first_le = light_ents[0]
        raw_ang = str(first_le.get("angles", "0 0 0")).split()  # type: ignore[attr-defined]
        cur_pitch = _parse_float(
            str(first_le.get("pitch", "")),  # type: ignore[attr-defined]
            _parse_float(raw_ang[0], DEFAULT_SUN_PITCH_DEGREES) if raw_ang else DEFAULT_SUN_PITCH_DEGREES,
        )
        cur_yaw = _parse_float(raw_ang[1], DEFAULT_SUN_YAW_DEGREES) if len(raw_ang) >= 2 else DEFAULT_SUN_YAW_DEGREES
        if overrides.sun_pitch is None:
            eff_pitch = cur_pitch
        if overrides.sun_yaw is None:
            eff_yaw = cur_yaw
        if overrides.sun_light is None:
            eff_sun_light = str(first_le.get("_light", "")).strip() or DEFAULT_SUN_LIGHT  # type: ignore[attr-defined]

        if wants_light:
            p_str = format_float(eff_pitch)
            y_str = format_float(eff_yaw)
            ang_str = f"{p_str} {y_str} 0"
            for ent in light_ents:
                ec = 0
                if overrides.sun_pitch is not None or overrides.sun_yaw is not None:
                    ec += _set_if_diff(ent, "pitch", p_str)
                    ec += _set_if_diff(ent, "angles", ang_str)
                if overrides.sun_light is not None:
                    ec += _set_if_diff(ent, "_light", overrides.sun_light)
                if overrides.ambient_light is not None:
                    ec += _set_if_diff(ent, "_ambient", overrides.ambient_light)
                if ec:
                    _tag_visgroup(ent)
                    changes += ec
    elif wants_light:
        anchor = _find_safe_interior_origin(vmf)
        if anchor is None:
            warnings.append("No interior point entity origin found; could not auto-create light_environment.")
        else:
            p_str = format_float(eff_pitch)
            y_str = format_float(eff_yaw)
            le = vmf.create_ent(classname="light_environment", origin=anchor)
            le["spawnflags"] = "0"
            le["pitch"] = p_str
            le["angles"] = f"{p_str} {y_str} 0"
            le["_light"] = overrides.sun_light or DEFAULT_SUN_LIGHT
            le["_ambient"] = overrides.ambient_light or DEFAULT_AMBIENT_LIGHT
            le["_lightHDR"] = "-1 -1 -1 1"
            le["_ambientHDR"] = "-1 -1 -1 1"
            le["_lightscaleHDR"] = "1"
            le["_AmbientScaleHDR"] = "1"
            le["SunSpreadAngle"] = format_float(DEFAULT_SUN_SPREAD_ANGLE)
            _tag_visgroup(le)
            by_class.setdefault("light_environment", []).append(le)
            added.append("light_environment")
            changes += 1

    # 3) env_sun
    wants_env_sun = (
        overrides.env_sun_enabled is True
        or overrides.env_sun_color is not None
        or (overrides.env_sun_enabled is not False and (overrides.sun_pitch is not None or overrides.sun_yaw is not None))
    )
    sun_ents = by_class.get("env_sun", [])
    if sun_ents and wants_env_sun:
        p_str = format_float(eff_pitch)
        y_str = format_float(eff_yaw)
        ang_str = f"{p_str} {y_str} 0"
        for ent in sun_ents:
            ec = 0
            if overrides.sun_pitch is not None or overrides.sun_yaw is not None:
                ec += _set_if_diff(ent, "use_angles", "1")
                ec += _set_if_diff(ent, "pitch", p_str)
                ec += _set_if_diff(ent, "angles", ang_str)
            if overrides.env_sun_color is not None:
                ec += _set_if_diff(ent, "rendercolor", overrides.env_sun_color)
            if ec:
                _tag_visgroup(ent)
                changes += ec
    elif not sun_ents and overrides.env_sun_enabled is True:
        anchor = _find_safe_interior_origin(vmf)
        if anchor is None:
            warnings.append("No interior point entity origin found; could not auto-create env_sun.")
        else:
            p_str = format_float(eff_pitch)
            y_str = format_float(eff_yaw)
            sun = vmf.create_ent(classname="env_sun", origin=anchor)
            sun["use_angles"] = "1"
            sun["pitch"] = p_str
            sun["angles"] = f"{p_str} {y_str} 0"
            sun["rendercolor"] = overrides.env_sun_color or DEFAULT_ENV_SUN_COLOR
            sun["HDRColorScale"] = "1.0"
            sun["size"] = "20"
            sun["material"] = "sprites/light_glow02_add_noz.spr"
            sun["overlaymaterial"] = "sprites/light_glow02_add_noz.spr"
            sun["overlaysize"] = "68"
            sun["overlaycolor"] = "96 84 68"
            _tag_visgroup(sun)
            by_class.setdefault("env_sun", []).append(sun)
            added.append("env_sun")
            changes += 1

    # 4) shadow_control
    shadow_ents = by_class.get("shadow_control", [])
    wants_shadow = any(
        v is not None
        for v in (overrides.shadow_angles, overrides.shadow_color, overrides.shadow_distance, overrides.sun_yaw)
    )
    if shadow_ents and wants_shadow:
        y_str = format_float(eff_yaw)
        for ent in shadow_ents:
            ec = 0
            if overrides.shadow_angles is not None:
                ec += _set_if_diff(ent, "angles", overrides.shadow_angles)
            elif overrides.sun_yaw is not None:
                cur_a = str(ent.get("angles", "")).split()  # type: ignore[attr-defined]
                new_a = f"{cur_a[0]} {y_str} {cur_a[2]}" if len(cur_a) == 3 else f"55 {y_str} 0"
                ec += _set_if_diff(ent, "angles", new_a)
            if overrides.shadow_color is not None:
                ec += _set_if_diff(ent, "color", overrides.shadow_color)
            if overrides.shadow_distance is not None:
                ec += _set_if_diff(ent, "distance", format_float(float(overrides.shadow_distance)))
            if ec:
                _tag_visgroup(ent)
                changes += ec

    # 5) env_fog_controller
    wants_fog = (
        overrides.sync_sky_camera_fog
        or any(
            v is not None
            for v in (
                overrides.fog_enabled,
                overrides.fog_master,
                overrides.fog_color,
                overrides.fog_color2,
                overrides.fog_blend,
                overrides.fog_dir,
                overrides.fog_start,
                overrides.fog_end,
                overrides.fog_max_density,
                overrides.farz,
            )
        )
    )
    safe_farz_floor = (
        compute_safe_farz_hu(world_bounds_size[0], world_bounds_size[1], world_bounds_size[2])
        if world_bounds_size is not None
        else DEFAULT_SAFE_FARZ_HU
    )
    fog_ents = by_class.get("env_fog_controller", [])
    if not fog_ents and wants_fog:
        anchor = _find_safe_interior_origin(vmf)
        if anchor is None:
            warnings.append("No interior point entity origin found; could not auto-create env_fog_controller.")
        else:
            fog_c = overrides.fog_color or DEFAULT_FOG_COLOR
            synced = derive_synced_fog_keyvalues(
                fog_c,
                sun_light=eff_sun_light,
                sun_yaw_degrees=eff_yaw,
                fog_max_density=(
                    overrides.fog_max_density
                    if overrides.fog_max_density is not None
                    else DEFAULT_FOG_MAX_DENSITY
                ),
                farz_hu=max(safe_farz_floor, int(overrides.farz)) if overrides.farz is not None else safe_farz_floor,
            )
            fc = vmf.create_ent(classname="env_fog_controller", origin=anchor)
            fc["targetname"] = "mapire_fog_controller"
            fc["angles"] = "0 0 0"
            for k, v in synced.items():
                fc[k] = v
            fc["fogstart"] = format_float(
                float(overrides.fog_start) if overrides.fog_start is not None else DEFAULT_FOG_START_HU
            )
            fc["fogend"] = format_float(
                float(overrides.fog_end) if overrides.fog_end is not None else DEFAULT_FOG_END_HU
            )
            if overrides.fog_enabled is not None:
                fc["fogenable"] = "1" if overrides.fog_enabled else "0"
            if overrides.fog_master is not None:
                fc["spawnflags"] = "1" if overrides.fog_master else "0"
            if overrides.fog_color2 is not None:
                fc["fogcolor2"] = overrides.fog_color2
            if overrides.fog_blend is not None:
                fc["fogblend"] = "1" if overrides.fog_blend else "0"
            if overrides.fog_dir is not None:
                fc["fogdir"] = overrides.fog_dir
            if overrides.farz is not None:
                fc["farz"] = str(int(overrides.farz))
            _tag_visgroup(fc)
            fog_ents = [fc]
            by_class["env_fog_controller"] = fog_ents
            added.append("env_fog_controller")
            changes += 1
    elif fog_ents and wants_fog:
        for ent in fog_ents:
            ec = 0
            if overrides.fog_enabled is not None:
                ec += _set_if_diff(ent, "fogenable", "1" if overrides.fog_enabled else "0")
            if overrides.fog_master is not None:
                cur_sf = _parse_int(str(ent.get("spawnflags", "0")), 0)  # type: ignore[attr-defined]
                new_sf = (cur_sf | 1) if overrides.fog_master else (cur_sf & ~1)
                ec += _set_if_diff(ent, "spawnflags", str(new_sf))
            if overrides.fog_color is not None:
                ec += _set_if_diff(ent, "fogcolor", overrides.fog_color)
            if overrides.fog_color2 is not None:
                ec += _set_if_diff(ent, "fogcolor2", overrides.fog_color2)
            elif overrides.fog_color is not None and (
                overrides.fog_blend is True or str(ent.get("fogblend", "0")).strip() == "1"  # type: ignore[attr-defined]
            ):
                try:
                    c2 = derive_secondary_fog_color(overrides.fog_color, sun_light=eff_sun_light)
                    ec += _set_if_diff(ent, "fogcolor2", c2)
                except ValueError:
                    pass
            if overrides.fog_blend is not None:
                ec += _set_if_diff(ent, "fogblend", "1" if overrides.fog_blend else "0")
            if overrides.fog_dir is not None:
                ec += _set_if_diff(ent, "fogdir", overrides.fog_dir)
            elif overrides.sun_yaw is not None and overrides.sync_sky_camera_fog:
                ec += _set_if_diff(ent, "fogdir", sun_fog_direction(eff_yaw))
            if overrides.fog_start is not None:
                ec += _set_if_diff(ent, "fogstart", format_float(float(overrides.fog_start)))
            if overrides.fog_end is not None:
                ec += _set_if_diff(ent, "fogend", format_float(float(overrides.fog_end)))
            if overrides.fog_max_density is not None:
                ec += _set_if_diff(ent, "fogmaxdensity", format_float(float(overrides.fog_max_density)))
            if overrides.farz is not None:
                ec += _set_if_diff(ent, "farz", str(int(overrides.farz)))
            if ec:
                _tag_visgroup(ent)
                changes += ec

    # 6) sky_camera 1:1 unscaled world-unit fog sync (Hard Source Engine Rule: NEVER divide by 16!)
    sky_cams = by_class.get("sky_camera", [])
    if overrides.sync_sky_camera_fog and sky_cams and fog_ents:
        primary_fog = fog_ents[0]
        world_fog_start = _parse_float(
            str(primary_fog.get("fogstart", "")),  # type: ignore[attr-defined]
            float(overrides.fog_start) if overrides.fog_start is not None else DEFAULT_FOG_START_HU,
        )
        world_fog_end = _parse_float(
            str(primary_fog.get("fogend", "")),  # type: ignore[attr-defined]
            float(overrides.fog_end) if overrides.fog_end is not None else DEFAULT_FOG_END_HU,
        )
        world_density = _parse_float(
            str(primary_fog.get("fogmaxdensity", "")),  # type: ignore[attr-defined]
            clamp_fog_max_density(overrides.fog_max_density),
        )
        cam_sync_kvs = {
            "fogenable": str(primary_fog.get("fogenable", "1")),  # type: ignore[attr-defined]
            "fogblend": str(primary_fog.get("fogblend", "0")),  # type: ignore[attr-defined]
            "fogcolor": str(primary_fog.get("fogcolor", DEFAULT_FOG_COLOR)),  # type: ignore[attr-defined]
            "fogcolor2": str(
                primary_fog.get("fogcolor2", primary_fog.get("fogcolor", DEFAULT_FOG_COLOR))  # type: ignore[attr-defined]
            ),
            "fogdir": str(primary_fog.get("fogdir", sun_fog_direction(eff_yaw))),  # type: ignore[attr-defined]
            "fogstart": format_float(world_fog_start),
            "fogend": format_float(world_fog_end),
            "fogmaxdensity": format_float(world_density),
        }
        for cam in sky_cams:
            ec = 0
            for k, v in cam_sync_kvs.items():
                ec += _set_if_diff(cam, k, v)
            if ec:
                _tag_visgroup(cam)
                changes += ec
            sky_cameras_synced += 1

    # 7) env_tonemap_controller + logic_auto OnMapSpawn I/O
    tonemap_pairs: list[tuple[str, float]] = []
    if overrides.tonemap_min_exposure is not None:
        tonemap_pairs.append(("SetAutoExposureMin", float(overrides.tonemap_min_exposure)))
    if overrides.tonemap_max_exposure is not None:
        tonemap_pairs.append(("SetAutoExposureMax", float(overrides.tonemap_max_exposure)))
    if overrides.tonemap_bloom_scale is not None:
        tonemap_pairs.append(("SetBloomScale", float(overrides.tonemap_bloom_scale)))
    if overrides.tonemap_bloom_exponent is not None:
        tonemap_pairs.append(("SetBloomExponent", float(overrides.tonemap_bloom_exponent)))
    if overrides.tonemap_bloom_saturation is not None:
        tonemap_pairs.append(("SetBloomSaturation", float(overrides.tonemap_bloom_saturation)))

    if tonemap_pairs:
        tm_ents = by_class.get("env_tonemap_controller", [])
        if tm_ents:
            tm = tm_ents[0]
            tm_name = str(tm.get("targetname", "")).strip()  # type: ignore[attr-defined]
            if not tm_name:
                tm_name = "mapire_tonemap"
                changes += _set_if_diff(tm, "targetname", tm_name)
                _tag_visgroup(tm)
        else:
            anchor = _find_safe_interior_origin(vmf)
            if anchor is None:
                warnings.append("No interior point entity origin found; could not auto-create env_tonemap_controller.")
                tm_name = ""
            else:
                tm_name = "mapire_tonemap"
                tm = vmf.create_ent(classname="env_tonemap_controller", origin=anchor)
                tm["targetname"] = tm_name
                _tag_visgroup(tm)
                added.append("env_tonemap_controller")
                changes += 1

        if tm_name:
            la_ents = by_class.get("logic_auto", [])
            la = la_ents[0] if la_ents else None
            if la is None:
                anchor = _find_safe_interior_origin(vmf)
                if anchor is None:
                    warnings.append("No interior point entity origin found; could not auto-create logic_auto for tonemap.")
                else:
                    la = vmf.create_ent(classname="logic_auto", origin=anchor)
                    la["spawnflags"] = "1"
                    _tag_visgroup(la)
                    added.append("logic_auto")
                    changes += 1
            if la is not None:
                inputs_to_replace = {inp.lower() for inp, _ in tonemap_pairs}
                la.outputs[:] = [  # type: ignore[attr-defined]
                    out
                    for out in la.outputs  # type: ignore[attr-defined]
                    if not (
                        str(out.output).lower() == "onmapspawn"
                        and str(out.target).lower() == tm_name.lower()
                        and str(out.input).lower() in inputs_to_replace
                    )
                ]
                for inp, val in tonemap_pairs:
                    la.add_out(  # type: ignore[attr-defined]
                        Output("OnMapSpawn", tm_name, inp, format_float(val), 0.0, times=-1, comma_sep=True)
                    )
                    changes += 1
                _tag_visgroup(la)

    return VmfAtmosphereExportSummary(
        changed_count=changes,
        added_entities=tuple(added),
        sky_cameras_synced=sky_cameras_synced,
        warnings=tuple(warnings),
    )


__all__ = [
    "VmfAtmosphereExportSummary",
    "apply_world_overrides_to_vmf",
]
