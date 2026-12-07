"""Non-destructive skybox + atmosphere patch for an existing VMF (D-141).

The patch changes only key values (or inserts single key lines / point
entities) through source spans of the read-only raw parser in
``source/vmf_import``.  Every byte outside those edits stays identical,
including comments-free layout, CRLF line endings, key order and unknown
blocks.  Touched keys:

* ``world``: ``skyname``
* ``light_environment``: ``pitch``, ``angles``, ``_light``, ``_ambient``
* ``env_sun``: ``use_angles``, ``pitch``, ``angles``, ``rendercolor``
* ``env_fog_controller``: ``fogenable``, ``fogcolor`` (and ``fogcolor2`` when present)
* ``shadow_control``: yaw component of ``angles`` only

Key values mirror the generated Empires starter (``source/empires_starter.py``),
which is verified in-game (D-114, D-140).  A missing ``light_environment`` or
``env_sun`` is added at the origin of an existing point entity, so it cannot
end up in the void and cause a leak; a missing ``env_fog_controller`` is only
reported, because fog distances depend on the map scale.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import tempfile

from core.skybox_settings import (
    DEFAULT_FOG_MAX_DENSITY,
    clamp_fog_max_density,
    derive_secondary_fog_color,
    sun_fog_direction,
)
from .compiler.lighting import DEFAULT_SAFE_FARZ_HU
from .skybox_2d import SkyboxAtmosphere
from .vmf.writer import format_float
from .vmf_import.model import RawVMFBlock, RawVMFProperty, SourcePosition, VMFParseError
from .vmf_import.parser import parse_vmf_text

_SKYNAME_PATTERN = re.compile(r"^[a-zA-Z0-9_]+$")
_BACKUP_SUFFIX = ".pre-skybox.vmf"


class VMFSkyboxPatchError(ValueError):
    """The VMF cannot be patched safely; the file was not modified."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class VMFSkyboxChange:
    target: str
    key: str
    old_value: str | None
    new_value: str


@dataclass(frozen=True)
class VMFSkyboxPatchResult:
    text: str
    changes: tuple[VMFSkyboxChange, ...]
    added_entities: tuple[str, ...]
    warnings: tuple[str, ...]
    output_path: Path | None = None
    backup_path: Path | None = None


def _line_starts(text: str) -> list[int]:
    starts = [0]
    index = 0
    length = len(text)
    while index < length:
        character = text[index]
        if character == "\r":
            index += 2 if index + 1 < length and text[index + 1] == "\n" else 1
            starts.append(index)
        elif character == "\n":
            index += 1
            starts.append(index)
        else:
            index += 1
    return starts


def _properties(block: RawVMFBlock) -> list[RawVMFProperty]:
    return [entry for entry in block.entries if isinstance(entry, RawVMFProperty)]


def _first_value(block: RawVMFBlock, key: str) -> str | None:
    for prop in _properties(block):
        if prop.key.lower() == key.lower():
            return prop.value
    return None


def _atmosphere_values(atmosphere: SkyboxAtmosphere) -> dict[str, dict[str, str]]:
    pitch = format_float(float(atmosphere.sun_pitch_degrees))
    yaw = format_float(float(atmosphere.sun_yaw_degrees))
    angles = f"{pitch} {yaw} 0"
    fog_color2 = derive_secondary_fog_color(atmosphere.fog_color, sun_light=atmosphere.sun_light)
    fog_dir = sun_fog_direction(float(atmosphere.sun_yaw_degrees))
    fog_blend = "1" if fog_color2 != atmosphere.fog_color else "0"
    fog_max_density = format_float(clamp_fog_max_density(DEFAULT_FOG_MAX_DENSITY))
    return {
        "light_environment": {
            "pitch": pitch,
            "angles": angles,
            "_light": atmosphere.sun_light,
            "_ambient": atmosphere.ambient_light,
        },
        "env_sun": {
            "use_angles": "1",
            "pitch": pitch,
            "angles": angles,
            "rendercolor": atmosphere.env_sun_color,
        },
        "env_fog_controller": {
            "spawnflags": "1",
            "fogenable": "1",
            "fogblend": fog_blend,
            "fogcolor": atmosphere.fog_color,
            "fogcolor2": fog_color2,
            "fogdir": fog_dir,
            "fogmaxdensity": fog_max_density,
            "farz": str(DEFAULT_SAFE_FARZ_HU),
        },
    }


def _check_safe(value: str, label: str) -> None:
    if any(character in value for character in '"\r\n{}'):
        raise VMFSkyboxPatchError("unsafe_value", f"{label} contains characters not allowed in a VMF value")


def patch_vmf_skybox_text(
    text: str,
    skyname: str,
    atmosphere: SkyboxAtmosphere,
    *,
    apply_atmosphere: bool = True,
    include_env_sun: bool = True,
) -> VMFSkyboxPatchResult:
    """Return patched VMF text; raise :class:`VMFSkyboxPatchError` if it is not safe.

    ``apply_atmosphere=False`` changes only ``skyname``; ``include_env_sun=False`` neither
    edits nor adds an ``env_sun``.
    """

    if not isinstance(skyname, str) or not _SKYNAME_PATTERN.match(skyname):
        raise VMFSkyboxPatchError("invalid_skyname", "skyname must match ^[a-zA-Z0-9_]+$")
    targets = _atmosphere_values(atmosphere) if apply_atmosphere else {}
    if not include_env_sun:
        targets.pop("env_sun", None)
    for classname, values in targets.items():
        for key, value in values.items():
            _check_safe(value, f"{classname}.{key}")
    try:
        document = parse_vmf_text(text)
    except VMFParseError as error:
        raise VMFSkyboxPatchError("vmf_parse_failed", f"VMF could not be parsed: {error}") from error

    starts = _line_starts(text)

    def offset(position: SourcePosition) -> int:
        return starts[position.line - 1] + position.column - 1

    newline = "\r\n" if "\r\n" in text else "\n"
    edits: list[tuple[int, int, str]] = []
    changes: list[VMFSkyboxChange] = []
    warnings: list[str] = []
    added: list[str] = []

    def indent_of(prop: RawVMFProperty) -> str:
        key_start = offset(prop.key_span.start)
        line_start = starts[prop.key_span.start.line - 1]
        prefix = text[line_start:key_start]
        return prefix if prefix.strip() == "" else "\t"

    def set_keys(block: RawVMFBlock, label: str, values: dict[str, str]) -> None:
        props = _properties(block)
        for key, value in values.items():
            matches = [prop for prop in props if prop.key.lower() == key.lower()]
            if matches:
                for prop in matches:
                    if prop.value != value:
                        edits.append((offset(prop.value_span.start), offset(prop.value_span.end), f'"{value}"'))
                        changes.append(VMFSkyboxChange(label, key, prop.value, value))
            elif props:
                anchor = props[-1]
                insertion = f'{newline}{indent_of(anchor)}"{key}" "{value}"'
                edits.append((offset(anchor.span.end), offset(anchor.span.end), insertion))
                changes.append(VMFSkyboxChange(label, key, None, value))
            else:
                position = offset(block.open_span.end)
                edits.append((position, position, f'{newline}\t"{key}" "{value}"'))
                changes.append(VMFSkyboxChange(label, key, None, value))

    top_blocks = document.blocks
    worlds = [block for block in top_blocks if block.name.lower() == "world"]
    if len(worlds) != 1:
        raise VMFSkyboxPatchError("world_block", f"expected exactly one world block, found {len(worlds)}")
    set_keys(worlds[0], "world", {"skyname": skyname})

    entities = [block for block in top_blocks if block.name.lower() == "entity"]
    by_class: dict[str, list[RawVMFBlock]] = {}
    for entity in entities:
        classname = (_first_value(entity, "classname") or "").lower()
        by_class.setdefault(classname, []).append(entity)

    fog_start_world: float | None = None
    fog_end_world: float | None = None
    for classname, values in targets.items():
        for entity in by_class.get(classname, []):
            label = f"{classname}#{_first_value(entity, 'id') or '?'}"
            entity_values = dict(values)
            if classname == "env_fog_controller":
                raw_fs = _first_value(entity, "fogstart")
                raw_fe = _first_value(entity, "fogend")
                raw_farz = _first_value(entity, "farz")
                try:
                    if raw_farz is not None and float(raw_farz) >= float(DEFAULT_SAFE_FARZ_HU):
                        entity_values["farz"] = raw_farz
                except ValueError:
                    pass
                try:
                    if raw_fs is not None and fog_start_world is None:
                        fog_start_world = float(raw_fs)
                    if raw_fe is not None and fog_end_world is None:
                        fog_end_world = float(raw_fe)
                except ValueError:
                    pass
            set_keys(entity, label, entity_values)

    # Synchronize every sky_camera mathematically with env_fog_controller (exact colors, blend, dir,
    # density, and distances in world units; the engine applies the skybox scale) so 3D-skybox horizons never show a color or haze break.
    # Only patch sky_camera fog when an env_fog_controller is actually present in the map; otherwise
    # enabling fog on sky_camera alone creates a fogged 3D skybox against an unfogged playable world.
    if apply_atmosphere and "env_fog_controller" in targets and by_class.get("env_fog_controller"):
        base_fog = {
            key: value
            for key, value in targets["env_fog_controller"].items()
            if key not in ("spawnflags", "farz")
        }
        for entity in by_class.get("sky_camera", []):
            label = f"sky_camera#{_first_value(entity, 'id') or '?'}"
            cam_values = dict(base_fog)
            if fog_start_world is not None and fog_end_world is not None:
                cam_values["fogstart"] = format_float(fog_start_world)
                cam_values["fogend"] = format_float(fog_end_world)
            set_keys(entity, label, cam_values)

    yaw = format_float(float(atmosphere.sun_yaw_degrees))
    for entity in by_class.get("shadow_control", []) if apply_atmosphere else []:
        current = _first_value(entity, "angles")
        parts = (current or "").split()
        new_angles = f"{parts[0]} {yaw} {parts[2]}" if len(parts) == 3 else f"55 {yaw} 0"
        set_keys(entity, f"shadow_control#{_first_value(entity, 'id') or '?'}", {"angles": new_angles})

    # Missing entities: light_environment and env_sun are added at an existing point entity's origin.
    missing = [name for name in ("light_environment", "env_sun") if name in targets and not by_class.get(name)]
    if missing:
        anchor_origin = None
        for preferred in (True, False):
            for entity in entities:
                classname = (_first_value(entity, "classname") or "").lower()
                if preferred and "player" not in classname and "spawn" not in classname:
                    continue
                origin = _first_value(entity, "origin")
                has_solid = any(child.name.lower() == "solid" for child in entity.blocks)
                if origin is not None and not has_solid and len(origin.split()) == 3:
                    anchor_origin = origin
                    break
            if anchor_origin is not None:
                break
        if anchor_origin is None:
            warnings.append(
                f"no point entity with an origin found; add {', '.join(missing)} manually in Hammer"
            )
        else:
            max_id = 0
            for match in re.finditer(r'"id"\s+"(\d+)"', text):
                max_id = max(max_id, int(match.group(1)))
            insert_after = entities[-1] if entities else worlds[0]
            position = offset(insert_after.span.end)
            blocks: list[str] = []
            for classname in missing:
                max_id += 1
                keys = [("id", str(max_id)), ("classname", classname), *targets[classname].items()]
                if classname == "light_environment":
                    keys += [("_lightHDR", "-1 -1 -1 1"), ("_ambientHDR", "-1 -1 -1 1"), ("_lightscaleHDR", "1"),
                             ("_AmbientScaleHDR", "1"), ("SunSpreadAngle", "5")]
                else:
                    keys += [("size", "16"), ("material", "sprites/light_glow02_add_noz.spr"),
                             ("overlaymaterial", "sprites/light_glow02_add_noz.spr"), ("overlaysize", "-1"),
                             ("overlaycolor", "0 0 0")]
                keys.append(("origin", anchor_origin))
                lines = ["entity", "{", *[f'\t"{key}" "{value}"' for key, value in keys], "}"]
                blocks.append(newline.join(lines))
                added.append(f"{classname}#{max_id} at origin {anchor_origin}")
                changes.append(VMFSkyboxChange(f"{classname}#{max_id}", "classname", None, classname))
            edits.append((position, position, newline + newline.join(blocks)))
    if apply_atmosphere and not by_class.get("env_fog_controller"):
        warnings.append("no env_fog_controller in the map; fog colour was not applied")

    patched = text
    for start, end, replacement in sorted(edits, key=lambda edit: (edit[0], edit[1]), reverse=True):
        patched = patched[:start] + replacement + patched[end:]
    try:
        parse_vmf_text(patched)
    except VMFParseError as error:  # defensive: a patch must never yield an unparsable VMF
        raise VMFSkyboxPatchError("patch_invalid", f"patched VMF failed to parse: {error}") from error
    return VMFSkyboxPatchResult(
        text=patched, changes=tuple(changes), added_entities=tuple(added), warnings=tuple(warnings)
    )


def _read_text(path: Path) -> tuple[str, str]:
    data = path.read_bytes()
    try:
        return data.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("latin-1"), "latin-1"


def backup_path_for(path: Path) -> Path:
    return path.with_name(path.stem + _BACKUP_SUFFIX)


def patch_vmf_skybox_file(
    path: str | Path,
    skyname: str,
    atmosphere: SkyboxAtmosphere,
    *,
    output_path: str | Path | None = None,
    apply_atmosphere: bool = True,
    include_env_sun: bool = True,
) -> VMFSkyboxPatchResult:
    """Patch ``path`` (in place by default) atomically.

    In-place patches keep the very first original as ``<name>.pre-skybox.vmf``;
    later patches never overwrite that backup.
    """

    source = Path(path)
    text, encoding = _read_text(source)
    result = patch_vmf_skybox_text(
        text, skyname, atmosphere, apply_atmosphere=apply_atmosphere, include_env_sun=include_env_sun
    )
    target = Path(output_path) if output_path is not None else source
    backup = None
    if target.resolve() == source.resolve():
        backup = backup_path_for(source)
        if not backup.exists():
            backup.write_bytes(source.read_bytes())
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(handle, "w", encoding=encoding, newline="") as stream:
            stream.write(result.text)
        os.replace(temp_name, target)
    except BaseException:
        Path(temp_name).unlink(missing_ok=True)
        raise
    return VMFSkyboxPatchResult(
        text=result.text,
        changes=result.changes,
        added_entities=result.added_entities,
        warnings=result.warnings,
        output_path=target,
        backup_path=backup,
    )


__all__ = [
    "VMFSkyboxChange",
    "VMFSkyboxPatchError",
    "VMFSkyboxPatchResult",
    "backup_path_for",
    "patch_vmf_skybox_file",
    "patch_vmf_skybox_text",
]
