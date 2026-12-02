"""Narrow Empires FGD and mounted game-asset checks for QA map bundles."""

from __future__ import annotations

import re
import struct
from pathlib import Path


_FGD_HEADER = re.compile(r"(?m)^@(?P<kind>[A-Za-z]+)\b(?P<header>[^\r\n]*)")
_FGD_NAME = re.compile(r"=\s*([A-Za-z_]\w*)\s*:?[ \t]*$")
_FGD_FIELD = re.compile(r"(?mi)^\s*(?!//)(?!input\b|output\b)([A-Za-z_]\w*)\s*\(")
_FGD_INCLUDE = re.compile(r'(?mi)^\s*@include\s+"([^"\r\n]+)"')
_VPK_SIGNATURE = 0x55AA1234


def validate_empires_fgd(document, fgd_path: Path, *, required_classes: tuple[str, ...] = ()) -> dict[str, object]:
    """Check starter entity classes and emitted keyvalues against FGD classes.

    Included BaseClass and Half-Life 2 FGD files are parsed recursively so
    inherited Empires entity keyvalues are accepted. ``origin``,
    ``spawnflags`` and ``classname`` are intrinsic Source entity fields.
    """

    fgd_path = Path(fgd_path).resolve()
    if not fgd_path.is_file():
        return {"status": "BLOCKED", "fgd": str(fgd_path), "reason": "Empires FGD is missing"}
    definitions: dict[str, tuple[list[str], set[str], str]] = {}
    visited: set[Path] = set()
    missing_includes: list[str] = []

    def visit(path: Path) -> None:
        path = path.resolve()
        if path in visited:
            return
        visited.add(path)
        if not path.is_file():
            missing_includes.append(str(path))
            return
        text = path.read_text(encoding="utf-8", errors="replace")
        for include in _FGD_INCLUDE.findall(text):
            visit(path.parent / include)
        for match in _FGD_HEADER.finditer(text):
            name_match = _FGD_NAME.search(match["header"])
            if name_match is None:
                continue
            name = name_match.group(1)
            bases_match = re.search(r"\bbase\(([^)]*)\)", match["header"])
            bases = [value.strip() for value in bases_match.group(1).split(",")] if bases_match else []
            opening = text.find("[", match.end())
            next_header = text.find("\n@", match.end())
            body = ""
            if opening >= 0 and (next_header < 0 or opening < next_header):
                closing = _matching_fgd_bracket(text, opening)
                body = text[opening + 1 : closing]
            fields = {value.casefold() for value in _FGD_FIELD.findall(body)}
            definitions[name] = (bases, fields, match["kind"])

    visit(fgd_path)
    if missing_includes:
        return {
            "status": "BLOCKED",
            "fgd": str(fgd_path),
            "reason": "FGD include is missing",
            "missing_includes": sorted(set(missing_includes)),
        }

    def inherited_fields(name: str, seen: set[str] | None = None) -> set[str]:
        seen = set() if seen is None else seen
        if name in seen or name not in definitions:
            return set()
        seen.add(name)
        bases, fields, _kind = definitions[name]
        result = set(fields)
        for base in bases:
            result.update(inherited_fields(base, seen))
        return result

    actual_classes: set[str] = set()
    unknown_classes: set[str] = set()
    unknown_fields: list[dict[str, str]] = []
    for entity in document.entities:
        classname = entity.classname
        if classname == "light_environment":
            continue  # standard Source lighting entity, outside empires.fgd
        actual_classes.add(classname)
        if classname not in definitions:
            unknown_classes.add(classname)
            continue
        allowed = inherited_fields(classname)
        for key, _value in entity.properties:
            if key.casefold() in {"classname", "origin", "spawnflags"}:
                continue
            if key.casefold() not in allowed:
                unknown_fields.append({"classname": classname, "key": key})
    for classname in required_classes:
        if classname not in definitions:
            unknown_classes.add(classname)

    return {
        "status": "PASS" if not unknown_classes and not unknown_fields else "FAIL",
        "fgd": str(fgd_path),
        "included_fgds": sorted(str(path) for path in visited if path != fgd_path),
        "checked_entity_classnames": sorted(actual_classes),
        "required_but_initially_absent_classnames": sorted(set(required_classes) - actual_classes),
        "unknown_classnames": sorted(unknown_classes),
        "unknown_keyvalues": unknown_fields,
    }


def validate_required_map_resources(manifest: dict, output_dir: Path, game_dir: Path) -> dict[str, object]:
    """Check generated overview files and referenced loose or VPK game assets."""

    output_dir = Path(output_dir).resolve()
    game_dir = Path(game_dir).resolve()
    vpk_index: set[str] = set()
    index_paths: list[Path] = []
    missing_indexes: list[str] = []
    roots = {game_dir, game_dir.parent / "hl2"}
    for root in sorted(roots):
        if not root.is_dir():
            continue
        for path in sorted(root.glob("*_dir.vpk")):
            index_paths.append(path)
            try:
                vpk_index.update(_read_vpk_directory(path))
            except (OSError, ValueError) as error:
                missing_indexes.append(f"{path}: {error}")

    generated: list[str] = []
    mounted: list[str] = []
    missing_generated: list[str] = []
    missing_game_assets: list[str] = []
    for raw_path in manifest.get("required_map_resources", []):
        asset = str(raw_path).replace("\\", "/").lstrip("/")
        if asset.startswith(("materials/maps/", "resource/maps/")):
            generated.append(asset)
            if not (output_dir / asset).is_file():
                missing_generated.append(asset)
            continue
        mounted.append(asset)
        if not (game_dir / asset).is_file() and asset.casefold() not in vpk_index:
            missing_game_assets.append(asset)

    status = "PASS" if not missing_generated and not missing_game_assets and not missing_indexes else "FAIL"
    return {
        "status": status,
        "generated_files": generated,
        "missing_generated_files": missing_generated,
        "mounted_game_assets": mounted,
        "missing_game_assets": missing_game_assets,
        "vpk_indexes_checked": [str(path) for path in index_paths],
        "vpk_index_errors": missing_indexes,
    }


def _matching_fgd_bracket(text: str, start: int) -> int:
    depth = 0
    quoted = False
    escaped = False
    comment = False
    for index in range(start, len(text)):
        char = text[index]
        next_char = text[index + 1] if index + 1 < len(text) else ""
        if comment:
            if char == "\n":
                comment = False
            continue
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == "/" and next_char == "/":
            comment = True
            continue
        if char == '"':
            quoted = True
        elif char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return index
    raise ValueError("FGD class block has unbalanced brackets")


def _read_vpk_directory(path: Path) -> set[str]:
    data = Path(path).read_bytes()
    if len(data) < 12:
        raise ValueError("VPK header is truncated")
    signature, version, tree_size = struct.unpack_from("<III", data, 0)
    if signature != _VPK_SIGNATURE or version not in (1, 2):
        raise ValueError("unsupported VPK signature or version")
    header_size = 12 if version == 1 else 28
    tree_end = header_size + tree_size
    if tree_end > len(data):
        raise ValueError("VPK tree is truncated")
    cursor = header_size

    def read_string() -> str:
        nonlocal cursor
        end = data.find(b"\0", cursor, tree_end)
        if end < 0:
            raise ValueError("VPK tree string is unterminated")
        value = data[cursor:end].decode("utf-8", errors="replace")
        cursor = end + 1
        return value

    paths: set[str] = set()
    while cursor < tree_end:
        extension = read_string()
        if not extension:
            break
        while cursor < tree_end:
            directory = read_string()
            if not directory:
                break
            while cursor < tree_end:
                filename = read_string()
                if not filename:
                    break
                if cursor + 18 > tree_end:
                    raise ValueError("VPK entry header is truncated")
                _crc, preload_bytes, _archive, _offset, _length, _terminator = struct.unpack_from("<IHHIIH", data, cursor)
                cursor += 18 + preload_bytes
                filename = f"{filename}.{extension}"
                full_path = filename if directory == " " else f"{directory}/{filename}"
                paths.add(full_path.replace("\\", "/").casefold())
                if cursor > tree_end:
                    raise ValueError("VPK preload bytes exceed the tree")
    return paths


__all__ = ["validate_empires_fgd", "validate_required_map_resources"]
