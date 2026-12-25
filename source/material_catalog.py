"""Read-only lookup of materials in a Source game directory (D-097).

Reads Valve VPK directory files (format version 1 and 2) and loose
``materials/`` files without any third-party dependency.  The catalog answers
two questions the exporter cannot answer from its own data:

- does a material name exist in the target game installation, and
- does every texture its VMT names (``$basetexture``, ``$basetexture2``,
  ``$bumpmap``, ``$bumpmap2``, ``$detail``) exist as well.

Nothing here writes to the game directory.  Commented VMT lines are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import struct

from core.source_paths import (
    normalize_material_name,
    normalize_source_relpath,
    normalize_texture_name,
)

VPK_SIGNATURE = 0x55AA1234
_EMBEDDED_ARCHIVE = 0x7FFF
_TEXTURE_KEYS = ("$basetexture", "$basetexture2", "$bumpmap", "$bumpmap2", "$blendmodulatetexture", "$detail")
USABLE_TERRAIN_SHADERS: frozenset[str] = frozenset({"worldvertextransition", "lightmappedgeneric"})
_EXCLUDED_MATERIAL_PREFIXES: tuple[str, ...] = (
    "models/",
    "tools/",
    "vgui/",
    "hud/",
    "skybox/",
    "sprites/",
    "effects/",
    "console/",
    "debug/",
    "editor/",
    "engine/",
    "hlmv/",
    "lights/",
    "particle/",
    "particles/",
    "postprocess/",
    "shadertest/",
    "voice/",
    "dev/",
)
_VMT_KV_RE = re.compile(r'^\s*"?([\$%][A-Za-z0-9_]+)"?\s+"?([^"\r\n]+?)"?\s*$')


class MaterialCatalogError(ValueError):
    """Raised for unreadable or malformed VPK directory files."""


@dataclass(frozen=True)
class _VPKEntry:
    archive_index: int
    offset: int
    length: int
    preload: bytes


@dataclass(frozen=True)
class _VPKDirectory:
    path: Path
    tree_end: int
    entries: dict[str, _VPKEntry]

    def read(self, name: str) -> bytes:
        entry = self.entries[name]
        if entry.length == 0:
            return entry.preload
        if entry.archive_index == _EMBEDDED_ARCHIVE:
            archive = self.path
            offset = self.tree_end + entry.offset
        else:
            prefix = self.path.name[: -len("_dir.vpk")]
            archive = self.path.with_name(f"{prefix}_{entry.archive_index:03d}.vpk")
            offset = entry.offset
        with archive.open("rb") as stream:
            stream.seek(offset)
            data = stream.read(entry.length)
        if len(data) != entry.length:
            raise MaterialCatalogError(f"truncated VPK archive: {archive}")
        return entry.preload + data


def read_vpk_directory(path: str | Path) -> _VPKDirectory:
    """Parse one ``*_dir.vpk`` tree; entry names are lower-case ``dir/name.ext``."""

    target = Path(path)
    data = target.read_bytes()
    if len(data) < 12:
        raise MaterialCatalogError(f"not a VPK directory file: {target}")
    signature, version, tree_size = struct.unpack_from("<III", data, 0)
    if signature != VPK_SIGNATURE or version not in (1, 2):
        raise MaterialCatalogError(f"unsupported VPK header in {target}")
    position = 12 if version == 1 else 28
    tree_start = position

    def string() -> str:
        nonlocal position
        end = data.find(b"\0", position)
        if end < 0:
            raise MaterialCatalogError(f"unterminated string in {target}")
        text = data[position:end].decode("latin-1")
        position = end + 1
        return text

    entries: dict[str, _VPKEntry] = {}
    while extension := string():
        while directory := string():
            while name := string():
                if position + 18 > len(data):
                    raise MaterialCatalogError(f"truncated VPK entry in {target}")
                _crc, preload_size, archive_index, offset, length, terminator = struct.unpack_from(
                    "<IHHIIH", data, position
                )
                position += 18
                if terminator != 0xFFFF:
                    raise MaterialCatalogError(f"bad VPK entry terminator in {target}")
                preload = data[position : position + preload_size]
                position += preload_size
                folder = "" if directory == " " else f"{directory}/"
                entries[f"{folder}{name}.{extension}".lower()] = _VPKEntry(archive_index, offset, length, preload)
    return _VPKDirectory(target, tree_start + tree_size, entries)


def _strip_vmt_comment(raw_line: str) -> str:
    """Strip ``//`` line comments that lie outside double-quoted VMT tokens."""

    in_quotes = False
    idx = 0
    limit = len(raw_line)
    while idx < limit:
        ch = raw_line[idx]
        if ch == '"':
            in_quotes = not in_quotes
        elif ch == "/" and not in_quotes and idx + 1 < limit and raw_line[idx + 1] == "/":
            return raw_line[:idx]
        idx += 1
    return raw_line


def vmt_texture_references(vmt_text: str) -> tuple[str, ...]:
    """Return the texture names an uncommented VMT references, in key order."""

    found: list[str] = []
    for raw_line in vmt_text.splitlines():
        line = _strip_vmt_comment(raw_line)
        match = re.match(r'\s*"?(\$[A-Za-z0-9_]+)"?\s+"?([^"\s]+)"?', line)
        if match and match.group(1).lower() in _TEXTURE_KEYS:
            found.append(normalize_texture_name(match.group(2)))
    return tuple(found)


def vmt_shader(vmt_text: str) -> str | None:
    """Return the shader name on the first non-comment line, if any."""

    for raw_line in vmt_text.splitlines():
        line = _strip_vmt_comment(raw_line).strip()
        if line:
            return line.strip('"').split()[0].strip('"')
    return None


def vmt_parameters(vmt_text: str) -> dict[str, str]:
    """Return uncommented ``$key``/``%key`` parameters as lower-case keys."""

    params: dict[str, str] = {}
    for raw_line in vmt_text.splitlines():
        line = _strip_vmt_comment(raw_line).strip()
        if not line:
            continue
        match = _VMT_KV_RE.match(line)
        if match:
            params.setdefault(match.group(1).lower(), match.group(2).strip())
    return params


@dataclass(frozen=True)
class MaterialCatalogEntry:
    """Filtered metadata for one usable terrain/brush material in a game directory."""

    name: str
    shader: str
    basetexture: str | None
    basetexture2: str | None = None
    has_seamless_scale: bool = False
    has_detailtype: bool = False
    has_bumpmap: bool = False
    surfaceprop: str | None = None
    surfaceprop2: str | None = None
    complete: bool = True

    @property
    def is_blend(self) -> bool:
        return self.shader.lower() == "worldvertextransition"

    @property
    def is_decal(self) -> bool:
        return self.name.startswith("decals/") or "overlay" in self.name or "pathway" in self.name


@dataclass(frozen=True)
class MaterialCheck:
    """Result of checking one material name against a catalog."""

    material: str
    exists: bool
    shader: str | None
    textures: tuple[str, ...]
    missing_textures: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return self.exists and not self.missing_textures


class MaterialCatalog:
    """Materials and textures available in one game directory."""

    def __init__(self, game_dir: str | Path) -> None:
        self.game_dir = Path(game_dir)
        if not self.game_dir.is_dir():
            raise MaterialCatalogError(f"game directory does not exist: {self.game_dir}")
        self._directories = tuple(
            read_vpk_directory(path) for path in sorted(self.game_dir.glob("*_dir.vpk"))
        )

    def _loose(self, relative: str) -> Path | None:
        candidate = self.game_dir / relative
        return candidate if candidate.is_file() else None

    def _read(self, relative: str) -> bytes | None:
        loose = self._loose(relative)
        if loose is not None:
            return loose.read_bytes()
        for directory in self._directories:
            if relative in directory.entries:
                return directory.read(relative)
        return None

    def read_file(self, relative: str) -> bytes | None:
        """Bytes of a loose or VPK file such as ``materials/x.vtf`` (lower-case path), or ``None``."""

        return self._read(normalize_source_relpath(relative))

    def _exists(self, relative: str) -> bool:
        if self._loose(relative) is not None:
            return True
        return any(relative in directory.entries for directory in self._directories)

    def check(self, material: str) -> MaterialCheck:
        name = normalize_material_name(material)
        raw = self._read(f"materials/{name}.vmt")
        if raw is None:
            return MaterialCheck(name, False, None, (), ())
        text = raw.decode("latin-1")
        textures = vmt_texture_references(text)
        missing = tuple(texture for texture in textures if not self._exists(f"materials/{texture}.vtf"))
        return MaterialCheck(name, True, vmt_shader(text), textures, missing)

    def vpk_fingerprint(self) -> str:
        """Short deterministic hash of VPK archives and game directory path for cache keying."""

        digest = hashlib.sha256()
        digest.update(str(self.game_dir.resolve()).encode("utf-8"))
        for directory in self._directories:
            try:
                stat = directory.path.stat()
                digest.update(f"{directory.path.name}:{stat.st_size}:{int(stat.st_mtime)}".encode("utf-8"))
            except OSError:
                digest.update(directory.path.name.encode("utf-8"))
        return digest.hexdigest()[:16]

    def _iter_vmt_names(self) -> list[str]:
        seen: set[str] = set()
        for directory in self._directories:
            for entry_name in directory.entries:
                if entry_name.startswith("materials/") and entry_name.endswith(".vmt"):
                    seen.add(entry_name[len("materials/") : -4])
        loose_root = self.game_dir / "materials"
        if loose_root.is_dir():
            for vmt_path in loose_root.rglob("*.vmt"):
                try:
                    rel = vmt_path.relative_to(loose_root).as_posix().lower()
                except ValueError:
                    continue
                if rel.endswith(".vmt"):
                    seen.add(rel[:-4])
        return sorted(seen)

    def list_usable_materials(
        self,
        *,
        shaders: frozenset[str] = USABLE_TERRAIN_SHADERS,
        include_decals: bool = True,
        complete_only: bool = True,
    ) -> tuple[MaterialCatalogEntry, ...]:
        """Return usable world/terrain materials, strictly excluding prop/model & UI shaders."""

        allowed = {s.lower() for s in shaders}
        entries: list[MaterialCatalogEntry] = []
        for mat_name in self._iter_vmt_names():
            if any(mat_name.startswith(prefix) for prefix in _EXCLUDED_MATERIAL_PREFIXES):
                continue
            if not include_decals and mat_name.startswith("decals/"):
                continue
            raw = self._read(f"materials/{mat_name}.vmt")
            if raw is None:
                continue
            text = raw.decode("latin-1", errors="replace")
            shader = vmt_shader(text)
            if shader is None or shader.lower() not in allowed:
                continue
            params = vmt_parameters(text)
            base1_raw = params.get("$basetexture")
            base2_raw = params.get("$basetexture2")
            base1 = normalize_texture_name(base1_raw) if base1_raw else None
            base2 = normalize_texture_name(base2_raw) if base2_raw else None
            if base1 is None:
                continue
            base1_ok = self._exists(f"materials/{base1}.vtf")
            base2_ok = True if base2 is None else self._exists(f"materials/{base2}.vtf")
            complete = base1_ok and base2_ok
            if complete_only and not complete:
                continue
            entries.append(
                MaterialCatalogEntry(
                    name=mat_name,
                    shader=shader,
                    basetexture=base1,
                    basetexture2=base2,
                    has_seamless_scale="$seamless_scale" in params,
                    has_detailtype="%detailtype" in params,
                    has_bumpmap=("$bumpmap" in params or "$bumpmap2" in params),
                    surfaceprop=params.get("$surfaceprop"),
                    surfaceprop2=params.get("$surfaceprop2"),
                    complete=complete,
                )
            )
        return tuple(entries)


__all__ = [
    "MaterialCatalog",
    "MaterialCatalogEntry",
    "MaterialCatalogError",
    "MaterialCheck",
    "USABLE_TERRAIN_SHADERS",
    "read_vpk_directory",
    "vmt_parameters",
    "vmt_shader",
    "vmt_texture_references",
]
