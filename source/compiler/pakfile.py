"""Embed every non-official asset a compiled BSP references into its pakfile lump (D-152).

A shared BSP must be self-contained: a client that only has the stock Empires
install sees missing textures (or a missing sky) for every material, texture or
model that exists only as a loose file on the build machine – for example the
generated custom skybox (D-140/D-141) or the per-map minimap (D-133).

The service reads the references straight from the compiled BSP, so the result
does not depend on how the map was exported:

- texture data strings (brush, displacement and overlay materials),
- worldspawn ``skyname`` (six LDR faces required, ``_hdr`` faces packed when present)
  and ``detailmaterial``,
- entity ``material`` / ``overlaymaterial`` / ``model`` keys (``.vmt``/``.spr`` as materials,
  ``.mdl`` as models),
- static prop models from the ``sprp`` game lump, including the model's companion files and
  the materials named in the ``.mdl`` (texture names x ``$cdmaterials`` paths),
- the optional minimap ``materials/maps/<map>.vmt`` and ``resource/maps/<map>.txt``.

Each referenced file is classified, in this order: already inside the BSP pakfile, found
below an explicit ``search_roots`` directory (packed), official (a VPK or shared engine
directory named in ``gameinfo.txt``; skipped), loose in the game directory (packed), or missing.  VMTs that get packed are
followed to their textures and ``include`` materials.  Sounds are not scanned.

The pakfile is rewritten as an uncompressed ZIP (``ZIP_STORED``, the only method SDK 2013
reads) with sorted names and a fixed timestamp, so identical inputs give identical bytes.
The BSP is replaced atomically; on any error it stays unchanged.  Nothing is deployed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import os
from pathlib import Path
import sys
import re
import struct
import tempfile
from threading import Event
from time import monotonic
import zipfile

from ..material_catalog import MaterialCatalogError, read_vpk_directory
from .fs_utils import atomic_replace, safe_unlink
from .results import CompileDiagnostic, DiagnosticSeverity

BSP_IDENT = b"VBSP"
HEADER_LUMPS = 64
HEADER_SIZE = 8 + HEADER_LUMPS * 16 + 4
LUMP_ENTITIES = 0
LUMP_GAME_LUMP = 35
LUMP_PAKFILE = 40
LUMP_TEXDATA_STRING_DATA = 43
SPRP_ID = int.from_bytes(b"sprp", "big")
ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
SKY_SUFFIXES = ("bk", "dn", "ft", "lf", "rt", "up")
MODEL_COMPANIONS = (".vvd", ".dx90.vtx", ".dx80.vtx", ".sw.vtx", ".vtx", ".phy", ".ani")
MATERIAL_ENTITY_KEYS = ("material", "overlaymaterial", "detailmaterial")
_SOUND_PREFIX_CHARS = "*#@><^)(}!$?&~`+%"
_BSP_CUBEMAP_VTF_RE = re.compile(r"^materials/maps/[^/]+/c-?\d+_-?\d+_-?\d+(?:\.hdr)?\.vtf$", re.IGNORECASE)
_PCF_VMT_RE = re.compile(rb"([A-Za-z0-9_./\\-]+\.vmt)", re.IGNORECASE)
_PARTICLE_MANIFEST_FILE_RE = re.compile(r'"file"\s+"(!?[^"]+)"', re.IGNORECASE)
# VMT keys whose value is a texture (``materials/<value>.vtf``).
TEXTURE_KEYS = frozenset({
    "$basetexture", "$basetexture2", "$bumpmap", "$bumpmap2", "$normalmap", "$normalmap2",
    "$detail", "$detail2", "$detailtexture", "$envmap", "$envmapmask", "$blendmodulatetexture",
    "$dudvmap", "$selfillummask", "$phongexponenttexture", "$lightwarptexture", "$ambientoccltexture",
    "$hdrbasetexture", "$hdrcompressedtexture", "$iris", "$corneatexture", "$texture2",
    "$refracttinttexture", "$flowmap", "$flow_noise_texture",
})
MATERIAL_VALUE_KEYS = frozenset({
    "include", "$fallbackmaterial", "$bottommaterial", "$underwateroverlay",
    "$crackmaterial", "$material", "$modelmaterial",
})
_VMT_TOKEN = re.compile(r'"([^"]*)"|([{}])|([^\s{}"]+)')


class PakfileError(ValueError):
    """Raised for an unreadable BSP or pakfile lump."""


@dataclass(frozen=True)
class PakRequest:
    """Inputs for one pakfile pass on a compiled (and lit) BSP.

    ``search_roots`` are directories in game layout (``materials/…``, ``models/…``,
    ``resource/…``) holding the project's own generated files; they are searched before the
    game directory and their matches are always packed.  ``map_name`` names the minimap files
    (``materials/maps/<map_name>.vmt``); it defaults to the BSP stem.
    """

    bsp_path: Path
    game_path: Path
    search_roots: tuple[Path, ...] = ()
    map_name: str | None = None
    mprefab_bundles: tuple[Path, ...] = ()
    extra_pak_entries: tuple[tuple[str, bytes], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "bsp_path", Path(self.bsp_path))
        object.__setattr__(self, "game_path", Path(self.game_path))
        object.__setattr__(self, "search_roots", tuple(Path(root) for root in self.search_roots))
        object.__setattr__(self, "mprefab_bundles", tuple(Path(bp) for bp in self.mprefab_bundles))
        object.__setattr__(
            self,
            "extra_pak_entries",
            tuple((str(rel), bytes(payload)) for rel, payload in self.extra_pak_entries),
        )

    @property
    def minimap_name(self) -> str:
        return (self.map_name or self.bsp_path.stem).lower()


@dataclass(frozen=True)
class PakResult:
    """Structured outcome of one pakfile pass; the BSP is unchanged unless ``packed`` is non-empty."""

    success: bool
    bsp_path: Path
    packed: tuple[str, ...] = ()
    already_in_bsp: tuple[str, ...] = ()
    official: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    pakfile_bytes: int = 0
    duration_seconds: float = 0.0
    diagnostics: tuple[CompileDiagnostic, ...] = ()
    cancelled: bool = False

    def log_text(self) -> str:
        lines = [
            f"pakfile: {len(self.packed)} file(s) packed, {len(self.already_in_bsp)} already in BSP, "
            f"{len(self.official)} official (VPK), {len(self.missing)} missing; pakfile {self.pakfile_bytes} bytes",
        ]
        lines += [f"  packed  {name}" for name in self.packed]
        lines += [f"  MISSING {name}" for name in self.missing]
        lines += [f"  {item.severity.value}: {item.code}: {item.message}" for item in self.diagnostics]
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, object]:
        return {
            "success": self.success,
            "bsp": str(self.bsp_path),
            "packed": list(self.packed),
            "already_in_bsp": list(self.already_in_bsp),
            "official_count": len(self.official),
            "missing": list(self.missing),
            "pakfile_bytes": self.pakfile_bytes,
            "diagnostics": [
                {"code": item.code, "message": item.message, "severity": item.severity.value}
                for item in self.diagnostics
            ],
        }


# --------------------------------------------------------------------------- BSP access


@dataclass
class _BSP:
    data: bytes
    lumps: list[tuple[int, int, int, int]]

    def lump(self, index: int) -> bytes:
        offset, length, _version, _fourcc = self.lumps[index]
        return self.data[offset : offset + length]


def _read_bsp(path: Path) -> _BSP:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise PakfileError(f"cannot read BSP {path}: {error}") from error
    if len(data) < HEADER_SIZE or data[:4] != BSP_IDENT:
        raise PakfileError(f"not a Source BSP: {path}")
    (version,) = struct.unpack_from("<i", data, 4)
    if version not in (19, 20, 21):
        raise PakfileError(f"unsupported BSP version {version}: {path}")
    lumps = [struct.unpack_from("<iiii", data, 8 + index * 16) for index in range(HEADER_LUMPS)]
    for index, (offset, length, _v, _f) in enumerate(lumps):
        if offset < 0 or length < 0 or offset + length > len(data):
            raise PakfileError(f"lump {index} lies outside the file: {path}")
    return _BSP(data, lumps)


def _texdata_materials(bsp: _BSP) -> list[str]:
    raw = bsp.lump(LUMP_TEXDATA_STRING_DATA)
    return [part.decode("latin-1") for part in raw.split(b"\x00") if part.strip()]


_ENTITY_RE = re.compile(r"\{([^{}]*)\}", re.S)
_KEYVALUE_RE = re.compile(r'"([^"]*)"\s+"([^"]*)"')


def _entities(bsp: _BSP) -> list[list[tuple[str, str]]]:
    text = bsp.lump(LUMP_ENTITIES).decode("latin-1").rstrip("\x00")
    return [_KEYVALUE_RE.findall(block) for block in _ENTITY_RE.findall(text)]


def _static_prop_models(bsp: _BSP) -> tuple[list[str], list[CompileDiagnostic]]:
    raw = bsp.lump(LUMP_GAME_LUMP)
    if len(raw) < 4:
        return [], []
    (count,) = struct.unpack_from("<i", raw, 0)
    if count < 0 or 4 + count * 16 > len(raw):
        raise PakfileError("game lump directory is malformed")
    for index in range(count):
        lump_id, flags, _version, offset, length = struct.unpack_from("<iHHii", raw, 4 + index * 16)
        if lump_id != SPRP_ID:
            continue
        if flags & 1:
            return [], [CompileDiagnostic(
                "static_props_compressed", "compressed sprp game lump: static prop models were not scanned",
                DiagnosticSeverity.WARNING,
            )]
        if offset < 0 or offset + 4 > len(bsp.data) or offset + length > len(bsp.data):
            raise PakfileError("sprp game lump lies outside the file")
        (entries,) = struct.unpack_from("<i", bsp.data, offset)
        if entries < 0 or offset + 4 + entries * 128 > len(bsp.data):
            raise PakfileError("sprp model dictionary is malformed")
        names = []
        for entry in range(entries):
            start = offset + 4 + entry * 128
            names.append(bsp.data[start : start + 128].split(b"\x00", 1)[0].decode("latin-1"))
        return names, []
    return [], []


def _read_pakfile(bsp: _BSP) -> dict[str, bytes]:
    raw = bsp.lump(LUMP_PAKFILE)
    if not raw:
        return {}
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            return {
                _norm(info.filename): archive.read(info)
                for info in archive.infolist()
                if not info.is_dir()
            }
    except (zipfile.BadZipFile, NotImplementedError, OSError) as error:
        raise PakfileError(f"existing pakfile lump is not a readable ZIP: {error}") from error


def build_pakfile(entries: dict[str, bytes]) -> bytes:
    """Deterministic uncompressed ZIP of ``entries`` (canonical lowercase forward-slash sorted names, fixed timestamp)."""

    normalized = {_norm(name): payload for name, payload in entries.items() if _norm(name)}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(normalized):
            info = zipfile.ZipInfo(name, date_time=ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 0
            info.external_attr = 0
            archive.writestr(info, normalized[name])
    return buffer.getvalue()


def _write_bsp_with_pakfile(path: Path, bsp: _BSP, pakfile: bytes) -> None:
    """Replace lump 40 atomically; reuse its space when it is the file's tail, else append."""

    offset, length, version, fourcc = bsp.lumps[LUMP_PAKFILE]
    data = bsp.data
    if length > 0 and offset > HEADER_SIZE and offset + length >= len(data) - 3:
        base = data[:offset]
    else:
        base = data
    padding = (-len(base)) % 4
    new_offset = len(base) + padding
    header = bytearray(base[:HEADER_SIZE])
    struct.pack_into("<iiii", header, 8 + LUMP_PAKFILE * 16, new_offset, len(pakfile), version, fourcc)
    mode = path.stat().st_mode & 0o7777
    handle, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".pak.tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(header)
            stream.write(base[HEADER_SIZE:])
            stream.write(b"\x00" * padding)
            stream.write(pakfile)
        if sys.platform != "win32":
            os.chmod(temp_name, mode)
        atomic_replace(Path(temp_name), path)
    except BaseException:
        safe_unlink(Path(temp_name), ignore_errors=True)
        raise


from core.source_paths import (
    normalize_material_name,
    normalize_source_relpath,
    normalize_texture_name,
)

# --------------------------------------------------------------------------- reference parsing


def _norm(path: str) -> str:
    return normalize_source_relpath(path)


def _material_name(value: str) -> str:
    return normalize_material_name(value, extra_extensions=(".spr",))


def _texture_name(value: str) -> str:
    return normalize_texture_name(value)


def _vmt_tokens(vmt_text: str) -> list[str | None]:
    """KeyValues tokens of an uncommented VMT; ``None`` stands for a brace."""

    tokens: list[str | None] = []
    for raw_line in vmt_text.splitlines():
        line = raw_line.split("//", 1)[0]
        for quoted, brace, bare in _VMT_TOKEN.findall(line):
            tokens.append(None if brace else (quoted if quoted or not bare else bare))
    return tokens


def vmt_references(vmt_text: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(textures, materials)`` an uncommented VMT names (``include`` and fallbacks as materials)."""

    textures: list[str] = []
    materials: list[str] = []
    tokens = _vmt_tokens(vmt_text)
    index = 0
    while index + 1 < len(tokens):
        key, value = tokens[index], tokens[index + 1]
        if key is None or value is None:
            index += 1
            continue
        lowered = key.lower()
        if lowered in MATERIAL_VALUE_KEYS:
            materials.append(_material_name(value))
        elif lowered in TEXTURE_KEYS:
            name = _texture_name(value)
            if name and not name.startswith("_rt_") and name != "env_cubemap":
                textures.append(name)
        index += 2
    return tuple(textures), tuple(materials)


def mdl_material_candidates(data: bytes) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(texture names, $cdmaterials paths)`` from a studio model header (v44–v49)."""

    if len(data) < 220 or data[:4] != b"IDST":
        raise PakfileError("not a studio model (IDST)")
    num_textures, texture_index, num_cd, cd_index = struct.unpack_from("<iiii", data, 204)

    def string_at(offset: int) -> str:
        if not 0 <= offset < len(data):
            raise PakfileError("studio model string offset out of range")
        return data[offset:].split(b"\x00", 1)[0].decode("latin-1")

    textures = []
    for index in range(max(num_textures, 0)):
        base = texture_index + index * 64
        if base + 4 > len(data):
            raise PakfileError("studio model texture table out of range")
        (name_offset,) = struct.unpack_from("<i", data, base)
        textures.append(_norm(string_at(base + name_offset)))
    cd_paths = []
    for index in range(max(num_cd, 0)):
        base = cd_index + index * 4
        if base + 4 > len(data):
            raise PakfileError("studio model cdmaterials table out of range")
        (offset,) = struct.unpack_from("<i", data, base)
        path = _norm(string_at(offset))
        cd_paths.append(path if not path or path.endswith("/") else path + "/")
    return tuple(textures), tuple(cd_paths or [""])


# --------------------------------------------------------------------------- resolution

_SEARCH_PATH_ENTRY = re.compile(r"\|(gameinfo_path|all_source_engine_paths)\|(\S+)")


class OfficialContent:
    """Files a stock install provides: the game's VPKs plus the shared engine content from ``gameinfo.txt``.

    ``|gameinfo_path|*.vpk`` and ``|all_source_engine_paths|…`` entries count as official
    (the Empires install ships ``hl2``, ``hl2mp``, ``sourcetest`` and ``platform`` beside the
    game directory).  Loose files in the game directory itself, ``custom/*``, ``mappacks/*``
    and ``download`` do not: other players do not have them.
    """

    def __init__(self, game_path: Path) -> None:
        self.game_path = Path(game_path)
        engine_root = self.game_path.parent
        vpks: list[Path] = sorted(self.game_path.glob("*_dir.vpk"))
        self.loose_roots: list[Path] = []
        try:
            text = (self.game_path / "gameinfo.txt").read_text(encoding="latin-1")
        except OSError as error:
            raise PakfileError(f"cannot read gameinfo.txt: {error}") from error
        for raw_line in text.splitlines():
            match = _SEARCH_PATH_ENTRY.search(raw_line.split("//", 1)[0])
            if not match or "*" in match.group(2):
                continue
            base = self.game_path if match.group(1) == "gameinfo_path" else engine_root
            target = base / match.group(2).replace("\\", "/")
            if target.suffix.lower() == ".vpk":
                if not target.name.lower().endswith("_dir.vpk"):
                    target = target.with_name(f"{target.stem}_dir.vpk")
                if target.is_file() and target not in vpks:
                    vpks.append(target)
            elif base == engine_root and target.is_dir() and target not in self.loose_roots:
                self.loose_roots.append(target)
        try:
            self.vpks = tuple(read_vpk_directory(path) for path in vpks)
        except (OSError, MaterialCatalogError) as error:
            raise PakfileError(f"cannot read game VPK: {error}") from error

    def contains(self, relative: str) -> bool:
        if any(relative in vpk.entries for vpk in self.vpks):
            return True
        return any((root / relative).is_file() for root in self.loose_roots)



def _resolve_existing_file(root: Path, relative: str) -> Path | None:
    """Find ``root / relative`` directly, falling back to case-insensitive lookup on POSIX filesystems."""

    candidate = root / relative
    if candidate.is_file():
        return candidate
    if sys.platform == "win32" or not root.is_dir():
        return None
    current = root
    for part in relative.split("/"):
        if not part:
            continue
        direct = current / part
        if direct.exists():
            current = direct
            continue
        target_cf = part.casefold()
        try:
            match = next((child for child in current.iterdir() if child.name.casefold() == target_cf), None)
        except OSError:
            return None
        if match is None:
            return None
        current = match
    return current if current.is_file() else None


def _discover_game_custom_roots(game_path: Path) -> tuple[Path, ...]:
    """Return non-official Empires content folders (``custom/*``, loose game dir, ``mappacks/*``, ``download``)."""

    roots: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        if path.is_dir() and path not in seen:
            seen.add(path)
            roots.append(path)

    custom_dir = game_path / "custom"
    if custom_dir.is_dir():
        for child in sorted(custom_dir.iterdir()):
            _add(child)
    _add(game_path)
    mappacks_dir = game_path / "mappacks"
    if mappacks_dir.is_dir():
        for child in sorted(mappacks_dir.iterdir()):
            _add(child)
    _add(game_path / "download")
    return tuple(roots)


@dataclass
class _Collector:
    official_content: OfficialContent
    game_path: Path
    roots: tuple[Path, ...]
    existing: dict[str, bytes]
    game_custom_roots: tuple[Path, ...] = field(init=False)
    packed: dict[str, bytes] = field(default_factory=dict)
    already: set[str] = field(default_factory=set)
    official: set[str] = field(default_factory=set)
    missing: set[str] = field(default_factory=set)
    diagnostics: list[CompileDiagnostic] = field(default_factory=list)
    _seen: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.game_custom_roots = _discover_game_custom_roots(self.game_path)

    def _locate(self, relative: str) -> tuple[str, Path | None]:
        if relative in self.existing:
            return "in_bsp", None
        for root in self.roots:
            candidate = _resolve_existing_file(root, relative)
            if candidate is not None:
                return "pack", candidate
        if self.official_content.contains(relative):
            return "official", None
        for root in self.game_custom_roots:
            candidate = _resolve_existing_file(root, relative)
            if candidate is not None:
                return "pack", candidate
        return "missing", None

    def exists(self, relative: str) -> bool:
        return self._locate(relative)[0] != "missing"

    def file(self, relative: str, *, required: bool) -> bytes | None:
        """Classify one file; return its bytes when it is (or already was) in the pakfile."""

        relative = _norm(relative)
        state, path = self._locate(relative)
        if relative in self._seen:
            return self.packed.get(relative, self.existing.get(relative)) if state in ("pack", "in_bsp") else None
        self._seen.add(relative)
        if state == "in_bsp":
            self.already.add(relative)
            return self.existing[relative]
        if state == "official":
            self.official.add(relative)
            return None
        if state == "missing":
            if relative.startswith(("materials/mapire_alpine_moon/", "materials/skybox/mapire_alpine_moon")):
                from ..alpine_brush_pack import read_alpine_custom_asset_bytes

                alpine_bytes = read_alpine_custom_asset_bytes(relative)
                if alpine_bytes is not None:
                    self.packed[relative] = alpine_bytes
                    return alpine_bytes
            if required:
                self.missing.add(relative)
            return None
        assert path is not None
        try:
            data = path.read_bytes()
        except OSError as error:
            raise PakfileError(f"cannot read {path}: {error}") from error
        self.packed[relative] = data
        return data

    def material(self, name: str, *, required: bool = True) -> None:
        name = _material_name(name)
        if not name:
            return
        raw = self.file(f"materials/{name}.vmt", required=required)
        if raw is None:
            return
        textures, materials = vmt_references(raw.decode("latin-1"))
        for texture in textures:
            rel_vtf = f"materials/{texture}.vtf"
            req_vtf = not bool(_BSP_CUBEMAP_VTF_RE.match(rel_vtf))
            self.file(rel_vtf, required=req_vtf)
        for material in materials:
            self.material(material)

    def model(self, name: str) -> None:
        relative = _norm(name)
        if not relative.endswith(".mdl"):
            return
        raw = self.file(relative, required=True)
        if raw is None:
            return
        stem = relative[:-4]
        for suffix in MODEL_COMPANIONS:
            self.file(stem + suffix, required=False)
        try:
            textures, cd_paths = mdl_material_candidates(raw)
        except PakfileError as error:
            self.diagnostics.append(CompileDiagnostic(
                "model_unreadable", f"{relative}: {error}; its materials were not packed", DiagnosticSeverity.WARNING,
            ))
            return
        for texture in textures:
            candidates = [f"{cd}{texture}" for cd in cd_paths]
            found = next((c for c in candidates if self.exists(f"materials/{c}.vmt")), None)
            self.material(found or candidates[0])

    def _stock_manifest_pcfs(self) -> frozenset[str]:
        manifest_path = self.game_path / "particles" / "particles_manifest.txt"
        if not manifest_path.is_file():
            return frozenset()
        try:
            text = manifest_path.read_text(encoding="latin-1", errors="ignore")
        except OSError:
            return frozenset()
        out: set[str] = set()
        for raw_line in text.splitlines():
            line = raw_line.split("//", 1)[0]
            for match in _PARTICLE_MANIFEST_FILE_RE.finditer(line):
                rel = _norm(match.group(1).strip().lstrip("!"))
                if rel.endswith(".pcf"):
                    out.add(rel)
        return frozenset(out)

    def pack_custom_particles(self, effect_names: set[str], map_stem: str) -> None:
        """Pack non-official ``particles/*.pcf`` referenced by ``info_particle_system`` + per-map manifest."""

        if not effect_names:
            return
        needles = tuple(
            name.encode("ascii", errors="ignore")
            for name in sorted(effect_names)
            if len(name) >= 2
        )
        if not needles:
            return

        stock_pcfs = self._stock_manifest_pcfs()
        manifest_rel = _norm(f"maps/{map_stem}_particles.txt")
        manifest_entries: list[str] = []
        seen_entries: set[str] = set()

        def _add_manifest_entry(raw_entry: str) -> None:
            norm_path = _norm(raw_entry.lstrip("!"))
            if not norm_path or not norm_path.endswith(".pcf") or norm_path in seen_entries:
                return
            seen_entries.add(norm_path)
            manifest_entries.append(f"!{norm_path}")

        existing_manifest = self.file(manifest_rel, required=False)
        if existing_manifest:
            for raw_line in existing_manifest.decode("latin-1", errors="ignore").splitlines():
                line = raw_line.split("//", 1)[0]
                for match in _PARTICLE_MANIFEST_FILE_RE.finditer(line):
                    raw_entry = match.group(1).strip()
                    norm_pcf = _norm(raw_entry.lstrip("!"))
                    if norm_pcf.endswith(".pcf"):
                        _add_manifest_entry(raw_entry)
                        if norm_pcf not in stock_pcfs and not self.official_content.contains(norm_pcf):
                            pcf_bytes = self.file(norm_pcf, required=False)
                            if pcf_bytes:
                                for vmt_match in _PCF_VMT_RE.finditer(pcf_bytes):
                                    self.material(vmt_match.group(1).decode("ascii", errors="ignore"), required=False)

        scanned_pcfs: set[str] = set()
        for root in (*self.roots, *self.game_custom_roots):
            pdir = root / "particles"
            if not pdir.is_dir():
                continue
            try:
                candidates = sorted(pdir.iterdir(), key=lambda p: p.name.lower())
            except OSError:
                continue
            for pcf_path in candidates:
                if not pcf_path.is_file() or pcf_path.suffix.lower() != ".pcf":
                    continue
                rel = _norm(f"particles/{pcf_path.name}")
                if rel in scanned_pcfs or rel in stock_pcfs or self.official_content.contains(rel):
                    continue
                scanned_pcfs.add(rel)
                try:
                    if pcf_path.stat().st_size > 32 * 1024 * 1024:
                        continue
                    raw = pcf_path.read_bytes()
                except OSError:
                    continue
                if any(needle in raw for needle in needles):
                    self.file(rel, required=False)
                    _add_manifest_entry(rel)
                    for vmt_match in _PCF_VMT_RE.finditer(raw):
                        self.material(vmt_match.group(1).decode("ascii", errors="ignore"), required=False)

        if manifest_entries:
            lines = ["particles_manifest", "{"]
            for entry in manifest_entries:
                lines.append(f'\t"file"\t\t"{entry}"')
            lines.append("}")
            payload = ("\n".join(lines) + "\n").encode("utf-8")
            if self.existing.get(manifest_rel) != payload:
                self.packed[manifest_rel] = payload


def pack_custom_assets(request: PakRequest, *, cancel_event: Event | None = None) -> PakResult:
    """Embed the BSP's non-official references into its pakfile lump (see module docstring)."""

    started = monotonic()

    def failed(code: str, message: str) -> PakResult:
        return PakResult(
            False, request.bsp_path, duration_seconds=monotonic() - started,
            diagnostics=(CompileDiagnostic(code, message),),
        )

    def cancelled() -> PakResult:
        return PakResult(
            False,
            request.bsp_path,
            duration_seconds=monotonic() - started,
            diagnostics=(CompileDiagnostic("compile_cancelled", "Compile cancelled by user", DiagnosticSeverity.WARNING),),
            cancelled=True,
        )

    if cancel_event is not None and cancel_event.is_set():
        return cancelled()
    if not (request.game_path / "gameinfo.txt").is_file():
        return failed("game_path_invalid", "game path must be a directory containing gameinfo.txt")
    try:
        bsp = _read_bsp(request.bsp_path)
        existing = _read_pakfile(bsp)
        collector = _Collector(OfficialContent(request.game_path), request.game_path, request.search_roots, existing)
        for material in _texdata_materials(bsp):
            collector.material(material)
        particle_effects: set[str] = set()
        for entity in _entities(bsp):
            values = {k.lower(): v for k, v in entity}
            sky = values.get("skyname", "").strip()
            if values.get("classname", "").strip().lower() == "worldspawn":
                if sky:
                    for suffix in SKY_SUFFIXES:
                        collector.material(f"skybox/{sky}{suffix}")
                        collector.material(f"skybox/{sky}_hdr{suffix}", required=False)
                detail_vbsp = values.get("detailvbsp", "").strip()
                if detail_vbsp:
                    collector.file(detail_vbsp, required=False)
            cls_l = values.get("classname", "").strip().lower()
            if cls_l == "info_particle_system":
                eff = values.get("effect_name", "").strip()
                if eff:
                    particle_effects.add(eff)
            for key, value in entity:
                key = key.lower()
                raw_val = value.strip()
                lowered = raw_val.lower()
                if not lowered:
                    continue
                if key in MATERIAL_ENTITY_KEYS:
                    # Brush breakables/physboxes store a numeric MaterialType enum in "material" (0..10).
                    if key == "material" and raw_val.lstrip("-").isdigit():
                        continue
                    collector.material(raw_val)
                elif key == "texture" and cls_l == "infodecal":
                    collector.material(raw_val)
                elif key == "model" and lowered.endswith((".vmt", ".spr")):
                    collector.material(raw_val)
                elif key == "model" and lowered.endswith(".mdl"):
                    collector.model(raw_val)
                elif key == "message" and cls_l == "ambient_generic":
                    snd = raw_val.lstrip(_SOUND_PREFIX_CHARS).strip()
                    if snd.lower().endswith((".wav", ".mp3")):
                        rel_snd = snd if snd.lower().startswith("sound/") else f"sound/{snd}"
                        collector.file(rel_snd, required=False)
        models, prop_diagnostics = _static_prop_models(bsp)
        collector.diagnostics.extend(prop_diagnostics)
        for model in models:
            collector.model(model)
        collector.material(f"maps/{request.minimap_name}", required=False)
        collector.material(f"vgui/maps/{request.minimap_name}", required=False)
        collector.file(f"resource/maps/{request.minimap_name}.txt", required=False)
        collector.pack_custom_particles(particle_effects, request.minimap_name)

        if request.mprefab_bundles:
            from ..mprefab_bundle import collect_mprefab_pak_entries

            for rel_posix, payload in collect_mprefab_pak_entries(request.mprefab_bundles):
                norm_rel = _norm(rel_posix)
                if not norm_rel:
                    continue
                if norm_rel in existing and existing[norm_rel] == payload:
                    collector.already.add(norm_rel)
                    collector.missing.discard(norm_rel)
                    continue
                collector.packed[norm_rel] = payload
                collector.missing.discard(norm_rel)

        if request.extra_pak_entries:
            for rel_posix, payload in request.extra_pak_entries:
                norm_rel = _norm(rel_posix)
                if not norm_rel:
                    continue
                if norm_rel in existing and existing[norm_rel] == payload:
                    collector.already.add(norm_rel)
                    collector.missing.discard(norm_rel)
                    continue
                collector.packed[norm_rel] = payload
                collector.missing.discard(norm_rel)

        pakfile_bytes = bsp.lumps[LUMP_PAKFILE][1]
        if cancel_event is not None and cancel_event.is_set():
            return cancelled()
        if collector.packed:
            merged = dict(existing)
            merged.update(collector.packed)
            pakfile = build_pakfile(merged)
            if cancel_event is not None and cancel_event.is_set():
                return cancelled()
            _write_bsp_with_pakfile(request.bsp_path, bsp, pakfile)
            pakfile_bytes = len(pakfile)
    except PakfileError as error:
        return failed("pakfile_failed", str(error))
    except OSError as error:
        return failed("pakfile_write_failed", f"could not rewrite {request.bsp_path}: {error}")

    diagnostics = list(collector.diagnostics)
    if collector.missing:
        diagnostics.append(CompileDiagnostic(
            "custom_asset_missing",
            f"{len(collector.missing)} referenced file(s) are neither official nor found locally; "
            "other players will see them as missing: " + ", ".join(sorted(collector.missing)[:8]),
            DiagnosticSeverity.WARNING,
        ))
    return PakResult(
        True,
        request.bsp_path,
        packed=tuple(sorted(collector.packed)),
        already_in_bsp=tuple(sorted(collector.already)),
        official=tuple(sorted(collector.official)),
        missing=tuple(sorted(collector.missing)),
        pakfile_bytes=pakfile_bytes,
        duration_seconds=monotonic() - started,
        diagnostics=tuple(diagnostics),
    )


__all__ = [
    "OfficialContent",
    "PakRequest",
    "PakResult",
    "PakfileError",
    "build_pakfile",
    "mdl_material_candidates",
    "pack_custom_assets",
    "vmt_references",
]
