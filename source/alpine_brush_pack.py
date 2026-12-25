"""Read-only discovery bridge for the Cycles-baked ``Alpine Fortress Brush & Canyon Pack``.

Extends ``source/alpine_env_pack.py`` cleanly without enlarging it past line-count ratchets
and without modifying ``../mapire-asset-forge/dist/alpine_moon_env/`` (preserving its FastDL
size budget).  All custom alpine brush and canyon materials share the canonical Source shader
namespace ``mapire_alpine_moon/`` and fall back gracefully when ``../mapire-asset-forge/dist``
is absent or disabled via ``MAPIRE_DISABLE_EXTERNAL_ALPINE_PACK``.

Layer boundaries: ``source/`` module — imports ``source/`` only (zero Qt, OpenGL, ``ui/``,
or ``tools/`` imports).
"""

from __future__ import annotations

import os
from pathlib import Path

from .mprefab_bundle import find_asset_forge_dist_dir

ALPINE_BRUSH_PACK_DIRNAME: str = "alpine_fortress_brush_pack"
ALPINE_MOON_PACK_DIRNAME: str = "alpine_moon_env"
ALPINE_CUSTOM_NAMESPACE: str = "mapire_alpine_moon"
ALPINE_CUSTOM_MATERIAL_PREFIX: str = f"{ALPINE_CUSTOM_NAMESPACE}/"
DISABLE_EXTERNAL_ALPINE_PACK_ENV: str = "MAPIRE_DISABLE_EXTERNAL_ALPINE_PACK"

ALPINE_FORTRESS_BRUSH_PACK_MATERIALS: tuple[str, ...] = (
    "alpine_concrete_formwork_01",
    "alpine_concrete_plinth_01",
    "alpine_concrete_trim_01",
    "alpine_tunnel_liner_01",
    "alpine_blastdoor_steel_01",
    "alpine_glacier_ice_01",
    "alpine_glacier_ice_blend",
)


def _resolve_dist_dir(dist_dir: str | Path | None = None) -> Path | None:
    if dist_dir is not None:
        p = Path(dist_dir)
        return p.resolve() if p.is_dir() else None
    if os.environ.get(DISABLE_EXTERNAL_ALPINE_PACK_ENV, "").strip().lower() in ("1", "true", "yes"):
        return None
    return find_asset_forge_dist_dir()


def alpine_brush_pack_material_dir(dist_dir: str | Path | None = None) -> Path | None:
    """Return ``../mapire-asset-forge/dist/alpine_fortress_brush_pack/materials/mapire_alpine_moon`` if present."""

    root = _resolve_dist_dir(dist_dir)
    if root is None:
        return None
    mat_dir = root / ALPINE_BRUSH_PACK_DIRNAME / "materials" / ALPINE_CUSTOM_NAMESPACE
    return mat_dir if mat_dir.is_dir() else None


def alpine_custom_material_dirs(dist_dir: str | Path | None = None) -> tuple[Path, ...]:
    """Return all available read-only ``materials/mapire_alpine_moon`` directories across sibling packs."""

    root = _resolve_dist_dir(dist_dir)
    if root is None:
        return ()
    dirs: list[Path] = []
    seen_names: set[str] = set()
    for pack_name in (ALPINE_MOON_PACK_DIRNAME, ALPINE_BRUSH_PACK_DIRNAME):
        mat_dir = root / pack_name / "materials" / ALPINE_CUSTOM_NAMESPACE
        if mat_dir.is_dir():
            seen_names.add(pack_name.lower())
            dirs.append(mat_dir)
    extra_dirs: list[Path] = []
    try:
        with os.scandir(root) as it:
            for entry in it:
                name_l = entry.name.lower()
                if name_l in seen_names or not entry.is_dir(follow_symlinks=True):
                    continue
                mat_dir = Path(entry.path) / "materials" / ALPINE_CUSTOM_NAMESPACE
                if mat_dir.is_dir():
                    seen_names.add(name_l)
                    extra_dirs.append(mat_dir)
    except OSError:
        pass
    extra_dirs.sort(key=lambda p: p.parent.parent.name.lower())
    dirs.extend(extra_dirs)
    return tuple(dirs)


def alpine_custom_material_dir_stamp(dist_dir: str | Path | None = None) -> tuple[tuple[str, int], ...]:
    """Return fast ``(dir_path, mtime_ns)`` stamps for warm RAM catalog cache invalidation."""

    stamps: list[tuple[str, int]] = []
    for mat_dir in alpine_custom_material_dirs(dist_dir=dist_dir):
        try:
            stamps.append((str(mat_dir.resolve()), int(mat_dir.stat().st_mtime_ns)))
        except OSError:
            continue
    return tuple(stamps)


def list_alpine_custom_vmt_paths(dist_dir: str | Path | None = None) -> tuple[tuple[str, Path], ...]:
    """Return sorted deduplicated ``(material_name, vmt_path)`` pairs across custom alpine material packs."""

    found: dict[str, Path] = {}
    for mat_dir in alpine_custom_material_dirs(dist_dir=dist_dir):
        try:
            paths = sorted(mat_dir.glob("*.vmt"), key=lambda p: p.name.lower())
        except OSError:
            continue
        for vmt_path in paths:
            if not vmt_path.is_file():
                continue
            mat_name = f"{ALPINE_CUSTOM_MATERIAL_PREFIX}{vmt_path.stem.lower()}"
            found.setdefault(mat_name, vmt_path)
    return tuple(sorted(found.items()))


def resolve_alpine_brush_material_path(rel: str, ext: str, *, dist_dir: str | Path | None = None) -> Path | None:
    """Resolve ``<rel><ext>`` across all discovered non-env ``materials/mapire_alpine_moon`` packs."""

    for mat_dir in alpine_custom_material_dirs(dist_dir=dist_dir):
        if mat_dir.parent.parent.name.lower() == ALPINE_MOON_PACK_DIRNAME:
            continue
        cand = mat_dir / f"{rel}{ext}"
        if cand.is_file():
            return cand
    return None


def project_state_uses_alpine_materials(state: object) -> bool:
    """Return True when brushes, brush entities, overlays, or decals on *state* reference ``mapire_alpine_moon/``."""

    for brush in getattr(state, "convex_brushes", ()):
        mats = brush.materials() if hasattr(brush, "materials") else ()
        if any(ALPINE_CUSTOM_MATERIAL_PREFIX in str(m).replace("\\", "/").lower() for m in mats):
            return True
    if any(
        ALPINE_CUSTOM_MATERIAL_PREFIX in str(getattr(be, "material", "")).replace("\\", "/").lower()
        for be in getattr(state, "brush_entities", ())
    ):
        return True
    for ae in getattr(state, "added_entities", ()):
        for k, v in getattr(ae, "keyvalues", ()):
            if str(k).strip().lower() in ("material", "texture") and ALPINE_CUSTOM_MATERIAL_PREFIX in str(v).replace("\\", "/").lower():
                return True
    return any(
        ALPINE_CUSTOM_MATERIAL_PREFIX in str(getattr(rt, "overlay_material", "")).replace("\\", "/").lower()
        for rt in getattr(state, "overlay_routes", ())
    )


def collect_alpine_brush_pack_files(*, dist_dir: str | Path | None = None) -> dict[str, bytes]:
    """Return all game-relative ``materials/mapire_alpine_moon/...`` files from all non-env custom packs."""

    files: dict[str, bytes] = {}
    for mat_dir in alpine_custom_material_dirs(dist_dir=dist_dir):
        if mat_dir.parent.parent.name.lower() == ALPINE_MOON_PACK_DIRNAME:
            continue
        try:
            entries = sorted(mat_dir.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for src in entries:
            if src.is_file() and src.suffix.lower() in (".vtf", ".vmt"):
                rel = f"materials/{ALPINE_CUSTOM_NAMESPACE}/{src.name.lower()}"
                if rel in files:
                    continue
                try:
                    files[rel] = src.read_bytes()
                except OSError:
                    continue
    return files


def read_alpine_custom_asset_bytes(rel_posix: str, *, dist_dir: str | Path | None = None) -> bytes | None:
    """Read a game-relative ``materials/mapire_alpine_moon/...`` or alpine skybox file read-only."""

    key = rel_posix.replace("\\", "/").strip().lstrip("/").lower()
    if not (
        key.startswith(f"materials/{ALPINE_CUSTOM_MATERIAL_PREFIX}")
        or key.startswith("materials/skybox/mapire_alpine_moon")
    ):
        return None
    from .alpine_env_pack import read_alpine_moon_vmt_text, read_alpine_moon_vtf_bytes

    if key.endswith(".vmt"):
        text = read_alpine_moon_vmt_text(key, dist_dir=dist_dir)
        return None if text is None else text.encode("utf-8")
    if key.endswith(".vtf"):
        return read_alpine_moon_vtf_bytes(key, dist_dir=dist_dir)
    return None


__all__ = [
    "ALPINE_BRUSH_PACK_DIRNAME",
    "ALPINE_CUSTOM_MATERIAL_PREFIX",
    "ALPINE_CUSTOM_NAMESPACE",
    "ALPINE_FORTRESS_BRUSH_PACK_MATERIALS",
    "alpine_brush_pack_material_dir",
    "alpine_custom_material_dir_stamp",
    "alpine_custom_material_dirs",
    "collect_alpine_brush_pack_files",
    "list_alpine_custom_vmt_paths",
    "project_state_uses_alpine_materials",
    "read_alpine_custom_asset_bytes",
    "resolve_alpine_brush_material_path",
]
