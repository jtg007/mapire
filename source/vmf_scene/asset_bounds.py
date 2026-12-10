"""Fast binary ``.mdl`` bounding-box reader with 3-tier asset resolution & disk cache (D-160).

Resolution order (per BSPSource robustness spec):
1. Optional unpacked map-asset folder beside the VMF (or explicit ``asset_dirs``).
2. Optional ``.bsp`` internal ZIP pakfile via ``srctools.bsp.BSP``.
3. Local Empires game directory loose files + ``.vpk`` archives.

Bounds extraction order per model:
1. ``studiohdr_t`` bytes ``104..128`` (``hull_min``, ``hull_max``) — fast binary header read.
2. ``studiohdr_t`` bytes ``128..152`` (``view_bbmin``, ``view_bbmax``) if hull is empty/degenerate.
3. Existing ``source/mdl_read.py`` VVD LOD0 vertex bounds fallback if header boxes are both empty.
4. Visibly marked fallback box (``is_fallback=True``) only when the asset cannot be resolved.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile

from srctools.bsp import BSP

from core.atomic_io import atomic_write_text
from core.source_paths import normalize_model_path

from ..game_paths import find_empires_game_dir
from ..mdl_read import GameModelLibrary, MDLError, _parse_vvd_lod0, game_model_library

_MDL_ID = b"IDST"
_SUPPORTED_MDL_VERSIONS = (44, 45, 46, 47, 48, 49)
_FALLBACK_MIN = (-32.0, -32.0, 0.0)
_FALLBACK_MAX = (32.0, 32.0, 64.0)
_CACHE_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ModelBoundsResult:
    """Resolved local-space AABB for a Source ``.mdl`` asset."""

    model_path: str
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    source: str  # "mdl_hull", "mdl_view_bb", "vvd_vertices", "fallback"
    origin_tier: str  # "map_folder", "bsp_pakfile", "game_dir", "cache", "missing"
    is_fallback: bool = False


def _is_valid_box(
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
) -> bool:
    for i in range(3):
        lo, hi = bmin[i], bmax[i]
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return False
        if hi < lo - 1e-4:
            return False
        # Guard against corrupted garbage floats in malformed files
        if abs(lo) > 1e6 or abs(hi) > 1e6:
            return False
    # At least one axis must have non-trivial extent (> 0.5 HU); rejects (0,0,0)..(0,0,0)
    extents = (bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])
    return max(extents) > 0.5


def read_mdl_header_bounds(mdl_bytes: bytes) -> tuple[tuple[float, float, float], tuple[float, float, float], str] | None:
    """Read ``hull_min/max`` (104..128) and ``view_bbmin/max`` (128..152) from ``studiohdr_t``.

    Returns ``(bmin, bmax, source)`` where ``source`` is ``"mdl_hull"`` or
    ``"mdl_view_bb"``, or ``None`` if header is invalid or both boxes are empty/degenerate.
    """
    if len(mdl_bytes) < 152 or mdl_bytes[:4] != _MDL_ID:
        return None
    version = struct.unpack_from("<i", mdl_bytes, 4)[0]
    if version not in _SUPPORTED_MDL_VERSIONS:
        return None

    # studiohdr_t offsets verified against Empires 2.39 SDK 2013 MDLs:
    # 104: hull_min (3f), 116: hull_max (3f), 128: view_bbmin (3f), 140: view_bbmax (3f)
    vals = struct.unpack_from("<12f", mdl_bytes, 104)
    hull_min = (float(vals[0]), float(vals[1]), float(vals[2]))
    hull_max = (float(vals[3]), float(vals[4]), float(vals[5]))
    if _is_valid_box(hull_min, hull_max):
        return hull_min, hull_max, "mdl_hull"

    view_min = (float(vals[6]), float(vals[7]), float(vals[8]))
    view_max = (float(vals[9]), float(vals[10]), float(vals[11]))
    if _is_valid_box(view_min, view_max):
        return view_min, view_max, "mdl_view_bb"

    return None


def _vvd_vertex_bounds(vvd_bytes: bytes | None) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    if not vvd_bytes:
        return None
    try:
        verts = _parse_vvd_lod0(vvd_bytes)
    except MDLError:
        return None
    if verts.shape[0] == 0:
        return None
    bmin_arr = verts[:, :3].min(axis=0)
    bmax_arr = verts[:, :3].max(axis=0)
    bmin = (float(bmin_arr[0]), float(bmin_arr[1]), float(bmin_arr[2]))
    bmax = (float(bmax_arr[0]), float(bmax_arr[1]), float(bmax_arr[2]))
    if _is_valid_box(bmin, bmax):
        return bmin, bmax
    return None


def _normalize_model_path(model_path: str) -> str:
    return normalize_model_path(model_path, ensure_mdl_suffix=True)


def _default_cache_path() -> Path:
    from core.app_paths import user_cache_dir

    return user_cache_dir("mapire") / "mdl_bounds_cache_v1.json"


def _strip_decompile_suffix(stem: str) -> str:
    for suffix in ("_decompiled", "_d"):
        if stem.endswith(suffix) and len(stem) > len(suffix):
            return stem[: -len(suffix)]
    return stem


def _discover_map_asset_dirs(vmf_path: Path | None) -> list[Path]:
    if vmf_path is None:
        return []
    parent = vmf_path.parent
    stem = vmf_path.stem
    base_stem = _strip_decompile_suffix(stem)
    candidates = [
        parent / f"{stem}_assets",
        parent / f"{base_stem}_assets",
        parent / stem,
        parent / base_stem,
        parent,
    ]
    dirs: list[Path] = []
    for cand in candidates:
        if (
            cand.is_dir()
            and ((cand / "models").is_dir() or (cand / "materials").is_dir())
            and cand not in dirs
        ):
            dirs.append(cand)
    return dirs


def _discover_companion_bsp(vmf_path: Path | None, game_dir: Path | None) -> Path | None:
    if vmf_path is None:
        return None
    stem = vmf_path.stem
    base_stem = _strip_decompile_suffix(stem)
    candidates = [
        vmf_path.with_suffix(".bsp"),
        vmf_path.parent / f"{base_stem}.bsp",
    ]
    if game_dir is not None:
        for maps_dir in (game_dir / "maps", game_dir / "download" / "maps"):
            candidates.append(maps_dir / f"{base_stem}.bsp")
            candidates.append(maps_dir / f"{stem}.bsp")
        custom_root = game_dir / "custom"
        if custom_root.is_dir():
            for pack_dir in sorted(custom_root.iterdir()):
                if pack_dir.is_dir():
                    candidates.append(pack_dir / "maps" / f"{base_stem}.bsp")
                    candidates.append(pack_dir / "maps" / f"{stem}.bsp")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class ModelBoundsResolver:
    """3-tier ``.mdl`` bounding-box resolver with local JSON disk cache."""

    def __init__(
        self,
        *,
        vmf_path: str | Path | None = None,
        bsp_path: str | Path | None = None,
        extra_asset_dirs: tuple[str | Path, ...] = (),
        game_dir: str | Path | None = None,
        cache_path: str | Path | None = None,
        use_disk_cache: bool = True,
    ) -> None:
        self._vmf_path = Path(vmf_path) if vmf_path is not None else None
        self._game_dir = Path(game_dir) if game_dir is not None else find_empires_game_dir()

        asset_dirs: list[Path] = []
        for d in extra_asset_dirs:
            p = Path(d)
            if p.is_dir() and p not in asset_dirs:
                asset_dirs.append(p)
        for d in _discover_map_asset_dirs(self._vmf_path):
            if d not in asset_dirs:
                asset_dirs.append(d)
        self._asset_dirs: tuple[Path, ...] = tuple(asset_dirs)

        resolved_bsp = Path(bsp_path) if bsp_path is not None else _discover_companion_bsp(self._vmf_path, self._game_dir)
        self._bsp_path: Path | None = resolved_bsp if (resolved_bsp is not None and resolved_bsp.is_file()) else None
        self._bsp_pak: zipfile.ZipFile | None = None
        self._bsp_name_map: dict[str, str] = {}
        self._bsp_loaded = False

        self._model_lib: GameModelLibrary | None = (
            game_model_library(self._game_dir) if self._game_dir is not None and self._game_dir.is_dir() else None
        )

        self._use_disk_cache = bool(use_disk_cache)
        self._cache_path = Path(cache_path) if cache_path is not None else _default_cache_path()
        self._context_sig = self._compute_context_signature()
        self._disk_cache: dict[str, dict[str, object]] = {}
        self._cache_dirty = False
        self._mem_cache: dict[str, ModelBoundsResult] = {}

        if self._use_disk_cache:
            self._load_disk_cache()

    def _compute_context_signature(self) -> str:
        parts: list[str] = []
        for d in self._asset_dirs:
            parts.append(f"dir:{d.resolve()}")
        if self._bsp_path is not None:
            try:
                st = self._bsp_path.stat()
                parts.append(f"bsp:{self._bsp_path.resolve()}:{st.st_size}:{st.st_mtime_ns}")
            except OSError:
                pass
        if self._game_dir is not None:
            parts.append(f"game:{self._game_dir.resolve()}")
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]

    def _load_disk_cache(self) -> None:
        if not self._cache_path.is_file():
            return
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if isinstance(data, dict) and data.get("schema_version") == _CACHE_SCHEMA_VERSION:
            entries = data.get("entries")
            if isinstance(entries, dict):
                self._disk_cache = entries

    def flush_cache(self) -> None:
        """Persist newly resolved bounds to the local JSON disk cache (atomic replace)."""
        if not self._use_disk_cache or not self._cache_dirty:
            return
        try:
            payload = {
                "schema_version": _CACHE_SCHEMA_VERSION,
                "entries": self._disk_cache,
            }
            atomic_write_text(
                self._cache_path,
                json.dumps(payload, sort_keys=True),
                encoding="utf-8",
                newline="\n",
            )
            self._cache_dirty = False
        except OSError:
            pass

    def _ensure_bsp_pak(self) -> None:
        if self._bsp_loaded:
            return
        self._bsp_loaded = True
        if self._bsp_path is None:
            return
        try:
            bsp = BSP(self._bsp_path)
            pak = bsp.pakfile
            if pak is not None:
                self._bsp_pak = pak
                self._bsp_name_map = {
                    name.replace("\\", "/").lstrip("/").lower(): name
                    for name in pak.namelist()
                }
        except (OSError, ValueError, zipfile.BadZipFile, KeyError):
            self._bsp_pak = None
            self._bsp_name_map = {}

    def _read_from_map_dirs(self, rel_path: str) -> bytes | None:
        for base in self._asset_dirs:
            direct = base / rel_path
            if direct.is_file():
                try:
                    return direct.read_bytes()
                except OSError:
                    continue
        return None

    def _read_from_bsp_pak(self, rel_path: str) -> bytes | None:
        self._ensure_bsp_pak()
        if self._bsp_pak is None:
            return None
        actual = self._bsp_name_map.get(rel_path)
        if actual is None:
            return None
        try:
            return self._bsp_pak.read(actual)
        except (OSError, KeyError, zipfile.BadZipFile):
            return None

    def _read_from_game_dir(self, rel_path: str) -> bytes | None:
        if self._model_lib is None:
            return None
        return self._model_lib._read_model_file(rel_path)

    def _try_tier(
        self,
        norm_path: str,
        tier_name: str,
        reader,
    ) -> ModelBoundsResult | None:
        mdl_bytes = reader(norm_path)
        if mdl_bytes is None:
            return None
        header_res = read_mdl_header_bounds(mdl_bytes)
        if header_res is not None:
            bmin, bmax, src = header_res
            return ModelBoundsResult(
                model_path=norm_path,
                bounds_min=bmin,
                bounds_max=bmax,
                source=src,
                origin_tier=tier_name,
                is_fallback=False,
            )
        # Fallback to VVD LOD0 vertices from the same tier before giving up
        vvd_path = norm_path[:-4] + ".vvd"
        vvd_bounds = _vvd_vertex_bounds(reader(vvd_path))
        if vvd_bounds is not None:
            return ModelBoundsResult(
                model_path=norm_path,
                bounds_min=vvd_bounds[0],
                bounds_max=vvd_bounds[1],
                source="vvd_vertices",
                origin_tier=tier_name,
                is_fallback=False,
            )
        # Last resort for game_dir tier: full GameModelLibrary.load_model()
        if tier_name == "game_dir" and self._model_lib is not None:
            parsed = self._model_lib.load_model(norm_path)
            if parsed is not None and _is_valid_box(parsed.bounds_min, parsed.bounds_max):
                return ModelBoundsResult(
                    model_path=norm_path,
                    bounds_min=parsed.bounds_min,
                    bounds_max=parsed.bounds_max,
                    source="vvd_vertices",
                    origin_tier=tier_name,
                    is_fallback=False,
                )
        return None

    def resolve(self, model_path: str) -> ModelBoundsResult:
        """Resolve local-space AABB for ``model_path`` across all 3 tiers + cache."""
        norm = _normalize_model_path(model_path)
        if not norm:
            return ModelBoundsResult("", _FALLBACK_MIN, _FALLBACK_MAX, "fallback", "missing", is_fallback=True)
        cached_mem = self._mem_cache.get(norm)
        if cached_mem is not None:
            return cached_mem

        cache_key = f"{self._context_sig}:{norm}"
        if self._use_disk_cache and cache_key in self._disk_cache:
            entry = self._disk_cache[cache_key]
            try:
                bmin = tuple(float(v) for v in entry["min"])  # type: ignore[index]
                bmax = tuple(float(v) for v in entry["max"])  # type: ignore[index]
                res = ModelBoundsResult(
                    model_path=norm,
                    bounds_min=(bmin[0], bmin[1], bmin[2]),
                    bounds_max=(bmax[0], bmax[1], bmax[2]),
                    source=str(entry.get("source", "mdl_hull")),
                    origin_tier="cache",
                    is_fallback=bool(entry.get("is_fallback", False)),
                )
                self._mem_cache[norm] = res
                return res
            except (KeyError, TypeError, ValueError, IndexError):
                pass

        # 3-tier resolution: 1. map asset folder -> 2. companion .bsp pakfile -> 3. game dir + VPKs
        res: ModelBoundsResult | None = None
        if self._asset_dirs:
            res = self._try_tier(norm, "map_folder", self._read_from_map_dirs)
        if res is None and self._bsp_path is not None:
            res = self._try_tier(norm, "bsp_pakfile", self._read_from_bsp_pak)
        if res is None and self._model_lib is not None:
            res = self._try_tier(norm, "game_dir", self._read_from_game_dir)

        if res is None:
            res = ModelBoundsResult(
                model_path=norm,
                bounds_min=_FALLBACK_MIN,
                bounds_max=_FALLBACK_MAX,
                source="fallback",
                origin_tier="missing",
                is_fallback=True,
            )

        self._mem_cache[norm] = res
        if self._use_disk_cache:
            self._disk_cache[cache_key] = {
                "min": list(res.bounds_min),
                "max": list(res.bounds_max),
                "source": res.source,
                "origin_tier": res.origin_tier,
                "is_fallback": res.is_fallback,
            }
            self._cache_dirty = True
        return res

    def close(self) -> None:
        self.flush_cache()
        if self._bsp_pak is not None:
            try:
                self._bsp_pak.close()
            except OSError:
                pass
            self._bsp_pak = None


__all__ = [
    "ModelBoundsResolver",
    "ModelBoundsResult",
    "read_mdl_header_bounds",
]
