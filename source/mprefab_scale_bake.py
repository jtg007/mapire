"""Content-addressed SHA-256 bake cache & isolated ``studiomdl.exe`` rebake for scaled ``.mprefab``s.

Implements Etappe 2 — Stage A (``docs/glb_import_and_true_scaling_spec.md``):
- Strictly Source 2013 MP compliant: NO ``uniformscale`` on ``prop_static``, NO
  ``prop_dynamic`` edict workaround, and **STRICTLY ZERO in-place binary patching of ``.phy`` files**.
- Compiles each unique ``(source_sha256, scale_0.05, recipe_version)`` variant in an isolated
  temporary ``-game`` directory (0 writes to ``empires/``), verifies compiled binaries, and stores
  them atomically (:mod:`core.atomic_io`) under ``user_cache_dir("mapire") / "baked_models"``.

Geometry extraction, scaling, convexity audit & SMD/QC generation live in
:mod:`source.mprefab_scale_extract` and are re-exported here for single-import ergonomics.
Strictly Qt-/UI-/tools-free (``source/`` layer, < 1,000 lines).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
from time import monotonic
from typing import Any, Callable, Literal, Mapping, Sequence

from core.app_paths import user_cache_dir
from core.atomic_io import atomic_write_bytes, atomic_write_text
from core.mesh_geometry import DEFAULT_MAX_CONVEX_HULLS
from core.mprefab import MprefabDefinition, MprefabInstance, VmfMprefabInstance
from core.mprefab_scaling import (
    MPREFAB_BAKE_RECIPE_VERSION,
    MPREFAB_SCALED_MODEL_NAMESPACE,
    compute_scaled_mprefab_cache_key,
    is_identity_scale,
    scaled_mprefab_model_path,
    scaled_mprefab_qc_modelname,
    scaled_mprefab_variant_id,
    validate_mprefab_scale,
)

from .compiler.launcher import (
    VBSPLaunchMode,
    current_host_platform,
    find_studiomdl_executable,
    resolve_source_tool_launcher,
)
from .mdl_read import _parse_vvd_lod0
from .mprefab_bundle import (
    MprefabBundleError,
    _read_bundle_bytes,
    list_mprefab_game_files,
    load_mprefab_bundle,
)
from .mprefab_scale_extract import (
    ExtractedCollisionGeometry,
    ExtractedVisualGeometry,
    MprefabScaleBakeError,
    ScaledMprefabGeometry,
    extract_mprefab_collision_geometry,
    extract_mprefab_visual_geometry,
    parse_phy_convex_hulls,
    scale_and_audit_mprefab_geometry,
    write_collision_smd,
    write_scaled_qc_file,
    write_visual_smd,
)

BAKE_META_FILENAME: str = "bake_meta.json"
BAKED_MODELS_CACHE_SUBDIR: str = "baked_models"
MDL_COMPANION_SUFFIXES: tuple[str, ...] = (
    ".mdl",
    ".vvd",
    ".dx90.vtx",
    ".dx80.vtx",
    ".sw.vtx",
    ".phy",
)
_REQUIRED_MODEL_SUFFIXES: tuple[str, ...] = (".mdl", ".vvd", ".dx90.vtx")

BakeStatusState = Literal["identity", "cached", "baking", "unbaked", "failed"]


@dataclass(frozen=True)
class ScaledMprefabBakeResult:
    """Verified compiled binaries & metadata for one ``(bundle, scale)`` variant."""

    asset_id: str
    scale: float
    cache_key: str
    variant_id: str
    model_path: str
    cache_dir: Path
    cache_hit: bool
    bake_duration_seconds: float
    pak_files: dict[str, bytes]
    hull_count: int
    bounds_min_hu: tuple[float, float, float]
    bounds_max_hu: tuple[float, float, float]
    checksum: int


@dataclass(frozen=True)
class ResolvedScaledMprefabBatch:
    """Batch resolution output for procedural or VMF export, staging & BSP pakfile embedding."""

    model_path_overrides: dict[tuple[str, float], str]
    extra_pak_files: dict[str, bytes]
    results: tuple[ScaledMprefabBakeResult, ...]


@dataclass(frozen=True)
class BakeStatusEntry:
    """Zero-I/O in-memory status record for UI / MCP context reporting."""

    status: BakeStatusState
    model_path: str = ""
    cache_key: str = ""
    error: str = ""


class MprefabBakeStatusRegistry:
    """Thread-safe RAM-only status registry so UI & MCP queries never block on disk I/O."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, float], BakeStatusEntry] = {}

    @staticmethod
    def _key(bundle_or_asset: str | Path, scale: float) -> tuple[str, float]:
        q_scale = validate_mprefab_scale(scale)
        raw = str(bundle_or_asset or "").strip()
        if raw:
            if os.path.sep in raw or "/" in raw or "\\" in raw:
                norm = os.path.normcase(os.path.normpath(os.path.abspath(raw)))
            else:
                norm = raw.lower()
        else:
            norm = ""
        return (norm, q_scale)

    def get(self, bundle_or_asset: str | Path, scale: float) -> BakeStatusEntry:
        q_scale = validate_mprefab_scale(scale)
        if is_identity_scale(q_scale):
            return BakeStatusEntry(status="identity")
        key = self._key(bundle_or_asset, q_scale)
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None:
                return hit
        return BakeStatusEntry(status="unbaked")

    def set(
        self,
        bundle_or_asset: str | Path,
        scale: float,
        status: BakeStatusState,
        *,
        model_path: str = "",
        cache_key: str = "",
        error: str = "",
    ) -> None:
        q_scale = validate_mprefab_scale(scale)
        if is_identity_scale(q_scale):
            return
        key = self._key(bundle_or_asset, q_scale)
        with self._lock:
            self._entries[key] = BakeStatusEntry(
                status=status,
                model_path=str(model_path),
                cache_key=str(cache_key),
                error=str(error),
            )

    def invalidate_bundle(self, bundle_or_asset: str | Path) -> int:
        """Drop all cached RAM bake-status entries for *bundle_or_asset* across every scale."""

        raw = str(bundle_or_asset or "").strip()
        if not raw:
            return 0
        if os.path.sep in raw or "/" in raw or "\\" in raw:
            norm = os.path.normcase(os.path.normpath(os.path.abspath(raw)))
        else:
            norm = raw.lower()
        removed = 0
        with self._lock:
            for key in [k for k in self._entries if k[0] == norm]:
                self._entries.pop(key, None)
                removed += 1
        return removed

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_GLOBAL_BAKE_STATUS_REGISTRY = MprefabBakeStatusRegistry()


def get_mprefab_bake_status_registry() -> MprefabBakeStatusRegistry:
    """Return the process-wide RAM-only bake status registry."""

    return _GLOBAL_BAKE_STATUS_REGISTRY


def default_mprefab_bake_cache_root(cache_root: str | Path | None = None) -> Path:
    """Return the canonical content-addressed cache root for baked scaled models."""

    if cache_root is not None:
        return Path(cache_root).resolve()
    return (user_cache_dir("mapire") / BAKED_MODELS_CACHE_SUBDIR).resolve()


def compute_bundle_source_sha256(bundle_path: str | Path) -> str:
    """Return a deterministic SHA-256 hex digest over ``manifest.json`` and all ``game/`` files."""

    p = Path(bundle_path).resolve()
    raw_manifest = _read_bundle_bytes(p, "manifest.json")
    if raw_manifest is None:
        raise MprefabScaleBakeError(f"Missing manifest.json inside .mprefab bundle: {p}")
    game_files = list_mprefab_game_files(p)
    hasher = hashlib.sha256()
    hasher.update(b"manifest.json\0")
    hasher.update(str(len(raw_manifest)).encode("ascii"))
    hasher.update(b"\0")
    hasher.update(raw_manifest)
    for rel_posix in sorted(game_files):
        payload = game_files[rel_posix]
        hasher.update(rel_posix.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(len(payload)).encode("ascii"))
        hasher.update(b"\0")
        hasher.update(payload)
    return hasher.hexdigest()


# ------------------------------------------------------------------ Isolated StudioMDL Compile


def _minimal_studiomdl_gameinfo() -> str:
    return "\n".join(
        [
            '"GameInfo"',
            "{",
            '\tgame\t\t"Mapire Isolated StudioMDL Staging"',
            "\ttype\t\tmultiplayer_only",
            "\tFileSystem",
            "\t{",
            "\t\tSteamAppId\t17740",
            "\t\tSearchPaths",
            "\t\t{",
            "\t\t\tmod+mod_write+default_write_path\t|gameinfo_path|.",
            "\t\t\tgame+game_write\t\t\t\t\t|gameinfo_path|.",
            "\t\t}",
            "\t}",
            "}",
            "",
        ]
    )


def _format_tool_path(path: Path, *, use_wine: bool) -> str:
    resolved = path.resolve()
    if use_wine and sys.platform != "win32":
        return "Z:" + str(resolved).replace("/", "\\")
    return str(resolved)


def _verify_compiled_model_binaries(
    compiled_files: Mapping[str, bytes],
    *,
    model_stem_posix: str,
    expect_collision: bool,
    expected_hull_count: int,
) -> tuple[int, tuple[float, float, float], tuple[float, float, float], int]:
    """Verify compiled ``.mdl``/``.vvd``/``.dx90.vtx``/``.phy`` headers, checksums & bounds."""

    for req_suf in _REQUIRED_MODEL_SUFFIXES:
        key = model_stem_posix + req_suf
        if key not in compiled_files or not compiled_files[key]:
            raise MprefabScaleBakeError(f"StudioMDL output missing required binary: {key}")

    mdl = compiled_files[model_stem_posix + ".mdl"]
    vvd = compiled_files[model_stem_posix + ".vvd"]
    vtx = compiled_files[model_stem_posix + ".dx90.vtx"]

    if len(mdl) < 240 or mdl[:4] != b"IDST":
        raise MprefabScaleBakeError("Compiled .mdl has invalid IDST header")
    mdl_ver, mdl_checksum = struct.unpack_from("<ii", mdl, 4)
    if mdl_ver not in (44, 45, 46, 47, 48, 49):
        raise MprefabScaleBakeError(f"Compiled .mdl has unsupported version: {mdl_ver}")

    if len(vvd) < 64 or vvd[:4] != b"IDSV":
        raise MprefabScaleBakeError("Compiled .vvd has invalid IDSV header")
    vvd_ver, vvd_checksum = struct.unpack_from("<ii", vvd, 4)
    if vvd_ver != 4 or vvd_checksum != mdl_checksum:
        raise MprefabScaleBakeError(
            f"Compiled .vvd checksum/version mismatch (v{vvd_ver}, {vvd_checksum:#x} != {mdl_checksum:#x})"
        )

    if len(vtx) < 36:
        raise MprefabScaleBakeError("Compiled .dx90.vtx is truncated")
    vtx_ver = struct.unpack_from("<i", vtx, 0)[0]
    vtx_checksum = struct.unpack_from("<i", vtx, 16)[0]
    if vtx_ver != 7 or vtx_checksum != mdl_checksum:
        raise MprefabScaleBakeError(
            f"Compiled .dx90.vtx checksum/version mismatch (v{vtx_ver}, {vtx_checksum:#x} != {mdl_checksum:#x})"
        )

    vvd_verts = _parse_vvd_lod0(vvd)[:, 0:3]
    bmin_v = vvd_verts.min(axis=0)
    bmax_v = vvd_verts.max(axis=0)
    bounds_min = (round(float(bmin_v[0]), 4), round(float(bmin_v[1]), 4), round(float(bmin_v[2]), 4))
    bounds_max = (round(float(bmax_v[0]), 4), round(float(bmax_v[1]), 4), round(float(bmax_v[2]), 4))

    actual_hulls = 0
    phy_key = model_stem_posix + ".phy"
    if expect_collision:
        phy = compiled_files.get(phy_key)
        if not phy or len(phy) < 16:
            raise MprefabScaleBakeError("StudioMDL did not emit expected .phy collision binary")
        _hsize, _hid, solid_count, phy_checksum = struct.unpack_from("<4i", phy, 0)
        if solid_count <= 0 or phy_checksum != mdl_checksum:
            raise MprefabScaleBakeError(
                f"Compiled .phy solid_count/checksum mismatch (solids={solid_count}, {phy_checksum:#x} != {mdl_checksum:#x})"
            )
        parsed_col = parse_phy_convex_hulls(phy)
        actual_hulls = parsed_col.hull_count if parsed_col is not None else 0
        if actual_hulls <= 0 or actual_hulls > DEFAULT_MAX_CONVEX_HULLS:
            raise MprefabScaleBakeError(
                f"Compiled .phy produced invalid hull count {actual_hulls} (expected {expected_hull_count})"
            )

    return int(mdl_checksum), bounds_min, bounds_max, int(actual_hulls)


def _run_studiomdl_isolated(
    *,
    qc_modelname: str,
    variant_id: str,
    geom: ScaledMprefabGeometry,
    studiomdl_path: Path,
    host_platform: str,
    configured_launcher: tuple[str, ...] | None,
    wine_executable: str | Path | None,
    timeout_seconds: float,
) -> dict[str, bytes]:
    """Compile one scaled variant in a throwaway ``-game`` temp directory (0 writes to ``empires/``)."""

    resolution = resolve_source_tool_launcher(
        studiomdl_path,
        host_platform=host_platform,
        configured_launcher=configured_launcher,
        wine_executable=wine_executable,
        tool_name="StudioMDL",
    )
    if not resolution.available:
        raise MprefabScaleBakeError(
            f"StudioMDL launcher unavailable: {resolution.diagnostic_message or resolution.display_text}"
        )
    use_wine = resolution.mode is VBSPLaunchMode.WINE

    with tempfile.TemporaryDirectory(prefix="mapire_scale_bake_") as tmp_str:
        tmp_dir = Path(tmp_str)
        stage_game = tmp_dir / "game"
        stage_src = tmp_dir / "src"
        out_model_dir = stage_game / "models" / MPREFAB_SCALED_MODEL_NAMESPACE
        stage_src.mkdir(parents=True, exist_ok=True)
        out_model_dir.mkdir(parents=True, exist_ok=True)
        (stage_game / "gameinfo.txt").write_text(_minimal_studiomdl_gameinfo(), encoding="utf-8", newline="\n")

        ref_name = f"{variant_id}_ref.smd"
        phys_name = f"{variant_id}_phys.smd" if geom.collision_vertices_f32 is not None else None
        qc_path = stage_src / f"{variant_id}.qc"

        write_visual_smd(stage_src / ref_name, geom)
        if phys_name is not None:
            write_collision_smd(stage_src / phys_name, geom)
        write_scaled_qc_file(
            qc_path,
            qc_modelname=qc_modelname,
            ref_smd_name=ref_name,
            phys_smd_name=phys_name,
            geom=geom,
        )

        hull_count = geom.collision_audit.hull_count if geom.collision_audit is not None else 0
        argv: list[str] = [*resolution.launcher, str(studiomdl_path), "-nop4"]
        if hull_count > 20:
            argv.append("-fullcollide")
        argv.extend(
            [
                "-game",
                _format_tool_path(stage_game, use_wine=use_wine),
                _format_tool_path(qc_path, use_wine=use_wine),
            ]
        )

        env = os.environ.copy()
        if use_wine:
            env.setdefault("WINEDEBUG", "-all")

        # Redirect stdout/stderr to a file rather than an OS pipe so persistent Wine helpers
        # (wineserver) cannot inherit open pipe descriptors and stall subprocess.run.
        log_path = tmp_dir / "studiomdl.log"
        try:
            with log_path.open("wb") as log_handle:
                proc = subprocess.run(
                    argv,
                    cwd=str(studiomdl_path.parent),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    timeout=max(5.0, float(timeout_seconds)),
                    check=False,
                )
        except subprocess.TimeoutExpired as exc:
            raise MprefabScaleBakeError(
                f"studiomdl timed out after {timeout_seconds:.0f}s compiling {variant_id}"
            ) from exc
        except OSError as exc:
            raise MprefabScaleBakeError(f"Failed to invoke studiomdl: {exc}") from exc

        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        if proc.returncode != 0:
            tail = "\n".join(log_text.strip().splitlines()[-12:])
            raise MprefabScaleBakeError(
                f"studiomdl exited with code {proc.returncode} for {variant_id}:\n{tail}"
            )

        compiled: dict[str, bytes] = {}
        model_stem_posix = f"models/{MPREFAB_SCALED_MODEL_NAMESPACE}/{variant_id}"
        for suffix in MDL_COMPANION_SUFFIXES:
            disk_file = out_model_dir / f"{variant_id}{suffix}"
            if disk_file.is_file():
                compiled[model_stem_posix + suffix] = disk_file.read_bytes()
        return compiled


# ------------------------------------------------------------------ Cache Read/Write & Main Entry


def _try_load_cached_variant(
    variant_dir: Path,
    *,
    expected_cache_key: str,
    model_stem_posix: str,
    asset_id: str,
    scale: float,
    variant_id: str,
) -> ScaledMprefabBakeResult | None:
    meta_path = variant_dir / BAKE_META_FILENAME
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(meta, dict):
        return None
    if str(meta.get("cache_key") or "") != expected_cache_key:
        return None
    if int(meta.get("recipe_version", -1)) != MPREFAB_BAKE_RECIPE_VERSION:
        return None

    declared_files = meta.get("files")
    if not isinstance(declared_files, list) or not declared_files:
        return None
    pak_files: dict[str, bytes] = {}
    for rel_posix in declared_files:
        if not isinstance(rel_posix, str) or not rel_posix:
            return None
        disk_path = variant_dir / Path(rel_posix).name
        if not disk_path.is_file():
            return None
        try:
            pak_files[rel_posix] = disk_path.read_bytes()
        except OSError:
            return None
    for req_suf in _REQUIRED_MODEL_SUFFIXES:
        if (model_stem_posix + req_suf) not in pak_files:
            return None

    bmin_raw = meta.get("bounds_min_hu") or [0.0, 0.0, 0.0]
    bmax_raw = meta.get("bounds_max_hu") or [0.0, 0.0, 0.0]
    return ScaledMprefabBakeResult(
        asset_id=asset_id,
        scale=scale,
        cache_key=expected_cache_key,
        variant_id=variant_id,
        model_path=f"{model_stem_posix}.mdl",
        cache_dir=variant_dir,
        cache_hit=True,
        bake_duration_seconds=0.0,
        pak_files=pak_files,
        hull_count=int(meta.get("hull_count", 0)),
        bounds_min_hu=(float(bmin_raw[0]), float(bmin_raw[1]), float(bmin_raw[2])),
        bounds_max_hu=(float(bmax_raw[0]), float(bmax_raw[1]), float(bmax_raw[2])),
        checksum=int(meta.get("checksum", 0)),
    )


def is_scaled_mprefab_cached(
    bundle_path: str | Path,
    scale: float,
    *,
    cache_root: str | Path | None = None,
) -> bool:
    """Return ``True`` when a valid cached bake already exists for ``(bundle_path, scale)``."""

    q_scale = validate_mprefab_scale(scale)
    if is_identity_scale(q_scale):
        return True
    try:
        loaded = load_mprefab_bundle(bundle_path)
        source_sha = compute_bundle_source_sha256(loaded.bundle_path)
    except (MprefabBundleError, MprefabScaleBakeError, OSError):
        return False
    cache_key = compute_scaled_mprefab_cache_key(source_sha, q_scale)
    variant_id = scaled_mprefab_variant_id(loaded.asset_id, q_scale, cache_key)
    variant_dir = default_mprefab_bake_cache_root(cache_root) / variant_id
    model_stem = f"models/{MPREFAB_SCALED_MODEL_NAMESPACE}/{variant_id}"
    return (
        _try_load_cached_variant(
            variant_dir,
            expected_cache_key=cache_key,
            model_stem_posix=model_stem,
            asset_id=loaded.asset_id,
            scale=q_scale,
            variant_id=variant_id,
        )
        is not None
    )


def bake_scaled_mprefab(
    bundle_path: str | Path,
    scale: float,
    *,
    cache_root: str | Path | None = None,
    game_dir: str | Path | None = None,
    compiler_executable: str | Path | None = None,
    studiomdl_executable: str | Path | None = None,
    wine_executable: str | Path | None = None,
    configured_launcher: tuple[str, ...] | None = None,
    host_platform: str | None = None,
    timeout_seconds: float = 120.0,
    force_rebake: bool = False,
    compile_runner: Callable[[str, str, ScaledMprefabGeometry], dict[str, bytes]] | None = None,
    registry: MprefabBakeStatusRegistry | None = None,
) -> ScaledMprefabBakeResult:
    """Resolve (from SHA-256 cache) or compile a scaled ``.mprefab`` variant via isolated ``studiomdl``."""

    t0 = monotonic()
    q_scale = validate_mprefab_scale(scale)
    if is_identity_scale(q_scale):
        raise MprefabScaleBakeError("Identity scale (1.00) must use the zero-overhead fast path without baking")

    reg = registry if registry is not None else _GLOBAL_BAKE_STATUS_REGISTRY
    loaded = load_mprefab_bundle(bundle_path)
    source_sha = compute_bundle_source_sha256(loaded.bundle_path)
    cache_key = compute_scaled_mprefab_cache_key(source_sha, q_scale)
    variant_id = scaled_mprefab_variant_id(loaded.asset_id, q_scale, cache_key)
    qc_modelname = scaled_mprefab_qc_modelname(loaded.asset_id, q_scale, cache_key)
    model_path = scaled_mprefab_model_path(loaded.asset_id, q_scale, cache_key)
    model_stem = model_path[:-4]
    variant_dir = default_mprefab_bake_cache_root(cache_root) / variant_id

    if not force_rebake:
        cached = _try_load_cached_variant(
            variant_dir,
            expected_cache_key=cache_key,
            model_stem_posix=model_stem,
            asset_id=loaded.asset_id,
            scale=q_scale,
            variant_id=variant_id,
        )
        if cached is not None:
            reg.set(loaded.bundle_path, q_scale, "cached", model_path=cached.model_path, cache_key=cache_key)
            return ScaledMprefabBakeResult(
                asset_id=cached.asset_id,
                scale=cached.scale,
                cache_key=cached.cache_key,
                variant_id=cached.variant_id,
                model_path=cached.model_path,
                cache_dir=cached.cache_dir,
                cache_hit=True,
                bake_duration_seconds=monotonic() - t0,
                pak_files=cached.pak_files,
                hull_count=cached.hull_count,
                bounds_min_hu=cached.bounds_min_hu,
                bounds_max_hu=cached.bounds_max_hu,
                checksum=cached.checksum,
            )

    reg.set(loaded.bundle_path, q_scale, "baking", model_path=model_path, cache_key=cache_key)
    try:
        visual = extract_mprefab_visual_geometry(loaded.bundle_path)
        collision = extract_mprefab_collision_geometry(loaded.bundle_path)
        geom = scale_and_audit_mprefab_geometry(visual, collision, q_scale)

        if compile_runner is not None:
            compiled_files = dict(compile_runner(qc_modelname, variant_id, geom))
        else:
            sm_path = find_studiomdl_executable(
                game_dir=game_dir,
                compiler_executable=compiler_executable,
                explicit_studiomdl=studiomdl_executable,
            )
            if sm_path is None:
                raise MprefabScaleBakeError(
                    "studiomdl.exe not found (set Empires game_dir/bin or MAPIRE_STUDIOMDL_EXE)"
                )
            compiled_files = _run_studiomdl_isolated(
                qc_modelname=qc_modelname,
                variant_id=variant_id,
                geom=geom,
                studiomdl_path=sm_path,
                host_platform=host_platform or current_host_platform(),
                configured_launcher=configured_launcher,
                wine_executable=wine_executable,
                timeout_seconds=timeout_seconds,
            )

        expected_hulls = geom.collision_audit.hull_count if geom.collision_audit is not None else 0
        checksum, bmin, bmax, actual_hulls = _verify_compiled_model_binaries(
            compiled_files,
            model_stem_posix=model_stem,
            expect_collision=geom.collision_vertices_f32 is not None,
            expected_hull_count=expected_hulls,
        )

        # Atomic cache commit: write all binaries first, then bake_meta.json last as commit marker.
        variant_dir.mkdir(parents=True, exist_ok=True)
        for rel_posix, payload in sorted(compiled_files.items()):
            atomic_write_bytes(variant_dir / Path(rel_posix).name, payload)
        meta_payload = {
            "asset_id": loaded.asset_id,
            "scale": q_scale,
            "source_sha256": source_sha,
            "cache_key": cache_key,
            "recipe_version": MPREFAB_BAKE_RECIPE_VERSION,
            "variant_id": variant_id,
            "model_path": model_path,
            "checksum": checksum,
            "hull_count": actual_hulls,
            "bounds_min_hu": list(bmin),
            "bounds_max_hu": list(bmax),
            "files": sorted(compiled_files),
        }
        atomic_write_text(
            variant_dir / BAKE_META_FILENAME,
            json.dumps(meta_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    except Exception as exc:
        reg.set(loaded.bundle_path, q_scale, "failed", model_path=model_path, cache_key=cache_key, error=str(exc))
        raise

    reg.set(loaded.bundle_path, q_scale, "cached", model_path=model_path, cache_key=cache_key)
    return ScaledMprefabBakeResult(
        asset_id=loaded.asset_id,
        scale=q_scale,
        cache_key=cache_key,
        variant_id=variant_id,
        model_path=model_path,
        cache_dir=variant_dir,
        cache_hit=False,
        bake_duration_seconds=monotonic() - t0,
        pak_files=compiled_files,
        hull_count=actual_hulls,
        bounds_min_hu=bmin,
        bounds_max_hu=bmax,
        checksum=checksum,
    )


def resolve_scaled_mprefab_variants_for_procedural(
    definitions: Sequence[MprefabDefinition],
    instances: Sequence[MprefabInstance],
    **bake_kwargs: Any,
) -> ResolvedScaledMprefabBatch:
    """Bake/resolve all non-identity scaled procedural ``.mprefab`` variants (deduplicated per pair)."""

    def_map = {d.asset_id: d for d in definitions}
    overrides: dict[tuple[str, float], str] = {}
    extra_pak: dict[str, bytes] = {}
    results: list[ScaledMprefabBakeResult] = []
    seen: set[tuple[str, float]] = set()

    for inst in sorted(instances, key=lambda i: (i.asset_id, float(i.scale), i.instance_id)):
        q_scale = validate_mprefab_scale(inst.scale)
        if is_identity_scale(q_scale):
            continue
        key = (inst.asset_id, q_scale)
        if key in seen:
            continue
        defn = def_map.get(inst.asset_id)
        if defn is None or not defn.bundle_path:
            raise MprefabScaleBakeError(
                f"Cannot bake scaled .mprefab '{inst.asset_id}' ({q_scale:.2f}x): missing bundle_path"
            )
        seen.add(key)
        res = bake_scaled_mprefab(defn.bundle_path, q_scale, **bake_kwargs)
        overrides[key] = res.model_path
        extra_pak.update(res.pak_files)
        results.append(res)

    return ResolvedScaledMprefabBatch(
        model_path_overrides=overrides,
        extra_pak_files=extra_pak,
        results=tuple(results),
    )


def resolve_scaled_mprefab_variants_for_vmf(
    instances: Sequence[VmfMprefabInstance],
    **bake_kwargs: Any,
) -> ResolvedScaledMprefabBatch:
    """Bake/resolve all non-identity scaled VMF-overlay ``.mprefab`` variants (deduplicated per pair)."""

    overrides: dict[tuple[str, float], str] = {}
    extra_pak: dict[str, bytes] = {}
    results: list[ScaledMprefabBakeResult] = []
    seen: set[tuple[str, float]] = set()

    for inst in sorted(instances, key=lambda i: (i.asset_id, float(i.scale), i.instance_id)):
        q_scale = validate_mprefab_scale(inst.scale)
        if is_identity_scale(q_scale):
            continue
        key = (inst.asset_id, q_scale)
        if key in seen:
            continue
        if not inst.bundle_path:
            raise MprefabScaleBakeError(
                f"Cannot bake scaled VMF .mprefab '{inst.asset_id}' ({q_scale:.2f}x): missing bundle_path"
            )
        seen.add(key)
        res = bake_scaled_mprefab(inst.bundle_path, q_scale, **bake_kwargs)
        overrides[key] = res.model_path
        extra_pak.update(res.pak_files)
        results.append(res)

    return ResolvedScaledMprefabBatch(
        model_path_overrides=overrides,
        extra_pak_files=extra_pak,
        results=tuple(results),
    )


__all__ = [
    "BAKED_MODELS_CACHE_SUBDIR",
    "BAKE_META_FILENAME",
    "BakeStatusEntry",
    "BakeStatusState",
    "ExtractedCollisionGeometry",
    "ExtractedVisualGeometry",
    "MDL_COMPANION_SUFFIXES",
    "MprefabBakeStatusRegistry",
    "MprefabScaleBakeError",
    "ResolvedScaledMprefabBatch",
    "ScaledMprefabBakeResult",
    "ScaledMprefabGeometry",
    "bake_scaled_mprefab",
    "compute_bundle_source_sha256",
    "default_mprefab_bake_cache_root",
    "extract_mprefab_collision_geometry",
    "extract_mprefab_visual_geometry",
    "get_mprefab_bake_status_registry",
    "is_scaled_mprefab_cached",
    "parse_phy_convex_hulls",
    "resolve_scaled_mprefab_variants_for_procedural",
    "resolve_scaled_mprefab_variants_for_vmf",
    "scale_and_audit_mprefab_geometry",
]
