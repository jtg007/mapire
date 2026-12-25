"""Source-layer `.mprefab` bundle reader, isolated compile staging & optional `forge build` bridge.

Strictly Qt-/UI-/tools-free (`source/` layer, < 1,000 lines). VMF/Overlay emission lives in
:mod:`source.mprefab_export` and is re-exported here for single-module convenience.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence
import zipfile

import numpy as np

from core.atomic_io import atomic_write_bytes, atomic_write_text
from core.mprefab import (
    MprefabDefinition,
    MprefabInstance,
    VmfMprefabInstance,
    normalize_mprefab_posix_path,
    validate_mprefab_asset_id,
)

from .mdl_read import ParsedModel, ScopedModelLibrary
from .phy_read import extract_core_collision_hulls_from_phy
from .mprefab_export import (
    MaterializedMprefabsVMF,
    VISGROUP_MAPIRE_MPREFABS,
    VISGROUP_MAPIRE_MPREFAB_VIS,
    VISGROUP_MAPIRE_MPREFAB_ZONES,
    VmfMprefabExportSummary,
    export_vmf_mprefabs_to_vmf,
    materialize_mprefabs_vmf,
    plan_mprefab_vis_blockers,
    resolve_mprefab_fade_distances,
)
from .vtf_read import VTFHeader, read_header, read_vtf_mip

_SEARCH_PATH_TOKEN_RE = re.compile(r"\|(gameinfo_path|all_source_engine_paths)\|", re.IGNORECASE)


class MprefabBundleError(ValueError):
    """Raised when an ``.mprefab`` archive/directory fails contract or binary validation."""


@dataclass(frozen=True)
class LoadedMprefabBundle:
    """Validated metadata and preview payload read from an ``.mprefab`` archive or folder."""

    bundle_path: Path
    is_archive: bool
    definition: MprefabDefinition
    manifest: dict[str, Any]
    preview_png_bytes: bytes | None = None
    missing_pak_files: tuple[str, ...] = ()

    @property
    def asset_id(self) -> str:
        return self.definition.asset_id


@dataclass(frozen=True)
class IsolatedMprefabCompileStage:
    """Temporary `-game` staging folder isolating custom `.mprefab` files from Empires `game_dir`."""

    staging_game_dir: Path
    gameinfo_path: Path
    staged_files: tuple[str, ...]
    bundle_paths: tuple[Path, ...]


@dataclass(frozen=True)
class ForgeBuildResult:
    """Result of invoking sibling `mapire-asset-forge` (`forge build`) via subprocess."""

    success: bool
    output_path: Path | None
    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    bundle: LoadedMprefabBundle | None = None


# ------------------------------------------------------------------ Bundle Reading & Decoding


def _normalize_zip_entry(name: str) -> str:
    return name.replace("\\", "/").lstrip("/")


def _read_bundle_bytes(bundle_path: Path, internal_posix: str) -> bytes | None:
    rel = internal_posix.replace("\\", "/").lstrip("/")
    if bundle_path.is_file():
        try:
            with zipfile.ZipFile(bundle_path, "r") as zf:
                for info in zf.infolist():
                    if not info.is_dir() and _normalize_zip_entry(info.filename).lower() == rel.lower():
                        return zf.read(info)
        except (OSError, zipfile.BadZipFile) as exc:
            raise MprefabBundleError(f"Cannot read archive {bundle_path}: {exc}") from exc
        return None
    if bundle_path.is_dir():
        direct = bundle_path / rel
        if direct.is_file():
            return direct.read_bytes()
        cur = bundle_path
        for part in rel.split("/"):
            if not part:
                continue
            cand = cur / part
            if cand.exists():
                cur = cand
                continue
            cf = part.casefold()
            hit = next((c for c in cur.iterdir() if c.name.casefold() == cf), None) if cur.is_dir() else None
            if hit is None:
                return None
            cur = hit
        return cur.read_bytes() if cur.is_file() else None
    return None


def read_mprefab_game_file(bundle_path: str | Path, rel_posix: str) -> bytes | None:
    """Read one relative file beneath ``game/`` inside an ``.mprefab`` archive or directory."""

    p = Path(bundle_path)
    clean = rel_posix.replace("\\", "/").lstrip("/").lower()
    if clean.startswith("game/"):
        clean = clean[5:]
    return _read_bundle_bytes(p, f"game/{clean}")


def list_mprefab_game_files(bundle_path: str | Path) -> dict[str, bytes]:
    """Return all deduplicated ``game/<relpath>`` payloads mapped by lowercase POSIX ``<relpath>``."""

    p = Path(bundle_path)
    out: dict[str, bytes] = {}
    if p.is_file():
        try:
            with zipfile.ZipFile(p, "r") as zf:
                for info in sorted(zf.infolist(), key=lambda i: _normalize_zip_entry(i.filename).lower()):
                    if info.is_dir():
                        continue
                    norm = _normalize_zip_entry(info.filename)
                    if not norm.lower().startswith("game/"):
                        continue
                    rel = normalize_mprefab_posix_path(norm[5:])
                    out[rel] = zf.read(info)
        except (OSError, zipfile.BadZipFile, ValueError) as exc:
            raise MprefabBundleError(f"Invalid .mprefab archive {p}: {exc}") from exc
        return out
    if p.is_dir():
        game_dir = p / "game"
        if not game_dir.is_dir():
            return out
        for child in sorted(game_dir.rglob("*")):
            if not child.is_file():
                continue
            rel = normalize_mprefab_posix_path(child.relative_to(game_dir).as_posix())
            out[rel] = child.read_bytes()
        return out
    raise MprefabBundleError(f".mprefab bundle path does not exist: {p}")


def load_mprefab_bundle(
    bundle_path: str | Path,
    *,
    source_blend_path: str | Path = "",
    counterpart_asset_id: str = "",
) -> LoadedMprefabBundle:
    """Read and validate an ``.mprefab`` archive or unpacked bundle directory."""

    p = Path(bundle_path).resolve()
    if not p.exists():
        raise MprefabBundleError(f".mprefab path does not exist: {p}")
    is_archive = p.is_file()
    raw_manifest = _read_bundle_bytes(p, "manifest.json")
    if raw_manifest is None:
        raise MprefabBundleError(f"Missing manifest.json inside {p}")
    try:
        manifest = json.loads(raw_manifest.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MprefabBundleError(f"Malformed manifest.json inside {p}: {exc}") from exc
    try:
        definition = MprefabDefinition.from_manifest_dict(
            manifest,
            bundle_path=str(p),
            source_blend_path=source_blend_path,
            counterpart_asset_id=counterpart_asset_id,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise MprefabBundleError(f"Invalid manifest.json in {p}: {exc}") from exc

    game_files = list_mprefab_game_files(p)
    missing = tuple(sorted(rel for rel in definition.pak_files if rel not in game_files))
    if missing:
        raise MprefabBundleError(
            f".mprefab {p.name} missing required game/ files declared in pak_files: {', '.join(missing[:6])}"
        )

    if definition.is_solid and not definition.collision_hulls and definition.model_path.endswith(".mdl"):
        phy_bytes = game_files.get(definition.model_path[:-4] + ".phy")
        if phy_bytes:
            phy_hulls = extract_core_collision_hulls_from_phy(phy_bytes)
            if phy_hulls:
                definition = replace(definition, collision_hulls=phy_hulls)

    preview_name = str(manifest.get("preview") or "").strip()
    preview_bytes = _read_bundle_bytes(p, preview_name) if preview_name else None
    if preview_bytes is None and definition.has_preview:
        definition = replace(definition, has_preview=False)
    elif preview_bytes is not None and not definition.has_preview:
        definition = replace(definition, has_preview=True)

    return LoadedMprefabBundle(
        bundle_path=p,
        is_archive=is_archive,
        definition=definition,
        manifest=manifest,
        preview_png_bytes=preview_bytes,
        missing_pak_files=missing,
    )


def decode_mprefab_vtf(
    bundle_path: str | Path,
    vtf_relpath: str,
    *,
    max_size: int = 512,
) -> tuple[VTFHeader, np.ndarray]:
    """Decode a `.vtf` texture (DXT1/DXT5/BGR888/BGRA8888) directly from an `.mprefab` bundle."""

    raw = read_mprefab_game_file(bundle_path, vtf_relpath)
    if raw is None:
        raise MprefabBundleError(f"VTF {vtf_relpath!r} not found in {bundle_path}")
    header = read_header(raw)
    rgba = np.ascontiguousarray(read_vtf_mip(raw, max_size=max_size))
    return header, rgba


def load_mprefab_parsed_model(
    bundle_path: str | Path,
    *,
    model_path: str | None = None,
    skin: int = 0,
    max_texture_px: int = 512,
) -> ParsedModel | None:
    """Parse `.mdl`/`.vvd`/`.dx90.vtx` + `.vmt`/`.vtf` directly from an `.mprefab` bundle via :mod:`source.mdl_read`."""

    p = Path(bundle_path)
    game_files = list_mprefab_game_files(p)
    resolved_model = model_path
    if not resolved_model:
        raw_manifest = _read_bundle_bytes(p, "manifest.json")
        if raw_manifest is None:
            return None
        manifest = json.loads(raw_manifest.decode("utf-8"))
        resolved_model = str(manifest.get("model_path") or "")
    if not resolved_model:
        return None
    lib = ScopedModelLibrary(
        base=None,
        extra_reader=lambda rel: game_files.get(rel.replace("\\", "/").lstrip("/").lower()),
        scope_id=f"mprefab:{p.name}",
        max_texture_px=max_texture_px,
    )
    return lib.load_model(resolved_model, skin=skin)


def discover_mprefab_bundles(search_dirs: Sequence[str | Path]) -> tuple[LoadedMprefabBundle, ...]:
    """Scan directories for valid `.mprefab` archives and unpacked bundle folders (deterministic order)."""

    found: dict[str, LoadedMprefabBundle] = {}
    for raw_dir in search_dirs:
        d = Path(raw_dir)
        if not d.is_dir():
            continue
        candidates: list[Path] = []
        for entry in sorted(d.iterdir(), key=lambda c: c.name.lower()):
            if entry.is_file() and entry.suffix.lower() == ".mprefab":
                candidates.append(entry)
            elif entry.is_dir() and (entry / "manifest.json").is_file():
                candidates.append(entry)
        for cand in candidates:
            try:
                loaded = load_mprefab_bundle(cand)
            except MprefabBundleError:
                continue
            found.setdefault(loaded.asset_id, loaded)
    return tuple(found[k] for k in sorted(found))


# ------------------------------------------------------------------ Isolated Temp Compile Staging


def _format_search_path(path: Path, *, windows_style: bool) -> str:
    resolved = path.resolve()
    if not windows_style:
        return resolved.as_posix()
    text = str(resolved)
    if sys.platform == "win32":
        return text.replace("/", "\\")
    return "Z:" + text.replace("/", "\\")


def _build_isolated_gameinfo_text(
    real_game_dir: Path,
    *,
    windows_style: bool,
    extra_search_dirs: Sequence[Path] = (),
) -> str:
    """Create a temp `gameinfo.txt` prepending `|gameinfo_path|.` and custom dirs ahead of read-only Empires paths."""

    real_game_str = _format_search_path(real_game_dir, windows_style=windows_style)
    engine_root_str = _format_search_path(real_game_dir.parent, windows_style=windows_style)
    sep = "\\" if windows_style else "/"

    extra_lines: list[str] = []
    seen_extra: set[str] = set()
    for raw_dir in extra_search_dirs:
        p = Path(raw_dir)
        if not p.is_dir():
            continue
        formatted = _format_search_path(p, windows_style=windows_style)
        key_cf = formatted.lower()
        if key_cf not in seen_extra:
            seen_extra.add(key_cf)
            extra_lines.append(f'\t\t\tgame\t"{formatted}"')

    orig_gameinfo = real_game_dir / "gameinfo.txt"
    inherited_lines: list[str] = []
    if orig_gameinfo.is_file():
        in_search = False
        depth = 0
        for raw_line in orig_gameinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = raw_line.split("//", 1)[0].strip()
            if not stripped:
                continue
            if not in_search:
                if stripped.lower() == "searchpaths":
                    in_search = True
                continue
            if stripped == "{":
                depth += 1
                continue
            if stripped == "}":
                depth -= 1
                if depth <= 0:
                    break
                continue
            parts = stripped.split(None, 1)
            if len(parts) != 2:
                continue
            key, val = parts[0], parts[1].strip().strip('"')
            clean_key = "+".join(tok for tok in key.split("+") if "write" not in tok.lower()) or "game"

            def _expand(match: re.Match[str]) -> str:
                tok = match.group(1).lower()
                base = real_game_str if tok == "gameinfo_path" else engine_root_str
                return base.rstrip("\\/") + sep

            expanded = _SEARCH_PATH_TOKEN_RE.sub(_expand, val)
            if windows_style:
                expanded = expanded.replace("/", "\\")
            inherited_lines.append(f'\t\t\t{clean_key}\t"{expanded}"')

    if not inherited_lines:
        inherited_lines = [
            f'\t\t\tgame\t"{real_game_str}"',
            f'\t\t\tgame\t"{engine_root_str}{sep}hl2"',
        ]

    return "\n".join(
        [
            '"GameInfo"',
            "{",
            '\tgame\t\t"Empires (Mapire Isolated Staging)"',
            "\ttype\t\tmultiplayer_only",
            "\tFileSystem",
            "\t{",
            "\t\tSteamAppId\t17740",
            "\t\tSearchPaths",
            "\t\t{",
            "\t\t\tmod+mod_write+default_write_path\t|gameinfo_path|.",
            "\t\t\tgame+game_write\t\t\t\t\t|gameinfo_path|.",
            *extra_lines,
            *inherited_lines,
            "\t\t}",
            "\t}",
            "}",
            "",
        ]
    )


def stage_isolated_compile_game_dir(
    *,
    real_game_dir: str | Path,
    staging_game_dir: str | Path,
    bundle_paths: Sequence[str | Path],
    uses_wine: bool = False,
    extra_search_dirs: Sequence[str | Path] = (),
    extra_game_files: Mapping[str, bytes] | None = None,
) -> IsolatedMprefabCompileStage:
    """Extract `.mprefab` `game/` assets (and baked scaled models) into an isolated temp `-game` dir."""

    real_dir = Path(real_game_dir).resolve()
    stage_dir = Path(staging_game_dir).resolve()
    if stage_dir == real_dir or real_dir in stage_dir.parents:
        raise MprefabBundleError(f"Refusing to stage isolated compile assets inside Empires game_dir: {stage_dir}")
    stage_dir.mkdir(parents=True, exist_ok=True)

    deduped_files: dict[str, bytes] = {}
    resolved_bundles: list[Path] = []
    seen_bundles: set[Path] = set()
    for raw in bundle_paths:
        bp = Path(raw).resolve()
        if not bp.exists() or bp in seen_bundles:
            continue
        seen_bundles.add(bp)
        resolved_bundles.append(bp)
        for rel_posix, payload in list_mprefab_game_files(bp).items():
            deduped_files[rel_posix] = payload
    if extra_game_files:
        for rel_raw, payload in extra_game_files.items():
            deduped_files[normalize_mprefab_posix_path(rel_raw)] = bytes(payload)

    staged_list: list[str] = []
    for rel_posix, payload in sorted(deduped_files.items()):
        target = stage_dir / rel_posix
        if not target.is_file() or target.read_bytes() != payload:
            atomic_write_bytes(target, payload)
        staged_list.append(rel_posix)

    for static_name in ("detail.vbsp", "lights.rad"):
        src_f = real_dir / static_name
        dst_f = stage_dir / static_name
        if src_f.is_file() and not dst_f.is_file():
            shutil.copy2(src_f, dst_f)

    gi_text = _build_isolated_gameinfo_text(
        real_dir,
        windows_style=bool(uses_wine or sys.platform == "win32"),
        extra_search_dirs=[Path(d) for d in extra_search_dirs],
    )
    gi_path = stage_dir / "gameinfo.txt"
    atomic_write_text(gi_path, gi_text, encoding="utf-8", newline="\n")

    return IsolatedMprefabCompileStage(
        staging_game_dir=stage_dir,
        gameinfo_path=gi_path,
        staged_files=tuple(staged_list),
        bundle_paths=tuple(resolved_bundles),
    )


def resolve_isolated_mprefab_compile_context(
    real_game_dir: Path,
    staging_parent_dir: Path,
    bundle_paths: Sequence[Path],
    launcher: Sequence[str],
    base_pak_roots: Sequence[Path],
    *,
    extra_search_dirs: Sequence[Path] = (),
    extra_game_files: Mapping[str, bytes] | None = None,
) -> tuple[Path, tuple[Path, ...], tuple[Path, ...]]:
    """Return `(compile_game_dir, pak_search_roots, mprefab_bundles)` isolating custom assets from `real_game_dir`."""

    bundles = tuple(bundle_paths)
    extras = tuple(p for p in (Path(d) for d in extra_search_dirs) if p.is_dir())
    if not bundles and not extras and not extra_game_files:
        return real_game_dir, tuple(base_pak_roots), ()
    uses_wine = any("wine" in arg.lower() for arg in launcher)
    stage = stage_isolated_compile_game_dir(
        real_game_dir=real_game_dir,
        staging_game_dir=staging_parent_dir / "_mprefab_game",
        bundle_paths=bundles,
        uses_wine=uses_wine,
        extra_search_dirs=extras,
        extra_game_files=extra_game_files,
    )
    pak_roots: list[Path] = [stage.staging_game_dir]
    for root in (*extras, *base_pak_roots):
        if root not in pak_roots:
            pak_roots.append(root)
    return stage.staging_game_dir, tuple(pak_roots), stage.bundle_paths


def collect_referenced_mprefab_bundle_paths(
    definitions: Sequence[MprefabDefinition],
    instances: Sequence[MprefabInstance],
) -> tuple[Path, ...]:
    """Return deduplicated existing `.mprefab` bundle paths referenced by placed procedural instances."""

    used_ids = {inst.asset_id for inst in instances}
    paths: list[Path] = []
    seen: set[Path] = set()
    for defn in definitions:
        if defn.asset_id not in used_ids or not defn.bundle_path:
            continue
        bp = Path(defn.bundle_path).resolve()
        if bp.exists() and bp not in seen:
            seen.add(bp)
            paths.append(bp)
    return tuple(paths)


def collect_vmf_mprefab_bundle_paths(instances: Sequence[VmfMprefabInstance]) -> tuple[Path, ...]:
    """Return deduplicated existing `.mprefab` bundle paths referenced by VMF-overlay instances."""

    paths: list[Path] = []
    seen: set[Path] = set()
    for inst in instances:
        if not inst.bundle_path:
            continue
        bp = Path(inst.bundle_path).resolve()
        if bp.exists() and bp not in seen:
            seen.add(bp)
            paths.append(bp)
    return tuple(paths)


def collect_mprefab_pak_entries(bundle_paths: Sequence[str | Path]) -> tuple[tuple[str, bytes], ...]:
    """Return deduplicated, sorted `(lowercase_posix_path, bytes)` tuples for BSP pakfile embedding."""

    merged: dict[str, bytes] = {}
    for raw in bundle_paths:
        bp = Path(raw)
        if not bp.exists():
            continue
        for rel, payload in list_mprefab_game_files(bp).items():
            merged[rel] = payload
    return tuple(sorted(merged.items()))


# ------------------------------------------------------------------ Optional `mapire-asset-forge` CLI Bridge


def find_asset_forge_root(repo_root: str | Path | None = None) -> Path | None:
    """Locate sibling `../mapire-asset-forge` repository if present locally (read-only discovery)."""

    env_override = os.environ.get("MAPIRE_ASSET_FORGE_DIR", "").strip()
    candidates: list[Path] = []
    if env_override:
        candidates.append(Path(env_override))
    base = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[1]
    candidates.append(base.parent / "mapire-asset-forge")
    for cand in candidates:
        if cand.is_dir() and (cand / "src" / "mapire_asset_forge" / "cli.py").is_file():
            return cand.resolve()
    return None


def find_asset_forge_dist_dir(repo_root: str | Path | None = None) -> Path | None:
    """Return read-only `../mapire-asset-forge/dist` directory when present locally."""

    root = find_asset_forge_root(repo_root)
    if root is None:
        return None
    dist = root / "dist"
    return dist if dist.is_dir() else None


def build_forge_cli_command(
    blend_path: str | Path,
    *,
    asset_id: str,
    output_path: str | Path,
    forge_root: str | Path | None = None,
    scale: str = "metric",
    kind: str = "auto",
    surfaceprop: str | None = None,
    compress_normals: str | None = None,
    blender_bin: str | None = None,
    studiomdl_exe: str | None = None,
    wine_bin: str | None = None,
    no_preview: bool = False,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Build a shell-free `(argv, env)` pair invoking `mapire-asset-forge` `build` headlessly."""

    clean_id = validate_mprefab_asset_id(asset_id)
    root = Path(forge_root).resolve() if forge_root is not None else find_asset_forge_root()
    env = os.environ.copy()

    forge_exe = shutil.which("forge")
    if root is not None:
        venv_py = (
            root / ".venv" / "Scripts" / "python.exe"
            if sys.platform == "win32"
            else root / ".venv" / "bin" / "python"
        )
        py_bin = str(venv_py) if venv_py.is_file() else sys.executable
        src_dir = str(root / "src")
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{prev_pp}" if prev_pp else src_dir
        base_cmd = [py_bin, "-m", "mapire_asset_forge"]
    elif forge_exe:
        base_cmd = [forge_exe]
    else:
        raise FileNotFoundError(
            "mapire-asset-forge not found beside Mapire (../mapire-asset-forge) and 'forge' is not in PATH."
        )

    argv: list[str] = [
        *base_cmd,
        "build",
        str(Path(blend_path).resolve()),
        "--id",
        clean_id,
        "--out",
        str(Path(output_path).resolve()),
        "--scale",
        str(scale),
        "--kind",
        str(kind),
    ]
    if surfaceprop:
        argv.extend(["--surfaceprop", str(surfaceprop)])
    if compress_normals in ("dxt5", "dxt1"):
        argv.extend(["--compress-normals", compress_normals])
    if blender_bin:
        argv.extend(["--blender", str(blender_bin)])
    if studiomdl_exe:
        argv.extend(["--studiomdl", str(studiomdl_exe)])
    if wine_bin:
        argv.extend(["--wine", str(wine_bin)])
    if no_preview:
        argv.append("--no-preview")
    return tuple(argv), env


def run_forge_build_subprocess(
    blend_path: str | Path,
    *,
    asset_id: str,
    output_path: str | Path,
    forge_root: str | Path | None = None,
    scale: str = "metric",
    kind: str = "auto",
    surfaceprop: str | None = None,
    compress_normals: str | None = None,
    blender_bin: str | None = None,
    studiomdl_exe: str | None = None,
    wine_bin: str | None = None,
    no_preview: bool = False,
    timeout_seconds: float = 600.0,
    runner: Callable[..., Any] | None = None,
) -> ForgeBuildResult:
    """Invoke `forge build` via shell-free subprocess and validate the produced `.mprefab`."""

    cmd, env = build_forge_cli_command(
        blend_path,
        asset_id=asset_id,
        output_path=output_path,
        forge_root=forge_root,
        scale=scale,
        kind=kind,
        surfaceprop=surfaceprop,
        compress_normals=compress_normals,
        blender_bin=blender_bin,
        studiomdl_exe=studiomdl_exe,
        wine_bin=wine_bin,
        no_preview=no_preview,
    )
    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    run_fn = runner or subprocess.run
    kwargs: dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "env": env,
        "timeout": float(timeout_seconds),
        "check": False,
        "shell": False,
    }
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if flags:
            kwargs["creationflags"] = flags
    proc = run_fn(list(cmd), **kwargs)
    stdout = str(getattr(proc, "stdout", "") or "")
    stderr = str(getattr(proc, "stderr", "") or "")
    rc = int(getattr(proc, "returncode", -1))
    if rc != 0 or not out_p.exists():
        return ForgeBuildResult(
            success=False,
            output_path=None,
            command=cmd,
            returncode=rc,
            stdout=stdout,
            stderr=stderr,
        )
    try:
        loaded = load_mprefab_bundle(out_p, source_blend_path=Path(blend_path).resolve())
    except MprefabBundleError as exc:
        return ForgeBuildResult(
            success=False,
            output_path=out_p,
            command=cmd,
            returncode=rc,
            stdout=stdout,
            stderr=f"{stderr}\nValidation failed: {exc}".strip(),
        )
    return ForgeBuildResult(
        success=True,
        output_path=out_p,
        command=cmd,
        returncode=rc,
        stdout=stdout,
        stderr=stderr,
        bundle=loaded,
    )


__all__ = [
    "ForgeBuildResult",
    "IsolatedMprefabCompileStage",
    "LoadedMprefabBundle",
    "MaterializedMprefabsVMF",
    "MprefabBundleError",
    "VISGROUP_MAPIRE_MPREFABS",
    "VISGROUP_MAPIRE_MPREFAB_VIS",
    "VISGROUP_MAPIRE_MPREFAB_ZONES",
    "VmfMprefabExportSummary",
    "build_forge_cli_command",
    "collect_mprefab_pak_entries",
    "collect_referenced_mprefab_bundle_paths",
    "collect_vmf_mprefab_bundle_paths",
    "decode_mprefab_vtf",
    "discover_mprefab_bundles",
    "export_vmf_mprefabs_to_vmf",
    "find_asset_forge_dist_dir",
    "find_asset_forge_root",
    "list_mprefab_game_files",
    "load_mprefab_bundle",
    "load_mprefab_parsed_model",
    "materialize_mprefabs_vmf",
    "plan_mprefab_vis_blockers",
    "read_mprefab_game_file",
    "resolve_isolated_mprefab_compile_context",
    "resolve_mprefab_fade_distances",
    "run_forge_build_subprocess",
    "stage_isolated_compile_game_dir",
]
