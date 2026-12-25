"""Canonical Direct ``.glb`` -> ``.mprefab`` compiler, SHA-256 cache & hot-reload pipeline (Stage B).

Strictly Qt-/UI-/tools-free (``source/`` layer, < 1,000 lines).

Pipeline guarantees:
- Validates ``studiohdr_t.name[64]`` (``<= 63`` ASCII bytes incl. ``models/`` and ``.mdl``).
- Executes the mandatory 3-way collision validator (:func:`core.collision_validation.validate_glb_collision`)
  BEFORE ``studiomdl.exe`` is ever invoked (**zero silent shrinkwrap**).
- Converts all glTF PBR materials to DX9 ``VertexLitGeneric`` ``.vtf``/``.vmt`` via
  :mod:`source.pbr_to_source_vmt` (native ``mapire_native.textures`` + Python fallback).
- Compiles ``.mdl``/``.vvd``/``.dx90.vtx``/(optional ``.phy``) inside an isolated temp ``-game``
  staging directory via ``studiomdl.exe`` (Windows native / Linux Wine, **0 writes to ``empires/``**).
- Emits a deterministic Schema v1 ``.mprefab`` ZIP archive with software-rendered ``256x256``
  transparent ``preview.png``, ``source.sha256`` fingerprint for hot-reload, and invalidates any
  stale Stage-A scaled bake status entries for that bundle.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from time import monotonic
from typing import Any, Callable, Mapping, Sequence
import zipfile

import numpy as np
from PIL import Image, ImageDraw

from core.app_paths import user_cache_dir
from core.atomic_io import atomic_write_bytes
from core.collision_validation import (
    DEFAULT_GLB_SCALE_PRESET,
    GlbCollisionValidationResult,
    derive_glb_asset_id,
    normalize_collision_mode,
    validate_glb_collision,
    validate_glb_model_path_budget,
)
from core.mprefab import (
    MPREFAB_MODEL_NAMESPACE,
    MPREFAB_SCHEMA_VERSION,
    PLAYER_HEIGHT_HU,
    TANK_HEIGHT_HU,
    TANK_LENGTH_HU,
    TANK_WIDTH_HU,
)

from .compiler.launcher import (
    VBSPLaunchMode,
    current_host_platform,
    find_studiomdl_executable,
    resolve_source_tool_launcher,
)
from .glb_read import GlbParseError, ParsedGlbScene, flip_uv_v_for_smd, load_glb_scene
from .mprefab_bundle import LoadedMprefabBundle, MprefabBundleError, load_mprefab_bundle
from .mprefab_scale_bake import (
    MDL_COMPANION_SUFFIXES,
    _format_tool_path,
    _minimal_studiomdl_gameinfo,
    _verify_compiled_model_binaries,
    get_mprefab_bake_status_registry,
)
from .pbr_to_source_vmt import (
    DEFAULT_MAX_TEXTURE_PX,
    CompiledSourceMaterial,
    convert_glb_material_to_source,
)

GLB_COMPILE_RECIPE_VERSION: int = 1
GLB_BUNDLES_CACHE_SUBDIR: str = "glb_bundles"
_FIXED_ZIP_TIME: tuple[int, int, int, int, int, int] = (2025, 1, 1, 0, 0, 0)


class GlbCompileError(ValueError):
    """Raised when ``.glb`` compilation to ``.mprefab`` fails during StudioMDL or packaging."""

    def __init__(self, message: str, *, code: str = "GLB_COMPILE_ERROR") -> None:
        super().__init__(message)
        self.code = str(code)


@dataclass(frozen=True)
class GlbInspectionReport:
    """Headless pre-compile inspection & 3-way collision audit for UI dialog / MCP preview."""

    source_path: Path | None
    source_sha256: str
    suggested_asset_id: str
    model_path: str
    scale_mode: str
    hu_per_meter: float
    bounds_min_hu: tuple[float, float, float]
    bounds_max_hu: tuple[float, float, float]
    size_hu: tuple[float, float, float]
    triangle_count: int
    vertex_count: int
    material_names: tuple[str, ...]
    explicit_hull_names: tuple[str, ...]
    vis_blocker_count: int
    zone_count: int
    collision: GlbCollisionValidationResult | None
    collision_error_code: str = ""
    collision_error_message: str = ""
    collision_issues: tuple[dict[str, Any], ...] = ()

    @property
    def collision_ok(self) -> bool:
        return self.collision is not None and not self.collision_error_code

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path) if self.source_path else None,
            "source_sha256": self.source_sha256,
            "suggested_asset_id": self.suggested_asset_id,
            "model_path": self.model_path,
            "scale_mode": self.scale_mode,
            "hu_per_meter": round(float(self.hu_per_meter), 6),
            "bounds_min_hu": [round(float(v), 3) for v in self.bounds_min_hu],
            "bounds_max_hu": [round(float(v), 3) for v in self.bounds_max_hu],
            "size_hu": [round(float(v), 3) for v in self.size_hu],
            "triangle_count": int(self.triangle_count),
            "vertex_count": int(self.vertex_count),
            "material_names": list(self.material_names),
            "explicit_hull_names": list(self.explicit_hull_names),
            "vis_blocker_count": int(self.vis_blocker_count),
            "zone_count": int(self.zone_count),
            "collision_ok": self.collision_ok,
            "collision": self.collision.to_summary_dict() if self.collision is not None else None,
            "collision_error_code": self.collision_error_code or None,
            "collision_error_message": self.collision_error_message or None,
            "collision_issues": list(self.collision_issues),
        }


@dataclass(frozen=True)
class GlbCompileResult:
    """Verified compiled ``.mprefab`` bundle & timing metadata produced from a ``.glb``."""

    asset_id: str
    bundle_path: Path
    model_path: str
    source_path: Path | None
    source_sha256: str
    cache_key: str
    cache_hit: bool
    compile_duration_seconds: float
    collision: GlbCollisionValidationResult
    bundle: LoadedMprefabBundle
    material_count: int
    invalidated_scale_entries: int = 0


def default_glb_bundle_cache_root(cache_root: str | Path | None = None) -> Path:
    if cache_root is not None:
        return Path(cache_root).resolve()
    return (user_cache_dir("mapire") / GLB_BUNDLES_CACHE_SUBDIR).resolve()


def compute_glb_compile_cache_key(
    *,
    source_sha256: str,
    asset_id: str,
    scale_mode: str,
    hu_per_meter: float,
    collision_mode: str,
    surfaceprop: str,
    max_texture_px: int,
    kind: str,
    recipe_version: int = GLB_COMPILE_RECIPE_VERSION,
) -> str:
    payload = (
        f"mapire:glb_compile:v{int(recipe_version)}|{source_sha256.lower()}|{asset_id}|"
        f"{scale_mode}|{float(hu_per_meter):.6f}|{collision_mode}|"
        f"{surfaceprop.lower()}|{int(max_texture_px)}|{kind.lower()}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ------------------------------------------------------------------ Deterministic SMD / QC Writers


def _fmt_f(val: float) -> str:
    if abs(val) < 1e-7:
        return "0.000000"
    return f"{float(val):.6f}"


def _write_glb_visual_smd(out_path: Path, scene: ParsedGlbScene) -> None:
    lines: list[str] = [
        "version 1",
        "nodes",
        '0 "root" -1',
        "end",
        "skeleton",
        "time 0",
        "0 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000",
        "end",
        "triangles",
    ]
    for sub in scene.visual_submeshes:
        verts = sub.vertices_f32
        norms = sub.normals_f32
        uvs_smd = flip_uv_v_for_smd(sub.uvs_f32)
        tris = sub.indices_i32
        mat_name = sub.material_slug or "default"
        for t_idx in range(tris.shape[0]):
            lines.append(mat_name)
            for corner in range(3):
                vi = int(tris[t_idx, corner])
                vx, vy, vz = float(verts[vi, 0]), float(verts[vi, 1]), float(verts[vi, 2])
                nx, ny, nz = float(norms[vi, 0]), float(norms[vi, 1]), float(norms[vi, 2])
                u, v = float(uvs_smd[vi, 0]), float(uvs_smd[vi, 1])
                lines.append(
                    f"0 {_fmt_f(vx)} {_fmt_f(vy)} {_fmt_f(vz)} "
                    f"{_fmt_f(nx)} {_fmt_f(ny)} {_fmt_f(nz)} {_fmt_f(u)} {_fmt_f(v)}"
                )
    lines.extend(["end", ""])
    out_path.write_text("\n".join(lines), encoding="ascii")


def _write_glb_collision_smd(
    out_path: Path,
    collision: GlbCollisionValidationResult,
    *,
    phys_mat: str,
) -> None:
    assert collision.vertices_f64 is not None and collision.indices_i32 is not None
    verts = collision.vertices_f64
    tris = collision.indices_i32
    offsets = collision.hull_tri_offsets
    hull_count = max(0, len(offsets) - 1)

    lines: list[str] = [
        "version 1",
        "nodes",
        '0 "root" -1',
        "end",
        "skeleton",
        "time 0",
        "0 0.000000 0.000000 0.000000 0.000000 0.000000 0.000000",
        "end",
        "triangles",
    ]
    for h_idx in range(hull_count):
        t0, t1 = int(offsets[h_idx]), int(offsets[h_idx + 1])
        if t1 <= t0:
            continue
        hull_tris = tris[t0:t1]
        smooth_n: dict[int, list[float]] = {}
        for row in hull_tris:
            i0, i1, i2 = int(row[0]), int(row[1]), int(row[2])
            v0, v1, v2 = verts[i0], verts[i1], verts[i2]
            e1, e2 = v1 - v0, v2 - v0
            cx = float(e1[1] * e2[2] - e1[2] * e2[1])
            cy = float(e1[2] * e2[0] - e1[0] * e2[2])
            cz = float(e1[0] * e2[1] - e1[1] * e2[0])
            for vi in (i0, i1, i2):
                acc = smooth_n.get(vi)
                if acc is None:
                    smooth_n[vi] = [cx, cy, cz]
                else:
                    acc[0] += cx
                    acc[1] += cy
                    acc[2] += cz

        unit_n: dict[int, tuple[float, float, float]] = {}
        for vi, (ax, ay, az) in smooth_n.items():
            mag = math.sqrt(ax * ax + ay * ay + az * az)
            unit_n[vi] = (ax / mag, ay / mag, az / mag) if mag > 1e-12 else (0.0, 0.0, 1.0)

        for row in hull_tris:
            lines.append(phys_mat)
            for vi in (int(row[0]), int(row[1]), int(row[2])):
                vx, vy, vz = float(verts[vi, 0]), float(verts[vi, 1]), float(verts[vi, 2])
                nx, ny, nz = unit_n[vi]
                lines.append(
                    f"0 {_fmt_f(vx)} {_fmt_f(vy)} {_fmt_f(vz)} "
                    f"{_fmt_f(nx)} {_fmt_f(ny)} {_fmt_f(nz)} 0.000000 0.000000"
                )
    lines.extend(["end", ""])
    out_path.write_text("\n".join(lines), encoding="ascii")


def _write_glb_qc_file(
    out_path: Path,
    *,
    asset_id: str,
    ref_smd_name: str,
    phys_smd_name: str | None,
    surfaceprop: str,
    all_opaque: bool,
    collision: GlbCollisionValidationResult,
) -> None:
    qc_modelname = f"{MPREFAB_MODEL_NAMESPACE}/{asset_id}/{asset_id}.mdl"
    lines: list[str] = [
        f'$modelname "{qc_modelname}"',
        "$origin 0 0 0 -90",
        "$staticprop",
        f'$surfaceprop "{surfaceprop}"',
    ]
    if all_opaque:
        lines.append("$opaque")
    lines.append(f'$cdmaterials "models/{MPREFAB_MODEL_NAMESPACE}/{asset_id}/"')
    lines.append(f'$body "Body" "{ref_smd_name}"')
    lines.append(f'$sequence "idle" "{ref_smd_name}" fps 1')

    if phys_smd_name is not None and collision.solid_count > 0:
        lines.append(f'$collisionmodel "{phys_smd_name}"')
        lines.append("{")
        lines.append("    $automass")
        if collision.concave or collision.solid_count > 1:
            lines.append("    $concave")
            lines.append(f"    $maxconvexpieces {max(collision.solid_count, 1)}")
        lines.append("}")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="ascii")


# ------------------------------------------------------------------ Software Isometric Preview PNG


def render_glb_preview_png(scene: ParsedGlbScene, *, size_px: int = 256) -> bytes:
    """Render a deterministic transparent isometric ``256x256`` ``preview.png`` (pure NumPy + Pillow)."""

    px = max(64, int(size_px))
    img = Image.new("RGBA", (px, px), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    bmin = np.array(scene.bounds_min_hu, dtype=np.float64)
    bmax = np.array(scene.bounds_max_hu, dtype=np.float64)
    center = 0.5 * (bmin + bmax)
    radius = max(1.0, 0.5 * float(np.linalg.norm(bmax - bmin)))

    # Isometric 3/4 camera basis in Source Z-up coordinates.
    yaw = math.radians(38.0)
    pitch = math.radians(26.0)
    cam_fwd = np.array([-math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), -math.sin(pitch)])
    world_up = np.array([0.0, 0.0, 1.0])
    cam_right = np.cross(cam_fwd, world_up)
    cam_right /= max(1e-9, float(np.linalg.norm(cam_right)))
    cam_up = np.cross(cam_right, cam_fwd)
    light_dir = np.array([0.45, -0.55, 0.70])
    light_dir /= float(np.linalg.norm(light_dir))

    scale = (px * 0.42) / radius
    cx_px, cy_px = px * 0.5, px * 0.52

    poly_records: list[tuple[float, tuple[tuple[float, float], ...], tuple[int, int, int, int]]] = []
    max_tris_budget = 4000
    stride = max(1, scene.triangle_count // max_tris_budget)

    for sub in scene.visual_submeshes:
        mat = scene.materials[sub.material_index]
        if mat.base_color_rgba is not None:
            mean_rgba = mat.base_color_rgba.reshape(-1, 4).mean(axis=0)
            base_rgb = (
                float(mean_rgba[0]) * mat.base_color_factor[0],
                float(mean_rgba[1]) * mat.base_color_factor[1],
                float(mean_rgba[2]) * mat.base_color_factor[2],
            )
        else:
            base_rgb = (
                mat.base_color_factor[0] * 255.0,
                mat.base_color_factor[1] * 255.0,
                mat.base_color_factor[2] * 255.0,
            )
        rel_v = sub.vertices_f32.astype(np.float64) - center[None, :]
        sx = rel_v @ cam_right * scale + cx_px
        sy = -rel_v @ cam_up * scale + cy_px
        sz = rel_v @ cam_fwd

        tris = sub.indices_i32[::stride]
        for row in tris:
            i0, i1, i2 = int(row[0]), int(row[1]), int(row[2])
            v0, v1, v2 = rel_v[i0], rel_v[i1], rel_v[i2]
            fn = np.cross(v1 - v0, v2 - v0)
            fn_len = float(np.linalg.norm(fn))
            if fn_len <= 1e-9:
                continue
            fn /= fn_len
            # Backface cull in preview unless double-sided
            if not mat.double_sided and float(np.dot(fn, cam_fwd)) > 0.12:
                continue
            ndotl = max(0.0, float(np.dot(fn, light_dir)))
            shade = 0.34 + 0.66 * ndotl
            rgb = (
                max(0, min(255, int(round(base_rgb[0] * shade)))),
                max(0, min(255, int(round(base_rgb[1] * shade)))),
                max(0, min(255, int(round(base_rgb[2] * shade)))),
                255,
            )
            depth = float((sz[i0] + sz[i1] + sz[i2]) / 3.0)
            poly = ((float(sx[i0]), float(sy[i0])), (float(sx[i1]), float(sy[i1])), (float(sx[i2]), float(sy[i2])))
            poly_records.append((depth, poly, rgb))

    # Draw far-to-near (larger depth along cam_fwd = farther from camera).
    poly_records.sort(key=lambda rec: rec[0], reverse=True)
    for _depth, poly, rgba in poly_records:
        draw.polygon(poly, fill=rgba)

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False, compress_level=6)
    return buf.getvalue()


# ------------------------------------------------------------------ Isolated StudioMDL Execution


def _run_glb_studiomdl_isolated(
    *,
    asset_id: str,
    scene: ParsedGlbScene,
    collision: GlbCollisionValidationResult,
    surfaceprop: str,
    all_opaque: bool,
    studiomdl_path: Path,
    host_platform: str,
    configured_launcher: tuple[str, ...] | None,
    wine_executable: str | Path | None,
    timeout_seconds: float,
) -> dict[str, bytes]:
    """Compile visual/collision SMD + QC in a throwaway ``-game`` folder (0 writes to ``empires/``)."""

    resolution = resolve_source_tool_launcher(
        studiomdl_path,
        host_platform=host_platform,
        configured_launcher=configured_launcher,
        wine_executable=wine_executable,
        tool_name="StudioMDL",
    )
    if not resolution.available:
        raise GlbCompileError(
            f"StudioMDL launcher unavailable: {resolution.diagnostic_message or resolution.display_text}",
            code="GLB_STUDIOMDL_UNAVAILABLE",
        )
    use_wine = resolution.mode is VBSPLaunchMode.WINE

    with tempfile.TemporaryDirectory(prefix="mapire_glb_compile_") as tmp_str:
        tmp_dir = Path(tmp_str)
        stage_game = tmp_dir / "game"
        stage_src = tmp_dir / "src"
        out_model_dir = stage_game / "models" / MPREFAB_MODEL_NAMESPACE / asset_id
        stage_src.mkdir(parents=True, exist_ok=True)
        out_model_dir.mkdir(parents=True, exist_ok=True)
        (stage_game / "gameinfo.txt").write_text(_minimal_studiomdl_gameinfo(), encoding="utf-8", newline="\n")

        ref_name = f"{asset_id}_ref.smd"
        phys_name = f"{asset_id}_phys.smd" if collision.solid_count > 0 else None
        qc_path = stage_src / f"{asset_id}.qc"

        _write_glb_visual_smd(stage_src / ref_name, scene)
        if phys_name is not None:
            phys_mat = scene.visual_submeshes[0].material_slug if scene.visual_submeshes else "default"
            _write_glb_collision_smd(stage_src / phys_name, collision, phys_mat=phys_mat)
        _write_glb_qc_file(
            qc_path,
            asset_id=asset_id,
            ref_smd_name=ref_name,
            phys_smd_name=phys_name,
            surfaceprop=surfaceprop,
            all_opaque=all_opaque,
            collision=collision,
        )

        argv: list[str] = [*resolution.launcher, str(studiomdl_path), "-nop4"]
        if collision.solid_count > 20:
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
            raise GlbCompileError(
                f"studiomdl timed out after {timeout_seconds:.0f}s compiling {asset_id}",
                code="GLB_STUDIOMDL_TIMEOUT",
            ) from exc
        except OSError as exc:
            raise GlbCompileError(f"Failed to invoke studiomdl: {exc}", code="GLB_STUDIOMDL_ERROR") from exc

        log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
        if proc.returncode != 0:
            tail = "\n".join(log_text.strip().splitlines()[-12:])
            raise GlbCompileError(
                f"studiomdl exited with code {proc.returncode} for {asset_id}:\n{tail}",
                code="GLB_STUDIOMDL_FAILED",
            )

        compiled: dict[str, bytes] = {}
        model_stem_posix = f"models/{MPREFAB_MODEL_NAMESPACE}/{asset_id}/{asset_id}"
        for suffix in MDL_COMPANION_SUFFIXES:
            disk_file = out_model_dir / f"{asset_id}{suffix}"
            if disk_file.is_file():
                compiled[model_stem_posix + suffix] = disk_file.read_bytes()
        return compiled


# ------------------------------------------------------------------ Public Inspection & Compile Entrypoints


def inspect_glb_for_import(
    glb_source: str | Path | bytes,
    *,
    asset_id: str | None = None,
    scale_preset: str | float | int = DEFAULT_GLB_SCALE_PRESET,
    collision_mode: str = "auto",
) -> GlbInspectionReport:
    """Parse a ``.glb`` and execute the 3-way collision validator without invoking ``studiomdl.exe``."""

    scene = load_glb_scene(glb_source, scale_preset=scale_preset)
    raw_name = asset_id if asset_id else (scene.source_path.stem if scene.source_path else "glb_asset")
    resolved_id = derive_glb_asset_id(raw_name)
    model_path = validate_glb_model_path_budget(resolved_id)
    vis_v, vis_i = scene.merged_visual_mesh_f64()

    col_res: GlbCollisionValidationResult | None = None
    err_code = ""
    err_msg = ""
    issues: tuple[dict[str, Any], ...] = ()
    try:
        col_res = validate_glb_collision(
            vis_v,
            vis_i,
            scene.collision_hulls,
            collision_mode=collision_mode,
        )
    except Exception as exc:
        err_code = str(getattr(exc, "code", "GLB_COLLISION_INVALID"))
        err_msg = str(exc)
        raw_issues = getattr(exc, "issues", ())
        issues = tuple(iss.to_dict() for iss in raw_issues)

    bmin, bmax = scene.bounds_min_hu, scene.bounds_max_hu
    size = (bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])
    return GlbInspectionReport(
        source_path=scene.source_path,
        source_sha256=scene.source_sha256,
        suggested_asset_id=resolved_id,
        model_path=model_path,
        scale_mode=scene.scale_mode,
        hu_per_meter=scene.hu_per_meter,
        bounds_min_hu=bmin,
        bounds_max_hu=bmax,
        size_hu=size,
        triangle_count=scene.triangle_count,
        vertex_count=scene.vertex_count,
        material_names=tuple(m.slug for m in scene.materials),
        explicit_hull_names=tuple(h.node_name for h in scene.collision_hulls),
        vis_blocker_count=len(scene.vis_blockers),
        zone_count=len(scene.zones),
        collision=col_res,
        collision_error_code=err_code,
        collision_error_message=err_msg,
        collision_issues=issues,
    )


def _try_cache_hit_bundle(
    target_path: Path,
    *,
    expected_cache_key: str,
    collision: GlbCollisionValidationResult,
    asset_id: str,
    source_path: Path | None,
    source_sha256: str,
    t0: float,
) -> GlbCompileResult | None:
    if not target_path.is_file():
        return None
    try:
        loaded = load_mprefab_bundle(target_path)
    except MprefabBundleError:
        return None
    src = loaded.manifest.get("source") if isinstance(loaded.manifest.get("source"), Mapping) else {}
    if str(src.get("compile_cache_key") or "") != expected_cache_key:
        return None
    if loaded.asset_id != asset_id:
        return None
    return GlbCompileResult(
        asset_id=asset_id,
        bundle_path=loaded.bundle_path,
        model_path=loaded.definition.model_path,
        source_path=source_path,
        source_sha256=source_sha256,
        cache_key=expected_cache_key,
        cache_hit=True,
        compile_duration_seconds=monotonic() - t0,
        collision=collision,
        bundle=loaded,
        material_count=len(loaded.definition.materials),
        invalidated_scale_entries=0,
    )


def _write_deterministic_mprefab_zip(
    out_path: Path,
    manifest: Mapping[str, Any],
    game_files: Mapping[str, bytes],
    preview_png: bytes | None,
) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        entries: list[tuple[str, bytes]] = []
        for rel_posix, payload in sorted(game_files.items()):
            entries.append((f"game/{rel_posix}", bytes(payload)))
        entries.append(("manifest.json", (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")))
        if preview_png is not None:
            entries.append(("preview.png", preview_png))
        for name, payload in sorted(entries, key=lambda kv: kv[0]):
            zi = zipfile.ZipInfo(filename=name, date_time=_FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, payload)
    atomic_write_bytes(out_path, buf.getvalue())


def compile_glb_to_mprefab(
    glb_source: str | Path | bytes,
    *,
    asset_id: str | None = None,
    output_path: str | Path | None = None,
    cache_root: str | Path | None = None,
    scale_preset: str | float | int = DEFAULT_GLB_SCALE_PRESET,
    collision_mode: str = "auto",
    kind: str = "auto",
    surfaceprop: str = "concrete",
    max_texture_px: int = DEFAULT_MAX_TEXTURE_PX,
    no_preview: bool = False,
    force_rebuild: bool = False,
    game_dir: str | Path | None = None,
    compiler_executable: str | Path | None = None,
    studiomdl_executable: str | Path | None = None,
    wine_executable: str | Path | None = None,
    configured_launcher: tuple[str, ...] | None = None,
    host_platform: str | None = None,
    timeout_seconds: float = 120.0,
    compile_runner: Callable[[str, ParsedGlbScene, GlbCollisionValidationResult, Sequence[CompiledSourceMaterial]], dict[str, bytes]] | None = None,
) -> GlbCompileResult:
    """Compile a ``.glb`` directly into a canonical Schema v1 ``.mprefab`` archive with SHA-256 caching."""

    t0 = monotonic()
    scene = load_glb_scene(glb_source, scale_preset=scale_preset)
    raw_name = asset_id if asset_id else (scene.source_path.stem if scene.source_path else "glb_asset")
    resolved_id = derive_glb_asset_id(raw_name)
    model_path = validate_glb_model_path_budget(resolved_id)
    model_stem = model_path[:-4]

    clean_surfaceprop = str(surfaceprop or "concrete").strip().lower() or "concrete"
    clean_col_mode = normalize_collision_mode(collision_mode)

    # 1) Mandatory 3-way collision validator BEFORE StudioMDL (0 silent shrinkwrap).
    vis_v, vis_i = scene.merged_visual_mesh_f64()
    collision = validate_glb_collision(
        vis_v,
        vis_i,
        scene.collision_hulls,
        collision_mode=clean_col_mode,
    )

    bmin_s, bmax_s = scene.bounds_min_hu, scene.bounds_max_hu
    size_s = (bmax_s[0] - bmin_s[0], bmax_s[1] - bmin_s[1], bmax_s[2] - bmin_s[2])
    resolved_kind = str(kind or "auto").strip().lower()
    if resolved_kind == "auto":
        resolved_kind = "prefab" if (max(size_s) >= 160.0 or scene.vis_blockers or scene.zones) else "prop"
    if resolved_kind not in ("prop", "prefab"):
        raise GlbCompileError(f"Invalid kind {kind!r}; expected 'auto', 'prop', or 'prefab'.")

    cache_key = compute_glb_compile_cache_key(
        source_sha256=scene.source_sha256,
        asset_id=resolved_id,
        scale_mode=scene.scale_mode,
        hu_per_meter=scene.hu_per_meter,
        collision_mode=clean_col_mode,
        surfaceprop=clean_surfaceprop,
        max_texture_px=int(max_texture_px),
        kind=resolved_kind,
    )
    out_bundle = (
        Path(output_path).resolve()
        if output_path is not None
        else (default_glb_bundle_cache_root(cache_root) / f"{resolved_id}.mprefab").resolve()
    )

    if not force_rebuild:
        cached = _try_cache_hit_bundle(
            out_bundle,
            expected_cache_key=cache_key,
            collision=collision,
            asset_id=resolved_id,
            source_path=scene.source_path,
            source_sha256=scene.source_sha256,
            t0=t0,
        )
        if cached is not None:
            return cached

    # 2) Convert glTF PBR materials to DX9 VertexLitGeneric VTF/VMT.
    compiled_mats: list[CompiledSourceMaterial] = [
        convert_glb_material_to_source(
            mat,
            asset_id=resolved_id,
            surfaceprop=clean_surfaceprop,
            max_texture_px=int(max_texture_px),
        )
        for mat in scene.materials
    ]
    all_opaque = all(m.is_opaque for m in compiled_mats)

    # 3) Compile StudioMDL binaries in an isolated temp -game dir (or injectable mock runner).
    if compile_runner is not None:
        compiled_model_files = dict(compile_runner(resolved_id, scene, collision, compiled_mats))
    else:
        sm_path = find_studiomdl_executable(
            game_dir=game_dir,
            compiler_executable=compiler_executable,
            explicit_studiomdl=studiomdl_executable,
        )
        if sm_path is None:
            raise GlbCompileError(
                "studiomdl.exe not found (configure Empires game_dir/bin or set MAPIRE_STUDIOMDL_EXE)",
                code="GLB_STUDIOMDL_NOT_FOUND",
            )
        compiled_model_files = _run_glb_studiomdl_isolated(
            asset_id=resolved_id,
            scene=scene,
            collision=collision,
            surfaceprop=clean_surfaceprop,
            all_opaque=all_opaque,
            studiomdl_path=sm_path,
            host_platform=host_platform or current_host_platform(),
            configured_launcher=configured_launcher,
            wine_executable=wine_executable,
            timeout_seconds=timeout_seconds,
        )

    checksum, bmin_mdl, bmax_mdl, actual_hulls = _verify_compiled_model_binaries(
        compiled_model_files,
        model_stem_posix=model_stem,
        expect_collision=(collision.solid_count > 0),
        expected_hull_count=collision.solid_count,
    )
    mdl_bytes = compiled_model_files[model_stem + ".mdl"]
    mdl_version = struct.unpack_from("<i", mdl_bytes, 4)[0]

    # 4) Merge all game/ payloads (materials + compiled model binaries).
    game_files: dict[str, bytes] = {}
    for cm in compiled_mats:
        game_files.update(cm.files)
    game_files.update(compiled_model_files)
    pak_files = sorted(game_files)
    mat_vmt_paths = sorted(cm.vmt_relpath for cm in compiled_mats)

    # 5) Render deterministic transparent preview.png.
    preview_png = None if no_preview else render_glb_preview_png(scene, size_px=256)

    sx = bmax_mdl[0] - bmin_mdl[0]
    sy = bmax_mdl[1] - bmin_mdl[1]
    sz = bmax_mdl[2] - bmin_mdl[2]
    manifest: dict[str, Any] = {
        "schema_version": MPREFAB_SCHEMA_VERSION,
        "asset_id": resolved_id,
        "kind": resolved_kind,
        "scale": {
            "mode": scene.scale_mode,
            "hu_per_blender_unit": round(float(scene.hu_per_meter), 7),
        },
        "bounds_hu": {
            "min": [round(float(v), 4) for v in bmin_mdl],
            "max": [round(float(v), 4) for v in bmax_mdl],
            "size": [round(float(v), 4) for v in (sx, sy, sz)],
        },
        "size_comparison": {
            "soldier_height_hu": PLAYER_HEIGHT_HU,
            "soldier_width_hu": 32.0,
            "height_in_soldiers": round(sz / PLAYER_HEIGHT_HU, 2),
            "tank_height_hu": TANK_HEIGHT_HU,
            "tank_footprint_hu": [TANK_WIDTH_HU, TANK_LENGTH_HU],
            "height_in_tanks": round(sz / TANK_HEIGHT_HU, 2),
            "footprint_vs_tank": {
                "width_ratio": round(sx / TANK_WIDTH_HU, 2),
                "depth_ratio": round(sy / TANK_LENGTH_HU, 2),
            },
        },
        "ground_origin_hu": [0.0, 0.0, 0.0],
        "model_path": model_path,
        "surfaceprop": clean_surfaceprop,
        "geometry": {
            "triangle_count": int(scene.triangle_count),
            "lod0_vertices": int(scene.vertex_count),
            "material_count": len(mat_vmt_paths),
            "mdl_version": int(mdl_version),
            "mdl_checksum": int(checksum),
        },
        "collision": {
            "mode": collision.resolved_mode,
            "requested_mode": collision.requested_mode,
            "solid_count": int(actual_hulls if collision.solid_count > 0 else 0),
            "auto_generated": bool(collision.auto_generated),
            "phy_concave_flag": bool(collision.concave or actual_hulls > 1),
            "surfaceprop": clean_surfaceprop,
            "hull_names": list(collision.hull_names),
            "hull_bounds_hu": [
                [[round(float(v), 4) for v in mn], [round(float(v), 4) for v in mx]]
                for mn, mx in collision.hull_bounds_hu
            ],
            "warnings": [w.to_dict() for w in collision.warnings],
        },
        "source": {
            "format": "glb",
            "path": str(scene.source_path) if scene.source_path else "",
            "sha256": scene.source_sha256,
            "compile_cache_key": cache_key,
            "recipe_version": GLB_COMPILE_RECIPE_VERSION,
        },
        "materials": mat_vmt_paths,
        "pak_files": pak_files,
        "vis_blockers": [vb.to_dict() for vb in scene.vis_blockers],
        "zones": [z.to_dict() for z in scene.zones],
        **({"preview": "preview.png"} if preview_png is not None else {}),
    }

    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    _write_deterministic_mprefab_zip(out_bundle, manifest, game_files, preview_png)

    # Invalidate any stale Stage-A scaled bake status entries tied to this bundle path!
    invalidated = get_mprefab_bake_status_registry().invalidate_bundle(out_bundle)
    loaded = load_mprefab_bundle(out_bundle)

    return GlbCompileResult(
        asset_id=resolved_id,
        bundle_path=loaded.bundle_path,
        model_path=loaded.definition.model_path,
        source_path=scene.source_path,
        source_sha256=scene.source_sha256,
        cache_key=cache_key,
        cache_hit=False,
        compile_duration_seconds=monotonic() - t0,
        collision=collision,
        bundle=loaded,
        material_count=len(mat_vmt_paths),
        invalidated_scale_entries=invalidated,
    )


__all__ = [
    "GLB_BUNDLES_CACHE_SUBDIR",
    "GLB_COMPILE_RECIPE_VERSION",
    "GlbCompileError",
    "GlbCompileResult",
    "GlbInspectionReport",
    "GlbParseError",
    "compile_glb_to_mprefab",
    "compute_glb_compile_cache_key",
    "default_glb_bundle_cache_root",
    "inspect_glb_for_import",
    "render_glb_preview_png",
]
