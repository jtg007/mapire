"""Qt-free compile-time staging for loaded VMF and decompiled BSP scenes.

Keeps :mod:`source.export_and_compile_service` concise while guaranteeing that
compiled VMF/BSP maps preserve:
1. Loose map assets (``<map>_assets/``) AND companion ``.bsp`` pakfile custom
   assets mounted read-only for VBSP/VVIS/VRAD and BSP packing.
2. Offline HDR/LDR fallback cubemap fog-color extraction so freshly compiled
   maps with ``env_cubemap`` / reflective water never show missing-cubemap
   checkerboards.
3. Empires minimap overview assets (``materials/maps/<map>.vtf/.vmt``,
   ``materials/vgui/maps/<map>.vtf/.vmt``, ``resource/maps/<map>.txt``) ready
   for both BSP packing and client deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from core.atomic_io import atomic_write_text
from core.scene.vmf_backend import VmfOverlaySceneBackend
from core.scene.vmf_empires_params import (
    VmfEmpiresOverviewSpec,
    compute_auto_overview_bounds,
    read_vmf_empires_overview,
)

from ..map_config import sanitize_map_name
from ..minimap_overview import (
    OVERVIEW_PADDING_RGB,
    OVERVIEW_SIZE_PX,
    overview_vmt_text,
    write_vtf_72,
)
from .asset_bounds import _discover_companion_bsp, _discover_map_asset_dirs
from .bsp_lumps import extract_custom_bsp_pakfile_assets
from .minimap_bridge import _vgui_overview_vmt_text, _world_to_minimap_px, format_vmf_overview_txt

DEFAULT_VMF_CUBEMAP_FOG_COLOR = "140 160 185"
# VMF entities always list keyvalues before nested sub-blocks (solid/connections/editor { ... }).
_ENTITY_BLOCK_RE = re.compile(r"\bentity\s*\{([^{}]*)", re.IGNORECASE)
_KV_RE = re.compile(r'"([^"]+)"\s+"([^"]*)"')
_RGB_3INT_RE = re.compile(r"^\s*(\d{1,3})\s+(\d{1,3})\s+(\d{1,3})\b")
_SEARCH_PATH_TOKEN_RE = re.compile(r"\|(gameinfo_path|all_source_engine_paths)\|", re.IGNORECASE)


@dataclass(frozen=True)
class VmfMinimapCompileSnapshot:
    """Immutable, thread-safe snapshot for off-main-thread VMF/BSP minimap generation during compile."""

    overview: VmfEmpiresOverviewSpec
    bounds_min_x: float
    bounds_max_x: float
    bounds_min_y: float
    bounds_max_y: float
    heights: np.ndarray | None = None
    water_rects: tuple[tuple[float, float, float, float, float], ...] = ()
    routes: tuple[tuple[float, tuple[tuple[float, float], ...]], ...] = ()
    rendered_rgb: np.ndarray | None = None


def capture_vmf_minimap_snapshot(
    backend: VmfOverlaySceneBackend,
    *,
    rendered_rgb: np.ndarray | None = None,
) -> VmfMinimapCompileSnapshot:
    """Capture an immutable minimap snapshot from *backend* safe to pass across worker threads."""

    overview = read_vmf_empires_overview(backend)
    b = backend.surface.bounds
    auto_ov = compute_auto_overview_bounds(b)
    # Only use a pre-rendered GUI minimap bitmap when overview bounds match the widget's auto square bounds.
    use_rgb: np.ndarray | None = None
    if rendered_rgb is not None:
        bounds_aligned = (
            abs(overview.min_bounds_x - auto_ov.min_bounds_x) <= 2.0
            and abs(overview.max_bounds_x - auto_ov.max_bounds_x) <= 2.0
            and abs(overview.min_bounds_y - auto_ov.min_bounds_y) <= 2.0
            and abs(overview.max_bounds_y - auto_ov.max_bounds_y) <= 2.0
        )
        if bounds_aligned:
            arr = np.ascontiguousarray(rendered_rgb, dtype=np.uint8)
            if arr.ndim == 3 and arr.shape[2] == 3 and arr.shape[0] >= 2 and arr.shape[1] >= 2:
                use_rgb = arr.copy()

    heights: np.ndarray | None = None
    if use_rgb is None:
        raw_vals = np.asarray(backend.surface.primary_heightfield.values, dtype=np.float32)
        if raw_vals.size:
            heights = np.ascontiguousarray(raw_vals.copy())

    water_rects = tuple(
        (
            float(v.bounds_min[0]),
            float(v.bounds_min[1]),
            float(v.bounds_max[0]),
            float(v.bounds_max[1]),
            float(v.bounds_max[2]),
        )
        for v in backend.inspection_volumes()
        if v.category == "water"
    )
    routes = tuple(
        (float(r.width_hu), tuple((float(px), float(py)) for px, py in r.points))
        for r in backend.overlay.routes
        if len(r.points) >= 2
    )
    return VmfMinimapCompileSnapshot(
        overview=overview,
        bounds_min_x=float(b.min_x),
        bounds_max_x=float(b.max_x),
        bounds_min_y=float(b.min_y),
        bounds_max_y=float(b.max_y),
        heights=heights,
        water_rects=water_rects,
        routes=routes,
        rendered_rgb=use_rgb,
    )


def _apply_depth_clipped_water(
    rgb: np.ndarray,
    heights_north: np.ndarray,
    bounds_min_x: float,
    bounds_max_x: float,
    bounds_min_y: float,
    bounds_max_y: float,
    water_rects: Sequence[tuple[float, float, float, float, float]],
) -> np.ndarray:
    """Tint only submerged terrain cells inside each water brush XY footprint (never dry cliffs)."""

    if not water_rects or heights_north.ndim != 2 or heights_north.size == 0:
        return rgb
    rows, cols = heights_north.shape
    dx = max(1.0, float(bounds_max_x - bounds_min_x))
    dy = max(1.0, float(bounds_max_y - bounds_min_y))
    surface_z = np.full((rows, cols), -np.inf, dtype=np.float32)
    for wx_min, wy_min, wx_max, wy_max, wz_max in water_rects:
        c0 = max(0, int(np.floor(((float(wx_min) - bounds_min_x) / dx) * cols)))
        c1 = min(cols, int(np.ceil(((float(wx_max) - bounds_min_x) / dx) * cols)))
        r0 = max(0, int(np.floor(((bounds_max_y - float(wy_max)) / dy) * rows)))
        r1 = min(rows, int(np.ceil(((bounds_max_y - float(wy_min)) / dy) * rows)))
        if r1 > r0 and c1 > c0:
            np.maximum(surface_z[r0:r1, c0:c1], float(wz_max), out=surface_z[r0:r1, c0:c1])
    depth = np.where(np.isfinite(surface_z), surface_z - heights_north, -1.0)
    submerged = depth > 0.0
    if not np.any(submerged):
        return rgb
    out = rgb.astype(np.float32, copy=True)
    d_norm = np.clip(depth / 240.0, 0.0, 1.0).astype(np.float32)
    shallow = np.array([58.0, 128.0, 164.0], dtype=np.float32)
    deep = np.array([22.0, 56.0, 96.0], dtype=np.float32)
    water = shallow * (1.0 - d_norm[..., None]) + deep * d_norm[..., None]
    out[submerged] = out[submerged] * 0.16 + water[submerged] * 0.84
    edge = np.zeros_like(submerged)
    edge[:, :-1] |= submerged[:, :-1] != submerged[:, 1:]
    edge[:-1, :] |= submerged[:-1, :] != submerged[1:, :]
    out[edge] = out[edge] * 0.35 + np.array([172.0, 224.0, 238.0], dtype=np.float32) * 0.65
    return np.ascontiguousarray(np.clip(out, 0.0, 255.0).astype(np.uint8))


def _render_minimap_from_snapshot(snapshot: VmfMinimapCompileSnapshot, *, size_px: int = OVERVIEW_SIZE_PX) -> Image.Image:
    if snapshot.rendered_rgb is not None:
        img = Image.fromarray(snapshot.rendered_rgb, mode="RGB")
        if img.size != (size_px, size_px):
            img = img.resize((size_px, size_px), Image.LANCZOS)
        return img

    ov = snapshot.overview
    canvas = Image.new("RGB", (size_px, size_px), OVERVIEW_PADDING_RGB)
    if snapshot.heights is not None and snapshot.heights.ndim == 2 and snapshot.heights.size:
        vals = snapshot.heights
        h_rows, h_cols = vals.shape
        z_min = float(np.nanmin(vals))
        z_max = float(np.nanmax(vals))
        z_norm = np.clip((vals - z_min) / max(1.0, z_max - z_min), 0.0, 1.0)
        span_x = max(1.0, snapshot.bounds_max_x - snapshot.bounds_min_x)
        span_y = max(1.0, snapshot.bounds_max_y - snapshot.bounds_min_y)
        cell_x = max(1.0, span_x / max(1, h_cols - 1))
        cell_y = max(1.0, span_y / max(1, h_rows - 1))
        gy, gx = np.gradient(vals, cell_y, cell_x)
        z_norm_n = np.flipud(z_norm)
        gx_n = np.flipud(gx)
        gy_n = np.flipud(gy)
        nx, ny, nz = -gx_n, -gy_n, np.ones_like(gx_n, dtype=np.float32)
        inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
        nx *= inv_len
        ny *= inv_len
        nz *= inv_len
        sun = np.array([-0.55, 0.45, 0.70], dtype=np.float32)
        sun /= float(np.linalg.norm(sun))
        shade = np.clip(0.45 + 0.65 * np.clip(nx * sun[0] + ny * sun[1] + nz * sun[2], 0.0, 1.0), 0.35, 1.12)
        slope_mask = np.clip(1.0 - nz, 0.0, 1.0)
        r = (92.0 + 52.0 * z_norm_n) * (1.0 - 0.55 * slope_mask) + 112.0 * (0.55 * slope_mask)
        g = (114.0 + 30.0 * z_norm_n) * (1.0 - 0.55 * slope_mask) + 108.0 * (0.55 * slope_mask)
        b = (74.0 + 34.0 * z_norm_n) * (1.0 - 0.55 * slope_mask) + 102.0 * (0.55 * slope_mask)
        rgb = np.clip(np.stack([r * shade, g * shade, b * shade], axis=-1), 0.0, 255.0).astype(np.uint8)
        rgb = _apply_depth_clipped_water(
            rgb,
            np.flipud(vals),
            snapshot.bounds_min_x,
            snapshot.bounds_max_x,
            snapshot.bounds_min_y,
            snapshot.bounds_max_y,
            snapshot.water_rects,
        )
        hf_img = Image.fromarray(rgb, mode="RGB")
        x0_px, y0_px = _world_to_minimap_px(snapshot.bounds_min_x, snapshot.bounds_max_y, ov, size_px)
        x1_px, y1_px = _world_to_minimap_px(snapshot.bounds_max_x, snapshot.bounds_min_y, ov, size_px)
        left, top = int(round(min(x0_px, x1_px))), int(round(min(y0_px, y1_px)))
        right, bottom = int(round(max(x0_px, x1_px))), int(round(max(y0_px, y1_px)))
        canvas.paste(hf_img.resize((max(2, right - left), max(2, bottom - top)), Image.LANCZOS), (left, top))

    if snapshot.routes:
        draw = ImageDraw.Draw(canvas, "RGBA")
        px_per_hu = float(size_px) / max(1.0, ov.span_x_hu)
        for width_hu, pts_world in snapshot.routes:
            pts = [_world_to_minimap_px(px, py, ov, size_px) for px, py in pts_world]
            draw.line(pts, fill=(178, 158, 124, 215), width=max(2, int(round(width_hu * px_per_hu))), joint="curve")
    return canvas


def stage_vmf_compile_minimap(
    staging_dir: Path,
    clean_map_name: str,
    snapshot: VmfMinimapCompileSnapshot | None,
) -> tuple[Path, Path, Path] | None:
    """Write ``materials/maps/``, ``materials/vgui/maps/``, and ``resource/maps/`` minimap files into *staging_dir*."""

    if snapshot is None:
        return None
    clean = sanitize_map_name(clean_map_name)
    image = _render_minimap_from_snapshot(snapshot, size_px=OVERVIEW_SIZE_PX)
    overview_txt = format_vmf_overview_txt(clean, snapshot.overview)

    write_vtf_72(image, staging_dir / "materials" / "vgui" / "maps" / f"{clean}.vtf")
    atomic_write_text(
        staging_dir / "materials" / "vgui" / "maps" / f"{clean}.vmt",
        _vgui_overview_vmt_text(clean),
        encoding="utf-8",
        newline="\n",
    )
    maps_vtf = write_vtf_72(image, staging_dir / "materials" / "maps" / f"{clean}.vtf")
    maps_vmt = atomic_write_text(
        staging_dir / "materials" / "maps" / f"{clean}.vmt",
        overview_vmt_text(clean) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    txt_path = atomic_write_text(
        staging_dir / "resource" / "maps" / f"{clean}.txt",
        overview_txt,
        encoding="utf-8",
        newline="\n",
    )
    return maps_vtf, maps_vmt, txt_path


def discover_and_stage_vmf_custom_asset_dirs(
    source_vmf_path: Path,
    game_dir: Path,
    staging_dir: Path,
) -> tuple[Path, ...]:
    """Collect loose map asset dirs and read-only extracted companion BSP pakfile assets for compile."""

    dirs: list[Path] = []
    for cand in _discover_map_asset_dirs(source_vmf_path):
        if cand not in dirs:
            dirs.append(cand)

    companion_bsp = _discover_companion_bsp(source_vmf_path, game_dir)
    if companion_bsp is not None and companion_bsp.is_file():
        bsp_assets_dir = staging_dir / "_bsp_pak_assets"
        try:
            extracted = extract_custom_bsp_pakfile_assets(companion_bsp, bsp_assets_dir)
        except (OSError, ValueError):
            extracted = 0
        if extracted > 0 and bsp_assets_dir.is_dir() and bsp_assets_dir not in dirs:
            dirs.append(bsp_assets_dir)
    return tuple(dirs)


def extract_vmf_cubemap_fog_color(vmf_path: Path) -> str:
    """Return a neutral RGB string from ``env_fog_controller`` (or fallback) for offline cubemap seeding."""

    try:
        text = vmf_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return DEFAULT_VMF_CUBEMAP_FOG_COLOR

    fog_fallback: str | None = None
    ambient_fallback: str | None = None
    for match in _ENTITY_BLOCK_RE.finditer(text):
        kvs = {k.lower(): v.strip() for k, v in _KV_RE.findall(match.group(1))}
        cls_l = kvs.get("classname", "").lower()
        if cls_l == "env_fog_controller":
            raw = kvs.get("fogcolor", "")
            m = _RGB_3INT_RE.match(raw)
            if m:
                r, g, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
                # Avoid pure pitch-black fogcolor producing black water/chrome reflections.
                if r + g + b >= 30:
                    return f"{min(255, r)} {min(255, g)} {min(255, b)}"
                fog_fallback = "64 78 96"
        elif cls_l == "light_environment" and ambient_fallback is None:
            raw = kvs.get("_ambient", "")
            m = _RGB_3INT_RE.match(raw)
            if m:
                r, g, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
                if r + g + b >= 24:
                    ambient_fallback = f"{min(255, r)} {min(255, g)} {min(255, b)}"
    return ambient_fallback or fog_fallback or DEFAULT_VMF_CUBEMAP_FOG_COLOR


def _format_compile_search_path(path: Path, *, windows_style: bool) -> str:
    resolved = path.resolve()
    if not windows_style:
        return resolved.as_posix()
    text = str(resolved)
    if sys.platform == "win32":
        return text.replace("/", "\\")
    return "Z:" + text.replace("/", "\\")


def stage_isolated_vmf_compile_game_dir(
    real_game_dir: Path,
    staging_dir: Path,
    extra_search_dirs: Sequence[Path],
    *,
    uses_wine: bool = False,
) -> Path:
    """Create a temp ``gameinfo.txt`` mounting *extra_search_dirs* ahead of *real_game_dir* (0 writes to game_dir)."""

    valid_extras: list[Path] = []
    seen_dirs: set[Path] = set()
    for raw_dir in extra_search_dirs:
        p = Path(raw_dir).resolve()
        if p.is_dir() and p not in seen_dirs:
            seen_dirs.add(p)
            valid_extras.append(p)
    if not valid_extras:
        return Path(real_game_dir)

    real_dir = Path(real_game_dir).resolve()
    isolated_dir = (Path(staging_dir) / "_vmf_compile_game").resolve()
    if isolated_dir == real_dir or real_dir in isolated_dir.parents:
        return Path(real_game_dir)
    isolated_dir.mkdir(parents=True, exist_ok=True)

    windows_style = bool(uses_wine or sys.platform == "win32")
    real_game_str = _format_compile_search_path(real_dir, windows_style=windows_style)
    engine_root_str = _format_compile_search_path(real_dir.parent, windows_style=windows_style)
    sep = "\\" if windows_style else "/"

    extra_lines: list[str] = []
    seen_extra: set[str] = set()
    for p in valid_extras:
        formatted = _format_compile_search_path(p, windows_style=windows_style)
        if formatted.lower() not in seen_extra:
            seen_extra.add(formatted.lower())
            extra_lines.append(f'\t\t\tgame\t"{formatted}"')

    orig_gameinfo = real_dir / "gameinfo.txt"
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

    gameinfo_text = "\n".join(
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
    atomic_write_text(isolated_dir / "gameinfo.txt", gameinfo_text, encoding="utf-8", newline="\n")
    return isolated_dir


def deduplicate_paths(paths: Sequence[Path]) -> tuple[Path, ...]:
    out: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        rp = Path(p)
        if rp not in seen:
            seen.add(rp)
            out.append(rp)
    return tuple(out)


__all__ = [
    "DEFAULT_VMF_CUBEMAP_FOG_COLOR",
    "VmfMinimapCompileSnapshot",
    "capture_vmf_minimap_snapshot",
    "deduplicate_paths",
    "discover_and_stage_vmf_custom_asset_dirs",
    "extract_vmf_cubemap_fog_color",
    "stage_isolated_vmf_compile_game_dir",
    "stage_vmf_compile_minimap",
]
