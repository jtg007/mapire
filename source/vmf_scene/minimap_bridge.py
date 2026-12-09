"""Headless Empires minimap VTF + overview descriptor + map-config exporter for loaded VMF scenes (VMF 4a).

Zero Qt or OpenGL imports — executes safely off the Qt main thread inside
:class:`ui.vmf_io_worker.VmfSceneIoWorker` via :class:`source.vmf_scene_io_service.VmfSceneIoService`.

Writes atomically:
- ``materials/vgui/maps/<map>.vtf`` (+ ``.vmt``)
- ``materials/maps/<map>.vtf`` (+ ``.vmt`` — canonical Empires in-game minimap path)
- ``resource/maps/<map>.txt`` (square north-up world bounds aligned 1:1 with the rendered image)
- ``cfg/maps/<map>.cfg`` (Empires server map configuration)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

from core.atomic_io import atomic_write_text
from core.scene.vmf_backend import VmfOverlaySceneBackend
from core.scene.vmf_empires_params import (
    VmfEmpiresOverviewSpec,
    VmfEmpiresParams,
    build_vmf_map_config_text,
    read_vmf_empires_overview,
    read_vmf_empires_params,
)

from ..map_config import sanitize_map_name, write_map_config
from ..minimap_overview import (
    OVERVIEW_PADDING_RGB,
    OVERVIEW_SIZE_PX,
    overview_root_for_vmf,
    overview_sector_size_px,
    overview_vmt_text,
    write_vtf_72,
)


@dataclass(frozen=True)
class VmfMinimapConfigExportRequest:
    """Immutable request to export minimap VTF/VMT, overview ``.txt``, and ``cfg/maps/<map>.cfg``."""

    backend: VmfOverlaySceneBackend
    map_name: str = ""
    output_root: Path | None = None
    game_dir: Path | None = None
    also_deploy_to_game_dir: bool = False
    params: VmfEmpiresParams | None = None
    overview: VmfEmpiresOverviewSpec | None = None
    map_config_text: str | None = None
    nf_description: str = "Edited with Mapire VMF Editor."
    imp_description: str = "Edited with Mapire VMF Editor."

    def __post_init__(self) -> None:
        if self.output_root is not None:
            object.__setattr__(self, "output_root", Path(self.output_root))
        if self.game_dir is not None:
            object.__setattr__(self, "game_dir", Path(self.game_dir))


@dataclass(frozen=True)
class VmfMinimapConfigExportResult:
    """Immutable report of all files written by :func:`export_vmf_minimap_and_config`."""

    map_name: str
    output_root: Path
    vgui_vtf_path: Path
    vgui_vmt_path: Path
    maps_vtf_path: Path
    maps_vmt_path: Path
    overview_txt_path: Path
    map_cfg_path: Path | None
    deployed_game_paths: tuple[Path, ...] = ()
    status_message: str = ""


def _fmt_bound(val: float) -> str:
    r = round(float(val), 2)
    if abs(r - round(r)) < 1e-6:
        return str(int(round(r)))
    return f"{r:.2f}".rstrip("0").rstrip(".")


def _vgui_overview_vmt_text(map_name: str) -> str:
    if not map_name or any(ch in map_name for ch in '"\r\n'):
        raise ValueError("map_name must be a non-empty VMT-safe string")
    return (
        '"UnlitGeneric"\n'
        "{\n"
        f'    "$baseTexture" "vgui/maps/{map_name}"\n'
        '    "$vertexcolor" 1\n'
        '    "$vertexalpha" 1\n'
        '    "$no_fullbright" 1\n'
        '    "$ignorez" 1\n'
        '    "%keywords" "empires"\n'
        "}\n"
    )


def format_vmf_overview_txt(
    map_name: str,
    overview: VmfEmpiresOverviewSpec,
    *,
    nf_description: str = "Edited with Mapire VMF Editor.",
    imp_description: str = "Edited with Mapire VMF Editor.",
) -> str:
    """Build the Empires ``resource/maps/<map>.txt`` descriptor from *overview* bounds."""
    clean = sanitize_map_name(map_name)
    sector = overview_sector_size_px(overview.span_x_hu, overview.span_y_hu)
    nf_desc = str(nf_description or "Edited with Mapire VMF Editor.").replace('"', "'").replace("\n", " ")
    imp_desc = str(imp_description or "Edited with Mapire VMF Editor.").replace('"', "'").replace("\n", " ")
    return (
        f'"{clean}"\n'
        "{\n"
        f'\t"image"\t\t"maps/{clean}"\n\n'
        '\t"min_image_x"\t"0"\n'
        '\t"min_image_y"\t"0"\n\n'
        f'\t"max_image_x"\t"{OVERVIEW_SIZE_PX}"\n'
        f'\t"max_image_y"\t"{OVERVIEW_SIZE_PX}"\n\n'
        f'\t"min_bounds_x"\t"{_fmt_bound(overview.min_bounds_x)}"\n'
        f'\t"min_bounds_y"\t"{_fmt_bound(overview.min_bounds_y)}"\n\n'
        f'\t"max_bounds_x"\t"{_fmt_bound(overview.max_bounds_x)}"\n'
        f'\t"max_bounds_y"\t"{_fmt_bound(overview.max_bounds_y)}"\n\n'
        f'\t"sector_width"\t"{sector}"\n'
        f'\t"sector_height"\t"{sector}"\n\n'
        '\t"min_zoom"\t"1"\n'
        '\t"max_zoom"\t"0.25"\n\n'
        f'\t"nf_description" "{nf_desc}"\n'
        '\t"nf_objective" "Build refineries to gain resources and capture objectives or destroy the enemy Command Vehicle."\n'
        f'\t"imp_description" "{imp_desc}"\n'
        '\t"imp_objective" "Build refineries to gain resources and capture objectives or destroy the enemy Command Vehicle."\n'
        "}\n"
    )


def _world_to_minimap_px(
    x: float,
    y: float,
    overview: VmfEmpiresOverviewSpec,
    size_px: int,
) -> tuple[float, float]:
    """Map world ``(x, y)`` to north-up minimap pixel ``(px, py)`` matching ``resource/maps/<map>.txt``."""
    span_x = max(1.0, float(overview.max_bounds_x) - float(overview.min_bounds_x))
    span_y = max(1.0, float(overview.min_bounds_y) - float(overview.max_bounds_y))
    u = (float(x) - float(overview.min_bounds_x)) / span_x
    v = (float(overview.min_bounds_y) - float(y)) / span_y  # row 0 = north (min_bounds_y)
    return (u * float(size_px), v * float(size_px))


def render_vmf_minimap_image(
    backend: VmfOverlaySceneBackend,
    overview: VmfEmpiresOverviewSpec | None = None,
    *,
    size_px: int = OVERVIEW_SIZE_PX,
) -> Image.Image:
    """Render a deterministic north-up Empires minimap image directly from *backend* without Qt/GL."""
    ov = overview if overview is not None else read_vmf_empires_overview(backend)
    hf = backend.surface.primary_heightfield
    bounds = backend.surface.bounds

    # 1) Build hillshaded elevation + slope RGB image of the primary heightfield (row 0 = north)
    vals = np.asarray(hf.values, dtype=np.float32)
    h_rows, h_cols = vals.shape
    z_min = float(np.nanmin(vals)) if vals.size else 0.0
    z_max = float(np.nanmax(vals)) if vals.size else 1.0
    z_span = max(1.0, z_max - z_min)
    z_norm = np.clip((vals - z_min) / z_span, 0.0, 1.0)

    cell_x = max(1.0, bounds.width_hu / max(1, h_cols - 1))
    cell_y = max(1.0, bounds.height_hu / max(1, h_rows - 1))
    gy, gx = np.gradient(vals, cell_y, cell_x)
    # HeightField rows go south->north; flip vertically so row 0 = north (+Y).
    z_norm_n = np.flipud(z_norm)
    gx_n = np.flipud(gx)
    gy_n = np.flipud(gy)

    # Directional hillshade from NW sun
    nx = -gx_n
    ny = -gy_n
    nz = np.ones_like(nx, dtype=np.float32)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    sun = np.array([-0.55, 0.45, 0.70], dtype=np.float32)
    sun /= float(np.linalg.norm(sun))
    shade = np.clip(0.45 + 0.65 * np.clip(nx * sun[0] + ny * sun[1] + nz * sun[2], 0.0, 1.0), 0.35, 1.12)
    slope_mask = np.clip(1.0 - nz, 0.0, 1.0)

    # Natural terrain tint: valley green-olive -> upland warm ochre -> steep rock gray
    r = (92.0 + 52.0 * z_norm_n) * (1.0 - 0.55 * slope_mask) + 112.0 * (0.55 * slope_mask)
    g = (114.0 + 30.0 * z_norm_n) * (1.0 - 0.55 * slope_mask) + 108.0 * (0.55 * slope_mask)
    b = (74.0 + 34.0 * z_norm_n) * (1.0 - 0.55 * slope_mask) + 102.0 * (0.55 * slope_mask)

    rgb = np.stack([r * shade, g * shade, b * shade], axis=-1)
    rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    hf_img = Image.fromarray(rgb, mode="RGB")

    canvas = Image.new("RGB", (size_px, size_px), OVERVIEW_PADDING_RGB)
    x0_px, y0_px = _world_to_minimap_px(bounds.min_x, bounds.max_y, ov, size_px)
    x1_px, y1_px = _world_to_minimap_px(bounds.max_x, bounds.min_y, ov, size_px)
    left = int(round(min(x0_px, x1_px)))
    top = int(round(min(y0_px, y1_px)))
    right = int(round(max(x0_px, x1_px)))
    bottom = int(round(max(y0_px, y1_px)))
    dst_w = max(2, right - left)
    dst_h = max(2, bottom - top)
    resized = hf_img.resize((dst_w, dst_h), Image.LANCZOS)
    canvas.paste(resized, (left, top))

    draw = ImageDraw.Draw(canvas, "RGBA")

    # 2) Paint water volumes
    for vol in backend.inspection_volumes():
        if vol.category != "water":
            continue
        wx0, wy0 = _world_to_minimap_px(vol.bounds_min[0], vol.bounds_max[1], ov, size_px)
        wx1, wy1 = _world_to_minimap_px(vol.bounds_max[0], vol.bounds_min[1], ov, size_px)
        draw.rectangle(
            [min(wx0, wx1), min(wy0, wy1), max(wx0, wx1), max(wy0, wy1)],
            fill=(42, 86, 128, 175),
            outline=(78, 134, 176, 200),
            width=1,
        )

    # 3) Paint overlay routes (roads)
    px_per_hu = float(size_px) / max(1.0, ov.span_x_hu)
    for route in backend.overlay.routes:
        if len(route.points) < 2:
            continue
        pts = [_world_to_minimap_px(px, py, ov, size_px) for px, py in route.points]
        w_px = max(2, int(round(route.width_hu * px_per_hu)))
        draw.line(pts, fill=(178, 158, 124, 215), width=w_px, joint="curve")

    # 4) Paint Empires tactical markers (resources, capture points, commanders)
    for obj in backend.objects.active_objects():
        cl = obj.classname.strip().lower()
        px, py = _world_to_minimap_px(obj.origin[0], obj.origin[1], ov, size_px)
        if not (-16 <= px <= size_px + 16 and -16 <= py <= size_px + 16):
            continue
        if cl == "emp_resource_point":
            rad = 6.0
            draw.ellipse(
                [px - rad, py - rad, px + rad, py + rad],
                fill=(235, 188, 56, 235),
                outline=(32, 24, 10, 240),
                width=2,
            )
        elif cl == "emp_cap_point":
            rad = 8.0
            pts = [(px, py - rad), (px + rad, py), (px, py + rad), (px - rad, py)]
            draw.polygon(pts, fill=(238, 238, 244, 230), outline=(24, 28, 36, 245))
        elif cl in ("emp_imp_commander", "emp_nf_commander"):
            rad = 10.0
            fill = (62, 148, 242, 245) if cl == "emp_imp_commander" else (228, 72, 68, 245)
            draw.rectangle(
                [px - rad, py - rad, px + rad, py + rad],
                fill=fill,
                outline=(245, 248, 252, 245),
                width=2,
            )

    # 5) Subtle sector grid aligned with resource/maps/<map>.txt
    sector = overview_sector_size_px(ov.span_x_hu, ov.span_y_hu)
    grid_col = (220, 228, 236, 48)
    pos = sector
    while pos < size_px:
        draw.line([(pos, 0), (pos, size_px)], fill=grid_col, width=1)
        draw.line([(0, pos), (size_px, pos)], fill=grid_col, width=1)
        pos += sector

    return canvas


def _same_dir(a: Path, b: Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return a == b


def _write_overview_bundle_to_root(
    root: Path,
    clean_name: str,
    image: Image.Image,
    overview_txt: str,
    cfg_text: str,
) -> tuple[Path, Path, Path, Path, Path, Path | None]:
    vgui_vtf = write_vtf_72(image, root / "materials" / "vgui" / "maps" / f"{clean_name}.vtf")
    vgui_vmt = atomic_write_text(
        root / "materials" / "vgui" / "maps" / f"{clean_name}.vmt",
        _vgui_overview_vmt_text(clean_name),
        encoding="utf-8",
        newline="\n",
    )
    maps_vtf = write_vtf_72(image, root / "materials" / "maps" / f"{clean_name}.vtf")
    maps_vmt = atomic_write_text(
        root / "materials" / "maps" / f"{clean_name}.vmt",
        overview_vmt_text(clean_name) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    overview_txt_path = atomic_write_text(
        root / "resource" / "maps" / f"{clean_name}.txt",
        overview_txt,
        encoding="utf-8",
        newline="\n",
    )
    cfg_path = write_map_config(clean_name, cfg_text, root, strict_map_name=True)
    return vgui_vtf, vgui_vmt, maps_vtf, maps_vmt, overview_txt_path, cfg_path


def export_vmf_minimap_and_config(request: VmfMinimapConfigExportRequest) -> VmfMinimapConfigExportResult:
    """Render & atomically export Empires minimap VTF/VMT, ``resource/maps/<map>.txt``, and ``cfg/maps/<map>.cfg``."""
    backend = request.backend
    raw_name = request.map_name.strip() if request.map_name.strip() else backend.scene_name
    clean_name = sanitize_map_name(raw_name)
    params = request.params if request.params is not None else read_vmf_empires_params(backend)
    overview = request.overview if request.overview is not None else read_vmf_empires_overview(backend)

    if request.output_root is not None:
        out_root = Path(request.output_root)
    else:
        src_vmf = Path(backend.base_data.source_vmf_path) if backend.base_data.source_vmf_path else Path(".")
        out_root = overview_root_for_vmf(src_vmf, request.game_dir)

    image = render_vmf_minimap_image(backend, overview, size_px=OVERVIEW_SIZE_PX)
    overview_txt = format_vmf_overview_txt(
        clean_name,
        overview,
        nf_description=request.nf_description,
        imp_description=request.imp_description,
    )
    cfg_text = (
        request.map_config_text
        if request.map_config_text is not None
        else build_vmf_map_config_text(clean_name, params)
    )

    vgui_vtf, vgui_vmt, maps_vtf, maps_vmt, overview_txt_path, cfg_path = _write_overview_bundle_to_root(
        out_root, clean_name, image, overview_txt, cfg_text
    )

    deployed: list[Path] = []
    if (
        request.also_deploy_to_game_dir
        and request.game_dir is not None
        and not _same_dir(out_root, request.game_dir)
    ):
        g_paths = _write_overview_bundle_to_root(
            request.game_dir, clean_name, image, overview_txt, cfg_text
        )
        deployed.extend(p for p in g_paths if p is not None)

    cfg_note = f", cfg/maps/{clean_name}.cfg" if cfg_path is not None else ""
    dep_note = f" (+ {len(deployed)} deployed to Empires)" if deployed else ""
    status = (
        f"Exported Empires minimap & config for '{clean_name}' to {out_root}: "
        f"materials/vgui/maps/{clean_name}.vtf, materials/maps/{clean_name}.vtf, "
        f"resource/maps/{clean_name}.txt{cfg_note}{dep_note}"
    )
    return VmfMinimapConfigExportResult(
        map_name=clean_name,
        output_root=out_root,
        vgui_vtf_path=vgui_vtf,
        vgui_vmt_path=vgui_vmt,
        maps_vtf_path=maps_vtf,
        maps_vmt_path=maps_vmt,
        overview_txt_path=overview_txt_path,
        map_cfg_path=cfg_path,
        deployed_game_paths=tuple(deployed),
        status_message=status,
    )


__all__ = [
    "VmfMinimapConfigExportRequest",
    "VmfMinimapConfigExportResult",
    "export_vmf_minimap_and_config",
    "format_vmf_overview_txt",
    "render_vmf_minimap_image",
]
