"""Headless Empires minimap VTF + overview descriptor + map-config exporter for loaded VMF scenes (VMF 4a).

Zero Qt or OpenGL imports — executes safely off the Qt main thread inside
:class:`ui.vmf_io_worker.VmfSceneIoWorker` via :class:`source.vmf_scene_io_service.VmfSceneIoService`.

Supports two rendering tiers with identical north-up 1:1 ``resource/maps/<map>.txt`` alignment:
1. **True-to-game top-down RGB** (``topdown_rgb`` captured from the OpenGL 3.3 orthographic VMF
   renderer with real VMT/VTF textures, buildings/brushes, water, and StudioMDL props), enhanced
   with restrained cartographic relief, subtle elevation contours, overlay routes/structures,
   hollow Empires tactical halos, and perimeter-only sector labels (``A1..E5`` / ``A1..D4``).
2. **Biome- and material-aware CPU fallback** (used in headless/offscreen runs without OpenGL):
   infers Desert / Snow / Urban / Coast / Woodland palettes from ``emp_info_params`` & VMF
   materials, renders two-light hillshade, cliff AO, per-pixel water bathymetry + shoreline foam,
   brush/building rooftops, and the same official-grade tactical HUD overlays.

Writes atomically:
- ``materials/vgui/maps/<map>.vtf`` (+ ``.vmt``)
- ``materials/maps/<map>.vtf`` (+ ``.vmt`` — canonical Empires in-game minimap path)
- ``resource/maps/<map>.txt`` (square north-up world bounds aligned 1:1 with the rendered image)
- ``cfg/maps/<map>.cfg`` (Empires server map configuration)
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.atomic_io import atomic_write_text
from core.scene.interfaces import TriangleMeshData
from core.scene.vmf_backend import VmfOverlaySceneBackend
from core.scene.vmf_empires_params import (
    VmfEmpiresOverviewSpec,
    VmfEmpiresParams,
    build_vmf_map_config_text,
    read_vmf_empires_overview,
    read_vmf_empires_params,
)
from core.scene.vmf_structures import vmf_structure_footprint_xy

from ..map_config import sanitize_map_name, write_map_config
from ..minimap_overview import (
    OVERVIEW_PADDING_RGB,
    OVERVIEW_SIZE_PX,
    _box_blur_f32,
    _contour_interval_hu,
    _smoothstep,
    overview_root_for_vmf,
    overview_sector_size_px,
    overview_vmt_text,
    write_vtf_72,
)

# Natural biome terrain palettes (low, mid, high, cliff, road) for CPU fallback when GL is absent.
_VMF_BIOME_PALETTES: dict[str, tuple[tuple[int, int, int], ...]] = {
    "DESERT": (
        (190, 158, 114),  # sunlit desert sand floor
        (178, 138, 94),   # warm ochre bench / dune
        (162, 114, 78),   # terracotta mesa / ridge
        (124, 88, 64),    # sandstone cliff
        (206, 180, 138),  # dusty desert trail
    ),
    "SNOW": (
        (146, 156, 164),  # alpine snow / frost valley
        (174, 182, 190),  # upland snowfield
        (204, 210, 218),  # high ridge snow
        (98, 104, 114),   # dark slate rock face
        (128, 126, 122),  # gravel winter pass road
    ),
    "URBAN": (
        (128, 130, 126),  # asphalt / courtyard
        (142, 142, 138),  # concrete apron
        (156, 154, 148),  # elevated stone/concrete
        (100, 102, 106),  # retaining wall / steep cut
        (114, 116, 120),  # urban roadway
    ),
    "COAST": (
        (182, 166, 126),  # coastal sand / beach
        (116, 136, 82),   # coastal meadow
        (130, 130, 106),  # headland rock-grass
        (94, 96, 94),     # sea cliff
        (186, 170, 134),  # sandy coastal road
    ),
    "WOODLAND": (
        (106, 126, 74),   # valley grass
        (124, 134, 82),   # upland grass
        (142, 134, 108),  # rocky rim
        (98, 94, 88),     # cliff rock
        (174, 154, 118),  # packed dirt road
    ),
}

_BIOME_MATERIAL_TOKENS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("DESERT", ("sand", "desert", "arid", "mesa", "dune", "canyon", "dust", "terracotta", "ochre", "badland")),
    ("SNOW", ("snow", "ice", "glacier", "frost", "winter", "alpine", "tundra")),
    ("URBAN", ("concrete", "asphalt", "brick", "plaster", "street", "pavement", "city", "urban", "tile", "metal")),
    ("COAST", ("beach", "tropical", "palm", "isle", "island", "coast", "shore", "coral")),
    ("WOODLAND", ("grass", "forest", "moss", "mud", "foliage", "meadow", "fern", "wood")),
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
    topdown_rgb: np.ndarray | None = None
    include_overlays: bool = True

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
    used_topdown_render: bool = False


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


def detect_vmf_biome_key(
    backend: VmfOverlaySceneBackend,
    params: VmfEmpiresParams | None = None,
) -> str:
    """Infer the closest cartographic biome palette (``DESERT``/``SNOW``/``URBAN``/``COAST``/``WOODLAND``)."""
    eff_params = params if params is not None else read_vmf_empires_params(backend)
    # 1) Explicit emp_info_params theme (2=Snow, 3=Desert, 4=Urban) is authoritative when set.
    if eff_params.has_entity:
        if eff_params.map_theme == 3:
            return "DESERT"
        if eff_params.map_theme == 2:
            return "SNOW"
        if eff_params.map_theme == 4:
            return "URBAN"

    # 2) Vote across VMF brush/displacement material names weighted by face frequency.
    scores: Counter[str] = Counter()
    mesh = backend.base_data.mesh
    if mesh is not None and mesh.material_names:
        mat_ids = mesh.material_ids
        if mat_ids is not None and mat_ids.size > 0:
            uniq, counts = np.unique(mat_ids, return_counts=True)
            weighted = [(mesh.material_names[int(idx)], int(cnt)) for idx, cnt in zip(uniq, counts) if 0 <= int(idx) < len(mesh.material_names)]
        else:
            weighted = [(m, 1) for m in mesh.material_names]
        for raw_name, weight in weighted:
            low = str(raw_name or "").lower().replace("\\", "/")
            if not low or "tools/" in low or "water" in low or "skybox" in low:
                continue
            for biome, tokens in _BIOME_MATERIAL_TOKENS:
                if any(tok in low for tok in tokens):
                    scores[biome] += weight

    # 3) Tie-break / hint from map name (e.g. emp_desert_a1, emp_snow_pass).
    scene_low = (backend.scene_name or "").lower()
    for biome, tokens in _BIOME_MATERIAL_TOKENS:
        if any(tok in scene_low for tok in tokens):
            scores[biome] += 25

    if scores:
        return scores.most_common(1)[0][0]
    if eff_params.has_entity and eff_params.map_theme == 1:
        return "WOODLAND"
    return "WOODLAND"


def _sample_heightfield_for_rect(
    backend: VmfOverlaySceneBackend,
    dst_w: int,
    dst_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Sample north-up ``(z, dz_dx, dz_dy, slope_deg, hu_per_px)`` matching the VMF scene rect."""
    hf = backend.surface.primary_heightfield
    bounds = backend.surface.bounds
    vals = np.asarray(hf.values, dtype=np.float32)
    if vals.ndim != 2 or vals.size == 0:
        z = np.zeros((dst_h, dst_w), dtype=np.float32)
        zeros = np.zeros_like(z)
        return z, zeros, zeros, zeros, 1.0

    # Flip south->north to north-up (row 0 = max_y) and resample smoothly to (dst_h, dst_w).
    z_north = np.flipud(vals)
    z_img = Image.fromarray(z_north, mode="F").resize((dst_w, dst_h), Image.BILINEAR)
    z = np.asarray(z_img, dtype=np.float32)
    hu_per_px_x = max(1.0, float(bounds.width_hu) / max(1, dst_w))
    hu_per_px_y = max(1.0, float(bounds.height_hu) / max(1, dst_h))
    dz_drow, dz_dcol = np.gradient(z, np.float32(hu_per_px_y), np.float32(hu_per_px_x))
    dz_dx = dz_dcol
    dz_dy = -dz_drow
    slope_deg = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)
    return z, dz_dx, dz_dy, slope_deg, 0.5 * (hu_per_px_x + hu_per_px_y)


def _build_water_depth_grid(
    backend: VmfOverlaySceneBackend,
    z_north: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return ``(water_mask, depth_hu, is_tropical)`` on the north-up ``z_north`` grid."""
    h, w = z_north.shape
    bounds = backend.surface.bounds
    water_mask = np.zeros((h, w), dtype=bool)
    depth_hu = np.zeros((h, w), dtype=np.float32)
    tropical = False

    vols = [v for v in backend.inspection_volumes() if v.category == "water"]
    if not vols:
        return water_mask, depth_hu, tropical

    span_x = max(1.0, float(bounds.width_hu))
    span_y = max(1.0, float(bounds.height_hu))
    for vol in vols:
        lbl = str(getattr(vol, "label", "") or "").lower()
        if "tropic" in lbl or "beach" in lbl:
            tropical = True
        wz = float(vol.bounds_max[2])
        c0 = max(0, int(math.floor((float(vol.bounds_min[0]) - bounds.min_x) / span_x * w)))
        c1 = min(w, int(math.ceil((float(vol.bounds_max[0]) - bounds.min_x) / span_x * w)))
        r0 = max(0, int(math.floor((bounds.max_y - float(vol.bounds_max[1])) / span_y * h)))
        r1 = min(h, int(math.ceil((bounds.max_y - float(vol.bounds_min[1])) / span_y * h)))
        if c1 <= c0 or r1 <= r0:
            continue
        sub_z = z_north[r0:r1, c0:c1]
        sub_depth = np.float32(wz) - sub_z
        sub_wet = sub_depth >= np.float32(-2.0)
        if np.any(sub_wet):
            water_mask[r0:r1, c0:c1] |= sub_wet
            depth_hu[r0:r1, c0:c1] = np.maximum(
                depth_hu[r0:r1, c0:c1],
                np.where(sub_wet, np.maximum(sub_depth, np.float32(0.0)), np.float32(0.0)),
            )
    return water_mask, depth_hu, tropical


def _synthesize_vmf_cpu_base(
    backend: VmfOverlaySceneBackend,
    z: np.ndarray,
    slope_deg: np.ndarray,
    biome_key: str,
    water_mask: np.ndarray,
    depth_hu: np.ndarray,
    tropical: bool,
) -> np.ndarray:
    """Synthesize a crisp biome-accurate base RGB array (0..1 float32) when OpenGL is absent."""
    low_c, mid_c, high_c, cliff_c, _road_c = _VMF_BIOME_PALETTES.get(biome_key, _VMF_BIOME_PALETTES["WOODLAND"])
    low = np.array(low_c, dtype=np.float32) / np.float32(255.0)
    mid = np.array(mid_c, dtype=np.float32) / np.float32(255.0)
    high = np.array(high_c, dtype=np.float32) / np.float32(255.0)
    cliff = np.array(cliff_c, dtype=np.float32) / np.float32(255.0)

    land = ~water_mask
    if np.any(land):
        z_lo = float(np.percentile(z[land], 3.0))
        z_hi = float(np.percentile(z[land], 98.0))
    else:
        z_lo = float(np.min(z))
        z_hi = float(np.max(z))
    t = np.clip((z - np.float32(z_lo)) / np.float32(max(z_hi - z_lo, 64.0)), np.float32(0.0), np.float32(1.0))

    t1 = np.clip(t * np.float32(2.0), np.float32(0.0), np.float32(1.0))[..., None]
    t2 = np.clip((t - np.float32(0.5)) * np.float32(2.0), np.float32(0.0), np.float32(1.0))[..., None]
    base = np.where(t[..., None] < np.float32(0.5), low * (1.0 - t1) + mid * t1, mid * (1.0 - t2) + high * t2)
    cliff_w = _smoothstep(24.0, 44.0, slope_deg)[..., None] * np.float32(0.72)
    rgb = base * (np.float32(1.0) - cliff_w) + cliff * cliff_w

    # Blend smooth bathymetric water with shallow turquoise -> deep navy + crisp shoreline foam.
    if np.any(water_mask):
        shallow_col = np.array((0.26, 0.62, 0.68) if tropical else (0.20, 0.48, 0.58), dtype=np.float32)
        deep_col = np.array((0.08, 0.24, 0.40) if tropical else (0.07, 0.18, 0.30), dtype=np.float32)
        size_ref = float(max(z.shape))
        shore_prox = _box_blur_f32(land.astype(np.float32), max(5.0, size_ref * 0.014))
        interior_t = np.clip(np.float32(1.0) - shore_prox, np.float32(0.0), np.float32(1.0))
        depth_t = np.clip(np.maximum(depth_hu / np.float32(150.0), interior_t * np.float32(0.65)), np.float32(0.0), np.float32(1.0))
        water_col = shallow_col * (np.float32(1.0) - depth_t[..., None]) + deep_col * depth_t[..., None]
        w_opacity = np.clip(np.float32(0.55) + np.float32(0.40) * np.sqrt(depth_t), np.float32(0.0), np.float32(0.95))[..., None]
        blended_w = rgb * (np.float32(1.0) - w_opacity) + water_col * w_opacity
        rgb = np.where(water_mask[..., None], blended_w, rgb)
        near_land = _box_blur_f32(land.astype(np.float32), max(1.5, size_ref * 0.0025))
        shore_by_depth = np.clip((np.float32(14.0) - depth_hu) / np.float32(14.0), np.float32(0.0), np.float32(1.0))
        shore = np.where(
            water_mask,
            shore_by_depth * np.clip(near_land * np.float32(2.6), np.float32(0.0), np.float32(1.0)),
            np.float32(0.0),
        )
        shore = (shore * shore * np.float32(0.32))[..., None]
        rgb = rgb * (np.float32(1.0) - shore) + np.array((0.88, 0.91, 0.89), dtype=np.float32) * shore

    # Paint solid non-displacement brush rooftops (buildings/walls/bridges) subtly on CPU fallback.
    mesh = backend.base_data.mesh
    if mesh is not None and mesh.triangle_count > 0:
        kinds = mesh.surface_kinds
        brush_mask = (kinds == TriangleMeshData.KIND_WORLD_BRUSH) | (kinds == TriangleMeshData.KIND_DETAIL_BRUSH)
        if np.any(brush_mask):
            verts = mesh.vertices
            tris = mesh.indices[brush_mask]
            v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
            normals = np.cross(v1 - v0, v2 - v0)
            n_len = np.linalg.norm(normals, axis=1)
            up_mask = (n_len > 1e-3) & ((normals[:, 2] / np.maximum(n_len, 1e-6)) > 0.65)
            # Only draw elevated architectural surfaces (ignore huge flat map floor brushes).
            bounds = backend.surface.bounds
            h_px, w_px = z.shape
            span_x = max(1.0, float(bounds.width_hu))
            span_y = max(1.0, float(bounds.height_hu))
            tri_w = np.maximum(v0[:, 0], np.maximum(v1[:, 0], v2[:, 0])) - np.minimum(v0[:, 0], np.minimum(v1[:, 0], v2[:, 0]))
            tri_h = np.maximum(v0[:, 1], np.maximum(v1[:, 1], v2[:, 1])) - np.minimum(v0[:, 1], np.minimum(v1[:, 1], v2[:, 1]))
            up_mask &= (tri_w < span_x * 0.55) & (tri_h < span_y * 0.55)
            if np.any(up_mask):
                layer = Image.new("RGBA", (w_px, h_px), (0, 0, 0, 0))
                draw = ImageDraw.Draw(layer, "RGBA")
                sel_tris = tris[up_mask]
                # Cap draw count for extreme city maps so CPU fallback stays instant.
                step = max(1, len(sel_tris) // 2500)
                sel_tris = sel_tris[::step]
                fcols = mesh.face_colors[brush_mask][up_mask][::step] if mesh.face_colors is not None else None
                for i, tri in enumerate(sel_tris):
                    pts = [
                        (
                            (float(verts[int(vi), 0]) - bounds.min_x) / span_x * w_px,
                            (bounds.max_y - float(verts[int(vi), 1])) / span_y * h_px,
                        )
                        for vi in tri
                    ]
                    if fcols is not None:
                        col = (
                            int(np.clip(fcols[i, 0] * 215.0 + 20.0, 48, 224)),
                            int(np.clip(fcols[i, 1] * 215.0 + 20.0, 48, 224)),
                            int(np.clip(fcols[i, 2] * 215.0 + 20.0, 48, 224)),
                            190,
                        )
                    else:
                        col = (148, 144, 138, 185)
                    draw.polygon(pts, fill=col)
                arr = np.asarray(layer, dtype=np.float32) * np.float32(1.0 / 255.0)
                alpha = arr[..., 3:4]
                rgb = rgb * (np.float32(1.0) - alpha) + arr[..., :3] * alpha
    return rgb


def _apply_cartographic_polish(
    rgb: np.ndarray,
    z: np.ndarray,
    dz_dx: np.ndarray,
    dz_dy: np.ndarray,
    slope_deg: np.ndarray,
    hu_per_px: float,
    water_mask: np.ndarray,
    *,
    has_topdown_render: bool,
) -> np.ndarray:
    """Apply Empires cartographic relief, cliff contrast, and subtle contours matching ``minimap_overview.py``."""
    h, w = z.shape
    land_mask = ~water_mask
    inv_len = np.float32(1.0) / np.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + np.float32(1.0))
    nx = -dz_dx * inv_len
    ny = -dz_dy * inv_len
    nz = inv_len

    shade_nw = np.clip(nx * np.float32(-0.60) + ny * np.float32(0.60) + nz * np.float32(0.53), np.float32(0.0), np.float32(1.0))
    shade_fill = np.clip(nx * np.float32(0.30) + ny * np.float32(0.35) + nz * np.float32(0.89), np.float32(0.0), np.float32(1.0))
    hill = shade_nw * np.float32(0.68) + shade_fill * np.float32(0.32)

    z_relief = max(float(z.max() - z.min()), 1.0)
    size_ref = float(max(h, w))
    local_mean_z = _box_blur_f32(z, max(3.0, size_ref * 0.011))
    local_scale = np.float32(max(160.0, z_relief * 0.14))
    concavity = np.clip((local_mean_z - z) / local_scale, np.float32(0.0), np.float32(1.0))
    convexity = np.clip((z - local_mean_z) / local_scale, np.float32(0.0), np.float32(1.0))
    steep_t = _smoothstep(27.0, 45.0, slope_deg)
    near_cliff = _box_blur_f32(steep_t, max(2.5, size_ref * 0.006))
    cliff_foot_ao = concavity * np.clip(near_cliff * np.float32(2.2), np.float32(0.0), np.float32(1.0))
    crest_rim = convexity * np.clip(near_cliff * np.float32(1.6), np.float32(0.0), np.float32(1.0))

    if has_topdown_render:
        # Preserve authentic VMT/VTF colors & GPU lighting; add subtle cliff legibility only.
        relief_gain = np.float32(0.92) + hill * np.float32(0.16)
        land_gain = relief_gain * (np.float32(1.0) - np.float32(0.14) * steep_t) * (np.float32(1.0) - np.float32(0.22) * cliff_foot_ao)
        land_gain = land_gain + np.float32(0.05) * crest_rim
    else:
        relief_gain = np.float32(0.58) + hill * np.float32(0.66)
        land_gain = relief_gain * (np.float32(1.0) - np.float32(0.24) * steep_t) * (np.float32(1.0) - np.float32(0.34) * cliff_foot_ao)
        land_gain = land_gain + np.float32(0.07) * crest_rim

    gain = np.where(land_mask, land_gain, np.float32(1.0))
    out = rgb * gain[..., None]

    # Subtle elevation contour lines on climbable slopes (instant high-ground awareness, zero clutter).
    if np.any(land_mask):
        land_span = float(z[land_mask].max() - z[land_mask].min())
        if land_span >= 96.0:
            minor_hu, major_hu = _contour_interval_hu(land_span)
            px_grad = np.maximum(np.hypot(dz_dx, dz_dy) * np.float32(hu_per_px), np.float32(1e-3))
            usable = land_mask & (slope_deg < np.float32(40.0)) & (slope_deg > np.float32(3.0))

            def _contour_mask(step_hu: float, width_px: float) -> np.ndarray:
                phase = np.mod(z, np.float32(step_hu))
                dist_hu = np.minimum(phase, np.float32(step_hu) - phase)
                return np.clip(np.float32(width_px) - dist_hu / px_grad, np.float32(0.0), np.float32(1.0))

            minor_scale = 0.04 if has_topdown_render else 0.055
            major_scale = 0.085 if has_topdown_render else 0.115
            minor_m = np.where(usable, _contour_mask(minor_hu, 0.85), np.float32(0.0)) * np.float32(minor_scale)
            major_m = np.where(usable, _contour_mask(major_hu, 1.15), np.float32(0.0)) * np.float32(major_scale)
            contour_a = np.maximum(minor_m, major_m)[..., None]
            sepia = np.array((0.14, 0.12, 0.09), dtype=np.float32)
            out = out * (np.float32(1.0) - contour_a) + sepia * contour_a

    # Subtle outer vignette inside the playable map rect so edges frame cleanly on the HUD.
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    edge_d = np.maximum(np.abs(xx), np.abs(yy))
    vig = np.float32(1.0) - _smoothstep(0.86, 1.0, edge_d) * np.float32(0.18)
    out *= vig[..., None]
    return np.clip(out, np.float32(0.0), np.float32(1.0))


def _paint_vmf_overlay_additions(
    canvas: Image.Image,
    backend: VmfOverlaySceneBackend,
    overview: VmfEmpiresOverviewSpec,
    biome_key: str,
    size_px: int,
) -> Image.Image:
    """Paint non-destructive Mapire overlay routes and VMF brush structures onto ``canvas``."""
    routes = backend.overlay.routes
    structures = backend.overlay.structures()
    if not routes and not structures:
        return canvas

    layer = Image.new("RGBA", (size_px, size_px), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer, "RGBA")
    px_per_hu = float(size_px) / max(1.0, overview.span_x_hu)
    res_scale = float(size_px) / float(OVERVIEW_SIZE_PX)
    _low, _mid, _high, _cliff, road_c = _VMF_BIOME_PALETTES.get(biome_key, _VMF_BIOME_PALETTES["WOODLAND"])

    for route in routes:
        if len(route.points) < 2:
            continue
        pts = [_world_to_minimap_px(px, py, overview, size_px) for px, py in route.points]
        core_w = max(2, int(round(route.width_hu * px_per_hu * 0.85)))
        sh_w = max(core_w + 2, int(round(core_w * 1.45)))
        draw.line(pts, fill=(int(road_c[0] * 0.78), int(road_c[1] * 0.78), int(road_c[2] * 0.78), 110), width=sh_w, joint="curve")
        draw.line(pts, fill=(road_c[0], road_c[1], road_c[2], 195), width=core_w, joint="curve")

    shadow_off = 2.0 * res_scale
    line_w = max(1, int(round(res_scale)))
    for item in structures:
        corners = vmf_structure_footprint_xy(item)
        pts = [_world_to_minimap_px(x, y, overview, size_px) for x, y in corners]
        shadow_pts = [(px + shadow_off, py + shadow_off) for px, py in pts]
        draw.polygon(shadow_pts, fill=(14, 16, 20, 120))
        if item.kind == "bridge":
            draw.polygon(pts, fill=(122, 126, 132, 240), outline=(218, 222, 226, 235))
            p_w = (0.5 * (pts[0][0] + pts[3][0]), 0.5 * (pts[0][1] + pts[3][1]))
            p_e = (0.5 * (pts[1][0] + pts[2][0]), 0.5 * (pts[1][1] + pts[2][1]))
            draw.line([p_w, p_e], fill=(228, 214, 152, 220), width=line_w)
        elif item.kind == "bunker":
            draw.polygon(pts, fill=(166, 156, 138, 240), outline=(56, 52, 46, 235))
        else:
            draw.polygon(pts, fill=(144, 134, 122, 240), outline=(52, 48, 44, 230))

    return Image.alpha_composite(canvas.convert("RGBA"), layer).convert("RGB")


def _draw_vmf_tactical_hud_overlays(
    image: Image.Image,
    backend: VmfOverlaySceneBackend,
    overview: VmfEmpiresOverviewSpec,
    *,
    size_px: int,
    map_rect_px: tuple[int, int, int, int],
) -> Image.Image:
    """Draw restrained official-grade Empires HUD overlays (matching ``minimap_overview.py``)."""
    overlay = Image.new("RGBA", (size_px, size_px), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    res_scale = float(size_px) / float(OVERVIEW_SIZE_PX)
    left, top, right, bottom = map_rect_px

    # 1. Subtle inner frame on rectangular maps so the playable boundary reads cleanly.
    if left > 2 or top > 2 or right < size_px - 2 or bottom < size_px - 2:
        draw.rectangle(
            [max(0, left), max(0, top), min(size_px - 1, right - 1), min(size_px - 1, bottom - 1)],
            outline=(92, 104, 116, 85),
            width=max(1, int(round(res_scale))),
        )

    # 2. Restrained base orientation rings, hollow gold resource halos, and hollow capture diamonds.
    px_per_hu = float(size_px) / max(1.0, overview.span_x_hu)
    base_r = max(6, min(32, int(round(650.0 * px_per_hu))))
    base_stroke_w = max(1, int(round(2.0 * res_scale)))
    base_pad = max(1, int(round(res_scale)))
    ring_r = max(5, int(round(size_px * 0.0075)))
    res_outer_w = max(2, int(round(3.0 * res_scale)))
    res_inner_w = max(1, int(round(2.0 * res_scale)))
    cap_r = max(6, int(round(size_px * 0.0085)))

    for obj in backend.objects.active_objects():
        cl = obj.classname.strip().lower()
        if cl not in ("emp_imp_commander", "emp_nf_commander", "emp_resource_point", "emp_cap_point"):
            continue
        px, py = _world_to_minimap_px(obj.origin[0], obj.origin[1], overview, size_px)
        if not (-24 <= px <= size_px + 24 and -24 <= py <= size_px + 24):
            continue
        if cl in ("emp_imp_commander", "emp_nf_commander"):
            ring_rgba = (86, 154, 232, 108) if cl == "emp_imp_commander" else (226, 98, 78, 108)
            fill_rgba = (86, 154, 232, 24) if cl == "emp_imp_commander" else (226, 98, 78, 24)
            draw.ellipse([px - base_r, py - base_r, px + base_r, py + base_r], fill=fill_rgba)
            draw.ellipse(
                [px - base_r - base_pad, py - base_r - base_pad, px + base_r + base_pad, py + base_r + base_pad],
                outline=(12, 14, 18, 95),
                width=base_stroke_w,
            )
            draw.ellipse([px - base_r, py - base_r, px + base_r, py + base_r], outline=ring_rgba, width=base_stroke_w)
        elif cl == "emp_resource_point":
            draw.ellipse(
                [px - ring_r - base_pad, py - ring_r - base_pad, px + ring_r + base_pad, py + ring_r + base_pad],
                outline=(12, 14, 18, 190),
                width=res_outer_w,
            )
            draw.ellipse(
                [px - ring_r, py - ring_r, px + ring_r, py + ring_r],
                outline=(238, 204, 78, 215),
                width=res_inner_w,
            )
        elif cl == "emp_cap_point":
            outer = [(px, py - cap_r - base_pad), (px + cap_r + base_pad, py), (px, py + cap_r + base_pad), (px - cap_r - base_pad, py)]
            inner = [(px, py - cap_r), (px + cap_r, py), (px, py + cap_r), (px - cap_r, py)]
            draw.polygon(outer, outline=(12, 14, 18, 180))
            draw.polygon(inner, fill=(232, 236, 244, 34), outline=(232, 236, 244, 210))

    # 3. Subtle perimeter-only sector labels (A1..E5 or A1..D4) aligned 1:1 with resource/maps/<map>.txt.
    sector_1024 = overview_sector_size_px(overview.span_x_hu, overview.span_y_hu)
    sector_px = float(sector_1024) * res_scale
    count = max(1, round(OVERVIEW_SIZE_PX / sector_1024))
    font_px = max(14, int(round(size_px * 0.023)))
    try:
        font = ImageFont.load_default(size=font_px)
    except TypeError:
        font = ImageFont.load_default()
    inset = max(6, int(round(size_px * 0.010)))
    outline_px = max(1, int(round(res_scale)))
    outline_offsets = (
        (-outline_px, 0),
        (outline_px, 0),
        (0, -outline_px),
        (0, outline_px),
        (outline_px, outline_px),
    )
    for r_idx in range(count):
        for c_idx in range(count):
            if 0 < r_idx < count - 1 and 0 < c_idx < count - 1:
                continue
            label = f"{chr(ord('A') + c_idx)}{count - r_idx}"
            tx = int(round(c_idx * sector_px)) + inset
            ty = int(round(r_idx * sector_px)) + inset
            for ox, oy in outline_offsets:
                draw.text((tx + ox, ty + oy), label, fill=(10, 12, 16, 150), font=font)
            draw.text((tx, ty), label, fill=(232, 238, 244, 168), font=font)

    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")


def _composite_scene_image_onto_canvas(
    scene_img: Image.Image,
    x0_px: float,
    y0_px: float,
    x1_px: float,
    y1_px: float,
    size_px: int,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Place ``scene_img`` accurately into ``[x0_px..x1_px, y0_px..y1_px]`` on a square canvas.

    Handles both letterboxed (zoomed-out) and cropped (zoomed-in) overview bounds without
    allocating oversized intermediate buffers.
    """
    canvas = Image.new("RGB", (size_px, size_px), OVERVIEW_PADDING_RGB)
    left_f, right_f = min(x0_px, x1_px), max(x0_px, x1_px)
    top_f, bottom_f = min(y0_px, y1_px), max(y0_px, y1_px)
    full_w = max(1.0, right_f - left_f)
    full_h = max(1.0, bottom_f - top_f)

    vis_left = max(0, int(math.floor(left_f)))
    vis_top = max(0, int(math.floor(top_f)))
    vis_right = min(size_px, int(math.ceil(right_f)))
    vis_bottom = min(size_px, int(math.ceil(bottom_f)))
    if vis_right <= vis_left or vis_bottom <= vis_top:
        return canvas, (0, 0, size_px, size_px)

    src_w, src_h = scene_img.size
    u0 = max(0.0, min(1.0, (vis_left - left_f) / full_w))
    u1 = max(0.0, min(1.0, (vis_right - left_f) / full_w))
    v0 = max(0.0, min(1.0, (vis_top - top_f) / full_h))
    v1 = max(0.0, min(1.0, (vis_bottom - top_f) / full_h))
    crop_box = (u0 * src_w, v0 * src_h, max(u0 * src_w + 1.0, u1 * src_w), max(v0 * src_h + 1.0, v1 * src_h))
    dst_w = max(1, vis_right - vis_left)
    dst_h = max(1, vis_bottom - vis_top)
    cropped = scene_img.crop(crop_box).resize((dst_w, dst_h), Image.LANCZOS)
    canvas.paste(cropped, (vis_left, vis_top))
    return canvas, (vis_left, vis_top, vis_right, vis_bottom)


def _is_valid_topdown_rgb(arr: np.ndarray | None) -> bool:
    return (
        arr is not None
        and isinstance(arr, np.ndarray)
        and arr.ndim == 3
        and arr.shape[0] >= 4
        and arr.shape[1] >= 4
        and arr.shape[2] >= 3
    )


def render_vmf_minimap_image(
    backend: VmfOverlaySceneBackend,
    overview: VmfEmpiresOverviewSpec | None = None,
    *,
    size_px: int = OVERVIEW_SIZE_PX,
    topdown_rgb: np.ndarray | None = None,
    params: VmfEmpiresParams | None = None,
    include_overlays: bool = True,
) -> Image.Image:
    """Render an official-grade north-up Empires minimap image directly from *backend*.

    When *topdown_rgb* (from ``VmfTopDownRenderer``) is supplied, it uses the true-to-game
    textured OpenGL top-down render as the base; otherwise it synthesizes a biome- & brush-aware
    cartographic relief render matching ``source/minimap_overview.py``.
    """
    ov = overview if overview is not None else read_vmf_empires_overview(backend)
    bounds = backend.surface.bounds
    biome_key = detect_vmf_biome_key(backend, params=params)

    x0_px, y0_px = _world_to_minimap_px(bounds.min_x, bounds.max_y, ov, size_px)
    x1_px, y1_px = _world_to_minimap_px(bounds.max_x, bounds.min_y, ov, size_px)
    max_scene_px = max(size_px, int(round(size_px * 1.5)))
    full_w = max(64, min(max_scene_px, int(round(abs(x1_px - x0_px)))))
    full_h = max(64, min(max_scene_px, int(round(abs(y1_px - y0_px)))))

    has_topdown = _is_valid_topdown_rgb(topdown_rgb)

    if has_topdown:
        assert topdown_rgb is not None
        src_u8 = np.ascontiguousarray(topdown_rgb[:, :, :3], dtype=np.uint8)
        base_img = Image.fromarray(src_u8, mode="RGB").resize((full_w, full_h), Image.LANCZOS)
        rgb = np.asarray(base_img, dtype=np.float32) * np.float32(1.0 / 255.0)
        z, dz_dx, dz_dy, slope_deg, hu_per_px = _sample_heightfield_for_rect(backend, full_w, full_h)
        water_mask, _depth_hu, _tropical = _build_water_depth_grid(backend, z)
    else:
        z, dz_dx, dz_dy, slope_deg, hu_per_px = _sample_heightfield_for_rect(backend, full_w, full_h)
        water_mask, depth_hu, tropical = _build_water_depth_grid(backend, z)
        rgb = _synthesize_vmf_cpu_base(backend, z, slope_deg, biome_key, water_mask, depth_hu, tropical)

    polished = _apply_cartographic_polish(
        rgb,
        z,
        dz_dx,
        dz_dy,
        slope_deg,
        hu_per_px,
        water_mask,
        has_topdown_render=has_topdown,
    )
    scene_img = Image.fromarray(np.round(polished * 255.0).astype(np.uint8), mode="RGB")
    canvas, map_rect = _composite_scene_image_onto_canvas(scene_img, x0_px, y0_px, x1_px, y1_px, size_px)
    canvas = _paint_vmf_overlay_additions(canvas, backend, ov, biome_key, size_px)
    if include_overlays:
        canvas = _draw_vmf_tactical_hud_overlays(canvas, backend, ov, size_px=size_px, map_rect_px=map_rect)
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

    used_topdown = _is_valid_topdown_rgb(request.topdown_rgb)
    image = render_vmf_minimap_image(
        backend,
        overview,
        size_px=OVERVIEW_SIZE_PX,
        topdown_rgb=request.topdown_rgb,
        params=params,
        include_overlays=request.include_overlays,
    )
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
    mode_note = " [true-to-game top-down]" if used_topdown else ""
    status = (
        f"Exported Empires minimap & config for '{clean_name}'{mode_note} to {out_root}: "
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
        used_topdown_render=used_topdown,
    )


__all__ = [
    "VmfMinimapConfigExportRequest",
    "VmfMinimapConfigExportResult",
    "detect_vmf_biome_key",
    "export_vmf_minimap_and_config",
    "format_vmf_overview_txt",
    "render_vmf_minimap_image",
]
