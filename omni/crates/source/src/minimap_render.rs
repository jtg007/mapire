//! Pure-Rust `1024×1024` VTF 7.2 BGR888 minimap encoder and tactical overview renderer (Paket 6.3a).

use omni_map::Map;

use crate::dxt::FORMAT_BGR888;
use crate::map_config::MapBriefingConfig;
use crate::minimap_annotations::{
    draw_label_annotations, draw_tactical_markers, draw_zone_and_route_annotations,
};
use crate::minimap_draw::{
    apply_outer_vignette, blend_pixel, draw_sectors_and_coords, shade_grid_rgb,
};
use crate::minimap_grid::{AnalysisGrid, build_analysis_grid};
use crate::minimap_props::draw_world_props;
use crate::release::MinimapOverview;
use crate::release_skybox::{PlayableGeometryFilter, classify_playable_geometry};

const VTF_MAGIC: &[u8; 4] = b"VTF\0";
const VTF_72_HEADER_SIZE: usize = 80;
const MIN_VTF_DIM: u32 = 16;
const MAX_VTF_DIM: u32 = 2048;

/// Official Empires overview VTF flags: `CLAMPS | CLAMPT | NOMIP | NOLOD` (`0x030C`).
pub const VTF_OVERVIEW_FLAGS: u32 = 0x0004 | 0x0008 | 0x0100 | 0x0200;

pub(crate) const GRID_RES: usize = 512;
pub(crate) const BORDER_RGB: [u8; 3] = [14, 16, 18];

/// Encode a power-of-two RGB8 image (`16..=2048`) as a single-mip VTF 7.2 `BGR888` overview texture.
///
/// Output size is strictly `80 + width * height * 3` (`3,145,808` bytes for `1024×1024`),
/// with flags `VTF_OVERVIEW_FLAGS` (`0x030C`), `mip_count = 1`, `depth = 1`, and row 0 = north (`+Y`).
pub fn encode_vtf_72_bgr888_overview(
    width: u32,
    height: u32,
    rgb8: &[u8],
) -> Result<Vec<u8>, String> {
    let ok_dim = |d: u32| (MIN_VTF_DIM..=MAX_VTF_DIM).contains(&d) && d.is_power_of_two();
    if !ok_dim(width) || !ok_dim(height) {
        return Err(format!(
            "overview VTF dimensions {width}x{height} must be powers of two in {MIN_VTF_DIM}..={MAX_VTF_DIM}"
        ));
    }
    let px_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "overview VTF pixel count overflow".to_owned())?;
    let expected = px_count
        .checked_mul(3)
        .ok_or_else(|| "overview VTF byte size overflow".to_owned())?;
    if rgb8.len() != expected {
        return Err(format!(
            "overview VTF RGB8 size mismatch for {width}x{height}: expected {expected}, got {}",
            rgb8.len()
        ));
    }

    let (mut sr, mut sg, mut sb) = (0u64, 0u64, 0u64);
    for px in rgb8.chunks_exact(3) {
        sr += u64::from(px[0]);
        sg += u64::from(px[1]);
        sb += u64::from(px[2]);
    }
    let scale = 1.0 / (px_count.max(1) as f64 * 255.0);
    let refl = [
        (sr as f64 * scale) as f32,
        (sg as f64 * scale) as f32,
        (sb as f64 * scale) as f32,
    ];

    let mut out = Vec::with_capacity(VTF_72_HEADER_SIZE + expected);
    let mut hdr = [0u8; VTF_72_HEADER_SIZE];
    hdr[0..4].copy_from_slice(VTF_MAGIC);
    hdr[4..8].copy_from_slice(&7u32.to_le_bytes());
    hdr[8..12].copy_from_slice(&2u32.to_le_bytes());
    hdr[12..16].copy_from_slice(&(VTF_72_HEADER_SIZE as u32).to_le_bytes());
    hdr[16..18].copy_from_slice(&(width as u16).to_le_bytes());
    hdr[18..20].copy_from_slice(&(height as u16).to_le_bytes());
    hdr[20..24].copy_from_slice(&VTF_OVERVIEW_FLAGS.to_le_bytes());
    hdr[24..26].copy_from_slice(&1u16.to_le_bytes());
    hdr[26..28].copy_from_slice(&0u16.to_le_bytes());
    hdr[32..36].copy_from_slice(&refl[0].to_le_bytes());
    hdr[36..40].copy_from_slice(&refl[1].to_le_bytes());
    hdr[40..44].copy_from_slice(&refl[2].to_le_bytes());
    hdr[48..52].copy_from_slice(&1.0f32.to_le_bytes());
    hdr[52..56].copy_from_slice(&FORMAT_BGR888.to_le_bytes());
    hdr[56] = 1;
    hdr[57..61].copy_from_slice(&(-1i32).to_le_bytes());
    hdr[63..65].copy_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&hdr);

    for px in rgb8.chunks_exact(3) {
        out.push(px[2]);
        out.push(px[1]);
        out.push(px[0]);
    }
    Ok(out)
}

/// Single-pass minimap render output bundling RGB8 pixels with analysis telemetry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MinimapRenderResult {
    pub rgb8: Vec<u8>,
    pub size_px: u32,
    pub tunnel_cells: usize,
    pub excluded_skybox_blocks: usize,
}

/// Reusable `512×512` terrain/water analysis cache (~`3.8 MiB`, transient spans already dropped).
///
/// Reusing this cache lets interactive styling/annotation drags re-shade and overlay instantly
/// without re-classifying skybox geometry or re-rasterizing brushes.
pub struct MinimapTerrainCache {
    grid: AnalysisGrid,
    filter: PlayableGeometryFilter,
    tunnel_cells: usize,
    /// `(min_bounds_x, min_bounds_y, max_bounds_x, max_bounds_y)` used to build this cache.
    pub overview_bounds: (f64, f64, f64, f64),
}

impl MinimapTerrainCache {
    /// Count of walkable underground/tunnel cells captured on the `512×512` grid.
    pub fn tunnel_cells(&self) -> usize {
        self.tunnel_cells
    }

    /// Count of 3D-skybox brush blocks excluded while building this cache.
    pub fn excluded_skybox_blocks(&self) -> usize {
        self.filter.excluded_count()
    }
}

/// Build a reusable [`MinimapTerrainCache`] for `map` and `overview` framing bounds.
pub fn build_minimap_terrain_cache(map: &Map, overview: &MinimapOverview) -> MinimapTerrainCache {
    let filter = classify_playable_geometry(map);
    build_cache_with_filter(map, overview, filter)
}

fn build_cache_with_filter(
    map: &Map,
    overview: &MinimapOverview,
    filter: PlayableGeometryFilter,
) -> MinimapTerrainCache {
    let grid = build_analysis_grid(map, overview, &filter);
    let tunnel_cells = grid.tunnel.iter().filter(|&&t| t).count();
    MinimapTerrainCache {
        grid,
        filter,
        tunnel_cells,
        overview_bounds: (
            overview.min_bounds_x,
            overview.min_bounds_y,
            overview.max_bounds_x,
            overview.max_bounds_y,
        ),
    }
}

/// Count walkable underground/tunnel cells detected on the canonical `512×512` minimap grid.
pub fn count_tunnel_cells(map: &Map, overview: &MinimapOverview) -> usize {
    build_minimap_terrain_cache(map, overview).tunnel_cells
}

/// Render a north-up square RGB8 minimap (`size_px × size_px`) matching `overview` bounds.
pub fn render_minimap_rgb(
    map: &Map,
    overview: &MinimapOverview,
    size_px: u32,
    tunnel_layer: bool,
    draw_sector_grid: bool,
) -> Vec<u8> {
    render_minimap_with_stats(map, overview, size_px, tunnel_layer, draw_sector_grid).rgb8
}

/// Render a north-up square minimap computing skybox exclusion and tunnel cells in one pass.
pub fn render_minimap_with_stats(
    map: &Map,
    overview: &MinimapOverview,
    size_px: u32,
    tunnel_layer: bool,
    draw_sector_grid: bool,
) -> MinimapRenderResult {
    let briefing = MapBriefingConfig {
        tunnel_layer,
        draw_sector_grid,
        ..Default::default()
    };
    render_minimap_for_config(map, overview, size_px, &briefing)
}

/// Render a north-up square minimap applying full [`MapBriefingConfig`] styling and annotations.
pub fn render_minimap_for_config(
    map: &Map,
    overview: &MinimapOverview,
    size_px: u32,
    briefing: &MapBriefingConfig,
) -> MinimapRenderResult {
    let cache = build_minimap_terrain_cache(map, overview);
    render_minimap_from_cache(&cache, map, overview, size_px, briefing)
}

pub(crate) fn render_minimap_for_config_with_filter(
    map: &Map,
    overview: &MinimapOverview,
    size_px: u32,
    briefing: &MapBriefingConfig,
    filter: &PlayableGeometryFilter,
) -> MinimapRenderResult {
    let grid = build_analysis_grid(map, overview, filter);
    let tunnel_cells = grid.tunnel.iter().filter(|&&t| t).count();
    render_from_parts(
        &grid,
        filter,
        tunnel_cells,
        map,
        overview,
        size_px,
        briefing,
    )
}

/// Shade and composite a minimap from a prebuilt [`MinimapTerrainCache`] without re-rasterizing geometry.
pub fn render_minimap_from_cache(
    cache: &MinimapTerrainCache,
    map: &Map,
    overview: &MinimapOverview,
    size_px: u32,
    briefing: &MapBriefingConfig,
) -> MinimapRenderResult {
    render_from_parts(
        &cache.grid,
        &cache.filter,
        cache.tunnel_cells,
        map,
        overview,
        size_px,
        briefing,
    )
}

fn render_from_parts(
    grid: &AnalysisGrid,
    filter: &PlayableGeometryFilter,
    tunnel_cells: usize,
    map: &Map,
    overview: &MinimapOverview,
    size_px: u32,
    briefing: &MapBriefingConfig,
) -> MinimapRenderResult {
    let sz_u32 = size_px.max(16);
    let sz = sz_u32 as usize;
    let base_grid_rgb = shade_grid_rgb(grid, overview, &briefing.editor);

    let mut rgb = vec![0u8; sz * sz * 3];
    let scale_inv = if sz > 1 {
        (GRID_RES - 1) as f32 / (sz - 1) as f32
    } else {
        0.0
    };

    for py in 0..sz {
        let gy_f = py as f32 * scale_inv;
        let gy0 = (gy_f.floor() as usize).min(GRID_RES - 1);
        let gy1 = (gy0 + 1).min(GRID_RES - 1);
        let fy = gy_f - gy0 as f32;
        let gn = ((py * GRID_RES) / sz).min(GRID_RES - 1);
        for px in 0..sz {
            let gx_f = px as f32 * scale_inv;
            let gx0 = (gx_f.floor() as usize).min(GRID_RES - 1);
            let gx1 = (gx0 + 1).min(GRID_RES - 1);
            let fx = gx_f - gx0 as f32;

            let i00 = (gy0 * GRID_RES + gx0) * 3;
            let i10 = (gy0 * GRID_RES + gx1) * 3;
            let i01 = (gy1 * GRID_RES + gx0) * 3;
            let i11 = (gy1 * GRID_RES + gx1) * 3;
            let dst = (py * sz + px) * 3;
            for c in 0..3 {
                let top =
                    base_grid_rgb[i00 + c] as f32 * (1.0 - fx) + base_grid_rgb[i10 + c] as f32 * fx;
                let bot =
                    base_grid_rgb[i01 + c] as f32 * (1.0 - fx) + base_grid_rgb[i11 + c] as f32 * fx;
                rgb[dst + c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
            }

            if briefing.tunnel_layer {
                let gx = ((px * GRID_RES) / sz).min(GRID_RES - 1);
                let idx = gn * GRID_RES + gx;
                if grid.tunnel[idx] {
                    let is_edge = gx == 0
                        || gn == 0
                        || gx + 1 == GRID_RES
                        || gn + 1 == GRID_RES
                        || !grid.tunnel[idx - 1]
                        || !grid.tunnel[idx + 1]
                        || !grid.tunnel[idx - GRID_RES]
                        || !grid.tunnel[idx + GRID_RES];
                    let hatch = ((px + py) / ((sz / 256).max(1) * 3)).is_multiple_of(2);
                    let (tint, alpha) = if is_edge {
                        ([110.0, 245.0, 255.0], 0.78)
                    } else if hatch {
                        ([44.0, 212.0, 224.0], 0.56)
                    } else {
                        ([20.0, 152.0, 172.0], 0.38)
                    };
                    blend_pixel(&mut rgb[dst..dst + 3], tint, alpha);
                }
            }
        }
    }

    apply_outer_vignette(&mut rgb, sz);
    draw_world_props(
        &mut rgb,
        sz,
        map,
        overview,
        filter,
        grid,
        briefing.editor.theme,
    );
    draw_zone_and_route_annotations(&mut rgb, sz, overview, &briefing.editor);
    draw_sectors_and_coords(
        &mut rgb,
        sz,
        overview,
        briefing.draw_sector_grid,
        &briefing.editor,
    );
    if briefing.editor.show_markers {
        draw_tactical_markers(&mut rgb, sz, map, overview, filter);
    }
    draw_label_annotations(&mut rgb, sz, overview, &briefing.editor);
    MinimapRenderResult {
        rgb8: rgb,
        size_px: sz_u32,
        tunnel_cells,
        excluded_skybox_blocks: filter.excluded_count(),
    }
}
