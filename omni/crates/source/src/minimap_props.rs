//! Real `prop_static` / `prop_dynamic` / `prop_physics` forest, bush, boulder, and cover rendering.
//! Pure algebraic distance/lighting math (zero trig) keeps Linux and Windows output identical.

use omni_map::{Entity, Map};
use std::f32::consts::FRAC_1_SQRT_2;

use crate::map_config::MinimapTheme;
use crate::minimap_draw::blend_pixel;
use crate::minimap_grid::AnalysisGrid;
use crate::minimap_render::GRID_RES;
use crate::release::MinimapOverview;
use crate::release_skybox::PlayableGeometryFilter;

#[derive(Clone, Copy)]
enum Kind {
    Tree,
    Bush,
    Rock,
    Cover,
}

/// Composite terrain-anchored trees, bushes, rocks/boulders, and cover silhouettes onto `rgb`.
pub(crate) fn draw_world_props(
    rgb: &mut [u8],
    sz: usize,
    map: &Map,
    overview: &MinimapOverview,
    filter: &PlayableGeometryFilter,
    grid: &AnalysisGrid,
    theme: MinimapTheme,
) {
    if sz < 16 || map.entities.is_empty() {
        return;
    }
    let sx = (overview.max_bounds_x - overview.min_bounds_x).max(1.0);
    let sy = (overview.min_bounds_y - overview.max_bounds_y).max(1.0);
    let (s, px_hu) = (
        (sz as f32 / 1024.0).max(0.25),
        (sz - 1) as f32 / sx.max(sy) as f32,
    );
    let mut props: Vec<(Kind, f32, f32, f32, f32)> = Vec::new();
    for ent in &map.entities {
        let cls = ent.classname.to_ascii_lowercase();
        if !matches!(
            cls.as_str(),
            "prop_static" | "prop_dynamic" | "prop_physics"
        ) {
            continue;
        }
        let Some(o) = ent
            .origin()
            .filter(|p| !filter.is_inside_excluded_skybox(*p))
        else {
            continue;
        };
        let (u, v) = (
            (o.x - overview.min_bounds_x) / sx,
            (overview.min_bounds_y - o.y) / sy,
        );
        if !(-0.04..=1.04).contains(&u) || !(-0.04..=1.04).contains(&v) {
            continue;
        }
        let gx = (u * GRID_RES as f64)
            .floor()
            .clamp(0.0, (GRID_RES - 1) as f64) as usize;
        let gy = (v * GRID_RES as f64)
            .floor()
            .clamp(0.0, (GRID_RES - 1) as f64) as usize;
        let gidx = gy * GRID_RES + gx;
        if grid.has_water[gidx]
            && (!grid.has_solid[gidx] || o.z < f64::from(grid.water_z[gidx]) - 8.0)
        {
            continue;
        }
        let Some(kind) = prop_ci(ent, "model").and_then(|m| classify(&m.to_ascii_lowercase()))
        else {
            continue;
        };
        let sc = prop_ci(ent, "modelscale")
            .or_else(|| prop_ci(ent, "uniformscale"))
            .and_then(|t| t.trim().parse::<f32>().ok())
            .filter(|x| x.is_finite() && *x > 0.0)
            .unwrap_or(1.0)
            .clamp(0.25, 4.0);
        let h = hash_origin(o.x, o.y);
        let jit = 0.88 + (h & 0xFF) as f32 / 255.0 * 0.24;
        let var = ((h >> 8) & 0xFF) as f32 / 255.0 * 0.16 - 0.08;
        let (hu, lo, hi, mpx) = match kind {
            Kind::Tree => (72.0 * jit, 1.6, 8.5, 1.4),
            Kind::Bush => (36.0 * jit, 1.2, 4.5, 1.1),
            Kind::Rock => (64.0 * jit, 1.5, 7.0, 1.3),
            Kind::Cover => (42.0, 1.5, 5.5, 1.3),
        };
        let r = (hu * sc * px_hu).clamp(lo * s, hi * s).max(mpx);
        props.push((
            kind,
            (u * (sz - 1) as f64) as f32,
            (v * (sz - 1) as f64) as f32,
            r,
            var,
        ));
    }
    let each_px = |rgb: &mut [u8], cx: f32, cy: f32, pad: f32, f: &dyn Fn(&mut [u8], f32, f32)| {
        let hi = (sz - 1) as f32;
        let (x0, x1) = (
            (cx - pad).max(0.0) as usize,
            (cx + pad).ceil().min(hi).max(0.0) as usize,
        );
        let (y0, y1) = (
            (cy - pad).max(0.0) as usize,
            (cy + pad).ceil().min(hi).max(0.0) as usize,
        );
        for py in y0..=y1 {
            let dy = py as f32 + 0.5 - cy;
            for px in x0..=x1 {
                f(
                    &mut rgb[(py * sz + px) * 3..][..3],
                    px as f32 + 0.5 - cx,
                    dy,
                );
            }
        }
    };
    // Pass 1: SE cast shadows so canopies never darken neighboring lit tops.
    for &(kind, cx, cy, r, _) in &props {
        let sh = match kind {
            Kind::Tree => Some((1.5 * s, 1.8 * s, r * 1.05, 0.34)),
            Kind::Rock => Some((1.1 * s, 1.3 * s, r * 0.98, 0.26)),
            _ => None,
        };
        if let Some((ox, oy, sr, a)) = sh {
            each_px(rgb, cx + ox, cy + oy, sr + 1.2, &|dst, dx, dy| {
                let cov = ((sr + 0.8 - (dx * dx + dy * dy).sqrt()) / 1.4).clamp(0., 1.) * a;
                if cov > 0.004 {
                    blend_pixel(dst, [8., 12., 10.], cov);
                }
            });
        }
    }
    let (dk, ow) = (theme == MinimapTheme::TacticalDark, (0.9 * s).max(0.7));
    // Pass 2: lit canopies, faceted octagon rocks, and dark-outlined cover silhouettes.
    for &(kind, cx, cy, r, var) in &props {
        if matches!(kind, Kind::Cover) {
            let base = if dk {
                [96., 102., 108.]
            } else {
                [142., 144., 146.]
            };
            let (half, outer) = (r * 0.85, r * 0.85 + ow);
            each_px(rgb, cx, cy, outer + 0.8, &|dst, dx, dy| {
                let d = dx.abs().max(dy.abs());
                if d <= outer + 0.5 {
                    blend_pixel(dst, [22., 24., 28.], (outer + 0.5 - d).clamp(0., 1.) * 0.86);
                    let fc = (half + 0.5 - d).clamp(0., 1.) * 0.94;
                    if fc > 0.004 {
                        blend_pixel(dst, base, fc);
                    }
                }
            });
            continue;
        }
        let (base, a, rim, oct) = match (kind, dk) {
            (Kind::Tree, true) => ([24., 42., 30.], 0.94, 0.28, false),
            (Kind::Tree, false) => ([36., 62., 34.], 0.94, 0.28, false),
            (Kind::Bush, true) => ([30., 50., 30.], 0.84, 0.22, false),
            (Kind::Bush, false) => ([48., 74., 38.], 0.84, 0.22, false),
            (Kind::Rock, true) => ([68., 74., 82.], 0.95, 0.34, true),
            _ => ([102., 106., 112.], 0.95, 0.34, true),
        };
        let (inv, lim) = (1.0 / r.max(0.1), if oct { r * 0.92 } else { r });
        each_px(rgb, cx, cy, r + 1.2, &|dst, dx, dy| {
            let d = if oct {
                dx.abs()
                    .max(dy.abs())
                    .max((dx.abs() + dy.abs()) * FRAC_1_SQRT_2)
            } else {
                (dx * dx + dy * dy).sqrt()
            };
            let cov = (lim + 0.55 - d).clamp(0., 1.) * a;
            if cov > 0.004 {
                let nw = ((-dx - dy) * inv * FRAC_1_SQRT_2).clamp(-1., 1.);
                let k =
                    (1. + var + nw * 0.23) * (1. - ((d * inv - 0.63) / 0.32).clamp(0., 1.) * rim);
                blend_pixel(dst, base.map(|v| (v * k).clamp(0., 255.)), cov);
            }
        });
    }
}

fn prop_ci<'a>(e: &'a Entity, k: &str) -> Option<&'a str> {
    e.properties
        .iter()
        .find(|(pk, _)| pk.eq_ignore_ascii_case(k))
        .map(|(_, v)| v.as_str())
}

fn classify(m: &str) -> Option<Kind> {
    let any = |words: &str| words.split(' ').any(|k| m.contains(k));
    // Check rocks & bushes before `foliage` so `props_foliage/lake/rocklarge_a.mdl` stays Rock.
    if any("rock boulder cliff stone crag rubble") {
        Some(Kind::Rock)
    } else if any("bush shrub fern hedge grass_clump bramble") {
        Some(Kind::Bush)
    } else if any(
        "tree pine spruce oak birch palm cypress fir willow maple redwood poplar deadtree foliage",
    ) {
        Some(Kind::Tree)
    } else if any(
        "bunker wall barrier sandbag crate container tower shed house building bridge tank wreck radar",
    ) {
        Some(Kind::Cover)
    } else {
        None
    }
}

#[inline]
fn hash_origin(x: f64, y: f64) -> u32 {
    let mut h = (x.round() as i32 as u32).wrapping_mul(0x9E37_79B9)
        ^ (y.round() as i32 as u32).wrapping_mul(0x85EB_CA6B);
    h = (h ^ (h >> 16)).wrapping_mul(0xC2B2_AE35);
    h ^ (h >> 16)
}
