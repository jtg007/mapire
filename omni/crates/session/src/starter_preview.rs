//! Top-down preview picture of a starting map, taken from the terrain the map is built from.

use glam::DVec2;
use omni_source::{StarterLayout, StarterTeam};
use omni_terrain::{LandscapeArchetype, generate_landscape_heightfield};

use crate::error::SessionError;
use crate::starter_maps::plan_landscape;
use crate::starter_options::{StarterGround, StarterOptions};

/// Small top-down picture of a starting map, taken from the same terrain the map is built from.
#[derive(Debug, Clone, PartialEq)]
pub struct StarterPreview {
    pub size: usize,
    /// Opaque RGBA8 pixels, north at the top.
    pub rgba: Vec<u8>,
    /// Base positions as `[x, y]` in `0..1`, `y` pointing down: Brenodi Empire, Northern Faction.
    pub bases: [[f32; 2]; 2],
    pub nodes: Vec<[f32; 2]>,
}

/// Terrain samples per side for a preview picture.
const PREVIEW_GRID: usize = 129;

/// Renders the picture shown in the start map selection.
pub fn starter_preview(opts: &StarterOptions, size: usize) -> Result<StarterPreview, SessionError> {
    let size = size.clamp(16, 256);
    let half = opts.span_hu() * 0.5;
    let span = half * 2.0;
    let (field, layout, water_z, colors) = match opts.ground {
        StarterGround::Flat => (
            None,
            StarterLayout::flat_arena(half),
            None,
            [[96.0, 100.0, 108.0]; 3],
        ),
        StarterGround::Landscape(a) => {
            let mut plan = plan_landscape(opts, a);
            // The picture is small, so a coarser grid shows the same terrain much sooner.
            plan.cfg.width = PREVIEW_GRID;
            plan.cfg.height = PREVIEW_GRID;
            plan.cfg.erosion.droplets = 0;
            let (hf, _) =
                generate_landscape_heightfield(&plan.cfg).map_err(SessionError::InvalidConfig)?;
            (Some(hf), plan.layout, plan.water_z, preview_colors(a))
        }
    };
    let (lo, hi) = field.as_ref().map_or((0.0, 1.0), |f| f.min_max_height());
    let mut rgba = Vec::with_capacity(size * size * 4);
    for row in 0..size {
        let y = half - (row as f64 + 0.5) / size as f64 * span;
        for col in 0..size {
            let x = (col as f64 + 0.5) / size as f64 * span - half;
            let rgb = match &field {
                None => {
                    // Measuring grid like the arena floor: one line per 1024 HU.
                    let cell = span / size as f64;
                    let line = x.rem_euclid(1024.0) < cell || y.rem_euclid(1024.0) < cell;
                    colors[0].map(|c| if line { c * 0.78 } else { c })
                }
                Some(hf) => {
                    let z = hf.sample_height(x, y);
                    let n = hf.sample_normal(x, y);
                    let slope = hf.sample_slope_deg(x, y);
                    let t = ((z - lo) / (hi - lo).max(1.0)).clamp(0.0, 1.0);
                    let steep = ((slope - 24.0) / 18.0).clamp(0.0, 1.0);
                    let light = (0.62 - 0.55 * n.x + 0.55 * n.y).clamp(0.35, 1.25);
                    let ground = mix(mix(colors[0], colors[1], t), colors[2], steep);
                    match water_z {
                        Some(w) if z < w => {
                            let depth = ((w - z) / 160.0).clamp(0.0, 1.0);
                            mix([92.0, 150.0, 172.0], [34.0, 82.0, 118.0], depth)
                        }
                        _ => ground.map(|c| c * light),
                    }
                }
            };
            rgba.extend(rgb.map(|c| c.round().clamp(0.0, 255.0) as u8));
            rgba.push(255);
        }
    }
    let to_picture = |p: DVec2| [((p.x + half) / span) as f32, ((half - p.y) / span) as f32];
    Ok(StarterPreview {
        size,
        rgba,
        bases: [StarterTeam::Imp, StarterTeam::Nf]
            .map(|t| to_picture(layout.bases[usize::from(t == StarterTeam::Nf)])),
        nodes: layout
            .nodes
            .iter()
            .map(|n| to_picture(n.origin.truncate()))
            .collect(),
    })
}

/// Low ground, high ground and cliff color per landscape.
const fn preview_colors(archetype: LandscapeArchetype) -> [[f64; 3]; 3] {
    match archetype {
        LandscapeArchetype::Canyon => [
            [168.0, 138.0, 98.0],
            [186.0, 160.0, 122.0],
            [116.0, 92.0, 70.0],
        ],
        LandscapeArchetype::Coast => [
            [198.0, 182.0, 134.0],
            [98.0, 126.0, 72.0],
            [112.0, 106.0, 94.0],
        ],
        LandscapeArchetype::Islands => [
            [206.0, 190.0, 142.0],
            [84.0, 132.0, 74.0],
            [116.0, 110.0, 96.0],
        ],
        LandscapeArchetype::Highlands => [
            [100.0, 122.0, 70.0],
            [138.0, 146.0, 112.0],
            [104.0, 100.0, 90.0],
        ],
        LandscapeArchetype::Mesa => [
            [196.0, 142.0, 96.0],
            [178.0, 104.0, 70.0],
            [128.0, 72.0, 52.0],
        ],
        LandscapeArchetype::MountainFortress => [
            [104.0, 116.0, 84.0],
            [158.0, 158.0, 152.0],
            [96.0, 96.0, 98.0],
        ],
    }
}

fn mix(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t)
}
