//! Atomic 1-step Undoable river builder for the Terrain tool's live 3D `River` (`Fluss`) brush.
//!
//! Computes a Source-valid horizontal water plane, raises low outer perimeter terrain so zero
//! straight water-box edges poke above ground, lowers overlapping hidden VIS-sealing ground blocks,
//! cuts hills back to even valley sides, carves, smooths and paints the drawn winding riverbed, and fills
//! the channel with Source water. The flat floor of a starting map becomes terrain first.

use glam::{DVec2, DVec3};
use omni_session::{
    Block, BlockSpec, Command, DEFAULT_WATER_MATERIAL, Entity, Map, PositionSpec, SculptBrushKind,
    SculptStrokeSpec, Session, TERRAIN_FILL_PREFIX, TERRAIN_SEAL_NAME, ValleyBank, WaterVolumeSpec,
    block_has_displacement, collect_structure_footprints, extend_starter_sky_walls_down_cmds,
    flat_floor_area, flat_floor_to_terrain_cmds, sample_displacement_height_and_normal_at,
    valley_bank_strokes,
};

pub(crate) const RIVER_STEP_HU: f64 = 320.0;
pub(crate) const COLOR_RIVER: [f32; 4] = [0.22, 0.78, 0.98, 0.95];
pub(crate) const DEFAULT_RIVER_WIDTH_HU: f64 = 560.0;
pub(crate) const DEFAULT_RIVER_DEPTH_HU: f64 = 36.0;

const MIN_RIVER_LENGTH_HU: f64 = 192.0;
const RESAMPLE_STEP_HU: f64 = 128.0;
const BERM_SCAN_STEP_HU: f64 = 192.0;
/// Sides of a valley through a hill: too steep to climb, so that the hill stays out of bounds, and
/// flat enough that the ground has no jagged folds with dark shadows.
const VALLEY_SLOPE_DEG: f64 = 60.0;
/// Ground around a building that a valley leaves alone.
const KEEP_MARGIN_HU: f64 = 128.0;

/// Why no river could be dug, as `(German, English)`.
pub(crate) type RiverProblem = (&'static str, &'static str);

const TOO_SHORT: RiverProblem = (
    "Fluss: Die Linie ist zu kurz. Ziehe mit gedrückter Maustaste eine längere Linie.",
    "River: The line is too short. Hold the mouse button and drag a longer line.",
);
const NO_TERRAIN: RiverProblem = (
    "Fluss: Dieser Boden lässt sich nicht formen. Wähle ihn aus und klicke auf „Block in \
     Gelände umwandeln“, oder füge eine Landschaft ein.",
    "River: This ground cannot be shaped. Select it and click \"Turn Block into Terrain\", or \
     insert a landscape.",
);

/// The commands for a river along `line` as one undoable step, returning `(commands, water_z)`.
pub(crate) fn river_step(
    sess: &Session,
    line: &[DVec3],
    width_hu: f64,
    depth_hu: f64,
    water_material: &str,
) -> Result<(Vec<Command>, f64), RiverProblem> {
    let length: f64 = line
        .windows(2)
        .map(|w| w[0].truncate().distance(w[1].truncate()))
        .sum();
    if length < MIN_RIVER_LENGTH_HU {
        return Err(TOO_SHORT);
    }
    let dig = |map: &Map| river_commands(map, line, width_hu, depth_hu, water_material);
    let map = sess.map();
    let on_flat_floor = flat_floor_area(map).is_some()
        && line.iter().any(|p| {
            sample_displacement_height_and_normal_at(&map.blocks, p.x, p.y, None).is_none()
        });
    if on_flat_floor && let Ok(mut commands) = flat_floor_to_terrain_cmds(map) {
        // A preview of the new terrain has the same block names as the real step will create.
        let (preview, _) = sess.history().apply(&commands).map_err(|_| NO_TERRAIN)?;
        let (river, water_z) = dig(preview.map()).ok_or(NO_TERRAIN)?;
        commands.extend(river);
        return Ok((commands, water_z));
    }
    dig(map).ok_or(NO_TERRAIN)
}

/// Builds the complete 1-step Undoable command batch that carves the drawn river channel and
/// fills it with Source water, returning `(commands, water_z)`.
pub(crate) fn river_commands(
    map: &Map,
    line: &[DVec3],
    width_hu: f64,
    depth_hu: f64,
    water_material: &str,
) -> Option<(Vec<Command>, f64)> {
    if line.len() < 2 {
        return None;
    }
    let raw: Vec<DVec2> = line.iter().map(|p| p.truncate()).collect();
    let total_len: f64 = raw.windows(2).map(|w| w[0].distance(w[1])).sum();
    if total_len < MIN_RIVER_LENGTH_HU {
        return None;
    }

    let width = width_hu.clamp(256.0, 1024.0);
    let depth = depth_hu.clamp(16.0, 128.0);
    let pts = resample_polyline(&raw, RESAMPLE_STEP_HU);

    let (disp_min, disp_max) = displacement_xy_bounds(&map.blocks)?;
    let (mut s_min, mut s_max) = (DVec2::splat(f64::INFINITY), DVec2::splat(f64::NEG_INFINITY));
    for &p in &pts {
        s_min = s_min.min(p);
        s_max = s_max.max(p);
    }
    let pad = width * 0.65 + 96.0;
    let min_xy = [
        (s_min.x - pad).max(disp_min.x + 32.0),
        (s_min.y - pad).max(disp_min.y + 32.0),
    ];
    let max_xy = [
        (s_max.x + pad).min(disp_max.x - 32.0),
        (s_max.y + pad).min(disp_max.y - 32.0),
    ];
    if max_xy[0] <= min_xy[0] + 64.0 || max_xy[1] <= min_xy[1] + 64.0 {
        return None;
    }

    let height_at =
        |x, y| sample_displacement_height_and_normal_at(&map.blocks, x, y, None).map(|(z, _)| z);
    let (mut low_z, mut high_z) = (f64::INFINITY, f64::NEG_INFINITY);
    for z in pts.iter().filter_map(|p| height_at(p.x, p.y)) {
        (low_z, high_z) = (low_z.min(z), high_z.max(z));
    }
    if !low_z.is_finite() {
        low_z = line[0].z;
    }
    // On level ground the water lies deep enough that its square edge stays below the ground by
    // itself, and nothing has to be raised around the river.
    let level = high_z - low_z <= LEVEL_GROUND_HU
        && scan_points(min_xy, max_xy)
            .all(|(x, y)| height_at(x, y).is_none_or(|z| z >= low_z - LEVEL_GROUND_HU * 0.5));
    let below = if level { BERM_HU + 4.0 } else { 4.0 };
    let water_z = ((low_z - below) / 4.0).floor() * 4.0;
    let bed_z = water_z - depth;

    let mut commands = Vec::new();

    // 1. Gently raise low depressions outside the carved channel so 100% of the rectangular water
    //    volume perimeter remains buried underground (zero exposed square water edges), while never
    //    pushing berm earth up into nearby dry buildings or their entry stairs.
    let berm_pts = collect_perimeter_berm_samples(
        &map.blocks,
        &map.entities,
        &pts,
        min_xy,
        max_xy,
        width,
        water_z,
    );
    if !berm_pts.is_empty() {
        commands.push(Command::SculptDisplacement {
            stroke: SculptStrokeSpec {
                brush: SculptBrushKind::Flatten,
                samples: berm_pts,
                radius_hu: BERM_RADIUS_HU,
                strength_hu: 96.0,
                falloff: 0.70,
                target_z: Some(water_z + 36.0),
                target_ids: Vec::new(),
                brush_normal: None,
                target_alpha: None,
                biome_slope_deg: None,
            },
            auto_stitch: true,
            reground_entities: true,
        });
    }

    let bottom_z = (((bed_z - 96.0).min(water_z - 96.0)) / 16.0).floor() * 16.0;

    // 2. Lower any hidden `terrain_seal` / `terrain_fill_*` VIS blocks overlapping the dug channel
    //    so they never poke into the riverbed as an invisible floor in-game AND keep `terrain_seal`
    //    strictly below `bottom_z` with extended perimeter skybox walls (zero void leak).
    //    This comes before the digging, which removes such blocks by itself where they stick out.
    append_lowered_seal_commands(map, min_xy, max_xy, bed_z, bottom_z, &mut commands);

    // 3. Cut hills beside the channel back to even slopes, but take no ground from under buildings.
    let bank = ValleyBank {
        half_width_hu: width * 0.5,
        foot_z: water_z + 24.0,
        slope_deg: VALLEY_SLOPE_DEG,
    };
    let strokes = valley_bank_strokes(&map.blocks, &pts, bank, &kept_ground(map));
    commands.extend(strokes.iter().map(|stroke| Command::SculptDisplacement {
        stroke: stroke.clone(),
        auto_stitch: true,
        reground_entities: true,
    }));

    // 4. Carve and smooth the winding riverbed to `bed_z`.
    let carve_samples: Vec<[f64; 3]> = pts.iter().map(|p| [p.x, p.y, bed_z]).collect();
    let carve_radius = (width * 0.56).max(160.0);
    for _ in 0..3 {
        commands.push(Command::SculptDisplacement {
            stroke: SculptStrokeSpec {
                brush: SculptBrushKind::Flatten,
                samples: carve_samples.clone(),
                radius_hu: carve_radius,
                strength_hu: 104.0,
                falloff: 0.60,
                target_z: Some(bed_z),
                target_ids: Vec::new(),
                brush_normal: None,
                target_alpha: None,
                biome_slope_deg: None,
            },
            auto_stitch: true,
            reground_entities: true,
        });
    }
    commands.push(Command::SculptDisplacement {
        stroke: SculptStrokeSpec {
            brush: SculptBrushKind::Smooth,
            samples: carve_samples,
            radius_hu: (width * 0.68).max(192.0),
            strength_hu: 28.0,
            falloff: 0.70,
            target_z: None,
            target_ids: Vec::new(),
            brush_normal: None,
            target_alpha: None,
            biome_slope_deg: None,
        },
        auto_stitch: true,
        reground_entities: true,
    });

    // 5. Paint what was dug like the rest of the landscape: rock on the steep sides, no grass below
    //    the water, and no rock left on ground that is flat now.
    let bed = SculptStrokeSpec {
        brush: SculptBrushKind::GroundCover,
        samples: pts.iter().map(|p| [p.x, p.y, bed_z]).collect(),
        radius_hu: carve_radius * 1.25,
        strength_hu: 64.0,
        falloff: 0.2,
        target_z: Some(water_z),
        target_ids: Vec::new(),
        brush_normal: None,
        target_alpha: None,
        biome_slope_deg: None,
    };
    let sides = strokes.into_iter().map(|side| SculptStrokeSpec {
        samples: side.samples,
        radius_hu: side.radius_hu + 64.0,
        falloff: 0.1,
        ..bed.clone()
    });
    let cover: Vec<SculptStrokeSpec> = sides.chain([bed.clone()]).collect();
    commands.extend(cover.into_iter().map(|stroke| Command::SculptDisplacement {
        stroke,
        auto_stitch: true,
        reground_entities: false,
    }));

    // 6. Fill the carved winding riverbed with Source water + shoreline blend + cubemap binding.
    let mat = if water_material.trim().is_empty() {
        DEFAULT_WATER_MATERIAL.to_owned()
    } else {
        water_material.to_owned()
    };
    commands.push(Command::CreateWaterVolume {
        spec: WaterVolumeSpec {
            name: None,
            min_xy,
            max_xy,
            water_z,
            bottom_z,
            water_material: mat,
            blend_shoreline_alpha: true,
            emit_shoreline_overlays: false,
            bind_cubemaps: true,
        },
    });

    Some((commands, water_z))
}

/// Areas whose ground carries a building or something else that needs level ground.
fn kept_ground(map: &Map) -> Vec<(DVec2, DVec2)> {
    let mut kept: Vec<(DVec2, DVec2)> =
        collect_structure_footprints(&map.blocks, &map.entities, &[])
            .into_iter()
            .map(|fp| (fp.min.truncate(), fp.max.truncate()))
            .filter(|(lo, hi)| (*hi - *lo).max_element() < 4096.0)
            .collect();
    for e in &map.entities {
        let class = e.classname.as_str();
        let radius = if class.starts_with("emp_building_") {
            380.0
        } else if class == "emp_resource_point"
            || class.ends_with("_commander")
            || class.contains("info_player")
        {
            128.0
        } else {
            continue;
        };
        if let Some(at) = e.origin() {
            let at = at.truncate();
            kept.push((at - radius, at + radius));
        }
    }
    kept.iter()
        .map(|&(lo, hi)| (lo - KEEP_MARGIN_HU, hi + KEEP_MARGIN_HU))
        .collect()
}

fn resample_polyline(raw: &[DVec2], step: f64) -> Vec<DVec2> {
    let mut out = vec![raw[0]];
    for seg in raw.windows(2) {
        let len = seg[0].distance(seg[1]);
        let n = (len / step).ceil().max(1.0) as usize;
        for i in 1..=n {
            out.push(seg[0].lerp(seg[1], i as f64 / n as f64));
        }
    }
    out
}

fn displacement_xy_bounds(blocks: &[Block]) -> Option<(DVec2, DVec2)> {
    let (mut mn, mut mx, mut any) = (
        DVec2::splat(f64::INFINITY),
        DVec2::splat(f64::NEG_INFINITY),
        false,
    );
    for bb in blocks
        .iter()
        .filter(|b| block_has_displacement(b))
        .filter_map(|b| b.bounds().ok())
    {
        mn = mn.min(bb.min.truncate());
        mx = mx.max(bb.max.truncate());
        any = true;
    }
    any.then_some((mn, mx))
}

const BERM_RADIUS_HU: f64 = 384.0;
/// Ground this far above the water safely hides the square edge of the water block.
const BERM_HU: f64 = 28.0;
/// Ground with smaller differences in height counts as level.
const LEVEL_GROUND_HU: f64 = 8.0;

fn collect_perimeter_berm_samples(
    blocks: &[Block],
    entities: &[Entity],
    pts: &[DVec2],
    min_xy: [f64; 2],
    max_xy: [f64; 2],
    width_hu: f64,
    water_z: f64,
) -> Vec<[f64; 3]> {
    let clear_r = width_hu * 0.72;
    let dry_structures: Vec<(DVec2, DVec2)> = collect_structure_footprints(blocks, entities, &[])
        .into_iter()
        .filter(|fp| {
            let sz = fp.max - fp.min;
            sz.x < 4096.0 && sz.y < 4096.0 && fp.floor_z >= water_z + 8.0
        })
        .map(|fp| (fp.min.truncate(), fp.max.truncate()))
        .collect();
    let mut out = Vec::new();
    for (x, y) in scan_points(min_xy, max_xy) {
        let q = DVec2::new(x, y);
        if dist_to_polyline(q, pts) <= clear_r {
            continue;
        }
        if dry_structures
            .iter()
            .any(|&(lo, hi)| box_dist_2d(q, lo, hi) < BERM_RADIUS_HU + 32.0)
        {
            continue;
        }
        if let Some((z, _)) = sample_displacement_height_and_normal_at(blocks, x, y, None)
            && z < water_z + BERM_HU
        {
            out.push([x, y, water_z + 36.0]);
        }
    }
    out
}

/// Points all over the water area and a little beyond.
fn scan_points(min_xy: [f64; 2], max_xy: [f64; 2]) -> impl Iterator<Item = (f64, f64)> {
    let x0 = min_xy[0] - 96.0;
    let x1 = max_xy[0] + 96.0;
    let y0 = min_xy[1] - 96.0;
    let y1 = max_xy[1] + 96.0;
    let nx = ((x1 - x0) / BERM_SCAN_STEP_HU).ceil().max(1.0) as usize;
    let ny = ((y1 - y0) / BERM_SCAN_STEP_HU).ceil().max(1.0) as usize;
    (0..=nx).flat_map(move |ix| {
        let x = x0 + (x1 - x0) * (ix as f64 / nx as f64);
        (0..=ny).map(move |iy| (x, y0 + (y1 - y0) * (iy as f64 / ny as f64)))
    })
}

fn box_dist_2d(p: DVec2, min: DVec2, max: DVec2) -> f64 {
    let q = (p - (min + max) * 0.5).abs() - (max - min) * 0.5;
    q.max(DVec2::ZERO).length() + q.x.max(q.y).min(0.0)
}

fn dist_to_polyline(q: DVec2, pts: &[DVec2]) -> f64 {
    let mut best = f64::INFINITY;
    for seg in pts.windows(2) {
        let ab = seg[1] - seg[0];
        let l2 = ab.length_squared();
        let t = if l2 > 1e-9 {
            ((q - seg[0]).dot(ab) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        best = best.min(q.distance(seg[0] + ab * t));
    }
    best
}

fn append_lowered_seal_commands(
    map: &Map,
    min_xy: [f64; 2],
    max_xy: [f64; 2],
    bed_z: f64,
    water_bottom_z: f64,
    commands: &mut Vec<Command>,
) {
    let new_top = (((bed_z - 32.0).min(water_bottom_z).min(-64.0)) / 16.0).floor() * 16.0;
    let mut lowest_seal_bot = f64::INFINITY;
    for b in &map.blocks {
        let Some(name) = b.name.as_deref() else {
            continue;
        };
        if name != TERRAIN_SEAL_NAME && !name.starts_with(TERRAIN_FILL_PREFIX) {
            continue;
        }
        let Ok(bb) = b.bounds() else {
            continue;
        };
        let overlaps_xy = bb.max.x >= min_xy[0]
            && bb.min.x <= max_xy[0]
            && bb.max.y >= min_xy[1]
            && bb.min.y <= max_xy[1];
        if overlaps_xy && (bb.max.z > bed_z - 24.0 || bb.min.z > water_bottom_z - 16.0) {
            let new_bot =
                ((new_top - 64.0).min(water_bottom_z - 16.0).min(bb.min.z) / 16.0).floor() * 16.0;
            if name == TERRAIN_SEAL_NAME {
                lowest_seal_bot = lowest_seal_bot.min(new_bot);
            }
            commands.push(Command::Delete {
                target: b.id.clone(),
            });
            commands.push(Command::Block {
                name: Some(name.to_owned()),
                shape: BlockSpec::Bounds {
                    min: PositionSpec::absolute(bb.min.x, bb.min.y, new_bot),
                    max: PositionSpec::absolute(bb.max.x, bb.max.y, new_top),
                    material: Some("TOOLS/TOOLSNODRAW".to_owned()),
                },
            });
        }
    }
    if lowest_seal_bot.is_finite() {
        commands.extend(extend_starter_sky_walls_down_cmds(map, lowest_seal_bot));
    }
}
