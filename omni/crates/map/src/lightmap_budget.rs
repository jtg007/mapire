//! Selectable adaptive lightmap density presets & pre-compile BSP lightmap budget estimation.
//!
//! Spends dense luxels (`4`–`8 HU`) on close-up infantry/interior faces while coarsening giant
//! exterior walls (`>= 1024 HU`), open terrain displacements (`32 HU`), and unreachable roofs
//! (`32`–`64 HU`), preserving 1:16 3D-skybox authored scales and clamping brushes `<= 126` and
//! displacements `<= 124` luxels.

use std::collections::BTreeSet;

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::block_has_displacement;
use crate::disp_stitch::sample_displacement_height_at;
use crate::disp_water::is_water_material;
use crate::lightmap_smooth::{
    LightmapOptReport, MAX_SOURCE_LUXELS_PER_FACE, estimate_roof_elevation, face_axis_spans,
    face_luxel_dimensions, has_spawn_on_face, is_tool_lightmap_material, z_range,
};
use crate::model::{Block, Map};
use crate::skybox_ring_geom::is_skybox_ring_block;

/// Source VBSP displacement hard cap (`MAX_DISP_LIGHTMAP_DIM_WITHOUT_BORDER = 125`, guarded at `124`).
pub const MAX_DISP_LUXELS_PER_FACE: f64 = 124.0;

/// Approximate Source SDK 2013 DX9 lightmap atlas page size (`1024 × 512 × 4 B` RGBE = `2 MiB`).
pub const SOURCE_LIGHTMAP_PAGE_BYTES: f64 = 1024.0 * 512.0 * 4.0;

const EXT_LIGHTMAP_TIERS: [u32; 8] = [4, 8, 16, 32, 64, 128, 256, 512];
const ROOF_NORMAL_Z_THRESHOLD: f64 = 0.7;
const ROOF_OFFSET_ABOVE_GROUND_HU: f64 = 192.0;
const LARGE_WALL_SPAN_HU: f64 = 1024.0;

/// Selectable adaptive lightmap resolution strategy (applied via Face Edit or non-destructively
/// onto the staged compile VMF without modifying the user's authored map).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightmapQualityPreset {
    #[default]
    KeepManual,
    Performance64p,
    AaaBalanced,
    CrispHero,
}

impl LightmapQualityPreset {
    pub const ALL: [Self; 4] = [
        Self::KeepManual,
        Self::Performance64p,
        Self::AaaBalanced,
        Self::CrispHero,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KeepManual => "keep_manual",
            Self::Performance64p => "performance_64p",
            Self::AaaBalanced => "aaa_balanced",
            Self::CrispHero => "crisp_hero",
        }
    }
}

/// High-level FPS & BSP-size safety classification for estimated lightmap memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightmapBudgetGrade {
    Optimal,
    Moderate,
    Heavy,
}

/// Pure-math pre-compile estimate of Source BSP lightmap footprint across all visible faces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LightmapBudgetEstimate {
    pub lightmapped_faces: usize,
    pub total_luxels: u64,
    pub faces_over_limit: usize,
    /// Estimated single-pass (LDR or HDR) memory in MiB (`10 B/luxel` mixed bumped/unbumped avg).
    pub estimated_pass_mb: f64,
    /// Estimated combined LDR + HDR BSP lump footprint in MiB (`2 × estimated_pass_mb`).
    pub estimated_ldr_hdr_mb: f64,
    /// Estimated runtime Source DX9 `1024 × 512` lightmap atlas pages (`ceil(pass / 2 MiB)`).
    pub estimated_pages: u32,
    pub fine_faces_le8: usize,
    pub standard_faces_16: usize,
    pub coarse_faces_32: usize,
    pub ultra_coarse_faces_ge64: usize,
    pub grade: LightmapBudgetGrade,
}

#[derive(Clone, Copy)]
struct TierPolicy {
    hero_max_span_hu: f64,
    hero_scale: u32,
    detail_max_span_hu: f64,
    detail_scale: u32,
    standard_scale: u32,
    large_wall_scale: u32,
    displacement_scale: u32,
    roof_small_scale: u32,
    roof_large_scale: u32,
}

impl LightmapQualityPreset {
    const fn policy(self) -> Option<TierPolicy> {
        match self {
            Self::KeepManual => None,
            Self::Performance64p => Some(TierPolicy {
                hero_max_span_hu: 0.0,
                hero_scale: 16,
                detail_max_span_hu: 128.0,
                detail_scale: 16,
                standard_scale: 16,
                large_wall_scale: 32,
                displacement_scale: 32,
                roof_small_scale: 64,
                roof_large_scale: 64,
            }),
            Self::AaaBalanced => Some(TierPolicy {
                hero_max_span_hu: 0.0,
                hero_scale: 8,
                detail_max_span_hu: 192.0,
                detail_scale: 8,
                standard_scale: 16,
                large_wall_scale: 32,
                displacement_scale: 32,
                roof_small_scale: 32,
                roof_large_scale: 64,
            }),
            Self::CrispHero => Some(TierPolicy {
                hero_max_span_hu: 96.0,
                hero_scale: 4,
                detail_max_span_hu: 256.0,
                detail_scale: 8,
                standard_scale: 16,
                large_wall_scale: 16,
                displacement_scale: 16,
                roof_small_scale: 32,
                roof_large_scale: 64,
            }),
        }
    }
}

/// Returns the smallest power-of-two scale `>= preferred.max(4)` keeping
/// `(max_span / scale + 1.0) <= max_luxels`.
pub fn min_safe_lightmap_scale_capped(
    u_span: f64,
    v_span: f64,
    preferred: u32,
    max_luxels: f64,
) -> u32 {
    let floor = preferred.max(4);
    let max_span = u_span.max(v_span).max(0.0);
    let limit = max_luxels.max(16.0);
    for &tier in &EXT_LIGHTMAP_TIERS {
        if tier >= floor && max_span / f64::from(tier) + 1.0 <= limit {
            return tier;
        }
    }
    let mut tier = EXT_LIGHTMAP_TIERS[EXT_LIGHTMAP_TIERS.len() - 1].max(floor.next_power_of_two());
    while max_span / f64::from(tier) + 1.0 > limit && tier < (1 << 20) {
        tier = tier.saturating_mul(2);
    }
    tier
}

struct RoofContext<'a> {
    fallback_roof_z: f64,
    spawn_origins: Vec<DVec3>,
    playable_disps: BTreeSet<String>,
    world_blocks: &'a [Block],
}

impl<'a> RoofContext<'a> {
    fn from_map(map: &'a Map) -> Self {
        let spawn_origins = map
            .entities
            .iter()
            .filter(|e| {
                let cls = e.classname.to_ascii_lowercase();
                cls.starts_with("info_player_") || cls.starts_with("emp_info_player_")
            })
            .filter_map(|e| e.origin())
            .collect();
        let playable_disps = map
            .blocks
            .iter()
            .filter(|b| block_has_displacement(b) && !is_skybox_ring_block(b))
            .map(|b| b.id.clone())
            .collect();
        Self {
            fallback_roof_z: estimate_roof_elevation(&map.blocks),
            spawn_origins,
            playable_disps,
            world_blocks: &map.blocks,
        }
    }

    fn local_roof_z(&self, centroid: DVec3) -> f64 {
        if !self.playable_disps.is_empty()
            && let Some(gz) = sample_displacement_height_at(
                self.world_blocks,
                centroid.x,
                centroid.y,
                Some(&self.playable_disps),
            )
        {
            return gz + ROOF_OFFSET_ABOVE_GROUND_HU;
        }
        self.fallback_roof_z
    }
}

/// Applies the chosen [`LightmapQualityPreset`] across all worldspawn and brush-entity blocks,
/// clamping every brush face `<= 126` luxels and every displacement `<= 124` luxels while
/// preserving 1:16 3D-skybox authored scales and water faces.
pub fn optimize_lightmaps_with_preset(
    map: &mut Map,
    preset: LightmapQualityPreset,
) -> LightmapOptReport {
    let Some(policy) = preset.policy() else {
        return LightmapOptReport {
            faces_updated: 0,
            roof_faces_coarsened: 0,
            tool_faces_coarsened: 0,
            clamped_over_126: 0,
            max_luxels_after: 0,
        };
    };

    let world_snapshot = map.blocks.clone();
    let roof_ctx = RoofContext {
        fallback_roof_z: estimate_roof_elevation(&world_snapshot),
        spawn_origins: map
            .entities
            .iter()
            .filter(|e| {
                let cls = e.classname.to_ascii_lowercase();
                cls.starts_with("info_player_") || cls.starts_with("emp_info_player_")
            })
            .filter_map(|e| e.origin())
            .collect(),
        playable_disps: world_snapshot
            .iter()
            .filter(|b| block_has_displacement(b) && !is_skybox_ring_block(b))
            .map(|b| b.id.clone())
            .collect(),
        world_blocks: &world_snapshot,
    };

    let mut report = LightmapOptReport {
        faces_updated: 0,
        roof_faces_coarsened: 0,
        tool_faces_coarsened: 0,
        clamped_over_126: 0,
        max_luxels_after: 0,
    };

    apply_policy_to_blocks(&mut map.blocks, policy, &roof_ctx, &mut report);
    for entity in &mut map.entities {
        if !entity.blocks.is_empty() {
            apply_policy_to_blocks(&mut entity.blocks, policy, &roof_ctx, &mut report);
        }
    }
    report
}

/// Estimates pre-compile lightmap luxel count, BSP MB footprint, and DX9 lightmap page count
/// for `map` (or as it would look after applying `preview_preset` non-destructively).
pub fn estimate_map_lightmap_budget(
    map: &Map,
    preview_preset: LightmapQualityPreset,
) -> LightmapBudgetEstimate {
    let policy = preview_preset.policy();
    let roof_ctx = policy.map(|_| RoofContext::from_map(map));
    let mut acc = EstimateAccum::default();
    accumulate_blocks(&map.blocks, policy, roof_ctx.as_ref(), &mut acc);
    for entity in &map.entities {
        if !entity.blocks.is_empty() {
            accumulate_blocks(&entity.blocks, policy, roof_ctx.as_ref(), &mut acc);
        }
    }

    let pass_bytes = (acc.total_luxels as f64) * 10.0;
    let estimated_pass_mb = ((pass_bytes / (1024.0 * 1024.0)) * 10.0).round() / 10.0;
    let estimated_ldr_hdr_mb = ((estimated_pass_mb * 2.0) * 10.0).round() / 10.0;
    let estimated_pages = if pass_bytes <= 0.0 {
        0
    } else {
        (pass_bytes / SOURCE_LIGHTMAP_PAGE_BYTES).ceil().max(1.0) as u32
    };
    let grade = if estimated_pass_mb <= 24.0 {
        LightmapBudgetGrade::Optimal
    } else if estimated_pass_mb <= 48.0 {
        LightmapBudgetGrade::Moderate
    } else {
        LightmapBudgetGrade::Heavy
    };

    LightmapBudgetEstimate {
        lightmapped_faces: acc.lightmapped_faces,
        total_luxels: acc.total_luxels,
        faces_over_limit: acc.faces_over_limit,
        estimated_pass_mb,
        estimated_ldr_hdr_mb,
        estimated_pages,
        fine_faces_le8: acc.fine_faces_le8,
        standard_faces_16: acc.standard_faces_16,
        coarse_faces_32: acc.coarse_faces_32,
        ultra_coarse_faces_ge64: acc.ultra_coarse_faces_ge64,
        grade,
    }
}

#[derive(Default)]
struct EstimateAccum {
    lightmapped_faces: usize,
    total_luxels: u64,
    faces_over_limit: usize,
    fine_faces_le8: usize,
    standard_faces_16: usize,
    coarse_faces_32: usize,
    ultra_coarse_faces_ge64: usize,
}

fn pick_face_scale(
    block: &Block,
    face_idx: usize,
    normal_out: DVec3,
    verts: &[DVec3],
    centroid: DVec3,
    policy: TierPolicy,
    roof_ctx: &RoofContext<'_>,
) -> (u32, bool, bool, bool) {
    let face = &block.faces[face_idx];
    let (u_span, v_span) = face_axis_spans(face, verts);
    let max_span = u_span.max(v_span);
    let is_tool = is_tool_lightmap_material(&face.material);
    let is_water = is_water_material(&face.material);
    let is_disp = face.displacement.is_some();
    let is_sky_ring = is_skybox_ring_block(block);

    // Preserve authored scales on 1:16 3D-skybox blocks (Ring 1 = 4 -> 64 HU world space) and water.
    if is_water || is_sky_ring {
        let limit = if is_disp {
            MAX_DISP_LUXELS_PER_FACE
        } else {
            MAX_SOURCE_LUXELS_PER_FACE
        };
        let authored = face.lightmap_scale.max(4);
        let clamped = max_span / f64::from(authored) + 1.0 > limit;
        let safe = if clamped {
            min_safe_lightmap_scale_capped(u_span, v_span, authored, limit)
        } else {
            face.lightmap_scale
        };
        return (safe, false, false, clamped);
    }

    let (min_z, max_z) = z_range(verts);
    let local_roof_z = roof_ctx.local_roof_z(centroid);
    let is_roof = !is_tool
        && !is_disp
        && normal_out.z > ROOF_NORMAL_Z_THRESHOLD
        && min_z >= local_roof_z
        && !has_spawn_on_face(&roof_ctx.spawn_origins, verts, max_z);

    let preferred = if is_tool {
        64
    } else if is_disp {
        policy.displacement_scale
    } else if is_roof {
        if max_span >= LARGE_WALL_SPAN_HU {
            policy.roof_large_scale
        } else {
            policy.roof_small_scale
        }
    } else if policy.hero_max_span_hu > 0.0 && max_span <= policy.hero_max_span_hu {
        policy.hero_scale
    } else if max_span <= policy.detail_max_span_hu {
        policy.detail_scale
    } else if max_span >= LARGE_WALL_SPAN_HU {
        policy.large_wall_scale
    } else {
        policy.standard_scale
    };

    let limit = if is_disp {
        MAX_DISP_LUXELS_PER_FACE
    } else {
        MAX_SOURCE_LUXELS_PER_FACE
    };
    let clamped = max_span / f64::from(preferred.max(1)) + 1.0 > limit;
    let safe = min_safe_lightmap_scale_capped(u_span, v_span, preferred, limit);
    (safe, is_roof, is_tool, clamped)
}

fn apply_policy_to_blocks(
    blocks: &mut [Block],
    policy: TierPolicy,
    roof_ctx: &RoofContext<'_>,
    report: &mut LightmapOptReport,
) {
    for block in blocks.iter_mut() {
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        for rf in rec.faces {
            let old_scale = block.faces[rf.face_index].lightmap_scale;
            let (safe_scale, is_roof, is_tool, clamped) = pick_face_scale(
                block,
                rf.face_index,
                rf.normal_out,
                &rf.vertices,
                rf.centroid(),
                policy,
                roof_ctx,
            );
            if clamped {
                report.clamped_over_126 += 1;
            }
            let face = &mut block.faces[rf.face_index];
            face.lightmap_scale = safe_scale;
            if safe_scale != old_scale {
                report.faces_updated += 1;
            }
            if is_roof && safe_scale > old_scale {
                report.roof_faces_coarsened += 1;
            }
            if is_tool && safe_scale > old_scale {
                report.tool_faces_coarsened += 1;
            }
            let (lu, lv) = face_luxel_dimensions(face, &rf.vertices);
            let peak = lu.max(lv).ceil().max(0.0) as u32;
            report.max_luxels_after = report.max_luxels_after.max(peak);
        }
    }
}

fn accumulate_blocks(
    blocks: &[Block],
    policy: Option<TierPolicy>,
    roof_ctx: Option<&RoofContext<'_>>,
    acc: &mut EstimateAccum,
) {
    for block in blocks {
        let Ok(rec) = block.reconstruct() else {
            continue;
        };
        for rf in rec.faces {
            let face = &block.faces[rf.face_index];
            if is_tool_lightmap_material(&face.material) || is_water_material(&face.material) {
                continue;
            }
            let eff_scale = match (policy, roof_ctx) {
                (Some(pol), Some(rctx)) => {
                    pick_face_scale(
                        block,
                        rf.face_index,
                        rf.normal_out,
                        &rf.vertices,
                        rf.centroid(),
                        pol,
                        rctx,
                    )
                    .0
                }
                _ => face.lightmap_scale.max(1),
            };
            let (u_span, v_span) = face_axis_spans(face, &rf.vertices);
            let lu = u_span / f64::from(eff_scale) + 1.0;
            let lv = v_span / f64::from(eff_scale) + 1.0;
            let limit = if face.displacement.is_some() {
                MAX_DISP_LUXELS_PER_FACE
            } else {
                MAX_SOURCE_LUXELS_PER_FACE
            };
            if lu.max(lv) > limit {
                acc.faces_over_limit += 1;
            }
            let luxels = (lu.ceil().max(1.0) as u64).saturating_mul(lv.ceil().max(1.0) as u64);
            acc.total_luxels = acc.total_luxels.saturating_add(luxels);
            acc.lightmapped_faces += 1;
            match eff_scale {
                0..=8 => acc.fine_faces_le8 += 1,
                9..=16 => acc.standard_faces_16 += 1,
                17..=32 => acc.coarse_faces_32 += 1,
                _ => acc.ultra_coarse_faces_ge64 += 1,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_map() -> Map {
        let mut map = Map::new();
        let floor = Block::from_aabb(
            "floor",
            DVec3::new(0.0, 0.0, -16.0),
            DVec3::new(2048.0, 2048.0, 0.0),
            "CONCRETE/CONCRETEFLOOR001A",
        )
        .unwrap();
        let detail = Block::from_aabb(
            "pillar",
            DVec3::new(128.0, 128.0, 0.0),
            DVec3::new(192.0, 192.0, 96.0),
            "BRICK/BRICKWALL001A",
        )
        .unwrap();
        let roof = Block::from_aabb(
            "roof",
            DVec3::new(0.0, 0.0, 256.0),
            DVec3::new(1024.0, 1024.0, 272.0),
            "METAL/METALROOF001A",
        )
        .unwrap();
        map.blocks.extend([floor, detail, roof]);
        map
    }

    #[test]
    fn adaptive_presets_differentiate_detail_large_walls_and_stay_within_source_limit() {
        let base = sample_map();

        let mut perf = base.clone();
        let rep_perf =
            optimize_lightmaps_with_preset(&mut perf, LightmapQualityPreset::Performance64p);
        assert!(rep_perf.max_luxels_after <= 126);
        assert_eq!(perf.blocks[1].faces[0].lightmap_scale, 16);

        let mut aaa = base.clone();
        let rep_aaa = optimize_lightmaps_with_preset(&mut aaa, LightmapQualityPreset::AaaBalanced);
        assert!(rep_aaa.max_luxels_after <= 126);
        assert_eq!(aaa.blocks[1].faces[0].lightmap_scale, 8);
        assert!(aaa.blocks[0].faces.iter().all(|f| f.lightmap_scale >= 32));

        let mut crisp = base.clone();
        let rep_crisp =
            optimize_lightmaps_with_preset(&mut crisp, LightmapQualityPreset::CrispHero);
        assert!(rep_crisp.max_luxels_after <= 126);
        assert_eq!(crisp.blocks[1].faces[0].lightmap_scale, 4);

        let est_perf = estimate_map_lightmap_budget(&base, LightmapQualityPreset::Performance64p);
        let est_aaa = estimate_map_lightmap_budget(&base, LightmapQualityPreset::AaaBalanced);
        let est_crisp = estimate_map_lightmap_budget(&base, LightmapQualityPreset::CrispHero);
        assert!(est_perf.total_luxels <= est_aaa.total_luxels);
        assert!(est_aaa.total_luxels < est_crisp.total_luxels);
        assert_eq!(est_aaa.faces_over_limit, 0);
        assert_eq!(est_aaa.grade, LightmapBudgetGrade::Optimal);
    }

    #[test]
    fn skybox_ring_at_negative_z_does_not_corrupt_roof_threshold_or_blur_ring1() {
        let mut map = sample_map();
        let mut sky_r1 = Block::from_aabb(
            "sky3d_tile_r1_0",
            DVec3::new(-128.0, -128.0, -4096.0),
            DVec3::new(128.0, 128.0, -4080.0),
            "NATURE/GRASSFLOOR001A",
        )
        .unwrap();
        sky_r1.faces.iter_mut().for_each(|f| f.lightmap_scale = 4);
        let tool_blocker = Block::from_aabb(
            "bullet_clip",
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(4096.0, 4096.0, 128.0),
            "TOOLS/TOOLSBLOCKBULLETS",
        )
        .unwrap();
        map.blocks.extend([sky_r1, tool_blocker]);

        let est = estimate_map_lightmap_budget(&map, LightmapQualityPreset::AaaBalanced);
        assert_eq!(est.faces_over_limit, 0);

        optimize_lightmaps_with_preset(&mut map, LightmapQualityPreset::AaaBalanced);
        assert_eq!(map.blocks[1].faces[0].lightmap_scale, 8);
        assert_eq!(map.blocks[3].faces[0].lightmap_scale, 4);
        assert_eq!(map.blocks[4].faces[0].lightmap_scale, 64);
    }

    #[test]
    fn keep_manual_leaves_authored_scales_untouched() {
        let mut map = sample_map();
        map.blocks[1].faces[0].lightmap_scale = 12;
        let rep = optimize_lightmaps_with_preset(&mut map, LightmapQualityPreset::KeepManual);
        assert_eq!(rep.faces_updated, 0);
        assert_eq!(map.blocks[1].faces[0].lightmap_scale, 12);
    }
}
