//! Wheel tracks (`info_overlay`) on displacement terrain.

use glam::{DVec2, DVec3};

use crate::disp_road_overlays::make_info_overlay;
use crate::model::parse_space_vec3;
use crate::{Block, Entity};

/// Track texture with soft edges that ships with the game.
pub const TRACK_MATERIAL: &str = "overlays/dirttrack01a";

/// One piece of a track on the ground.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackMark {
    pub center: DVec3,
    /// Driving direction (unit length).
    pub direction: DVec2,
    pub length_hu: f64,
    pub width_hu: f64,
}

/// Creates one overlay per mark. All terrain faces need side ids first
/// ([`crate::ensure_face_side_ids`]), because Source overlays name the faces they lie on.
pub fn track_overlays(blocks: &[Block], marks: &[TrackMark]) -> Vec<Entity> {
    let tiles: Vec<(u64, DVec2, DVec2)> = blocks
        .iter()
        .filter_map(|b| {
            let side = b
                .faces
                .iter()
                .find(|f| f.displacement.is_some())?
                .vmf_side_id?;
            let bounds = b.bounds().ok()?;
            Some((side, bounds.min.truncate(), bounds.max.truncate()))
        })
        .collect();
    marks
        .iter()
        .filter_map(|m| {
            let across = DVec2::new(m.direction.y, -m.direction.x);
            let reach = m.direction.abs() * m.length_hu * 0.5 + across.abs() * m.width_hu * 0.5;
            let (lo, hi) = (m.center.truncate() - reach, m.center.truncate() + reach);
            let sides: Vec<u64> = tiles
                .iter()
                .filter(|(_, a, b)| a.x < hi.x && b.x > lo.x && a.y < hi.y && b.y > lo.y)
                .map(|t| t.0)
                .collect();
            Some((m, across, sides)).filter(|(_, _, s)| !s.is_empty())
        })
        .enumerate()
        .map(|(i, (m, across, sides))| {
            make_info_overlay(
                format!("track_{}", i + 1),
                TRACK_MATERIAL,
                m.center,
                DVec3::Z,
                across.extend(0.0),
                m.width_hu * 0.5,
                m.length_hu * 0.5,
                m.length_hu / m.width_hu.max(64.0),
                &sides,
            )
        })
        .collect()
}

/// Nearest point on the middle of a track within `reach_hu`, for example to attach a new road to it.
pub fn snap_to_track(entities: &[Entity], point: DVec2, reach_hu: f64) -> Option<DVec2> {
    let vector = |e: &Entity, key: &str| parse_space_vec3(e.properties.get(key)?);
    entities
        .iter()
        .filter(|e| {
            let material = e.properties.get("material");
            e.classname.eq_ignore_ascii_case("info_overlay")
                && material.is_some_and(|m| {
                    let m = m.to_ascii_lowercase();
                    m.contains("track") || m.contains("road")
                })
        })
        .filter_map(|e| {
            let center = vector(e, "BasisOrigin").or_else(|| e.origin())?.truncate();
            let corner = vector(e, "uv2")?.abs();
            // Track textures run along V.
            let along = vector(e, "BasisV")?.truncate() * corner.y;
            // Pieces of one road can lie a little apart.
            let half = along.length() + 48.0;
            let at = (point - center).dot(along.normalize_or_zero());
            Some(center + along.normalize_or_zero() * at.clamp(-half, half))
        })
        .filter(|p| p.distance(point) <= reach_hu)
        .min_by(|a, b| a.distance(point).total_cmp(&b.distance(point)))
}
