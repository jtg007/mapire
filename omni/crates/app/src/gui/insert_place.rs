//! Where ready-made things (shapes, recipes, huts) appear: on the ground where the user looks,
//! beside what already stands there.

use glam::{DVec2, DVec3};
use omni_session::{
    BlockSpec, Command, Map, PositionSpec, Session, block_has_displacement,
    collect_structure_footprints,
};
use omni_view::{Camera, ScenePicker};

use crate::gui::workspace_host::StudioHost;

const GRID_HU: f64 = 16.0;
/// Half the room a new thing needs.
const REACH_HU: f64 = 256.0;
/// Where nothing is built yet, the empty ground counts up to this distance. Farther away things
/// would hardly be visible, so they appear in front of the camera.
const MAX_DISTANCE_HU: f64 = 5120.0;
const AHEAD_HU: f64 = 1024.0;
/// Larger blocks are floors, not buildings.
const MAX_BUILDING_HU: f64 = 3072.0;

impl StudioHost {
    /// A free spot in the middle of the 3D view.
    pub(crate) fn insert_spot(&self, session: &Session) -> DVec3 {
        let camera = &self.cameras.perspective;
        let hidden = self.effective_hidden_ids(session);
        let picker = ScenePicker::build(session.map(), &hidden);
        let ray = camera.screen_ray(0.5, 0.5, 1.6);
        let seen = picker
            .pick_solid_surface(ray)
            .map(|(p, _)| p)
            .or_else(|| {
                Camera::project_ray_to_plane(ray, DVec3::ZERO, DVec3::Z)
                    .filter(|p| p.distance(camera.position) < MAX_DISTANCE_HU)
            })
            .unwrap_or_else(|| {
                let ahead = ray.dir.truncate().normalize_or_zero() * AHEAD_HU;
                camera.position + ahead.extend(0.0)
            });
        let map = session.map();
        // A camera outside of the map must not put things into the void.
        let inside = |p: DVec2| {
            map_ground(map).map_or(p, |(lo, hi)| {
                let edge = DVec2::splat(REACH_HU + 128.0).min((hi - lo) * 0.5);
                p.clamp(lo + edge, hi - edge)
            })
        };
        let mut spot = (inside(seen.truncate()) / GRID_HU).round() * GRID_HU;

        let mut buildings: Vec<(DVec2, DVec2)> =
            collect_structure_footprints(&map.blocks, &map.entities, &[])
                .into_iter()
                .map(|f| (f.min.truncate(), f.max.truncate()))
                .filter(|(lo, hi)| (*hi - *lo).max_element() < MAX_BUILDING_HU)
                .collect();
        buildings.sort_by(|a, b| a.0.x.total_cmp(&b.0.x));
        for (lo, hi) in buildings {
            let reach = DVec2::splat(REACH_HU);
            if spot.cmpgt(lo - reach).all() && spot.cmplt(hi + reach).all() {
                spot.x = ((hi.x + REACH_HU) / GRID_HU).ceil() * GRID_HU;
            }
        }
        spot = inside(spot);

        let ground = picker
            .sample_ground_below_point(spot.x, spot.y, seen.z + REACH_HU)
            .map_or(0.0, |(z, _)| z);
        // Sinks in a little on a slope instead of floating above it.
        spot.extend((ground / GRID_HU).floor() * GRID_HU)
    }
}

/// Extent of the floor or terrain, if the map has one.
fn map_ground(map: &Map) -> Option<(DVec2, DVec2)> {
    map.blocks
        .iter()
        .filter_map(|b| {
            let bounds = b.bounds().ok()?;
            let size = bounds.size();
            let wide = size.x.min(size.y) >= MAX_BUILDING_HU;
            (wide || block_has_displacement(b))
                .then(|| (bounds.min.truncate(), bounds.max.truncate()))
        })
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
}

/// Moves commands that were written for the center of the map.
pub(crate) fn shift_commands(commands: &mut [Command], by: DVec3) {
    let shift = |p: &mut PositionSpec| {
        if let PositionSpec::Absolute(at) = p {
            *at = (DVec3::from_array(*at) + by).to_array();
        }
    };
    for command in commands {
        match command {
            Command::Block {
                shape: BlockSpec::Bounds { min, max, .. },
                ..
            } => {
                shift(min);
                shift(max);
            }
            Command::ClipBlock { plane_points, .. } => {
                for p in plane_points {
                    *p = (DVec3::from_array(*p) + by).to_array();
                }
            }
            Command::Block {
                shape: BlockSpec::Box { origin, .. },
                ..
            }
            | Command::Object {
                origin: Some(origin),
                ..
            } => shift(origin),
            _ => {}
        }
    }
}
