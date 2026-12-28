//! Procedural Empires battlefields: valleys are carved along a fair route network into high
//! ground, what remains becomes rock massifs, table mountains, islands or a coast.

mod carve;
mod dressing;
mod finish;
mod frame;
mod lanes;
mod network;
mod open_ground;
mod paint;
mod style;

use glam::DVec2;

use crate::archetypes::LandscapeArchetype;
use crate::erosion::{ErosionConfig, erode_heightfield};
use crate::heightfield::HeightField;
use crate::landscape::{PrefabPocketSpec, RampCorridorSpec};

pub(crate) use carve::Around;
use carve::Carver;
pub(crate) use dressing::Gardener;
use finish::{limit_floor_grades, make_fair, soften_floor};
use frame::Frame;
pub(crate) use open_ground::around_of_ground;
pub use paint::GroundSet;
pub(crate) use paint::Painter;

pub use network::{
    NetworkRequest, NetworkRoute, NetworkSpot, RouteNetwork, SpotKind, plan_route_network,
};

/// Steepest wall that stands without crumbling.
const SOUND_ROCK_DEG: f64 = 69.0;

/// Shapes the terrain of `archetype` around the given routes and pads into `hf`.
///
/// Without routes and pads, valleys follow the noise alone. The result is exactly fair when the
/// routes are (they are for every network from [`plan_route_network`]). `open_rim` leaves out the
/// mountains along the border.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shape_battlefield(
    hf: &mut HeightField,
    archetype: LandscapeArchetype,
    amplitude_hu: f64,
    seed: u64,
    corridors: &[RampCorridorSpec],
    pads: &[PrefabPocketSpec],
    erosion: &ErosionConfig,
    open_rim: bool,
) -> Vec<Around> {
    let frame = Frame::new(archetype, hf.world_min, hf.world_max, seed);
    let mut carver = Carver::new(frame, archetype, hf.base_z, amplitude_hu, corridors, pads);
    carver.open_rim = open_rim;
    let around = carver.surroundings(hf);
    carver.raise(hf, &around);
    // Rock walls stay steep: only what is steeper than sound rock crumbles.
    erode_heightfield(
        hf,
        &ErosionConfig {
            talus_angle_deg: erosion.talus_angle_deg.max(SOUND_ROCK_DEG),
            ..erosion.clone()
        },
    );
    let fair = corridors
        .iter()
        .flat_map(|c| [c.start, c.end])
        .chain(pads.iter().map(|p| p.center))
        .all(|p| is_shared(&frame, DVec2::from_array(p), corridors, pads));
    if fair {
        make_fair(hf, frame);
    }
    soften_floor(hf, &around, carver.scale, 3);
    limit_floor_grades(hf, &around);
    if fair {
        make_fair(hf, frame);
    }
    around
}

/// Size of a map compared with the reference map the styles are tuned for.
pub(crate) fn map_scale(hf: &HeightField) -> f64 {
    let half = (hf.world_max - hf.world_min) * 0.5;
    (half.x.min(half.y) / style::REFERENCE_REACH_HU).clamp(0.05, 1.4)
}

/// Whether a route end or pad has a counterpart on the other team's side.
fn is_shared(
    frame: &Frame,
    p: DVec2,
    corridors: &[RampCorridorSpec],
    pads: &[PrefabPocketSpec],
) -> bool {
    let other = frame.partner(p);
    corridors
        .iter()
        .flat_map(|c| [c.start, c.end])
        .chain(pads.iter().map(|p| p.center))
        .any(|q| DVec2::from_array(q).distance_squared(other) < 1.0)
}
