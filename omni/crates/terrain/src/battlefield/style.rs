//! What makes the six landscapes different from each other.

use crate::archetypes::LandscapeArchetype;

/// Shape of one landscape. Heights are shares of the terrain height, lengths are in HU for a map
/// with `REFERENCE_REACH_HU` half extent and shrink with smaller maps.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Style {
    /// Steepness of the valley walls (rise over run at the steepest part).
    pub wall_grade: f64,
    /// Height of wide massifs between the valleys.
    pub massif: f64,
    /// Height of narrow ridges per HU of their width.
    pub narrow: f64,
    /// Height of one rock step and how clearly it shows (0 = none, 1 = sharp).
    pub terrace_hu: f64,
    pub terrace: f64,
    /// Sharp mountain ridges on walls and tops.
    pub ridges: f64,
    /// Hills on the tops.
    pub tops: f64,
    /// Extra height of the mountains along the map border.
    pub border: f64,
    /// Rolling valley floor.
    pub floor_hills_hu: f64,
    /// How far valley edges wander from the planned route.
    pub wander_hu: f64,
    /// Rounded foot of the walls (0 = abrupt cliff, 1 = soft slope).
    pub foot: f64,
}

pub(crate) const REFERENCE_REACH_HU: f64 = 13_312.0;

impl Style {
    pub(crate) const fn of(archetype: LandscapeArchetype) -> Self {
        match archetype {
            // Deep green valleys between flat-topped, layered rock massifs.
            LandscapeArchetype::Canyon => Self {
                wall_grade: 3.0,
                massif: 0.92,
                narrow: 1.25,
                terrace_hu: 380.0,
                terrace: 0.66,
                ridges: 0.20,
                tops: 0.12,
                border: 0.42,
                floor_hills_hu: 120.0,
                wander_hu: 620.0,
                foot: 0.22,
            },
            // Wide desert floors with table mountains in clear steps.
            LandscapeArchetype::Mesa => Self {
                wall_grade: 3.2,
                massif: 0.88,
                narrow: 1.20,
                terrace_hu: 440.0,
                terrace: 0.95,
                ridges: 0.07,
                tops: 0.04,
                border: 0.26,
                floor_hills_hu: 80.0,
                wander_hu: 760.0,
                foot: 0.28,
            },
            // Open green hills that can be climbed in many places, rocky only near the tops.
            LandscapeArchetype::Highlands => Self {
                wall_grade: 1.25,
                massif: 0.70,
                narrow: 0.42,
                terrace_hu: 260.0,
                terrace: 0.18,
                ridges: 0.26,
                tops: 0.24,
                border: 0.70,
                floor_hills_hu: 190.0,
                wander_hu: 700.0,
                foot: 0.95,
            },
            // Alpine peaks around a raised citadel.
            LandscapeArchetype::MountainFortress => Self {
                wall_grade: 2.4,
                massif: 0.95,
                narrow: 1.10,
                terrace_hu: 300.0,
                terrace: 0.30,
                ridges: 0.46,
                tops: 0.30,
                border: 0.80,
                floor_hills_hu: 130.0,
                wander_hu: 560.0,
                foot: 0.38,
            },
            // Steep green headlands above a sandy bay.
            LandscapeArchetype::Coast => Self {
                wall_grade: 2.3,
                massif: 0.76,
                narrow: 0.95,
                terrace_hu: 300.0,
                terrace: 0.40,
                ridges: 0.26,
                tops: 0.18,
                border: 0.50,
                floor_hills_hu: 110.0,
                wander_hu: 640.0,
                foot: 0.40,
            },
            // Low islands with rocky hills, sea everywhere else.
            LandscapeArchetype::Islands => Self {
                wall_grade: 1.5,
                massif: 0.52,
                narrow: 0.62,
                terrace_hu: 260.0,
                terrace: 0.42,
                ridges: 0.28,
                tops: 0.18,
                border: 0.0,
                floor_hills_hu: 70.0,
                wander_hu: 560.0,
                foot: 0.60,
            },
        }
    }
}
