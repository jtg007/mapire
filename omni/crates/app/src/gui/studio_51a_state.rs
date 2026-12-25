//! Paket 5.1a/5.1b UI state types for live 3D terrain sculpting, alpha/biome painting, and caves.

use omni_session::SculptBrushKind;

use crate::gui::i18n::Lang;

/// Default `WorldVertexTransition` blend material assigned by the terrain dock.
pub const DEFAULT_BLEND_MATERIAL: &str = "common/nature/blend_grass_mud_003";

/// Authoritative order of the 9 terrain sculpting brushes in the 3x3 Left Dock brush grid.
/// `Bank` is not among them: only the river tool uses it.
pub const ALL_SCULPT_BRUSHES: [SculptBrushKind; 9] = [
    SculptBrushKind::Raise,
    SculptBrushKind::Lower,
    SculptBrushKind::Smooth,
    SculptBrushKind::Flatten,
    SculptBrushKind::Cliff,
    SculptBrushKind::Ramp,
    SculptBrushKind::PaintAlpha,
    SculptBrushKind::MultiBiome,
    SculptBrushKind::CaveCarve,
];

/// Non-persistent UI state for the promoted `T` (`Terrain` / `Gelaende`) sculpting tool.
#[derive(Debug, Clone, PartialEq)]
pub struct TerrainSculptState {
    pub brush: SculptBrushKind,
    pub radius_hu: f64,
    pub strength_hu: f64,
    pub falloff: f64,
    pub biome_slope_deg: f64,
    pub auto_stitch: bool,
    pub reground_entities: bool,
    pub auto_seal_caves: bool,
    pub active_blend_material: String,
    pub hover_hit: Option<([f64; 3], [f64; 3])>,
    pub ramp_start: Option<[f64; 3]>,
    pub live_drag_brush: Option<SculptBrushKind>,
    pub live_drag_hit_z: Option<f64>,
    pub live_drag_alpha: Option<f32>,
    pub landscape: crate::gui::studio_52_state::LandscapeGenState,
    pub dressing: crate::gui::studio_53_state::WorldDressingState,
    pub plants: crate::gui::plant_brush::PlantBrush,
}

impl Default for TerrainSculptState {
    fn default() -> Self {
        Self {
            brush: SculptBrushKind::Raise,
            radius_hu: 192.0,
            strength_hu: 24.0,
            falloff: 0.65,
            biome_slope_deg: 32.0,
            auto_stitch: true,
            reground_entities: true,
            auto_seal_caves: true,
            active_blend_material: DEFAULT_BLEND_MATERIAL.to_owned(),
            hover_hit: None,
            ramp_start: None,
            live_drag_brush: None,
            live_drag_hit_z: None,
            live_drag_alpha: None,
            landscape: crate::gui::studio_52_state::LandscapeGenState::default(),
            dressing: crate::gui::studio_53_state::WorldDressingState::default(),
            plants: crate::gui::plant_brush::PlantBrush::default(),
        }
    }
}

impl TerrainSculptState {
    /// Clears transient drag state while keeping the user's chosen brush settings.
    pub fn clear_drag_visuals(&mut self) {
        self.ramp_start = None;
        self.live_drag_brush = None;
        self.live_drag_hit_z = None;
        self.live_drag_alpha = None;
    }

    /// Resolves the effective brush for a stroke start respecting paint, biome, and cave rules.
    pub const fn effective_brush(&self, shift: bool, alt: bool) -> SculptBrushKind {
        match self.brush {
            SculptBrushKind::PaintAlpha => SculptBrushKind::PaintAlpha,
            SculptBrushKind::MultiBiome => {
                if shift {
                    SculptBrushKind::PaintAlpha
                } else {
                    SculptBrushKind::MultiBiome
                }
            }
            SculptBrushKind::CaveCarve => {
                if shift {
                    SculptBrushKind::Smooth
                } else {
                    SculptBrushKind::CaveCarve
                }
            }
            other => {
                if shift {
                    SculptBrushKind::Smooth
                } else if alt {
                    invert_sculpt_brush(other)
                } else {
                    other
                }
            }
        }
    }
}

/// Resolves the `target_alpha` modifier for `PaintAlpha` and `MultiBiome` strokes.
/// (`Some(255.0)` = paint Layer 2, `Some(0.0)` = erase to Layer 1, `Some(-1.0)` = smooth alpha.)
pub const fn effective_target_alpha(
    selected: SculptBrushKind,
    shift: bool,
    alt: bool,
) -> Option<f32> {
    match selected {
        SculptBrushKind::PaintAlpha => {
            if shift {
                Some(-1.0)
            } else if alt {
                Some(0.0)
            } else {
                Some(255.0)
            }
        }
        SculptBrushKind::MultiBiome if shift => Some(-1.0),
        _ => None,
    }
}

/// Actions emitted by the contextual `Terrain (T)` Left Dock panel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiAction51a {
    CreateDisplacement { power: u8 },
    SubdivideDisplacement { upgrade_power_2_to_3: bool },
    StitchDisplacements,
    CreateCaveShell,
    SealDisplacementBacksides,
    ApplyBlendMaterial,
}

/// Returns the inverted sculpt brush for `Alt`-drag (`Raise` <-> `Lower`).
pub const fn invert_sculpt_brush(brush: SculptBrushKind) -> SculptBrushKind {
    match brush {
        SculptBrushKind::Raise => SculptBrushKind::Lower,
        SculptBrushKind::Lower => SculptBrushKind::Raise,
        other => other,
    }
}

/// Localized display label for a [`SculptBrushKind`] (ASCII/umlaut Ubuntu-Light safe).
pub const fn sculpt_brush_label(brush: SculptBrushKind, lang: Lang) -> &'static str {
    match (brush, lang) {
        (SculptBrushKind::Raise, Lang::De) => "Heben",
        (SculptBrushKind::Raise, Lang::En) => "Raise",
        (SculptBrushKind::Lower, Lang::De) => "Senken",
        (SculptBrushKind::Lower, Lang::En) => "Lower",
        (SculptBrushKind::Smooth, Lang::De) => "Glätten",
        (SculptBrushKind::Smooth, Lang::En) => "Smooth",
        (SculptBrushKind::Flatten, Lang::De) => "Abflachen",
        (SculptBrushKind::Flatten, Lang::En) => "Flatten",
        (SculptBrushKind::Cliff, Lang::De) => "Klippe",
        (SculptBrushKind::Cliff, Lang::En) => "Cliff",
        (SculptBrushKind::Ramp, Lang::De) => "Rampe",
        (SculptBrushKind::Ramp, Lang::En) => "Ramp",
        (SculptBrushKind::PaintAlpha, Lang::De) => "Alpha",
        (SculptBrushKind::PaintAlpha, Lang::En) => "Alpha",
        (SculptBrushKind::MultiBiome, Lang::De) => "Biom",
        (SculptBrushKind::MultiBiome, Lang::En) => "Biome",
        (SculptBrushKind::CaveCarve, Lang::De) => "Höhle",
        (SculptBrushKind::CaveCarve, Lang::En) => "Cave",
        (SculptBrushKind::Bank, Lang::De) => "Böschung",
        (SculptBrushKind::Bank, Lang::En) => "Bank",
        (SculptBrushKind::GroundCover, Lang::De) => "Bodenfarbe",
        (SculptBrushKind::GroundCover, Lang::En) => "Ground Cover",
    }
}

/// Brush-themed linear RGBA accent color for the 3D sculpt ring overlay.
pub const fn sculpt_brush_color(brush: SculptBrushKind) -> [f32; 4] {
    match brush {
        SculptBrushKind::Raise => [0.24, 0.88, 0.56, 0.95],
        SculptBrushKind::Lower => [0.95, 0.45, 0.34, 0.95],
        SculptBrushKind::Smooth => [0.36, 0.72, 0.98, 0.95],
        SculptBrushKind::Flatten => [0.96, 0.78, 0.30, 0.95],
        SculptBrushKind::Cliff => [0.74, 0.52, 0.98, 0.95],
        SculptBrushKind::Ramp => [1.00, 0.82, 0.28, 0.95],
        SculptBrushKind::PaintAlpha => [0.95, 0.58, 0.24, 0.95],
        SculptBrushKind::MultiBiome => [0.30, 0.85, 0.82, 0.95],
        SculptBrushKind::CaveCarve => [0.86, 0.44, 0.92, 0.95],
        SculptBrushKind::Bank => [0.80, 0.66, 0.44, 0.95],
        SculptBrushKind::GroundCover => [0.58, 0.70, 0.46, 0.95],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modifier_rules_for_paint_biome_and_cave_brushes() {
        let mut st = TerrainSculptState {
            brush: SculptBrushKind::PaintAlpha,
            ..Default::default()
        };
        assert_eq!(
            st.effective_brush(false, false),
            SculptBrushKind::PaintAlpha
        );
        assert_eq!(st.effective_brush(true, false), SculptBrushKind::PaintAlpha);
        assert_eq!(st.effective_brush(false, true), SculptBrushKind::PaintAlpha);
        assert_eq!(effective_target_alpha(st.brush, false, false), Some(255.0));
        assert_eq!(effective_target_alpha(st.brush, false, true), Some(0.0));
        assert_eq!(effective_target_alpha(st.brush, true, false), Some(-1.0));

        st.brush = SculptBrushKind::MultiBiome;
        assert_eq!(
            st.effective_brush(false, false),
            SculptBrushKind::MultiBiome
        );
        assert_eq!(st.effective_brush(true, false), SculptBrushKind::PaintAlpha);
        assert_eq!(effective_target_alpha(st.brush, false, false), None);
        assert_eq!(effective_target_alpha(st.brush, true, false), Some(-1.0));

        st.brush = SculptBrushKind::CaveCarve;
        assert_eq!(st.effective_brush(false, false), SculptBrushKind::CaveCarve);
        assert_eq!(st.effective_brush(false, true), SculptBrushKind::CaveCarve);
        assert_eq!(st.effective_brush(true, false), SculptBrushKind::Smooth);
    }
}
