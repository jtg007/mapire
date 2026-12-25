//! Placing `info_overlay` / `infodecal` images with the `Entity (E)` tool: state and commands.

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use omni_session::{Command, PlaceOverlayCmd, PositionSpec, Session, SurfaceImageKind};
use omni_view::{Camera, ScenePicker};

use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_42b_state::effective_hidden_ids;

/// Coarsest grid used for images; larger map grids would move them away from the click.
const MAX_IMAGE_SNAP_HU: f64 = 16.0;

/// Theme filter of the decal list, judged by material names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SurfaceImageTopic {
    #[default]
    All,
    Signs,
    Ground,
    Damage,
}

impl SurfaceImageTopic {
    pub(crate) fn matches(self, material: &str) -> bool {
        const SIGNS: &[&str] = &[
            "sign", "emblem", "arrow", "number", "letter", "flag", "icon", "poster", "logo",
        ];
        const GROUND: &[&str] = &[
            "road", "track", "ground", "stripe", "dirt", "root", "grate", "manhole", "drain",
            "floor", "parking", "river", "lava",
        ];
        const DAMAGE: &[&str] = &[
            "blood", "crack", "stain", "shot", "scorch", "burn", "rust", "dirty", "damage",
            "splash", "leak", "bird", "graffiti", "hole", "smear", "grunge", "soot",
        ];
        let words = match self {
            Self::All => return true,
            Self::Signs => SIGNS,
            Self::Ground => GROUND,
            Self::Damage => DAMAGE,
        };
        words.iter().any(|w| material.contains(w))
    }
}

/// Natural size of a loaded decal material.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceImageSize {
    pub size_hu: [f64; 2],
    pub overlay_start: [f64; 2],
}

/// Decal/overlay part of the editor UI state.
#[derive(Debug, Clone)]
pub struct SurfaceImageState {
    pub kind: SurfaceImageKind,
    pub material: String,
    pub query: String,
    pub topic: SurfaceImageTopic,
    /// Size for the next overlay.
    pub size: [f64; 2],
    pub rotation_deg: f64,
    /// Last click that could not be placed, shown in the panel.
    pub notice: Option<String>,
    /// World sizes keyed like [`omni_view::decal_texture_key`], also used for clicking decals.
    pub decal_sizes: BTreeMap<String, [f64; 2]>,
    /// Names from the game, loaded once per asset catalog.
    pub(crate) materials: Option<(usize, Arc<Vec<String>>)>,
    /// Inspector drafts for `(entity id, session revision)`.
    pub(crate) draft_key: Option<(String, u64)>,
    pub(crate) draft_size: [f64; 2],
    pub(crate) draft_rotation: f64,
    /// The inspected image touches no surface.
    pub(crate) lost: bool,
}

impl Default for SurfaceImageState {
    fn default() -> Self {
        Self {
            kind: SurfaceImageKind::Overlay,
            material: String::new(),
            query: String::new(),
            topic: SurfaceImageTopic::All,
            size: [128.0, 128.0],
            rotation_deg: 0.0,
            notice: None,
            decal_sizes: BTreeMap::new(),
            materials: None,
            draft_key: None,
            draft_size: [128.0, 128.0],
            draft_rotation: 0.0,
            lost: false,
        }
    }
}

impl SurfaceImageState {
    /// Every decal material of the current game folder (cached until the folder changes).
    pub(crate) fn materials(&mut self, session: &Session) -> Arc<Vec<String>> {
        let catalog = session.assets();
        let key = std::ptr::from_ref(catalog).addr() ^ catalog.material_count();
        if let Some((cached, list)) = &self.materials
            && *cached == key
        {
            return Arc::clone(list);
        }
        let list = Arc::new(catalog.decal_materials());
        self.materials = Some((key, Arc::clone(&list)));
        list
    }

    /// Selects `material` and starts with its natural size.
    pub(crate) fn choose(&mut self, session: &Session, material: &str) {
        self.material = material.to_owned();
        self.notice = None;
        if let Some(decal) = session.assets().load_decal(material) {
            self.size = decal.default_overlay_size();
            self.decal_sizes
                .insert(omni_view::decal_texture_key(material), decal.size_hu);
        }
    }
}

/// Places the chosen image on the surface under the cursor and selects it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn place_image_at_cursor(
    session: &mut Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    grid: f64,
    ctrl: bool,
) -> Result<Option<String>, String> {
    let de = ui_state.lang == Lang::De;
    let images = &ui_state.surface_images;
    if images.material.trim().is_empty() {
        return Err(if de {
            "Erst links in der Liste ein Bild auswählen, dann auf eine Fläche klicken."
        } else {
            "Choose an image in the list on the left first, then click a surface."
        }
        .to_owned());
    }
    let hidden = effective_hidden_ids(session, &ui_state.studio_42b);
    let picker = ScenePicker::build(session.map(), &hidden);
    let ray = camera.screen_ray(norm[0], norm[1], aspect);
    let Some((point, normal)) =
        picker.pick_solid_surface_with_cutaway(ray, ui_state.studio_43a.z_cutaway_max)
    else {
        return Err(if de {
            "Hier ist keine Fläche. Bilder haften nur auf Blöcken und Gelände."
        } else {
            "There is no surface here. Images only stick to blocks and terrain."
        }
        .to_owned());
    };
    let position = if ctrl {
        point
    } else {
        snap_on_surface(point, normal, grid.min(MAX_IMAGE_SNAP_HU))
    };
    let summary = session
        .apply(&[Command::PlaceOverlay(Box::new(PlaceOverlayCmd {
            kind: images.kind,
            material: images.material.clone(),
            position: PositionSpec::Absolute(position.to_array()),
            normal: normal.to_array(),
            size: images.size,
            rotation_deg: images.rotation_deg,
        }))])
        .map_err(|e| e.to_string())?;
    let id = summary.created_ids.first().cloned();
    if let Some(id) = &id {
        session.set_selection(vec![id.clone()]);
    }
    Ok(id)
}

/// Snaps along axis-aligned surfaces only; slopes and terrain keep the exact hit point.
fn snap_on_surface(point: DVec3, normal: DVec3, grid: f64) -> DVec3 {
    let n = normal.normalize_or_zero().to_array();
    let Some(axis) = n.iter().position(|c| c.abs() > 0.999) else {
        return point;
    };
    if grid <= 0.0 {
        return point;
    }
    let mut out = point.to_array();
    for (i, value) in out.iter_mut().enumerate() {
        if i != axis {
            *value = (*value / grid).round() * grid;
        }
    }
    DVec3::from_array(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapping_stays_on_the_surface() {
        let p = DVec3::new(10.0, 21.0, 32.5);
        assert_eq!(
            snap_on_surface(p, DVec3::Z, 16.0),
            DVec3::new(16.0, 16.0, 32.5)
        );
        assert_eq!(
            snap_on_surface(p, -DVec3::X, 16.0),
            DVec3::new(10.0, 16.0, 32.0)
        );
        let slope = DVec3::new(0.5, 0.0, 0.8);
        assert_eq!(snap_on_surface(p, slope, 16.0), p);
    }

    #[test]
    fn topics_sort_common_empires_materials() {
        use SurfaceImageTopic::{All, Damage, Ground, Signs};
        assert!(Signs.matches("johnshandy/signs/sign_ad_gofood01"));
        assert!(Damage.matches("common/overlays/bloodstain01"));
        assert!(Ground.matches("nature/terrain/road01a_overlay"));
        assert!(!Signs.matches("decals/blood1"));
        assert!(All.matches("anything"));
    }
}
