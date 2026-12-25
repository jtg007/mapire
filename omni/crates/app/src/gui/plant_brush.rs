//! Brush of the terrain tool that paints trees, rocks and roads, or removes plants.

use egui::{Role, Ui, WidgetInfo};
use glam::{DVec2, DVec3};
use omni_session::{
    Command, Entity, Map, PropSpraySpec, RoadBenchSpec, Session, SprayKind, snap_to_track,
    spray_props_on_displacements,
};
use omni_view::{GhostPreviewOverlay, OverlayState, SculptBrushPreview, ViewKind};

use crate::gui::host_actions_53::build_road_preview_points;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::slider_row;
use crate::gui::plant_brush_river::{
    COLOR_RIVER, DEFAULT_RIVER_DEPTH_HU, DEFAULT_RIVER_WIDTH_HU, RIVER_STEP_HU, river_commands,
    river_step,
};

/// Builds the atomic 1-step Undoable command batch for a live 3D `River` stroke.
pub fn build_river_commands(
    map: &Map,
    line: &[DVec3],
    width_hu: f64,
    depth_hu: f64,
    water_material: &str,
) -> Option<(Vec<Command>, f64)> {
    river_commands(map, line, width_hu, depth_hu, water_material)
}

/// Everything that a `River` stroke does on the map of `sess`, or why it cannot do anything, as
/// `(German, English)`. A flat starting floor becomes terrain in the same step.
pub fn build_river_step(
    sess: &Session,
    line: &[DVec3],
    width_hu: f64,
    depth_hu: f64,
    water_material: &str,
) -> Result<(Vec<Command>, f64), (&'static str, &'static str)> {
    river_step(sess, line, width_hu, depth_hu, water_material)
}
use crate::gui::state::{EditorUiState, ToolKind};
use crate::gui::studio_controls::{SegItem, segmented_switch};
use crate::gui::workspace_host::StudioHost;

/// Distance of plants at 0 % and 100 % density.
const SPACING_HU: (f64, f64) = (420.0, 110.0);
/// Distance of the points of a drawn road.
const ROAD_STEP_HU: f64 = 448.0;
const COLOR_PAINT: [f32; 4] = [0.36, 0.86, 0.38, 0.95];
const COLOR_ERASE: [f32; 4] = [0.95, 0.35, 0.34, 0.95];

/// What the brush paints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaintKind {
    Plants(SprayKind),
    Road,
    River,
}

impl PaintKind {
    /// Line with the mouse actions at the bottom of the view.
    pub(crate) const fn hint_line(self, lang: Lang) -> &'static str {
        match (self, lang) {
            (Self::Plants(_), Lang::En) => "LMB Drag Paint  ·  Shift Remove  ·  Esc Cancel",
            (Self::Plants(_), Lang::De) => "LMT Ziehen Malen  ·  Shift Entfernen  ·  Esc Abbrechen",
            (Self::Road, Lang::En) => "LMB Drag Road  ·  Esc Cancel",
            (Self::Road, Lang::De) => "LMT Straße ziehen  ·  Esc Abbrechen",
            (Self::River, Lang::En) => "LMB Drag River  ·  Esc Cancel",
            (Self::River, Lang::De) => "LMT Fluss ziehen  ·  Esc Abbrechen",
        }
    }
}

/// Settings and running stroke of the brush.
#[derive(Debug, Clone, PartialEq)]
pub struct PlantBrush {
    /// What the brush paints; `None` while the terrain tool shapes the ground.
    pub kind: Option<PaintKind>,
    pub density_percent: f64,
    pub river_width_hu: f64,
    pub river_depth_hu: f64,
    stroke: Option<PlantStroke>,
}

#[derive(Debug, Clone, PartialEq, Default)]
struct PlantStroke {
    erase: bool,
    last: Option<DVec3>,
    specs: Vec<PropSpraySpec>,
    /// Plants that this stroke adds.
    added: Vec<Entity>,
    /// Plants that this stroke removes.
    removed: Vec<Entity>,
    /// Middle line of the road that this stroke draws.
    road: Vec<DVec3>,
    /// Middle line of the river that this stroke carves and fills with water.
    river: Vec<DVec3>,
}

impl Default for PlantBrush {
    fn default() -> Self {
        Self {
            kind: None,
            density_percent: 60.0,
            river_width_hu: DEFAULT_RIVER_WIDTH_HU,
            river_depth_hu: DEFAULT_RIVER_DEPTH_HU,
            stroke: None,
        }
    }
}

fn matches_kind(kind: SprayKind, entity: &Entity) -> bool {
    let model = entity.properties.get("model");
    entity.classname.eq_ignore_ascii_case("prop_static") && model.is_some_and(|m| kind.includes(m))
}

impl StudioHost {
    pub(crate) fn plant_brush_active(&self) -> bool {
        self.ui_state.tool == ToolKind::Terrain
            && self.ui_state.terrain_sculpt.plants.kind.is_some()
    }

    fn plant_spot(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> Option<DVec3> {
        let cam = *self.cameras.get(view);
        let hidden = self.effective_hidden_ids(sess);
        let cut = self.ui_state.studio_43a.z_cutaway_max;
        let hit = self
            .terrain_tool
            .raycast_surface(sess, &hidden, &cam, norm, aspect, cut, None);
        if let Some((p, n)) = hit {
            self.ui_state.terrain_sculpt.hover_hit = Some((p.to_array(), n.to_array()));
        }
        hit.map(|(p, _)| p)
    }

    /// Starts a stroke. `erase` removes plants instead.
    pub(crate) fn try_plant_drag_start(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        erase: bool,
    ) -> bool {
        if !self.plant_brush_active() {
            return false;
        }
        let Some(spot) = self.plant_spot(sess, view, norm, aspect) else {
            return false;
        };
        self.ui_state.terrain_sculpt.plants.stroke = Some(PlantStroke {
            erase,
            ..PlantStroke::default()
        });
        self.extend_stroke(sess.map(), spot);
        self.backend().gesture_gate().begin_gesture();
        self.bump_overlay();
        true
    }

    /// A click without dragging paints or removes once.
    pub(crate) fn try_plant_click(
        &mut self,
        sess: &mut Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        erase: bool,
    ) -> bool {
        self.try_plant_drag_start(sess, view, norm, aspect, erase) && self.try_plant_drag_end(sess)
    }

    pub(crate) fn try_plant_drag_move(
        &mut self,
        sess: &Session,
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
    ) -> bool {
        if self.ui_state.terrain_sculpt.plants.stroke.is_none() {
            return false;
        }
        if let Some(spot) = self.plant_spot(sess, view, norm, aspect) {
            self.extend_stroke(sess.map(), spot);
            self.bump_overlay();
        }
        true
    }

    /// Commits the stroke as one undoable step.
    pub(crate) fn try_plant_drag_end(&mut self, sess: &mut Session) -> bool {
        let Some(stroke) = self.ui_state.terrain_sculpt.plants.stroke.take() else {
            return false;
        };
        self.backend().gesture_gate().end_gesture();
        let mut next_water_z = None;
        let commands: Vec<Command> = if !stroke.river.is_empty() {
            let plants = &self.ui_state.terrain_sculpt.plants;
            let mat = &self.ui_state.terrain_sculpt.dressing.water_material;
            match river_step(
                sess,
                &stroke.river,
                plants.river_width_hu,
                plants.river_depth_hu,
                mat,
            ) {
                Ok((cmds, wz)) => {
                    next_water_z = Some(wz);
                    cmds
                }
                Err((de, en)) => {
                    let text = if self.ui_state.lang == Lang::De {
                        de
                    } else {
                        en
                    };
                    self.ui_state.compile_log.push(text.to_owned());
                    self.open_log_shelf();
                    Vec::new()
                }
            }
        } else if !stroke.road.is_empty() {
            self.road_command(sess.map(), &stroke.road)
                .into_iter()
                .collect()
        } else if stroke.erase {
            let removed = stroke.removed.into_iter();
            removed.map(|e| Command::Delete { target: e.id }).collect()
        } else if stroke.added.is_empty() {
            Vec::new()
        } else {
            let specs = stroke.specs.into_iter();
            specs.map(|spec| Command::SprayProps { spec }).collect()
        };
        if !commands.is_empty() {
            match sess.apply(&commands) {
                Ok(_) => {
                    if let Some(wz) = next_water_z {
                        self.ui_state.terrain_sculpt.dressing.water_level_z = wz;
                    }
                }
                Err(err) => self.ui_state.compile_log.push(format!("{err}")),
            }
        }
        self.ui_state
            .terrain_sculpt
            .dressing
            .invalidate_depth_cache();
        self.bump_scene();
        true
    }

    pub(crate) fn cancel_plant_drag(&mut self) -> bool {
        let had = self.ui_state.terrain_sculpt.plants.stroke.take().is_some();
        if had {
            self.backend().gesture_gate().end_gesture();
            self.bump_overlay();
        }
        had
    }

    fn extend_stroke(&mut self, map: &Map, spot: DVec3) {
        let plants = &mut self.ui_state.terrain_sculpt.plants;
        match (plants.kind, &mut plants.stroke) {
            (Some(PaintKind::Plants(kind)), _) => self.add_plants(map, spot, kind),
            (Some(PaintKind::Road), Some(stroke)) => {
                // The last point follows the pointer until it is far enough from the one before.
                let line = &mut stroke.road;
                if line.len() >= 2 && line[line.len() - 2].distance(spot) < ROAD_STEP_HU {
                    line.pop();
                }
                line.push(spot);
            }
            (Some(PaintKind::River), Some(stroke)) => {
                let line = &mut stroke.river;
                if line.len() >= 2 && line[line.len() - 2].distance(spot) < RIVER_STEP_HU {
                    line.pop();
                }
                line.push(spot);
            }
            _ => {}
        }
    }

    /// The road along `line`. Its ends attach to roads nearby.
    fn road_command(&self, map: &Map, line: &[DVec3]) -> Option<Command> {
        let dressing = &self.ui_state.terrain_sculpt.dressing;
        let width_hu = dressing.road_width_hu.clamp(384.0, 640.0);
        let mut points: Vec<DVec2> = line.iter().map(|p| p.truncate()).collect();
        let snap = |p: DVec2| snap_to_track(&map.entities, p, width_hu * 0.75).unwrap_or(p);
        let (first, last) = (snap(*points.first()?), snap(*points.last()?));
        let inner = points.len().saturating_sub(1);
        points = points.drain(1.min(inner)..inner).collect();
        points.retain(|p| p.distance(first).min(p.distance(last)) >= ROAD_STEP_HU * 0.6);
        points.insert(0, first);
        points.push(last);
        if first.distance(last) < ROAD_STEP_HU * 0.5 && points.len() < 4 {
            return None;
        }
        Some(Command::GradeRoadSpline {
            spec: RoadBenchSpec {
                control_points: points.iter().map(|p| p.round().to_array()).collect(),
                width_hu,
                shoulder_hu: dressing.road_shoulder_hu.clamp(128.0, 320.0),
                max_grade_deg: dressing.road_max_grade_deg.clamp(12.0, 28.0),
                // Explicit Road paint brush strokes emit track overlays so drawn roads remain
                // visible on any terrain layer and snap cleanly to adjacent dragged roads.
                emit_road_overlays: true,
                emit_cliff_overlays: dressing.place_cliff_overlays,
                ..RoadBenchSpec::default()
            },
        })
    }

    fn add_plants(&mut self, map: &Map, spot: DVec3, kind: SprayKind) {
        let sculpt = &mut self.ui_state.terrain_sculpt;
        let radius_hu = sculpt.radius_hu.clamp(32.0, 1024.0);
        let share = (sculpt.plants.density_percent / 100.0).clamp(0.0, 1.0);
        let biome = sculpt.dressing.biome;
        let Some(stroke) = &mut sculpt.plants.stroke else {
            return;
        };
        if stroke
            .last
            .is_some_and(|l| l.distance(spot) < radius_hu * 0.6)
        {
            return;
        }
        stroke.last = Some(spot);
        if stroke.erase {
            let near = map.entities.iter().filter(|e| {
                let at = e.origin();
                matches_kind(kind, e)
                    && at.is_some_and(|o| o.truncate().distance(spot.truncate()) <= radius_hu)
            });
            for entity in near {
                if !stroke.removed.iter().any(|r| r.id == entity.id) {
                    stroke.removed.push(entity.clone());
                }
            }
            return;
        }
        let spec = PropSpraySpec {
            center: [spot.x.round(), spot.y.round()],
            radius_hu,
            spacing_hu: SPACING_HU.0 + (SPACING_HU.1 - SPACING_HU.0) * share,
            seed: map.entities.len() as u64 + stroke.specs.len() as u64,
            biome,
            kind,
            align_to_normal: false,
            ..PropSpraySpec::default()
        };
        // Exactly what the command places at the end of the stroke.
        let mut existing = map.entities.clone();
        existing.extend(stroke.added.iter().cloned());
        if let Ok(plants) = spray_props_on_displacements(&map.blocks, &existing, &spec)
            && !plants.is_empty()
        {
            stroke.added.extend(plants);
            stroke.specs.push(spec);
        }
    }

    /// Shows the brush ring and the plants of the running stroke.
    pub(crate) fn sync_plant_overlay(&self, map: &Map, overlays: &mut OverlayState) {
        if !self.plant_brush_active() {
            return;
        }
        let sculpt = &self.ui_state.terrain_sculpt;
        let erase = sculpt.plants.stroke.as_ref().is_some_and(|s| s.erase);
        let road = sculpt.plants.kind == Some(PaintKind::Road);
        let river = sculpt.plants.kind == Some(PaintKind::River);
        let radius_hu = if river {
            sculpt.plants.river_width_hu.clamp(256.0, 1024.0) * 0.5
        } else if road {
            sculpt.dressing.road_width_hu.clamp(384.0, 640.0) * 0.5
        } else {
            sculpt.radius_hu.clamp(32.0, 1024.0)
        };
        let color = if river {
            COLOR_RIVER
        } else if erase {
            COLOR_ERASE
        } else {
            COLOR_PAINT
        };
        overlays.sculpt_brush_preview =
            sculpt.hover_hit.map(|(center, normal)| SculptBrushPreview {
                center,
                normal,
                radius_hu,
                inner_radius_hu: radius_hu * 0.95,
                ramp_start: None,
                color,
            });
        let Some(stroke) = &sculpt.plants.stroke else {
            return;
        };
        if !stroke.river.is_empty() {
            let line: Vec<[f64; 3]> = stroke.river.iter().map(|p| p.to_array()).collect();
            overlays.road_spline_preview = build_road_preview_points(&map.blocks, &line);
            return;
        }
        if !stroke.road.is_empty() {
            overlays.road_spline_preview = self
                .road_command(map, &stroke.road)
                .and_then(|c| match c {
                    Command::GradeRoadSpline { spec } => Some(spec.control_points),
                    _ => None,
                })
                .map(|points| {
                    let line: Vec<_> = points
                        .iter()
                        .map(|p| [p[0], p[1], stroke.road[0].z])
                        .collect();
                    build_road_preview_points(&map.blocks, &line)
                })
                .unwrap_or_default();
            return;
        }
        let cage = |e: &Entity| {
            let at = e.origin()?;
            let half = DVec3::new(48.0, 48.0, 0.0);
            Some((
                (at - half).to_array(),
                (at + half + DVec3::Z * 160.0).to_array(),
            ))
        };
        overlays.ghost_preview = Some(GhostPreviewOverlay {
            added_entities: stroke.added.clone(),
            deleted_aabbs: stroke.removed.iter().filter_map(cage).collect(),
            ..GhostPreviewOverlay::default()
        });
    }
}

/// Switch between shaping the ground and painting; when painting also the settings for that.
/// Returns whether the brush paints.
pub(crate) fn draw_plant_brush(ui: &mut Ui, state: &mut EditorUiState, width: f32) -> bool {
    let de = state.lang == Lang::De;
    let t = |d: &'static str, e: &'static str| if de { d } else { e };
    let plants = |kind| Some(PaintKind::Plants(kind));
    let kinds = [
        (None, t("Boden", "Ground")),
        (plants(SprayKind::All), t("Wald", "Forest")),
        (plants(SprayKind::Trees), t("Bäume", "Plants")),
        (plants(SprayKind::Rocks), t("Felsen", "Rocks")),
        (Some(PaintKind::Road), t("Straße", "Road")),
        (Some(PaintKind::River), t("Fluss", "River")),
    ];
    let brush = &mut state.terrain_sculpt.plants;
    // Two 3-item rows fit comfortably inside the 260px left dock (~78px/chip, zero ellipsis).
    for (row_idx, chunk) in kinds.chunks_exact(3).enumerate() {
        let items: [SegItem; 3] = std::array::from_fn(|i| {
            let (kind, label) = chunk[i];
            SegItem {
                label,
                active: brush.kind == kind,
                enabled: true,
            }
        });
        let salt = if row_idx == 0 {
            "omni_plant_brush_r0"
        } else {
            "omni_plant_brush_r1"
        };
        if let Some(i) = segmented_switch(ui, salt, width, 24.0, &items) {
            brush.kind = chunk[i].0;
            ui.ctx().request_repaint();
        }
    }
    let tip = match brush.kind {
        None => return false,
        Some(PaintKind::Plants(_)) => {
            ui.add_space(4.0);
            let radius = &mut state.terrain_sculpt.radius_hu;
            slider_row(ui, "Radius", radius, 64.0..=1024.0, " HU", width);
            let label = t("Dichte", "Density");
            let density = &mut state.terrain_sculpt.plants.density_percent;
            slider_row(ui, label, density, 0.0..=100.0, " %", width);
            t(
                "Ziehen = malen, Umschalt + Ziehen = entfernen. Straßen und Wasser bleiben frei.",
                "Drag = paint, Shift + drag = remove. Roads and water stay clear.",
            )
        }
        Some(PaintKind::Road) => {
            ui.add_space(4.0);
            let road_width = &mut state.terrain_sculpt.dressing.road_width_hu;
            let label = t("Breite", "Width");
            slider_row(ui, label, road_width, 384.0..=640.0, " HU", width);
            t(
                "Linie ziehen, beim Loslassen entsteht die Straße. Enden schließen an nahe Straßen an.",
                "Drag a line and release it to build the road. Its ends attach to roads nearby.",
            )
        }
        Some(PaintKind::River) => {
            ui.add_space(4.0);
            let river_w = &mut state.terrain_sculpt.plants.river_width_hu;
            slider_row(
                ui,
                t("Breite", "Width"),
                river_w,
                256.0..=1024.0,
                " HU",
                width,
            );
            let river_d = &mut state.terrain_sculpt.plants.river_depth_hu;
            slider_row(ui, t("Tiefe", "Depth"), river_d, 16.0..=96.0, " HU", width);
            t(
                "Linie ziehen, beim Loslassen entsteht das Flussbett mit Source-Wasser (<= 48 HU = Panzer-Furt).",
                "Drag a line and release to carve the riverbed and fill it with Source water (<= 48 HU = tank ford).",
            )
        }
    };
    let label = egui::Label::new(
        egui::RichText::new(tip)
            .size(10.0)
            .color(crate::gui::theme::TEXT_MUTED),
    );
    ui.add(label.wrap())
        .widget_info(|| WidgetInfo::labeled(Role::Label, true, tip));
    true
}
