//! Paket 4.1b `UiAction` handlers on [`StudioHost`]: Parametric `ArchShape` & `BuildRecipe`
//! insertion plus `Shapes & Recipes` popover toggle and `Polygon` vertex pop.

use glam::DVec3;
use omni_session::{ArchShapeParams, BuildRecipeKind, Command, PositionSpec};

use crate::gui::i18n::Lang;
use crate::gui::tools_helpers::selection_bounds;
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    pub(crate) fn exec_open_arch_shapes_popover(&mut self) {
        self.ui_state.show_arch_shapes_popover = !self.ui_state.show_arch_shapes_popover;
        if self.ui_state.show_arch_shapes_popover {
            self.ui_state.show_tie_entity_popover = false;
            self.ui_state.show_brush_ops_popover = false;
            self.ui_state.show_guardian_popover = false;
            self.ui_state.show_agent_popover = false;
            self.ui_state.show_compile_popover = false;
            self.ui_state.show_project_popover = false;
        }
    }

    pub(crate) fn exec_insert_arch_shape(
        &mut self,
        shape: ArchShapeParams,
        yaw_deg: f64,
        tie_to_detail: bool,
    ) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let origin = match selection_bounds(&sess) {
            Some(b) => DVec3::new(b.center().x, b.center().y, b.min.z),
            None => self.insert_spot(&sess),
        };
        let mat = self.ui_state.active_material.clone();
        let cmd = Command::ArchShape {
            name: None,
            origin: PositionSpec::Absolute(origin.to_array()),
            shape,
            yaw_deg,
            material: Some(mat),
            tie_to_detail,
        };
        let de = self.ui_state.lang == Lang::De;
        match sess.apply(&[cmd]) {
            Ok(summary) => {
                let count = summary.created_ids.len();
                if !summary.created_ids.is_empty() {
                    sess.set_selection(summary.created_ids);
                }
                self.ui_state.selected_face = None;
                self.ui_state.selected_sub_block_id = None;
                self.ui_state.clear_sub_selection();
                self.ui_state.show_arch_shapes_popover = false;
                let msg = if de {
                    format!("Form eingefügt ({count} Element(e))")
                } else {
                    format!("Inserted shape ({count} item(s))")
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Shape: {err}")),
        }
    }

    pub(crate) fn exec_insert_build_recipe(
        &mut self,
        recipe: BuildRecipeKind,
        yaw_deg: f64,
        width_hu: f64,
        length_hu: f64,
        height_hu: f64,
    ) {
        let sess_arc = self.backend().session();
        let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let origin = match selection_bounds(&sess) {
            Some(b) => DVec3::new(b.center().x, b.center().y, b.min.z),
            None => self.insert_spot(&sess),
        };
        let mat = self.ui_state.active_material.clone();
        let cmd = Command::BuildRecipe {
            name: None,
            recipe,
            origin: PositionSpec::Absolute(origin.to_array()),
            yaw_deg,
            width_hu: Some(width_hu),
            length_hu: Some(length_hu),
            height_hu: Some(height_hu),
            material: Some(mat),
        };
        let de = self.ui_state.lang == Lang::De;
        match sess.apply(&[cmd]) {
            Ok(summary) => {
                let count = summary.created_ids.len();
                if !summary.created_ids.is_empty() {
                    sess.set_selection(summary.created_ids);
                }
                self.ui_state.selected_face = None;
                self.ui_state.selected_sub_block_id = None;
                self.ui_state.clear_sub_selection();
                self.ui_state.show_arch_shapes_popover = false;
                let msg = if de {
                    format!("Bau-Rezept eingefügt ({count} Element(e))")
                } else {
                    format!("Inserted recipe ({count} item(s))")
                };
                self.ui_state.compile_log.push(msg);
                self.bump_scene();
            }
            Err(err) => self.ui_state.compile_log.push(format!("Recipe: {err}")),
        }
    }

    pub(crate) fn pop_polygon_vertex(&mut self) -> bool {
        if self.tools.pop_polygon_vertex() {
            self.bump_scene();
            true
        } else {
            false
        }
    }
}
