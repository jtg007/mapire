//! Contextual 2D viewport overlays rendered ONLY when a selection or active draw exists:
//! 1. Crisp anti-aliased 2D vector Studio Gizmo & Smart Block-Cage handles per viewport pane.
//! 2. Clean bottom-docked floating dimension & elevation readout (`656 × 384 × 32 HU · Z 0`,
//!    live `Δ` / `°` / resized dimensions / `FREI`), positioned cleanly above the Hybrid Mode Pill
//!    so it NEVER obscures the 3D block or gizmo.
//! 3. Compact floating Hybrid Mode Bar (`Box | Drehen | Ecken 1 | Kanten 2 | Fläche 3 | Boden G | Flip X`).
//!
//! Zero controls added to rest chrome (`EXPECTED_REST_CONTROLS == 24 <= 25` strictly preserved).

use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Pos2, Rect, RichText, Stroke, Ui, pos2,
};
use omni_session::Session;
use omni_view::GizmoMode;

use crate::gui::chrome::UiAction;
use crate::gui::gizmo_overlay_2d::paint_pane_gizmo_2d;
use crate::gui::i18n::Lang;
use crate::gui::measure_overlay_2d::paint_measure_and_polygon_overlays;
use crate::gui::state::{EditMode, EditorUiState, ToolKind};
use crate::gui::theme;
use crate::gui::tools::ToolController;
use crate::gui::tools_drag_subobj::selected_editable_block;
use crate::gui::tools_helpers::selection_bounds;
use crate::gui::viewport_input::ViewportInputFrame;
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    /// Paints the anti-aliased 2D vector Studio Gizmo on every visible viewport pane, plus the
    /// contextual dimension/elevation readout and floating Hybrid Mode Pill at bottom-center.
    pub(crate) fn paint_selection_hud(
        &mut self,
        ui: &egui::Ui,
        vp_input: &ViewportInputFrame,
        actions: &mut Vec<UiAction>,
    ) {
        if self.is_playtest_active() {
            return;
        }
        let sess_arc = self.backend().session();
        let sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
        let eff_hidden = self.effective_hidden_ids(&sess);
        if self.ui_state.face_edit.show_luxel_grid {
            self.luxel_cache.refresh(&sess, &eff_hidden);
        }
        let fgd_handles =
            crate::gui::fgd_helper_overlay_2d::collect_fgd_sphere_handles(&sess, &self.ui_state);

        // 1. Crisp anti-aliased 2D vector Studio Gizmo & Smart Block-Cage per pane (below floating HUD).
        let gizmo_layer = vp_input.viewport_layer_id.unwrap_or_else(|| {
            egui::LayerId::new(
                egui::Order::Background,
                egui::Id::unique("omni_2d_studio_gizmo"),
            )
        });
        for &(view, pane_rect, aspect) in &vp_input.panes {
            let cam = self.cameras.get(view);
            let painter = ui
                .ctx()
                .layer_painter(gizmo_layer)
                .with_clip_rect(pane_rect);
            if self.ui_state.face_edit.show_luxel_grid {
                self.luxel_cache
                    .paint_pane(&painter, pane_rect, cam, aspect);
            }
            paint_pane_gizmo_2d(
                &painter,
                pane_rect,
                cam,
                aspect,
                &sess,
                &self.ui_state,
                &self.tools,
            );
            paint_measure_and_polygon_overlays(
                &painter,
                pane_rect,
                cam,
                aspect,
                &self.ui_state,
                &self.tools,
            );
            if self.ui_state.studio_42b.show_io_arrows || self.ui_state.studio_42b.io_editor_open {
                crate::gui::io_overlay_2d::paint_io_arrows_overlay(
                    &painter,
                    pane_rect,
                    cam,
                    aspect,
                    &sess,
                    &eff_hidden,
                    self.ui_state.studio_42b.show_io_arrows,
                );
            }
            if self.ui_state.studio_42b.cordon_edit_mode {
                let bounds = crate::gui::cordon_overlay_2d::effective_cordon_bounds(
                    &sess,
                    self.ui_state.studio_42b.cordon_drag.as_ref(),
                );
                crate::gui::cordon_overlay_2d::paint_cordon_handles_overlay(
                    &painter,
                    pane_rect,
                    cam,
                    aspect,
                    bounds,
                    sess.is_cordon_active(),
                    self.ui_state.studio_42b.cordon_drag.as_ref(),
                );
            }
            if !fgd_handles.is_empty() {
                crate::gui::fgd_helper_overlay_2d::paint_fgd_radius_handles_overlay(
                    &painter,
                    pane_rect,
                    cam,
                    aspect,
                    &fgd_handles,
                    self.ui_state.studio_43b.fgd_radius_drag.as_ref(),
                    self.ui_state.lang,
                );
            }
            let hover_reticle = (self.ui_state.tool == ToolKind::Chalk)
                .then_some(self.ui_state.chalk_81.hovered_world)
                .flatten()
                .map(|p| (p, self.ui_state.chalk_81.active_color()));
            crate::gui::chalk_labels_2d_81::paint_chalk_labels_2d(
                &painter,
                pane_rect,
                cam,
                aspect,
                &sess,
                hover_reticle,
                self.ui_state.lang,
            );
        }

        // 2. Clean bottom-center dimension badge + Hybrid Mode Pill on `Order::Middle`
        // (above viewport/gizmos, strictly below `Foreground` Command Palette & popovers!).
        if let Some(outer_rect) = vp_input.viewport_outer_rect
            && !self.ui_state.show_search
        {
            let has_mode_pill = should_show_selection_mode_pill(&sess, &self.ui_state, outer_rect);
            let badge_painter = ui
                .ctx()
                .layer_painter(egui::LayerId::new(
                    egui::Order::Middle,
                    egui::Id::unique("omni_live_dim_badge"),
                ))
                .with_clip_rect(outer_rect);
            paint_live_dimension_badge(
                &badge_painter,
                outer_rect,
                has_mode_pill,
                &sess,
                &self.ui_state,
                &self.tools,
                vp_input.ctrl_held,
            );
            if has_mode_pill {
                draw_selection_mode_pill(ui.ctx(), outer_rect, &sess, &mut self.ui_state, actions);
            }
        }
    }
}

/// Paints the live dimension/elevation readout cleanly anchored at bottom-center above the Hybrid
/// Mode Pill so it never collides with the 3D block or gizmo handles.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_live_dimension_badge(
    painter: &egui::Painter,
    vp_rect: Rect,
    has_mode_pill: bool,
    session: &Session,
    ui_state: &EditorUiState,
    tools: &ToolController,
    ctrl_held: bool,
) {
    let lang = ui_state.lang;
    let free_tag = if !ctrl_held {
        ""
    } else if lang == Lang::De {
        " · FREI"
    } else {
        " · FREE"
    };
    const HU_PER_METER: f64 = 39.3701;
    let fmt_meters = |sz: glam::DVec3| -> String {
        format!(
            "{:.1} × {:.1} × {:.1} m",
            sz.x / HU_PER_METER,
            sz.y / HU_PER_METER,
            sz.z / HU_PER_METER
        )
    };
    if tools.measure_readout(ui_state).is_some() && ui_state.tool == ToolKind::Measure {
        return;
    }
    let (custom_text, active_drag) = if ui_state.tool == ToolKind::Terrain
        && let Some(brush) = ui_state.terrain_sculpt.live_drag_brush
    {
        let label = crate::gui::studio_51a_state::sculpt_brush_label(brush, lang);
        let r = ui_state.terrain_sculpt.radius_hu;
        if let Some(alpha) = ui_state.terrain_sculpt.live_drag_alpha {
            (format!("{label} · R {r:.0} HU · A {alpha:.0}"), true)
        } else {
            let z = ui_state.terrain_sculpt.live_drag_hit_z.unwrap_or(0.0);
            (format!("{label} · R {r:.0} HU · Z {z:.0} HU"), true)
        }
    } else if let Some(bprev) = tools.box_preview() {
        let sz = bprev.size();
        (
            format!(
                "{:.0} × {:.0} × {:.0} HU ({}) · Z {:.0}{free_tag}",
                sz.x,
                sz.y,
                sz.z,
                fmt_meters(sz),
                bprev.min.z
            ),
            true,
        )
    } else if let Some(sel_bb) = selection_bounds(session) {
        let sz = sel_bb.size();
        if let Some(delta) = tools.move_preview_delta() {
            if ui_state.edit_mode == EditMode::Face {
                (
                    format!(
                        "{:.0} × {:.0} × {:.0} HU ({}) · Δ {:+.0}, {:+.0}, {:+.0}{free_tag}",
                        sz.x,
                        sz.y,
                        sz.z,
                        fmt_meters(sz),
                        delta.x,
                        delta.y,
                        delta.z
                    ),
                    true,
                )
            } else {
                let shifted_z = sel_bb.min.z + delta.z;
                (
                    format!(
                        "Δ {:+.0}, {:+.0}, {:+.0} HU · Z {:.0} ({:.1} m){free_tag}",
                        delta.x,
                        delta.y,
                        delta.z,
                        shifted_z,
                        shifted_z / HU_PER_METER
                    ),
                    true,
                )
            }
        } else if let Some((_, axis, delta)) = tools.deform_axis_guide() {
            let ax_name = if axis.x.abs() > 0.7 {
                "X"
            } else if axis.y.abs() > 0.7 {
                "Y"
            } else {
                "Z"
            };
            (format!("Δ{ax_name} {delta:+.0} HU{free_tag}"), true)
        } else if let Some((_, axis, deg)) = tools.rotate_preview() {
            let ax_name = if axis[0].abs() > 0.5 {
                "X"
            } else if axis[1].abs() > 0.5 {
                "Y"
            } else {
                "Z"
            };
            (format!("↻ {ax_name} {deg:+.1}°{free_tag}"), true)
        } else if let Some((_, delta)) = tools.face_resize_preview() {
            let mut live_sz = sz;
            if let Some(n) = tools.face_resize_normal() {
                let an = n.abs();
                if an.x > 0.9 {
                    live_sz.x = (live_sz.x + delta).max(1.0);
                } else if an.y > 0.9 {
                    live_sz.y = (live_sz.y + delta).max(1.0);
                } else if an.z > 0.9 {
                    live_sz.z = (live_sz.z + delta).max(1.0);
                }
            }
            (
                format!(
                    "{:.0} × {:.0} × {:.0} HU ({}) ({delta:+.0}){free_tag}",
                    live_sz.x,
                    live_sz.y,
                    live_sz.z,
                    fmt_meters(live_sz)
                ),
                true,
            )
        } else {
            (
                format!(
                    "{:.0} × {:.0} × {:.0} HU ({}) · Z {:.0}",
                    sz.x,
                    sz.y,
                    sz.z,
                    fmt_meters(sz),
                    sel_bb.min.z
                ),
                false,
            )
        }
    } else {
        return;
    };

    let y = if has_mode_pill {
        vp_rect.bottom() - 88.0
    } else {
        vp_rect.bottom() - 56.0
    };
    let screen_pt = pos2(bottom_hud_center_x(vp_rect), y.max(vp_rect.top() + 56.0));
    paint_pill_label(painter, screen_pt, &custom_text, ctrl_held || active_drag);
}

/// Centers bottom-docked selection HUD pills inside the triad-safe horizontal zone
/// `[vp_rect.left() + 72, vp_rect.right() - 10]` on compact viewports (`< 840 px`) so a full
/// 10-chip brush-entity bar never collides with the bottom-left 3D XYZ axis triad at 1280×720.
fn bottom_hud_center_x(vp_rect: Rect) -> f32 {
    if vp_rect.width() < 840.0 {
        ((vp_rect.left() + 72.0) + (vp_rect.right() - 10.0)) * 0.5
    } else {
        vp_rect.center().x
    }
}

fn paint_pill_label(painter: &egui::Painter, center: Pos2, text: &str, highlight: bool) {
    let font = FontId::proportional(11.5);
    let fg = if highlight {
        Color32::from_rgb(0xFF, 0xDB, 0x6E)
    } else {
        theme::TEXT
    };
    let galley = painter.layout_no_wrap(text.to_owned(), font, fg);
    let pad = egui::vec2(10.0, 4.0);
    let pill_rect = Rect::from_center_size(center, galley.size() + pad * 2.0);
    let border = if highlight {
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(0xFF, 0xCE, 0x4A, 0xC8))
    } else {
        Stroke::new(1.0, theme::BORDER)
    };
    painter.rect(
        pill_rect,
        CornerRadius::same(6),
        Color32::from_rgba_unmultiplied(0x16, 0x1A, 0x22, 0xE6),
        border,
        egui::StrokeKind::Inside,
    );
    painter.galley(pill_rect.min + pad, galley, fg);
}

fn should_show_selection_mode_pill(
    session: &Session,
    ui_state: &EditorUiState,
    vp_rect: Rect,
) -> bool {
    !session.selection().is_empty()
        && ui_state.tool == ToolKind::Select
        && !ui_state.show_search
        && vp_rect.width() >= 440.0
}

/// Draws the compact contextual floating Hybrid Mode Bar at bottom-center (above the hint pill)
/// ONLY when an object is selected in `Select` tool — zero overlap with the top-left viewport pill
/// at 1280×720 / 1440×900 and zero rest-chrome footprint.
pub(crate) fn draw_selection_mode_pill(
    ctx: &egui::Context,
    vp_rect: Rect,
    session: &Session,
    ui_state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
) {
    let sel = session.selection();
    let editable_block = selected_editable_block(session, ui_state).is_some();
    let has_brush_target = sel.iter().any(|id| {
        session.map().blocks.iter().any(|b| &b.id == id)
            || session
                .map()
                .entities
                .iter()
                .any(|e| &e.id == id && e.is_brush_entity())
    });
    let has_brush_entity = sel.iter().any(|id| {
        session
            .map()
            .entities
            .iter()
            .any(|e| &e.id == id && e.is_brush_entity())
    });
    let hidden = crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
    let linked_companion_count =
        crate::gui::prop_companions::count_linked_companions(session, &hidden).len();
    let de = ui_state.lang == Lang::De;

    let anchor = pos2(bottom_hud_center_x(vp_rect), vp_rect.bottom() - 46.0);
    egui::Area::new(egui::Id::unique("omni_selection_hybrid_pill"))
        .order(egui::Order::Middle)
        .fixed_pos(anchor)
        .pivot(Align2::CENTER_BOTTOM)
        .fade_in(false)
        .show(ctx, |ui| {
            Frame::new()
                .fill(Color32::from_rgba_unmultiplied(0x1A, 0x1E, 0x27, 0xEC))
                .stroke(Stroke::new(1.0, theme::BORDER))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(5, 3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.5;
                        ui.spacing_mut().button_padding = egui::vec2(4.5, 2.0);
                        let is_box = ui_state.edit_mode == EditMode::Object
                            && ui_state.gizmo_mode == GizmoMode::Universal;
                        if mode_chip(ui, "Box", is_box) {
                            ui_state.edit_mode = EditMode::Object;
                            ui_state.selected_face = None;
                            ui_state.clear_sub_selection();
                            ui_state.gizmo_mode = GizmoMode::Universal;
                        }
                        let is_rot = ui_state.edit_mode == EditMode::Object
                            && ui_state.gizmo_mode == GizmoMode::Rotate;
                        if mode_chip(ui, if de { "Drehen" } else { "Rotate" }, is_rot) {
                            ui_state.edit_mode = EditMode::Object;
                            ui_state.selected_face = None;
                            ui_state.clear_sub_selection();
                            ui_state.gizmo_mode = GizmoMode::Rotate;
                        }
                        if editable_block {
                            let is_vert = ui_state.edit_mode == EditMode::Object
                                && ui_state.gizmo_mode == GizmoMode::Vertex;
                            if mode_chip(ui, if de { "Ecken 1" } else { "Verts 1" }, is_vert) {
                                ui_state.edit_mode = EditMode::Object;
                                ui_state.selected_face = None;
                                ui_state.clear_sub_selection();
                                ui_state.gizmo_mode = GizmoMode::Vertex;
                            }
                            let is_edge = ui_state.edit_mode == EditMode::Object
                                && ui_state.gizmo_mode == GizmoMode::Edge;
                            if mode_chip(ui, if de { "Kanten 2" } else { "Edges 2" }, is_edge) {
                                ui_state.edit_mode = EditMode::Object;
                                ui_state.selected_face = None;
                                ui_state.clear_sub_selection();
                                ui_state.gizmo_mode = GizmoMode::Edge;
                            }
                            let is_face = ui_state.edit_mode == EditMode::Face;
                            if mode_chip(ui, if de { "Fläche 3" } else { "Face 3" }, is_face) {
                                ui_state.clear_sub_selection();
                                ui_state.edit_mode = EditMode::Face;
                            }
                        }
                        ui.separator();
                        if mode_chip(ui, if de { "Boden G" } else { "Ground G" }, false) {
                            actions.push(UiAction::SnapToGround);
                        }
                        if mode_chip(ui, if de { "Spiegeln" } else { "Flip X" }, false) {
                            actions.push(UiAction::FlipSelection([1.0, 0.0, 0.0]));
                        }
                        if linked_companion_count > 0 {
                            let lbl = if de {
                                format!("+{linked_companion_count} Zubehör")
                            } else {
                                format!("+{linked_companion_count} Linked")
                            };
                            if mode_chip(ui, &lbl, ui_state.link_prop_companions) {
                                ui_state.link_prop_companions = !ui_state.link_prop_companions;
                            }
                        }
                        if has_brush_target {
                            ui.separator();
                            let tie_tip = if de {
                                "Block eine Funktion geben (Strg+T): Macht aus diesem Block z. B. eine Tür, Sperrzone, Einnehm-Zone oder ein schnelles Detail-Bauteil (func_detail)."
                            } else {
                                "Tie Block to Function (Ctrl+T): Turns this block into a door, capture zone, barrier, trigger, or detail structure (func_detail)."
                            };
                            if mode_chip_tip(
                                ui,
                                if de { "Entity" } else { "Tie" },
                                ui_state.show_tie_entity_popover,
                                Some(tie_tip),
                            ) {
                                actions.push(UiAction::OpenTieToEntity);
                            }
                            let world_tip = if de {
                                "Zurück zur normalen Wand (Strg+Umschalt+W): Entfernt die Sonderfunktion und macht den Block wieder zu einem festen Welt-Block."
                            } else {
                                "Move Back to World (Ctrl+Shift+W): Removes the entity function and turns the block back into a regular solid world wall."
                            };
                            if has_brush_entity
                                && mode_chip_tip(
                                    ui,
                                    if de { "Welt" } else { "World" },
                                    false,
                                    Some(world_tip),
                                )
                            {
                                actions.push(UiAction::MoveToWorld);
                            }
                            if mode_chip(
                                ui,
                                if de { "Aktionen" } else { "Ops" },
                                ui_state.show_brush_ops_popover,
                            ) {
                                ui_state.show_brush_ops_popover = !ui_state.show_brush_ops_popover;
                                if ui_state.show_brush_ops_popover {
                                    ui_state.show_tie_entity_popover = false;
                                    ui_state.show_arch_shapes_popover = false;
                                    ui_state.face_edit.open = false;
                                }
                            }
                            if mode_chip(ui, "UV", ui_state.face_edit.open) {
                                actions.push(UiAction::ToggleFaceEditSheet);
                            }
                        }
                    });
                });
        });
}

fn mode_chip(ui: &mut Ui, label: &str, active: bool) -> bool {
    mode_chip_tip(ui, label, active, None)
}

fn mode_chip_tip(ui: &mut Ui, label: &str, active: bool, custom_tip: Option<&str>) -> bool {
    let fill = if active {
        theme::ACCENT
    } else {
        Color32::from_rgba_unmultiplied(0x26, 0x2C, 0x38, 0xE0)
    };
    let text_col = if active {
        Color32::from_rgb(0x10, 0x13, 0x1A)
    } else {
        theme::TEXT
    };
    let resp = ui.add(
        egui::Button::new(RichText::new(label).size(11.0).color(text_col))
            .fill(fill)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(5))
            .min_size(egui::vec2(0.0, 21.0)),
    );
    let resp = if let Some(tip) = custom_tip {
        resp.on_hover_text(tip)
    } else {
        crate::gui::help_tips::with_help_tip(resp, ui, label)
    };
    resp.clicked()
}
