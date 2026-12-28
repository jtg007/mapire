use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Frame, Layout, Margin, Rect, Role, Sense, Stroke,
    StrokeKind, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::Session;

use crate::gui::asset_picker::{draw_entity_prop_picker, draw_material_picker};
use crate::gui::chrome::{UiAction, UiFrameMetrics};
use crate::gui::dock_cards::{draw_build_tab_body, draw_scene_tab_body};
use crate::gui::dock_measure::draw_measure_dock_panel;
use crate::gui::dock_terrain::draw_terrain_dock_panel;
use crate::gui::dock_world::draw_world_tab_body;
use crate::gui::icons::{IconKind, paint_icon, rail_row_button};
use crate::gui::state::{DockTab, EditMode, EditorUiState, ToolKind};
use crate::gui::studio_controls::{
    SegItem, segmented_switch, truncate_to_width, underline_tab_bar,
};
use crate::gui::theme;

/// Renders the Triple-A 260px Left Studio Dock (240px exact inner alignment rail):
/// - 4 sculpted Tool Tiles (`Select V`, `Block B`, `Clip X`, `Entity E`) with 2px active top cap
/// - Flat underline Dock Tabs (`Build` | `World` | `Scene [N]`)
/// - Contextual `Object 4 | Face 3` segmented switch (shown only in `Select`/`Clip`)
/// - Contextual Pre-Placement Browser (in `Block`/`Entity`), visual Cards, or recessed Scene well
/// - Pinned `Asset Shelf & Log [Tab]` drawer toggle with hairline separator
pub fn draw_left_dock(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
    metrics: &mut UiFrameMetrics,
) {
    let s = state.strings();
    let dock_frame = Frame::NONE
        .fill(theme::SURFACE)
        .inner_margin(Margin::symmetric(10, 6));

    egui::Panel::left("omni_left_dock")
        .resizable(false)
        .exact_size(260.0)
        .frame(dock_frame)
        .show(ui, |ui| {
            let panel_rect = ui.max_rect();
            let full_w = ui.available_width();
            ui.spacing_mut().item_spacing.y = 3.0;

            // 1..6: Sculpted 2x3 Studio Tool Grid (`(240 - 6) / 3 = 78px` exact, zero truncation)
            draw_tool_tile_strip(ui, state, &s, full_w, metrics);

            // 5..7: Sleek Flat Underline Dock Tabs (`Build` | `World` | `Scene [N]`)
            let scene_count = session.map().blocks.len() + session.map().entities.len();
            metrics.fixed_rest_controls += 3;
            let dock_tabs = [
                (s.dock_tab_build, None, state.dock_tab == DockTab::Build),
                (s.dock_tab_world, None, state.dock_tab == DockTab::World),
                (
                    s.dock_tab_scene,
                    Some(scene_count),
                    state.dock_tab == DockTab::Scene,
                ),
            ];
            if let Some(idx) =
                underline_tab_bar(ui, "omni_left_dock_tabs", full_w, &dock_tabs, true)
            {
                state.dock_tab = match idx {
                    0 => DockTab::Build,
                    1 => DockTab::World,
                    _ => DockTab::Scene,
                };
            }

            // Contextual `Object 4 | Face 3` Segmented Switch (shown only on selection or active
            // Face Mode per `BAUPLAN.md` §8 "Alles Weitere erscheint nur bei Bedarf")
            if !state.studio_42b.playtest_72.summary.active
                && (!session.selection().is_empty() || state.edit_mode == EditMode::Face)
                && matches!(state.tool, ToolKind::Select | ToolKind::Clip)
            {
                let obj_txt = format!("{}  4", s.mode_object_short);
                let face_txt = format!("{}  3", s.mode_face_short);
                let mode_items = [
                    SegItem {
                        label: &obj_txt,
                        active: state.edit_mode == EditMode::Object,
                        enabled: true,
                    },
                    SegItem {
                        label: &face_txt,
                        active: state.edit_mode == EditMode::Face,
                        enabled: true,
                    },
                ];
                if let Some(idx) =
                    segmented_switch(ui, "omni_dock_edit_mode", full_w, 28.0, &mode_items)
                {
                    if idx == 0 {
                        state.edit_mode = EditMode::Object;
                        state.selected_face = None;
                    } else {
                        state.edit_mode = EditMode::Face;
                    }
                }
            }

            // Main Content Area (reserve 36px for crisp divider + pinned Shelf toggle)
            let body_h = (ui.available_height() - 36.0).max(60.0);
            let is_creation_build = state.dock_tab == DockTab::Build
                && matches!(state.tool, ToolKind::Entity | ToolKind::Block);
            let is_measure_build =
                state.dock_tab == DockTab::Build && state.tool == ToolKind::Measure;
            let is_terrain_build =
                state.dock_tab == DockTab::Build && state.tool == ToolKind::Terrain;
            let is_zones_build = state.dock_tab == DockTab::Build && state.tool == ToolKind::Zones;
            let is_chalk_build = state.dock_tab == DockTab::Build && state.tool == ToolKind::Chalk;
            ui.allocate_ui_with_layout(vec2(full_w, body_h), Layout::top_down(Align::Min), |ui| {
                ui.set_width(full_w);
                if is_chalk_build {
                    egui::ScrollArea::vertical()
                        .id_salt(("omni_left_dock_scroll", DockTab::Build, "chalk"))
                        .auto_shrink([false, false])
                        .max_height(body_h)
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            crate::gui::dock_chalk_81::draw_chalk_dock_panel(
                                ui, state, session, actions,
                            );
                        });
                } else if is_zones_build {
                    egui::ScrollArea::vertical()
                        .id_salt(("omni_left_dock_scroll", DockTab::Build, "zones"))
                        .auto_shrink([false, false])
                        .max_height(body_h)
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            crate::gui::dock_zones::draw_zones_dock_panel(ui, state, actions);
                        });
                } else if is_terrain_build {
                    egui::ScrollArea::vertical()
                        .id_salt(("omni_left_dock_scroll", DockTab::Build, "terrain"))
                        .auto_shrink([false, false])
                        .max_height(body_h)
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            draw_terrain_dock_panel(ui, state, session, actions);
                        });
                } else if is_measure_build {
                    egui::ScrollArea::vertical()
                        .id_salt(("omni_left_dock_scroll", DockTab::Build, "measure"))
                        .auto_shrink([false, false])
                        .max_height(body_h)
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            let readout = state.last_measure_readout;
                            draw_measure_dock_panel(ui, state, readout);
                        });
                } else if is_creation_build {
                    // Paket 3.2c: Prefabs stay 1-click reachable in ALL tools without
                    // expanding the permanent rest-chrome budget.
                    let primary_lbl = match state.tool {
                        ToolKind::Block => s.dock_sub_materials,
                        _ => s.dock_sub_assets,
                    };
                    let sub_segs = [
                        SegItem {
                            label: primary_lbl,
                            active: !state.show_build_prefabs,
                            enabled: true,
                        },
                        SegItem {
                            label: s.dock_sub_prefabs,
                            active: state.show_build_prefabs,
                            enabled: true,
                        },
                    ];
                    if let Some(idx) =
                        segmented_switch(ui, "omni_build_subtab", full_w, 25.0, &sub_segs)
                    {
                        state.show_build_prefabs = idx == 1;
                    }
                    ui.add_space(5.0);
                    let sub_h = (ui.available_height()).max(40.0);
                    if state.show_build_prefabs {
                        egui::ScrollArea::vertical()
                            .id_salt(("omni_left_dock_scroll", DockTab::Build, "prefabs"))
                            .auto_shrink([false, false])
                            .max_height(sub_h)
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                ui.spacing_mut().item_spacing.y = 5.0;
                                draw_build_tab_body(ui, state, session, &s, actions);
                            });
                    } else {
                        ui.spacing_mut().item_spacing.y = 0.0;
                        match state.tool {
                            ToolKind::Entity => {
                                draw_entity_prop_picker(ui, state, session, actions)
                            }
                            ToolKind::Block => draw_material_picker(ui, state, session, actions),
                            _ => {}
                        }
                    }
                } else if state.dock_tab == DockTab::Scene {
                    ui.spacing_mut().item_spacing.y = 0.0;
                    draw_scene_tab_body(ui, state, session, &s, actions);
                } else {
                    egui::ScrollArea::vertical()
                        .id_salt(("omni_left_dock_scroll", state.dock_tab))
                        .auto_shrink([false, false])
                        .max_height(body_h)
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.spacing_mut().item_spacing.y = 5.0;
                            match state.dock_tab {
                                DockTab::Build => {
                                    draw_build_tab_body(ui, state, session, &s, actions);
                                }
                                DockTab::World => {
                                    draw_world_tab_body(ui, state, session, &s, actions);
                                }
                                DockTab::Scene => {}
                            }
                        });
                }
            });

            // 10. Pinned Footer Drawer Toggle (`Asset Shelf & Log [Tab]`)
            ui.with_layout(Layout::bottom_up(Align::Center), |ui| {
                ui.spacing_mut().item_spacing.y = 5.0;
                metrics.fixed_rest_controls += 1;
                if rail_row_button(
                    ui,
                    IconKind::ShelfDrawer,
                    s.shelf_button,
                    Some("Tab"),
                    false,
                    state.show_shelf,
                )
                .clicked()
                {
                    state.show_shelf = !state.show_shelf;
                }
                let (sep_rect, _) = ui.allocate_exact_size(vec2(full_w, 1.0), Sense::hover());
                if ui.is_rect_visible(sep_rect) {
                    ui.painter().line_segment(
                        [
                            pos2(sep_rect.left(), sep_rect.center().y),
                            pos2(sep_rect.right(), sep_rect.center().y),
                        ],
                        Stroke::new(1.0, theme::BORDER),
                    );
                }
            });

            // Crisp 1px right structural hairline separating Left Dock from 3D Viewport
            let x = panel_rect.right() + 9.5;
            ui.painter().line_segment(
                [
                    pos2(x, panel_rect.top() - 10.0),
                    pos2(x, panel_rect.bottom() + 10.0),
                ],
                Stroke::new(1.0, theme::BORDER),
            );
        });
}

fn draw_tool_tile_strip(
    ui: &mut Ui,
    state: &mut EditorUiState,
    s: &crate::gui::i18n::UiStrings,
    full_w: f32,
    metrics: &mut UiFrameMetrics,
) {
    let tools = [
        (ToolKind::Select, IconKind::SelectCursor, s.tool_select, "V"),
        (ToolKind::Block, IconKind::BlockCube, s.tool_block, "B"),
        (ToolKind::Clip, IconKind::ClipBlade, s.tool_clip, "X"),
        (
            ToolKind::Entity,
            IconKind::EntityDiamond,
            s.tool_entity,
            "E",
        ),
        (
            ToolKind::Measure,
            IconKind::RulerMeasure,
            s.tool_measure,
            "C",
        ),
        (
            ToolKind::Terrain,
            IconKind::TerrainPeaks,
            s.tool_terrain,
            "T",
        ),
    ];
    let gap = 2.0;
    let tile_h = 22.0;
    let tile_w = (full_w - gap * 2.0) / 3.0;

    for row_idx in 0..2 {
        let (row, _) = ui.allocate_exact_size(vec2(full_w, tile_h), Sense::hover());
        for col_idx in 0..3 {
            let idx = row_idx * 3 + col_idx;
            let (kind, icon, label, key) = tools[idx];
            metrics.fixed_rest_controls += 1;
            let x0 = row.left() + col_idx as f32 * (tile_w + gap);
            let x1 = if col_idx == 2 {
                row.right()
            } else {
                x0 + tile_w
            };
            let rect = Rect::from_min_max(pos2(x0, row.top()), pos2(x1, row.bottom()));
            let resp = ui.interact(
                rect,
                ui.make_persistent_id(("omni_tool_tile", idx)),
                Sense::click(),
            );
            resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
            let resp = crate::gui::help_tips::with_help_tip(resp, ui, label);
            paint_tool_tile(
                ui,
                rect,
                icon,
                label,
                key,
                state.tool == kind,
                resp.hovered(),
            );
            if resp.clicked() {
                state.activate_tool(kind);
                ui.ctx().request_repaint();
            }
        }
        if row_idx == 0 {
            ui.add_space(gap);
        }
    }
    ui.add_space(gap);
    let (z_row, _) = ui.allocate_exact_size(vec2(full_w, 21.0), Sense::hover());
    metrics.fixed_rest_controls += 1;
    let z_lbl = match state.lang {
        crate::gui::i18n::Lang::De => "Zonen",
        crate::gui::i18n::Lang::En => "Zones",
    };
    let z_resp = ui.interact(
        z_row,
        ui.make_persistent_id(("omni_tool_tile", 6usize)),
        Sense::click(),
    );
    z_resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, z_lbl));
    let z_resp = crate::gui::help_tips::with_help_tip(z_resp, ui, z_lbl);
    paint_tool_tile(
        ui,
        z_row,
        IconKind::ZoneBounds,
        z_lbl,
        "Z",
        state.tool == ToolKind::Zones,
        z_resp.hovered(),
    );
    if z_resp.clicked() {
        state.activate_tool(ToolKind::Zones);
        ui.ctx().request_repaint();
    }
}

fn paint_tool_tile(
    ui: &Ui,
    rect: Rect,
    icon: IconKind,
    label: &str,
    key: &str,
    active: bool,
    hovered: bool,
) {
    if !ui.is_rect_visible(rect) {
        return;
    }
    let p = ui.painter();
    let (bg, border, icon_col, text_col) = if active {
        (
            Color32::from_rgb(0x19, 0x26, 0x38),
            Color32::from_rgb(0x3B, 0x64, 0x94),
            theme::ACCENT,
            theme::TEXT_TITLE,
        )
    } else if hovered {
        (
            theme::SURFACE_HOVER,
            theme::BORDER_STRONG,
            theme::TEXT_TITLE,
            theme::TEXT_TITLE,
        )
    } else {
        (
            Color32::from_rgb(0x1B, 0x1E, 0x25),
            Color32::from_rgb(0x26, 0x2B, 0x35),
            theme::TEXT_MUTED,
            theme::TEXT_MUTED,
        )
    };
    p.rect(
        rect,
        theme::RADIUS_MD,
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    if active {
        let cap = Rect::from_min_max(
            pos2(rect.left() + 12.0, rect.top() + 1.0),
            pos2(rect.right() - 12.0, rect.top() + 3.0),
        );
        p.rect_filled(cap, CornerRadius::same(1), theme::ACCENT);
    }
    p.text(
        pos2(rect.right() - 4.5, rect.center().y),
        Align2::RIGHT_CENTER,
        key,
        FontId::monospace(8.0),
        if active {
            theme::ACCENT
        } else {
            theme::TEXT_SUBTLE
        },
    );
    paint_icon(
        p,
        Rect::from_center_size(pos2(rect.left() + 10.5, rect.center().y), vec2(12.0, 12.0)),
        icon,
        icon_col,
    );
    let lbl_font = FontId::proportional(9.5);
    let fitted = truncate_to_width(p, label, &lbl_font, (rect.width() - 31.0).max(24.0));
    p.text(
        pos2(rect.left() + 19.0, rect.center().y),
        Align2::LEFT_CENTER,
        fitted,
        lbl_font,
        text_col,
    );
}
