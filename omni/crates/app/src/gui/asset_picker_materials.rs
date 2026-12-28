//! Contextual `Block (B)` 2-Column Visual Material Browser (shared by Left Dock & Bottom Shelf).

use egui::{CornerRadius, DragValue, Frame, Margin, RichText, Stroke, Ui, vec2};
use omni_session::{Command, FaceSelector, MaterialCategory, Session};

use crate::gui::asset_picker::empty_picker_note;
use crate::gui::asset_picker_labels::{material_cat_label, material_cat_tooltip};
use crate::gui::asset_picker_widgets::{fetch_or_decode_thumbnail, material_thumb_tile};
use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::{BlockShapePreset, EditMode, EditorUiState};
use crate::gui::studio_controls::{
    CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT, SegItem, filter_chip_grid_with_tooltips,
    recessed_well_frame, segmented_switch, studio_search_bar,
};
use crate::gui::theme;

const MAX_MATERIAL_ROWS: usize = 120;

const MATERIAL_FILTER_ROWS: &[&[MaterialCategory]] = &[
    &[
        MaterialCategory::All,
        MaterialCategory::Concrete,
        MaterialCategory::Wall,
        MaterialCategory::WoodBrick,
    ],
    &[
        MaterialCategory::Nature,
        MaterialCategory::Metal,
        MaterialCategory::Water,
        MaterialCategory::DevTools,
    ],
];

/// Renders the contextual `Block (B)` 2-Column Visual Material Browser.
pub(crate) fn draw_material_picker(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    draw_material_picker_body(ui, state, session, actions, false);
}

/// Shared Material Picker body for Left Dock (`Block (B)`) and Bottom Shelf (`Tab`).
pub(crate) fn draw_material_picker_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
    shelf_grid: bool,
) {
    let de = state.lang == Lang::De;
    let catalog = session.assets();

    if !shelf_grid {
        draw_block_guide_and_presets(ui, state, de);
        ui.add_space(5.0);
    }

    let search_salt = if shelf_grid {
        "omni_shelf_mat_search"
    } else {
        "omni_dock_mat_search"
    };
    let hint = if de {
        "Texturen suchen..."
    } else {
        "Search materials..."
    };
    studio_search_bar(ui, search_salt, &mut state.material_query, hint, de);
    ui.add_space(4.0);

    let filter_salt = if shelf_grid {
        "omni_shelf_mat_cat"
    } else {
        "omni_dock_mat_cat"
    };
    if let Some(cat) = filter_chip_grid_with_tooltips(
        ui,
        filter_salt,
        MATERIAL_FILTER_ROWS,
        state.material_category,
        shelf_grid,
        |c| material_cat_label(c, de),
        |c| material_cat_tooltip(c, state.lang),
    ) {
        state.material_category = cat;
    }

    // Include BOTH world blocks AND brush entities (`func_door`, `func_detail`) in 1-click Apply.
    // In Face Mode (`3`) with a single brush entity selected, target the active child block ID
    // (`selected_editable_block`) so sibling child blocks are never textured unintentionally.
    let sel = session.selection();
    let sel_targets: Vec<String> = if sel.len() == 1
        && state.edit_mode == EditMode::Face
        && let Some((edit_bid, _)) =
            crate::gui::tools_drag_subobj::selected_editable_block(session, state)
    {
        vec![edit_bid]
    } else {
        sel.into_iter()
            .filter(|id| {
                session.map().blocks.iter().any(|b| &b.id == id)
                    || session
                        .map()
                        .entities
                        .iter()
                        .any(|e| &e.id == id && e.is_brush_entity())
            })
            .collect()
    };
    if !sel_targets.is_empty() {
        ui.add_space(5.0);
        let btn_lbl = if de {
            format!("Auf {} Auswahl anwenden", sel_targets.len())
        } else {
            format!("Apply to {} selected", sel_targets.len())
        };
        let btn = ui.add(
            egui::Button::new(RichText::new(&btn_lbl).size(11.0).color(theme::PLAY_TEXT))
                .fill(theme::PLAY_BG)
                .stroke(Stroke::new(1.0, theme::PLAY_BORDER))
                .corner_radius(CornerRadius::same(5))
                .min_size(vec2(ui.available_width(), 26.0)),
        );
        if crate::gui::help_tips::with_help_tip(btn, ui, &btn_lbl).clicked() {
            state.inspector_draft_material = state.active_material.clone();
            let face_sel = if state.edit_mode == EditMode::Face {
                state.selected_face.map(FaceSelector::Index)
            } else {
                None
            };
            let cmds: Vec<Command> = sel_targets
                .into_iter()
                .map(|target| Command::Texture {
                    target,
                    face: face_sel.clone(),
                    material: state.active_material.clone(),
                    u_offset: None,
                    v_offset: None,
                    u_scale: None,
                    v_scale: None,
                    rotation: None,
                })
                .collect();
            actions.push(UiAction::ApplyCommands(cmds));
        }
    }
    ui.add_space(5.0);

    let items = catalog.search_brush_materials(
        &state.material_query,
        state.material_category,
        MAX_MATERIAL_ROWS,
    );
    let list_h = ui.available_height().max(40.0);
    let scroll_id = if shelf_grid {
        "omni_shelf_mat_list"
    } else {
        "omni_dock_mat_list"
    };

    let mut decoded_this_frame = 0usize;
    let mut pending_more = false;
    let ctx = ui.ctx().clone();
    crate::gui::asset_picker_widgets::sync_thumb_cache_epoch(
        &ctx,
        state.studio_42b.assets_71a.thumb_cache_epoch,
    );

    recessed_well_frame(5).show(ui, |ui| {
        ui.set_width(ui.available_width());
        let inner_h = (list_h - 12.0).max(32.0);
        egui::ScrollArea::vertical()
            .id_salt(scroll_id)
            .auto_shrink([false, false])
            .min_scrolled_height(inner_h.min(64.0))
            .max_height(inner_h)
            .show(ui, |ui| {
                let inner_w = (ui.available_width() - 4.0).max(120.0);
                if items.is_empty() {
                    empty_picker_note(
                        ui,
                        if de {
                            "Keine passenden Texturen."
                        } else {
                            "No matching materials."
                        },
                    );
                    return;
                }
                let gap = 5.0;
                let cols = if shelf_grid {
                    ((inner_w + gap) / 118.0).floor().max(1.0) as usize
                } else {
                    2
                };
                let tile_w = ((inner_w - gap * (cols as f32 - 1.0)) / cols as f32).floor();
                let tile_h = if shelf_grid { 84.0 } else { 82.0 };
                ui.spacing_mut().item_spacing.y = gap;

                for chunk in items.chunks(cols) {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = gap;
                        for mat in chunk {
                            let selected = state.active_material.eq_ignore_ascii_case(mat);
                            let clicked = material_thumb_tile(
                                ui,
                                mat,
                                state.lang,
                                selected,
                                tile_w,
                                tile_h,
                                || {
                                    fetch_or_decode_thumbnail(
                                        &ctx,
                                        session,
                                        mat,
                                        &mut decoded_this_frame,
                                        &mut pending_more,
                                    )
                                },
                            );
                            if clicked {
                                state.active_material = mat.to_ascii_uppercase();
                            }
                        }
                    });
                }
            });
    });

    if pending_more {
        ctx.request_repaint();
    }
}

/// 1-line beginner drag hint + 5 quick shape presets (`Block / Wall / Floor / Room / Polygon`) + editable HU dims.
fn draw_block_guide_and_presets(ui: &mut Ui, state: &mut EditorUiState, de: bool) {
    let full_w = ui.available_width();
    let hint = match (state.block_preset, de) {
        (BlockShapePreset::Block, true) => "Links ziehen im 3D = Block bauen",
        (BlockShapePreset::Block, false) => "Left-drag in 3D = Create block",
        (BlockShapePreset::Wall, true) => "Links ziehen im 3D = Wand bauen",
        (BlockShapePreset::Wall, false) => "Left-drag in 3D = Draw wall",
        (BlockShapePreset::Floor, true) => "Links ziehen im 3D = Boden bauen",
        (BlockShapePreset::Floor, false) => "Left-drag in 3D = Create floor",
        (BlockShapePreset::Room, true) => "Links ziehen im 3D = Raum (6 Blöcke)",
        (BlockShapePreset::Room, false) => "Left-drag in 3D = Room (6 brushes)",
        (BlockShapePreset::Polygon, true) => {
            "Klick = Ecke setzen · Enter / Startpunkt = Block erzeugen · Backspace = letzte Ecke · Esc = Abbruch"
        }
        (BlockShapePreset::Polygon, false) => {
            "Click = add corner · Enter / start dot = create block · Backspace = undo corner · Esc = cancel"
        }
    };
    Frame::NONE
        .fill(CHIP_ACTIVE_BG)
        .stroke(Stroke::new(1.0, CHIP_ACTIVE_BORDER))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(7, 4))
        .show(ui, |ui| {
            ui.set_width((full_w - 16.0).max(80.0));
            ui.add(egui::Label::new(RichText::new(hint).size(10.0).color(CHIP_ACTIVE_TEXT)).wrap());
        });
    ui.add_space(4.0);

    let row1 = [
        (BlockShapePreset::Block, "Block"),
        (BlockShapePreset::Wall, if de { "Wand" } else { "Wall" }),
        (BlockShapePreset::Floor, if de { "Boden" } else { "Floor" }),
    ];
    let segs1: Vec<SegItem<'_>> = row1
        .iter()
        .map(|&(p, label)| SegItem {
            label,
            active: state.block_preset == p,
            enabled: true,
        })
        .collect();
    if let Some(idx) = segmented_switch(ui, "omni_block_shape_preset_r1", full_w, 23.0, &segs1) {
        state.select_block_preset(row1[idx].0);
    }
    ui.add_space(2.0);
    let row2 = [
        (BlockShapePreset::Room, if de { "Raum" } else { "Room" }),
        (BlockShapePreset::Polygon, "Polygon"),
    ];
    let segs2: Vec<SegItem<'_>> = row2
        .iter()
        .map(|&(p, label)| SegItem {
            label,
            active: state.block_preset == p,
            enabled: true,
        })
        .collect();
    if let Some(idx) = segmented_switch(ui, "omni_block_shape_preset_r2", full_w, 23.0, &segs2) {
        state.select_block_preset(row2[idx].0);
    }
    ui.add_space(3.0);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        match state.block_preset {
            BlockShapePreset::Block | BlockShapePreset::Polygon => {
                let lbl = ui.label(
                    RichText::new(if de { "Höhe" } else { "Height" })
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                ui.add(
                    DragValue::new(&mut state.block_height_hu)
                        .range(1..=2048)
                        .speed(4.0)
                        .suffix(" HU"),
                )
                .labelled_by(lbl.id);
            }
            BlockShapePreset::Floor => {
                let lbl = ui.label(
                    RichText::new(if de { "Dicke" } else { "Thick" })
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                ui.add(
                    DragValue::new(&mut state.block_thickness_hu)
                        .range(1..=512)
                        .speed(2.0)
                        .suffix(" HU"),
                )
                .labelled_by(lbl.id);
            }
            BlockShapePreset::Wall => {
                let h_lbl = ui.label(RichText::new("H").size(10.5).color(theme::TEXT_MUTED));
                ui.add(
                    DragValue::new(&mut state.block_height_hu)
                        .range(8..=2048)
                        .speed(4.0)
                        .suffix(" HU"),
                )
                .labelled_by(h_lbl.id);
                let t_lbl = ui.label(
                    RichText::new(if de { "Dicke" } else { "Thick" })
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                ui.add(
                    DragValue::new(&mut state.block_thickness_hu)
                        .range(2..=512)
                        .speed(2.0)
                        .suffix(" HU"),
                )
                .labelled_by(t_lbl.id);
            }
            BlockShapePreset::Room => {
                let h_lbl = ui.label(RichText::new("H").size(10.5).color(theme::TEXT_MUTED));
                ui.add(
                    DragValue::new(&mut state.block_height_hu)
                        .range(64..=2048)
                        .speed(8.0)
                        .suffix(" HU"),
                )
                .labelled_by(h_lbl.id);
                let w_lbl = ui.label(
                    RichText::new(if de { "Wand" } else { "Wall" })
                        .size(10.5)
                        .color(theme::TEXT_MUTED),
                );
                ui.add(
                    DragValue::new(&mut state.block_thickness_hu)
                        .range(4..=128)
                        .speed(2.0)
                        .suffix(" HU"),
                )
                .labelled_by(w_lbl.id);
            }
        }
    });
}
