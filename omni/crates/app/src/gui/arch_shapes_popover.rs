//! Inline non-modal Parametric Shapes & Empires Build Recipes popover (`BAUPLAN.md` Paket 4.1b).
//!
//! Anchored at top-center (`panel_rect.top() + 48.0`) with zero modal popups and zero rest-chrome
//! budget footprint. Ubuntu-Light glyph-safe labels only.

use egui::{Align, Button, DragValue, Frame, Layout, Margin, RichText, Stroke, Ui, vec2};
use omni_session::{ArchShapeParams, BuildRecipeKind};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_controls::{SegItem, segmented_switch};
use crate::gui::theme;

/// Renders the inline non-modal Shapes (`Arch/Tunnel/Cylinder/Wedge/Stairs`) & Recipes popover.
pub fn draw_arch_shapes_popover(
    ui: &mut Ui,
    state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    Frame::NONE
        .fill(theme::SURFACE_CARD)
        .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::same(12))
        .show(ui, |ui| {
            let content_w = 436.0;
            ui.set_width(content_w);

            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(if de {
                        "Formen & Bau-Rezepte"
                    } else {
                        "Shapes & Recipes"
                    })
                    .size(13.5)
                    .color(theme::TEXT_TITLE)
                    .strong(),
                );
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button(if de { "Schließen" } else { "Close" }).clicked() {
                        state.show_arch_shapes_popover = false;
                    }
                });
            });
            ui.add_space(4.0);

            let tabs = [
                SegItem {
                    label: if de { "Formen" } else { "Shapes" },
                    active: state.arch_popover_tab == 0,
                    enabled: true,
                },
                SegItem {
                    label: if de { "Bau-Rezepte" } else { "Recipes" },
                    active: state.arch_popover_tab == 1,
                    enabled: true,
                },
            ];
            if let Some(idx) =
                segmented_switch(ui, "omni_arch_popover_tabs", content_w, 26.0, &tabs)
                && idx as u8 != state.arch_popover_tab
            {
                state.arch_popover_tab = idx as u8;
                if state.arch_popover_tab == 0 {
                    state.apply_arch_shape_defaults(state.arch_shape_kind);
                } else {
                    state.apply_recipe_defaults(state.recipe_kind);
                }
            }
            ui.add_space(6.0);

            let max_h = (ui.available_height() - 4.0).clamp(140.0, 390.0);
            egui::ScrollArea::vertical()
                .id_salt("omni_arch_popover_scroll")
                .max_height(max_h)
                .show(ui, |ui| {
                    ui.set_width(content_w - 4.0);
                    ui.spacing_mut().item_spacing.y = 6.0;
                    if state.arch_popover_tab == 0 {
                        draw_shapes_tab(ui, state, content_w - 4.0, de, actions);
                    } else {
                        draw_recipes_tab(ui, state, content_w - 4.0, de, actions);
                    }
                });
        });
}

fn draw_shapes_tab(
    ui: &mut Ui,
    state: &mut EditorUiState,
    width: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let kinds = [
        (0u8, if de { "Bogen" } else { "Arch" }),
        (1, "Tunnel"),
        (2, if de { "Zylinder" } else { "Cylinder" }),
        (3, if de { "Keil" } else { "Wedge" }),
        (4, if de { "Treppe" } else { "Stairs" }),
    ];
    let segs: Vec<SegItem<'_>> = kinds
        .iter()
        .map(|&(k, lbl)| SegItem {
            label: lbl,
            active: state.arch_shape_kind == k,
            enabled: true,
        })
        .collect();
    if let Some(idx) = segmented_switch(ui, "omni_arch_shape_kind", width, 25.0, &segs)
        && idx as u8 != state.arch_shape_kind
    {
        state.apply_arch_shape_defaults(idx as u8);
    }

    match state.arch_shape_kind {
        0 => {
            dim_row(
                ui,
                if de { "Breite" } else { "Width" },
                &mut state.arch_width_hu,
                64.0..=2048.0,
                " HU",
            );
            dim_row(
                ui,
                if de { "Tiefe" } else { "Depth" },
                &mut state.arch_length_hu,
                16.0..=1024.0,
                " HU",
            );
            dim_row(
                ui,
                if de { "Wandhöhe" } else { "Wall H" },
                &mut state.arch_height_hu,
                32.0..=1024.0,
                " HU",
            );
            dim_row(
                ui,
                if de { "Bogenhöhe" } else { "Rise" },
                &mut state.arch_rise_hu,
                16.0..=512.0,
                " HU",
            );
            dim_row(
                ui,
                if de { "Dicke" } else { "Thick" },
                &mut state.arch_thickness_hu,
                8.0..=256.0,
                " HU",
            );
            u32_row(
                ui,
                if de { "Segmente" } else { "Segments" },
                &mut state.arch_segments,
                4..=16,
            );
        }
        1 => {
            dim_row(
                ui,
                if de { "Lichte Breite" } else { "Clear W" },
                &mut state.arch_width_hu,
                64.0..=2048.0,
                " HU",
            );
            dim_row(
                ui,
                if de { "Länge" } else { "Length" },
                &mut state.arch_length_hu,
                64.0..=4096.0,
                " HU",
            );
            dim_row(
                ui,
                if de { "Wandhöhe" } else { "Wall H" },
                &mut state.arch_height_hu,
                32.0..=1024.0,
                " HU",
            );
            dim_row(
                ui,
                if de { "Bogenhöhe" } else { "Rise" },
                &mut state.arch_rise_hu,
                16.0..=512.0,
                " HU",
            );
            dim_row(
                ui,
                if de { "Dicke" } else { "Thick" },
                &mut state.arch_thickness_hu,
                8.0..=256.0,
                " HU",
            );
            u32_row(
                ui,
                if de { "Segmente" } else { "Segments" },
                &mut state.arch_segments,
                4..=12,
            );
            let sc_lbl = if de {
                "16-HU VIS-Kragen (NODRAW)"
            } else {
                "16-HU VIS collar (NODRAW)"
            };
            let sc_cb = ui.checkbox(&mut state.arch_seal_collar, sc_lbl);
            crate::gui::help_tips::with_help_tip(sc_cb, ui, sc_lbl);
        }
        2 => {
            dim_row(ui, "Radius", &mut state.arch_width_hu, 16.0..=1024.0, " HU");
            dim_row(
                ui,
                if de { "Höhe" } else { "Height" },
                &mut state.arch_height_hu,
                16.0..=2048.0,
                " HU",
            );
            u32_row(
                ui,
                if de { "Seiten" } else { "Sides" },
                &mut state.arch_segments,
                3..=32,
            );
            dim_row(
                ui,
                if de {
                    "Hohl-Dicke (0=voll)"
                } else {
                    "Hollow (0=solid)"
                },
                &mut state.arch_thickness_hu,
                0.0..=256.0,
                " HU",
            );
        }
        3 => {
            dim_row(
                ui,
                if de { "Breite X" } else { "Width X" },
                &mut state.arch_width_hu,
                16.0..=2048.0,
                " HU",
            );
            dim_row(
                ui,
                if de { "Länge Y" } else { "Length Y" },
                &mut state.arch_length_hu,
                16.0..=2048.0,
                " HU",
            );
            dim_row(
                ui,
                if de { "Höhe Z" } else { "Height Z" },
                &mut state.arch_height_hu,
                16.0..=2048.0,
                " HU",
            );
        }
        _ => {
            dim_row(
                ui,
                if de { "Breite" } else { "Width" },
                &mut state.arch_width_hu,
                32.0..=1024.0,
                " HU",
            );
            dim_row(
                ui,
                if de { "Länge" } else { "Length" },
                &mut state.arch_length_hu,
                32.0..=2048.0,
                " HU",
            );
            dim_row(
                ui,
                if de { "Höhe" } else { "Height" },
                &mut state.arch_height_hu,
                16.0..=1024.0,
                " HU",
            );
            u32_row(
                ui,
                if de { "Stufen" } else { "Steps" },
                &mut state.arch_segments,
                2..=64,
            );
            let pc_lbl = if de {
                "Auto-PlayerClip Rampe"
            } else {
                "Auto-PlayerClip ramp"
            };
            let pc_cb = ui.checkbox(&mut state.arch_auto_player_clip, pc_lbl);
            crate::gui::help_tips::with_help_tip(pc_cb, ui, pc_lbl);
        }
    }

    dim_row(
        ui,
        if de { "Drehung" } else { "Yaw" },
        &mut state.arch_yaw_deg,
        -180.0..=180.0,
        "°",
    );
    let td_lbl = if de {
        "An func_detail binden (VIS-Kragen/Clip bleiben Welt)"
    } else {
        "Tie to func_detail (collar/clip stay world)"
    };
    let td_cb = ui.checkbox(&mut state.arch_tie_detail, td_lbl);
    crate::gui::help_tips::with_help_tip(td_cb, ui, td_lbl);

    if ui
        .add(primary_insert_btn(
            if de { "Form einfügen" } else { "Insert Shape" },
            width,
        ))
        .clicked()
    {
        let shape = build_arch_shape_params(state);
        actions.push(UiAction::InsertArchShape {
            shape,
            yaw_deg: state.arch_yaw_deg,
            tie_to_detail: state.arch_tie_detail,
        });
    }
}

fn draw_recipes_tab(
    ui: &mut Ui,
    state: &mut EditorUiState,
    width: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let recipes = [
        (
            BuildRecipeKind::SymmetricBridge,
            if de { "Symm. Brücke" } else { "Symm. Bridge" },
            if de {
                "Spiegelbildliche Brücke mit >= 256 HU Panzer-Durchfahrt & Rampen-PlayerClip."
            } else {
                "Mirrored deck (>= 256 HU tank width) with approach PlayerClip wedges."
            },
        ),
        (
            BuildRecipeKind::SymmetricBunker,
            "Symm. Bunker",
            if de {
                "Symmetrischer Bunker mit Schießscharte, Türöffnung und Innenlicht."
            } else {
                "Symmetric bunker with embrasure slit, doorway, and interior light."
            },
        ),
        (
            BuildRecipeKind::RetainingWall,
            if de { "Stützmauer" } else { "Retaining Wall" },
            if de {
                "Profilierte Stützmauer mit Sockel, Krone und schrägen Stützpfeilern."
            } else {
                "Profiled retaining wall with plinth, coping, and buttress wedges."
            },
        ),
        (
            BuildRecipeKind::MountainTunnelBlastGate,
            if de {
                "Gebirgstunnel-Schotttor"
            } else {
                "Tunnel Blast Gate"
            },
            if de {
                "16-HU NODRAW VIS-Kragen, 2x func_door (verriegelt), logic_relay & Signal-Beacons."
            } else {
                "16-HU NODRAW VIS collar, split locked func_door, logic_relay & beacons."
            },
        ),
    ];

    for (kind, label, desc) in recipes {
        if ui
            .selectable_label(state.recipe_kind == kind, label)
            .on_hover_text(desc)
            .clicked()
            && state.recipe_kind != kind
        {
            state.apply_recipe_defaults(kind);
        }
    }
    if let Some((_, _, desc)) = recipes.iter().find(|(k, _, _)| *k == state.recipe_kind) {
        ui.label(RichText::new(*desc).size(10.5).color(theme::TEXT_MUTED));
    }

    dim_row(
        ui,
        if de { "Breite" } else { "Width" },
        &mut state.arch_width_hu,
        64.0..=2048.0,
        " HU",
    );
    dim_row(
        ui,
        if de { "Länge" } else { "Length" },
        &mut state.arch_length_hu,
        64.0..=2048.0,
        " HU",
    );
    dim_row(
        ui,
        if de { "Höhe" } else { "Height" },
        &mut state.arch_height_hu,
        64.0..=1024.0,
        " HU",
    );
    dim_row(
        ui,
        if de { "Drehung" } else { "Yaw" },
        &mut state.arch_yaw_deg,
        -180.0..=180.0,
        "°",
    );

    if ui
        .add(primary_insert_btn(
            if de {
                "Bau-Rezept einfügen"
            } else {
                "Insert Recipe"
            },
            width,
        ))
        .clicked()
    {
        actions.push(UiAction::InsertBuildRecipe {
            recipe: state.recipe_kind,
            yaw_deg: state.arch_yaw_deg,
            width_hu: state.arch_width_hu,
            length_hu: state.arch_length_hu,
            height_hu: state.arch_height_hu,
        });
    }
}

fn build_arch_shape_params(state: &EditorUiState) -> ArchShapeParams {
    match state.arch_shape_kind {
        0 => ArchShapeParams::Arch {
            width_hu: state.arch_width_hu.max(64.0),
            depth_hu: state.arch_length_hu.max(16.0),
            wall_height_hu: state.arch_height_hu.max(32.0),
            arch_rise_hu: state.arch_rise_hu.max(16.0),
            thickness_hu: state.arch_thickness_hu.max(8.0),
            segments: state.arch_segments.clamp(4, 16),
        },
        1 => ArchShapeParams::Tunnel {
            clear_width_hu: state.arch_width_hu.max(64.0),
            length_hu: state.arch_length_hu.max(64.0),
            wall_height_hu: state.arch_height_hu.max(32.0),
            arch_rise_hu: state.arch_rise_hu.max(16.0),
            thickness_hu: state.arch_thickness_hu.max(8.0),
            segments: state.arch_segments.clamp(4, 12),
            liner_material: None,
            seal_collar: state.arch_seal_collar,
        },
        2 => ArchShapeParams::Cylinder {
            radius_hu: state.arch_width_hu.max(16.0),
            height_hu: state.arch_height_hu.max(16.0),
            sides: state.arch_segments.clamp(3, 32),
            hollow_thickness_hu: (state.arch_thickness_hu >= 1.0)
                .then_some(state.arch_thickness_hu),
        },
        3 => ArchShapeParams::Wedge {
            size: [
                state.arch_width_hu.max(16.0),
                state.arch_length_hu.max(16.0),
                state.arch_height_hu.max(16.0),
            ],
        },
        _ => ArchShapeParams::Stairs {
            width_hu: state.arch_width_hu.max(32.0),
            length_hu: state.arch_length_hu.max(32.0),
            height_hu: state.arch_height_hu.max(16.0),
            step_count: state.arch_segments.clamp(2, 64),
            auto_player_clip: state.arch_auto_player_clip,
        },
    }
}

fn dim_row(
    ui: &mut Ui,
    label: &str,
    val: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    suffix: &str,
) {
    ui.horizontal(|ui| {
        let lbl = crate::gui::help_tips::with_help_tip(
            ui.add_sized(
                vec2(142.0, 20.0),
                egui::Label::new(RichText::new(label).size(11.0).color(theme::TEXT_MUTED)),
            ),
            ui,
            label,
        );
        crate::gui::help_tips::with_help_tip(
            ui.add(DragValue::new(val).range(range).speed(4.0).suffix(suffix)),
            ui,
            label,
        )
        .labelled_by(lbl.id);
    });
}

fn u32_row(ui: &mut Ui, label: &str, val: &mut u32, range: std::ops::RangeInclusive<u32>) {
    ui.horizontal(|ui| {
        let lbl = crate::gui::help_tips::with_help_tip(
            ui.add_sized(
                vec2(142.0, 20.0),
                egui::Label::new(RichText::new(label).size(11.0).color(theme::TEXT_MUTED)),
            ),
            ui,
            label,
        );
        crate::gui::help_tips::with_help_tip(
            ui.add(DragValue::new(val).range(range).speed(0.5)),
            ui,
            label,
        )
        .labelled_by(lbl.id);
    });
}

fn primary_insert_btn(label: &str, width: f32) -> Button<'static> {
    Button::new(
        RichText::new(label.to_owned())
            .size(12.0)
            .color(theme::PLAY_TEXT)
            .strong(),
    )
    .fill(theme::PLAY_BG)
    .stroke(Stroke::new(1.0, theme::PLAY_BORDER))
    .min_size(vec2(width, 28.0))
}
