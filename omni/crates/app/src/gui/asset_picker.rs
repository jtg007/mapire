//! Contextual Pre-Placement Asset Browser (`Paket 3.1c` — Triple-A Studio Edition):
//! - **Props (`.mdl`)**: Empires-first VPK models, unified `Static | Dyn` switch + `Skin` capsule,
//!   recessed flat-row list with `VRAD` / `S1` pills, and compact pinned MDL footer.
//! - **Entities (FGD)**: Empires-first point classes (HL2 AI junk hidden unless searched) inside a
//!   recessed flat-row list with non-zero ground-offset badges (`+90`, `+16`, `+10`, `+128`).
//! - **Materials (VMT/VTF)**: 2-column visual VPK thumbnail grid (`64×64` lazy FIFO cache decoded
//!   strictly for visible tiles, `<= 2`/frame) + 1-click `Apply to N selected` CTA.

use egui::{Color32, RichText, Ui};
use glam::DVec3;
use omni_session::{EntityCategory, PropCategory, Session, safe_default_skin};
use omni_view::{empires_ground_offset, entity_color};

use crate::gui::asset_picker_labels::{
    entity_cat_label, entity_subtitle, nonzero_height_badge, prop_cat_label,
};
pub(crate) use crate::gui::asset_picker_materials::{
    draw_material_picker, draw_material_picker_body,
};
use crate::gui::asset_picker_widgets::{
    draw_selected_prop_footer, flat_asset_row, prop_row_button, skin_stepper_capsule,
};
use crate::gui::i18n::Lang;
use crate::gui::state::{EditorUiState, PlacementKind, PropEntityClass, ToolKind};
use crate::gui::studio_controls::{
    CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT, RowBadge, SegItem, filter_chip_grid,
    recessed_well_frame, segmented_switch, studio_search_bar,
};
use crate::gui::theme;

const MAX_PICKER_ROWS: usize = 120;

const PROP_FILTER_ROWS: &[&[PropCategory]] = &[
    &[
        PropCategory::All,
        PropCategory::Foliage,
        PropCategory::Rocks,
    ],
    &[
        PropCategory::CoverProps,
        PropCategory::Structures,
        PropCategory::Vehicles,
        PropCategory::Military,
    ],
];

const ENTITY_FILTER_ROWS: &[&[EntityCategory]] = &[
    &[
        EntityCategory::All,
        EntityCategory::CommandSpawns,
        EntityCategory::Buildings,
    ],
    &[
        EntityCategory::ResourcesFlags,
        EntityCategory::LightsAtmo,
        EntityCategory::LogicTriggers,
    ],
];

/// Renders the contextual `Entity (E)` Pre-Placement Picker (`Props | Entities | Audio/VFX`).
pub(crate) fn draw_entity_prop_picker(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<crate::gui::chrome::UiAction>,
) {
    let de = state.lang == Lang::De;
    let full_w = ui.available_width();
    let segs = [
        SegItem {
            label: "Props",
            active: state.placement_kind == PlacementKind::Props,
            enabled: true,
        },
        SegItem {
            label: if de { "Objekte" } else { "Entities" },
            active: state.placement_kind == PlacementKind::Entities,
            enabled: true,
        },
        SegItem {
            label: "Audio/VFX",
            active: state.placement_kind == PlacementKind::AudioVfx,
            enabled: true,
        },
        SegItem {
            label: "Decals",
            active: state.placement_kind == PlacementKind::Images,
            enabled: true,
        },
    ];
    if let Some(idx) = segmented_switch(ui, "omni_dock_placement_kind", full_w, 28.0, &segs) {
        state.placement_kind = match idx {
            0 => PlacementKind::Props,
            1 => PlacementKind::Entities,
            2 => PlacementKind::AudioVfx,
            _ => PlacementKind::Images,
        };
        state.tool = ToolKind::Entity;
    }
    ui.add_space(5.0);

    match state.placement_kind {
        PlacementKind::Props => draw_prop_picker_body(ui, state, session, false),
        PlacementKind::Entities => draw_entity_picker_body(ui, state, session, false),
        PlacementKind::AudioVfx => {
            crate::gui::audio_vfx_browser::draw_audio_vfx_browser(ui, state, session, actions);
        }
        PlacementKind::Images => {
            crate::gui::surface_images_ui::draw_surface_image_picker(ui, state, session, actions);
        }
    }
}

/// Renders the searchable, categorized Empires `.mdl` Prop Browser (shared by Left Dock & Shelf).
pub(crate) fn draw_prop_picker_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    shelf_grid: bool,
) {
    let de = state.lang == Lang::De;
    let catalog = session.assets();

    let search_salt = if shelf_grid {
        "omni_shelf_prop_search"
    } else {
        "omni_dock_prop_search"
    };
    let hint = if de {
        "Props suchen..."
    } else {
        "Search props..."
    };
    studio_search_bar(ui, search_salt, &mut state.prop_query, hint, de);
    ui.add_space(4.0);

    let filter_salt = if shelf_grid {
        "omni_shelf_prop_cat"
    } else {
        "omni_dock_prop_cat"
    };
    if let Some(cat) = filter_chip_grid(
        ui,
        filter_salt,
        PROP_FILTER_ROWS,
        state.prop_category,
        shelf_grid,
        |c| prop_cat_label(c, de),
    ) {
        state.prop_category = cat;
    }
    ui.add_space(4.0);

    let inspected = catalog.inspect_model(&state.active_prop_model);
    let max_skins = inspected.as_ref().map_or(8, |h| h.skin_count.max(1)) as i32;
    state.active_prop_skin = state.active_prop_skin.clamp(0, (max_skins - 1).max(0));

    let full_w = ui.available_width();
    let static_ok = inspected.as_ref().is_none_or(|h| h.is_static_prop);
    let skin_w = 96.0_f32.min(full_w * 0.44);
    let mode_w = if shelf_grid {
        152.0
    } else {
        (full_w - skin_w - 5.0).max(96.0)
    };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let mode_items = [
            SegItem {
                label: if de { "Statisch" } else { "Static" },
                active: state.active_prop_class == PropEntityClass::Static,
                enabled: static_ok,
            },
            SegItem {
                label: if de { "Dynam." } else { "Dynamic" },
                active: state.active_prop_class == PropEntityClass::Dynamic,
                enabled: true,
            },
        ];
        let mode_salt = if shelf_grid {
            "omni_shelf_prop_cls"
        } else {
            "omni_dock_prop_cls"
        };
        if let Some(idx) = segmented_switch(ui, mode_salt, mode_w, 24.0, &mode_items) {
            state.active_prop_class = if idx == 0 {
                PropEntityClass::Static
            } else {
                PropEntityClass::Dynamic
            };
        }
        let skin_salt = if shelf_grid {
            "omni_shelf_skin"
        } else {
            "omni_dock_skin"
        };
        skin_stepper_capsule(ui, skin_salt, session, state, max_skins, skin_w);
    });
    ui.add_space(5.0);

    let items = catalog.list_props(
        &state.prop_query,
        state.prop_category,
        false,
        MAX_PICKER_ROWS,
    );
    let footer_reserve = if shelf_grid {
        0.0
    } else if state.prop_auto_companions {
        118.0
    } else {
        92.0
    };
    let list_h = (ui.available_height() - footer_reserve).max(40.0);

    let scroll_id = if shelf_grid {
        "omni_shelf_prop_list"
    } else {
        "omni_dock_prop_list"
    };
    draw_scrollable_well(ui, scroll_id, list_h, shelf_grid, |ui, inner_w| {
        if items.is_empty() {
            empty_picker_note(
                ui,
                if de {
                    "Keine passenden Props."
                } else {
                    "No matching props."
                },
            );
            return;
        }
        render_well_items(
            ui,
            inner_w,
            shelf_grid,
            210.0,
            &items,
            |ui, entry, row_w| {
                let selected = state.active_prop_model.eq_ignore_ascii_case(&entry.model)
                    && state.placement_kind == PlacementKind::Props;
                if prop_row_button(ui, entry, selected, row_w, shelf_grid) {
                    state.active_prop_model = entry.model.clone();
                    state.placement_kind = PlacementKind::Props;
                    state.tool = ToolKind::Entity;
                    state.active_prop_skin =
                        safe_default_skin(&entry.model, catalog.banned_models());
                    state.active_prop_class = if catalog
                        .inspect_model(&entry.model)
                        .is_some_and(|h| !h.is_static_prop)
                    {
                        PropEntityClass::Dynamic
                    } else {
                        PropEntityClass::Static
                    };
                }
            },
        );
    });

    if !shelf_grid {
        ui.add_space(4.0);
        crate::gui::prop_companions_ui::draw_prop_companion_picker_strip(ui, state);
        ui.add_space(4.0);
        draw_selected_prop_footer(ui, state, session, inspected.as_ref());
    }
}

/// Renders the searchable, categorized Empires FGD Entity Browser (shared by Left Dock & Shelf).
pub(crate) fn draw_entity_picker_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    shelf_grid: bool,
) {
    let de = state.lang == Lang::De;
    let catalog = session.assets();
    let search_salt = if shelf_grid {
        "omni_shelf_entity_search"
    } else {
        "omni_dock_entity_search"
    };
    let hint = if de {
        "Objekte suchen..."
    } else {
        "Search entities..."
    };
    studio_search_bar(ui, search_salt, &mut state.entity_query, hint, de);
    ui.add_space(4.0);

    let filter_salt = if shelf_grid {
        "omni_shelf_entity_cat"
    } else {
        "omni_dock_entity_cat"
    };
    if let Some(cat) = filter_chip_grid(
        ui,
        filter_salt,
        ENTITY_FILTER_ROWS,
        state.entity_category,
        shelf_grid,
        |c| entity_cat_label(c, de),
    ) {
        state.entity_category = cat;
    }
    ui.add_space(5.0);

    let items =
        catalog.search_point_entities(&state.entity_query, state.entity_category, MAX_PICKER_ROWS);
    let list_h = ui.available_height().max(40.0);
    let scroll_id = if shelf_grid {
        "omni_shelf_entity_list"
    } else {
        "omni_dock_entity_list"
    };

    draw_scrollable_well(ui, scroll_id, list_h, shelf_grid, |ui, inner_w| {
        if items.is_empty() {
            empty_picker_note(
                ui,
                if de {
                    "Keine passenden Objekte."
                } else {
                    "No matching entities."
                },
            );
            return;
        }
        render_well_items(ui, inner_w, shelf_grid, 220.0, &items, |ui, item, row_w| {
            let selected = state
                .active_entity_class
                .eq_ignore_ascii_case(&item.classname)
                && state.placement_kind == PlacementKind::Entities;
            let off_z = empires_ground_offset(&item.classname, DVec3::Z).z;
            let dot_f = entity_color(&item.classname);
            let dot = Color32::from_rgb(
                (dot_f[0] * 255.0) as u8,
                (dot_f[1] * 255.0) as u8,
                (dot_f[2] * 255.0) as u8,
            );
            let z_text = nonzero_height_badge(off_z);
            let badge = z_text.as_deref().map(|txt| RowBadge {
                text: txt,
                bg: CHIP_ACTIVE_BG,
                border: CHIP_ACTIVE_BORDER,
                fg: CHIP_ACTIVE_TEXT,
            });
            let sub = entity_subtitle(&item.classname, &item.description, state.lang);
            if flat_asset_row(
                ui,
                dot,
                &item.classname,
                sub,
                badge,
                selected,
                row_w,
                shelf_grid,
            ) {
                state.active_entity_class = item.classname.clone();
                state.placement_kind = PlacementKind::Entities;
                state.tool = ToolKind::Entity;
            }
        });
    });
}

fn draw_scrollable_well(
    ui: &mut Ui,
    scroll_id: &str,
    height: f32,
    padded: bool,
    body: impl FnOnce(&mut Ui, f32),
) {
    let pad = if padded { 5 } else { 0 };
    let inner_h = (height - f32::from(pad) * 2.0 - 2.0).max(32.0);
    recessed_well_frame(pad).show(ui, |ui| {
        ui.set_width(ui.available_width());
        egui::ScrollArea::vertical()
            .id_salt(scroll_id)
            .auto_shrink([false, false])
            .min_scrolled_height(inner_h.min(64.0))
            .max_height(inner_h)
            .show(ui, |ui| {
                let inner_w = ui.available_width();
                body(ui, inner_w);
            });
    });
}

fn render_well_items<T>(
    ui: &mut Ui,
    inner_w: f32,
    shelf_grid: bool,
    min_card_w: f32,
    items: &[T],
    mut draw_one: impl FnMut(&mut Ui, &T, f32),
) {
    if shelf_grid {
        let gap = 5.0;
        let cols = ((inner_w + gap) / min_card_w).floor().max(1.0) as usize;
        let card_w = ((inner_w - gap * (cols as f32 - 1.0)) / cols as f32).floor();
        ui.spacing_mut().item_spacing.y = gap;
        for chunk in items.chunks(cols) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for item in chunk {
                    draw_one(ui, item, card_w);
                }
            });
        }
    } else {
        ui.spacing_mut().item_spacing.y = 0.0;
        for item in items {
            draw_one(ui, item, inner_w);
        }
    }
}

pub(crate) fn empty_picker_note(ui: &mut Ui, text: &str) {
    ui.add_space(12.0);
    ui.vertical_centered(|ui| {
        ui.label(RichText::new(text).size(11.0).color(theme::TEXT_SUBTLE));
    });
}
