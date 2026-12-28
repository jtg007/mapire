//! `Decals` tab of the `Entity (E)` tool and the inspector card of overlays and decals.

use egui::{CornerRadius, DragValue, RichText, ScrollArea, Stroke, Ui, vec2};
use omni_session::{Command, EditOverlayCmd, Entity, Session, SurfaceImageKind};
use omni_view::{DECAL_TEXTURE_PREFIX, OverlayFrame};

use crate::gui::asset_picker::empty_picker_note;
use crate::gui::asset_picker_widgets::{fetch_or_decode_thumbnail, material_thumb_tile};
use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::inspector_cards::draw_card_eyebrow;
use crate::gui::inspector_transform::studio_mini_btn;
use crate::gui::state::{EditorUiState, PlacementKind, ToolKind};
use crate::gui::studio_controls::{
    SegItem, filter_chip_grid, recessed_well_frame, segmented_switch, studio_search_bar,
};
use crate::gui::surface_images::SurfaceImageTopic;
use crate::gui::theme;

const MAX_IMAGE_ROWS: usize = 160;
const TOPIC_ROWS: &[&[SurfaceImageTopic]] = &[
    &[SurfaceImageTopic::All, SurfaceImageTopic::Signs],
    &[SurfaceImageTopic::Ground, SurfaceImageTopic::Damage],
];

/// Searchable image list with kind, size and rotation for the next click.
pub(crate) fn draw_surface_image_picker(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let full_w = ui.available_width();
    let kinds = [SurfaceImageKind::Overlay, SurfaceImageKind::Decal];
    let segs = kinds.map(|kind| SegItem {
        label: kind_label(kind),
        active: state.surface_images.kind == kind,
        enabled: true,
    });
    if let Some(idx) = segmented_switch(ui, "omni_dock_image_kind", full_w, 24.0, &segs) {
        state.surface_images.kind = kinds[idx];
    }
    ui.add_space(3.0);
    ui.label(
        RichText::new(kind_hint(state.surface_images.kind, de))
            .size(10.5)
            .color(theme::TEXT_MUTED),
    );
    ui.add_space(4.0);
    if state.surface_images.kind == SurfaceImageKind::Overlay {
        let images = &mut state.surface_images;
        draw_size_row(ui, &mut images.size, &mut images.rotation_deg, de);
        ui.add_space(4.0);
    }

    let hint = if de {
        "Bilder suchen..."
    } else {
        "Search images..."
    };
    studio_search_bar(
        ui,
        "omni_dock_image_search",
        &mut state.surface_images.query,
        hint,
        de,
    );
    ui.add_space(4.0);
    if let Some(topic) = filter_chip_grid(
        ui,
        "omni_dock_image_topic",
        TOPIC_ROWS,
        state.surface_images.topic,
        false,
        |topic| topic_label(topic, de),
    ) {
        state.surface_images.topic = topic;
    }
    draw_apply_to_selection(ui, state, session, actions);
    if let Some(notice) = &state.surface_images.notice {
        ui.add_space(4.0);
        ui.label(RichText::new(notice).size(11.0).color(theme::WARN_TEXT));
    }
    ui.add_space(5.0);
    draw_image_grid(ui, state, session);
}

fn draw_image_grid(ui: &mut Ui, state: &mut EditorUiState, session: &Session) {
    let de = state.lang == Lang::De;
    let all = state.surface_images.materials(session);
    let query = state.surface_images.query.trim().to_ascii_lowercase();
    let topic = state.surface_images.topic;
    let items: Vec<&String> = all
        .iter()
        .filter(|m| topic.matches(m) && query.split_whitespace().all(|w| m.contains(w)))
        .take(MAX_IMAGE_ROWS)
        .collect();

    let ctx = ui.ctx().clone();
    let (mut decoded, mut pending_more) = (0usize, false);
    let mut chosen = None;
    let inner_h = (ui.available_height() - 12.0).max(40.0);
    recessed_well_frame(5).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ScrollArea::vertical()
            .id_salt("omni_dock_image_list")
            .auto_shrink([false, false])
            .min_scrolled_height(inner_h.min(64.0))
            .max_height(inner_h)
            .show(ui, |ui| {
                if items.is_empty() {
                    empty_picker_note(ui, empty_note(all.is_empty(), de));
                    return;
                }
                let gap = 5.0;
                let tile_w = ((ui.available_width() - 4.0 - gap) / 2.0).floor().max(60.0);
                ui.spacing_mut().item_spacing = vec2(gap, gap);
                for pair in items.chunks(2) {
                    ui.horizontal(|ui| {
                        for material in pair {
                            let selected = state.surface_images.material == **material;
                            let key = format!("{DECAL_TEXTURE_PREFIX}{material}");
                            let clicked = material_thumb_tile(
                                ui,
                                material,
                                state.lang,
                                selected,
                                tile_w,
                                82.0,
                                || {
                                    fetch_or_decode_thumbnail(
                                        &ctx,
                                        session,
                                        &key,
                                        &mut decoded,
                                        &mut pending_more,
                                    )
                                },
                            );
                            if clicked {
                                chosen = Some((*material).clone());
                            }
                        }
                    });
                }
            });
    });
    if let Some(material) = chosen {
        state.surface_images.choose(session, &material);
        state.placement_kind = PlacementKind::Images;
        state.tool = ToolKind::Entity;
    }
    if pending_more {
        ctx.request_repaint();
    }
}

/// One-click material swap for selected overlays and decals.
fn draw_apply_to_selection(
    ui: &mut Ui,
    state: &EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let material = &state.surface_images.material;
    let selected = session.selection_set();
    let targets: Vec<&Entity> = session
        .map()
        .entities
        .iter()
        .filter(|e| selected.contains(&e.id) && is_image(e))
        .filter(|e| image_material(e).is_some_and(|m| !m.eq_ignore_ascii_case(material)))
        .collect();
    if material.is_empty() || targets.is_empty() {
        return;
    }
    ui.add_space(5.0);
    let label = if state.lang == Lang::De {
        format!("Bild bei {} Auswahl ersetzen", targets.len())
    } else {
        format!("Replace image on {} selected", targets.len())
    };
    let button = egui::Button::new(RichText::new(&label).size(11.0).color(theme::PLAY_TEXT))
        .fill(theme::PLAY_BG)
        .stroke(Stroke::new(1.0, theme::PLAY_BORDER))
        .corner_radius(CornerRadius::same(5))
        .min_size(vec2(ui.available_width(), 26.0));
    let resp = ui.add(button);
    if crate::gui::help_tips::with_help_tip(resp, ui, &label).clicked() {
        let commands = targets
            .into_iter()
            .map(|e| {
                Command::EditOverlay(Box::new(EditOverlayCmd {
                    target: e.id.clone(),
                    material: Some(material.clone()),
                    ..Default::default()
                }))
            })
            .collect();
        actions.push(UiAction::ApplyCommands(commands));
    }
}

/// Inspector card with size, rotation and a hint when the image touches no surface.
pub(crate) fn draw_surface_image_card(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    entity: &Entity,
    actions: &mut Vec<UiAction>,
) {
    if !is_image(entity) {
        return;
    }
    let de = state.lang == Lang::De;
    let frame = OverlayFrame::from_entity(entity);
    let key = (entity.id.clone(), session.revision());
    if state.surface_images.draft_key.as_ref() != Some(&key) && !ui.ctx().egui_is_using_pointer() {
        let images = &mut state.surface_images;
        images.lost = omni_view::image_is_lost(session.map(), &entity.id, &images.decal_sizes);
        if let Some(frame) = &frame {
            images.draft_size = frame.size().map(round_tenth);
            images.draft_rotation = round_tenth(frame.rotation_deg());
        }
        images.draft_key = Some(key);
    }
    let edit = |size, rotation_deg| {
        UiAction::ApplyCommands(vec![Command::EditOverlay(Box::new(EditOverlayCmd {
            target: entity.id.clone(),
            material: None,
            size,
            rotation_deg,
        }))])
    };
    theme::studio_card_frame().show(ui, |ui| {
        let title = if de {
            "BILD AUF FLÄCHE"
        } else {
            "SURFACE IMAGE"
        };
        let tag = if frame.is_some() { "Overlay" } else { "Decal" };
        draw_card_eyebrow(ui, title, tag);
        ui.add_space(5.0);
        if state.surface_images.lost {
            draw_lost_hint(ui, de);
            if let Some(frame) = &frame {
                let label = if de {
                    "An Fläche heften"
                } else {
                    "Attach to surface"
                };
                let width = ui.available_width();
                let button = ui.horizontal(|ui| studio_mini_btn(ui, width, label, false));
                if button.inner.clicked() {
                    actions.push(edit(Some(frame.size()), None));
                }
                ui.add_space(5.0);
            }
        }
        if frame.is_some() {
            let images = &mut state.surface_images;
            if draw_size_row(ui, &mut images.draft_size, &mut images.draft_rotation, de) {
                actions.push(edit(Some(images.draft_size), Some(images.draft_rotation)));
            }
            ui.add_space(5.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let width = ((ui.available_width() - 4.0) / 2.0).floor();
                let turn = if de { "90° drehen" } else { "Turn 90°" };
                if studio_mini_btn(ui, width, turn, false).clicked() {
                    let deg = (state.surface_images.draft_rotation + 90.0).rem_euclid(360.0);
                    actions.push(edit(None, Some(deg)));
                }
                let natural = if de { "Bildgröße" } else { "Image size" };
                if studio_mini_btn(ui, width, natural, false).clicked()
                    && let Some(decal) =
                        image_material(entity).and_then(|m| session.assets().load_decal(m))
                {
                    actions.push(edit(Some(decal.default_overlay_size()), None));
                }
            });
        } else {
            ui.label(
                RichText::new(kind_hint(SurfaceImageKind::Decal, de))
                    .size(11.0)
                    .color(theme::TEXT_MUTED),
            );
        }
        let swap = if de {
            "Anderes Bild wählen"
        } else {
            "Choose another image"
        };
        ui.add_space(5.0);
        let width = ui.available_width();
        let clicked = ui.horizontal(|ui| studio_mini_btn(ui, width, swap, false).clicked());
        if clicked.inner {
            state.show_build_prefabs = false;
            state.placement_kind = PlacementKind::Images;
            state.activate_tool(ToolKind::Entity);
        }
    });
}

fn draw_lost_hint(ui: &mut Ui, de: bool) {
    let text = if de {
        "Haftet auf keiner Fläche und ist im Spiel unsichtbar. Schieb das Bild auf einen Block oder das Gelände."
    } else {
        "Sticks to no surface and stays invisible in game. Move the image onto a block or the terrain."
    };
    ui.label(RichText::new(text).size(11.0).color(theme::WARN_TEXT));
    ui.add_space(5.0);
}

/// Width, height and rotation fields. Returns `true` when an edit is finished.
fn draw_size_row(ui: &mut Ui, size: &mut [f64; 2], rotation: &mut f64, de: bool) -> bool {
    let busy = ui.ctx().egui_is_using_pointer();
    let mut finished = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let [width, height] = size;
        let fields = [
            (if de { "B" } else { "W" }, width, 1.0..=16384.0, " HU"),
            ("H", height, 1.0..=16384.0, " HU"),
            (
                if de { "Dreh" } else { "Rot" },
                rotation,
                -360.0..=360.0,
                "°",
            ),
        ];
        for (label, value, range, suffix) in fields {
            let label = ui.label(RichText::new(label).size(10.5).color(theme::TEXT_MUTED));
            let resp = ui
                .add(
                    DragValue::new(value)
                        .range(range)
                        .speed(1.0)
                        .max_decimals(1)
                        .suffix(suffix),
                )
                .labelled_by(label.id);
            finished |= resp.drag_stopped() || (resp.changed() && !resp.dragged() && !busy);
        }
    });
    finished
}

fn is_image(entity: &Entity) -> bool {
    omni_view::is_overlay_or_decal(entity)
}

fn image_material(entity: &Entity) -> Option<&str> {
    omni_view::overlay_material(entity)
}

fn round_tenth(value: f64) -> f64 {
    (value * 10.0).round() / 10.0
}

const fn kind_label(kind: SurfaceImageKind) -> &'static str {
    match kind {
        SurfaceImageKind::Overlay => "Overlay",
        SurfaceImageKind::Decal => "Decal",
    }
}

const fn kind_hint(kind: SurfaceImageKind, de: bool) -> &'static str {
    match (kind, de) {
        (SurfaceImageKind::Overlay, true) => {
            "Größe und Drehung frei wählbar, gut für Straßen und Schilder."
        }
        (SurfaceImageKind::Overlay, false) => "Free size and rotation, good for roads and signs.",
        (SurfaceImageKind::Decal, true) => {
            "Feste Größe, legt sich auch um Ecken, gut für Schmutz und Schäden."
        }
        (SurfaceImageKind::Decal, false) => {
            "Fixed size, wraps around corners, good for dirt and damage."
        }
    }
}

const fn topic_label(topic: SurfaceImageTopic, de: bool) -> &'static str {
    match (topic, de) {
        (SurfaceImageTopic::All, true) => "Alle",
        (SurfaceImageTopic::All, false) => "All",
        (SurfaceImageTopic::Signs, true) => "Schilder & Zeichen",
        (SurfaceImageTopic::Signs, false) => "Signs & symbols",
        (SurfaceImageTopic::Ground, true) => "Boden & Straße",
        (SurfaceImageTopic::Ground, false) => "Ground & roads",
        (SurfaceImageTopic::Damage, true) => "Schmutz & Schäden",
        (SurfaceImageTopic::Damage, false) => "Dirt & damage",
    }
}

const fn empty_note(no_game: bool, de: bool) -> &'static str {
    match (no_game, de) {
        (true, true) => "Empires nicht gefunden. Ordner unter Mapire-Menü > Einstellungen wählen.",
        (true, false) => "Empires not found. Choose its folder under Mapire menu > Settings.",
        (false, true) => "Keine passenden Bilder.",
        (false, false) => "No matching images.",
    }
}
