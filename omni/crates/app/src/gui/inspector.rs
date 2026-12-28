use std::collections::BTreeMap;

use egui::{Frame, Margin, RichText, Stroke, Ui, pos2};
use omni_session::{Block, Command, Entity, Session};

use crate::gui::chrome::{UiAction, UiFrameMetrics};
use crate::gui::i18n::{Lang, concise_fgd_label};
use crate::gui::inspector_all_props::draw_props_table;
use crate::gui::inspector_batch::{draw_batch_entity_inspector, draw_dynamic_light_inline_banner};
pub use crate::gui::inspector_cards::essential_entity_fields;
use crate::gui::inspector_cards::{
    draw_accordion_card, draw_card_eyebrow, draw_identity_card, draw_progressive_transform_card,
    entity_center, entity_size, parse_vec3_prop,
};
use crate::gui::inspector_face::draw_face_material_uv_card;
use crate::gui::inspector_smartedit::{collect_map_targetnames, draw_smartedit_field};
use crate::gui::state::{EditMode, EditorUiState};
use crate::gui::theme;
use crate::gui::tools_drag_subobj::selected_editable_block;

/// Renders the 316px right Mapire-style Card Dock (`Identity`, compact `Progressive Transform Strip`,
/// `Essential <= 5`, and collapsed `Accordion` cards).
pub fn draw_context_inspector(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
    metrics: &mut UiFrameMetrics,
) {
    let selection = session.selection();
    let Some(primary_id) = selection.first() else {
        return;
    };

    let dock_frame = Frame::NONE
        .fill(theme::SURFACE)
        .inner_margin(Margin::same(10));

    egui::Panel::right("omni_context_inspector")
        .resizable(false)
        .exact_size(316.0)
        .frame(dock_frame)
        .show(ui, |ui| {
            let panel_rect = ui.max_rect();
            egui::ScrollArea::vertical()
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    let dock_w = ui.available_width();
                    ui.set_width(dock_w);
                    ui.set_max_width(dock_w);
                    ui.spacing_mut().item_spacing.y = 8.0;
                    if selection.len() > 1
                        && session
                            .map()
                            .entities
                            .iter()
                            .filter(|e| selection.contains(&e.id))
                            .count()
                            >= 2
                    {
                        draw_batch_entity_inspector(
                            ui, state, session, &selection, actions, metrics,
                        );
                    } else if let Some(block) =
                        session.map().blocks.iter().find(|b| &b.id == primary_id)
                    {
                        draw_block_inspector(
                            ui,
                            state,
                            session.revision(),
                            block,
                            actions,
                            metrics,
                        );
                    } else if let Some(entity) =
                        session.map().entities.iter().find(|e| &e.id == primary_id)
                    {
                        draw_entity_inspector(ui, state, session, entity, actions, metrics);
                    }
                });

            // Crisp 1px left structural hairline separating Right Inspector from 3D Viewport
            let x = panel_rect.left() - 9.5;
            ui.painter().line_segment(
                [
                    pos2(x, panel_rect.top() - 10.0),
                    pos2(x, panel_rect.bottom() + 10.0),
                ],
                Stroke::new(1.0, theme::BORDER),
            );
        });
}

fn draw_block_inspector(
    ui: &mut Ui,
    state: &mut EditorUiState,
    revision: u64,
    block: &Block,
    actions: &mut Vec<UiAction>,
    metrics: &mut UiFrameMetrics,
) {
    let s = state.strings();
    let face_idx = state
        .selected_face
        .filter(|&i| i < block.faces.len())
        .unwrap_or(0);
    let cur_face = block.faces.get(face_idx);
    let pointer_busy = ui.ctx().egui_is_using_pointer();

    if !pointer_busy
        && (state.inspector_last_target.as_deref() != Some(block.id.as_str())
            || state.inspector_last_face != state.selected_face
            || state.inspector_last_revision != revision)
    {
        state.inspector_last_target = Some(block.id.clone());
        state.inspector_last_face = state.selected_face;
        state.inspector_last_revision = revision;
        if let Some(face) = cur_face {
            state.inspector_draft_material = face.material.clone();
            state.inspector_draft_scale = face.u_axis.scale;
            state.inspector_draft_offset = face.u_axis.offset;
        }
        if let Ok(aabb) = block.bounds() {
            state.inspector_draft_pos = ((aabb.min + aabb.max) * 0.5).to_array();
        }
    }

    // Card 1: Identity
    let title = block.name.as_deref().unwrap_or(s.inspector_world_brush);
    let face_tag = format!("{} {}", block.faces.len(), s.inspector_faces_unit);
    draw_identity_card(
        ui,
        title,
        s.inspector_brush_tag,
        (theme::SURFACE_INPUT, theme::BORDER_STRONG, theme::TEXT),
        &block.id,
        &face_tag,
        block.faces.get(face_idx).map(|f| f.material.as_str()),
    );

    // Card 2: Compact Progressive Transform Strip (~34px collapsed; unfolds full Transform Drawer!)
    if let Ok(aabb) = block.bounds() {
        let center = (aabb.min + aabb.max) * 0.5;
        let size = aabb.max - aabb.min;
        draw_progressive_transform_card(
            ui,
            state,
            &s,
            &block.id,
            &[],
            center,
            Some(size),
            None,
            false,
            actions,
        );
    }

    // Card 3: Material & UV Essential Card (4 editable controls <= 5 cap)
    draw_face_material_uv_card(ui, state, &s, block, actions, metrics);

    // Card 4: Collapsed Accordion for Block Faces (clickable to inspect individual sides)
    let de = state.lang == Lang::De;
    let faces_title = if de { "Block-Flächen" } else { "Block Faces" };
    let faces_sub = if de {
        "Material je Seite — Klick wählt einzelne Fläche"
    } else {
        "Material per side — click to select single face"
    };
    let mut picked_face = None;
    draw_accordion_card(
        ui,
        faces_title,
        faces_sub,
        &face_tag,
        (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT_MUTED),
        &mut state.inspector_open_props,
        |ui| {
            for (idx, face) in block.faces.iter().enumerate() {
                let active = state.edit_mode == EditMode::Face && state.selected_face == Some(idx);
                let row_txt = format!("#{idx}  {}", face.material);
                if ui
                    .selectable_label(
                        active,
                        RichText::new(&row_txt)
                            .monospace()
                            .size(11.0)
                            .color(if active {
                                theme::ACCENT
                            } else {
                                theme::TEXT_MUTED
                            }),
                    )
                    .on_hover_text(if de {
                        format!(
                            "Fläche #{idx}: {}\nKlick aktiviert diese Seite im Flächen-Modus (3).",
                            face.material
                        )
                    } else {
                        format!(
                            "Face #{idx}: {}\nClick to select this side in Face Mode (3).",
                            face.material
                        )
                    })
                    .clicked()
                {
                    picked_face = Some(idx);
                }
            }
        },
    );
    if let Some(idx) = picked_face {
        state.edit_mode = EditMode::Face;
        state.selected_face = Some(idx);
    }
}

fn draw_entity_inspector(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    entity: &Entity,
    actions: &mut Vec<UiAction>,
    metrics: &mut UiFrameMetrics,
) {
    let s = state.strings();
    let rev = session.revision();
    let active_face_block = (entity.is_brush_entity()
        && state.edit_mode == EditMode::Face
        && state.selected_face.is_some())
    .then(|| selected_editable_block(session, state))
    .flatten();
    let target_key = active_face_block
        .as_ref()
        .map(|(_, blk)| blk.id.as_str())
        .unwrap_or(entity.id.as_str());
    if !ui.ctx().egui_is_using_pointer()
        && (state.inspector_last_target.as_deref() != Some(target_key)
            || state.inspector_last_face != state.selected_face
            || state.inspector_last_revision != rev)
    {
        state.inspector_last_target = Some(target_key.to_owned());
        state.inspector_last_face = state.selected_face;
        state.inspector_last_revision = rev;
        state.inspector_entity_drafts = entity.properties.clone();
        state.inspector_draft_pos = entity_center(entity).to_array();
        if let Some((_, blk)) = active_face_block
            && let Some(face) = state.selected_face.and_then(|i| blk.faces.get(i))
        {
            state.inspector_draft_material = face.material.clone();
            state.inspector_draft_scale = face.u_axis.scale;
            state.inspector_draft_offset = face.u_axis.offset;
        }
    }

    let fgd_info = session.fgd_class(&entity.classname);
    let title = entity
        .name
        .as_deref()
        .filter(|n| !n.is_empty())
        .unwrap_or(&entity.classname);
    let (badge_text, badge_colors) = if entity.is_brush_entity() {
        (
            s.inspector_brush_tag,
            (theme::PLAY_BG, theme::PLAY_BORDER, theme::PLAY_TEXT),
        )
    } else {
        (
            s.inspector_point_tag,
            (
                theme::SUCCESS_BG,
                theme::SUCCESS_BORDER,
                theme::SUCCESS_TEXT,
            ),
        )
    };
    let raw_desc = fgd_info
        .as_ref()
        .map(|i| i.description.as_str())
        .unwrap_or("");
    let plain_desc =
        crate::gui::help_tips::fgd_class_description(&entity.classname, raw_desc, state.lang);

    // Card 1: Identity Card
    draw_identity_card(
        ui,
        title,
        badge_text,
        badge_colors,
        &entity.id,
        &entity.classname,
        Some(plain_desc.as_str()),
    );

    let target_ids = vec![entity.id.clone()];
    if entity.classname.eq_ignore_ascii_case("light_dynamic") {
        draw_dynamic_light_inline_banner(ui, state.lang, &target_ids, actions);
    }
    if entity.classname.eq_ignore_ascii_case("func_instance") {
        crate::gui::instance_prefab_ui::draw_inspector_func_instance_card(
            ui, state.lang, entity, actions,
        );
    }
    crate::gui::surface_images_ui::draw_surface_image_card(ui, state, session, entity, actions);
    if entity
        .classname
        .eq_ignore_ascii_case("info_particle_system")
    {
        crate::gui::particle_preview_card::draw_inspector_particle_preview_card(
            ui, state, entity, actions,
        );
    } else {
        crate::gui::prop_preview_card::draw_prop_preview_card(ui, state, session, entity, actions);
    }
    let targetnames = collect_map_targetnames(session);
    let i42a_snapshot = state.inspector_42a.clone();

    // Card 2: Compact Progressive Transform Strip (~34px collapsed; unfolds full Transform Drawer!)
    let pos = entity_center(entity);
    let size = entity_size(entity);
    let rot = parse_vec3_prop(entity, "angles").or_else(|| parse_vec3_prop(entity, "movedir"));
    let hidden = crate::gui::studio_42b_state::effective_hidden_ids(session, &state.studio_42b);
    let extra_move_ids: Vec<String> = if state.link_prop_companions {
        crate::gui::prop_companions::count_linked_companions(session, &hidden)
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    } else {
        Vec::new()
    };
    draw_progressive_transform_card(
        ui,
        state,
        &s,
        &entity.id,
        &extra_move_ids,
        pos,
        size,
        rot,
        entity.is_brush_entity(),
        actions,
    );

    crate::gui::prop_companions_ui::draw_inspector_prop_companion_card(
        ui, state, session, entity, actions,
    );
    let show_quick_top = !state.inspector_open_props;
    if show_quick_top {
        crate::gui::prop_quick_actions::draw_entity_quick_actions_card(
            ui, state, session, entity, actions,
        );
    }

    // Card 3: In Face Mode (`3`) on a brush entity, show Face Material/UV/Fit (4 <= 5 controls)
    // targeting the exact clicked child block; otherwise show FGD Essential Settings (<= 5).
    if let Some((_, blk)) = active_face_block {
        draw_face_material_uv_card(ui, state, &s, blk, actions, metrics);
    } else {
        theme::studio_card_frame().show(ui, |ui| {
            draw_card_eyebrow(ui, s.inspector_essential, "FGD");
            ui.add_space(6.0);
            ui.spacing_mut().item_spacing.y = 6.0;

            if let Some(info) = &fgd_info
                && !info.essential_fields.is_empty()
            {
                let quick: &[&str] = if show_quick_top {
                    crate::gui::prop_quick_actions::fields_on_quick_card(&entity.classname)
                } else {
                    &[]
                };
                for prop in info
                    .essential_fields
                    .iter()
                    .take(5)
                    .filter(|p| !quick.iter().any(|k| k.eq_ignore_ascii_case(&p.name)))
                {
                    metrics.inspector_essential_controls += 1;
                    let committed = entity
                        .properties
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case(&prop.name))
                        .map(|(_, v)| v.as_str())
                        .unwrap_or("");
                    let buf = state
                        .inspector_entity_drafts
                        .entry(prop.name.clone())
                        .or_insert_with(|| committed.to_owned());
                    let clean_label = concise_fgd_label(&prop.name, &prop.display_name, state.lang);
                    let tooltip = crate::gui::help_tips::fgd_property_tooltip(
                        Some(&entity.classname),
                        &prop.name,
                        &prop.display_name,
                        &prop.description,
                        state.lang,
                    );
                    draw_smartedit_field(
                        ui,
                        "ent_essential",
                        state.lang,
                        &i42a_snapshot,
                        &clean_label,
                        &prop.name,
                        &tooltip,
                        Some(prop),
                        buf,
                        committed,
                        prop.default_value.as_deref().filter(|d| !d.is_empty()),
                        &target_ids,
                        &targetnames,
                        actions,
                    );
                }
            } else {
                for &(key, fallback_label) in
                    essential_entity_fields(&entity.classname).iter().take(5)
                {
                    metrics.inspector_essential_controls += 1;
                    let committed = entity.properties.get(key).map(String::as_str).unwrap_or("");
                    let buf = state
                        .inspector_entity_drafts
                        .entry(key.to_string())
                        .or_default();
                    let clean_label = concise_fgd_label(key, fallback_label, state.lang);
                    let tooltip = crate::gui::help_tips::fgd_property_tooltip(
                        Some(&entity.classname),
                        key,
                        fallback_label,
                        "",
                        state.lang,
                    );
                    draw_smartedit_field(
                        ui,
                        "ent_essential_fb",
                        state.lang,
                        &i42a_snapshot,
                        &clean_label,
                        key,
                        &tooltip,
                        None,
                        buf,
                        committed,
                        None,
                        &target_ids,
                        &targetnames,
                        actions,
                    );
                }
            }
        });
    }

    // Card 4a: Mapire Accordion — All Properties (FGD) & Spawnflags
    let key_badge = format!("{} {}", entity.properties.len(), s.inspector_keys_unit);
    draw_accordion_card(
        ui,
        s.inspector_advanced,
        s.inspector_advanced_sub,
        &key_badge,
        (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT_MUTED),
        &mut state.inspector_open_props,
        |ui| {
            if let Some(info) = &fgd_info
                && !info.spawnflags.is_empty()
            {
                let mut current_flags: u32 = entity
                    .properties
                    .get("spawnflags")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(0);
                let mut changed = false;
                for sf in &info.spawnflags {
                    let mut checked = (current_flags & sf.bit) != 0;
                    let (sf_lbl, sf_tip) = crate::gui::help_tips::fgd_spawnflag_label_and_tip(
                        &entity.classname,
                        sf.bit,
                        &sf.label,
                        state.lang,
                    );
                    if ui
                        .checkbox(&mut checked, sf_lbl)
                        .on_hover_text(sf_tip)
                        .changed()
                    {
                        if checked {
                            current_flags |= sf.bit;
                        } else {
                            current_flags &= !sf.bit;
                        }
                        changed = true;
                    }
                }
                if changed {
                    actions.push(UiAction::ApplyCommands(vec![Command::Set {
                        target: entity.id.clone(),
                        properties: BTreeMap::from([(
                            "spawnflags".to_string(),
                            current_flags.to_string(),
                        )]),
                        remove: Vec::new(),
                    }]));
                }
                ui.separator();
            }
            let fgd_props = fgd_info
                .as_ref()
                .map(|i| i.properties.as_slice())
                .unwrap_or(&[]);
            let mixed = std::collections::BTreeSet::new();
            draw_props_table(
                ui,
                "ent_all_props",
                Some(&entity.classname),
                state.lang,
                &i42a_snapshot,
                &target_ids,
                &entity.properties,
                &mixed,
                fgd_props,
                &["spawnflags"],
                &mut state.inspector_entity_drafts,
                &mut state.inspector_42a.add_key_name,
                &mut state.inspector_42a.add_key_value,
                &targetnames,
                actions,
            );
        },
    );

    if !show_quick_top {
        crate::gui::prop_quick_actions::draw_entity_quick_actions_card(
            ui, state, session, entity, actions,
        );
    }

    // Card 4b: Mapire Accordion — Entity I/O (Connections) with live `omni-logic` audit pill
    let io_audit = session.audit_io_logic();
    let out_count = entity.connections.len();
    let broken_count = io_audit
        .broken_targets
        .iter()
        .filter(|b| b.from_entity_id == entity.id)
        .count();
    let (io_badge, io_colors) = if broken_count > 0 {
        (
            match state.lang {
                Lang::De => format!("{out_count} Ausg. · {broken_count} defekt"),
                Lang::En => format!("{out_count} out · {broken_count} broken"),
            },
            (theme::ERROR_BG, theme::ERROR_BORDER, theme::ERROR_TEXT),
        )
    } else {
        (
            match state.lang {
                Lang::De => format!("{out_count} Ausg."),
                Lang::En => format!("{out_count} out"),
            },
            (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT_MUTED),
        )
    };
    let lang = state.lang;
    let show_io_arrows = &mut state.studio_42b.show_io_arrows;
    draw_accordion_card(
        ui,
        s.inspector_io_title,
        s.inspector_io_sub,
        &io_badge,
        io_colors,
        &mut state.inspector_open_io,
        |ui| {
            crate::gui::io_editor_sheet::draw_inspector_io_body(
                ui,
                lang,
                show_io_arrows,
                entity,
                actions,
            );
        },
    );
}
