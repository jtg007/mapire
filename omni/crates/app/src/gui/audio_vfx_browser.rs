//! Audio / Soundscape / `.pcf` Particle Browser (`Entity (E) -> Audio/VFX`) and placement helper.

use std::collections::BTreeMap;

use egui::{Color32, RichText, Role, Ui, WidgetInfo, vec2};
use omni_session::{Command, PositionSpec, Session, SoundCategory};
use omni_view::Camera;

use crate::gui::asset_picker::empty_picker_note;
use crate::gui::asset_picker_widgets::flat_asset_row;
use crate::gui::chrome::UiAction;
use crate::gui::grounding::compute_entity_placement_with_cutaway;
use crate::gui::i18n::Lang;
use crate::gui::state::{EditorUiState, PlacementKind, ToolKind};
use crate::gui::studio_43b_state::{AudioVfxTab, UiAction43b};
use crate::gui::studio_controls::{
    CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT, RowBadge, SegItem, filter_chip_grid,
    paint_micro_badge, recessed_well_frame, segmented_switch, studio_search_bar,
};
use crate::gui::theme;

const MAX_AUDIO_VFX_ROWS: usize = 120;

const SOUND_CAT_ROWS: &[&[Option<SoundCategory>]] = &[
    &[
        None,
        Some(SoundCategory::Ambient),
        Some(SoundCategory::Combat),
        Some(SoundCategory::Vehicles),
    ],
    &[
        Some(SoundCategory::Buildings),
        Some(SoundCategory::Nature),
        Some(SoundCategory::UiVoice),
    ],
];

/// Renders the Audio / Soundscape / `.pcf` Particle Browser inside the 240px Left Dock rail.
pub(crate) fn draw_audio_vfx_browser(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let catalog = session.assets();
    let full_w = ui.available_width();

    let tab_segs = [
        SegItem {
            label: "Sounds",
            active: state.studio_43b.audio_vfx_tab == AudioVfxTab::Sounds,
            enabled: true,
        },
        SegItem {
            label: if de { "Klangwelten" } else { "Soundscapes" },
            active: state.studio_43b.audio_vfx_tab == AudioVfxTab::Soundscapes,
            enabled: true,
        },
        SegItem {
            label: if de { "Partikel" } else { "Particles" },
            active: state.studio_43b.audio_vfx_tab == AudioVfxTab::Particles,
            enabled: true,
        },
    ];
    if let Some(idx) = segmented_switch(ui, "omni_audio_vfx_tabs", full_w, 24.0, &tab_segs) {
        state.studio_43b.audio_vfx_tab = match idx {
            0 => AudioVfxTab::Sounds,
            1 => AudioVfxTab::Soundscapes,
            _ => AudioVfxTab::Particles,
        };
    }
    ui.add_space(4.0);

    let hint = match (state.studio_43b.audio_vfx_tab, de) {
        (AudioVfxTab::Sounds, true) => "Sounds suchen...",
        (AudioVfxTab::Sounds, false) => "Search sounds...",
        (AudioVfxTab::Soundscapes, true) => "Klangwelten suchen...",
        (AudioVfxTab::Soundscapes, false) => "Search soundscapes...",
        (AudioVfxTab::Particles, true) => "Partikel suchen...",
        (AudioVfxTab::Particles, false) => "Search particles...",
    };
    studio_search_bar(
        ui,
        "omni_audio_vfx_search",
        &mut state.studio_43b.audio_vfx_query,
        hint,
        de,
    );
    ui.add_space(4.0);

    if state.studio_43b.audio_vfx_tab == AudioVfxTab::Sounds {
        if let Some(cat) = filter_chip_grid(
            ui,
            "omni_audio_vfx_sound_cat",
            SOUND_CAT_ROWS,
            state.studio_43b.sound_category,
            false,
            |c| sound_category_label(c, de),
        ) {
            state.studio_43b.sound_category = cat;
        }
        ui.add_space(4.0);
    }

    let (sound_cnt, scape_cnt, pcf_cnt) = catalog.audio_vfx_counts();
    let is_live = catalog.audio_vfx_is_live();
    let tab_cnt = match state.studio_43b.audio_vfx_tab {
        AudioVfxTab::Sounds => sound_cnt,
        AudioVfxTab::Soundscapes => scape_cnt,
        AudioVfxTab::Particles => pcf_cnt,
    };
    let count_lbl = match (de, tab_cnt) {
        (true, 1) => "1 Eintrag".to_owned(),
        (true, n) => format!("{n} Einträge"),
        (false, 1) => "1 entry".to_owned(),
        (false, n) => format!("{n} entries"),
    };
    ui.horizontal(|ui| {
        ui.label(RichText::new(count_lbl).size(10.0).color(theme::TEXT_MUTED));
        let (r, _) = ui.allocate_exact_size(
            vec2(ui.available_width().max(52.0), 16.0),
            egui::Sense::hover(),
        );
        if ui.is_rect_visible(r) {
            let badge = if is_live {
                RowBadge {
                    text: "VPK",
                    bg: theme::SUCCESS_BG,
                    border: theme::SUCCESS_BORDER,
                    fg: theme::SUCCESS_TEXT,
                }
            } else {
                RowBadge {
                    text: "Offline",
                    bg: theme::WARN_BG,
                    border: theme::WARN_BORDER,
                    fg: theme::WARN_TEXT,
                }
            };
            paint_micro_badge(ui.painter(), egui::pos2(r.right(), r.center().y), badge);
        }
    });
    ui.add_space(3.0);

    let apply_target = matching_apply_spec(session, state);
    let show_particle_preview = state.studio_43b.audio_vfx_tab == AudioVfxTab::Particles
        && !state.studio_43b.active_particle.trim().is_empty();
    let preview_reserve = if show_particle_preview { 156.0 } else { 0.0 };
    let footer_reserve = if apply_target.is_some() { 34.0 } else { 0.0 };
    let list_h = (ui.available_height() - preview_reserve - footer_reserve).max(40.0);

    recessed_well_frame(0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        egui::ScrollArea::vertical()
            .id_salt(("omni_audio_vfx_list", state.studio_43b.audio_vfx_tab))
            .auto_shrink([false, false])
            .min_scrolled_height(list_h.min(64.0))
            .max_height((list_h - 2.0).max(32.0))
            .show(ui, |ui| {
                let inner_w = ui.available_width();
                ui.spacing_mut().item_spacing.y = 0.0;
                match state.studio_43b.audio_vfx_tab {
                    AudioVfxTab::Sounds => {
                        let items = catalog.search_sounds(
                            &state.studio_43b.audio_vfx_query,
                            state.studio_43b.sound_category,
                            MAX_AUDIO_VFX_ROWS,
                        );
                        if items.is_empty() {
                            empty_picker_note(
                                ui,
                                if de {
                                    "Keine passenden Sounds."
                                } else {
                                    "No matching sounds."
                                },
                            );
                        }
                        for entry in items {
                            let selected = state
                                .studio_43b
                                .active_sound
                                .eq_ignore_ascii_case(&entry.path);
                            let cat_lbl = sound_category_label(Some(entry.category), de);
                            let short_name =
                                entry.path.rsplit(['/', '\\']).next().unwrap_or(&entry.path);
                            let badge = RowBadge {
                                text: cat_lbl,
                                bg: CHIP_ACTIVE_BG,
                                border: CHIP_ACTIVE_BORDER,
                                fg: CHIP_ACTIVE_TEXT,
                            };
                            if flat_asset_row(
                                ui,
                                Color32::from_rgb(0x38, 0xE0, 0xEB),
                                short_name,
                                &entry.path,
                                Some(badge),
                                selected,
                                inner_w,
                                false,
                            ) {
                                state.studio_43b.active_sound = entry.path;
                                state.placement_kind = PlacementKind::AudioVfx;
                                state.tool = ToolKind::Entity;
                            }
                        }
                    }
                    AudioVfxTab::Soundscapes => {
                        let items = catalog.search_soundscapes(
                            &state.studio_43b.audio_vfx_query,
                            MAX_AUDIO_VFX_ROWS,
                        );
                        if items.is_empty() {
                            empty_picker_note(
                                ui,
                                if de {
                                    "Keine passenden Klangwelten."
                                } else {
                                    "No matching soundscapes."
                                },
                            );
                        }
                        for entry in items {
                            let selected = state
                                .studio_43b
                                .active_soundscape
                                .eq_ignore_ascii_case(&entry.name);
                            let sub = entry
                                .sample_wave
                                .as_deref()
                                .unwrap_or(entry.source_file.as_str());
                            let dsp_tag = entry.dsp.map(|d| format!("DSP {d}"));
                            let badge = dsp_tag.as_deref().map(|t| RowBadge {
                                text: t,
                                bg: CHIP_ACTIVE_BG,
                                border: CHIP_ACTIVE_BORDER,
                                fg: CHIP_ACTIVE_TEXT,
                            });
                            if flat_asset_row(
                                ui,
                                Color32::from_rgb(0x4D, 0xC8, 0xB8),
                                &entry.name,
                                sub,
                                badge,
                                selected,
                                inner_w,
                                false,
                            ) {
                                state.studio_43b.active_soundscape = entry.name;
                                state.placement_kind = PlacementKind::AudioVfx;
                                state.tool = ToolKind::Entity;
                            }
                        }
                    }
                    AudioVfxTab::Particles => {
                        let items = catalog.search_particles(
                            &state.studio_43b.audio_vfx_query,
                            MAX_AUDIO_VFX_ROWS,
                        );
                        if items.is_empty() {
                            empty_picker_note(
                                ui,
                                if de {
                                    "Keine passenden Partikel."
                                } else {
                                    "No matching particles."
                                },
                            );
                        }
                        for entry in items {
                            let selected = state
                                .studio_43b
                                .active_particle
                                .eq_ignore_ascii_case(&entry.name);
                            let badge = RowBadge {
                                text: "PCF",
                                bg: theme::WARN_BG,
                                border: theme::WARN_BORDER,
                                fg: theme::WARN_TEXT,
                            };
                            if flat_asset_row(
                                ui,
                                Color32::from_rgb(0xFF, 0xB8, 0x4D),
                                &entry.name,
                                &entry.pcf_file,
                                Some(badge),
                                selected,
                                inner_w,
                                false,
                            ) {
                                state.studio_43b.active_particle = entry.name;
                                state.placement_kind = PlacementKind::AudioVfx;
                                state.tool = ToolKind::Entity;
                            }
                        }
                    }
                }
            });
    });

    if show_particle_preview {
        ui.add_space(5.0);
        crate::gui::particle_preview_card::draw_browser_particle_preview_card(ui, state, actions);
    }

    if let Some((key, value)) = apply_target {
        ui.add_space(5.0);
        let label = if de {
            "Auf Auswahl anwenden"
        } else {
            "Apply to Selection"
        };
        let btn = ui.add_sized(
            [full_w, 26.0],
            egui::Button::new(RichText::new(label).size(11.0).color(theme::ACCENT_TEXT))
                .fill(theme::ACCENT),
        );
        btn.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
        if crate::gui::help_tips::with_help_tip(btn, ui, label).clicked() {
            actions.push(UiAction::Action43b(UiAction43b::ApplyAudioVfxToSelection {
                key,
                value,
            }));
        }
    }
}

/// Places the active `Audio/VFX` preset (`ambient_generic`, `env_soundscape`, or
/// `info_particle_system`) at cursor `norm`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn place_audio_vfx_at_cursor(
    session: &mut Session,
    ui_state: &EditorUiState,
    camera: &Camera,
    norm: [f64; 2],
    aspect: f64,
    grid: f64,
    ctrl: bool,
) -> Result<Option<String>, String> {
    let (classname, mut props) = resolve_active_audio_vfx_preset(session, ui_state);
    let hidden = crate::gui::studio_42b_state::effective_hidden_ids(session, &ui_state.studio_42b);
    let (place_pos, _) = compute_entity_placement_with_cutaway(
        session,
        &hidden,
        camera,
        norm,
        aspect,
        grid,
        classname,
        ctrl,
        ui_state.studio_43a.z_cutaway_max,
    );
    if let Some(info) = session.fgd_class(classname) {
        for p in &info.essential_fields {
            if let Some(def) = &p.default_value
                && !def.is_empty()
                && !props.contains_key(&p.name)
            {
                props.insert(p.name.clone(), def.clone());
            }
        }
    }
    let summary = session
        .apply(&[Command::Object {
            name: None,
            classname: classname.to_owned(),
            origin: Some(PositionSpec::Absolute(place_pos.to_array())),
            properties: props,
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }])
        .map_err(|e| e.to_string())?;
    if let Some(id) = summary.created_ids.first() {
        session.set_selection(vec![id.clone()]);
        return Ok(Some(id.clone()));
    }
    Ok(None)
}

fn resolve_active_audio_vfx_preset(
    session: &Session,
    ui_state: &EditorUiState,
) -> (&'static str, BTreeMap<String, String>) {
    let mut props = BTreeMap::new();
    match ui_state.studio_43b.audio_vfx_tab {
        AudioVfxTab::Sounds => {
            let val = if !ui_state.studio_43b.active_sound.trim().is_empty() {
                ui_state.studio_43b.active_sound.trim().to_owned()
            } else {
                session
                    .assets()
                    .search_sounds("", ui_state.studio_43b.sound_category, 1)
                    .into_iter()
                    .next()
                    .map(|s| s.path)
                    .unwrap_or_default()
            };
            props.insert("message".to_owned(), val);
            props.insert("health".to_owned(), "10".to_owned());
            props.insert("radius".to_owned(), "1250".to_owned());
            ("ambient_generic", props)
        }
        AudioVfxTab::Soundscapes => {
            let val = if !ui_state.studio_43b.active_soundscape.trim().is_empty() {
                ui_state.studio_43b.active_soundscape.trim().to_owned()
            } else {
                session
                    .assets()
                    .search_soundscapes("", 1)
                    .into_iter()
                    .next()
                    .map(|s| s.name)
                    .unwrap_or_default()
            };
            props.insert("soundscape".to_owned(), val);
            props.insert("radius".to_owned(), "128".to_owned());
            ("env_soundscape", props)
        }
        AudioVfxTab::Particles => {
            let val = if !ui_state.studio_43b.active_particle.trim().is_empty() {
                ui_state.studio_43b.active_particle.trim().to_owned()
            } else {
                session
                    .assets()
                    .search_particles("", 1)
                    .into_iter()
                    .next()
                    .map(|p| p.name)
                    .unwrap_or_default()
            };
            props.insert("effect_name".to_owned(), val);
            props.insert("start_active".to_owned(), "1".to_owned());
            ("info_particle_system", props)
        }
    }
}

fn matching_apply_spec(session: &Session, state: &EditorUiState) -> Option<(String, String)> {
    let (target_cls, key, val) = match state.studio_43b.audio_vfx_tab {
        AudioVfxTab::Sounds => (
            "ambient_generic",
            "message",
            state.studio_43b.active_sound.trim(),
        ),
        AudioVfxTab::Soundscapes => (
            "env_soundscape",
            "soundscape",
            state.studio_43b.active_soundscape.trim(),
        ),
        AudioVfxTab::Particles => (
            "info_particle_system",
            "effect_name",
            state.studio_43b.active_particle.trim(),
        ),
    };
    if val.is_empty() {
        return None;
    }
    let has_match = session.selection().iter().any(|id| {
        session
            .map()
            .entities
            .iter()
            .any(|e| &e.id == id && e.classname.eq_ignore_ascii_case(target_cls))
    });
    has_match.then(|| (key.to_owned(), val.to_owned()))
}

pub(crate) fn sound_category_label(cat: Option<SoundCategory>, de: bool) -> &'static str {
    match (cat, de) {
        (None, true) => "Alle",
        (None, false) => "All",
        (Some(SoundCategory::Ambient), _) => "Ambient",
        (Some(SoundCategory::Combat), true) => "Kampf",
        (Some(SoundCategory::Combat), false) => "Combat",
        (Some(SoundCategory::Vehicles), true) => "Fahrzeuge",
        (Some(SoundCategory::Vehicles), false) => "Vehicles",
        (Some(SoundCategory::Buildings), true) => "Gebäude",
        (Some(SoundCategory::Buildings), false) => "Buildings",
        (Some(SoundCategory::Nature), true) => "Natur",
        (Some(SoundCategory::Nature), false) => "Nature",
        (Some(SoundCategory::UiVoice), _) => "UI/VO",
        (Some(SoundCategory::Other), true) => "Sonstiges",
        (Some(SoundCategory::Other), false) => "Other",
    }
}
