//! Inline settings sheet: language, key layout, Empires folder, map compilers, expert mode.

use egui::{
    Align, Button, Color32, Frame, Layout, Margin, Rect, RichText, Role, Sense, Stroke, Ui,
    WidgetInfo, pos2, vec2,
};

use omni_session::GraphicsBackend;

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::keymap_profiles::KeymapProfile;
use crate::gui::landscape_sheet::{caption, mini_btn};
use crate::gui::settings_state::{SettingsAction, SettingsFolder};
use crate::gui::state::EditorUiState;
use crate::gui::studio_controls::{SegItem, recessed_well_frame, segmented_switch};
use crate::gui::tactics_sym_widgets::checkbox;
use crate::gui::theme;

const SHEET_W: f32 = 456.0;

/// One-line explanation of a key layout for people who do not know Omni yet.
pub(crate) const fn keymap_summary(profile: KeymapProfile, de: bool) -> &'static str {
    match (profile, de) {
        (KeymapProfile::Omni, true) => "V Auswahl, B Block, X Schnitt, E Objekt",
        (KeymapProfile::Omni, false) => "V select, B block, X clip, E entity",
        (KeymapProfile::Hammer, true) => {
            "Umschalt+S/B/X/E/V/O/D wie in Hammer, Z = umschauen, [ und ] = Raster"
        }
        (KeymapProfile::Hammer, false) => {
            "Shift+S/B/X/E/V/O/D as in Hammer, Z = look around, [ ] = grid"
        }
        (KeymapProfile::Blender, true) => "G Auswahl, Umschalt+D verdoppeln, X löschen",
        (KeymapProfile::Blender, false) => "G select, Shift+D duplicate, X delete",
    }
}

pub(crate) fn draw_settings_sheet(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
) {
    if !state.settings.open {
        return;
    }
    if !state.show_search && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        state.settings.open = false;
        return;
    }
    let w = SHEET_W.min((panel_rect.width() - 24.0).max(280.0));
    let max_h = (panel_rect.height() - 72.0).max(200.0);
    let x = (panel_rect.center().x - w * 0.5).max(panel_rect.left() + 12.0);
    egui::Area::new(egui::Id::unique("omni_settings_sheet"))
        .fixed_pos(pos2(x, panel_rect.top() + 52.0))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_height(max_h);
            Frame::NONE
                .fill(theme::SURFACE_CARD)
                .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
                .corner_radius(theme::RADIUS_MD)
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    let cw = w - 28.0;
                    ui.set_width(cw);
                    egui::ScrollArea::vertical()
                        .id_salt("omni_settings_scroll")
                        .max_height(max_h - 28.0)
                        .min_scrolled_height(max_h - 28.0)
                        .show(ui, |ui| draw_body(ui, cw, state, actions));
                });
        });
}

fn draw_body(ui: &mut Ui, cw: f32, state: &mut EditorUiState, actions: &mut Vec<UiAction>) {
    let de = state.lang == Lang::De;
    let t = |d: &'static str, e: &'static str| if de { d } else { e };
    let mut emit = |a: SettingsAction| actions.push(UiAction::Settings(a));
    ui.spacing_mut().item_spacing.y = 6.0;

    ui.horizontal(|ui| {
        ui.label(
            RichText::new(t("Einstellungen", "Settings"))
                .size(14.0)
                .color(theme::TEXT_TITLE)
                .strong(),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if mini_btn(ui, "X", t("Schließen", "Close"), vec2(24.0, 22.0)).clicked() {
                state.settings.open = false;
            }
        });
    });
    if let Some(notice) = &state.settings.notice {
        notice_box(ui, cw, notice);
    }

    caption(ui, t("SPRACHE", "LANGUAGE"));
    let langs = [
        ("Deutsch", state.lang == Lang::De),
        ("English", state.lang == Lang::En),
    ]
    .map(seg);
    if let Some(i) = segmented_switch(ui, "omni_settings_lang", cw, 26.0, &langs) {
        emit(SettingsAction::SetLang([Lang::De, Lang::En][i]));
    }

    caption(ui, t("TASTEN WIE IN", "KEYS LIKE IN"));
    let active = state.studio_43a.keymap_profile;
    let keymaps = [
        ("Mapire", active == KeymapProfile::Omni),
        ("Hammer", active == KeymapProfile::Hammer),
        ("Blender", active == KeymapProfile::Blender),
    ]
    .map(seg);
    if let Some(i) = segmented_switch(ui, "omni_settings_keymap", cw, 26.0, &keymaps) {
        emit(SettingsAction::SetKeymap(KeymapProfile::ALL[i]));
    }
    ui.label(
        RichText::new(keymap_summary(active, de))
            .size(10.5)
            .color(theme::TEXT_MUTED),
    );

    let st = &state.settings;
    let tools = st.tools.clone().unwrap_or_default();
    let searching = t("Suche läuft …", "Searching …").to_owned();
    caption(ui, t("EMPIRES-ORDNER", "EMPIRES FOLDER"));
    let (color, text) = match &tools.game_dir {
        _ if st.searching => (theme::TEXT_MUTED, searching.clone()),
        Some(dir) => (theme::SUCCESS, dir.display().to_string()),
        None => (
            theme::WARN,
            t(
                "Nicht gefunden. Ohne Empires fehlen Texturen, Modelle und der Testlauf.",
                "Not found. Without Empires there are no textures, models, or test runs.",
            )
            .to_owned(),
        ),
    };
    folder_row(
        ui,
        cw,
        color,
        &text,
        t("Empires-Ordner wählen", "Choose Empires folder"),
        st.game_dir
            .is_some()
            .then_some(t("Wieder automatisch suchen", "Search automatically")),
        SettingsFolder::Game,
        &mut emit,
    );

    caption(
        ui,
        t("MAP-COMPILER (ZUM TESTEN)", "MAP COMPILERS (FOR TEST RUNS)"),
    );
    let (color, text) = match (&tools.compiler_label, &tools.compiler_dir) {
        _ if st.searching => (theme::TEXT_MUTED, searching),
        (Some(label), Some(dir)) => (theme::SUCCESS, format!("{label}\n{}", dir.display())),
        _ => (
            theme::WARN,
            t(
                "Kein vbsp gefunden. Bauen geht trotzdem, nur der Testlauf nicht.",
                "No vbsp found. You can still build, only test runs will not work.",
            )
            .to_owned(),
        ),
    };
    folder_row(
        ui,
        cw,
        color,
        &text,
        t("Compiler-Ordner wählen", "Choose compiler folder"),
        st.compiler_dir.is_some().then_some(t(
            "Compiler automatisch suchen",
            "Find compilers automatically",
        )),
        SettingsFolder::Compiler,
        &mut emit,
    );
    if !st.searching && !tools.compiler_is_plusplus {
        ui.label(
            RichText::new(t(
                "Tipp: Tools++ (vbsp++, vvis++, vrad++) rechnet deutlich schneller. Lade es dort herunter, entpacke es und wähle hier den Ordner.",
                "Tip: Tools++ (vbsp++, vvis++, vrad++) is much faster. Download it there, unpack it, then choose the folder here.",
            ))
            .size(10.5)
            .color(theme::TEXT_MUTED),
        );
        let label = t("Tools++-Webseite öffnen", "Open the Tools++ web page");
        let button = ui.horizontal(|ui| mini_btn(ui, label, label, vec2(180.0, 24.0)));
        if button.inner.clicked() {
            emit(SettingsAction::OpenCompilerDownloadPage);
        }
    }

    caption(
        ui,
        t(
            "GRAFIK-RENDERER (3D-VIEWPORT)",
            "GRAPHICS RENDERER (3D VIEWPORT)",
        ),
    );
    let active_r = state.settings.renderer;
    let renderers = GraphicsBackend::ALL.map(|r| seg((r.label(), active_r == r)));
    if let Some(i) = segmented_switch(ui, "omni_settings_renderer", cw, 26.0, &renderers) {
        emit(SettingsAction::SetRenderer(GraphicsBackend::ALL[i]));
    }
    let gpu_line = match &state.settings.active_gpu_info {
        Some(info) => format!("{}: {info}", t("Aktiv", "Active")),
        None => t(
            "Bei leerem 3D-Viewport Vulkan oder OpenGL wählen und Mapire neu starten.",
            "If the 3D viewport is blank, pick Vulkan or OpenGL and restart Mapire.",
        )
        .to_owned(),
    };
    ui.label(RichText::new(gpu_line).size(10.5).color(theme::TEXT_MUTED));

    caption(ui, t("ANSICHT", "VIEW"));
    checkbox(
        ui,
        &mut state.settings.show_advanced,
        t(
            "Expertenwerkzeuge im Welt-Tab zeigen",
            "Show expert tools in the World tab",
        ),
    );
    let mut follow = !state.settings.keep_own_camera;
    checkbox(
        ui,
        &mut follow,
        t(
            "Kamera folgt dem Agenten beim Bauen",
            "Camera follows the agent while it builds",
        ),
    );
    state.settings.keep_own_camera = !follow;
    if let Some(dir) = &state.settings.storage_dir {
        ui.label(
            RichText::new(format!(
                "{} {}",
                t("Gespeichert in", "Stored in"),
                dir.display()
            ))
            .size(9.5)
            .color(theme::TEXT_SUBTLE),
        );
    }
}

fn seg((label, active): (&str, bool)) -> SegItem<'_> {
    SegItem {
        label,
        active,
        enabled: true,
    }
}

#[allow(clippy::too_many_arguments)]
fn folder_row(
    ui: &mut Ui,
    cw: f32,
    dot: Color32,
    text: &str,
    pick_label: &str,
    reset_label: Option<&str>,
    folder: SettingsFolder,
    emit: &mut impl FnMut(SettingsAction),
) {
    recessed_well_frame(8).show(ui, |ui| {
        ui.set_width(cw - 18.0);
        ui.horizontal(|ui| {
            let (r, _) = ui.allocate_exact_size(vec2(10.0, 14.0), Sense::hover());
            ui.painter().circle_filled(r.center(), 4.0, dot);
            ui.add(egui::Label::new(RichText::new(text).size(11.0).color(theme::TEXT)).wrap());
        });
        ui.horizontal(|ui| {
            if mini_btn(ui, pick_label, pick_label, vec2(150.0, 24.0)).clicked() {
                emit(SettingsAction::PickFolder(folder));
            }
            if let Some(label) = reset_label
                && mini_btn(ui, label, label, vec2(150.0, 24.0)).clicked()
            {
                emit(SettingsAction::ResetFolder(folder));
            }
        });
    });
}

fn notice_box(ui: &mut Ui, cw: f32, text: &str) {
    Frame::NONE
        .fill(theme::WARN_BG)
        .stroke(Stroke::new(1.0, theme::WARN_BORDER))
        .corner_radius(theme::RADIUS_SM)
        .inner_margin(Margin::same(8))
        .show(ui, |ui| {
            ui.set_width(cw - 18.0);
            ui.label(RichText::new(text).size(11.0).color(theme::WARN_TEXT));
        });
}

/// First-start rows of the start card: missing Empires install and the key layout question.
pub(crate) fn draw_first_start_rows(
    ui: &mut Ui,
    width: f32,
    state: &EditorUiState,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let t = |d: &'static str, e: &'static str| if de { d } else { e };
    if state.settings.empires_missing() {
        notice_box(
            ui,
            width,
            t(
                "Empires wurde nicht gefunden. Bitte zeig Mapire einmal den Ordner.",
                "Empires was not found. Please show Mapire the folder once.",
            ),
        );
        let label = t("Empires-Ordner wählen", "Choose Empires folder");
        let button = ui.horizontal(|ui| choice_button(ui, width, label, true));
        if button.inner.clicked() {
            actions.push(UiAction::Settings(SettingsAction::PickFolder(
                SettingsFolder::Game,
            )));
        }
    }
    if !state.settings.keymap_chosen {
        ui.label(
            RichText::new(t("Kommst du von Hammer?", "Are you coming from Hammer?"))
                .size(12.0)
                .color(theme::TEXT_TITLE)
                .strong(),
        );
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let bw = (width - 6.0) * 0.5;
            for (label, primary, profile) in [
                (
                    t("Ja, Hammer-Tasten nehmen", "Yes, use Hammer keys"),
                    true,
                    KeymapProfile::Hammer,
                ),
                (
                    t("Nein, Mapire-Tasten nehmen", "No, use Mapire keys"),
                    false,
                    KeymapProfile::Omni,
                ),
            ] {
                if choice_button(ui, bw, label, primary).clicked() {
                    actions.push(UiAction::Settings(SettingsAction::SetKeymap(profile)));
                }
            }
        });
    }
}

fn choice_button(ui: &mut Ui, width: f32, label: &str, primary: bool) -> egui::Response {
    let (bg, border, fg) = if primary {
        (theme::PLAY_BG, theme::PLAY_BORDER, theme::PLAY_TEXT)
    } else {
        (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT)
    };
    let resp = ui.add(
        Button::new(RichText::new(label).size(11.5).color(fg))
            .fill(bg)
            .stroke(Stroke::new(1.0, border))
            .corner_radius(theme::RADIUS_MD)
            .min_size(vec2(width, 30.0)),
    );
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}
