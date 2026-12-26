//! World tab of the left dock: sky and light, landscape, Empires tools and publishing.
//!
//! Tools that only experts need are folded away under "Advanced", so the tab stays short for
//! everybody else. The choice is stored with the user settings.

use egui::{Align2, Color32, FontId, Role, Sense, Stroke, StrokeKind, Ui, WidgetInfo, pos2, vec2};
use omni_session::{AtmospherePreset, Session};

use crate::gui::chrome::UiAction;
use crate::gui::dock_cards::{dock_eyebrow, visual_studio_card};
use crate::gui::i18n::{Lang, UiStrings};
use crate::gui::icons::IconKind;
use crate::gui::state::EditorUiState;
use crate::gui::studio_53_state::UiAction53;
use crate::gui::studio_61b_state::UiAction61b;
use crate::gui::studio_62_state::UiAction62;
use crate::gui::studio_63a_state::UiAction63a;
use crate::gui::studio_63b_state::UiAction63b;
use crate::gui::studio_71a_state::UiAction71a;
use crate::gui::studio_73_state::UiAction73;
use crate::gui::studio_81_state::UiAction81;
use crate::gui::studio_controls::truncate_to_width;
use crate::gui::studio_opt_state::UiActionOpt;
use crate::gui::theme;

type Card<'a> = (IconKind, &'a str, &'a str, Color32, UiAction);

/// Draws the whole tab.
pub fn draw_world_tab_body(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    s: &UiStrings,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let t = |d: &'static str, e: &'static str| if de { d } else { e };

    dock_eyebrow(ui, t("HIMMEL & LICHT", "SKY & LIGHT"));
    ui.add_space(2.0);
    draw_atmosphere_tiles(ui, s, actions);
    ui.add_space(8.0);
    crate::gui::skybox_picker::draw_world_skybox_picker(ui, state, session, s, actions);

    group(
        ui,
        t("KARTE GESTALTEN", "SHAPE THE MAP"),
        actions,
        [
            (
                IconKind::TerrainPeaks,
                t("Straßen, Vegetation & Wasser", "Roads, Foliage & Water"),
                t(
                    "Wege, Bäume, Flüsse und Seen",
                    "Roads, trees, rivers and lakes",
                ),
                theme::SUCCESS,
                UiAction::Action53(UiAction53::ToggleDressingSheet),
            ),
            (
                IconKind::TerrainPeaks,
                t("3D-Skybox, Atmosphäre & VIS", "3D Skybox, Atmosphere & VIS"),
                t(
                    "Eigener 360°-Himmel, Berge, Nebel",
                    "Custom 360° sky, mountains, fog",
                ),
                theme::SUCCESS,
                UiAction::Action63b(UiAction63b::ToggleWorld63bSheet),
            ),
            (
                IconKind::ReleaseTag,
                t("Karten-Eigenschaften", "Map Properties"),
                t("Grundeinstellungen der Karte", "Basic settings of the map"),
                theme::ACCENT,
                UiAction::ToggleMapProperties,
            ),
        ],
    );

    group(
        ui,
        "EMPIRES",
        actions,
        [
            (
                IconKind::GuardianShield,
                t(
                    "Empires-Bauraster & 55+ Vorlagen",
                    "Empires Build Grid & 55+ Templates",
                ),
                t("Wo Gebäude hinpassen", "Where buildings fit"),
                theme::ACCENT,
                UiAction::Action61b(UiAction61b::ToggleEmpiresSheet),
            ),
            (
                IconKind::RadarMinimap,
                t(
                    "Symmetrie, Ökonomie & Taktik",
                    "Symmetry, Economy & Tactics",
                ),
                t("Ist die Karte für beide fair?", "Is the map fair for both?"),
                theme::SUCCESS,
                UiAction::Action62(UiAction62::ToggleTacticsSheet),
            ),
        ],
    );

    group(
        ui,
        t("PRÜFEN & VERÖFFENTLICHEN", "CHECK & PUBLISH"),
        actions,
        [
            (
                IconKind::GuardianShield,
                t("Karten-Optimierung", "Map Optimization"),
                t(
                    "VIS, Hint/Skip, Occluder & FPS",
                    "VIS, hint/skip, occluders & FPS",
                ),
                theme::SUCCESS,
                UiAction::ActionOpt(UiActionOpt::ToggleOptSheet),
            ),
            (
                IconKind::GuardianShield,
                s.card_vbsp_title,
                s.card_vbsp_sub,
                theme::WARN,
                UiAction::VbspSealCheck,
            ),
            (
                IconKind::ReleaseTag,
                "Minimap, Config & Release",
                t(
                    "Minimap und fertiges Kartenpaket",
                    "Minimap and finished map package",
                ),
                theme::WARN,
                UiAction::Action63a(UiAction63a::ToggleReleaseSheet),
            ),
        ],
    );
    ui.add_space(6.0);
    crate::gui::playtest_72_hud::draw_world_optics_and_playtest_card(ui, state, actions);

    ui.add_space(8.0);
    let open = state.settings.show_advanced;
    let title = t("Erweitert", "Advanced");
    let hint = t(
        "Entity-Bericht, BSP-Rettung, Kreide …",
        "Entity report, BSP rescue, chalk …",
    );
    if advanced_row(ui, title, hint, open).clicked() {
        state.settings.show_advanced = !open;
    }
    if state.settings.show_advanced {
        draw_advanced(ui, state, session, s, actions);
    }
}

fn draw_advanced(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    s: &UiStrings,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let t = |d: &'static str, e: &'static str| if de { d } else { e };
    group(
        ui,
        t("KARTE UNTERSUCHEN", "INSPECT THE MAP"),
        actions,
        [
            (
                IconKind::IoNodes,
                t("Entity-Bericht", "Entity Report"),
                t(
                    "Alle Objekte filtern und ändern",
                    "Filter and edit all objects",
                ),
                theme::WARN,
                UiAction::ToggleEntityReport,
            ),
            (
                IconKind::IoNodes,
                s.card_io_title,
                s.card_io_sub,
                theme::SUCCESS,
                UiAction::RunIoAudit,
            ),
            (
                IconKind::RadarMinimap,
                s.card_minimap_title,
                s.card_minimap_sub,
                theme::ACCENT,
                UiAction::ComputeMinimapOverview,
            ),
            (
                IconKind::ReleaseTag,
                s.card_release_title,
                s.card_release_sub,
                theme::ACCENT,
                UiAction::BumpReleaseVersion,
            ),
        ],
    );
    group(
        ui,
        t("SPEZIALWERKZEUGE", "SPECIAL TOOLS"),
        actions,
        [
            (
                IconKind::ReleaseTag,
                "Assets, .mprefab & PBR",
                t(
                    "Eigene Modelle und Texturen",
                    "Your own models and textures",
                ),
                theme::WARN,
                UiAction::Action71a(UiAction71a::ToggleAssets71aSheet),
            ),
            (
                IconKind::GuardianShield,
                "BSP-Rescue, Rebase & Server",
                t("Karte aus .bsp zurückholen", "Recover a map from its .bsp"),
                theme::ACCENT,
                UiAction::Action73(UiAction73::ToggleRescue73Sheet),
            ),
            (
                IconKind::EntityDiamond,
                t(
                    "3D-Kreide (M) & Agent-Vorschau",
                    "3D Chalk (M) & Agent Preview",
                ),
                t("Notizen direkt in der Karte", "Notes right inside the map"),
                theme::WARN,
                UiAction::Action81(UiAction81::ToggleChalkTool),
            ),
        ],
    );
    ui.add_space(8.0);
    crate::gui::instance_prefab_ui::draw_camera_bookmarks_section(ui, state, session, actions);
    ui.add_space(6.0);
    ui.push_id("omni_world_42b", |ui| {
        crate::gui::compile_popover_42b::draw_compile_popover_42b_section(
            ui, state, session, actions,
        );
    });
}

fn group<const N: usize>(
    ui: &mut Ui,
    title: &str,
    actions: &mut Vec<UiAction>,
    cards: [Card<'_>; N],
) {
    ui.add_space(8.0);
    dock_eyebrow(ui, title);
    ui.add_space(2.0);
    for (icon, title, sub, tint, action) in cards {
        if visual_studio_card(ui, icon, title, sub, tint, false).clicked() {
            actions.push(action);
        }
    }
}

/// Fold-out row with a painted arrow.
fn advanced_row(ui: &mut Ui, title: &str, hint: &str, open: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 37.0), Sense::click());
    resp.widget_info(|| WidgetInfo::selected(Role::Button, true, open, title));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border) = if resp.hovered() {
            (theme::SURFACE_HOVER, theme::BORDER_STRONG)
        } else {
            (Color32::TRANSPARENT, Color32::from_rgb(0x27, 0x2C, 0x36))
        };
        let stroke = Stroke::new(1.0, border);
        p.rect(rect, theme::RADIUS_MD, bg, stroke, StrokeKind::Inside);
        let c = pos2(rect.left() + 21.0, rect.center().y);
        let arrow = if open {
            [vec2(-5.0, -2.5), vec2(0.0, 2.5), vec2(5.0, -2.5)]
        } else {
            [vec2(-2.5, -5.0), vec2(2.5, 0.0), vec2(-2.5, 5.0)]
        };
        let line = Stroke::new(1.6, theme::TEXT_MUTED);
        p.line_segment([c + arrow[0], c + arrow[1]], line);
        p.line_segment([c + arrow[1], c + arrow[2]], line);
        let x = rect.left() + 42.0;
        let font = FontId::proportional(10.0);
        p.text(
            pos2(x, rect.top() + 12.5),
            Align2::LEFT_CENTER,
            title,
            FontId::proportional(11.5),
            theme::TEXT_TITLE,
        );
        p.text(
            pos2(x, rect.bottom() - 11.0),
            Align2::LEFT_CENTER,
            truncate_to_width(p, hint, &font, (rect.width() - 52.0).max(60.0)),
            font,
            theme::TEXT_MUTED,
        );
    }
    resp
}

/// Four ready-made combinations of sky, sun and fog.
fn draw_atmosphere_tiles(ui: &mut Ui, s: &UiStrings, actions: &mut Vec<UiAction>) {
    let swatches = [
        (
            AtmospherePreset::AlpineNoon,
            s.atmo_alpine,
            Color32::from_rgb(0x4b, 0x90, 0xd9),
            Color32::from_rgb(0xff, 0xf2, 0xc2),
        ),
        (
            AtmospherePreset::OvercastTactical,
            s.atmo_overcast,
            Color32::from_rgb(0x5e, 0x70, 0x85),
            Color32::from_rgb(0xd4, 0xde, 0xea),
        ),
        (
            AtmospherePreset::DuskAssault,
            s.atmo_dusk,
            Color32::from_rgb(0x52, 0x45, 0x7a),
            Color32::from_rgb(0xf0, 0x8c, 0x4b),
        ),
        (
            AtmospherePreset::DesertSun,
            s.atmo_desert,
            Color32::from_rgb(0xb8, 0x7e, 0x3b),
            Color32::from_rgb(0xff, 0xe3, 0x8e),
        ),
    ];
    let full_w = ui.available_width();
    let gap = 5.0;
    let tile_w = ((full_w - gap) * 0.5).floor().max(84.0);
    for pair in swatches.chunks_exact(2) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (idx, &(preset, label, sky_col, sun_col)) in pair.iter().enumerate() {
                let w = if idx == 1 {
                    (full_w - tile_w - gap).max(tile_w)
                } else {
                    tile_w
                };
                if atmosphere_orb_tile(ui, w, label, sky_col, sun_col).clicked() {
                    actions.push(UiAction::ApplyAtmosphere(preset));
                }
            }
        });
    }
}

fn atmosphere_orb_tile(
    ui: &mut Ui,
    width: f32,
    label: &str,
    sky_col: Color32,
    sun_col: Color32,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(width, 44.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border) = if resp.hovered() {
            (theme::SURFACE_HOVER, sky_col)
        } else {
            (
                Color32::from_rgb(0x1B, 0x1E, 0x25),
                Color32::from_rgb(0x27, 0x2C, 0x36),
            )
        };
        p.rect(
            rect,
            theme::RADIUS_MD,
            bg,
            Stroke::new(1.0, border),
            StrokeKind::Inside,
        );
        let orb_c = pos2(rect.left() + 16.0, rect.center().y);
        p.circle(orb_c, 9.0, sky_col, Stroke::new(1.0, theme::BORDER_STRONG));
        p.circle_filled(pos2(orb_c.x + 2.5, orb_c.y - 2.5), 3.2, sun_col);
        let lbl_font = FontId::proportional(11.0);
        let lbl_max_w = (rect.width() - 37.0).max(32.0);
        p.text(
            pos2(rect.left() + 31.0, rect.center().y),
            Align2::LEFT_CENTER,
            truncate_to_width(p, label, &lbl_font, lbl_max_w),
            lbl_font,
            if resp.hovered() {
                theme::TEXT_TITLE
            } else {
                theme::TEXT
            },
        );
    }
    resp
}
