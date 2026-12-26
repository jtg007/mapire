//! Tab bodies for [`crate::gui::world_63b_sheet`] (`3D-Skybox & Panorama`, `Atmosphäre & Detail`,
//! and `VIS & Effekte`). Zero modal popups, zero banned glyphs, 100% AccessKit labels.

use egui::{RichText, Ui};
use omni_session::{PanoramaVtfFormat, Session, WeatherKind};

use crate::gui::chrome::UiAction;
use crate::gui::landscape_sheet::caption;
use crate::gui::release_sheet::{drag_f64_field, labeled_text_input};
use crate::gui::studio_63b_state::{UiAction63b, World63bState, World63bWorkerStatus};
use crate::gui::studio_opt_state::UiActionOpt;
use crate::gui::tactics_sym_widgets::{checkbox, chip_row, cta_button};
use crate::gui::theme;
use crate::gui::world_63b_sheet::{
    action_btn, drag_f32, drag_u8, draw_detail_and_cubemap_sections,
};

pub(crate) fn draw_skybox_panorama_tab(
    ui: &mut Ui,
    st: &mut World63bState,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let busy = matches!(st.status, World63bWorkerStatus::Running { .. });

    caption(ui, t("360-GRAD PANORAMA-IMPORTER", "360 PANORAMA IMPORTER"));
    labeled_text_input(ui, cw, "Skyname", &mut st.skyname);
    let fmts = [
        (PanoramaVtfFormat::HdrRgba16f, "HDR RGBA16F"),
        (PanoramaVtfFormat::LdrBgr888, "LDR BGR888"),
    ];
    let _ = chip_row(
        ui,
        cw,
        24.0,
        &fmts,
        &mut st.pano_format,
        Some(theme::ACCENT),
    );
    let sizes = [(256u32, "256"), (512u32, "512"), (1024u32, "1024")];
    let _ = chip_row(ui, cw, 24.0, &sizes, &mut st.face_size, Some(theme::ACCENT));

    let half = ((cw - 10.0) * 0.5).max(120.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        drag_f32(
            ui,
            half,
            t("Belichtung EV", "Exposure EV"),
            &mut st.exposure_ev,
            -4.0..=4.0,
            0.1,
        );
        drag_f32(
            ui,
            half,
            t("Drehung °", "Rotation deg"),
            &mut st.rotation_deg,
            0.0..=360.0,
            1.0,
        );
    });
    checkbox(
        ui,
        &mut st.auto_sync_atmo,
        t(
            "Auto-Sync Sonne/Nebel/sky_camera",
            "Auto-sync sun/fog/sky_camera",
        ),
    );
    if let Some(ref p) = st.last_panorama_path {
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_owned)
            .unwrap_or_else(|| p.to_string_lossy().into_owned());
        ui.label(
            RichText::new(format!("{}: {name}", t("Letzter Import", "Last import")))
                .size(9.5)
                .color(theme::TEXT_MUTED),
        );
    }
    let pick_lbl = t(
        "360-Panorama wählen & importieren...",
        "Choose & Import 360 Panorama...",
    );
    if action_btn(ui, cw, pick_lbl, !busy, true).clicked() {
        actions.push(UiAction::Action63b(UiAction63b::PickPanoramaFile));
    }

    ui.add_space(6.0);
    caption(
        ui,
        t("1:16 3D-SKYBOX-AUSSENRING", "1:16 3D SKYBOX OUTER RING"),
    );
    drag_f64_field(
        ui,
        cw,
        t("Ridge-Skala", "Ridge Scale"),
        &mut st.ring_cfg.ridge_scale,
        0.2..=2.5,
        0.05,
    );
    for (flag, de_l, en_l) in [
        (
            &mut st.ring_cfg.include_abyss_cloud_sea,
            "Abyss-Wolkenmeer (0 Edicts)",
            "Abyss Cloud Sea (0 Edicts)",
        ),
        (
            &mut st.ring_cfg.include_skybox_fade,
            "Horizont-Fade (skyboxfade)",
            "Horizon Fade (skyboxfade)",
        ),
        (
            &mut st.ring_cfg.include_skybox_trees,
            "3D-Skybox-Wald (Detail-Sprites)",
            "3D Skybox Forest (Detail Sprites)",
        ),
    ] {
        checkbox(ui, flag, t(de_l, en_l));
    }
    ui.add_space(2.0);
    if cta_button(
        ui,
        cw,
        t("3D-Skybox-Ring erzeugen", "Build 3D Skybox Ring"),
        true,
    )
    .clicked()
    {
        actions.push(UiAction::Action63b(UiAction63b::Build3dSkyboxRing));
    }
}

pub(crate) fn draw_atmosphere_detail_tab(
    ui: &mut Ui,
    st: &mut World63bState,
    session: &Session,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let busy = matches!(st.status, World63bWorkerStatus::Running { .. });

    caption(ui, "HDR TONEMAP, SUN & SHADOW");
    let half = ((cw - 10.0) * 0.5).max(120.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        drag_f64_field(
            ui,
            half,
            "Min Exposure",
            &mut st.atmo_cfg.min_exposure,
            0.2..=2.5,
            0.05,
        );
        drag_f64_field(
            ui,
            half,
            "Max Exposure",
            &mut st.atmo_cfg.max_exposure,
            0.5..=4.0,
            0.05,
        );
    });
    drag_f64_field(
        ui,
        cw,
        "Bloom",
        &mut st.atmo_cfg.bloom_scale,
        0.0..=1.5,
        0.05,
    );
    checkbox(ui, &mut st.atmo_cfg.enable_env_sun, "env_sun");
    checkbox(
        ui,
        &mut st.atmo_cfg.place_soundscapes,
        t(
            "Dach-bewusste Auto-Soundscapes",
            "Roof-aware Auto-Soundscapes",
        ),
    );
    if st.atmo_cfg.place_soundscapes {
        labeled_text_input(
            ui,
            cw,
            "Outdoor Soundscape",
            &mut st.atmo_cfg.outdoor_soundscape,
        );
        labeled_text_input(
            ui,
            cw,
            "Indoor Soundscape",
            &mut st.atmo_cfg.indoor_soundscape,
        );
    }
    checkbox(
        ui,
        &mut st.atmo_cfg.place_accent_lights,
        t("0-Edict-Akzentlichter", "0-Edict Accent Lights"),
    );
    ui.add_space(2.0);
    if cta_button(
        ui,
        cw,
        t("Atmosphäre-Finish anwenden", "Apply Atmosphere Finish"),
        true,
    )
    .clicked()
    {
        actions.push(UiAction::Action63b(UiAction63b::ApplyAtmosphereFinish));
    }

    draw_detail_and_cubemap_sections(ui, st, session, cw, de, busy, actions);
}

pub(crate) fn draw_vis_and_fx_tab(
    ui: &mut Ui,
    st: &mut World63bState,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    caption(ui, "VIS-HELPER");
    for (flag, de_l, en_l) in [
        (
            &mut st.vis_cfg.include_mountain_cores,
            "Mountain-Cores (nodraw)",
            "Mountain Cores (nodraw)",
        ),
        (
            &mut st.vis_cfg.include_hint_plane,
            "Horizontale toolshint-Ebene",
            "Horizontal toolshint Plane",
        ),
        (
            &mut st.vis_cfg.include_visclusters,
            "func_viscluster (Luft)",
            "func_viscluster (Air)",
        ),
    ] {
        checkbox(ui, flag, t(de_l, en_l));
    }
    ui.add_space(2.0);
    if cta_button(ui, cw, t("VIS-Helper erzeugen", "Place VIS Helpers"), true).clicked() {
        actions.push(UiAction::Action63b(UiAction63b::PlaceVisHelpers));
    }
    if action_btn(
        ui,
        cw,
        t("Karten-Optimierung öffnen...", "Open Map Optimization..."),
        true,
        false,
    )
    .clicked()
    {
        actions.push(UiAction::ActionOpt(UiActionOpt::ToggleOptSheet));
    }

    ui.add_space(6.0);
    caption(
        ui,
        t(
            "DACH-BEWUSSTES WETTER (FUNC_PRECIPITATION)",
            "ROOF-AWARE WEATHER (FUNC_PRECIPITATION)",
        ),
    );
    let kinds = [
        (WeatherKind::Rain, t("Regen", "Rain")),
        (WeatherKind::Snow, t("Schnee", "Snow")),
        (WeatherKind::Ash, t("Asche", "Ash")),
        (WeatherKind::Snowfall, t("Schneefall", "Snowfall")),
    ];
    let _ = chip_row(
        ui,
        cw,
        24.0,
        &kinds,
        &mut st.weather_kind,
        Some(theme::ACCENT),
    );
    drag_u8(
        ui,
        cw,
        t("Dichte", "Density"),
        &mut st.weather_density,
        10..=100,
    );
    if cta_button(
        ui,
        cw,
        t("Wetter-Volumen erzeugen", "Place Weather Volume"),
        false,
    )
    .clicked()
    {
        actions.push(UiAction::Action63b(UiAction63b::PlaceRoofAwareWeather));
    }

    ui.add_space(6.0);
    caption(ui, t("SEILE & TRACKTRAIN", "ROPES & TRACKTRAIN"));
    let half = ((cw - 10.0) * 0.5).max(120.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        drag_f64_field(
            ui,
            half,
            t("Seil-Spannweite", "Rope Span"),
            &mut st.rope_span_hu,
            128.0..=4096.0,
            16.0,
        );
        drag_f64_field(
            ui,
            half,
            t("Durchhang", "Slack"),
            &mut st.rope_slack,
            0.0..=1024.0,
            8.0,
        );
    });
    if cta_button(
        ui,
        cw,
        t("Seil-Kette platzieren", "Place Rope Chain"),
        false,
    )
    .clicked()
    {
        actions.push(UiAction::Action63b(UiAction63b::PlaceRopeChain));
    }
    ui.add_space(2.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        drag_f64_field(
            ui,
            half,
            t("Tempo", "Speed"),
            &mut st.train_speed,
            40.0..=1200.0,
            10.0,
        );
        checkbox(ui, &mut st.train_loop, t("Rundkurs", "Loop Route"));
    });
    if cta_button(
        ui,
        cw,
        t("Tracktrain-Route platzieren", "Place Tracktrain Route"),
        false,
    )
    .clicked()
    {
        actions.push(UiAction::Action63b(UiAction63b::PlaceTracktrain));
    }
}
