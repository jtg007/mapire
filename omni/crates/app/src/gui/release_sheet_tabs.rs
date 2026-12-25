//! `Config & Briefing` and `Release & FastDL` tab bodies for [`crate::gui::release_sheet`].

use egui::{Button, RichText, Role, Stroke, TextEdit, Ui, WidgetInfo, vec2};
use omni_session::{MapConfigPresetId, ReleaseStage, sanitize_map_name};

use crate::gui::chrome::UiAction;
use crate::gui::landscape_sheet::caption;
use crate::gui::release_sheet::{
    drag_f64_field, drag_u32_field, labeled_text_input, telemetry_pill,
};
use crate::gui::studio_63a_state::{Release63aState, ReleaseBundleStatus, UiAction63a};
use crate::gui::tactics_sym_widgets::{checkbox, cta_button, pill_box};
use crate::gui::theme;

pub(crate) fn draw_config_tab(
    ui: &mut Ui,
    st: &mut Release63aState,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    caption(ui, t("EMPIRES 2.39 PRESETS", "EMPIRES 2.39 PRESETS"));
    let presets = [
        (MapConfigPresetId::Standard, "Standard"),
        (MapConfigPresetId::FastEconomy, "Fast Eco"),
        (MapConfigPresetId::FixedSpawns, "Fixed"),
        (MapConfigPresetId::QuickCommander, "Quick 45s"),
        (MapConfigPresetId::InfantryNoResearch, "Infantry"),
    ];
    let gap = 3.0_f32;
    let pw = ((cw - gap * 4.0) / 5.0).floor().max(48.0);
    let mut preset_clicked = None;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (i, &(pid, lbl)) in presets.iter().enumerate() {
            let wi = if i == 4 {
                (cw - (pw + gap) * 4.0).max(pw)
            } else {
                pw
            };
            let btn = Button::new(RichText::new(lbl).size(10.0).color(theme::TEXT))
                .fill(theme::SURFACE_INPUT)
                .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
                .corner_radius(theme::RADIUS_SM)
                .min_size(vec2(wi, 24.0));
            let r = ui.add(btn);
            r.widget_info(|| WidgetInfo::labeled(Role::Button, true, lbl));
            if r.clicked() {
                preset_clicked = Some(pid);
            }
        }
    });
    if let Some(pid) = preset_clicked {
        actions.push(UiAction::Action63a(UiAction63a::ApplyConfigPreset(pid)));
    }

    ui.add_space(2.0);
    caption(ui, "SERVER CONVARS (.CFG)");
    let half = ((cw - 10.0) * 0.5).max(120.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        let d = &mut st.draft;
        drag_f64_field(
            ui,
            half,
            "Refinery",
            &mut d.refinery_multiplier,
            0.0..=10.0,
            0.25,
        );
        drag_f64_field(
            ui,
            half,
            "Research",
            &mut d.research_multiplier,
            0.0..=10.0,
            0.25,
        );
    });
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        let d = &mut st.draft;
        drag_u32_field(
            ui,
            half,
            "Comm-Vote (s)",
            &mut d.vote_commander_time,
            10..=300,
        );
        drag_f64_field(
            ui,
            half,
            "Vote-Limit",
            &mut d.vote_commander_limit,
            0.0..=1.0,
            0.05,
        );
    });
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        let d = &mut st.draft;
        drag_f64_field(ui, half, "BE Res", &mut d.res_mult_be, 0.0..=10.0, 0.25);
        drag_f64_field(ui, half, "NF Res", &mut d.res_mult_nf, 0.0..=10.0, 0.25);
    });
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        let d = &mut st.draft;
        drag_f64_field(
            ui,
            half,
            "BE Tickets",
            &mut d.reinf_mult_be,
            0.0..=10.0,
            0.25,
        );
        drag_f64_field(
            ui,
            half,
            "NF Tickets",
            &mut d.reinf_mult_nf,
            0.0..=10.0,
            0.25,
        );
    });
    checkbox(ui, &mut st.draft.ef_baseswap, "ef_baseswap");

    let cv_lbl = ui.label(
        RichText::new(t("Zusätzliche ConVars", "Custom ConVars"))
            .size(10.0)
            .color(theme::TEXT_MUTED),
    );
    let edit = TextEdit::multiline(&mut st.draft.custom_cvars)
        .desired_rows(2)
        .desired_width(cw)
        .font(egui::TextStyle::Monospace);
    ui.add(edit).labelled_by(cv_lbl.id);

    ui.add_space(3.0);
    caption(ui, "BRIEFING (RESOURCE/MAPS/<MAP>.TXT)");
    let br = &mut st.draft.briefing;
    labeled_text_input(
        ui,
        cw,
        t("BE Beschreibung", "BE Description"),
        &mut br.imp_description,
    );
    labeled_text_input(ui, cw, t("BE Ziel", "BE Objective"), &mut br.imp_objective);
    labeled_text_input(
        ui,
        cw,
        t("NF Beschreibung", "NF Description"),
        &mut br.nf_description,
    );
    labeled_text_input(ui, cw, t("NF Ziel", "NF Objective"), &mut br.nf_objective);

    ui.add_space(4.0);
    let save_lbl = t("Config & Briefing speichern", "Save Config & Briefing");
    if cta_button(ui, cw, save_lbl, true).clicked() {
        actions.push(UiAction::Action63a(UiAction63a::SaveReleaseConfig));
    }
}

pub(crate) fn draw_release_tab(
    ui: &mut Ui,
    st: &mut Release63aState,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    caption(ui, t("KARTENNAME & VERSION", "MAP NAME & VERSION"));
    labeled_text_input(ui, cw, t("Kartenname", "Map name"), &mut st.draft.map_name);
    let safe_name = sanitize_map_name(&st.draft.map_name);
    let pill = format!("{}: {safe_name}", t("Release-Name", "Release name"));
    telemetry_pill(
        ui,
        cw,
        &pill,
        theme::ACCENT,
        theme::SURFACE_INPUT,
        theme::BORDER_INPUT,
    );

    ui.add_space(2.0);
    caption(ui, t("ATOMARER RELEASE-BUMP", "ATOMIC RELEASE BUMP"));
    if cta_button(ui, cw, "+1 Version", false).clicked() {
        actions.push(UiAction::Action63a(UiAction63a::AtomicReleaseBump(None)));
    }
    let stages = [
        (ReleaseStage::Alpha, "Alpha _a1"),
        (ReleaseStage::Beta, "Beta _b1"),
        (ReleaseStage::Rc, "RC _rc1"),
        (ReleaseStage::Final, "Final"),
    ];
    let gap = 3.0_f32;
    let sw = ((cw - gap * 3.0) / 4.0).floor().max(56.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (i, &(stage, lbl)) in stages.iter().enumerate() {
            let wi = if i == 3 {
                (cw - (sw + gap) * 3.0).max(sw)
            } else {
                sw
            };
            let btn = Button::new(RichText::new(lbl).size(10.0).color(theme::TEXT))
                .fill(theme::SURFACE_INPUT)
                .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
                .corner_radius(theme::RADIUS_SM)
                .min_size(vec2(wi, 24.0));
            let r = ui.add(btn);
            r.widget_info(|| WidgetInfo::labeled(Role::Button, true, lbl));
            if r.clicked() {
                actions.push(UiAction::Action63a(UiAction63a::AtomicReleaseBump(Some(
                    stage,
                ))));
            }
        }
    });

    ui.add_space(2.0);
    checkbox(
        ui,
        &mut st.write_fastdl_bz2,
        t("FastDL .bsp.bz2 packen", "Pack FastDL .bsp.bz2"),
    );

    caption(
        ui,
        t("SERVER-DATEIEN (CHECKLISTE)", "SERVER FILES (CHECKLIST)"),
    );
    pill_box(ui, cw, theme::SURFACE_INPUT, theme::BORDER_INPUT, 5, |ui| {
        let files = [
            format!("materials/maps/{safe_name}.vtf"),
            format!("materials/maps/{safe_name}.vmt"),
            format!("materials/vgui/maps/{safe_name}.vtf"),
            format!("materials/vgui/maps/{safe_name}.vmt"),
            format!("resource/maps/{safe_name}.txt"),
            format!("cfg/maps/{safe_name}.cfg"),
            format!("maps/{safe_name}.res"),
        ];
        for path in files {
            ui.label(
                RichText::new(format!("[x] {path}"))
                    .monospace()
                    .size(9.5)
                    .color(theme::TEXT),
            );
        }
        let (bz2_line, bz2_col) = if !st.write_fastdl_bz2 {
            (format!("[ ] maps/{safe_name}.bsp.bz2"), theme::TEXT_SUBTLE)
        } else if st.compiled_bsp_found {
            (
                format!("[x] maps/{safe_name}.bsp + .bsp.bz2"),
                theme::SUCCESS_TEXT,
            )
        } else {
            (
                format!(
                    "[!] maps/{safe_name}.bsp.bz2 ({})",
                    t("erst mit F9 kompilieren", "compile with F9 first")
                ),
                theme::WARN_TEXT,
            )
        };
        ui.add(
            egui::Label::new(RichText::new(bz2_line).monospace().size(9.5).color(bz2_col)).wrap(),
        );
    });

    ui.add_space(4.0);
    let running = matches!(st.bundle_status, ReleaseBundleStatus::Running { .. });
    let exp_lbl = t(
        "Server-Release-Paket erzeugen",
        "Build Server Release Bundle",
    );
    let (bg, br, fg) = if running {
        (theme::SURFACE_INPUT, theme::BORDER, theme::TEXT_SUBTLE)
    } else {
        (theme::PLAY_BG, theme::PLAY_BORDER, theme::PLAY_TEXT)
    };
    let btn = Button::new(RichText::new(exp_lbl).size(11.0).color(fg).strong())
        .fill(bg)
        .stroke(Stroke::new(1.0, br))
        .corner_radius(theme::RADIUS_SM)
        .min_size(vec2(cw, 28.0));
    let resp = ui.add_enabled(!running, btn);
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, !running, exp_lbl));
    if resp.clicked() {
        actions.push(UiAction::Action63a(UiAction63a::ExportReleaseBundle));
    }

    draw_bundle_status(ui, &st.bundle_status, cw, de);
}

fn draw_bundle_status(ui: &mut Ui, status: &ReleaseBundleStatus, cw: f32, de: bool) {
    let t = |d, e| if de { d } else { e };
    match status {
        ReleaseBundleStatus::Idle => {}
        ReleaseBundleStatus::Running { map_name } => {
            let msg = format!(
                "{} {map_name}...",
                t("Exportiere Release-Paket", "Building release bundle")
            );
            telemetry_pill(
                ui,
                cw,
                &msg,
                theme::WARN_TEXT,
                theme::WARN_BG,
                theme::WARN_BORDER,
            );
        }
        ReleaseBundleStatus::Done {
            summary_de,
            summary_en,
            output_dir,
        } => {
            let txt = if de { summary_de } else { summary_en };
            pill_box(ui, cw, theme::SUCCESS_BG, theme::SUCCESS_BORDER, 5, |ui| {
                ui.add(
                    egui::Label::new(
                        RichText::new(txt)
                            .size(10.0)
                            .color(theme::SUCCESS_TEXT)
                            .strong(),
                    )
                    .wrap(),
                );
                ui.add(
                    egui::Label::new(
                        RichText::new(output_dir)
                            .monospace()
                            .size(9.0)
                            .color(theme::TEXT_MUTED),
                    )
                    .wrap(),
                );
            });
        }
        ReleaseBundleStatus::Error(err) => {
            let msg = format!("{}: {err}", t("Export-Fehler", "Export error"));
            telemetry_pill(
                ui,
                cw,
                &msg,
                theme::ERROR_TEXT,
                theme::ERROR_BG,
                theme::ERROR_BORDER,
            );
        }
    }
}
