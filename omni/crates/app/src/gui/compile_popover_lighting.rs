//! Selectable AAA baked-lighting (`vrad++` / stock `vrad`) and adaptive lightmap resolution
//! controls embedded inside `compile_popover.rs` (`0` runtime FPS cost presets + live MB/pages).

use egui::{Align, Layout, RichText, Ui};
use omni_session::{
    BspBudgetReport, CompileLightingOptions, HIGH_LIGHTMAP_PASS_WARNING_MB, LightingQualityPreset,
    LightmapBudgetEstimate, LightmapBudgetGrade, LightmapQualityPreset, NativeCompileProfile,
    PropIndirectMode, ResolvedLightingOptions, Session, estimate_map_lightmap_budget,
};

use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_controls::{SegItem, segmented_switch};
use crate::gui::theme;

const SOFT_SUN_CHOICES: &[(&str, f32)] = &[
    ("Map", 0.0),
    ("1.5°", 1.5),
    ("2°", 2.0),
    ("3°", 3.0),
    ("5°", 5.0),
];

/// Renders selectable Baked Lighting Quality (`Draft | Standard | AAA | Ultra`), collapsible
/// granular VRAD++ switches, and Adaptive Lightmap Resolution (`Manual | 64p Perf | AAA | Crisp`)
/// with a `Session::revision()`-cached pre-compile MB/page budget readout.
pub(crate) fn draw_compile_popover_lighting_section(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    card_w: f32,
) {
    let de = state.lang == Lang::De;
    let is_vbsp_only = state.compile_profile == NativeCompileProfile::VbspOnly;
    let tools_is_pp = state
        .settings
        .tools
        .as_ref()
        .and_then(|t| t.compiler_dir.as_ref().map(|_| t.compiler_is_plusplus));
    let resolved = state.compile_lighting.resolve(state.compile_profile);

    ui.separator();

    // 1. Baked Lighting Quality (0 FPS cost)
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(if de {
                "GEBACKENES LICHT (0 FPS-KOSTEN)"
            } else {
                "BAKED LIGHTING (0 FPS COST)"
            })
            .size(10.0)
            .color(theme::TEXT_SUBTLE)
            .strong(),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let (badge, col) = match tools_is_pp {
                Some(true) => ("VRAD++", theme::ACCENT),
                Some(false) => ("Stock VRAD", theme::WARN),
                None => ("VRAD", theme::TEXT_SUBTLE),
            };
            ui.label(RichText::new(badge).size(9.5).monospace().color(col));
        });
    });

    let light_items = [
        SegItem {
            label: if de { "Entwurf" } else { "Draft" },
            active: resolved.preset == LightingQualityPreset::Draft,
            enabled: !state.compile_running && !is_vbsp_only,
        },
        SegItem {
            label: "Standard",
            active: resolved.preset == LightingQualityPreset::Standard,
            enabled: !state.compile_running && !is_vbsp_only,
        },
        SegItem {
            label: if de { "AAA-Licht" } else { "AAA Baked" },
            active: resolved.preset == LightingQualityPreset::AaaBaked,
            enabled: !state.compile_running && !is_vbsp_only,
        },
        SegItem {
            label: "Ultra",
            active: resolved.preset == LightingQualityPreset::UltraCinematic,
            enabled: !state.compile_running && !is_vbsp_only,
        },
    ];
    if let Some(idx) = segmented_switch(
        ui,
        "omni_compile_lighting_preset",
        card_w,
        22.0,
        &light_items,
    ) {
        let preset = LightingQualityPreset::ALL[idx];
        let lm = state.compile_lighting.lightmap_preset;
        state.compile_lighting = CompileLightingOptions::from_preset(preset, lm);
    }

    let resolved = state.compile_lighting.resolve(state.compile_profile);
    if tools_is_pp == Some(false) && !resolved.skipped_plusplus_features(false).is_empty() {
        ui.label(
            RichText::new(lighting_preset_hint(
                resolved,
                is_vbsp_only,
                tools_is_pp,
                de,
            ))
            .size(9.5)
            .color(theme::WARN),
        );
    }

    ui.add_enabled_ui(!state.compile_running && !is_vbsp_only, |ui| {
        let details_lbl = if de {
            "Licht-Details (VRAD / VRAD++)"
        } else {
            "Baked Lighting Details (VRAD / VRAD++)"
        };
        egui::CollapsingHeader::new(RichText::new(details_lbl).size(10.5).color(theme::TEXT))
            .id_salt("omni_compile_lighting_details")
            .default_open(state.compile_lighting.has_overrides())
            .show(ui, |ui| {
                ui.label(
                    RichText::new(lighting_preset_hint(
                        resolved,
                        is_vbsp_only,
                        tools_is_pp,
                        de,
                    ))
                    .size(9.5)
                    .color(theme::TEXT_MUTED),
                );
                draw_granular_lighting_controls(ui, &mut state.compile_lighting, resolved, de);
            });
    });

    // 2. Adaptive Lightmap Resolution (FPS & BSP size protection)
    ui.label(
        RichText::new(if de {
            "LIGHTMAP-AUFLÖSUNG (FPS & BSP-GRÖSSE)"
        } else {
            "LIGHTMAP RESOLUTION (FPS & BSP SIZE)"
        })
        .size(10.0)
        .color(theme::TEXT_SUBTLE)
        .strong(),
    );

    let lm_cur = state.compile_lighting.lightmap_preset;
    let lm_items = [
        SegItem {
            label: if de { "Manuell" } else { "Manual" },
            active: lm_cur == LightmapQualityPreset::KeepManual,
            enabled: !state.compile_running,
        },
        SegItem {
            label: "64p Perf",
            active: lm_cur == LightmapQualityPreset::Performance64p,
            enabled: !state.compile_running,
        },
        SegItem {
            label: if de { "AAA-Budget" } else { "AAA Budget" },
            active: lm_cur == LightmapQualityPreset::AaaBalanced,
            enabled: !state.compile_running,
        },
        SegItem {
            label: if de { "Scharf" } else { "Crisp" },
            active: lm_cur == LightmapQualityPreset::CrispHero,
            enabled: !state.compile_running,
        },
    ];
    if let Some(idx) = segmented_switch(ui, "omni_compile_lightmap_preset", card_w, 22.0, &lm_items)
    {
        state.compile_lighting.lightmap_preset = LightmapQualityPreset::ALL[idx];
    }

    let lm_cur = state.compile_lighting.lightmap_preset;
    let est = cached_lightmap_estimate(state, session, lm_cur);
    draw_budget_estimate_line(ui, state.compile_profile, lm_cur, &est, de);
}

fn draw_granular_lighting_controls(
    ui: &mut Ui,
    opts: &mut CompileLightingOptions,
    resolved: ResolvedLightingOptions,
    de: bool,
) {
    let mut final_q = resolved.final_quality;
    let fq_lbl = if de {
        "Final GI-Strahlen (-final)"
    } else {
        "Final GI Rays (-final)"
    };
    if crate::gui::help_tips::with_help_tip(ui.checkbox(&mut final_q, fq_lbl), ui, fq_lbl).changed()
    {
        opts.final_quality = Some(final_q);
    }

    let mut sp = resolved.static_prop_lighting;
    let sp_lbl = if de {
        "Static-Prop Vertex-Licht, Polys & TexShadows"
    } else {
        "Static Prop Vertex Light, Polys & TexShadows"
    };
    if crate::gui::help_tips::with_help_tip(ui.checkbox(&mut sp, sp_lbl), ui, sp_lbl).changed() {
        opts.static_prop_lighting = Some(sp);
    }

    let mut ao = resolved.ambient_occlusion;
    let ao_lbl = if de {
        "Gebackene Ambient Occlusion (-ao) [VRAD++]"
    } else {
        "Baked Ambient Occlusion (-ao) [VRAD++]"
    };
    if crate::gui::help_tips::with_help_tip(ui.checkbox(&mut ao, ao_lbl), ui, ao_lbl).changed() {
        opts.ambient_occlusion = Some(ao);
    }

    if ao {
        ui.horizontal(|ui| {
            let mut radius = resolved.ao_radius;
            let r_resp = ui.add(
                egui::DragValue::new(&mut radius)
                    .range(8..=256)
                    .speed(1.0)
                    .prefix("Radius: ")
                    .suffix(" HU"),
            );
            if r_resp.changed() {
                opts.ao_radius = Some(radius);
            }
            let mut scale = resolved.ao_scale;
            let s_resp = ui.add(
                egui::DragValue::new(&mut scale)
                    .range(0.05..=2.0)
                    .speed(0.02)
                    .fixed_decimals(2)
                    .prefix(if de { "Stärke: " } else { "Strength: " }),
            );
            if s_resp.changed() {
                opts.ao_scale = Some(scale);
            }
        });
    }

    ui.horizontal_wrapped(|ui| {
        let ss_lbl = if de {
            "Weiche Sonne [VRAD++]"
        } else {
            "Soft Sun [VRAD++]"
        };
        crate::gui::help_tips::with_help_tip(
            ui.label(RichText::new(ss_lbl).size(10.0).color(theme::TEXT_MUTED)),
            ui,
            ss_lbl,
        );
        for &(lbl, deg) in SOFT_SUN_CHOICES {
            let active = (resolved.soft_sun_deg - deg).abs() < 0.2;
            let disp = if deg == 0.0 && de { "Karte" } else { lbl };
            if crate::gui::help_tips::with_help_tip(ui.selectable_label(active, disp), ui, ss_lbl)
                .clicked()
            {
                opts.soft_sun_deg = Some(deg);
            }
        }
    });

    let mut prop_amb = resolved.prop_ambient;
    let pa_lbl = if de {
        "Prop-Ambient-Würfel (-propambient) [VRAD++]"
    } else {
        "Prop Ambient Cubes (-propambient) [VRAD++]"
    };
    if crate::gui::help_tips::with_help_tip(ui.checkbox(&mut prop_amb, pa_lbl), ui, pa_lbl)
        .changed()
    {
        opts.prop_ambient = Some(prop_amb);
    }

    let mut world_tex = resolved.world_texture_shadows;
    let wt_lbl = if de {
        "Welt- & Translucent-Texturschatten [VRAD++]"
    } else {
        "World & Translucent Texture Shadows [VRAD++]"
    };
    if crate::gui::help_tips::with_help_tip(ui.checkbox(&mut world_tex, wt_lbl), ui, wt_lbl)
        .changed()
    {
        opts.world_texture_shadows = Some(world_tex);
        opts.translucent_shadows = Some(world_tex);
    }

    ui.horizontal_wrapped(|ui| {
        let pb_lbl = if de {
            "Prop-Bounce [VRAD++]"
        } else {
            "Prop Bounce [VRAD++]"
        };
        crate::gui::help_tips::with_help_tip(
            ui.label(RichText::new(pb_lbl).size(10.0).color(theme::TEXT_MUTED)),
            ui,
            pb_lbl,
        );
        for &(mode, lbl) in &[
            (PropIndirectMode::Modern, "Modern (0)"),
            (PropIndirectMode::Sdk2013, "SDK13 (1)"),
            (
                PropIndirectMode::OrangeBox,
                if de { "Hell (2)" } else { "Bright (2)" },
            ),
        ] {
            let r = ui.selectable_label(resolved.prop_indirect_mode == mode, lbl);
            if crate::gui::help_tips::with_help_tip(r, ui, lbl).clicked() {
                opts.prop_indirect_mode = Some(mode);
            }
        }
    });
}

/// Renders post-compile measured BSP lightmap lump size & estimated runtime pages.
pub(crate) fn draw_lightmap_telemetry_line(ui: &mut Ui, budget: &BspBudgetReport, de: bool) {
    if budget.lightmap_ldr_bytes + budget.lightmap_hdr_bytes == 0 {
        return;
    }
    let ldr_mb = budget.lightmap_ldr_bytes as f64 / (1024.0 * 1024.0);
    let hdr_mb = budget.lightmap_hdr_bytes as f64 / (1024.0 * 1024.0);
    let total_mb = budget.lightmap_total_mb();
    let pass_mb = budget.lightmap_max_pass_mb();
    let pages = budget.estimated_lightmap_pages();
    let col = if pass_mb > HIGH_LIGHTMAP_PASS_WARNING_MB * 2.0 {
        theme::ERROR_TEXT
    } else if pass_mb > HIGH_LIGHTMAP_PASS_WARNING_MB {
        theme::WARN
    } else {
        theme::SUCCESS
    };
    let text = if de {
        format!("Lightmaps: {total_mb:.1} MB (LDR {ldr_mb:.1} + HDR {hdr_mb:.1}, ~{pages} Seiten)")
    } else {
        format!("Lightmaps: {total_mb:.1} MB (LDR {ldr_mb:.1} + HDR {hdr_mb:.1}, ~{pages} pages)")
    };
    ui.label(RichText::new(text).size(10.0).monospace().color(col));
}

fn cached_lightmap_estimate(
    state: &mut EditorUiState,
    session: &Session,
    preset: LightmapQualityPreset,
) -> LightmapBudgetEstimate {
    let rev = session.revision();
    if let Some((cached_rev, cached_preset, ref est)) = state.compile_lightmap_budget_cache
        && cached_rev == rev
        && cached_preset == preset
    {
        return est.clone();
    }
    let est = estimate_map_lightmap_budget(session.map(), preset);
    state.compile_lightmap_budget_cache = Some((rev, preset, est.clone()));
    est
}

fn draw_budget_estimate_line(
    ui: &mut Ui,
    profile: NativeCompileProfile,
    preset: LightmapQualityPreset,
    est: &LightmapBudgetEstimate,
    de: bool,
) {
    let (grade_lbl, col) = match est.grade {
        LightmapBudgetGrade::Optimal => {
            (if de { "FPS-sicher" } else { "FPS-safe" }, theme::SUCCESS)
        }
        LightmapBudgetGrade::Moderate => (if de { "Mittel" } else { "Moderate" }, theme::WARN),
        LightmapBudgetGrade::Heavy => (
            if de {
                "Schwer (FPS/FastDL!)"
            } else {
                "Heavy (FPS/FastDL!)"
            },
            theme::ERROR_TEXT,
        ),
    };
    let (mb, mode_tag) = if profile == NativeCompileProfile::FinalLdrHdr {
        (est.estimated_ldr_hdr_mb, "LDR+HDR")
    } else {
        (est.estimated_pass_mb, "LDR")
    };
    let line = if de {
        format!(
            "~{mb:.1} MB {mode_tag} (~{} Seiten · {} Fl.) · {grade_lbl}",
            est.estimated_pages, est.lightmapped_faces
        )
    } else {
        format!(
            "~{mb:.1} MB {mode_tag} (~{} pages · {} faces) · {grade_lbl}",
            est.estimated_pages, est.lightmapped_faces
        )
    };
    ui.label(RichText::new(line).size(10.0).monospace().color(col))
        .on_hover_text(lightmap_preset_hint(preset, de));
    if est.faces_over_limit > 0 {
        let warn = if de {
            format!(
                "! {} Fläche(n) über Luxel-Limit — wähle 64p Perf/AAA-Budget/Scharf",
                est.faces_over_limit
            )
        } else {
            format!(
                "! {} face(s) over luxel limit — pick 64p Perf/AAA Budget/Crisp",
                est.faces_over_limit
            )
        };
        ui.label(RichText::new(warn).size(10.0).color(theme::WARN));
    }
}

fn lighting_preset_hint(
    resolved: ResolvedLightingOptions,
    is_vbsp_only: bool,
    tools_is_pp: Option<bool>,
    de: bool,
) -> String {
    if is_vbsp_only {
        return if de {
            "Nur VBSP überspringt VRAD-Beleuchtung.".to_owned()
        } else {
            "VBSP Only skips VRAD lighting.".to_owned()
        };
    }
    if tools_is_pp == Some(false) {
        let skipped = resolved.skipped_plusplus_features(false);
        if !skipped.is_empty() {
            return if de {
                format!(
                    "Stock-VRAD aktiv: nutzt -final/Prop-Licht, überspringt {}. Für AO/Weiche Sonne Tools++ installieren.",
                    skipped.join(", ")
                )
            } else {
                format!(
                    "Stock VRAD active: runs -final/prop light, skips {}. Install Tools++ for AO & soft sun.",
                    skipped.join(", ")
                )
            };
        }
    }
    match (resolved.preset, de) {
        (LightingQualityPreset::Draft, true) => {
            "Schnell-Licht für schnelle Tests (ohne -final/AO/Prop-Polys).".to_owned()
        }
        (LightingQualityPreset::Draft, false) => {
            "Quick iteration bake (skips -final, AO, and static prop polys).".to_owned()
        }
        (LightingQualityPreset::Standard, true) => {
            "0 FPS-Kosten · -final + Prop-Vertexlicht/Polys + dezente AO (0.35).".to_owned()
        }
        (LightingQualityPreset::Standard, false) => {
            "0 FPS cost · -final + prop vertex light/polys + subtle AO (0.35).".to_owned()
        }
        (LightingQualityPreset::AaaBaked, true) => {
            "0 FPS-Kosten · -final + Gebackene AO + Weiche Sonne + Prop-Ambient & TexShadows."
                .to_owned()
        }
        (LightingQualityPreset::AaaBaked, false) => {
            "0 FPS cost · -final + Baked AO + Soft Sun + Prop Ambient & TexShadows.".to_owned()
        }
        (LightingQualityPreset::UltraCinematic, true) => {
            "0 FPS-Kosten · Max. Ray-Samples (16x Sky / 128 AO), tiefere AO & längere Bake-Zeit."
                .to_owned()
        }
        (LightingQualityPreset::UltraCinematic, false) => {
            "0 FPS cost · Max ray samples (16x sky / 128 AO), deeper AO & longer offline bake."
                .to_owned()
        }
    }
}

fn lightmap_preset_hint(preset: LightmapQualityPreset, de: bool) -> &'static str {
    match (preset, de) {
        (LightmapQualityPreset::KeepManual, true) => {
            "Behält alle manuell gesetzten lightmap_scale-Werte der Karte bei."
        }
        (LightmapQualityPreset::KeepManual, false) => {
            "Preserves every face's manually authored lightmap_scale."
        }
        (LightmapQualityPreset::Performance64p, true) => {
            "Non-destruktiv: 16 HU Spielbereich · 32 HU Gelände/Großwände · 64 HU Dächer (<=126)."
        }
        (LightmapQualityPreset::Performance64p, false) => {
            "Non-destructive: 16 HU playable · 32 HU terrain/large walls · 64 HU roofs (<=126)."
        }
        (LightmapQualityPreset::AaaBalanced, true) => {
            "Empfohlen: 8 HU Innenräume/Deckung · 16 HU Standard · 32 HU Gelände · 64 HU Dächer."
        }
        (LightmapQualityPreset::AaaBalanced, false) => {
            "Recommended: 8 HU interiors/cover · 16 HU standard · 32 HU terrain · 64 HU roofs."
        }
        (LightmapQualityPreset::CrispHero, true) => {
            "Showcase: 4 HU Hero-Trim · 8 HU Innenräume · 16 HU Gelände/Wände · 64 HU Dächer."
        }
        (LightmapQualityPreset::CrispHero, false) => {
            "Showcase: 4 HU hero trim · 8 HU interiors · 16 HU terrain/walls · 64 HU roofs."
        }
    }
}
