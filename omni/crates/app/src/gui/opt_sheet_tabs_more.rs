//! Culling (`func_occluder`, `func_areaportalwindow`, raycast fades, unseen faces, material
//! batching) and Terrain/Water/Physics/Lightmap tabs for [`crate::gui::opt_sheet`].

use egui::Ui;
use omni_session::{LightmapQualityPreset, MapOptimizationAudit};

use crate::gui::chrome::UiAction;
use crate::gui::landscape_sheet::caption;
use crate::gui::opt_sheet_tabs::{drag_u32, drag_usize};
use crate::gui::release_sheet::{drag_f64_field, telemetry_pill};
use crate::gui::studio_opt_state::{StudioOptState, UiActionOpt};
use crate::gui::tactics_sym_widgets::{checkbox, chip_row};
use crate::gui::theme;
use crate::gui::world_63b_sheet::action_btn;

pub(crate) fn draw_culling_tab(
    ui: &mut Ui,
    st: &mut StudioOptState,
    audit: &MapOptimizationAudit,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let bw = ((cw - 6.0) * 0.5).floor().max(115.0);
    let rw = (cw - 6.0 - bw).max(bw);

    caption(ui, "FUNC_OCCLUDER");
    let occ_txt = format!(
        "Occluder: {}  ·  {}: {}",
        audit.occluder_count,
        t("Fehlerhafte Kanten", "Bad edges"),
        audit.bad_occluder_edge_ids.len()
    );
    let bad_occ = !audit.bad_occluder_edge_ids.is_empty();
    telemetry_pill(
        ui,
        cw,
        &occ_txt,
        if bad_occ {
            theme::WARN_TEXT
        } else {
            theme::TEXT
        },
        if bad_occ {
            theme::WARN_BG
        } else {
            theme::SURFACE_INPUT
        },
        if bad_occ {
            theme::WARN_BORDER
        } else {
            theme::BORDER_INPUT
        },
    );
    drag_usize(
        ui,
        cw,
        t("Max. Auto-Occluder", "Max Auto Occluders"),
        &mut st.max_auto_occluders,
        1..=12,
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if action_btn(
            ui,
            bw,
            t("Auswahl -> Occluder", "Selection -> Occluder"),
            true,
            false,
        )
        .clicked()
        {
            actions.push(UiAction::ActionOpt(UiActionOpt::EmbedOccluderSelected));
        }
        if action_btn(ui, rw, t("Auto-Wände", "Auto Major Walls"), true, false).clicked() {
            actions.push(UiAction::ActionOpt(UiActionOpt::AutoEmbedWallOccluders));
        }
    });
    if action_btn(
        ui,
        cw,
        t(
            "Occluder-Kanten auf NODRAW reparieren",
            "Fix Occluder Edge Faces to NODRAW",
        ),
        true,
        bad_occ,
    )
    .clicked()
    {
        actions.push(UiAction::ActionOpt(UiActionOpt::FixOccluderEdges));
    }

    ui.add_space(4.0);
    caption(ui, "FUNC_AREAPORTALWINDOW");
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        drag_u32(
            ui,
            bw,
            "FadeStart HU",
            &mut st.areaportal_fade_start,
            256..=6_000,
        );
        drag_u32(
            ui,
            rw,
            "FadeEnd HU",
            &mut st.areaportal_fade_end,
            512..=8_192,
        );
    });
    if action_btn(
        ui,
        cw,
        t(
            "Auswahl -> AreaportalWindow + Fade-Brush",
            "Selection -> AreaportalWindow + Fade Brush",
        ),
        true,
        false,
    )
    .clicked()
    {
        actions.push(UiAction::ActionOpt(UiActionOpt::ConvertToAreaportalWindow));
    }

    ui.add_space(4.0);
    caption(
        ui,
        t(
            "RAYCAST PROP-FADES & VERDECKTE FLÄCHEN",
            "RAYCAST PROP FADES & UNSEEN FACES",
        ),
    );
    let cf_txt = format!(
        "{}: {}  ·  {}: {}",
        t("Prop-Fades straffbar", "Props tightenable"),
        audit.tightenable_prop_fades,
        t("Verdeckte Flächen", "Unseen faces"),
        audit.unseen_face_count
    );
    telemetry_pill(
        ui,
        cw,
        &cf_txt,
        theme::TEXT,
        theme::SURFACE_INPUT,
        theme::BORDER_INPUT,
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        if action_btn(
            ui,
            bw,
            t("Prop-Fades (Raycast)", "Prop Fades (Raycast)"),
            true,
            false,
        )
        .clicked()
        {
            actions.push(UiAction::ActionOpt(UiActionOpt::TightenPropFadesRaycast));
        }
        if action_btn(
            ui,
            rw,
            t("Flächen -> NODRAW", "Unseen -> NODRAW"),
            true,
            false,
        )
        .clicked()
        {
            actions.push(UiAction::ActionOpt(UiActionOpt::StripUnseenFacesNodraw));
        }
    });

    ui.add_space(4.0);
    caption(
        ui,
        t("MATERIAL- & PROP-BATCHING", "MATERIAL & PROP BATCHING"),
    );
    let mb_txt = format!(
        "{}: {} ({} {})  ·  Props: {} ({} {})",
        t("Materialien", "Materials"),
        audit.material_batch.unique_brush_materials,
        audit.rare_material_count,
        t("selten", "rare"),
        audit.material_batch.unique_prop_models,
        audit.rare_prop_model_count,
        t("selten", "rare"),
    );
    telemetry_pill(
        ui,
        cw,
        &mb_txt,
        theme::TEXT,
        theme::SURFACE_INPUT,
        theme::BORDER_INPUT,
    );
    drag_usize(
        ui,
        cw,
        t("Selten-Schwelle (<= Flächen)", "Rare Threshold (<= Faces)"),
        &mut st.rare_mat_max_uses,
        1..=6,
    );
    if action_btn(
        ui,
        cw,
        t("Seltene Materialien bündeln", "Consolidate Rare Materials"),
        true,
        false,
    )
    .clicked()
    {
        actions.push(UiAction::ActionOpt(UiActionOpt::ConsolidateRareMaterials));
    }
}

pub(crate) fn draw_terrain_physics_tab(
    ui: &mut Ui,
    st: &mut StudioOptState,
    audit: &MapOptimizationAudit,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    caption(ui, t("WASSER-OPTIMIERUNG", "WATER OPTIMIZATION"));
    let w_txt = format!(
        "{}: {} ({:.0}% {})  ·  {}: {}",
        t("Kürzbar", "Trimmable"),
        audit.trimmable_water_ids.len(),
        audit.buried_water_pct,
        t("unter Terrain", "under terrain"),
        t("Wasser-Höhen", "Water heights"),
        audit.distinct_water_heights
    );
    let multi_w = audit.distinct_water_heights > 1;
    telemetry_pill(
        ui,
        cw,
        &w_txt,
        if multi_w {
            theme::WARN_TEXT
        } else {
            theme::TEXT
        },
        if multi_w {
            theme::WARN_BG
        } else {
            theme::SURFACE_INPUT
        },
        if multi_w {
            theme::WARN_BORDER
        } else {
            theme::BORDER_INPUT
        },
    );
    drag_f64_field(
        ui,
        cw,
        t("Ufer-Rand (HU)", "Shore Margin (HU)"),
        &mut st.shore_margin_hu,
        64.0..=1024.0,
        32.0,
    );
    if action_btn(
        ui,
        cw,
        t(
            "Vergrabenes Wasser trimmen + water_lod_control",
            "Trim Buried Water + water_lod_control",
        ),
        true,
        false,
    )
    .clicked()
    {
        actions.push(UiAction::ActionOpt(UiActionOpt::TrimBuriedWater));
    }

    ui.add_space(4.0);
    caption(
        ui,
        t(
            "ADAPTIVES DISPLACEMENT-LOD (P3 -> P2)",
            "ADAPTIVE DISPLACEMENT LOD (P3 -> P2)",
        ),
    );
    let d_txt = format!(
        "Power-3 -> Power-2: {} (~{} Tris)  ·  {}: {}",
        audit.reducible_power3_tiles,
        audit.triangles_saved_est,
        t("Außen-Kollision", "Outer coll"),
        audit.outer_disp_coll_strippable
    );
    telemetry_pill(
        ui,
        cw,
        &d_txt,
        theme::TEXT,
        theme::SURFACE_INPUT,
        theme::BORDER_INPUT,
    );
    drag_f64_field(
        ui,
        cw,
        t("Flachheits-Toleranz (HU)", "Flatness Tolerance (HU)"),
        &mut st.disp_flatness_tol_hu,
        1.0..=32.0,
        1.0,
    );
    checkbox(
        ui,
        &mut st.strip_outer_hull_coll,
        t(
            "Außen-Hügel Hull-Kollision strippen",
            "Strip Outer Hill Hull Collision",
        ),
    );
    if action_btn(
        ui,
        cw,
        t(
            "Displacement-LOD + Naht-Stitch anwenden",
            "Apply Displacement LOD + Seam Stitch",
        ),
        true,
        false,
    )
    .clicked()
    {
        actions.push(UiAction::ActionOpt(UiActionOpt::AdaptiveDisplacementLod));
    }

    ui.add_space(4.0);
    caption(
        ui,
        t(
            "PROP-PHYSIK-DIÄT (SOLID = 0)",
            "PROP PHYSICS DIET (SOLID = 0)",
        ),
    );
    let p_txt = format!(
        "{}: {} {}",
        t("Kandidaten", "Candidates"),
        audit.solid_diet_props,
        t("Außen-/Skybox-/Busch-Props", "outer/skybox/bush props")
    );
    telemetry_pill(
        ui,
        cw,
        &p_txt,
        theme::TEXT,
        theme::SURFACE_INPUT,
        theme::BORDER_INPUT,
    );
    if action_btn(
        ui,
        cw,
        t("Prop-Physik-Diät anwenden", "Apply Prop Physics Diet"),
        true,
        false,
    )
    .clicked()
    {
        actions.push(UiAction::ActionOpt(UiActionOpt::PropPhysicsDiet));
    }

    ui.add_space(4.0);
    caption(ui, "LIGHTMAP-BUDGET");
    let lm_txt = format!(
        "Lightmaps: {:.2} MiB ({} {})",
        audit.lightmap_budget.estimated_ldr_hdr_mb,
        audit.lightmap_budget.estimated_pages,
        t("Seiten", "pages")
    );
    telemetry_pill(
        ui,
        cw,
        &lm_txt,
        theme::TEXT,
        theme::SURFACE_INPUT,
        theme::BORDER_INPUT,
    );
    let presets = [
        (LightmapQualityPreset::Performance64p, "64p"),
        (
            LightmapQualityPreset::AaaBalanced,
            t("Ausgewogen", "Balanced"),
        ),
        (LightmapQualityPreset::CrispHero, t("Scharf", "Sharp")),
    ];
    let _ = chip_row(
        ui,
        cw,
        24.0,
        &presets,
        &mut st.lightmap_preset,
        Some(theme::ACCENT),
    );
    if action_btn(
        ui,
        cw,
        t("Lightmap-Preset anwenden", "Apply Lightmap Preset"),
        true,
        false,
    )
    .clicked()
    {
        actions.push(UiAction::ActionOpt(UiActionOpt::ApplyLightmapPreset(
            st.lightmap_preset,
        )));
    }
}
