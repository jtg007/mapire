//! Tab 2 (`Smart Rebase`) for [`crate::gui::rescue_73_sheet`]. Tab 1 lives in
//! [`crate::gui::rescue_73_map_tab`], tab 3 in [`crate::gui::rescue_73_nav_tab`]. Zero modal popups, zero banned glyphs.

use egui::{DragValue, RichText, Ui};
use omni_session::{RebasePlan, Session, map_full_bounds, preview_smart_rebase};

use crate::gui::chrome::UiAction;
use crate::gui::landscape_sheet::caption;
use crate::gui::release_sheet::{drag_f64_field, telemetry_pill};
use crate::gui::studio_73_state::{
    DEFAULT_REBASE_LIMIT_HU, RebaseModeChoice, Rescue73State, UiAction73,
};
use crate::gui::tactics_sym_widgets::{checkbox, chip_row, pill_box};
use crate::gui::theme;
use crate::gui::world_63b_sheet::action_btn;

#[derive(Clone, PartialEq, Eq)]
struct RebasePreviewKey {
    doc_gen: u64,
    rev: u64,
    mode: RebaseModeChoice,
    snap_16: bool,
    keep_z: bool,
    limit_bits: u64,
    delta_bits: [u64; 3],
}

pub(crate) fn draw_smart_rebase_tab(
    ui: &mut Ui,
    st: &mut Rescue73State,
    session: &Session,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let busy = st.is_busy();

    caption(ui, t("KARTENGRENZEN (HU)", "MAP BOUNDS (HU)"));
    match map_full_bounds(session.map()) {
        Some((mn, mx)) => {
            let max_abs = mn
                .into_iter()
                .chain(mx)
                .map(f64::abs)
                .fold(0.0_f64, f64::max);
            let over_limit = max_abs > DEFAULT_REBASE_LIMIT_HU;
            let (bg, br, fg) = if over_limit {
                (theme::WARN_BG, theme::WARN_BORDER, theme::WARN_TEXT)
            } else {
                (theme::SURFACE_INPUT, theme::BORDER_INPUT, theme::TEXT)
            };
            let txt = format!(
                "min ({:.0}, {:.0}, {:.0}) .. max ({:.0}, {:.0}, {:.0})",
                mn[0], mn[1], mn[2], mx[0], mx[1], mx[2]
            );
            telemetry_pill(ui, cw, &txt, fg, bg, br);
            if over_limit {
                telemetry_pill(
                    ui,
                    cw,
                    &format!(
                        "{}: {:.0} > {:.0} HU",
                        t("Limit überschritten", "Exceeds safe limit"),
                        max_abs,
                        DEFAULT_REBASE_LIMIT_HU
                    ),
                    theme::WARN_TEXT,
                    theme::WARN_BG,
                    theme::WARN_BORDER,
                );
            }
        }
        None => telemetry_pill(
            ui,
            cw,
            t("Keine Geometrie vorhanden", "No geometry present"),
            theme::TEXT_MUTED,
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
        ),
    }

    caption(ui, t("REBASE-MODUS", "REBASE MODE"));
    let modes = [
        (
            RebaseModeChoice::CenterToOrigin,
            t("Zur Mitte (0,0)", "To Center (0,0)"),
        ),
        (RebaseModeChoice::NormalizeToLimit, "In Limit (16352)"),
        (RebaseModeChoice::ManualDelta, t("Manuell", "Manual")),
    ];
    let _ = chip_row(
        ui,
        cw,
        24.0,
        &modes,
        &mut st.rebase_mode,
        Some(theme::ACCENT),
    );

    let half = ((cw - 8.0) * 0.5).max(110.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        checkbox(ui, &mut st.rebase_snap_16, t("16 HU Raster", "16 HU Grid"));
        if st.rebase_mode == RebaseModeChoice::CenterToOrigin {
            checkbox(ui, &mut st.rebase_keep_z, t("Z beibehalten", "Keep Z"));
        }
    });
    if st.rebase_mode == RebaseModeChoice::NormalizeToLimit {
        drag_f64_field(
            ui,
            cw,
            t("Limit HU", "Limit HU"),
            &mut st.rebase_limit_hu,
            1024.0..=16384.0,
            64.0,
        );
    }
    if st.rebase_mode == RebaseModeChoice::ManualDelta {
        let third = ((cw - 12.0) / 3.0).max(76.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            for (idx, lbl) in [(0, "dX"), (1, "dY"), (2, "dZ")] {
                ui.vertical(|ui| {
                    ui.set_width(third);
                    let l = ui.label(RichText::new(lbl).size(9.5).color(theme::TEXT_MUTED));
                    ui.add(
                        DragValue::new(&mut st.rebase_manual_delta[idx])
                            .range(-32768.0..=32768.0)
                            .speed(16.0)
                            .max_decimals(1),
                    )
                    .labelled_by(l.id);
                });
            }
        });
    }

    caption(ui, t("VORSCHAU (DRY-RUN)", "PREVIEW (DRY-RUN)"));
    let preview = cached_rebase_preview(ui.ctx(), session, st);
    let can_apply = match &preview {
        Ok(plan) => {
            let [dx, dy, dz] = plan.delta_hu;
            let mag = dx.abs() + dy.abs() + dz.abs();
            pill_box(ui, cw, theme::SURFACE_INPUT, theme::BORDER_INPUT, 4, |ui| {
                ui.label(
                    RichText::new(format!("Delta: ({dx:.0}, {dy:.0}, {dz:.0}) HU"))
                        .monospace()
                        .size(10.0)
                        .color(theme::TEXT_TITLE),
                );
                ui.label(
                    RichText::new(format!(
                        "Solids: {} | Disp: {} | Ent: {}",
                        plan.blocks_shifted, plan.displacements_shifted, plan.entities_shifted
                    ))
                    .size(9.5)
                    .color(theme::TEXT_MUTED),
                );
                ui.label(
                    RichText::new(format!(
                        "Overlays: {} | Cordons: {} | Cam: {}",
                        plan.overlays_shifted, plan.cordons_shifted, plan.vmf_cameras_shifted
                    ))
                    .size(9.5)
                    .color(theme::TEXT_MUTED),
                );
            });
            !busy && mag > 1e-9
        }
        Err(err) => {
            telemetry_pill(
                ui,
                cw,
                err,
                theme::WARN_TEXT,
                theme::WARN_BG,
                theme::WARN_BORDER,
            );
            false
        }
    };
    let _ = half;
    if action_btn(
        ui,
        cw,
        t("Smart Rebase ausführen", "Run Smart Rebase"),
        can_apply,
        true,
    )
    .clicked()
    {
        actions.push(UiAction::Action73(UiAction73::ApplySmartRebase));
    }
}

fn cached_rebase_preview(
    ctx: &egui::Context,
    session: &Session,
    st: &Rescue73State,
) -> Result<RebasePlan, String> {
    let key = RebasePreviewKey {
        doc_gen: st.doc_generation,
        rev: session.revision(),
        mode: st.rebase_mode,
        snap_16: st.rebase_snap_16,
        keep_z: st.rebase_keep_z,
        limit_bits: st.rebase_limit_hu.to_bits(),
        delta_bits: st.rebase_manual_delta.map(f64::to_bits),
    };
    let cache_id = egui::Id::unique("omni_73_rebase_preview_cache");
    if let Some((cached_key, cached_res)) =
        ctx.data_mut(|d| d.get_temp::<(RebasePreviewKey, Result<RebasePlan, String>)>(cache_id))
        && cached_key == key
    {
        return cached_res;
    }
    let res = preview_smart_rebase(session.map(), st.rebase_target_mode());
    ctx.data_mut(|d| d.insert_temp(cache_id, (key, res.clone())));
    res
}
