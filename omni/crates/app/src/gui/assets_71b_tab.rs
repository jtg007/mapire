//! Tab 4 (`Bake & Scale`) inside [`crate::gui::assets_71a_sheet`]: Propper++ Brush ->
//! `prop_static` bake/unbake and True-Scale `.mdl`+`.phy` rebake (Stock VPK & Custom, Paket 7.1b).
//! Zero modal popups, zero banned glyphs, 100% AccessKit labels, fits `1280x720` in DE and EN.

use egui::{Align, DragValue, Layout, RichText, Ui};
use omni_session::{
    Entity, MPREFAB_ID_KEY, PROP_SCALE_MAX, PROP_SCALE_MIN, PROP_SCALE_STEP,
    PROPPER_BRUSH_COUNT_KEY, PROPPER_ID_KEY, PROPPER_MODEL_ROOT_POSIX, PropperCollisionMode,
    SCALE_FACTOR_KEY, SCALE_SOURCE_MODEL_KEY, SCALED_MODEL_ROOT_POSIX, ScaleBakeOriginKind,
    Session, collect_scaled_prop_candidates, is_identity_prop_scale, parse_entity_pending_scale,
    quantize_prop_scale,
};

use crate::gui::assets_71a_sheet::sanitize_slug_preview;
use crate::gui::assets_71a_sheet_pbr::count_selected_blocks;
use crate::gui::chrome::UiAction;
use crate::gui::landscape_sheet::{caption, chip};
use crate::gui::release_sheet::{labeled_text_input, telemetry_pill};
use crate::gui::studio_71a_state::{Assets71aState, Assets71aWorkerStatus, UiAction71a};
use crate::gui::tactics_sym_widgets::{chip_row, pill_box};
use crate::gui::theme;
use crate::gui::world_63b_sheet::action_btn;

const SCALE_PRESETS: &[(f64, &str)] = &[
    (0.50, "0.50"),
    (0.75, "0.75"),
    (1.00, "1.00"),
    (1.25, "1.25"),
    (1.50, "1.50"),
    (2.00, "2.00"),
];
const SURFACE_PROPS: &[(u8, &str)] = &[(0, "concrete"), (1, "metal"), (2, "wood"), (3, "rock")];

/// Read-only snapshot of the currently selected `prop_static` for the True-Scale card.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SelectedScalePropUi {
    pub entity_id: String,
    pub canonical_model: String,
    pub current_model: String,
    pub current_scale: f64,
    pub is_baked: bool,
    pub origin_kind: ScaleBakeOriginKind,
}

/// Pure read-only session snapshot consumed by [`draw_bake_scale_tab`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct BakeScaleTabView {
    pub selected_blocks_count: usize,
    pub selected_propper: Option<(String, String, usize)>,
    pub selected_scale_prop: Option<SelectedScalePropUi>,
    pub pending_scaled_count: usize,
}

impl BakeScaleTabView {
    /// Reads selection and pending True-Scale candidates without any disk or StudioMDL I/O.
    pub(crate) fn from_session(session: &Session) -> Self {
        Self {
            selected_blocks_count: count_selected_blocks(session),
            selected_propper: selected_propper_info(session),
            selected_scale_prop: selected_scale_prop_info(session),
            pending_scaled_count: collect_scaled_prop_candidates(session.map()).len(),
        }
    }
}

/// Renders Tab 4 (`Bake & Scale`) inside the vertical `ScrollArea` of the Assets floating sheet.
pub(crate) fn draw_bake_scale_tab(
    ui: &mut Ui,
    st: &mut Assets71aState,
    view: &BakeScaleTabView,
    cw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let busy = matches!(st.status, Assets71aWorkerStatus::Running { .. });
    draw_propper_card(ui, st, view, cw, de, busy, actions);
    ui.add_space(6.0);
    draw_true_scale_card(ui, st, view, cw, de, busy, actions);
}

fn draw_propper_card(
    ui: &mut Ui,
    st: &mut Assets71aState,
    view: &BakeScaleTabView,
    cw: f32,
    de: bool,
    busy: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let cap = t(
        "PROPPER++: BRUSHES -> PROP_STATIC (0 EDICTS, EDITIERBAR)",
        "PROPPER++: BRUSHES -> PROP_STATIC (0 EDICTS, EDITABLE)",
    );
    caption(ui, cap);
    let (inp, brd, card) = (
        theme::SURFACE_INPUT,
        theme::BORDER_INPUT,
        theme::SURFACE_CARD,
    );
    pill_box(ui, cw, inp, brd, 6, |ui| {
        let iw = (cw - 18.0).max(160.0);
        ui.spacing_mut().item_spacing.y = 4.0;
        let name_lbl = t("Modell-Name (Slug)", "Model Name (Slug)");
        labeled_text_input(ui, iw, name_lbl, &mut st.propper_name);
        let slug = sanitize_slug_preview(&st.propper_name);
        let preview = st
            .last_propper_model
            .clone()
            .unwrap_or_else(|| format!("{PROPPER_MODEL_ROOT_POSIX}/{slug}_xxxxxx/..."));
        telemetry_pill(ui, iw, &preview, theme::TEXT_MUTED, card, theme::BORDER);

        let mut sp = SURFACE_PROPS
            .iter()
            .find(|(_, s)| *s == st.propper_surfaceprop)
            .map_or(0u8, |(k, _)| *k);
        if chip_row(ui, iw, 22.0, SURFACE_PROPS, &mut sp, Some(theme::ACCENT)) {
            st.propper_surfaceprop = SURFACE_PROPS[sp as usize].1.to_owned();
        }
        let col_modes = [
            (
                PropperCollisionMode::PerBrushConvexHulls,
                t("1:1 Hüllen", "1:1 Hulls"),
            ),
            (PropperCollisionMode::AutoConvex, "Auto-Convex"),
            (PropperCollisionMode::Nonsolid, "Nonsolid"),
        ];
        let _ = chip_row(
            ui,
            iw,
            23.0,
            &col_modes,
            &mut st.propper_collision_mode,
            Some(theme::ACCENT),
        );

        let n = view.selected_blocks_count;
        let bake_lbl = if de {
            format!("Brushes backen ({n})")
        } else {
            format!("Bake Brushes ({n})")
        };
        if action_btn(ui, iw, &bake_lbl, n > 0 && !busy, true).clicked() {
            actions.push(UiAction::Action71a(UiAction71a::BakeSelectedBrushesToProp));
        }

        if let Some((ref eid, ref pid, cnt)) = view.selected_propper {
            let info = if de {
                format!("Aktiv: {pid} ({eid}) | {cnt} Brushes")
            } else {
                format!("Active: {pid} ({eid}) | {cnt} brushes")
            };
            let (fg, bg, br) = (
                theme::SUCCESS_TEXT,
                theme::SUCCESS_BG,
                theme::SUCCESS_BORDER,
            );
            telemetry_pill(ui, iw, &info, fg, bg, br);
        } else {
            let msg = t(
                "Kein Propper++ prop_static gewählt.",
                "No Propper++ prop_static selected.",
            );
            ui.label(RichText::new(msg).size(9.5).color(theme::TEXT_MUTED));
        }
        let unbake_lbl = t("In Brushes zurückwandeln", "Unbake to Brushes");
        if action_btn(
            ui,
            iw,
            unbake_lbl,
            view.selected_propper.is_some() && !busy,
            false,
        )
        .clicked()
        {
            actions.push(UiAction::Action71a(
                UiAction71a::UnbakeSelectedPropToBrushes,
            ));
        }
    });
}

fn draw_true_scale_card(
    ui: &mut Ui,
    st: &mut Assets71aState,
    view: &BakeScaleTabView,
    cw: f32,
    de: bool,
    busy: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    caption(ui, "TRUE-SCALE .MDL + .PHY REBAKE (STOCK VPK & CUSTOM)");
    pill_box(ui, cw, theme::SURFACE_INPUT, theme::BORDER_INPUT, 6, |ui| {
        let iw = (cw - 18.0).max(160.0);
        ui.spacing_mut().item_spacing.y = 4.0;
        draw_selected_scale_prop_info(ui, view.selected_scale_prop.as_ref(), iw, de);
        draw_scale_controls(ui, st, iw, de);

        let can_bake_sel =
            view.selected_scale_prop.is_some() && !is_identity_prop_scale(st.scale_target) && !busy;
        let can_reset = view
            .selected_scale_prop
            .as_ref()
            .is_some_and(|p| p.is_baked || !is_identity_prop_scale(p.current_scale))
            && !busy;
        let bw = ((iw - 6.0) * 0.62).floor().max(110.0);
        let rw = (iw - 6.0 - bw).max(86.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            let lbl = t("Auswahl 1:1 backen", "Bake Selection 1:1");
            if action_btn(ui, bw, lbl, can_bake_sel, true).clicked() {
                actions.push(UiAction::Action71a(UiAction71a::BakeSelectedPropTrueScale));
            }
            if action_btn(ui, rw, "1:1 Reset", can_reset, false).clicked() {
                actions.push(UiAction::Action71a(UiAction71a::ResetSelectedPropScale));
            }
        });

        if let Some(ref model) = st.last_scaled_model {
            telemetry_pill(
                ui,
                iw,
                model,
                theme::TEXT_MUTED,
                theme::SURFACE_CARD,
                theme::BORDER,
            );
        }
        let pending = view.pending_scaled_count;
        let (pfg, pbg, pbr) = if pending > 0 {
            (theme::WARN_TEXT, theme::WARN_BG, theme::WARN_BORDER)
        } else {
            (
                theme::SUCCESS_TEXT,
                theme::SUCCESS_BG,
                theme::SUCCESS_BORDER,
            )
        };
        let batch_info = if de {
            format!("Ungebackene skalierte prop_static in Map: {pending}")
        } else {
            format!("Unbaked scaled prop_static in map: {pending}")
        };
        telemetry_pill(ui, iw, &batch_info, pfg, pbg, pbr);
        let all_lbl = t("Alle skalierten Props backen", "Bake All Scaled Props");
        if action_btn(ui, iw, all_lbl, pending > 0 && !busy, false).clicked() {
            actions.push(UiAction::Action71a(UiAction71a::BakeAllScaledProps));
        }
    });
}

fn draw_scale_controls(ui: &mut Ui, st: &mut Assets71aState, iw: f32, de: bool) {
    let txt = if de {
        "Ziel-Scale (0.05 Raster)"
    } else {
        "Target Scale (0.05 grid)"
    };
    ui.horizontal(|ui| {
        ui.set_width(iw);
        let lbl = ui.label(RichText::new(txt).size(10.0).color(theme::TEXT_MUTED));
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            let dv = DragValue::new(&mut st.scale_target)
                .range(PROP_SCALE_MIN..=PROP_SCALE_MAX)
                .speed(PROP_SCALE_STEP)
                .max_decimals(2);
            let resp = ui.add(dv).labelled_by(lbl.id);
            if (resp.drag_stopped() || resp.lost_focus())
                && let Ok(q) = quantize_prop_scale(st.scale_target)
            {
                st.scale_target = q;
            }
        });
    });
    let (gap, n) = (3.0_f32, SCALE_PRESETS.len());
    let chip_w = ((iw - gap * (n - 1) as f32) / n as f32).floor().max(40.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (i, &(val, label)) in SCALE_PRESETS.iter().enumerate() {
            let wi = if i + 1 == n {
                (iw - (chip_w + gap) * i as f32).max(chip_w)
            } else {
                chip_w
            };
            let active = (st.scale_target - val).abs() < 1e-4;
            if chip(ui, wi, 22.0, label, active, Some(theme::ACCENT)).clicked() {
                st.scale_target = val;
            }
        }
    });
}

fn draw_selected_scale_prop_info(
    ui: &mut Ui,
    sel: Option<&SelectedScalePropUi>,
    iw: f32,
    de: bool,
) {
    let t = |d, e| if de { d } else { e };
    let Some(p) = sel else {
        let msg = t(
            "Kein prop_static mit .mdl gewählt.",
            "No prop_static with .mdl selected.",
        );
        let (mc, sc, bc) = (theme::TEXT_MUTED, theme::SURFACE_CARD, theme::BORDER);
        return telemetry_pill(ui, iw, msg, mc, sc, bc);
    };
    let origin = match p.origin_kind {
        ScaleBakeOriginKind::StockVpkProp => "Stock VPK",
        ScaleBakeOriginKind::CustomMprefab => "Custom",
    };
    let state_tag = if p.is_baked {
        t("Gebacken", "Baked")
    } else if !is_identity_prop_scale(p.current_scale) {
        t("Offen", "Pending")
    } else {
        "1:1"
    };
    let (bg, br, fg) = if !p.is_baked && !is_identity_prop_scale(p.current_scale) {
        (theme::WARN_BG, theme::WARN_BORDER, theme::WARN_TEXT)
    } else if p.is_baked {
        (
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
            theme::SUCCESS_TEXT,
        )
    } else {
        (theme::SURFACE_CARD, theme::BORDER, theme::TEXT)
    };
    pill_box(ui, iw, bg, br, 4, |ui| {
        let hdr = format!(
            "{} | {origin} | {:.2}x | {state_tag}",
            p.entity_id, p.current_scale
        );
        ui.label(RichText::new(hdr).size(10.0).color(fg).strong());
        let canon = RichText::new(&p.canonical_model)
            .monospace()
            .size(9.5)
            .color(fg);
        ui.add(egui::Label::new(canon).wrap());
        if p.current_model != p.canonical_model {
            let cur = RichText::new(format!("-> {}", p.current_model))
                .monospace()
                .size(9.0)
                .color(theme::TEXT_MUTED);
            ui.add(egui::Label::new(cur).wrap());
        }
    });
}

fn selected_static_matching<T>(
    session: &Session,
    mut f: impl FnMut(&Entity) -> Option<T>,
) -> Option<T> {
    let map = session.map();
    session.selection().iter().find_map(|sel| {
        map.entities
            .iter()
            .find(|e| e.id == *sel && e.classname.trim().eq_ignore_ascii_case("prop_static"))
            .and_then(&mut f)
    })
}

/// Returns `(entity_id, prop_id, brush_count)` for the first selected Propper++ `prop_static`.
pub(crate) fn selected_propper_info(session: &Session) -> Option<(String, String, usize)> {
    selected_static_matching(session, |ent| {
        let pid = prop_ci(ent, PROPPER_ID_KEY)?;
        let cnt = prop_ci(ent, PROPPER_BRUSH_COUNT_KEY)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        Some((ent.id.clone(), pid.to_owned(), cnt))
    })
}

/// Returns True-Scale UI metadata for the first selected `prop_static` with a `.mdl` path.
pub(crate) fn selected_scale_prop_info(session: &Session) -> Option<SelectedScalePropUi> {
    let scaled_prefix = format!("{SCALED_MODEL_ROOT_POSIX}/");
    let propper_prefix = format!("{PROPPER_MODEL_ROOT_POSIX}/");
    selected_static_matching(session, |ent| {
        let current_model = norm_model_posix(prop_ci(ent, "model")?);
        if current_model.is_empty()
            || current_model.starts_with('*')
            || !current_model.ends_with(".mdl")
        {
            return None;
        }
        let source_override = prop_ci(ent, SCALE_SOURCE_MODEL_KEY)
            .map(norm_model_posix)
            .filter(|s| !s.is_empty() && s.ends_with(".mdl"));
        let is_baked = source_override.is_some() || current_model.starts_with(&scaled_prefix);
        let canonical_model = source_override.unwrap_or_else(|| current_model.clone());
        let current_scale = parse_entity_pending_scale(ent)
            .or_else(|| prop_ci(ent, SCALE_FACTOR_KEY).and_then(|s| s.parse().ok()))
            .filter(|v: &f64| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0);
        let origin_kind = if canonical_model.starts_with("models/mapire_custom/")
            || canonical_model.starts_with(&propper_prefix)
            || prop_ci(ent, MPREFAB_ID_KEY).is_some()
            || prop_ci(ent, PROPPER_ID_KEY).is_some()
        {
            ScaleBakeOriginKind::CustomMprefab
        } else {
            ScaleBakeOriginKind::StockVpkProp
        };
        Some(SelectedScalePropUi {
            entity_id: ent.id.clone(),
            canonical_model,
            current_model,
            current_scale,
            is_baked,
            origin_kind,
        })
    })
}

pub(crate) fn norm_model_posix(raw: &str) -> String {
    raw.trim().replace('\\', "/").to_ascii_lowercase()
}

pub(crate) fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}
