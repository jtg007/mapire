//! Left Studio Dock panel for the `Measure (C)` (`Maßband`) tool & Empires Scale Gauges.

use egui::{
    Align2, Color32, CornerRadius, DragValue, FontId, Frame, Margin, RichText, Role, Sense, Stroke,
    Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{GaugeClearanceStatus, SCALE_GAUGES, ScaleGaugeKind, ScaleGaugeSpec};
use omni_view::MeasureReadout;

use crate::gui::dock_cards::dock_eyebrow;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_controls::{
    CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT, ROW_DIVIDER, ROW_HOVER,
    recessed_well_frame, truncate_to_width,
};
use crate::gui::theme;

const VEHICLE_GAUGES: &[ScaleGaugeKind] = &[
    ScaleGaugeKind::Infantry,
    ScaleGaugeKind::HeavyTank,
    ScaleGaugeKind::BeCommandVehicle,
    ScaleGaugeKind::NfCommandVehicle,
];

/// Renders the compact Left Dock panel when `dock_tab == Build && tool == Measure`.
pub(crate) fn draw_measure_dock_panel(
    ui: &mut Ui,
    state: &mut EditorUiState,
    readout: Option<MeasureReadout>,
) {
    let de = state.lang == Lang::De;
    let full_w = ui.available_width();

    // Concise DE/EN instruction callout (Ubuntu-Light glyph-safe!)
    let hint = if de {
        "Klick + Ziehen oder 2 Klicks im 3D/Ortho = Strecke messen · Strg = Frei · Esc = Leeren"
    } else {
        "Click + drag or 2 clicks in 3D/Ortho = measure span · Ctrl = Free · Esc = Clear"
    };
    Frame::NONE
        .fill(CHIP_ACTIVE_BG)
        .stroke(Stroke::new(1.0, CHIP_ACTIVE_BORDER))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(7, 5))
        .show(ui, |ui| {
            ui.set_width((full_w - 16.0).max(80.0));
            ui.add(egui::Label::new(RichText::new(hint).size(10.5).color(CHIP_ACTIVE_TEXT)).wrap());
        });

    ui.add_space(6.0);
    // Live gauge rotation slider (`Drehung °`)
    ui.horizontal(|ui| {
        let lbl = ui.label(
            RichText::new(if de { "Drehung" } else { "Yaw" })
                .size(11.0)
                .color(theme::TEXT_MUTED),
        );
        ui.add(
            DragValue::new(&mut state.measure_yaw_deg)
                .range(-180.0..=180.0)
                .speed(1.5)
                .suffix("°"),
        )
        .labelled_by(lbl.id);
    });

    // Live measurement summary card (with color-coded status badge)
    if let Some(r) = readout {
        ui.add_space(5.0);
        draw_readout_card(ui, r, de, full_w);
    }

    ui.add_space(7.0);
    dock_eyebrow(
        ui,
        if de {
            "INFANTERIE & PANZER"
        } else {
            "INFANTRY & ARMOR"
        },
    );
    ui.add_space(2.0);
    recessed_well_frame(0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = 0.0;
        let entries: Vec<&ScaleGaugeSpec> = SCALE_GAUGES
            .iter()
            .filter(|g| VEHICLE_GAUGES.contains(&g.kind))
            .collect();
        for (idx, spec) in entries.iter().enumerate() {
            let divider = idx + 1 < entries.len();
            if gauge_row(ui, spec, state.measure_gauge == spec.kind, de, divider).clicked() {
                state.measure_gauge = spec.kind;
            }
        }
    });

    ui.add_space(7.0);
    dock_eyebrow(
        ui,
        if de {
            "EMPIRES-GEBÄUDE"
        } else {
            "EMPIRES BUILDINGS"
        },
    );
    ui.add_space(2.0);
    recessed_well_frame(0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = 0.0;
        let entries: Vec<&ScaleGaugeSpec> = SCALE_GAUGES
            .iter()
            .filter(|g| !VEHICLE_GAUGES.contains(&g.kind))
            .collect();
        for (idx, spec) in entries.iter().enumerate() {
            let divider = idx + 1 < entries.len();
            if gauge_row(ui, spec, state.measure_gauge == spec.kind, de, divider).clicked() {
                state.measure_gauge = spec.kind;
            }
        }
    });
}

fn draw_readout_card(ui: &mut Ui, r: MeasureReadout, de: bool, full_w: f32) {
    let (status_col, status_txt) = clearance_badge_text(r, de);
    let bg = Color32::from_rgba_unmultiplied(status_col.r(), status_col.g(), status_col.b(), 0x1D);
    let border =
        Color32::from_rgba_unmultiplied(status_col.r(), status_col.g(), status_col.b(), 0x80);
    Frame::NONE
        .fill(bg)
        .stroke(Stroke::new(1.0, border))
        .corner_radius(theme::RADIUS_MD)
        .inner_margin(Margin::symmetric(8, 6))
        .show(ui, |ui| {
            ui.set_width((full_w - 18.0).max(80.0));
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new(format!("{:.0} HU ({:.1} m)", r.dist_3d_hu, r.dist_meters))
                        .size(12.0)
                        .color(theme::TEXT_TITLE)
                        .strong(),
                );
            });
            ui.label(
                RichText::new(format!(
                    "dX {:.0} · dY {:.0} · dZ {:.0} · {:.1}°",
                    r.dx.abs(),
                    r.dy.abs(),
                    r.dz.abs(),
                    r.slope_deg
                ))
                .monospace()
                .size(10.0)
                .color(theme::TEXT_MUTED),
            );
            ui.add_space(2.0);
            ui.label(
                RichText::new(status_txt)
                    .size(10.5)
                    .color(status_col)
                    .strong(),
            );
        });
}

fn gauge_row(
    ui: &mut Ui,
    spec: &ScaleGaugeSpec,
    active: bool,
    de: bool,
    divider: bool,
) -> egui::Response {
    let label = if de { spec.label_de } else { spec.label_en };
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 26.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if active {
            p.rect_filled(rect, CornerRadius::ZERO, CHIP_ACTIVE_BG);
        } else if resp.hovered() {
            p.rect_filled(rect, CornerRadius::ZERO, ROW_HOVER);
        }
        if divider {
            p.line_segment(
                [
                    pos2(rect.left() + 8.0, rect.bottom() - 0.5),
                    pos2(rect.right() - 8.0, rect.bottom() - 0.5),
                ],
                Stroke::new(1.0, ROW_DIVIDER),
            );
        }
        let dims = format!(
            "{:.0}x{:.0}x{:.0}",
            spec.width_hu, spec.length_hu, spec.height_hu
        );
        let d_font = FontId::monospace(9.0);
        let d_w = p
            .layout_no_wrap(dims.clone(), d_font.clone(), theme::TEXT_SUBTLE)
            .size()
            .x;
        let max_lbl_w = (rect.width() - d_w - 22.0).max(40.0);
        let l_font = FontId::proportional(10.5);
        p.text(
            pos2(rect.left() + 8.0, rect.center().y),
            Align2::LEFT_CENTER,
            truncate_to_width(p, label, &l_font, max_lbl_w),
            l_font,
            if active || resp.hovered() {
                theme::TEXT_TITLE
            } else {
                theme::TEXT
            },
        );
        p.text(
            pos2(rect.right() - 7.0, rect.center().y),
            Align2::RIGHT_CENTER,
            dims,
            d_font,
            if active {
                theme::ACCENT
            } else {
                theme::TEXT_SUBTLE
            },
        );
    }
    resp.on_hover_text(if de {
        format!(
            "{label} ({:.0}x{:.0}x{:.0} HU, Mindestbreite {:.0} HU): Zeigt die Originalgröße als Maßstab am Messband im 3D-Fenster.",
            spec.width_hu, spec.length_hu, spec.height_hu, spec.min_clear_width_hu
        )
    } else {
        format!(
            "{label} ({:.0}x{:.0}x{:.0} HU, min clear width {:.0} HU): Previews the authentic scale box along the 3D tape measure.",
            spec.width_hu, spec.length_hu, spec.height_hu, spec.min_clear_width_hu
        )
    })
}

/// Returns `(color, localized_status_text)` for a [`MeasureReadout`].
pub(crate) fn clearance_badge_text(r: MeasureReadout, de: bool) -> (Color32, String) {
    let spec = r.gauge.spec();
    let is_vertical = r.dist_xy_hu < 1.0 && r.dz.abs() >= 1.0;
    let min_hu = if is_vertical {
        spec.height_hu
    } else {
        spec.min_clear_width_hu
    };
    match r.status {
        GaugeClearanceStatus::Blocked => {
            let col = Color32::from_rgb(0xFF, 0x4A, 0x5A);
            let txt = if de {
                format!("BLOCKIERT (< {min_hu:.0} HU)")
            } else {
                format!("BLOCKED (< {min_hu:.0} HU)")
            };
            (col, txt)
        }
        GaugeClearanceStatus::Tight => {
            let col = Color32::from_rgb(0xFF, 0xCE, 0x4A);
            let txt = if de { "ENG" } else { "TIGHT" }.to_owned();
            (col, txt)
        }
        GaugeClearanceStatus::Pass => {
            let col = Color32::from_rgb(0x4A, 0xDE, 0x80);
            let txt = if de { "FREI" } else { "PASS" }.to_owned();
            (col, txt)
        }
    }
}
