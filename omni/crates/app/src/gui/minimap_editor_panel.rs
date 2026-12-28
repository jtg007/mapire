//! Interactive two-column Empires Minimap Editor inside the `Minimap (1024px)` tab.
//! Supports camera jump, road/flank/tunnel polylines, tactical zone boxes, callout labels,
//! eraser hit-testing, sector coordinate modes, cartographic themes, and live `384x384` preview.

use egui::{
    Align, Align2, Button, Color32, CornerRadius, DragValue, FontId, Layout, RichText, Role, Sense,
    Stroke, StrokeKind, Ui, WidgetInfo, vec2,
};
use omni_session::{
    MinimapAnnotationColor, MinimapCoordMode, MinimapTheme, MinimapZoneOverlayKind,
    sector_grid_dims,
};

use crate::gui::chrome::UiAction;
use crate::gui::landscape_sheet::{caption, chip};
use crate::gui::minimap_editor_canvas::{handle_canvas_interaction, paint_canvas_overlays};
use crate::gui::release_sheet::{
    drag_f64_field, ensure_minimap_texture, labeled_text_input, telemetry_pill,
};
use crate::gui::studio_63a_state::{MinimapEditTool, Release63aState, UiAction63a};
use crate::gui::tactics_sym_widgets::{checkbox, chip_row, cta_button, pill_box};
use crate::gui::theme;

const LEFT_COL_W: f32 = 294.0;
const CANVAS_PX: f32 = 288.0;

/// Draws the two-column interactive Minimap Editor tab body.
pub(crate) fn draw_minimap_editor_tab(
    ui: &mut Ui,
    st: &mut Release63aState,
    cw: f32,
    scroll_h: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let left_w = LEFT_COL_W.min((cw - 160.0).max(200.0));
    let right_w = (cw - left_w - 10.0).max(150.0);
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        draw_left_canvas_column(ui, st, left_w, de, actions);
        ui.vertical(|ui| {
            ui.set_width(right_w);
            ui.set_max_width(right_w);
            egui::ScrollArea::vertical()
                .id_salt("omni_63a_minimap_opts_scroll")
                .auto_shrink([false, false])
                .max_height(scroll_h)
                .show(ui, |ui| {
                    let iw = (right_w - 12.0).max(140.0);
                    ui.vertical(|ui| {
                        ui.set_width(iw);
                        draw_right_options_column(ui, st, iw, de, actions);
                    });
                });
        });
    });
}

fn draw_left_canvas_column(
    ui: &mut Ui,
    st: &mut Release63aState,
    col_w: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    let side = CANVAS_PX.min(col_w).max(160.0);
    let tex = ensure_minimap_texture(ui.ctx(), st);
    ui.vertical(|ui| {
        ui.set_width(col_w);
        ui.spacing_mut().item_spacing.y = 4.0;
        let (rect, resp) = ui.allocate_exact_size(vec2(side, side), Sense::click_and_drag());
        let a11y = t(
            "Interaktive Minimap-Zeichenfläche",
            "Interactive minimap editor canvas",
        );
        resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, a11y));
        let p = ui.painter_at(rect);
        let bg = Color32::from_rgb(0x10, 0x13, 0x18);
        p.rect_filled(rect, CornerRadius::same(4), bg);
        if let Some(handle) = tex {
            let img = egui::Image::from_texture((handle.id(), vec2(side - 2.0, side - 2.0)));
            ui.put(rect.shrink(1.0), img);
        } else {
            p.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "--",
                FontId::monospace(14.0),
                theme::TEXT_SUBTLE,
            );
        }
        if let Some(ov) = st.preview_overview.clone() {
            handle_canvas_interaction(st, &ov, rect, &resp, actions);
            paint_canvas_overlays(&p, rect, st, &ov, &resp);
        }
        p.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0, theme::BORDER_STRONG),
            StrokeKind::Inside,
        );
        let hud = match &st.hover_readout {
            Some((sec, xy)) => {
                let s = t("Sektor", "Sector");
                format!("{s} {sec} | X: {:.0} Y: {:.0}", xy[0], xy[1])
            }
            None => tool_idle_hint(st.edit_tool, de).to_owned(),
        };
        pill_box(
            ui,
            side,
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
            3,
            |ui| {
                ui.label(RichText::new(hud).monospace().size(9.5).color(theme::TEXT));
            },
        );
        let prev = st.edit_tool;
        let r1 = [
            (MinimapEditTool::View, t("Kamera", "Camera")),
            (MinimapEditTool::MainRoad, t("Straße", "Road")),
            (MinimapEditTool::FlankRoute, t("Flanke", "Flank")),
            (MinimapEditTool::TunnelPath, "Tunnel"),
        ];
        chip_row(ui, side, 24.0, &r1, &mut st.edit_tool, Some(theme::ACCENT));
        let r2 = [
            (MinimapEditTool::Label, "Label"),
            (MinimapEditTool::Zone, "Zone"),
            (MinimapEditTool::Erase, t("Radierer", "Erase")),
        ];
        chip_row(ui, side, 24.0, &r2, &mut st.edit_tool, Some(theme::ACCENT));
        if st.edit_tool != prev {
            st.active_stroke_xy.clear();
            st.active_zone_start_xy = None;
        }
        let count = st.draft.briefing.editor.annotations.len();
        let can_undo = !st.annotation_undo.is_empty();
        let can_redo = !st.annotation_redo.is_empty();
        let can_clear = count > 0;
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if enabled_mini_btn(ui, t("Zurück", "Undo"), can_undo, 54.0).clicked() {
                st.active_stroke_xy.clear();
                st.active_zone_start_xy = None;
                actions.push(UiAction::Action63a(UiAction63a::UndoLastAnnotation));
            }
            if enabled_mini_btn(ui, t("Vor", "Redo"), can_redo, 40.0).clicked() {
                st.active_stroke_xy.clear();
                st.active_zone_start_xy = None;
                actions.push(UiAction::Action63a(UiAction63a::RedoLastAnnotation));
            }
            if enabled_mini_btn(ui, t("Leeren", "Clear"), can_clear, 48.0).clicked() {
                st.active_stroke_xy.clear();
                st.active_zone_start_xy = None;
                actions.push(UiAction::Action63a(UiAction63a::ClearAnnotations));
            }
            let fg = if can_clear {
                theme::ACCENT
            } else {
                theme::TEXT_MUTED
            };
            let txt = format!("{count} {}", t("Elem.", "items"));
            let pill_w = (side - 151.0).max(60.0);
            egui::Frame::NONE
                .fill(theme::SURFACE_INPUT)
                .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
                .corner_radius(theme::RADIUS_SM)
                .inner_margin(egui::Margin::symmetric(6, 3))
                .show(ui, |ui| {
                    ui.set_width((pill_w - 14.0).max(40.0));
                    ui.label(RichText::new(txt).size(9.5).color(fg));
                });
        });
    });
}

fn tool_idle_hint(tool: MinimapEditTool, de: bool) -> &'static str {
    let t = |d, e| if de { d } else { e };
    match tool {
        MinimapEditTool::View => t("Klick springt mit 3D-Kamera", "Click jumps 3D camera"),
        MinimapEditTool::MainRoad | MinimapEditTool::FlankRoute | MinimapEditTool::TunnelPath => {
            t("Ziehen zeichnet Route", "Drag to draw route")
        }
        MinimapEditTool::Label => t("Klick platziert Label", "Click places label"),
        MinimapEditTool::Zone => t("Ziehen markiert Zone", "Drag to mark zone"),
        MinimapEditTool::Erase => t("Klick löscht Element", "Click erases item"),
    }
}

fn draw_right_options_column(
    ui: &mut Ui,
    st: &mut Release63aState,
    iw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    ui.spacing_mut().item_spacing.y = 4.0;
    if st.edit_tool != MinimapEditTool::View {
        draw_active_tool_options(ui, st, iw, de);
    }

    let mut dirty = false;
    caption(ui, t("KOORDINATEN & RASTER", "COORDINATES & GRID"));
    let coord_modes = [
        (MinimapCoordMode::AllCells, t("Alle", "All")),
        (MinimapCoordMode::PerimeterOnly, t("Rand", "Edge")),
        (MinimapCoordMode::RulersOnly, t("Leiste", "Bar")),
        (MinimapCoordMode::Hidden, t("Aus", "Off")),
    ];
    dirty |= chip_row(
        ui,
        iw,
        22.0,
        &coord_modes,
        &mut st.draft.briefing.editor.coord_mode,
        Some(theme::ACCENT),
    );
    let sectors = [
        (None, "Auto"),
        (Some(256), "4x4"),
        (Some(205), "5x5"),
        (Some(171), "6x6"),
    ];
    dirty |= chip_row(
        ui,
        iw,
        22.0,
        &sectors,
        &mut st.draft.briefing.sector_override_px,
        Some(theme::ACCENT),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        dirty |= checkbox(
            ui,
            &mut st.draft.briefing.draw_sector_grid,
            t("Sektor-Linien", "Sector lines"),
        );
        dirty |= checkbox(
            ui,
            &mut st.draft.briefing.editor.show_compass,
            t("Nord-Kompass (N)", "North compass (N)"),
        );
    });
    dirty |= drag_f32_field(
        ui,
        iw,
        t("Raster-Deckkraft", "Grid opacity"),
        &mut st.draft.briefing.editor.grid_opacity,
        0.0..=1.0,
        0.02,
    );

    caption(ui, t("KARTOGRAFIE & LAYER", "CARTOGRAPHY & LAYERS"));
    let themes = [
        (MinimapTheme::EmpiresClassic, "Classic"),
        (MinimapTheme::TacticalDark, "Dark"),
        (MinimapTheme::HighContrast, t("Kontrast", "Contrast")),
    ];
    dirty |= chip_row(
        ui,
        iw,
        22.0,
        &themes,
        &mut st.draft.briefing.editor.theme,
        Some(theme::ACCENT),
    );
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        dirty |= checkbox(ui, &mut st.draft.briefing.tunnel_layer, "Tunnel-Layer");
        dirty |= checkbox(
            ui,
            &mut st.draft.briefing.editor.show_contours,
            t("Höhenlinien", "Contours"),
        );
    });
    dirty |= checkbox(
        ui,
        &mut st.draft.briefing.editor.show_markers,
        t("Taktik-Marker", "Markers"),
    );

    let half = ((iw - 8.0) * 0.5).max(80.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        dirty |= drag_f32_field(
            ui,
            half,
            t("Helligkeit", "Bright"),
            &mut st.draft.briefing.editor.brightness,
            0.6..=1.4,
            0.02,
        );
        dirty |= drag_f32_field(
            ui,
            half,
            t("Kontrast", "Contrast"),
            &mut st.draft.briefing.editor.contrast,
            0.7..=1.5,
            0.02,
        );
    });
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        let prev_pad = st.draft.briefing.editor.bounds_padding_pct;
        drag_f64_field(
            ui,
            half,
            t("Rand %", "Pad %"),
            &mut st.draft.briefing.editor.bounds_padding_pct,
            0.0..=35.0,
            1.0,
        );
        if (st.draft.briefing.editor.bounds_padding_pct - prev_pad).abs() > 1e-6 {
            dirty = true;
        }
        if enabled_mini_btn(ui, "Reset", true, half).clicked() {
            actions.push(UiAction::Action63a(UiAction63a::ResetMinimapStyle));
        }
    });

    if dirty {
        st.preview_key = None;
        actions.push(UiAction::Action63a(UiAction63a::RefreshMinimapPreview));
    }
    draw_telemetry_and_ctas(ui, st, iw, de, actions);
}

fn draw_active_tool_options(ui: &mut Ui, st: &mut Release63aState, iw: f32, de: bool) {
    let t = |d, e| if de { d } else { e };
    caption(ui, t("WERKZEUG-OPTIONEN", "TOOL OPTIONS"));
    match st.edit_tool {
        MinimapEditTool::View => {}
        MinimapEditTool::MainRoad | MinimapEditTool::FlankRoute | MinimapEditTool::TunnelPath => {
            drag_f64_field(
                ui,
                iw,
                t("Breite (HU)", "Width (HU)"),
                &mut st.stroke_width_hu,
                64.0..=640.0,
                16.0,
            );
        }
        MinimapEditTool::Label => {
            labeled_text_input(ui, iw, t("Label-Text", "Label text"), &mut st.label_text);
            let presets = ["MID", "BRIDGE", "BUNKER", "DAM", "TUNNEL"];
            let gap = 3.0_f32;
            let pw = ((iw - gap * 4.0) / 5.0).floor().max(40.0);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = gap;
                for (i, &lbl) in presets.iter().enumerate() {
                    let wi = if i == 4 {
                        (iw - (pw + gap) * 4.0).max(pw)
                    } else {
                        pw
                    };
                    if chip(ui, wi, 20.0, lbl, st.label_text == lbl, Some(theme::ACCENT)).clicked()
                    {
                        st.label_text = lbl.to_owned();
                    }
                }
            });
            let colors = [
                (MinimapAnnotationColor::Neutral, t("Weiß", "White")),
                (MinimapAnnotationColor::BeBlue, "BE"),
                (MinimapAnnotationColor::NfRed, "NF"),
                (MinimapAnnotationColor::Gold, "Gold"),
                (MinimapAnnotationColor::Cyan, "Cyan"),
            ];
            chip_row(
                ui,
                iw,
                20.0,
                &colors,
                &mut st.label_color,
                Some(theme::ACCENT),
            );
            drag_f32_field(
                ui,
                iw,
                t("Größe", "Size"),
                &mut st.label_scale,
                0.6..=2.0,
                0.05,
            );
        }
        MinimapEditTool::Zone => {
            let kinds = [
                (MinimapZoneOverlayKind::Tunnel, "Tunnel"),
                (MinimapZoneOverlayKind::Danger, t("Gefahr", "Danger")),
                (MinimapZoneOverlayKind::NoGo, t("Sperre", "NoGo")),
                (MinimapZoneOverlayKind::Objective, t("Ziel", "Goal")),
            ];
            chip_row(ui, iw, 22.0, &kinds, &mut st.zone_kind, Some(theme::ACCENT));
        }
        MinimapEditTool::Erase => {
            ui.label(
                RichText::new(t(
                    "Klick entfernt die nächste Zeichnung in Reichweite (4 % Toleranz).",
                    "Click removes the nearest annotation within reach (4% tolerance).",
                ))
                .size(10.0)
                .color(theme::TEXT_MUTED),
            );
        }
    }
}

fn draw_telemetry_and_ctas(
    ui: &mut Ui,
    st: &Release63aState,
    iw: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let t = |d, e| if de { d } else { e };
    caption(
        ui,
        t(
            "TELEMETRIE & EMPIRES OVERVIEW",
            "TELEMETRY & EMPIRES OVERVIEW",
        ),
    );
    let (cols, rows) = st
        .preview_overview
        .as_ref()
        .map(sector_grid_dims)
        .unwrap_or_else(|| {
            if st.preview_sector_px <= 171 {
                (6, 6)
            } else if st.preview_sector_px <= 205 {
                (5, 5)
            } else {
                (4, 4)
            }
        });
    let sec = format!(
        "{} {}px ({cols}x{rows})",
        t("Sektor", "Sector"),
        st.preview_sector_px
    );
    let tun = format!(
        "{}: {}",
        t("Tunnel-Zellen", "Tunnel cells"),
        st.preview_tunnel_cells
    );
    let tun_fg = if st.preview_tunnel_cells > 0 {
        theme::ACCENT
    } else {
        theme::TEXT
    };
    telemetry_pill(
        ui,
        iw,
        &format!("{sec} | {tun}"),
        tun_fg,
        theme::SURFACE_INPUT,
        theme::BORDER_INPUT,
    );
    if st.preview_excluded_skybox > 0 {
        let sky = format!(
            "{}: {}",
            t("3D-Skybox ignoriert", "3D skybox ignored"),
            st.preview_excluded_skybox
        );
        telemetry_pill(
            ui,
            iw,
            &sky,
            theme::SUCCESS_TEXT,
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
        );
    }
    if !st.preview_bounds_label.is_empty() {
        let single = st.preview_bounds_label.replace('\n', " | ");
        ui.label(
            RichText::new(single)
                .monospace()
                .size(9.5)
                .color(theme::TEXT_MUTED),
        );
    }
    let sync_lbl = t(
        "3D-Kamera -> emp_info_map_overview",
        "3D Camera -> emp_info_map_overview",
    );
    if cta_button(ui, iw, sync_lbl, true).clicked() {
        actions.push(UiAction::Action63a(UiAction63a::SyncOverviewFrom3dCamera));
    }
    let save_lbl = t("Minimap speichern", "Save minimap");
    if cta_button(ui, iw, save_lbl, false).clicked() {
        actions.push(UiAction::Action63a(UiAction63a::CommitMinimapEdits));
    }
}

fn drag_f32_field(
    ui: &mut Ui,
    w: f32,
    label: &str,
    val: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    step: f64,
) -> bool {
    let prev = *val;
    ui.horizontal(|ui| {
        ui.set_width(w);
        let lbl = crate::gui::help_tips::with_help_tip(
            ui.label(RichText::new(label).size(10.0).color(theme::TEXT_MUTED)),
            ui,
            label,
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            crate::gui::help_tips::with_help_tip(
                ui.add(
                    DragValue::new(val)
                        .range(range)
                        .speed(step * 0.25)
                        .max_decimals(2),
                ),
                ui,
                label,
            )
            .labelled_by(lbl.id);
        });
    });
    (*val - prev).abs() > 1e-5
}

fn enabled_mini_btn(ui: &mut Ui, label: &str, enabled: bool, w: f32) -> egui::Response {
    let fg = if enabled {
        theme::TEXT
    } else {
        theme::TEXT_SUBTLE
    };
    let btn = Button::new(RichText::new(label).size(10.0).color(fg))
        .fill(theme::SURFACE_INPUT)
        .stroke(Stroke::new(1.0, theme::BORDER_INPUT))
        .corner_radius(theme::RADIUS_SM)
        .min_size(vec2(w, 22.0));
    let r = ui.add_enabled(enabled, btn);
    r.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, label));
    crate::gui::help_tips::with_help_tip(r, ui, label)
}
