use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Painter, Pos2, Rect, Role, Sense, Stroke,
    StrokeKind, Ui, WidgetInfo, pos2, vec2,
};
use glam::DVec3;

use crate::gui::chrome::{UiAction, UiFrameMetrics};
use crate::gui::i18n::Lang;
use crate::gui::icons::{IconKind, paint_icon, toolbar_hairline};
use crate::gui::state::{DisplayMode, EditorUiState, PaneKind, ToolKind};
use crate::gui::theme;

/// Draws the frosted bottom-left 3D XYZ Axis Orientation Triad + contextual tool hint capsule.
pub fn draw_viewport_hud(painter: &Painter, viewport_rect: Rect, state: &EditorUiState) {
    if viewport_rect.width() < 220.0 || viewport_rect.height() < 160.0 {
        return;
    }
    draw_bottom_left_triad_and_hints(painter, viewport_rect, state);
}

/// Draws the interactive frosted-glass Floating Viewport Pill at top-left `(12, 12)` of the 3D
/// canvas (`[ 3D View / 4 Views ] | [ Snap: 16 ] | [ Textured ] | [ Tools ]`, 4 fixed controls).
pub fn draw_floating_viewport_pill(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
    metrics: &mut UiFrameMetrics,
) {
    let s = state.strings();
    // Always account for the 4 fixed floating viewport controls even on tiny viewports.
    metrics.fixed_rest_controls += 4;
    if panel_rect.width() < 240.0 || panel_rect.height() < 120.0 {
        return;
    }

    egui::Area::new(egui::Id::unique("omni_floating_viewport_pill"))
        .fixed_pos(panel_rect.min + vec2(12.0, 12.0))
        .order(egui::Order::Middle)
        .show(ctx, |ui| {
            Frame::NONE
                .fill(theme::HUD_BG)
                .stroke(Stroke::new(1.0, theme::BORDER_CARD))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(Margin::symmetric(5, 3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;

                        // 1. 3D View / 4 Views toggle (always shows true active view)
                        let de = state.lang == Lang::De;
                        let (v_icon, v_lbl, v_accent, v_tip) = if state.quad_view {
                            (
                                IconKind::ViewsQuad,
                                s.views_quad,
                                true,
                                if de {
                                    "Zurück zur 3D-Ansicht"
                                } else {
                                    "Return to 3D View"
                                },
                            )
                        } else {
                            match state.active_pane {
                                PaneKind::Perspective3D => (
                                    IconKind::ViewsSingle,
                                    s.views_single,
                                    false,
                                    if de {
                                        "4-Ansichten-Raster umschalten"
                                    } else {
                                        "Toggle 4-View Quad Layout"
                                    },
                                ),
                                PaneKind::TopXY => (
                                    IconKind::ViewsSingle,
                                    if de { "Oben (2D)" } else { "Top (2D)" },
                                    true,
                                    if de {
                                        "Zurück zur 3D-Ansicht (Leertaste: 4 Ansichten)"
                                    } else {
                                        "Return to 3D View (Space: 4 Views)"
                                    },
                                ),
                                PaneKind::FrontXZ => (
                                    IconKind::ViewsSingle,
                                    if de { "Vorne (2D)" } else { "Front (2D)" },
                                    true,
                                    if de {
                                        "Zurück zur 3D-Ansicht (Leertaste: 4 Ansichten)"
                                    } else {
                                        "Return to 3D View (Space: 4 Views)"
                                    },
                                ),
                                PaneKind::SideYZ => (
                                    IconKind::ViewsSingle,
                                    if de { "Seite (2D)" } else { "Side (2D)" },
                                    true,
                                    if de {
                                        "Zurück zur 3D-Ansicht (Leertaste: 4 Ansichten)"
                                    } else {
                                        "Return to 3D View (Space: 4 Views)"
                                    },
                                ),
                            }
                        };
                        if glass_pill_btn(ui, v_icon, v_lbl, v_accent)
                            .on_hover_text(v_tip)
                            .clicked()
                        {
                            state.toggle_quad_or_return_3d();
                        }

                        toolbar_hairline(ui);

                        // 2. Snap Grid step
                        let snap_lbl = format!("{}: {}", s.snap_prefix, state.grid_size);
                        if glass_pill_btn(ui, IconKind::GridSnap, &snap_lbl, false).clicked() {
                            if state.grid_size >= 512 {
                                state.grid_size = 1;
                            } else {
                                state.grid_coarser();
                            }
                        }

                        toolbar_hairline(ui);

                        // 3. Display menu: shading mode and what the preview shows
                        let d_lbl = match state.display_mode {
                            DisplayMode::Textured => s.display_textured,
                            DisplayMode::Shaded => s.display_shaded,
                            DisplayMode::Wireframe => s.display_wireframe,
                        };
                        let display = glass_pill_btn(ui, IconKind::ShadingSphere, d_lbl, false);
                        egui::Popup::menu(&display)
                            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                            .show(|ui| draw_display_menu(ui, state, actions));

                        toolbar_hairline(ui);

                        // 4. Tool-Brush Edit Mode toggle (show & pick Skybox / Nodraw in 3D)
                        let tools_on =
                            state.show_tool_brushes && !state.studio_42b.playtest_72.summary.active;
                        let tools_tip = if de {
                            "Unsichtbare Hilfsblöcke einblenden (Umschalt+T): Zeigt Himmel-Wände (Skybox), Dicht-Blöcke (Nodraw) und Sicht-Helfer im 3D-Fenster zum Auswählen."
                        } else {
                            "Show Invisible Helper Blocks (Shift+T): Reveals skybox walls, sealing blocks (Nodraw), and visibility helpers in 3D so you can select them."
                        };
                        if glass_pill_btn(ui, IconKind::OutlinerLayers, s.tools_pill, tools_on)
                            .on_hover_text(tools_tip)
                            .clicked()
                        {
                            state.toggle_tool_brushes();
                        }
                    });
                });
        });
}

fn draw_display_menu(ui: &mut Ui, state: &mut EditorUiState, actions: &mut Vec<UiAction>) {
    let s = state.strings();
    ui.set_min_width(150.0);
    ui.spacing_mut().item_spacing.y = 4.0;
    for (mode, label) in [
        (DisplayMode::Textured, s.display_textured),
        (DisplayMode::Shaded, s.display_shaded),
        (DisplayMode::Wireframe, s.display_wireframe),
    ] {
        ui.radio_value(&mut state.display_mode, mode, label);
    }
    ui.separator();
    crate::gui::playtest_72_hud::draw_optics_toggles(
        ui,
        state.studio_42b.playtest_72.optics,
        state.lang == Lang::De,
        actions,
    );
}

/// Draws contextual Paket 4.3a viewport top-HUD chips (`Z-Cutaway` and `Fly Speed`) ONLY when
/// active (adds 0 permanent rest-bar controls).
pub fn draw_43a_viewport_chips(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    actions: &mut Vec<crate::gui::chrome::UiAction>,
) {
    let show_cut = state.studio_43a.z_cutaway_max;
    let now = std::time::Instant::now();
    let remaining_fly = state
        .studio_43a
        .fly_speed_hud_until
        .and_then(|until| until.checked_duration_since(now));
    if remaining_fly.is_none() {
        state.studio_43a.fly_speed_hud_until = None;
    }
    let show_fly = state.studio_43a.rmb_flying || remaining_fly.is_some();
    let stream_pending = state.studio_43b.streaming_pending;
    if show_cut.is_none() && !show_fly && stream_pending == 0 {
        return;
    }
    if let Some(remaining) = remaining_fly {
        ctx.request_repaint_after(remaining);
    }
    let de = state.lang == Lang::De;
    egui::Area::new(egui::Id::unique("omni_viewport_43a_chips"))
        .pivot(Align2::RIGHT_TOP)
        .fixed_pos(pos2(panel_rect.right() - 12.0, panel_rect.top() + 12.0))
        .order(egui::Order::Middle)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if let Some(cut_z) = show_cut {
                    Frame::NONE
                        .fill(theme::HUD_BG)
                        .stroke(Stroke::new(1.0, theme::WARN))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 5.0;
                                let txt = if de {
                                    format!("Z-Schnitt <= {cut_z:.0} HU")
                                } else {
                                    format!("Z-Cut <= {cut_z:.0} HU")
                                };
                                let cut_tip = if de {
                                    "Etagen-Schnitt (Alt + Mausrad): Blendet Decken oberhalb dieser Höhe vorübergehend aus, damit du bequem in Innenräume schauen kannst."
                                } else {
                                    "Floor Cutaway (Alt + Mouse Wheel): Temporarily hides roofs above this elevation so you can see and edit inside rooms."
                                };
                                ui.label(
                                    egui::RichText::new(txt)
                                        .size(11.0)
                                        .color(theme::WARN)
                                        .strong(),
                                )
                                .on_hover_text(cut_tip);
                                let clear_lbl = if de {
                                    "Z-Schnitt zurücksetzen"
                                } else {
                                    "Clear Z-Cutaway"
                                };
                                let clear_btn = ui.small_button("X").on_hover_text(clear_lbl);
                                clear_btn.widget_info(|| {
                                    WidgetInfo::labeled(Role::Button, true, clear_lbl)
                                });
                                if clear_btn.clicked() {
                                    actions.push(crate::gui::chrome::UiAction::Action43a(
                                        crate::gui::studio_43a_state::UiAction43a::ClearZCutaway,
                                    ));
                                }
                            });
                        });
                }
                if show_fly {
                    Frame::NONE
                        .fill(theme::HUD_BG)
                        .stroke(Stroke::new(1.0, theme::BORDER_CARD))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            let speed = state.studio_43a.fly_speed_hu_s;
                            let txt = if de {
                                format!("Flug: {speed:.0} HU/s")
                            } else {
                                format!("Fly: {speed:.0} HU/s")
                            };
                            ui.label(egui::RichText::new(txt).size(11.0).color(theme::TEXT_MUTED));
                        });
                }
                if stream_pending > 0 {
                    Frame::NONE
                        .fill(theme::HUD_BG)
                        .stroke(Stroke::new(1.0, theme::ACCENT))
                        .corner_radius(CornerRadius::same(7))
                        .inner_margin(Margin::symmetric(8, 3))
                        .show(ui, |ui| {
                            let txt = if de {
                                format!("Lade Assets ({stream_pending})...")
                            } else {
                                format!("Loading Assets ({stream_pending})...")
                            };
                            ui.label(egui::RichText::new(txt).size(11.0).color(theme::ACCENT));
                        });
                }
            });
        });
}

fn glass_pill_btn(ui: &mut Ui, icon: IconKind, label: &str, accented: bool) -> egui::Response {
    let galley =
        ui.painter()
            .layout_no_wrap(label.to_owned(), FontId::proportional(11.5), theme::TEXT);
    let w = 6.0 + 13.0 + 5.0 + galley.size().x + 7.0;
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 22.0), Sense::click());
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        if resp.hovered() || accented {
            p.rect_filled(
                rect,
                CornerRadius::same(5),
                if resp.hovered() {
                    theme::SURFACE_HOVER
                } else {
                    theme::ACCENT_SOFT
                },
            );
        }
        paint_icon(
            p,
            Rect::from_center_size(pos2(rect.left() + 12.0, rect.center().y), vec2(12.5, 12.5)),
            icon,
            if resp.hovered() || accented {
                theme::ACCENT
            } else {
                theme::TEXT_MUTED
            },
        );
        p.galley(
            pos2(rect.left() + 23.0, rect.center().y - galley.size().y * 0.5),
            galley,
            if resp.hovered() {
                theme::TEXT_TITLE
            } else {
                theme::TEXT
            },
        );
    }
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}

fn draw_bottom_left_triad_and_hints(painter: &Painter, rect: Rect, state: &EditorUiState) {
    let triad_radius = 24.0;
    let triad_center = pos2(
        rect.left() + 14.0 + triad_radius,
        rect.bottom() - 14.0 - triad_radius,
    );
    draw_axis_triad(painter, triad_center, triad_radius, state.camera_basis);

    let hint_text = if state.studio_42b.playtest_72.summary.active {
        match state.lang {
            Lang::De => {
                "WASD Bewegen  ·  Leertaste Springen  ·  E Interagieren  ·  F5/F6 Modus  ·  Esc Beenden"
            }
            Lang::En => "WASD Move  ·  Space Jump  ·  E Interact  ·  F5/F6 Mode  ·  Esc Exit",
        }
    } else if state.studio_43a.mouselook {
        match state.lang {
            Lang::De => "Maus dreht die Ansicht  ·  WASD fliegt  ·  Klick oder Esc beendet",
            Lang::En => "Mouse turns the view  ·  WASD flies  ·  Click or Esc ends",
        }
    } else if state.tool == ToolKind::Entity
        && state.placement_kind == crate::gui::state::PlacementKind::Images
    {
        match state.lang {
            Lang::De => "Bild links wählen  ·  Klick auf eine Fläche  ·  Strg ohne Raster",
            Lang::En => "Pick an image on the left  ·  Click a surface  ·  Ctrl without grid",
        }
    } else if let (ToolKind::Terrain, Some(kind)) = (state.tool, state.terrain_sculpt.plants.kind) {
        kind.hint_line(state.lang)
    } else {
        tool_hint_line(state.tool, state.lang)
    };
    let font = FontId::proportional(11.0);
    let galley = painter.layout_no_wrap(hint_text.to_owned(), font, theme::TEXT_MUTED);
    let pill_h = 24.0;
    let pill_w = (galley.size().x + 20.0).min((rect.width() - 96.0).max(120.0));
    let pill = Rect::from_min_size(
        pos2(
            triad_center.x + triad_radius + 10.0,
            rect.bottom() - 14.0 - pill_h,
        ),
        vec2(pill_w, pill_h),
    );
    painter.rect(
        pill,
        CornerRadius::same(6),
        theme::HUD_BG,
        Stroke::new(1.0, theme::HUD_BORDER),
        StrokeKind::Inside,
    );
    painter.galley(
        pos2(pill.left() + 10.0, pill.center().y - galley.size().y * 0.5),
        galley,
        theme::TEXT_MUTED,
    );
}

fn draw_axis_triad(painter: &Painter, center: Pos2, radius: f32, basis: (DVec3, DVec3, DVec3)) {
    let (forward, right, up) = basis;
    painter.circle(
        center,
        radius,
        theme::HUD_BG,
        Stroke::new(1.0, theme::HUD_BORDER),
    );

    let axes = [
        ("X", DVec3::X, theme::AXIS_X),
        ("Y", DVec3::Y, theme::AXIS_Y),
        ("Z", DVec3::Z, theme::AXIS_Z),
    ];
    let stem_len = radius - 8.5;

    let mut projected: Vec<(&str, f32, f32, f32, Color32)> = axes
        .iter()
        .map(|&(name, dir, col)| {
            let sx = dir.dot(right) as f32;
            let sy = -(dir.dot(up) as f32);
            let depth = dir.dot(forward) as f32;
            (name, sx, sy, depth, col)
        })
        .collect();
    projected.sort_by(|a, b| b.3.total_cmp(&a.3));

    for (name, sx, sy, depth, col) in projected {
        let tip = pos2(center.x + sx * stem_len, center.y + sy * stem_len);
        let alpha = if depth > 0.25 { 185 } else { 255 };
        let stem_col = Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), alpha);
        painter.line_segment([center, tip], Stroke::new(1.8, stem_col));
        painter.circle_filled(tip, 5.5, stem_col);
        painter.text(
            tip,
            Align2::CENTER_CENTER,
            name,
            FontId::monospace(8.5),
            theme::ACCENT_TEXT,
        );
    }

    painter.circle_filled(center, 2.2, theme::TEXT_TITLE);
}

fn tool_hint_line(tool: ToolKind, lang: Lang) -> &'static str {
    match (tool, lang) {
        (ToolKind::Select, Lang::En) => {
            "LMB Select  ·  Drag Move  ·  RMB+WASD Fly  ·  Shift+Drag Clone"
        }
        (ToolKind::Select, Lang::De) => {
            "LMT Auswahl  ·  Ziehen Bewegen  ·  RMT+WASD Flug  ·  Umschalt+Zug Kopie"
        }
        (ToolKind::Block, Lang::En) => {
            "LMB Drag Draw Block  ·  Ctrl Free Snap  ·  , / . Grid  ·  Esc Cancel"
        }
        (ToolKind::Block, Lang::De) => {
            "LMT Ziehen Block erstellen  ·  Strg Frei  ·  , / . Raster  ·  Esc Abbrechen"
        }
        (ToolKind::Clip, Lang::En) => {
            "Click 2 Points Slice Plane  ·  Enter Apply Clip  ·  Esc Cancel"
        }
        (ToolKind::Clip, Lang::De) => "2 Punkte Schnittebene  ·  Enter Schneiden  ·  Esc Abbrechen",
        (ToolKind::Entity, Lang::En) => "Click Place Entity  ·  Tab Shelf Classes  ·  Del Delete",
        (ToolKind::Entity, Lang::De) => {
            "Klick Objekt platzieren  ·  Tab Klassen-Leiste  ·  Entf Löschen"
        }
        (ToolKind::Measure, Lang::En) => "LMB Drag / 2 Clicks Measure  ·  Ctrl Free  ·  Esc Clear",
        (ToolKind::Measure, Lang::De) => {
            "LMT Ziehen / 2 Klicks Messen  ·  Strg Frei  ·  Esc Leeren"
        }
        (ToolKind::Terrain, Lang::En) => {
            "LMB Drag Sculpt  ·  Alt Invert  ·  Shift Smooth  ·  Esc Cancel"
        }
        (ToolKind::Terrain, Lang::De) => {
            "LMT Ziehen Formen  ·  Alt Umkehren  ·  Shift Glätten  ·  Esc Abbrechen"
        }
        (ToolKind::Zones, Lang::En) => {
            "Drag Box / Click Polygon  ·  Enter Finish  ·  Ctrl Free  ·  Esc Clear"
        }
        (ToolKind::Zones, Lang::De) => {
            "Box ziehen / Polygon klicken  ·  Enter Fertig  ·  Strg Frei  ·  Esc Leeren"
        }
        (ToolKind::Chalk, Lang::En) => {
            "Click Pin / Drag Box or Arrow  ·  RMB Remove  ·  Esc Cancel / Select"
        }
        (ToolKind::Chalk, Lang::De) => {
            "Klick Punkt / Ziehen Box/Pfeil  ·  RMT Entfernen  ·  Esc Abbrechen"
        }
    }
}
