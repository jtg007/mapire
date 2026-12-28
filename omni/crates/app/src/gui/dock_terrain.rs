//! Contextual Left Studio Dock panel for the promoted `T` (`Terrain` / `Gelände`) sculpt tool.

use egui::{
    Align2, Color32, CornerRadius, FontId, Frame, Margin, Rect, RichText, Role, Sense, Stroke,
    StrokeKind, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{SculptBrushKind, Session, global_asset_catalog};

use crate::gui::chrome::UiAction;
use crate::gui::dock_cards::dock_eyebrow;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_51a_state::{
    ALL_SCULPT_BRUSHES, UiAction51a, sculpt_brush_color, sculpt_brush_label,
};
use crate::gui::studio_52_state::UiAction52;
use crate::gui::studio_53_state::UiAction53;
use crate::gui::studio_controls::{
    CHIP_ACTIVE_BG, CHIP_ACTIVE_BORDER, CHIP_ACTIVE_TEXT, truncate_to_width,
};
use crate::gui::theme;

/// Renders the contextual Left Dock sculpting panel when `dock_tab == Build && tool == Terrain`.
pub(crate) fn draw_terrain_dock_panel(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let full_w = ui.available_width();
    ui.spacing_mut().item_spacing.y = 2.0;
    ui.spacing_mut().interact_size.y = 15.0;
    let has_disps = session
        .map()
        .blocks
        .iter()
        .any(|b| b.faces.iter().any(|f| f.displacement.is_some()));
    let has_convertible = session.selection().iter().any(|id| {
        session
            .map()
            .blocks
            .iter()
            .any(|b| &b.id == id && !b.faces.iter().any(|f| f.displacement.is_some()))
    });
    let brush = state.terrain_sculpt.brush;
    let is_paint = matches!(
        brush,
        SculptBrushKind::PaintAlpha | SculptBrushKind::MultiBiome
    );
    let is_cave = brush == SculptBrushKind::CaveCarve;

    draw_landscape_buttons(ui, de, full_w, actions);
    dock_eyebrow(ui, if de { "PINSEL" } else { "BRUSH" });
    ui.add_space(1.0);
    if crate::gui::plant_brush::draw_plant_brush(ui, state, full_w) {
        return;
    }
    ui.add_space(4.0);
    draw_brush_grid(ui, state, full_w);

    ui.add_space(3.0);
    Frame::NONE
        .fill(CHIP_ACTIVE_BG)
        .stroke(Stroke::new(1.0, CHIP_ACTIVE_BORDER))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(Margin::symmetric(6, 3))
        .show(ui, |ui| {
            ui.set_width((full_w - 14.0).max(80.0));
            ui.add(
                egui::Label::new(
                    RichText::new(brush_modifier_tip(brush, de))
                        .size(9.5)
                        .color(CHIP_ACTIVE_TEXT),
                )
                .wrap(),
            );
        });

    ui.add_space(3.0);
    dock_eyebrow(ui, if de { "PARAMETER" } else { "PARAMETERS" });
    ui.add_space(1.0);
    draw_slider_row(
        ui,
        "Radius",
        &mut state.terrain_sculpt.radius_hu,
        32.0..=1024.0,
        " HU",
        full_w,
    );
    let strength_lbl = match (is_cave, de) {
        (true, true) => "Tiefe",
        (true, false) => "Depth",
        (false, true) => "Stärke",
        (false, false) => "Strength",
    };
    draw_slider_row(
        ui,
        strength_lbl,
        &mut state.terrain_sculpt.strength_hu,
        2.0..=128.0,
        " HU",
        full_w,
    );
    let mut falloff_pct = (state.terrain_sculpt.falloff * 100.0).clamp(0.0, 100.0);
    if draw_slider_row(
        ui,
        if de { "Weichheit" } else { "Falloff" },
        &mut falloff_pct,
        0.0..=100.0,
        " %",
        full_w,
    ) {
        state.terrain_sculpt.falloff = (falloff_pct / 100.0).clamp(0.0, 1.0);
    }
    if brush == SculptBrushKind::MultiBiome {
        draw_slider_row(
            ui,
            if de { "Hang-Winkel" } else { "Slope Angle" },
            &mut state.terrain_sculpt.biome_slope_deg,
            10.0..=70.0,
            "°",
            full_w,
        );
    }
    if is_paint {
        ui.add_space(1.0);
        draw_blend_material_row(ui, state, has_disps, full_w, de, actions);
    }

    ui.add_space(1.0);
    dock_eyebrow(ui, if de { "OPTIONEN" } else { "OPTIONS" });
    ui.spacing_mut().item_spacing.y = 1.0;
    if is_cave {
        labeled_checkbox(
            ui,
            &mut state.terrain_sculpt.auto_seal_caves,
            if de {
                "Auto-Nodraw-Abdichtung"
            } else {
                "Auto Nodraw Seal"
            },
        );
    }
    labeled_checkbox(
        ui,
        &mut state.terrain_sculpt.auto_stitch,
        if de {
            "Nähte automatisch schließen"
        } else {
            "Close Seams Automatically"
        },
    );
    if !is_paint && !is_cave {
        labeled_checkbox(
            ui,
            &mut state.terrain_sculpt.reground_entities,
            if de {
                "Objekte mitbewegen"
            } else {
                "Move Objects Along"
            },
        );
    }

    ui.add_space(3.0);
    dock_eyebrow(ui, if de { "AKTIONEN" } else { "ACTIONS" });
    ui.add_space(1.0);
    draw_action_rows(ui, full_w, has_disps, has_convertible, is_cave, de, actions);

    if !has_disps {
        ui.add_space(2.0);
        let hint = if de {
            "Noch kein Hügel-Gelände in der Karte (wähle einen Block oder nutze den Landschafts-Generator)."
        } else {
            "No terrain in map yet (select a block or use the Landscape Generator)."
        };
        ui.add(egui::Label::new(RichText::new(hint).size(9.0).color(theme::TEXT_SUBTLE)).wrap());
    }
}

fn labeled_checkbox(ui: &mut Ui, checked: &mut bool, label: &str) {
    let val = *checked;
    let resp = ui.checkbox(checked, RichText::new(label).size(10.5).color(theme::TEXT));
    resp.widget_info(|| WidgetInfo::selected(Role::CheckBox, true, val, label));
    crate::gui::help_tips::with_help_tip(resp, ui, label);
}

fn brush_modifier_tip(brush: SculptBrushKind, de: bool) -> &'static str {
    match (brush, de) {
        (SculptBrushKind::PaintAlpha, true) => {
            "LMT = Schicht 2 · Alt = Schicht 1 · Shift = Glätten"
        }
        (SculptBrushKind::PaintAlpha, false) => "LMB = Layer 2 · Alt = Layer 1 · Shift = Smooth",
        (SculptBrushKind::MultiBiome, true) => {
            "Steil >= Hang-Winkel -> Schicht 2 · Flach -> Schicht 1"
        }
        (SculptBrushKind::MultiBiome, false) => "Steep >= Slope -> Layer 2 · Flat -> Layer 1",
        (SculptBrushKind::CaveCarve, true) => "LMT = 3D-Einkerbung · Alt = Überhang · Auto-Nodraw",
        (SculptBrushKind::CaveCarve, false) => "LMB = 3D Carve · Alt = Overhang · Auto-Nodraw",
        (_, true) => "Alt = umkehren · Shift = Glätten",
        (_, false) => "Alt = invert · Shift = Smooth",
    }
}

fn draw_blend_material_row(
    ui: &mut Ui,
    state: &mut EditorUiState,
    has_disps: bool,
    full_w: f32,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let mat_lbl = ui.label(
        RichText::new(if de {
            "Blend-Material"
        } else {
            "Blend Material"
        })
        .size(10.0)
        .color(theme::TEXT_MUTED),
    );
    let options = global_asset_catalog().list_blend_materials("", 24);
    let apply_w = if de { 62.0 } else { 48.0 };
    let combo_w = (full_w - apply_w - 4.0).max(80.0);
    let short = state
        .terrain_sculpt
        .active_blend_material
        .rsplit('/')
        .next()
        .unwrap_or("")
        .to_owned();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let combo = egui::ComboBox::from_id_salt("omni_terrain_blend_material")
            .width(combo_w)
            .selected_text(RichText::new(short).size(9.5).color(theme::TEXT))
            .show_ui(ui, |ui| {
                for mat in &options {
                    let sel = state
                        .terrain_sculpt
                        .active_blend_material
                        .eq_ignore_ascii_case(mat);
                    let r = ui.selectable_label(sel, RichText::new(mat).size(9.5));
                    r.widget_info(|| WidgetInfo::labeled(Role::Button, true, mat));
                    if r.clicked() {
                        state.terrain_sculpt.active_blend_material = mat.clone();
                    }
                }
            });
        combo.response.labelled_by(mat_lbl.id);
        let apply_lbl = if de { "Zuweisen" } else { "Apply" };
        if action_button(ui, apply_w, apply_lbl, has_disps, true, 20.0).clicked() {
            actions.push(UiAction::Action51a(UiAction51a::ApplyBlendMaterial));
        }
    });
}

fn draw_action_rows(
    ui: &mut Ui,
    full_w: f32,
    has_disps: bool,
    has_convertible: bool,
    is_cave: bool,
    de: bool,
    actions: &mut Vec<UiAction>,
) {
    let gap = 3.0;
    let half_w = (full_w - gap) * 0.5;
    let create_lbl = pick(de, "Block in Gelände umwandeln", "Turn Block into Terrain");
    let create_tip = if has_convertible {
        pick(
            de,
            "Ausgewählte Blöcke in Power-3-Terrain umwandeln.",
            "Convert selected blocks into Power-3 terrain.",
        )
    } else {
        pick(
            de,
            "Normalen Block wählen, um Power-3-Terrain zu erstellen.",
            "Select a normal block to create Power-3 terrain.",
        )
    };
    if action_button(ui, full_w, create_lbl, has_convertible, true, 22.0)
        .on_hover_text(create_tip)
        .on_disabled_hover_text(create_tip)
        .clicked()
    {
        actions.push(UiAction::Action51a(UiAction51a::CreateDisplacement {
            power: 3,
        }));
    }

    let rows = [
        [
            (
                pick(de, "Feiner machen", "Make Finer"),
                pick(
                    de,
                    "Unterteilt und glättet gewählte Displacements.",
                    "Subdivide and smooth selected displacements.",
                ),
                has_disps,
                UiAction51a::SubdivideDisplacement {
                    upgrade_power_2_to_3: true,
                },
            ),
            (
                pick(de, "Nähte schließen", "Close Seams"),
                pick(
                    de,
                    "Schließt Höhen- und Alpha-Nähte zwischen Nachbar-Tiles.",
                    "Stitch height and alpha seams between adjacent tiles.",
                ),
                has_disps,
                UiAction51a::StitchDisplacements,
            ),
        ],
        [
            (
                pick(de, "3D-Höhle einfügen", "Insert 3D Cave"),
                pick(
                    de,
                    "Erstellt eine 512x512x320-HU-Höhlenhülle mit Nodraw-Abdichtung.",
                    "Create a 512x512x320 HU cave shell with Nodraw backside seals.",
                ),
                true,
                UiAction51a::CreateCaveShell,
            ),
            (
                pick(de, "Rückseite abdichten", "Seal Backsides"),
                pick(
                    de,
                    "Erzeugt TOOLS/TOOLSNODRAW-Abdichtungsbrushes hinter Höhlenwänden.",
                    "Generate TOOLS/TOOLSNODRAW seal brushes behind cave walls.",
                ),
                has_disps,
                UiAction51a::SealDisplacementBacksides,
            ),
        ],
    ];
    // The second row only makes sense with the cave brush in hand.
    let shown = if is_cave { 2 } else { 1 };
    for pair in rows.into_iter().take(shown) {
        ui.add_space(2.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (lbl, tip, enabled, act) in pair {
                if action_button(ui, half_w, lbl, enabled, false, 22.0)
                    .on_hover_text(tip)
                    .clicked()
                {
                    actions.push(UiAction::Action51a(act));
                }
            }
        });
    }
}

const fn pick<'a>(de: bool, de_str: &'a str, en_str: &'a str) -> &'a str {
    if de { de_str } else { en_str }
}

/// Whole landscapes, and the roads, plants and water on them. One row, so that the brushes and
/// all actions below still fit on a small screen.
fn draw_landscape_buttons(ui: &mut Ui, de: bool, full_w: f32, actions: &mut Vec<UiAction>) {
    dock_eyebrow(ui, pick(de, "LANDSCHAFT", "LANDSCAPE"));
    ui.add_space(1.0);
    let gap = 4.0;
    let half_w = ((full_w - gap) * 0.5).floor();
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        for (label, tip, action) in [
            (
                pick(de, "Landschaft einfügen", "Insert Landscape"),
                pick(
                    de,
                    "Fertige Berge, Küsten oder Canyons, auch aus einem Bild.",
                    "Ready-made mountains, coasts or canyons, also from a picture.",
                ),
                UiAction::Action52(UiAction52::ToggleLandscapeSheet),
            ),
            (
                pick(de, "Straßen & Wasser", "Roads & Water"),
                pick(
                    de,
                    "Straßen, Bäume, Felsen, Flüsse und Seen.",
                    "Roads, trees, rocks, rivers and lakes.",
                ),
                UiAction::Action53(UiAction53::ToggleDressingSheet),
            ),
        ] {
            if action_button(ui, half_w, label, true, true, 22.0)
                .on_hover_text(tip)
                .clicked()
            {
                actions.push(action);
            }
        }
    });
    ui.add_space(2.0);
}

fn draw_brush_grid(ui: &mut Ui, state: &mut EditorUiState, full_w: f32) {
    let (gap, tile_h) = (3.0, 21.0);
    let tile_w = (full_w - gap * 2.0) / 3.0;
    for row_idx in 0..3 {
        let (row_rect, _) = ui.allocate_exact_size(vec2(full_w, tile_h), Sense::hover());
        for col_idx in 0..3 {
            let idx = row_idx * 3 + col_idx;
            let brush = ALL_SCULPT_BRUSHES[idx];
            let label = sculpt_brush_label(brush, state.lang);
            let x0 = row_rect.left() + col_idx as f32 * (tile_w + gap);
            let x1 = if col_idx == 2 {
                row_rect.right()
            } else {
                x0 + tile_w
            };
            let rect = Rect::from_min_max(pos2(x0, row_rect.top()), pos2(x1, row_rect.bottom()));
            let resp = ui.interact(
                rect,
                ui.make_persistent_id(("omni_terrain_brush_tile", idx)),
                Sense::click(),
            );
            resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
            let resp = crate::gui::help_tips::with_help_tip(resp, ui, label);
            paint_brush_tile(
                ui,
                rect,
                brush,
                label,
                state.terrain_sculpt.brush == brush,
                resp.hovered(),
            );
            if resp.clicked() {
                state.terrain_sculpt.brush = brush;
                ui.ctx().request_repaint();
            }
        }
        if row_idx < 2 {
            ui.add_space(gap);
        }
    }
}

fn paint_brush_tile(
    ui: &Ui,
    rect: Rect,
    brush: SculptBrushKind,
    label: &str,
    active: bool,
    hovered: bool,
) {
    if !ui.is_rect_visible(rect) {
        return;
    }
    let rgba = sculpt_brush_color(brush);
    let accent = Color32::from_rgb(
        (rgba[0] * 255.0) as u8,
        (rgba[1] * 255.0) as u8,
        (rgba[2] * 255.0) as u8,
    );
    let (bg, border, text_col) = if active {
        (
            Color32::from_rgb(0x19, 0x26, 0x38),
            accent,
            theme::TEXT_TITLE,
        )
    } else if hovered {
        (
            theme::SURFACE_HOVER,
            theme::BORDER_STRONG,
            theme::TEXT_TITLE,
        )
    } else {
        (
            Color32::from_rgb(0x1B, 0x1E, 0x25),
            Color32::from_rgb(0x26, 0x2B, 0x35),
            theme::TEXT_MUTED,
        )
    };
    let p = ui.painter();
    p.rect(
        rect,
        theme::RADIUS_MD,
        bg,
        Stroke::new(1.0, border),
        StrokeKind::Inside,
    );
    if active {
        let cap = Rect::from_min_max(
            pos2(rect.left() + 8.0, rect.top() + 1.0),
            pos2(rect.right() - 8.0, rect.top() + 2.5),
        );
        p.rect_filled(cap, CornerRadius::same(1), accent);
    }
    p.circle_filled(pos2(rect.left() + 7.5, rect.center().y), 2.5, accent);
    let font = FontId::proportional(9.5);
    let fitted = truncate_to_width(p, label, &font, (rect.width() - 15.0).max(24.0));
    p.text(
        pos2(rect.left() + 13.0, rect.center().y),
        Align2::LEFT_CENTER,
        fitted,
        font,
        text_col,
    );
}

fn draw_slider_row(
    ui: &mut Ui,
    label: &str,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
    suffix: &str,
    full_w: f32,
) -> bool {
    let mut changed = false;
    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = 0.0;
        let lbl = ui.horizontal(|ui| {
            let l = ui.label(RichText::new(label).size(10.0).color(theme::TEXT_MUTED));
            let l = crate::gui::help_tips::with_help_tip(l, ui, label);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{:.0}{suffix}", *value))
                        .monospace()
                        .size(9.5)
                        .color(theme::TEXT),
                );
            });
            l
        });
        ui.spacing_mut().slider_width = (full_w - 4.0).max(100.0);
        let resp = ui
            .add(
                egui::Slider::new(value, range)
                    .show_value(false)
                    .step_by(1.0),
            )
            .labelled_by(lbl.inner.id);
        resp.widget_info(|| WidgetInfo::labeled(Role::Slider, true, label));
        let resp = crate::gui::help_tips::with_help_tip(resp, ui, label);
        changed = resp.changed();
        if changed {
            ui.ctx().request_repaint();
        }
    });
    changed
}

fn action_button(
    ui: &mut Ui,
    width: f32,
    label: &str,
    enabled: bool,
    primary: bool,
    height: f32,
) -> egui::Response {
    let (fill, stroke, text_col) = if !enabled {
        (
            Color32::from_rgb(0x18, 0x1B, 0x22),
            Stroke::new(1.0, theme::BORDER),
            theme::TEXT_SUBTLE,
        )
    } else if primary {
        (
            Color32::from_rgb(0x1F, 0x33, 0x4A),
            Stroke::new(1.0, theme::ACCENT),
            theme::TEXT_TITLE,
        )
    } else {
        (
            Color32::from_rgb(0x1E, 0x23, 0x2C),
            Stroke::new(1.0, theme::BORDER_STRONG),
            theme::TEXT,
        )
    };
    let resp = ui.add_enabled(
        enabled,
        egui::Button::new(RichText::new(label).size(9.5).color(text_col))
            .fill(fill)
            .stroke(stroke)
            .corner_radius(theme::RADIUS_MD)
            .min_size(vec2(width, height)),
    );
    resp.widget_info(|| WidgetInfo::labeled(Role::Button, enabled, label));
    crate::gui::help_tips::with_help_tip(resp, ui, label)
}
