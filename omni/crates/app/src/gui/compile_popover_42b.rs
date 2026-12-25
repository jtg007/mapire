//! Compile-Delta status pill, `< 1 s` Entity-Hotpatch CTA, Cordon toggles, and `.prt` Portal
//! overlay controls embedded inside `compile_popover.rs` (`BAUPLAN.md` Paket 4.2b).

use egui::{CornerRadius, Frame, Margin, RichText, Role, Stroke, Ui, WidgetInfo};
use omni_session::{CompileDeltaKind, Session};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::state::EditorUiState;
use crate::gui::studio_42b_state::UiAction42b;
use crate::gui::theme;

/// Renders the Paket 4.2b Compile-Delta, Entity-Hotpatch, Cordon Box, and `.prt` Portal section
/// inside the inline Compile & Launch Popover.
pub(crate) fn draw_compile_popover_42b_section(
    ui: &mut Ui,
    state: &mut EditorUiState,
    session: &Session,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let delta = session.compile_delta_status();

    ui.separator();
    ui.label(
        RichText::new(if de {
            "COMPILE-DELTA, CORDON & PORTALE"
        } else {
            "COMPILE DELTA, CORDON & PORTALS"
        })
        .size(10.0)
        .color(theme::TEXT_SUBTLE)
        .strong(),
    );

    // 1. Live Compile-Delta status pill + 1-click `< 1 s` Entity-Hotpatch button
    let (pill_text, pill_bg, pill_border, pill_fg, can_hotpatch) = match delta.kind {
        CompileDeltaKind::EntitiesOnlyHotpatchReady => (
            if de {
                "Nur Entities geändert (< 1 s Hotpatch)"
            } else {
                "Entities only changed (< 1 s hotpatch)"
            },
            theme::SUCCESS_BG,
            theme::SUCCESS_BORDER,
            theme::SUCCESS_TEXT,
            true,
        ),
        CompileDeltaKind::GeometryChangedFullCompile => (
            if de {
                "Geometrie geändert (Voll-Compile)"
            } else {
                "Geometry changed (full compile)"
            },
            theme::SURFACE_INPUT,
            theme::WARN,
            theme::WARN,
            false,
        ),
        CompileDeltaKind::NoCompiledBsp => (
            if de { "Keine .bsp" } else { "No compiled .bsp" },
            theme::SURFACE_INPUT,
            theme::BORDER_INPUT,
            theme::TEXT_MUTED,
            false,
        ),
    };

    Frame::NONE
        .fill(pill_bg)
        .stroke(Stroke::new(1.0, pill_border))
        .corner_radius(CornerRadius::same(4))
        .inner_margin(Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.label(RichText::new(pill_text).size(10.5).color(pill_fg).strong());
        });

    if can_hotpatch && !state.compile_running {
        let hp_lbl = "Entity-Hotpatch (< 1 s)";
        let hp_btn = egui::Button::new(RichText::new(hp_lbl).color(theme::CTA_TEXT).strong())
            .fill(theme::SUCCESS_BORDER)
            .stroke(Stroke::new(1.0, theme::SUCCESS));
        let resp = ui.add(hp_btn);
        resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, hp_lbl));
        if resp.clicked() {
            actions.push(UiAction::Action42b(UiAction42b::HotpatchEntities));
        }
    }

    // 2. Cordon-Box active toggle & draggable face-handle edit mode
    let mut cordon_active = session.is_cordon_active();
    ui.horizontal_wrapped(|ui| {
        let cb = ui.checkbox(&mut cordon_active, "Cordon-Box");
        cb.widget_info(|| WidgetInfo::labeled(Role::CheckBox, true, "Cordon-Box"));
        if cb.changed() {
            actions.push(UiAction::Action42b(UiAction42b::SetCordonActive(
                cordon_active,
            )));
        }

        let edit_lbl = if de {
            "Cordon bearbeiten"
        } else {
            "Edit Cordon"
        };
        let active = state.studio_42b.cordon_edit_mode;
        let btn = egui::Button::new(RichText::new(edit_lbl).color(if active {
            theme::TEXT_TITLE
        } else {
            theme::TEXT
        }))
        .fill(if active {
            theme::PLAY_BG
        } else {
            theme::SURFACE_INPUT
        })
        .stroke(Stroke::new(
            1.0,
            if active {
                theme::WARN
            } else {
                theme::BORDER_INPUT
            },
        ));
        let resp = ui.add(btn);
        resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, edit_lbl));
        if resp.clicked() {
            actions.push(UiAction::Action42b(UiAction42b::ToggleCordonEditMode));
        }
    });

    // 3. `.prt` Portal overlay toggle + counts + manual reload trigger
    let portal_lbl = if de {
        ".prt-Portale anzeigen"
    } else {
        "Show .prt Portals"
    };
    ui.horizontal_wrapped(|ui| {
        let cb = ui.checkbox(&mut state.studio_42b.show_portals, portal_lbl);
        cb.widget_info(|| WidgetInfo::labeled(Role::CheckBox, true, portal_lbl));
        if let Some(prt) = session.last_portals() {
            ui.label(
                RichText::new(format!(
                    "({} leafs, {} portals)",
                    prt.num_leafs, prt.num_portals
                ))
                .monospace()
                .size(10.0)
                .color(theme::ACCENT),
            );
        }
        let load_lbl = if de { "Neu laden" } else { "Reload .prt" };
        let resp = ui.small_button(load_lbl);
        resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, load_lbl));
        if resp.clicked() {
            actions.push(UiAction::Action42b(UiAction42b::LoadPortalsFile));
        }
    });
}
