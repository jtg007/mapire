use egui::{Color32, CornerRadius, PointerButton, Pos2, Rect, Sense, Stroke, StrokeKind, pos2};
use omni_session::Session;
use omni_view::{GizmoMode, SelectionState, ViewKind, ViewportLayout};
use winit::keyboard::{Key, NamedKey};

use crate::gui::i18n::Lang;
use crate::gui::look_adapter::build_selection_state;
use crate::gui::shortcuts::LogicalKey;
use crate::gui::state::{BlockShapePreset, EditMode, EditorUiState, PaneKind, ToolKind};
use crate::gui::theme;

/// Normalized pointer event captured from a Single or Quad viewport pane in `egui`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ViewportPointerEvent {
    Hover {
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    },
    Click {
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        shift: bool,
        ctrl: bool,
        alt: bool,
    },
    AltRightClick {
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        shift: bool,
    },
    DragStart {
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        shift: bool,
        ctrl: bool,
        alt: bool,
    },
    DragMove {
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        ctrl: bool,
    },
    DragEnd {
        view: ViewKind,
        norm: [f64; 2],
        aspect: f64,
        shift: bool,
        ctrl: bool,
    },
    DragCancel,
}

/// Snapshot of `EditorUiState` fields whose direct chrome edits must invalidate scene/camera.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UiStateSnapshot {
    pub tool: ToolKind,
    pub block_preset: BlockShapePreset,
    pub edit_mode: EditMode,
    pub gizmo_mode: GizmoMode,
    pub selected_face: Option<usize>,
    pub grid_size: u32,
    pub show_tool_brushes: bool,
    pub quad_view: bool,
    pub active_pane: PaneKind,
}

impl UiStateSnapshot {
    pub(crate) const fn capture(ui: &EditorUiState) -> Self {
        Self {
            tool: ui.tool,
            block_preset: ui.block_preset,
            edit_mode: ui.edit_mode,
            gizmo_mode: ui.gizmo_mode,
            selected_face: ui.selected_face,
            grid_size: ui.grid_size,
            show_tool_brushes: ui.show_tool_brushes,
            quad_view: ui.quad_view,
            active_pane: ui.active_pane,
        }
    }
}

/// Builds a fixed 2×2 `egui_tiles` Quad grid matching `ViewportLayout::Quad`.
pub(crate) fn build_quad_tile_tree() -> egui_tiles::Tree<ViewKind> {
    let mut tree = egui_tiles::Tree::new_grid(
        egui::Id::unique("omni_view_quad_tree"),
        vec![
            ViewKind::Perspective3D,
            ViewKind::TopXY,
            ViewKind::FrontXZ,
            ViewKind::SideYZ,
        ],
    );
    if let Some(root_id) = tree.root()
        && let Some(egui_tiles::Tile::Container(egui_tiles::Container::Grid(grid))) =
            tree.tiles.get_mut(root_id)
    {
        grid.layout = egui_tiles::GridLayout::Columns(2);
    }
    tree
}

/// Builds the viewport `SelectionState`, promoting a single selected Face-Mode (`3`) block or
/// brush-entity child face into `selected_faces`, and inserting `selected_sub_block_id` into
/// `selected_blocks` only for multi-block brush entities so `find_selected_editable_block` picks
/// the clicked child without affecting point entities.
pub(crate) fn build_live_selection_state(
    sess: &Session,
    ui_state: &EditorUiState,
) -> SelectionState {
    let vg_hidden = ui_state.studio_42b.cached_visgroup_hidden_ids();
    let mut sel = if vg_hidden.is_empty() {
        build_selection_state(sess.map(), sess.hidden_ids(), sess.selection_set())
    } else {
        let mut union = sess.hidden_ids().clone();
        union.extend(vg_hidden.iter().cloned());
        build_selection_state(sess.map(), &union, sess.selection_set())
    };
    if sel.selected_blocks.len() == 1
        && sel.selected_entities.is_empty()
        && ui_state.edit_mode == EditMode::Face
        && let Some(face_idx) = ui_state.selected_face
        && let Some(block_id) = sel.selected_blocks.iter().next().cloned()
    {
        sel.selected_blocks.remove(&block_id);
        sel.selected_faces.insert((block_id, face_idx));
    } else if sel.selected_entities.len() == 1
        && sel.selected_blocks.is_empty()
        && let Some(ent_id) = sel.selected_entities.iter().next().cloned()
        && let Some(ent) = sess.map().entities.iter().find(|e| e.id == ent_id)
        && ent.is_brush_entity()
    {
        let sub_bid = ui_state
            .selected_sub_block_id
            .as_deref()
            .filter(|bid| ent.blocks.iter().any(|b| b.id == *bid))
            .or_else(|| ent.blocks.first().map(|b| b.id.as_str()))
            .map(str::to_owned);
        if let Some(bid) = sub_bid {
            if ui_state.edit_mode == EditMode::Face
                && let Some(face_idx) = ui_state.selected_face
            {
                sel.selected_faces.insert((bid, face_idx));
            } else if ent.blocks.len() > 1 {
                sel.selected_blocks.insert(bid);
            }
        }
    }
    sel
}

/// Per-frame output collected while rendering Single or Quad viewport panes.
#[derive(Debug, Default)]
pub(crate) struct ViewportInputFrame {
    pub events: Vec<ViewportPointerEvent>,
    pub hovered_pane: Option<ViewKind>,
    pub panes: Vec<(ViewKind, Rect, f64)>,
    pub viewport_layer_id: Option<egui::LayerId>,
    pub viewport_outer_rect: Option<Rect>,
    pub ctrl_held: bool,
}

/// Maps a `winit` logical keyboard event to `omni`'s layout-independent `LogicalKey`.
pub(crate) fn map_winit_logical_key(key: &Key) -> Option<LogicalKey> {
    match key {
        Key::Character(ch) => ch.chars().next().map(LogicalKey::Char),
        Key::Named(NamedKey::Space) => Some(LogicalKey::Space),
        Key::Named(NamedKey::Tab) => Some(LogicalKey::Tab),
        Key::Named(NamedKey::Enter) => Some(LogicalKey::Enter),
        Key::Named(NamedKey::Delete) => Some(LogicalKey::Delete),
        Key::Named(NamedKey::Escape) => Some(LogicalKey::Escape),
        Key::Named(NamedKey::ArrowLeft) => Some(LogicalKey::ArrowLeft),
        Key::Named(NamedKey::ArrowRight) => Some(LogicalKey::ArrowRight),
        Key::Named(NamedKey::ArrowUp) => Some(LogicalKey::ArrowUp),
        Key::Named(NamedKey::ArrowDown) => Some(LogicalKey::ArrowDown),
        Key::Named(NamedKey::PageUp) => Some(LogicalKey::PageUp),
        Key::Named(NamedKey::PageDown) => Some(LogicalKey::PageDown),
        Key::Named(NamedKey::F5) => Some(LogicalKey::F5),
        Key::Named(NamedKey::F6) => Some(LogicalKey::F6),
        Key::Named(NamedKey::F9) => Some(LogicalKey::F9),
        _ => None,
    }
}

/// Intercepts non-repeat `Tab` / `Space` / `Ctrl+Space` / `Enter` / `Shift+Enter` outside text
/// inputs BEFORE `egui` sees them, so toolbar buttons never steal focus or double-activate.
pub(crate) fn intercept_non_text_shortcut(
    event: &winit::event::WindowEvent,
    mods: winit::keyboard::ModifiersState,
) -> Option<crate::gui::shortcuts::ShortcutAction> {
    let winit::event::WindowEvent::KeyboardInput {
        event: key_ev,
        is_synthetic: false,
        ..
    } = event
    else {
        return None;
    };
    if key_ev.state != winit::event::ElementState::Pressed
        || key_ev.repeat
        || mods.alt_key()
        || mods.super_key()
    {
        return None;
    }
    let ctrl = mods.control_key();
    let shift = mods.shift_key();
    match key_ev.logical_key {
        Key::Named(NamedKey::Tab) if !ctrl && !shift => {
            Some(crate::gui::shortcuts::ShortcutAction::ToggleShelf)
        }
        Key::Named(NamedKey::Space) if !ctrl && !shift => {
            Some(crate::gui::shortcuts::ShortcutAction::ViewMaximize)
        }
        Key::Named(NamedKey::Space) if ctrl && !shift => {
            Some(crate::gui::shortcuts::ShortcutAction::ViewToggleQuad)
        }
        Key::Named(NamedKey::Enter) if !ctrl && !shift => {
            Some(crate::gui::shortcuts::ShortcutAction::Confirm)
        }
        Key::Named(NamedKey::Enter) if !ctrl && shift => {
            Some(crate::gui::shortcuts::ShortcutAction::ConfirmFlip)
        }
        _ => None,
    }
}

/// Unmodified arrow / page keys as `(action, held)`, taken before `egui` moves its focus with them.
pub(crate) fn intercept_nudge_shortcut(
    event: &winit::event::WindowEvent,
    mods: winit::keyboard::ModifiersState,
) -> Option<(crate::gui::shortcuts::ShortcutAction, bool)> {
    use crate::gui::shortcuts::ShortcutAction;
    let winit::event::WindowEvent::KeyboardInput {
        event: key_ev,
        is_synthetic: false,
        ..
    } = event
    else {
        return None;
    };
    if key_ev.state != winit::event::ElementState::Pressed || !mods.is_empty() {
        return None;
    }
    let action = match map_winit_logical_key(&key_ev.logical_key)? {
        LogicalKey::ArrowLeft => ShortcutAction::NudgeLeft,
        LogicalKey::ArrowRight => ShortcutAction::NudgeRight,
        LogicalKey::ArrowUp => ShortcutAction::NudgeForward,
        LogicalKey::ArrowDown => ShortcutAction::NudgeBack,
        LogicalKey::PageUp => ShortcutAction::NudgeUp,
        LogicalKey::PageDown => ShortcutAction::NudgeDown,
        _ => return None,
    };
    Some((action, key_ev.repeat))
}

/// Converts a `ViewKind` into its matching `PaneKind`.
pub(crate) const fn pane_kind_for_view(kind: ViewKind) -> PaneKind {
    match kind {
        ViewKind::Perspective3D => PaneKind::Perspective3D,
        ViewKind::TopXY => PaneKind::TopXY,
        ViewKind::FrontXZ => PaneKind::FrontXZ,
        ViewKind::SideYZ => PaneKind::SideYZ,
    }
}

/// Converts a `PaneKind` into its matching `ViewKind`.
pub(crate) const fn view_kind_for_pane(pane: PaneKind) -> ViewKind {
    match pane {
        PaneKind::Perspective3D => ViewKind::Perspective3D,
        PaneKind::TopXY => ViewKind::TopXY,
        PaneKind::FrontXZ => ViewKind::FrontXZ,
        PaneKind::SideYZ => ViewKind::SideYZ,
    }
}

/// Renders a single interactive viewport image pane, collects pointer events, and draws the
/// translucent 2D Marquee Box-Select rectangle when active on `view`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn paint_interactive_viewport_pane(
    ui: &mut egui::Ui,
    tex_id: egui::TextureId,
    view: ViewKind,
    uv: Rect,
    quad_view: bool,
    rendered_px: Option<(u32, u32)>,
    marquee: Option<(ViewKind, [f64; 2], [f64; 2])>,
    out: &mut ViewportInputFrame,
) -> egui::Response {
    let avail = ui.available_size();
    let resp = ui.add(
        egui::Image::new(egui::load::SizedTexture::new(tex_id, avail))
            .uv(uv)
            .sense(Sense::click_and_drag()),
    );

    collect_pane_pointer_events(ui, &resp, view, quad_view, rendered_px, out);

    if let Some((m_view, p0, p1)) = marquee
        && m_view == view
    {
        paint_marquee_overlay(ui.painter(), resp.rect, p0, p1);
    }

    resp
}

fn rendered_pane_aspect(
    rect: Rect,
    view: ViewKind,
    quad_view: bool,
    rendered_px: Option<(u32, u32)>,
) -> f64 {
    if let Some((tw, th)) = rendered_px {
        if quad_view {
            if let Some((_, sub)) = ViewportLayout::Quad
                .sub_viewports(tw, th)
                .into_iter()
                .find(|(k, _)| *k == view)
            {
                return sub.aspect();
            }
        } else {
            return f64::from(tw.max(1)) / f64::from(th.max(1));
        }
    }
    f64::from(rect.width()) / f64::from(rect.height().max(1.0))
}

fn collect_pane_pointer_events(
    ui: &egui::Ui,
    resp: &egui::Response,
    view: ViewKind,
    quad_view: bool,
    rendered_px: Option<(u32, u32)>,
    out: &mut ViewportInputFrame,
) {
    let rect = resp.rect;
    if rect.width() < 2.0 || rect.height() < 2.0 {
        return;
    }
    let aspect = rendered_pane_aspect(rect, view, quad_view, rendered_px);
    let (mods, press_origin, latest_pos) = ui.input(|i| {
        (
            i.modifiers,
            i.pointer.press_origin(),
            i.pointer.interact_pos().or_else(|| i.pointer.hover_pos()),
        )
    });
    let shift = mods.shift;
    let ctrl = mods.ctrl || mods.command;
    let alt = mods.alt;
    out.ctrl_held = ctrl;
    out.viewport_layer_id = Some(ui.layer_id());
    out.viewport_outer_rect = Some(match out.viewport_outer_rect {
        Some(prev) => prev.union(rect),
        None => rect,
    });
    out.panes.push((view, rect, aspect));

    if resp.hovered() {
        out.hovered_pane = Some(view);
        if let Some(pos) = resp.hover_pos() {
            out.events.push(ViewportPointerEvent::Hover {
                view,
                norm: pos_to_norm(rect, pos),
                aspect,
                ctrl,
            });
        }
    }

    if resp.drag_started_by(PointerButton::Primary) {
        let start_pos = press_origin
            .filter(|p| rect.contains(*p))
            .or_else(|| resp.interact_pointer_pos())
            .or(latest_pos);
        if let Some(pos) = start_pos {
            out.events.push(ViewportPointerEvent::DragStart {
                view,
                norm: pos_to_norm(rect, pos),
                aspect,
                shift,
                ctrl,
                alt,
            });
        }
    }

    if resp.dragged_by(PointerButton::Primary)
        && let Some(pos) = resp.interact_pointer_pos().or(latest_pos)
    {
        out.events.push(ViewportPointerEvent::DragMove {
            view,
            norm: pos_to_norm(rect, pos),
            aspect,
            ctrl,
        });
    }

    if resp.drag_stopped_by(PointerButton::Primary) {
        if let Some(pos) = resp.interact_pointer_pos().or(latest_pos) {
            out.events.push(ViewportPointerEvent::DragEnd {
                view,
                norm: pos_to_norm(rect, pos),
                aspect,
                shift,
                ctrl,
            });
        } else {
            out.events.push(ViewportPointerEvent::DragCancel);
        }
    } else if resp.clicked_by(PointerButton::Primary)
        && let Some(pos) = resp.interact_pointer_pos().or(latest_pos)
    {
        out.events.push(ViewportPointerEvent::Click {
            view,
            norm: pos_to_norm(rect, pos),
            aspect,
            shift,
            ctrl,
            alt,
        });
    } else if resp.clicked_by(PointerButton::Secondary)
        && alt
        && let Some(pos) = resp.interact_pointer_pos().or(latest_pos)
    {
        out.events.push(ViewportPointerEvent::AltRightClick {
            view,
            norm: pos_to_norm(rect, pos),
            aspect,
            shift,
        });
    }
}

fn pos_to_norm(rect: Rect, pos: Pos2) -> [f64; 2] {
    let nx = ((pos.x - rect.left()) / rect.width().max(1.0)).clamp(0.0, 1.0);
    let ny = ((pos.y - rect.top()) / rect.height().max(1.0)).clamp(0.0, 1.0);
    [f64::from(nx), f64::from(ny)]
}

fn paint_marquee_overlay(painter: &egui::Painter, rect: Rect, p0: [f64; 2], p1: [f64; 2]) {
    let x0 = rect.left() + (p0[0].min(p1[0]) as f32) * rect.width();
    let x1 = rect.left() + (p0[0].max(p1[0]) as f32) * rect.width();
    let y0 = rect.top() + (p0[1].min(p1[1]) as f32) * rect.height();
    let y1 = rect.top() + (p0[1].max(p1[1]) as f32) * rect.height();
    if (x1 - x0).abs() < 2.0 && (y1 - y0).abs() < 2.0 {
        return;
    }
    let mrect = Rect::from_min_max(pos2(x0, y0), pos2(x1, y1));
    let fill = Color32::from_rgba_unmultiplied(
        theme::ACCENT.r(),
        theme::ACCENT.g(),
        theme::ACCENT.b(),
        0x28,
    );
    painter.rect(
        mrect,
        CornerRadius::same(2),
        fill,
        Stroke::new(1.25, theme::ACCENT),
        StrokeKind::Inside,
    );
}

/// Interactive `egui_tiles` behavior rendering all 4 Quad panes (`3D`, `Top`, `Front`, `Side`)
/// with identical mouse picking, dragging, gizmo hover, and marquee support.
pub(crate) struct QuadTileBehavior<'a> {
    pub tex_id: egui::TextureId,
    pub lang: Lang,
    pub active_pane: PaneKind,
    pub clicked_pane: &'a mut Option<PaneKind>,
    pub rendered_px: Option<(u32, u32)>,
    pub marquee: Option<(ViewKind, [f64; 2], [f64; 2])>,
    pub input: &'a mut ViewportInputFrame,
}

impl egui_tiles::Behavior<ViewKind> for QuadTileBehavior<'_> {
    fn tab_title_for_pane(&mut self, pane: &ViewKind) -> egui::WidgetText {
        quad_pane_label(*pane, self.lang).into()
    }

    fn pane_ui(
        &mut self,
        ui: &mut egui::Ui,
        _tile_id: egui_tiles::TileId,
        pane: &mut ViewKind,
    ) -> egui_tiles::UiResponse {
        let uv = match pane {
            ViewKind::Perspective3D => Rect::from_min_max(pos2(0.0, 0.0), pos2(0.5, 0.5)),
            ViewKind::TopXY => Rect::from_min_max(pos2(0.5, 0.0), pos2(1.0, 0.5)),
            ViewKind::FrontXZ => Rect::from_min_max(pos2(0.0, 0.5), pos2(0.5, 1.0)),
            ViewKind::SideYZ => Rect::from_min_max(pos2(0.5, 0.5), pos2(1.0, 1.0)),
        };
        let resp = paint_interactive_viewport_pane(
            ui,
            self.tex_id,
            *pane,
            uv,
            true,
            self.rendered_px,
            self.marquee,
            self.input,
        );
        let this_pane = pane_kind_for_view(*pane);
        let is_active = self.clicked_pane.unwrap_or(self.active_pane) == this_pane;
        paint_quad_pane_chrome(
            ui.painter(),
            resp.rect,
            quad_pane_label(*pane, self.lang),
            is_active,
        );
        if resp.clicked() || resp.drag_started() {
            *self.clicked_pane = Some(this_pane);
        }
        egui_tiles::UiResponse::None
    }
}

fn quad_pane_label(pane: ViewKind, lang: Lang) -> &'static str {
    match (pane, lang) {
        (ViewKind::Perspective3D, _) => "3D",
        (ViewKind::TopXY, Lang::De) => "Oben (XY)",
        (ViewKind::FrontXZ, Lang::De) => "Vorne (XZ)",
        (ViewKind::SideYZ, Lang::De) => "Seite (YZ)",
        (_, Lang::En) => pane.label(),
    }
}

fn paint_quad_pane_chrome(painter: &egui::Painter, rect: Rect, label: &str, active: bool) {
    if rect.width() < 48.0 || rect.height() < 32.0 {
        return;
    }
    let border_col = if active {
        theme::ACCENT
    } else {
        theme::BORDER_CARD
    };
    painter.rect_stroke(
        rect,
        CornerRadius::ZERO,
        Stroke::new(if active { 1.5 } else { 1.0 }, border_col),
        StrokeKind::Inside,
    );
    let text_col = if active {
        theme::ACCENT
    } else {
        theme::TEXT_MUTED
    };
    let galley =
        painter.layout_no_wrap(label.to_owned(), egui::FontId::proportional(10.5), text_col);
    let pad = egui::vec2(6.0, 2.0);
    let size = galley.size() + pad * 2.0;
    let badge = Rect::from_min_size(
        pos2(rect.right() - size.x - 6.0, rect.bottom() - size.y - 6.0),
        size,
    );
    painter.rect(
        badge,
        CornerRadius::same(4),
        theme::HUD_BG,
        Stroke::new(1.0, border_col),
        StrokeKind::Inside,
    );
    painter.galley(badge.min + pad, galley, text_col);
}
