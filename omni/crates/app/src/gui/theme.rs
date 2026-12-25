use egui::{Color32, CornerRadius, Frame, Margin, Stroke, Style, Visuals, epaint::Shadow};

/// 4-Level Studio Surface Elevation ("Terrain Forge" AAA dark palette).
/// L0: Deep viewport canvas; L1: Flat chrome; L2: Studio cards; L3: Recessed inputs.
pub const BG: Color32 = Color32::from_rgb(0x10, 0x12, 0x16);
pub const CANVAS: Color32 = Color32::from_rgb(0x10, 0x12, 0x16);
pub const MENU_BAR_BG: Color32 = Color32::from_rgb(0x12, 0x14, 0x18);
pub const MENU_BAR_BORDER: Color32 = Color32::from_rgb(0x23, 0x27, 0x30);
pub const MENU_POPUP_BG: Color32 = Color32::from_rgb(0x19, 0x1c, 0x23);
pub const SURFACE: Color32 = Color32::from_rgb(0x16, 0x18, 0x1d);
pub const SURFACE_CARD: Color32 = Color32::from_rgb(0x1d, 0x20, 0x27);
pub const SURFACE_RAISED: Color32 = Color32::from_rgb(0x1d, 0x20, 0x27);
pub const SURFACE_INPUT: Color32 = Color32::from_rgb(0x12, 0x14, 0x19);
pub const SURFACE_HOVER: Color32 = Color32::from_rgb(0x23, 0x27, 0x31);
pub const SURFACE_ACTIVE: Color32 = Color32::from_rgb(0x29, 0x2e, 0x3a);

/// Hairline structural borders.
pub const BORDER: Color32 = Color32::from_rgb(0x25, 0x29, 0x32);
pub const BORDER_CARD: Color32 = Color32::from_rgb(0x2a, 0x2f, 0x3a);
pub const BORDER_INPUT: Color32 = Color32::from_rgb(0x28, 0x2d, 0x38);
pub const BORDER_STRONG: Color32 = Color32::from_rgb(0x3a, 0x41, 0x50);

/// Crisp typography hierarchy.
pub const TEXT_TITLE: Color32 = Color32::from_rgb(0xee, 0xf1, 0xf6);
pub const TEXT: Color32 = Color32::from_rgb(0xcf, 0xd6, 0xe2);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(0x7d, 0x85, 0x94);
pub const TEXT_SUBTLE: Color32 = Color32::from_rgb(0x6a, 0x72, 0x80);

/// Brenodi Steel-Blue primary accent & soft tints (premultiplied RGBA).
pub const ACCENT: Color32 = Color32::from_rgb(0x5c, 0x9c, 0xe6);
pub const ACCENT_HOVER: Color32 = Color32::from_rgb(0x75, 0xb0, 0xf2);
pub const ACCENT_SOFT: Color32 = Color32::from_rgba_premultiplied(0x0e, 0x17, 0x22, 0x26);
pub const ACCENT_SOFT_HOVER: Color32 = Color32::from_rgba_premultiplied(0x14, 0x22, 0x33, 0x38);
pub const ACCENT_TEXT: Color32 = Color32::from_rgb(0x0d, 0x12, 0x19);

/// Signature Brenodi Play Pill & Filled Studio CTA.
pub const PLAY_BG: Color32 = Color32::from_rgba_premultiplied(0x11, 0x1c, 0x29, 0x2e);
pub const PLAY_BG_HOVER: Color32 = Color32::from_rgba_premultiplied(0x19, 0x2a, 0x3e, 0x45);
pub const PLAY_BORDER: Color32 = Color32::from_rgb(0x41, 0x72, 0xa8);
pub const PLAY_TEXT: Color32 = Color32::from_rgb(0xe2, 0xf0, 0xff);
pub const CTA_FILL: Color32 = Color32::from_rgb(0x28, 0x5f, 0xa3);
pub const CTA_FILL_HOVER: Color32 = Color32::from_rgb(0x33, 0x72, 0xbf);
pub const CTA_BORDER: Color32 = Color32::from_rgb(0x68, 0xa8, 0xf2);
pub const CTA_TEXT: Color32 = Color32::from_rgb(0xf4, 0xf8, 0xff);

/// Semantic status colors & tinted badge surfaces.
pub const SUCCESS: Color32 = Color32::from_rgb(0x5e, 0xc2, 0x85);
pub const SUCCESS_BG: Color32 = Color32::from_rgba_premultiplied(0x0d, 0x1b, 0x13, 0x24);
pub const SUCCESS_BORDER: Color32 = Color32::from_rgb(0x34, 0x6f, 0x4c);
pub const SUCCESS_TEXT: Color32 = Color32::from_rgb(0x98, 0xe6, 0xb5);

pub const WARN: Color32 = Color32::from_rgb(0xe5, 0xa9, 0x4c);
pub const WARN_BG: Color32 = Color32::from_rgba_premultiplied(0x22, 0x19, 0x0b, 0x26);
pub const WARN_BORDER: Color32 = Color32::from_rgb(0x8e, 0x67, 0x2b);
pub const WARN_TEXT: Color32 = Color32::from_rgb(0xf6, 0xd0, 0x89);

pub const ERROR: Color32 = Color32::from_rgb(0xdc, 0x57, 0x5c);
pub const ERROR_BG: Color32 = Color32::from_rgba_premultiplied(0x23, 0x0e, 0x0f, 0x29);
pub const ERROR_BORDER: Color32 = Color32::from_rgb(0x8c, 0x35, 0x3a);
pub const ERROR_TEXT: Color32 = Color32::from_rgb(0xf7, 0xa8, 0xac);

/// Transform axis colors (X crimson, Y emerald, Z Brenodi blue).
pub const AXIS_X: Color32 = ERROR;
pub const AXIS_Y: Color32 = SUCCESS;
pub const AXIS_Z: Color32 = ACCENT;

/// Frosted viewport HUD surface & subtle border.
pub const HUD_BG: Color32 = Color32::from_rgba_premultiplied(0x0e, 0x10, 0x14, 0xd8);
pub const HUD_BORDER: Color32 = Color32::from_rgba_premultiplied(0x1a, 0x1a, 0x1a, 0x1a);

pub const RADIUS_SM: CornerRadius = CornerRadius::same(4);
pub const RADIUS_MD: CornerRadius = CornerRadius::same(6);
pub const RADIUS_PILL: CornerRadius = CornerRadius::same(10);

/// Standard L2 studio card frame (`#1d2027`, 1px `#2a2f3a`, 6px radius, 12px pad).
pub fn studio_card_frame() -> Frame {
    Frame::NONE
        .fill(SURFACE_CARD)
        .stroke(Stroke::new(1.0, BORDER_CARD))
        .corner_radius(RADIUS_MD)
        .inner_margin(Margin::same(12))
}

/// Compact L2 studio card frame (`#1d2027`, 1px `#2a2f3a`, 6px radius, 10x8 pad).
pub fn studio_accordion_frame() -> Frame {
    Frame::NONE
        .fill(SURFACE_CARD)
        .stroke(Stroke::new(1.0, BORDER_CARD))
        .corner_radius(RADIUS_MD)
        .inner_margin(Margin::symmetric(11, 9))
}

/// Recessed L3 input / segmented container frame (`#121419`, 1px `#282d38`).
pub fn recessed_frame() -> Frame {
    Frame::NONE
        .fill(SURFACE_INPUT)
        .stroke(Stroke::new(1.0, BORDER_INPUT))
        .corner_radius(RADIUS_SM)
        .inner_margin(Margin::symmetric(6, 3))
}

/// Applies the refined Triple-A "Terrain Forge" dark studio visuals to an `egui::Context`.
pub fn apply_terrain_forge_theme(ctx: &egui::Context) {
    let mut style: Style = (*ctx.global_style()).clone();
    let mut visuals = Visuals::dark();

    visuals.dark_mode = true;
    visuals.disabled_alpha = 0.72;
    visuals.override_text_color = Some(TEXT);
    visuals.panel_fill = SURFACE;
    visuals.window_fill = MENU_POPUP_BG;
    visuals.extreme_bg_color = SURFACE_INPUT;
    visuals.faint_bg_color = SURFACE_INPUT;
    visuals.hyperlink_color = ACCENT;
    visuals.warn_fg_color = WARN;
    visuals.error_fg_color = ERROR;

    visuals.window_corner_radius = RADIUS_MD;
    visuals.window_stroke = Stroke::new(1.0, BORDER_STRONG);
    visuals.window_shadow = Shadow::NONE;
    visuals.popup_shadow = Shadow::NONE;
    visuals.menu_corner_radius = RADIUS_MD;

    visuals.selection.bg_fill = ACCENT_SOFT;
    visuals.selection.stroke = Stroke::new(1.0, ACCENT);

    visuals.widgets.noninteractive.bg_fill = SURFACE;
    visuals.widgets.noninteractive.weak_bg_fill = SURFACE;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_MUTED);
    visuals.widgets.noninteractive.corner_radius = RADIUS_SM;

    // Default buttons: clean subtle surface, hover lift, crisp border.
    visuals.widgets.inactive.bg_fill = SURFACE_INPUT;
    visuals.widgets.inactive.weak_bg_fill = Color32::TRANSPARENT;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_INPUT);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT);
    visuals.widgets.inactive.corner_radius = RADIUS_SM;

    visuals.widgets.hovered.bg_fill = SURFACE_HOVER;
    visuals.widgets.hovered.weak_bg_fill = SURFACE_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, BORDER_STRONG);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT_TITLE);
    visuals.widgets.hovered.corner_radius = RADIUS_SM;

    visuals.widgets.active.bg_fill = SURFACE_ACTIVE;
    visuals.widgets.active.weak_bg_fill = SURFACE_ACTIVE;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, TEXT_TITLE);
    visuals.widgets.active.corner_radius = RADIUS_SM;

    visuals.widgets.open.bg_fill = SURFACE_HOVER;
    visuals.widgets.open.weak_bg_fill = SURFACE_HOVER;
    visuals.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT);
    visuals.widgets.open.fg_stroke = Stroke::new(1.0, TEXT_TITLE);
    visuals.widgets.open.corner_radius = RADIUS_SM;

    style.visuals = visuals;
    style.spacing.item_spacing = egui::vec2(6.0, 6.0);
    style.spacing.button_padding = egui::vec2(8.0, 4.0);
    style.spacing.window_margin = Margin::same(10);
    style.interaction.selectable_labels = false;

    ctx.set_global_style(style);
}
