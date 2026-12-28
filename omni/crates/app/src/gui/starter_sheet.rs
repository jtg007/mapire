//! Inline start map selection: ground with preview picture, map size and sky, then one click.

use std::collections::BTreeMap;

use egui::{
    Align, Align2, Button, Color32, ColorImage, FontId, Frame, Layout, Margin, Rect, RichText,
    Role, Sense, Stroke, StrokeKind, TextureHandle, TextureOptions, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{
    AtmospherePreset, GroundProps, LandscapeArchetype, PropKind, StarterGround, StarterOptions,
    StarterSize, starter_preview,
};

use crate::gui::chrome::UiAction;
use crate::gui::i18n::Lang;
use crate::gui::landscape_sheet::mini_btn;
use crate::gui::prop_choice::{LABEL_W, draw_prop_page, prop_amount_rows, row_label};
use crate::gui::state::EditorUiState;
use crate::gui::studio_controls::{SegItem, segmented_switch, truncate_to_width};
use crate::gui::theme;

const SHEET_W: f32 = 624.0;
/// Title, size, sky, note and buttons around the pictures.
const CONTROLS_H: f32 = 232.0;
const PREVIEW_PX: usize = 132;
// The colors of the flags in the game.
const BE_COLOR: Color32 = Color32::from_rgb(0x4C, 0x9B, 0xF5);
const NF_COLOR: Color32 = Color32::from_rgb(0xE0, 0x56, 0x4E);

/// What the selection currently shows. `ground: None` is the empty map.
#[derive(Debug, Clone, PartialEq)]
pub struct StarterSheetState {
    pub open: bool,
    pub ground: Option<StarterGround>,
    pub size: StarterSize,
    pub sky: Option<AtmospherePreset>,
    pub seed: u64,
    pub props: GroundProps,
    /// Kind whose models are being picked.
    pub choosing: Option<PropKind>,
    /// Once the user picked a size it stays; before that each ground suggests its own.
    pub size_chosen: bool,
}

impl Default for StarterSheetState {
    fn default() -> Self {
        let o = StarterOptions::default();
        Self {
            open: false,
            ground: Some(o.ground),
            size: o.size,
            sky: o.sky,
            seed: o.seed,
            props: o.props,
            choosing: None,
            size_chosen: false,
        }
    }
}

impl StarterSheetState {
    pub fn select(&mut self, ground: Option<StarterGround>) {
        self.ground = ground;
        if let Some(g) = ground
            && !self.size_chosen
        {
            self.size = g.suggested_size();
        }
    }

    pub fn options_for(&self, ground: StarterGround) -> StarterOptions {
        StarterOptions {
            ground,
            size: if self.size_chosen || self.ground == Some(ground) {
                self.size
            } else {
                ground.suggested_size()
            },
            sky: self.sky,
            seed: self.seed,
            props: self.props.clone(),
        }
    }

    fn create_action(&self) -> UiAction {
        self.ground.map_or(UiAction::NewEmptyMap, |g| {
            UiAction::CreateStarter(self.options_for(g))
        })
    }
}

const fn ground_text(ground: Option<StarterGround>, de: bool) -> (&'static str, &'static str) {
    use LandscapeArchetype as A;
    let Some(ground) = ground else {
        return if de {
            ("Leere Karte", "Alles selbst bauen")
        } else {
            ("Empty map", "Build everything yourself")
        };
    };
    match (ground, de) {
        (StarterGround::Flat, true) => ("Flache Arena", "Messraster, schnell testen"),
        (StarterGround::Flat, false) => ("Flat arena", "Measuring grid, quick tests"),
        (StarterGround::Landscape(A::Highlands), true) => ("Hochland", "Grüne Hügel mit Pässen"),
        (StarterGround::Landscape(A::Highlands), false) => ("Highlands", "Green hills and passes"),
        (StarterGround::Landscape(A::Canyon), true) => ("Schlucht", "Enge Route, hohe Wände"),
        (StarterGround::Landscape(A::Canyon), false) => ("Canyon", "Narrow route, high walls"),
        (StarterGround::Landscape(A::Coast), true) => ("Küste", "Strand, Meer, Hinterland"),
        (StarterGround::Landscape(A::Coast), false) => ("Coast", "Beach, sea, hinterland"),
        (StarterGround::Landscape(A::Islands), true) => ("Inseln", "Landbrücken und Wasser"),
        (StarterGround::Landscape(A::Islands), false) => ("Islands", "Land bridges and water"),
        (StarterGround::Landscape(A::Mesa), true) => ("Tafelberg", "Rote Stufen, freie Mitte"),
        (StarterGround::Landscape(A::Mesa), false) => ("Mesa", "Red terraces, open middle"),
        (StarterGround::Landscape(A::MountainFortress), true) => {
            ("Bergfestung", "Hochburg in der Mitte")
        }
        (StarterGround::Landscape(A::MountainFortress), false) => {
            ("Mountain fortress", "Citadel in the middle")
        }
    }
}

pub(crate) fn draw_starter_sheet(
    ctx: &egui::Context,
    panel_rect: Rect,
    state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
) {
    if !state.starter.open {
        return;
    }
    if !state.show_search && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        // First back from the models to the maps, then close.
        if state.starter.choosing.take().is_none() {
            state.starter.open = false;
            return;
        }
    }
    let w = SHEET_W.min((panel_rect.width() - 24.0).max(300.0));
    let max_h = (panel_rect.height() - 64.0).max(200.0);
    let x = (panel_rect.center().x - w * 0.5).max(panel_rect.left() + 12.0);
    egui::Area::new(egui::Id::unique("omni_starter_sheet"))
        .fixed_pos(pos2(x, panel_rect.top() + 48.0))
        .order(egui::Order::Foreground)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_height(max_h);
            Frame::NONE
                .fill(theme::SURFACE_CARD)
                .stroke(Stroke::new(1.0, theme::BORDER_STRONG))
                .corner_radius(theme::RADIUS_MD)
                .inner_margin(Margin::same(14))
                .show(ui, |ui| {
                    let cw = w - 28.0;
                    ui.set_width(cw);
                    draw_body(ui, cw, max_h - 28.0, state, actions);
                });
        });
}

fn draw_body(
    ui: &mut Ui,
    cw: f32,
    max_h: f32,
    state: &mut EditorUiState,
    actions: &mut Vec<UiAction>,
) {
    let de = state.lang == Lang::De;
    let t = |d: &'static str, e: &'static str| if de { d } else { e };
    let st = &mut state.starter;
    ui.spacing_mut().item_spacing.y = 6.0;
    if let Some(StarterGround::Landscape(archetype)) = st.ground
        && st.choosing.is_some()
    {
        let palette = (state.active_prop_model.as_str(), state.active_prop_skin);
        let (props, choosing) = (&mut st.props, &mut st.choosing);
        let id = "omni_starter_models";
        draw_prop_page(ui, id, cw, max_h, props, archetype, choosing, palette, de);
        return;
    }
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(t("Startkarte wählen", "Choose a starting map"))
                .size(14.0)
                .color(theme::TEXT_TITLE)
                .strong(),
        );
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            if mini_btn(ui, "X", t("Schließen", "Close"), vec2(24.0, 22.0)).clicked() {
                st.open = false;
            }
        });
    });

    // Only the pictures scroll in small windows; the button below stays in view.
    let controls_h = match st.ground {
        Some(StarterGround::Landscape(_)) => CONTROLS_H,
        Some(StarterGround::Flat) => 164.0,
        None => 84.0,
    };
    egui::ScrollArea::vertical()
        .id_salt("omni_starter_scroll")
        .max_height((max_h - controls_h).max(120.0))
        .show(ui, |ui| draw_ground_tiles(ui, cw, st, de));

    if let Some(ground) = st.ground {
        let sizes = StarterSize::ALL.map(|s| {
            let name = match s {
                StarterSize::Small => t("Klein", "Small"),
                StarterSize::Medium => t("Mittel", "Medium"),
                StarterSize::Large => t("Groß", "Large"),
                StarterSize::Huge => t("Riesig", "Huge"),
            };
            // Source: 1 HU = 1 inch.
            let label = format!("{name} · {:.0} m", ground.span_hu(s) * 0.0254);
            (label, st.size == s)
        });
        let items = sizes.each_ref().map(|(l, on)| seg(l, *on));
        if let Some(i) = labelled_switch(ui, t("Größe", "Size"), cw, &items) {
            st.size = StarterSize::ALL[i];
            st.size_chosen = true;
        }

        const SKIES: [Option<AtmospherePreset>; 5] = [
            None,
            Some(AtmospherePreset::AlpineNoon),
            Some(AtmospherePreset::OvercastTactical),
            Some(AtmospherePreset::DuskAssault),
            Some(AtmospherePreset::DesertSun),
        ];
        let names = [
            t("Passend", "Matching"),
            t("Mittag", "Noon"),
            t("Bedeckt", "Overcast"),
            t("Dämmerung", "Dusk"),
            t("Wüste", "Desert"),
        ];
        let items: [SegItem; 5] = std::array::from_fn(|i| seg(names[i], st.sky == SKIES[i]));
        if let Some(i) = labelled_switch(ui, t("Himmel", "Sky"), cw, &items) {
            st.sky = SKIES[i];
        }
        if let StarterGround::Landscape(archetype) = ground {
            let (props, choosing) = (&mut st.props, &mut st.choosing);
            prop_amount_rows(ui, "omni_starter", cw, 2, props, archetype, choosing, de);
        }
        ui.add_space(2.0);
        let note = match ground {
            StarterGround::Flat => t(
                "Rohbau zum Weiterbauen: beide Basen in gegenüberliegenden Ecken und Rohstoffe.",
                "A shell to build on: both bases in opposite corners and resources.",
            ),
            StarterGround::Landscape(_) => t(
                "Rohbau zum Weiterbauen: beide Basen in gegenüberliegenden Ecken, Wege, Rohstoffe, Pflanzen.",
                "A shell to build on: both bases in opposite corners, routes, resources, plants.",
            ),
        };
        ui.label(RichText::new(note).size(11.0).color(theme::TEXT_MUTED));
    }

    let mut create = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;
        let landscape = matches!(st.ground, Some(StarterGround::Landscape(_)));
        let shuffle = t("Gelände neu würfeln", "Shuffle terrain");
        let left = if landscape { 168.0 } else { 0.0 };
        if landscape && mini_btn(ui, shuffle, shuffle, vec2(left - 8.0, 32.0)).clicked() {
            st.seed = st.seed % 9973 + 1;
        }
        let label = t("Karte erstellen", "Create map");
        let resp = ui.add(
            Button::new(
                RichText::new(label)
                    .size(12.5)
                    .color(theme::PLAY_TEXT)
                    .strong(),
            )
            .fill(theme::PLAY_BG)
            .stroke(Stroke::new(1.0, theme::PLAY_BORDER))
            .corner_radius(theme::RADIUS_SM)
            .min_size(vec2(cw - left, 32.0)),
        );
        resp.widget_info(|| WidgetInfo::labeled(Role::Button, true, label));
        create = crate::gui::help_tips::with_help_tip(resp, ui, label).clicked();
    });
    if create {
        actions.push(st.create_action());
        st.open = false;
    }
}

/// The name stands on the left, which leaves more room for the pictures than a line of its own.
fn labelled_switch(ui: &mut Ui, name: &str, cw: f32, items: &[SegItem<'_>]) -> Option<usize> {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        row_label(ui, name);
        segmented_switch(ui, name, cw - LABEL_W, 24.0, items)
    })
    .inner
}

fn seg(label: &str, active: bool) -> SegItem<'_> {
    SegItem {
        label,
        active,
        enabled: true,
    }
}

fn draw_ground_tiles(ui: &mut Ui, cw: f32, st: &mut StarterSheetState, de: bool) {
    const COLS: usize = 4;
    let gap = 8.0;
    let tile_w = ((cw - gap * (COLS as f32 - 1.0)) / COLS as f32).floor();
    let tiles: Vec<Option<StarterGround>> = StarterGround::ALL
        .into_iter()
        .map(Some)
        .chain([None])
        .collect();
    // At most one new picture per frame keeps the sheet responsive while they appear.
    let mut budget = 1;
    for row in tiles.chunks(COLS) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for &ground in row {
                let picture =
                    ground.and_then(|g| preview_texture(ui.ctx(), &st.options_for(g), &mut budget));
                if ground_tile(ui, tile_w, ground, picture, st.ground == ground, de) {
                    st.select(ground);
                }
            }
        });
    }
}

#[derive(Clone)]
struct PreviewPicture {
    texture: TextureHandle,
    bases: [[f32; 2]; 2],
    nodes: Vec<[f32; 2]>,
}

type PreviewCache = BTreeMap<String, Option<PreviewPicture>>;

fn preview_texture(
    ctx: &egui::Context,
    opts: &StarterOptions,
    budget: &mut usize,
) -> Option<PreviewPicture> {
    let id = egui::Id::unique("omni_starter_previews");
    // The sky does not change the picture.
    let key = format!("{}:{}:{}", opts.ground.slug(), opts.size.slug(), opts.seed);
    let known = ctx.data_mut(|d| {
        d.get_temp_mut_or_default::<PreviewCache>(id)
            .get(&key)
            .cloned()
    });
    if let Some(known) = known {
        return known;
    }
    if *budget == 0 {
        ctx.request_repaint();
        return None;
    }
    *budget -= 1;
    let picture = starter_preview(opts, PREVIEW_PX).ok().map(|p| {
        let img = ColorImage::from_rgba_unmultiplied([p.size, p.size], &p.rgba);
        PreviewPicture {
            texture: ctx.load_texture(format!("starter_{key}"), img, TextureOptions::LINEAR),
            bases: p.bases,
            nodes: p.nodes,
        }
    });
    ctx.data_mut(|d| {
        let cache = d.get_temp_mut_or_default::<PreviewCache>(id);
        if cache.len() >= 48 {
            cache.clear();
        }
        cache.insert(key, picture.clone());
    });
    picture
}

fn ground_tile(
    ui: &mut Ui,
    w: f32,
    ground: Option<StarterGround>,
    picture: Option<PreviewPicture>,
    selected: bool,
    de: bool,
) -> bool {
    let (title, sub) = ground_text(ground, de);
    let pic_h = (w - 8.0).min(104.0);
    let (rect, resp) = ui.allocate_exact_size(vec2(w, pic_h + 40.0), Sense::click());
    resp.widget_info(|| WidgetInfo::selected(Role::Button, true, selected, title));
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let (bg, border) = if selected {
            (theme::SURFACE_HOVER, Stroke::new(2.0, theme::ACCENT))
        } else if resp.hovered() {
            (theme::SURFACE_HOVER, Stroke::new(1.0, theme::BORDER_STRONG))
        } else {
            (theme::SURFACE_INPUT, Stroke::new(1.0, theme::BORDER_INPUT))
        };
        p.rect(rect, theme::RADIUS_SM, bg, border, StrokeKind::Inside);
        let pic = Rect::from_min_size(rect.min + vec2(4.0, 4.0), vec2(w - 8.0, pic_h));
        p.rect_filled(pic, theme::RADIUS_SM, theme::SURFACE_CARD);
        if let Some(pp) = &picture {
            // Fill the tile width; crop the picture evenly at top and bottom.
            let cut = (1.0 - pic.height() / pic.width()).max(0.0) * 0.5;
            let uv = Rect::from_min_max(pos2(0.0, cut), pos2(1.0, 1.0 - cut));
            p.image(pp.texture.id(), pic, uv, Color32::WHITE);
            let at = |q: [f32; 2]| {
                pos2(
                    pic.left() + q[0] * pic.width(),
                    pic.top() + (q[1] - cut) / (1.0 - 2.0 * cut) * pic.height(),
                )
            };
            for &n in &pp.nodes {
                p.circle(at(n), 2.5, Color32::WHITE, Stroke::new(1.0, Color32::BLACK));
            }
            for (base, (color, tag)) in pp
                .bases
                .into_iter()
                .zip([(BE_COLOR, "BE"), (NF_COLOR, "NF")])
            {
                p.circle(at(base), 9.0, color, Stroke::new(1.5, Color32::WHITE));
                p.text(
                    at(base),
                    Align2::CENTER_CENTER,
                    tag,
                    FontId::proportional(8.5),
                    Color32::WHITE,
                );
            }
        } else if ground.is_none() {
            let c = pic.center();
            let s = Stroke::new(1.5, theme::TEXT_SUBTLE);
            p.line_segment([c - vec2(10.0, 0.0), c + vec2(10.0, 0.0)], s);
            p.line_segment([c - vec2(0.0, 10.0), c + vec2(0.0, 10.0)], s);
        }
        let tx = rect.left() + 8.0;
        let max_w = w - 14.0;
        for (text, size, color, y) in [
            (title, 12.0, theme::TEXT_TITLE, 14.0),
            (sub, 10.0, theme::TEXT_MUTED, 30.0),
        ] {
            let font = FontId::proportional(size);
            p.text(
                pos2(tx, pic.bottom() + y),
                Align2::LEFT_CENTER,
                truncate_to_width(p, text, &font, max_w),
                font,
                color,
            );
        }
    }
    resp.on_hover_text(format!("{title} - {sub}")).clicked()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_follows_the_ground_until_the_user_picks_one() {
        let mut st = StarterSheetState::default();
        assert_eq!(st.size, StarterSize::Small);
        st.select(Some(StarterGround::ALL[1]));
        assert_eq!(st.size, StarterSize::Large);
        st.size = StarterSize::Huge;
        st.size_chosen = true;
        st.select(Some(StarterGround::Flat));
        assert_eq!(st.size, StarterSize::Huge);
        st.select(None);
        assert_eq!(st.create_action(), UiAction::NewEmptyMap);
    }
}
