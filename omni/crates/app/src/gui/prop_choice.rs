//! What the landscape generator places: one switch from "none" to "many" per kind, and a page
//! with pictures to pick the models. Whoever changes nothing gets what suits the landscape.

use egui::{
    Align2, Color32, FontId, Label, Rect, RichText, Role, ScrollArea, Sense, Stroke, StrokeKind,
    TextureHandle, Ui, WidgetInfo, pos2, vec2,
};
use omni_session::{
    GroundProp, GroundProps, LandscapeArchetype, PropAmount, PropKind, global_asset_catalog,
    known_props, usual_props,
};

use crate::gui::landscape_sheet::mini_btn;
use crate::gui::prop_pictures::{PICTURE_H, PICTURE_W, prop_pictures};
use crate::gui::studio_controls::{
    SegItem, segmented_switch, segmented_switch_named, truncate_to_width,
};
use crate::gui::theme;

pub(crate) const LABEL_W: f32 = 48.0;
const MODELS_W: f32 = 66.0;
const TILE_MIN_W: f32 = 84.0;

const fn pick(de: bool, d: &'static str, e: &'static str) -> &'static str {
    if de { d } else { e }
}

const fn kind_name(kind: PropKind, de: bool) -> &'static str {
    match kind {
        PropKind::Trees => pick(de, "Bäume", "Trees"),
        PropKind::Bushes => pick(de, "Büsche", "Bushes"),
        PropKind::Rocks => pick(de, "Felsen", "Rocks"),
        PropKind::Beach => pick(de, "Strand", "Beach"),
    }
}

/// The beach only counts where there is a sea.
fn kinds(archetype: LandscapeArchetype) -> impl Iterator<Item = PropKind> {
    PropKind::ALL
        .into_iter()
        .filter(move |k| *k != PropKind::Beach || archetype.has_sea())
}

/// Name on the left of a row of switches.
pub(crate) fn row_label(ui: &mut Ui, name: &str) {
    let text = RichText::new(name).size(11.0).color(theme::TEXT_MUTED);
    ui.allocate_ui(vec2(LABEL_W, 24.0), |ui| {
        ui.set_min_size(vec2(LABEL_W, 24.0));
        ui.add(Label::new(text).selectable(false));
    });
}

/// One switch per kind, in `columns` columns, and a button that opens the pictures.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prop_amount_rows(
    ui: &mut Ui,
    id: &str,
    cw: f32,
    columns: usize,
    props: &mut GroundProps,
    archetype: LandscapeArchetype,
    choosing: &mut Option<PropKind>,
    de: bool,
) {
    let names = [
        pick(de, "Keine", "None"),
        pick(de, "Wenige", "Few"),
        pick(de, "Normal", "Normal"),
        pick(de, "Viele", "Many"),
    ];
    let gap = 14.0;
    let col_w = ((cw - gap * (columns as f32 - 1.0)) / columns as f32).floor();
    let kinds: Vec<PropKind> = kinds(archetype).collect();
    for row in kinds.chunks(columns) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 0.0;
            for (i, &kind) in row.iter().enumerate() {
                if i > 0 {
                    ui.add_space(gap);
                }
                let name = kind_name(kind, de);
                let choice = props.get_mut(kind);
                row_label(ui, name);
                let items: [SegItem<'_>; 4] = std::array::from_fn(|k| SegItem {
                    label: names[k],
                    active: choice.amount == PropAmount::ALL[k],
                    enabled: true,
                });
                let salt = format!("{id}_{i}_{name}");
                let w = col_w - LABEL_W - MODELS_W;
                if let Some(k) = segmented_switch_named(ui, &salt, name, w, 24.0, &items) {
                    choice.amount = PropAmount::ALL[k];
                }
                ui.add_space(6.0);
                let own = !choice.models.is_empty();
                let label = if own {
                    format!(
                        "{} ({})",
                        pick(de, "Modelle", "Models"),
                        choice.models.len()
                    )
                } else {
                    pick(de, "Modelle", "Models").to_owned()
                };
                let a11y = format!("{name}: {}", pick(de, "Modelle auswählen", "Choose models"));
                if mini_btn(ui, &label, &a11y, vec2(MODELS_W - 6.0, 24.0)).clicked() {
                    *choosing = Some(kind);
                }
            }
        });
    }
}

/// Page with pictures of all models of a kind. A click switches a model on or off.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_prop_page(
    ui: &mut Ui,
    id: &str,
    cw: f32,
    max_h: f32,
    props: &mut GroundProps,
    archetype: LandscapeArchetype,
    choosing: &mut Option<PropKind>,
    palette_model: (&str, i32),
    de: bool,
) {
    let Some(kind) = *choosing else {
        return;
    };
    ui.horizontal(|ui| {
        let title = pick(de, "Modelle auswählen", "Choose models");
        ui.label(
            RichText::new(title)
                .size(14.0)
                .color(theme::TEXT_TITLE)
                .strong(),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let done = pick(de, "Fertig", "Done");
            if mini_btn(ui, done, done, vec2(64.0, 24.0)).clicked() {
                *choosing = None;
            }
        });
    });
    let tabs: Vec<PropKind> = kinds(archetype).collect();
    let items: Vec<SegItem<'_>> = tabs
        .iter()
        .map(|&k| SegItem {
            label: kind_name(k, de),
            active: k == kind,
            enabled: true,
        })
        .collect();
    if let Some(i) = segmented_switch(ui, &format!("{id}_kind"), cw, 26.0, &items) {
        *choosing = Some(tabs[i]);
    }
    let hint = pick(
        de,
        "Nur Modelle mit Häkchen werden verteilt.",
        "Only models with a check mark are placed.",
    );
    ui.label(RichText::new(hint).size(11.0).color(theme::TEXT_MUTED));

    let choice = props.get_mut(kind);
    let usual = usual_props(archetype, kind);
    let mut shown = usual.clone();
    for prop in known_props(kind)
        .into_iter()
        .chain(choice.models.iter().cloned())
    {
        if !shown.contains(&prop) {
            shown.push(prop);
        }
    }
    let pictures = prop_pictures(ui.ctx(), &shown);
    let mut active = if choice.amount == PropAmount::None {
        Vec::new()
    } else if choice.models.is_empty() {
        usual.clone()
    } else {
        choice.models.clone()
    };
    let before = active.clone();
    let gap = 6.0;
    let inner_w = cw - 10.0;
    let columns = (((inner_w + gap) / (TILE_MIN_W + gap)) as usize).max(2);
    let tile_w = ((inner_w - gap * (columns as f32 - 1.0)) / columns as f32).floor();
    ScrollArea::vertical()
        .id_salt((id, kind_name(kind, false)))
        .max_height((max_h - 138.0).max(120.0))
        .show(ui, |ui| {
            ui.set_min_width(cw);
            ui.spacing_mut().item_spacing = vec2(gap, gap);
            for (props, pics) in shown.chunks(columns).zip(pictures.chunks(columns)) {
                ui.horizontal(|ui| {
                    for (prop, pic) in props.iter().zip(pics) {
                        let on = active.contains(prop);
                        if tile(ui, tile_w, &prop_name(prop, de), pic.as_ref(), on) {
                            if on {
                                active.retain(|p| p != prop);
                            } else {
                                active.push(prop.clone());
                            }
                        }
                    }
                });
            }
        });

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        let reset = pick(de, "Passend zur Landschaft", "Match the landscape");
        if mini_btn(ui, reset, reset, vec2(136.0, 26.0)).clicked() {
            active.clone_from(&usual);
        }
        let (model, skin) = palette_model;
        let own = own_prop(model, skin);
        let stem = file_stem(model);
        let text = format!("+ {stem}");
        let font = FontId::proportional(10.5);
        let text = truncate_to_width(ui.painter(), &text, &font, 150.0);
        let tip = match &own {
            Ok(_) => pick(
                de,
                "Fügt das Modell hinzu, das unter „Aktive Palette“ als Prop gewählt ist.",
                "Adds the model that is chosen as prop in the active palette.",
            )
            .to_owned(),
            Err(why) => why.clone(),
        };
        let known = own.as_ref().is_ok_and(|p| active.contains(p));
        ui.add_enabled_ui(own.is_ok() && !known, |ui| {
            let a11y = format!("{}: {stem}", pick(de, "Eigenes Modell", "Own model"));
            let button = mini_btn(ui, &text, &a11y, vec2(110.0, 26.0));
            if button
                .on_hover_text(&tip)
                .on_disabled_hover_text(&tip)
                .clicked()
                && let Ok(prop) = own
            {
                active.push(prop);
            }
        });
    });

    if active != before {
        apply(choice, active, &usual);
    }
}

/// Stores the new selection. Nothing selected means "none"; exactly the usual models follow the
/// landscape again when it changes.
fn apply(choice: &mut omni_session::PropPick, active: Vec<GroundProp>, usual: &[GroundProp]) {
    if active.is_empty() {
        choice.amount = PropAmount::None;
        choice.models.clear();
        return;
    }
    if choice.amount == PropAmount::None {
        choice.amount = PropAmount::Normal;
    }
    let is_usual = active.len() == usual.len() && active.iter().all(|p| usual.contains(p));
    choice.models = if is_usual { Vec::new() } else { active };
}

/// The model of the palette, if the generator may place it.
fn own_prop(model: &str, skin: i32) -> Result<GroundProp, String> {
    let info = global_asset_catalog()
        .inspect_model(model)
        .ok_or_else(|| format!("{model}: ?"))?;
    if let Some(reason) = info.check_static_prop_rules(skin) {
        return Err(reason);
    }
    let reach = (0..2).map(|i| info.hull_min[i].abs().max(info.hull_max[i].abs()));
    Ok(GroundProp {
        model: model.trim().replace('\\', "/").to_ascii_lowercase(),
        skin,
        radius_hu: reach.fold(8.0, f32::max).ceil() as u32,
    })
}

fn file_stem(model: &str) -> &str {
    let name = model.rsplit(['/', '\\']).next().unwrap_or(model);
    name.strip_suffix(".mdl").unwrap_or(name)
}

fn prop_name(prop: &GroundProp, de: bool) -> String {
    let stem = file_stem(&prop.model);
    let (d, e) = match (stem, prop.skin) {
        ("rappe_fir01", _) => ("Tanne", "Fir"),
        ("rappe_fir02", _) => ("Tanne, schmal", "Fir, slim"),
        ("rappe_fir03", _) => ("Tanne, groß", "Fir, large"),
        ("rappe_fir04", _) => ("Tanne, licht", "Fir, sparse"),
        ("rappe_pine01", _) => ("Kiefer, groß", "Pine, large"),
        ("rappe_pine02", _) => ("Kiefer", "Pine"),
        ("rappe_pine_dead", _) => ("Tote Kiefer", "Dead pine"),
        ("poplar01a", _) => ("Pappel", "Poplar"),
        ("tree_orex_static", 0) => ("Laubbaum", "Leafy tree"),
        ("tree_orex_static", _) => ("Laubbaum 2", "Leafy tree 2"),
        ("palm01a", _) => ("Palme", "Palm"),
        ("palm01b", _) => ("Palme 2", "Palm 2"),
        ("palm01c", _) => ("Palmengruppe", "Palm group"),
        ("palm02a", _) => ("Kleine Palme", "Small palm"),
        ("palm02d", _) => ("Kleine Palme 2", "Small palm 2"),
        ("busha", _) => ("Busch", "Bush"),
        ("bushc", _) => ("Kleiner Busch", "Small bush"),
        ("bigbush2a", _) => ("Dichter Busch", "Dense bush"),
        ("ferna", _) => ("Farn", "Fern"),
        ("fernb", _) => ("Kleiner Farn", "Small fern"),
        ("fern", _) => ("Dschungelfarn", "Jungle fern"),
        ("desert_bush", _) => ("Wüstenbusch", "Desert bush"),
        ("rockcliff_cluster01b", _) => ("Felswand", "Cliff"),
        ("rockcliff_cluster02a", _) => ("Felsblock", "Rock mass"),
        ("rockcliff_cluster02c", _) => ("Felsblock 2", "Rock mass 2"),
        ("rockcliff_cluster03a", _) => ("Felsgruppe", "Rock group"),
        ("rockcliff_cluster03b", 2) => ("Felsgruppe 2", "Rock group 2"),
        ("rockcliff_cluster03b", _) => ("Felsgruppe, grau", "Rock group, gray"),
        ("rock_large_000", _) => ("Großer Findling", "Large boulder"),
        ("rockmedium_vara", _) => ("Stein", "Stone"),
        ("rockmedium_varb" | "rockmedium_varc", _) => ("Stein 2", "Stone 2"),
        ("driftwood_01a", _) => ("Treibholz", "Driftwood"),
        ("driftwood_clump_02a", _) => ("Treibholzhaufen", "Driftwood pile"),
        _ => return stem.to_owned(),
    };
    pick(de, d, e).to_owned()
}

fn tile(ui: &mut Ui, w: f32, name: &str, picture: Option<&TextureHandle>, on: bool) -> bool {
    let pic_h = (w * PICTURE_H as f32 / PICTURE_W as f32).floor();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, pic_h + 20.0), Sense::click());
    resp.widget_info(|| WidgetInfo::selected(Role::CheckBox, true, on, name));
    if !ui.is_rect_visible(rect) {
        return resp.clicked();
    }
    let p = ui.painter();
    let border = if on {
        Stroke::new(1.5, theme::ACCENT)
    } else if resp.hovered() {
        Stroke::new(1.0, theme::BORDER_STRONG)
    } else {
        Stroke::new(1.0, theme::BORDER_INPUT)
    };
    let fill = if resp.hovered() {
        theme::SURFACE_HOVER
    } else {
        theme::SURFACE_INPUT
    };
    p.rect(rect, theme::RADIUS_SM, fill, border, StrokeKind::Inside);
    let pic = Rect::from_min_max(rect.min, pos2(rect.right(), rect.top() + pic_h)).shrink(3.0);
    if let Some(texture) = picture {
        // The preview leaves room for turning the model, which is not needed here.
        let uv = Rect::from_min_max(pos2(0.18, 0.17), pos2(0.82, 0.83));
        let tint = if on {
            Color32::WHITE
        } else {
            Color32::from_gray(150)
        };
        p.image(texture.id(), pic, uv, tint);
    }
    let corner = Rect::from_min_size(pic.left_top() + vec2(3.0, 3.0), vec2(14.0, 14.0));
    let box_fill = if on {
        theme::ACCENT
    } else {
        theme::SURFACE_CARD
    };
    let box_line = Stroke::new(1.0, theme::BORDER_STRONG);
    p.rect(corner, 3.0, box_fill, box_line, StrokeKind::Inside);
    if on {
        let at = |x: f32, y: f32| corner.min + vec2(x, y);
        let line = Stroke::new(1.8, Color32::WHITE);
        p.line_segment([at(3.2, 7.2), at(6.0, 10.2)], line);
        p.line_segment([at(6.0, 10.2), at(11.0, 4.2)], line);
    }
    let color = if on {
        theme::TEXT_TITLE
    } else {
        theme::TEXT_MUTED
    };
    let font = FontId::proportional(10.0);
    p.text(
        pos2(rect.center().x, rect.bottom() - 10.0),
        Align2::CENTER_CENTER,
        truncate_to_width(p, name, &font, w - 8.0),
        font,
        color,
    );
    resp.on_hover_text(name).clicked()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_follows_the_landscape_until_it_differs() {
        let archetype = LandscapeArchetype::Highlands;
        let usual = usual_props(archetype, PropKind::Trees);
        let mut choice = omni_session::PropPick::default();
        let palm = known_props(PropKind::Trees)
            .into_iter()
            .find(|p| !usual.contains(p))
            .expect("another tree");
        let mut more = usual.clone();
        more.push(palm.clone());
        apply(&mut choice, more, &usual);
        assert!(choice.models.contains(&palm));
        apply(&mut choice, usual.clone(), &usual);
        assert!(choice.models.is_empty(), "back to the usual models");
        apply(&mut choice, Vec::new(), &usual);
        assert_eq!(choice.amount, PropAmount::None);
        apply(&mut choice, vec![palm], &usual);
        assert_eq!(choice.amount, PropAmount::Normal);
    }

    #[test]
    fn every_known_model_has_a_plain_name() {
        for prop in PropKind::ALL.into_iter().flat_map(known_props) {
            for de in [true, false] {
                assert_ne!(prop_name(&prop, de), file_stem(&prop.model));
            }
        }
    }
}
