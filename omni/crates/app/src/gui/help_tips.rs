//! Central beginner-friendly ("simple, not like Hammer!") help text and tooltip engine.
//!
//! Provides plain-language German and English hover explanations for UI buttons, switches,
//! tabs, chips, sliders, checkboxes, dropdowns, and Source/Empires FGD properties/classes.

use egui::{Context, Id, Response, Ui};

use crate::gui::help_tips_chrome::chrome_tooltip;
use crate::gui::help_tips_modeling::modeling_tooltip;
use crate::gui::help_tips_pipeline::pipeline_tooltip;
use crate::gui::help_tips_world::world_tooltip;
use crate::gui::i18n::Lang;
use crate::gui::state::ToolKind;

pub use crate::gui::help_tips_fgd::fgd_property_tooltip;
pub use crate::gui::help_tips_fgd_classes::{
    fgd_class_description, fgd_spawnflag_label_and_tip, io_port_tooltip,
};

fn ctx_key() -> Id {
    Id::NULL.with("omni_active_help_ctx")
}

/// Stores the active UI language and active primary tool in `egui::Context` once per frame so
/// shared widget primitives (`segmented_switch`, `underline_tab_bar`, `chip`, `mini_btn`,
/// `checkbox`, etc.) resolve context-accurate hover tooltips without signature bloat.
pub(crate) fn set_ui_help_context(ctx: &Context, lang: Lang, tool: ToolKind) {
    ctx.data_mut(|d| d.insert_temp(ctx_key(), (lang, tool)));
}

/// Reads the current frame's `(Lang, ToolKind)` from `Ui`.
pub(crate) fn ui_help_context(ui: &Ui) -> (Lang, ToolKind) {
    ui.ctx()
        .data(|d| d.get_temp::<(Lang, ToolKind)>(ctx_key()))
        .unwrap_or((Lang::En, ToolKind::Select))
}

/// Reads the current frame's UI language from `Ui` (defaults to [`Lang::En`] in isolated tests).
pub(crate) fn ui_help_lang(ui: &Ui) -> Lang {
    ui_help_context(ui).0
}

/// Attaches a beginner-friendly hover tooltip (and disabled hover fallback) for `label` when known.
pub(crate) fn with_help_tip(resp: Response, ui: &Ui, label: &str) -> Response {
    let (lang, tool) = ui_help_context(ui);
    if let Some(tip) = control_help_tooltip_for_tool(label, lang, Some(tool)) {
        if resp.enabled() {
            resp.on_hover_text(tip)
        } else {
            resp.on_disabled_hover_text(tip)
        }
    } else {
        resp
    }
}

/// Looks up a plain-language beginner tooltip for any UI control `label` in `lang`.
pub fn control_help_tooltip(label: &str, lang: Lang) -> Option<&'static str> {
    control_help_tooltip_for_tool(label, lang, None)
}

/// Tool-aware tooltip resolver disambiguating shared short labels (`"Box"`, `"Clip"`, `"Boden"`,
/// `"Polygon"`) across Block, Terrain, Zones, Chalk, and Selection modes.
pub fn control_help_tooltip_for_tool(
    label: &str,
    lang: Lang,
    tool: Option<ToolKind>,
) -> Option<&'static str> {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return None;
    }
    let de = lang == Lang::De;
    // Check dynamic patterns BEFORE stripping `" · "` so `"Mittel · 333 m"` resolves as Starter
    // Map Size rather than Prop Fade `"Mittel"`.
    if let Some(dyn_hit) = lookup_dynamic_pattern(trimmed, de) {
        return Some(dyn_hit);
    }
    if let Some(tool_kind) = tool
        && let Some(scoped) = lookup_tool_scoped(trimmed, tool_kind, de)
    {
        return Some(scoped);
    }
    if let Some(exact) = lookup_static(trimmed, de) {
        return Some(exact);
    }
    // Strip trailing shortcut keycaps like `"Objekt  4"` or `"Konvex verschmelzen  Strg+M"`.
    if let Some((head, _)) = trimmed.split_once("  ") {
        let h = head.trim();
        if let Some(tool_kind) = tool
            && let Some(scoped) = lookup_tool_scoped(h, tool_kind, de)
        {
            return Some(scoped);
        }
        if let Some(hit) = lookup_static(h, de) {
            return Some(hit);
        }
    }
    // Strip `" · ..."` suffixes like `"Stopp · vbsp"`.
    if let Some((head, _)) = trimmed.split_once(" · ")
        && let Some(hit) = lookup_static(head.trim(), de)
    {
        return Some(hit);
    }
    // Strip trailing count parentheses like `"Brushes backen (4)"` or `"Bake Brushes (5)"`.
    if let Some((head, rest)) = trimmed.rsplit_once(" (")
        && rest.ends_with(')')
        && rest[..rest.len() - 1]
            .chars()
            .all(|c| c.is_ascii_digit() || c == 'N')
        && let Some(hit) = lookup_static(head.trim(), de)
    {
        return Some(hit);
    }
    None
}

fn lookup_tool_scoped(label: &str, tool: ToolKind, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    match (tool, label) {
        (ToolKind::Block, "Wand" | "Wall") => pick(
            "Aufrechte Wand: Ziehe im 3D-Fenster eine Mauer mit voreingestellter Wandhöhe und Wandstärke auf.",
            "Vertical wall preset: Drag in the 3D view to draw a wall with preset height and thickness.",
        ),
        (ToolKind::Block, "Boden" | "Floor") => pick(
            "Flache Boden- oder Deckenplatte: Ziehe im 3D-Fenster eine ebene Platte mit fester Stärke auf.",
            "Flat floor or ceiling slab: Drag in the 3D view to create a level slab of preset thickness.",
        ),
        (ToolKind::Block, "Raum" | "Room") => pick(
            "Kompletter dichter Raum aus 6 Blöcken (Boden, Decke, 4 Wände) in einem einzigen Mauszug.",
            "Complete watertight 6-brush room (floor, ceiling, and 4 walls) drawn in a single drag.",
        ),
        (ToolKind::Block, "Polygon") => pick(
            "Freier Mehrpunkt-Block: Klicke nacheinander Eckpunkte im 3D-Fenster und drücke Enter, um einen mehreckigen Raum- oder Felsblock zu bauen.",
            "Freeform multi-corner solid: Click corner points in 3D and press Enter to extrude a convex polygon brush.",
        ),
        (ToolKind::Terrain, "Boden" | "Ground") => pick(
            "Boden formen & bemalen: Nutzt die 9 Gelände-Pinsel darunter (Heben, Glätten, Rampe, Textur-Mischung).",
            "Sculpt & paint ground: Uses the 9 terrain sculpting and texture-blending brushes below.",
        ),
        (ToolKind::Zones, "Clip") => pick(
            "Unsichtbare Bewegungs- und Kugelsperren (Clip, Spieler-Clip, Kugelsperre) filtern oder auswählen.",
            "Invisible movement and bullet barriers (Clip, Player Clip, Block Bullets).",
        ),
        (ToolKind::Zones, "Empires") => pick(
            "Empires-Spielzonen filtern: Commander-/Pionier-Bauverbote, Minen-Sperre, Schadenszone, Fahrzeug-Reparatur & Spawn.",
            "Filter to Empires gameplay zones: Commander/Engineer build restrictions, mine bans, vehicle repair & spawn.",
        ),
        (ToolKind::Zones, "Bot") => pick(
            "KI-Bot-Wegzonen filtern: Bereiche bevorzugen, meiden oder für die Bot-Wegsuche sperren.",
            "Filter to AI bot navigation zones: Prefer routes, avoid hazards, or block bot pathfinding.",
        ),
        (ToolKind::Zones, "Box") => pick(
            "Rechteckige Kasten-Zone: Einfach im 3D- oder 2D-Fenster mit gedrückter Maustaste aufziehen.",
            "Rectangular box zone: Drag directly in the 3D or 2D viewport to draw.",
        ),
        (ToolKind::Zones, "Polygon") => pick(
            "Freie Mehrpunkt-Zone: Klicke Eckpunkte im 3D-Fenster und drücke Enter (oder Fertigstellen) für schräge Dach- oder Flusszonen.",
            "Freeform multi-point zone: Click corner points in 3D and press Enter (or Finish) to trace angled roofs or zones.",
        ),
        (ToolKind::Chalk, "Punkt" | "Pin") => pick(
            "Einzelnen 3D-Kreide-Pin mit Notiztext direkt auf eine Stelle in der Karte setzen.",
            "Place a single 3D Chalk pin with a note right onto a spot in the map.",
        ),
        (ToolKind::Chalk, "Box") => pick(
            "Farbigen 3D-Kreide-Rahmen aufziehen, um einen ganzen Umbau-Bereich für dich oder den KI-Agenten zu markieren.",
            "Drag a colored 3D Chalk bounding box to mark an entire area for yourself or the AI agent.",
        ),
        (ToolKind::Chalk, "Pfeil" | "Arrow") => pick(
            "3D-Kreide-Richtungspfeil von Start nach Ziel ziehen (z. B. für Angriffswege oder Straßenwünsche).",
            "Draw a 3D Chalk directional arrow from start to end (e.g. to sketch attack routes or road requests).",
        ),
        _ => None,
    }
}

fn lookup_static(label: &str, de: bool) -> Option<&'static str> {
    chrome_tooltip(label, de)
        .or_else(|| modeling_tooltip(label, de))
        .or_else(|| world_tooltip(label, de))
        .or_else(|| pipeline_tooltip(label, de))
}

fn lookup_dynamic_pattern(s: &str, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    if let Some((head, tail)) = s.split_once(" · ")
        && tail.ends_with(" m")
        && matches!(
            head.trim(),
            "Klein" | "Mittel" | "Groß" | "Riesig" | "Small" | "Medium" | "Large" | "Huge"
        )
    {
        return pick(
            "Seitenlänge des spielbaren Schlachtfelds der neuen Startkarte in Metern (Klein für Infanterie-Gefechte, Groß/Riesig für Panzer-Schlachten).",
            "Playable battlefield span of the new starter map in meters (Small for infantry skirmishes, Large/Huge for full tank warfare).",
        );
    }
    if s.starts_with("Stopp · ") || s.starts_with("Cancel · ") {
        return pick(
            "Laufende Karten-Übersetzung sofort sauber abbrechen.",
            "Cleanly stop the currently running map compile.",
        );
    }
    if s.starts_with("Raster:") || s.starts_with("Snap:") {
        return pick(
            "Raster-Schrittweite in Einheiten (16 HU ~ 40 cm). Klick schaltet weiter, `,` und `.` machen feiner/gröber, Strg halten bewegt frei ohne Raster.",
            "Grid snap step in units (16 HU ~ 40 cm). Click to cycle, `,` and `.` step finer/coarser, or hold Ctrl while dragging for free movement.",
        );
    }
    if (s.starts_with("Auf ") && s.ends_with("Auswahl anwenden"))
        || (s.starts_with("Apply to ") && s.ends_with("selected"))
    {
        return pick(
            "Legt das gewählte Material (oder den Effekt) sofort auf deine aktuelle Auswahl im 3D-Fenster.",
            "Applies the chosen material (or effect) directly onto your current selection in the 3D viewport.",
        );
    }
    if (s.starts_with("Bild bei ") && (s.ends_with("ersetzen") || s.contains("Auswahl ersetzen")))
        || (s.starts_with("Replace image on ") && s.ends_with("selected"))
    {
        return pick(
            "Tauscht das Bild auf allen ausgewählten Overlays oder Decals in einem Rückgängig-Schritt aus.",
            "Replaces the texture on all selected overlays or decals in a single undo step.",
        );
    }
    if (s.starts_with('+') && s.ends_with("Zubehör"))
        || (s.starts_with('+') && s.ends_with("Linked"))
    {
        return pick(
            "Wenn aktiv, wandern verbundene Lichter, Scheine und Geräusche beim Verschieben oder Drehen dieses Modells automatisch mit.",
            "When active, linked lights, glows, and sounds move and rotate automatically together with this prop.",
        );
    }
    if s.starts_with("Skin ") && s.contains('/') {
        return pick(
            "Wechselt durch die erlaubten Farb- oder Tarn-Varianten (Skins) dieses 3D-Modells (bekannt defekte Engine-Skins werden automatisch übersprungen).",
            "Cycles through valid texture or camouflage variants (skins) of this 3D model (automatically skipping broken engine skins).",
        );
    }
    if s.starts_with("Auf ") && s.ends_with("HU rasten") {
        return pick(
            "Zieht alle Ecken der ausgewählten Blöcke sauber auf das aktuelle Bauraster, um krumme Spalten zu beseitigen.",
            "Snaps all corners of the selected blocks cleanly onto the active grid to remove micro-gaps.",
        );
    }
    if s.starts_with("Sichere Probleme beheben") || s.starts_with("Auto-Fix Safe Issues") {
        return pick(
            "Repariert ungefährliche Kartenprobleme (z. B. Sichtweite, Laub-Schatten, Wasser-Spiegelungen) automatisch in einem Schritt (Strg+Z macht es rückgängig).",
            "Automatically repairs safe map issues (e.g. fog clip distance, foliage shadows, water reflections) in one undoable step (Ctrl+Z undoes).",
        );
    }
    None
}
