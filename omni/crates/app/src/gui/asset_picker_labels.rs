//! Localized filter labels, concise Empires entity descriptions, and fallback material swatch
//! colors for the contextual Pre-Placement Asset Browser.

use egui::Color32;
use omni_session::{EntityCategory, MaterialCategory, PropCategory};

use crate::gui::i18n::Lang;

/// Only displays non-zero ground offsets (`+90`, `+16`, `+10`, `+8`, `+128`) — zero `0 HU` spam.
pub(crate) fn nonzero_height_badge(off_z: f64) -> Option<String> {
    if off_z.abs() < 0.5 {
        None
    } else {
        Some(format!("{off_z:+.0}"))
    }
}

/// Returns clean 1-line localized subtitle for an entity, preferring concise Empires copy over verbose FGD prose.
pub(crate) fn entity_subtitle<'a>(classname: &str, fgd_desc: &'a str, lang: Lang) -> &'a str {
    let de = lang == Lang::De;
    match (classname.to_ascii_lowercase().as_str(), de) {
        ("emp_imp_commander", true) => return "Brenodi-Kommandofahrzeug (CV)",
        ("emp_imp_commander", false) => return "Brenodi Empire Command Vehicle",
        ("emp_nf_commander", true) => return "NF-Kommandofahrzeug (CV)",
        ("emp_nf_commander", false) => return "Northern Faction Command Vehicle",
        ("emp_info_player_imp", true) => return "BE-Infanterie-Spawn",
        ("emp_info_player_imp", false) => return "Imperial Infantry Spawn",
        ("emp_info_player_nf", true) => return "NF-Infanterie-Spawn",
        ("emp_info_player_nf", false) => return "Northern Faction Infantry Spawn",
        ("emp_info_params", true) => return "Empires-Kartenregeln & Tickets",
        ("emp_info_params", false) => return "Empires Map Rules & Tickets",
        ("emp_resource_point", true) => return "Ressourcen-Knoten (Raffinerie)",
        ("emp_resource_point", false) => return "Resource Refinery Node",
        ("emp_resource_point_prop", true) => return "Ressourcen-Knoten-Modell",
        ("emp_resource_point_prop", false) => return "Resource Node Model",
        ("emp_cap_model" | "emp_cap_point" | "emp_capture_point", true) => {
            return "Eroberungs-Flagge";
        }
        ("emp_cap_model" | "emp_cap_point" | "emp_capture_point", false) => {
            return "Capture Flag Objective";
        }
        ("emp_info_map_overview", true) => return "Minimap-Übersichtskamera",
        ("emp_info_map_overview", false) => return "Minimap Overview Camera",
        ("emp_building_imp_barracks", true) => return "BE-Kaserne (Infanterie)",
        ("emp_building_imp_barracks", false) => return "Imperial Infantry Barracks",
        ("emp_building_nf_barracks", true) => return "NF-Kaserne (Infanterie)",
        ("emp_building_nf_barracks", false) => return "NF Infantry Barracks",
        ("emp_building_imp_vehiclefactory" | "emp_building_imp_vf", true) => {
            return "BE-Fahrzeugfabrik";
        }
        ("emp_building_imp_vehiclefactory" | "emp_building_imp_vf", false) => {
            return "Imperial Vehicle Factory";
        }
        ("emp_building_nf_vehiclefactory" | "emp_building_nf_vf", true) => {
            return "NF-Fahrzeugfabrik";
        }
        ("emp_building_nf_vehiclefactory" | "emp_building_nf_vf", false) => {
            return "NF Vehicle Factory";
        }
        ("emp_building_imp_refinery", true) => return "BE-Raffinerie",
        ("emp_building_imp_refinery", false) => return "Imperial Resource Refinery",
        ("emp_building_nf_refinery", true) => return "NF-Raffinerie",
        ("emp_building_nf_refinery", false) => return "NF Resource Refinery",
        ("emp_building_imp_armory" | "emp_building_imp_armoury", true) => {
            return "BE-Waffenkammer";
        }
        ("emp_building_imp_armory" | "emp_building_imp_armoury", false) => {
            return "Imperial Armory";
        }
        ("emp_building_nf_armory" | "emp_building_nf_armoury", true) => return "NF-Waffenkammer",
        ("emp_building_nf_armory" | "emp_building_nf_armoury", false) => return "NF Armory",
        ("emp_building_imp_radar", true) => return "BE-Radarstation",
        ("emp_building_imp_radar", false) => return "Imperial Radar Station",
        ("emp_building_nf_radar", true) => return "NF-Radarstation",
        ("emp_building_nf_radar", false) => return "NF Radar Station",
        ("emp_building_imp_repairstation" | "emp_building_imp_repairpad", true) => {
            return "BE-Reparaturfeld";
        }
        ("emp_building_imp_repairstation" | "emp_building_imp_repairpad", false) => {
            return "Imperial Repair Pad";
        }
        ("emp_building_nf_repairstation" | "emp_building_nf_repairpad", true) => {
            return "NF-Reparaturfeld";
        }
        ("emp_building_nf_repairstation" | "emp_building_nf_repairpad", false) => {
            return "NF Repair Pad";
        }
        ("light", true) => return "Punktlicht (rundum)",
        ("light", false) => return "Omnidirectional Point Light",
        ("light_spot", true) => return "Gerichteter Scheinwerfer",
        ("light_spot", false) => return "Directional Spotlight",
        ("light_environment", true) => return "Globales Sonnen- & Himmelslicht",
        ("light_environment", false) => return "Global Sun & Sky Light",
        ("env_fog_controller", true) => return "Nebel & Sichtweite (farz)",
        ("env_fog_controller", false) => return "Atmospheric Fog & Far-Z Clip",
        ("sky_camera", true) => return "3D-Skybox-Referenzpunkt",
        ("sky_camera", false) => return "3D Skybox Reference Origin",
        _ => {}
    }
    let mut s = fgd_desc.trim();
    for prefix in [
        "This entity is the ",
        "This entity is a ",
        "This entity ",
        "This is a ",
        "This is the ",
        "An entity that ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest.trim_start();
            break;
        }
    }
    if s.is_empty() {
        if de { "Punkt-Objekt" } else { "Point Entity" }
    } else {
        s
    }
}

pub(crate) fn material_fallback_color(material: &str) -> Color32 {
    let low = material.to_ascii_lowercase();
    if low.contains("skybox") {
        Color32::from_rgb(0x47, 0x7A, 0xB8)
    } else if low.contains("nodraw") {
        Color32::from_rgb(0xC2, 0xA6, 0x3D)
    } else if low.contains("playerclip") {
        Color32::from_rgb(0xB3, 0x52, 0x8E)
    } else if low.contains("clip") {
        Color32::from_rgb(0xB5, 0x4E, 0x54)
    } else if low.contains("trigger") {
        Color32::from_rgb(0xC9, 0x7A, 0x2B)
    } else if low.contains("dev") {
        Color32::from_rgb(0x9E, 0x78, 0x4E)
    } else if low.contains("brick") {
        Color32::from_rgb(0x8C, 0x4D, 0x41)
    } else if low.contains("wood") || low.contains("plank") {
        Color32::from_rgb(0x7B, 0x5B, 0x3E)
    } else if low.contains("plaster") || low.contains("wall") {
        Color32::from_rgb(0x8A, 0x86, 0x7B)
    } else if low.contains("grass") || low.contains("nature") || low.contains("dirt") {
        Color32::from_rgb(0x46, 0x7B, 0x4B)
    } else if low.contains("water") {
        Color32::from_rgb(0x32, 0x6A, 0x99)
    } else if low.contains("metal") || low.contains("steel") {
        Color32::from_rgb(0x5E, 0x6A, 0x78)
    } else {
        Color32::from_rgb(0x65, 0x69, 0x72)
    }
}

pub(crate) const fn prop_cat_label(cat: PropCategory, de: bool) -> &'static str {
    match (cat, de) {
        (PropCategory::All, true) => "Alle",
        (PropCategory::All, false) => "All",
        (PropCategory::Foliage, true) => "Bäume",
        (PropCategory::Foliage, false) => "Foliage",
        (PropCategory::Rocks, true) => "Felsen",
        (PropCategory::Rocks, false) => "Rocks",
        (PropCategory::CoverProps, true) => "Deko",
        (PropCategory::CoverProps, false) => "Props",
        (PropCategory::Structures, true) => "Gebäude",
        (PropCategory::Structures, false) => "Struct",
        (PropCategory::Vehicles, true) => "Fahrz.",
        (PropCategory::Vehicles, false) => "Vehicles",
        (PropCategory::Military, true) => "Militär",
        (PropCategory::Military, false) => "Military",
    }
}

pub(crate) const fn entity_cat_label(cat: EntityCategory, de: bool) -> &'static str {
    match (cat, de) {
        (EntityCategory::All, true) => "Alle",
        (EntityCategory::All, false) => "All",
        (EntityCategory::CommandSpawns, _) => "Spawns/CV",
        (EntityCategory::Buildings, true) => "Gebäude",
        (EntityCategory::Buildings, false) => "Buildings",
        (EntityCategory::ResourcesFlags, true) => "Ress./Flag",
        (EntityCategory::ResourcesFlags, false) => "Res/Flags",
        (EntityCategory::LightsAtmo, true) => "Licht",
        (EntityCategory::LightsAtmo, false) => "Lights",
        (EntityCategory::LogicTriggers, true) => "Logik",
        (EntityCategory::LogicTriggers, false) => "Logic",
    }
}

pub(crate) const fn material_cat_label(cat: MaterialCategory, de: bool) -> &'static str {
    match (cat, de) {
        (MaterialCategory::All, true) => "Alle",
        (MaterialCategory::All, false) => "All",
        (MaterialCategory::Concrete, true) => "Beton",
        (MaterialCategory::Concrete, false) => "Concrete",
        (MaterialCategory::Wall, true) => "Wände",
        (MaterialCategory::Wall, false) => "Walls",
        (MaterialCategory::WoodBrick, true) => "Holz",
        (MaterialCategory::WoodBrick, false) => "Wood",
        (MaterialCategory::Nature, true) => "Natur",
        (MaterialCategory::Nature, false) => "Nature",
        (MaterialCategory::Metal, true) => "Metall",
        (MaterialCategory::Metal, false) => "Metal",
        (MaterialCategory::Water, true) => "Wasser",
        (MaterialCategory::Water, false) => "Water",
        (MaterialCategory::DevTools, true) => "Spezial / Tools",
        (MaterialCategory::DevTools, false) => "Special / Tools",
    }
}

/// Optional explanatory tooltip on filter chips (explaining Source Engine tool textures).
pub(crate) const fn material_cat_tooltip(
    cat: MaterialCategory,
    lang: Lang,
) -> Option<&'static str> {
    match (cat, lang) {
        (MaterialCategory::DevTools, Lang::De) => Some(
            "Source-Werkzeugtexturen (im Spiel unsichtbar): NODRAW spart Leistung, CLIP / PLAYER CLIP blockiert Bewegung, SKYBOX zeichnet den Himmel, TRIGGER für Auslöser.",
        ),
        (MaterialCategory::DevTools, Lang::En) => Some(
            "Source Engine tool textures (invisible in-game): NODRAW saves performance, CLIP / PLAYER CLIP blocks movement, SKYBOX draws the sky, TRIGGER defines logic volumes.",
        ),
        _ => None,
    }
}

/// Rich beginner-friendly DE/EN explanation tooltip for Source Engine tool & dev textures.
pub fn material_tooltip(material: &str, lang: Lang) -> String {
    let norm = material.replace('\\', "/").to_ascii_lowercase();
    let base = norm.rsplit('/').next().unwrap_or(&norm);
    let de = lang == Lang::De;
    let note: Option<&'static str> = match base {
        "toolsnodraw" => Some(if de {
            "Unsichtbare Fläche — wird nicht gerendert. Ideal für nicht sichtbare Rück- und Unterseiten (spart Grafikleistung)."
        } else {
            "Invisible face — skipped at render time. Apply to unseen back or bottom faces to save GPU work."
        }),
        "toolsplayerclip" => Some(if de {
            "Unsichtbare Spieler-Barriere — blockiert Infanterie, lässt aber Kugeln, Granaten und Sicht durch."
        } else {
            "Invisible player barrier — blocks infantry while letting bullets, grenades, and sightlines pass."
        }),
        "toolsclip" => Some(if de {
            "Unsichtbare Kollisionswand — blockiert Spieler und Fahrzeuge (Kugeln fliegen durch). Ideal zum Glätten von Treppen und Kanten."
        } else {
            "Invisible collision wall — blocks players and vehicles (bullets pass through). Great for smoothing stairs and ledges."
        }),
        "toolsskybox" | "toolsskybox2d" => Some(if de {
            "Himmel-Oberfläche — zeigt 2D/3D-Himmel und Sonnenlicht (light_environment) und versiegelt die Karte gegen Leaks."
        } else {
            "Sky surface — renders 2D/3D sky and sunlight (light_environment) while sealing the map against leaks."
        }),
        "toolstrigger" => Some(if de {
            "Auslöser-Volumen — für Brush-Entities (z. B. trigger_multiple, trigger_hurt). Im Spiel unsichtbar."
        } else {
            "Trigger volume — for brush entities (e.g. trigger_multiple, trigger_hurt). Invisible in-game."
        }),
        "toolsinvisible" => Some(if de {
            "Komplett unsichtbare feste Wand — blockiert Spieler, Fahrzeuge und Geschosse."
        } else {
            "Completely invisible solid wall — blocks players, vehicles, and projectiles."
        }),
        "toolshint" | "toolsskip" => Some(if de {
            "VVIS-Sichtbarkeits-Hilfsfläche — teilt Sichtzellen (Hint) oder ignoriert die übrigen Flächen (Skip) für bessere FPS."
        } else {
            "VVIS visibility helper — splits visleaves (Hint) or ignores remaining faces (Skip) to improve FPS."
        }),
        "toolsareaportal" => Some(if de {
            "Areaportal-Fläche — trennt Innen- und Außenräume dynamisch (z. B. in Türöffnungen) für bessere FPS."
        } else {
            "Areaportal surface — dynamically seals indoor/outdoor portals (e.g. doorways) to save FPS."
        }),
        "toolsblockbullets" => Some(if de {
            "Unsichtbarer Kugelfänger — blockiert Schüsse und Spieler (z. B. über dünnen Gittern)."
        } else {
            "Invisible bullet blocker — stops bullets and players (e.g. over thin grates)."
        }),
        "toolsblocklight" => Some(if de {
            "Unsichtbarer Schattenwerfer — blockiert VRAD-Licht, ohne Spieler oder Kugeln zu behindern."
        } else {
            "Invisible shadow caster — blocks VRAD lighting without blocking players or bullets."
        }),
        "toolsnpcclip" => Some(if de {
            "Unsichtbare KI-Barriere — blockiert NPCs/Bots, lässt Spieler normal passieren."
        } else {
            "Invisible AI barrier — blocks NPCs/bots while allowing players to pass."
        }),
        "toolsoccluder" => Some(if de {
            "Dynamischer Occluder — versteckt dahinterliegende Props zur Laufzeit."
        } else {
            "Dynamic occluder — hides props behind it at runtime."
        }),
        _ if norm.starts_with("dev/") => Some(if de {
            "Entwickler-Maßtextur (Blockout) — hilft Größen und Höhen im Greybox-Entwurf exakt abzuschätzen."
        } else {
            "Developer measure texture (blockout) — helps gauge scale and heights during greyboxing."
        }),
        _ => None,
    };
    match note {
        Some(desc) => format!("{material}\n\n{desc}"),
        None => material.to_owned(),
    }
}
