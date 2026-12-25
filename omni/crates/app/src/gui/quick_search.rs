//! `Ctrl+K` Raycast-style Command & Goto search filtering for [`EditorUiState`].

use omni_session::{AtmospherePreset, Session};

use crate::gui::i18n::Lang;
use crate::gui::presets::SmartPreset;
use crate::gui::state::{EditorUiState, QuickCommand, SearchHit, ToolKind};

impl EditorUiState {
    /// Filters studio commands, prefabs, tools, materials, classes, and scene objects for `Ctrl+K`.
    pub fn filter_quick_search(&self, session: &Session, limit: usize) -> Vec<SearchHit> {
        let q = self.search_query.trim().to_lowercase();
        let s = self.strings();
        let de = self.lang == Lang::De;
        let mut hits = Vec::new();

        for preset in SmartPreset::ALL {
            let label = preset.label(self.lang);
            if q.is_empty()
                || label.to_lowercase().contains(&q)
                || preset.search_keywords().contains(&q)
            {
                hits.push(SearchHit {
                    category: if de { "Vorlage" } else { "Prefab" },
                    label: label.to_string(),
                    detail: if de { "1-Klick" } else { "1-Click Place" }.to_string(),
                    target_id: None,
                    preset: Some(*preset),
                    command: None,
                    tool: None,
                });
            }
        }

        let cmds: [(&str, &str, &str, QuickCommand); 47] = [
            (
                s.proj_new_starter,
                "farz >= 49152",
                "new empires starter map startkarte",
                QuickCommand::NewEmpiresStarter,
            ),
            (
                s.card_practice_title,
                "512×384×192 HU",
                "practice room uebungsraum übungsraum tutorial starter",
                QuickCommand::NewPracticeRoom,
            ),
            (
                s.proj_open,
                if de { "Strg+O" } else { "Ctrl+O" },
                "open import vmf map öffnen datei",
                QuickCommand::OpenFile,
            ),
            (
                s.proj_open_folder,
                if de {
                    "Strg+Umschalt+O"
                } else {
                    "Ctrl+Shift+O"
                },
                "open project folder mapire ordner öffnen",
                QuickCommand::OpenProjectFolder,
            ),
            (
                s.proj_save,
                if de { "Strg+S" } else { "Ctrl+S" },
                "save project mapire speichern",
                QuickCommand::Save,
            ),
            (
                s.proj_save_as,
                if de {
                    "Strg+Umschalt+S"
                } else {
                    "Ctrl+Shift+S"
                },
                "save as project mapire speichern unter",
                QuickCommand::SaveAs,
            ),
            (
                s.card_terrain_title,
                if de {
                    "Power-3 + Straße"
                } else {
                    "Power-3 + Road"
                },
                "terrain alpine road foliage gelände straße",
                QuickCommand::GenerateTerrain,
            ),
            (
                s.atmo_alpine,
                "farz >= 49152",
                "atmosphere sky alpine noon himmel",
                QuickCommand::Atmosphere(AtmospherePreset::AlpineNoon),
            ),
            (
                s.atmo_overcast,
                "3D Skybox",
                "atmosphere overcast tactical bedeckt",
                QuickCommand::Atmosphere(AtmospherePreset::OvercastTactical),
            ),
            (
                s.atmo_dusk,
                "3D Skybox",
                "atmosphere dusk sunset dämmerung",
                QuickCommand::Atmosphere(AtmospherePreset::DuskAssault),
            ),
            (
                s.atmo_desert,
                "3D Skybox",
                "atmosphere desert sun wüste",
                QuickCommand::Atmosphere(AtmospherePreset::DesertSun),
            ),
            (
                s.card_minimap_title,
                "emp_info_map_overview",
                "minimap overview resource txt",
                QuickCommand::MinimapOverview,
            ),
            (
                s.card_io_title,
                if de { "Source I/O" } else { "Source I/O Sim" },
                "io logic audit trigger graph",
                QuickCommand::IoAudit,
            ),
            (
                s.card_vbsp_title,
                if de {
                    "VBSP Leck-Check"
                } else {
                    "VBSP Leak Radar"
                },
                "vbsp seal leak dicht leck",
                QuickCommand::VbspSealCheck,
            ),
            (
                if de {
                    "Compile-Profile & Startoptionen"
                } else {
                    "Compile & Launch Options"
                },
                if de { "Umschalt+F9" } else { "Shift+F9" },
                "compile profile pakfile launch vbsp vvis vrad cordon flags",
                QuickCommand::CompileOptions,
            ),
            (
                s.proj_export_vmf,
                if de { "Strg+E" } else { "Ctrl+E" },
                "export vmf hammer",
                QuickCommand::ExportVmf,
            ),
            (
                s.card_release_title,
                "_a1 -> _a2",
                "bump version release crc",
                QuickCommand::BumpVersion,
            ),
            (
                if de {
                    "Wächter Auto-Fix"
                } else {
                    "Guardian Auto-Fix"
                },
                if de { "1-Klick Fix" } else { "1-Click Fix" },
                "guardian autofix check fix empires wächter",
                QuickCommand::GuardianAutoFix,
            ),
            (
                if de {
                    "An Brush-Entity binden"
                } else {
                    "Tie to Entity"
                },
                if de { "Strg+T" } else { "Ctrl+T" },
                "tie entity brush func_detail func_door emp_cap_point binden",
                QuickCommand::TieToEntity,
            ),
            (
                if de {
                    "Zurück zur Welt"
                } else {
                    "Move to World"
                },
                if de {
                    "Strg+Umschalt+W"
                } else {
                    "Ctrl+Shift+W"
                },
                "move world worldspawn ungroup zurück welt",
                QuickCommand::MoveToWorld,
            ),
            (
                if de { "Aushöhlen" } else { "Hollow Room" },
                "16 HU",
                "hollow room wall shell aushöhlen",
                QuickCommand::HollowSelection,
            ),
            (
                if de {
                    "Öffnung stanzen"
                } else {
                    "Stamp Opening"
                },
                "Safe CSG",
                "stamp opening door window carve stanzen öffnung",
                QuickCommand::StampOpening,
            ),
            (
                if de {
                    "Konvex verschmelzen"
                } else {
                    "Convex Merge"
                },
                if de { "Strg+M" } else { "Ctrl+M" },
                "convex merge join combine verschmelzen",
                QuickCommand::ConvexMerge,
            ),
            (
                if de {
                    "Ecken auf Raster rasten"
                } else {
                    "Snap Vertices to Grid"
                },
                "16 HU",
                "snap vertex vertices weld grid ecken rasten",
                QuickCommand::SnapVertices,
            ),
            (
                if de {
                    "Origins zentrieren"
                } else {
                    "Center Origins"
                },
                "Brush Entity",
                "center origin pivot brush entity zentrieren",
                QuickCommand::CenterOrigins,
            ),
            (
                s.card_arch_title,
                if de {
                    "Bogen / Tunnel / Rezept"
                } else {
                    "Arch / Tunnel / Recipe"
                },
                "shapes recipes formen rezepte bogen arch tunnel cylinder zylinder wedge keil stairs treppe bridge brücke bunker",
                QuickCommand::OpenArchShapesPopover,
            ),
            (
                if de {
                    "Treppe + PlayerClip"
                } else {
                    "Stairs + PlayerClip"
                },
                "Auto-Clip",
                "stairs treppe playerclip rampe ramp",
                QuickCommand::InsertStairsPlayerClip,
            ),
            (
                if de {
                    "Gebirgstunnel-Schotttor"
                } else {
                    "Tunnel Blast Gate"
                },
                "VIS + 2x Door",
                "blast gate schotttor gebirgstunnel tunnel door relay",
                QuickCommand::InsertBlastGate,
            ),
            (
                if de {
                    "Flächen-Editor"
                } else {
                    "Face Edit Sheet"
                },
                if de { "Umschalt+A" } else { "Shift+A" },
                "face edit sheet flächen editor uv hotspot lightmap smoothing luxel",
                QuickCommand::ToggleFaceEditSheet,
            ),
            (
                "64p Lightmap-Opt (<= 126)",
                "Source <= 126",
                "lightmap optimize 64p 126 luxel optimize_lightmaps64p",
                QuickCommand::OptimizeLightmaps64p,
            ),
            (
                if de {
                    "Verdeckte -> Nodraw"
                } else {
                    "Hidden -> Nodraw"
                },
                "toolsnodraw",
                "nodraw hidden faces verdeckte flächen",
                QuickCommand::NodrawHiddenFaces,
            ),
            (
                if de {
                    "Karten-Eigenschaften"
                } else {
                    "Map Properties"
                },
                "worldspawn",
                "map properties worldspawn skyname message karten eigenschaften",
                QuickCommand::ToggleMapProperties,
            ),
            (
                if de {
                    "Entity-Bericht"
                } else {
                    "Entity Report"
                },
                "Edicts / Batch",
                "entity report bericht edict light_dynamic batch filter",
                QuickCommand::ToggleEntityReport,
            ),
            (
                if de {
                    "I/O-Editor & Simulator"
                } else {
                    "I/O Editor & Simulator"
                },
                "Connections",
                "io editor connections verbindungen pipette simulator",
                QuickCommand::ToggleIoEditor,
            ),
            (
                "Empires-Simulator (14p/32p/64p)",
                "emp_logic_*",
                "empires logic simulator 14p 32p 64p resource drain playercount",
                QuickCommand::OpenIoSimulator,
            ),
            (
                if de {
                    "Cordon bearbeiten"
                } else {
                    "Edit Cordon Box"
                },
                "6 Handles",
                "cordon box bounds handles bearbeiten",
                QuickCommand::ToggleCordonEdit,
            ),
            (
                if de {
                    ".prt-Portale anzeigen"
                } else {
                    "Show .prt Portals"
                },
                "VVIS Leafs",
                "prt portals vvis leafs portale overlay",
                QuickCommand::TogglePortals,
            ),
            (
                "Entity-Hotpatch (< 1 s)",
                "Lump 0",
                "hotpatch entity bsp lump 0 fast compile",
                QuickCommand::HotpatchEntities,
            ),
            (
                "Paste Special / Array",
                crate::gui::keymap_profiles::shortcut_hint_for_profile(
                    self.studio_43a.keymap_profile,
                    crate::gui::shortcuts::ShortcutAction::OpenPasteSpecial,
                    self.lang,
                ),
                "paste special array clone linear radial grid spline kopieren",
                QuickCommand::OpenPasteSpecial,
            ),
            (
                if de {
                    "Auswahl -> func_instance"
                } else {
                    "Selection -> func_instance"
                },
                "Sub-VMF",
                "func_instance instance auswahl instanz vmf",
                QuickCommand::CreateFuncInstance,
            ),
            (
                if de {
                    "Als Prefab speichern"
                } else {
                    "Save as Prefab"
                },
                "prefabs/*.vmf",
                "save prefab speichern vorlage user",
                QuickCommand::SaveAsPrefab,
            ),
            (
                if de {
                    "Kamera-Lesezeichen hinzufügen"
                } else {
                    "Add Camera Bookmark"
                },
                "World",
                "camera bookmark lesezeichen kamera pin",
                QuickCommand::AddCameraBookmark,
            ),
            (
                if de {
                    "Tastenprofil: Mapire"
                } else {
                    "Keymap: Mapire"
                },
                "Default",
                "keymap profile tastenprofil omni shortcuts",
                QuickCommand::SetKeymapProfile(crate::gui::keymap_profiles::KeymapProfile::Omni),
            ),
            (
                if de {
                    "Tastenprofil: Hammer"
                } else {
                    "Keymap: Hammer"
                },
                "Shift+S/B/X/E",
                "keymap profile tastenprofil hammer vhe shortcuts",
                QuickCommand::SetKeymapProfile(crate::gui::keymap_profiles::KeymapProfile::Hammer),
            ),
            (
                if de {
                    "Tastenprofil: Blender"
                } else {
                    "Keymap: Blender"
                },
                "Shift+D / G / X",
                "keymap profile tastenprofil blender shortcuts",
                QuickCommand::SetKeymapProfile(crate::gui::keymap_profiles::KeymapProfile::Blender),
            ),
            (
                if de {
                    "Z-Schnitt zurücksetzen"
                } else {
                    "Reset Z-Cutaway"
                },
                "Alt+Wheel",
                "z-cutaway z-schnitt floor slicer etagen reset clear",
                QuickCommand::ResetZCutaway,
            ),
            (
                if de {
                    "Audio / Soundscape / Partikel Browser"
                } else {
                    "Audio / Soundscape / Particle Browser"
                },
                "Audio/VFX",
                "audio sound soundscape particle pcf vfx klangwelt partikel browser",
                QuickCommand::OpenAudioVfxBrowser,
            ),
        ];
        for (lbl, det, kw, cmd) in cmds {
            if q.is_empty() || lbl.to_lowercase().contains(&q) || kw.contains(&q) {
                hits.push(SearchHit {
                    category: if de { "Aktion" } else { "Action" },
                    label: lbl.to_owned(),
                    detail: det.to_owned(),
                    target_id: None,
                    preset: None,
                    command: Some(cmd),
                    tool: None,
                });
            }
        }
        let pick = |d, e| if de { d } else { e };
        let cmds_ext = [
            (
                pick("Landschaft einfügen", "Insert Landscape"),
                pick("6 Archetypen", "6 Archetypes"),
                "landschaft landscape archetype canyon coast islands highlands mesa fortress heightmap erosion",
                crate::gui::studio_52_state::SEARCH_TOGGLE_LANDSCAPE_ID,
            ),
            (
                pick(
                    "Gelände an Gebäude anpassen",
                    "Stitch Terrain to Structures",
                ),
                "Auto-Fundament",
                "gelände gelaende gebäude gebaeude anpassen stitch terrain structures foundation fundament collar kragen",
                crate::gui::studio_52_state::SEARCH_STITCH_TERRAIN_ID,
            ),
            (
                pick("Straßen, Vegetation & Wasser", "Roads, Foliage & Water"),
                "Bench / Props",
                "straße strasse road bench vegetation foliage props wasser water dressing biome",
                crate::gui::studio_53_state::SEARCH_TOGGLE_DRESSING_ID,
            ),
            (
                pick("Source-Wasser einfügen", "Insert Source Water"),
                "48-64 HU",
                "wasser water source canals coast furt ford drown cubemap shoreline",
                crate::gui::studio_53_state::SEARCH_CREATE_WATER_ID,
            ),
            (
                pick("Wasser-Cubemaps binden", "Bind Water Cubemaps"),
                "env_cubemap",
                "wasser water cubemap sides bind binden env_cubemap reflection",
                crate::gui::studio_53_state::SEARCH_BIND_WATER_CUBEMAPS_ID,
            ),
        ];
        for (lbl, det, kw, sentinel_id) in cmds_ext {
            if q.is_empty() || lbl.to_lowercase().contains(&q) || kw.contains(&q) {
                hits.push(SearchHit {
                    category: if de { "Aktion" } else { "Action" },
                    label: lbl.to_owned(),
                    detail: det.to_owned(),
                    target_id: Some(sentinel_id.to_owned()),
                    preset: None,
                    command: None,
                    tool: None,
                });
            }
        }
        crate::gui::studio_61a_state::push_61a_search_hits(&q, de, &mut hits);

        for block in &session.map().blocks {
            let name = block.name.as_deref().unwrap_or(&block.id);
            if q.is_empty()
                || name.to_lowercase().contains(&q)
                || block.id.to_lowercase().contains(&q)
            {
                hits.push(SearchHit {
                    category: "Block",
                    label: name.to_string(),
                    detail: block.id.clone(),
                    target_id: Some(block.id.clone()),
                    preset: None,
                    command: None,
                    tool: None,
                });
            }
        }

        for ent in &session.map().entities {
            let name = ent.name.as_deref().unwrap_or(&ent.classname);
            if q.is_empty()
                || name.to_lowercase().contains(&q)
                || ent.classname.to_lowercase().contains(&q)
                || ent.id.to_lowercase().contains(&q)
            {
                hits.push(SearchHit {
                    category: if de { "Objekt" } else { "Entity" },
                    label: format!("{name} ({})", ent.classname),
                    detail: ent.id.clone(),
                    target_id: Some(ent.id.clone()),
                    preset: None,
                    command: None,
                    tool: None,
                });
            }
        }

        let tools = [
            (ToolKind::Select, s.tool_select, "V", "select tool auswahl"),
            (ToolKind::Block, s.tool_block, "B", "block brush tool"),
            (ToolKind::Clip, s.tool_clip, "X", "clip slice schneiden"),
            (ToolKind::Entity, s.tool_entity, "E", "entity prop objekt"),
            (
                ToolKind::Measure,
                if de { "Maßband (C)" } else { "Measure (C)" },
                "C",
                "measure maßband massband ruler tape panzer tank gauge",
            ),
            (
                ToolKind::Terrain,
                if de { "Gelände (T)" } else { "Terrain (T)" },
                "T",
                "terrain gelände gelaende sculpt displacement heben senken rampe klippe",
            ),
        ];
        for (kind, label, hint, kw) in tools {
            if !q.is_empty()
                && (label.to_lowercase().contains(&q)
                    || hint.eq_ignore_ascii_case(&q)
                    || kw.contains(&q))
            {
                hits.push(SearchHit {
                    category: if de { "Werkzeug" } else { "Tool" },
                    label: label.to_string(),
                    detail: hint.to_string(),
                    target_id: None,
                    preset: None,
                    command: None,
                    tool: Some(kind),
                });
            }
        }

        hits.truncate(limit);
        hits
    }
}
