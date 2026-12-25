//! Authentic Hammer + Empires Auto-Visgroup classification and revision-cached visibility sets.

use std::collections::{BTreeMap, BTreeSet};

use egui::Color32;
use omni_session::{Block, Entity, Map};

use crate::gui::i18n::Lang;

/// Authentic Hammer + Empires Auto-Visgroup categories (11 core + `OtherEntities` fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AutoVisgroupKind {
    WorldGeometry,
    ToolBrushes,
    Displacements,
    Props,
    Lights,
    Triggers,
    EmpiresBuildings,
    CapturePoints,
    RestrictBrushes,
    EmpiresLogic,
    SpawnPoints,
    OtherEntities,
}

impl AutoVisgroupKind {
    pub const ALL: [Self; 12] = [
        Self::WorldGeometry,
        Self::ToolBrushes,
        Self::Displacements,
        Self::Props,
        Self::Lights,
        Self::Triggers,
        Self::EmpiresBuildings,
        Self::CapturePoints,
        Self::RestrictBrushes,
        Self::EmpiresLogic,
        Self::SpawnPoints,
        Self::OtherEntities,
    ];

    pub const fn label(self, lang: Lang) -> &'static str {
        match (self, lang) {
            (Self::WorldGeometry, Lang::De) => "Weltgeometrie",
            (Self::WorldGeometry, Lang::En) => "World Geometry",
            (Self::ToolBrushes, Lang::De) => "Tool-Brushes",
            (Self::ToolBrushes, Lang::En) => "Tool Brushes",
            (Self::Displacements, Lang::De) => "Displacements",
            (Self::Displacements, Lang::En) => "Displacements",
            (Self::Props, Lang::De) => "Props (.mdl)",
            (Self::Props, Lang::En) => "Props (.mdl)",
            (Self::Lights, Lang::De) => "Lichter",
            (Self::Lights, Lang::En) => "Lights",
            (Self::Triggers, Lang::De) => "Trigger",
            (Self::Triggers, Lang::En) => "Triggers",
            (Self::EmpiresBuildings, Lang::De) => "Empires-Gebäude",
            (Self::EmpiresBuildings, Lang::En) => "Empires Buildings",
            (Self::CapturePoints, Lang::De) => "Capture-Points",
            (Self::CapturePoints, Lang::En) => "Capture Points",
            (Self::RestrictBrushes, Lang::De) => "Sperr-Brushes",
            (Self::RestrictBrushes, Lang::En) => "Restrict Brushes",
            (Self::EmpiresLogic, Lang::De) => "Empires-Logik",
            (Self::EmpiresLogic, Lang::En) => "Empires Logic",
            (Self::SpawnPoints, Lang::De) => "Spawn-Punkte",
            (Self::SpawnPoints, Lang::En) => "Spawn Points",
            (Self::OtherEntities, Lang::De) => "Sonstige Entities",
            (Self::OtherEntities, Lang::En) => "Other Entities",
        }
    }

    pub const fn color(self) -> Color32 {
        match self {
            Self::WorldGeometry => Color32::from_rgb(0x94, 0xA3, 0xB8),
            Self::ToolBrushes => Color32::from_rgb(0x38, 0xBD, 0xF8),
            Self::Displacements => Color32::from_rgb(0x84, 0xCC, 0x16),
            Self::Props => Color32::from_rgb(0x2D, 0xD4, 0xBF),
            Self::Lights => Color32::from_rgb(0xFB, 0xBF, 0x24),
            Self::Triggers => Color32::from_rgb(0xFB, 0x92, 0x3C),
            Self::EmpiresBuildings => Color32::from_rgb(0x60, 0xA5, 0xFA),
            Self::CapturePoints => Color32::from_rgb(0xF4, 0x72, 0xB6),
            Self::RestrictBrushes => Color32::from_rgb(0xF8, 0x71, 0x71),
            Self::EmpiresLogic => Color32::from_rgb(0xA7, 0x8B, 0xFA),
            Self::SpawnPoints => Color32::from_rgb(0x4A, 0xDE, 0x80),
            Self::OtherEntities => Color32::from_rgb(0x64, 0x74, 0x8B),
        }
    }
}

/// Classifies one world brush into its authentic Hammer Auto-Visgroup.
pub fn classify_block_auto_visgroup(block: &Block) -> AutoVisgroupKind {
    if block.faces.iter().any(|f| f.displacement.is_some()) {
        return AutoVisgroupKind::Displacements;
    }
    if !block.faces.is_empty() && block.faces.iter().all(|f| is_tool_material(&f.material)) {
        return AutoVisgroupKind::ToolBrushes;
    }
    AutoVisgroupKind::WorldGeometry
}

/// Classifies one point or brush entity into its authentic Hammer + Empires Auto-Visgroup.
pub fn classify_entity_auto_visgroup(entity: &Entity) -> AutoVisgroupKind {
    let cls = entity.classname.to_ascii_lowercase();
    if cls.starts_with("emp_info_player_")
        || cls.starts_with("info_player_")
        || cls == "emp_info_commander"
    {
        return AutoVisgroupKind::SpawnPoints;
    }
    if cls.starts_with("emp_logic_")
        || cls.starts_with("emp_info_")
        || cls.starts_with("logic_")
        || cls.starts_with("math_")
        || cls.starts_with("game_")
        || cls.starts_with("filter_")
        || cls == "point_template"
    {
        return AutoVisgroupKind::EmpiresLogic;
    }
    if cls.starts_with("emp_building_")
        || cls.starts_with("emp_imp_commander")
        || cls.starts_with("emp_nf_commander")
        || cls.starts_with("emp_vehicle_factory")
    {
        return AutoVisgroupKind::EmpiresBuildings;
    }
    if cls == "emp_cap_point" || cls == "emp_cap_model" || cls.starts_with("emp_capture_") {
        return AutoVisgroupKind::CapturePoints;
    }
    if cls.starts_with("emp_restrict_")
        || (cls.starts_with("emp_") && cls.ends_with("_restrict"))
        || cls.contains("clip")
        || cls == "func_respawnroomvisualizer"
    {
        return AutoVisgroupKind::RestrictBrushes;
    }
    if cls.starts_with("trigger_") || cls == "emp_resource_point" || cls == "func_capturezone" {
        return AutoVisgroupKind::Triggers;
    }
    if cls.starts_with("light") || cls == "env_sun" || cls == "env_sprite" {
        return AutoVisgroupKind::Lights;
    }
    if cls.starts_with("prop_") {
        return AutoVisgroupKind::Props;
    }
    if entity.is_brush_entity() {
        if entity
            .blocks
            .iter()
            .any(|b| b.faces.iter().any(|f| f.displacement.is_some()))
        {
            return AutoVisgroupKind::Displacements;
        }
        return AutoVisgroupKind::WorldGeometry;
    }
    AutoVisgroupKind::OtherEntities
}

fn is_tool_material(material: &str) -> bool {
    let m = material.to_ascii_lowercase();
    m.starts_with("tools/") || m.contains("/tools")
}

/// Computes the union of block and entity IDs hidden by Auto-Visgroups and User-Visgroups.
pub fn compute_visgroup_hidden_ids(
    map: &Map,
    hidden_auto: &BTreeSet<AutoVisgroupKind>,
    hidden_user: &BTreeSet<u32>,
) -> BTreeSet<String> {
    if hidden_auto.is_empty() && hidden_user.is_empty() {
        return BTreeSet::new();
    }
    let mut hidden = BTreeSet::new();
    for block in &map.blocks {
        let auto_hit =
            !hidden_auto.is_empty() && hidden_auto.contains(&classify_block_auto_visgroup(block));
        let user_hit =
            !hidden_user.is_empty() && block.visgroup_ids.iter().any(|id| hidden_user.contains(id));
        if auto_hit || user_hit {
            hidden.insert(block.id.clone());
        }
    }
    for ent in &map.entities {
        let auto_hit =
            !hidden_auto.is_empty() && hidden_auto.contains(&classify_entity_auto_visgroup(ent));
        let user_hit = !hidden_user.is_empty()
            && (ent.visgroup_ids.iter().any(|id| hidden_user.contains(id))
                || ent
                    .blocks
                    .iter()
                    .any(|b| b.visgroup_ids.iter().any(|id| hidden_user.contains(id))));
        if auto_hit || user_hit {
            hidden.insert(ent.id.clone());
            for child in &ent.blocks {
                hidden.insert(child.id.clone());
            }
        }
    }
    hidden
}

/// Counts items belonging to each Auto-Visgroup category.
pub fn count_auto_visgroups(map: &Map) -> BTreeMap<AutoVisgroupKind, usize> {
    let mut counts = BTreeMap::new();
    for block in &map.blocks {
        *counts
            .entry(classify_block_auto_visgroup(block))
            .or_insert(0) += 1;
    }
    for ent in &map.entities {
        *counts
            .entry(classify_entity_auto_visgroup(ent))
            .or_insert(0) += 1;
    }
    counts
}

/// Counts items referencing each User-Visgroup ID (deduplicating brush entities).
pub fn count_user_visgroups(map: &Map) -> BTreeMap<u32, usize> {
    let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
    for block in &map.blocks {
        for &vid in &block.visgroup_ids {
            *counts.entry(vid).or_insert(0) += 1;
        }
    }
    for ent in &map.entities {
        let mut seen = BTreeSet::new();
        for &vid in &ent.visgroup_ids {
            seen.insert(vid);
        }
        for child in &ent.blocks {
            for &vid in &child.visgroup_ids {
                seen.insert(vid);
            }
        }
        for vid in seen {
            *counts.entry(vid).or_insert(0) += 1;
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_ent(classname: &str) -> Entity {
        Entity {
            id: "e1".to_owned(),
            name: None,
            classname: classname.to_owned(),
            properties: BTreeMap::new(),
            connections: Vec::new(),
            blocks: Vec::new(),
            visgroup_ids: Vec::new(),
            vmf_entity_id: None,
            editor_meta: Default::default(),
        }
    }

    #[test]
    fn unknown_point_entities_classify_as_other_not_empires_logic() {
        for cls in ["env_cubemap", "info_overlay", "info_target"] {
            assert_eq!(
                classify_entity_auto_visgroup(&mk_ent(cls)),
                AutoVisgroupKind::OtherEntities,
                "{cls} should fall under OtherEntities"
            );
        }
        for cls in [
            "emp_logic_playercount_listener",
            "emp_info_map_overview",
            "logic_compare",
            "math_counter",
            "game_text",
            "filter_activator_team",
            "point_template",
        ] {
            assert_eq!(
                classify_entity_auto_visgroup(&mk_ent(cls)),
                AutoVisgroupKind::EmpiresLogic,
                "{cls} should classify as EmpiresLogic"
            );
        }
        for cls in [
            "emp_info_player_nf",
            "emp_info_player_imp",
            "emp_info_commander",
            "info_player_start",
        ] {
            assert_eq!(
                classify_entity_auto_visgroup(&mk_ent(cls)),
                AutoVisgroupKind::SpawnPoints,
                "{cls} should classify as SpawnPoints"
            );
        }
        for cls in ["emp_comm_restrict", "emp_eng_restrict", "emp_mine_restrict"] {
            assert_eq!(
                classify_entity_auto_visgroup(&mk_ent(cls)),
                AutoVisgroupKind::RestrictBrushes,
                "{cls} should classify as RestrictBrushes"
            );
        }
    }
}
