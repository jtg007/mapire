//! Tool-material classification & Empires invisible-volume rules for BSP decompilation.

use crate::bsp_decompile_lumps::{
    CONTENTS_AREAPORTAL, CONTENTS_DETAIL, CONTENTS_LADDER, CONTENTS_MONSTERCLIP,
    CONTENTS_PLAYERCLIP, CONTENTS_SLIME, CONTENTS_SOLID, CONTENTS_WATER, SURF_HINT, SURF_SKIP,
    SURF_SKY, SURF_SKY2D, SURF_TRIGGER,
};

/// Invisible Empires/Source brush volumes whose C++ Spawn() does NOT hide `TOOLSTRIGGER`.
const NODRAW_VOLUME_CLASSES: &[&str] = &[
    "emp_cap_point",
    "emp_comm_restrict",
    "emp_eng_restrict",
    "emp_imp_restrict",
    "emp_infantry_restrict",
    "emp_mine_restrict",
    "emp_nf_restrict",
    "emp_no_build",
    "emp_vehicle_repair_brush",
    "emp_vehicle_restrict",
    "emp_vehicle_spawn_brush",
    "func_clip_vphysics",
    "func_smokevolume",
    "trigger_proximity",
];

const TRIGGER_LIKE_CLASSES: &[&str] = &[
    "func_buyzone",
    "func_capturezone",
    "func_nobuild",
    "func_respawnroom",
    "game_zone_player",
];

const NON_DETAIL_TOOLS: &[&str] = &[
    "toolsskybox",
    "toolsskybox2d",
    "toolsclip",
    "toolsplayerclip",
    "toolsnpcclip",
    "toolsblockbullets",
    "toolsinvisible",
    "toolsinvisibleladder",
    "toolshint",
    "toolsskip",
    "toolsareaportal",
    "toolsoccluder",
    "toolsblocklight",
    "toolsblocklos",
    "toolstrigger",
];

const CANONICAL_TOOLS: &[&str] = &[
    "TOOLS/TOOLSAREAPORTAL",
    "TOOLS/TOOLSBLACK",
    "TOOLS/TOOLSBLOCKBULLETS",
    "TOOLS/TOOLSBLOCKLIGHT",
    "TOOLS/TOOLSCLIP",
    "TOOLS/TOOLSCONTROLCLIP",
    "TOOLS/TOOLSFOG",
    "TOOLS/TOOLSHINT",
    "TOOLS/TOOLSINVISIBLE",
    "TOOLS/TOOLSINVISIBLELADDER",
    "TOOLS/TOOLSNODRAW",
    "TOOLS/TOOLSNPCCLIP",
    "TOOLS/TOOLSORIGIN",
    "TOOLS/TOOLSPLAYERCLIP",
    "TOOLS/TOOLSSKIP",
    "TOOLS/TOOLSSKYBOX",
    "TOOLS/TOOLSSKYBOX2D",
    "TOOLS/TOOLSSKYFOG",
    "TOOLS/TOOLSTRIGGER",
];

pub(crate) fn mat_basename(mat: &str) -> String {
    let norm = mat.trim().replace('\\', "/").to_ascii_lowercase();
    norm.rsplit('/').next().unwrap_or("").to_owned()
}

pub(crate) fn is_nodraw_material(mat: &str) -> bool {
    let b = mat_basename(mat);
    b.is_empty() || b == "toolsnodraw"
}

pub(crate) fn canonical_tool_name(mat: &str) -> Option<&'static str> {
    let norm = mat.trim().replace('\\', "/").to_ascii_lowercase();
    let base = norm.rsplit('/').next().unwrap_or("");
    if base == "toolsoccluder" {
        return Some("TOOLS/TOOLSOCCLUDER");
    }
    if !norm.starts_with("common/tools/") {
        return None;
    }
    // Old versions of the game had their own folder, which is gone.
    let mut known = CANONICAL_TOOLS.iter().copied();
    known.find(|tool| tool["TOOLS/".len()..].eq_ignore_ascii_case(base))
}

pub(crate) fn is_worldspawn_detail_brush(contents: u32, side_mats: &[String]) -> bool {
    if (contents & CONTENTS_DETAIL) == 0 {
        return false;
    }
    let blocked = CONTENTS_PLAYERCLIP
        | CONTENTS_MONSTERCLIP
        | CONTENTS_WATER
        | CONTENTS_SLIME
        | CONTENTS_AREAPORTAL
        | CONTENTS_LADDER;
    if (contents & blocked) != 0 {
        return false;
    }
    let non_nodraw: Vec<&str> = side_mats
        .iter()
        .map(String::as_str)
        .filter(|m| !is_nodraw_material(m))
        .collect();
    !non_nodraw.is_empty()
        && !non_nodraw
            .iter()
            .all(|m| NON_DETAIL_TOOLS.contains(&mat_basename(m).as_str()))
}

pub(crate) fn infer_tool_from_contents(contents: u32, owner_cls: &str) -> Option<&'static str> {
    let cls = owner_cls.trim().to_ascii_lowercase();
    let shows_trigger_texture = NODRAW_VOLUME_CLASSES.contains(&cls.as_str());
    if shows_trigger_texture {
        // Only the clip textures stay invisible there, and they decide who can pass.
    } else if cls.starts_with("trigger_") || TRIGGER_LIKE_CLASSES.contains(&cls.as_str()) {
        return Some("TOOLS/TOOLSTRIGGER");
    }
    if (contents & CONTENTS_AREAPORTAL) != 0 {
        return Some("TOOLS/TOOLSAREAPORTAL");
    }
    if (contents & CONTENTS_SOLID) == 0 {
        if (contents & CONTENTS_LADDER) != 0 {
            return Some("TOOLS/TOOLSINVISIBLELADDER");
        }
        let (pc, nc) = (
            (contents & CONTENTS_PLAYERCLIP) != 0,
            (contents & CONTENTS_MONSTERCLIP) != 0,
        );
        if pc && nc {
            return Some("TOOLS/TOOLSCLIP");
        }
        if pc {
            return Some("TOOLS/TOOLSPLAYERCLIP");
        }
        if nc {
            return Some("TOOLS/TOOLSNPCCLIP");
        }
    }
    None
}

pub(crate) fn surf_flag_tool_fallback(flags: u32, owner_cls: &str) -> Option<&'static str> {
    if (flags & SURF_HINT) != 0 {
        return Some("TOOLS/TOOLSHINT");
    }
    if (flags & SURF_SKIP) != 0 {
        return Some("TOOLS/TOOLSSKIP");
    }
    if (flags & SURF_SKY2D) != 0 {
        return Some("TOOLS/TOOLSSKYBOX2D");
    }
    if (flags & SURF_SKY) != 0 {
        return Some("TOOLS/TOOLSSKYBOX");
    }
    let cls = owner_cls.trim().to_ascii_lowercase();
    if (flags & SURF_TRIGGER) != 0
        && cls != "worldspawn"
        && cls != "func_detail"
        && !NODRAW_VOLUME_CLASSES.contains(&cls.as_str())
    {
        return Some("TOOLS/TOOLSTRIGGER");
    }
    None
}
