//! Brush-material categorization, building-first relevance ranking, and RGBA8 thumbnail
//! downsampling for `AssetCatalog`.

use serde::{Deserialize, Serialize};

use crate::assets::SessionTexture;

/// High-level Source/Empires Brush-Material browser categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MaterialCategory {
    #[default]
    All,
    Concrete,
    Wall,
    WoodBrick,
    Nature,
    Metal,
    Water,
    DevTools,
}

impl MaterialCategory {
    pub const ALL_TABS: &'static [Self] = &[
        Self::All,
        Self::Concrete,
        Self::Wall,
        Self::WoodBrick,
        Self::Nature,
        Self::Metal,
        Self::Water,
        Self::DevTools,
    ];
}

/// Returns `true` for special Source compiler/gameplay tool textures (`tools/*`, `editor/*`)
/// such as `NODRAW`, `CLIP`, `PLAYER CLIP`, `SKYBOX`, and `TRIGGER`.
pub fn is_source_tool_material(material: &str) -> bool {
    let low = material.replace('\\', "/").to_ascii_lowercase();
    low.starts_with("tools/") || low.starts_with("editor/")
}

/// Returns `true` for `dev/*` developer measurement & reflectivity shaders.
pub(crate) fn is_dev_material(material: &str) -> bool {
    material
        .replace('\\', "/")
        .to_ascii_lowercase()
        .starts_with("dev/")
}

/// Priority order inside `Special / Tools` and explicit tool searches (`NODRAW`, `CLIP`,
/// `PLAYER CLIP`, `SKYBOX`, `TRIGGER` first, then other `tools/*`, then `dev/*`).
pub(crate) fn tool_priority_rank(material: &str) -> u8 {
    let low = material.replace('\\', "/").to_ascii_lowercase();
    match low.as_str() {
        "tools/toolsnodraw" => 0,
        "tools/toolsclip" => 1,
        "tools/toolsplayerclip" => 2,
        "tools/toolsskybox" => 3,
        "tools/toolstrigger" => 4,
        "tools/toolsinvisible" => 5,
        "tools/toolshint" | "tools/toolsskip" | "tools/toolsareaportal" => 6,
        _ if low.starts_with("tools/") => 7,
        _ if low.starts_with("dev/dev_measure") => 8,
        _ if low.starts_with("dev/") || low.starts_with("editor/") => 9,
        _ => 10,
    }
}

/// Building-first relevance sort key for brush materials: normal architectural building textures
/// (*Concrete, Wall, Wood, Nature, Metal*) always rank ahead of `dev/*` and `tools/*`.
pub fn material_relevance_rank(material: &str) -> u8 {
    let low = material.replace('\\', "/").to_ascii_lowercase();
    if matches!(
        low.as_str(),
        "concrete/concretefloor001a"
            | "concrete/concretewall001a"
            | "brick/brickwall001a"
            | "wood/woodwall003a"
            | "wood/woodfloor001a"
            | "nature/grassfloor002a"
            | "metal/metalwall001a"
            | "plaster/plasterwall003a"
            | "stone/stonewall002a"
    ) {
        0
    } else if low.contains("/decals/")
        || low.starts_with("decals/")
        || low.contains("decal")
        || low.contains("/props/")
        || low.starts_with("props/")
    {
        4
    } else if low.starts_with("concrete/")
        || low.starts_with("brick/")
        || low.starts_with("plaster/")
        || low.starts_with("stone/")
        || low.starts_with("wood/")
        || low.starts_with("nature/")
        || low.starts_with("metal/")
    {
        1
    } else if (low.starts_with("common/concrete/")
        || low.starts_with("common/metal/")
        || low.starts_with("common/wood/")
        || low.starts_with("common/stene/")
        || low.starts_with("common/brick/")
        || low.starts_with("common/stone/")
        || low.starts_with("common/nature/")
        || low.starts_with("imperial/")
        || low.starts_with("nf/")
        || low.starts_with("emp_"))
        && !low.contains("/fabric/")
        && !low.contains("/glass/")
    {
        2
    } else if !low.starts_with("dev/") && !low.starts_with("tools/") && !low.starts_with("editor/")
    {
        3
    } else if low.starts_with("dev/dev_measure") || low.starts_with("dev/reflectivity_") {
        5
    } else if tool_priority_rank(&low) <= 5 {
        6
    } else {
        7
    }
}

/// Builds a balanced initial `All` showcase ordering so the top rows immediately present Concrete,
/// Wall, Wood, Nature, and Metal materials side by side before trailing categories.
pub(crate) fn build_building_first_order(mut raw: Vec<String>) -> Vec<String> {
    raw.sort_by(|a, b| {
        material_relevance_rank(a)
            .cmp(&material_relevance_rank(b))
            .then_with(|| a.to_ascii_lowercase().cmp(&b.to_ascii_lowercase()))
    });

    const SHOWCASE_CATS: [MaterialCategory; 5] = [
        MaterialCategory::Concrete,
        MaterialCategory::Wall,
        MaterialCategory::WoodBrick,
        MaterialCategory::Nature,
        MaterialCategory::Metal,
    ];
    const ROUNDS: usize = 4;

    let mut buckets: [Vec<usize>; 5] = Default::default();
    for (idx, mat) in raw.iter().enumerate() {
        let cat = classify_material_category(mat);
        if let Some(pos) = SHOWCASE_CATS.iter().position(|&c| c == cat)
            && buckets[pos].len() < ROUNDS
        {
            buckets[pos].push(idx);
        }
    }

    let mut used = vec![false; raw.len()];
    let mut ordered = Vec::with_capacity(raw.len());
    for round in 0..ROUNDS {
        for bucket in &buckets {
            if let Some(&idx) = bucket.get(round)
                && !used[idx]
            {
                used[idx] = true;
                ordered.push(raw[idx].clone());
            }
        }
    }
    for (idx, mat) in raw.into_iter().enumerate() {
        if !used[idx] {
            ordered.push(mat);
        }
    }
    ordered
}

/// Returns `true` only when `query` explicitly asks for a non-brush shader family (`models/`,
/// `vgui`, `skybox/`, `particle`, `maps/`, `_model`, `sprites`, `effects`).
pub(crate) fn query_requests_non_brush(q: &str) -> bool {
    q.contains("models/")
        || q.contains("vgui")
        || q.contains("skybox/")
        || q.contains("particle")
        || q.contains("maps/")
        || q.contains("_model")
        || q.contains("sprites")
        || q.contains("effects")
        || q.contains("minimap")
}

/// Returns `true` when `material` is a non-brush HUD/model/particle/skybox shader that should be
/// filtered out of the default brush material browser (unless explicitly searched for).
pub(crate) fn is_non_brush_material(material: &str) -> bool {
    let low = material.replace('\\', "/").to_ascii_lowercase();
    low.starts_with("vgui/")
        || low.starts_with("models/")
        || low.contains("/models/")
        || low.starts_with("particle/")
        || low.starts_with("particles/")
        || low.starts_with("effects/")
        || low.starts_with("skybox/")
        || low.starts_with("minimap/")
        || low.starts_with("tutorial/")
        || low.starts_with("debug/")
        || low.starts_with("sprites/")
        || low.starts_with("hud/")
        || low.starts_with("console/")
        || low.starts_with("maps/")
        || low.ends_with("_model")
}

/// Classifies a brush material path into its Material Browser category.
pub fn classify_material_category(material: &str) -> MaterialCategory {
    let low = material.replace('\\', "/").to_ascii_lowercase();
    if low.starts_with("dev/") || low.starts_with("tools/") || low.starts_with("editor/") {
        return MaterialCategory::DevTools;
    }
    if low.contains("water") || low.contains("slime") {
        return MaterialCategory::Water;
    }
    if low.starts_with("concrete/")
        || low.contains("/concrete/")
        || low.contains("cement")
        || low.contains("asphalt")
        || low.contains("paving")
    {
        if low.contains("wall") && !low.contains("floor") && !low.contains("paving") {
            return MaterialCategory::Wall;
        }
        return MaterialCategory::Concrete;
    }
    if low.starts_with("nature/")
        || low.contains("grass")
        || low.contains("dirt")
        || low.contains("sand")
        || low.contains("snow")
        || low.contains("rock")
        || low.contains("cliff")
        || low.contains("mud")
        || low.contains("ground")
    {
        return MaterialCategory::Nature;
    }
    if low.contains("wood") || low.contains("plank") {
        return MaterialCategory::WoodBrick;
    }
    if low.contains("metal")
        || low.contains("steel")
        || low.contains("grate")
        || low.contains("pipe")
        || low.contains("industrial")
        || low.contains("vent")
    {
        return MaterialCategory::Metal;
    }
    if low.contains("brick")
        || low.contains("plaster")
        || low.contains("stone")
        || low.contains("tile")
        || low.contains("facade")
        || low.contains("siding")
        || low.contains("wall")
    {
        return MaterialCategory::Wall;
    }
    MaterialCategory::Concrete
}

/// Box-filter downsamples `src` RGBA8 texture to fit within `max_dim × max_dim` for UI thumbnails.
pub(crate) fn downsample_rgba_thumbnail(src: &SessionTexture, max_dim: u32) -> SessionTexture {
    let max_d = max_dim.clamp(8, 128);
    if src.width == 0 || src.height == 0 || (src.width <= max_d && src.height <= max_d) {
        return src.clone();
    }
    let (dst_w, dst_h) = if src.width >= src.height {
        let h = ((u64::from(src.height) * u64::from(max_d)) / u64::from(src.width)).max(1) as u32;
        (max_d, h)
    } else {
        let w = ((u64::from(src.width) * u64::from(max_d)) / u64::from(src.height)).max(1) as u32;
        (w, max_d)
    };
    let mut rgba8 = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
    for y in 0..dst_h {
        let sy0 = (u64::from(y) * u64::from(src.height) / u64::from(dst_h)) as u32;
        let sy1 = ((u64::from(y + 1) * u64::from(src.height) / u64::from(dst_h)) as u32)
            .max(sy0 + 1)
            .min(src.height);
        for x in 0..dst_w {
            let sx0 = (u64::from(x) * u64::from(src.width) / u64::from(dst_w)) as u32;
            let sx1 = ((u64::from(x + 1) * u64::from(src.width) / u64::from(dst_w)) as u32)
                .max(sx0 + 1)
                .min(src.width);
            let mut acc = [0u32; 4];
            let mut cnt = 0u32;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    let idx = ((sy as usize) * (src.width as usize) + (sx as usize)) * 4;
                    if idx + 3 < src.rgba8.len() {
                        acc[0] += u32::from(src.rgba8[idx]);
                        acc[1] += u32::from(src.rgba8[idx + 1]);
                        acc[2] += u32::from(src.rgba8[idx + 2]);
                        acc[3] += u32::from(src.rgba8[idx + 3]);
                        cnt += 1;
                    }
                }
            }
            let out = ((y as usize) * (dst_w as usize) + (x as usize)) * 4;
            if let Some(r) = acc[0].checked_div(cnt) {
                rgba8[out] = r as u8;
                rgba8[out + 1] = acc[1].checked_div(cnt).unwrap_or(0) as u8;
                rgba8[out + 2] = acc[2].checked_div(cnt).unwrap_or(0) as u8;
                rgba8[out + 3] = acc[3].checked_div(cnt).unwrap_or(0) as u8;
            }
        }
    }
    SessionTexture {
        material: src.material.clone(),
        width: dst_w,
        height: dst_h,
        rgba8,
    }
}
