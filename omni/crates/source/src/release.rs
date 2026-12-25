//! Empires minimap overview descriptor generator, release versioning,
//! and atomic dedicated-server / FastDL bundle writer (Raum 8 / Paket 6.3a).

use std::fs;
use std::path::{Path, PathBuf};

use omni_map::{Entity, Map};
use serde::{Deserialize, Serialize};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::bzip2_write::encode_bzip2;
use crate::map_config::{
    MapBriefingConfig, MapReleaseConfig, format_cvar_float, render_map_cfg, sanitize_kv_text,
};
use crate::minimap_render::{encode_vtf_72_bgr888_overview, render_minimap_for_config_with_filter};
use crate::release_skybox::{
    PlayableGeometryFilter, classify_playable_geometry, compute_playable_bounds_with_filter,
};
use crate::vpk::AssetError;

pub use crate::release_skybox::{
    compute_playable_bounds_excluding_skybox, is_point_in_3d_skybox, skybox_exclusion_aabbs,
};

pub const OVERVIEW_SIZE_PX: u32 = 1024;

/// Release channel stage for [`bump_map_version_stage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReleaseStage {
    Alpha,
    Beta,
    Rc,
    Final,
}

/// Square Empires tactical minimap overview specification (`emp_info_map_overview` + `resource/maps/<map>.txt`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MinimapOverview {
    pub map_name: String,
    pub pos_x: f64,
    pub pos_y: f64,
    pub scale: f64,
    pub min_bounds_x: f64,
    pub min_bounds_y: f64,
    pub max_bounds_x: f64,
    pub max_bounds_y: f64,
    pub sector_width: u32,
    pub sector_height: u32,
}

/// Summary of files and diagnostics emitted by [`write_atomic_release_bundle`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReleaseBundleResult {
    pub map_name: String,
    pub output_root: PathBuf,
    pub maps_vtf: PathBuf,
    pub maps_vmt: PathBuf,
    pub vgui_vtf: PathBuf,
    pub vgui_vmt: PathBuf,
    pub resource_txt: PathBuf,
    pub map_cfg: PathBuf,
    pub map_res: PathBuf,
    pub bsp_path: Option<PathBuf>,
    pub fastdl_bz2_path: Option<PathBuf>,
    pub fastdl_bz2_bytes: Option<u64>,
    pub tunnel_cells: usize,
    pub excluded_skybox_blocks: usize,
}

impl MinimapOverview {
    /// Build a matching `emp_info_map_overview` join/spectator overview camera centered over the map.
    ///
    /// Per `empires.fgd`, `emp_info_map_overview` carries `origin` and `angles` (no `scale` key;
    /// minimap scaling lives exclusively in `resource/maps/<map>.txt`).
    pub fn to_entity(&self, z_height: f64) -> Entity {
        Entity::point("overview_main", "emp_info_map_overview")
            .with_name("overview_main")
            .with_property(
                "origin",
                format!("{:.0} {:.0} {:.0}", self.pos_x, self.pos_y, z_height),
            )
            .with_property("angles", "90 0 0")
    }

    /// Render the canonical Empires `resource/maps/<map_name>.txt` overview descriptor with defaults.
    pub fn to_resource_txt(&self) -> String {
        self.to_resource_txt_with_briefing(&MapBriefingConfig::default())
    }

    /// Render `resource/maps/<map_name>.txt` applying sanitized briefing text and zoom limits.
    pub fn to_resource_txt_with_briefing(&self, briefing: &MapBriefingConfig) -> String {
        format!(
            "\"{name}\"\n\
             {{\n\
             \t\"image\"\t\t\"maps/{name}\"\n\
             \n\
             \t\"min_image_x\"\t\"0\"\n\
             \t\"min_image_y\"\t\"0\"\n\
             \n\
             \t\"max_image_x\"\t\"{px}\"\n\
             \t\"max_image_y\"\t\"{px}\"\n\
             \n\
             \t\"min_bounds_x\"\t\"{min_x}\"\n\
             \t\"min_bounds_y\"\t\"{min_y}\"\n\
             \n\
             \t\"max_bounds_x\"\t\"{max_x}\"\n\
             \t\"max_bounds_y\"\t\"{max_y}\"\n\
             \n\
             \t\"sector_width\"\t\"{sw}\"\n\
             \t\"sector_height\"\t\"{sh}\"\n\
             \n\
             \t\"min_zoom\"\t\"{min_zoom}\"\n\
             \t\"max_zoom\"\t\"{max_zoom}\"\n\
             \n\
             \t\"nf_description\" \"{nf_desc}\"\n\
             \t\"nf_objective\" \"{nf_obj}\"\n\
             \t\"imp_description\" \"{imp_desc}\"\n\
             \t\"imp_objective\" \"{imp_obj}\"\n\
             }}\n",
            name = self.map_name,
            px = OVERVIEW_SIZE_PX,
            min_x = format_bound(self.min_bounds_x),
            min_y = format_bound(self.min_bounds_y),
            max_x = format_bound(self.max_bounds_x),
            max_y = format_bound(self.max_bounds_y),
            sw = self.sector_width,
            sh = self.sector_height,
            min_zoom = format_cvar_float(briefing.min_zoom, 1.0),
            max_zoom = format_cvar_float(briefing.max_zoom, 0.25),
            nf_desc = sanitize_kv_text(&briefing.nf_description),
            nf_obj = sanitize_kv_text(&briefing.nf_objective),
            imp_desc = sanitize_kv_text(&briefing.imp_description),
            imp_obj = sanitize_kv_text(&briefing.imp_objective),
        )
    }
}

/// Compute `(cols, rows)` matching Empires `server_srv.so::CEmpPlayerShared::GetCoords`.
pub fn sector_grid_dims(overview: &MinimapOverview) -> (usize, usize) {
    let sw = overview.sector_width.clamp(64, OVERVIEW_SIZE_PX) as usize;
    let sh = overview.sector_height.clamp(64, OVERVIEW_SIZE_PX) as usize;
    let ov = OVERVIEW_SIZE_PX as usize;
    (ov.div_ceil(sw), ov.div_ceil(sh))
}

/// Convert a zero-based sector column index into Empires column letters (`0 -> "A"`, `26 -> "AA"`).
pub(crate) fn sector_column_label(mut col: usize) -> String {
    let mut chars = Vec::new();
    loop {
        chars.push((b'A' + (col % 26) as u8) as char);
        if col < 26 {
            break;
        }
        col = col / 26 - 1;
    }
    chars.into_iter().rev().collect()
}

/// Return the exact Empires 2.39 sector code (e.g. `"A1"`, `"C3"`, `"E5"`) for world XY `(wx, wy)`.
pub fn sector_code_at_world(overview: &MinimapOverview, wx: f64, wy: f64) -> String {
    let (cols, rows) = sector_grid_dims(overview);
    let sw = overview.sector_width.clamp(64, OVERVIEW_SIZE_PX) as usize;
    let sh = overview.sector_height.clamp(64, OVERVIEW_SIZE_PX) as usize;
    let span_x = (overview.max_bounds_x - overview.min_bounds_x).max(1.0);
    let span_y = (overview.min_bounds_y - overview.max_bounds_y).max(1.0);
    let cx = (overview.min_bounds_x + overview.max_bounds_x) * 0.5;
    let cy = (overview.min_bounds_y + overview.max_bounds_y) * 0.5;
    let wx = if wx.is_finite() { wx } else { cx };
    let wy = if wy.is_finite() { wy } else { cy };
    let u = ((wx - overview.min_bounds_x) / span_x).clamp(0.0, 1.0);
    let v = ((overview.min_bounds_y - wy) / span_y).clamp(0.0, 1.0);
    let img_x = (u * f64::from(OVERVIEW_SIZE_PX)).floor().max(0.0) as usize;
    let img_y = (v * f64::from(OVERVIEW_SIZE_PX)).floor().max(0.0) as usize;
    let col = (img_x / sw).min(cols - 1);
    let row = (img_y / sh).min(rows - 1);
    format!("{}{}", sector_column_label(col), rows - row)
}

/// Compute square, centered Empires minimap overview bounds from `map`'s playable world geometry.
pub fn compute_minimap_overview(map: &Map, map_name: &str) -> MinimapOverview {
    compute_overview_inner(map, map_name, &MapBriefingConfig::default())
}

/// Compute [`MinimapOverview`] applying [`MapReleaseConfig::briefing`] framing and sector overrides.
pub fn compute_minimap_overview_for_config(map: &Map, cfg: &MapReleaseConfig) -> MinimapOverview {
    compute_overview_inner(map, &cfg.map_name, &cfg.briefing)
}

fn compute_overview_inner(
    map: &Map,
    map_name: &str,
    briefing: &MapBriefingConfig,
) -> MinimapOverview {
    let filter = classify_playable_geometry(map);
    compute_overview_with_filter(map, map_name, briefing, &filter)
}

fn compute_overview_with_filter(
    map: &Map,
    map_name: &str,
    briefing: &MapBriefingConfig,
    filter: &PlayableGeometryFilter,
) -> MinimapOverview {
    let clean_name = sanitize_map_name(map_name);
    let bounds = compute_playable_bounds_with_filter(map, filter);
    let (base_cx, base_cy, base_side) = match bounds {
        Some(b) => {
            let sz = b.size();
            let c = b.center();
            (c.x, c.y, sz.x.max(sz.y).max(1024.0))
        }
        None => (0.0, 0.0, 2048.0),
    };
    let pad_pct = briefing.editor.clamped_padding_pct();
    let (off_x, off_y) = briefing.editor.sanitized_offset_xy();
    let (cx, cy) = (base_cx + off_x, base_cy + off_y);
    let side = base_side * (1.0 + pad_pct / 100.0);
    let half = side * 0.5;
    let scale = side / f64::from(OVERVIEW_SIZE_PX);
    let auto_sector: u32 = if side <= 20_480.0 { 256 } else { 205 };
    let sector = briefing
        .sector_override_px
        .map(|px| px.clamp(64, OVERVIEW_SIZE_PX))
        .unwrap_or(auto_sector);

    // Empires north-up convention: min_bounds_y is north (+Y), max_bounds_y is south (-Y).
    MinimapOverview {
        map_name: clean_name,
        pos_x: cx,
        pos_y: cy,
        scale,
        min_bounds_x: cx - half,
        min_bounds_y: cy + half,
        max_bounds_x: cx + half,
        max_bounds_y: cy - half,
        sector_width: sector,
        sector_height: sector,
    }
}

/// Sanitize a map name to Source-safe lowercase `[a-z0-9_]` characters.
pub fn sanitize_map_name(raw: &str) -> String {
    let mut out = String::new();
    for ch in raw.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' {
            out.push(ch);
        } else if ch == '-' || ch == ' ' {
            out.push('_');
        }
    }
    if out.is_empty() {
        "emp_untitled".to_owned()
    } else {
        out
    }
}

/// Deterministically bump an Empires release version suffix (`_a1` -> `_a2`, `_b2` -> `_b3`, `_rc1` -> `_rc2`, `_v1` -> `_v2`).
pub fn bump_map_version(name: &str) -> String {
    let clean = sanitize_map_name(name);
    if let (stem, Some((prefix, num))) = split_version_suffix(&clean) {
        return format!("{stem}_{prefix}{}", num + 1);
    }
    format!("{clean}_a1")
}

/// Transition or bump an Empires map version name to an optional [`ReleaseStage`].
pub fn bump_map_version_stage(name: &str, stage: Option<ReleaseStage>) -> String {
    let Some(target) = stage else {
        return bump_map_version(name);
    };
    let clean = sanitize_map_name(name);
    let (stem, existing) = split_version_suffix(&clean);
    let tag = match target {
        ReleaseStage::Alpha => "a",
        ReleaseStage::Beta => "b",
        ReleaseStage::Rc => "rc",
        ReleaseStage::Final => return stem.to_owned(),
    };
    if let Some((prefix, num)) = existing
        && prefix == tag
    {
        return format!("{stem}_{tag}{}", num + 1);
    }
    format!("{stem}_{tag}1")
}

/// Generate the `materials/maps/<map>.vmt` UnlitGeneric overview material descriptor.
pub fn overview_vmt_text(map_name: &str) -> String {
    vmt_text_for(&format!("maps/{}", sanitize_map_name(map_name)))
}

/// Generate the `materials/vgui/maps/<map>.vmt` UnlitGeneric loading/VGUI overview material descriptor.
pub fn vgui_overview_vmt_text(map_name: &str) -> String {
    vmt_text_for(&format!("vgui/maps/{}", sanitize_map_name(map_name)))
}

fn vmt_text_for(base_texture: &str) -> String {
    format!(
        "\"UnlitGeneric\"\n\
         {{\n\
         \t\"$baseTexture\"\t\t\"{base_texture}\"\n\
         \t\"$vertexcolor\"\t\t\"1\"\n\
         \t\"$vertexalpha\"\t\t\"1\"\n\
         \t\"$no_fullbright\"\t\"1\"\n\
         \t\"$ignorez\"\t\t\"1\"\n\
         \t\"%keywords\"\t\t\"empires\"\n\
         }}\n"
    )
}

/// Generate the `maps/<map>.res` FastDL resource manifest listing all 5 overview/briefing files.
pub fn map_res_manifest_text(map_name: &str) -> String {
    let clean = sanitize_map_name(map_name);
    format!(
        "\"Resources\"\n\
         {{\n\
         \t\"materials/maps/{clean}.vtf\"\t\"file\"\n\
         \t\"materials/maps/{clean}.vmt\"\t\"file\"\n\
         \t\"materials/vgui/maps/{clean}.vtf\"\t\"file\"\n\
         \t\"materials/vgui/maps/{clean}.vmt\"\t\"file\"\n\
         \t\"resource/maps/{clean}.txt\"\t\"file\"\n\
         }}\n"
    )
}

/// Atomically write the complete 1-click Empires dedicated-server / FastDL release bundle.
pub fn write_atomic_release_bundle(
    map: &Map,
    cfg: &MapReleaseConfig,
    output_root: &Path,
    compiled_bsp: Option<&Path>,
    write_fastdl_bz2: bool,
) -> Result<ReleaseBundleResult, AssetError> {
    let raw_name = cfg.map_name.trim();
    if raw_name.is_empty()
        || raw_name.contains("..")
        || raw_name.contains('/')
        || raw_name.contains('\\')
        || raw_name.contains('\0')
    {
        return Err(AssetError::InvalidFormat(format!(
            "unsafe release map name `{}`",
            cfg.map_name
        )));
    }
    let map_name = sanitize_map_name(raw_name);
    let mut normalized_cfg = cfg.clone();
    normalized_cfg.map_name = map_name.clone();

    // Prepare every payload (incl. optional `.bsp` read and `.bsp.bz2` encode) before writing any file.
    let dst_bsp = output_root.join("maps").join(format!("{map_name}.bsp"));
    let dst_bz2 = output_root.join("maps").join(format!("{map_name}.bsp.bz2"));
    let prepared_bsp: Option<(Vec<u8>, bool, Option<Vec<u8>>)> = match compiled_bsp {
        Some(src_bsp) => {
            let bsp_raw = fs::read(src_bsp)?;
            let same_file = matches!(
                (fs::canonicalize(src_bsp), fs::canonicalize(&dst_bsp)),
                (Ok(a), Ok(b)) if a == b
            );
            let bz2 = write_fastdl_bz2.then(|| encode_bzip2(&bsp_raw));
            Some((bsp_raw, same_file, bz2))
        }
        None => None,
    };

    let filter = classify_playable_geometry(map);
    let overview = compute_overview_with_filter(
        map,
        &normalized_cfg.map_name,
        &normalized_cfg.briefing,
        &filter,
    );
    let rendered = render_minimap_for_config_with_filter(
        map,
        &overview,
        OVERVIEW_SIZE_PX,
        &normalized_cfg.briefing,
        &filter,
    );
    let tunnel_cells = rendered.tunnel_cells;
    let excluded_skybox_blocks = rendered.excluded_skybox_blocks;
    let vtf_bytes =
        encode_vtf_72_bgr888_overview(OVERVIEW_SIZE_PX, OVERVIEW_SIZE_PX, &rendered.rgb8)
            .map_err(AssetError::InvalidFormat)?;

    let maps_vmt_text = overview_vmt_text(&map_name);
    let vgui_vmt_text = vgui_overview_vmt_text(&map_name);
    let res_txt = overview.to_resource_txt_with_briefing(&normalized_cfg.briefing);
    let cfg_txt = render_map_cfg(&normalized_cfg);
    let res_manifest = map_res_manifest_text(&map_name);

    let maps_vtf = output_root
        .join("materials")
        .join("maps")
        .join(format!("{map_name}.vtf"));
    let maps_vmt = output_root
        .join("materials")
        .join("maps")
        .join(format!("{map_name}.vmt"));
    let vgui_vtf = output_root
        .join("materials")
        .join("vgui")
        .join("maps")
        .join(format!("{map_name}.vtf"));
    let vgui_vmt = output_root
        .join("materials")
        .join("vgui")
        .join("maps")
        .join(format!("{map_name}.vmt"));
    let resource_txt = output_root
        .join("resource")
        .join("maps")
        .join(format!("{map_name}.txt"));
    let map_cfg = output_root
        .join("cfg")
        .join("maps")
        .join(format!("{map_name}.cfg"));
    let map_res = output_root.join("maps").join(format!("{map_name}.res"));

    for (path, bytes) in [
        (&maps_vtf, vtf_bytes.as_slice()),
        (&maps_vmt, maps_vmt_text.as_bytes()),
        (&vgui_vtf, vtf_bytes.as_slice()),
        (&vgui_vmt, vgui_vmt_text.as_bytes()),
        (&resource_txt, res_txt.as_bytes()),
        (&map_cfg, cfg_txt.as_bytes()),
        (&map_res, res_manifest.as_bytes()),
    ] {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        atomic_write_bytes(path, bytes)?;
    }

    let mut bsp_path = None;
    let mut fastdl_bz2_path = None;
    let mut fastdl_bz2_bytes = None;
    if let Some((bsp_raw, same_file, bz2_opt)) = prepared_bsp {
        if let Some(parent) = dst_bsp.parent() {
            fs::create_dir_all(parent)?;
        }
        if !same_file {
            atomic_write_bytes(&dst_bsp, &bsp_raw)?;
        }
        if let Some(bz2) = bz2_opt {
            atomic_write_bytes(&dst_bz2, &bz2)?;
            fastdl_bz2_bytes = Some(bz2.len() as u64);
            fastdl_bz2_path = Some(dst_bz2);
        }
        bsp_path = Some(dst_bsp);
    }

    Ok(ReleaseBundleResult {
        map_name,
        output_root: output_root.to_path_buf(),
        maps_vtf,
        maps_vmt,
        vgui_vtf,
        vgui_vmt,
        resource_txt,
        map_cfg,
        map_res,
        bsp_path,
        fastdl_bz2_path,
        fastdl_bz2_bytes,
        tunnel_cells,
        excluded_skybox_blocks,
    })
}

fn split_version_suffix(clean: &str) -> (&str, Option<(&str, u32)>) {
    if let Some((stem, suffix)) = clean.rsplit_once('_') {
        for prefix in ["rc", "a", "b", "v"] {
            if let Some(digits) = suffix.strip_prefix(prefix)
                && !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && let Ok(num) = digits.parse::<u32>()
            {
                return (stem, Some((prefix, num)));
            }
        }
    }
    (clean, None)
}

fn format_bound(v: f64) -> String {
    let rounded = v.round();
    if (v - rounded).abs() < 1e-4 {
        format!("{}", rounded as i64)
    } else {
        format!("{v:.2}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::empires_starter::create_empires_starter_map;

    #[test]
    fn bumps_empires_map_versions_cleanly() {
        assert_eq!(bump_map_version("emp_canyon"), "emp_canyon_a1");
        assert_eq!(bump_map_version("emp_canyon_a1"), "emp_canyon_a2");
        assert_eq!(bump_map_version("emp_canyon_a9"), "emp_canyon_a10");
        assert_eq!(bump_map_version("emp_canyon_b2"), "emp_canyon_b3");
        assert_eq!(bump_map_version("emp_canyon_rc1"), "emp_canyon_rc2");
        assert_eq!(bump_map_version("emp_canyon_v4"), "emp_canyon_v5");
    }

    #[test]
    fn computes_square_overview_and_resource_txt() {
        let map = create_empires_starter_map().expect("starter");
        let ov = compute_minimap_overview(&map, "emp_hutte_a1");
        assert_eq!(ov.map_name, "emp_hutte_a1");
        assert!(ov.scale >= 2.0);
        assert!(ov.min_bounds_y > ov.max_bounds_y);
        assert_eq!(ov.sector_width, 256);
        assert_eq!(ov.sector_height, 256);
        let txt = ov.to_resource_txt();
        assert!(txt.contains("\"emp_hutte_a1\""));
        assert!(txt.contains("\"image\"\t\t\"maps/emp_hutte_a1\""));
        assert!(txt.contains("\"sector_width\"\t\"256\""));
        assert!(txt.contains("\"min_bounds_x\""));
        assert!(txt.contains("\"max_bounds_y\""));
        let ent = ov.to_entity(800.0);
        assert_eq!(ent.classname, "emp_info_map_overview");
        assert_eq!(
            ent.properties.get("angles").map(String::as_str),
            Some("90 0 0")
        );
        assert!(!ent.properties.contains_key("scale"));
    }
}
