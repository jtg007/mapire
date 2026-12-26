//! The five files that Empires reads for the minimap and the briefing of a map.

use std::fs;
use std::path::{Path, PathBuf};

use omni_map::Map;

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::map_config::MapReleaseConfig;
use crate::minimap_render::{encode_vtf_72_bgr888_overview, render_minimap_for_config_with_filter};
use crate::release::{OVERVIEW_SIZE_PX, compute_overview_with_filter, sanitize_map_name};
use crate::release_skybox::classify_playable_geometry;
use crate::vpk::AssetError;

/// Minimap contents that are ready to be written.
pub struct PreparedMinimap {
    map_name: String,
    vtf: Vec<u8>,
    resource_txt: String,
    tunnel_cells: usize,
    excluded_skybox_blocks: usize,
}

/// Paths of the written files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MinimapFiles {
    pub maps_vtf: PathBuf,
    pub maps_vmt: PathBuf,
    pub vgui_vtf: PathBuf,
    pub vgui_vmt: PathBuf,
    pub resource_txt: PathBuf,
    pub tunnel_cells: usize,
    pub excluded_skybox_blocks: usize,
}

/// Draw the minimap of `map` and its description for the map name in `cfg`.
pub fn prepare_minimap_files(
    map: &Map,
    cfg: &MapReleaseConfig,
) -> Result<PreparedMinimap, AssetError> {
    let map_name = sanitize_map_name(&cfg.map_name);
    let filter = classify_playable_geometry(map);
    let overview = compute_overview_with_filter(map, &map_name, &cfg.briefing, &filter);
    let size = OVERVIEW_SIZE_PX;
    let drawn = render_minimap_for_config_with_filter(map, &overview, size, &cfg.briefing, &filter);
    Ok(PreparedMinimap {
        vtf: encode_vtf_72_bgr888_overview(size, size, &drawn.rgb8)
            .map_err(AssetError::InvalidFormat)?,
        resource_txt: overview.to_resource_txt_with_briefing(&cfg.briefing),
        tunnel_cells: drawn.tunnel_cells,
        excluded_skybox_blocks: drawn.excluded_skybox_blocks,
        map_name,
    })
}

impl PreparedMinimap {
    /// Write the files below `root`, which has the layout of a game folder.
    pub fn write(&self, root: &Path) -> Result<MinimapFiles, AssetError> {
        let name = &self.map_name;
        let maps = root.join("materials").join("maps");
        let vgui = root.join("materials").join("vgui").join("maps");
        let texts = root.join("resource").join("maps");
        for dir in [&maps, &vgui, &texts] {
            fs::create_dir_all(dir)?;
        }
        let files = MinimapFiles {
            maps_vtf: maps.join(format!("{name}.vtf")),
            maps_vmt: maps.join(format!("{name}.vmt")),
            vgui_vtf: vgui.join(format!("{name}.vtf")),
            vgui_vmt: vgui.join(format!("{name}.vmt")),
            resource_txt: texts.join(format!("{name}.txt")),
            tunnel_cells: self.tunnel_cells,
            excluded_skybox_blocks: self.excluded_skybox_blocks,
        };
        atomic_write_bytes(&files.maps_vtf, &self.vtf)?;
        atomic_write_bytes(&files.maps_vmt, overview_vmt_text(name).as_bytes())?;
        atomic_write_bytes(&files.vgui_vtf, &self.vtf)?;
        atomic_write_bytes(&files.vgui_vmt, vgui_overview_vmt_text(name).as_bytes())?;
        atomic_write_bytes(&files.resource_txt, self.resource_txt.as_bytes())?;
        Ok(files)
    }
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
