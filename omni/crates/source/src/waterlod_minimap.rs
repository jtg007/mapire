//! Zero-edict `WaterLOD` live animated minimap generator for Source SDK 2013 / Empires.
//!
//! Uses the `fun_croquet_a2`-proven `water_lod_control` -> `WaterLOD` VMT proxy technique to drive
//! up to two independent animated HUD minimap layers (`$frame` via `cheapwaterstartdistance`, and
//! optional `$detailframe` via `cheapwaterenddistance` + `$detailblendmode 5`) at 0 runtime edicts.

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::minimap_files::vgui_overview_vmt_text;
use crate::minimap_render::encode_vtf_72_bgr888_overview;
use crate::release::sanitize_map_name;
use crate::vpk::AssetError;
use crate::vtf_frames::encode_vtf_72_rgba8_frames;

pub use crate::waterlod_draw::{
    blank_overlay_rgba8, composite_rgba8_over_rgb8, draw_overlay_arrow, draw_overlay_bar,
    draw_overlay_circle, draw_overlay_ring, draw_overlay_sector,
};

const MIN_MAP_DIM: u32 = 16;
const MAX_MAP_DIM: u32 = 2048;

/// Specification describing a multi-frame `WaterLOD` live animated minimap setup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaterLodMinimapSpec {
    pub map_name: String,
    pub size: u32,
    pub layer1_frame_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer2_frame_count: Option<usize>,
}

/// Output file paths and frame counts written by [`write_waterlod_minimap`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaterLodMinimapResult {
    pub map_name: String,
    pub maps_vtf: PathBuf,
    pub maps_vmt: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer2_vtf: Option<PathBuf>,
    pub vgui_vtf: PathBuf,
    pub vgui_vmt: PathBuf,
    pub resource_txt: PathBuf,
    pub layer1_frames: usize,
    pub layer2_frames: usize,
}

/// Generate the `UnlitGeneric` + `WaterLOD` VMT text for `materials/maps/<map_name>.vmt`.
///
/// Maps `water_lod_control.cheapwaterstartdistance` -> `$frame` (via `Multiply`/`Int`/`Clamp`),
/// and when `layer2_frames` is `Some(n)` with `n > 0`, also binds `$detail "maps/<name>_layer2"`
/// (`$detailblendmode 5`) and maps `cheapwaterenddistance` -> `$detailframe`.
pub fn waterlod_overview_vmt_text(
    map_name: &str,
    layer1_frames: usize,
    layer2_frames: Option<usize>,
) -> String {
    let clean = sanitize_map_name(map_name);
    let max_f1 = layer1_frames.saturating_sub(1);
    let l2_count = layer2_frames.filter(|&n| n > 0);

    let mut out = String::new();
    out.push_str("\"UnlitGeneric\"\n{\n");
    out.push_str(&format!("\t\"$basetexture\"\t\t\"maps/{clean}\"\n"));
    if l2_count.is_some() {
        out.push_str(&format!("\t\"$detail\"\t\t\"maps/{clean}_layer2\"\n"));
        out.push_str("\t\"$detailscale\"\t\t\"1\"\n");
        out.push_str("\t\"$detailblendmode\"\t\"5\"\n");
        out.push_str("\t\"$detailblendfactor\"\t\"1\"\n");
    }
    out.push_str("\t\"$vertexcolor\"\t\t\"1\"\n");
    out.push_str("\t\"$vertexalpha\"\t\t\"1\"\n");
    out.push_str("\t\"$no_fullbright\"\t\"1\"\n");
    out.push_str("\t\"$ignorez\"\t\t\"1\"\n");
    out.push_str("\t\"%keywords\"\t\t\"empires\"\n\n");

    out.push_str("\t\"$CHEAPWATERSTARTDISTANCE\"\t\"0.0\"\n");
    out.push_str("\t\"$CHEAPWATERENDDISTANCE\"\t\"0.0\"\n");
    out.push_str("\t\"$wl_one\"\t\t\"1\"\n");
    out.push_str("\t\"$wl_zero\"\t\t\"0\"\n");
    out.push_str(&format!("\t\"$wl_max_frame\"\t\t\"{max_f1}\"\n"));
    out.push_str("\t\"$wl_raw_frame\"\t\t\"0\"\n");
    if let Some(n2) = l2_count {
        let max_f2 = n2.saturating_sub(1);
        out.push_str(&format!("\t\"$wl_max_detailframe\"\t\"{max_f2}\"\n"));
        out.push_str("\t\"$wl_raw_detailframe\"\t\"0\"\n");
    }
    out.push_str("\n\t\"Proxies\"\n\t{\n");
    out.push_str("\t\t\"WaterLOD\"\n\t\t{\n\t\t}\n");
    out.push_str(
        "\t\t\"Multiply\"\n\t\t{\n\
         \t\t\t\"srcVar1\"\t\"$CHEAPWATERSTARTDISTANCE\"\n\
         \t\t\t\"srcVar2\"\t\"$wl_one\"\n\
         \t\t\t\"resultVar\"\t\"$wl_raw_frame\"\n\t\t}\n",
    );
    out.push_str(
        "\t\t\"Int\"\n\t\t{\n\
         \t\t\t\"srcVar1\"\t\"$wl_raw_frame\"\n\
         \t\t\t\"resultVar\"\t\"$wl_raw_frame\"\n\t\t}\n",
    );
    out.push_str(
        "\t\t\"Clamp\"\n\t\t{\n\
         \t\t\t\"srcVar1\"\t\"$wl_raw_frame\"\n\
         \t\t\t\"min\"\t\t\"$wl_zero\"\n\
         \t\t\t\"max\"\t\t\"$wl_max_frame\"\n\
         \t\t\t\"resultVar\"\t\"$frame\"\n\t\t}\n",
    );
    if l2_count.is_some() {
        out.push_str(
            "\t\t\"Multiply\"\n\t\t{\n\
             \t\t\t\"srcVar1\"\t\"$CHEAPWATERENDDISTANCE\"\n\
             \t\t\t\"srcVar2\"\t\"$wl_one\"\n\
             \t\t\t\"resultVar\"\t\"$wl_raw_detailframe\"\n\t\t}\n",
        );
        out.push_str(
            "\t\t\"Int\"\n\t\t{\n\
             \t\t\t\"srcVar1\"\t\"$wl_raw_detailframe\"\n\
             \t\t\t\"resultVar\"\t\"$wl_raw_detailframe\"\n\t\t}\n",
        );
        out.push_str(
            "\t\t\"Clamp\"\n\t\t{\n\
             \t\t\t\"srcVar1\"\t\"$wl_raw_detailframe\"\n\
             \t\t\t\"min\"\t\t\"$wl_zero\"\n\
             \t\t\t\"max\"\t\t\"$wl_max_detailframe\"\n\
             \t\t\t\"resultVar\"\t\"$detailframe\"\n\t\t}\n",
        );
    }
    out.push_str("\t}\n}\n");
    out
}

/// Composite each `layer1` frame over `base_rgb8`, encode multi-frame VTF 7.2 overview(s), and
/// atomically write all `WaterLOD` animated minimap + static VGUI + `resource/maps/<name>.txt` files.
pub fn write_waterlod_minimap(
    asset_root: &Path,
    map_name: &str,
    base_rgb8: &[u8],
    size: u32,
    layer1_frames_rgba8: &[Vec<u8>],
    layer2_frames_rgba8: Option<&[Vec<u8>]>,
    resource_txt: &str,
) -> Result<WaterLodMinimapResult, AssetError> {
    if !(MIN_MAP_DIM..=MAX_MAP_DIM).contains(&size) || !size.is_power_of_two() {
        return Err(AssetError::InvalidFormat(format!(
            "WaterLOD minimap size {size} must be a power of two in {MIN_MAP_DIM}..={MAX_MAP_DIM}"
        )));
    }
    let px_count = (size as usize)
        .checked_mul(size as usize)
        .ok_or_else(|| AssetError::InvalidFormat("minimap pixel count overflow".to_owned()))?;
    if base_rgb8.len() != px_count * 3 {
        return Err(AssetError::InvalidFormat(format!(
            "base_rgb8 length mismatch for {size}x{size}: expected {}, got {}",
            px_count * 3,
            base_rgb8.len()
        )));
    }
    if layer1_frames_rgba8.is_empty() {
        return Err(AssetError::InvalidFormat(
            "layer1_frames_rgba8 must contain at least 1 frame".to_owned(),
        ));
    }

    let mut composited_l1: Vec<Vec<u8>> = Vec::with_capacity(layer1_frames_rgba8.len());
    for (idx, frame) in layer1_frames_rgba8.iter().enumerate() {
        let comp = composite_rgba8_over_rgb8(base_rgb8, frame).map_err(|e| {
            AssetError::InvalidFormat(format!("layer1 frame {idx} composite error: {e}"))
        })?;
        composited_l1.push(comp);
    }
    let l1_refs: Vec<&[u8]> = composited_l1.iter().map(Vec::as_slice).collect();
    let maps_vtf_bytes = encode_vtf_72_rgba8_frames(size, size, &l1_refs, true, true)
        .map_err(AssetError::InvalidFormat)?;

    let mut frame0_rgb8 = Vec::with_capacity(px_count * 3);
    for px in composited_l1[0].chunks_exact(4) {
        frame0_rgb8.extend_from_slice(&px[0..3]);
    }
    let vgui_vtf_bytes = encode_vtf_72_bgr888_overview(size, size, &frame0_rgb8)
        .map_err(AssetError::InvalidFormat)?;

    let (layer2_vtf_bytes, l2_count) = match layer2_frames_rgba8 {
        Some(frames) if !frames.is_empty() => {
            let mut premul: Vec<Vec<u8>> = Vec::with_capacity(frames.len());
            for (idx, frame) in frames.iter().enumerate() {
                if frame.len() != px_count * 4 {
                    return Err(AssetError::InvalidFormat(format!(
                        "layer2 frame {idx} RGBA8 length mismatch for {size}x{size}: expected {}, got {}",
                        px_count * 4,
                        frame.len()
                    )));
                }
                let mut pm = vec![0u8; px_count * 4];
                for (src, dst) in frame.chunks_exact(4).zip(pm.chunks_exact_mut(4)) {
                    let a = u16::from(src[3]);
                    dst[0] = ((u16::from(src[0]) * a + 127) / 255) as u8;
                    dst[1] = ((u16::from(src[1]) * a + 127) / 255) as u8;
                    dst[2] = ((u16::from(src[2]) * a + 127) / 255) as u8;
                    dst[3] = src[3];
                }
                premul.push(pm);
            }
            let refs: Vec<&[u8]> = premul.iter().map(Vec::as_slice).collect();
            let vtf = encode_vtf_72_rgba8_frames(size, size, &refs, true, true)
                .map_err(AssetError::InvalidFormat)?;
            (Some(vtf), frames.len())
        }
        _ => (None, 0),
    };

    let clean_name = sanitize_map_name(map_name);
    let maps_dir = asset_root.join("materials").join("maps");
    let vgui_dir = asset_root.join("materials").join("vgui").join("maps");
    let res_dir = asset_root.join("resource").join("maps");
    for dir in [&maps_dir, &vgui_dir, &res_dir] {
        fs::create_dir_all(dir)?;
    }

    let maps_vtf = maps_dir.join(format!("{clean_name}.vtf"));
    let maps_vmt = maps_dir.join(format!("{clean_name}.vmt"));
    let vgui_vtf = vgui_dir.join(format!("{clean_name}.vtf"));
    let vgui_vmt = vgui_dir.join(format!("{clean_name}.vmt"));
    let resource_path = res_dir.join(format!("{clean_name}.txt"));
    let vmt_text = waterlod_overview_vmt_text(
        &clean_name,
        layer1_frames_rgba8.len(),
        (l2_count > 0).then_some(l2_count),
    );

    atomic_write_bytes(&maps_vtf, &maps_vtf_bytes)?;
    atomic_write_bytes(&maps_vmt, vmt_text.as_bytes())?;
    let layer2_vtf = if let Some(l2_bytes) = layer2_vtf_bytes {
        let p = maps_dir.join(format!("{clean_name}_layer2.vtf"));
        atomic_write_bytes(&p, &l2_bytes)?;
        Some(p)
    } else {
        None
    };
    atomic_write_bytes(&vgui_vtf, &vgui_vtf_bytes)?;
    atomic_write_bytes(&vgui_vmt, vgui_overview_vmt_text(&clean_name).as_bytes())?;
    atomic_write_bytes(&resource_path, resource_txt.as_bytes())?;

    Ok(WaterLodMinimapResult {
        map_name: clean_name,
        maps_vtf,
        maps_vmt,
        layer2_vtf,
        vgui_vtf,
        vgui_vmt,
        resource_txt: resource_path,
        layer1_frames: layer1_frames_rgba8.len(),
        layer2_frames: l2_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bsp_autopak_scan::extract_vmt_asset_refs;
    use crate::vtf::parse_vtf_header;
    use crate::vtf_frames::decode_vtf_frame_rgba8;

    #[test]
    fn generates_waterlod_vmt_and_writes_dual_layer_minimap_files() {
        let vmt = waterlod_overview_vmt_text("fun_ironvein_a1", 8, Some(4));
        assert!(vmt.contains("\"WaterLOD\""));
        assert!(vmt.contains("$CHEAPWATERSTARTDISTANCE"));
        assert!(vmt.contains("$CHEAPWATERENDDISTANCE"));
        assert!(vmt.contains("\"$detail\"\t\t\"maps/fun_ironvein_a1_layer2\""));
        assert!(vmt.contains("\"$detailblendmode\"\t\"5\""));
        assert!(vmt.contains("\"Multiply\""));
        assert!(vmt.contains("\"Int\""));
        assert!(vmt.contains("\"Clamp\""));
        let (textures, _) = extract_vmt_asset_refs(&vmt);
        assert!(textures.contains(&"maps/fun_ironvein_a1".to_owned()));
        assert!(textures.contains(&"maps/fun_ironvein_a1_layer2".to_owned()));

        let size = 32u32;
        let base_rgb = vec![40u8; (size * size * 3) as usize];
        let mut l1_f0 = blank_overlay_rgba8(size);
        draw_overlay_circle(&mut l1_f0, size, 16.0, 16.0, 6.0, [255, 60, 40, 255]);
        let mut l1_f1 = blank_overlay_rgba8(size);
        draw_overlay_ring(&mut l1_f1, size, 16.0, 16.0, 10.0, 2.0, [40, 240, 120, 255]);
        draw_overlay_bar(
            &mut l1_f1,
            size,
            2,
            26,
            28,
            4,
            0.75,
            [20, 20, 20, 200],
            [250, 200, 30, 255],
        );

        let mut l2_f0 = blank_overlay_rgba8(size);
        draw_overlay_arrow(
            &mut l2_f0,
            size,
            4.0,
            16.0,
            28.0,
            16.0,
            2.0,
            [80, 180, 255, 255],
        );
        let mut l2_f1 = blank_overlay_rgba8(size);
        draw_overlay_sector(
            &mut l2_f1,
            size,
            16.0,
            16.0,
            4.0,
            12.0,
            0.0,
            120.0,
            [255, 140, 20, 220],
        );

        let tmp = std::env::temp_dir().join(format!("omni_waterlod_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let res = write_waterlod_minimap(
            &tmp,
            "fun_ironvein_a1",
            &base_rgb,
            size,
            &[l1_f0, l1_f1],
            Some(&[l2_f0, l2_f1]),
            "\"map\" {}\n",
        )
        .expect("write waterlod minimap");

        assert_eq!(res.layer1_frames, 2);
        assert_eq!(res.layer2_frames, 2);
        assert!(res.maps_vtf.is_file());
        assert!(res.maps_vmt.is_file());
        assert!(res.layer2_vtf.as_ref().unwrap().is_file());
        assert!(res.vgui_vtf.is_file());
        assert!(res.vgui_vmt.is_file());
        assert!(res.resource_txt.is_file());

        let l1_bytes = fs::read(&res.maps_vtf).unwrap();
        let l1_hdr = parse_vtf_header(&l1_bytes).unwrap();
        assert_eq!(l1_hdr.frames, 2);
        let f0 = decode_vtf_frame_rgba8(&l1_bytes, 0).unwrap();
        let f1 = decode_vtf_frame_rgba8(&l1_bytes, 1).unwrap();
        let center = (16 * size as usize + 16) * 4;
        assert!(f0.rgba8[center] > 200);
        assert_eq!(f1.rgba8[center], 40);

        let _ = fs::remove_dir_all(&tmp);
    }
}
