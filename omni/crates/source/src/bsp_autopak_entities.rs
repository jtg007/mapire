//! Entity-lump custom asset scanner for [`crate::bsp_autopak`].
//!
//! Pre-split out of `bsp_autopak.rs` to keep every file well under the 540-line cap while covering
//! all Source SDK 2013 & Empires custom entity asset references (LUT `.raw`, `material_modify_control`,
//! `trigger_vphysics_motion`, `emp_cap_model`, team/brush sounds, `env_screenoverlay`, beams).

use crate::bsp_autopak::AssetCollector;
use crate::vpk::normalize_vpk_path;
use crate::weather_flakes::FLAKES;

const SKY_SUFFIXES: &[&str] = &["bk", "dn", "ft", "lf", "rt", "up"];
const MATERIAL_ENTITY_KEYS: &[&str] = &["material", "overlaymaterial", "detailmaterial"];
const SOUND_PREFIX_CHARS: &[char] = &[
    '*', '#', '@', '>', '<', '^', ')', '(', '}', '!', '$', '?', '&', '~', '`', '+', '%',
];
const MOVING_BRUSH_SOUND_CLASSES: &[&str] = &[
    "func_movelinear",
    "func_door",
    "func_door_rotating",
    "func_water_analog",
    "func_tracktrain",
    "momentary_rot_button",
];
const MOVING_BRUSH_SOUND_KEYS: &[&str] =
    &["startsound", "stopsound", "noise1", "noise2", "movesound"];
const BEAM_TEXTURE_CLASSES: &[&str] = &["infodecal", "point_tesla", "env_beam", "env_laser"];

pub(crate) fn scan_entity_assets(ent: &[(String, String)], collector: &mut AssetCollector) {
    let cls = ent
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("classname"))
        .map(|(_, v)| v.trim().to_ascii_lowercase())
        .unwrap_or_default();

    if cls == "worldspawn" {
        scan_worldspawn(ent, collector);
    }
    if cls == "func_precipitation" {
        // A project may bring its own pictures under these fixed names.
        let own = ["particle/rain", "particle/snow"];
        for name in own.into_iter().chain(FLAKES.map(|(name, _)| name)) {
            collector.material(name, false);
        }
    }

    for (raw_k, raw_v) in ent {
        let k = raw_k.to_ascii_lowercase();
        let val = raw_v.trim();
        if val.is_empty() {
            continue;
        }
        let low = val.to_ascii_lowercase();

        if MATERIAL_ENTITY_KEYS.contains(&k.as_str()) {
            if k == "material"
                && val
                    .trim_start_matches('-')
                    .bytes()
                    .all(|b| b.is_ascii_digit())
            {
                continue;
            }
            collector.material(val, true);
        } else if (cls == "color_correction" || cls == "color_correction_volume") && k == "filename"
        {
            let norm = normalize_vpk_path(val);
            if !norm.is_empty() {
                let rel = if norm.starts_with("materials/") {
                    norm
                } else if norm.starts_with("correction/") {
                    format!("materials/{norm}")
                } else {
                    norm
                };
                collector.file(&rel, true);
            }
        } else if (cls == "material_modify_control" && k == "materialname")
            || (cls == "trigger_vphysics_motion" && k == "particletrailmaterial")
            || (cls == "env_screenoverlay" && is_overlay_name_key(&k))
            || (k == "texture" && BEAM_TEXTURE_CLASSES.contains(&cls.as_str()))
            || (k == "model" && (low.ends_with(".vmt") || low.ends_with(".spr")))
        {
            collector.material(val, true);
        } else if (k == "model" || (cls == "emp_cap_model" && (k == "model2" || k == "model3")))
            && low.ends_with(".mdl")
        {
            collector.model(val);
        } else if (k == "message" && cls == "ambient_generic")
            || (k == "sound" && cls == "emp_team_sound_pointentity")
            || (MOVING_BRUSH_SOUND_CLASSES.contains(&cls.as_str())
                && MOVING_BRUSH_SOUND_KEYS.contains(&k.as_str()))
        {
            collect_sound_asset(val, collector);
        }
    }
}

fn scan_worldspawn(ent: &[(String, String)], collector: &mut AssetCollector) {
    if let Some((_, sky)) = ent.iter().find(|(k, _)| k.eq_ignore_ascii_case("skyname")) {
        let sky_clean = sky.trim();
        if !sky_clean.is_empty() {
            let trimmed_stem = sky_clean.strip_suffix('_');
            for suf in SKY_SUFFIXES {
                collector.material(&format!("skybox/{sky_clean}{suf}"), true);
                collector.material(&format!("skybox/{sky_clean}_hdr{suf}"), false);
                collector.material(&format!("skybox/{sky_clean}hdr{suf}"), false);
                if let Some(stem) = trimmed_stem {
                    collector.material(&format!("skybox/{stem}_hdr_{suf}"), false);
                }
            }
        }
    }
    if let Some((_, detail)) = ent
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("detailvbsp"))
    {
        let clean = detail.trim();
        if !clean.is_empty() {
            let required = !clean.eq_ignore_ascii_case("detail.vbsp");
            collector.file(clean, required);
        }
    }
}

fn is_overlay_name_key(k: &str) -> bool {
    let Some(num) = k.strip_prefix("overlayname") else {
        return false;
    };
    matches!(num.parse::<u8>(), Ok(1..=10))
}

pub(crate) fn collect_sound_asset(raw: &str, collector: &mut AssetCollector) {
    let snd = raw.trim_start_matches(SOUND_PREFIX_CHARS).trim();
    let snd_low = snd.to_ascii_lowercase();
    if snd_low.ends_with(".wav") || snd_low.ends_with(".mp3") {
        let rel = if snd_low.starts_with("sound/") {
            snd.to_owned()
        } else {
            format!("sound/{snd}")
        };
        collector.file(&rel, false);
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use crate::bsp_autopak::{AutoPakRequest, auto_pack_bsp};
    use crate::bsp_pak::{BSP_LUMP_COUNT, BSP_MAGIC, LUMP_ENTITIES};

    fn build_minimal_bsp_with_entities(entity_lump: &str) -> Vec<u8> {
        let header_size = 8 + BSP_LUMP_COUNT * 16 + 4;
        let ent_bytes = format!("{entity_lump}\0").into_bytes();
        let mut out = vec![0u8; header_size];
        out[0..4].copy_from_slice(BSP_MAGIC);
        out[4..8].copy_from_slice(&20u32.to_le_bytes());
        let off = out.len() as u32;
        let len = ent_bytes.len() as u32;
        let entry_off = 8 + LUMP_ENTITIES * 16;
        out[entry_off..entry_off + 4].copy_from_slice(&off.to_le_bytes());
        out[entry_off + 4..entry_off + 8].copy_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&ent_bytes);
        out
    }

    fn write_file(root: &Path, rel: &str, data: &[u8]) {
        let full = root.join(rel);
        fs::create_dir_all(full.parent().unwrap()).unwrap();
        fs::write(full, data).unwrap();
    }

    #[test]
    fn autopak_scans_all_secret_weapon_entity_asset_keys() {
        let tmp = std::env::temp_dir().join(format!("omni_autopak_sw_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let game_dir = tmp.join("game");
        let search_root = tmp.join("assets");
        fs::create_dir_all(&game_dir).unwrap();
        fs::create_dir_all(&search_root).unwrap();

        write_file(
            &search_root,
            "materials/correction/storm.raw",
            &[7u8; 98_304],
        );
        write_file(
            &search_root,
            "materials/custom/sw/conduit_v1.vmt",
            b"\"UnlitGeneric\" { \"$basetexture\" \"custom/sw/conduit_v1\" }",
        );
        write_file(&search_root, "materials/custom/sw/conduit_v1.vtf", b"VTF\0");
        write_file(
            &search_root,
            "materials/custom/sw/trail_v1.vmt",
            b"\"UnlitGeneric\" {}",
        );
        write_file(&search_root, "models/custom/flag_nf.mdl", b"IDST");
        write_file(&search_root, "models/custom/flag_nf.vvd", b"IDSV");
        write_file(&search_root, "models/custom/flag_be.mdl", b"IDST");
        write_file(&search_root, "models/custom/flag_be.dx90.vtx", b"VTX");
        write_file(&search_root, "sound/custom/alert.wav", b"RIFF");
        write_file(&search_root, "sound/custom/flood_start.wav", b"RIFF");
        write_file(&search_root, "sound/custom/flood_stop.mp3", b"ID3");
        write_file(&search_root, "sound/custom/door_move.wav", b"RIFF");
        write_file(
            &search_root,
            "materials/custom/sw/visor_v1.vmt",
            b"\"UnlitGeneric\" {}",
        );
        write_file(
            &search_root,
            "materials/custom/sw/beam_v1.vmt",
            b"\"UnlitGeneric\" {}",
        );

        let ent_lump = r#"
{
"classname" "color_correction"
"filename" "materials/correction/storm.raw"
}
{
"classname" "color_correction_volume"
"filename" "materials/correction/missing_lut.raw"
}
{
"classname" "material_modify_control"
"materialName" "custom/sw/conduit_v1"
}
{
"classname" "trigger_vphysics_motion"
"ParticleTrailMaterial" "custom/sw/trail_v1"
}
{
"classname" "emp_cap_model"
"model2" "models/custom/flag_nf.mdl"
"model3" "models/custom/flag_be.mdl"
}
{
"classname" "emp_team_sound_pointentity"
"sound" "*custom/alert.wav"
}
{
"classname" "func_water_analog"
"startsound" "custom/flood_start.wav"
"stopsound" "sound/custom/flood_stop.mp3"
}
{
"classname" "func_door"
"noise1" "custom/door_move.wav"
}
{
"classname" "env_screenoverlay"
"OverlayName3" "custom/sw/visor_v1"
}
{
"classname" "env_beam"
"texture" "custom/sw/beam_v1.vmt"
}
"#;
        let bsp_path = tmp.join("test_sw.bsp");
        fs::write(&bsp_path, build_minimal_bsp_with_entities(ent_lump)).unwrap();

        let report = auto_pack_bsp(&AutoPakRequest {
            bsp_path,
            game_dir,
            search_roots: vec![search_root],
            map_name: Some("test_sw".to_owned()),
        })
        .expect("auto_pack_bsp");

        for expected in [
            "materials/correction/storm.raw",
            "materials/custom/sw/conduit_v1.vmt",
            "materials/custom/sw/conduit_v1.vtf",
            "materials/custom/sw/trail_v1.vmt",
            "models/custom/flag_nf.mdl",
            "models/custom/flag_nf.vvd",
            "models/custom/flag_be.mdl",
            "models/custom/flag_be.dx90.vtx",
            "sound/custom/alert.wav",
            "sound/custom/flood_start.wav",
            "sound/custom/flood_stop.mp3",
            "sound/custom/door_move.wav",
            "materials/custom/sw/visor_v1.vmt",
            "materials/custom/sw/beam_v1.vmt",
        ] {
            assert!(
                report.packed.iter().any(|p| p == expected),
                "expected `{expected}` to be packed; got {:?}",
                report.packed
            );
        }
        assert!(
            report
                .missing
                .iter()
                .any(|m| m == "materials/correction/missing_lut.raw"),
            "missing required LUT must be flagged in report.missing"
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
