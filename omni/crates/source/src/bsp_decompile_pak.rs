//! BSP `dispinfo`, `sprp` static props, cubemap material un-patching & pakfile path safety.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;

use crate::bsp_decompile_lumps::{
    BspDispInfo, lump_slice, parse_records, r_f32, raw_lump_slice, read_i32, read_u16, read_u32,
};
use crate::bsp_pak::BspLumpDirEntry;
use crate::vpk::AssetError;
use crate::zip_io::read_zip_archive_lossy;

pub(crate) fn parse_pakfile_zip(
    data: &[u8],
    lump: BspLumpDirEntry,
    warnings: &mut Vec<String>,
) -> BTreeMap<String, Vec<u8>> {
    if lump.length == 0 {
        return BTreeMap::new();
    }
    let slice = match raw_lump_slice(data, lump, "pakfile") {
        Ok(s) => s,
        Err(err) => {
            warnings.push(format!("BSP pakfile skipped: {err}"));
            return BTreeMap::new();
        }
    };
    match read_zip_archive_lossy(slice) {
        Ok((entries, mut zip_warns)) => {
            warnings.append(&mut zip_warns);
            entries
        }
        Err(err) => {
            warnings.push(format!("BSP pakfile skipped: {err}"));
            BTreeMap::new()
        }
    }
}

const SPRP_MAGIC: u32 = u32::from_be_bytes(*b"sprp");
const CUSTOM_ASSET_ROOTS: &[&str] = &[
    "materials",
    "models",
    "sound",
    "particles",
    "resource",
    "scripts",
];
const WINDOWS_FORBIDDEN: &[char] = &['<', '>', ':', '"', '|', '?', '*'];
const WINDOWS_RESERVED: &[&str] = &[
    "con", "prn", "aux", "nul", "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8",
    "com9", "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
];

#[derive(Debug, Clone)]
pub(crate) struct BspStaticProp {
    pub model: String,
    pub origin: [f32; 3],
    pub angles: [f32; 3],
    pub solid: u8,
    pub flags: u8,
    pub skin: i32,
    pub fade_min: f32,
    pub fade_max: f32,
    pub fade_scale: f32,
    pub scale: [f32; 3],
    pub tint: [u8; 4],
}

pub(crate) struct BspMaterialResolver {
    fix_cubemap: bool,
    patch_map: BTreeMap<String, String>,
    counted: BTreeSet<String>,
    pub fixed_count: usize,
}

impl BspMaterialResolver {
    pub(crate) fn new(pakfile: &BTreeMap<String, Vec<u8>>, fix_cubemap: bool) -> Self {
        let patch_map = if fix_cubemap {
            build_pakfile_patch_map(pakfile)
        } else {
            BTreeMap::new()
        };
        Self {
            fix_cubemap,
            patch_map,
            counted: BTreeSet::new(),
            fixed_count: 0,
        }
    }

    pub(crate) fn is_patch_vmt(&self, mat_lower: &str) -> bool {
        self.patch_map.contains_key(mat_lower) || strip_cubemap_suffix(mat_lower).is_some()
    }

    pub(crate) fn resolve(&mut self, raw: Option<&str>) -> String {
        let clean = raw
            .unwrap_or("")
            .trim()
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_owned();
        if clean.is_empty() {
            return "TOOLS/TOOLSNODRAW".to_owned();
        }
        if !self.fix_cubemap {
            return clean;
        }
        let low = clean.to_ascii_lowercase();
        if let Some(orig) = self.patch_map.get(&low).cloned() {
            if self.counted.insert(low) {
                self.fixed_count += 1;
            }
            return orig;
        }
        if let Some(orig) = strip_cubemap_suffix(&clean) {
            if self.counted.insert(low) {
                self.fixed_count += 1;
            }
            return orig.to_owned();
        }
        clean
    }
}

pub(crate) fn build_pakfile_patch_map(
    pakfile: &BTreeMap<String, Vec<u8>>,
) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for (name, bytes) in pakfile {
        let low = name.replace('\\', "/").to_ascii_lowercase();
        let Some(mat_rel) = low
            .strip_prefix("materials/")
            .and_then(|s| s.strip_suffix(".vmt"))
        else {
            continue;
        };
        if bytes.len() > 16_384 {
            continue;
        }
        if !mat_rel.starts_with("maps/") && strip_cubemap_suffix(mat_rel).is_none() {
            continue;
        }
        let text = String::from_utf8_lossy(bytes);
        let stripped: String = text
            .lines()
            .map(|l| l.split("//").next().unwrap_or(""))
            .collect::<Vec<_>>()
            .join("\n");
        let low_txt = stripped.to_ascii_lowercase();
        let trimmed = low_txt.trim_start();
        let is_patch = trimmed.starts_with("patch") || trimmed.starts_with("\"patch\"");
        let has_env = low_txt.contains("$envmap")
            || low_txt.contains("$bottommaterial")
            || low_txt.contains("$waterdepth");
        if is_patch
            && has_env
            && let Some(inc) = extract_vmt_kv_value(&stripped, "include")
        {
            let mut clean = inc
                .trim()
                .replace('\\', "/")
                .trim_start_matches('/')
                .to_owned();
            if let Some(rest) = strip_prefix_ci(&clean, "materials/") {
                clean = rest.to_owned();
            }
            if let Some(stem) = strip_suffix_ci(&clean, ".vmt") {
                clean = stem.to_owned();
            }
            if !clean.is_empty() {
                map.insert(mat_rel.to_owned(), clean);
            }
        }
    }
    map
}

pub(crate) fn strip_cubemap_suffix(mat: &str) -> Option<&str> {
    let rest = strip_prefix_ci(mat, "maps/")?;
    let (_, file) = rest.split_once('/')?;
    if let Some(stem) = strip_suffix_ci(file, "_wvt_patch") {
        return (!stem.is_empty()).then_some(stem);
    }
    if let Some(pos) = file.to_ascii_lowercase().rfind("_depth_")
        && let Some(digits) = file.get(pos + 7..)
        && !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
    {
        return (pos > 0).then(|| file.get(..pos)).flatten();
    }
    let parts: Vec<&str> = file.rsplitn(4, '_').collect();
    if parts.len() == 4
        && parts[0..3].iter().all(|p| p.parse::<i32>().is_ok())
        && !parts[3].is_empty()
    {
        return Some(parts[3]);
    }
    None
}

pub(crate) fn is_cubemap_vtf(norm_lower: &str) -> bool {
    if norm_lower.ends_with("cubemapdefault.vtf") || norm_lower.ends_with("cubemapdefault.hdr.vtf")
    {
        return true;
    }
    let Some(rest) = norm_lower.strip_prefix("materials/maps/") else {
        return false;
    };
    let Some((_, file)) = rest.split_once('/') else {
        return false;
    };
    let stem = file
        .strip_suffix(".hdr.vtf")
        .or_else(|| file.strip_suffix(".vtf"))
        .unwrap_or("");
    let Some(coords) = stem.strip_prefix('c') else {
        return false;
    };
    let parts: Vec<&str> = coords.split('_').collect();
    parts.len() == 3 && parts.iter().all(|p| p.parse::<i32>().is_ok())
}

pub(crate) fn is_safe_custom_asset_parts(raw: &str) -> Option<Vec<String>> {
    let norm = raw.replace('\\', "/");
    if norm.starts_with('/') || norm.contains('\0') {
        return None;
    }
    let parts: Vec<String> = norm
        .split('/')
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    let first = parts.first()?.to_ascii_lowercase();
    if !CUSTOM_ASSET_ROOTS.contains(&first.as_str()) {
        return None;
    }
    for p in &parts {
        if p == "."
            || p == ".."
            || p.ends_with(' ')
            || p.ends_with('.')
            || p.chars()
                .any(|c| (c as u32) < 32 || WINDOWS_FORBIDDEN.contains(&c))
        {
            return None;
        }
        let stem = p.split('.').next().unwrap_or("").to_ascii_lowercase();
        if WINDOWS_RESERVED.contains(&stem.as_str()) {
            return None;
        }
    }
    Some(parts)
}

pub(crate) fn parse_dispinfos(
    data: &[u8],
    lump: BspLumpDirEntry,
) -> Result<Vec<BspDispInfo>, AssetError> {
    let slice = lump_slice(data, lump, 176, "dispinfo")?;
    let mut out = Vec::with_capacity(slice.len() / 176);
    for chunk in slice.chunks_exact(176) {
        let power = read_i32(chunk, 20);
        if !(2..=4).contains(&power) {
            continue;
        }
        let mut allowed_verts = [-1i32; 10];
        for (i, slot) in allowed_verts.iter_mut().enumerate() {
            *slot = read_i32(chunk, 136 + i * 4);
        }
        out.push(BspDispInfo {
            start_pos: DVec3::new(
                f64::from(r_f32(chunk, 0)),
                f64::from(r_f32(chunk, 4)),
                f64::from(r_f32(chunk, 8)),
            ),
            disp_vert_start: read_i32(chunk, 12),
            disp_tri_start: read_i32(chunk, 16),
            power: power as u8,
            min_tess: read_i32(chunk, 24),
            map_face: usize::from(read_u16(chunk, 36)),
            allowed_verts,
        });
    }
    Ok(out)
}

pub(crate) fn parse_static_props(
    data: &[u8],
    lump: BspLumpDirEntry,
    warnings: &mut Vec<String>,
) -> Vec<BspStaticProp> {
    let Ok(raw) = raw_lump_slice(data, lump, "game_lump") else {
        return Vec::new();
    };
    if raw.len() < 4 {
        return Vec::new();
    }
    let count = read_i32(raw, 0);
    if count <= 0 || 4 + (count as usize).saturating_mul(16) > raw.len() {
        return Vec::new();
    }
    for i in 0..count as usize {
        let base = 4 + i * 16;
        if read_u32(raw, base) != SPRP_MAGIC {
            continue;
        }
        let flags = read_u16(raw, base + 4);
        let ver = read_u16(raw, base + 6);
        let (Ok(off), Ok(len)) = (
            usize::try_from(read_i32(raw, base + 8)),
            usize::try_from(read_i32(raw, base + 12)),
        ) else {
            return Vec::new();
        };
        if (flags & 1) != 0 || len < 4 || off.saturating_add(len) > data.len() {
            warnings.push("compressed or out-of-bounds sprp game lump skipped".to_owned());
            return Vec::new();
        }
        return decode_sprp(&data[off..off + len], ver, warnings);
    }
    Vec::new()
}

fn decode_sprp(buf: &[u8], ver: u16, warnings: &mut Vec<String>) -> Vec<BspStaticProp> {
    let Ok(dict_n) = usize::try_from(read_i32(buf, 0)) else {
        return Vec::new();
    };
    let Some(dict_end) = 4usize.checked_add(dict_n.saturating_mul(128)) else {
        return Vec::new();
    };
    if dict_end + 4 > buf.len() {
        return Vec::new();
    }
    let dict: Vec<String> = (0..dict_n)
        .map(|i| {
            let s = &buf[4 + i * 128..4 + (i + 1) * 128];
            let nul = s.iter().position(|&b| b == 0).unwrap_or(s.len());
            String::from_utf8_lossy(&s[..nul]).trim().to_owned()
        })
        .collect();
    let Ok(leaf_n) = usize::try_from(read_i32(buf, dict_end)) else {
        return Vec::new();
    };
    let pos = dict_end.saturating_add(4 + leaf_n.saturating_mul(2));
    if pos + 4 > buf.len() {
        return Vec::new();
    }
    let Ok(prop_n) = usize::try_from(read_i32(buf, pos)) else {
        return Vec::new();
    };
    let pos = pos + 4;
    if prop_n == 0 {
        return Vec::new();
    }
    let rem = buf.len() - pos;
    let stride = if rem.is_multiple_of(prop_n) {
        rem / prop_n
    } else {
        warnings.push(format!(
            "sprp v{ver} length {rem} not divisible by {prop_n}"
        ));
        return Vec::new();
    };
    if !(56..=128).contains(&stride) {
        warnings.push(format!("unsupported sprp v{ver} stride {stride}"));
        return Vec::new();
    }
    let mut out = Vec::with_capacity(prop_n);
    for i in 0..prop_n {
        let p = &buf[pos + i * stride..pos + (i + 1) * stride];
        let Some(model) = dict
            .get(usize::from(read_u16(p, 24)))
            .filter(|m| !m.is_empty())
        else {
            continue;
        };
        let fade_scale = if ver >= 5 && stride >= 60 {
            r_f32(p, 56)
        } else {
            1.0
        };
        // Empires / Source SDK 2013 `sprp v10` (`stride=72`) stores metadata/flags at bytes `64..68`
        // (byte 67 == 0), NOT RGBA `color32 m_DiffuseModulation`.
        let tint = if ver >= 7 && stride >= 68 && !(ver == 10 && stride == 72) {
            [p[64], p[65], p[66], p[67]]
        } else {
            [255; 4]
        };
        let u_scale = if ver >= 11 && stride >= 76 {
            r_f32(p, 72)
        } else {
            1.0
        };
        let s = if u_scale.is_finite() && u_scale > 0.0 {
            u_scale
        } else {
            1.0
        };
        out.push(BspStaticProp {
            model: model.clone(),
            origin: [r_f32(p, 0), r_f32(p, 4), r_f32(p, 8)],
            angles: [r_f32(p, 12), r_f32(p, 16), r_f32(p, 20)],
            solid: p[30],
            flags: p[31],
            skin: read_i32(p, 32),
            fade_min: r_f32(p, 36),
            fade_max: r_f32(p, 40),
            fade_scale,
            scale: [s, s, s],
            tint,
        });
    }
    out
}

pub(crate) fn parse_texdata_strings(
    data: &[u8],
    str_data_lump: BspLumpDirEntry,
    table_lump: BspLumpDirEntry,
) -> Result<Vec<String>, AssetError> {
    let raw_data = raw_lump_slice(data, str_data_lump, "texdata_str_data")?;
    let offsets = parse_records(data, table_lump, 4, "texdata_str_table", |b| read_i32(b, 0))?;
    Ok(offsets
        .into_iter()
        .map(|off| {
            let Ok(start) = usize::try_from(off) else {
                return String::new();
            };
            if start >= raw_data.len() {
                return String::new();
            }
            let tail = &raw_data[start..];
            let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
            String::from_utf8_lossy(&tail[..nul]).into_owned()
        })
        .collect())
}

pub(crate) fn extract_vmt_kv_value(text: &str, target_key: &str) -> Option<String> {
    let mut tokens: Vec<Option<String>> = Vec::new();
    for raw_line in text.lines() {
        let code = raw_line.split("//").next().unwrap_or("");
        let mut chars = code.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch.is_whitespace() {
                continue;
            }
            if ch == '{' || ch == '}' {
                tokens.push(None);
                continue;
            }
            if ch == '"' {
                let mut buf = String::new();
                for inner in chars.by_ref() {
                    if inner == '"' {
                        break;
                    }
                    buf.push(inner);
                }
                tokens.push(Some(buf));
            } else {
                let mut buf = String::from(ch);
                while let Some(&nxt) = chars.peek() {
                    if nxt.is_whitespace() || matches!(nxt, '{' | '}' | '"') {
                        break;
                    }
                    buf.push(chars.next().unwrap());
                }
                tokens.push(Some(buf));
            }
        }
    }
    let mut i = 0;
    while i + 1 < tokens.len() {
        if let (Some(k), Some(v)) = (&tokens[i], &tokens[i + 1])
            && k.eq_ignore_ascii_case(target_key)
        {
            return Some(v.clone());
        }
        i += 1;
    }
    None
}

fn strip_prefix_ci<'a>(s: &'a str, pfx: &str) -> Option<&'a str> {
    s.get(..pfx.len())
        .filter(|h| h.eq_ignore_ascii_case(pfx))
        .and_then(|_| s.get(pfx.len()..))
}

fn strip_suffix_ci<'a>(s: &'a str, suf: &str) -> Option<&'a str> {
    let split = s.len().checked_sub(suf.len())?;
    s.get(split..)
        .filter(|t| t.eq_ignore_ascii_case(suf))
        .and_then(|_| s.get(..split))
}
