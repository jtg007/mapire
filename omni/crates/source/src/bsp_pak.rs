//! Pure-Rust Source BSP lump directory parser, budget analyzer, and stored-ZIP Pakfile injector (Raum 2).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::vpk::AssetError;

pub const BSP_MAGIC: &[u8; 4] = b"VBSP";
pub const BSP_LUMP_COUNT: usize = 64;
pub const LUMP_ENTITIES: usize = 0;
pub const LUMP_LIGHTING: usize = 8;
pub const LUMP_PAKFILE: usize = 40;
pub const LUMP_LIGHTING_HDR: usize = 53;
pub(crate) const BSP_HEADER_SIZE: usize = 8 + BSP_LUMP_COUNT * 16 + 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BspLumpDirEntry {
    pub offset: u32,
    pub length: u32,
    pub version: i32,
    pub fourcc: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BspLumpUsage {
    pub name: String,
    pub used: usize,
    pub limit: usize,
    pub share: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BspBudgetReport {
    pub version: i32,
    pub usages: Vec<BspLumpUsage>,
    pub pakfile_bytes: usize,
    #[serde(default)]
    pub lightmap_ldr_bytes: usize,
    #[serde(default)]
    pub lightmap_hdr_bytes: usize,
}

impl BspBudgetReport {
    pub fn over_limit(&self) -> Vec<&BspLumpUsage> {
        self.usages.iter().filter(|u| u.used > u.limit).collect()
    }

    /// Combined LDR + HDR baked lightmap lump footprint in MiB.
    pub fn lightmap_total_mb(&self) -> f64 {
        (self.lightmap_ldr_bytes + self.lightmap_hdr_bytes) as f64 / (1024.0 * 1024.0)
    }

    /// Peak single-pass (LDR or HDR) runtime lightmap footprint in MiB.
    pub fn lightmap_max_pass_mb(&self) -> f64 {
        self.lightmap_ldr_bytes.max(self.lightmap_hdr_bytes) as f64 / (1024.0 * 1024.0)
    }

    /// Estimated runtime Source DX9 `1024 × 512` RGBE lightmap atlas pages (`2 MiB` each).
    pub fn estimated_lightmap_pages(&self) -> u32 {
        let peak = self.lightmap_ldr_bytes.max(self.lightmap_hdr_bytes);
        if peak == 0 {
            0
        } else {
            (peak as f64 / omni_map::SOURCE_LIGHTMAP_PAGE_BYTES)
                .ceil()
                .max(1.0) as u32
        }
    }
}

/// Source SDK 2013 `bspfile.h` record sizes and canonical limits (matches `source/bsp_budget.py`).
const BUDGET_SPECS: &[(&str, usize, usize, usize)] = &[
    ("planes", 1, 20, 65_536),
    ("texdata", 2, 32, 2_048),
    ("vertexes", 3, 12, 65_536),
    ("nodes", 5, 32, 65_536),
    ("texinfo", 6, 72, 12_288),
    ("faces", 7, 56, 65_536),
    ("leafs", 10, 32, 65_536),
    ("edges", 12, 4, 256_000),
    ("surfedges", 13, 4, 512_000),
    ("models", 14, 48, 1_024),
    ("brushes", 18, 12, 8_192),
    ("brushsides", 19, 8, 65_536),
    ("dispinfo", 26, 176, 2_048),
    ("disp_verts", 33, 20, 2_048 * 17 * 17),
    ("disp_tris", 48, 2, 2_048 * 16 * 16 * 2),
];

/// Parse Source BSP v19–21 header and return `(version, lumps[64])`.
pub fn parse_bsp_header(
    data: &[u8],
) -> Result<(i32, [BspLumpDirEntry; BSP_LUMP_COUNT]), AssetError> {
    if data.len() < BSP_HEADER_SIZE || &data[0..4] != BSP_MAGIC {
        return Err(AssetError::InvalidFormat(
            "not a Source VBSP file".to_owned(),
        ));
    }
    let version = read_i32(data, 4);
    if !(19..=21).contains(&version) {
        return Err(AssetError::InvalidFormat(format!(
            "unsupported BSP version {version} (expected 19..=21)"
        )));
    }
    let mut lumps = [BspLumpDirEntry {
        offset: 0,
        length: 0,
        version: 0,
        fourcc: 0,
    }; BSP_LUMP_COUNT];
    for (idx, slot) in lumps.iter_mut().enumerate() {
        let base = 8 + idx * 16;
        let offset = read_u32(data, base);
        let length = read_u32(data, base + 4);
        let lump_ver = read_i32(data, base + 8);
        let fourcc = read_u32(data, base + 12);
        if (offset as usize).saturating_add(length as usize) > data.len() {
            return Err(AssetError::InvalidFormat(format!(
                "BSP lump {idx} lies outside file bounds"
            )));
        }
        *slot = BspLumpDirEntry {
            offset,
            length,
            version: lump_ver,
            fourcc,
        };
    }
    Ok((version, lumps))
}

/// Analyze compiled BSP lump usage against Source SDK 2013 limits.
pub fn analyze_bsp_budget(data: &[u8]) -> Result<BspBudgetReport, AssetError> {
    let (version, lumps) = parse_bsp_header(data)?;
    let mut usages = Vec::with_capacity(BUDGET_SPECS.len() + 1);

    let lump_uncompressed_len = |idx: usize| -> usize {
        let entry = lumps[idx];
        let raw_len = entry.length as usize;
        let slice = &data[entry.offset as usize..(entry.offset as usize + raw_len)];
        if slice.len() >= 17 && &slice[0..4] == b"LZMA" {
            read_u32(slice, 4) as usize
        } else if entry.fourcc > 0 {
            entry.fourcc as usize
        } else {
            raw_len
        }
    };

    for &(name, lump_idx, rec_bytes, limit) in BUDGET_SPECS {
        let uncompressed_len = lump_uncompressed_len(lump_idx);
        if !uncompressed_len.is_multiple_of(rec_bytes) {
            return Err(AssetError::InvalidFormat(format!(
                "BSP lump `{name}` length {uncompressed_len} is not a multiple of {rec_bytes}"
            )));
        }
        let used = uncompressed_len / rec_bytes;
        usages.push(BspLumpUsage {
            name: name.to_owned(),
            used,
            limit,
            share: used as f64 / limit as f64,
        });
    }

    let ent_lump = lumps[LUMP_ENTITIES];
    let ent_slice = &data[ent_lump.offset as usize..(ent_lump.offset + ent_lump.length) as usize];
    let ent_count = count_subslice(ent_slice, b"\"classname\"");
    usages.push(BspLumpUsage {
        name: "entities".to_owned(),
        used: ent_count,
        limit: 8_192,
        share: ent_count as f64 / 8_192.0,
    });

    Ok(BspBudgetReport {
        version,
        usages,
        pakfile_bytes: lumps[LUMP_PAKFILE].length as usize,
        lightmap_ldr_bytes: lump_uncompressed_len(LUMP_LIGHTING),
        lightmap_hdr_bytes: lump_uncompressed_len(LUMP_LIGHTING_HDR),
    })
}

#[derive(Clone)]
struct RawZipEntry {
    method: u16,
    crc32: u32,
    uncomp_size: u32,
    payload: Vec<u8>,
}

/// List all normalized entry names (stored AND compressed) currently present in Lump 40.
pub fn list_bsp_pakfile_names(data: &[u8]) -> Result<BTreeSet<String>, AssetError> {
    let (_version, lumps) = parse_bsp_header(data)?;
    let pak = lumps[LUMP_PAKFILE];
    if pak.length == 0 {
        return Ok(BTreeSet::new());
    }
    let slice = &data[pak.offset as usize..(pak.offset + pak.length) as usize];
    let raw = read_zip_entries_lossless(slice)?;
    Ok(raw.into_keys().collect())
}

/// Read all stored (method 0) entries from Lump 40 as `path -> bytes`.
pub fn read_bsp_pakfile_entries(data: &[u8]) -> Result<BTreeMap<String, Vec<u8>>, AssetError> {
    let (_version, lumps) = parse_bsp_header(data)?;
    let pak = lumps[LUMP_PAKFILE];
    if pak.length == 0 {
        return Ok(BTreeMap::new());
    }
    let slice = &data[pak.offset as usize..(pak.offset + pak.length) as usize];
    let raw = read_zip_entries_lossless(slice)?;
    Ok(raw
        .into_iter()
        .filter(|(_, e)| e.method == 0)
        .map(|(k, e)| (k, e.payload))
        .collect())
}

/// Pack/merge `files` (`(rel_path, bytes)`) into Lump 40 of `bsp_bytes` and return the updated
/// BSP bytes (preserving all existing stored AND Deflate/descriptor pakfile entries losslessly).
pub fn pack_files_into_bsp_bytes(
    bsp_bytes: &[u8],
    files: &[(&str, &[u8])],
) -> Result<Vec<u8>, AssetError> {
    let (_version, lumps) = parse_bsp_header(bsp_bytes)?;
    let pak = lumps[LUMP_PAKFILE];
    let mut merged: BTreeMap<String, RawZipEntry> = if pak.length > 0 {
        let slice = &bsp_bytes[pak.offset as usize..(pak.offset + pak.length) as usize];
        read_zip_entries_lossless(slice)?
    } else {
        BTreeMap::new()
    };

    for &(rel_path, content) in files {
        let norm = rel_path
            .trim()
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        if !norm.is_empty() {
            merged.insert(
                norm,
                RawZipEntry {
                    method: 0,
                    crc32: crc32_ieee(content),
                    uncomp_size: content.len() as u32,
                    payload: content.to_vec(),
                },
            );
        }
    }

    let zip_bytes = build_raw_zip(&merged);
    // Reclaim trailing Lump 40 space when pakfile sits at EOF (strictly past the BSP header)
    // so repeated repacks do not bloat and malformed offsets cannot truncate the header.
    let header_min = 8 + BSP_LUMP_COUNT * 16 + 4;
    let reclaim_at = if pak.length > 0
        && (pak.offset as usize) >= header_min
        && (pak.offset as usize).saturating_add(pak.length as usize) == bsp_bytes.len()
    {
        pak.offset as usize
    } else {
        bsp_bytes.len()
    };
    let mut out = bsp_bytes[..reclaim_at].to_vec();
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
    let new_offset = out.len() as u32;
    let new_len = zip_bytes.len() as u32;
    out.extend_from_slice(&zip_bytes);

    let lump40_hdr = 8 + LUMP_PAKFILE * 16;
    out[lump40_hdr..lump40_hdr + 4].copy_from_slice(&new_offset.to_le_bytes());
    out[lump40_hdr + 4..lump40_hdr + 8].copy_from_slice(&new_len.to_le_bytes());
    Ok(out)
}

fn build_raw_zip(entries: &BTreeMap<String, RawZipEntry>) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central_dir = Vec::new();

    for (name, entry) in entries {
        let name_bytes = name.as_bytes();
        let comp_size = entry.payload.len() as u32;
        let local_offset = out.len() as u32;
        let ver_needed: u16 = 20;

        out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
        out.extend_from_slice(&ver_needed.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // clear bit-3 descriptor flag; sizes are explicit
        out.extend_from_slice(&entry.method.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&entry.crc32.to_le_bytes());
        out.extend_from_slice(&comp_size.to_le_bytes());
        out.extend_from_slice(&entry.uncomp_size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&entry.payload);

        central_dir.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
        central_dir.extend_from_slice(&20u16.to_le_bytes());
        central_dir.extend_from_slice(&ver_needed.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&entry.method.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&entry.crc32.to_le_bytes());
        central_dir.extend_from_slice(&comp_size.to_le_bytes());
        central_dir.extend_from_slice(&entry.uncomp_size.to_le_bytes());
        central_dir.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u16.to_le_bytes());
        central_dir.extend_from_slice(&0u32.to_le_bytes());
        central_dir.extend_from_slice(&local_offset.to_le_bytes());
        central_dir.extend_from_slice(name_bytes);
    }

    let cd_offset = out.len() as u32;
    let cd_size = central_dir.len() as u32;
    let count = entries.len() as u16;
    out.extend_from_slice(&central_dir);

    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn read_zip_entries_lossless(zip: &[u8]) -> Result<BTreeMap<String, RawZipEntry>, AssetError> {
    if let Some(cd_entries) = try_read_zip_central_directory(zip)? {
        return Ok(cd_entries);
    }
    // Fallback for header-only streams without EOCD.
    let mut out = BTreeMap::new();
    let mut pos = 0usize;
    while pos + 30 <= zip.len() {
        if read_u32(zip, pos) != 0x0403_4B50 {
            break;
        }
        let flags = read_u16(zip, pos + 6);
        if (flags & 0x0008) != 0 {
            return Err(AssetError::InvalidFormat(
                "ZIP data descriptor requires central directory".to_owned(),
            ));
        }
        let method = read_u16(zip, pos + 8);
        let crc32 = read_u32(zip, pos + 14);
        let comp_size = read_u32(zip, pos + 18) as usize;
        let uncomp_size = read_u32(zip, pos + 22);
        let name_len = read_u16(zip, pos + 26) as usize;
        let extra_len = read_u16(zip, pos + 28) as usize;
        let name_start = pos + 30;
        let data_start = name_start + name_len + extra_len;
        let data_end = data_start + comp_size;
        if data_end > zip.len() {
            return Err(AssetError::InvalidFormat(
                "truncated ZIP entry in BSP pakfile".to_owned(),
            ));
        }
        let name = String::from_utf8_lossy(&zip[name_start..name_start + name_len])
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        out.insert(
            name,
            RawZipEntry {
                method,
                crc32,
                uncomp_size,
                payload: zip[data_start..data_end].to_vec(),
            },
        );
        pos = data_end;
    }
    Ok(out)
}

fn try_read_zip_central_directory(
    zip: &[u8],
) -> Result<Option<BTreeMap<String, RawZipEntry>>, AssetError> {
    if zip.len() < 22 {
        return Ok(None);
    }
    let min_eocd = zip.len().saturating_sub(22 + 65_535);
    let mut eocd_off = None;
    for pos in (min_eocd..=zip.len() - 22).rev() {
        if read_u32(zip, pos) == 0x0605_4B50 {
            let comment_len = read_u16(zip, pos + 20) as usize;
            if pos + 22 + comment_len <= zip.len() {
                eocd_off = Some(pos);
                break;
            }
        }
    }
    let Some(eocd) = eocd_off else {
        return Ok(None);
    };
    let entry_count = read_u16(zip, eocd + 10) as usize;
    let cd_size = read_u32(zip, eocd + 12) as usize;
    let cd_off = read_u32(zip, eocd + 16) as usize;
    if cd_off.saturating_add(cd_size) > zip.len() {
        return Err(AssetError::InvalidFormat(
            "ZIP central directory out of bounds in BSP pakfile".to_owned(),
        ));
    }

    let mut out = BTreeMap::new();
    let mut pos = cd_off;
    for _ in 0..entry_count {
        if pos + 46 > cd_off + cd_size || read_u32(zip, pos) != 0x0201_4B50 {
            return Err(AssetError::InvalidFormat(
                "corrupt central directory header in BSP pakfile".to_owned(),
            ));
        }
        let method = read_u16(zip, pos + 10);
        let crc32 = read_u32(zip, pos + 16);
        let comp_size = read_u32(zip, pos + 20) as usize;
        let uncomp_size = read_u32(zip, pos + 24);
        let name_len = read_u16(zip, pos + 28) as usize;
        let extra_len = read_u16(zip, pos + 30) as usize;
        let comment_len = read_u16(zip, pos + 32) as usize;
        let local_off = read_u32(zip, pos + 42) as usize;
        let name_end = pos + 46 + name_len;
        let next_cd = name_end + extra_len + comment_len;
        if next_cd > cd_off + cd_size || local_off + 30 > zip.len() {
            return Err(AssetError::InvalidFormat(
                "truncated central directory entry in BSP pakfile".to_owned(),
            ));
        }
        if read_u32(zip, local_off) != 0x0403_4B50 {
            return Err(AssetError::InvalidFormat(
                "invalid local file header referenced by BSP pakfile".to_owned(),
            ));
        }
        let l_name = read_u16(zip, local_off + 26) as usize;
        let l_extra = read_u16(zip, local_off + 28) as usize;
        let data_start = local_off + 30 + l_name + l_extra;
        let data_end = data_start.saturating_add(comp_size);
        if data_end > zip.len() {
            return Err(AssetError::InvalidFormat(
                "truncated local payload in BSP pakfile".to_owned(),
            ));
        }
        let name = String::from_utf8_lossy(&zip[pos + 46..name_end])
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        if !name.is_empty() && !name.ends_with('/') {
            out.insert(
                name,
                RawZipEntry {
                    method,
                    crc32,
                    uncomp_size,
                    payload: zip[data_start..data_end].to_vec(),
                },
            );
        }
        pos = next_cd;
    }
    Ok(Some(out))
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn count_subslice(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || haystack.len() < needle.len() {
        return 0;
    }
    haystack
        .windows(needle.len())
        .filter(|w| *w == needle)
        .count()
}

#[inline]
fn read_u16(d: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([d[off], d[off + 1]])
}

#[inline]
pub(crate) fn read_u32(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

#[inline]
fn read_i32(d: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_bsp() -> Vec<u8> {
        let mut bsp = vec![0u8; BSP_HEADER_SIZE];
        bsp[0..4].copy_from_slice(BSP_MAGIC);
        bsp[4..8].copy_from_slice(&20i32.to_le_bytes());

        // Lump 0: entities
        let ent_text = b"{\n\"classname\" \"worldspawn\"\n}\n{\n\"classname\" \"light\"\n}\n";
        let ent_off = bsp.len() as u32;
        bsp.extend_from_slice(ent_text);
        bsp[8..12].copy_from_slice(&ent_off.to_le_bytes());
        bsp[12..16].copy_from_slice(&(ent_text.len() as u32).to_le_bytes());

        // Lump 18: brushes (6 brushes * 12 bytes = 72 bytes)
        let br_off = bsp.len() as u32;
        bsp.resize(bsp.len() + 72, 0);
        let l18 = 8 + 18 * 16;
        bsp[l18..l18 + 4].copy_from_slice(&br_off.to_le_bytes());
        bsp[l18 + 4..l18 + 8].copy_from_slice(&72u32.to_le_bytes());
        bsp
    }

    #[test]
    fn analyzes_bsp_budget_and_roundtrips_stored_pakfile() {
        let bsp = synthetic_bsp();
        let report = analyze_bsp_budget(&bsp).expect("budget");
        assert_eq!(report.version, 20);
        assert!(report.over_limit().is_empty());
        let brushes = report.usages.iter().find(|u| u.name == "brushes").unwrap();
        assert_eq!(brushes.used, 6);
        let entities = report.usages.iter().find(|u| u.name == "entities").unwrap();
        assert_eq!(entities.used, 2);

        let packed = pack_files_into_bsp_bytes(
            &bsp,
            &[
                ("materials/maps/emp_test.vmt", b"\"UnlitGeneric\" {}"),
                ("resource/maps/emp_test.txt", b"\"emp_test\" {}"),
            ],
        )
        .expect("pack");
        let entries = read_bsp_pakfile_entries(&packed).expect("read pak");
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries
                .get("materials/maps/emp_test.vmt")
                .map(Vec::as_slice),
            Some(&b"\"UnlitGeneric\" {}"[..])
        );
        let report2 = analyze_bsp_budget(&packed).expect("budget after pack");
        assert!(report2.pakfile_bytes > 0);
    }
}
