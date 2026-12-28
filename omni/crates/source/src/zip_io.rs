//! Pure-Rust ZIP archive reader (STORE + DEFLATE, central directory, CRC32) and deterministic
//! STORE writer with zero external crates (Paket 7.1a).

use std::collections::BTreeMap;

use crate::lzma_decode::decode_lzma;
use crate::png_decode::inflate_deflate;
use crate::vpk::{AssetError, is_safe_rel_asset_path};

const LOCAL_FILE_SIG: u32 = 0x0403_4B50;
const CENTRAL_DIR_SIG: u32 = 0x0201_4B50;
const EOCD_SIG: u32 = 0x0605_4B50;
const METHOD_STORE: u16 = 0;
const METHOD_DEFLATE: u16 = 8;
const METHOD_LZMA: u16 = 14;
const MAX_ZIP_ENTRY_BYTES: usize = 256 * 1024 * 1024;
const MAX_ZIP_TOTAL_UNCOMPRESSED_BYTES: usize = 512 * 1024 * 1024;
const MAX_ZIP_ENTRIES: usize = 16_384;
/// Fixed DOS timestamp for `2025-01-01 00:00:00` (deterministic archive bytes).
const FIXED_DOS_TIME: u16 = 0x0000;
const FIXED_DOS_DATE: u16 = ((2025 - 1980) << 9) | (1 << 5) | 1;

const CRC32_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

/// Compute standard IEEE 802.3 CRC-32 checksum.
pub(crate) fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc = (crc >> 8) ^ CRC32_TABLE[((crc ^ u32::from(b)) & 0xFF) as usize];
    }
    !crc
}

/// Read all file entries from a ZIP archive supporting `STORE (0)` and `DEFLATE (8)`.
/// Parses the central directory, verifies uncompressed length and CRC-32, and rejects traversal paths.
pub fn read_zip_archive(bytes: &[u8]) -> Result<BTreeMap<String, Vec<u8>>, AssetError> {
    let (entries, _warnings) = read_zip_inner(bytes, true, MAX_ZIP_TOTAL_UNCOMPRESSED_BYTES)?;
    Ok(entries)
}

type ZipReadOutput = (BTreeMap<String, Vec<u8>>, Vec<String>);

/// Lossy per-entry ZIP reader for compiled BSP pakfiles: enforces cumulative uncompressed budget,
/// uses lossy UTF-8 filenames, and skips individual corrupt/unsafe entries with warnings.
pub(crate) fn read_zip_archive_lossy(bytes: &[u8]) -> Result<ZipReadOutput, AssetError> {
    read_zip_inner(bytes, false, MAX_ZIP_TOTAL_UNCOMPRESSED_BYTES)
}

fn read_zip_inner(
    bytes: &[u8],
    strict: bool,
    max_total_bytes: usize,
) -> Result<ZipReadOutput, AssetError> {
    let eocd = find_eocd(bytes)
        .ok_or_else(|| AssetError::InvalidFormat("missing ZIP EOCD record".to_owned()))?;
    let entry_count = read_u16(bytes, eocd + 10) as usize;
    let cd_size = read_u32(bytes, eocd + 12) as usize;
    let cd_off = read_u32(bytes, eocd + 16) as usize;
    if entry_count > MAX_ZIP_ENTRIES {
        return Err(AssetError::InvalidFormat(format!(
            "ZIP entry count {entry_count} exceeds {MAX_ZIP_ENTRIES}"
        )));
    }
    let cd_end = cd_off
        .checked_add(cd_size)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| {
            AssetError::InvalidFormat("ZIP central directory out of bounds".to_owned())
        })?;

    let (mut out, mut warnings, mut total_uncomp, mut pos) =
        (BTreeMap::new(), Vec::new(), 0usize, cd_off);
    for _ in 0..entry_count {
        if pos.checked_add(46).is_none_or(|e| e > cd_end) || read_u32(bytes, pos) != CENTRAL_DIR_SIG
        {
            if !strict {
                warnings
                    .push("the list of packed files is damaged; the rest is left out".to_owned());
                break;
            }
            return Err(AssetError::InvalidFormat(
                "corrupt ZIP central directory header".to_owned(),
            ));
        }
        let method = read_u16(bytes, pos + 10);
        let expected_crc = read_u32(bytes, pos + 16);
        let comp_size = read_u32(bytes, pos + 20) as usize;
        let uncomp_size = read_u32(bytes, pos + 24) as usize;
        let name_len = read_u16(bytes, pos + 28) as usize;
        let extra_len = read_u16(bytes, pos + 30) as usize;
        let comment_len = read_u16(bytes, pos + 32) as usize;
        let local_off = read_u32(bytes, pos + 42) as usize;

        let name_end = pos
            .checked_add(46)
            .and_then(|v| v.checked_add(name_len))
            .filter(|&e| e <= cd_end)
            .ok_or_else(|| {
                AssetError::InvalidFormat("ZIP central directory filename overflow".to_owned())
            })?;
        let next_cd = name_end
            .checked_add(extra_len)
            .and_then(|v| v.checked_add(comment_len))
            .filter(|&e| e <= cd_end)
            .ok_or_else(|| {
                AssetError::InvalidFormat("truncated ZIP central directory entry".to_owned())
            })?;
        let raw_name = match std::str::from_utf8(&bytes[pos + 46..name_end]) {
            Ok(s) => std::borrow::Cow::Borrowed(s),
            Err(_) if strict => {
                return Err(AssetError::InvalidFormat(
                    "invalid UTF-8 ZIP filename".to_owned(),
                ));
            }
            Err(_) => {
                let lossy = String::from_utf8_lossy(&bytes[pos + 46..name_end]);
                warnings.push(format!(
                    "ZIP entry with non-UTF-8 name `{lossy}` lossy-decoded"
                ));
                lossy
            }
        };
        pos = next_cd;

        let clean_name = match normalize_zip_entry_name(&raw_name) {
            Ok(n) => n,
            Err(err) if strict => return Err(err),
            Err(err) => {
                warnings.push(format!("skipped unsafe ZIP entry: {err}"));
                continue;
            }
        };
        if clean_name.is_empty() || raw_name.ends_with('/') || raw_name.ends_with('\\') {
            continue;
        }
        if uncomp_size > MAX_ZIP_ENTRY_BYTES {
            let msg = format!("ZIP entry `{clean_name}` exceeds {MAX_ZIP_ENTRY_BYTES} bytes");
            if strict {
                return Err(AssetError::InvalidFormat(msg));
            }
            warnings.push(msg);
            continue;
        }
        let Some(next_total) = total_uncomp
            .checked_add(uncomp_size)
            .filter(|&t| t <= max_total_bytes)
        else {
            let msg = format!("ZIP cumulative uncompressed size exceeds {max_total_bytes} bytes");
            if strict {
                return Err(AssetError::InvalidFormat(msg));
            }
            warnings.push(msg);
            continue;
        };
        if local_off.checked_add(30).is_none_or(|e| e > bytes.len())
            || read_u32(bytes, local_off) != LOCAL_FILE_SIG
        {
            let msg = format!("invalid local header for `{clean_name}`");
            if strict {
                return Err(AssetError::InvalidFormat(msg));
            }
            warnings.push(msg);
            continue;
        }
        let l_name_len = read_u16(bytes, local_off + 26) as usize;
        let l_extra_len = read_u16(bytes, local_off + 28) as usize;
        let Some(data_end) = local_off
            .checked_add(30 + l_name_len + l_extra_len)
            .and_then(|s| s.checked_add(comp_size))
            .filter(|&e| e <= bytes.len())
        else {
            let msg = format!("truncated payload for `{clean_name}`");
            if strict {
                return Err(AssetError::InvalidFormat(msg));
            }
            warnings.push(msg);
            continue;
        };
        let data_start = data_end - comp_size;
        let payload = &bytes[data_start..data_end];
        let decoded = match method {
            METHOD_STORE => payload.to_vec(),
            METHOD_DEFLATE => match inflate_deflate(payload, uncomp_size.max(1)) {
                Ok(v) => v,
                Err(e) if strict => {
                    return Err(AssetError::InvalidFormat(format!(
                        "DEFLATE error in `{clean_name}`: {e}"
                    )));
                }
                Err(e) => {
                    warnings.push(format!("skipped `{clean_name}` DEFLATE error: {e}"));
                    continue;
                }
            },
            // Two bytes version, two bytes length of the properties, then five property bytes.
            METHOD_LZMA if !strict && payload.len() > 9 => {
                match decode_lzma(&payload[4..9], &payload[9..], uncomp_size) {
                    Some(v) => v,
                    None => {
                        warnings.push(format!("skipped damaged packed file `{clean_name}`"));
                        continue;
                    }
                }
            }
            other => {
                let msg = format!("unsupported ZIP method {other} for `{clean_name}`");
                if strict {
                    return Err(AssetError::InvalidFormat(msg));
                }
                warnings.push(msg);
                continue;
            }
        };
        if decoded.len() != uncomp_size {
            let msg = format!(
                "ZIP `{clean_name}` size mismatch: {uncomp_size} vs {}",
                decoded.len()
            );
            if strict {
                return Err(AssetError::InvalidFormat(msg));
            }
            warnings.push(msg);
            continue;
        }
        let actual_crc = crc32_ieee(&decoded);
        if actual_crc != expected_crc {
            let msg = format!(
                "ZIP `{clean_name}` CRC-32 mismatch: {expected_crc:#010x} vs {actual_crc:#010x}"
            );
            if strict {
                return Err(AssetError::InvalidFormat(msg));
            }
            warnings.push(msg);
            continue;
        }
        total_uncomp = next_total;
        out.insert(clean_name, decoded);
    }
    Ok((out, warnings))
}

/// Write a deterministic `STORE (0)` ZIP archive with fixed DOS date `2025-01-01 00:00:00`.
pub fn write_zip_archive(entries: &BTreeMap<String, Vec<u8>>) -> Vec<u8> {
    let (mut out, mut central, mut count) = (Vec::new(), Vec::new(), 0u16);
    for (raw_name, payload) in entries {
        let name = raw_name.replace('\\', "/");
        let name = name.trim_start_matches('/');
        if name.is_empty() {
            continue;
        }
        let (nb, crc, size, local_off) = (
            name.as_bytes(),
            crc32_ieee(payload),
            payload.len() as u32,
            out.len() as u32,
        );
        let nlen = (nb.len() as u16).to_le_bytes();
        out.extend_from_slice(&LOCAL_FILE_SIG.to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&METHOD_STORE.to_le_bytes());
        out.extend_from_slice(&FIXED_DOS_TIME.to_le_bytes());
        out.extend_from_slice(&FIXED_DOS_DATE.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&nlen);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(nb);
        out.extend_from_slice(payload);

        central.extend_from_slice(&CENTRAL_DIR_SIG.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&METHOD_STORE.to_le_bytes());
        central.extend_from_slice(&FIXED_DOS_TIME.to_le_bytes());
        central.extend_from_slice(&FIXED_DOS_DATE.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&nlen);
        central.extend_from_slice(&[0u8; 12]);
        central.extend_from_slice(&local_off.to_le_bytes());
        central.extend_from_slice(nb);
        count = count.saturating_add(1);
    }
    let (cd_off, cd_size) = (out.len() as u32, central.len() as u32);
    out.extend_from_slice(&central);
    out.extend_from_slice(&EOCD_SIG.to_le_bytes());
    out.extend_from_slice(&[0u8; 4]);
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_off.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn find_eocd(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 22 {
        return None;
    }
    let min_off = bytes.len().saturating_sub(22 + 65_535);
    (min_off..=bytes.len() - 22).rev().find(|&pos| {
        read_u32(bytes, pos) == EOCD_SIG
            && pos + 22 + read_u16(bytes, pos + 20) as usize == bytes.len()
    })
}

fn normalize_zip_entry_name(raw: &str) -> Result<String, AssetError> {
    let fwd = raw.replace('\\', "/");
    let trimmed = fwd.trim_end_matches('/');
    if trimmed.is_empty() {
        return Ok(String::new());
    }
    if fwd.starts_with('/') || fwd.starts_with('\\') || !is_safe_rel_asset_path(trimmed) {
        return Err(AssetError::InvalidFormat(format!(
            "unsafe ZIP entry path `{raw}`"
        )));
    }
    Ok(trimmed.to_owned())
}

#[inline]
fn read_u16(d: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([d[off], d[off + 1]])
}
#[inline]
fn read_u32(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_deterministic_store_zip_and_rejects_traversal() {
        let mut entries = BTreeMap::new();
        entries.insert("manifest.json".to_owned(), b"{\"ok\":true}".to_vec());
        entries.insert("game/models/test.mdl".to_owned(), vec![1, 2, 3, 4, 5]);
        let zip_a = write_zip_archive(&entries);
        assert_eq!(zip_a, write_zip_archive(&entries));
        assert_eq!(read_zip_archive(&zip_a).unwrap(), entries);
        let mut bad = BTreeMap::new();
        bad.insert("../escape.txt".to_owned(), b"x".to_vec());
        assert!(read_zip_archive(&write_zip_archive(&bad)).is_err());
        let mut corrupted = zip_a;
        corrupted[30 + "game/models/test.mdl".len()] ^= 0xFF;
        assert!(read_zip_archive(&corrupted).is_err());

        // 3 valid 8-byte entries exceed a 16-byte cumulative uncompressed cap.
        let bomb = write_zip_archive(&BTreeMap::from([
            ("a.bin".to_owned(), b"12345678".to_vec()),
            ("b.bin".to_owned(), b"12345678".to_vec()),
            ("c.bin".to_owned(), b"12345678".to_vec()),
        ]));
        let err = read_zip_inner(&bomb, true, 16).unwrap_err().to_string();
        assert!(err.contains("cumulative"), "unexpected err: {err}");
        // The forgiving reader keeps what fits.
        let (kept, notes) = read_zip_inner(&bomb, false, 16).unwrap();
        assert_eq!((kept.len(), notes.len()), (2, 1));
    }
}
