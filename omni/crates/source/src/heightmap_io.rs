//! Pure-Rust PNG / PGM (`P5`/`P2`) / square 16-bit LE RAW heightmap loader (Paket 5.2).

use std::fs::File;
use std::io::Read;
use std::path::Path;

use crate::png_decode::{PNG_SIGNATURE, decode_png_gray};

const MAX_HEIGHTMAP_FILE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_HEIGHTMAP_DIM: usize = 4096;
const MIN_RAW_SIDE: usize = 2;

/// Decoded row-major grayscale heightmap normalized into `[0.0..=1.0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedHeightmap {
    pub width: usize,
    pub height: usize,
    pub samples_norm: Vec<f32>,
}

/// Decode a heightmap from in-memory bytes (PNG, PGM `P5`/`P2`, or square `.r16`/`.raw`).
pub fn decode_heightmap_bytes(
    bytes: &[u8],
    hint_ext: Option<&str>,
) -> Result<LoadedHeightmap, String> {
    if bytes.is_empty() {
        return Err("heightmap input is empty".to_owned());
    }
    if bytes.starts_with(PNG_SIGNATURE) {
        let img = decode_png_gray(bytes)?;
        return Ok(LoadedHeightmap {
            width: img.width as usize,
            height: img.height as usize,
            samples_norm: img.samples_norm,
        });
    }
    if is_pgm_magic(bytes) {
        return decode_pgm(bytes);
    }
    let ext = hint_ext
        .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
        .unwrap_or_default();
    if ext == "r16" || ext == "raw" {
        return decode_raw_r16(bytes);
    }
    Err(format!(
        "unsupported or corrupt heightmap format (hint_ext={ext:?}); expected PNG, PGM P5/P2, or square 16-bit LE .r16/.raw"
    ))
}

/// Read a heightmap file from disk (capped at 32 MiB) and decode it via [`decode_heightmap_bytes`].
pub fn load_heightmap_file(path: &Path) -> Result<LoadedHeightmap, String> {
    let file = File::open(path)
        .map_err(|err| format!("failed to open heightmap `{}`: {err}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|err| format!("failed to stat heightmap `{}`: {err}", path.display()))?;
    if meta.len() > MAX_HEIGHTMAP_FILE_BYTES {
        return Err(format!(
            "heightmap `{}` exceeds {MAX_HEIGHTMAP_FILE_BYTES} byte limit ({} bytes)",
            path.display(),
            meta.len()
        ));
    }
    let mut buf = Vec::with_capacity((meta.len() as usize).min(4 * 1024 * 1024));
    file.take(MAX_HEIGHTMAP_FILE_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|err| format!("failed to read heightmap `{}`: {err}", path.display()))?;
    if buf.len() as u64 > MAX_HEIGHTMAP_FILE_BYTES {
        return Err(format!(
            "heightmap `{}` exceeds {MAX_HEIGHTMAP_FILE_BYTES} byte limit",
            path.display()
        ));
    }
    let hint_ext = path.extension().and_then(|s| s.to_str());
    decode_heightmap_bytes(&buf, hint_ext)
}

fn is_pgm_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 3 || bytes[0] != b'P' || (bytes[1] != b'5' && bytes[1] != b'2') {
        return false;
    }
    bytes[2].is_ascii_whitespace() || bytes[2] == b'#'
}

fn decode_pgm(bytes: &[u8]) -> Result<LoadedHeightmap, String> {
    let mut pos = 0usize;
    let magic = next_pgm_token(bytes, &mut pos, false)?
        .ok_or_else(|| "missing PGM magic token".to_owned())?;
    let is_binary = match magic {
        b"P5" => true,
        b"P2" => false,
        _ => return Err("unsupported PGM magic (expected P5 or P2)".to_owned()),
    };
    let width = parse_pgm_usize(next_pgm_token(bytes, &mut pos, false)?, "width")?;
    let height = parse_pgm_usize(next_pgm_token(bytes, &mut pos, false)?, "height")?;
    let maxval = parse_pgm_usize(next_pgm_token(bytes, &mut pos, is_binary)?, "maxval")?;
    if width == 0 || height == 0 || width > MAX_HEIGHTMAP_DIM || height > MAX_HEIGHTMAP_DIM {
        return Err(format!(
            "PGM dimensions {width}x{height} out of range 1..={MAX_HEIGHTMAP_DIM}"
        ));
    }
    if maxval == 0 || maxval > 65_535 {
        return Err(format!("PGM maxval {maxval} out of range 1..=65535"));
    }
    let count = width
        .checked_mul(height)
        .ok_or_else(|| "PGM pixel count overflow".to_owned())?;
    let inv = 1.0 / maxval as f32;

    let samples_norm = if is_binary {
        // Exactly one whitespace byte separates the P5 maxval token from raw raster bytes.
        if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
            return Err("missing whitespace separator after PGM P5 header".to_owned());
        }
        pos += 1;
        let payload = &bytes[pos..];
        let bpp = if maxval < 256 { 1usize } else { 2usize };
        let needed = count
            .checked_mul(bpp)
            .ok_or_else(|| "PGM payload size overflow".to_owned())?;
        if payload.len() < needed {
            return Err(format!(
                "truncated PGM P5 payload: need {needed} bytes, got {}",
                payload.len()
            ));
        }
        let mut out = Vec::with_capacity(count);
        for chunk in payload[..needed].chunks_exact(bpp) {
            let v = if bpp == 1 {
                chunk[0] as usize
            } else {
                u16::from_be_bytes([chunk[0], chunk[1]]) as usize
            };
            if v > maxval {
                return Err(format!("PGM P5 sample {v} exceeds maxval {maxval}"));
            }
            out.push((v as f32 * inv).clamp(0.0, 1.0));
        }
        out
    } else {
        let mut out = Vec::with_capacity(count);
        for idx in 0..count {
            let tok = next_pgm_token(bytes, &mut pos, false)?
                .ok_or_else(|| format!("truncated PGM P2 data at sample {idx}/{count}"))?;
            let v = parse_pgm_usize(Some(tok), "sample")?;
            if v > maxval {
                return Err(format!("PGM P2 sample {v} exceeds maxval {maxval}"));
            }
            out.push((v as f32 * inv).clamp(0.0, 1.0));
        }
        out
    };

    Ok(LoadedHeightmap {
        width,
        height,
        samples_norm,
    })
}

fn next_pgm_token<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
    stop_before_sep: bool,
) -> Result<Option<&'a [u8]>, String> {
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b.is_ascii_whitespace() {
            *pos += 1;
        } else if b == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' && bytes[*pos] != b'\r' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
    if *pos >= bytes.len() {
        return Ok(None);
    }
    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
        *pos += 1;
    }
    if stop_before_sep && *pos < bytes.len() && bytes[*pos] == b'#' {
        return Err("PGM P5 header cannot place a comment between maxval and payload".to_owned());
    }
    Ok(Some(&bytes[start..*pos]))
}

fn parse_pgm_usize(tok: Option<&[u8]>, label: &str) -> Result<usize, String> {
    let raw = tok.ok_or_else(|| format!("missing PGM {label}"))?;
    let s = std::str::from_utf8(raw).map_err(|_| format!("non-UTF-8 PGM {label}"))?;
    s.parse::<usize>()
        .map_err(|_| format!("invalid PGM {label} `{s}`"))
}

fn decode_raw_r16(bytes: &[u8]) -> Result<LoadedHeightmap, String> {
    if !bytes.len().is_multiple_of(2) {
        return Err(format!(
            "raw 16-bit heightmap length {} is not even",
            bytes.len()
        ));
    }
    let pixels = bytes.len() / 2;
    let side = integer_sqrt(pixels);
    if !(MIN_RAW_SIDE..=MAX_HEIGHTMAP_DIM).contains(&side) || side * side != pixels {
        return Err(format!(
            "raw 16-bit heightmap must be a square in {MIN_RAW_SIDE}..={MAX_HEIGHTMAP_DIM} ({pixels} pixels is not square)"
        ));
    }
    let mut samples_norm = Vec::with_capacity(pixels);
    for px in bytes.chunks_exact(2) {
        let v = u16::from_le_bytes([px[0], px[1]]) as f32 / 65535.0;
        samples_norm.push(v);
    }
    Ok(LoadedHeightmap {
        width: side,
        height: side,
        samples_norm,
    })
}

fn integer_sqrt(n: usize) -> usize {
    let mut lo = 0usize;
    let mut hi = n.min(MAX_HEIGHTMAP_DIM + 1);
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let Some(sq) = mid.checked_mul(mid) else {
            hi = mid - 1;
            continue;
        };
        if sq == n {
            return mid;
        }
        if sq < n {
            lo = mid + 1;
        } else {
            if mid == 0 {
                return 0;
            }
            hi = mid - 1;
        }
    }
    0
}
