//! Integration tests for Paket 5.2 (VTF 7.2 writer, `_vN` materials, PNG/PGM/RAW heightmaps).

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use omni_source::{
    MaterialLibrary, decode_heightmap_bytes, decode_png_gray, decode_vtf_rgba8,
    dxt::FORMAT_RGBA8888, encode_vtf_72_rgba8, load_heightmap_file, parse_vtf_header,
    write_synthesized_material_files,
};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    dir: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("omni_52_{label}_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&dir).expect("create temp dir");
        Self { dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn solid_rgba(w: u32, h: u32, color: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for _ in 0..(w * h) {
        out.extend_from_slice(&color);
    }
    out
}

fn pattern_rgba(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            out.push(((x * 7 + y * 3) & 0xFF) as u8);
            out.push(((y * 11 + x) & 0xFF) as u8);
            out.push((((x ^ y) * 13) & 0xFF) as u8);
            out.push(if (x + y) % 3 == 0 { 255 } else { 192 });
        }
    }
    out
}

fn adler32(data: &[u8]) -> u32 {
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in data {
        s1 = (s1 + b as u32) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    (s2 << 16) | s1
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01]; // CMF=8, CINFO=7, valid FCHECK
    let chunks: Vec<&[u8]> = if raw.is_empty() {
        vec![&[]]
    } else {
        raw.chunks(65_535).collect()
    };
    for (i, chunk) in chunks.iter().enumerate() {
        let bfinal = if i + 1 == chunks.len() { 1u8 } else { 0u8 };
        let len = chunk.len() as u16;
        out.push(bfinal); // BTYPE=00 (stored)
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

fn png_chunk(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
    out.extend_from_slice(&0u32.to_be_bytes());
    out
}

fn wrap_png(
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
    zlib: &[u8],
) -> Vec<u8> {
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[bit_depth, color_type, 0, 0, interlace]);
    let mut png = Vec::new();
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    png.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    // Split IDAT across two chunks when possible to verify concatenation.
    let mid = zlib.len() / 2;
    if mid > 0 {
        png.extend_from_slice(&png_chunk(b"IDAT", &zlib[..mid]));
        png.extend_from_slice(&png_chunk(b"IDAT", &zlib[mid..]));
    } else {
        png.extend_from_slice(&png_chunk(b"IDAT", zlib));
    }
    png.extend_from_slice(&png_chunk(b"IEND", &[]));
    png
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (a, b, c) = (a as i32, b as i32, c as i32);
    let p = a + b - c;
    let (pa, pb, pc) = ((p - a).abs(), (p - b).abs(), (p - c).abs());
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

fn encode_scanlines_mixed(rows: &[Vec<u8>], bpp: usize) -> Vec<u8> {
    let row_bytes = rows[0].len();
    let mut raw = Vec::with_capacity(rows.len() * (row_bytes + 1));
    let zero_row = vec![0u8; row_bytes];
    for (y, row) in rows.iter().enumerate() {
        let prev = if y > 0 { &rows[y - 1] } else { &zero_row };
        let filter = (y % 5) as u8;
        raw.push(filter);
        for x in 0..row_bytes {
            let a = if x >= bpp { row[x - bpp] } else { 0 };
            let b = prev[x];
            let c = if y > 0 && x >= bpp { prev[x - bpp] } else { 0 };
            let encoded = match filter {
                0 => row[x],
                1 => row[x].wrapping_sub(a),
                2 => row[x].wrapping_sub(b),
                3 => row[x].wrapping_sub(((a as u16 + b as u16) >> 1) as u8),
                _ => row[x].wrapping_sub(paeth(a, b, c)),
            };
            raw.push(encoded);
        }
    }
    raw
}

#[test]
fn vtf_72_round_trips_square_and_nonsquare_with_full_mipmap_chain() {
    let src = pattern_rgba(64, 64);
    let bytes = encode_vtf_72_rgba8(64, 64, &src).expect("encode 64x64");
    let hdr = parse_vtf_header(&bytes).expect("parse header");
    assert_eq!((hdr.version_major, hdr.version_minor), (7, 2));
    assert_eq!(hdr.header_size, 80);
    assert_eq!((hdr.width, hdr.height), (64, 64));
    assert_eq!(hdr.flags, 0x0002 | 0x0010);
    assert_eq!(hdr.format, FORMAT_RGBA8888);
    assert_eq!(hdr.mipmap_count, 7);
    assert_eq!(hdr.lowres_format, -1);
    assert_eq!(hdr.depth, 1);

    let decoded = decode_vtf_rgba8(&bytes).expect("decode 64x64");
    assert_eq!((decoded.width, decoded.height), (64, 64));
    assert_eq!(decoded.rgba8, src);

    // Smallest 1x1 mip sits immediately at highres_offset and equals average pixel color.
    let mut avg = [0u64; 4];
    for px in src.chunks_exact(4) {
        for c in 0..4 {
            avg[c] += px[c] as u64;
        }
    }
    let mip1 = &bytes[hdr.highres_offset..hdr.highres_offset + 4];
    for c in 0..4 {
        let expected = (avg[c] as f64 / (64.0 * 64.0)).round() as i32;
        assert!(
            (mip1[c] as i32 - expected).abs() <= 2,
            "channel {c}: {} vs {expected}",
            mip1[c]
        );
    }

    // Non-square power-of-two (64x16) also round-trips cleanly.
    let ns_src = pattern_rgba(64, 16);
    let ns_bytes = encode_vtf_72_rgba8(64, 16, &ns_src).expect("encode 64x16");
    let ns_hdr = parse_vtf_header(&ns_bytes).expect("parse 64x16");
    assert_eq!(ns_hdr.mipmap_count, 7);
    assert_eq!(
        decode_vtf_rgba8(&ns_bytes).expect("decode 64x16").rgba8,
        ns_src
    );

    // Dimension and length guards.
    assert!(encode_vtf_72_rgba8(8, 16, &solid_rgba(8, 16, [0; 4])).is_err());
    assert!(encode_vtf_72_rgba8(4096, 16, &[]).is_err());
    assert!(encode_vtf_72_rgba8(24, 16, &solid_rgba(24, 16, [0; 4])).is_err());
    assert!(encode_vtf_72_rgba8(16, 16, &[0u8; 64]).is_err());
}

#[test]
fn writes_versioned_blend_material_and_rejects_unsafe_or_unversioned_paths() {
    let tmp = TempDirGuard::new("synth_mat");
    let mat_root = tmp.dir.join("materials");
    let grass = solid_rgba(16, 16, [40, 150, 50, 255]);
    let rock = solid_rgba(16, 16, [130, 125, 118, 255]);
    let mask = solid_rgba(16, 16, [90, 180, 0, 255]);
    let vmt = r#"
"WorldVertexTransition"
{
    "$basetexture" "mapire/grass_v1"
    "$basetexture2" "mapire/rock_v2"
    "$blendmodulatetexture" "mapire/blend_mask_v1"
}
"#;
    let written = write_synthesized_material_files(
        &mat_root,
        "mapire/grass_rock_blend_v1",
        "mapire/grass_v1",
        (16, 16, &grass),
        "mapire/rock_v2",
        (16, 16, &rock),
        "mapire/blend_mask_v1",
        (16, 16, &mask),
        vmt,
    )
    .expect("write synth material");
    assert_eq!(written.len(), 4);
    for path in &written {
        assert!(path.is_file(), "missing written file {}", path.display());
    }

    let lib = MaterialLibrary::from_sources(vec![tmp.dir.clone()], Vec::new());
    let blend = lib
        .load_blend_material("mapire/grass_rock_blend_v1")
        .expect("load_blend_material");
    assert_eq!(blend.base.rgba8, grass);
    assert_eq!(blend.base2.expect("base2").rgba8, rock);
    assert_eq!(blend.blend_modulate.expect("mask").rgba8, mask);

    // Reject unversioned texture names and traversal paths without creating files.
    let bad_dir = tmp.dir.join("bad_materials");
    for (m_rel, b1, b2, m) in [
        (
            "mapire/b_v1",
            "mapire/grass",
            "mapire/rock_v1",
            "mapire/mask_v1",
        ),
        (
            "mapire/b_v1",
            "mapire/grass_v1",
            "mapire/rock_v",
            "mapire/mask_v1",
        ),
        (
            "mapire/b_v1",
            "mapire/grass_v1",
            "mapire/rock_v1",
            "mapire/mask_v1a",
        ),
        (
            "mapire/b_v1",
            "../escape_v1",
            "mapire/rock_v1",
            "mapire/mask_v1",
        ),
        (
            "mapire/../escape_v1",
            "mapire/grass_v1",
            "mapire/rock_v1",
            "mapire/mask_v1",
        ),
        (
            "mapire/b_v1",
            "mapire/grass_v1",
            "/abs/rock_v1",
            "mapire/mask_v1",
        ),
        (
            "mapire/b_v1",
            "C:/win/grass_v1",
            "mapire/rock_v1",
            "mapire/mask_v1",
        ),
        (
            "mapire/b_v1",
            "mapire/_v1",
            "mapire/rock_v1",
            "mapire/mask_v1",
        ),
    ] {
        assert!(
            write_synthesized_material_files(
                &bad_dir,
                m_rel,
                b1,
                (16, 16, &grass),
                b2,
                (16, 16, &rock),
                m,
                (16, 16, &mask),
                vmt
            )
            .is_err(),
            "expected rejection for ({m_rel}, {b1}, {b2}, {m})"
        );
    }
    assert!(!bad_dir.exists(), "failed validation must not write files");
}

#[test]
fn decodes_stored_png_variants_and_all_five_filters() {
    // 8-bit grayscale with all 5 scanline filters (None, Sub, Up, Average, Paeth).
    let rows_g8: Vec<Vec<u8>> = (0..5)
        .map(|y| (0..6).map(|x| ((x * 41 + y * 29) & 0xFF) as u8).collect())
        .collect();
    let png_g8 = wrap_png(
        6,
        5,
        8,
        0,
        0,
        &zlib_stored(&encode_scanlines_mixed(&rows_g8, 1)),
    );
    let hm_g8 = decode_heightmap_bytes(&png_g8, Some("png")).expect("g8 png");
    assert_eq!((hm_g8.width, hm_g8.height), (6, 5));
    for (y, row) in rows_g8.iter().enumerate() {
        for (x, &v) in row.iter().enumerate() {
            assert!((hm_g8.samples_norm[y * 6 + x] - v as f32 / 255.0).abs() < 1e-6);
        }
    }

    // 16-bit big-endian grayscale.
    let vals_g16 = [0u16, 16_384, 32_768, 49_152, 65_535, 12_345];
    let rows_g16: Vec<Vec<u8>> = (0..2)
        .map(|y| {
            (0..3)
                .flat_map(|x| vals_g16[y * 3 + x].to_be_bytes())
                .collect()
        })
        .collect();
    let png_g16 = wrap_png(
        3,
        2,
        16,
        0,
        0,
        &zlib_stored(&encode_scanlines_mixed(&rows_g16, 2)),
    );
    let hm_g16 = decode_png_gray(&png_g16).expect("g16 png");
    assert_eq!((hm_g16.width, hm_g16.height), (3, 2));
    for (i, &v) in vals_g16.iter().enumerate() {
        assert!((hm_g16.samples_norm[i] - v as f32 / 65_535.0).abs() < 1e-6);
    }

    // 8-bit RGB luminance conversion (0.299*r + 0.587*g + 0.114*b).
    let rgb_px = [[255u8, 0, 0], [0, 255, 0], [0, 0, 255], [100, 150, 200]];
    let rows_rgb: Vec<Vec<u8>> = (0..2)
        .map(|y| rgb_px[y * 2..y * 2 + 2].iter().flatten().copied().collect())
        .collect();
    let png_rgb = wrap_png(
        2,
        2,
        8,
        2,
        0,
        &zlib_stored(&encode_scanlines_mixed(&rows_rgb, 3)),
    );
    let hm_rgb = decode_heightmap_bytes(&png_rgb, None).expect("rgb png");
    for (i, &[r, g, b]) in rgb_px.iter().enumerate() {
        let want = (0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32) / 255.0;
        assert!((hm_rgb.samples_norm[i] - want).abs() < 1e-5);
    }

    // 8-bit Gray+Alpha (ignores alpha) and RGBA.
    let ga_rows = vec![vec![50, 0, 200, 128]];
    let png_ga = wrap_png(
        2,
        1,
        8,
        4,
        0,
        &zlib_stored(&encode_scanlines_mixed(&ga_rows, 2)),
    );
    let hm_ga = decode_png_gray(&png_ga).expect("ga png");
    assert!((hm_ga.samples_norm[0] - 50.0 / 255.0).abs() < 1e-6);
    assert!((hm_ga.samples_norm[1] - 200.0 / 255.0).abs() < 1e-6);

    let rgba_rows = vec![vec![0, 255, 0, 10, 255, 255, 255, 0]];
    let png_rgba = wrap_png(
        2,
        1,
        8,
        6,
        0,
        &zlib_stored(&encode_scanlines_mixed(&rgba_rows, 4)),
    );
    let hm_rgba = decode_png_gray(&png_rgba).expect("rgba png");
    assert!((hm_rgba.samples_norm[0] - 0.587).abs() < 1e-5);
    assert!((hm_rgba.samples_norm[1] - 1.0).abs() < 1e-5);
}

#[test]
fn decodes_fixed_and_dynamic_huffman_zlib_pngs() {
    // Real Python zlib Z_FIXED stream (BTYPE=1) for 8x8 grayscale with filters y % 5.
    const FIXED_ZLIB: &[u8] = &[
        120, 1, 99, 96, 16, 86, 179, 244, 137, 47, 106, 101, 84, 21, 134, 0, 38, 85, 40, 96, 246,
        146, 129, 0, 22, 152, 20, 195, 206, 51, 247, 63, 177, 74, 104, 219, 49, 222, 67, 87, 12, 0,
        162, 166, 12, 19,
    ];
    assert_eq!((FIXED_ZLIB[2] >> 1) & 3, 1);
    let png_fixed = wrap_png(8, 8, 8, 0, 0, FIXED_ZLIB);
    let hm_fixed = decode_heightmap_bytes(&png_fixed, Some("png")).expect("fixed huffman png");
    assert_eq!((hm_fixed.width, hm_fixed.height), (8, 8));
    for y in 0..8u32 {
        for x in 0..8u32 {
            let want = ((y * 37 + x * 19) & 0xFF) as f32 / 255.0;
            let got = hm_fixed.samples_norm[(y * 8 + x) as usize];
            assert!(
                (got - want).abs() < 1e-6,
                "fixed ({x},{y}): {got} vs {want}"
            );
        }
    }

    // Real Python zlib stream (BTYPE=2 dynamic Huffman) for 32x32 grayscale with filters y % 5.
    const DYN_ZLIB: &[u8] = &[
        120, 218, 109, 146, 95, 72, 84, 65, 20, 198, 103, 230, 204, 153, 153, 221, 135, 122, 241,
        165, 135, 124, 137, 98, 161, 34, 240, 37, 162, 125, 89, 10, 131, 138, 88, 2, 139, 54, 72,
        178, 13, 90, 42, 137, 4, 177, 80, 132, 133, 208, 164, 164, 16, 54, 97, 203, 22, 202, 32,
        217, 146, 76, 34, 211, 232, 175, 22, 66, 161, 33, 9, 86, 72, 34, 68, 100, 33, 65, 37, 61,
        100, 103, 102, 239, 117, 239, 70, 115, 239, 57, 115, 206, 92, 206, 178, 223, 111, 62, 198,
        48, 188, 188, 172, 108, 69, 249, 170, 72, 100, 125, 197, 198, 104, 52, 86, 185, 35, 30,
        175, 74, 84, 39, 147, 169, 218, 186, 134, 134, 38, 174, 65, 131, 48, 194, 230, 255, 86, 66,
        135, 0, 181, 52, 40, 164, 9, 219, 221, 245, 129, 51, 88, 38, 81, 106, 9, 33, 41, 141, 20,
        33, 91, 251, 81, 56, 147, 154, 33, 10, 68, 4, 68, 166, 145, 209, 148, 223, 51, 208, 140,
        114, 249, 154, 200, 218, 13, 21, 155, 162, 177, 173, 149, 187, 118, 87, 237, 77, 84, 215,
        164, 142, 157, 168, 59, 221, 148, 62, 211, 210, 214, 158, 233, 204, 242, 213, 168, 152, 66,
        142, 218, 101, 69, 211, 54, 115, 218, 93, 207, 132, 70, 17, 214, 232, 231, 127, 31, 17,
        134, 149, 26, 36, 42, 13, 232, 178, 68, 45, 148, 70, 37, 20, 186, 172, 233, 223, 122, 170,
        185, 167, 221, 215, 175, 60, 30, 44, 26, 219, 182, 51, 30, 223, 179, 255, 192, 161, 100,
        234, 248, 73, 66, 151, 110, 109, 61, 119, 241, 210, 229, 171, 215, 187, 123, 110, 223, 237,
        31, 224, 91, 192, 0, 55, 0, 8, 64, 83, 64, 243, 64, 191, 102, 252, 222, 146, 84, 64, 47,
        145, 83, 134, 94, 244, 123, 81, 232, 195, 176, 142, 248, 41, 34, 7, 68, 81, 17, 63, 29,
        168, 109, 72, 167, 95, 186, 112, 36, 68, 160, 182, 193, 18, 53, 135, 143, 28, 173, 173, 63,
        213, 216, 156, 110, 59, 127, 161, 35, 147, 237, 186, 113, 51, 223, 219, 247, 224, 225, 227,
        103, 35, 175, 199, 39, 38, 249, 65, 226, 78, 215, 177, 148, 0, 75, 15, 68, 145, 89, 144,
        95, 128, 228, 102, 77, 212, 109, 160, 38, 173, 154, 100, 20, 107, 37, 28, 201, 130, 94,
        229, 209, 148, 129, 218, 242, 97, 132, 174, 229, 108, 123, 71, 103, 54, 151, 235, 206, 231,
        239, 220, 27, 26, 122, 50, 242, 242, 213, 155, 201, 169, 233, 217, 217, 47, 243, 243, 63,
        120, 179, 155, 162, 203, 34, 242, 210, 113, 20, 126, 111, 228, 146, 39, 67, 80, 244, 164,
        239, 203, 130, 39, 17, 182, 19, 57, 35, 45, 57, 227, 49, 180, 225, 103, 206, 156, 39, 173,
        102, 233, 41, 151, 228, 69, 91, 74, 107, 82, 187, 50, 93, 185, 107, 61, 183, 122, 251, 238,
        15, 62, 29, 126, 49, 58, 62, 49, 245, 97, 122, 230, 243, 220, 183, 159, 191, 126, 47, 186,
        197, 175, 144, 239, 200, 76, 68, 144, 211, 52, 167, 93, 161, 164, 155, 0, 238, 230, 139,
        158, 44, 117, 162, 150, 222, 119, 6, 251, 72, 165, 33, 47, 90, 158, 160, 44, 73, 37, 12,
        250, 159, 25, 115, 158, 20, 158, 246, 66, 16, 69, 22, 88, 253, 3, 143, 158, 15, 143, 142,
        141, 189, 125, 247, 254, 227, 167, 185, 175, 223, 23, 22, 254, 44, 6, 23, 31, 36, 255, 209,
        42, 38, 100, 37, 235, 47, 130, 220, 150, 178,
    ];
    assert_eq!((DYN_ZLIB[2] >> 1) & 3, 2);
    let png_dyn = wrap_png(32, 32, 8, 0, 0, DYN_ZLIB);
    let hm_dyn = decode_heightmap_bytes(&png_dyn, Some("png")).expect("dynamic huffman png");
    assert_eq!((hm_dyn.width, hm_dyn.height), (32, 32));
    for y in 0..32u32 {
        for x in 0..32u32 {
            let want = (x * 4 + y * 6 + ((x ^ y) % 5)).min(255) as f32 / 255.0;
            let got = hm_dyn.samples_norm[(y * 32 + x) as usize];
            assert!((got - want).abs() < 1e-6, "dyn ({x},{y}): {got} vs {want}");
        }
    }
}

#[test]
fn decodes_pgm_p5_p2_and_raw_r16_and_rejects_malformed_inputs() {
    let tmp = TempDirGuard::new("heightmaps");

    // P5 8-bit starting with '#' byte (0x23) to verify single-whitespace separator rule.
    let mut p5_8 = b"P5\n# comment\n2 2\n255\n".to_vec();
    p5_8.extend_from_slice(&[0x23, 0x20, 128, 255]);
    let hm_p5_8 = decode_heightmap_bytes(&p5_8, None).expect("p5 8-bit");
    assert_eq!((hm_p5_8.width, hm_p5_8.height), (2, 2));
    assert!((hm_p5_8.samples_norm[0] - 35.0 / 255.0).abs() < 1e-6);
    assert!((hm_p5_8.samples_norm[3] - 1.0).abs() < 1e-6);

    // P5 16-bit big-endian.
    let mut p5_16 = b"P5 2 1 65535 ".to_vec();
    p5_16.extend_from_slice(&16_384u16.to_be_bytes());
    p5_16.extend_from_slice(&65_535u16.to_be_bytes());
    let hm_p5_16 = decode_heightmap_bytes(&p5_16, Some("pgm")).expect("p5 16-bit");
    assert!((hm_p5_16.samples_norm[0] - 16_384.0 / 65_535.0).abs() < 1e-6);
    assert!((hm_p5_16.samples_norm[1] - 1.0).abs() < 1e-6);

    // P2 ASCII with comments (including between maxval and first sample).
    let p2 = b"P2\n# header comment\n2 2\n1000\n# body comment\n0 250 500 1000\n";
    let hm_p2 = decode_heightmap_bytes(p2, None).expect("p2");
    assert_eq!(hm_p2.samples_norm, vec![0.0, 0.25, 0.5, 1.0]);

    // .r16 square little-endian loaded via load_heightmap_file.
    let r16_vals = [0u16, 16_384, 32_768, 65_535];
    let r16_bytes: Vec<u8> = r16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let r16_path = tmp.dir.join("ridge.r16");
    fs::write(&r16_path, &r16_bytes).expect("write r16");
    let hm_r16 = load_heightmap_file(&r16_path).expect("load r16");
    assert_eq!((hm_r16.width, hm_r16.height), (2, 2));
    for (i, &v) in r16_vals.iter().enumerate() {
        assert!((hm_r16.samples_norm[i] - v as f32 / 65_535.0).abs() < 1e-6);
    }
    assert_eq!(
        decode_heightmap_bytes(&r16_bytes, Some("raw")).expect("raw"),
        hm_r16
    );

    // Corrupt / malformed / unsupported inputs all return Err cleanly.
    let mut bad_adler = zlib_stored(&[0, 10, 20]);
    let last = bad_adler.len() - 1;
    bad_adler[last] ^= 0xFF;
    assert!(decode_heightmap_bytes(&wrap_png(2, 1, 8, 0, 0, &bad_adler), None).is_err());
    assert!(
        decode_heightmap_bytes(&wrap_png(2, 1, 8, 0, 1, &zlib_stored(&[0, 1, 2])), None).is_err()
    );
    assert!(decode_heightmap_bytes(&wrap_png(1, 1, 8, 0, 0, &zlib_stored(&[9, 0])), None).is_err()); // invalid filter 9
    assert!(decode_heightmap_bytes(b"", None).is_err());
    assert!(decode_heightmap_bytes(b"NOT_A_HEIGHTMAP", Some("bmp")).is_err());
    assert!(decode_heightmap_bytes(&[0u8; 6], Some("r16")).is_err()); // 3 pixels not square
    assert!(decode_heightmap_bytes(&[0u8; 5], Some("raw")).is_err()); // odd byte count
    assert!(decode_heightmap_bytes(b"P5 2 2 255\n\x01\x02", None).is_err()); // truncated
    assert!(decode_heightmap_bytes(b"P2 2 1 10\n5 99", None).is_err()); // exceeds maxval
    assert!(decode_heightmap_bytes(b"\x89PNG\r\n\x1a\n\x00\x00", Some("png")).is_err());
}
