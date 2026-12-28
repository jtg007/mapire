//! Adds the small preview picture that the game expects inside every surface texture.
//!
//! Bullet hits take the colour of their dust and debris from that picture. If it is missing, the
//! engine reads a colour nobody has set, and the dust turns purple, green or black at random.

use crate::dxt::{FORMAT_DXT1, decode_surface, surface_byte_size};
use crate::dxt5_write::{VTF_FLAG_NORMAL, VTF_FLAG_SSBUMP, encode_dxt1_rgb};
use crate::vtf::{VtfHeader, parse_vtf_header};

const FLAG_ENVMAP: u32 = 0x4000;
const MAX_THUMBNAIL_DIM: u32 = 16;

/// Returns `vtf` with a preview picture made from its own mip levels, or `None` if it has one, is
/// not a colour texture, or is a VTF 7.3+ file, which stores its parts in another order.
pub fn add_missing_thumbnail(vtf: &[u8]) -> Option<Vec<u8>> {
    let hdr = parse_vtf_header(vtf).ok()?;
    let has_thumbnail = hdr.lowres_format >= 0 && hdr.lowres_width > 0 && hdr.lowres_height > 0;
    let not_a_colour = FLAG_ENVMAP | VTF_FLAG_NORMAL | VTF_FLAG_SSBUMP;
    if has_thumbnail || hdr.version_minor > 2 || hdr.depth > 1 || hdr.flags & not_a_colour != 0 {
        return None;
    }
    let (width, height, offset) = small_mip(&hdr)?;
    let rgba = decode_surface(vtf.get(offset..)?, width, height, hdr.format).ok()?;
    let rgb: Vec<u8> = rgba
        .chunks_exact(4)
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    let thumbnail = encode_dxt1_rgb(width, height, &rgb).ok()?;

    let mut out = Vec::with_capacity(vtf.len() + thumbnail.len());
    out.extend_from_slice(&vtf[..hdr.header_size]);
    out[57..61].copy_from_slice(&FORMAT_DXT1.to_le_bytes());
    out[61] = width as u8;
    out[62] = height as u8;
    out.extend_from_slice(&thumbnail);
    out.extend_from_slice(&vtf[hdr.highres_offset..]);
    Some(out)
}

/// Size and file offset of the largest mip level that fits into a preview picture.
fn small_mip(hdr: &VtfHeader) -> Option<(u32, u32, usize)> {
    let size = |level: usize| ((hdr.width >> level).max(1), (hdr.height >> level).max(1));
    let fits = |level: &usize| {
        let (w, h) = size(*level);
        w.max(h) <= MAX_THUMBNAIL_DIM
    };
    let level = (0..hdr.mipmap_count.min(16)).find(fits)?;
    let mut offset = hdr.highres_offset;
    for smaller in level + 1..hdr.mipmap_count {
        let (w, h) = size(smaller);
        offset += surface_byte_size(w, h, hdr.format)?.checked_mul(hdr.frames)?;
    }
    let (w, h) = size(level);
    Some((w, h, offset))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxt5_write::encode_vtf_72_dxt1_mipmapped_with_flags;
    use crate::vtf::decode_vtf_rgba8;
    use crate::vtf_write::encode_vtf_72_rgba8;

    /// 64 x 32, sand colour on the left half, dark green on the right half.
    fn two_colours() -> Vec<u8> {
        (0..64 * 32)
            .flat_map(|i| {
                if i % 64 < 32 {
                    [210, 170, 110, 255]
                } else {
                    [20, 60, 30, 255]
                }
            })
            .collect()
    }

    #[test]
    fn missing_thumbnail_is_added_and_the_picture_stays_the_same() {
        let bare = encode_vtf_72_rgba8(64, 32, &two_colours()).unwrap();
        let fixed = add_missing_thumbnail(&bare).expect("thumbnail added");
        let hdr = parse_vtf_header(&fixed).unwrap();
        assert_eq!(
            (hdr.lowres_format, hdr.lowres_width, hdr.lowres_height),
            (FORMAT_DXT1, 16, 8)
        );
        assert_eq!(
            decode_vtf_rgba8(&fixed).unwrap(),
            decode_vtf_rgba8(&bare).unwrap()
        );
        let small = decode_surface(&fixed[hdr.header_size..], 16, 8, FORMAT_DXT1).unwrap();
        let near = |px: usize, want: [i32; 3]| {
            (0..3).all(|c| (i32::from(small[px * 4 + c]) - want[c]).abs() <= 8)
        };
        assert!(near(0, [210, 170, 110]) && near(15, [20, 60, 30]));
        assert!(add_missing_thumbnail(&fixed).is_none(), "only once");
    }

    #[test]
    fn bump_maps_and_broken_files_are_left_alone() {
        let rgb = vec![85u8; 32 * 32 * 3];
        let bump =
            encode_vtf_72_dxt1_mipmapped_with_flags(32, 32, &rgb, VTF_FLAG_SSBUMP, 0).unwrap();
        assert!(add_missing_thumbnail(&bump).is_none());
        let colour = encode_vtf_72_dxt1_mipmapped_with_flags(32, 32, &rgb, 0, 0).unwrap();
        assert!(add_missing_thumbnail(&colour).is_some());
        assert!(add_missing_thumbnail(&colour[..90]).is_none());
        assert!(add_missing_thumbnail(b"VTF\0").is_none());
    }
}
