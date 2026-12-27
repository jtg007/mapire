//! Picture of the built-in label letters: white on a dark plate with a thin bright border.
//!
//! The glyphs are DejaVu Sans Bold, drawn into fields of 32x64 pixels.

use omni_map::{LABEL_CAPS, LABEL_CELL, LABEL_MATERIAL, LABEL_SHEET};

use crate::vtf_hdr_write::encode_vtf_72_bgra8888_mipmapped;

const COVERAGE: &[u8] = include_bytes!("../assets/label_letters_512x256.gray");
/// Clamp S and T, 8-bit alpha.
const VTF_FLAGS: u32 = 0x4 | 0x8 | 0x2000;
const PLATE: [u8; 4] = [14, 18, 26, 225];
const BORDER: [u8; 4] = [120, 175, 235, 255];
const LETTER: [u8; 3] = [248, 248, 244];
const BORDER_PX: u32 = 3;

/// Content of `materials/omni/label/letters_v1.vmt` or `.vtf`, or `None` for any other file.
pub(crate) fn label_file(rel: &str) -> Option<Vec<u8>> {
    let (stem, ext) = rel.strip_prefix("materials/")?.rsplit_once('.')?;
    if stem != LABEL_MATERIAL {
        return None;
    }
    match ext {
        "vmt" => Some(label_vmt().into_bytes()),
        "vtf" => {
            encode_vtf_72_bgra8888_mipmapped(LABEL_SHEET.0, LABEL_SHEET.1, &sheet(), VTF_FLAGS).ok()
        }
        _ => None,
    }
}

fn label_vmt() -> String {
    format!(
        "\"UnlitGeneric\"\n{{\n\t\"$basetexture\" \"{LABEL_MATERIAL}\"\n\t\"$translucent\" \"1\"\n\t\"%compilenolight\" \"1\"\n}}\n"
    )
}

fn sheet() -> Vec<u8> {
    let (width, height) = LABEL_SHEET;
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    let [left, right] = LABEL_CAPS;
    for y in 0..height {
        for x in 0..width {
            let row = y % LABEL_CELL.1;
            let column = x % LABEL_CELL.0;
            let field = (x - column, y - row);
            let edge = row < BORDER_PX
                || row >= LABEL_CELL.1 - BORDER_PX
                || (field == left && column < BORDER_PX)
                || (field == right && column >= LABEL_CELL.0 - BORDER_PX);
            if edge {
                out.extend(BORDER);
                continue;
            }
            let cover = u32::from(COVERAGE[(y * width + x) as usize]);
            let mix = |a: u8, b: u8| {
                let sum = u32::from(a) * (255 - cover) + u32::from(b) * cover;
                (sum / 255) as u8
            };
            out.extend([
                mix(PLATE[0], LETTER[0]),
                mix(PLATE[1], LETTER[1]),
                mix(PLATE[2], LETTER[2]),
                mix(PLATE[3], 255),
            ]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use omni_map::label_cell;

    #[test]
    fn letters_are_drawn_where_the_layout_says() {
        assert_eq!(COVERAGE.len(), (LABEL_SHEET.0 * LABEL_SHEET.1) as usize);
        let ink = |(x0, y0): (u32, u32)| {
            let rows = y0..y0 + LABEL_CELL.1;
            rows.flat_map(|y| (x0..x0 + LABEL_CELL.0).map(move |x| (x, y)))
                .filter(|(x, y)| COVERAGE[(y * LABEL_SHEET.0 + x) as usize] > 128)
                .count()
        };
        for letter in "ABCXYZ0189#".chars() {
            assert!(ink(label_cell(letter).unwrap()) > 60, "{letter}");
        }
        assert_eq!(ink(label_cell(' ').unwrap()), 0);
        assert!(LABEL_CAPS.iter().all(|&cap| ink(cap) == 0));
        assert!(label_file("materials/omni/label/letters_v1.vtf").is_some_and(|v| v.len() > 9000));
        assert!(label_file("materials/omni/label/other.vtf").is_none());
    }
}
