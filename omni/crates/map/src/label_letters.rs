//! Layout of the built-in letter picture for labels made of small brushes, one per letter.
//!
//! `omni-source` draws the picture, commands only need to know where each letter sits.

/// Material of every label. Bump the version whenever the picture or its layout changes.
pub const LABEL_MATERIAL: &str = "omni/label/letters_v1";
pub const LABEL_SHEET: (u32, u32) = (512, 256);
/// Pixels of one letter field.
pub const LABEL_CELL: (u32, u32) = (32, 64);
const LETTERS: &str = " ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,:!?-+/&'#";
/// Fields that close the plate on the left and on the right.
pub const LABEL_CAPS: [(u32, u32); 2] = [(448, 192), (480, 192)];

/// Upper left pixel of the field for `letter`, or `None` when the sheet does not have it.
#[must_use]
pub fn label_cell(letter: char) -> Option<(u32, u32)> {
    let index = LETTERS.find(letter.to_ascii_uppercase())?;
    let index = u32::try_from(index).ok()?;
    let columns = LABEL_SHEET.0 / LABEL_CELL.0;
    Some((
        index % columns * LABEL_CELL.0,
        index / columns * LABEL_CELL.1,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_letter_has_its_own_field_apart_from_the_caps() {
        let mut fields: Vec<_> = LETTERS.chars().filter_map(label_cell).collect();
        fields.extend(LABEL_CAPS);
        assert_eq!(fields.len(), LETTERS.len() + 2);
        fields.sort_unstable();
        fields.dedup();
        assert_eq!(fields.len(), LETTERS.len() + 2);
        assert_eq!(label_cell('a'), label_cell('A'));
        assert_eq!(label_cell('ä'), None);
        assert!(
            fields
                .iter()
                .all(|&(x, y)| x < LABEL_SHEET.0 && y < LABEL_SHEET.1)
        );
    }
}
