//! Name plates the commander reads from above: one small brush per letter, visible only from the top.

use glam::{DQuat, DVec3};
use omni_map::{Block, LABEL_CAPS, LABEL_CELL, LABEL_MATERIAL, UvAxis, label_cell};

use crate::error::CommandError;

pub(crate) const MAX_LABEL_LETTERS: usize = 24;
/// Width of one letter in HU, readable from the usual height of the commander view.
pub(crate) const LABEL_LETTER_HU: f64 = 20.0;
const PLATE_HEIGHT_HU: f64 = 1.0;
const HIDDEN: &str = "tools/toolsnodraw";

/// Capital letters of `raw` as they appear on the plate, or the first letter that has no picture.
pub(crate) fn label_text(raw: &str) -> Result<String, char> {
    let words = raw.replace('_', " ").to_uppercase();
    let words = words.split_whitespace().collect::<Vec<_>>().join(" ");
    match words.chars().find(|&c| label_cell(c).is_none()) {
        Some(unknown) => Err(unknown),
        None => Ok(words),
    }
}

/// Brushes of a plate around `center`. The upper edge of the letters points to `up_yaw` degrees.
pub(crate) fn label_blocks(
    text: &str,
    center: DVec3,
    up_yaw: f64,
    mut next_id: impl FnMut() -> String,
) -> Result<Vec<Block>, CommandError> {
    let scale = LABEL_LETTER_HU / f64::from(LABEL_CELL.0);
    let half_height = f64::from(LABEL_CELL.1) * scale * 0.5;
    let turn = up_yaw - 90.0;
    let turned = DQuat::from_axis_angle(DVec3::Z, turn.to_radians());
    let (right, down) = (turned * DVec3::X, turned * -DVec3::Y);

    let [open, close] = LABEL_CAPS;
    let mut fields = vec![open];
    fields.extend(text.chars().filter_map(label_cell));
    fields.push(close);
    let start = fields.len() as f64 * LABEL_LETTER_HU * -0.5;

    let mut blocks = Vec::with_capacity(fields.len());
    for (index, (cell_x, cell_y)) in fields.into_iter().enumerate() {
        let left = start + index as f64 * LABEL_LETTER_HU;
        let min = center + DVec3::new(left, -half_height, 0.0);
        let max = center + DVec3::new(left + LABEL_LETTER_HU, half_height, PLATE_HEIGHT_HU);
        let mut block = Block::from_aabb(next_id(), min, max, HIDDEN)?;
        block.rotate_around(center, DVec3::Z, turn)?;
        let corner = center + right * left - down * half_height;
        let axis = |dir: DVec3, cell: u32| {
            UvAxis::new(dir, f64::from(cell) - corner.dot(dir) / scale, scale)
        };
        for face in &mut block.faces {
            if face.plane.normal.z > 0.9 {
                LABEL_MATERIAL.clone_into(&mut face.material);
                face.u_axis = axis(right, cell_x);
                face.v_axis = axis(down, cell_y);
                face.rotation = 0.0;
            }
        }
        block.validate()?;
        blocks.push(block);
    }
    Ok(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_cleaned_and_unknown_letters_are_reported() {
        assert_eq!(label_text(" door_button "), Ok("DOOR BUTTON".to_owned()));
        assert_eq!(label_text("tür"), Err('Ü'));
        assert_eq!(label_text("__"), Ok(String::new()));
    }

    #[test]
    fn every_letter_shows_its_own_field_the_right_way_round() {
        let center = DVec3::new(-7000.0, 300.0, 500.0);
        for up_yaw in [90.0, 225.0] {
            let mut n = 0;
            let blocks = label_blocks("AB", center, up_yaw, || {
                n += 1;
                format!("b{n}")
            })
            .unwrap();
            assert_eq!(blocks.len(), 4);
            let up = DVec3::new(
                f64::to_radians(up_yaw).cos(),
                f64::to_radians(up_yaw).sin(),
                0.0,
            );
            let right = DVec3::new(up.y, -up.x, 0.0);
            let (x, y) = label_cell('B').unwrap();
            let shown: Vec<_> = blocks[2]
                .faces
                .iter()
                .filter(|f| f.material == LABEL_MATERIAL)
                .collect();
            assert_eq!(shown.len(), 1);
            // `B` is the second letter: its upper left corner sits in the middle of the plate.
            let corner = center + up * LABEL_LETTER_HU;
            let far = corner + right * LABEL_LETTER_HU - up * 2.0 * LABEL_LETTER_HU;
            for (point, want) in [(corner, (x, y)), (far, (x + 32, y + 64))] {
                let at = |axis: &UvAxis| point.dot(axis.axis) / axis.scale + axis.offset;
                assert!((at(&shown[0].u_axis) - f64::from(want.0)).abs() < 1e-6);
                assert!((at(&shown[0].v_axis) - f64::from(want.1)).abs() < 1e-6);
            }
        }
    }
}
