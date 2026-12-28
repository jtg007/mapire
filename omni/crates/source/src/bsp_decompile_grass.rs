//! Reads the grass and small stones the compiler has strewn over a map.
//!
//! The list that told the compiler what to strew is not part of a compiled map, but every single
//! piece is, so the list can be measured again.

use std::path::Path;

use glam::DVec3;

use crate::bsp_damaged::readable_bsp;
use crate::bsp_pak::read_u32;
use crate::vpk::AssetError;

const LUMP_GAME_LUMP: usize = 35;
const DETAIL_PROPS: u32 = u32::from_be_bytes(*b"dprp");
const RECORD: usize = 52;

/// Shape and picture of one kind of detail.
#[derive(Debug, Clone, PartialEq)]
pub enum BspDetailShape {
    Model(String),
    /// Left, top, right and bottom in units, then the same four of the picture from 0 to 1.
    Sprite([f64; 8]),
}

/// One strewn piece.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BspDetailPiece {
    pub place: DVec3,
    /// Number in [`BspDetails::shapes`].
    pub shape: usize,
    pub scale: f64,
    pub sway: u8,
    pub shape_angle: u8,
    pub shape_size: u8,
    /// 0 stands still, 1 turns to the player, 2 turns around its upright axis only.
    pub orientation: u8,
    /// 0 model, 1 flat, 2 crossed, 3 three-sided.
    pub kind: u8,
}

/// Everything the compiler has strewn over a map.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BspDetails {
    pub shapes: Vec<BspDetailShape>,
    pub pieces: Vec<BspDetailPiece>,
}

/// Reads the strewn details of a map. A map without them gives an empty list.
pub fn read_bsp_details(bsp_path: &Path) -> Result<BspDetails, AssetError> {
    let bytes = std::fs::read(bsp_path)?;
    let (data, _) = readable_bsp(&bytes)?;
    Ok(find_details(&data)
        .and_then(parse_details)
        .unwrap_or_default())
}

fn find_details(data: &[u8]) -> Option<&[u8]> {
    let word = |at: usize| Some(read_u32(data.get(at..at.checked_add(4)?)?, 0));
    let start = word(8 + LUMP_GAME_LUMP * 16)? as usize;
    if word(8 + LUMP_GAME_LUMP * 16 + 4)? < 4 {
        return None;
    }
    let count = word(start)?.min(64) as usize;
    let entry = (0..count)
        .map(|i| start + 4 + i * 16)
        .find(|&at| word(at) == Some(DETAIL_PROPS))?;
    let from = word(entry + 8)? as usize;
    data.get(from..from.checked_add(word(entry + 12)? as usize)?)
}

fn parse_details(raw: &[u8]) -> Option<BspDetails> {
    let list = |at: usize, record: usize| -> Option<(&[u8], usize)> {
        let count = read_u32(raw.get(at..at.checked_add(4)?)?, 0) as usize;
        let end = (at + 4).checked_add(count.checked_mul(record)?)?;
        Some((raw.get(at + 4..end)?, end))
    };
    let (models, end) = list(0, 128)?;
    let (sprites, end) = list(end, 32)?;
    let (pieces, _) = list(end, RECORD)?;
    let number = |b: &[u8], at: usize| f64::from(f32::from_bits(read_u32(b, at)));

    let mut shapes: Vec<BspDetailShape> = models
        .chunks_exact(128)
        .map(|b| {
            let name = b.split(|&c| c == 0).next().unwrap_or(&[]);
            BspDetailShape::Model(String::from_utf8_lossy(name).replace('\\', "/"))
        })
        .collect();
    let model_count = shapes.len();
    shapes.extend(
        sprites
            .chunks_exact(32)
            .map(|b| BspDetailShape::Sprite([0, 4, 8, 12, 16, 20, 24, 28].map(|at| number(b, at)))),
    );
    let pieces = pieces
        .chunks_exact(RECORD)
        .filter_map(|b| {
            let kind = b[44];
            let index = usize::from(u16::from_le_bytes([b[24], b[25]]));
            let shape = if kind == 0 {
                index
            } else {
                index + model_count
            };
            let place = DVec3::from([0, 4, 8].map(|at| number(b, at)));
            // Models have no size of their own, and their field was never filled in.
            let scale = if kind == 0 { 1.0 } else { number(b, 48) };
            (kind <= 3 && shape < shapes.len() && place.is_finite()).then_some(BspDetailPiece {
                place,
                shape,
                scale,
                sway: b[37],
                shape_angle: b[38],
                shape_size: b[39],
                orientation: b[40].min(2),
                kind,
            })
        })
        .collect();
    Some(BspDetails { shapes, pieces })
}
