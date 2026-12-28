//! Makes old, packed and damaged `.bsp` files readable before they are restored.
//!
//! The result is a plain `.bsp` in memory whose parts all lie inside the file, are unpacked and
//! have whole records. What had to be cut or left out is reported.

use std::borrow::Cow;

use crate::bsp_decompile_lumps::{
    LUMP_AREAPORTALS, LUMP_BRUSHES, LUMP_BRUSHSIDES, LUMP_CUBEMAPS, LUMP_DISP_TRIS,
    LUMP_DISP_VERTS, LUMP_DISPINFO, LUMP_EDGES, LUMP_FACES, LUMP_GAME_LUMP, LUMP_LEAFBRUSHES,
    LUMP_LEAFS, LUMP_MODELS, LUMP_NODES, LUMP_OCCLUSION, LUMP_ORIGINALFACES, LUMP_OVERLAYS,
    LUMP_PAKFILE, LUMP_PLANES, LUMP_PORTAL_CORNERS, LUMP_SURFEDGES, LUMP_TEXDATA,
    LUMP_TEXDATA_STRING_DATA, LUMP_TEXDATA_STRING_TABLE, LUMP_TEXINFO, LUMP_VERTEXES, read_i32,
    read_u16, read_u32,
};
use crate::bsp_pak::{BSP_HEADER_SIZE, LUMP_ENTITIES};
use crate::lzma_decode::decode_valve_lzma;
use crate::vpk::AssetError;

const MAX_UNPACKED_PART: usize = 512 * 1024 * 1024;

/// Parts the restoring needs, the bytes of one record and their name for messages.
const PARTS: &[(usize, usize, &str)] = &[
    (LUMP_ENTITIES, 1, "objects"),
    (LUMP_PLANES, 20, "planes"),
    (LUMP_TEXDATA, 32, "texture data"),
    (LUMP_VERTEXES, 12, "corners"),
    (LUMP_NODES, 32, "nodes"),
    (LUMP_TEXINFO, 72, "texture positions"),
    (LUMP_FACES, 56, "faces"),
    (LUMP_LEAFS, 1, "areas"),
    (LUMP_OCCLUSION, 1, "occluders"),
    (LUMP_AREAPORTALS, 12, "area portals"),
    (LUMP_PORTAL_CORNERS, 12, "area portal corners"),
    (LUMP_EDGES, 4, "edges"),
    (LUMP_SURFEDGES, 4, "face edges"),
    (LUMP_MODELS, 48, "moving parts"),
    (LUMP_LEAFBRUSHES, 2, "blocks per area"),
    (LUMP_BRUSHES, 12, "blocks"),
    (LUMP_BRUSHSIDES, 8, "block sides"),
    (LUMP_DISPINFO, 176, "terrain"),
    (LUMP_ORIGINALFACES, 56, "original faces"),
    (LUMP_DISP_VERTS, 20, "terrain heights"),
    (LUMP_GAME_LUMP, 1, "props"),
    (LUMP_PAKFILE, 1, "packed files"),
    (LUMP_CUBEMAPS, 16, "reflections"),
    (LUMP_TEXDATA_STRING_DATA, 1, "texture names"),
    (LUMP_TEXDATA_STRING_TABLE, 4, "texture list"),
    (LUMP_OVERLAYS, 352, "overlays"),
    (LUMP_DISP_TRIS, 2, "terrain triangles"),
];

/// Checks that `data` is a map this program can restore and says in plain words if it is not.
fn check_kind(data: &[u8]) -> Result<(), AssetError> {
    let refuse = |why: &str| Err(AssetError::InvalidFormat(why.to_owned()));
    if data.starts_with(b"BZh") || data.starts_with(b"PK\x03\x04") || data.starts_with(b"Rar!") {
        return refuse("this file is an archive; unpack it first and choose the .bsp inside");
    }
    if !data.starts_with(b"VBSP") {
        return refuse("this is not a map of a Source game");
    }
    if data.len() < BSP_HEADER_SIZE {
        return refuse("the file is cut off right at the start, nothing can be restored");
    }
    match read_i32(data, 4) {
        19..=21 => Ok(()),
        v if v < 19 => refuse("this map is from a test version of Half-Life 2 and cannot be read"),
        _ => refuse("this map is from a newer Source game and cannot be read"),
    }
}

/// Left 4 Dead 2 writes the version of a part before its place, all other games after it.
fn usual_order(data: &[u8]) -> Cow<'_, [u8]> {
    let mut out = Cow::Borrowed(data);
    if read_i32(data, 4) != 21 {
        return out;
    }
    let starts_with_objects = |place: usize| {
        let (offset, length) = (read_u32(data, place) as usize, read_u32(data, place + 4));
        let text = data.get(offset..).unwrap_or(&[]).trim_ascii_start();
        offset >= BSP_HEADER_SIZE
            && length > 0
            && (text.starts_with(b"{") || text.starts_with(b"LZMA"))
    };
    if !starts_with_objects(8) && starts_with_objects(12) {
        let all = out.to_mut();
        for index in 0..64 {
            all[8 + index * 16..20 + index * 16].rotate_left(4);
        }
    }
    out
}

/// Returns `data` with every part readable, and notes about what is lost.
pub(crate) fn readable_bsp(data: &[u8]) -> Result<(Cow<'_, [u8]>, Vec<String>), AssetError> {
    check_kind(data)?;
    let mut out = usual_order(data);
    let ordered = out.clone();
    let data = &ordered[..];
    let mut notes = Vec::new();
    for &(index, record, name) in PARTS {
        let at = 8 + index * 16;
        let (offset, length) = (read_u32(data, at) as usize, read_u32(data, at + 4) as usize);
        let end = offset.saturating_add(length).min(data.len());
        let part = data.get(offset..end).unwrap_or(&[]);
        let mut wanted = length;
        let mut unpacked = None;
        if part.starts_with(b"LZMA") {
            unpacked = decode_valve_lzma(part, MAX_UNPACKED_PART);
            wanted = unpacked.as_ref().map_or(0, Vec::len);
            if unpacked.is_none() {
                notes.push(format!(
                    "The packed part \"{name}\" is damaged and left out."
                ));
            }
        }
        let usable = unpacked.as_ref().map_or(part.len(), Vec::len).min(wanted);
        let whole = usable - usable % record;
        if unpacked.is_none() && whole == length {
            continue;
        }
        if whole < wanted {
            notes.push(format!(
                "The file is damaged: {whole} of {wanted} bytes of \"{name}\" are left."
            ));
        }
        let start = match unpacked {
            Some(bytes) => {
                let all = out.to_mut();
                all.resize(all.len().next_multiple_of(4), 0);
                let start = all.len();
                all.extend_from_slice(&bytes);
                start
            }
            None if whole == 0 => 0,
            None => offset,
        };
        let all = out.to_mut();
        all[at..at + 4].copy_from_slice(&(start as u32).to_le_bytes());
        all[at + 4..at + 8].copy_from_slice(&(whole as u32).to_le_bytes());
        all[at + 12..at + 16].fill(0);
    }
    drop_other_parts(&mut out);
    unpack_props(&mut out, &mut notes);
    Ok((out, notes))
}

/// Empties parts outside of the file that restoring does not need, such as light and visibility.
fn drop_other_parts(out: &mut Cow<'_, [u8]>) {
    for index in 0..64 {
        let at = 8 + index * 16;
        let end = (read_u32(out, at) as usize).saturating_add(read_u32(out, at + 4) as usize);
        if end > out.len() {
            out.to_mut()[at..at + 8].fill(0);
        }
    }
}

/// The list of props is a part inside of a part and has its own packing.
fn unpack_props(out: &mut Cow<'_, [u8]>, notes: &mut Vec<String>) {
    let at = 8 + LUMP_GAME_LUMP * 16;
    let (offset, length) = (read_u32(out, at) as usize, read_u32(out, at + 4) as usize);
    if length < 4 {
        return;
    }
    let count = usize::try_from(read_i32(out, offset)).unwrap_or(0);
    for i in 0..count.min((length - 4) / 16) {
        let entry = offset + 4 + i * 16;
        let start = read_u32(out, entry + 8) as usize;
        let is_packed = read_u16(out, entry + 4) & 1 != 0;
        if !is_packed {
            continue;
        }
        let part = out.get(start..).unwrap_or(&[]);
        let Some(bytes) = decode_valve_lzma(part, MAX_UNPACKED_PART) else {
            notes.push("A packed list of props is damaged and left out.".to_owned());
            continue;
        };
        let all = out.to_mut();
        let new_start = all.len().next_multiple_of(4);
        all.resize(new_start, 0);
        all.extend_from_slice(&bytes);
        all[entry + 4..entry + 6].fill(0);
        all[entry + 8..entry + 12].copy_from_slice(&(new_start as u32).to_le_bytes());
        all[entry + 12..entry + 16].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
    }
}
