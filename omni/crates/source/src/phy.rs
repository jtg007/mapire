//! Read-only Source VPhysics IVP `.phy` convex collision hull parser (`source/phy_read.py` port).
//! Converts IVP meters `(ix, iy, iz)` to Source Z-up HU `(ix / 0.0254, iz / 0.0254, -iy / 0.0254)`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

const IVP_METERS_TO_HU_DIV: f64 = 0.0254;
const MAX_LEDGETREE_NODES: usize = 200_000;

/// Errors returned while decoding a Source IVP `.phy` binary payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PhyParseError {
    TruncatedHeader,
    InvalidHeaderSize(i32),
    TruncatedSolidHeader,
    InvalidSolidSize(i32),
    UnsupportedMagic([u8; 4], [u8; 4]),
    LedgetreeCycle,
    OutOfBoundsLedgetreeNode(i64),
    OutOfBoundsLedge(i64),
    TruncatedTriangleTable,
    OutOfBoundsVertex(i64),
    NonFiniteCoordinate,
    LimitExceeded(&'static str),
}

impl fmt::Display for PhyParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader => f.write_str("truncated .phy header"),
            Self::InvalidHeaderSize(s) => write!(f, "invalid .phy header size: {s}"),
            Self::TruncatedSolidHeader => f.write_str("truncated .phy compact surface header"),
            Self::InvalidSolidSize(s) => write!(f, "invalid .phy solid size: {s}"),
            Self::UnsupportedMagic(v, i) => write!(f, "unsupported .phy magic: {v:?}/{i:?}"),
            Self::LedgetreeCycle => f.write_str("cycle detected in .phy ledgetree"),
            Self::OutOfBoundsLedgetreeNode(o) => write!(f, "out-of-bounds ledgetree node: {o}"),
            Self::OutOfBoundsLedge(o) => write!(f, "out-of-bounds compact ledge: {o}"),
            Self::TruncatedTriangleTable => f.write_str("truncated .phy triangle table"),
            Self::OutOfBoundsVertex(o) => write!(f, "out-of-bounds vertex offset: {o}"),
            Self::NonFiniteCoordinate => f.write_str("non-finite vertex coordinate in .phy"),
            Self::LimitExceeded(k) => write!(f, ".phy safety limit exceeded: {k}"),
        }
    }
}

impl std::error::Error for PhyParseError {}

/// Single decoded IVP convex collision hull in Source Z-up HU.
#[derive(Debug, Clone, PartialEq)]
pub struct RawPhyHull {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// Complete read-only decoded collision model from one Source `.phy` file.
#[derive(Debug, Clone, PartialEq)]
pub struct RawPhyModel {
    pub hulls: Vec<RawPhyHull>,
    pub surfaceprop: String,
    pub concave: bool,
}

/// Parse IVP convex collision hulls from raw Source `.phy` bytes.
/// Returns `Ok(None)` when `solid_count <= 0` or no non-empty triangle ledges exist.
pub fn parse_phy_bytes(bytes: &[u8]) -> Result<Option<RawPhyModel>, PhyParseError> {
    if bytes.len() < 16 {
        return Err(PhyParseError::TruncatedHeader);
    }
    let hdr_size = read_i32_le(bytes, 0);
    let solid_count = read_i32_le(bytes, 8);
    if hdr_size < 16 || (hdr_size as usize) > bytes.len() {
        return Err(PhyParseError::InvalidHeaderSize(hdr_size));
    }
    if solid_count <= 0 {
        return Ok(None);
    }

    let (mut cur, mut hulls, mut total_ledges) = (hdr_size as usize, Vec::new(), 0usize);
    for _ in 0..solid_count {
        if cur.checked_add(36).is_none_or(|e| e > bytes.len()) {
            return Err(PhyParseError::TruncatedSolidHeader);
        }
        let solid_size = read_i32_le(bytes, cur);
        if solid_size < 80 {
            return Err(PhyParseError::InvalidSolidSize(solid_size));
        }
        let solid_end = cur
            .checked_add(4)
            .and_then(|p| p.checked_add(solid_size as usize))
            .filter(|&e| e <= bytes.len())
            .ok_or(PhyParseError::InvalidSolidSize(solid_size))?;
        let cs_off = cur + 32;
        let (vphy, ivps) = (magic4(bytes, cur + 4), magic4(bytes, cs_off + 44));
        if &vphy != b"VPHY" || &ivps != b"IVPS" {
            return Err(PhyParseError::UnsupportedMagic(vphy, ivps));
        }
        let root_off = cs_off as i64 + i64::from(read_i32_le(bytes, cs_off + 32));
        for l_off_i in collect_ledges(bytes, cs_off, solid_end, root_off)? {
            if let Some(hull) = parse_ledge_hull(bytes, cs_off, solid_end, l_off_i)? {
                hulls.push(hull);
                total_ledges += 1;
            }
        }
        cur = solid_end;
    }
    if total_ledges == 0 || hulls.is_empty() {
        return Ok(None);
    }
    let surfaceprop = extract_surfaceprop(&bytes[cur..]).unwrap_or_else(|| "default".to_owned());
    Ok(Some(RawPhyModel {
        hulls,
        surfaceprop,
        concave: total_ledges > 1 || solid_count > 1,
    }))
}

fn collect_ledges(
    bytes: &[u8],
    cs_off: usize,
    solid_end: usize,
    root_off: i64,
) -> Result<Vec<i64>, PhyParseError> {
    let (mut ledges, mut visited, mut seen_ledges, mut stack) =
        (Vec::new(), BTreeSet::new(), BTreeSet::new(), vec![root_off]);
    while let Some(node_off_i) = stack.pop() {
        let node_off = checked_range(node_off_i, cs_off, 28, solid_end)
            .ok_or(PhyParseError::OutOfBoundsLedgetreeNode(node_off_i))?;
        if !visited.insert(node_off) {
            return Err(PhyParseError::LedgetreeCycle);
        }
        if visited.len() > MAX_LEDGETREE_NODES {
            return Err(PhyParseError::LimitExceeded("ledgetree nodes"));
        }
        let off_right = read_i32_le(bytes, node_off);
        let off_compact_ledge = read_i32_le(bytes, node_off + 4);
        if off_right == 0 {
            let ledge_off = node_off as i64 + i64::from(off_compact_ledge);
            let ledge_addr = checked_range(ledge_off, cs_off, 16, solid_end)
                .ok_or(PhyParseError::OutOfBoundsLedge(ledge_off))?;
            if seen_ledges.insert(ledge_addr) {
                ledges.push(ledge_off);
            }
        } else {
            stack.push(node_off as i64 + i64::from(off_right));
            stack.push(node_off as i64 + 28);
        }
    }
    Ok(ledges)
}

fn parse_ledge_hull(
    bytes: &[u8],
    cs_off: usize,
    solid_end: usize,
    l_off_i: i64,
) -> Result<Option<RawPhyHull>, PhyParseError> {
    let l_off = checked_range(l_off_i, cs_off, 16, solid_end)
        .ok_or(PhyParseError::OutOfBoundsLedge(l_off_i))?;
    let c_pt_off = read_i32_le(bytes, l_off);
    let n_tris = usize::from(read_u16_le(bytes, l_off + 12));
    if n_tris == 0 {
        return Ok(None);
    }
    let pts_base = l_off as i64 + i64::from(c_pt_off);
    let tri_base = l_off + 16;
    if tri_base
        .checked_add(n_tris.saturating_mul(16))
        .is_none_or(|e| e > solid_end)
    {
        return Err(PhyParseError::TruncatedTriangleTable);
    }

    let mut raw_tris = Vec::with_capacity(n_tris);
    let mut used_verts = BTreeSet::new();
    for ti in 0..n_tris {
        let toff = tri_base + ti * 16;
        let tri = [
            read_u16_le(bytes, toff + 4),
            read_u16_le(bytes, toff + 8),
            read_u16_le(bytes, toff + 12),
        ];
        used_verts.extend(tri);
        raw_tris.push(tri);
    }

    let mut remap = BTreeMap::new();
    let mut vertices = Vec::with_capacity(used_verts.len());
    for (local_idx, vi) in used_verts.into_iter().enumerate() {
        let v_off_i = pts_base + i64::from(vi) * 16;
        let vo = checked_range(v_off_i, cs_off, 12, solid_end)
            .ok_or(PhyParseError::OutOfBoundsVertex(v_off_i))?;
        let (ix, iy, iz) = (
            read_f32_le(bytes, vo),
            read_f32_le(bytes, vo + 4),
            read_f32_le(bytes, vo + 8),
        );
        let hu = [
            (f64::from(ix) / IVP_METERS_TO_HU_DIV) as f32,
            (f64::from(iz) / IVP_METERS_TO_HU_DIV) as f32,
            (-f64::from(iy) / IVP_METERS_TO_HU_DIV) as f32,
        ];
        if ![ix, iy, iz, hu[0], hu[1], hu[2]]
            .into_iter()
            .all(f32::is_finite)
        {
            return Err(PhyParseError::NonFiniteCoordinate);
        }
        vertices.push(hu);
        remap.insert(vi, local_idx as u32);
    }
    let triangles = raw_tris
        .into_iter()
        .map(|[a, b, c]| [remap[&a], remap[&b], remap[&c]])
        .collect();
    Ok(Some(RawPhyHull {
        vertices,
        triangles,
    }))
}

/// Scans the trailing KeyValues text section for `"surfaceprop" "<name>"` (case-insensitive).
fn extract_surfaceprop(tail: &[u8]) -> Option<String> {
    const KEY: &[u8] = b"\"surfaceprop\"";
    for i in 0..=tail.len().checked_sub(KEY.len() + 3)? {
        if !tail[i..i + KEY.len()].eq_ignore_ascii_case(KEY) {
            continue;
        }
        let rest = &tail[i + KEY.len()..];
        let trimmed_ws = rest.trim_ascii_start();
        if trimmed_ws.len() == rest.len() || !trimmed_ws.starts_with(b"\"") {
            continue;
        }
        let after_q = &trimmed_ws[1..];
        let end = after_q.iter().position(|&b| b == b'"')?;
        let val: String = after_q[..end].iter().map(|&b| b as char).collect();
        if !val.trim().is_empty() {
            return Some(val.trim().to_owned());
        }
    }
    None
}

#[inline]
fn checked_range(off: i64, min: usize, len: usize, max: usize) -> Option<usize> {
    let o = usize::try_from(off).ok()?;
    (o >= min && o.checked_add(len).is_some_and(|e| e <= max)).then_some(o)
}
#[inline]
fn magic4(d: &[u8], off: usize) -> [u8; 4] {
    [d[off], d[off + 1], d[off + 2], d[off + 3]]
}
#[inline]
fn read_i32_le(d: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(magic4(d, off))
}
#[inline]
fn read_u16_le(d: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([d[off], d[off + 1]])
}
#[inline]
fn read_f32_le(d: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(magic4(d, off))
}
