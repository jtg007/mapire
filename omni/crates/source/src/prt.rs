//! Pure-Rust Source Engine `.prt` portal file parser (`PRT1` and `PRT2`, Paket 4.2b).

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::vpk::AssetError;

/// One convex portal polygon connecting two VIS leaves/clusters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortalPolygon {
    pub leaf_a: u32,
    pub leaf_b: u32,
    pub vertices: Vec<[f64; 3]>,
}

/// Parsed `.prt` portal visibility file produced by VBSP.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PortalFile {
    pub format: String,
    pub num_leafs: usize,
    pub num_portals: usize,
    pub portals: Vec<PortalPolygon>,
}

impl PortalFile {
    /// Returns deduplicated portal wireframe edges capped at `max_edges` for GPU/2D preview.
    pub fn wireframe_edges(&self, max_edges: usize) -> Vec<([f64; 3], [f64; 3])> {
        if max_edges == 0 {
            return Vec::new();
        }
        let mut seen: BTreeSet<([i64; 3], [i64; 3])> = BTreeSet::new();
        let mut edges = Vec::with_capacity(max_edges.min(self.portals.len().saturating_mul(4)));

        for portal in &self.portals {
            let n = portal.vertices.len();
            if n < 2 {
                continue;
            }
            for i in 0..n {
                let a = portal.vertices[i];
                let b = portal.vertices[(i + 1) % n];
                let qa = quantize_vertex(a);
                let qb = quantize_vertex(b);
                if qa == qb {
                    continue;
                }
                let key = if qa <= qb { (qa, qb) } else { (qb, qa) };
                if seen.insert(key) {
                    edges.push((a, b));
                    if edges.len() >= max_edges {
                        return edges;
                    }
                }
            }
        }
        edges
    }
}

/// Loads and parses a `.prt` portal file from disk.
pub fn load_prt_file(path: &Path) -> Result<PortalFile, AssetError> {
    let bytes = fs::read(path)?;
    let text = String::from_utf8_lossy(&bytes);
    parse_prt_str(&text)
}

/// Parses a Source Engine `PRT1` or `PRT2` portal file from UTF-8 text.
///
/// Formats:
/// - `PRT1`: header line `PRT1`, `<num_clusters>`, `<num_portals>`, then portal lines
///   `<num_verts> <leaf_a> <leaf_b> (x y z) ...`.
/// - `PRT2`: header line `PRT2`, `<num_leafs>`, `<num_clusters>`, `<num_portals>`, then portal
///   lines `<num_verts> <leaf_a> <leaf_b> (x y z) ...` (trailing cluster-to-leaf lines ignored).
pub fn parse_prt_str(src: &str) -> Result<PortalFile, AssetError> {
    let mut lines = src.lines().map(str::trim).filter(|line| !line.is_empty());

    let format = lines
        .next()
        .ok_or_else(|| AssetError::InvalidFormat("empty .prt portal file".to_owned()))?;
    if format != "PRT1" && format != "PRT2" {
        return Err(AssetError::InvalidFormat(format!(
            "unsupported .prt header `{format}` (expected `PRT1` or `PRT2`)"
        )));
    }

    let first_count = parse_header_usize(&mut lines, "num_leafs/num_clusters")?;
    let num_portals = if format == "PRT2" {
        let _num_clusters = parse_header_usize(&mut lines, "num_clusters")?;
        parse_header_usize(&mut lines, "num_portals")?
    } else {
        parse_header_usize(&mut lines, "num_portals")?
    };

    let mut portals = Vec::with_capacity(num_portals.min(65_536));
    for portal_idx in 0..num_portals {
        let line = lines.next().ok_or_else(|| {
            AssetError::InvalidFormat(format!(
                "truncated .prt file: expected {num_portals} portals, ended at {portal_idx}"
            ))
        })?;
        portals.push(parse_portal_line(line, portal_idx)?);
    }

    Ok(PortalFile {
        format: format.to_owned(),
        num_leafs: first_count,
        num_portals,
        portals,
    })
}

fn parse_header_usize<'a>(
    lines: &mut impl Iterator<Item = &'a str>,
    label: &str,
) -> Result<usize, AssetError> {
    let line = lines
        .next()
        .ok_or_else(|| AssetError::InvalidFormat(format!("missing `.prt` {label} header line")))?;
    let token = line.split_whitespace().next().unwrap_or("");
    token
        .parse::<usize>()
        .map_err(|_| AssetError::InvalidFormat(format!("invalid `.prt` {label} value `{line}`")))
}

fn parse_portal_line(line: &str, portal_idx: usize) -> Result<PortalPolygon, AssetError> {
    let paren_start = line.find('(').ok_or_else(|| {
        AssetError::InvalidFormat(format!(
            "portal {portal_idx} missing vertex coordinates: `{line}`"
        ))
    })?;
    let prefix = line[..paren_start].trim();
    let mut head = prefix.split_whitespace();
    let num_verts: usize = head.next().and_then(|t| t.parse().ok()).ok_or_else(|| {
        AssetError::InvalidFormat(format!(
            "portal {portal_idx} invalid vertex count in `{line}`"
        ))
    })?;
    let leaf_a: u32 = head.next().and_then(|t| t.parse().ok()).ok_or_else(|| {
        AssetError::InvalidFormat(format!("portal {portal_idx} invalid leaf_a in `{line}`"))
    })?;
    let leaf_b: u32 = head.next().and_then(|t| t.parse().ok()).ok_or_else(|| {
        AssetError::InvalidFormat(format!("portal {portal_idx} invalid leaf_b in `{line}`"))
    })?;

    let mut vertices = Vec::with_capacity(num_verts);
    let mut rest = &line[paren_start..];
    while let Some(open) = rest.find('(') {
        let after_open = &rest[open + 1..];
        let close = after_open.find(')').ok_or_else(|| {
            AssetError::InvalidFormat(format!(
                "portal {portal_idx} unclosed vertex tuple in `{line}`"
            ))
        })?;
        let tuple = &after_open[..close];
        let mut coords = tuple.split_whitespace();
        let x: f64 = coords
            .next()
            .and_then(|t| t.parse().ok())
            .filter(|v: &f64| v.is_finite())
            .ok_or_else(|| {
                AssetError::InvalidFormat(format!(
                    "portal {portal_idx} invalid vertex x in `({tuple})`"
                ))
            })?;
        let y: f64 = coords
            .next()
            .and_then(|t| t.parse().ok())
            .filter(|v: &f64| v.is_finite())
            .ok_or_else(|| {
                AssetError::InvalidFormat(format!(
                    "portal {portal_idx} invalid vertex y in `({tuple})`"
                ))
            })?;
        let z: f64 = coords
            .next()
            .and_then(|t| t.parse().ok())
            .filter(|v: &f64| v.is_finite())
            .ok_or_else(|| {
                AssetError::InvalidFormat(format!(
                    "portal {portal_idx} invalid vertex z in `({tuple})`"
                ))
            })?;
        vertices.push([x, y, z]);
        rest = &after_open[close + 1..];
    }

    if vertices.len() != num_verts {
        return Err(AssetError::InvalidFormat(format!(
            "portal {portal_idx} declared {num_verts} vertices, found {}",
            vertices.len()
        )));
    }

    Ok(PortalPolygon {
        leaf_a,
        leaf_b,
        vertices,
    })
}

#[inline]
fn quantize_vertex(v: [f64; 3]) -> [i64; 3] {
    [
        (v[0] * 16.0).round() as i64,
        (v[1] * 16.0).round() as i64,
        (v[2] * 16.0).round() as i64,
    ]
}
