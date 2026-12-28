//! Measures the grass of a compiled map and writes the list the compiler needs to strew it again.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use glam::{DVec2, DVec3};
use omni_map::Map;
use omni_source::{BspDetailPiece, BspDetailShape, BspDetails};

use crate::assets::AssetCatalog;

/// Pieces stand on the ground; anything farther away belongs to another layer of terrain.
const GROUND_REACH_HU: f64 = 48.0;
const BUCKET_HU: f64 = 512.0;
/// Compilers count in pieces per million square units.
const PER_AREA: f64 = 1_000_000.0;

/// A quarter of a terrain square seen from above.
struct Cell {
    corners: [DVec3; 3],
    blend: [f64; 3],
    /// Area of the flat face the compiler counts with.
    area: f64,
    slope: f64,
    kind: usize,
}

/// What stands on one kind of ground, sorted by shape: the pieces that belong to the first texture
/// and those that belong to the second.
#[derive(Default)]
struct Ground {
    pieces: BTreeMap<usize, Vec<(BspDetailPiece, f64)>>,
    steepest: f64,
}

/// Writes the measured list as `file_name` into `root`. The game's own list has changed over the
/// years, so it does not bring back what the map had. Returns how many pieces the original has, or
/// `None` if no ground of the map grows anything.
pub(crate) fn restore_grass(
    map: &Map,
    details: &BspDetails,
    catalog: &AssetCatalog,
    root: &Path,
    file_name: &str,
) -> std::io::Result<Option<usize>> {
    let library = catalog.materials.read().ok();
    let kind_of = |material: &str| -> Option<String> {
        let mut name = material.to_owned();
        for _ in 0..4 {
            let text = library.as_ref()?.as_ref()?.read_vmt(&name).ok()?;
            if let Some(kind) = value_of(&text, "%detailtype") {
                return Some(kind.to_ascii_lowercase());
            }
            name = value_of(&text, "include")?;
        }
        None
    };
    let (cells, kinds) = terrain_cells(map, kind_of);
    if kinds.is_empty() {
        return Ok(None);
    }
    let grounds = sort_pieces(&cells, kinds.len(), details);
    let mut text = String::from("detail\n{\n");
    for (i, name) in kinds.iter().enumerate() {
        write_kind(&mut text, name, i, &cells, &grounds[i], details);
    }
    text.push_str("}\n");
    std::fs::create_dir_all(root)?;
    std::fs::write(root.join(file_name), text)?;
    Ok(Some(details.pieces.len()))
}

/// The value behind `key` in the text of a material.
pub(crate) fn value_of(text: &str, key: &str) -> Option<String> {
    text.lines().find_map(|line| {
        let line = line.split("//").next()?.trim();
        let mut words = line
            .split(|c: char| c == '"' || c.is_whitespace())
            .filter(|w| !w.is_empty());
        (words.next()?.eq_ignore_ascii_case(key))
            .then(|| words.next().map(str::to_owned))
            .flatten()
    })
}

fn terrain_cells(map: &Map, kind_of: impl Fn(&str) -> Option<String>) -> (Vec<Cell>, Vec<String>) {
    let mut known: BTreeMap<String, Option<usize>> = BTreeMap::new();
    let mut kinds: Vec<String> = Vec::new();
    let mut cells = Vec::new();
    for block in map
        .blocks
        .iter()
        .filter(|b| b.faces.iter().any(|f| f.displacement.is_some()))
    {
        let Ok(shape) = block.reconstruct() else {
            continue;
        };
        for side in &shape.faces {
            let face = &block.faces[side.face_index];
            let Some(grid) = face.displacement.as_deref() else {
                continue;
            };
            let kind = *known.entry(face.material.clone()).or_insert_with(|| {
                let name = kind_of(&face.material)?;
                Some(kinds.iter().position(|k| *k == name).unwrap_or_else(|| {
                    kinds.push(name);
                    kinds.len() - 1
                }))
            });
            let (Some(kind), Some((points, flat))) = (
                kind,
                grid.eval_world_positions(&side.vertices, side.normal_out),
            ) else {
                continue;
            };
            let s = grid.side();
            for row in 0..s - 1 {
                for col in 0..s - 1 {
                    let at = row * s + col;
                    let quad = [at, at + 1, at + s + 1, at + s];
                    for corner in [[0, 1, 2], [0, 2, 3]] {
                        let id = corner.map(|c| quad[c]);
                        let area =
                            |p: &[DVec3]| (p[id[1]] - p[id[0]]).cross(p[id[2]] - p[id[0]]) * 0.5;
                        let up = area(&points);
                        let up = if up.z < 0.0 { -up } else { up };
                        cells.push(Cell {
                            corners: id.map(|i| points[i]),
                            blend: id.map(|i| {
                                let alpha = grid.alphas.get(i).copied().unwrap_or(0.0);
                                f64::from(alpha / 255.0).clamp(0.0, 1.0)
                            }),
                            area: area(&flat).length(),
                            slope: up.angle_between(DVec3::Z).to_degrees(),
                            kind,
                        });
                    }
                }
            }
        }
    }
    (cells, kinds)
}

/// Finds the ground every piece stands on.
fn sort_pieces(cells: &[Cell], kinds: usize, details: &BspDetails) -> Vec<Ground> {
    let bucket = |p: DVec2| {
        (
            (p / BUCKET_HU).floor().x as i64,
            (p / BUCKET_HU).floor().y as i64,
        )
    };
    let mut buckets: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    for (i, cell) in cells.iter().enumerate() {
        let flat = cell.corners.map(|c| c.truncate());
        let lo = bucket(flat[0].min(flat[1]).min(flat[2]));
        let hi = bucket(flat[0].max(flat[1]).max(flat[2]));
        for x in lo.0..=hi.0 {
            for y in lo.1..=hi.1 {
                buckets.entry((x, y)).or_default().push(i);
            }
        }
    }
    let mut grounds: Vec<Ground> = (0..kinds).map(|_| Ground::default()).collect();
    for piece in &details.pieces {
        let near = buckets.get(&bucket(piece.place.truncate()));
        let hit = near.into_iter().flatten().filter_map(|&i| {
            let cell = &cells[i];
            let share = shares(cell.corners.map(|c| c.truncate()), piece.place.truncate())?;
            let ground: f64 = (0..3).map(|k| cell.corners[k].z * share[k]).sum();
            let blend: f64 = (0..3).map(|k| cell.blend[k] * share[k]).sum();
            Some(((ground - piece.place.z).abs(), blend, i))
        });
        let Some((away, blend, i)) = hit.min_by(|a, b| a.0.total_cmp(&b.0)) else {
            continue;
        };
        if away <= GROUND_REACH_HU {
            let ground = &mut grounds[cells[i].kind];
            ground.steepest = ground.steepest.max(cells[i].slope);
            let own = ground.pieces.entry(piece.shape).or_default();
            own.push((*piece, blend));
        }
    }
    grounds
}

/// How much each corner of a triangle counts at `p`, or `None` outside of it.
fn shares(corner: [DVec2; 3], p: DVec2) -> Option<[f64; 3]> {
    let [a, b, c] = corner;
    let whole = (b - a).perp_dot(c - a);
    if whole.abs() < 1e-6 {
        return None;
    }
    let v = (p - a).perp_dot(c - a) / whole;
    let w = (b - a).perp_dot(p - a) / whole;
    let u = 1.0 - v - w;
    [u, v, w].iter().all(|s| *s >= -1e-4).then_some([u, v, w])
}

/// Pieces per million square units on the first and on the second texture. Between the two the
/// compiler mixes both lists by the blend, so two sums over all pieces are enough to split them.
fn densities(pieces: &[(BspDetailPiece, f64)], area: [f64; 3]) -> [f64; 2] {
    let second: f64 = pieces.iter().map(|(_, blend)| blend).sum();
    let first = pieces.len() as f64 - second;
    let [aa, ab, bb] = area;
    let det = aa * bb - ab * ab;
    if det > 1e-6 * (aa + bb) * (aa + bb) {
        let d0 = (first * bb - second * ab) / det;
        let d1 = (second * aa - first * ab) / det;
        if d0 >= 0.0 && d1 >= 0.0 {
            return [d0 * PER_AREA, d1 * PER_AREA];
        }
    }
    let count = pieces.len() as f64 * PER_AREA;
    if first >= second {
        [count / (aa + ab).max(1.0), 0.0]
    } else {
        [0.0, count / (bb + ab).max(1.0)]
    }
}

fn write_kind(
    text: &mut String,
    name: &str,
    kind: usize,
    cells: &[Cell],
    ground: &Ground,
    details: &BspDetails,
) {
    // The steepest ground with anything on it is where the compiler stopped.
    let limit = ground.steepest.ceil().min(90.0);
    let mut area = [0.0f64; 3];
    for cell in cells.iter().filter(|c| c.kind == kind && c.slope <= limit) {
        for corner in cell.blend {
            let part = cell.area / 3.0;
            area[0] += (1.0 - corner) * (1.0 - corner) * part;
            area[1] += (1.0 - corner) * corner * part;
            area[2] += corner * corner * part;
        }
    }
    let rows: Vec<(usize, [f64; 2])> = ground
        .pieces
        .iter()
        .map(|(shape, pieces)| (*shape, densities(pieces, area)))
        .collect();
    let total = [0, 1].map(|side| rows.iter().map(|(_, d)| d[side]).sum::<f64>());
    let density = total[0].max(total[1]);
    let _ = writeln!(text, "\t{name}\n\t{{\n\t\t\"density\" \"{density:.3}\"");
    for side in 0..2 {
        let _ = writeln!(
            text,
            "\t\tGroup{}\n\t\t{{\n\t\t\t\"alpha\" \"{side}\"",
            side + 1
        );
        for (i, (shape, own)) in rows.iter().enumerate() {
            let amount = own[side] / density.max(1e-9);
            if amount > 1e-6 {
                let _ = writeln!(text, "\t\t\tModel{}\n\t\t\t{{", i + 1);
                let pieces = &ground.pieces[shape];
                write_shape(text, &details.shapes[*shape], pieces, amount, limit);
                text.push_str("\t\t\t}\n");
            }
        }
        text.push_str("\t\t}\n");
    }
    text.push_str("\t}\n");
}

fn write_shape(
    text: &mut String,
    shape: &BspDetailShape,
    pieces: &[(BspDetailPiece, f64)],
    amount: f64,
    limit: f64,
) {
    let mut key = |name: &str, value: String| {
        let _ = writeln!(text, "\t\t\t\t\"{name}\" \"{value}\"");
    };
    let sample = pieces[0].0;
    match shape {
        BspDetailShape::Model(path) => key("model", path.clone()),
        BspDetailShape::Sprite([left, top, right, bottom, u0, v0, u1, v1]) => {
            // The size of the picture cancels out, so any one will do.
            const PICTURE: f64 = 1024.0;
            let (x, y) = (u0 * PICTURE - 0.5, v0 * PICTURE - 0.5);
            let (w, h) = (u1 * PICTURE + 0.5 - x, v1 * PICTURE + 0.5 - y);
            key("sprite", format!("{x:.2} {y:.2} {w:.2} {h:.2} {PICTURE}"));
            let (width, height) = ((right - left).max(0.1), (top - bottom).max(0.1));
            let (ox, oy) = (0.0 - left / width, 0.0 - bottom / height);
            key(
                "spritesize",
                format!("{ox:.3} {oy:.3} {width:.2} {height:.2}"),
            );
            // The sizes spread around 1 like a bell curve.
            let usual = pieces.iter().filter(|(p, _)| (0.0..8.0).contains(&p.scale));
            let spread: f64 = usual.map(|(p, _)| (p.scale - 1.0) * (p.scale - 1.0)).sum();
            let spread = (spread / pieces.len() as f64).sqrt();
            key("spriterandomscale", format!("{spread:.3}"));
        }
    }
    key("amount", format!("{amount:.5}"));
    key("detailOrientation", sample.orientation.to_string());
    if sample.kind >= 2 {
        let name = if sample.kind == 2 { "cross" } else { "tri" };
        key("sprite_shape", name.to_owned());
        key("shape_angle", sample.shape_angle.to_string());
        key(
            "shape_size",
            format!("{:.3}", f64::from(sample.shape_size) / 255.0),
        );
    }
    if sample.sway > 0 {
        key("sway", format!("{:.3}", f64::from(sample.sway) / 255.0));
    }
    key("minAngle", limit.to_string());
    key("maxAngle", limit.to_string());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(count: usize, blend: f64) -> Vec<(BspDetailPiece, f64)> {
        let piece = BspDetailPiece {
            place: DVec3::ZERO,
            shape: 0,
            scale: 1.0,
            sway: 0,
            shape_angle: 0,
            shape_size: 0,
            orientation: 2,
            kind: 1,
        };
        vec![(piece, blend); count]
    }

    #[test]
    fn amounts_are_split_between_the_two_textures_of_the_ground() {
        // One million units of each texture, without a transition.
        let mut all = pieces(300, 0.0);
        all.extend(pieces(100, 1.0));
        let [first, second] = densities(&all, [1e6, 0.0, 1e6]);
        assert!((first - 300.0).abs() < 1e-6 && (second - 100.0).abs() < 1e-6);
        // Only one texture on the whole ground.
        let [first, second] = densities(&pieces(50, 0.0), [2e6, 0.0, 0.0]);
        assert!((first - 25.0).abs() < 1e-6 && second == 0.0);
    }

    #[test]
    fn the_list_names_the_kind_and_brings_the_picture_back_exactly() {
        let sprite = [-8.0, 24.0, 8.0, 0.0, 0.125, 0.25, 0.25, 0.5];
        let details = BspDetails {
            shapes: vec![BspDetailShape::Sprite(sprite)],
            pieces: Vec::new(),
        };
        let mut ground = Ground::default();
        ground.pieces.insert(0, pieces(10, 0.0));
        let mut text = String::new();
        write_kind(&mut text, "my_grass", 0, &[], &ground, &details);
        assert!(text.contains("my_grass"), "{text}");
        assert!(
            text.contains("\"sprite\" \"127.50 255.50 129.00 257.00 1024\""),
            "{text}"
        );
        assert!(
            text.contains("\"spritesize\" \"0.500 0.000 16.00 24.00\""),
            "{text}"
        );
        assert_eq!(text.matches('{').count(), text.matches('}').count());
    }

    #[test]
    fn reads_the_kind_of_ground_from_a_material() {
        let text = "patch\n{\n // \"%detailtype\" \"old\"\n \"%detailtype\" \"mvalley\"\n}";
        assert_eq!(value_of(text, "%detailtype").as_deref(), Some("mvalley"));
    }
}
