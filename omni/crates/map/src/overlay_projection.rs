//! Projects `info_overlay` and `infodecal` entities onto the brush and displacement surfaces
//! they cover, so the 3D view, picking and side binding all use the same polygons.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec2, DVec3};

use crate::disp_water::is_water_material;
use crate::model::{Block, Entity, Map};
use crate::overlay_clip::{
    ClipVertex, bounds_2d, clip_convex, clip_regions, polygon_area, texcoord,
};
use crate::overlay_frame::OverlayFrame;
use crate::symmetry_props::find_key_ci;

/// Source applies a decal to every surface plane within this distance of its origin.
const DECAL_PLANE_DISTANCE_HU: f64 = 4.0;
/// Plane tolerance when an overlay is bound to flush brush faces.
const FLUSH_FACE_DISTANCE_HU: f64 = 1.0;
/// Faces turned further away than this from the overlay normal never receive it.
const MIN_FACING_DOT: f64 = 0.1;
/// Default decal edge length until the real texture size is known.
pub const DEFAULT_DECAL_SIZE_HU: [f64; 2] = [64.0, 64.0];

/// One vertex of a projected overlay polygon.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectedVertex {
    pub position: DVec3,
    pub normal: DVec3,
    pub uv: [f64; 2],
}

/// All convex polygons one overlay or decal covers.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedOverlay {
    pub entity_index: usize,
    pub material: String,
    pub render_order: i32,
    pub polygons: Vec<Vec<ProjectedVertex>>,
}

/// Address of a brush face: `entity_index` is `None` for worldspawn blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct OverlayFaceRef {
    pub entity_index: Option<usize>,
    pub block_index: usize,
    pub face_index: usize,
}

/// Returns `true` for `info_overlay` and `infodecal`.
pub fn is_overlay_or_decal(entity: &Entity) -> bool {
    entity.classname.eq_ignore_ascii_case("info_overlay")
        || entity.classname.eq_ignore_ascii_case("infodecal")
}

/// Material of an `info_overlay` (`material`) or `infodecal` (`texture`).
pub fn overlay_material(entity: &Entity) -> Option<&str> {
    let key = if entity.classname.eq_ignore_ascii_case("info_overlay") {
        "material"
    } else if entity.classname.eq_ignore_ascii_case("infodecal") {
        "texture"
    } else {
        return None;
    };
    let key = find_key_ci(&entity.properties, key)?;
    Some(entity.properties[&key].trim()).filter(|m| !m.is_empty())
}

/// VMF side IDs listed in an `info_overlay`'s `sides` key.
pub fn overlay_side_ids(entity: &Entity) -> Vec<u64> {
    find_key_ci(&entity.properties, "sides")
        .map(|k| {
            entity.properties[&k]
                .split_whitespace()
                .filter_map(|t| t.parse().ok())
                .collect()
        })
        .unwrap_or_default()
}

/// Projects every visible overlay and decal of `map`.
///
/// `decal_size` returns the world size of a decal material (`texture size * $decalscale`).
pub fn project_overlays(
    map: &Map,
    hidden_ids: &BTreeSet<String>,
    decal_size: &dyn Fn(&str) -> [f64; 2],
) -> Vec<ProjectedOverlay> {
    let mut wanted: BTreeSet<u64> = BTreeSet::new();
    let mut frames: Vec<(usize, OverlayFrame, Vec<u64>)> = Vec::new();
    let mut decals: Vec<(usize, DVec3, [f64; 2])> = Vec::new();
    for (index, entity) in map.entities.iter().enumerate() {
        if !is_overlay_or_decal(entity) || hidden_ids.contains(&entity.id) {
            continue;
        }
        let Some(material) = overlay_material(entity) else {
            continue;
        };
        if let Some(frame) = OverlayFrame::from_entity(entity) {
            let sides = overlay_side_ids(entity);
            wanted.extend(sides.iter().copied());
            frames.push((index, frame, sides));
        } else if entity.classname.eq_ignore_ascii_case("infodecal")
            && let Some(origin) = entity.origin()
        {
            decals.push((index, origin, decal_size(material)));
        }
    }
    if frames.is_empty() && decals.is_empty() {
        return Vec::new();
    }

    let mut polygons: BTreeMap<usize, Vec<Vec<ProjectedVertex>>> = BTreeMap::new();
    let mut by_side: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    let mut faces: Vec<SurfaceFace> = Vec::new();
    for (_, block) in visible_blocks(map, hidden_ids) {
        let has_side = !wanted.is_empty()
            && block
                .faces
                .iter()
                .any(|f| f.vmf_side_id.is_some_and(|id| wanted.contains(&id)));
        let near: Vec<&(usize, DVec3, [f64; 2])> = decals
            .iter()
            .filter(|(_, origin, size)| block_near_point(block, *origin, half_diagonal(*size)))
            .collect();
        if !has_side && near.is_empty() {
            continue;
        }
        for face in surface_faces(block) {
            for (index, origin, size) in &near {
                if face_accepts_decal(&face, *origin) {
                    let frame = decal_frame(*origin, face.normal, *size);
                    polygons
                        .entry(*index)
                        .or_default()
                        .extend(project_on_face(&frame, &face));
                }
            }
            let side = block.faces[face.face_index].vmf_side_id;
            if has_side && let Some(id) = side.filter(|id| wanted.contains(id)) {
                by_side.entry(id).or_default().push(faces.len());
                faces.push(face);
            }
        }
    }
    for (index, frame, sides) in &frames {
        let mut seen = BTreeSet::new();
        for face_index in sides.iter().filter_map(|id| by_side.get(id)).flatten() {
            if seen.insert(*face_index) {
                polygons
                    .entry(*index)
                    .or_default()
                    .extend(project_on_face(frame, &faces[*face_index]));
            }
        }
    }

    polygons
        .into_iter()
        .filter(|(_, polys)| !polys.is_empty())
        .filter_map(|(entity_index, polygons)| {
            let entity = &map.entities[entity_index];
            Some(ProjectedOverlay {
                entity_index,
                material: overlay_material(entity)?.to_owned(),
                render_order: find_key_ci(&entity.properties, "RenderOrder")
                    .and_then(|k| entity.properties[&k].trim().parse().ok())
                    .unwrap_or(0),
                polygons,
            })
        })
        .collect()
}

/// Finds every surface an overlay should be bound to: flush brush faces it overlaps plus
/// displacement faces whose terrain passes close to it. Tool and water faces are skipped.
pub fn faces_under_overlay(map: &Map, frame: &OverlayFrame) -> Vec<OverlayFaceRef> {
    let radius = frame.radius().max(1.0);
    let mut found = Vec::new();
    let nothing_hidden = BTreeSet::new();
    for ((entity_index, block_index), block) in visible_blocks(map, &nothing_hidden) {
        if !block_near_point(block, frame.origin, radius) {
            continue;
        }
        for face in surface_faces(block) {
            let material = &block.faces[face.face_index].material;
            if is_tool_material(material) || is_water_material(material) {
                continue;
            }
            let close = if face.is_displacement {
                let reach = radius.max(64.0);
                project_on_face(frame, &face)
                    .iter()
                    .flatten()
                    .any(|v| (v.position - frame.origin).dot(frame.normal).abs() <= reach)
            } else {
                face.normal.dot(frame.normal) > 0.99
                    && (face.points[0] - frame.origin).dot(face.normal).abs()
                        <= FLUSH_FACE_DISTANCE_HU
                    && !project_on_face(frame, &face).is_empty()
            };
            if close {
                found.push(OverlayFaceRef {
                    entity_index,
                    block_index,
                    face_index: face.face_index,
                });
            }
        }
    }
    found
}

type BlockAddress = (Option<usize>, usize);

fn visible_blocks<'a, 'h>(
    map: &'a Map,
    hidden_ids: &'h BTreeSet<String>,
) -> impl Iterator<Item = (BlockAddress, &'a Block)> + use<'a, 'h> {
    let world = map
        .blocks
        .iter()
        .enumerate()
        .map(|(b, block)| ((None, b), block));
    let owned = map
        .entities
        .iter()
        .enumerate()
        .filter(|(_, e)| !hidden_ids.contains(&e.id))
        .flat_map(|(ei, e)| {
            e.blocks
                .iter()
                .enumerate()
                .map(move |(b, block)| ((Some(ei), b), block))
        });
    world
        .chain(owned)
        .filter(|(_, block)| !hidden_ids.contains(&block.id))
}

/// A brush face or displacement ready for clipping. Brush faces are one convex polygon.
struct SurfaceFace {
    face_index: usize,
    normal: DVec3,
    is_displacement: bool,
    points: Vec<DVec3>,
    normals: Vec<DVec3>,
    /// Triangles into `points`; empty for plain brush faces.
    triangles: Vec<[u32; 3]>,
}

fn surface_faces(block: &Block) -> Vec<SurfaceFace> {
    let Ok(reconstructed) = block.reconstruct() else {
        return Vec::new();
    };
    // VBSP drops the plain sides of a block that carries a displacement.
    let has_disp = block.faces.iter().any(|f| f.displacement.is_some());
    let mut out = Vec::with_capacity(reconstructed.faces.len());
    for face in reconstructed.faces {
        let source = &block.faces[face.face_index];
        if !has_disp {
            out.push(SurfaceFace {
                face_index: face.face_index,
                normal: face.normal_out,
                is_displacement: false,
                points: face.vertices,
                normals: Vec::new(),
                triangles: Vec::new(),
            });
            continue;
        }
        let Some(grid) = source.displacement.as_deref() else {
            continue;
        };
        let Some((points, _)) = grid.eval_world_positions(&face.vertices, face.normal_out) else {
            continue;
        };
        let triangles = displacement_triangles(grid.side());
        let mut normals = vec![DVec3::ZERO; points.len()];
        for tri in &triangles {
            let [a, b, c] = tri.map(|i| points[i as usize]);
            let area = (b - a).cross(c - a);
            for i in tri {
                normals[*i as usize] += area;
            }
        }
        for n in &mut normals {
            *n = n.normalize_or(face.normal_out);
        }
        out.push(SurfaceFace {
            face_index: face.face_index,
            normal: face.normal_out,
            is_displacement: true,
            points,
            normals,
            triangles,
        });
    }
    out
}

/// Alternating-diagonal triangulation used by Hammer and VBSP.
fn displacement_triangles(side: usize) -> Vec<[u32; 3]> {
    let mut out = Vec::with_capacity((side - 1) * (side - 1) * 2);
    for r in 0..side - 1 {
        for c in 0..side - 1 {
            let at = |r: usize, c: usize| (r * side + c) as u32;
            let (i00, i10, i01, i11) = (at(r, c), at(r, c + 1), at(r + 1, c), at(r + 1, c + 1));
            if (r + c) & 1 == 0 {
                out.extend([[i00, i10, i11], [i00, i11, i01]]);
            } else {
                out.extend([[i00, i10, i01], [i10, i11, i01]]);
            }
        }
    }
    out
}

fn half_diagonal(size: [f64; 2]) -> f64 {
    DVec2::from_array(size).length() * 0.5
}

/// Conservative test without geometry reconstruction: every point of a convex block has a
/// non-positive distance to all of its planes, so a point within `radius` stays below `radius`.
fn block_near_point(block: &Block, point: DVec3, radius: f64) -> bool {
    let disp_normal = block
        .faces
        .iter()
        .find(|f| f.displacement.is_some())
        .map(|f| f.plane.normal);
    block.faces.iter().all(|face| {
        let len = face.plane.normal.length();
        if len < 1e-9 {
            return false;
        }
        // Terrain may rise far above its base face, and lean sideways a little.
        let margin = match disp_normal {
            Some(n) if face.plane.normal.dot(n).abs() > 0.5 * len => return true,
            Some(_) => radius + 128.0,
            None => radius + DECAL_PLANE_DISTANCE_HU,
        };
        (face.plane.normal.dot(point) - face.plane.distance) / len <= margin
    })
}

fn face_accepts_decal(face: &SurfaceFace, origin: DVec3) -> bool {
    if !face.is_displacement {
        return (face.points[0] - origin).dot(face.normal).abs() <= DECAL_PLANE_DISTANCE_HU;
    }
    face.triangles.iter().any(|tri| {
        let [a, b, c] = tri.map(|i| face.points[i as usize]);
        let n = (b - a).cross(c - a).normalize_or(face.normal);
        (a - origin).dot(n).abs() <= DECAL_PLANE_DISTANCE_HU
            && point_in_triangle(origin, [a, b, c], n)
    })
}

fn point_in_triangle(p: DVec3, tri: [DVec3; 3], n: DVec3) -> bool {
    (0..3).all(|i| {
        let (a, b) = (tri[i], tri[(i + 1) % 3]);
        (b - a).cross(p - a).dot(n) >= -1e-6 * (b - a).length().max(1.0)
    })
}

/// Decal rectangle on a surface: upright on walls, `+X` to the right on floors and ceilings.
fn decal_frame(origin: DVec3, normal: DVec3, size: [f64; 2]) -> OverlayFrame {
    OverlayFrame::on_surface(origin, normal, size, 0.0)
}

fn project_on_face(frame: &OverlayFrame, face: &SurfaceFace) -> Vec<Vec<ProjectedVertex>> {
    if face.normal.dot(frame.normal) < MIN_FACING_DOT {
        return Vec::new();
    }
    let locals: Vec<DVec2> = face.points.iter().map(|p| frame.to_local(*p)).collect();
    let (qmin, qmax) = bounds_2d(&frame.corners);
    let regions = clip_regions(&frame.corners);
    let mut out = Vec::new();
    let mut emit = |indices: &[u32]| {
        let (pmin, pmax) = indices
            .iter()
            .fold((DVec2::INFINITY, DVec2::NEG_INFINITY), |(lo, hi), &i| {
                (lo.min(locals[i as usize]), hi.max(locals[i as usize]))
            });
        if pmin.x > qmax.x || pmax.x < qmin.x || pmin.y > qmax.y || pmax.y < qmin.y {
            return;
        }
        let polygon: Vec<ClipVertex> = indices
            .iter()
            .map(|&i| ClipVertex {
                local: locals[i as usize],
                position: face.points[i as usize],
                normal: face.normals.get(i as usize).copied().unwrap_or(face.normal),
            })
            .collect();
        for region in &regions {
            let clipped = clip_convex(polygon.clone(), region);
            if clipped.len() < 3 || polygon_area(&clipped) < 1e-4 {
                continue;
            }
            out.push(
                clipped
                    .into_iter()
                    .map(|v| ProjectedVertex {
                        position: v.position,
                        normal: v.normal.normalize_or(face.normal),
                        uv: texcoord(frame, region, v.local),
                    })
                    .collect(),
            );
        }
    };
    if face.triangles.is_empty() {
        let all: Vec<u32> = (0..face.points.len() as u32).collect();
        emit(&all);
    } else {
        for tri in &face.triangles {
            emit(tri);
        }
    }
    out
}

fn is_tool_material(material: &str) -> bool {
    let norm = material.replace('\\', "/").to_ascii_lowercase();
    norm.starts_with("tools/")
}
