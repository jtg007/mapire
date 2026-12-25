//! Connectivity & Empires spawn/objective reachability verifier for parsed `.nav` meshes.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use omni_map::Map;
use serde::{Deserialize, Serialize};

use crate::navmesh::{NavArea, NavMesh};

pub const MAX_SPAWN_TO_NAV_DIST_HU: f64 = 192.0;

/// Location of a named map entity mapped onto its nearest [`NavArea`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NavPointLocation {
    pub name: String,
    pub classname: String,
    pub position: [f64; 3],
    pub area_id: u32,
    pub component: usize,
    pub inside: bool,
    pub distance_hu: f64,
    pub center_distance_hu: f64,
}

/// Directed reachability check between two named map points.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NavPairReachability {
    pub a: String,
    pub b: String,
    pub a_to_b: bool,
    pub b_to_a: bool,
}

impl NavPairReachability {
    pub fn mutually_reachable(&self) -> bool {
        self.a_to_b && self.b_to_a
    }
}

/// Complete connectivity & spawn-proximity verification report for a `.nav` mesh against a [`Map`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NavVerificationReport {
    pub area_count: usize,
    pub component_count: usize,
    pub component_sizes: Vec<usize>,
    pub locations: Vec<NavPointLocation>,
    pub pairs: Vec<NavPairReachability>,
    pub far_points: Vec<String>,
    pub disconnected_pairs: Vec<(String, String)>,
    pub all_mutually_reachable: bool,
    pub warnings: Vec<String>,
}

/// Compute undirected connected components sorted largest-first, then lowest area ID.
pub fn nav_components(nav: &NavMesh, include_ladders: bool) -> Vec<Vec<u32>> {
    let mut parent: BTreeMap<u32, u32> = nav.areas.iter().map(|a| (a.id, a.id)).collect();
    let find = |p: &mut BTreeMap<u32, u32>, mut x: u32| {
        while p.get(&x).copied() != Some(x) {
            let next = p[&x];
            let grand = p.get(&next).copied().unwrap_or(next);
            p.insert(x, grand);
            x = next;
        }
        x
    };
    for area in &nav.areas {
        for target in area_links(area, include_ladders) {
            let (ra, rb) = (find(&mut parent, area.id), find(&mut parent, target));
            if ra != rb {
                parent.insert(ra.max(rb), ra.min(rb));
            }
        }
    }
    let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for area in &nav.areas {
        groups
            .entry(find(&mut parent, area.id))
            .or_default()
            .push(area.id);
    }
    let mut out: Vec<Vec<u32>> = groups.into_values().collect();
    for grp in &mut out {
        grp.sort_unstable();
    }
    out.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));
    out
}

/// Return the set of area IDs reachable from `start_id` following directed nav links.
pub fn nav_reachable_from(nav: &NavMesh, start_id: u32, include_ladders: bool) -> BTreeSet<u32> {
    let adj: BTreeMap<u32, Vec<u32>> = nav
        .areas
        .iter()
        .map(|a| (a.id, area_links(a, include_ladders).collect()))
        .collect();
    let mut seen = BTreeSet::new();
    if !adj.contains_key(&start_id) {
        return seen;
    }
    let mut q = VecDeque::new();
    seen.insert(start_id);
    q.push_back(start_id);
    while let Some(cur) = q.pop_front() {
        if let Some(nexts) = adj.get(&cur) {
            for &nxt in nexts {
                if seen.insert(nxt) {
                    q.push_back(nxt);
                }
            }
        }
    }
    seen
}

/// Verify a parsed [`NavMesh`] against key Empires spawn & objective entities in `map`.
pub fn verify_nav_mesh_for_map(nav: &NavMesh, map: &Map) -> NavVerificationReport {
    if nav.areas.is_empty() {
        return NavVerificationReport {
            warnings: vec!["nav mesh contains 0 areas".to_owned()],
            all_mutually_reachable: false,
            ..NavVerificationReport::default()
        };
    }
    let comps = nav_components(nav, true);
    let mut comp_of: BTreeMap<u32, usize> = BTreeMap::new();
    for (ci, members) in comps.iter().enumerate() {
        for &aid in members {
            comp_of.insert(aid, ci);
        }
    }
    let component_sizes: Vec<usize> = comps.iter().map(Vec::len).collect();
    let (mut locations, mut far_points, mut warnings) = (Vec::new(), Vec::new(), Vec::new());
    if comps.len() > 1 {
        warnings.push(format!(
            "nav mesh has {} disconnected components (sizes: {:?})",
            comps.len(),
            component_sizes
        ));
    }
    for ent in &map.entities {
        if !is_key_nav_entity(&ent.classname) {
            continue;
        }
        let Some(origin) = ent.origin() else {
            continue;
        };
        let pos = [origin.x, origin.y, origin.z];
        let (area_id, inside, dist, cdist) = locate_nearest_area(nav, pos);
        let label = format!("{} ({})", ent.classname, ent.id);
        if dist > MAX_SPAWN_TO_NAV_DIST_HU {
            far_points.push(label.clone());
            warnings.push(format!(
                "{label} is {dist:.1} HU from nearest nav area {area_id} (> {MAX_SPAWN_TO_NAV_DIST_HU:.0} HU)"
            ));
        }
        locations.push(NavPointLocation {
            name: label,
            classname: ent.classname.clone(),
            position: pos,
            area_id,
            component: comp_of.get(&area_id).copied().unwrap_or(0),
            inside,
            distance_hu: dist,
            center_distance_hu: cdist,
        });
    }
    let mut reach_cache: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let (mut pairs, mut disconnected_pairs) = (Vec::new(), Vec::new());
    for i in 0..locations.len() {
        for j in (i + 1)..locations.len() {
            let (a_id, b_id) = (locations[i].area_id, locations[j].area_id);
            let a_to_b = reach_cache
                .entry(a_id)
                .or_insert_with(|| nav_reachable_from(nav, a_id, true))
                .contains(&b_id);
            let b_to_a = reach_cache
                .entry(b_id)
                .or_insert_with(|| nav_reachable_from(nav, b_id, true))
                .contains(&a_id);
            if !(a_to_b && b_to_a) {
                disconnected_pairs.push((locations[i].name.clone(), locations[j].name.clone()));
            }
            pairs.push(NavPairReachability {
                a: locations[i].name.clone(),
                b: locations[j].name.clone(),
                a_to_b,
                b_to_a,
            });
        }
    }
    if !disconnected_pairs.is_empty() {
        warnings.push(format!(
            "{} spawn/objective pair(s) are not mutually reachable on nav mesh",
            disconnected_pairs.len()
        ));
    }
    NavVerificationReport {
        area_count: nav.areas.len(),
        component_count: comps.len(),
        component_sizes,
        locations,
        pairs,
        far_points,
        all_mutually_reachable: disconnected_pairs.is_empty(),
        disconnected_pairs,
        warnings,
    }
}

fn is_key_nav_entity(classname: &str) -> bool {
    let cls = classname.trim().to_ascii_lowercase();
    matches!(
        cls.as_str(),
        "emp_info_player_imp"
            | "emp_info_player_nf"
            | "emp_imp_commander"
            | "emp_nf_commander"
            | "emp_resource_point"
            | "emp_cap_point"
            | "info_player_start"
    ) || (cls.starts_with("emp_building_")
        && (cls.ends_with("_barracks") || cls.ends_with("_refinery")))
}

fn locate_nearest_area(nav: &NavMesh, pos: [f64; 3]) -> (u32, bool, f64, f64) {
    let (x, y, z) = (pos[0], pos[1], pos[2]);
    let containing: Vec<&NavArea> = nav.areas.iter().filter(|a| a.contains_xy(x, y)).collect();
    let (best, inside) = if !containing.is_empty() {
        let b = containing
            .into_iter()
            .min_by(|a, b| {
                (z - a.height_at(x, y))
                    .abs()
                    .total_cmp(&(z - b.height_at(x, y)).abs())
                    .then_with(|| a.id.cmp(&b.id))
            })
            .expect("non-empty containing");
        (b, true)
    } else {
        let b = nav
            .areas
            .iter()
            .min_by(|a, b| {
                rect_dist_sq(a, pos)
                    .total_cmp(&rect_dist_sq(b, pos))
                    .then_with(|| a.id.cmp(&b.id))
            })
            .expect("non-empty areas");
        (b, false)
    };
    let (min_x, min_y, max_x, max_y) = best.bounds_xy();
    let (cx, cy) = (x.clamp(min_x, max_x), y.clamp(min_y, max_y));
    let dz = z - best.height_at(cx, cy);
    let dist = ((x - cx) * (x - cx) + (y - cy) * (y - cy) + dz * dz).sqrt();
    (best.id, inside, dist, dist_sq3(pos, best.center()).sqrt())
}

fn rect_dist_sq(area: &NavArea, pos: [f64; 3]) -> f64 {
    let (min_x, min_y, max_x, max_y) = area.bounds_xy();
    let (cx, cy) = (pos[0].clamp(min_x, max_x), pos[1].clamp(min_y, max_y));
    let (dx, dy, dz) = (pos[0] - cx, pos[1] - cy, pos[2] - area.height_at(cx, cy));
    dx * dx + dy * dy + dz * dz
}

fn dist_sq3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    dx * dx + dy * dy + dz * dz
}

fn area_links(area: &NavArea, include_ladders: bool) -> impl Iterator<Item = u32> + '_ {
    area.connections.iter().copied().chain(
        include_ladders
            .then_some(area.ladder_connections.as_slice())
            .into_iter()
            .flatten()
            .copied(),
    )
}
