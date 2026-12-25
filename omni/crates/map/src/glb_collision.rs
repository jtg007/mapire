//! Pure-Rust deterministic 3-way `.glb` VPhysics collision validator (`f64`).
//!
//! Enforces zero silent shrinkwrap for explicit `UCX_*`/`COL_*` hulls (`1..=32` hulls,
//! watertight closed manifold, consistent outward winding, convexity `<= 0.25 HU`,
//! volume `>= 64 HU^3`), provides deterministic 3D incremental convex-hull generation
//! for `AutoConvex` with hollow-opening / void-ratio warnings (`visual_vol / hull_vol < 0.70`),
//! and emits zero `.phy` hulls for `Nonsolid` / `ClipBrushes`.
//! Zero filesystem access, zero `unsafe`, zero raw stdlib float trig.

use std::collections::BTreeMap;
use std::fmt;

use glam::DVec3;
use serde::{Deserialize, Serialize};

use crate::glb_collision_hull::{
    analyze_concavity, build_convex_hull_3d, mesh_bounds, quantize_pt, signed_volume,
};

pub const MAX_CONVEX_HULLS: usize = 32;
pub const MIN_HULL_VOLUME_HU3: f64 = 64.0;
pub const CONVEXITY_TOL_HU: f64 = 0.25;
pub const AUTO_CONVEX_RATIO_WARN: f64 = 0.70;
const MIN_TRI_AREA_HU2: f64 = 1e-4;

const COLLISION_PREFIXES: &[&str] = &["ucx_", "col_", "ubx_", "usp_", "ucp_"];
const VIS_PREFIXES: &[&str] = &["vis_", "visblocker_", "vis_blocker_"];
const ZONE_PREFIX_MAP: &[(&str, &str)] = &[
    ("playerclip_", "player_clip"),
    ("player_clip_", "player_clip"),
    ("clip_", "clip"),
    ("blockbullets_", "block_bullets"),
    ("block_bullets_", "block_bullets"),
    ("comm_restrict_", "comm_restrict"),
    ("nobuild_", "comm_restrict"),
    ("no_build_", "comm_restrict"),
    ("eng_restrict_", "eng_restrict"),
    ("mine_restrict_", "mine_restrict"),
    ("infantry_restrict_", "infantry_restrict"),
    ("trigger_hurt_", "trigger_hurt"),
    ("nav_avoid_", "nav_avoid"),
    ("nav_prefer_", "nav_prefer"),
    ("nav_blocker_", "nav_blocker"),
    ("zone_", "comm_restrict"),
];

pub const ERR_CONCAVE_HULL: &str = "GLB_COLLISION_CONCAVE_HULL";
pub const ERR_OPEN_HULL: &str = "GLB_COLLISION_OPEN_HULL";
pub const ERR_MIXED_WINDING: &str = "GLB_COLLISION_MIXED_WINDING";
pub const ERR_DEGENERATE_HULL: &str = "GLB_COLLISION_DEGENERATE_HULL";
pub const ERR_HULL_LIMIT: &str = "GLB_COLLISION_HULL_LIMIT_EXCEEDED";
pub const ERR_MISSING_EXPLICIT: &str = "GLB_COLLISION_MISSING_EXPLICIT_HULLS";
pub const WARN_AUTO_CONVEX_CONCAVE: &str = "GLB_AUTO_CONVEX_CONCAVE_WARNING";

/// Requested 3-way `.glb` collision validation strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlbCollisionMode {
    Auto,
    ExplicitHulls,
    AutoConvex,
    Nonsolid,
    ClipBrushes,
}

/// Semantic role inferred from a glTF node / mesh name prefix.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlbNodeRole {
    Visual,
    Collision,
    VisBlocker,
    Zone(String),
}

/// Classifies a glTF node name by prefix convention (`UCX_*`, `VIS_*`, `PLAYERCLIP_*`, etc.).
pub fn classify_glb_node_name(name: &str) -> GlbNodeRole {
    let low = name.trim().to_ascii_lowercase();
    if COLLISION_PREFIXES.iter().any(|p| low.starts_with(p)) {
        return GlbNodeRole::Collision;
    }
    if VIS_PREFIXES.iter().any(|p| low.starts_with(p)) {
        return GlbNodeRole::VisBlocker;
    }
    for &(pref, zone_type) in ZONE_PREFIX_MAP {
        if let Some(rem) = low.strip_prefix(pref) {
            if pref == "zone_" {
                for &(sub_pref, sub_zt) in ZONE_PREFIX_MAP {
                    if sub_pref != "zone_" && rem.starts_with(sub_pref.trim_end_matches('_')) {
                        return GlbNodeRole::Zone(sub_zt.to_owned());
                    }
                }
            }
            return GlbNodeRole::Zone(zone_type.to_owned());
        }
    }
    GlbNodeRole::Visual
}

/// Input mesh for one explicit `UCX_*` / `COL_*` collision node in Source Z-up HU.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExplicitHullMesh {
    pub node_name: String,
    pub vertices_hu: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// Structured per-node diagnostic for a failed or warned collision hull.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlbCollisionIssue {
    pub code: String,
    pub node_name: String,
    pub reason: String,
    pub hull_index: i32,
    pub max_concavity_hu: f64,
    pub open_boundary_edges: usize,
    pub vertex_count: usize,
    pub triangle_count: usize,
}

/// Structured error returned when explicit or auto-convex collision validation fails.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlbCollisionError {
    pub code: String,
    pub message: String,
    pub issues: Vec<GlbCollisionIssue>,
}

impl fmt::Display for GlbCollisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for GlbCollisionError {}

/// Heuristic concavity and hollow-opening analysis for `AutoConvex` visual meshes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConcavityHeuristic {
    pub is_strongly_concave: bool,
    pub has_hollow_opening: bool,
    pub visual_volume_hu3: f64,
    pub convex_hull_volume_hu3: f64,
    pub void_ratio: f64,
    pub reason: String,
}

/// Validated closed outward-wound convex hull ready for `.phy` compilation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValidatedCollisionHull {
    pub node_name: String,
    pub vertices_hu: Vec<[f64; 3]>,
    pub triangles: Vec<[u32; 3]>,
    pub bounds_min: [f64; 3],
    pub bounds_max: [f64; 3],
    pub volume_hu3: f64,
}

/// Result returned by [`validate_glb_collision`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlbCollisionValidationResult {
    pub requested_mode: GlbCollisionMode,
    pub resolved_mode: String,
    pub solid_count: usize,
    pub auto_generated: bool,
    pub concave: bool,
    pub hulls: Vec<ValidatedCollisionHull>,
    pub warnings: Vec<GlbCollisionIssue>,
    pub concavity: Option<ConcavityHeuristic>,
}

/// Validates collision geometry according to the 3-way `.glb` contract (zero silent shrinkwrap).
pub fn validate_glb_collision(
    visual_vertices_hu: &[[f64; 3]],
    visual_triangles: &[[u32; 3]],
    explicit_hulls: &[ExplicitHullMesh],
    mode: GlbCollisionMode,
) -> Result<GlbCollisionValidationResult, GlbCollisionError> {
    if matches!(
        mode,
        GlbCollisionMode::Nonsolid | GlbCollisionMode::ClipBrushes
    ) {
        return Ok(GlbCollisionValidationResult {
            requested_mode: mode,
            resolved_mode: "nonsolid".to_owned(),
            solid_count: 0,
            auto_generated: false,
            concave: false,
            hulls: Vec::new(),
            warnings: Vec::new(),
            concavity: None,
        });
    }

    if mode == GlbCollisionMode::ExplicitHulls
        || (mode == GlbCollisionMode::Auto && !explicit_hulls.is_empty())
    {
        return validate_explicit_hulls(explicit_hulls, mode);
    }

    validate_auto_convex(visual_vertices_hu, visual_triangles, mode)
}

fn validate_explicit_hulls(
    explicit_hulls: &[ExplicitHullMesh],
    requested_mode: GlbCollisionMode,
) -> Result<GlbCollisionValidationResult, GlbCollisionError> {
    if explicit_hulls.is_empty() {
        return Err(GlbCollisionError {
            code: ERR_MISSING_EXPLICIT.to_owned(),
            message: "ExplicitHulls mode requires at least one UCX_*/COL_* hull".to_owned(),
            issues: Vec::new(),
        });
    }
    if explicit_hulls.len() > MAX_CONVEX_HULLS {
        let issues: Vec<GlbCollisionIssue> = explicit_hulls[MAX_CONVEX_HULLS..]
            .iter()
            .enumerate()
            .map(|(i, h)| GlbCollisionIssue {
                code: ERR_HULL_LIMIT.to_owned(),
                node_name: h.node_name.clone(),
                reason: format!(
                    "Exceeds Source VPhysics limit of {MAX_CONVEX_HULLS} convex hulls (total: {})",
                    explicit_hulls.len()
                ),
                hull_index: (MAX_CONVEX_HULLS + i) as i32,
                max_concavity_hu: 0.0,
                open_boundary_edges: 0,
                vertex_count: h.vertices_hu.len(),
                triangle_count: h.triangles.len(),
            })
            .collect();
        return Err(GlbCollisionError {
            code: ERR_HULL_LIMIT.to_owned(),
            message: format!(
                "Defined {} explicit hulls, exceeding VPhysics limit ({MAX_CONVEX_HULLS})",
                explicit_hulls.len()
            ),
            issues,
        });
    }

    let mut validated = Vec::with_capacity(explicit_hulls.len());
    let mut issues = Vec::new();
    let mut primary_code = ERR_CONCAVE_HULL;

    for (idx, hull) in explicit_hulls.iter().enumerate() {
        match audit_single_hull(hull, idx as i32) {
            Ok(vh) => validated.push(vh),
            Err(iss) => {
                if issues.is_empty() {
                    primary_code = match iss.code.as_str() {
                        ERR_OPEN_HULL => ERR_OPEN_HULL,
                        ERR_MIXED_WINDING => ERR_MIXED_WINDING,
                        ERR_DEGENERATE_HULL => ERR_DEGENERATE_HULL,
                        _ => ERR_CONCAVE_HULL,
                    };
                }
                issues.push(iss);
            }
        }
    }

    if !issues.is_empty() {
        let summary = issues
            .iter()
            .take(6)
            .map(|i| format!("'{}': {}", i.node_name, i.reason))
            .collect::<Vec<_>>()
            .join(" | ");
        return Err(GlbCollisionError {
            code: primary_code.to_owned(),
            message: format!("Invalid explicit collision hull(s): {summary}"),
            issues,
        });
    }

    let multi = validated.len() > 1;
    Ok(GlbCollisionValidationResult {
        requested_mode,
        resolved_mode: if multi { "concave" } else { "convex" }.to_owned(),
        solid_count: validated.len(),
        auto_generated: false,
        concave: multi,
        hulls: validated,
        warnings: Vec::new(),
        concavity: None,
    })
}

fn audit_single_hull(
    hull: &ExplicitHullMesh,
    hull_index: i32,
) -> Result<ValidatedCollisionHull, GlbCollisionIssue> {
    let fail = |code: &str, reason: String, max_conc: f64, open_edges: usize| GlbCollisionIssue {
        code: code.to_owned(),
        node_name: hull.node_name.clone(),
        reason,
        hull_index,
        max_concavity_hu: max_conc,
        open_boundary_edges: open_edges,
        vertex_count: hull.vertices_hu.len(),
        triangle_count: hull.triangles.len(),
    };
    if hull.vertices_hu.len() < 4 || hull.triangles.len() < 4 {
        return Err(fail(
            ERR_DEGENERATE_HULL,
            "hull has fewer than 4 vertices or triangles".to_owned(),
            0.0,
            0,
        ));
    }

    let mut weld_map: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut welded_pts: Vec<DVec3> = Vec::new();
    let mut v_remap = Vec::with_capacity(hull.vertices_hu.len());
    for &p in &hull.vertices_hu {
        if !p.iter().all(|c| c.is_finite()) {
            return Err(fail(
                ERR_DEGENERATE_HULL,
                "hull contains non-finite vertex coordinate".to_owned(),
                0.0,
                0,
            ));
        }
        let key = quantize_pt(p);
        let idx = *weld_map.entry(key).or_insert_with(|| {
            let next = welded_pts.len() as u32;
            welded_pts.push(DVec3::from_array(p));
            next
        });
        v_remap.push(idx);
    }

    let mut tris: Vec<[u32; 3]> = Vec::with_capacity(hull.triangles.len());
    let mut edges: BTreeMap<(u32, u32), (usize, usize)> = BTreeMap::new();
    let mut planes: Vec<(DVec3, f64)> = Vec::new();
    for &[a, b, c] in &hull.triangles {
        let (Some(&wa), Some(&wb), Some(&wc)) = (
            v_remap.get(a as usize),
            v_remap.get(b as usize),
            v_remap.get(c as usize),
        ) else {
            return Err(fail(
                ERR_DEGENERATE_HULL,
                "triangle index out of range".to_owned(),
                0.0,
                0,
            ));
        };
        if wa == wb || wb == wc || wc == wa {
            continue;
        }
        let (pa, pb, pc) = (
            welded_pts[wa as usize],
            welded_pts[wb as usize],
            welded_pts[wc as usize],
        );
        let n_raw = (pb - pa).cross(pc - pa);
        let area2 = n_raw.length();
        if !area2.is_finite() || area2 <= MIN_TRI_AREA_HU2 * 2.0 {
            continue;
        }
        let n = n_raw / area2;
        planes.push((n, n.dot(pa)));
        tris.push([wa, wb, wc]);
        for (u, v) in [(wa, wb), (wb, wc), (wc, wa)] {
            let key = if u < v { (u, v) } else { (v, u) };
            let entry = edges.entry(key).or_insert((0, 0));
            if u < v {
                entry.0 += 1;
            } else {
                entry.1 += 1;
            }
        }
    }
    if welded_pts.len() < 4 || tris.len() < 4 {
        return Err(fail(
            ERR_DEGENERATE_HULL,
            "hull collapsed below 4 non-degenerate faces".to_owned(),
            0.0,
            0,
        ));
    }

    let (mut open_edges, mut mixed_winding) = (0usize, false);
    for &(fwd, bwd) in edges.values() {
        if fwd + bwd != 2 {
            open_edges += 1;
        } else if fwd != 1 || bwd != 1 {
            mixed_winding = true;
        }
    }
    if open_edges > 0 {
        return Err(fail(
            ERR_OPEN_HULL,
            format!("open or non-manifold mesh ({open_edges} bad edge(s))"),
            0.0,
            open_edges,
        ));
    }
    if mixed_winding {
        return Err(fail(
            ERR_MIXED_WINDING,
            "inconsistent/mixed triangle winding on shared edge".to_owned(),
            0.0,
            0,
        ));
    }

    let signed_vol = signed_volume(&welded_pts, &tris);
    if !signed_vol.is_finite() || signed_vol < 0.0 {
        return Err(fail(
            ERR_MIXED_WINDING,
            format!("inward-wound hull (signed volume {signed_vol:.2} HU^3 < 0)"),
            0.0,
            0,
        ));
    }
    if signed_vol < MIN_HULL_VOLUME_HU3 {
        return Err(fail(
            ERR_DEGENERATE_HULL,
            format!("volume {signed_vol:.2} HU^3 below minimum {MIN_HULL_VOLUME_HU3:.1} HU^3"),
            0.0,
            0,
        ));
    }

    let mut max_conc = 0.0_f64;
    for &(n, d) in &planes {
        for &v in &welded_pts {
            max_conc = max_conc.max(n.dot(v) - d);
        }
    }
    if max_conc > CONVEXITY_TOL_HU {
        return Err(fail(
            ERR_CONCAVE_HULL,
            format!(
                "concave hull ({max_conc:.2} HU > {CONVEXITY_TOL_HU:.2} HU tolerance — split into convex UCX_* parts)"
            ),
            max_conc,
            0,
        ));
    }

    let (bmin, bmax) = mesh_bounds(&welded_pts);
    Ok(ValidatedCollisionHull {
        node_name: hull.node_name.clone(),
        vertices_hu: welded_pts.iter().map(DVec3::to_array).collect(),
        triangles: tris,
        bounds_min: bmin.to_array(),
        bounds_max: bmax.to_array(),
        volume_hu3: signed_vol,
    })
}

fn validate_auto_convex(
    vis_verts: &[[f64; 3]],
    vis_tris: &[[u32; 3]],
    requested_mode: GlbCollisionMode,
) -> Result<GlbCollisionValidationResult, GlbCollisionError> {
    if vis_verts.len() < 3 || vis_tris.is_empty() {
        return Err(GlbCollisionError {
            code: ERR_DEGENERATE_HULL.to_owned(),
            message: "AutoConvex requires a non-empty visual mesh".to_owned(),
            issues: Vec::new(),
        });
    }
    let (hull_verts, hull_tris) =
        build_convex_hull_3d(vis_verts).ok_or_else(|| GlbCollisionError {
            code: ERR_DEGENERATE_HULL.to_owned(),
            message: "Failed to build valid 3D convex hull from visual vertices".to_owned(),
            issues: Vec::new(),
        })?;
    let mesh = ExplicitHullMesh {
        node_name: "auto_convex_hull".to_owned(),
        vertices_hu: hull_verts.iter().map(DVec3::to_array).collect(),
        triangles: hull_tris,
    };
    let validated = audit_single_hull(&mesh, 0).map_err(|iss| GlbCollisionError {
        code: ERR_DEGENERATE_HULL.to_owned(),
        message: format!("AutoConvex hull failed audit: {}", iss.reason),
        issues: vec![iss],
    })?;

    let vis_pts: Vec<DVec3> = vis_verts.iter().copied().map(DVec3::from_array).collect();
    let vis_vol = signed_volume(&vis_pts, vis_tris).abs();
    let concavity = analyze_concavity(&vis_pts, vis_tris, vis_vol, validated.volume_hu3);
    let mut warnings = Vec::new();
    if concavity.is_strongly_concave {
        warnings.push(GlbCollisionIssue {
            code: WARN_AUTO_CONVEX_CONCAVE.to_owned(),
            node_name: "auto_convex_hull".to_owned(),
            reason: concavity.reason.clone(),
            hull_index: 0,
            max_concavity_hu: 0.0,
            open_boundary_edges: 0,
            vertex_count: validated.vertices_hu.len(),
            triangle_count: validated.triangles.len(),
        });
    }

    Ok(GlbCollisionValidationResult {
        requested_mode,
        resolved_mode: "convex".to_owned(),
        solid_count: 1,
        auto_generated: true,
        concave: false,
        hulls: vec![validated],
        warnings,
        concavity: Some(concavity),
    })
}
