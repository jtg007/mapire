use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::DVec3;
use omni_map::{Aabb, DisplacementGrid, Plane};
use serde::{Deserialize, Serialize};

use crate::fgd_helpers::FgdHelperEdge;
use crate::gizmo_cage::GizmoMode;
use crate::gizmo_pick::GizmoHandle;
use crate::overlay_chalk_81::ChalkOverlay;
use crate::overlay_ghost_81::GhostPreviewOverlay;
use crate::overlay_playtest::PlaytestOverlay;
use crate::overlay_shapes::UNLIT_ALPHA_SENTINEL;
pub(crate) use crate::overlay_shapes::{
    append_box_preview, append_clip_preview, append_elevation_drop_line, append_face_glow,
    append_selection_cage, append_wire_aabb, push_line,
};
pub use crate::overlay_tactics_62::{
    ArtilleryRingOverlay, SightlineOverlay, SymmetryAxisOverlay, ZonePreviewOverlay,
};
use crate::particles::ParticleBillboard;
use crate::vertex::{LineVertex, SolidVertex};

/// Active clip-plane preview shown while using the Clip (`X`) tool.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipPlanePreview {
    /// Control points placed by the user (1, 2, or 3 points).
    pub points: Vec<DVec3>,
    /// Optional resolved clipping plane to draw as a framed quad.
    pub plane: Option<Plane>,
    /// Half-size of the visual clip-plane quad in Hammer Units.
    pub half_extent: f64,
}

/// Color-coded 3D water depth sample (`0 = ShallowFord <=48 HU`, `1 = Caution 48..64 HU`,
/// `2 = Drown >64 HU`) rendered on the water surface for Empires vehicle crossing QA.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WaterDepthMarker {
    pub pos: [f64; 3],
    pub depth_hu: f64,
    pub class: u8,
}

/// Active 3D terrain sculpt brush cursor rings and optional Ramp endpoint preview.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SculptBrushPreview {
    pub center: [f64; 3],
    pub normal: [f64; 3],
    pub radius_hu: f64,
    pub inner_radius_hu: f64,
    pub ramp_start: Option<[f64; 3]>,
    pub color: [f32; 4],
}

/// One collision wireframe hull rendered by the unfiltered 3D Collision Ghost overlay.
/// `blocked == false` renders emerald green (clean/passable); `blocked == true` renders crimson red (colliding/stuck).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionGhostHull {
    pub edges: Vec<([f64; 3], [f64; 3])>,
    pub blocked: bool,
}

/// One 3D cell for Commander Build-Area or Vehicle Slope Heatmaps (`0=green`, `1=amber`, `2=red`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HeatmapCellOverlay {
    pub pos: [f64; 3],
    pub half_extent_hu: f32,
    pub class: u8,
}

/// One color-coded 3D tactical overlay ring/exit-lane for an Empires `emp_*` entity
/// (turret/radar radius, VF exit lane + mine-restrict zone, resource node, crate halo).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmpTacticalOverlay {
    pub center: [f64; 3],
    pub radius_hu: f64,
    pub color: [f32; 4],
    pub forward_xy: Option<[f64; 2]>,
    pub exit_lane_length_hu: f64,
}

/// Non-persistent visual overlays drawn alongside the canonical map geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayState {
    pub show_grid: bool,
    pub grid_size: f64,
    pub grid_extent: f64,
    pub grid_plane_z: f64,
    /// Red `.lin` leak pointfile polyline from VBSP (Paket 2.4).
    pub leak_polyline: Vec<[f64; 3]>,
    /// Active box-draw preview while dragging with the Block (`B`) tool (Paket 2.3).
    pub box_preview: Option<Aabb>,
    /// Active clip-plane preview while using the Clip (`X`) tool (Paket 2.3).
    pub clip_plane_preview: Option<ClipPlanePreview>,
    /// Hovered or actively dragged 3D gizmo handle for gold highlight feedback (Paket 3.1).
    #[serde(default)]
    pub active_gizmo: Option<GizmoHandle>,
    /// Live translation preview delta shown while dragging selection/gizmo (Paket 3.1).
    #[serde(default)]
    pub move_preview_delta: Option<DVec3>,
    /// Whether the 3D object Move Gizmo is interactive and rendered for the current tool/mode.
    #[serde(default = "default_show_move_gizmo")]
    pub show_move_gizmo: bool,
    /// Active Hybrid Studio Gizmo mode (`Universal` Move+Cage, `Rotate`, `Vertex`, `Edge`).
    #[serde(default)]
    pub gizmo_mode: GizmoMode,
    /// Screen-space calibrated gizmo world radius (HU); `<= 0` falls back to bounds-based size.
    #[serde(default)]
    pub gizmo_scale_hu: f64,
    /// Live rotate preview `(pivot, axis, angle_deg)` while dragging a 3D Rotate Ring.
    #[serde(default)]
    pub rotate_preview: Option<([f64; 3], [f64; 3], f64)>,
    /// Live vertex/edge deformation preview moves `[(from, to)]` while dragging in Vertex/Edge mode.
    #[serde(default)]
    pub deform_preview_moves: Vec<([f64; 3], [f64; 3])>,
    /// Live Smart Block-Cage face-resize preview `(face_index, signed_delta)`.
    #[serde(default)]
    pub face_resize_preview: Option<(usize, f64)>,
    /// Whether `SceneMeshBuilder` emits 3D GPU gizmo handle meshes (default `true` for offscreen
    /// captures; live Studio GUI sets `false` to render anti-aliased 2D vector handles on top while
    /// preserving 3D translucent face-glow & drag wireframes).
    #[serde(default = "default_show_move_gizmo")]
    pub render_3d_gizmo_handles: bool,
    /// `.prt` VVIS leaf portal wireframe segments rendered in 3D and Ortho views (Paket 4.2b).
    #[serde(default)]
    pub portal_edges: Vec<([f64; 3], [f64; 3])>,
    /// Optional Cordon bounding volume `(min, max)` rendered as a 12-edge wireframe (Paket 4.2b).
    #[serde(default)]
    pub cordon_box: Option<([f64; 3], [f64; 3])>,
    /// Whether `cordon_box` is actively enabled (selects vivid vs muted amber wireframe color).
    #[serde(default)]
    pub cordon_active: bool,
    /// Resolved `func_instance` preview wireframe edges rendered in 3D & Ortho views (Paket 4.3a).
    #[serde(default)]
    pub instance_preview_edges: Vec<([f64; 3], [f64; 3])>,
    /// Optional GPU per-pixel Z-cutaway maximum world Z (`None` = disabled, Paket 4.3a).
    #[serde(default)]
    pub z_cutaway_max: Option<f64>,
    /// Colored 3D FGD helper edges (light cones, sphere radii, cubemap links, origin axes).
    #[serde(default)]
    pub fgd_helper_edges: Vec<FgdHelperEdge>,
    /// Active 3D camera-facing particle billboards & trails (alpha + additive).
    #[serde(default)]
    pub particle_billboards: Vec<ParticleBillboard>,
    /// Live transient sculpted displacement tiles during mouse drag (zero `Session` mutation).
    #[serde(skip)]
    pub disp_overrides: BTreeMap<(String, usize), Arc<DisplacementGrid>>,
    /// Active 3D sculpt brush preview rings, center normal tick, and optional Ramp line.
    #[serde(default)]
    pub sculpt_brush_preview: Option<SculptBrushPreview>,
    /// Color-coded 3D water depth markers (`ShallowFord` / `Caution` / `Drown`).
    #[serde(default)]
    pub water_depth_markers: Vec<WaterDepthMarker>,
    /// Live 3D tank road spline preview polyline with `384 HU` bench tick marks.
    #[serde(default)]
    pub road_spline_preview: Vec<[f64; 3]>,
    /// Renders an unfiltered green/red 3D collision ghost ignoring Quick-Hide and Z-Cutaway.
    #[serde(default)]
    pub show_collision_ghost: bool,
    /// Additional collision ghost wireframe hulls (`.phy` prop hulls, `32x32x72 HU` spawn boxes).
    #[serde(default)]
    pub collision_ghost_hulls: Vec<CollisionGhostHull>,
    /// Worldspawn block or brush-entity IDs rendered crimson red by the Collision Ghost.
    #[serde(default)]
    pub collision_ghost_blocked_ids: BTreeSet<String>,
    /// 3D cells for Commander Build-Area or Vehicle Slope Heatmaps (`0=green`, `1=amber`, `2=red`).
    #[serde(default)]
    pub heatmap_cells: Vec<HeatmapCellOverlay>,
    /// Color-coded 3D tactical overlay rings and VF exit lanes for Empires `emp_*` entities.
    #[serde(default)]
    pub emp_tactical_overlays: Vec<EmpTacticalOverlay>,
    /// Closed artillery range ring polylines with crosshair ticks every 6th point.
    #[serde(default)]
    pub artillery_rings: Vec<ArtilleryRingOverlay>,
    /// 3D sightline rays with horizontal end-cap diamond markers.
    #[serde(default)]
    pub sightline_overlays: Vec<SightlineOverlay>,
    /// Optional cyan map symmetry guide (`Point180`, `MirrorX`, `MirrorY`, `QuadXY`).
    #[serde(default)]
    pub symmetry_axis: Option<SymmetryAxisOverlay>,
    /// Live 3D extruded wireframe prism for `Z` tool Box and Polygon zone drawing.
    #[serde(default)]
    pub zone_preview: Option<ZonePreviewOverlay>,
    /// Live Playtest 3D overlays (vehicle hull, wheel rays, Commander cursor, open doors, I/O pulses).
    #[serde(default)]
    pub playtest_overlay: Option<PlaytestOverlay>,
    /// Persistent or live 3D-Chalk (`M`) annotations (Pin, Box, Arrow).
    #[serde(default)]
    pub chalk_overlays: Vec<ChalkOverlay>,
    /// Non-destructive translucent Agent Ghost Preview diff volumes.
    #[serde(default)]
    pub ghost_preview: Option<GhostPreviewOverlay>,
}

fn default_show_move_gizmo() -> bool {
    true
}

impl Default for OverlayState {
    fn default() -> Self {
        Self {
            show_grid: true,
            grid_size: 64.0,
            grid_extent: 2048.0,
            grid_plane_z: 0.0,
            leak_polyline: Vec::new(),
            box_preview: None,
            clip_plane_preview: None,
            active_gizmo: None,
            move_preview_delta: None,
            show_move_gizmo: true,
            gizmo_mode: GizmoMode::Universal,
            gizmo_scale_hu: 0.0,
            rotate_preview: None,
            deform_preview_moves: Vec::new(),
            face_resize_preview: None,
            render_3d_gizmo_handles: true,
            portal_edges: Vec::new(),
            cordon_box: None,
            cordon_active: false,
            instance_preview_edges: Vec::new(),
            z_cutaway_max: None,
            fgd_helper_edges: Vec::new(),
            particle_billboards: Vec::new(),
            disp_overrides: BTreeMap::new(),
            sculpt_brush_preview: None,
            water_depth_markers: Vec::new(),
            road_spline_preview: Vec::new(),
            show_collision_ghost: false,
            collision_ghost_hulls: Vec::new(),
            collision_ghost_blocked_ids: BTreeSet::new(),
            heatmap_cells: Vec::new(),
            emp_tactical_overlays: Vec::new(),
            artillery_rings: Vec::new(),
            sightline_overlays: Vec::new(),
            symmetry_axis: None,
            zone_preview: None,
            playtest_overlay: None,
            chalk_overlays: Vec::new(),
            ghost_preview: None,
        }
    }
}

/// Emits a sleek tapered `+Z` world origin stem (the infinite multi-scale X/Y/Z studio grid itself
/// is rendered analytically on the GPU by `grid_backdrop.wgsl` with `fwidth()` anti-aliasing).
pub(crate) fn append_grid_lines(overlays: &OverlayState, lines: &mut Vec<LineVertex>) {
    if !overlays.show_grid {
        return;
    }
    let z = overlays.grid_plane_z as f32;
    lines.push(LineVertex {
        position: [0.0, 0.0, z],
        color: [0.42, 0.68, 0.96, 0.88],
    });
    lines.push(LineVertex {
        position: [0.0, 0.0, z + 88.0],
        color: [0.42, 0.68, 0.96, 0.0],
    });
}

/// Emits the red `.lin` VBSP leak polyline as both crisp lines and a thin 3D red ribbon so it
/// stands out unmistakably at any resolution or view angle.
pub(crate) fn append_leak_polyline(
    points: &[[f64; 3]],
    lines: &mut Vec<LineVertex>,
    unlit_verts: &mut Vec<SolidVertex>,
    unlit_indices: &mut Vec<u32>,
) {
    if points.len() < 2 {
        return;
    }
    let red = [0.96, 0.16, 0.20, 1.0];
    let bright = [1.0, 0.38, 0.32, 1.0];

    for pair in points.windows(2) {
        let a = DVec3::from_array(pair[0]);
        let b = DVec3::from_array(pair[1]);
        if !a.is_finite() || !b.is_finite() {
            continue;
        }
        let af = a.as_vec3().to_array();
        let bf = b.as_vec3().to_array();
        push_line(lines, af, bf, red);

        let dir = b - a;
        let len = dir.length();
        if len > 1e-4 {
            let unit = dir / len;
            let ref_axis = if unit.z.abs() < 0.9 {
                DVec3::Z
            } else {
                DVec3::X
            };
            let side1 = unit.cross(ref_axis).normalize_or_zero() * 2.5;
            let side2 = unit.cross(side1).normalize_or_zero() * 2.5;
            // Emit crossed unlit 3D beam quads so the leak path is bold from every angle.
            append_double_sided_quad(
                a - side1,
                b - side1,
                b + side1,
                a + side1,
                red,
                unlit_verts,
                unlit_indices,
            );
            append_double_sided_quad(
                a - side2,
                b - side2,
                b + side2,
                a + side2,
                red,
                unlit_verts,
                unlit_indices,
            );
        }
    }

    for &pt in points {
        let p = DVec3::from_array(pt).as_vec3();
        let r = 6.0;
        push_line(lines, [p.x - r, p.y, p.z], [p.x + r, p.y, p.z], bright);
        push_line(lines, [p.x, p.y - r, p.z], [p.x, p.y + r, p.z], bright);
        push_line(lines, [p.x, p.y, p.z - r], [p.x, p.y, p.z + r], bright);
    }
}

fn append_double_sided_quad(
    p0: DVec3,
    p1: DVec3,
    p2: DVec3,
    p3: DVec3,
    color: [f32; 4],
    verts: &mut Vec<SolidVertex>,
    indices: &mut Vec<u32>,
) {
    let base = verts.len() as u32;
    let unlit_col = [color[0], color[1], color[2], UNLIT_ALPHA_SENTINEL];
    let n = [0.0, 0.0, 1.0];
    for p in [p0, p1, p2, p3] {
        verts.push(SolidVertex {
            position: p.as_vec3().to_array(),
            normal: n,
            uv: [0.0, 0.0],
            color: unlit_col,
            tex_index: 2,
        });
    }
    // Front & back winding so ribbon is visible from both sides under back-face culling.
    indices.extend_from_slice(&[
        base,
        base + 1,
        base + 2,
        base,
        base + 2,
        base + 3,
        base,
        base + 2,
        base + 1,
        base,
        base + 3,
        base + 2,
    ]);
}
