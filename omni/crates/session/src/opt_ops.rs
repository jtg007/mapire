//! Session facade for read-only map optimization audits, VIS plane previews, and Live VIS X-Ray.

use omni_map::{
    Map, MapOptimizationAudit, VisXraySnapshot, audit_map_optimization, compute_live_vis_xray,
    evaluate_vis_plane_benefit,
};

use crate::session::Session;

impl Session {
    /// Computes the full read-only Source & Empires optimization audit for the open map.
    pub fn audit_map_optimization(&self) -> MapOptimizationAudit {
        audit_map_optimization(self.map())
    }

    /// Computes an instant Live VIS X-Ray snapshot from `observer_pos` without running VBSP/VVIS.
    pub fn compute_vis_xray(
        &self,
        observer_pos: [f64; 3],
        preview_plane_z: Option<f64>,
    ) -> VisXraySnapshot {
        compute_live_vis_xray(self.map(), observer_pos, preview_plane_z)
    }

    /// Evaluates `(effective_plane_z, hidden_valley_pairs_pct)` for the live VIS plane slider.
    pub fn evaluate_vis_plane_benefit(&self, plane_z_override: Option<f64>) -> Option<(f64, f64)> {
        evaluate_vis_plane_benefit(self.map(), plane_z_override)
    }
}

/// Off-lock optimization audit for MCP `check(focus:"optimization")` and UI background/cached calls.
pub fn audit_map_optimization_offlock(map: &Map) -> MapOptimizationAudit {
    audit_map_optimization(map)
}

/// Off-lock Live VIS X-Ray computation.
pub fn compute_vis_xray_offlock(
    map: &Map,
    observer_pos: [f64; 3],
    preview_plane_z: Option<f64>,
) -> VisXraySnapshot {
    compute_live_vis_xray(map, observer_pos, preview_plane_z)
}
