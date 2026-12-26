//! Extracted `OverlayState` builder, Paket 4.2b cordon/portal overlay sync, and tests
//! kept outside `host_actions_42b.rs` so both files stay well below 480 lines.

use omni_session::Session;
use omni_view::OverlayState;

use crate::gui::cordon_overlay_2d::effective_cordon_bounds;
use crate::gui::workspace_host::StudioHost;

const MAX_PORTAL_WIREFRAME_EDGES: usize = 8_000;

impl StudioHost {
    /// Builds the live [`OverlayState`] used identically by the GPU renderer and acceptance tests.
    pub fn build_overlay_state(&mut self, sess: &Session) -> OverlayState {
        let active_cam = *self.cameras.get(self.active_view_kind());
        let mut overlays = self.tools.overlay_state(sess, &self.ui_state, &active_cam);
        self.sync_42b_overlays(sess, &mut overlays);
        self.sync_43a_overlays(sess, &mut overlays);
        self.sync_43b_overlays(sess, &mut overlays);
        self.sync_51a_overlays(sess, &mut overlays);
        self.sync_53_overlays(sess, &mut overlays);
        self.sync_61a_overlays(sess, &mut overlays);
        self.sync_61b_overlays(sess, &mut overlays);
        self.sync_62_overlays(sess, &mut overlays);
        self.sync_81_overlays(sess, &mut overlays);
        self.sync_opt_overlays(sess, &mut overlays);
        self.sync_plant_overlay(sess.map(), &mut overlays);
        self.sync_72_overlays(sess, &mut overlays);
        overlays
    }

    /// Populates `OverlayState` with live Cordon wireframe bounds and cached `.prt` portal edges.
    pub(crate) fn sync_42b_overlays(&mut self, sess: &Session, overlays: &mut OverlayState) {
        let active = sess.is_cordon_active();
        overlays.cordon_active = active;
        if self.ui_state.studio_42b.cordon_edit_mode || active {
            overlays.cordon_box = Some(effective_cordon_bounds(
                sess,
                self.ui_state.studio_42b.cordon_drag.as_ref(),
            ));
        } else {
            overlays.cordon_box = None;
        }
        if self.ui_state.studio_42b.show_portals
            && let Some(prt) = sess.last_portals()
        {
            let portal_gen = sess.portal_gen();
            if self.ui_state.studio_42b.portal_cache_gen != Some(portal_gen) {
                self.ui_state.studio_42b.portal_edge_cache =
                    prt.wireframe_edges(MAX_PORTAL_WIREFRAME_EDGES);
                self.ui_state.studio_42b.portal_cache_gen = Some(portal_gen);
            }
            overlays.portal_edges = self.ui_state.studio_42b.portal_edge_cache.clone();
        } else {
            overlays.portal_edges.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use omni_mcp::LocalSessionBackend;
    use omni_session::{Command, IoConnection, PortalFile, PortalPolygon, PositionSpec, Session};
    use omni_view::ScenePicker;

    use crate::gui::chrome::UiAction;
    use crate::gui::i18n::Lang;
    use crate::gui::studio_42b_state::UiAction42b;
    use crate::gui::tools_helpers::all_visible_ids;
    use crate::gui::visgroup_classify::AutoVisgroupKind;
    use crate::gui::workspace_host::StudioHost;

    #[test]
    fn visgroup_hidden_entity_is_excluded_from_picking_select_all_and_portal_cache_uses_gen() {
        let mut sess = Session::new_in_memory();
        let sum = sess
            .apply(&[Command::Object {
                name: Some("lamp".to_owned()),
                classname: "light".to_owned(),
                origin: Some(PositionSpec::Absolute([0.0, 0.0, 64.0])),
                properties: Default::default(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: vec![IoConnection {
                    output: "OnUser1".to_owned(),
                    target: "!self".to_owned(),
                    input: "TurnOff".to_owned(),
                    parameter: String::new(),
                    delay: 0.0,
                    refire_count: -1,
                }],
            }])
            .unwrap();
        let light_id = sum.created_ids[0].clone();

        let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(sess)), Lang::En);
        host.execute_ui_action(UiAction::Action42b(UiAction42b::ToggleAutoVisgroup(
            AutoVisgroupKind::Lights,
        )));

        let arc = host.backend().session();
        let mut sess = arc.lock().unwrap();
        let hidden = host.effective_hidden_ids(&sess);
        assert!(hidden.contains(&light_id));
        assert!(!all_visible_ids(&sess, &hidden, false).contains(&light_id));
        let picker =
            ScenePicker::build_with_options(sess.map(), &hidden, &Default::default(), false);
        let ray = omni_view::Ray {
            origin: glam::DVec3::new(0.0, -256.0, 64.0),
            dir: glam::DVec3::Y,
        };
        assert!(picker.pick(ray).is_none());

        host.ui_state.studio_42b.show_portals = true;
        let p1 = PortalFile {
            format: "PRT1".to_owned(),
            num_leafs: 2,
            num_portals: 1,
            portals: vec![PortalPolygon {
                leaf_a: 0,
                leaf_b: 1,
                vertices: vec![[0.0, 0.0, 0.0], [64.0, 0.0, 0.0], [64.0, 64.0, 0.0]],
            }],
        };
        let p2 = PortalFile {
            format: "PRT1".to_owned(),
            num_leafs: 2,
            num_portals: 1,
            portals: vec![PortalPolygon {
                leaf_a: 0,
                leaf_b: 1,
                vertices: vec![[512.0, 0.0, 0.0], [576.0, 0.0, 0.0], [576.0, 64.0, 0.0]],
            }],
        };
        sess.set_last_portals(Some(p1));
        let ov1 = host.build_overlay_state(&sess);
        assert_eq!(ov1.portal_edges[0].0[0], 0.0);

        sess.set_last_portals(Some(p2));
        let ov2 = host.build_overlay_state(&sess);
        assert_eq!(ov2.portal_edges[0].0[0], 512.0);
    }
}
