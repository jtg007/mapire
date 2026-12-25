//! Acceptance test verifying the direct `+ Custom` / `+ Eigene` Custom Skybox Editor shortcut
//! inside the `World` dock's `SKYBOX (SKYNAME)` header opens the 360° Panorama & Skybox sheet
//! directly on the `SkyboxPanorama` tab.

use std::sync::Arc;

use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use omni_app::gui::{DockTab, Lang, StudioHost, UiFrameMetrics, World63bTab};
use omni_mcp::LocalSessionBackend;
use omni_session::Session;

type HostState = (StudioHost, Option<egui::TextureHandle>, UiFrameMetrics);

fn make_harness(lang: Lang) -> Harness<'static, HostState> {
    let session = Session::new_empires_starter().expect("starter");
    let mut host = StudioHost::new(Arc::new(LocalSessionBackend::new(session)), lang);
    host.ui_state.dock_tab = DockTab::World;
    Harness::builder()
        .with_size(egui::vec2(1440.0, 900.0))
        .build_ui_state(
            |ui, (h, tex, m): &mut HostState| {
                let handle = tex.get_or_insert_with(|| {
                    ui.ctx().load_texture(
                        "vp_custom_sky",
                        egui::ColorImage::filled([4, 4], egui::Color32::BLACK),
                        egui::TextureOptions::NEAREST,
                    )
                });
                *m = h.draw_ui(ui, Some(handle.id()));
            },
            (host, None, UiFrameMetrics::default()),
        )
}

#[test]
fn skybox_header_custom_button_opens_360_panorama_skybox_editor() {
    for (lang, label) in [(Lang::En, "+ Custom"), (Lang::De, "+ Eigene")] {
        let mut h = make_harness(lang);
        h.state_mut().0.ui_state.studio_42b.world_63b.tab = World63bTab::VisAndFx;
        h.step();

        h.get_by_label(label).click();
        h.run_steps(2);

        let st = &h.state().0.ui_state.studio_42b.world_63b;
        assert!(
            st.open,
            "clicking `{label}` must open the 3D Skybox / Panorama sheet"
        );
        assert_eq!(
            st.tab,
            World63bTab::SkyboxPanorama,
            "clicking `{label}` must switch directly to the SkyboxPanorama tab"
        );
    }
}
