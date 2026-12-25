//! Visual & geometric integration QA for Paket 3.4:
//! - See-through `TOOLS/TOOLSSKYBOX` + playable-interior camera framing on the `8192×8192` starter.
//! - Real 3D StudioMDL meshes (`emp_*` commanders, barracks, refineries, resource props) via VPK.
//! - Real 3D Power-3 Displacements (generated Alpine Terrain + `emp_template.vmf` when present).

use std::collections::BTreeSet;
use std::path::PathBuf;

use glam::DVec3;
use omni_app::gui::ViewLookProvider;
use omni_session::{
    ErosionConfig, LookProvider, LookRequest, ScatterConfig, Session, TerrainGenConfig,
    global_asset_catalog,
};
use omni_view::{
    OffscreenRenderer, OverlayState, PickHit, Ray, SceneMeshBuilder, ScenePicker, SelectionState,
    ViewError, block_has_displacement,
};

fn create_offscreen_or_skip_on_wine() -> Option<OffscreenRenderer> {
    match OffscreenRenderer::new() {
        Ok(r) => Some(r),
        Err(ViewError::NoGpuAdapter) if cfg!(target_os = "windows") => {
            eprintln!("Skipping GPU visual QA test under Wine: no adapter available");
            None
        }
        Err(err) => panic!("OffscreenRenderer::new must succeed on Linux GPU: {err}"),
    }
}

#[test]
fn starter_map_has_see_through_skybox_non_overlapping_bases_and_real_3d_models() {
    let session = Session::new_empires_starter().expect("empires starter");
    let map = session.map();

    // 1. Starter floor spans full playable 8192 × 8192 HU arena and skybox faces never emit opaque solids.
    let floor = map
        .blocks
        .iter()
        .find(|b| b.id == "starter_floor")
        .expect("starter_floor");
    let floor_bb = floor.bounds().expect("floor bounds");
    assert!(
        floor_bb.size().x >= 8192.0 && floor_bb.size().y >= 8192.0,
        "expected >= 8192×8192 HU playable arena, got {:?}",
        floor_bb.size()
    );

    let mesh = SceneMeshBuilder::build(
        map,
        &SelectionState::default(),
        &OverlayState::default(),
        &std::collections::BTreeMap::new(),
        false,
    );
    assert!(
        !mesh
            .solid_batches
            .iter()
            .any(|b| b.material.contains("toolsskybox")),
        "TOOLS/TOOLSSKYBOX must render as see-through wireframe lines, never opaque blocking solids"
    );

    // 2. Picking from outside the skybox ceiling passes transparently through skybox to hit interior floor.
    let picker = ScenePicker::build(map, &BTreeSet::new());
    let ray_from_above_sky = Ray {
        origin: DVec3::new(512.0, 512.0, 4096.0),
        dir: -DVec3::Z,
    };
    let hit = picker
        .pick(ray_from_above_sky)
        .expect("ray through skybox must hit starter_floor");
    assert!(
        matches!(hit, PickHit::BlockFace { ref block_id, .. } if block_id == "starter_floor"),
        "expected interior starter_floor hit through skybox, got {hit:?}"
    );

    // 3. Render real 1280×720 starter views via ViewLookProvider (with live Empires StudioMDL models!).
    if create_offscreen_or_skip_on_wine().is_none() {
        return;
    }
    let out_dir = std::env::var("OMNI_VISUAL_QA_DIR").ok().map(PathBuf::from);
    let provider = ViewLookProvider::new();

    let overview_path = out_dir.as_ref().map(|d| {
        d.join("empires_starter_overview.png")
            .to_string_lossy()
            .into_owned()
    });
    let overview = provider
        .capture(
            map,
            &BTreeSet::new(),
            &BTreeSet::new(),
            &[],
            &LookRequest {
                view: "3d".to_owned(),
                width: 1280,
                height: 720,
                out_path: overview_path,
                ..LookRequest::default()
            },
        )
        .expect("render starter overview");
    assert!(overview.bytes_len > 25_000, "overview PNG too small");

    // Close-up on BE Base showing real 3D Barracks, Refinery, Command Vehicle, and Spawns.
    if let Some(dir) = &out_dir {
        let be_close = provider
            .capture(
                map,
                &BTreeSet::new(),
                &BTreeSet::new(),
                &[],
                &LookRequest {
                    view: "3d".to_owned(),
                    width: 1280,
                    height: 720,
                    from: Some([-1500.0, -900.0, 620.0]),
                    at: Some([-2850.0, 260.0, 96.0]),
                    out_path: Some(
                        dir.join("empires_starter_be_closeup.png")
                            .to_string_lossy()
                            .into_owned(),
                    ),
                    ..LookRequest::default()
                },
            )
            .expect("render BE closeup");
        assert!(be_close.bytes_len > 25_000);
    }

    // Verify FGD + VPK model resolution works when Empires is installed.
    let catalog = global_asset_catalog();
    if catalog.has_live_models() {
        let be_barracks = map
            .entities
            .iter()
            .find(|e| e.classname == "emp_building_imp_barracks")
            .expect("BE barracks");
        let mdl_path = catalog
            .resolve_entity_model_path(&be_barracks.classname, &be_barracks.properties)
            .expect("FGD studio model for BE barracks");
        let loaded = catalog
            .load_model_mesh(&mdl_path, 0)
            .expect("parsed StudioMDL mesh for BE barracks");
        assert!(
            loaded
                .submeshes
                .iter()
                .map(|s| s.indices.len() / 3)
                .sum::<usize>()
                > 100
        );
    }
}

#[test]
fn power3_displacements_render_smooth_3d_terrain_and_pick_exact_hill_height() {
    // Generate a 4×4 Power-3 Alpine displacement terrain with erosion + scattered props via Session.
    let mut sess = Session::new_in_memory();
    let hf_cfg = TerrainGenConfig {
        seed: 77,
        ..TerrainGenConfig::default()
    };
    let scatter_cfg = ScatterConfig {
        seed: 77,
        max_props: 12,
        ..ScatterConfig::default()
    };
    let (added_blocks, _added_props) = sess
        .add_terrain_layer(&hf_cfg, &ErosionConfig::default(), &[], Some(&scatter_cfg))
        .expect("generate alpine terrain");
    assert!(added_blocks >= 16);

    let map = sess.map();
    let disp_count = map
        .blocks
        .iter()
        .filter(|b| block_has_displacement(b))
        .count();
    assert_eq!(disp_count, 16, "4×4 tiles = 16 displacement blocks");

    // Verify SceneMeshBuilder emits >= 16 * 128 = 2048 displacement triangles.
    let mesh = SceneMeshBuilder::build(
        map,
        &SelectionState::default(),
        &OverlayState::default(),
        &std::collections::BTreeMap::new(),
        false,
    );
    assert!(
        mesh.solid_triangle_count >= 16 * 128,
        "expected >= 2048 displacement tris, got {}",
        mesh.solid_triangle_count
    );

    // Verify ScenePicker hits elevated 3D displacement heights (strictly above Z = 0 base quad!).
    let picker = ScenePicker::build(map, &BTreeSet::new());
    let mut max_sampled_z = f64::NEG_INFINITY;
    for ix in -3..=3 {
        for iy in -3..=3 {
            if let Some((gz, n)) =
                picker.sample_ground_below_point(f64::from(ix * 240), f64::from(iy * 240), 2000.0)
            {
                assert!(n.z > 0.25, "displacement surface normal must face upward");
                max_sampled_z = max_sampled_z.max(gz);
            }
        }
    }
    assert!(
        max_sampled_z > 40.0,
        "expected sculpted 3D terrain relief above Z = 0, max sampled z = {max_sampled_z:.1}"
    );

    if create_offscreen_or_skip_on_wine().is_none() {
        return;
    }
    let out_dir = std::env::var("OMNI_VISUAL_QA_DIR").ok().map(PathBuf::from);
    let provider = ViewLookProvider::new();
    let terrain_png_path = out_dir.as_ref().map(|d| {
        d.join("alpine_terrain_3d.png")
            .to_string_lossy()
            .into_owned()
    });
    let cap = provider
        .capture(
            map,
            &BTreeSet::new(),
            &BTreeSet::new(),
            &[],
            &LookRequest {
                view: "3d".to_owned(),
                width: 1280,
                height: 720,
                out_path: terrain_png_path,
                ..LookRequest::default()
            },
        )
        .expect("render alpine terrain PNG");
    assert!(cap.bytes_len > 20_000);

    // Also render real `emp_template.vmf` (900 displacements!) when locally available via env.
    if let Some(dir) = out_dir {
        let template_path = std::env::var("OMNI_EMP_TEMPLATE_VMF")
            .ok()
            .map(PathBuf::from);
        if let Some(template_path) = template_path
            && template_path.is_file()
            && let Ok(tpl_sess) = Session::import_vmf(&template_path)
        {
            let _ = provider.capture(
                tpl_sess.map(),
                &BTreeSet::new(),
                &BTreeSet::new(),
                &[],
                &LookRequest {
                    view: "3d".to_owned(),
                    width: 1280,
                    height: 720,
                    from: Some([-6500.0, -6500.0, 2600.0]),
                    at: Some([0.0, 0.0, 128.0]),
                    out_path: Some(
                        dir.join("emp_template_live.png")
                            .to_string_lossy()
                            .into_owned(),
                    ),
                    ..LookRequest::default()
                },
            );
        }
    }
}

#[test]
fn audit_regressions_nodraw_pick_through_cut_z_qangle_sun_and_5vert_disp() {
    use omni_session::{Block, Entity, Map, parse_dispinfo_vmf};
    use omni_view::{compute_selection_bounds, extract_map_sun_dir, triangulate_displacement_grid};

    // 1. C3: Ray must pass transparently through invisible `TOOLS/TOOLSNODRAW` wall to hit floor behind it.
    let mut map = Map::new();
    map.blocks.push(
        Block::from_aabb(
            "floor",
            DVec3::new(-256.0, -256.0, -16.0),
            DVec3::new(256.0, 256.0, 0.0),
            "DEV/DEV_MEASUREGENERIC01B",
        )
        .unwrap(),
    );
    map.blocks.push(
        Block::from_aabb(
            "nodraw_baffle",
            DVec3::new(-128.0, -128.0, 64.0),
            DVec3::new(128.0, 128.0, 128.0),
            "TOOLS/TOOLSNODRAW",
        )
        .unwrap(),
    );
    // 2. I1: Negative-Z foundation building above `cut_z` must still pick below `cut_z`
    // (placed well clear of the X=0 floor/nodraw test since NF barracks spans ~660 HU).
    map.entities.push(
        Entity::point("nf_bar", "emp_building_nf_barracks")
            .with_property("origin", "1024 0 100")
            .with_property("angles", "0 0 0"),
    );
    let picker = ScenePicker::build(&map, &BTreeSet::new());
    let hit = picker
        .pick(Ray {
            origin: DVec3::new(0.0, 0.0, 512.0),
            dir: -DVec3::Z,
        })
        .expect("must pick floor through nodraw_baffle");
    assert!(
        matches!(hit, PickHit::BlockFace { ref block_id, .. } if block_id == "floor"),
        "expected floor hit through TOOLSNODRAW, got {hit:?}"
    );
    let cut_hit = picker.pick_with_cut_z(
        Ray {
            origin: DVec3::new(1024.0, 0.0, 512.0),
            dir: -DVec3::Z,
        },
        Some(50.0),
    );
    assert!(
        matches!(cut_hit, Some(PickHit::Entity { ref entity_id, point, .. }) if entity_id == "nf_bar" && point.z <= 50.01),
        "expected negative-Z barracks foundation pick under cut_z=50, got {cut_hit:?}"
    );
    // M2: Camera strictly inside an entity's OBB must not be swallowed by that enclosing OBB.
    let inside_hit = picker.pick(Ray {
        origin: DVec3::new(1024.0, 0.0, 40.0),
        dir: -DVec3::Z,
    });
    assert!(
        inside_hit.is_none(),
        "camera strictly inside OBB should pass through enclosing hull, got {inside_hit:?}"
    );

    // 3. I7: `light_environment` without `pitch` override uses negated QAngle pitch (`+45` -> sun up).
    let mut sun_map = Map::new();
    sun_map
        .entities
        .push(Entity::point("sun", "light_environment").with_property("angles", "45 315 0"));
    let sun_dir = extract_map_sun_dir(&sun_map);
    assert!(
        sun_dir[2] > 0.6,
        "QAngle +45 pitch must lift sun_dir.z > 0.6, got {sun_dir:?}"
    );

    // 4. I8: 5-vertex CCW quad with collinear split + inline `{` & `Row0` parses cleanly.
    let quad5 = [
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(64.0, 0.0, 0.0),
        DVec3::new(128.0, 0.0, 0.0),
        DVec3::new(128.0, 128.0, 0.0),
        DVec3::new(0.0, 128.0, 0.0),
    ];
    let inline_disp = "dispinfo {\n\"power\" \"2\"\n\"elevation\" \"40\"\n}\n";
    let disp_grid = parse_dispinfo_vmf(inline_disp).expect("parse 5-vert disp");
    let grid = triangulate_displacement_grid(&disp_grid, &quad5, DVec3::Z).expect("5-vert disp");
    assert_eq!(grid.side, 5);
    assert!((grid.positions[0].z - 40.0).abs() < 1e-6);

    // 5. C6: `compute_selection_bounds` reflects sculpted displacement height (Z = 40, not Z = 0).
    let mut dmap = Map::new();
    let mut blk = Block::from_aabb(
        "d1",
        DVec3::new(0.0, 0.0, -16.0),
        DVec3::new(128.0, 128.0, 0.0),
        "DEV/DEV_MEASUREGENERIC01B",
    )
    .unwrap();
    for f in &mut blk.faces {
        if f.plane.normal.z > 0.9 {
            f.displacement = Some(std::sync::Arc::new(disp_grid.clone()));
        }
    }
    dmap.blocks.push(blk);
    let mut sel = SelectionState::default();
    sel.selected_blocks.insert("d1".to_owned());
    let bb = compute_selection_bounds(&dmap, &sel).expect("disp sel bounds");
    assert!(
        (bb.max.z - 40.0).abs() < 1e-6,
        "displacement selection bounds must include sculpted Z=40, got {}",
        bb.max.z
    );
}

#[test]
fn skybox_cubemap_and_tool_brushes_edit_mode_work_and_render() {
    use omni_view::{Camera, RenderOptions, SkyboxUpload, ViewKind};

    let mut session = Session::new_empires_starter().expect("empires starter");
    let map = session.map();

    // 1. With `pick_tool_brushes = true`, ray from above directly picks `starter_sky_ceiling`.
    let tool_picker = ScenePicker::build_with_options(
        map,
        &BTreeSet::new(),
        &std::collections::BTreeMap::new(),
        true,
    );
    let ray = Ray {
        origin: DVec3::new(512.0, 512.0, 4096.0),
        dir: -DVec3::Z,
    };
    let sky_hit = tool_picker
        .pick(ray)
        .expect("tool-brush mode must pick skybox ceiling");
    assert!(
        matches!(sky_hit, PickHit::BlockFace { ref block_id, .. } if block_id == "starter_sky_ceiling"),
        "expected starter_sky_ceiling hit in tool-brush mode, got {sky_hit:?}"
    );

    // 2. `show_tool_brushes = true` emits translucent skybox overlay geometry (still non-blocking).
    let tool_mesh = SceneMeshBuilder::build_with_options(
        map,
        &SelectionState::default(),
        &OverlayState::default(),
        &std::collections::BTreeMap::new(),
        &std::collections::BTreeMap::new(),
        false,
        true,
    );
    assert!(
        !tool_mesh.overlay_solid_indices.is_empty(),
        "tool-brush edit mode must emit translucent overlay quads for skybox brushes"
    );

    // 3. Render real Empires skybox cubemap + translucent Tool-Brush Edit Mode QA PNGs.
    let Some(mut offscreen) = create_offscreen_or_skip_on_wine() else {
        return;
    };
    let catalog = global_asset_catalog();
    let skies = catalog.list_skyboxes();
    assert!(!skies.is_empty(), "catalog must list available skyboxes");

    let chosen_sky = if skies.iter().any(|s| s == "empsky_day1") {
        "empsky_day1"
    } else {
        "sky_day01_01"
    };
    let sky_upload = catalog
        .load_skybox_cubemap(chosen_sky)
        .map(|d| SkyboxUpload {
            skyname: d.skyname,
            face_size: d.face_size,
            faces_rgba8: d.faces_rgba8,
        });

    let mut sel = SelectionState::default();
    sel.selected_blocks.insert("starter_sky_north".to_owned());
    let mut cam = Camera::default_for(ViewKind::Perspective3D);
    cam.look_at(
        DVec3::new(-4800.0, -5600.0, 2600.0),
        DVec3::new(0.0, 0.0, 600.0),
    );
    let png_tools = offscreen
        .render_map_png(
            map,
            &cam,
            &RenderOptions {
                width: 1280,
                height: 720,
                selection: sel,
                skybox: sky_upload.clone(),
                show_tool_brushes: true,
                ..RenderOptions::default()
            },
        )
        .expect("render tools-edit + skybox PNG");
    assert!(png_tools.len() > 25_000);

    if let Some(dir) = std::env::var("OMNI_VISUAL_QA_DIR").ok().map(PathBuf::from) {
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join("empires_starter_tools_edit.png"), &png_tools)
            .expect("write tools-edit PNG");

        // Also switch starter worldspawn `skyname` via Undoable Command::Set and capture via LookProvider!
        let mut props = std::collections::BTreeMap::new();
        props.insert("skyname".to_owned(), chosen_sky.to_owned());
        session
            .apply(&[omni_session::Command::Set {
                target: "world".to_owned(),
                properties: props,
                remove: Vec::new(),
            }])
            .expect("set skyname");
        let provider = ViewLookProvider::new();
        provider
            .capture(
                session.map(),
                &BTreeSet::new(),
                &BTreeSet::new(),
                &[],
                &LookRequest {
                    view: "3d".to_owned(),
                    width: 1280,
                    height: 720,
                    from: Some([-1400.0, -1400.0, 220.0]),
                    at: Some([-2850.0, 500.0, 520.0]),
                    out_path: Some(
                        dir.join("empires_skybox_horizon.png")
                            .to_string_lossy()
                            .into_owned(),
                    ),
                    ..LookRequest::default()
                },
            )
            .expect("render skybox horizon PNG");
    }
}
