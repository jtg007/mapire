use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_map::{Block, Entity, Map};
use omni_view::{
    Camera, GizmoHandle, GizmoMode, OverlayState, PickHit, Ray, SceneMeshBuilder, ScenePicker,
    SelectionState, ViewKind, edge_columns_in_view, find_selected_editable_block,
    pick_block_edge_column_in_view, pick_block_vertex_column_in_view, pick_sub_axis_gizmo_in_view,
    project_world_to_norm, vertex_columns_in_view,
};

fn make_box(id: &str, min: [f64; 3], max: [f64; 3]) -> Block {
    Block::from_aabb(
        id,
        DVec3::from_array(min),
        DVec3::from_array(max),
        "DEV/DEV_MEASUREWALL01A",
    )
    .expect("valid box block")
}

#[test]
fn pick_detailed_returns_sub_block_face_and_normal_for_multi_block_brush_entity() {
    let mut map = Map::new();
    let world = make_box("world_b", [-32.0, -32.0, 0.0], [32.0, 32.0, 64.0]);
    let child_a = make_box("door_left", [128.0, -64.0, 0.0], [160.0, 0.0, 128.0]);
    let child_b = make_box("door_right", [128.0, 0.0, 0.0], [160.0, 64.0, 128.0]);
    map.blocks.push(world);
    map.entities.push(Entity::brush(
        "door_ent",
        "func_door",
        vec![child_a, child_b],
    ));
    map.entities
        .push(Entity::point("lamp", "light").with_property("origin", "240 0 64"));

    let picker = ScenePicker::build(&map, &BTreeSet::new());

    // Hit child_a on its west (-X, face_index 0) face (start beyond world_b at x=32).
    let ray_a = Ray {
        origin: DVec3::new(64.0, -32.0, 64.0),
        dir: DVec3::X,
    };
    let det_a = picker
        .pick_detailed(ray_a)
        .expect("should hit door_left west face");
    assert!(matches!(
        &det_a.hit,
        PickHit::Entity { entity_id, .. } if entity_id == "door_ent"
    ));
    assert_eq!(det_a.brush_block_id.as_deref(), Some("door_left"));
    assert_eq!(det_a.brush_face_index, Some(0));
    let n_a = det_a.surface_normal.expect("brush surface normal");
    assert!((n_a + DVec3::X).length() < 1e-6);
    assert_eq!(picker.pick(ray_a), Some(det_a.hit));

    // Hit child_b on its top (+Z, face_index 5) face.
    let ray_b = Ray {
        origin: DVec3::new(144.0, 32.0, 300.0),
        dir: -DVec3::Z,
    };
    let det_b = picker
        .pick_detailed(ray_b)
        .expect("should hit door_right top face");
    assert!(matches!(
        &det_b.hit,
        PickHit::Entity { entity_id, .. } if entity_id == "door_ent"
    ));
    assert_eq!(det_b.brush_block_id.as_deref(), Some("door_right"));
    assert_eq!(det_b.brush_face_index, Some(5));
    let n_b = det_b.surface_normal.expect("brush surface normal");
    assert!((n_b - DVec3::Z).length() < 1e-6);

    // Slice below Z=128 skips the top face of child_b and hits its bottom (-Z, face 4) face.
    let det_cut = picker
        .pick_detailed_with_cut_z(ray_b, Some(64.0))
        .expect("should hit door_right bottom face under cut_z");
    assert_eq!(det_cut.brush_block_id.as_deref(), Some("door_right"));
    assert_eq!(det_cut.brush_face_index, Some(4));
    assert!((det_cut.surface_normal.expect("cut_z normal") + DVec3::Z).length() < 1e-6);

    // World block returns BlockFace metadata with brush_block_id == None.
    let ray_w = Ray {
        origin: DVec3::new(0.0, 0.0, 200.0),
        dir: -DVec3::Z,
    };
    let det_w = picker
        .pick_detailed(ray_w)
        .expect("should hit world_b top face");
    assert!(matches!(
        &det_w.hit,
        PickHit::BlockFace { block_id, face_index: 5, .. } if block_id == "world_b"
    ));
    assert_eq!(det_w.brush_block_id, None);
    assert_eq!(det_w.brush_face_index, Some(5));
    assert!((det_w.surface_normal.expect("world normal") - DVec3::Z).length() < 1e-6);

    // Point entity OBB carries no brush block/face/normal metadata.
    let ray_pt = Ray {
        origin: DVec3::new(240.0, 0.0, 200.0),
        dir: -DVec3::Z,
    };
    let det_pt = picker.pick_detailed(ray_pt).expect("should hit lamp");
    assert!(matches!(
        &det_pt.hit,
        PickHit::Entity { entity_id, .. } if entity_id == "lamp"
    ));
    assert_eq!(det_pt.brush_block_id, None);
    assert_eq!(det_pt.brush_face_index, None);
    assert_eq!(det_pt.surface_normal, None);
}

#[test]
fn vertex_and_edge_columns_group_in_ortho_and_stay_single_in_perspective() {
    let block = make_box("box", [-64.0, -32.0, 0.0], [64.0, 32.0, 96.0]);

    // Perspective3D keeps all 8 vertices and 12 edges as individual non-columns.
    let mut persp = Camera::default_for(ViewKind::Perspective3D);
    persp.look_at(
        DVec3::new(-220.0, -180.0, 180.0),
        DVec3::new(0.0, 0.0, 48.0),
    );
    let pv = vertex_columns_in_view(&persp, &block);
    assert_eq!(pv.len(), 8);
    assert!(pv.iter().all(|c| !c.is_column && c.indices.len() == 1));
    let pe = edge_columns_in_view(&persp, &block);
    assert_eq!(pe.len(), 12);
    assert!(pe.iter().all(|c| !c.is_column && c.edge_indices.len() == 1));

    // All 3 Ortho views collapse 8 vertices -> 4 2-vertex front-to-back columns,
    // and 12 edges -> 8 columns (4 stacked pairs + 4 end-on edges), all with is_column == true.
    for view in [ViewKind::TopXY, ViewKind::FrontXZ, ViewKind::SideYZ] {
        let cam = Camera::new_ortho(view, DVec3::new(0.0, 0.0, 48.0), 200.0);
        let (fwd, _, _) = cam.basis();

        let vcols = vertex_columns_in_view(&cam, &block);
        assert_eq!(vcols.len(), 4, "expected 4 vertex columns in {view:?}");
        for col in &vcols {
            assert!(col.is_column, "vertex column flag in {view:?}");
            assert_eq!(col.indices.len(), 2);
            assert_eq!(col.points.len(), 2);
            assert_eq!(col.front_point, col.points[0]);
            let d0 = (col.points[0] - cam.position).dot(fwd);
            let d1 = (col.points[1] - cam.position).dot(fwd);
            assert!(d0 < d1, "vertices must be sorted front-to-back in {view:?}");
        }

        let ecols = edge_columns_in_view(&cam, &block);
        assert_eq!(ecols.len(), 8, "expected 8 edge columns in {view:?}");
        assert!(ecols.iter().all(|c| c.is_column));
        let stacked_count = ecols.iter().filter(|c| c.edge_indices.len() == 2).count();
        let end_on_count = ecols.iter().filter(|c| c.edge_indices.len() == 1).count();
        assert_eq!(stacked_count, 4, "4 stacked edge pairs in {view:?}");
        assert_eq!(end_on_count, 4, "4 end-on edges in {view:?}");
        for col in ecols.iter().filter(|c| c.edge_indices.len() == 2) {
            assert_eq!(col.endpoints.len(), 4, "4 unique endpoints in pair");
        }
        for col in ecols.iter().filter(|c| c.edge_indices.len() == 1) {
            assert_eq!(col.endpoints.len(), 2, "2 unique endpoints in end-on edge");
        }
    }
}

#[test]
fn picks_vertex_and_edge_columns_with_single_only_and_segment_fallback() {
    let block = make_box("wide", [-128.0, -64.0, 0.0], [128.0, 64.0, 96.0]);
    let top = Camera::new_ortho(ViewKind::TopXY, DVec3::new(0.0, 0.0, 48.0), 200.0);

    let corner_norm =
        project_world_to_norm(&top, DVec3::new(128.0, 64.0, 96.0), 1.0).expect("corner norm");
    let both = pick_block_vertex_column_in_view(&top, corner_norm, 1.0, 600.0, &block, false)
        .expect("vertex column hit");
    assert!(both.is_column);
    assert_eq!(both.indices.len(), 2);
    assert!((both.front_point.z - 96.0).abs() < 1e-6);
    assert!((both.points[1].z - 0.0).abs() < 1e-6);

    let front_only = pick_block_vertex_column_in_view(&top, corner_norm, 1.0, 600.0, &block, true)
        .expect("single vertex hit");
    assert!(!front_only.is_column);
    assert_eq!(front_only.indices.len(), 1);
    assert_eq!(front_only.points.len(), 1);
    assert!((front_only.front_point.z - 96.0).abs() < 1e-6);

    // Pick along a long north edge far away from its midpoint (exercises segment fallback).
    let edge_off_mid =
        project_world_to_norm(&top, DVec3::new(80.0, 64.0, 96.0), 1.0).expect("edge norm");
    let edge_both = pick_block_edge_column_in_view(&top, edge_off_mid, 1.0, 600.0, &block, false)
        .expect("edge segment fallback hit");
    assert!(edge_both.is_column);
    assert_eq!(edge_both.edge_indices.len(), 2);
    assert!((edge_both.front_a.z - 96.0).abs() < 1e-6);
    assert!((edge_both.front_b.z - 96.0).abs() < 1e-6);

    let edge_single = pick_block_edge_column_in_view(&top, edge_off_mid, 1.0, 600.0, &block, true)
        .expect("single edge hit");
    assert!(!edge_single.is_column);
    assert_eq!(edge_single.edge_indices.len(), 1);
    assert_eq!(edge_single.endpoints.len(), 2);
}

#[test]
fn pick_sub_axis_gizmo_hits_sub_axis_z_in_3d_and_skips_in_top_xy() {
    assert_eq!(GizmoHandle::SubAxisX.sub_axis_dir(), Some(DVec3::X));
    assert_eq!(GizmoHandle::SubAxisY.sub_axis_dir(), Some(DVec3::Y));
    assert_eq!(GizmoHandle::SubAxisZ.sub_axis_dir(), Some(DVec3::Z));
    assert_eq!(GizmoHandle::AxisX.sub_axis_dir(), None);

    let anchor = DVec3::new(32.0, 16.0, 64.0);
    let r = 80.0;

    let mut persp = Camera::default_for(ViewKind::Perspective3D);
    persp.look_at(
        DVec3::new(-180.0, -160.0, 120.0),
        DVec3::new(32.0, 16.0, 64.0),
    );
    let z_pt = anchor + DVec3::Z * (r * 0.45);
    let z_norm = project_world_to_norm(&persp, z_pt, 16.0 / 9.0).expect("z_norm");
    assert_eq!(
        pick_sub_axis_gizmo_in_view(&persp, z_norm, 16.0 / 9.0, 720.0, anchor, r),
        Some(GizmoHandle::SubAxisZ)
    );

    let x_pt = anchor + DVec3::X * (r * 0.45);
    let x_norm = project_world_to_norm(&persp, x_pt, 16.0 / 9.0).expect("x_norm");
    assert_eq!(
        pick_sub_axis_gizmo_in_view(&persp, x_norm, 16.0 / 9.0, 720.0, anchor, r),
        Some(GizmoHandle::SubAxisX)
    );

    // In TopXY, SubAxisZ is collinear with the view ray and must be skipped.
    let top = Camera::new_ortho(ViewKind::TopXY, anchor, 160.0);
    let top_z_norm = project_world_to_norm(&top, z_pt, 1.0).expect("top_z_norm");
    assert_ne!(
        pick_sub_axis_gizmo_in_view(&top, top_z_norm, 1.0, 600.0, anchor, r),
        Some(GizmoHandle::SubAxisZ)
    );
    let top_y_norm = project_world_to_norm(&top, anchor + DVec3::Y * (r * 0.45), 1.0).unwrap();
    assert_eq!(
        pick_sub_axis_gizmo_in_view(&top, top_y_norm, 1.0, 600.0, anchor, r),
        Some(GizmoHandle::SubAxisY)
    );
}

#[test]
fn editable_block_resolution_and_scene_gizmos_work_on_brush_entities() {
    let mut map = Map::new();
    let world_b = make_box("world_b", [-128.0, -32.0, 0.0], [-64.0, 32.0, 64.0]);
    let ent_b0 = make_box("ent_b0", [0.0, -32.0, 0.0], [64.0, 32.0, 64.0]);
    let ent_b1 = make_box("ent_b1", [64.0, -32.0, 0.0], [128.0, 32.0, 64.0]);
    map.blocks.push(world_b);
    map.entities.push(Entity::brush(
        "brush_e",
        "func_detail",
        vec![ent_b0, ent_b1],
    ));
    map.entities
        .push(Entity::point("pt_e", "light").with_property("origin", "0 0 128"));

    // 1. Single world block.
    let sel_world = SelectionState {
        selected_blocks: BTreeSet::from(["world_b".to_owned()]),
        ..Default::default()
    };
    assert_eq!(
        find_selected_editable_block(&map, &sel_world).map(|b| b.id.as_str()),
        Some("world_b")
    );

    // 2. Single brush entity defaults to blocks[0].
    let sel_ent = SelectionState {
        selected_entities: BTreeSet::from(["brush_e".to_owned()]),
        ..Default::default()
    };
    assert_eq!(
        find_selected_editable_block(&map, &sel_ent).map(|b| b.id.as_str()),
        Some("ent_b0")
    );

    // 3. Single brush entity + matching child block prefers that child.
    let sel_ent_child = SelectionState {
        selected_entities: BTreeSet::from(["brush_e".to_owned()]),
        selected_blocks: BTreeSet::from(["ent_b1".to_owned()]),
        ..Default::default()
    };
    assert_eq!(
        find_selected_editable_block(&map, &sel_ent_child).map(|b| b.id.as_str()),
        Some("ent_b1")
    );

    // 4. Child block ID selected directly without entity ID.
    let sel_child_only = SelectionState {
        selected_blocks: BTreeSet::from(["ent_b1".to_owned()]),
        ..Default::default()
    };
    assert_eq!(
        find_selected_editable_block(&map, &sel_child_only).map(|b| b.id.as_str()),
        Some("ent_b1")
    );

    // 5. Point entity or unrelated multi-selection returns None.
    let sel_pt = SelectionState {
        selected_entities: BTreeSet::from(["pt_e".to_owned()]),
        ..Default::default()
    };
    assert!(find_selected_editable_block(&map, &sel_pt).is_none());
    let sel_mixed = SelectionState {
        selected_entities: BTreeSet::from(["brush_e".to_owned()]),
        selected_blocks: BTreeSet::from(["world_b".to_owned()]),
        ..Default::default()
    };
    assert!(find_selected_editable_block(&map, &sel_mixed).is_none());

    // 6. SceneMeshBuilder emits Block-Cage face glow on brush entities.
    let cage_overlays = OverlayState {
        gizmo_mode: GizmoMode::Universal,
        active_gizmo: Some(GizmoHandle::FaceResize(5)),
        render_3d_gizmo_handles: false,
        ..Default::default()
    };
    let cage_mesh =
        SceneMeshBuilder::build(&map, &sel_ent, &cage_overlays, &BTreeMap::new(), false);
    assert!(
        !cage_mesh.gizmo_blend_indices.is_empty(),
        "expected translucent Block-Cage face glow on selected brush entity"
    );

    // 7. SceneMeshBuilder emits Vertex handles & deform preview wireframe on brush sub-block.
    let vert_overlays = OverlayState {
        gizmo_mode: GizmoMode::Vertex,
        render_3d_gizmo_handles: true,
        deform_preview_moves: vec![([128.0, 32.0, 64.0], [160.0, 32.0, 96.0])],
        ..Default::default()
    };
    let vert_mesh = SceneMeshBuilder::build(
        &map,
        &sel_ent_child,
        &vert_overlays,
        &BTreeMap::new(),
        false,
    );
    assert!(
        !vert_mesh.gizmo_solid_indices.is_empty(),
        "expected 3D vertex handle geometry on brush entity sub-block"
    );
    let has_deformed_corner = vert_mesh
        .gizmo_line_vertices
        .iter()
        .any(|v| (v.position[0] - 160.0).abs() < 0.01 && (v.position[2] - 96.0).abs() < 0.01);
    assert!(
        has_deformed_corner,
        "expected deformed preview wireframe corner (160, 32, 96) on brush entity sub-block"
    );
    let child_only_mesh = SceneMeshBuilder::build(
        &map,
        &sel_child_only,
        &vert_overlays,
        &BTreeMap::new(),
        false,
    );
    assert!(
        child_only_mesh
            .gizmo_line_vertices
            .iter()
            .any(|v| (v.position[0] - 160.0).abs() < 0.01 && (v.position[2] - 96.0).abs() < 0.01),
        "expected deformed preview wireframe when only child block ID is selected"
    );
}
