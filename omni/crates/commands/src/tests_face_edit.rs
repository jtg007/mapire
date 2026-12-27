use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use omni_map::{
    Block, Entity, Face, JustifyMode, Map, UvAlignMode, evaluate_face_uv, face_luxel_dimensions,
};

use crate::{
    ArchShapeParams, BlockSpec, Command, FaceRef, FaceSelector, History, PositionSpec,
    SurfaceOpKind, canonical_map_hash,
};

fn box_cmd(name: &str, origin: [f64; 3], size: [f64; 3], material: &str) -> Command {
    Command::Block {
        name: Some(name.to_string()),
        shape: BlockSpec::Box {
            origin: PositionSpec::Absolute(origin),
            size,
            material: Some(material.to_string()),
        },
    }
}

fn face_ref(target: impl Into<String>, cardinal: &str) -> FaceRef {
    FaceRef {
        target: target.into(),
        face: Some(FaceSelector::Cardinal(cardinal.to_string())),
    }
}

fn default_face_edit(targets: Vec<FaceRef>) -> Command {
    Command::FaceEdit {
        targets,
        material: None,
        u_scale: None,
        v_scale: None,
        u_offset: None,
        v_offset: None,
        rotation: None,
        align: None,
        justify: None,
        treat_as_one: false,
        lightmap_scale: None,
        smoothing_groups: None,
        hotspot: false,
        tex_size: Some([256, 256]),
    }
}

fn find_face(block: &Block, normal_dir: DVec3) -> &Face {
    block
        .faces
        .iter()
        .find(|f| f.plane.normal.dot(normal_dir) > 0.7)
        .expect("matching face")
}

fn side_ids(entity: &Entity) -> Vec<u64> {
    entity
        .properties
        .get("sides")
        .map(|s| s.split_whitespace().map(|t| t.parse().unwrap()).collect())
        .unwrap_or_default()
}

fn block_with_side_ids(id: &str, min: [f64; 3], max: [f64; 3], start_side: u64) -> Block {
    let mut b =
        Block::from_aabb(id, DVec3::from_array(min), DVec3::from_array(max), "WALL").unwrap();
    for (i, face) in b.faces.iter_mut().enumerate() {
        face.vmf_side_id = Some(start_side + i as u64);
    }
    b
}

fn overlay_entity(id: &str, sides: &[u64]) -> Entity {
    let mut e = Entity::point(id, "info_overlay");
    let joined = sides
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    e.properties.insert("sides".to_string(), joined);
    e
}

fn map_face_side_ids(map: &Map) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    for b in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| &e.blocks))
    {
        for f in &b.faces {
            if let Some(id) = f.vmf_side_id {
                out.insert(id);
            }
        }
    }
    out
}

#[test]
fn face_edit_transforms_justify_hotspot_and_entity_children() {
    let (h1, out1) = History::new(Map::new())
        .apply(&[
            box_cmd("w_left", [0.0, 0.0, 0.0], [128.0, 32.0, 128.0], "DEV/A"),
            box_cmd("w_right", [128.0, 0.0, 0.0], [128.0, 32.0, 128.0], "DEV/A"),
        ])
        .unwrap();
    let (left_id, right_id) = (out1.created_ids[0].clone(), out1.created_ids[1].clone());
    let (h2, out2) = h1
        .apply(&[Command::TieToEntity {
            targets: vec![right_id.clone()],
            classname: "func_detail".to_string(),
            name: Some("detail_r".to_string()),
            properties: BTreeMap::new(),
            target_entity: None,
        }])
        .unwrap();
    let ent_id = out2.created_ids[0].clone();

    let (h3, out3) = h2
        .apply(&[Command::FaceEdit {
            targets: vec![face_ref(&left_id, "north"), face_ref(&right_id, "north")],
            material: Some("CONCRETE/WALL".to_string()),
            u_scale: Some(0.5),
            v_scale: Some(0.25),
            u_offset: Some(12.0),
            v_offset: Some(8.0),
            rotation: Some(30.0),
            align: Some(UvAlignMode::Face),
            justify: None,
            treat_as_one: false,
            lightmap_scale: Some(0),
            smoothing_groups: Some(0b1010),
            hotspot: false,
            tex_size: Some([256, 256]),
        }])
        .unwrap();
    assert!(out3.modified_ids.contains(&left_id));
    assert!(out3.modified_ids.contains(&ent_id));

    for f in [
        find_face(&h3.map().blocks[0], DVec3::Y),
        find_face(&h3.map().entities[0].blocks[0], DVec3::Y),
    ] {
        assert_eq!(f.material, "CONCRETE/WALL");
        assert!((f.u_axis.scale - 0.5).abs() < 1e-9);
        assert!((f.v_axis.scale - 0.25).abs() < 1e-9);
        assert!((f.u_axis.offset - 12.0).abs() < 1e-9);
        assert!((f.v_axis.offset - 8.0).abs() < 1e-9);
        assert!((f.rotation - 30.0).abs() < 1e-9);
        assert_eq!(f.lightmap_scale, 1);
        assert_eq!(f.smoothing_groups, 0b1010);
    }

    let mut cur = h3;
    for mode in [
        JustifyMode::Left,
        JustifyMode::Right,
        JustifyMode::Top,
        JustifyMode::Bottom,
        JustifyMode::Center,
        JustifyMode::Fit,
    ] {
        let mut cmd = default_face_edit(vec![face_ref(&left_id, "north")]);
        if let Command::FaceEdit { align, justify, .. } = &mut cmd {
            *align = Some(UvAlignMode::World);
            *justify = Some(mode);
        }
        cur = cur.apply(&[cmd]).unwrap().0;
    }

    let mut fit_one = default_face_edit(vec![
        face_ref(&left_id, "north"),
        face_ref(&right_id, "north"),
    ]);
    if let Command::FaceEdit {
        align,
        justify,
        treat_as_one,
        ..
    } = &mut fit_one
    {
        *align = Some(UvAlignMode::World);
        *justify = Some(JustifyMode::Fit);
        *treat_as_one = true;
    }
    let (h_fit, _) = cur.apply(&[fit_one]).unwrap();
    let fl = find_face(&h_fit.map().blocks[0], DVec3::Y);
    let fr = find_face(&h_fit.map().entities[0].blocks[0], DVec3::Y);
    // Seen from the north, the picture starts at the largest x. Otherwise lettering is mirrored.
    assert!((evaluate_face_uv(fl, DVec3::new(0.0, 32.0, 0.0), [256.0; 2])[0] - 1.0).abs() < 1e-6);
    assert!((evaluate_face_uv(fr, DVec3::new(256.0, 32.0, 0.0), [256.0; 2])[0] - 0.0).abs() < 1e-6);
    assert!((fl.u_axis.scale - fr.u_axis.scale).abs() < 1e-9);

    let mut hot_cmd = default_face_edit(vec![face_ref(&left_id, "north")]);
    if let Command::FaceEdit {
        hotspot, tex_size, ..
    } = &mut hot_cmd
    {
        *hotspot = true;
        *tex_size = Some([512, 512]);
    }
    let (h_hot, _) = h_fit.apply(&[hot_cmd]).unwrap();
    let f_hot = find_face(&h_hot.map().blocks[0], DVec3::Y);
    assert!((f_hot.u_axis.scale - 0.25).abs() > 1e-6 || f_hot.v_axis.offset.abs() > 1e-6);
}

#[test]
fn wrap_face_uv_matches_corner_and_slope_and_supports_planar() {
    let (h1, _) = History::new(Map::new())
        .apply(&[
            box_cmd("corner", [0.0, 0.0, 0.0], [128.0, 128.0, 128.0], "BRICK/A"),
            Command::ArchShape {
                name: Some("ramp".to_string()),
                origin: PositionSpec::absolute(128.0, 0.0, 0.0),
                shape: ArchShapeParams::Wedge {
                    size: [128.0, 128.0, 64.0],
                },
                yaw_deg: 0.0,
                material: Some("STONE/B".to_string()),
                tie_to_detail: false,
            },
            Command::FaceEdit {
                targets: vec![face_ref("corner", "north")],
                material: Some("BRICK/TRIM".to_string()),
                u_scale: Some(0.375),
                v_scale: Some(0.25),
                u_offset: Some(19.0),
                v_offset: Some(-7.0),
                rotation: Some(15.0),
                align: Some(UvAlignMode::Face),
                justify: None,
                treat_as_one: false,
                lightmap_scale: Some(16),
                smoothing_groups: None,
                hotspot: false,
                tex_size: None,
            },
        ])
        .unwrap();

    let (h2, _) = h1
        .apply(&[Command::WrapFaceUv {
            source: face_ref("corner", "north"),
            target: face_ref("corner", "east"),
            planar: false,
        }])
        .unwrap();
    let corner = h2
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("corner"))
        .unwrap();
    let shared_pt = DVec3::new(128.0, 128.0, 64.0);
    let uv_s = evaluate_face_uv(find_face(corner, DVec3::Y), shared_pt, [256.0; 2]);
    let uv_d = evaluate_face_uv(find_face(corner, DVec3::X), shared_pt, [256.0; 2]);
    assert!((uv_s[0] - uv_d[0]).abs() < 1e-9 && (uv_s[1] - uv_d[1]).abs() < 1e-9);
    assert_eq!(find_face(corner, DVec3::X).material, "BRICK/TRIM");

    let ramp_blk = h2
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("ramp"))
        .unwrap();
    let slope_idx = ramp_blk
        .faces
        .iter()
        .position(|f| {
            (f.plane.normal.x.abs() > 0.2 || f.plane.normal.y.abs() > 0.2)
                && f.plane.normal.z.abs() > 0.2
        })
        .expect("wedge slope");
    let slope_ref = FaceRef {
        target: ramp_blk.id.clone(),
        face: Some(FaceSelector::Index(slope_idx)),
    };
    fn by_id<'a>(m: &'a Map, id: &str) -> &'a Block {
        m.blocks.iter().find(|b| b.id == id).unwrap()
    }
    let (h3, _) = h2
        .apply(&[Command::WrapFaceUv {
            source: face_ref("corner", "north"),
            target: slope_ref.clone(),
            planar: false,
        }])
        .unwrap();
    let src_n3 = find_face(by_id(h3.map(), &corner.id), DVec3::Y);
    let dst_s3 = &by_id(h3.map(), &ramp_blk.id).faces[slope_idx];
    assert_eq!(dst_s3.material, "BRICK/TRIM");
    let (n1, d1) = (src_n3.plane.normal, src_n3.plane.distance);
    let (n2, d2) = (dst_s3.plane.normal, dst_s3.plane.distance);
    let c12 = n1.cross(n2);
    let edge_pt = (d1 * n2 - d2 * n1).cross(c12) / c12.length_squared();
    let uv_rs = evaluate_face_uv(src_n3, edge_pt, [256.0; 2]);
    let uv_rd = evaluate_face_uv(dst_s3, edge_pt, [256.0; 2]);
    assert!((uv_rs[0] - uv_rd[0]).abs() < 1e-9 && (uv_rs[1] - uv_rd[1]).abs() < 1e-9);
    let mut rot = default_face_edit(vec![slope_ref.clone()]);
    if let Command::FaceEdit { rotation, .. } = &mut rot {
        *rotation = Some(45.0);
    }
    let (h_rot, _) = h3.apply(&[rot]).unwrap();
    let rf = &by_id(h_rot.map(), &ramp_blk.id).faces[slope_idx];
    assert!(rf.u_axis.axis.dot(n2).abs() < 1e-9 && rf.v_axis.axis.dot(n2).abs() < 1e-9);
    let (h4, _) = h2
        .apply(&[Command::WrapFaceUv {
            source: face_ref("corner", "north"),
            target: slope_ref,
            planar: true,
        }])
        .unwrap();
    let src_n = find_face(by_id(h4.map(), &corner.id), DVec3::Y);
    let dst_4 = &by_id(h4.map(), &ramp_blk.id).faces[slope_idx];
    assert!((dst_4.u_axis.axis - src_n.u_axis.axis).length() < 1e-9);
    assert!((dst_4.v_axis.axis - src_n.v_axis.axis).length() < 1e-9);
}

#[test]
fn surface_ops_auto_smooth_lightmap_nodraw_and_replace_material() {
    let (h1, _) = History::new(Map::new())
        .apply(&[
            box_cmd("sharp_box", [0.0, 0.0, 0.0], [128.0; 3], "DEV/WALL"),
            Command::ArchShape {
                name: Some("cyl".to_string()),
                origin: PositionSpec::absolute(512.0, 0.0, 0.0),
                shape: ArchShapeParams::Cylinder {
                    radius_hu: 64.0,
                    height_hu: 128.0,
                    sides: 12,
                    hollow_thickness_hu: None,
                },
                yaw_deg: 0.0,
                material: Some("METAL/PIPE".to_string()),
                tie_to_detail: false,
            },
            box_cmd(
                "big_floor",
                [0.0, 512.0, 0.0],
                [4096.0, 4096.0, 16.0],
                "FLOOR/A",
            ),
            box_cmd(
                "big_roof",
                [0.0, 512.0, 512.0],
                [4096.0, 4096.0, 16.0],
                "ROOF/A",
            ),
            box_cmd("abut_a", [5000.0, 0.0, 0.0], [64.0; 3], "BRICK/A"),
            box_cmd("abut_b", [5064.0, 0.0, 0.0], [64.0; 3], "BRICK/A"),
        ])
        .unwrap();

    let (h2, _) = h1
        .apply(&[Command::SurfaceOp {
            op: SurfaceOpKind::AutoSmooth {
                targets: Vec::new(),
                max_angle_deg: 45.0,
            },
        }])
        .unwrap();
    let sharp = h2
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("sharp_box"))
        .unwrap();
    assert!(sharp.faces.iter().all(|f| f.smoothing_groups == 0));
    let cyl_smoothed = h2
        .map()
        .blocks
        .iter()
        .filter(|b| b.name.as_deref().is_some_and(|n| n.starts_with("cyl")))
        .flat_map(|b| &b.faces)
        .filter(|f| f.smoothing_groups != 0)
        .count();
    assert!(cyl_smoothed >= 6);

    let (h3, out3) = h2
        .apply(&[Command::SurfaceOp {
            op: SurfaceOpKind::OptimizeLightmaps64p,
        }])
        .unwrap();
    assert!(!out3.modified_ids.is_empty());
    for nm in ["big_floor", "big_roof"] {
        let blk = h3
            .map()
            .blocks
            .iter()
            .find(|b| b.name.as_deref() == Some(nm))
            .unwrap();
        let rec = blk.reconstruct().unwrap();
        for rf in &rec.faces {
            let (lu, lv) = face_luxel_dimensions(&blk.faces[rf.face_index], &rf.vertices);
            assert!(
                lu <= 126.0 + 1e-6 && lv <= 126.0 + 1e-6,
                "{nm} ({lu}, {lv})"
            );
        }
    }

    let (h4, out4) = h3
        .apply(&[Command::SurfaceOp {
            op: SurfaceOpKind::NodrawHiddenFaces {
                targets: vec!["abut_a".to_string(), "abut_b".to_string()],
            },
        }])
        .unwrap();
    assert_eq!(out4.modified_ids.len(), 2);
    let abut_a = h4
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("abut_a"))
        .unwrap();
    assert_eq!(find_face(abut_a, DVec3::X).material, "TOOLS/TOOLSNODRAW");
    assert_eq!(find_face(abut_a, -DVec3::X).material, "BRICK/A");

    let (h5, _) = h4
        .apply(&[
            Command::SurfaceOp {
                op: SurfaceOpKind::ReplaceMaterial {
                    find: "dev/".to_string(),
                    replace: "CONCRETE/NEW".to_string(),
                    targets: Vec::new(),
                    exact: false,
                },
            },
            Command::SurfaceOp {
                op: SurfaceOpKind::ReplaceMaterial {
                    find: "concrete/new".to_string(),
                    replace: "STONE/EXACT".to_string(),
                    targets: Vec::new(),
                    exact: true,
                },
            },
        ])
        .unwrap();
    assert!(
        h5.map()
            .blocks
            .iter()
            .find(|b| b.name.as_deref() == Some("sharp_box"))
            .unwrap()
            .faces
            .iter()
            .all(|f| f.material == "STONE/EXACT")
    );
}

#[test]
fn texture_lock_scale_lock_and_serde_defaults() {
    let mv_json = serde_json::to_string(&Command::Move {
        target: "b-1".to_string(),
        delta: Some([16.0, 0.0, 0.0]),
        to: None,
        texture_lock: false,
    })
    .unwrap();
    assert!(!mv_json.contains("texture_lock"));

    let (h1, _) = History::new(Map::new())
        .apply(&[box_cmd("crate", [0.0; 3], [64.0; 3], "DEV/A")])
        .unwrap();
    let corner = DVec3::new(0.0, 64.0, 64.0);
    let uv0 = evaluate_face_uv(find_face(&h1.map().blocks[0], DVec3::Y), corner, [256.0; 2]);
    let delta = DVec3::new(128.0, 32.0, 16.0);
    let (h2, _) = h1
        .apply(&[Command::Move {
            target: "crate".to_string(),
            delta: Some(delta.to_array()),
            to: None,
            texture_lock: true,
        }])
        .unwrap();
    let uv1 = evaluate_face_uv(
        find_face(&h2.map().blocks[0], DVec3::Y),
        corner + delta,
        [256.0; 2],
    );
    assert!((uv0[0] - uv1[0]).abs() < 1e-9 && (uv0[1] - uv1[1]).abs() < 1e-9);

    let s0 = find_face(&h2.map().blocks[0], DVec3::X).v_axis.scale;
    let (h3, _) = h2
        .apply(&[Command::ExtrudeFace {
            target: "crate".to_string(),
            face: FaceSelector::Cardinal("top".to_string()),
            delta: 64.0,
            texture_lock: true,
            scale_lock: true,
        }])
        .unwrap();
    let s1 = find_face(&h3.map().blocks[0], DVec3::X).v_axis.scale;
    assert!((s1 - s0 * 2.0).abs() < 1e-6);
}

#[test]
fn overlay_sides_inherit_on_clip_and_stamp_opening_and_undo_restores_hash() {
    let mut map = Map::new();
    let wall = block_with_side_ids("b-wall", [0.0, 0.0, 0.0], [256.0, 16.0, 128.0], 10);
    let north_id = find_face(&wall, DVec3::Y).vmf_side_id.unwrap();
    let east_id = find_face(&wall, DVec3::X).vmf_side_id.unwrap();
    map.blocks.push(wall);
    map.entities.push(overlay_entity("e-ov1", &[north_id]));
    map.entities.push(overlay_entity("e-ov2", &[east_id]));

    let h0 = History::new(map);
    let h0_hash = canonical_map_hash(h0.map());
    let cut_pts = [[128.0, 0.0, 0.0], [128.0, 16.0, 0.0], [128.0, 0.0, 128.0]];

    let (h_single, out_single) = h0
        .apply(&[Command::ClipBlock {
            target: "b-wall".to_string(),
            plane_points: cut_pts,
            flip: Some(true),
            cap_material: None,
            keep_both: false,
        }])
        .unwrap();
    assert_eq!(side_ids(&h_single.map().entities[0]), vec![north_id]);
    assert!(side_ids(&h_single.map().entities[1]).is_empty());
    assert!(out_single.modified_ids.contains(&"e-ov2".to_string()));
    assert_eq!(canonical_map_hash(h_single.undo().unwrap().map()), h0_hash);

    let (h_both, out_both) = h0
        .apply(&[Command::ClipBlock {
            target: "b-wall".to_string(),
            plane_points: cut_pts,
            flip: None,
            cap_material: None,
            keep_both: true,
        }])
        .unwrap();
    assert_eq!(h_both.map().blocks.len(), 2);
    assert_eq!(out_both.created_ids.len(), 1);
    let ov1_both = side_ids(&h_both.map().entities[0]);
    assert_eq!(ov1_both.len(), 2);
    assert!(ov1_both.contains(&north_id));
    let live_both = map_face_side_ids(h_both.map());
    assert!(ov1_both.iter().all(|id| live_both.contains(id)));
    assert_eq!(canonical_map_hash(h_both.undo().unwrap().map()), h0_hash);

    // Brush-entity child block keep_both splits inside the same entity and inherits overlay sides.
    let (h_ent, _) = h0
        .apply(&[Command::TieToEntity {
            targets: vec!["b-wall".to_string()],
            classname: "func_detail".to_string(),
            name: None,
            properties: BTreeMap::new(),
            target_entity: None,
        }])
        .unwrap();
    let (h_ent_both, _) = h_ent
        .apply(&[Command::ClipBlock {
            target: "b-wall".to_string(),
            plane_points: cut_pts,
            flip: None,
            cap_material: None,
            keep_both: true,
        }])
        .unwrap();
    let detail = h_ent_both
        .map()
        .entities
        .iter()
        .find(|e| e.classname == "func_detail")
        .unwrap();
    assert_eq!(detail.blocks.len(), 2);
    assert_eq!(side_ids(&h_ent_both.map().entities[0]).len(), 2);

    // StampOpening splits wall into 3 pieces; e-ov1 inherits all 3 coplanar north face IDs.
    let (h_stamp, out_stamp) = h0
        .apply(&[Command::StampOpening {
            targets: vec!["b-wall".to_string()],
            cutter_id: None,
            cutter_box: Some([[96.0, -8.0, 0.0], [160.0, 24.0, 96.0]]),
            delete_cutter: false,
            cap_material: None,
        }])
        .unwrap();
    assert_eq!(out_stamp.created_ids.len(), 3);
    let ov1_stamp = side_ids(&h_stamp.map().entities[0]);
    assert_eq!(ov1_stamp.len(), 3);
    assert!(ov1_stamp.contains(&north_id));
    let live_stamp = map_face_side_ids(h_stamp.map());
    assert!(ov1_stamp.iter().all(|id| live_stamp.contains(id)));
    assert_eq!(canonical_map_hash(h_stamp.undo().unwrap().map()), h0_hash);
}
