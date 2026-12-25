use glam::DVec3;
use omni_map::{
    ArchShapeSpec, Block, Entity, Face, HotspotRole, JustifyMode, MAX_SOURCE_LUXELS_PER_FACE, Map,
    Plane, UvAlignMode, UvAxis, align_face_uv, apply_hotspot_uv, auto_smooth_blocks,
    classify_hotspot_role, default_trim_hotspot_layout, evaluate_face_uv, extrude_face_with_locks,
    face_luxel_dimensions, generate_arch_shape, justify_faces, min_safe_lightmap_scale,
    nodraw_hidden_faces, optimize_lightmaps_64p, rotate_face_uv, rotate_face_uv_preserve,
    translate_block_with_texture_lock, wrap_face_uv_edge,
};

const UV_EDGE_EPS: f64 = 1e-9;
const EPS: f64 = 1e-6;

fn approx(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn uv_bounds(face: &Face, verts: &[DVec3], tex: [f64; 2]) -> (f64, f64, f64, f64) {
    verts.iter().fold(
        (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ),
        |(u0, u1, v0, v1), &p| {
            let uv = evaluate_face_uv(face, p, tex);
            (u0.min(uv[0]), u1.max(uv[0]), v0.min(uv[1]), v1.max(uv[1]))
        },
    )
}

fn face_idx_by_normal(blk: &Block, dir: DVec3) -> usize {
    blk.faces
        .iter()
        .position(|f| f.plane.normal.dot(dir) > 0.9)
        .unwrap()
}

fn aabb(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    Block::from_aabb(id, DVec3::from(lo), DVec3::from(hi), mat).unwrap()
}

fn assert_uv_continuous(a: &Face, b: &Face, pts: &[DVec3], tex: [f64; 2]) {
    for &p in pts {
        let ua = evaluate_face_uv(a, p, tex);
        let ub = evaluate_face_uv(b, p, tex);
        assert!(approx(ua[0], ub[0], UV_EDGE_EPS) && approx(ua[1], ub[1], UV_EDGE_EPS));
    }
}

fn quad_verts_xy(x0: f64, y0: f64, x1: f64, y1: f64, z: f64) -> Vec<DVec3> {
    vec![
        DVec3::new(x0, y0, z),
        DVec3::new(x1, y0, z),
        DVec3::new(x1, y1, z),
        DVec3::new(x0, y1, z),
    ]
}

fn vertical_wall_quad_xz(x0: f64, x1: f64, y: f64, z0: f64, z1: f64) -> Vec<DVec3> {
    vec![
        DVec3::new(x0, y, z0),
        DVec3::new(x1, y, z0),
        DVec3::new(x1, y, z1),
        DVec3::new(x0, y, z1),
    ]
}

#[test]
fn align_world_and_face_and_rotate_uv_produce_orthonormal_axes() {
    let slope_n = DVec3::new(0.4, -0.6, 0.7).normalize();
    let mut face = Face::new(
        Plane::from_normal_distance(slope_n, 128.0).unwrap(),
        "BRICK/W",
    );
    face.u_axis.scale = 0.5;
    face.u_axis.offset = 12.0;
    face.v_axis.scale = 0.25;
    face.v_axis.offset = -7.0;
    face.rotation = 33.0;

    align_face_uv(&mut face, UvAlignMode::Face);
    assert_eq!(face.rotation, 0.0);
    assert!(approx(face.u_axis.scale, 0.5, EPS));
    assert!(approx(face.u_axis.offset, 12.0, EPS));
    assert!(approx(face.u_axis.axis.dot(slope_n), 0.0, 1e-12));
    assert!(approx(face.v_axis.axis.dot(slope_n), 0.0, 1e-12));
    assert!(approx(face.u_axis.axis.dot(face.v_axis.axis), 0.0, 1e-12));
    assert!(face.v_axis.axis.z < 0.0);

    rotate_face_uv(&mut face, 45.0, true);
    assert!(approx(face.rotation, 45.0, EPS));
    assert!(approx(face.u_axis.axis.dot(slope_n), 0.0, 1e-12));
    assert!(approx(face.v_axis.axis.dot(slope_n), 0.0, 1e-12));
    assert!(approx(face.u_axis.axis.dot(face.v_axis.axis), 0.0, 1e-12));

    let mut horiz = Face::new(Plane::from_normal_distance(DVec3::Z, 0.0).unwrap(), "FLOOR");
    align_face_uv(&mut horiz, UvAlignMode::Face);
    assert!((horiz.u_axis.axis - DVec3::X).length() < 1e-12);
    assert!((horiz.v_axis.axis - (-DVec3::Y)).length() < 1e-12);

    align_face_uv(&mut face, UvAlignMode::World);
    let (wu, wv) = UvAxis::world_aligned(slope_n);
    assert_eq!(face.rotation, 0.0);
    assert!((face.u_axis.axis - wu.axis).length() < 1e-12);
    assert!((face.v_axis.axis - wv.axis).length() < 1e-12);

    rotate_face_uv(&mut face, 30.0, false);
    assert!(approx(face.rotation, 30.0, EPS));
    assert!(approx(face.u_axis.axis.dot(face.v_axis.axis), 0.0, 1e-12));
}

#[test]
fn justify_all_six_modes_and_treat_as_one() {
    let tex = [256.0, 256.0];
    let verts = quad_verts_xy(64.0, 32.0, 192.0, 96.0, 0.0);
    let base_face = || Face::new(Plane::from_normal_distance(DVec3::Z, 0.0).unwrap(), "DEV/W");

    let mut f = base_face();
    justify_faces(&mut [(&mut f, &verts)], JustifyMode::Left, false, tex);
    assert!(approx(uv_bounds(&f, &verts, tex).0, 0.0, 1e-9));

    let mut f = base_face();
    justify_faces(&mut [(&mut f, &verts)], JustifyMode::Right, false, tex);
    assert!(approx(uv_bounds(&f, &verts, tex).1, 1.0, 1e-9));

    let mut f = base_face();
    justify_faces(&mut [(&mut f, &verts)], JustifyMode::Top, false, tex);
    assert!(approx(uv_bounds(&f, &verts, tex).2, 0.0, 1e-9));

    let mut f = base_face();
    justify_faces(&mut [(&mut f, &verts)], JustifyMode::Bottom, false, tex);
    assert!(approx(uv_bounds(&f, &verts, tex).3, 1.0, 1e-9));

    let mut f = base_face();
    justify_faces(&mut [(&mut f, &verts)], JustifyMode::Center, false, tex);
    let (u0, u1, v0, v1) = uv_bounds(&f, &verts, tex);
    assert!(approx(0.5 * (u0 + u1), 0.5, 1e-9) && approx(0.5 * (v0 + v1), 0.5, 1e-9));

    let mut f = base_face();
    justify_faces(&mut [(&mut f, &verts)], JustifyMode::Fit, false, tex);
    let (u0, u1, v0, v1) = uv_bounds(&f, &verts, tex);
    assert!(approx(u0, 0.0, 1e-9) && approx(u1, 1.0, 1e-9));
    assert!(approx(v0, 0.0, 1e-9) && approx(v1, 1.0, 1e-9));

    // treat_as_one spans both quads seamlessly into [0..1, 0..1].
    let mut f1 = base_face();
    let mut f2 = base_face();
    let v_left = quad_verts_xy(0.0, 0.0, 128.0, 64.0, 0.0);
    let v_right = quad_verts_xy(128.0, 0.0, 384.0, 64.0, 0.0);
    let mut batch = [(&mut f1, v_left.as_slice()), (&mut f2, v_right.as_slice())];
    justify_faces(&mut batch, JustifyMode::Fit, true, tex);
    let seam = DVec3::new(128.0, 32.0, 0.0);
    let uv1 = evaluate_face_uv(&f1, seam, tex);
    let uv2 = evaluate_face_uv(&f2, seam, tex);
    assert!(approx(uv1[0], uv2[0], 1e-12) && approx(uv1[1], uv2[1], 1e-12));
    assert!(approx(
        evaluate_face_uv(&f1, DVec3::new(0.0, 0.0, 0.0), tex)[0],
        0.0,
        1e-9
    ));
    assert!(approx(
        evaluate_face_uv(&f2, DVec3::new(384.0, 0.0, 0.0), tex)[0],
        1.0,
        1e-9
    ));
}

#[test]
fn wrap_face_uv_edge_is_continuous_below_1e9_across_corner_and_slope() {
    let tex = [512.0, 512.0];

    // 90-degree corner meeting at x = 128, y = 256 for arbitrary z.
    let mut src = Face::new(
        Plane::from_normal_distance(DVec3::X, 128.0).unwrap(),
        "BRICK/A",
    );
    src.u_axis = UvAxis::new(DVec3::Y, 17.5, 0.25);
    src.v_axis = UvAxis::new(-DVec3::Z, -4.25, 0.5);
    src.lightmap_scale = 8;

    let mut dst = Face::new(
        Plane::from_normal_distance(DVec3::Y, 256.0).unwrap(),
        "DEV/OLD",
    );
    wrap_face_uv_edge(&src, &mut dst, None, false).unwrap();
    assert_eq!(dst.material, "BRICK/A");
    assert_eq!(dst.lightmap_scale, 8);
    assert!(approx(dst.u_axis.scale, 0.25, 1e-12));
    assert!(approx(dst.v_axis.scale, 0.5, 1e-12));

    let corner_pts: Vec<DVec3> = [0.0, 32.0, 96.75, 256.0, 512.0]
        .into_iter()
        .map(|z| DVec3::new(128.0, 256.0, z))
        .collect();
    assert_uv_continuous(&src, &dst, &corner_pts, tex);

    // Sloped ramp meeting a flat floor along y = 128, z = 0.
    let floor = Face::new(
        Plane::from_normal_distance(DVec3::Z, 0.0).unwrap(),
        "CONC/FLOOR",
    );
    let dir = glam::DVec2::from_angle(35.0_f64.to_radians());
    let ramp_n = DVec3::new(0.0, -dir.y, dir.x).normalize();
    let ramp_anchor = DVec3::new(0.0, 128.0, 0.0);
    let ramp_plane = Plane::from_normal_distance(ramp_n, ramp_n.dot(ramp_anchor)).unwrap();
    let mut ramp = Face::new(ramp_plane, "OLD");
    wrap_face_uv_edge(&floor, &mut ramp, Some(ramp_anchor), false).unwrap();
    let ramp_pts: Vec<DVec3> = [-512.0, -64.0, 0.0, 192.5, 1024.0]
        .into_iter()
        .map(|x| DVec3::new(x, 128.0, 0.0))
        .collect();
    assert_uv_continuous(&floor, &ramp, &ramp_pts, tex);

    // Planar mode copies axes directly for non-collinear slope, falls back cleanly on 90° wall.
    let mut ramp_planar = Face::new(ramp_plane, "OLD");
    wrap_face_uv_edge(&floor, &mut ramp_planar, None, true).unwrap();
    assert_eq!(
        (ramp_planar.u_axis, ramp_planar.v_axis),
        (floor.u_axis, floor.v_axis)
    );

    let mut wall_fallback = Face::new(Plane::from_normal_distance(DVec3::X, 64.0).unwrap(), "OLD");
    wrap_face_uv_edge(&floor, &mut wall_fallback, None, true).unwrap();
    let wall_pts: Vec<DVec3> = [-128.0, 0.0, 256.0]
        .into_iter()
        .map(|y| DVec3::new(64.0, y, 0.0))
        .collect();
    assert_uv_continuous(&floor, &wall_fallback, &wall_pts, tex);
}

#[test]
fn texture_lock_and_scale_lock_preserve_and_stretch_uvs() {
    let tex = [256.0, 256.0];
    let mut blk =
        Block::from_aabb("b", DVec3::ZERO, DVec3::new(128.0, 64.0, 96.0), "BRICK").unwrap();
    let sample = DVec3::new(64.0, 32.0, 96.0);
    let top_idx = blk
        .faces
        .iter()
        .position(|f| f.plane.normal.z > 0.9)
        .unwrap();
    let uv_before = evaluate_face_uv(&blk.faces[top_idx], sample, tex);

    let delta = DVec3::new(100.0, -50.0, 40.0);
    translate_block_with_texture_lock(&mut blk, delta, true).unwrap();
    let uv_after = evaluate_face_uv(&blk.faces[top_idx], sample + delta, tex);
    assert!(approx(uv_before[0], uv_after[0], 1e-12));
    assert!(approx(uv_before[1], uv_after[1], 1e-12));

    // Scale Lock on +X extrusion from width 128 to 256 doubles U scale on side +Y face.
    let mut box_blk =
        Block::from_aabb("s", DVec3::ZERO, DVec3::new(128.0, 64.0, 96.0), "BRICK").unwrap();
    let px_idx = box_blk
        .faces
        .iter()
        .position(|f| f.plane.normal.x > 0.9)
        .unwrap();
    let py_idx = box_blk
        .faces
        .iter()
        .position(|f| f.plane.normal.y > 0.9)
        .unwrap();
    let old_u_scale = box_blk.faces[py_idx].u_axis.scale;
    let old_v_scale = box_blk.faces[py_idx].v_axis.scale;
    let old_end_uv = evaluate_face_uv(&box_blk.faces[py_idx], DVec3::new(128.0, 64.0, 48.0), tex);

    // Tilt UV axis slightly on +X face to verify Texture Lock offsets the extruded face.
    box_blk.faces[px_idx].u_axis = UvAxis::new(DVec3::new(0.6, 0.8, 0.0), 3.0, 0.25);
    let ext_before = evaluate_face_uv(&box_blk.faces[px_idx], DVec3::new(128.0, 32.0, 48.0), tex);

    extrude_face_with_locks(&mut box_blk, px_idx, 128.0, true, true).unwrap();
    assert!(approx(
        box_blk.faces[py_idx].u_axis.scale,
        old_u_scale * 2.0,
        1e-9
    ));
    assert!(approx(
        box_blk.faces[py_idx].v_axis.scale,
        old_v_scale,
        1e-9
    ));
    let new_end_uv = evaluate_face_uv(&box_blk.faces[py_idx], DVec3::new(256.0, 64.0, 48.0), tex);
    assert!(approx(old_end_uv[0], new_end_uv[0], 1e-9));
    let ext_after = evaluate_face_uv(&box_blk.faces[px_idx], DVec3::new(256.0, 32.0, 48.0), tex);
    assert!(approx(ext_before[0], ext_after[0], 1e-12));
}

#[test]
fn hotspot_classification_and_uv_region_mapping() {
    let layout = default_trim_hotspot_layout();
    let tex = [512.0, 512.0];
    let wall_plane = Plane::from_normal_distance(DVec3::Y, 0.0).unwrap();
    let floor_plane = Plane::from_normal_distance(DVec3::Z, 0.0).unwrap();

    let cases = [
        (
            floor_plane,
            quad_verts_xy(0.0, 0.0, 256.0, 256.0, 0.0),
            HotspotRole::FloorCap,
        ),
        (
            wall_plane,
            vertical_wall_quad_xz(0.0, 256.0, 0.0, 0.0, 24.0),
            HotspotRole::TrimBand,
        ),
        (
            wall_plane,
            vertical_wall_quad_xz(0.0, 256.0, 0.0, 0.0, 64.0),
            HotspotRole::Plinth,
        ),
        (
            wall_plane,
            vertical_wall_quad_xz(0.0, 32.0, 0.0, 0.0, 192.0),
            HotspotRole::Pillar,
        ),
        (
            wall_plane,
            vertical_wall_quad_xz(0.0, 256.0, 0.0, 0.0, 192.0),
            HotspotRole::WallPanel,
        ),
    ];

    for (plane, verts, expected) in cases {
        let mut face = Face::new(plane, "TRIM/SHEET01");
        assert_eq!(classify_hotspot_role(&face, &verts), expected);
        let applied = apply_hotspot_uv(&mut face, &verts, &layout, tex);
        assert_eq!(applied, expected);
        let region = layout.regions.iter().find(|r| r.role == expected).unwrap();
        let (u0, u1, v0, v1) = uv_bounds(&face, &verts, tex);
        assert!(approx(u0, region.u_min, 1e-9) && approx(u1, region.u_max, 1e-9));
        assert!(approx(v0, region.v_min, 1e-9) && approx(v1, region.v_max, 1e-9));
    }
}

#[test]
fn auto_smooth_smooths_cylinder_and_arch_while_leaving_box_hard() {
    let mut box_blocks =
        vec![Block::from_aabb("box", DVec3::ZERO, DVec3::splat(128.0), "WALL").unwrap()];
    assert_eq!(auto_smooth_blocks(&mut box_blocks, 45.0), 0);
    assert!(box_blocks[0].faces.iter().all(|f| f.smoothing_groups == 0));

    let cyl_parts = generate_arch_shape(
        &ArchShapeSpec::Cylinder {
            origin: DVec3::ZERO,
            radius_hu: 128.0,
            height_hu: 192.0,
            sides: 12,
            hollow_thickness_hu: None,
            yaw_deg: 0.0,
            material: "CONC".into(),
        },
        "cyl",
    )
    .unwrap();
    let mut cyl_blocks: Vec<Block> = cyl_parts.into_iter().map(|(_, b)| b).collect();
    let smoothed_cyl = auto_smooth_blocks(&mut cyl_blocks, 45.0);
    assert_eq!(smoothed_cyl, 12);
    let side_groups: Vec<u32> = cyl_blocks[0]
        .faces
        .iter()
        .filter(|f| f.plane.normal.z.abs() < 0.5)
        .map(|f| f.smoothing_groups)
        .collect();
    assert!(side_groups.iter().all(|&g| g != 0 && g == side_groups[0]));
    assert!(
        cyl_blocks[0]
            .faces
            .iter()
            .filter(|f| f.plane.normal.z.abs() > 0.9)
            .all(|f| f.smoothing_groups == 0)
    );

    let arch_parts = generate_arch_shape(
        &ArchShapeSpec::Arch {
            origin: DVec3::ZERO,
            width_hu: 256.0,
            depth_hu: 64.0,
            wall_height_hu: 128.0,
            arch_rise_hu: 96.0,
            thickness_hu: 32.0,
            segments: 8,
            yaw_deg: 0.0,
            material: "STONE".into(),
        },
        "arch",
    )
    .unwrap();
    let mut arch_blocks: Vec<Block> = arch_parts.into_iter().map(|(_, b)| b).collect();
    let smoothed_arch = auto_smooth_blocks(&mut arch_blocks, 45.0);
    assert!(smoothed_arch >= 8);
}

#[test]
fn optimize_lightmaps_64p_clamps_4096_floor_and_coarsens_roofs_and_tools() {
    let mut map = Map::new();
    map.blocks.extend([
        aabb(
            "mega_floor",
            [0.0, 0.0, -32.0],
            [4096.0, 4096.0, 0.0],
            "CONC/FLOOR",
        ),
        aabb(
            "roof",
            [0.0, 0.0, 256.0],
            [1024.0, 1024.0, 272.0],
            "METAL/ROOF",
        ),
        aabb(
            "spawn_deck",
            [2048.0, 2048.0, 256.0],
            [2304.0, 2304.0, 272.0],
            "METAL/DECK",
        ),
        aabb(
            "detail_trim",
            [512.0, 512.0, 0.0],
            [576.0, 576.0, 64.0],
            "WOOD/TRIM",
        ),
    ]);
    map.entities.push(
        Entity::point("spawn_1", "info_player_start").with_property("origin", "2176 2176 272"),
    );
    map.entities.push(Entity::brush(
        "clip_ent",
        "func_detail",
        vec![aabb(
            "clip_blk",
            [0.0, 0.0, 0.0],
            [256.0, 256.0, 128.0],
            "TOOLS/TOOLSPLAYERCLIP",
        )],
    ));

    assert_eq!(min_safe_lightmap_scale(4096.0, 4096.0, 16), 64);
    let report = optimize_lightmaps_64p(&mut map);
    assert!(report.faces_updated > 0);
    assert!(report.roof_faces_coarsened >= 1);
    assert!(report.tool_faces_coarsened >= 6);
    assert!(report.clamped_over_126 >= 1);
    assert!(f64::from(report.max_luxels_after) <= MAX_SOURCE_LUXELS_PER_FACE);

    assert_eq!(
        map.blocks[0].faces[face_idx_by_normal(&map.blocks[0], DVec3::Z)].lightmap_scale,
        64
    );
    assert_eq!(
        map.blocks[1].faces[face_idx_by_normal(&map.blocks[1], DVec3::Z)].lightmap_scale,
        64
    );
    assert_eq!(
        map.blocks[2].faces[face_idx_by_normal(&map.blocks[2], DVec3::Z)].lightmap_scale,
        16
    );
    assert_eq!(map.blocks[3].faces[0].lightmap_scale, 8);
    assert!(
        map.entities[1].blocks[0]
            .faces
            .iter()
            .all(|f| f.lightmap_scale == 64)
    );

    for blk in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
    {
        let rec = blk.reconstruct().unwrap();
        for rf in &rec.faces {
            let (lu, lv) = face_luxel_dimensions(&blk.faces[rf.face_index], &rf.vertices);
            assert!(lu <= MAX_SOURCE_LUXELS_PER_FACE && lv <= MAX_SOURCE_LUXELS_PER_FACE);
        }
    }
}

#[test]
fn nodraw_hidden_faces_converts_abutting_faces_and_keeps_exteriors() {
    let mut blocks = vec![
        aabb(
            "left_wall",
            [0.0, 0.0, 0.0],
            [128.0, 64.0, 128.0],
            "BRICK/WALL",
        ),
        aabb(
            "right_wall",
            [128.0, 0.0, 0.0],
            [256.0, 64.0, 128.0],
            "BRICK/WALL",
        ),
        // Non-occluding playerclip touching right_wall's +X exterior must NOT hide it.
        aabb(
            "clip_adj",
            [256.0, 0.0, 0.0],
            [320.0, 64.0, 128.0],
            "TOOLS/TOOLSPLAYERCLIP",
        ),
    ];

    assert_eq!(nodraw_hidden_faces(&mut blocks), 2);
    assert_eq!(
        blocks[0].faces[face_idx_by_normal(&blocks[0], DVec3::X)].material,
        "TOOLS/TOOLSNODRAW"
    );
    assert_eq!(
        blocks[1].faces[face_idx_by_normal(&blocks[1], -DVec3::X)].material,
        "TOOLS/TOOLSNODRAW"
    );
    assert_eq!(
        blocks[1].faces[face_idx_by_normal(&blocks[1], DVec3::X)].material,
        "BRICK/WALL"
    );
    assert_eq!(
        blocks[0].faces[face_idx_by_normal(&blocks[0], -DVec3::X)].material,
        "BRICK/WALL"
    );
    assert_eq!(
        blocks[0]
            .faces
            .iter()
            .filter(|f| f.material == "BRICK/WALL")
            .count(),
        5
    );
    assert_eq!(
        blocks[1]
            .faces
            .iter()
            .filter(|f| f.material == "BRICK/WALL")
            .count(),
        5
    );
}

#[test]
fn rotate_preserve_keeps_slope_basis_and_nodraw_skips_disp_and_sanitizes_scale() {
    let slope_n = DVec3::new(0.4, -0.6, 0.7).normalize();
    let mut face = Face::new(Plane::from_normal_distance(slope_n, 64.0).unwrap(), "WALL");
    align_face_uv(&mut face, UvAlignMode::Face);
    for angle in [45.0, 90.0] {
        rotate_face_uv_preserve(&mut face, angle);
        assert!(approx(face.rotation, angle, EPS));
        assert!(face.u_axis.axis.dot(slope_n).abs() < UV_EDGE_EPS);
        assert!(face.v_axis.axis.dot(slope_n).abs() < UV_EDGE_EPS);
        assert!(face.u_axis.axis.dot(face.v_axis.axis).abs() < UV_EDGE_EPS);
    }

    let mut bad_src = Face::new(Plane::from_normal_distance(DVec3::X, 64.0).unwrap(), "WALL");
    bad_src.u_axis.scale = 0.0;
    bad_src.v_axis.scale = f64::NAN;
    let mut dst = Face::new(Plane::from_normal_distance(DVec3::Y, 64.0).unwrap(), "OLD");
    wrap_face_uv_edge(&bad_src, &mut dst, None, false).unwrap();
    assert!(dst.u_axis.scale.is_finite() && dst.u_axis.scale > 0.0);
    assert!(dst.v_axis.scale.is_finite() && dst.v_axis.scale > 0.0);

    let mut disp_blk = aabb("disp", [128.0, 0.0, 0.0], [256.0, 64.0, 128.0], "GRASS");
    let disp_nx = face_idx_by_normal(&disp_blk, -DVec3::X);
    disp_blk.faces[disp_nx].displacement = Some(std::sync::Arc::new(
        omni_map::DisplacementGrid::flat(2, [128.0, 0.0, 0.0]).unwrap(),
    ));
    let mut blocks = vec![
        aabb("solid", [0.0, 0.0, 0.0], [128.0, 64.0, 128.0], "BRICK/WALL"),
        disp_blk,
        aabb(
            "invis",
            [-64.0, 0.0, 0.0],
            [0.0, 64.0, 128.0],
            "TOOLS/TOOLSINVISIBLE",
        ),
    ];
    assert_eq!(nodraw_hidden_faces(&mut blocks), 0);
    let wall_cnt = blocks[0]
        .faces
        .iter()
        .filter(|f| f.material == "BRICK/WALL")
        .count();
    assert_eq!(wall_cnt, 6);
}
