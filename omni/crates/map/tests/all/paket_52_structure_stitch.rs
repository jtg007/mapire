//! Paket 5.2 tests: auto-foundation plinths, footprint filtering, terrain-structure collar/alpha
//! stitching, inter-tile seam continuity, and CoW safety on untouched tiles.

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use omni_map::{
    Block, Entity, build_structure_foundations, collect_structure_footprints,
    create_displacement_on_block, is_foundation_block, sample_displacement_height_at,
    stitch_terrain_to_structures,
};

fn disp_fi(b: &Block) -> usize {
    b.faces
        .iter()
        .position(|f| f.displacement.is_some())
        .unwrap()
}

fn set_disp_z(b: &mut Block, z_fn: impl Fn(DVec3) -> Option<f64>) {
    let fi = disp_fi(b);
    let rec = b.reconstruct().unwrap();
    let rf = rec.faces.iter().find(|f| f.face_index == fi).unwrap();
    let g = Arc::make_mut(b.faces[fi].displacement.as_mut().unwrap());
    let (pos, base) = g.eval_world_positions(&rf.vertices, rf.normal_out).unwrap();
    let s = g.side();
    for i in 0..(s * s) {
        if let Some(z) = z_fn(base[i]) {
            g.set_vertex_world_pos(
                i / s,
                i % s,
                base[i],
                rf.normal_out,
                DVec3::new(pos[i].x, pos[i].y, z),
            );
        }
    }
}

fn steep_mountain_4x4(tile: f64) -> Vec<Block> {
    let mut blocks = Vec::with_capacity(16);
    for gy in 0..4 {
        for gx in 0..4 {
            let (x0, y0) = (gx as f64 * tile, gy as f64 * tile);
            let mut b = Block::from_aabb(
                format!("disp_{gx}_{gy}"),
                DVec3::new(x0, y0, -64.0),
                DVec3::new(x0 + tile, y0 + tile, 0.0),
                "NATURE/BLEND_GRASS_ROCK",
            )
            .unwrap();
            create_displacement_on_block(&mut b, &[], 3).unwrap();
            set_disp_z(&mut b, |bp| Some(-120.0 + (bp.x / (4.0 * tile)) * 480.0));
            blocks.push(b);
        }
    }
    blocks
}

fn eval_disp(b: &Block) -> (Vec<DVec3>, Vec<f32>) {
    let fi = disp_fi(b);
    let rec = b.reconstruct().unwrap();
    let rf = rec.faces.iter().find(|f| f.face_index == fi).unwrap();
    let g = b.faces[fi].displacement.as_ref().unwrap();
    (
        g.eval_world_positions(&rf.vertices, rf.normal_out)
            .unwrap()
            .0,
        g.alphas.clone(),
    )
}

fn box_blk(id: &str, lo: [f64; 3], hi: [f64; 3], mat: &str) -> Block {
    let mut b = Block::from_aabb(id, DVec3::from_array(lo), DVec3::from_array(hi), mat).unwrap();
    b.name = Some(id.to_owned());
    b
}

#[test]
fn embedded_bunker_foundation_collar_alpha_seams_and_cow() {
    let mut blocks = steep_mountain_4x4(256.0);
    let far_idx = blocks.iter().position(|b| b.id == "disp_3_3").unwrap();
    let far_arc = Arc::clone(
        blocks[far_idx].faces[disp_fi(&blocks[far_idx])]
            .displacement
            .as_ref()
            .unwrap(),
    );
    let wall = "CONCRETE/CONCRETEWALL001A";
    blocks.extend([
        box_blk(
            "bunker_floor",
            [288.0, 256.0, 80.0],
            [512.0, 448.0, 96.0],
            wall,
        ),
        box_blk(
            "bunker_wall_e",
            [496.0, 256.0, 96.0],
            [512.0, 448.0, 208.0],
            wall,
        ),
        box_blk(
            "bunker_roof",
            [288.0, 256.0, 208.0],
            [512.0, 448.0, 224.0],
            wall,
        ),
    ]);

    let fps = collect_structure_footprints(&blocks, &[], &[]);
    assert_eq!(fps.len(), 1);
    let fp = &fps[0];
    assert_eq!(
        (fp.min, fp.max, fp.floor_z),
        (
            DVec3::new(288.0, 256.0, 80.0),
            DVec3::new(512.0, 448.0, 224.0),
            80.0
        )
    );
    let min_corner = [
        (fp.min.x, fp.min.y),
        (fp.max.x, fp.min.y),
        (fp.min.x, fp.max.y),
        (fp.max.x, fp.max.y),
    ]
    .into_iter()
    .filter_map(|(x, y)| sample_displacement_height_at(&blocks, x, y, None))
    .reduce(f64::min)
    .unwrap();
    assert!(min_corner < fp.floor_z - 2.0);
    let plinths = build_structure_foundations(&blocks, &fps, "", 32.0);
    assert_eq!(plinths.len(), 1);
    assert!(is_foundation_block(&plinths[0]));
    let pb = plinths[0].bounds().unwrap();
    assert_eq!(pb.max.z, fp.floor_z);
    assert!(pb.min.z <= min_corner - 32.0 + 1e-6 && (pb.min.z / 16.0).fract() == 0.0);

    let e_idx = blocks.iter().position(|b| b.id == "disp_2_1").unwrap();
    set_disp_z(&mut blocks[e_idx], |bp| {
        (bp.x <= 560.0 && bp.y >= 256.0 && bp.y <= 448.0).then_some(280.0)
    });

    let rep = stitch_terrain_to_structures(&mut blocks, &fps, 128.0, Some(220.0));
    assert!(
        !rep.touched_disp_ids.is_empty()
            && rep.moved_vertices > 0
            && rep.alpha_updated_vertices > 0
    );
    assert!(Arc::ptr_eq(
        &far_arc,
        blocks[far_idx].faces[disp_fi(&blocks[far_idx])]
            .displacement
            .as_ref()
            .unwrap()
    ));

    let (mut inside_n, mut low_n, mut high_n, mut alpha_n) = (0, 0, 0, 0);
    let mut seams: BTreeMap<(i64, i64), Vec<f64>> = BTreeMap::new();
    for b in blocks.iter().filter(|b| b.id.starts_with("disp_")) {
        let (pos, alphas) = eval_disp(b);
        for (i, &p) in pos.iter().enumerate() {
            seams
                .entry(((p.x * 100.0).round() as i64, (p.y * 100.0).round() as i64))
                .or_default()
                .push(p.z);
            if p.x >= fp.min.x - 1e-4
                && p.x <= fp.max.x + 1e-4
                && p.y >= fp.min.y - 1e-4
                && p.y <= fp.max.y + 1e-4
            {
                assert!(
                    p.z <= fp.floor_z + 1e-3,
                    "interior vertex poked above floor: {p:?}"
                );
                inside_n += 1;
            }
            // At d=32 inside collar=128, quintic(0.25) ~= 0.1035.
            if (p.x - 256.0).abs() < 1e-3 && p.y >= 256.0 && p.y <= 448.0 {
                assert!(
                    p.z >= 71.0 && p.z <= fp.floor_z + 1e-3,
                    "bad low-side collar {p:?}"
                );
                low_n += 1;
            }
            if (p.x - 544.0).abs() < 1e-3 && p.y >= 256.0 && p.y <= 448.0 {
                assert!(
                    p.z <= fp.max.z - 16.0 + 8.0,
                    "high-side exceeded wall clamp: {p:?}"
                );
                high_n += 1;
            }
            if (p.x - 288.0).abs() < 1e-3 && p.y >= 256.0 && p.y <= 448.0 {
                assert!(
                    alphas[i] >= 219.9,
                    "wall apron alpha too low: {}",
                    alphas[i]
                );
                alpha_n += 1;
            }
        }
    }
    assert!(inside_n > 0 && low_n > 0 && high_n > 0 && alpha_n > 0);
    for (xy, zs) in seams.into_iter().filter(|(_, z)| z.len() >= 2) {
        let spread = zs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - zs.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(
            spread < 1e-4,
            "seam discontinuity {spread} at {xy:?}: {zs:?}"
        );
    }
}

#[test]
fn footprint_filters_exclusions_and_resolves_entities() {
    let mut disp = box_blk(
        "disp_0",
        [0.0, 0.0, 0.0],
        [256.0, 256.0, 32.0],
        "NATURE/BLEND",
    );
    create_displacement_on_block(&mut disp, &[], 2).unwrap();
    let (lo, hi, c) = ([0.0; 3], [64.0; 3], "CONCRETE/WALL");
    let blocks = vec![
        disp,
        box_blk("sky", lo, hi, "TOOLS/TOOLSSKYBOX"),
        box_blk("nd", lo, hi, "TOOLS/TOOLSNODRAW"),
        box_blk("cave_seal_1", lo, hi, c),
        box_blk("disp_sealer_1", lo, hi, c),
        box_blk("foundation_old", lo, hi, c),
        box_blk("keep_wall", [512.0, 512.0, 0.0], [576.0, 576.0, 128.0], c),
    ];
    let entities = vec![
        Entity::brush(
            "detail_shed",
            "func_detail",
            vec![box_blk(
                "shed_blk",
                [768.0, 512.0, 0.0],
                [896.0, 640.0, 128.0],
                "METAL/WALL",
            )],
        ),
        Entity::brush(
            "trig_zone",
            "trigger_multiple",
            vec![box_blk(
                "trig_blk",
                [1024.0, 512.0, 0.0],
                [1152.0, 640.0, 128.0],
                c,
            )],
        ),
    ];
    let auto_ids: Vec<_> = collect_structure_footprints(&blocks, &entities, &[])
        .into_iter()
        .map(|f| f.id)
        .collect();
    assert_eq!(auto_ids, vec!["keep_wall", "shed_blk"]);
    let explicit: Vec<_> = [
        "disp_0",
        "sky",
        "nd",
        "cave_seal_1",
        "disp_sealer_1",
        "foundation_old",
        "detail_shed",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();
    let exp_fps = collect_structure_footprints(&blocks, &entities, &explicit);
    assert_eq!(exp_fps.len(), 1);
    assert_eq!(exp_fps[0].id, "shed_blk");
}

#[test]
fn auto_foundation_never_overlaps_user_plinth_named_foundation() {
    let mut blocks = steep_mountain_4x4(256.0);
    // Terrain at z = 96 under a user plinth named `foundation_plinth` (`z = 96..128`) carrying a
    // bunker wall (`z = 128..256`). Even though `foundation_plinth` matches `foundation_*`,
    // `build_structure_foundations` must NEVER emit a coplanar block overlapping `z = 96..128`!
    for b in blocks.iter_mut().filter(|b| b.id.starts_with("disp_")) {
        set_disp_z(b, |_| Some(96.0));
    }
    blocks.push(box_blk(
        "foundation_plinth",
        [256.0, 256.0, 96.0],
        [512.0, 512.0, 128.0],
        "CONCRETE/CONCRETECEILING001A",
    ));
    blocks.push(box_blk(
        "bunker_wall",
        [288.0, 288.0, 128.0],
        [480.0, 480.0, 256.0],
        "CONCRETE/CONCRETEWALL001A",
    ));

    let fps = collect_structure_footprints(&blocks, &[], &[]);
    let plinths = build_structure_foundations(&blocks, &fps, "", 32.0);
    assert!(
        plinths.is_empty(),
        "must not generate an overlapping auto-foundation when user plinth already reaches terrain z=96: {plinths:?}"
    );

    // If terrain sits well below the user plinth (z = 16), any auto-foundation must start below
    // the plinth underside (`z <= 96`), never coplanar with `z = 128`.
    for b in blocks.iter_mut().filter(|b| b.id.starts_with("disp_")) {
        set_disp_z(b, |_| Some(16.0));
    }
    let deeper = build_structure_foundations(&blocks, &fps, "", 32.0);
    assert_eq!(deeper.len(), 1);
    let bb = deeper[0].bounds().unwrap();
    assert!(
        bb.max.z <= 96.0 + 1e-6,
        "auto-foundation must sit strictly below user plinth underside z=96, got {bb:?}"
    );
}
