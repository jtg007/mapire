//! Paket 5.3 checks: water nodraw sides, cubemap binding auto-fix, and tank road-grade limits.

use std::sync::Arc;

use glam::{DVec2, DVec3};
use omni_checks::{CheckCategory, Severity, SuggestedFix, run_all_checks};
use omni_map::{
    Block, DEFAULT_WATER_MATERIAL, Entity, Map, RoadBenchSpec, bind_water_cubemaps_in_map,
    create_displacement_on_block, grade_road_bench_on_displacements,
};

fn room() -> Map {
    Map::sealed_test_room().unwrap()
}

fn find<'a>(report: &'a omni_checks::CheckReport, code: &str) -> &'a omni_checks::CheckFinding {
    report
        .findings
        .iter()
        .find(|f| f.code == code)
        .unwrap_or_else(|| panic!("missing {code} in {:#?}", report.findings))
}

fn water_brush(id: &str, side_mat: &str, top_side_id: Option<u64>) -> Block {
    let (lo, hi) = (
        DVec3::new(-128.0, -128.0, -64.0),
        DVec3::new(128.0, 128.0, 0.0),
    );
    let mut b = Block::from_aabb(id, lo, hi, side_mat).unwrap();
    let top = b.faces.iter_mut().find(|f| f.plane.normal.z > 0.9).unwrap();
    top.material = DEFAULT_WATER_MATERIAL.to_owned();
    top.vmf_side_id = top_side_id;
    b
}

fn road_overlay(id: &str, mat: &str, normal: DVec3) -> Entity {
    Entity::point(id, "info_overlay")
        .with_property("origin", "0 0 32")
        .with_property("material", mat)
        .with_property(
            "BasisNormal",
            format!("{:.6} {:.6} {:.6}", normal.x, normal.y, normal.z),
        )
}

#[test]
fn water_non_top_faces_without_nodraw_emit_error() {
    let mut map = room();
    map.blocks.push(water_brush(
        "bad_water",
        "CONCRETE/CONCRETEWALL001A",
        Some(7),
    ));
    map.entities.push(Entity::brush(
        "water_ent",
        "func_water_analog",
        vec![water_brush(
            "bad_ent_water",
            "DEV/DEV_MEASUREGENERIC01B",
            Some(8),
        )],
    ));
    map.entities.push(
        Entity::point("cm", "env_cubemap")
            .with_property("origin", "0 0 64")
            .with_property("sides", "7 8"),
    );

    let report = run_all_checks(&map);
    let f = find(&report, "water_non_top_faces_not_nodraw");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Error, CheckCategory::SourceBudgets)
    );
    assert_eq!(f.target_ids, ["bad_water", "bad_ent_water"]);
    assert!(matches!(
        f.fix,
        Some(omni_checks::SuggestedFix::NodrawWaterSides { .. })
    ));
    assert!(f.message_en.contains("TOOLSNODRAW") && f.message_de.contains("TOOLSNODRAW"));
    assert!(
        !report
            .findings
            .iter()
            .any(|x| x.code == "water_missing_cubemap_binding")
    );
}

#[test]
fn unbound_water_cubemap_warns_with_autofix_and_clears_after_bind() {
    let mut map = room();
    map.blocks
        .push(water_brush("river_a", "tools/toolsnodraw", None));
    map.entities.push(
        Entity::point("cm_near", "env_cubemap")
            .with_property("origin", "0 0 64")
            .with_property("SIDES", "999"),
    );

    let before = run_all_checks(&map);
    assert!(
        !before
            .findings
            .iter()
            .any(|x| x.code == "water_non_top_faces_not_nodraw")
    );
    let f = find(&before, "water_missing_cubemap_binding");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Warning, CheckCategory::AtmosphereFog)
    );
    assert_eq!(f.target_ids, ["river_a"]);
    assert_eq!(f.fix, Some(SuggestedFix::BindWaterCubemaps));
    assert!(f.message_en.contains("purple/pink") && f.message_de.contains("lila/pink"));

    let json = serde_json::to_string(&SuggestedFix::BindWaterCubemaps).unwrap();
    let rt: SuggestedFix = serde_json::from_str(&json).unwrap();
    assert_eq!(rt, SuggestedFix::BindWaterCubemaps);

    let (updated, created) = bind_water_cubemaps_in_map(&mut map);
    assert_eq!((updated, created.len()), (1, 0));
    map.entities.extend(created);
    assert!(
        !run_all_checks(&map)
            .findings
            .iter()
            .any(|x| x.code == "water_missing_cubemap_binding")
    );

    // Without an existing nearby cubemap, bind creates one and clears the warning.
    let mut solo = room();
    solo.blocks
        .push(water_brush("lake_b", "TOOLS/TOOLSNODRAW", Some(42)));
    assert_eq!(
        find(&run_all_checks(&solo), "water_missing_cubemap_binding").fix,
        Some(SuggestedFix::BindWaterCubemaps)
    );
    let (_u, new_cm) = bind_water_cubemaps_in_map(&mut solo);
    assert_eq!(new_cm.len(), 1);
    solo.entities.extend(new_cm);
    assert!(
        !run_all_checks(&solo)
            .findings
            .iter()
            .any(|x| x.code == "water_missing_cubemap_binding")
    );
}

#[test]
fn road_grade_flags_36_deg_slope_and_ignores_non_road_overlays() {
    let mut map = room();
    let sc36 = DVec2::from_angle(36.0_f64.to_radians());
    let n36 = DVec3::new(sc36.y, 0.0, sc36.x);
    let sc50 = DVec2::from_angle(50.0_f64.to_radians());
    let n50 = DVec3::new(sc50.y, 0.0, sc50.x);

    map.entities
        .push(road_overlay("steep_road", "decals/decal_roadtrack01", n36));
    map.entities
        .push(road_overlay("cliff_ov", "decals/decal_cliff_track01", n50));
    map.entities
        .push(road_overlay("shore_ov", "decals/decal_shore_road01", n50));
    map.entities.push(road_overlay(
        "bad_normal",
        "decals/decal_road01",
        DVec3::ZERO,
    ));

    let report = run_all_checks(&map);
    let f = find(&report, "road_grade_exceeds_tank_limit");
    assert_eq!(
        (f.severity, f.category),
        (Severity::Warning, CheckCategory::VehicleClearance)
    );
    assert_eq!(f.target_ids, ["steep_road"]);
    assert_eq!(f.fix, None);
    assert!(f.message_en.contains("33°") && f.message_de.contains("33°"));
}

fn make_steep_disp(gx: usize, gy: usize) -> Block {
    let (x0, y0) = (gx as f64 * 256.0, gy as f64 * 256.0);
    let (lo, hi) = (
        DVec3::new(x0, y0, -128.0),
        DVec3::new(x0 + 256.0, y0 + 256.0, 0.0),
    );
    let mut b =
        Block::from_aabb(format!("disp_{gx}_{gy}"), lo, hi, "NATURE/BLEND_GRASS_ROCK").unwrap();
    create_displacement_on_block(&mut b, &[], 3).unwrap();
    let fi = b
        .faces
        .iter()
        .position(|f| f.displacement.is_some())
        .unwrap();
    let rec = b.reconstruct().unwrap();
    let rf = rec.faces.iter().find(|f| f.face_index == fi).unwrap();
    let g = Arc::make_mut(b.faces[fi].displacement.as_mut().unwrap());
    let (pos, base) = g.eval_world_positions(&rf.vertices, rf.normal_out).unwrap();
    let s = g.side();
    for i in 0..(s * s) {
        let z = base[i].x * 0.9 + (base[i].y - 640.0) * 0.35;
        g.set_vertex_world_pos(
            i / s,
            i % s,
            base[i],
            rf.normal_out,
            DVec3::new(pos[i].x, pos[i].y, z),
        );
    }
    b
}

#[test]
fn graded_track_bench_road_emits_zero_road_grade_warnings() {
    let mut map = room();
    let mut blocks: Vec<Block> = (0..4)
        .flat_map(|gy| (0..4).map(move |gx| make_steep_disp(gx, gy)))
        .collect();
    let spec = RoadBenchSpec {
        control_points: vec![[64.0, 640.0], [512.0, 640.0], [960.0, 640.0]],
        width_hu: 384.0,
        shoulder_hu: 112.0,
        max_grade_deg: 28.0,
        emit_cliff_overlays: true,
        ..RoadBenchSpec::default()
    };
    let (_rep, overlays) = grade_road_bench_on_displacements(&mut blocks, &spec).unwrap();
    assert!(!overlays.is_empty());
    map.blocks.extend(blocks);
    map.entities.extend(overlays);

    let report = run_all_checks(&map);
    assert!(
        !report
            .findings
            .iter()
            .any(|f| f.code == "road_grade_exceeds_tank_limit"),
        "unexpected road grade finding: {:#?}",
        report.findings
    );
}

#[test]
fn off_grid_water_brush_skips_vis_splitter_and_structural_grid_guard() {
    let mut map = Map::new();
    map.blocks.push(
        Block::from_aabb(
            "floor",
            DVec3::new(-512.0, -512.0, -256.0),
            DVec3::new(512.0, 512.0, -192.0),
            "DEV/DEV_MEASUREGENERIC01B",
        )
        .unwrap(),
    );
    map.blocks.push(
        Block::from_aabb(
            "roof",
            DVec3::new(-512.0, -512.0, 256.0),
            DVec3::new(512.0, 512.0, 320.0),
            "TOOLS/TOOLSSKYBOX",
        )
        .unwrap(),
    );
    let mut off_grid_water = Block::from_aabb(
        "river_off_grid",
        DVec3::new(-128.0, -128.0, -93.0),
        DVec3::new(128.0, 128.0, -29.0),
        "TOOLS/TOOLSNODRAW",
    )
    .unwrap();
    let top = off_grid_water
        .faces
        .iter_mut()
        .find(|f| f.plane.normal.z > 0.9)
        .unwrap();
    top.material = DEFAULT_WATER_MATERIAL.to_owned();
    top.vmf_side_id = Some(10);
    map.blocks.push(off_grid_water);
    map.entities.push(
        Entity::point("cm", "env_cubemap")
            .with_property("origin", "0 0 32")
            .with_property("sides", "10"),
    );

    let report = run_all_checks(&map);
    for code in ["vis_splitter_brushes", "structural_off_grid"] {
        assert!(
            !report.findings.iter().any(|f| f.code == code),
            "off-grid water brush must never emit {code}: {:#?}",
            report.findings
        );
    }

    // Sanity check: an identical non-water interior brush IS still flagged by both checks.
    map.blocks.push(
        Block::from_aabb(
            "solid_off_grid",
            DVec3::new(160.0, -128.0, -93.0),
            DVec3::new(288.0, 128.0, -29.0),
            "CONCRETE/CONCRETEWALL001A",
        )
        .unwrap(),
    );
    let with_solid = run_all_checks(&map);
    assert_eq!(
        find(&with_solid, "vis_splitter_brushes").target_ids,
        ["solid_off_grid"]
    );
    assert_eq!(
        find(&with_solid, "structural_off_grid").target_ids,
        ["solid_off_grid"]
    );
}

#[test]
fn structural_16hu_opening_jambs_and_lintels_stay_worldspawn_for_vrad_and_vis() {
    let mut map = Map::new();
    map.blocks.push(
        Block::from_aabb(
            "outer_room",
            DVec3::new(-512.0, -512.0, -64.0),
            DVec3::new(512.0, 512.0, 320.0),
            "TOOLS/TOOLSSKYBOX",
        )
        .unwrap(),
    );
    // Standard 16-HU-thick on-grid structural wall jambs & lintels from Hollow + StampOpening:
    // must remain worldspawn so VBSP CSG-splits ceilings/floors cleanly (zero VRAD corner bleed).
    for (id, lo, hi) in [
        ("door_jamb_l", [128., -144., 48.], [144., -48., 176.]),
        ("door_lintel", [128., -48., 144.], [144., 48., 176.]),
        ("window_jamb", [-160., -144., 48.], [-80., -128., 176.]),
    ] {
        map.blocks.push(
            Block::from_aabb(
                id,
                DVec3::from_array(lo),
                DVec3::from_array(hi),
                "CONCRETE/CONCRETEWALL001A",
            )
            .unwrap(),
        );
    }
    // Genuinely fine detail (thin 8-HU trim & slender 16×16 post) MUST still be flagged.
    map.blocks.push(
        Block::from_aabb(
            "thin_trim_8hu",
            DVec3::new(-64.0, -64.0, 88.0),
            DVec3::new(0.0, 0.0, 96.0),
            "METAL/METALWALL001A",
        )
        .unwrap(),
    );
    map.blocks.push(
        Block::from_aabb(
            "slender_post_16x16",
            DVec3::new(0.0, 0.0, 48.0),
            DVec3::new(16.0, 16.0, 160.0),
            "METAL/METALWALL001A",
        )
        .unwrap(),
    );
    map.blocks.push(
        Block::from_aabb(
            "roof_parapet_coping_24x16",
            DVec3::new(128.0, -144.0, 192.0),
            DVec3::new(152.0, 144.0, 208.0),
            "METAL/METALWALL001A",
        )
        .unwrap(),
    );

    let report = run_all_checks(&map);
    let flagged = &find(&report, "vis_splitter_brushes").target_ids;
    for structural in ["door_jamb_l", "door_lintel", "window_jamb"] {
        assert!(
            !flagged.iter().any(|id| id == structural),
            "structural 16-HU opening wall `{structural}` must stay worldspawn, flagged={flagged:?}"
        );
    }
    for detail in [
        "thin_trim_8hu",
        "slender_post_16x16",
        "roof_parapet_coping_24x16",
    ] {
        assert!(
            flagged.iter().any(|id| id == detail),
            "fine detail `{detail}` must still be flagged as vis_splitter_brushes, flagged={flagged:?}"
        );
    }
}
