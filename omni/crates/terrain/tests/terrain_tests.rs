use glam::{DVec2, DVec3};
use omni_terrain::{
    DISP_SIDE_VERTS, DisplacementConfig, ErosionConfig, HeightField, MAX_EMPIRES_VEHICLE_GRADE_DEG,
    MIN_EMPIRES_TANK_ROAD_WIDTH_HU, PropSpecies, RoadSpline, ScatterConfig, TerrainGenConfig,
    build_displacement_patches, build_terrain_map_layer, erode_heightfield,
    grade_roads_into_heightfield, is_banned_prop_model, is_foliage_model, max_profile_grade_deg,
    nearest_road_clearance, scatter_props,
};

fn build_canonical_scenario() -> (HeightField, Vec<RoadSpline>, Vec<omni_map::Entity>, String) {
    let gen_cfg = TerrainGenConfig {
        width: 49,
        height: 49,
        world_min: DVec2::new(-2048.0, -2048.0),
        world_max: DVec2::new(2048.0, 2048.0),
        base_z: 0.0,
        amplitude_hu: 640.0,
        frequency: 0.0008,
        octaves: 5,
        ridge_weight: 0.6,
        seed: 77,
    };
    let mut hf = HeightField::generate(&gen_cfg);

    let erosion_cfg = ErosionConfig {
        seed: 7701,
        droplets: 1_200,
        max_steps: 32,
        thermal_iterations: 4,
        talus_angle_deg: 38.0,
        alpine_sharpen: 0.12,
        ..ErosionConfig::default()
    };
    erode_heightfield(&mut hf, &erosion_cfg);

    let road = RoadSpline::new(vec![
        DVec2::new(-1800.0, -900.0),
        DVec2::new(-600.0, -200.0),
        DVec2::new(600.0, 250.0),
        DVec2::new(1800.0, 900.0),
    ]);
    let roads = vec![road];
    let graded = grade_roads_into_heightfield(&mut hf, &roads);
    let max_grade = max_profile_grade_deg(&graded[0]);
    assert!(
        max_grade <= MAX_EMPIRES_VEHICLE_GRADE_DEG + 0.05,
        "graded road slope {max_grade:.2} deg exceeded Empires cap {MAX_EMPIRES_VEHICLE_GRADE_DEG} deg"
    );

    let scatter_cfg = ScatterConfig {
        seed: 7702,
        spacing_hu: 280.0,
        road_margin_hu: 96.0,
        max_props: 160,
        species: PropSpecies::default_alpine_species(),
        ..ScatterConfig::default()
    };
    let props = scatter_props(&hf, &roads, &scatter_cfg).expect("scatter valid alpine props");

    let mut hasher = blake3::Hasher::new();
    hasher.update(hf.canonical_hash().as_bytes());
    let props_json = serde_json::to_string(&props).expect("serialize props");
    hasher.update(props_json.as_bytes());
    let digest = hasher.finalize().to_hex().to_string();

    (hf, roads, props, digest)
}

/// Pinned cross-platform blake3 digest (verified bit-identical on Linux and Windows/Wine).
const EXPECTED_CANONICAL_DIGEST: &str =
    "5e3124f5fdc074ea06ff41f1b67b06bc0fe344fc07759d8a452c16b5eb6bc24e";

#[test]
fn deterministic_terrain_erosion_road_and_props_digest_matches_across_runs() {
    let (_hf1, _roads1, props1, digest1) = build_canonical_scenario();
    let (_hf2, _roads2, props2, digest2) = build_canonical_scenario();

    assert_eq!(digest1, digest2);
    assert_eq!(digest1, EXPECTED_CANONICAL_DIGEST);
    assert_eq!(props1, props2);
    assert!(
        props1.len() >= 20,
        "expected >= 20 scattered props, got {}",
        props1.len()
    );
}

#[test]
fn road_and_prop_invariants_surface_snap_clearance_foliage_vrad_and_bans() {
    let (hf, roads, props, _digest) = build_canonical_scenario();
    let road_margin = 96.0;

    assert!(roads[0].effective_width() >= MIN_EMPIRES_TANK_ROAD_WIDTH_HU);
    assert!(!props.is_empty());

    let mut foliage_seen = 0usize;
    for ent in &props {
        assert_eq!(ent.classname, "prop_static");
        let origin = ent.origin().expect("prop_static must have valid origin");
        let terrain_z = hf.sample_height(origin.x, origin.y);
        assert!(
            (origin.z - terrain_z).abs() <= 0.01,
            "prop {} floated by {:.4} HU (origin.z={}, terrain_z={})",
            ent.id,
            (origin.z - terrain_z).abs(),
            origin.z,
            terrain_z
        );

        // Zero props overlapping road corridor + margin.
        if let Some((dist, half_w)) = nearest_road_clearance(DVec2::new(origin.x, origin.y), &roads)
        {
            assert!(
                dist >= half_w + road_margin - 1e-6,
                "prop {} overlapped road: dist={dist:.2}, min={:.2}",
                ent.id,
                half_w + road_margin
            );
        }

        let model = ent.properties.get("model").expect("model property");
        let skin: i32 = ent
            .properties
            .get("skin")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        assert!(
            !is_banned_prop_model(model, skin),
            "scattered banned model {model} (skin {skin})"
        );

        let fmax: u32 = ent
            .properties
            .get("fademaxdist")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        assert!(
            fmax > 0,
            "prop_static must have positive 4-tier fademaxdist"
        );

        if is_foliage_model(model) {
            foliage_seen += 1;
            assert_eq!(
                ent.properties
                    .get("disableselfshadowing")
                    .map(String::as_str),
                Some("1")
            );
            assert_eq!(
                ent.properties.get("ignorenormals").map(String::as_str),
                Some("1")
            );
        }
    }
    assert!(foliage_seen > 0, "expected foliage props in alpine scatter");

    // Verify ALL audited banned models are rejected loudly by scatter_props.
    let banned_cases = [
        ("models/props_foliage/lighttree04a.mdl", 0),
        ("models/props_foliage/palms/palm02.mdl", 0),
        ("models/props_foliage/lake/spruce_01.mdl", 0),
        ("models/props_foliage/shrubs/bigbush1a.mdl", 0),
        ("models/imperial/props/imp_crateammo.mdl", 0),
        ("models/props_wasteland/rockcliff_cluster01a.mdl", 0),
    ];
    for (model, skin) in banned_cases {
        assert!(is_banned_prop_model(model, skin));
        let bad_cfg = ScatterConfig {
            species: vec![PropSpecies {
                model: model.to_owned(),
                skin,
                is_foliage: false,
                radius_hu: 120.0,
                min_z: -4096.0,
                max_z: 4096.0,
                max_slope_deg: 45.0,
                weight: 1.0,
            }],
            ..ScatterConfig::default()
        };
        assert!(
            scatter_props(&hf, &roads, &bad_cfg).is_err(),
            "banned model `{model}` skin {skin} must be rejected"
        );
    }

    // Rockcliff cluster skin 1 is explicitly allowed.
    assert!(!is_banned_prop_model(
        "models/props_wasteland/rockcliff_cluster01a.mdl",
        1
    ));
}

#[test]
fn power3_displacements_stitch_seamlessly_with_nodraw_cavity_sealers() {
    let (hf, roads, _props, _digest) = build_canonical_scenario();
    let disp_cfg = DisplacementConfig {
        tiles_x: 4,
        tiles_y: 4,
        terrain_material: "NATURE/BLENDGRASSDIRT01".to_owned(),
        sealer_depth_hu: 128.0,
        road_alpha_blend: true,
    };

    let (blocks, summaries) =
        build_displacement_patches(&hf, &roads, &disp_cfg).expect("build displacements");
    assert_eq!(summaries.len(), 16);
    assert_eq!(blocks.len(), 32); // 16 displacement patches + 16 nodraw sealers

    // Verify typed Power-3 DisplacementGrid payload, exact world positions, and nodraw sealers.
    let shared_bottom = summaries[0].sealer_bottom_z;
    let mut tile_positions: Vec<Vec<DVec3>> = Vec::with_capacity(summaries.len());
    let mut any_road_alpha = false;
    for summary in &summaries {
        assert_eq!(summary.sealer_bottom_z, shared_bottom);
        assert!(
            summary.sealer_top_z <= summary.min_surface_z - 16.0 + 1e-6,
            "nodraw sealer must sit cleanly below displacement surface"
        );

        let disp_block = blocks
            .iter()
            .find(|b| b.id == summary.block_id)
            .expect("disp block");
        let top_face = disp_block
            .faces
            .iter()
            .find(|f| f.plane.normal.z > 0.9)
            .expect("top +Z face");
        assert!(
            disp_block
                .faces
                .iter()
                .filter(|f| f.plane.normal.z <= 0.9)
                .all(|f| f.displacement.is_none() && f.material == "TOOLS/TOOLSNODRAW")
        );
        let disp = top_face
            .displacement
            .as_deref()
            .expect("typed displacement present");
        assert_eq!(disp.power, 3);
        assert_eq!(disp.side(), DISP_SIDE_VERTS);
        assert_eq!(disp.vertex_count(), DISP_SIDE_VERTS * DISP_SIDE_VERTS);
        disp.validate().expect("valid Power-3 DisplacementGrid");
        if disp.alphas.iter().any(|&a| a > 0.0) {
            any_road_alpha = true;
        }
        assert!(disp.alphas.iter().all(|&a| (0.0..=255.0).contains(&a)));

        let recon = disp_block.reconstruct().expect("reconstruct disp block");
        let recon_top = recon
            .faces
            .iter()
            .find(|f| f.normal_out.z > 0.9)
            .expect("reconstructed +Z top face");
        let (positions, base_positions) = disp
            .eval_world_positions(&recon_top.vertices, recon_top.normal_out)
            .expect("eval world positions");
        assert_eq!(positions.len(), 81);
        assert_eq!(base_positions.len(), 81);

        let x0 = recon.bounds.min.x;
        let x1 = recon.bounds.max.x;
        let y0 = recon.bounds.min.y;
        let y1 = recon.bounds.max.y;
        let steps = (DISP_SIDE_VERTS - 1) as f64;
        for r in 0..DISP_SIDE_VERTS {
            let expected_y = y0 + (y1 - y0) * (r as f64) / steps;
            for c in 0..DISP_SIDE_VERTS {
                let expected_x = x0 + (x1 - x0) * (c as f64) / steps;
                let expected_z = hf.sample_height(expected_x, expected_y);
                let idx = disp.idx(r, c);
                let p = positions[idx];
                let bp = base_positions[idx];
                assert!(
                    (bp - DVec3::new(expected_x, expected_y, hf.base_z)).length() < 1e-6,
                    "tile ({},{}) base vertex ({r},{c}) mismatch: {bp:?}",
                    summary.tile_x,
                    summary.tile_y
                );
                assert!(
                    (p - DVec3::new(expected_x, expected_y, expected_z)).length() < 1e-6,
                    "tile ({},{}) world vertex ({r},{c}) mismatch: got {p:?}, expected ({expected_x}, {expected_y}, {expected_z})",
                    summary.tile_x,
                    summary.tile_y
                );
            }
        }
        tile_positions.push(positions);

        let sealer_block = blocks
            .iter()
            .find(|b| b.id == summary.sealer_id)
            .expect("nodraw sealer block");
        assert!(
            sealer_block
                .faces
                .iter()
                .all(|f| f.material == "TOOLS/TOOLSNODRAW")
        );
        let bounds = sealer_block.bounds().expect("valid sealer block geometry");
        assert!((bounds.min.z - shared_bottom).abs() < 1e-6);
    }
    assert!(any_road_alpha, "expected road alpha blend on crossed tiles");

    // Verify exact edge stitching across all adjacent tiles (both summary heights and 3D coords)!
    let at = |tx: usize, ty: usize| &summaries[ty * 4 + tx];
    let pos_at = |tx: usize, ty: usize| &tile_positions[ty * 4 + tx];
    for ty in 0..4 {
        for tx in 0..4 {
            if tx + 1 < 4 {
                for r in 0..DISP_SIDE_VERTS {
                    assert_eq!(
                        at(tx, ty).edge_heights_east[r],
                        at(tx + 1, ty).edge_heights_west[r],
                        "X seam mismatch between ({tx},{ty}) and ({},{ty}) row {r}",
                        tx + 1
                    );
                    let p_east = pos_at(tx, ty)[r * DISP_SIDE_VERTS + (DISP_SIDE_VERTS - 1)];
                    let p_west = pos_at(tx + 1, ty)[r * DISP_SIDE_VERTS];
                    assert!(
                        (p_east - p_west).length() < 1e-6,
                        "X seam 3D mismatch between ({tx},{ty}) and ({},{ty}) row {r}: {p_east:?} vs {p_west:?}",
                        tx + 1
                    );
                }
            }
            if ty + 1 < 4 {
                for c in 0..DISP_SIDE_VERTS {
                    assert_eq!(
                        at(tx, ty).edge_heights_north[c],
                        at(tx, ty + 1).edge_heights_south[c],
                        "Y seam mismatch between ({tx},{ty}) and ({tx},{}) col {c}",
                        ty + 1
                    );
                    let p_north = pos_at(tx, ty)[(DISP_SIDE_VERTS - 1) * DISP_SIDE_VERTS + c];
                    let p_south = pos_at(tx, ty + 1)[c];
                    assert!(
                        (p_north - p_south).length() < 1e-6,
                        "Y seam 3D mismatch between ({tx},{ty}) and ({tx},{}) col {c}: {p_north:?} vs {p_south:?}",
                        ty + 1
                    );
                }
            }
        }
    }

    // Verify combined build_terrain_map_layer convenience API + analytical normal accuracy.
    let (layer_blocks, layer_props) =
        build_terrain_map_layer(&hf, &roads, &disp_cfg, &ScatterConfig::default())
            .expect("build terrain map layer");
    assert_eq!(layer_blocks.len(), 32);
    assert!(!layer_props.is_empty());

    let mut ramp = HeightField::flat(17, 17, DVec2::ZERO, DVec2::new(1024.0, 1024.0), 0.0);
    for gy in 0..ramp.height {
        for gx in 0..ramp.width {
            let wp = ramp.grid_to_world(gx, gy);
            ramp.set(gx, gy, wp.x * 0.5); // slope = atan(0.5) ~= 26.565 deg
        }
    }
    let n = ramp.sample_normal(512.0, 512.0);
    let expected_n = DVec3::new(-0.5, 0.0, 1.0).normalize();
    assert!((n - expected_n).length() < 1e-6);
    assert!((ramp.sample_slope_deg(512.0, 512.0) - 26.565_051).abs() < 1e-3);
}
