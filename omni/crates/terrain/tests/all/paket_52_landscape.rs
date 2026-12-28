use std::collections::HashSet;

use glam::DVec2;
use omni_map::validate_disp_qhull_safety;
use omni_terrain::{
    CustomHeightmapGrid, ErosionConfig, HeightField, LandscapeArchetype, LandscapeConfig,
    PrefabPocketSpec, RampCorridorSpec, SYNTH_TEX_VERSION, ScatterConfig, SynthTexturePreset,
    apply_cliff_overhangs, apply_prefab_pockets, build_landscape_layer, carve_ramps_and_corridors,
    default_network, generate_archetype_heightfield, generate_landscape_heightfield,
    heightfield_from_custom_grid, synthesize_textures,
};

/// Pinned cross-platform `blake3` digests (`width=33, height=33, [-2048..2048], base=0, amp=512, seed=1337`).
const EXPECTED_ARCHETYPE_HASHES: [(LandscapeArchetype, &str); 6] = [
    (
        LandscapeArchetype::Canyon,
        "af7a3d0201a66faf6aa530125aa1cc5b0b0da91099ab48f74df7271fa1eee45b",
    ),
    (
        LandscapeArchetype::Coast,
        "236cc984629a4989225f0b2a67522eb90110f09dcaa7a2a2ffebddc6fd275a8b",
    ),
    (
        LandscapeArchetype::Islands,
        "6eb1e4048b455dcc9083c1248d9af7413e6aae242af83069153df3056a1623c0",
    ),
    (
        LandscapeArchetype::Highlands,
        "87fdb135bbcd7ca098fe4ddf277ccf400b747107e7b3ddad0a64ced7f1574dbd",
    ),
    (
        LandscapeArchetype::Mesa,
        "5c8240fb544ed81e2acbc61d7548cba658322c97b7a042208053aa8dde0e6231",
    ),
    (
        LandscapeArchetype::MountainFortress,
        "541af8aa2f3d9293dadf5b841dc906403e4cf83978681034cc7487d4f75c2834",
    ),
];

#[test]
fn all_six_archetypes_are_bit_identical_and_distinct() {
    let wmin = DVec2::new(-2048.0, -2048.0);
    let wmax = DVec2::new(2048.0, 2048.0);
    let mut seen = HashSet::new();

    for (arch, expected) in EXPECTED_ARCHETYPE_HASHES {
        let hf1 = generate_archetype_heightfield(arch, 33, 33, wmin, wmax, 0.0, 512.0, 1337);
        let hf2 = generate_archetype_heightfield(arch, 33, 33, wmin, wmax, 0.0, 512.0, 1337);
        assert_eq!(hf1, hf2, "{arch:?} must be deterministic");

        let digest = hf1.canonical_hash().to_hex().to_string();
        assert!(
            seen.insert(digest.clone()),
            "archetype {arch:?} collided with another archetype hash"
        );

        let (min_z, max_z) = hf1.min_max_height();
        assert!(
            max_z - min_z > 180.0,
            "{arch:?} has insufficient relief: min={min_z:.1}, max={max_z:.1}"
        );
        assert!(
            hf1.heights.iter().all(|z| z.is_finite()),
            "{arch:?} produced non-finite heights"
        );

        let network = default_network(arch, wmin, wmax, 0.0, 512.0, 1337);
        let pockets = network.pockets();
        assert!(pockets.len() >= 6, "{arch:?} two bases and resources");
        assert_eq!(pockets[0].center[0], -pockets[1].center[0], "{arch:?}");
        assert_eq!(pockets[0].center[1], -pockets[1].center[1], "{arch:?}");
        assert!(!network.corridors().is_empty(), "{arch:?} has routes");
        assert!(!arch.label_en().is_empty() && !arch.label_de().is_empty());
        assert!(!arch.default_material().is_empty());
        let _ = arch.default_synth_preset();

        assert_eq!(
            digest, expected,
            "archetype {arch:?} digest mismatch (got {digest})"
        );
    }

    // Also verify archetype labels/macro signatures differ meaningfully (e.g. Coast/Islands dip below 0).
    let coast = generate_archetype_heightfield(
        LandscapeArchetype::Coast,
        33,
        33,
        wmin,
        wmax,
        0.0,
        512.0,
        1337,
    );
    let islands = generate_archetype_heightfield(
        LandscapeArchetype::Islands,
        33,
        33,
        wmin,
        wmax,
        0.0,
        512.0,
        1337,
    );
    assert!(
        coast.min_max_height().0 < 0.0,
        "Coast must include shallow sea shelf"
    );
    assert!(
        islands.min_max_height().0 < 0.0,
        "Islands must include seafloor"
    );
    // Both bases (south-west, north-east) share the sea on the south-east side.
    let (land, sea) = (
        coast.sample_height(-1600.0, 1600.0),
        coast.sample_height(1600.0, -1600.0),
    );
    assert!(land > sea + 150.0, "land {land}, sea {sea}");
}

#[test]
fn custom_heightmap_bilinear_resampling_and_validation() {
    let grid = CustomHeightmapGrid {
        width: 2,
        height: 2,
        samples_norm: vec![0.0, 1.0, 0.5, 0.5],
    };
    let wmin = DVec2::new(0.0, 0.0);
    let wmax = DVec2::new(1000.0, 1000.0);
    let hf = heightfield_from_custom_grid(&grid, 5, 5, wmin, wmax, 100.0, 400.0)
        .expect("valid 2x2 custom heightmap");

    assert!((hf.get(0, 0) - 100.0).abs() < 1e-6);
    assert!((hf.get(4, 0) - 500.0).abs() < 1e-6);
    assert!((hf.get(0, 4) - 300.0).abs() < 1e-6);
    assert!((hf.get(4, 4) - 300.0).abs() < 1e-6);
    assert!((hf.get(2, 0) - 300.0).abs() < 1e-6);
    assert!((hf.get(2, 2) - 300.0).abs() < 1e-6);

    let bad_len = CustomHeightmapGrid {
        width: 3,
        height: 3,
        samples_norm: vec![0.0; 4],
    };
    assert!(heightfield_from_custom_grid(&bad_len, 5, 5, wmin, wmax, 0.0, 100.0).is_err());

    let bad_nan = CustomHeightmapGrid {
        width: 2,
        height: 2,
        samples_norm: vec![0.0, f32::NAN, 0.5, 1.0],
    };
    assert!(heightfield_from_custom_grid(&bad_nan, 5, 5, wmin, wmax, 0.0, 100.0).is_err());
}

#[test]
fn prefab_pocket_flatness_and_corridor_grade() {
    let wmin = DVec2::new(-2048.0, -2048.0);
    let wmax = DVec2::new(2048.0, 2048.0);
    let mut hf = generate_archetype_heightfield(
        LandscapeArchetype::Highlands,
        65,
        65,
        wmin,
        wmax,
        0.0,
        512.0,
        99,
    );

    let target_z = 220.0;
    let pockets = vec![PrefabPocketSpec {
        id: "pad_alpha".to_owned(),
        center: [0.0, 0.0],
        radius_hu: 320.0,
        blend_hu: 256.0,
        target_z: Some(target_z),
        yaw_deg: 30.0,
    }];
    let resolved = apply_prefab_pockets(&mut hf, &pockets);
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0].origin_hu, [0.0, 0.0, target_z]);

    let mut max_err = 0.0f64;
    let mut inside_count = 0usize;
    for gy in 0..hf.height {
        for gx in 0..hf.width {
            let wp = hf.grid_to_world(gx, gy);
            if wp.distance(DVec2::ZERO) <= 320.0 {
                inside_count += 1;
                max_err = max_err.max((hf.get(gx, gy) - target_z).abs());
            }
        }
    }
    assert!(inside_count > 20);
    assert!(max_err < 1e-6, "pocket flatness error {max_err}");

    let mut ramp_hf = HeightField::flat(65, 65, wmin, wmax, 0.0);
    let corridors = vec![RampCorridorSpec {
        start: [-1024.0, 0.0],
        end: [1024.0, 0.0],
        width_hu: 384.0,
        start_z: Some(0.0),
        end_z: Some(400.0),
        bank_blend_hu: 192.0,
    }];
    carve_ramps_and_corridors(&mut ramp_hf, &corridors);
    for i in 0..=8 {
        let t = (i as f64) / 8.0;
        let x = -1024.0 + 2048.0 * t;
        let expected_z = 400.0 * t;
        let z = ramp_hf.sample_height(x, 0.0);
        assert!(
            (z - expected_z).abs() < 1e-3,
            "corridor sample at x={x}: got {z}, expected {expected_z}"
        );
    }

    // Pipeline test: custom heightmap -> erosion -> pockets -> corridors.
    let cfg = LandscapeConfig {
        archetype: LandscapeArchetype::Mesa,
        width: 49,
        height: 49,
        pockets,
        corridors,
        erosion: ErosionConfig {
            droplets: 200,
            thermal_iterations: 2,
            ..ErosionConfig::default()
        },
        ..LandscapeConfig::default()
    };
    let (gen_hf, gen_pockets) = generate_landscape_heightfield(&cfg).expect("landscape pipeline");
    assert_eq!(gen_pockets.len(), 1);
    assert_eq!(gen_hf.width, 49);
}

#[test]
fn cliff_overhangs_modify_steep_vertices_with_zero_qhull_issues() {
    let wmin = DVec2::new(-2048.0, -2048.0);
    let wmax = DVec2::new(2048.0, 2048.0);
    let network = default_network(LandscapeArchetype::Mesa, wmin, wmax, 0.0, 1200.0, 77);
    let cfg = LandscapeConfig {
        archetype: LandscapeArchetype::Mesa,
        width: 65,
        height: 65,
        world_min: wmin,
        world_max: wmax,
        base_z: 0.0,
        amplitude_hu: 1200.0,
        seed: 77,
        tiles_x: 4,
        tiles_y: 4,
        erosion: ErosionConfig {
            droplets: 0,
            thermal_iterations: 0,
            alpine_sharpen: 0.0,
            ..ErosionConfig::default()
        },
        cliff_overhangs: true,
        cliff_overhang_depth_hu: 32.0,
        pockets: network.pockets(),
        corridors: network.corridors(),
        scatter: Some(ScatterConfig::default()),
        synthesize_textures: true,
        ..LandscapeConfig::default()
    };

    let out = build_landscape_layer(&cfg).expect("build mesa landscape with overhangs");
    assert!(
        out.overhang_vertices > 0,
        "expected cliff overhangs to displace steep Mesa vertices"
    );
    let issues = validate_disp_qhull_safety(&out.blocks);
    assert!(
        issues.is_empty(),
        "cliff overhangs produced qhull/foldback issues: {issues:?}"
    );
    assert_eq!(out.pockets.len(), cfg.pockets.len());
    assert!(
        !out.props.is_empty(),
        "expected scattered props outside pockets/corridors"
    );

    // Ensure no scattered prop lands inside any resolved pocket radius.
    for ent in &out.props {
        let o = ent.origin().expect("prop origin");
        for pk in &out.pockets {
            let d = DVec2::new(o.x, o.y).distance(DVec2::new(pk.origin_hu[0], pk.origin_hu[1]));
            assert!(
                d > pk.radius_hu - 1e-6,
                "prop {} spawned inside pocket {} (d={d:.1}, r={:.1})",
                ent.id,
                pk.id,
                pk.radius_hu
            );
        }
    }

    // Verify synthesized material name was wired to displacement top faces.
    let disp_mat = out.blocks[0]
        .faces
        .iter()
        .find(|f| f.displacement.is_some())
        .map(|f| f.material.as_str())
        .expect("displacement top face material");
    assert!(disp_mat.starts_with("omni_synth/"));
    assert!(disp_mat.ends_with(&format!("_v{SYNTH_TEX_VERSION}")));

    // Also verify standalone apply_cliff_overhangs respects protected_xy exclusion.
    let mut protected_blocks = out.blocks.clone();
    let modified = apply_cliff_overhangs(&mut protected_blocks, 24.0, 77, &[(DVec2::ZERO, 8192.0)]);
    assert_eq!(modified, 0);
}

#[test]
fn synthesized_textures_are_versioned_seamless_and_isotropic() {
    let expected_suffix = format!("_v{SYNTH_TEX_VERSION}");
    for preset in SynthTexturePreset::ALL {
        let set = synthesize_textures(preset, 1337, 128);
        let dim = set.size as usize;
        assert_eq!(set.base1_rgba8.len(), dim * dim * 4);
        assert_eq!(set.base2_rgba8.len(), dim * dim * 4);
        assert_eq!(set.modulate_rgba8.len(), dim * dim * 4);

        for name in [
            &set.material_name,
            &set.base1_name,
            &set.base2_name,
            &set.modulate_name,
        ] {
            assert!(
                name.ends_with(&expected_suffix),
                "asset `{name}` missing `{expected_suffix}` suffix"
            );
        }
        assert!(set.vmt_text.contains("\"WorldVertexTransition\""));
        assert!(set.vmt_text.contains(&set.base1_name));
        assert!(set.vmt_text.contains(&set.base2_name));
        assert!(set.vmt_text.contains(&set.modulate_name));
        assert!(set.vmt_text.contains("\"$seamless_scale\" \"0.0025\""));

        // Verify seamless wrap continuity matches interior adjacent pixel step magnitude.
        for (label, buf) in [("base1", &set.base1_rgba8), ("base2", &set.base2_rgba8)] {
            let (mean_dx, mean_dy) = mean_gradients(buf, dim);
            let max_g = mean_dx.max(mean_dy).max(1e-6);
            let aniso = (mean_dx - mean_dy).abs() / max_g;
            assert!(
                aniso < 0.15,
                "{preset:?} {label} violates isotropy: mean_dx={mean_dx:.3}, mean_dy={mean_dy:.3}, aniso={aniso:.3}"
            );

            let (wrap_x, wrap_y) = mean_wrap_diffs(buf, dim);
            assert!(
                wrap_x <= mean_dx * 2.5 + 2.0,
                "{preset:?} {label} X seam discontinuity: wrap_x={wrap_x:.2} vs interior={mean_dx:.2}"
            );
            assert!(
                wrap_y <= mean_dy * 2.5 + 2.0,
                "{preset:?} {label} Y seam discontinuity: wrap_y={wrap_y:.2} vs interior={mean_dy:.2}"
            );
        }
    }
}

fn luma(buf: &[u8], dim: usize, x: usize, y: usize) -> f64 {
    let i = (y * dim + x) * 4;
    0.299 * f64::from(buf[i]) + 0.587 * f64::from(buf[i + 1]) + 0.114 * f64::from(buf[i + 2])
}

fn mean_gradients(buf: &[u8], dim: usize) -> (f64, f64) {
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let count = (dim * (dim - 1)) as f64;
    for y in 0..dim {
        for x in 0..(dim - 1) {
            sum_x += (luma(buf, dim, x + 1, y) - luma(buf, dim, x, y)).abs();
        }
    }
    for y in 0..(dim - 1) {
        for x in 0..dim {
            sum_y += (luma(buf, dim, x, y + 1) - luma(buf, dim, x, y)).abs();
        }
    }
    (sum_x / count, sum_y / count)
}

fn mean_wrap_diffs(buf: &[u8], dim: usize) -> (f64, f64) {
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    for y in 0..dim {
        sum_x += (luma(buf, dim, 0, y) - luma(buf, dim, dim - 1, y)).abs();
    }
    for x in 0..dim {
        sum_y += (luma(buf, dim, x, 0) - luma(buf, dim, x, dim - 1)).abs();
    }
    (sum_x / (dim as f64), sum_y / (dim as f64))
}

/// Steeper walls get black patches from the light compiler.
#[test]
fn full_size_starters_have_no_walls_that_are_too_steep_for_the_light() {
    let (lo, hi) = (DVec2::splat(-10240.0), DVec2::splat(10240.0));
    for (archetype, _) in EXPECTED_ARCHETYPE_HASHES {
        let network = default_network(archetype, lo, hi, 0.0, 1100.0, 11);
        let cfg = LandscapeConfig {
            archetype,
            seed: 11,
            width: 257,
            height: 257,
            world_min: lo,
            world_max: hi,
            base_z: 0.0,
            amplitude_hu: 1100.0,
            corridors: network.corridors(),
            ..LandscapeConfig::default()
        };
        let (hf, _) = generate_landscape_heightfield(&cfg).expect("landscape");
        let steepest = (0..257 * 256)
            .flat_map(|i| {
                let (x, y) = (i % 257, i / 257);
                let here = hf.get(x, y);
                let right = if x < 256 { hf.get(x + 1, y) } else { here };
                [(right - here).abs(), (hf.get(x, y + 1) - here).abs()]
            })
            .fold(0.0, f64::max);
        let slope = (steepest / 80.0).atan().to_degrees();
        assert!(slope < 70.0, "{archetype:?} has a wall of {slope:.1}°");
    }
}
