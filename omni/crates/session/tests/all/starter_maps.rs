//! Every starting map must be playable right away: sealed, corner bases, level ground, no errors.

use omni_session::{
    CheckReport, Map, Session, Severity, StarterGround, StarterOptions, StarterSize,
    analyze_map_economy, build_starter_map, canonical_map_hash, run_3d_voxel_leak_radar,
    sample_displacement_height_at, starter_preview,
};

fn origin(map: &Map, class: &str) -> glam::DVec3 {
    map.entities
        .iter()
        .find(|e| e.classname == class)
        .and_then(|e| e.origin())
        .unwrap_or_else(|| panic!("missing {class}"))
}

fn options(ground: StarterGround, size: StarterSize) -> StarterOptions {
    StarterOptions {
        ground,
        size,
        ..StarterOptions::default()
    }
}

fn assert_playable(opts: &StarterOptions, map: &Map, report: &CheckReport) {
    let label = format!("{}:{}", opts.ground.slug(), opts.size.slug());
    let half = opts.span_hu() * 0.5;

    let problems: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.severity != Severity::Info)
        .map(|f| (&f.code, &f.message_en))
        .collect();
    assert!(
        problems.is_empty(),
        "{label} must start clean: {problems:#?}"
    );
    let leak = run_3d_voxel_leak_radar(map);
    assert!(!leak.leaked, "{label} leaks: {leak:?}");

    // Bases sit in opposite corners, mirrored through the map center at equal height.
    let imp = origin(map, "emp_imp_commander");
    let nf = origin(map, "emp_nf_commander");
    assert_eq!(imp.truncate(), -nf.truncate(), "{label}");
    assert_eq!(imp.z - 16.0, nf.z - 90.0, "{label}");
    assert!(imp.x == imp.y && imp.x < 0.0, "{label} {imp}");
    // Landscapes keep room for the border mountains behind the base.
    // On the smallest maps the room for a factory and a radar takes a larger share.
    let from_corner = (half + imp.x) / half;
    let most = if opts.size == StarterSize::Small {
        0.42
    } else {
        0.36
    };
    assert!(
        from_corner <= most,
        "{label}: base is not in the corner: {from_corner:.3}"
    );

    let economy = analyze_map_economy(map);
    assert_eq!(
        economy.be.natural_nodes, economy.nf.natural_nodes,
        "{label}"
    );
    assert!(economy.total_nodes >= 4, "{label}");

    // No resource point between both teams, and the preview shows exactly the free ones.
    let free: Vec<_> = map
        .entities
        .iter()
        .filter(|e| e.classname == "emp_resource_point")
        .filter_map(|e| e.origin())
        .collect();
    let middle = (imp.truncate() + nf.truncate()) * 0.5;
    let clear = imp.truncate().distance(nf.truncate()) * 0.05;
    assert!(
        free.iter().all(|p| p.truncate().distance(middle) > clear),
        "{label}: resource point in the middle"
    );
    // Both bases bring one more point below their finished refinery.
    let shown = starter_preview(opts, 48).expect("preview").nodes.len();
    assert_eq!(shown + 2, free.len(), "{label}");

    let fog = map
        .entities
        .iter()
        .find(|e| e.classname == "env_fog_controller")
        .expect("fog");
    assert!(fog.properties["farz"].parse::<u32>().unwrap() >= 49_152);

    // Players spawn at the barracks, like on the official maps.
    let spawn_point = |e: &omni_session::Entity| e.classname.starts_with("emp_info_player");
    assert!(!map.entities.iter().any(spawn_point), "{label}");

    // Buildings and resource points stand exactly on level ground.
    for ent in &map.entities {
        let lift = match ent.classname.as_str() {
            "emp_resource_point" => 10.0,
            c if c.starts_with("emp_building_") => 0.0,
            _ => continue,
        };
        let o = ent.origin().expect("origin");
        let floor = match opts.ground {
            StarterGround::Flat => 0.0,
            StarterGround::Landscape(_) => {
                sample_displacement_height_at(&map.blocks, o.x, o.y, None)
                    .unwrap_or_else(|| panic!("{label}: no ground below {}", ent.id))
            }
        };
        assert!(
            (o.z - lift - floor).abs() < 0.6,
            "{label}: {} floats or sinks (ground {floor}, origin {o})",
            ent.id
        );
    }
}

/// Limits that keep every starting map light for the compilers and in the game.
fn assert_light(opts: &StarterOptions, map: &Map) {
    let label = format!("{}:{}", opts.ground.slug(), opts.size.slug());
    let count = |class: &str| map.entities.iter().filter(|e| e.classname == class).count();
    let tiles = map
        .blocks
        .iter()
        .flat_map(|b| &b.faces)
        .filter(|f| f.displacement.is_some())
        .count();
    assert!(
        tiles <= 1024,
        "{label}: {tiles} terrain tiles (engine: 2048)"
    );
    assert!(count("prop_static") <= 2600, "{label}: too many props");
    assert!(count("info_overlay") <= 400, "{label}: engine allows 512");
    assert!(
        count("env_cubemap") <= 1,
        "{label}: one reflection per water"
    );
    let faces: usize = map.blocks.iter().map(|b| b.faces.len()).sum();
    assert!(faces <= 12_000, "{label}: {faces} brush faces");

    // Each differently high sealing block cuts the map into more pieces, which made VVIS run for
    // minutes. Only one slab and the fill below dry land at a sea may seal the terrain.
    let half = opts.span_hu() * 0.5;
    let grid = (opts.span_hu() / 1024.0).ceil() as usize;
    let sealing = map
        .blocks
        .iter()
        .filter(|b| {
            b.name
                .as_deref()
                .is_some_and(|n| n.starts_with("terrain_") || n.starts_with("disp_sealer_"))
        })
        .count();
    assert!(sealing <= 1 + grid * grid / 2, "{label}: {sealing} seals");

    for prop in map.entities.iter().filter(|e| e.classname == "prop_static") {
        let fade: f64 = prop.properties["fademaxdist"].parse().expect("fade");
        assert!(fade > 0.0, "{label}: {} is always drawn", prop.id);
        // The baked shadow of a bush stays when the bush fades out, as a black spot on the ground.
        let model = &prop.properties["model"];
        let shadow = prop.properties.get("disableshadows").map(String::as_str) != Some("1");
        let tree = omni_map::is_tree_model(model);
        assert_eq!(shadow, tree || fade > 5000.0, "{label}: {model} {fade}");
    }
    assert!(
        omni_map::has_boundary_wall(map, -glam::DVec2::splat(half), glam::DVec2::splat(half)),
        "{label}: players can leave the map"
    );
}

fn check_ground(ground: StarterGround) {
    let mut failed = false;
    for size in StarterSize::ALL {
        let opts = options(ground, size);
        let start = std::time::Instant::now();
        let session = Session::new_from_starter(&opts).expect("starting map");
        println!(
            "{}:{} built in {:?}, {} blocks, {} entities",
            ground.slug(),
            size.slug(),
            start.elapsed(),
            session.map().blocks.len(),
            session.map().entities.len()
        );
        for f in session.run_checks().findings {
            println!(
                "@{}:{} {:?} {} {}",
                ground.slug(),
                size.slug(),
                f.severity,
                f.code,
                f.message_en
            );
        }
        failed |= std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_playable(&opts, session.map(), &session.run_checks());
            assert_light(&opts, session.map());
        }))
        .is_err();
    }
    assert!(!failed);
}

#[test]
fn flat_arena_is_playable_in_every_size() {
    check_ground(StarterGround::ALL[0]);
}

#[test]
fn highlands_are_playable_in_every_size() {
    check_ground(StarterGround::ALL[1]);
}

#[test]
fn canyon_is_playable_in_every_size() {
    check_ground(StarterGround::ALL[2]);
}

#[test]
fn coast_is_playable_in_every_size() {
    check_ground(StarterGround::ALL[3]);
}

#[test]
fn islands_are_playable_in_every_size() {
    check_ground(StarterGround::ALL[4]);
}

#[test]
fn mesa_is_playable_in_every_size() {
    check_ground(StarterGround::ALL[5]);
}

#[test]
fn fortress_is_playable_in_every_size() {
    check_ground(StarterGround::ALL[6]);
}

#[test]
fn default_options_are_the_classic_starter_and_maps_are_repeatable() {
    let classic = Session::new_empires_starter().expect("starter");
    let default = build_starter_map(&StarterOptions::default()).expect("default");
    assert_eq!(
        canonical_map_hash(classic.map()),
        canonical_map_hash(&default)
    );

    let a = StarterOptions::parse("islands:small:dusk:42").expect("spec");
    let hash = |o| canonical_map_hash(&build_starter_map(o).expect("map"));
    assert_eq!(hash(&a), hash(&a));
    let b = StarterOptions {
        seed: 43,
        ..a.clone()
    };
    assert_ne!(hash(&a), hash(&b));
}

#[test]
fn text_choice_accepts_names_and_explains_mistakes() {
    let o = StarterOptions::parse("Coast").expect("plain name");
    assert_eq!(o.ground.slug(), "coast");
    assert_eq!(o.size, StarterSize::Large, "landscapes suggest a large map");
    assert!(o.sky.is_none());
    let o = StarterOptions::parse("mesa:9:huge").expect("any order");
    assert_eq!((o.size, o.seed), (StarterSize::Huge, 9));
    assert!(
        StarterOptions::parse("moon")
            .unwrap_err()
            .contains("islands")
    );
    assert!(
        StarterOptions::parse("flat:big")
            .unwrap_err()
            .contains("huge")
    );
}

#[test]
fn previews_show_the_real_terrain_with_both_bases() {
    let mut seen = std::collections::BTreeSet::new();
    for ground in StarterGround::ALL {
        let p = starter_preview(&options(ground, StarterSize::Medium), 72).expect("preview");
        assert_eq!(p.rgba.len(), 72 * 72 * 4);
        assert!(p.bases[0][0] < 0.25 && p.bases[0][1] > 0.75);
        assert!(p.bases[1][0] > 0.75 && p.bases[1][1] < 0.25);
        assert!(
            seen.insert(p.rgba),
            "{} looks like another map",
            ground.slug()
        );
    }
}
