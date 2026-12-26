//! Raum 1 Acceptance Tests: lossless VMF round-trip for visgroups, connections,
//! displacements (`dispinfo`), repo fixtures, and real official Empires VMFs.

use std::sync::Arc;

use glam::DVec3;
use omni_map::{Block, Entity, IoConnection, Map, VisgroupDef, parse_dispinfo_vmf};
use omni_source::{
    create_empires_starter_map, discover_empires_game_dir, discover_repo_root, export_vmf,
    import_vmf, read_vmf,
};

fn count_displacements(map: &Map) -> usize {
    map.blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
        .flat_map(|b| b.faces.iter())
        .filter(|f| f.displacement.is_some())
        .count()
}

fn assert_vec3_slice_close(label: &str, field: &str, orig: &[[f64; 3]], rt: &[[f64; 3]], eps: f64) {
    assert_eq!(rt.len(), orig.len(), "{label}: {field} len drifted");
    for (i, (a, b)) in orig.iter().zip(rt).enumerate() {
        for c in 0..3 {
            assert!(
                (a[c] - b[c]).abs() <= eps,
                "{label}: {field}[{i}][{c}] drifted ({} -> {})",
                a[c],
                b[c]
            );
        }
    }
}

fn assert_displacements_preserved(label: &str, orig_b: &Block, rt_b: &Block) {
    assert_eq!(
        rt_b.faces.len(),
        orig_b.faces.len(),
        "{label}: face count drifted on block `{}`",
        orig_b.id
    );
    for (fi, (orig_f, rt_f)) in orig_b.faces.iter().zip(&rt_b.faces).enumerate() {
        match (&orig_f.displacement, &rt_f.displacement) {
            (None, None) => {}
            (Some(orig_d), Some(rt_d)) => {
                let ctx = format!("{label}: block `{}` face {fi}", orig_b.id);
                orig_d
                    .validate()
                    .unwrap_or_else(|e| panic!("{ctx}: orig invalid: {e}"));
                rt_d.validate()
                    .unwrap_or_else(|e| panic!("{ctx}: rt invalid: {e}"));
                assert_eq!(rt_d.power, orig_d.power, "{ctx}: power drifted");
                assert_eq!(rt_d.side(), orig_d.side(), "{ctx}: side drifted");
                assert_eq!(
                    rt_d.vertex_count(),
                    orig_d.vertex_count(),
                    "{ctx}: vertex_count drifted"
                );
                assert_eq!(rt_d.subdiv, orig_d.subdiv, "{ctx}: subdiv drifted");
                assert_eq!(rt_d.flags, orig_d.flags, "{ctx}: flags drifted");
                assert!(
                    (rt_d.elevation - orig_d.elevation).abs() <= 1e-6,
                    "{ctx}: elevation drifted ({} -> {})",
                    orig_d.elevation,
                    rt_d.elevation
                );
                assert_vec3_slice_close(
                    &ctx,
                    "start_pos",
                    &[orig_d.start_pos],
                    &[rt_d.start_pos],
                    1e-6,
                );
                assert_vec3_slice_close(&ctx, "normals", &orig_d.normals, &rt_d.normals, 1e-6);
                assert_vec3_slice_close(&ctx, "offsets", &orig_d.offsets, &rt_d.offsets, 1e-6);
                assert_vec3_slice_close(
                    &ctx,
                    "offset_normals",
                    &orig_d.offset_normals,
                    &rt_d.offset_normals,
                    1e-6,
                );
                assert_eq!(
                    rt_d.distances.len(),
                    orig_d.distances.len(),
                    "{ctx}: distances len drifted"
                );
                for (i, (a, b)) in orig_d.distances.iter().zip(&rt_d.distances).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-6,
                        "{ctx}: distances[{i}] drifted ({a} -> {b})"
                    );
                }
                assert_eq!(
                    rt_d.alphas.len(),
                    orig_d.alphas.len(),
                    "{ctx}: alphas len drifted"
                );
                for (i, (a, b)) in orig_d.alphas.iter().zip(&rt_d.alphas).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-4,
                        "{ctx}: alphas[{i}] drifted ({a} -> {b})"
                    );
                }
                assert_eq!(
                    rt_d.triangle_tags, orig_d.triangle_tags,
                    "{ctx}: triangle_tags drifted"
                );
                assert_eq!(
                    rt_d.allowed_verts, orig_d.allowed_verts,
                    "{ctx}: allowed_verts drifted"
                );
            }
            _ => panic!(
                "{label}: displacement presence drifted on block `{}` face {fi}",
                orig_b.id
            ),
        }
    }
}

fn count_connections(map: &Map) -> usize {
    map.entities.iter().map(|e| e.connections.len()).sum()
}

fn assert_vmf_map_roundtrip_lossless(label: &str, original: &Map) {
    let exported = export_vmf(original).unwrap_or_else(|e| panic!("{label}: export failed: {e}"));
    let reloaded =
        import_vmf(&exported).unwrap_or_else(|e| panic!("{label}: reimport failed: {e}"));

    assert_eq!(
        reloaded.blocks.len(),
        original.blocks.len(),
        "{label}: world block count drifted"
    );
    assert_eq!(
        reloaded.entities.len(),
        original.entities.len(),
        "{label}: entity count drifted"
    );
    let orig_classes: Vec<&str> = original
        .entities
        .iter()
        .map(|e| e.classname.as_str())
        .collect();
    let rt_classes: Vec<&str> = reloaded
        .entities
        .iter()
        .map(|e| e.classname.as_str())
        .collect();
    assert_eq!(
        rt_classes, orig_classes,
        "{label}: entity classnames drifted"
    );
    assert_eq!(
        reloaded.visgroups, original.visgroups,
        "{label}: visgroups drifted"
    );
    assert_eq!(
        count_connections(&reloaded),
        count_connections(original),
        "{label}: I/O connections count drifted"
    );
    assert_eq!(
        count_displacements(&reloaded),
        count_displacements(original),
        "{label}: displacement face count drifted"
    );
    for (orig_b, rt_b) in original.blocks.iter().zip(&reloaded.blocks) {
        assert_eq!(
            rt_b.visgroup_ids, orig_b.visgroup_ids,
            "{label}: solid visgroup_ids drifted"
        );
        assert_displacements_preserved(label, orig_b, rt_b);
    }
    for (orig_e, rt_e) in original.entities.iter().zip(&reloaded.entities) {
        assert_eq!(
            rt_e.visgroup_ids, orig_e.visgroup_ids,
            "{label}: entity visgroup_ids drifted"
        );
        assert_eq!(
            rt_e.connections.len(),
            orig_e.connections.len(),
            "{label}: entity connections drifted on `{}`",
            orig_e.classname
        );
        assert_eq!(
            rt_e.blocks.len(),
            orig_e.blocks.len(),
            "{label}: entity block count drifted on `{}`",
            orig_e.classname
        );
        for (orig_b, rt_b) in orig_e.blocks.iter().zip(&rt_e.blocks) {
            assert_displacements_preserved(label, orig_b, rt_b);
        }
    }
}

#[test]
fn lossless_visgroups_connections_and_dispinfo_roundtrip() {
    let mut map = Map::sealed_test_room().expect("sealed room");
    map.visgroups.push(VisgroupDef {
        id: 10,
        name: "Terrain".to_owned(),
        color: [80, 180, 90],
    });
    map.visgroups.push(VisgroupDef {
        id: 11,
        name: "Logic".to_owned(),
        color: [92, 156, 230],
    });

    map.blocks[0].visgroup_ids.push(10);
    map.blocks[0].faces[5].displacement = Some(Arc::new(
        parse_dispinfo_vmf(
            "dispinfo\n{\n\t\"power\" \"2\"\n\t\"startposition\" \"[-16 -16 0]\"\n\t\"elevation\" \"0\"\n\tnormals\n\t{\n\t\t\"row0\" \"0 0 1 0 0 1 0 0 1 0 0 1 0 0 1\"\n\t}\n}\n",
        )
        .expect("parse fixture dispinfo"),
    ));

    let mut btn = Entity::point("btn_1", "func_button")
        .with_property("origin", "64 64 48")
        .with_property("targetname", "gate_btn");
    btn.visgroup_ids.push(11);
    btn.connections.push(IoConnection {
        output: "OnPressed".to_owned(),
        target: "gate_door".to_owned(),
        input: "Open".to_owned(),
        parameter: String::new(),
        delay: 0.0,
        refire_count: -1,
    });
    btn.connections.push(IoConnection {
        output: "OnPressed".to_owned(),
        target: "gate_relay".to_owned(),
        input: "Trigger".to_owned(),
        parameter: "alpha,beta".to_owned(), // triggers \x1b separator
        delay: 1.5,
        refire_count: 1,
    });
    map.entities.push(btn);

    let mut door_blk = Block::from_aabb(
        "door_leaf",
        DVec3::new(288.0, 96.0, 0.0),
        DVec3::new(304.0, 160.0, 112.0),
        "DEV/DEV_MEASUREWALL01D",
    )
    .expect("door block");
    door_blk.visgroup_ids.push(11);
    let mut door = Entity::brush("door_1", "func_door", vec![door_blk])
        .with_property("targetname", "gate_door");
    door.visgroup_ids.push(11);
    map.entities.push(door);

    assert_vmf_map_roundtrip_lossless("rich_lossless_map", &map);

    let text = export_vmf(&map).expect("export");
    let rt = import_vmf(&text).expect("import");
    assert_eq!(count_displacements(&rt), 1);
    assert_eq!(count_connections(&rt), 2);
    let rt_btn = rt
        .entities
        .iter()
        .find(|e| e.classname == "func_button")
        .expect("btn");
    assert_eq!(rt_btn.connections[1].parameter, "alpha,beta");
    assert!((rt_btn.connections[1].delay - 1.5).abs() < 1e-6);
    assert_eq!(rt_btn.connections[1].refire_count, 1);
}

#[test]
fn repo_vmf_fixtures_roundtrip_cleanly() {
    let Some(root) = discover_repo_root() else {
        if cfg!(windows) {
            return;
        }
        panic!("repo root not found on Linux");
    };
    let fixtures = [
        "omni/crates/source/tests/fixtures/vmf/minimal_valid.vmf",
        "omni/crates/source/tests/fixtures/vmf/comments.vmf",
    ];
    for rel in fixtures {
        let path = root.join(rel);
        let parsed = read_vmf(&path).unwrap_or_else(|e| panic!("read {rel}: {e}"));
        assert_vmf_map_roundtrip_lossless(rel, &parsed);
    }
    let dup_raw = std::fs::read_to_string(
        root.join("omni/crates/source/tests/fixtures/vmf/duplicate_keys.vmf"),
    )
    .expect("read duplicate_keys.vmf");
    let dup_tree =
        omni_source::vmf::parser::parse_raw_tree(&dup_raw).expect("parse duplicate_keys");
    assert!(!dup_tree.blocks.is_empty());
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn three_real_empires_maps_roundtrip_losslessly() {
    // Map 1: Full Empires starter map (always runs on Linux & Wine)
    let starter = create_empires_starter_map().expect("starter map");
    assert_vmf_map_roundtrip_lossless("empires_starter", &starter);

    // Maps 2 & 3: Official Valve/Empires mapsrc VMFs on Linux host
    let Some(game_dir) = discover_empires_game_dir() else {
        if cfg!(windows) {
            return;
        }
        panic!("Empires game dir must be discoverable on Linux host");
    };
    let mapsrc = game_dir.join("mapsrc");
    let official_maps = ["emp_variable_playercount_template.vmf", "emp_template.vmf"];
    for name in official_maps {
        let path = mapsrc.join(name);
        assert!(
            path.is_file(),
            "missing official Empires VMF: {}",
            path.display()
        );
        let parsed = read_vmf(&path).unwrap_or_else(|e| panic!("read {name}: {e}"));
        assert_vmf_map_roundtrip_lossless(name, &parsed);
        eprintln!(
            "Lossless round-trip OK for `{name}`: {} blocks, {} entities, {} visgroups, {} connections, {} displacements",
            parsed.blocks.len(),
            parsed.entities.len(),
            parsed.visgroups.len(),
            count_connections(&parsed),
            count_displacements(&parsed)
        );
    }
}
