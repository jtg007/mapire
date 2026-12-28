use omni_map::{Entity, is_tree_model, recommended_prop_fade, smart_snap_and_fade_props};

#[test]
fn custom_and_scaled_trees_keep_long_tree_fade_distances() {
    for tree in [
        "models/mapire_custom/alpine_spruce_medium_01/alpine_spruce_medium_01.mdl",
        "models/mapire_scaled/alpine_larch_winter_01_s075_1cd4046850.mdl",
        "models/mapire_scaled/alpine_stone_pine_01_s090_100fdad4de.mdl",
    ] {
        assert!(is_tree_model(tree), "custom tree not detected: {tree}");
        let (fmin, fmax) = recommended_prop_fade(tree, 190.0);
        assert!(fmin >= 10_000 && fmax >= 15_000, "{tree}: ({fmin}, {fmax})");
    }
    assert!(!is_tree_model("models/props_c17/streetlamp01.mdl"));
    assert!(!is_tree_model("models/common/props_foliage/bush01.mdl"));

    let mut blocks = Vec::new();
    for gy in 0..4 {
        for gx in 0..4 {
            let x0 = (gx as f64) * 512.0;
            let y0 = (gy as f64) * 512.0;
            let mut b = omni_map::Block::from_aabb(
                format!("t_{gx}_{gy}"),
                glam::DVec3::new(x0, y0, -64.0),
                glam::DVec3::new(x0 + 512.0, y0 + 512.0, 0.0),
                "NATURE/GRASSFLOOR002A",
            )
            .unwrap();
            b.faces[5].displacement = Some(std::sync::Arc::new(
                omni_map::DisplacementGrid::flat(3, [x0, y0, 0.0]).unwrap(),
            ));
            blocks.push(b);
        }
    }
    let mut ents = vec![
        Entity::point("t1", "prop_static")
            .with_property("origin", "512 512 0")
            .with_property(
                "model",
                "models/mapire_custom/alpine_spruce_medium_01/alpine_spruce_medium_01.mdl",
            ),
    ];
    smart_snap_and_fade_props(&blocks, &mut ents, &[], false, false, true);
    let fmin: i32 = ents[0]
        .properties
        .get("fademindist")
        .unwrap()
        .parse()
        .unwrap();
    let fmax: u32 = ents[0]
        .properties
        .get("fademaxdist")
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        fmin >= 10_000 && fmax >= 15_000,
        "batch fade too short: ({fmin}, {fmax})"
    );
}
