//! The same crate must not be solid in one place and open in another.

use omni_checks::{SuggestedFix, run_all_checks};
use omni_map::{Entity, Map};

fn reported(props: &[(&str, &str)]) -> Option<Vec<String>> {
    let mut map = Map::sealed_test_room().unwrap();
    for (i, (model, solid)) in props.iter().enumerate() {
        map.entities.push(
            Entity::point(format!("p{i}"), "prop_static")
                .with_property("model", *model)
                .with_property("solid", *solid),
        );
    }
    let finding = run_all_checks(&map)
        .findings
        .into_iter()
        .find(|f| f.code == "prop_solid_only_in_places")?;
    let Some(SuggestedFix::SetEntityProperty {
        entity_ids, value, ..
    }) = finding.fix
    else {
        panic!("one click must repair it");
    };
    assert_eq!(value, "6");
    Some(entity_ids)
}

#[test]
fn only_models_with_both_kinds_are_reported() {
    let (crate_a, bush) = ("models/props/crate.mdl", "models/props/bush.mdl");
    assert_eq!(
        reported(&[
            (crate_a, "6"),
            ("Models\\props\\Crate.mdl", "0"),
            (bush, "0")
        ]),
        Some(vec!["p1".to_owned()])
    );
    assert_eq!(reported(&[(crate_a, "6"), (bush, "0"), (bush, "0")]), None);
}
