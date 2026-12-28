//! Shadows that run flat across the ground or point away from the sun.

use omni_checks::{Severity, SuggestedFix, run_all_checks};
use omni_map::{Entity, Map};

/// Severity and suggested angles for a shadow under a sun at yaw 135, 38° high.
fn reported(angles: &str) -> Option<(Severity, String)> {
    let mut map = Map::sealed_test_room().unwrap();
    map.entities.retain(|e| e.classname != "light_environment");
    map.entities.push(
        Entity::point("sun", "light_environment")
            .with_property("angles", "0 135 0")
            .with_property("pitch", "-38"),
    );
    map.entities
        .push(Entity::point("shadow", "shadow_control").with_property("angles", angles));
    let finding = run_all_checks(&map)
        .findings
        .into_iter()
        .find(|f| f.code == "shadow_direction_off")?;
    let Some(SuggestedFix::SetEntityProperty { value, .. }) = finding.fix else {
        panic!("one click must repair it");
    };
    Some((finding.severity, value))
}

#[test]
fn flat_and_misplaced_shadows_are_reported_with_a_repair() {
    let wanted = || "55 135 0".to_owned();
    assert_eq!(reported("0 135 0"), Some((Severity::Warning, wanted())));
    assert_eq!(reported("38 135 0"), Some((Severity::Warning, wanted())));
    assert_eq!(reported("55 250 0"), Some((Severity::Info, wanted())));
    assert_eq!(reported(&wanted()), None);
    assert_eq!(reported("60 -200 0"), None, "same way, other notation");
    assert_eq!(reported("80 30 0"), None, "steep, points nowhere");
    assert_eq!(reported("0 0 0"), None, "the game uses its own default");
}
