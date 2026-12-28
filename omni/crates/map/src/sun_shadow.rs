//! Direction of the shadows that vehicles, players and built structures cast in the game.
//!
//! Those shadows ignore `light_environment` and follow `shadow_control`. Its `angles` pitch counts
//! downwards, while the sun pitch counts upwards. If it is flat, the game draws the shadow of a
//! building as a dark rectangle around it, however well it matches the sun.

use crate::model::Entity;

/// Compared in the game on a barracks: a dark box at 20° and 38°, a natural shadow at 55° and 70°.
const MIN_SHADOW_PITCH_DEG: f64 = 55.0;
const FALLBACK_YAW_DEG: f64 = 135.0;

/// `angles` for a `shadow_control` that falls the same way as the light of `sun_angles` (`pitch yaw
/// roll`) and the separate `sun_pitch` value, which wins if it is set, as in the light compiler.
/// Under a low sun the shadow falls steeper than the light, so buildings keep a clean shadow.
pub fn shadow_angles(sun_angles: &str, sun_pitch: &str) -> String {
    let [angles_pitch, yaw] = pitch_and_yaw(sun_angles).unwrap_or([0.0, FALLBACK_YAW_DEG]);
    let own_pitch = sun_pitch.trim().parse::<f64>().ok();
    let down = [own_pitch, Some(angles_pitch)]
        .into_iter()
        .flatten()
        .map(f64::abs)
        .find(|p| p.is_finite() && *p > 0.01)
        .unwrap_or(MIN_SHADOW_PITCH_DEG)
        .clamp(MIN_SHADOW_PITCH_DEG, 90.0);
    let round = |v: f64| (v * 100.0).round() / 100.0;
    format!("{} {} 0", round(down), round(yaw))
}

/// `angles` for a `shadow_control` that matches this `light_environment`.
pub fn shadow_angles_for_sun(sun: &Entity) -> String {
    let read = |key: &str| {
        sun.properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map_or("", |(_, v)| v.as_str())
    };
    shadow_angles(read("angles"), read("pitch"))
}

/// Reads pitch and yaw from a `pitch yaw roll` value.
pub fn pitch_and_yaw(angles: &str) -> Option<[f64; 2]> {
    let mut parts = angles.split_whitespace().map(str::parse::<f64>);
    let pair = [parts.next()?.ok()?, parts.next()?.ok()?];
    pair.iter().all(|v| v.is_finite()).then_some(pair)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shadows_fall_down_the_same_way_as_the_sun() {
        assert_eq!(shadow_angles("0 135 0", "-60"), "60 135 0");
        assert_eq!(shadow_angles("-70 154 0", ""), "70 154 0");
        assert_eq!(shadow_angles("-70 154 0", "-61.25"), "61.25 154 0");
        assert_eq!(shadow_angles("0 80 0", "-38"), "55 80 0", "low sun");
        assert_eq!(shadow_angles("", "broken"), "55 135 0");
        let sun = Entity::point("sun", "light_environment")
            .with_property("Angles", "0 79 0")
            .with_property("pitch", "-44");
        assert_eq!(shadow_angles_for_sun(&sun), "55 79 0");
    }
}
