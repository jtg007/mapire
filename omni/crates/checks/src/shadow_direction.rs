//! Shadows of vehicles, players and buildings that do not fall the way the sun shines.

use omni_map::{Map, pitch_and_yaw, shadow_angles_for_sun};

use crate::{CheckCategory, CheckFinding, Severity, SuggestedFix};

/// Flatter than this, the game draws the shadow of a building as a dark rectangle around it.
const FLAT_PITCH_DEG: f64 = 45.0;
/// Steeper than this, nobody can tell which way a shadow points.
const STEEP_PITCH_DEG: f64 = 75.0;
const MAX_YAW_OFF_DEG: f64 = 45.0;

pub(crate) fn check_shadow_direction(map: &Map, findings: &mut Vec<CheckFinding>) {
    let first = |class: &str| {
        map.entities
            .iter()
            .find(|e| e.classname.eq_ignore_ascii_case(class))
    };
    let (Some(control), Some(sun)) = (first("shadow_control"), first("light_environment")) else {
        return;
    };
    let value = |key: &str| control.properties.get(key).map_or("", String::as_str);
    let Some([pitch, yaw]) = pitch_and_yaw(value("angles")) else {
        return;
    };
    // The game replaces `0 0 0` with its own steep default.
    if (pitch == 0.0 && yaw == 0.0) || value("disableallshadows").trim() == "1" {
        return;
    }
    let wanted = shadow_angles_for_sun(sun);
    let sun_yaw = pitch_and_yaw(&wanted).map_or(yaw, |a| a[1]);
    let yaw_off = ((yaw - sun_yaw + 180.0).rem_euclid(360.0) - 180.0).abs();
    let (severity, message_en, message_de) = if pitch < FLAT_PITCH_DEG {
        (
            Severity::Warning,
            format!(
                "The shadows of buildings and vehicles fall too flat, so the game draws a dark rectangle around every building. Set the angles of shadow_control to '{wanted}'."
            ),
            format!(
                "Die Schatten von Gebäuden und Fahrzeugen fallen zu flach, das Spiel malt dadurch ein dunkles Rechteck um jedes Gebäude. Die Winkel von shadow_control auf '{wanted}' stellen."
            ),
        )
    } else if pitch < STEEP_PITCH_DEG && yaw_off > MAX_YAW_OFF_DEG {
        (
            Severity::Info,
            format!(
                "The shadows of buildings and vehicles point {yaw_off:.0}° away from the sunlight. Set the angles of shadow_control to '{wanted}'."
            ),
            format!(
                "Die Schatten von Gebäuden und Fahrzeugen zeigen {yaw_off:.0}° an der Sonne vorbei. Die Winkel von shadow_control auf '{wanted}' stellen."
            ),
        )
    } else {
        return;
    };
    findings.push(CheckFinding {
        code: "shadow_direction_off".to_owned(),
        category: CheckCategory::AtmosphereFog,
        severity,
        message_en,
        message_de,
        target_ids: vec![control.id.clone()],
        fix: Some(SuggestedFix::SetEntityProperty {
            entity_ids: vec![control.id.clone()],
            key: "angles".to_owned(),
            value: wanted,
        }),
    });
}
