//! Verified Empires 2.39 faction, building-kind, and physical footprint specifications
//! matching `core/empires_build_catalog.py`.

use glam::DVec3;
use serde::{Deserialize, Serialize};

/// Empires 2.39 playable factions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EmpFaction {
    Be,
    Nf,
}

/// Empires 2.39 commander & engineer building types matching `core/empires_build_catalog.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EmpBuildingKind {
    VehicleFactory,
    Barracks,
    Refinery,
    Radar,
    Armory,
    RepairPad,
    MgTurret,
    MlTurret,
}

impl EmpBuildingKind {
    pub const ALL: [Self; 8] = [
        Self::VehicleFactory,
        Self::Barracks,
        Self::Refinery,
        Self::Radar,
        Self::Armory,
        Self::RepairPad,
        Self::MgTurret,
        Self::MlTurret,
    ];
}

/// Verified Empires 2.39 commander placement & collision hull dimensions in Hammer Units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EmpBuildingSpec {
    pub faction: EmpFaction,
    pub kind: EmpBuildingKind,
    pub collision_radius_hu: f64,
    pub collision_height_hu: f64,
    pub length_hu: f64,
    pub width_hu: f64,
    pub height_hu: f64,
    /// Height of the underside of the box above the ground under the cursor.
    pub ground_lift_hu: f64,
    pub has_exit_front: bool,
    pub requires_resource_node: bool,
}

macro_rules! emp_spec_table {
    ($fac:expr, $kind:expr; $( ($f:ident, $k:ident) => ($r:expr, $ch:expr, $l:expr, $w:expr, $h:expr, $lift:expr, $exit:expr, $res:expr); )*) => {
        match ($fac, $kind) {
            $( (EmpFaction::$f, EmpBuildingKind::$k) => EmpBuildingSpec {
                faction: EmpFaction::$f,
                kind: EmpBuildingKind::$k,
                collision_radius_hu: $r,
                collision_height_hu: $ch,
                length_hu: $l,
                width_hu: $w,
                height_hu: $h,
                ground_lift_hu: $lift,
                has_exit_front: $exit,
                requires_resource_node: $res,
            }, )*
        }
    };
}

/// Returns the verified Empires 2.39 specification for `(faction, kind)`.
pub const fn emp_building_spec(faction: EmpFaction, kind: EmpBuildingKind) -> EmpBuildingSpec {
    emp_spec_table! { faction, kind;
        (Be, VehicleFactory) => (600.0, 300.0, 1948.0, 1229.0, 540.0, 24.0, true, false);
        (Nf, VehicleFactory) => (600.0, 500.0, 1334.0, 1656.0, 686.0, 24.0, true, false);
        (Be, Barracks) => (375.0, 185.0, 1120.0, 756.0, 321.0, 24.0, true, false);
        (Nf, Barracks) => (350.0, 210.0, 992.0, 714.0, 545.0, 24.0, true, false);
        (Be, Refinery) => (240.0, 220.0, 490.0, 501.0, 340.0, 24.0, false, true);
        (Nf, Refinery) => (240.0, 220.0, 369.0, 467.0, 359.0, 24.0, false, true);
        (Be, Radar) => (380.0, 420.0, 850.0, 782.0, 558.0, 24.0, false, false);
        (Nf, Radar) => (290.0, 390.0, 672.0, 576.0, 545.0, 24.0, false, false);
        (Be, Armory) => (200.0, 200.0, 1153.0, 479.0, 355.0, 24.0, true, false);
        (Nf, Armory) => (170.0, 190.0, 453.0, 400.0, 322.0, 24.0, true, false);
        (Be, RepairPad) => (450.0, 310.0, 1132.0, 1800.0, 437.0, 24.0, true, false);
        (Nf, RepairPad) => (425.0, 340.0, 990.0, 1700.0, 520.0, 24.0, true, false);
        (Be, MgTurret) => (60.0, 60.0, 131.0, 120.0, 56.0, 14.0, false, false);
        (Nf, MgTurret) => (60.0, 60.0, 125.0, 125.0, 61.0, 14.0, false, false);
        (Be, MlTurret) => (60.0, 60.0, 123.0, 123.0, 56.0, 14.0, false, false);
        (Nf, MlTurret) => (60.0, 60.0, 129.0, 129.0, 61.0, 14.0, false, false);
    }
}

/// The game holds a building this far above the ground under the cursor.
pub const PLACEMENT_LIFT_HU: f64 = 14.0;
/// At eight points around the building the ground may be this far below that height.
pub const PLACEMENT_MAX_DROP_HU: f64 = 50.0;

/// Outer box of a standing building, measured on the models of the game.
pub(crate) fn building_box(class: &str) -> Option<(DVec3, DVec3)> {
    let (lo, hi) = match class {
        "emp_building_imp_vehiclefactory" => ([-748.0, -552.0, -131.0], [1200.0, 677.0, 409.0]),
        "emp_building_nf_vehiclefactory" => ([-414.0, -828.0, -147.0], [920.0, 828.0, 538.0]),
        "emp_building_imp_barracks" => ([-560.0, -378.0, -128.0], [560.0, 378.0, 193.0]),
        "emp_building_nf_barracks" => ([-496.0, -357.0, -272.0], [496.0, 357.0, 272.0]),
        "emp_building_imp_refinery" => ([-245.0, -256.0, -128.0], [245.0, 245.0, 212.0]),
        "emp_building_nf_refinery" => ([-207.0, -247.0, -103.0], [162.0, 220.0, 256.0]),
        "emp_building_imp_radar" => ([-392.0, -392.0, -128.0], [392.0, 459.0, 430.0]),
        "emp_building_nf_radar" => ([-288.0, -288.0, -144.0], [384.0, 288.0, 400.0]),
        "emp_building_imp_armory" => ([-576.0, -245.0, -147.0], [576.0, 234.0, 207.0]),
        "emp_building_nf_armory" => ([-203.0, -200.0, -128.0], [250.0, 200.0, 194.0]),
        "emp_building_imp_repairstation" => ([-540.0, -900.0, -129.0], [591.0, 900.0, 308.0]),
        "emp_building_nf_repairstation" => ([-495.0, -850.0, -128.0], [495.0, 850.0, 392.0]),
        _ => return None,
    };
    Some((DVec3::from_array(lo), DVec3::from_array(hi)))
}
