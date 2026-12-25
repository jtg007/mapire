//! Verified Empires 2.39 faction, building-kind, and physical footprint specifications
//! matching `core/empires_build_catalog.py`.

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
    pub ground_lift_hu: f64,
    pub min_normal_z: f64,
    pub max_ring_drop_hu: f64,
    pub max_ring_rise_hu: f64,
    pub has_exit_front: bool,
    pub requires_resource_node: bool,
}

macro_rules! emp_spec_table {
    ($fac:expr, $kind:expr; $( ($f:ident, $k:ident) => ($r:expr, $ch:expr, $l:expr, $w:expr, $h:expr, $lift:expr, $nz:expr, $drop:expr, $rise:expr, $exit:expr, $res:expr); )*) => {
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
                min_normal_z: $nz,
                max_ring_drop_hu: $drop,
                max_ring_rise_hu: $rise,
                has_exit_front: $exit,
                requires_resource_node: $res,
            }, )*
        }
    };
}

/// Returns the verified Empires 2.39 specification for `(faction, kind)`.
pub const fn emp_building_spec(faction: EmpFaction, kind: EmpBuildingKind) -> EmpBuildingSpec {
    emp_spec_table! { faction, kind;
        (Be, VehicleFactory) => (600.0, 300.0, 1948.0, 1229.0, 540.0, 10.0, 0.94, 50.0, 32.0, true, false);
        (Nf, VehicleFactory) => (600.0, 500.0, 1334.0, 1656.0, 686.0, 10.0, 0.94, 50.0, 32.0, true, false);
        (Be, Barracks) => (375.0, 185.0, 1120.0, 756.0, 321.0, 10.0, 0.92, 50.0, 30.0, true, false);
        (Nf, Barracks) => (350.0, 210.0, 992.0, 714.0, 545.0, 10.0, 0.92, 50.0, 30.0, true, false);
        (Be, Refinery) => (240.0, 220.0, 490.0, 501.0, 340.0, 10.0, 0.90, 50.0, 28.0, false, true);
        (Nf, Refinery) => (240.0, 220.0, 369.0, 467.0, 359.0, 10.0, 0.90, 50.0, 28.0, false, true);
        (Be, Radar) => (380.0, 420.0, 850.0, 782.0, 558.0, 10.0, 0.92, 50.0, 30.0, false, false);
        (Nf, Radar) => (290.0, 390.0, 672.0, 576.0, 545.0, 10.0, 0.92, 50.0, 30.0, false, false);
        (Be, Armory) => (200.0, 200.0, 1153.0, 479.0, 355.0, 10.0, 0.90, 48.0, 28.0, true, false);
        (Nf, Armory) => (170.0, 190.0, 453.0, 400.0, 322.0, 10.0, 0.90, 48.0, 28.0, true, false);
        (Be, RepairPad) => (450.0, 310.0, 1132.0, 1800.0, 437.0, 10.0, 0.93, 50.0, 30.0, true, false);
        (Nf, RepairPad) => (425.0, 340.0, 990.0, 1700.0, 520.0, 10.0, 0.93, 50.0, 30.0, true, false);
        (Be, MgTurret) => (60.0, 60.0, 131.0, 120.0, 56.0, 14.0, 0.86, 46.0, 24.0, false, false);
        (Nf, MgTurret) => (60.0, 60.0, 125.0, 125.0, 61.0, 14.0, 0.86, 46.0, 24.0, false, false);
        (Be, MlTurret) => (60.0, 60.0, 123.0, 123.0, 56.0, 14.0, 0.86, 46.0, 24.0, false, false);
        (Nf, MlTurret) => (60.0, 60.0, 129.0, 129.0, 61.0, 14.0, 0.86, 46.0, 24.0, false, false);
    }
}
