//! Authoritative Empires 2.39 & Source Scale Gauge and building footprint catalog (`Paket 4.1b`).
//!
//! Shared across `omni-view`, `omni-session`, and `omni-app` so the 3D/2D Measure tool (`C`) and
//! clearance badges always agree on exact Hammer Unit bounds and pass/tight/blocked thresholds.

use serde::{Deserialize, Serialize};

/// Standardized Source / Empires 2.39 clearance gauge or building footprint preset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleGaugeKind {
    Infantry,
    HeavyTank,
    BeBarracks,
    NfBarracks,
    BeVehicleFactory,
    NfVehicleFactory,
    BeRefinery,
    NfRefinery,
    BeArmory,
    NfArmory,
    BeRadar,
    NfRadar,
    BeCommandVehicle,
    NfCommandVehicle,
}

/// Dimensions and clearance thresholds (in Hammer Units) for a [`ScaleGaugeKind`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScaleGaugeSpec {
    pub kind: ScaleGaugeKind,
    pub label_en: &'static str,
    pub label_de: &'static str,
    pub width_hu: f64,
    pub length_hu: f64,
    pub height_hu: f64,
    pub min_clear_width_hu: f64,
    pub comfortable_width_hu: f64,
}

/// Clearance evaluation status reported by the Measure tool (`C`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GaugeClearanceStatus {
    Pass,
    Tight,
    Blocked,
}

/// Complete catalog of Empires 2.39 & Source scale gauges in deterministic UI order.
pub const SCALE_GAUGES: &[ScaleGaugeSpec] = &[
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::Infantry,
        label_en: "Infantry",
        label_de: "Infanterie",
        width_hu: 32.0,
        length_hu: 32.0,
        height_hu: 72.0,
        min_clear_width_hu: 36.0,
        comfortable_width_hu: 48.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::HeavyTank,
        label_en: "Heavy Tank",
        label_de: "Schwerer Panzer",
        width_hu: 216.0,
        length_hu: 360.0,
        height_hu: 144.0,
        min_clear_width_hu: 216.0,
        comfortable_width_hu: 240.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::BeBarracks,
        label_en: "BE Barracks",
        label_de: "BE Kaserne",
        width_hu: 1120.0,
        length_hu: 756.0,
        height_hu: 320.0,
        min_clear_width_hu: 756.0,
        comfortable_width_hu: 820.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::NfBarracks,
        label_en: "NF Barracks",
        label_de: "NF Kaserne",
        width_hu: 992.0,
        length_hu: 714.0,
        height_hu: 544.0,
        min_clear_width_hu: 714.0,
        comfortable_width_hu: 778.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::BeVehicleFactory,
        label_en: "BE Vehicle Factory",
        label_de: "BE Fahrzeugfabrik",
        width_hu: 1948.0,
        length_hu: 1230.0,
        height_hu: 540.0,
        min_clear_width_hu: 1230.0,
        comfortable_width_hu: 1294.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::NfVehicleFactory,
        label_en: "NF Vehicle Factory",
        label_de: "NF Fahrzeugfabrik",
        width_hu: 1334.0,
        length_hu: 1656.0,
        height_hu: 686.0,
        min_clear_width_hu: 1334.0,
        comfortable_width_hu: 1398.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::BeRefinery,
        label_en: "BE Refinery",
        label_de: "BE Raffinerie",
        width_hu: 490.0,
        length_hu: 501.0,
        height_hu: 340.0,
        min_clear_width_hu: 490.0,
        comfortable_width_hu: 554.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::NfRefinery,
        label_en: "NF Refinery",
        label_de: "NF Raffinerie",
        width_hu: 368.0,
        length_hu: 468.0,
        height_hu: 359.0,
        min_clear_width_hu: 368.0,
        comfortable_width_hu: 432.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::BeArmory,
        label_en: "BE Armory",
        label_de: "BE Waffenkammer",
        width_hu: 1152.0,
        length_hu: 480.0,
        height_hu: 354.0,
        min_clear_width_hu: 480.0,
        comfortable_width_hu: 544.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::NfArmory,
        label_en: "NF Armory",
        label_de: "NF Waffenkammer",
        width_hu: 453.0,
        length_hu: 400.0,
        height_hu: 322.0,
        min_clear_width_hu: 400.0,
        comfortable_width_hu: 464.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::BeRadar,
        label_en: "BE Radar",
        label_de: "BE Radar",
        width_hu: 784.0,
        length_hu: 850.0,
        height_hu: 558.0,
        min_clear_width_hu: 784.0,
        comfortable_width_hu: 848.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::NfRadar,
        label_en: "NF Radar",
        label_de: "NF Radar",
        width_hu: 672.0,
        length_hu: 576.0,
        height_hu: 544.0,
        min_clear_width_hu: 576.0,
        comfortable_width_hu: 640.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::BeCommandVehicle,
        label_en: "BE Command Vehicle",
        label_de: "BE Kommandofahrzeug",
        width_hu: 166.0,
        length_hu: 332.0,
        height_hu: 190.0,
        min_clear_width_hu: 166.0,
        comfortable_width_hu: 190.0,
    },
    ScaleGaugeSpec {
        kind: ScaleGaugeKind::NfCommandVehicle,
        label_en: "NF Command Vehicle",
        label_de: "NF Kommandofahrzeug",
        width_hu: 284.0,
        length_hu: 542.0,
        height_hu: 290.0,
        min_clear_width_hu: 284.0,
        comfortable_width_hu: 308.0,
    },
];

impl ScaleGaugeKind {
    /// All scale gauge kinds in the same deterministic order as [`SCALE_GAUGES`].
    pub const ALL: [ScaleGaugeKind; 14] = [
        Self::Infantry,
        Self::HeavyTank,
        Self::BeBarracks,
        Self::NfBarracks,
        Self::BeVehicleFactory,
        Self::NfVehicleFactory,
        Self::BeRefinery,
        Self::NfRefinery,
        Self::BeArmory,
        Self::NfArmory,
        Self::BeRadar,
        Self::NfRadar,
        Self::BeCommandVehicle,
        Self::NfCommandVehicle,
    ];

    /// Returns the authoritative [`ScaleGaugeSpec`] entry for this gauge kind.
    pub const fn spec(self) -> &'static ScaleGaugeSpec {
        match self {
            Self::Infantry => &SCALE_GAUGES[0],
            Self::HeavyTank => &SCALE_GAUGES[1],
            Self::BeBarracks => &SCALE_GAUGES[2],
            Self::NfBarracks => &SCALE_GAUGES[3],
            Self::BeVehicleFactory => &SCALE_GAUGES[4],
            Self::NfVehicleFactory => &SCALE_GAUGES[5],
            Self::BeRefinery => &SCALE_GAUGES[6],
            Self::NfRefinery => &SCALE_GAUGES[7],
            Self::BeArmory => &SCALE_GAUGES[8],
            Self::NfArmory => &SCALE_GAUGES[9],
            Self::BeRadar => &SCALE_GAUGES[10],
            Self::NfRadar => &SCALE_GAUGES[11],
            Self::BeCommandVehicle => &SCALE_GAUGES[12],
            Self::NfCommandVehicle => &SCALE_GAUGES[13],
        }
    }
}

/// Evaluates horizontal (and optional vertical) clearance against a [`ScaleGaugeKind`].
///
/// - Any non-finite span or span strictly below `min_clear_width_hu` / `height_hu` returns
///   [`GaugeClearanceStatus::Blocked`].
/// - A passing vertical span with horizontal span in `[min_clear_width_hu, comfortable_width_hu)`
///   returns [`GaugeClearanceStatus::Tight`].
/// - Horizontal spans at or above `comfortable_width_hu` (with valid height) return
///   [`GaugeClearanceStatus::Pass`].
pub fn evaluate_measure_clearance(
    gauge: ScaleGaugeKind,
    horizontal_span_hu: f64,
    vertical_span_hu: Option<f64>,
) -> GaugeClearanceStatus {
    let spec = gauge.spec();
    if !horizontal_span_hu.is_finite() || horizontal_span_hu < spec.min_clear_width_hu {
        return GaugeClearanceStatus::Blocked;
    }
    if let Some(vertical_hu) = vertical_span_hu
        && (!vertical_hu.is_finite() || vertical_hu < spec.height_hu)
    {
        return GaugeClearanceStatus::Blocked;
    }
    if horizontal_span_hu < spec.comfortable_width_hu {
        GaugeClearanceStatus::Tight
    } else {
        GaugeClearanceStatus::Pass
    }
}
