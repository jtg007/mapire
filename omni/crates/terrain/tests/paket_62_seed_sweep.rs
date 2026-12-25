use std::time::Instant;

use omni_terrain::{LandscapeArchetype, SeedSweepCandidate, SeedSweepReport, evaluate_seed_sweep};

fn strictly_dominates(b: &SeedSweepCandidate, a: &SeedSweepCandidate) -> bool {
    let ge_all = b.buildable_flat_pct >= a.buildable_flat_pct
        && b.vehicle_walkable_pct >= a.vehicle_walkable_pct
        && b.symmetry_balance_pct >= a.symmetry_balance_pct;
    let gt_any = b.buildable_flat_pct > a.buildable_flat_pct
        || b.vehicle_walkable_pct > a.vehicle_walkable_pct
        || b.symmetry_balance_pct > a.symmetry_balance_pct;
    ge_all && gt_any
}

fn assert_report_invariants(report: &SeedSweepReport, expected_count: usize, base_seed: u64) {
    assert_eq!(report.candidates.len(), expected_count);
    for (i, c) in report.candidates.iter().enumerate() {
        assert_eq!(c.seed, base_seed.wrapping_add(i as u64));
        assert!(c.buildable_flat_pct.is_finite());
        assert!(c.vehicle_walkable_pct.is_finite());
        assert!(c.relief_hu.is_finite() && c.relief_hu >= 0.0);
        assert!(c.symmetry_balance_pct.is_finite());
        assert!(c.composite_score.is_finite());
        assert!((0.0..=100.0).contains(&c.buildable_flat_pct));
        assert!((0.0..=100.0).contains(&c.vehicle_walkable_pct));
        assert!((0.0..=100.0).contains(&c.symmetry_balance_pct));
        assert!((0.0..=100.0).contains(&c.composite_score));
        assert!(
            c.vehicle_walkable_pct + 1e-12 >= c.buildable_flat_pct,
            "walkable (<=28 deg) must be >= flat (<=12 deg)"
        );

        let dominated = report
            .candidates
            .iter()
            .enumerate()
            .any(|(j, other)| j != i && strictly_dominates(other, c));
        assert_eq!(
            c.is_pareto, !dominated,
            "Pareto flag mismatch for seed {}",
            c.seed
        );
    }

    assert!(
        report.candidates.iter().any(|c| c.is_pareto),
        "Pareto frontier must be non-empty"
    );
    let best = report
        .candidates
        .iter()
        .find(|c| c.seed == report.best_seed)
        .expect("best_seed must exist in candidates");
    assert!(best.is_pareto, "best_seed must lie on the Pareto frontier");
    for c in &report.candidates {
        assert!(best.composite_score >= c.composite_score);
    }
}

#[test]
fn seed_sweep_is_deterministic_and_serde_roundtrips() {
    let r1 = evaluate_seed_sweep(LandscapeArchetype::Highlands, 1000, 8, 8192.0, 640.0);
    let r2 = evaluate_seed_sweep(LandscapeArchetype::Highlands, 1000, 8, 8192.0, 640.0);
    assert_eq!(r1, r2);
    assert_report_invariants(&r1, 8, 1000);

    let json = serde_json::to_string(&r1).expect("serialize SeedSweepReport");
    let decoded: SeedSweepReport =
        serde_json::from_str(&json).expect("deserialize SeedSweepReport");
    assert_eq!(decoded, r1);
}

#[test]
fn seed_sweep_clamps_counts_and_handles_edge_inputs() {
    let low = evaluate_seed_sweep(LandscapeArchetype::Canyon, 7, 0, 4096.0, 512.0);
    assert_report_invariants(&low, 2, 7);

    let high = evaluate_seed_sweep(LandscapeArchetype::Mesa, 7, 99, 4096.0, 512.0);
    assert_report_invariants(&high, 16, 7);

    let wrap = evaluate_seed_sweep(LandscapeArchetype::Islands, u64::MAX, 3, 4096.0, 512.0);
    assert_report_invariants(&wrap, 3, u64::MAX);

    let flat = evaluate_seed_sweep(LandscapeArchetype::Highlands, 42, 4, 4096.0, 0.0);
    assert_report_invariants(&flat, 4, 42);
    for c in &flat.candidates {
        assert!((c.buildable_flat_pct - 100.0).abs() < 1e-9);
        assert!((c.vehicle_walkable_pct - 100.0).abs() < 1e-9);
        assert!((c.symmetry_balance_pct - 100.0).abs() < 1e-9);
        assert!((c.composite_score - 100.0).abs() < 1e-9);
        assert!(c.is_pareto);
    }

    let sanitized = evaluate_seed_sweep(LandscapeArchetype::Coast, 5, 2, f64::NAN, -256.0);
    assert_eq!(sanitized.world_span_hu, 4096.0);
    assert_eq!(sanitized.amplitude_hu, 256.0);
    assert_report_invariants(&sanitized, 2, 5);
}

#[test]
fn seed_sweep_covers_all_six_archetypes_with_fast_runtime() {
    let t0 = Instant::now();
    for arch in LandscapeArchetype::ALL {
        let report = evaluate_seed_sweep(arch, 1337, 8, 8192.0, 768.0);
        assert_eq!(report.archetype, arch);
        assert_report_invariants(&report, 8, 1337);
        assert!(
            report.candidates.iter().all(|c| c.relief_hu > 100.0),
            "{arch:?} produced unexpectedly flat terrain"
        );
    }
    let elapsed_ms = t0.elapsed().as_millis();
    // Generous ceiling covering unoptimized debug test runs (release runs 8 seeds in a few ms).
    assert!(
        cfg!(ci) || elapsed_ms < 2_000,
        "6x8 seed sweeps took too long: {elapsed_ms} ms"
    );
}
