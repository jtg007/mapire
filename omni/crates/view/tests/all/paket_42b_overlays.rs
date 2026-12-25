//! Tests for `.prt` portal wireframe and Cordon box overlays (`Paket 4.2b`).

use std::collections::{BTreeMap, BTreeSet};

use omni_map::Map;
use omni_view::{OverlayState, SceneMeshBuilder, SelectionState};

const PORTAL_COLOR: [f32; 4] = [0.18, 0.78, 0.96, 1.0];
const CORDON_ACTIVE_COLOR: [f32; 4] = [1.0, 0.58, 0.14, 1.0];
const CORDON_INACTIVE_COLOR: [f32; 4] = [0.75, 0.48, 0.24, 1.0];

fn empty_map() -> Map {
    Map::new()
}

fn build_lines(overlays: &OverlayState) -> Vec<omni_view::LineVertex> {
    SceneMeshBuilder::build(
        &empty_map(),
        &SelectionState::default(),
        overlays,
        &BTreeMap::new(),
        false,
    )
    .line_vertices
}

fn quantize(p: [f32; 3]) -> [i32; 3] {
    [
        p[0].round() as i32,
        p[1].round() as i32,
        p[2].round() as i32,
    ]
}

fn expected_aabb_edges(mn: [f32; 3], mx: [f32; 3]) -> BTreeSet<([i32; 3], [i32; 3])> {
    let c = [
        [mn[0], mn[1], mn[2]],
        [mx[0], mn[1], mn[2]],
        [mx[0], mx[1], mn[2]],
        [mn[0], mx[1], mn[2]],
        [mn[0], mn[1], mx[2]],
        [mx[0], mn[1], mx[2]],
        [mx[0], mx[1], mx[2]],
        [mn[0], mx[1], mx[2]],
    ];
    let pairs = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    pairs
        .into_iter()
        .map(|(i, j)| {
            let a = quantize(c[i]);
            let b = quantize(c[j]);
            if a <= b { (a, b) } else { (b, a) }
        })
        .collect()
}

#[test]
fn portal_edges_default_empty_and_append_two_vertices_per_edge() {
    let base = OverlayState::default();
    assert!(base.portal_edges.is_empty());
    assert_eq!(base.cordon_box, None);
    assert!(!base.cordon_active);

    let baseline_lines = build_lines(&base);
    let edges = vec![
        ([0.0, 0.0, 16.0], [128.0, 0.0, 16.0]),
        ([128.0, 0.0, 16.0], [128.0, 256.0, 64.0]),
        ([128.0, 256.0, 64.0], [0.0, 0.0, 16.0]),
    ];
    let with_portals = OverlayState {
        portal_edges: edges.clone(),
        ..OverlayState::default()
    };
    let portal_lines = build_lines(&with_portals);
    assert_eq!(portal_lines.len(), baseline_lines.len() + edges.len() * 2);

    let added = &portal_lines[baseline_lines.len()..];
    for (idx, (a, b)) in edges.iter().enumerate() {
        let v0 = &added[idx * 2];
        let v1 = &added[idx * 2 + 1];
        assert_eq!(v0.position, [a[0] as f32, a[1] as f32, a[2] as f32]);
        assert_eq!(v1.position, [b[0] as f32, b[1] as f32, b[2] as f32]);
        assert_eq!(v0.color, PORTAL_COLOR);
        assert_eq!(v1.color, PORTAL_COLOR);
    }

    let with_non_finite = OverlayState {
        portal_edges: vec![([f64::NAN, 0.0, 0.0], [10.0, 0.0, 0.0])],
        ..OverlayState::default()
    };
    assert_eq!(build_lines(&with_non_finite).len(), baseline_lines.len());
}

#[test]
fn cordon_box_none_adds_zero_and_some_emits_twelve_colored_edges() {
    let base = OverlayState::default();
    let baseline_lines = build_lines(&base);
    let mn = [-256.0, -128.0, -64.0];
    let mx = [512.0, 384.0, 192.0];

    for (active, expected_color) in [(true, CORDON_ACTIVE_COLOR), (false, CORDON_INACTIVE_COLOR)] {
        let overlays = OverlayState {
            cordon_box: Some((mn, mx)),
            cordon_active: active,
            ..OverlayState::default()
        };
        let lines = build_lines(&overlays);
        assert_eq!(lines.len(), baseline_lines.len() + 24);

        let added = &lines[baseline_lines.len()..];
        let mut actual_edges = BTreeSet::new();
        for seg in added.chunks_exact(2) {
            assert_eq!(seg[0].color, expected_color);
            assert_eq!(seg[1].color, expected_color);
            let a = quantize(seg[0].position);
            let b = quantize(seg[1].position);
            actual_edges.insert(if a <= b { (a, b) } else { (b, a) });
        }
        assert_eq!(
            actual_edges,
            expected_aabb_edges([-256.0, -128.0, -64.0], [512.0, 384.0, 192.0])
        );
    }

    // Inverted min/max corners normalize identically to canonical min/max.
    let inverted = OverlayState {
        cordon_box: Some((mx, mn)),
        cordon_active: true,
        ..OverlayState::default()
    };
    let inv_lines = build_lines(&inverted);
    assert_eq!(inv_lines.len(), baseline_lines.len() + 24);
    let mut inv_edges = BTreeSet::new();
    for seg in inv_lines[baseline_lines.len()..].chunks_exact(2) {
        let a = quantize(seg[0].position);
        let b = quantize(seg[1].position);
        inv_edges.insert(if a <= b { (a, b) } else { (b, a) });
    }
    assert_eq!(
        inv_edges,
        expected_aabb_edges([-256.0, -128.0, -64.0], [512.0, 384.0, 192.0])
    );

    // Non-finite corner skips emitting edges safely.
    let invalid = OverlayState {
        cordon_box: Some((mn, [f64::INFINITY, 0.0, 0.0])),
        cordon_active: true,
        ..OverlayState::default()
    };
    assert_eq!(build_lines(&invalid).len(), baseline_lines.len());
}

#[test]
fn combined_portal_and_cordon_overlays_do_not_interfere() {
    let baseline = build_lines(&OverlayState::default()).len();
    let overlays = OverlayState {
        portal_edges: vec![
            ([0.0, 0.0, 0.0], [64.0, 0.0, 0.0]),
            ([64.0, 0.0, 0.0], [64.0, 64.0, 0.0]),
        ],
        cordon_box: Some(([0.0, 0.0, 0.0], [128.0, 128.0, 128.0])),
        cordon_active: true,
        ..OverlayState::default()
    };
    let lines = build_lines(&overlays);
    assert_eq!(lines.len(), baseline + 4 + 24);
    assert!(
        lines[baseline..baseline + 4]
            .iter()
            .all(|v| v.color == PORTAL_COLOR)
    );
    assert!(
        lines[baseline + 4..]
            .iter()
            .all(|v| v.color == CORDON_ACTIVE_COLOR)
    );
}
