//! Tests for Paket 6.1a: read-only Source IVP `.phy` convex collision hull parser & loader.

use omni_source::{ModelLibrary, PhyParseError, discover_empires_game_dir, parse_phy_bytes};

/// Build a synthetic binary IVP `.phy` payload with one solid containing two tetrahedron ledges.
///
/// Layout inside `solid` (starting at `pos = 16`):
/// - `pos + 0..4`: `solid_size` (bytes after the 4-byte size field)
/// - `pos + 4..8`: `b"VPHY"`
/// - `cs_off = pos + 32`
/// - `cs_off + 32..36`: `lt_root_rel` (= 48)
/// - `cs_off + 44..48`: `b"IVPS"`
/// - `cs_off + 48`: root ledgetree node (28 bytes) -> left child at `+28`, right child at `+56`
/// - `cs_off + 76`: leaf 0 (28 bytes) -> ledge 0 at `cs_off + 132`
/// - `cs_off + 104`: leaf 1 (28 bytes) -> ledge 1 at `cs_off + 212`
/// - `cs_off + 132`: ledge 0 (16-byte hdr + 4 tris * 16 bytes = 80 bytes)
/// - `cs_off + 212`: ledge 1 (16-byte hdr + 4 tris * 16 bytes = 80 bytes)
/// - `cs_off + 292`: vertex table (8 IVP vertices * 16 bytes = 128 bytes)
///
/// Total compact surface size from `cs_off`: 420 bytes -> `solid_size = 32 - 4 + 420 = 448`.
fn build_two_ledge_phy(surfaceprop_footer: &str) -> Vec<u8> {
    let cs_rel = 32usize;
    let cs_len = 420usize;
    let solid_size = (cs_rel - 4) + cs_len;
    let mut buf = vec![0u8; 16 + 4 + solid_size];

    // Header (<4i): hdr_size=16, hdr_id=0, solid_count=1, checksum=0.
    buf[0..4].copy_from_slice(&16i32.to_le_bytes());
    buf[8..12].copy_from_slice(&1i32.to_le_bytes());

    let pos = 16usize;
    buf[pos..pos + 4].copy_from_slice(&(solid_size as i32).to_le_bytes());
    buf[pos + 4..pos + 8].copy_from_slice(b"VPHY");

    let cs_off = pos + cs_rel;
    let root_off = cs_off + 48;
    let leaf0_off = root_off + 28; // cs_off + 76
    let leaf1_off = root_off + 56; // cs_off + 104
    let ledge0_off = cs_off + 132;
    let ledge1_off = cs_off + 212;
    let verts_off = cs_off + 292;

    buf[cs_off + 32..cs_off + 36].copy_from_slice(&48i32.to_le_bytes());
    buf[cs_off + 44..cs_off + 48].copy_from_slice(b"IVPS");

    // Root node: off_right = +56 (leaf 1), left child implicitly at root + 28 (leaf 0).
    buf[root_off..root_off + 4].copy_from_slice(&56i32.to_le_bytes());
    // Leaf 0: off_right = 0, off_compact_ledge = ledge0_off - leaf0_off.
    let l0_rel = (ledge0_off - leaf0_off) as i32;
    buf[leaf0_off + 4..leaf0_off + 8].copy_from_slice(&l0_rel.to_le_bytes());
    // Leaf 1: off_right = 0, off_compact_ledge = ledge1_off - leaf1_off.
    let l1_rel = (ledge1_off - leaf1_off) as i32;
    buf[leaf1_off + 4..leaf1_off + 8].copy_from_slice(&l1_rel.to_le_bytes());

    // Helper to write a 4-triangle tetrahedron ledge referencing vertex indices `vbase..vbase+4`.
    let tet_tris: [[u16; 3]; 4] = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]];
    let mut write_ledge = |ledge_off: usize, vbase: u16| {
        let c_pt_off = (verts_off as i32) - (ledge_off as i32);
        buf[ledge_off..ledge_off + 4].copy_from_slice(&c_pt_off.to_le_bytes());
        buf[ledge_off + 12..ledge_off + 14].copy_from_slice(&4u16.to_le_bytes());
        for (ti, [a, b, c]) in tet_tris.iter().enumerate() {
            let toff = ledge_off + 16 + ti * 16;
            buf[toff + 4..toff + 6].copy_from_slice(&(vbase + a).to_le_bytes());
            buf[toff + 8..toff + 10].copy_from_slice(&(vbase + b).to_le_bytes());
            buf[toff + 12..toff + 14].copy_from_slice(&(vbase + c).to_le_bytes());
        }
    };
    write_ledge(ledge0_off, 0);
    write_ledge(ledge1_off, 4);

    // 8 IVP vertices in meters: two disjoint tetrahedra.
    let ivp_verts: [[f32; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [0.254, 0.0, 0.0],
        [0.0, 0.0, 0.508],
        [0.0, -0.762, 0.0],
        [1.0, 0.0, 0.0],
        [1.254, 0.0, 0.0],
        [1.0, 0.0, 0.508],
        [1.0, -0.762, 0.0],
    ];
    for (i, [x, y, z]) in ivp_verts.iter().enumerate() {
        let vo = verts_off + i * 16;
        buf[vo..vo + 4].copy_from_slice(&x.to_le_bytes());
        buf[vo + 4..vo + 8].copy_from_slice(&y.to_le_bytes());
        buf[vo + 8..vo + 12].copy_from_slice(&z.to_le_bytes());
    }

    buf.extend_from_slice(surfaceprop_footer.as_bytes());
    buf
}

fn assert_vec3_close(got: [f32; 3], expected: [f32; 3]) {
    for i in 0..3 {
        assert!(
            (got[i] - expected[i]).abs() < 1e-3,
            "axis {i}: got {}, expected {}",
            got[i],
            expected[i]
        );
    }
}

#[test]
fn parses_two_ledge_synthetic_phy_and_converts_axes() {
    let bytes = build_two_ledge_phy("solid {\n\"SuRfAcEpRoP\" \"concrete\"\n}\n");
    let model = parse_phy_bytes(&bytes)
        .expect("parse valid .phy")
        .expect("non-empty hulls");

    assert!(model.concave);
    assert_eq!(model.surfaceprop, "concrete");
    assert_eq!(model.hulls.len(), 2);

    // Note: LIFO stack pushes right (leaf 1) first, then left (leaf 0), so hull 0 is leaf 0.
    let h0 = &model.hulls[0];
    assert_eq!(h0.vertices.len(), 4);
    assert_eq!(h0.triangles.len(), 4);
    assert_vec3_close(h0.vertices[0], [0.0, 0.0, 0.0]);
    assert_vec3_close(h0.vertices[1], [10.0, 0.0, 0.0]);
    assert_vec3_close(h0.vertices[2], [0.0, 20.0, 0.0]);
    assert_vec3_close(h0.vertices[3], [0.0, 0.0, 30.0]);
    assert_eq!(h0.triangles[0], [0, 1, 2]);
    assert_eq!(h0.triangles[3], [1, 3, 2]);

    // Hull 1 remaps original vertex indices 4..8 cleanly to 0..4.
    let h1 = &model.hulls[1];
    assert_eq!(h1.vertices.len(), 4);
    assert_eq!(h1.triangles.len(), 4);
    assert_vec3_close(h1.vertices[0], [(1.0f64 / 0.0254) as f32, 0.0, 0.0]);
    assert_eq!(h1.triangles[0], [0, 1, 2]);
    assert_eq!(h1.triangles[2], [0, 3, 1]);
}

#[test]
fn defaults_surfaceprop_and_returns_none_for_zero_solids() {
    let bytes = build_two_ledge_phy("solid { \"mass\" \"50\" }\n");
    let model = parse_phy_bytes(&bytes).expect("parse").expect("some");
    assert_eq!(model.surfaceprop, "default");

    let mut zero = vec![0u8; 16];
    zero[0..4].copy_from_slice(&16i32.to_le_bytes());
    assert_eq!(parse_phy_bytes(&zero), Ok(None));
}

#[test]
fn rejects_truncated_header_bad_magic_and_ledgetree_cycle() {
    assert_eq!(
        parse_phy_bytes(&[0u8; 8]),
        Err(PhyParseError::TruncatedHeader)
    );

    let mut bad_hdr = vec![0u8; 16];
    bad_hdr[0..4].copy_from_slice(&8i32.to_le_bytes());
    assert_eq!(
        parse_phy_bytes(&bad_hdr),
        Err(PhyParseError::InvalidHeaderSize(8))
    );

    let mut bad_magic = build_two_ledge_phy("");
    bad_magic[20..24].copy_from_slice(b"NOPE");
    assert!(matches!(
        parse_phy_bytes(&bad_magic),
        Err(PhyParseError::UnsupportedMagic(_, _))
    ));

    // Point root's right branch back to itself (off_right = 0 won't branch; point leaf 0's parent
    // at root: root.off_right = 28 -> leaf0_off = root + 28, leaf0.off_right = -28 -> root!).
    let mut cycle = build_two_ledge_phy("");
    let root_off = 16 + 32 + 48;
    let leaf0_off = root_off + 28;
    cycle[root_off..root_off + 4].copy_from_slice(&28i32.to_le_bytes());
    cycle[leaf0_off..leaf0_off + 4].copy_from_slice(&(-28i32).to_le_bytes());
    assert_eq!(parse_phy_bytes(&cycle), Err(PhyParseError::LedgetreeCycle));

    // Non-finite vertex coordinate must fail cleanly.
    let mut nan_phy = build_two_ledge_phy("");
    let verts_off = 16 + 32 + 292;
    nan_phy[verts_off..verts_off + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert_eq!(
        parse_phy_bytes(&nan_phy),
        Err(PhyParseError::NonFiniteCoordinate)
    );
}

#[test]
fn deduplicates_leaves_referencing_same_compact_ledge() {
    let mut dup = build_two_ledge_phy("");
    let cs_off = 16 + 32;
    let leaf1_off = cs_off + 104;
    let ledge0_off = cs_off + 132;
    let rel_to_l0 = (ledge0_off - leaf1_off) as i32;
    dup[leaf1_off + 4..leaf1_off + 8].copy_from_slice(&rel_to_l0.to_le_bytes());

    let model = parse_phy_bytes(&dup).expect("parse dup").expect("some");
    assert_eq!(model.hulls.len(), 1);
    assert!(!model.concave);
}

#[test]
fn loads_real_empires_vpk_phy_when_installed() {
    let Some(game_dir) = discover_empires_game_dir() else {
        return;
    };
    let lib = ModelLibrary::open_empires(&game_dir).expect("open Empires ModelLibrary");
    let candidates = [
        "models/common/props_foliage/lake/rocklarge_a.mdl",
        "models/props/czechhedgehog.mdl",
    ];
    let mut decoded_any = false;
    for model_path in candidates {
        if let Some(phy) = lib.load_model_phy(model_path) {
            assert!(!phy.hulls.is_empty(), "{model_path} produced 0 hulls");
            assert!(
                phy.hulls
                    .iter()
                    .all(|h| !h.vertices.is_empty() && !h.triangles.is_empty()),
                "{model_path} has empty hull"
            );
            assert!(
                phy.hulls
                    .iter()
                    .flat_map(|h| h.vertices.iter())
                    .all(|v| v[0].is_finite() && v[1].is_finite() && v[2].is_finite()),
                "{model_path} has non-finite vertex"
            );
            decoded_any = true;
        }
    }
    assert!(
        decoded_any,
        "expected at least one real Empires model .phy to decode from {}",
        game_dir.display()
    );
}
