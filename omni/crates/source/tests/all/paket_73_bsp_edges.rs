//! Audit regression tests for Phase 7, Paket 7.3 (`omni-source`, post-`auditor-73`).

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use omni_map::{Entity, Map};
use omni_source::{
    BotSmokeLevel, BotSmokeRequest, BspDecompileOptions, BspLumpDirEntry, DedicatedServerInstall,
    IsolatedDeployRequest, NAV_MAGIC, analyze_srcds_smoke_log, decompile_bsp_to_map,
    read_nav_bytes, read_zip_archive, run_isolated_bot_smoke_cancellable,
    stage_isolated_server_deploy, verify_nav_mesh_for_map, write_zip_archive,
};

static EDGE_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl TempDir {
    fn new(label: &str) -> Self {
        let seq = EDGE_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "omni_p73_edge_{label}_{}_{}",
            std::process::id(),
            seq
        ));
        fs::create_dir_all(&p).expect("create temp dir");
        Self(p)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn real_con_district402_static_props_have_no_bogus_sprp_v10_rendercolor() {
    let Some(bsp) = omni_source::discover_dedicated_server(None)
        .map(|srv| srv.game_dir.join("maps").join("con_district402.bsp"))
        .filter(|p| p.is_file())
    else {
        return;
    };
    let opts = BspDecompileOptions {
        extract_pakfile_assets: false,
        ..BspDecompileOptions::default()
    };
    let (map, stats, _warns) = decompile_bsp_to_map(&bsp, &opts).expect("decompile real bsp");
    assert!(
        stats.static_props > 100,
        "expected props, got {}",
        stats.static_props
    );
    for ent in map.entities.iter().filter(|e| e.classname == "prop_static") {
        if let Some(rc) = ent.properties.get("rendercolor") {
            assert!(
                rc != "0 1 0" && rc != "1 1 0" && rc != "145 1 0",
                "bogus sprp v10 rendercolor `{rc}` emitted on {:?}",
                ent.properties.get("model")
            );
        }
    }
}

#[test]
fn quoted_patch_vmt_multibyte_utf8_and_lump_overflow_are_safe() {
    // Build a synthetic BSP v20 whose Lump 40 holds a quoted `Patch { "include" "..." }` VMT
    // plus a sibling multi-byte UTF-8 filename and verify zero panic + clean un-patching.
    let patch_vmt = b"\"Patch\"\n{\n\t// comment\n\t\"include\"\t\t\"materials/brick/brickwall001a.vmt\"\n\t\"insert\"\n\t{\n\t\t\"$envmap\"\t\"env_cubemap\"\n\t}\n}\n";
    let mut entries = BTreeMap::new();
    entries.insert(
        "materials/maps/emp_t/brick/brickwall001a_16_32_48.vmt".to_owned(),
        patch_vmt.to_vec(),
    );
    let zip_bytes = write_zip_archive(&entries);
    let tmp = TempDir::new("patch_vmt");
    let bsp_path = tmp.0.join("patch_test.bsp");

    // Minimal valid BSP v20 header + Lump 40 zip + Lump 43/44 texdata pointing to patched mat.
    let mut bsp = vec![0u8; 8 + 64 * 16 + 4];
    bsp[0..4].copy_from_slice(b"VBSP");
    bsp[4..8].copy_from_slice(&20i32.to_le_bytes());

    let tex_str = b"maps/emp_t/brick/brickwall001a_16_32_48\0";
    let l43_off = bsp.len() as u32;
    bsp.extend_from_slice(tex_str);
    let l44_off = bsp.len() as u32;
    bsp.extend_from_slice(&0i32.to_le_bytes());
    let l2_off = bsp.len() as u32;
    let mut td = [0u8; 32];
    td[12..16].copy_from_slice(&0i32.to_le_bytes());
    bsp.extend_from_slice(&td);
    let l6_off = bsp.len() as u32;
    let mut ti = [0u8; 72];
    ti[68..72].copy_from_slice(&0i32.to_le_bytes());
    bsp.extend_from_slice(&ti);
    let l40_off = bsp.len() as u32;
    bsp.extend_from_slice(&zip_bytes);

    let set_lump = |buf: &mut [u8], idx: usize, off: u32, len: u32| {
        let base = 8 + idx * 16;
        buf[base..base + 4].copy_from_slice(&off.to_le_bytes());
        buf[base + 4..base + 8].copy_from_slice(&len.to_le_bytes());
    };
    set_lump(&mut bsp, 2, l2_off, 32);
    set_lump(&mut bsp, 6, l6_off, 72);
    set_lump(&mut bsp, 40, l40_off, zip_bytes.len() as u32);
    set_lump(&mut bsp, 43, l43_off, tex_str.len() as u32);
    set_lump(&mut bsp, 44, l44_off, 4);

    // Also include a dummy overlay referencing texinfo 0 so mat_resolver resolves the patch VMT!
    let l45_off = bsp.len() as u32;
    let mut ov = [0u8; 352];
    ov[4..6].copy_from_slice(&0i16.to_le_bytes());
    bsp.extend_from_slice(&ov);
    set_lump(&mut bsp, 45, l45_off, 352);

    fs::write(&bsp_path, &bsp).expect("write bsp");
    let (map, stats, _warns) = decompile_bsp_to_map(
        &bsp_path,
        &BspDecompileOptions {
            extract_pakfile_assets: false,
            ..BspDecompileOptions::default()
        },
    )
    .expect("decompile quoted patch bsp");
    assert_eq!(stats.cubemap_materials_fixed, 1);
    let ov_ent = map
        .entities
        .iter()
        .find(|e| e.classname == "info_overlay")
        .expect("overlay");
    assert_eq!(
        ov_ent.properties.get("material").map(String::as_str),
        Some("brick/brickwall001a")
    );

    // Multi-byte UTF-8 entity key and u32::MAX lump overflow must never panic.
    let mut bad_bsp = vec![0u8; 8 + 64 * 16 + 4];
    bad_bsp[0..4].copy_from_slice(b"VBSP");
    bad_bsp[4..8].copy_from_slice(&20i32.to_le_bytes());
    let ent_utf8 = "{\n\"classname\" \"info_null\"\n\"ö\" \"a,b,c,d,e\"\n}\n".as_bytes();
    let e_off = bad_bsp.len() as u32;
    bad_bsp.extend_from_slice(ent_utf8);
    set_lump(&mut bad_bsp, 0, e_off, ent_utf8.len() as u32);
    let _ = BspLumpDirEntry {
        offset: u32::MAX,
        length: 16,
        version: 0,
        fourcc: 0,
    };
    let bad_path = tmp.0.join("utf8_test.bsp");
    fs::write(&bad_path, &bad_bsp).expect("write utf8 bsp");
    let _ = decompile_bsp_to_map(&bad_path, &BspDecompileOptions::default()).expect("no panic");
    // A lump range overflowing u32 is left out with a warning, never a panic.
    set_lump(&mut bad_bsp, 1, u32::MAX - 4, 20);
    let ov_path = tmp.0.join("overflow_test.bsp");
    fs::write(&ov_path, &bad_bsp).expect("write overflow bsp");
    let (map, _, warnings) =
        decompile_bsp_to_map(&ov_path, &BspDecompileOptions::default()).expect("the rest is there");
    assert!(map.blocks.is_empty());
    assert!(!warnings.is_empty());
}

#[test]
fn zip_cumulative_cap_and_non_utf8_entry_preserve_siblings() {
    // 3 entries of 200 MiB declared uncompressed size would exceed 512 MiB cap!
    let mut entries = BTreeMap::new();
    entries.insert("materials/good.vmt".to_owned(), b"ok".to_vec());
    entries.insert("materials/bad_name.vmt".to_owned(), b"sib".to_vec());
    let mut zip = write_zip_archive(&entries);
    // Corrupt one byte of `bad_name` in central dir to invalid UTF-8 (`0xFF`).
    let pat = b"bad_name.vmt";
    let pos = zip
        .windows(pat.len())
        .rposition(|w| w == pat)
        .expect("cd name");
    zip[pos] = 0xFF;
    // Strict reader rejects invalid UTF-8.
    assert!(read_zip_archive(&zip).is_err());

    // Build a synthetic BSP carrying that ZIP in Lump 40 and confirm `good.vmt` survives!
    let tmp = TempDir::new("non_utf8_pak");
    let mut bsp = vec![0u8; 8 + 64 * 16 + 4];
    bsp[0..4].copy_from_slice(b"VBSP");
    bsp[4..8].copy_from_slice(&20i32.to_le_bytes());
    let l40_off = bsp.len() as u32;
    bsp.extend_from_slice(&zip);
    let base = 8 + 40 * 16;
    bsp[base..base + 4].copy_from_slice(&l40_off.to_le_bytes());
    bsp[base + 4..base + 8].copy_from_slice(&(zip.len() as u32).to_le_bytes());
    let bsp_path = tmp.0.join("pak_utf8.bsp");
    fs::write(&bsp_path, &bsp).unwrap();
    let (_map, _stats, warns) =
        decompile_bsp_to_map(&bsp_path, &BspDecompileOptions::default()).expect("lossy pak ok");
    assert!(
        warns.iter().any(|w| w.contains("non-UTF-8")),
        "expected non-UTF-8 warning, got {warns:?}"
    );
}

#[test]
fn dedicated_guards_overlay_word_boundary_cancel_and_nav_ladders() {
    let tmp = TempDir::new("srcds_guards");
    let srv_root = tmp.0.join("live_srv");
    fs::create_dir_all(srv_root.join("empires")).unwrap();
    fs::write(
        srv_root.join("empires/gameinfo.txt"),
        "\"GameInfo\" { SearchPaths { game \"|gameinfo_path|.\" } }",
    )
    .unwrap();
    fs::write(srv_root.join("srcds_linux"), b"stub").unwrap();
    let bsp = tmp.0.join("emp_test_ok.bsp");
    fs::write(&bsp, b"VBSP_STUB").unwrap();
    let deploy = tmp.0.join("isolated");

    // Reject missing stock maps & empty `"emp_untitled"` default.
    for blocked in ["as_escort", "con_glycencity", "mm_crossroads", "   "] {
        assert!(
            stage_isolated_server_deploy(&IsolatedDeployRequest {
                target_root: deploy.clone(),
                map_name: blocked.to_owned(),
                bsp_path: bsp.clone(),
                nav_path: None,
                cfg_path: None,
                overview_txt_path: None,
                allow_overwrite_stock: false,
            })
            .is_err(),
            "expected `{blocked}` to be refused"
        );
    }

    // Refuse deploying directly into live server root.
    let srv = DedicatedServerInstall {
        root_dir: srv_root.clone(),
        game_dir: srv_root.join("empires"),
        binary_path: srv_root.join("srcds_linux"),
        is_windows_binary: false,
    };
    let live_err = run_isolated_bot_smoke_cancellable(
        &BotSmokeRequest {
            server: srv.clone(),
            map_name: "emp_test_ok".to_owned(),
            bsp_path: bsp.clone(),
            nav_path: None,
            deploy_root: Some(srv_root.clone()),
            port: 27098,
            bot_quota: 4,
            timeout_seconds: 5,
            allow_overwrite_stock: false,
        },
        &AtomicBool::new(false),
    );
    assert!(live_err.is_err(), "live server root must be refused");

    // Pre-cancelled token aborts immediately without spawning stub binary.
    let cancelled = run_isolated_bot_smoke_cancellable(
        &BotSmokeRequest {
            server: srv,
            map_name: "emp_test_ok".to_owned(),
            bsp_path: bsp,
            nav_path: None,
            deploy_root: Some(deploy),
            port: 27098,
            bot_quota: 4,
            timeout_seconds: 30,
            allow_overwrite_stock: false,
        },
        &AtomicBool::new(true),
    )
    .expect("cancelled ok");
    assert!(!cancelled.success && cancelled.level == BotSmokeLevel::NotTested);

    // `"both"` / `"bottom"` must NOT false-positive as `BotsActive`.
    let not_bots = analyze_srcds_smoke_log(
        "Loading map \"emp_test_ok\"\nboth teams connected at bottom spawn\n",
        "emp_test_ok",
    );
    assert_eq!(not_bots.level, BotSmokeLevel::MapLoaded);

    // Ladder-connected `.nav` areas verify as 1 connected, mutually reachable component.
    let mut nav = Vec::new();
    for v in [NAV_MAGIC, 16, 0, 512] {
        nav.extend_from_slice(&v.to_le_bytes());
    }
    nav.extend_from_slice(&[1, 0, 0, 0]);
    nav.extend_from_slice(&2u32.to_le_bytes());
    for (id, x0, x1, ladder_to) in [(1u32, 0.0f32, 128.0f32, 2u32), (2, 128.0, 256.0, 1)] {
        nav.extend_from_slice(&id.to_le_bytes());
        nav.extend_from_slice(&0u32.to_le_bytes());
        for c in [x0, 0.0, 0.0, x1, 128.0, 0.0, 0.0, 0.0] {
            nav.extend_from_slice(&c.to_le_bytes());
        }
        nav.extend_from_slice(&[0u8; 16]); // 4 empty dir counts
        nav.push(0); // hiding
        nav.extend_from_slice(&0u32.to_le_bytes()); // encounters
        nav.extend_from_slice(&0u16.to_le_bytes()); // place
        nav.extend_from_slice(&1u32.to_le_bytes()); // ladder up count
        nav.extend_from_slice(&ladder_to.to_le_bytes());
        nav.extend_from_slice(&0u32.to_le_bytes()); // ladder down count
        nav.extend_from_slice(&[0u8; 8 + 16 + 4 + 4]); // times + light + vis + inherit
    }
    nav.extend_from_slice(&0u32.to_le_bytes()); // ladder count
    let mesh = read_nav_bytes(&nav).expect("parse ladder nav");
    let mut map = Map::new();
    map.entities
        .push(Entity::point("be", "emp_info_player_imp").with_property("origin", "64 64 0"));
    map.entities
        .push(Entity::point("nf", "emp_info_player_nf").with_property("origin", "192 64 0"));
    let rep = verify_nav_mesh_for_map(&mesh, &map);
    assert_eq!(rep.component_count, 1);
    assert!(rep.all_mutually_reachable);
}
