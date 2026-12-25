//! Paket 3.3 Auto-Pakfile acceptance tests: custom 6-face skybox (LDR & `_hdr`), `empires/custom/*`,
//! recursive VMT includes, official VPK exclusion, and lossless Deflate Lump-40 preservation.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use omni_map::{Entity, Map};
use omni_source::{
    AutoPakRequest, BSP_LUMP_COUNT, BSP_MAGIC, LUMP_ENTITIES, LUMP_PAKFILE, NativeCompileProfile,
    PlayCompileOptions, auto_pack_bsp, compile_for_play, discover_compiler_toolchain,
    discover_empires_game_dir, list_bsp_pakfile_names, read_bsp_pakfile_entries, write_vmf,
};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("omni_p33p_{label}_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn require_real_empires_game_dir() -> Option<PathBuf> {
    if let Some(dir) = discover_empires_game_dir()
        && discover_compiler_toolchain(&dir).is_some()
    {
        return Some(dir);
    }
    #[cfg(not(target_os = "windows"))]
    panic!(
        "Empires game dir & native compilers must be available on Linux host for Paket 3.3 tests"
    );
    #[cfg(target_os = "windows")]
    {
        eprintln!("skipping live Empires Auto-Pakfile test on Windows/Wine target");
        None
    }
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn live_native_custom_skybox_auto_pakfile_packs_six_faces_into_real_bsp() {
    let Some(game_dir) = require_real_empires_game_dir() else {
        return;
    };
    let tmp = TempDir::new("live_custom_sky");
    let asset_root = tmp.path.join("project_assets");
    let sky_dir = asset_root.join("materials").join("skybox");
    let wall_dir = asset_root.join("materials").join("omni_custom");
    fs::create_dir_all(&sky_dir).expect("create sky dir");
    fs::create_dir_all(&wall_dir).expect("create wall dir");

    let sky_name = "omni_testsky_p33";
    for suf in ["bk", "dn", "ft", "lf", "rt", "up"] {
        let vmt = format!(
            "\"UnlitGeneric\"\n{{\n    \"$basetexture\" \"skybox/{sky_name}{suf}\"\n    \"$hdrbasetexture\" \"skybox/{sky_name}{suf}_hdr\"\n    \"$nofog\" 1\n}}\n"
        );
        fs::write(sky_dir.join(format!("{sky_name}{suf}.vmt")), vmt).expect("write sky vmt");
        fs::write(
            sky_dir.join(format!("{sky_name}{suf}.vtf")),
            format!("VTF_LDR_{suf}").as_bytes(),
        )
        .expect("write sky vtf");
        fs::write(
            sky_dir.join(format!("{sky_name}{suf}_hdr.vtf")),
            format!("VTF_HDR_{suf}").as_bytes(),
        )
        .expect("write sky hdr vtf");
    }
    fs::write(
        wall_dir.join("wall_01.vmt"),
        "\"LightmappedGeneric\"\n{\n    \"$basetexture\" \"omni_custom/wall_01\"\n}\n",
    )
    .expect("write wall vmt");
    fs::write(wall_dir.join("wall_01.vtf"), b"VTF_WALL_01").expect("write wall vtf");

    let mut map = Map::sealed_test_room().expect("sealed room");
    map.world_properties
        .insert("skyname".to_owned(), sky_name.to_owned());
    if let Some(wall) = map.blocks.iter_mut().find(|b| b.id == "wall_north") {
        for f in &mut wall.faces {
            f.material = "OMNI_CUSTOM/WALL_01".to_owned();
        }
    }
    map.entities.push(
        Entity::point("be_spawn", "emp_info_player_imp").with_property("origin", "128 128 32"),
    );

    let vmf = tmp.path.join("custom_sky_room.vmf");
    write_vmf(&map, &vmf).expect("write custom sky VMF");

    let res = compile_for_play(
        &vmf,
        &PlayCompileOptions {
            game_dir: Some(game_dir),
            profile: NativeCompileProfile::VbspOnly,
            auto_pak: true,
            search_roots: vec![asset_root],
            copy_to_game: false,
            ..PlayCompileOptions::default()
        },
    )
    .expect("compile custom sky room");
    assert!(res.success, "VBSP failed:\n{}", res.log);
    let pak = res.auto_pak.as_ref().expect("auto_pak report");
    for suf in ["bk", "dn", "ft", "lf", "rt", "up"] {
        assert!(
            pak.packed
                .contains(&format!("materials/skybox/{sky_name}{suf}.vmt")),
            "missing sky vmt {suf}; packed={:?}",
            pak.packed
        );
        assert!(
            pak.packed
                .contains(&format!("materials/skybox/{sky_name}{suf}.vtf")),
            "missing sky vtf {suf}; packed={:?}",
            pak.packed
        );
        assert!(
            pak.packed
                .contains(&format!("materials/skybox/{sky_name}{suf}_hdr.vtf")),
            "missing sky hdr vtf {suf}; packed={:?}",
            pak.packed
        );
    }
    assert!(
        pak.packed
            .contains(&"materials/omni_custom/wall_01.vmt".to_owned())
    );
    assert!(
        pak.packed
            .contains(&"materials/omni_custom/wall_01.vtf".to_owned())
    );

    let bsp_bytes = fs::read(res.bsp_path.as_ref().expect("bsp path")).expect("read compiled bsp");
    let entries = read_bsp_pakfile_entries(&bsp_bytes).expect("read Lump 40 entries");
    assert_eq!(
        entries
            .get("materials/omni_custom/wall_01.vtf")
            .map(Vec::as_slice),
        Some(&b"VTF_WALL_01"[..])
    );
    assert_eq!(
        entries
            .get(&format!("materials/skybox/{sky_name}up_hdr.vtf"))
            .map(Vec::as_slice),
        Some(&b"VTF_HDR_up"[..])
    );
}

#[test]
fn auto_pakfile_scans_empires_custom_excludes_official_vpk_and_preserves_deflate() {
    let tmp = TempDir::new("autopak_synth");
    let game_dir = tmp.path.join("empires");
    let custom_pack = game_dir.join("custom").join("my_pack");
    fs::create_dir_all(custom_pack.join("materials").join("custom")).unwrap();
    fs::create_dir_all(custom_pack.join("materials").join("skybox")).unwrap();
    fs::create_dir_all(custom_pack.join("sound").join("custom")).unwrap();

    fs::write(
        game_dir.join("gameinfo.txt"),
        "\"GameInfo\"\n{\n    FileSystem\n    {\n        SearchPaths\n        {\n            game+mod |gameinfo_path|custom/*\n            game+mod |gameinfo_path|materials_dir.vpk\n        }\n    }\n}\n",
    )
    .unwrap();
    write_minimal_vpk(
        &game_dir.join("materials_dir.vpk"),
        "vmt",
        "materials/dev",
        "official_wall",
        b"\"LightmappedGeneric\" { \"$basetexture\" \"dev/official_wall\" }\n",
    );

    fs::write(
        custom_pack.join("materials/custom/neon.vmt"),
        "\"Patch\"\n{\n    include \"materials/custom/base_inc.vmt\"\n    insert { \"$basetexture\" \"custom/neon\" }\n}\n",
    )
    .unwrap();
    fs::write(
        custom_pack.join("materials/custom/base_inc.vmt"),
        "\"LightmappedGeneric\" { \"$bumpmap\" \"custom/neon_nrm\" }\n",
    )
    .unwrap();
    fs::write(custom_pack.join("materials/custom/neon.vtf"), b"NEON_VTF").unwrap();
    fs::write(
        custom_pack.join("materials/custom/neon_nrm.vtf"),
        b"NEON_NRM",
    )
    .unwrap();
    fs::write(custom_pack.join("sound/custom/beep.wav"), b"RIFF_BEEP").unwrap();
    for suf in ["bk", "dn", "ft", "lf", "rt", "up"] {
        fs::write(
            custom_pack.join(format!("materials/skybox/mysky{suf}.vmt")),
            format!("\"UnlitGeneric\" {{ \"$basetexture\" \"skybox/mysky{suf}\" }}\n"),
        )
        .unwrap();
        fs::write(
            custom_pack.join(format!("materials/skybox/mysky{suf}.vtf")),
            b"SKY_VTF",
        )
        .unwrap();
    }

    let entities = "{\n\"classname\" \"worldspawn\"\n\"skyname\" \"mysky\"\n}\n{\n\"classname\" \"ambient_generic\"\n\"message\" \"*custom/beep.wav\"\n}\n";
    let texdata = b"dev/official_wall\0custom/neon\0";
    let deflate_zip = build_single_deflate_zip("materials/maps/test/cubemapdefault.vtf");
    let bsp_bytes = build_synthetic_bsp(entities.as_bytes(), texdata, &deflate_zip);
    let bsp_path = tmp.path.join("test_autopak.bsp");
    fs::write(&bsp_path, bsp_bytes).unwrap();

    let report = auto_pack_bsp(&AutoPakRequest {
        bsp_path: bsp_path.clone(),
        game_dir,
        search_roots: Vec::new(),
        map_name: Some("test_autopak".to_owned()),
    })
    .expect("run auto_pack_bsp");

    assert!(report.official_count >= 1);
    assert!(
        !report
            .packed
            .contains(&"materials/dev/official_wall.vmt".to_owned())
    );
    for expected in [
        "materials/custom/neon.vmt",
        "materials/custom/base_inc.vmt",
        "materials/custom/neon.vtf",
        "materials/custom/neon_nrm.vtf",
        "sound/custom/beep.wav",
        "materials/skybox/myskybk.vmt",
        "materials/skybox/myskyup.vtf",
    ] {
        assert!(
            report.packed.contains(&expected.to_owned()),
            "expected {expected} to be packed; report={report:#?}"
        );
    }

    let updated = fs::read(&bsp_path).unwrap();
    let all_names = list_bsp_pakfile_names(&updated).expect("list Lump 40 names");
    assert!(
        all_names.contains("materials/maps/test/cubemapdefault.vtf"),
        "existing Deflate Lump-40 entry must be preserved losslessly"
    );
    assert!(all_names.contains("materials/custom/neon.vtf"));
}

#[test]
fn auto_pakfile_scans_custom_vpk_and_sprp_static_prop_models() {
    let tmp = TempDir::new("autopak_vpk_sprp");
    let game_dir = tmp.path.join("empires");
    let custom_dir = game_dir.join("custom");
    fs::create_dir_all(&custom_dir).unwrap();
    fs::write(
        game_dir.join("gameinfo.txt"),
        "\"GameInfo\"\n{\n    FileSystem\n    {\n        SearchPaths\n        {\n            game+mod |gameinfo_path|custom/*\n        }\n    }\n}\n",
    )
    .unwrap();

    // Put a custom material inside `empires/custom/my_mod.vpk` (Empires supports `.vpk` in `custom/*`).
    write_minimal_vpk(
        &custom_dir.join("my_mod.vpk"),
        "vmt",
        "materials/custom_vpk",
        "banner",
        b"\"UnlitGeneric\" { \"$basetexture\" \"custom_vpk/banner\" }\n",
    );
    fs::create_dir_all(game_dir.join("materials/custom_vpk")).unwrap();
    fs::write(game_dir.join("materials/custom_vpk/banner.vtf"), b"BANNER").unwrap();

    // Put a custom static prop `.mdl` + `.vvd` companion in loose `empires/models/custom_prop/`.
    fs::create_dir_all(game_dir.join("models/custom_prop")).unwrap();
    fs::write(game_dir.join("models/custom_prop/crate.mdl"), b"IDST_MIN").unwrap();
    fs::write(game_dir.join("models/custom_prop/crate.vvd"), b"IDSV_MIN").unwrap();

    // Build a synthetic BSP containing Lump 35 (`sprp` with 1 static prop) + Lump 43 material.
    let entities = "{\n\"classname\" \"worldspawn\"\n}\n";
    let texdata = b"custom_vpk/banner\0";
    let bsp_bytes =
        build_synthetic_bsp_with_sprp(entities.as_bytes(), texdata, "models/custom_prop/crate.mdl");
    let bsp_path = tmp.path.join("sprp_test.bsp");
    fs::write(&bsp_path, bsp_bytes).unwrap();

    let report = auto_pack_bsp(&AutoPakRequest {
        bsp_path,
        game_dir,
        search_roots: Vec::new(),
        map_name: Some("sprp_test".to_owned()),
    })
    .expect("auto_pack_bsp with custom VPK + sprp");

    for expected in [
        "materials/custom_vpk/banner.vmt",
        "materials/custom_vpk/banner.vtf",
        "models/custom_prop/crate.mdl",
        "models/custom_prop/crate.vvd",
    ] {
        assert!(
            report.packed.contains(&expected.to_owned()),
            "expected {expected} packed; report={report:#?}"
        );
    }
}

fn build_synthetic_bsp_with_sprp(entities: &[u8], texdata: &[u8], prop_model: &str) -> Vec<u8> {
    let header_len = 8 + BSP_LUMP_COUNT * 16 + 4;
    // Build Game Lump 35: 4-byte count(1) + 16-byte dgamelump_t + sprp dict (4 + 128 bytes).
    let ent_off = header_len;
    let ent_pad = (4 - (entities.len() % 4)) % 4;
    let tex_off = ent_off + entities.len() + ent_pad;
    let tex_pad = (4 - (texdata.len() % 4)) % 4;
    let gl_off = tex_off + texdata.len() + tex_pad;
    let sprp_file_off = (gl_off + 20) as i32;
    let sprp_len = 4 + 128i32;

    let mut gl = Vec::with_capacity(20 + sprp_len as usize);
    gl.extend_from_slice(&1i32.to_le_bytes()); // lumpCount = 1
    gl.extend_from_slice(&u32::from_be_bytes(*b"sprp").to_le_bytes());
    gl.extend_from_slice(&0u16.to_le_bytes()); // flags = uncompressed
    gl.extend_from_slice(&10u16.to_le_bytes()); // version
    gl.extend_from_slice(&sprp_file_off.to_le_bytes());
    gl.extend_from_slice(&sprp_len.to_le_bytes());
    gl.extend_from_slice(&1i32.to_le_bytes()); // 1 model dict entry
    let mut slot = [0u8; 128];
    let bytes = prop_model.as_bytes();
    slot[..bytes.len()].copy_from_slice(bytes);
    gl.extend_from_slice(&slot);

    let mut dir = [(0u32, 0u32); BSP_LUMP_COUNT];
    dir[LUMP_ENTITIES] = (ent_off as u32, entities.len() as u32);
    dir[43] = (tex_off as u32, texdata.len() as u32);
    dir[35] = (gl_off as u32, gl.len() as u32);

    let mut bsp = Vec::new();
    bsp.extend_from_slice(BSP_MAGIC);
    bsp.extend_from_slice(&20u32.to_le_bytes());
    for (off, len) in dir {
        bsp.extend_from_slice(&off.to_le_bytes());
        bsp.extend_from_slice(&len.to_le_bytes());
        bsp.extend_from_slice(&0u32.to_le_bytes());
        bsp.extend_from_slice(&[0u8; 4]);
    }
    bsp.extend_from_slice(&1u32.to_le_bytes());
    bsp.extend_from_slice(entities);
    bsp.resize(bsp.len() + ent_pad, 0);
    bsp.extend_from_slice(texdata);
    bsp.resize(bsp.len() + tex_pad, 0);
    bsp.extend_from_slice(&gl);
    bsp
}

fn write_minimal_vpk(path: &Path, ext: &str, dir: &str, name: &str, payload: &[u8]) {
    let mut tree = Vec::new();
    tree.extend_from_slice(ext.as_bytes());
    tree.push(0);
    tree.extend_from_slice(dir.as_bytes());
    tree.push(0);
    tree.extend_from_slice(name.as_bytes());
    tree.push(0);
    tree.extend_from_slice(&0u32.to_le_bytes());
    tree.extend_from_slice(&(payload.len() as u16).to_le_bytes());
    tree.extend_from_slice(&0x7FFFu16.to_le_bytes());
    tree.extend_from_slice(&0u32.to_le_bytes());
    tree.extend_from_slice(&0u32.to_le_bytes());
    tree.extend_from_slice(&0xFFFFu16.to_le_bytes());
    tree.extend_from_slice(payload);
    tree.extend_from_slice(&[0, 0, 0]);

    let mut out = Vec::new();
    out.extend_from_slice(&omni_source::VPK_SIGNATURE.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(tree.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&tree);
    fs::write(path, out).unwrap();
}

fn build_single_deflate_zip(name: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let payload: &[u8] = &[0x03, 0x00];
    let name_bytes = name.as_bytes();
    out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
    out.extend_from_slice(&20u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&8u16.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(name_bytes);
    out.extend_from_slice(payload);

    let cd_offset = out.len() as u32;
    let mut cd = Vec::new();
    cd.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
    cd.extend_from_slice(&20u16.to_le_bytes());
    cd.extend_from_slice(&20u16.to_le_bytes());
    cd.extend_from_slice(&0u16.to_le_bytes());
    cd.extend_from_slice(&8u16.to_le_bytes());
    cd.extend_from_slice(&0u64.to_le_bytes());
    cd.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    cd.extend_from_slice(&0u32.to_le_bytes());
    cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
    cd.extend_from_slice(&[0u8; 16]);
    cd.extend_from_slice(name_bytes);
    let cd_size = cd.len() as u32;
    out.extend_from_slice(&cd);

    out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

fn build_synthetic_bsp(entities: &[u8], texdata: &[u8], pak_zip: &[u8]) -> Vec<u8> {
    let header_len = 8 + BSP_LUMP_COUNT * 16 + 4;
    let mut lumps_data: BTreeMap<usize, &[u8]> = BTreeMap::new();
    lumps_data.insert(LUMP_ENTITIES, entities);
    lumps_data.insert(43, texdata);
    lumps_data.insert(LUMP_PAKFILE, pak_zip);

    let mut body = Vec::new();
    let mut dir = [(0u32, 0u32); BSP_LUMP_COUNT];
    for (&idx, &data) in &lumps_data {
        let off = (header_len + body.len()) as u32;
        body.extend_from_slice(data);
        while !body.len().is_multiple_of(4) {
            body.push(0);
        }
        dir[idx] = (off, data.len() as u32);
    }

    let mut bsp = Vec::with_capacity(header_len + body.len());
    bsp.extend_from_slice(BSP_MAGIC);
    bsp.extend_from_slice(&20u32.to_le_bytes());
    for (off, len) in dir {
        bsp.extend_from_slice(&off.to_le_bytes());
        bsp.extend_from_slice(&len.to_le_bytes());
        bsp.extend_from_slice(&0u32.to_le_bytes());
        bsp.extend_from_slice(&[0u8; 4]);
    }
    bsp.extend_from_slice(&1u32.to_le_bytes());
    bsp.extend_from_slice(&body);
    bsp
}
