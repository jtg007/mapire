//! Maps of Half-Life, Doom and Duke Nukem 3D, made up here. Cut and scrambled files must not
//! crash.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use glam::DVec3;
use omni_map::Map;
use omni_source::{
    BspDecompileOptions, decompile_bsp_to_map, decompile_bsp_to_vmf, maps_in_package,
    unpack_old_map,
};

/// A folder that goes away with the test.
struct Folder(PathBuf);

impl Folder {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = format!("omni_old_games_{}_{n}", std::process::id());
        let folder = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&folder).expect("folder");
        Self(folder)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).expect("write");
        path
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Restored {
    map: Map,
    warnings: Vec<String>,
}

fn restore(path: &Path) -> Option<Restored> {
    let (map, _, warnings) = decompile_bsp_to_map(path, &BspDecompileOptions::default()).ok()?;
    Some(Restored { map, warnings })
}

/// How many files come along, and how many textures are missing.
fn files_and_missing(path: &Path, folder: &Folder) -> (usize, usize) {
    let vmf = folder.0.join("restored").join("map.vmf");
    std::fs::create_dir_all(vmf.parent().expect("folder")).expect("folder");
    let result = decompile_bsp_to_vmf(path, &vmf, &BspDecompileOptions::default());
    let result = result.expect("restored");
    (
        result.stats.pakfile_assets_extracted,
        result.material_looks.len(),
    )
}

/// Whether a wall, floor or ceiling is at this place.
fn is_solid(map: &Map, x: f64, y: f64, z: f64) -> bool {
    let at = DVec3::new(x, y, z);
    map.blocks.iter().any(|b| {
        let mut planes = b.faces.iter().map(|f| f.plane);
        planes.all(|p| p.normal.dot(at) <= p.distance + 1e-6)
    })
}

fn shorts(values: &[i32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| (*v as i16).to_le_bytes())
        .collect()
}

fn ints(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn name8(name: &str) -> [u8; 8] {
    let mut out = [0; 8];
    out[..name.len()].copy_from_slice(name.as_bytes());
    out
}

/// Cuts the file at many places and flips single bytes: nothing may crash.
fn survives_damage(name: &str, bytes: &[u8]) {
    let folder = Folder::new();
    for step in 0..60 {
        let path = folder.write(name, &bytes[..bytes.len() * step / 60]);
        let _ = maps_in_package(&path);
        let _ = restore(&path);
    }
    let mut at = 7usize;
    for turn in 0..200 {
        at = (at * 131 + 97) % bytes.len();
        let mut broken = bytes.to_vec();
        broken[at] = [0xff, 0x7f, 0x80, 0x00][turn % 4];
        let _ = restore(&folder.write(name, &broken));
    }
}

fn wad(kind: &[u8; 4], lumps: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = kind.to_vec();
    out.extend([0; 8]);
    let mut table = Vec::new();
    for (name, bytes) in lumps {
        table.extend(ints(&[out.len() as i32, bytes.len() as i32]));
        table.extend(name8(name));
        out.extend(bytes);
    }
    let head = ints(&[lumps.len() as i32, out.len() as i32]);
    out[4..12].copy_from_slice(&head);
    out.extend(table);
    out
}

/// Two rooms of 256 x 256 side by side; the second floor is 24 higher and under the open sky.
fn doom_rooms() -> Vec<(&'static str, Vec<u8>)> {
    let points = [[0, 0], [0, 256], [256, 256], [512, 256], [512, 0], [256, 0]];
    let mut lines = Vec::new();
    for (from, to, side) in [
        (0, 1, 0),
        (1, 2, 0),
        (2, 3, 1),
        (3, 4, 1),
        (4, 5, 1),
        (5, 0, 0),
    ] {
        lines.extend(shorts(&[from, to, 1, 0, 0, side, -1]));
    }
    // The opening between both, seen from the first room.
    lines.extend(shorts(&[2, 5, 4, 0, 0, 0, 1]));
    let mut sides = Vec::new();
    for sector in [0, 1] {
        sides.extend(shorts(&[0, 0]));
        sides.extend([name8("STEP"), name8("STEP"), name8("WALL")].concat());
        sides.extend(shorts(&[sector]));
    }
    let mut sectors = Vec::new();
    for (floor, ceiling, top) in [(0, 128, "FLAT"), (24, 160, "F_SKY1")] {
        sectors.extend(shorts(&[floor, ceiling]));
        sectors.extend([name8("FLAT"), name8(top)].concat());
        sectors.extend(shorts(&[200, 0, 0]));
    }
    let things = [[64, 128, 0, 11, 7], [448, 128, 180, 11, 7]];
    vec![
        ("MAP01", Vec::new()),
        ("THINGS", things.iter().flat_map(|t| shorts(t)).collect()),
        ("LINEDEFS", lines),
        ("SIDEDEFS", sides),
        ("VERTEXES", points.iter().flat_map(|p| shorts(p)).collect()),
        ("SECTORS", sectors),
    ]
}

/// The pictures of the game: one patch on each wall, one flat.
fn doom_game() -> Vec<(&'static str, Vec<u8>)> {
    let palette: Vec<u8> = (0..=255u8).flat_map(|i| [i, i / 2, 0]).collect();
    // 8 columns with one post of 8 pixels each.
    let mut patch = shorts(&[8, 8, 0, 0]);
    patch.extend(ints(&[0, 1, 2, 3, 4, 5, 6, 7].map(|i| 40 + i * 13)));
    for _ in 0..8 {
        patch.extend([0, 8, 0, 9, 9, 9, 9, 9, 9, 9, 9, 0, 255]);
    }
    let mut names = ints(&[1]);
    names.extend(name8("PATCH"));
    let mut textures = ints(&[2, 12, 44]);
    for name in ["WALL", "STEP"] {
        textures.extend(name8(name));
        textures.extend(shorts(&[0, 0, 8, 8, 0, 0, 1, 0, 0, 0, 0, 0]));
    }
    vec![
        ("PLAYPAL", palette),
        ("PNAMES", names),
        ("TEXTURE1", textures),
        ("PATCH", patch),
        ("F_START", Vec::new()),
        ("FLAT", vec![40; 4096]),
        ("F_END", Vec::new()),
    ]
}

#[test]
fn a_doom_map_comes_with_rooms_starts_and_pictures() {
    let folder = Folder::new();
    folder.write("game.wad", &wad(b"IWAD", &doom_game()));
    let path = folder.write("mine.wad", &wad(b"PWAD", &doom_rooms()));
    assert_eq!(maps_in_package(&path).expect("maps"), ["MAP01"]);
    assert!(unpack_old_map(&path, Some("MAP09"), &folder.0).is_err());
    let one = unpack_old_map(&path, Some("map01"), &folder.0.join("out")).expect("map");

    let out = restore(&one).expect("restored");
    let map = &out.map;
    // Everything is 1.3 times larger: a soldier of Empires is taller than a marine.
    let s = 1.3;
    assert!(!is_solid(map, 128.0 * s, 128.0 * s, 60.0));
    assert!(!is_solid(map, 400.0 * s, 128.0 * s, 60.0));
    assert!(!is_solid(map, 256.0 * s, 128.0 * s, 60.0), "the opening");
    assert!(is_solid(map, 128.0 * s, 128.0 * s, -4.0), "floor");
    assert!(is_solid(map, 400.0 * s, 128.0 * s, 24.0 * s - 4.0), "step");
    assert!(is_solid(map, 128.0 * s, 128.0 * s, 128.0 * s + 4.0));
    assert!(is_solid(map, -4.0, 128.0 * s, 60.0), "wall");
    let count = |class: &str| map.entities.iter().filter(|e| e.classname == class).count();
    assert_eq!(count("info_player_deathmatch"), 2);
    assert_eq!(count("light_environment"), 1, "open sky brings the sun");
    assert!(count("light") > 0);
    let materials: Vec<_> = map.blocks.iter().flat_map(|b| &b.faces).collect();
    assert!(materials.iter().any(|f| f.material == "TOOLS/TOOLSSKYBOX"));
    let (files, missing) = files_and_missing(&one, &folder);
    assert!(
        files >= 6 && missing == 0,
        "{files} files, {missing} missing"
    );
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
}

#[test]
fn a_doom_map_without_the_game_still_has_its_rooms() {
    let folder = Folder::new();
    let path = folder.write("mine.wad", &wad(b"PWAD", &doom_rooms()));
    let one = unpack_old_map(&path, None, &folder.0.join("out")).expect("map");
    let out = restore(&one).expect("restored");
    assert!(is_solid(&out.map, -4.0, 100.0, 60.0));
    assert_eq!(files_and_missing(&one, &folder), (0, 3));
    assert!(
        out.warnings
            .iter()
            .any(|w| w.contains("belong to the old game"))
    );
}

#[test]
fn broken_doom_files_do_not_crash() {
    let mut lumps = doom_game();
    lumps.extend(doom_rooms());
    survives_damage("mine.wad", &wad(b"PWAD", &lumps));
}

/// One square room with a pillar in it, 1024 x 1024 of the old units.
fn duke_map() -> Vec<u8> {
    let mut out = ints(&[7, 256, 256, 0]);
    out.extend(shorts(&[0, 0, 1]));
    // First wall, count, ceiling, floor (heights count downwards).
    out.extend(shorts(&[0, 8]));
    out.extend(ints(&[-32768, 0]));
    out.extend(shorts(&[1, 0, 0, 0]));
    out.extend([0; 4]);
    out.extend(shorts(&[1, 0]));
    out.extend([0; 6]);
    out.extend(shorts(&[0, 0, -1]));
    out.extend(shorts(&[8]));
    let outer = [[0, 0], [4096, 0], [4096, 4096], [0, 4096]];
    let pillar = [[1536, 1536], [1536, 2560], [2560, 2560], [2560, 1536]];
    for (i, [x, y]) in outer.into_iter().chain(pillar).enumerate() {
        let i = i as i32;
        let next = if i % 4 == 3 { i - 3 } else { i + 1 };
        out.extend(ints(&[x, y]));
        out.extend(shorts(&[next, -1, -1, 0, 2, 0]));
        out.extend([0, 0, 32, 8, 0, 0]);
        out.extend(shorts(&[0, 0, -1]));
    }
    // Another start in a deathmatch.
    out.extend(shorts(&[1]));
    out.extend(ints(&[3600, 3600, 0]));
    out.extend(shorts(&[0, 1405]));
    out.extend([0; 8]);
    out.extend(shorts(&[0, 0, 512, -1, 0, 0, 0, 0, 0, -1]));
    out
}

fn duke_game() -> Vec<u8> {
    let palette: Vec<u8> = (0..768).map(|i| (i % 64) as u8).collect();
    let mut tiles = ints(&[1, 3, 0, 2]);
    tiles.extend(shorts(&[16, 16, 16, 16, 16, 16]));
    tiles.extend(ints(&[0, 0, 0]));
    tiles.extend((0..768).map(|i| (i % 200) as u8));
    let files = [("PALETTE.DAT", palette), ("TILES000.ART", tiles)];
    let mut out = b"KenSilverman".to_vec();
    out.extend(ints(&[files.len() as i32]));
    for (name, bytes) in &files {
        let mut field = [0u8; 12];
        field[..name.len()].copy_from_slice(name.as_bytes());
        out.extend(field);
        out.extend(ints(&[bytes.len() as i32]));
    }
    out.extend(files.into_iter().flat_map(|(_, b)| b));
    out
}

#[test]
fn a_duke_map_comes_with_its_pillar_starts_and_pictures() {
    let folder = Folder::new();
    folder.write("DUKE3D.GRP", &duke_game());
    let path = folder.write("ARENA.MAP", &duke_map());
    assert_eq!(maps_in_package(&path).expect("maps"), ["ARENA"]);
    let one = unpack_old_map(&path, None, &folder.0.join("out")).expect("map");
    let out = restore(&one).expect("restored");
    let map = &out.map;
    // Ten old units are one new one, and the old map is seen from below.
    assert!(!is_solid(map, 50.0, -50.0, 60.0));
    assert!(is_solid(map, 160.0, -205.0, 60.0), "pillar");
    assert!(is_solid(map, 50.0, -50.0, -4.0), "floor");
    assert!(is_solid(map, -4.0, -200.0, 60.0), "wall");
    let starts = map.entities.iter();
    let starts: Vec<DVec3> = starts
        .filter(|e| e.classname == "info_player_deathmatch")
        .filter_map(omni_map::Entity::origin)
        .collect();
    assert_eq!(starts.len(), 2);
    assert!(starts.iter().all(|s| !is_solid(map, s.x, s.y, s.z + 30.0)));
    let (files, missing) = files_and_missing(&one, &folder);
    assert!(
        files >= 4 && missing == 0,
        "{files} files, {missing} missing"
    );
    assert!(out.warnings.is_empty(), "{:?}", out.warnings);
}

#[test]
fn broken_duke_files_do_not_crash() {
    survives_damage("arena.map", &duke_map());
    let folder = Folder::new();
    folder.write("DUKE3D.GRP", &duke_game()[..900]);
    let path = folder.write("arena.map", &duke_map());
    let one = unpack_old_map(&path, None, &folder.0.join("out")).expect("map");
    survives_damage("arena.grp", &std::fs::read(one).expect("read"));
}

/// One closed room of Half-Life, 256 wide, 256 deep and 128 high.
fn half_life_room() -> Vec<u8> {
    let entities = b"{\n\"classname\" \"worldspawn\"\n\"skyname\" \"desert\"\n}\n{\n\"classname\" \"info_player_deathmatch\"\n\"origin\" \"128 128 37\"\n}\n\0";
    let limits = [
        ([1.0f32, 0.0, 0.0], 0.0f32, true),
        ([1.0, 0.0, 0.0], 256.0, false),
        ([0.0, 1.0, 0.0], 0.0, true),
        ([0.0, 1.0, 0.0], 256.0, false),
        ([0.0, 0.0, 1.0], 0.0, true),
        ([0.0, 0.0, 1.0], 128.0, false),
    ];
    let (mut planes, mut nodes) = (Vec::new(), Vec::new());
    for (i, (normal, distance, inside_is_front)) in limits.into_iter().enumerate() {
        planes.extend(normal.into_iter().flat_map(f32::to_le_bytes));
        planes.extend(distance.to_le_bytes());
        planes.extend(ints(&[0]));
        // Leaf 0 is the solid one, leaf 1 the room.
        let inside = if i == 5 { -2 } else { i as i32 + 1 };
        let children = if inside_is_front {
            [inside, -1]
        } else {
            [-1, inside]
        };
        nodes.extend(ints(&[i as i32]));
        nodes.extend(shorts(&children));
        nodes.extend(shorts(&[0, 0, 0, 256, 256, 128, 0, 0]));
    }
    let mut leaves = Vec::new();
    for contents in [-2, -1] {
        leaves.extend(ints(&[contents, -1]));
        leaves.extend(shorts(&[0, 0, 0, 256, 256, 128, 0, 0, 0, 0]));
    }
    let mut model: Vec<u8> = [-1.0f32, -1.0, -1.0, 257.0, 257.0, 129.0, 0.0, 0.0, 0.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    model.extend(ints(&[0, 0, 0, 0, 1, 0, 0]));
    let lumps: [&[u8]; 15] = [
        entities,
        &planes,
        &[],
        &[],
        &[],
        &nodes,
        &[],
        &[],
        &[],
        &[],
        &leaves,
        &[],
        &[],
        &[],
        &model,
    ];
    let mut head = ints(&[30]);
    let mut body = Vec::new();
    for lump in lumps {
        head.extend(ints(&[(124 + body.len()) as i32, lump.len() as i32]));
        body.extend(lump);
        body.resize(body.len().next_multiple_of(4), 0);
    }
    head.extend(body);
    head
}

#[test]
fn a_half_life_room_gets_walls_around_it() {
    let folder = Folder::new();
    let path = folder.write("room.bsp", &half_life_room());
    let out = restore(&path).expect("restored");
    let map = &out.map;
    assert!(!is_solid(map, 128.0, 128.0, 64.0));
    for (x, y, z) in [
        (-4.0, 128.0, 64.0),
        (260.0, 128.0, 64.0),
        (128.0, -4.0, 64.0),
        (128.0, 260.0, 64.0),
        (128.0, 128.0, -4.0),
        (128.0, 128.0, 132.0),
    ] {
        assert!(is_solid(map, x, y, z), "open at {x} {y} {z}");
    }
    let starts = map.entities.iter();
    let starts = starts.filter(|e| e.classname == "info_player_deathmatch");
    assert_eq!(starts.count(), 1);
}

#[test]
fn broken_half_life_files_do_not_crash() {
    survives_damage("room.bsp", &half_life_room());
}
