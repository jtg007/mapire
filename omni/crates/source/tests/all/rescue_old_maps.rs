//! Old and damaged `.bsp` files: what is left is restored, and nothing may crash.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

use omni_map::Map;
use omni_source::{BspDecompileOptions, decompile_bsp_to_map, read_bsp_details};

const HEADER: usize = 8 + 64 * 16 + 4;

fn put(bsp: &mut Vec<u8>, part: usize, data: &[u8]) {
    let at = 8 + part * 16;
    let start = bsp.len() as u32;
    bsp[at..at + 4].copy_from_slice(&start.to_le_bytes());
    bsp[at + 4..at + 8].copy_from_slice(&(data.len() as u32).to_le_bytes());
    bsp.extend_from_slice(data);
    bsp.resize(bsp.len().next_multiple_of(4), 0);
}

/// Two boxes: a solid one, and one that belongs to an area portal.
fn small_map() -> Vec<u8> {
    let mut bsp = vec![0u8; HEADER];
    bsp[..4].copy_from_slice(b"VBSP");
    bsp[4..8].copy_from_slice(&20i32.to_le_bytes());
    let entities = b"{\n\"classname\" \"worldspawn\"\n\"skyname\" \"sky\"\n}\n{\n\"classname\" \"func_areaportal\"\n\"portalnumber\" \"1\"\n}\n{\n\"classname\" \"info_ladder\"\n}\n\0";
    put(&mut bsp, 0, entities);
    let (mut planes, mut sides, mut brushes) = (Vec::new(), Vec::new(), Vec::new());
    for (i, (min, max, contents)) in [
        ([0.0f32, 0.0, 0.0], [256.0f32, 256.0, 32.0], 1i32),
        ([64.0, 0.0, 32.0], [128.0, 8.0, 160.0], 0x8000),
    ]
    .into_iter()
    .enumerate()
    {
        brushes.extend([i as i32 * 6, 6, contents].map(i32::to_le_bytes).concat());
        for axis in 0..3 {
            for (sign, corner) in [(1.0f32, max), (-1.0, min)] {
                let mut normal = [0.0f32; 3];
                normal[axis] = sign;
                sides.extend(((planes.len() / 20) as u16).to_le_bytes());
                sides.extend([0xff, 0xff, 0, 0, 0, 0]);
                planes.extend(normal.map(f32::to_le_bytes).concat());
                planes.extend((sign * corner[axis]).to_le_bytes());
                planes.extend(3i32.to_le_bytes());
            }
        }
    }
    put(&mut bsp, 1, &planes);
    put(&mut bsp, 18, &brushes);
    put(&mut bsp, 19, &sides);
    let mut leaf = [0u8; 32];
    leaf[26] = 2;
    put(&mut bsp, 10, &leaf);
    put(&mut bsp, 17, &[0, 0, 1, 0]);
    let mut world = [0u8; 48];
    world[36..40].copy_from_slice(&(-1i32).to_le_bytes());
    put(&mut bsp, 14, &world);
    // The outline of the portal lies on the third side of its box.
    let mut portal = [1u16, 0, 0, 4].map(u16::to_le_bytes).concat();
    portal.extend(8i32.to_le_bytes());
    put(&mut bsp, 21, &portal);
    let corners = [
        [64.0f32, 8.0, 32.0],
        [64.0, 8.0, 160.0],
        [128.0, 8.0, 160.0],
        [128.0, 8.0, 32.0],
    ];
    put(
        &mut bsp,
        41,
        &corners
            .concat()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    );
    bsp
}

struct TempFile(PathBuf);

impl TempFile {
    fn new() -> Self {
        static NUMBER: AtomicU32 = AtomicU32::new(0);
        let number = NUMBER.fetch_add(1, Ordering::Relaxed);
        let name = format!("omni_old_map_{}_{number}.bsp", std::process::id());
        Self(std::env::temp_dir().join(name))
    }

    fn restore(&self, data: &[u8]) -> Result<(Map, Vec<String>), String> {
        std::fs::write(&self.0, data).expect("write test map");
        let _ = read_bsp_details(&self.0);
        decompile_bsp_to_map(&self.0, &BspDecompileOptions::default())
            .map(|(map, _, notes)| (map, notes))
            .map_err(|e| e.to_string())
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn area_portals_get_their_block_back_and_compiler_objects_are_left_out() {
    let (map, notes) = TempFile::new().restore(&small_map()).expect("restored");
    assert!(notes.is_empty(), "{notes:?}");
    assert_eq!(map.blocks.len(), 1, "the portal is no wall");
    assert_eq!(map.entities.len(), 1);
    let portal = &map.entities[0];
    assert_eq!(portal.classname, "func_areaportal");
    assert_eq!(portal.blocks.len(), 1);
    assert!(!portal.properties.contains_key("portalnumber"));
    let sides = &portal.blocks[0].faces;
    assert!(sides.iter().all(|f| f.material == "TOOLS/TOOLSAREAPORTAL"));
}

#[test]
fn a_lost_portal_block_is_rebuilt_from_its_outline() {
    let mut bsp = small_map();
    let blocks = 8 + 18 * 16;
    let start = u32::from_le_bytes(bsp[blocks..blocks + 4].try_into().unwrap()) as usize;
    // No sides, so the block cannot be read any more.
    bsp[start + 16..start + 20].fill(0);
    let (map, _) = TempFile::new().restore(&bsp).expect("restored");
    let bounds = map.entities[0].blocks[0].bounds().expect("bounds");
    assert_eq!((bounds.min.x, bounds.max.x), (64.0, 128.0));
    assert_eq!((bounds.min.z, bounds.max.z), (32.0, 160.0));
}

#[test]
fn the_other_order_of_left_4_dead_2_is_read_the_same() {
    let usual = small_map();
    let mut other = usual.clone();
    other[4..8].copy_from_slice(&21i32.to_le_bytes());
    for part in 0..64 {
        other[8 + part * 16..20 + part * 16].rotate_right(4);
    }
    let file = TempFile::new();
    let (usual, _) = file.restore(&usual).expect("restored");
    let (other, _) = file.restore(&other).expect("restored");
    assert_eq!(usual.blocks, other.blocks);
    assert_eq!(usual.entities, other.entities);
}

#[test]
fn files_that_are_no_map_are_refused_in_plain_words() {
    let file = TempFile::new();
    let mut newer = small_map();
    newer[4] = 25;
    for (data, words) in [
        (b"PK\x03\x04rest".to_vec(), "archive"),
        (b"hello".to_vec(), "not a map"),
        (small_map()[..500].to_vec(), "cut off"),
        (newer, "newer Source game"),
    ] {
        let error = file.restore(&data).expect_err(words);
        assert!(error.contains(words), "{error}");
    }
}

#[test]
fn cut_off_and_scrambled_files_never_crash() {
    let file = TempFile::new();
    let whole = small_map();
    for length in (HEADER..whole.len()).step_by(37) {
        let _ = file.restore(&whole[..length]);
    }
    let mut random = 0x2545_f491_4f6c_dd1du64;
    for _ in 0..600 {
        let mut broken = whole.clone();
        for _ in 0..4 {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            let at = 8 + (random as usize >> 8) % (broken.len() - 8);
            broken[at] = random as u8;
        }
        let _ = file.restore(&broken);
    }
}
