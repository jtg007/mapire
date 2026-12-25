//! Real VBSP seal / leak integration tests via Omni's pure-Rust native compiler.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use glam::{DQuat, DVec3, EulerRot};
use omni_map::{Block, Entity, Face, Map, Plane};
use omni_source::{VbspCheckOptions, check_vmf_seal, write_vmf};

static TEMP_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

/// On Linux host, VBSP tests MUST always execute unconditionally.
/// On Windows targets running inside Wine without a local Empires compiler toolchain, skip cleanly.
fn should_skip_external_vbsp() -> bool {
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
    #[cfg(target_os = "windows")]
    {
        let has_native_compiler = omni_source::discover_empires_game_dir()
            .and_then(|dir| omni_source::discover_compiler_toolchain(&dir))
            .is_some();
        if !has_native_compiler {
            eprintln!(
                "skipping live native VBSP test on Windows/Wine (no local Empires compiler toolchain)"
            );
            return true;
        }
        false
    }
}

struct TempVmfDir {
    dir: PathBuf,
}

impl TempVmfDir {
    fn new(label: &str) -> Self {
        let seq = TEMP_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("omni_vbsp_{label}_{}_{}", std::process::id(), seq));
        fs::create_dir_all(&dir).expect("create temp dir for VBSP test");
        Self { dir }
    }

    fn vmf_path(&self, filename: &str) -> PathBuf {
        self.dir.join(filename)
    }
}

impl Drop for TempVmfDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

fn transform_planes(id: &str, local_planes: &[(DVec3, f64)], rot: DQuat, offset: DVec3) -> Block {
    let faces = local_planes
        .iter()
        .map(|&(n_local, d_local)| {
            let n_world = (rot * n_local).normalize();
            let d_world = d_local + n_world.dot(offset);
            let plane = Plane::from_normal_distance(n_world, d_world).expect("valid plane");
            Face::new(plane, "DEV/DEV_MEASUREGENERIC01B")
        })
        .collect();
    Block {
        id: id.to_owned(),
        name: None,
        faces,
        visgroup_ids: Vec::new(),
        vmf_solid_id: None,
        editor_meta: None,
    }
}

fn build_beveled_solid(
    id: &str,
    half: DVec3,
    bevel_count: usize,
    rot: DQuat,
    offset: DVec3,
) -> Block {
    let mut planes = vec![
        (-DVec3::X, half.x),
        (DVec3::X, half.x),
        (-DVec3::Y, half.y),
        (DVec3::Y, half.y),
        (-DVec3::Z, half.z),
        (DVec3::Z, half.z),
    ];
    const DIRS: [DVec3; 6] = [
        DVec3::new(1.0, 1.0, 1.0),
        DVec3::new(-1.0, 1.0, 1.0),
        DVec3::new(1.0, -1.0, 1.0),
        DVec3::new(-1.0, -1.0, -1.0),
        DVec3::new(1.0, 0.0, -1.0),
        DVec3::new(0.0, -1.0, 1.0),
    ];
    for dir in DIRS.iter().take(bevel_count) {
        let n = dir.normalize();
        let support = half.x * n.x.abs() + half.y * n.y.abs() + half.z * n.z.abs();
        planes.push((n, support * 0.78));
    }
    transform_planes(id, &planes, rot, offset)
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn sealed_test_room_passes_real_vbsp() {
    if should_skip_external_vbsp() {
        return;
    }

    let map = Map::sealed_test_room().expect("sealed test room");
    let tmp = TempVmfDir::new("sealed_room");
    let vmf_path = tmp.vmf_path("sealed_room.vmf");
    write_vmf(&map, &vmf_path).expect("write VMF");

    let result = check_vmf_seal(&vmf_path, &VbspCheckOptions::default()).expect("run VBSP");
    assert!(
        result.success,
        "expected sealed room to pass VBSP; result={result:#?}"
    );
    assert!(
        !result.leaked,
        "expected sealed room to have no leak; result={result:#?}"
    );
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn sealed_test_room_with_func_door_passes_real_vbsp() {
    if should_skip_external_vbsp() {
        return;
    }

    let mut map = Map::sealed_test_room().expect("sealed test room");
    let door_block = Block::from_aabb(
        "door_brush",
        DVec3::new(288.0, 96.0, 0.0),
        DVec3::new(304.0, 160.0, 112.0),
        "DEV/DEV_MEASUREWALL01D",
    )
    .expect("door brush");
    map.entities.push(
        Entity::brush("door_1", "func_door", vec![door_block])
            .with_property("targetname", "test_door")
            .with_property("movedir", "0 90 0")
            .with_property("speed", "100"),
    );

    let tmp = TempVmfDir::new("sealed_door");
    let vmf_path = tmp.vmf_path("sealed_room_door.vmf");
    write_vmf(&map, &vmf_path).expect("write VMF");

    let result = check_vmf_seal(&vmf_path, &VbspCheckOptions::default()).expect("run VBSP");
    assert!(
        result.success,
        "expected sealed room with func_door to pass VBSP; result={result:#?}"
    );
    assert!(
        !result.leaked,
        "expected sealed room with func_door to have no leak; result={result:#?}"
    );
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn leaking_test_room_fails_real_vbsp() {
    if should_skip_external_vbsp() {
        return;
    }

    let map = Map::leaking_test_room().expect("leaking test room");
    let tmp = TempVmfDir::new("leaking_room");
    let vmf_path = tmp.vmf_path("leaking_room.vmf");
    write_vmf(&map, &vmf_path).expect("write VMF");

    let result = check_vmf_seal(&vmf_path, &VbspCheckOptions::default()).expect("run VBSP");
    assert!(
        !result.success,
        "expected leaking room to fail VBSP; result={result:#?}"
    );
    assert!(
        result.leaked,
        "expected leaking room to report leaked=true; result={result:#?}"
    );
}

#[test]
#[cfg_attr(ci, ignore = "needs an Empires installation")]
fn random_convex_blocks_sample_passes_real_vbsp() {
    if should_skip_external_vbsp() {
        return;
    }

    let mut map = Map::sealed_test_room().expect("sealed test room");

    // 1. Rotated tetrahedron (4 faces)
    let tetra_dirs = [
        (DVec3::new(1.0, 1.0, 1.0).normalize(), 16.0),
        (DVec3::new(-1.0, -1.0, 1.0).normalize(), 16.0),
        (DVec3::new(-1.0, 1.0, -1.0).normalize(), 16.0),
        (DVec3::new(1.0, -1.0, -1.0).normalize(), 16.0),
    ];
    map.blocks.push(transform_planes(
        "sample_tetra",
        &tetra_dirs,
        DQuat::from_euler(EulerRot::XYZ, 0.3, 0.5, 0.2),
        DVec3::new(64.0, 64.0, 48.0),
    ));

    // 2. Rotated triangular prism (5 faces)
    let s32 = 0.866_025_403_784_438_6;
    let prism_dirs = [
        (DVec3::Z, 20.0),
        (-DVec3::Z, 20.0),
        (DVec3::X, 18.0),
        (DVec3::new(-0.5, s32, 0.0), 18.0),
        (DVec3::new(-0.5, -s32, 0.0), 18.0),
    ];
    map.blocks.push(transform_planes(
        "sample_prism",
        &prism_dirs,
        DQuat::from_euler(EulerRot::XYZ, -0.25, 0.4, 0.7),
        DVec3::new(144.0, 64.0, 48.0),
    ));

    // 3. Rotated box (6 faces)
    map.blocks.push(build_beveled_solid(
        "sample_box",
        DVec3::new(20.0, 16.0, 18.0),
        0,
        DQuat::from_euler(EulerRot::XYZ, 0.4, -0.3, 0.6),
        DVec3::new(224.0, 64.0, 48.0),
    ));

    // 4. 8-face beveled solid
    map.blocks.push(build_beveled_solid(
        "sample_bevel_8",
        DVec3::new(22.0, 20.0, 18.0),
        2,
        DQuat::from_euler(EulerRot::XYZ, 0.15, 0.25, -0.4),
        DVec3::new(64.0, 192.0, 48.0),
    ));

    // 5. 10-face beveled solid
    map.blocks.push(build_beveled_solid(
        "sample_bevel_10",
        DVec3::new(24.0, 18.0, 20.0),
        4,
        DQuat::from_euler(EulerRot::XYZ, -0.35, 0.2, 0.5),
        DVec3::new(144.0, 192.0, 48.0),
    ));

    // 6. 12-face beveled solid
    map.blocks.push(build_beveled_solid(
        "sample_bevel_12",
        DVec3::new(24.0, 22.0, 22.0),
        6,
        DQuat::from_euler(EulerRot::XYZ, 0.5, -0.45, 0.15),
        DVec3::new(224.0, 192.0, 48.0),
    ));

    // Plus a func_door brush entity cleanly inside the room
    let door_block = Block::from_aabb(
        "sample_door_brush",
        DVec3::new(320.0, 96.0, 0.0),
        DVec3::new(336.0, 160.0, 112.0),
        "DEV/DEV_MEASUREWALL01D",
    )
    .expect("door brush");
    map.entities.push(
        Entity::brush("sample_door", "func_door", vec![door_block])
            .with_property("targetname", "sample_door")
            .with_property("movedir", "0 90 0")
            .with_property("speed", "100"),
    );

    let tmp = TempVmfDir::new("random_sample");
    let vmf_path = tmp.vmf_path("random_convex_sample.vmf");
    write_vmf(&map, &vmf_path).expect("write VMF");

    let result = check_vmf_seal(&vmf_path, &VbspCheckOptions::default()).expect("run VBSP");
    assert!(
        result.success,
        "expected sample of 6 random convex blocks + func_door to pass VBSP; result={result:#?}"
    );
    assert!(
        !result.leaked,
        "expected sample map to have no leak; result={result:#?}"
    );
}
