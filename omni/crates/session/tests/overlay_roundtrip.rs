//! Overlays and decals survive project files and the VMF export; agents can look them up.

use std::path::PathBuf;

use omni_session::{Command, DescribeKind, Session, canonical_map_hash};
use serde_json::{Value, json};

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn cmd(value: Value) -> Command {
    serde_json::from_value(value).expect("command")
}

fn overlays(session: &Session) -> Vec<(String, std::collections::BTreeMap<String, String>)> {
    let mut images: Vec<_> = session
        .map()
        .entities
        .iter()
        .map(|e| (e.classname.clone(), e.properties.clone()))
        .collect();
    images.sort();
    images
}

#[test]
fn images_keep_their_faces_in_project_and_vmf_files() {
    let dir = TempDir(
        std::env::temp_dir().join(format!("omni_overlay_roundtrip_{}", std::process::id())),
    );
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).expect("temp dir");

    let mut session = Session::new_in_memory();
    session
        .apply(&[
            cmd(
                json!({"cmd":"block","name":"floor","origin":[0,0,-16],"size":[512,512,16],
                       "material":"CONCRETE/CONCRETEFLOOR001A"}),
            ),
            cmd(
                json!({"cmd":"place_overlay","material":"overlays/sandtrack02a",
                       "position":[256,256,0],"size":[128,64],"rotation_deg":30}),
            ),
            cmd(
                json!({"cmd":"place_overlay","kind":"decal","material":"decals/blood1",
                       "position":[64,64,0]}),
            ),
        ])
        .expect("place");
    let images = overlays(&session);
    assert_eq!(images.len(), 2);
    let sides: u64 = images[0].1["sides"].parse().expect("one bound side");
    assert!(
        session.map().blocks[0]
            .faces
            .iter()
            .any(|f| f.vmf_side_id == Some(sides) && f.plane.normal.z > 0.9)
    );

    let project = dir.0.join("images.mapire");
    session.save_as(&project).expect("save");
    let vmf = dir.0.join("images.vmf");
    session.export_vmf(&vmf).expect("export");
    let hash = canonical_map_hash(session.map());
    drop(session);
    let reopened = Session::open(&project).expect("open");
    assert_eq!(canonical_map_hash(reopened.map()), hash);
    assert_eq!(overlays(&reopened), images);

    let text = std::fs::read_to_string(&vmf).expect("read");
    assert!(text.contains("info_overlay") && text.contains("infodecal"));
    let imported = Session::import_vmf(&vmf).expect("import");
    assert_eq!(overlays(&imported), images);
}

#[test]
fn both_commands_are_documented() {
    for name in ["place_overlay", "edit_overlay"] {
        let topic = Session::describe(DescribeKind::Command, name).expect("documented");
        let text = serde_json::to_string(&topic).expect("json");
        assert!(text.contains("material"), "{name}: {text}");
    }
}
