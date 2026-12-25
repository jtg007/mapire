//! Session-level tests for selectable adaptive lightmap presets (`SurfaceOpKind` Undo/Redo
//! roundtrip and non-destructive compile-time VMF staging).

use std::fs;

use omni_session::{
    BlockSpec, Command, CompileLightingOptions, LightingQualityPreset, LightmapQualityPreset,
    NativeCompileProfile, PlayRequest, PositionSpec, Session, SurfaceOpKind, canonical_map_hash,
};

#[test]
fn optimize_lightmaps_preset_command_roundtrips_with_undo_redo() {
    let mut sess = Session::new_in_memory();
    sess.apply(&[
        Command::Block {
            name: Some("floor".into()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(0.0, 0.0, -16.0),
                size: [2048.0, 2048.0, 16.0],
                material: Some("CONCRETE/CONCRETEFLOOR001A".into()),
            },
        },
        Command::Block {
            name: Some("cover".into()),
            shape: BlockSpec::Box {
                origin: PositionSpec::absolute(128.0, 128.0, 0.0),
                size: [64.0, 64.0, 64.0],
                material: Some("BRICK/BRICKWALL001A".into()),
            },
        },
    ])
    .unwrap();
    let hash_before = canonical_map_hash(sess.map());

    sess.apply(&[Command::SurfaceOp {
        op: SurfaceOpKind::OptimizeLightmapsPreset {
            preset: LightmapQualityPreset::AaaBalanced,
        },
    }])
    .unwrap();
    let cover = sess
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("cover"))
        .unwrap();
    assert_eq!(cover.faces[0].lightmap_scale, 8);
    let floor = sess
        .map()
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some("floor"))
        .unwrap();
    assert!(floor.faces.iter().all(|f| f.lightmap_scale >= 32));
    let hash_after = canonical_map_hash(sess.map());
    assert_ne!(hash_before, hash_after);

    sess.apply(&[Command::Undo { steps: 1 }]).unwrap();
    assert_eq!(canonical_map_hash(sess.map()), hash_before);
    sess.apply(&[Command::Redo { steps: 1 }]).unwrap();
    assert_eq!(canonical_map_hash(sess.map()), hash_after);
}

#[test]
fn compile_time_lightmap_preset_stages_optimized_vmf_non_destructively() {
    let mut sess = Session::new_in_memory();
    sess.apply(&[Command::Block {
        name: Some("pillar".into()),
        shape: BlockSpec::Box {
            origin: PositionSpec::absolute(0.0, 0.0, 0.0),
            size: [64.0, 64.0, 64.0],
            material: Some("BRICK/BRICKWALL001A".into()),
        },
    }])
    .unwrap();
    let authored_scale = sess.map().blocks[0].faces[0].lightmap_scale;
    assert_eq!(authored_scale, 16);

    let req = PlayRequest {
        profile: Some(NativeCompileProfile::FinalLdrHdr),
        lighting: CompileLightingOptions::from_preset(
            LightingQualityPreset::AaaBaked,
            LightmapQualityPreset::CrispHero,
        ),
        ..PlayRequest::default()
    };
    let job = sess.prepare_play_job(&req).expect("prepare play job");
    let staged_vmf = fs::read_to_string(job.vmf_path()).expect("read staged vmf");
    let _ = fs::remove_dir_all(job.vmf_path().parent().unwrap());

    // Original in-memory map must stay untouched (`16`), while staged VMF received `CrispHero` (`4`).
    assert_eq!(sess.map().blocks[0].faces[0].lightmap_scale, 16);
    assert!(
        staged_vmf.contains("\"lightmapscale\" \"4\""),
        "expected non-destructive CrispHero lightmapscale 4 in staged VMF"
    );
}
