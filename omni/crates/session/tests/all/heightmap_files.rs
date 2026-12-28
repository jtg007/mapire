//! The ground as a picture: writing it, reading it back and shaping a map after one.

use std::fs;
use std::path::{Path, PathBuf};

use glam::DVec2;
use omni_session::{HeightmapOptions, Map, Session, read_ground};

fn folder(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("omni_heightmap_{tag}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// 8-bit picture of a hill in the north-west corner.
fn hill_picture(path: &PathBuf) {
    const SIDE: usize = 65;
    let mut bytes = format!("P5\n{SIDE} {SIDE}\n255\n").into_bytes();
    for row in 0..SIDE {
        for col in 0..SIDE {
            let far = (row as f64 - 16.0).hypot(col as f64 - 16.0);
            bytes.push((255.0 * (1.3 - far / 12.0).clamp(0.0, 1.0)) as u8);
        }
    }
    fs::write(path, bytes).unwrap();
}

fn height_at(map: &Map, p: DVec2) -> f64 {
    let g = read_ground(map).expect("terrain");
    let q = (p - g.min) / (g.max - g.min) * DVec2::new((g.width - 1) as f64, (g.height - 1) as f64);
    g.heights[q.y.round() as usize * g.width + q.x.round() as usize]
}

fn landscape(dir: &Path) -> Session {
    let picture = dir.join("hill.pgm");
    hill_picture(&picture);
    let mut session = Session::new_in(dir.join("map.mapire")).unwrap();
    let options = HeightmapOptions {
        max_z: Some(600.0),
        size_hu: Some(6144.0),
        plants: Some(false),
        ..HeightmapOptions::default()
    };
    session.import_heightmap(&picture, &options).unwrap();
    session
}

#[test]
fn a_picture_becomes_a_landscape_with_north_on_top() {
    let dir = folder("new");
    let session = landscape(&dir);
    assert!(height_at(session.map(), DVec2::new(-1536.0, 1536.0)) > 500.0);
    assert!(height_at(session.map(), DVec2::new(-1536.0, -1536.0)) < 40.0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn writing_and_reading_the_ground_keeps_it() {
    let dir = folder("round");
    let mut session = landscape(&dir);
    let before = read_ground(session.map()).unwrap();
    let picture = dir.join("ground.pgm");
    let written = session.export_heightmap(&picture).unwrap();
    assert!(written.paint_path.unwrap().is_file());
    let depth = session.apply(&[]).map(|s| s.undo_depth).unwrap_or(0);
    session
        .import_heightmap(&picture, &HeightmapOptions::default())
        .unwrap();
    let after = read_ground(session.map()).unwrap();
    for (a, b) in before.heights.iter().zip(&after.heights) {
        assert!((a - b).abs() < 0.1, "{a} became {b}");
    }
    assert_eq!(before.paint, after.paint);

    let lower = HeightmapOptions {
        max_z: Some(300.0),
        weather: Some(0.5),
        ..HeightmapOptions::default()
    };
    let steps = session.undo().unwrap().undo_depth;
    session.import_heightmap(&picture, &lower).unwrap();
    assert!(height_at(session.map(), DVec2::new(-1536.0, 1536.0)) < 330.0);
    let back = session.undo().unwrap();
    assert_eq!(back.undo_depth, steps, "one undo step; started at {depth}");
    let undone = read_ground(session.map()).unwrap();
    assert_eq!(before.heights, undone.heights);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mistakes_are_explained() {
    let dir = folder("errors");
    let picture = dir.join("hill.pgm");
    hill_picture(&picture);
    let mut session = Session::new_in(dir.join("map.mapire")).unwrap();
    let error = session
        .import_heightmap(&picture, &HeightmapOptions::default())
        .unwrap_err()
        .to_string();
    assert!(error.contains("max_z"), "{error}");
    let error = session.export_heightmap(&dir.join("a.pgm")).unwrap_err();
    assert!(error.to_string().contains("no terrain"));
    let unknown = serde_json::from_str::<HeightmapOptions>(r#"{"erosion":1}"#).unwrap_err();
    assert!(unknown.to_string().contains("weather"), "{unknown}");
    let _ = fs::remove_dir_all(&dir);
}

fn copy_with_swapped_layers(from: &Path, to: &Path) {
    fs::create_dir_all(to.join("terrain")).unwrap();
    for name in ["map.toml", "blocks.jsonl", "objects.jsonl"] {
        fs::copy(from.join(name), to.join(name)).unwrap();
    }
    for tile in fs::read_dir(from.join("terrain")).unwrap() {
        let tile = tile.unwrap();
        let text = fs::read_to_string(tile.path()).unwrap();
        let mut json: serde_json::Value = serde_json::from_str(&text).unwrap();
        for alpha in json["alphas"].as_array_mut().unwrap() {
            *alpha = (255.0 - alpha.as_f64().unwrap()).into();
        }
        fs::write(to.join("terrain").join(tile.file_name()), json.to_string()).unwrap();
    }
}

#[test]
fn own_textures_with_rock_in_the_first_layer_keep_rock_on_slopes() {
    let dir = folder("layers");
    let mut session = landscape(&dir);
    // The same ground with both layers of the texture swapped.
    let swapped = dir.join("swapped.mapire");
    session.save().unwrap();
    copy_with_swapped_layers(&dir.join("map.mapire"), &swapped);
    let mut other = Session::open(&swapped).unwrap();
    let options = HeightmapOptions {
        weather: Some(0.5),
        ..HeightmapOptions::default()
    };
    let picture = dir.join("ground.pgm");
    session.export_heightmap(&picture).unwrap();
    session.import_heightmap(&picture, &options).unwrap();
    other.import_heightmap(&picture, &options).unwrap();
    let (a, b) = (
        read_ground(session.map()).unwrap(),
        read_ground(other.map()).unwrap(),
    );
    let pairs = a.paint.iter().zip(&b.paint);
    let off = pairs
        .filter(|(a, b)| (*a + *b - 255.0).abs() > 40.0)
        .count();
    assert!(off * 20 < a.paint.len(), "{off} points on the wrong layer");
    let _ = fs::remove_dir_all(&dir);
}
