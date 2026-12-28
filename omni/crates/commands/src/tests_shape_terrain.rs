use omni_map::{Block, DisplacementGrid, Map, read_ground};
use serde_json::json;

use crate::{Command, History};

fn flat_ground() -> History {
    let mut map = Map::default();
    for x in 0..2 {
        for y in 0..2 {
            let min = glam::DVec3::new(f64::from(x) * 512.0, f64::from(y) * 512.0, -64.0);
            let max = min + glam::DVec3::new(512.0, 512.0, 64.0);
            let mut block = Block::from_aabb(format!("t{x}{y}"), min, max, "nature/blend").unwrap();
            let top = block
                .faces
                .iter()
                .position(|f| f.plane.normal.z > 0.9)
                .unwrap();
            block.faces[top].displacement = Some(
                DisplacementGrid::flat(3, min.with_z(0.0).to_array())
                    .unwrap()
                    .into(),
            );
            map.blocks.push(block);
        }
    }
    History::new(map)
}

fn commands(value: serde_json::Value) -> Vec<Command> {
    serde_json::from_value(value).unwrap()
}

#[test]
fn heights_are_laid_out_like_a_map() {
    let start = flat_ground();
    let (done, _) = start
        .apply(&commands(json!([{
            "cmd":"shape_terrain","columns":2,"heights":[100,0, 0,0],"paint":[255,0, 0,0],
            "blend_hu":0
        }])))
        .unwrap();
    let g = read_ground(done.map()).unwrap();
    let (last_row, w) = ((g.height - 1) * g.width, g.width);
    assert!((g.heights[last_row] - 100.0).abs() < 0.01, "north-west");
    assert!(g.heights[last_row + w - 1].abs() < 0.01, "north-east");
    assert!(g.heights[0].abs() < 0.01, "south-west");
    assert!(g.paint[last_row] > 254.0 && g.paint[0] < 1.0);
    let undone = read_ground(done.undo().unwrap().map()).unwrap();
    assert!(undone.heights.iter().all(|z| z.abs() < 1e-6));
}

#[test]
fn a_part_blends_into_the_rest() {
    let (done, _) = flat_ground()
        .apply(&commands(json!([{
            "cmd":"shape_terrain","columns":1,"heights":[80],"min":[256,256],"max":[768,768],
            "add":true
        }])))
        .unwrap();
    let g = read_ground(done.map()).unwrap();
    let mid = g.height / 2 * g.width + g.width / 2;
    assert!((g.heights[mid] - 80.0).abs() < 0.01);
    assert!(g.heights[0].abs() < 1e-6);
}

#[test]
fn wrong_grids_are_refused() {
    let wrong = commands(json!([{"cmd":"shape_terrain","columns":2,"heights":[1,2,3]}]));
    assert!(flat_ground().apply(&wrong).is_err());
}
