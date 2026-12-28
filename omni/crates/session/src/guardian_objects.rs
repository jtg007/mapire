//! Repairs of the guardian that add an object every map needs or repaint water.

use std::collections::BTreeMap;

use omni_commands::{Command, FaceSelector, PositionSpec};
use omni_map::{Map, find_empires_template};

/// The object with usual values. `None` when only the author can say where it belongs.
pub(crate) fn missing_object(classname: &str) -> Option<Command> {
    let properties: BTreeMap<String, String> = match classname {
        "light_environment" => [
            ("angles", "-45 45 0"),
            ("pitch", "-45"),
            ("_light", "255 244 220 400"),
            ("_ambient", "160 185 215 120"),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v.to_owned()))
        .collect(),
        "emp_info_params" | "emp_info_map_overview" => find_empires_template(classname)?
            .default_props
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        _ => return None,
    };
    Some(Command::Object {
        name: None,
        classname: classname.to_owned(),
        origin: Some(PositionSpec::absolute(0.0, 0.0, 128.0)),
        properties,
        blocks: Vec::new(),
        block_ids: Vec::new(),
        connections: Vec::new(),
    })
}

pub(crate) fn nodraw_water_sides(map: &Map, ids: &[String]) -> Vec<Command> {
    let inside = map.entities.iter().flat_map(|e| &e.blocks);
    let water = map.blocks.iter().chain(inside);
    water
        .filter(|b| ids.contains(&b.id))
        .flat_map(|b| {
            let faces = b.faces.iter().enumerate();
            faces
                .filter(|(_, f)| f.plane.normal.z <= 0.9)
                .map(|(i, _)| Command::Texture {
                    target: b.id.clone(),
                    material: "TOOLS/TOOLSNODRAW".to_owned(),
                    face: Some(FaceSelector::Index(i)),
                    u_offset: None,
                    v_offset: None,
                    u_scale: None,
                    v_scale: None,
                    rotation: None,
                })
        })
        .collect()
}
