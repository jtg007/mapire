use std::collections::BTreeMap;

use glam::DVec3;
use omni_commands::{BlockSpec, Command, PositionSpec};
use omni_source::{
    AtmospherePreset, MinimapOverview, apply_atmosphere_preset as apply_source_atmosphere,
    build_3d_skybox_shell, compute_minimap_overview, generate_cubemap_grid,
};
use omni_terrain::{
    DisplacementConfig, ErosionConfig, HeightField, RoadSpline, ScatterConfig,
    build_displacement_patches, build_terrain_map_layer, erode_heightfield,
    grade_roads_into_heightfield,
};

use crate::error::SessionError;
use crate::session::Session;

const SKY3D_SHELL_CENTER: DVec3 = DVec3::new(0.0, 0.0, 4096.0);
const SKY3D_SHELL_HALF_EXTENT: f64 = 256.0;
const SKY3D_SHELL_WALL_THICKNESS: f64 = 32.0;

/// Applies an Empires [`AtmospherePreset`] (`light_environment`, master `env_fog_controller`
/// with `farz >= 49152`, `shadow_control`, optional watertight 3D skybox + `sky_camera` with
/// exact undivided fog distances, and optional `env_cubemap` grid) as a single undoable step.
pub fn apply_atmosphere(
    session: &mut Session,
    preset: AtmospherePreset,
    add_sky_camera: bool,
    add_cubemaps: bool,
) -> Result<(), SessionError> {
    let has_existing_sky_cam = session
        .map()
        .entities
        .iter()
        .any(|e| e.classname.eq_ignore_ascii_case("sky_camera"));
    let need_fallback_sky3d = add_sky_camera && !has_existing_sky_cam;
    let mut staged = session.map().clone();
    let sky_origin = need_fallback_sky3d.then_some(SKY3D_SHELL_CENTER);
    apply_source_atmosphere(&mut staged, preset, sky_origin);

    let mut commands = Vec::new();

    if let Some(sky) = staged.world_properties.get("skyname") {
        commands.push(Command::Set {
            target: "world".to_owned(),
            properties: BTreeMap::from([("skyname".to_owned(), sky.clone())]),
            remove: Vec::new(),
        });
    }

    let managed_classes = if add_sky_camera || has_existing_sky_cam {
        &[
            "light_environment",
            "env_fog_controller",
            "shadow_control",
            "sky_camera",
        ][..]
    } else {
        &["light_environment", "env_fog_controller", "shadow_control"][..]
    };

    for cls in managed_classes {
        let Some(target_ent) = staged
            .entities
            .iter()
            .find(|e| e.classname.eq_ignore_ascii_case(cls))
        else {
            continue;
        };
        if let Some(existing) = session
            .map()
            .entities
            .iter()
            .find(|e| e.classname.eq_ignore_ascii_case(cls))
        {
            commands.push(Command::Set {
                target: existing.id.clone(),
                properties: target_ent.properties.clone(),
                remove: Vec::new(),
            });
        } else {
            commands.push(Command::Object {
                name: None,
                classname: target_ent.classname.clone(),
                origin: target_ent
                    .origin()
                    .map(|p| PositionSpec::absolute(p.x, p.y, p.z)),
                properties: target_ent.properties.clone(),
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            });
        }
    }

    for staged_ov in staged.entities.iter().filter(|e| {
        e.classname.eq_ignore_ascii_case("info_overlay")
            && e.properties
                .get("material")
                .is_some_and(|m| m.to_ascii_lowercase().starts_with("omni_sky/skyboxfade_"))
    }) {
        if let Some(new_mat) = staged_ov.properties.get("material")
            && session
                .map()
                .entities
                .iter()
                .find(|e| e.id == staged_ov.id)
                .and_then(|e| e.properties.get("material"))
                != Some(new_mat)
        {
            commands.push(Command::Set {
                target: staged_ov.id.clone(),
                properties: BTreeMap::from([("material".to_owned(), new_mat.clone())]),
                remove: Vec::new(),
            });
        }
    }

    if need_fallback_sky3d {
        let has_sky3d = session
            .map()
            .blocks
            .iter()
            .any(|b| matches!(b.name.as_deref(), Some("sky3d_floor" | "sky3d_ceil")));
        if !has_sky3d {
            let shell = build_3d_skybox_shell(
                SKY3D_SHELL_CENTER,
                SKY3D_SHELL_HALF_EXTENT,
                SKY3D_SHELL_WALL_THICKNESS,
            )?;
            for block in shell {
                commands.push(Command::Block {
                    name: block.name,
                    shape: BlockSpec::Faces { faces: block.faces },
                });
            }
        }
    }

    if add_cubemaps {
        let existing_cubemaps = session
            .map()
            .entities
            .iter()
            .filter(|e| e.classname.eq_ignore_ascii_case("env_cubemap"))
            .count();
        if existing_cubemaps == 0 {
            for cm in generate_cubemap_grid(session.map(), 1024.0, 96.0) {
                let origin = cm.origin().map(|p| PositionSpec::absolute(p.x, p.y, p.z));
                commands.push(Command::Object {
                    name: None,
                    classname: cm.classname,
                    origin,
                    properties: cm.properties,
                    blocks: Vec::new(),
                    block_ids: Vec::new(),
                    connections: Vec::new(),
                });
            }
        }
    }

    if !commands.is_empty() {
        session.apply(&commands)?;
    }
    Ok(())
}

/// Computes square Empires minimap overview bounds, updates or inserts `emp_info_map_overview`
/// in one undoable command step, and returns `(MinimapOverview, resource_txt)`.
pub fn update_minimap_overview(
    session: &mut Session,
    map_name: &str,
) -> Result<(MinimapOverview, String), SessionError> {
    let overview = compute_minimap_overview(session.map(), map_name);
    let txt = overview.to_resource_txt();
    let entity = overview.to_entity(800.0);

    let cmd = if let Some(existing) = session
        .map()
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("emp_info_map_overview"))
    {
        Command::Set {
            target: existing.id.clone(),
            properties: entity.properties,
            remove: vec!["scale".to_owned()],
        }
    } else {
        let origin = entity
            .origin()
            .map(|p| PositionSpec::absolute(p.x, p.y, p.z));
        Command::Object {
            name: None,
            classname: entity.classname,
            origin,
            properties: entity.properties,
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }
    };

    session.apply(&[cmd])?;
    Ok((overview, txt))
}

/// Generates a deterministic heightfield, applies hydraulic/thermal/alpine erosion and
/// vehicle-safe road grading, exports Power-3 displacements + `TOOLS/TOOLSNODRAW` cavity
/// sealers + optional Empires-compliant props, and inserts them in one undoable step.
///
/// Returns `(blocks_added, props_added)`.
pub fn add_terrain_layer(
    session: &mut Session,
    hf_cfg: &omni_terrain::TerrainGenConfig,
    erosion: &ErosionConfig,
    roads: &[RoadSpline],
    scatter: Option<&ScatterConfig>,
) -> Result<(usize, usize), SessionError> {
    let mut hf = HeightField::generate(hf_cfg);
    erode_heightfield(&mut hf, erosion);
    if !roads.is_empty() {
        grade_roads_into_heightfield(&mut hf, roads);
    }

    let disp_cfg = DisplacementConfig::default();
    let (blocks, props) = match scatter {
        Some(scatter_cfg) => build_terrain_map_layer(&hf, roads, &disp_cfg, scatter_cfg)
            .map_err(SessionError::InvalidConfig)?,
        None => {
            let (blocks, _) = build_displacement_patches(&hf, roads, &disp_cfg)
                .map_err(SessionError::InvalidConfig)?;
            (blocks, Vec::new())
        }
    };

    let block_count = blocks.len();
    let prop_count = props.len();
    let mut commands = Vec::with_capacity(block_count + prop_count);

    for block in blocks {
        let unique_name = block.name.filter(|n| {
            !session
                .map()
                .blocks
                .iter()
                .any(|b| b.name.as_deref() == Some(n.as_str()))
        });
        commands.push(Command::Block {
            name: unique_name,
            shape: BlockSpec::Faces { faces: block.faces },
        });
    }
    for prop in props {
        let origin = prop.origin().map(|p| PositionSpec::absolute(p.x, p.y, p.z));
        commands.push(Command::Object {
            name: None,
            classname: prop.classname,
            origin,
            properties: prop.properties,
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        });
    }

    if !commands.is_empty() {
        session.apply(&commands)?;
    }

    Ok((block_count, prop_count))
}
