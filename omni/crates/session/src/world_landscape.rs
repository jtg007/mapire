//! Unified Paket 5.2 landscape insertion orchestrator and custom heightmap file loader.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use omni_commands::{BlockSpec, Command, PositionSpec, is_foundation_block};
use omni_map::{Block, Map, TERRAIN_SEAL_NAME, ensure_face_side_ids, track_overlays};
use omni_source::{load_heightmap_file, write_synthesized_material_files};
use omni_terrain::{
    CustomHeightmapGrid, LandscapeArchetype, LandscapeConfig, ResolvedPocket,
    SynthesizedTextureSet, build_landscape_layer, synthesize_material_by_name, synthesize_textures,
};

use crate::error::SessionError;
use crate::flat_ground::{flat_floors, floor_around, floor_without, insert_all_cmd, seal_cmd};
use crate::guardian_snap::extend_starter_sky_walls_down_cmds;
use crate::session::Session;
use crate::world_landscape_standing::{building_pads, moves_onto_new_ground};

const SYNTH_TEXTURE_SIZE: u32 = 256;
const MIN_COLLAR_WIDTH_HU: f64 = 16.0;
const MAX_COLLAR_WIDTH_HU: f64 = 1024.0;

/// Summary returned by [`Session::insert_landscape`] after inserting displacements, sealers,
/// props, optional `_vN` synthesized material files, and optional structure stitching/foundations.
#[derive(Debug, Clone, PartialEq)]
pub struct LandscapeInsertSummary {
    pub archetype: LandscapeArchetype,
    pub blocks_added: usize,
    pub props_added: usize,
    pub overhang_vertices: usize,
    pub foundations_added: usize,
    pub pockets: Vec<ResolvedPocket>,
    pub synthesized: Option<SynthesizedTextureSet>,
    pub written_material_files: Vec<PathBuf>,
}

/// Generates a full landscape layer, optionally synthesizes & persists `_vN` material files under
/// `<project_dir>/materials`, and inserts all blocks, props, and optional structure
/// stitching/auto-foundations as **one atomic Undo step**.
pub fn insert_landscape(
    session: &mut Session,
    cfg: &LandscapeConfig,
) -> Result<LandscapeInsertSummary, SessionError> {
    // A landscape in the middle of a flat map runs out level into the floor around it.
    let mut shaped = cfg.clone();
    if shaped.rim_z.is_none() {
        shaped.rim_z = floor_around(session.map(), cfg.world_min, cfg.world_max);
    }
    let pads = if cfg.auto_foundation_structures {
        building_pads(session.map(), &shaped)?
    } else {
        Vec::new()
    };
    shaped.pockets.extend(pads);
    let mut built = build_landscape_layer(&shaped).map_err(SessionError::InvalidConfig)?;
    built.pockets.truncate(cfg.pockets.len());

    // Overlays name the faces they lie on, so the new terrain gets its ids before it is inserted.
    let known = session.map().blocks.len();
    let mut blocks = session.map().blocks.clone();
    blocks.append(&mut built.blocks);
    ensure_face_side_ids(&mut blocks, &mut session.map().entities.clone());
    let tracks = track_overlays(&blocks[known..], &built.tracks);
    let new_blocks = blocks.split_off(known);

    let synthesized = cfg.synthesize_textures.then(|| {
        synthesize_textures(
            cfg.archetype.default_synth_preset(),
            cfg.seed,
            SYNTH_TEXTURE_SIZE,
        )
    });

    let blocks_added = new_blocks.len();
    let props_added = built.props.len();
    let mut commands = Vec::new();

    let mut used_names: BTreeSet<String> = session
        .map()
        .blocks
        .iter()
        .filter_map(|b| b.name.clone())
        .collect();

    // The flat floor of a starting map makes room for the landscape. One invisible slab strictly
    // below the lowest valley closes the map there, and the floor around the landscape stays.
    let mut seal_bot_for_sky = f64::INFINITY;
    let floors = if new_blocks.is_empty() {
        Vec::new()
    } else {
        flat_floors(session.map())
    };
    let skip_built_seal = !floors.is_empty();
    if !floors.is_empty() {
        let (mut min_xy, mut max_xy) = (cfg.world_min, cfg.world_max);
        let min_disp_z = lowest_landscape_z(&new_blocks, cfg);
        let mut seal_top = (((min_disp_z - 32.0).min(-64.0)) / 16.0).floor() * 16.0;
        for old in &session.map().blocks {
            if old.name.as_deref() == Some(TERRAIN_SEAL_NAME)
                && let Ok(bb) = old.bounds()
            {
                seal_top = seal_top.min(bb.max.z);
                min_xy = min_xy.min(bb.min.truncate());
                max_xy = max_xy.max(bb.max.truncate());
                commands.push(Command::Delete {
                    target: old.id.clone(),
                });
            }
        }
        let mut around = Vec::new();
        for (floor, bb) in &floors {
            min_xy = min_xy.min(bb.min.truncate());
            max_xy = max_xy.max(bb.max.truncate());
            commands.push(Command::Delete {
                target: floor.id.clone(),
            });
            if shaped.rim_z.is_some() {
                let (lo, hi) = (cfg.world_min, cfg.world_max);
                around.extend(floor_without(floor, bb, lo, hi, seal_top)?);
            }
        }
        for (i, piece) in around.into_iter().enumerate() {
            commands.push(Command::Block {
                name: Some(format!("{}_{}", piece.id, i + 1)),
                shape: BlockSpec::Faces { faces: piece.faces },
            });
        }
        let seal_bot = seal_top - 64.0;
        seal_bot_for_sky = seal_bot;
        used_names.insert(TERRAIN_SEAL_NAME.to_owned());
        commands.push(seal_cmd(min_xy, max_xy, seal_bot, seal_top));
    }

    commands.extend(moves_onto_new_ground(session.map(), cfg, &new_blocks)?);
    let mut terrain = Vec::with_capacity(blocks_added);
    for mut block in new_blocks {
        if skip_built_seal && block.name.as_deref() == Some(TERRAIN_SEAL_NAME) {
            continue;
        }
        if block.name.as_deref() == Some(TERRAIN_SEAL_NAME)
            && let Ok(bb) = block.bounds()
        {
            seal_bot_for_sky = seal_bot_for_sky.min(bb.min.z);
        }
        block.name = block.name.filter(|n| used_names.insert(n.clone()));
        terrain.push(block);
    }
    if !terrain.is_empty() || !built.props.is_empty() {
        commands.push(insert_all_cmd(terrain, built.props));
    }
    if seal_bot_for_sky.is_finite() {
        commands.extend(extend_starter_sky_walls_down_cmds(
            session.map(),
            seal_bot_for_sky,
        ));
    }
    for track in tracks {
        let origin = track
            .origin()
            .map(|p| PositionSpec::absolute(p.x, p.y, p.z));
        commands.push(Command::Object {
            name: None,
            classname: track.classname,
            origin,
            properties: track.properties,
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        });
    }
    if cfg.auto_foundation_structures {
        commands.push(Command::StitchTerrainToStructures {
            structure_ids: Vec::new(),
            collar_width_hu: cfg
                .collar_width_hu
                .clamp(MIN_COLLAR_WIDTH_HU, MAX_COLLAR_WIDTH_HU),
            add_foundations: true,
            blend_collar_alpha: true,
            foundation_material: None,
        });
    }

    let foundations_added = if commands.is_empty() {
        0
    } else {
        let outcome = session.apply(&commands)?;
        if cfg.auto_foundation_structures {
            let created: BTreeSet<&str> = outcome.created_ids.iter().map(String::as_str).collect();
            session
                .map()
                .blocks
                .iter()
                .filter(|b| created.contains(b.id.as_str()) && is_foundation_block(b))
                .count()
        } else {
            0
        }
    };

    // Write project-local synthesized textures only after session.apply succeeds so a failed
    // apply never leaves orphan material files on disk.
    let written_material_files = match (&synthesized, session.project_dir()) {
        (Some(synth), Some(proj_dir)) => write_synth_set_to_project(proj_dir, synth)?,
        _ => Vec::new(),
    };

    Ok(LandscapeInsertSummary {
        archetype: cfg.archetype,
        blocks_added,
        props_added,
        overhang_vertices: built.overhang_vertices,
        foundations_added,
        pockets: built.pockets,
        synthesized,
        written_material_files,
    })
}

/// Ensures every referenced `omni_synth/<slug>_s<seed>_v<ver>` material in `map` has its `.vmt`
/// and 3 `.vtf` files materialized under `<target_dir>/materials` (called by `save` / `save_as`).
pub(crate) fn ensure_synthesized_materials_written(
    map: &Map,
    target_dir: &Path,
) -> Result<Vec<PathBuf>, SessionError> {
    let mut mats = BTreeSet::new();
    for block in map
        .blocks
        .iter()
        .chain(map.entities.iter().flat_map(|e| e.blocks.iter()))
    {
        for face in &block.faces {
            let norm = face
                .material
                .trim()
                .replace('\\', "/")
                .trim_start_matches('/')
                .to_ascii_lowercase();
            if norm.starts_with("omni_synth/") {
                mats.insert(norm);
            }
        }
    }
    let mut written = Vec::new();
    for mat in mats {
        let vmt_path = target_dir.join("materials").join(format!("{mat}.vmt"));
        if vmt_path.is_file() {
            continue;
        }
        if let Some(synth) = synthesize_material_by_name(&mat, SYNTH_TEXTURE_SIZE) {
            written.extend(write_synth_set_to_project(target_dir, &synth)?);
        }
    }
    Ok(written)
}

fn write_synth_set_to_project(
    project_dir: &Path,
    synth: &SynthesizedTextureSet,
) -> Result<Vec<PathBuf>, SessionError> {
    write_synthesized_material_files(
        &project_dir.join("materials"),
        &synth.material_name,
        &synth.base1_name,
        (synth.size, synth.size, &synth.base1_rgba8),
        &synth.base2_name,
        (synth.size, synth.size, &synth.base2_rgba8),
        &synth.modulate_name,
        (synth.size, synth.size, &synth.modulate_rgba8),
        &synth.vmt_text,
    )
    .map_err(|err| {
        SessionError::InvalidConfig(format!("failed to write synthesized material files: {err}"))
    })
}

/// Loads a PNG, PGM (`P5`/`P2`), or square 16-bit LE RAW (`.r16`/`.raw`) heightmap from `path`
/// and returns a normalized [`CustomHeightmapGrid`] ready for [`LandscapeConfig::custom_heightmap`].
pub fn load_custom_heightmap_from_path(path: &Path) -> Result<CustomHeightmapGrid, SessionError> {
    let loaded = load_heightmap_file(path).map_err(SessionError::InvalidConfig)?;
    // Pictures start at the top, which is north on a map; the terrain starts in the south.
    let rows = loaded.samples_norm.chunks_exact(loaded.width.max(1));
    Ok(CustomHeightmapGrid {
        width: loaded.width,
        height: loaded.height,
        samples_norm: rows.rev().flatten().copied().collect(),
    })
}

fn lowest_landscape_z(blocks: &[Block], cfg: &LandscapeConfig) -> f64 {
    let mut low = f64::INFINITY;
    for b in blocks {
        if let Ok(rec) = b.reconstruct() {
            low = low.min(rec.bounds.min.z);
            for rf in &rec.faces {
                if let Some(src) = b.faces.get(rf.face_index)
                    && let Some(disp) = &src.displacement
                    && let Some((_, pts)) = disp.eval_world_positions(&rf.vertices, rf.normal_out)
                {
                    for p in pts {
                        low = low.min(p.z);
                    }
                }
            }
        }
    }
    if low.is_finite() {
        low
    } else {
        -(cfg.amplitude_hu.abs() + 256.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{StarterGround, StarterOptions, StarterSize};
    use glam::DVec2;

    #[test]
    fn insert_landscape_on_flat_starter_replaces_the_floor_below_it_with_a_nodraw_seal() {
        let opts = StarterOptions {
            ground: StarterGround::Flat,
            size: StarterSize::Large,
            sky: None,
            seed: 7,
            props: Default::default(),
        };
        let mut sess = Session::new_from_starter(&opts).expect("flat starter");
        let initial_floors = sess
            .map()
            .blocks
            .iter()
            .filter(|b| omni_map::is_starter_floor_block(b))
            .count();
        assert!(
            initial_floors >= 4,
            "Large flat starter should have 2x2 starter_floor slabs (got {initial_floors})"
        );

        let cfg = LandscapeConfig {
            archetype: LandscapeArchetype::Highlands,
            world_min: DVec2::new(-2048.0, -2048.0),
            world_max: DVec2::new(2048.0, 2048.0),
            corridors: vec![omni_terrain::RampCorridorSpec {
                start: [-1400.0, -1400.0],
                end: [1400.0, 1400.0],
                width_hu: 384.0,
                start_z: None,
                end_z: None,
                bank_blend_hu: 256.0,
            }],
            synthesize_textures: false,
            auto_foundation_structures: false,
            ..LandscapeConfig::default()
        };
        sess.insert_landscape(&cfg).expect("insert landscape");

        let report = sess.run_checks();
        assert!(
            report
                .findings
                .iter()
                .all(|f| f.code != "overlay_without_surface"),
            "landscape track overlays must rebind to live displacement side IDs (got {:?})",
            report.findings
        );

        // Below the landscape the seal replaces the floor; around it the floor stays.
        let floors: Vec<_> = sess
            .map()
            .blocks
            .iter()
            .filter(|b| omni_map::is_starter_floor_block(b))
            .map(|b| b.bounds().expect("floor bounds"))
            .collect();
        assert!(!floors.is_empty(), "the floor around the landscape stays");
        for bb in floors {
            let below = bb.min.truncate().cmplt(cfg.world_max).all()
                && bb.max.truncate().cmpgt(cfg.world_min).all();
            assert!(!below, "floor left below the landscape: {bb:?}");
        }
        let seal = sess
            .map()
            .blocks
            .iter()
            .find(|b| b.name.as_deref() == Some(TERRAIN_SEAL_NAME))
            .expect("terrain_seal");
        assert!(
            seal.faces
                .iter()
                .all(|f| f.material.eq_ignore_ascii_case("TOOLS/TOOLSNODRAW"))
        );
        assert!(seal.bounds().expect("seal bounds").max.z <= -64.0);

        sess.undo().expect("1-step undo");
        assert_eq!(
            sess.map()
                .blocks
                .iter()
                .filter(|b| omni_map::is_starter_floor_block(b))
                .count(),
            initial_floors,
            "1-step undo should restore all starter_floor* slabs cleanly"
        );
    }
}
