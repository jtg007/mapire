//! Ready-to-play Empires starting maps: flat arena or one of six landscapes, in four sizes.
//!
//! Every map is sealed, has sky, sun and master fog (`farz >= 49152`), both bases in opposite
//! corners, resource points, spawns and drivable routes between them.

use std::path::Path;

use glam::{DVec2, DVec3};
use omni_map::{
    BOUNDARY_CLIMB_HU, BoundaryWallSpec, DEFAULT_WATER_MATERIAL, EmpiresCamoSkin, HillArea, Map,
    TERRAIN_SEAL_NAME, WaterVolumeSpec, build_boundary_wall, build_hill_limits, build_water_volume,
    ensure_face_side_ids, plan_hill_blockers, plan_hill_limits, play_height, track_overlays,
};
use omni_source::{
    BASE_PAD_RADIUS_HU, NODE_PAD_RADIUS_HU, StarterLayout, StarterNode, StarterShell, StarterTeam,
    apply_atmosphere_preset, create_starter_map_with_shell,
};
use omni_terrain::{
    ErosionConfig, LandscapeArchetype, LandscapeConfig, NetworkRequest, ScatterConfig, SpotKind,
    build_landscape_layer, plan_route_network,
};

use crate::error::SessionError;
use crate::session::Session;
use crate::starter_options::{StarterGround, StarterOptions};
use crate::storage::ProjectMetadata;

/// Trees, bushes and rocks of one landscape at most.
const MAX_PLANTS: usize = 2600;
/// Spots closer to the point between both bases than this share of their distance are the middle.
const MIDDLE_SHARE: f64 = 0.06;

/// Terrain plan shared by the finished map and its preview picture.
pub(crate) struct LandscapePlan {
    pub(crate) cfg: LandscapeConfig,
    pub(crate) layout: StarterLayout,
    pub(crate) water_z: Option<f64>,
    /// Samples of the ground players move on.
    ground: Vec<DVec3>,
}

/// Plans routes, bases and resource points; the terrain is then shaped around them.
pub(crate) fn plan_landscape(
    opts: &StarterOptions,
    archetype: LandscapeArchetype,
) -> LandscapePlan {
    let half = opts.span_hu() * 0.5;
    let tiles = opts.size.tiles();
    let amplitude_hu = opts.size.terrain_height_hu();
    let (world_min, world_max) = (DVec2::splat(-half), DVec2::splat(half));
    let network = plan_route_network(&NetworkRequest {
        archetype,
        world_min,
        world_max,
        base_z: 0.0,
        amplitude_hu,
        seed: opts.seed,
        base_radius_hu: BASE_PAD_RADIUS_HU,
        resource_radius_hu: NODE_PAD_RADIUS_HU,
    });
    let cfg = LandscapeConfig {
        archetype,
        width: tiles * 8 + 1,
        height: tiles * 8 + 1,
        world_min,
        world_max,
        amplitude_hu,
        seed: opts.seed,
        tiles_x: tiles,
        tiles_y: tiles,
        terrain_material: archetype.default_material().to_owned(),
        erosion: ErosionConfig {
            seed: opts.seed,
            droplets: tiles * tiles * 3,
            ..ErosionConfig::default()
        },
        corridors: network.corridors(),
        pockets: network.pockets(),
        scatter: Some(ScatterConfig {
            seed: opts.seed.wrapping_add(1984),
            spacing_hu: 290.0,
            max_props: MAX_PLANTS,
            species: Vec::new(),
            props: opts.props.clone(),
            ..ScatterConfig::default()
        }),
        // Room to dig below the deepest valley.
        collar_width_hu: 512.0,
        ..LandscapeConfig::default()
    };
    let bases = [network.spots[0].center, network.spots[1].center];
    let base_z_hu = network.spots[0].z;
    let owner = |p: DVec2| {
        let (imp, nf) = (p.distance(bases[0]), p.distance(bases[1]));
        if imp < nf * 0.6 {
            Some(StarterTeam::Imp)
        } else if nf < imp * 0.6 {
            Some(StarterTeam::Nf)
        } else {
            None
        }
    };
    // The clearing in the middle stays an open battleground: a resource point there would go to
    // whoever wins the first clash. `StarterLayout::default_nodes` leaves it empty as well.
    let middle = (bases[0] + bases[1]) * 0.5;
    let middle_radius = bases[0].distance(bases[1]) * MIDDLE_SHARE;
    let nodes = network
        .spots
        .iter()
        .filter(|s| s.kind == SpotKind::Resource && s.center.distance(middle) > middle_radius)
        .map(|s| StarterNode {
            origin: s.center.extend(s.z),
            owner: owner(s.center),
        })
        .collect();
    let mut ground: Vec<DVec3> = network.spots.iter().map(|s| s.center.extend(s.z)).collect();
    for c in &cfg.corridors {
        let (a, b) = (DVec2::from_array(c.start), DVec2::from_array(c.end));
        let z = |z: Option<f64>| z.unwrap_or(base_z_hu);
        let steps = (a.distance(b) / 128.0).ceil().max(1.0);
        ground.extend((0..=steps as usize).map(|i| {
            let from = a.extend(z(c.start_z));
            from.lerp(b.extend(z(c.end_z)), i as f64 / steps)
        }));
    }
    LandscapePlan {
        ground,
        water_z: archetype.has_sea().then(|| cfg.shore_z()),
        cfg,
        layout: StarterLayout {
            half_extent_hu: half,
            bases,
            base_z_hu,
            nodes,
        },
    }
}

/// Builds the complete map for `opts`.
pub fn build_starter_map(opts: &StarterOptions) -> Result<Map, SessionError> {
    let half = opts.span_hu() * 0.5;
    let sky_height = 2048.0 + (half - 4096.0) * 0.25;
    let mut map = match opts.ground {
        StarterGround::Flat => create_starter_map_with_shell(&StarterShell {
            hull_bottom_z: 0.0,
            sky_top_z: sky_height,
            flat_floor: true,
            layout: StarterLayout::flat_arena(half),
        })?,
        StarterGround::Landscape(archetype) => landscape_map(opts, archetype, sky_height)?,
    };
    if opts.ground == StarterGround::Flat {
        map.blocks.extend(build_boundary_wall(
            &wall_spec(half, 0.0, sky_height, Vec::new()),
            |_, _| Some(0.0),
        ));
    }
    if let Some(sky) = opts.sky.or(opts.ground.matching_sky()) {
        apply_atmosphere_preset(&mut map, sky, None);
    }
    // The map check measures the finished ground. Ask it as well, so that no new map starts with
    // hills that only commanders can use.
    let limits = plan_hill_limits(&map);
    if limits.no_build.is_some() {
        map.blocks.extend(limits.clip);
        map.entities.extend(limits.no_build);
        ensure_face_side_ids(&mut map.blocks, &mut map.entities);
    }
    Ok(map)
}

fn landscape_map(
    opts: &StarterOptions,
    archetype: LandscapeArchetype,
    sky_height: f64,
) -> Result<Map, SessionError> {
    let plan = plan_landscape(opts, archetype);
    let built = build_landscape_layer(&plan.cfg).map_err(SessionError::InvalidConfig)?;
    let (_, max_z) = built.heightfield.min_max_height();
    let bottom = built
        .blocks
        .iter()
        .filter_map(|b| b.reconstruct().ok())
        .map(|r| r.bounds.min.z)
        .fold(0.0, f64::min);
    let half = plan.layout.half_extent_hu;
    let sky_top_z = ((max_z + sky_height * 0.75).max(sky_height) / 64.0).ceil() * 64.0;
    let play_z = play_height(&plan.ground);
    let walls = wall_spec(half, bottom, sky_top_z, plan.ground);
    let height = |x, y| Some(built.heightfield.sample_height(x, y));
    let wall = build_boundary_wall(&walls, height);
    let limits = build_hill_limits(&walls, height);
    let mut map = create_starter_map_with_shell(&StarterShell {
        hull_bottom_z: bottom,
        sky_top_z,
        flat_floor: false,
        layout: plan.layout,
    })?;
    let seal_top_z = built
        .blocks
        .iter()
        .find(|b| b.name.as_deref() == Some(TERRAIN_SEAL_NAME))
        .and_then(|b| b.bounds().ok())
        .map_or(bottom, |b| b.max.z);
    map.blocks.extend(built.blocks);
    map.blocks.extend(wall);
    map.blocks.extend(limits.clip);
    map.entities.extend(limits.no_build);
    let area = HillArea {
        min: DVec2::splat(-half),
        max: DVec2::splat(half),
        bottom_z: seal_top_z,
        sky_z: sky_top_z,
        play_z,
    };
    // Nobody sees through a hill, so the game does not have to draw what lies behind it.
    if let Some(hills) =
        plan_hill_blockers(&area, |a, b| Some(built.heightfield.height_range(a, b)))
    {
        map.blocks.extend(hills.cores);
        map.blocks.push(hills.hint);
        map.entities.push(hills.sky);
    }
    map.entities.extend(built.props);
    ensure_face_side_ids(&mut map.blocks, &mut map.entities);
    let tracks = track_overlays(&map.blocks, &built.tracks);
    map.entities.extend(tracks);
    let camo = match archetype {
        LandscapeArchetype::Mesa => EmpiresCamoSkin::Desert,
        _ => EmpiresCamoSkin::Woodland,
    };
    for params in &mut map.entities {
        if params.classname == "emp_info_params" {
            params
                .properties
                .insert("Skin".to_owned(), camo.as_u8().to_string());
        }
    }
    if let Some(water_z) = plan.water_z {
        let (water, extras, _) = build_water_volume(
            &mut map.blocks,
            &map.entities,
            &WaterVolumeSpec {
                name: Some("starter_water".to_owned()),
                min_xy: [-half, -half],
                max_xy: [half, half],
                water_z,
                bottom_z: bottom,
                water_material: DEFAULT_WATER_MATERIAL.to_owned(),
                // The terrain is already painted with sand around the shore.
                blend_shoreline_alpha: false,
                emit_shoreline_overlays: false,
                bind_cubemaps: true,
            },
        )
        .map_err(SessionError::InvalidConfig)?;
        map.blocks.push(water);
        map.entities.extend(extras);
    }
    Ok(map)
}

fn wall_spec(half: f64, bottom_z: f64, top_z: f64, ground: Vec<DVec3>) -> BoundaryWallSpec {
    BoundaryWallSpec {
        min: DVec2::splat(-half),
        max: DVec2::splat(half),
        bottom_z,
        top_z,
        ground,
        spread: false,
        climb_hu: BOUNDARY_CLIMB_HU,
    }
}

impl Session {
    /// Creates an unsaved session with the starting map described by `opts`.
    pub fn new_from_starter(opts: &StarterOptions) -> Result<Self, SessionError> {
        crate::asset_global::global_asset_catalog().set_project_custom_asset_root(None);
        let map = build_starter_map(opts)?;
        let mut metadata = ProjectMetadata::default();
        metadata.sync_from_map(&map);
        Ok(Self::from_initial_map(map, metadata, true))
    }

    /// Creates the sealed default starting map: flat 8192 × 8192 HU arena with both bases in
    /// opposite corners.
    pub fn new_empires_starter() -> Result<Self, SessionError> {
        Self::new_from_starter(&StarterOptions::default())
    }

    /// Like [`Session::new_empires_starter`], saved as a new `.mapire` project.
    pub fn new_empires_starter_in(project_dir: impl AsRef<Path>) -> Result<Self, SessionError> {
        Self::new_from_starter_in(&StarterOptions::default(), project_dir)
    }

    /// Creates the starting map described by `opts` and saves it as a new `.mapire` project.
    pub fn new_from_starter_in(
        opts: &StarterOptions,
        project_dir: impl AsRef<Path>,
    ) -> Result<Self, SessionError> {
        let mut session = Self::new_from_starter(opts)?;
        session.save_as(project_dir)?;
        Ok(session)
    }
}
