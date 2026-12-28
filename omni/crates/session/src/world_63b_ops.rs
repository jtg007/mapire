//! Paket 6.3b session workflows: custom panorama skyboxes, live `AssetCatalog` root
//! registration, `detail_omni.vbsp` / `omni_foliage.rad` staging, and cubemap bake planning.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::{env, fs};

use omni_commands::{Command, PositionSpec};
use omni_map::{Entity, shadow_angles, skybox_fade_material_name};
use omni_source::{
    CubemapBakePlan, DecodedPanorama, DetailBudgetReport, FOLIAGE_RAD_FILENAME, MaterialLibrary,
    PanoramaAtmosphere, PanoramaConvertOptions, PanoramaConvertResult, Staged63bAssetsReport,
    compute_playable_bounds_excluding_skybox, compute_safe_farz_hu, convert_panorama_to_skybox,
    estimate_and_clamp_detail_budget, plan_cubemap_bake, write_foliage_rad,
    write_paket_63b_world_assets,
};
use serde::{Deserialize, Serialize};

use crate::asset_global::global_asset_catalog;
use crate::assets::AssetCatalog;
use crate::error::SessionError;
use crate::session::Session;

const DEFAULT_FOG_COLOR: &str = "185 204 226";
const DEFAULT_FOG_START: &str = "4096";
const DEFAULT_FOG_END: &str = "24576";
const DEFAULT_FOG_MAX_DENSITY: &str = "0.85";
const DEFAULT_SUN_SPRITE: &str = "sprites/light_glow02_add_noz";

pub(crate) const BUILTIN_FALLBACK_SKYBOXES: &[&str] = &[
    "empsky_day2",
    "empsky_day3_",
    "empsky_overcast2",
    "sky_day01_07",
];

/// Cached skybox list (custom skyboxes sorted first) plus lowercased custom skybox names.
#[derive(Debug, Default)]
pub(crate) struct SkyboxIndex {
    pub(crate) list: Vec<String>,
    pub(crate) custom: BTreeSet<String>,
}

/// Outcome returned by [`Session::import_panorama_skybox`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PanoramaImportOutcome {
    pub convert: PanoramaConvertResult,
    pub synced_atmosphere: bool,
}

/// Shared fallback directory for custom skyboxes and staged Paket 6.3b assets on unsaved maps.
pub fn custom_skybox_fallback_root() -> PathBuf {
    env::temp_dir().join("omni_custom_skyboxes")
}

pub(crate) fn build_skybox_index(materials: Option<&MaterialLibrary>) -> SkyboxIndex {
    let Some(lib) = materials else {
        return SkyboxIndex {
            list: BUILTIN_FALLBACK_SKYBOXES
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
            custom: BTreeSet::new(),
        };
    };

    let mut list = lib.list_skyboxes();
    let mut custom = BTreeSet::new();
    for name in &list {
        if lib.is_custom_skybox(name) {
            custom.insert(name.to_ascii_lowercase());
        }
    }
    let has_stock = list
        .iter()
        .any(|n| !custom.contains(&n.to_ascii_lowercase()));
    if !has_stock {
        for &fb in BUILTIN_FALLBACK_SKYBOXES {
            if !list.iter().any(|n| n.eq_ignore_ascii_case(fb)) {
                list.push(fb.to_owned());
            }
        }
    }
    SkyboxIndex { list, custom }
}

impl AssetCatalog {
    /// Mounts a custom project/temp asset root at highest precedence, invalidates skybox/thumb
    /// caches, and refreshes the skybox catalog so newly imported panoramas appear immediately
    /// at the top of [`Self::list_skyboxes`] and load in the 3D viewport.
    pub fn register_custom_skybox_root(&self, root: PathBuf) {
        if !root.join("materials").is_dir() {
            return;
        }
        if let Ok(mut state) = self.custom_roots.write() {
            if let Some(pos) = state.skybox_roots.iter().position(|p| p == &root) {
                state.skybox_roots.remove(pos);
            }
            state.skybox_roots.push(root.clone());
        }
        let next_index = {
            let Ok(mut guard) = self.materials.write() else {
                return;
            };
            let lib =
                guard.get_or_insert_with(|| MaterialLibrary::from_sources(Vec::new(), Vec::new()));
            lib.add_custom_root(root);
            build_skybox_index(Some(lib))
        };
        if let Ok(mut cache) = self.skybox_cache.lock() {
            cache.clear();
        }
        if let Ok(mut cache) = self.thumb_cache.lock() {
            cache.clear();
        }
        if let Ok(mut idx) = self.skyboxes.write() {
            *idx = next_index;
        }
    }

    /// Returns `true` when `skyname` originates from a registered custom root or loose directory
    /// rather than stock Empires/HL2 VPK archives.
    pub fn is_custom_skybox(&self, skyname: &str) -> bool {
        let key = skyname
            .trim()
            .replace('\\', "/")
            .trim_matches('/')
            .to_ascii_lowercase();
        if key.is_empty() {
            return false;
        }
        self.skyboxes
            .read()
            .map(|idx| idx.custom.contains(&key))
            .unwrap_or(false)
    }
}

/// Atomically updates `worldspawn.skyname`, `light_environment`, `env_sun`, master
/// `env_fog_controller` (`farz >= compute_safe_farz_hu(diag)`), `shadow_control`, and any
/// existing `sky_camera` (exact undivided `fogstart`/`fogend`) in 1 undoable step.
pub fn apply_panorama_atmosphere_to_session(
    sess: &mut Session,
    skyname: &str,
    atmo: &PanoramaAtmosphere,
) -> Result<(), SessionError> {
    let clean_sky = skyname.trim().to_ascii_lowercase();
    if clean_sky.is_empty() {
        return Err(SessionError::InvalidConfig(
            "skyname cannot be empty when syncing panorama atmosphere".to_owned(),
        ));
    }

    let (bounds, _) = compute_playable_bounds_excluding_skybox(sess.map());
    let diag = bounds.map(|b| b.size().length()).unwrap_or(0.0);
    let safe_farz = compute_safe_farz_hu(diag);
    let anchor = bounds
        .map(|b| {
            let c = b.center();
            [c.x.round(), c.y.round(), (b.min.z + 64.0).min(c.z).round()]
        })
        .unwrap_or([0.0, 0.0, 256.0]);

    let existing_fog = find_ent(sess, "env_fog_controller");
    let fog_start = existing_fog
        .and_then(|e| prop_ci(e, "fogstart"))
        .unwrap_or(DEFAULT_FOG_START)
        .to_owned();
    let fog_end = existing_fog
        .and_then(|e| prop_ci(e, "fogend"))
        .unwrap_or(DEFAULT_FOG_END)
        .to_owned();
    let fog_density = existing_fog
        .and_then(|e| prop_ci(e, "fogmaxdensity"))
        .unwrap_or(DEFAULT_FOG_MAX_DENSITY)
        .to_owned();
    let existing_farz = existing_fog
        .and_then(|e| prop_ci(e, "farz"))
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .map(|v| v.ceil() as u32)
        .unwrap_or(0);
    let final_farz = existing_farz.max(safe_farz).to_string();

    let sun_angles = format!("0 {:.1} 0", atmo.sun_yaw_deg);
    let sun_pitch = format!("{:.1}", atmo.sun_pitch_deg);
    let shadow_direction = shadow_angles(&sun_angles, &sun_pitch);
    let shadow_color = shadow_color_from_ambient(&atmo.ambient_light);

    let mut cmds = vec![Command::Set {
        target: "world".to_owned(),
        properties: BTreeMap::from([("skyname".to_owned(), clean_sky)]),
        remove: Vec::new(),
    }];

    cmds.push(upsert_cmd(
        sess,
        "light_environment",
        anchor,
        BTreeMap::from([
            ("angles".to_owned(), sun_angles.clone()),
            ("pitch".to_owned(), sun_pitch.clone()),
            ("_light".to_owned(), atmo.sun_light.clone()),
            ("_ambient".to_owned(), atmo.ambient_light.clone()),
        ]),
    ));
    cmds.push(upsert_cmd(
        sess,
        "env_sun",
        anchor,
        BTreeMap::from([
            ("angles".to_owned(), sun_angles.clone()),
            ("pitch".to_owned(), sun_pitch),
            ("use_angles".to_owned(), "1".to_owned()),
            ("rendercolor".to_owned(), atmo.env_sun_color.clone()),
            ("size".to_owned(), "16".to_owned()),
            ("overlaysize".to_owned(), "24".to_owned()),
            ("material".to_owned(), DEFAULT_SUN_SPRITE.to_owned()),
            ("overlaymaterial".to_owned(), DEFAULT_SUN_SPRITE.to_owned()),
        ]),
    ));
    cmds.push(upsert_cmd(
        sess,
        "env_fog_controller",
        anchor,
        BTreeMap::from([
            ("fogenable".to_owned(), "1".to_owned()),
            ("spawnflags".to_owned(), "1".to_owned()),
            ("fogblend".to_owned(), "0".to_owned()),
            ("use_angles".to_owned(), "0".to_owned()),
            ("fogcolor".to_owned(), atmo.fog_color.clone()),
            ("fogstart".to_owned(), fog_start.clone()),
            ("fogend".to_owned(), fog_end.clone()),
            ("fogmaxdensity".to_owned(), fog_density.clone()),
            ("farz".to_owned(), final_farz),
        ]),
    ));
    cmds.push(upsert_cmd(
        sess,
        "shadow_control",
        anchor,
        BTreeMap::from([
            ("angles".to_owned(), shadow_direction),
            ("color".to_owned(), shadow_color),
            ("distance".to_owned(), "96".to_owned()),
            ("disableallshadows".to_owned(), "0".to_owned()),
        ]),
    ));

    // Hard Source Engine Rule: sky_camera carries EXACT UNDIVIDED fogstart/fogend.
    for sky_cam in sess
        .map()
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("sky_camera"))
    {
        cmds.push(Command::Set {
            target: sky_cam.id.clone(),
            properties: BTreeMap::from([
                ("fogenable".to_owned(), "1".to_owned()),
                ("fogcolor".to_owned(), atmo.fog_color.clone()),
                ("fogstart".to_owned(), fog_start.clone()),
                ("fogend".to_owned(), fog_end.clone()),
                ("fogmaxdensity".to_owned(), fog_density.clone()),
            ]),
            remove: Vec::new(),
        });
    }

    let fade_mat = skybox_fade_material_name(&atmo.fog_color);
    for ov in sess.map().entities.iter().filter(|e| {
        e.classname.eq_ignore_ascii_case("info_overlay")
            && e.properties
                .get("material")
                .is_some_and(|m| m.to_ascii_lowercase().starts_with("omni_sky/skyboxfade_"))
    }) {
        cmds.push(Command::Set {
            target: ov.id.clone(),
            properties: BTreeMap::from([("material".to_owned(), fade_mat.clone())]),
            remove: Vec::new(),
        });
    }

    sess.apply(&cmds)?;
    Ok(())
}

impl Session {
    /// Converts a decoded 360° panorama into 6 Source skybox faces under the project directory
    /// (or temp fallback when unsaved), registers it in the live `AssetCatalog`, and optionally
    /// syncs sun/fog/shadow/`sky_camera` atmosphere as 1 undoable step.
    pub fn import_panorama_skybox(
        &mut self,
        pano: &DecodedPanorama,
        opts: &PanoramaConvertOptions,
        auto_sync_atmosphere: bool,
    ) -> Result<PanoramaImportOutcome, SessionError> {
        let root = self
            .project_dir()
            .map(Path::to_path_buf)
            .unwrap_or_else(custom_skybox_fallback_root);
        let convert = convert_panorama_to_skybox(pano, &root, opts)
            .map_err(|e| SessionError::InvalidConfig(format!("panorama import failed: {e}")))?;
        global_asset_catalog().register_custom_skybox_root(root);

        if auto_sync_atmosphere {
            apply_panorama_atmosphere_to_session(self, &convert.skyname, &convert.atmosphere)?;
        } else {
            self.apply(&[Command::Set {
                target: "world".to_owned(),
                properties: BTreeMap::from([("skyname".to_owned(), convert.skyname.clone())]),
                remove: Vec::new(),
            }])?;
        }
        Ok(PanoramaImportOutcome {
            convert,
            synced_atmosphere: auto_sync_atmosphere,
        })
    }

    /// Stages `detail_omni.vbsp`, `detailsprites_v2`, `skyboxfade`, `cloud_abyss_sea`,
    /// `skybox_forest_v1.vmt`, and `omni_foliage.rad` under `output_root`.
    pub fn stage_paket_63b_assets(
        &self,
        output_root: &Path,
        game_dir: Option<&Path>,
    ) -> Result<(Staged63bAssetsReport, PathBuf, usize), SessionError> {
        stage_paket_63b_assets_for_map(self.map(), output_root, game_dir)
    }

    /// Plans the cross-platform HDR+LDR `buildcubemaps` sequence for `bsp_path`.
    pub fn plan_cubemap_bake_for_bsp(
        &self,
        game_dir: &Path,
        bsp_path: &Path,
        hdr: bool,
        ldr: bool,
    ) -> CubemapBakePlan {
        let map_name = bsp_path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| self.resolved_release_config().map_name);
        plan_cubemap_bake(&map_name, game_dir, bsp_path, hdr, ldr)
    }

    /// Estimates and clamps detail-sprite counts across playable & 3D-skybox displacements.
    pub fn detail_sprite_budget_report(&self) -> DetailBudgetReport {
        estimate_and_clamp_detail_budget(self.map(), 120, 1400)
    }
}

/// Off-lock Paket 6.3b world-asset stager operating on a detached `Map` snapshot (safe to run
/// on background compile worker threads without holding the `Session` mutex).
pub(crate) fn stage_paket_63b_assets_for_map(
    map: &omni_map::Map,
    output_root: &Path,
    game_dir: Option<&Path>,
) -> Result<(Staged63bAssetsReport, PathBuf, usize), SessionError> {
    let fog_color = map
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("env_fog_controller"))
        .and_then(|e| prop_ci(e, "fogcolor"))
        .unwrap_or(DEFAULT_FOG_COLOR)
        .to_owned();
    let stock_vbsp = game_dir.and_then(|dir| fs::read_to_string(dir.join("detail.vbsp")).ok());
    let stock_sprites =
        game_dir.and_then(|dir| fs::read(dir.join("materials/detail/detailsprites.vtf")).ok());

    let staged = write_paket_63b_world_assets(
        output_root,
        map,
        &fog_color,
        stock_vbsp.as_deref(),
        stock_sprites.as_deref(),
    )
    .map_err(|e| SessionError::Compile(format!("stage 6.3b world assets failed: {e}")))?;
    let (rad_path, rad_count) = write_foliage_rad(output_root, map)
        .map_err(|e| SessionError::Compile(format!("stage {FOLIAGE_RAD_FILENAME} failed: {e}")))?;
    Ok((staged, rad_path, rad_count))
}

fn find_ent<'a>(sess: &'a Session, classname: &str) -> Option<&'a Entity> {
    sess.map()
        .entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case(classname))
}

fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}

fn upsert_cmd(
    sess: &Session,
    classname: &str,
    default_origin: [f64; 3],
    properties: BTreeMap<String, String>,
) -> Command {
    if let Some(existing) = find_ent(sess, classname) {
        Command::Set {
            target: existing.id.clone(),
            properties,
            remove: Vec::new(),
        }
    } else {
        Command::Object {
            name: None,
            classname: classname.to_owned(),
            origin: Some(PositionSpec::absolute(
                default_origin[0],
                default_origin[1],
                default_origin[2],
            )),
            properties,
            blocks: Vec::new(),
            block_ids: Vec::new(),
            connections: Vec::new(),
        }
    }
}

fn shadow_color_from_ambient(ambient: &str) -> String {
    let vals: Vec<f64> = ambient
        .split_whitespace()
        .filter_map(|t| t.parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .take(3)
        .collect();
    if vals.len() == 3 {
        let ch = |v: f64| (v * 0.72).round().clamp(48.0, 180.0) as u8;
        format!("{} {} {}", ch(vals[0]), ch(vals[1]), ch(vals[2]))
    } else {
        "110 124 148".to_owned()
    }
}
