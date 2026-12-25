//! Release configuration, overview camera sync, atomic version bump, and FastDL bundle APIs on [`Session`].

use std::collections::BTreeMap;
use std::path::Path;

use omni_commands::{Command, PositionSpec};
use omni_map::{Entity, Map};
use omni_source::{
    MapReleaseConfig, MinimapOverview, ReleaseBundleResult, ReleaseStage, bump_map_version_stage,
    compute_minimap_overview_for_config, compute_playable_bounds_excluding_skybox,
    is_point_in_3d_skybox, sanitize_map_name, write_atomic_release_bundle,
};

use crate::error::SessionError;
use crate::session::Session;
use crate::storage_meta::{normalize_f64, normalize_release_config};

const DEFAULT_RELEASE_MAP_NAME: &str = "emp_untitled_a1";
const OVERVIEW_FALLBACK_Z_HU: f64 = 800.0;
const OVERVIEW_Z_CLEARANCE_HU: f64 = 900.0;

impl Session {
    /// Returns the raw persisted [`MapReleaseConfig`] stored in `map.toml`.
    pub fn release_config(&self) -> &MapReleaseConfig {
        &self.metadata.release
    }

    /// Updates `metadata.release` (sanitizing non-empty `map_name` and normalizing `-0.0`),
    /// marks the session dirty, bumps revision, and schedules autosave without touching Undo history.
    pub fn set_release_config(&mut self, mut cfg: MapReleaseConfig) {
        let trimmed = cfg.map_name.trim();
        cfg.map_name = if trimmed.is_empty() {
            String::new()
        } else {
            sanitize_map_name(trimmed)
        };
        normalize_release_config(&mut cfg);
        if self.metadata.release != cfg {
            self.metadata.release = cfg;
            self.dirty = true;
            self.bump_revision();
            self.schedule_autosave(true);
        }
    }

    /// Returns `metadata.release` with `map_name` resolved from explicit `release.map_name`
    /// -> sanitized `worldspawn.comment` -> `project_dir` stem -> `"emp_untitled"`.
    pub fn resolved_release_config(&self) -> MapReleaseConfig {
        let mut cfg = self.metadata.release.clone();
        cfg.map_name = resolve_effective_map_name(self);
        cfg
    }

    /// Computes playable square minimap overview bounds plus the count of excluded 3D-skybox blocks.
    pub fn compute_playable_overview(&self) -> (MinimapOverview, usize) {
        let cfg = self.resolved_release_config();
        let overview = compute_minimap_overview_for_config(self.map(), &cfg);
        let (_, excluded_skybox_blocks) = compute_playable_bounds_excluding_skybox(self.map());
        (overview, excluded_skybox_blocks)
    }

    /// Applies a camera pose onto `emp_info_map_overview` (`origin` + `angles`, no `scale`) as 1
    /// atomic undoable command step, rejecting poses inside a detached 3D-skybox compartment.
    ///
    /// `pitch_deg` follows Source Engine `angles` convention (**positive = looking down**, e.g.
    /// `+90.0` looks straight down and `+45.0` looks 45 degrees down), clamped to `[-89.0, 90.0]`.
    /// `yaw_deg` is wrapped into `(-180.0, 180.0]`.
    pub fn sync_overview_camera_from_3d(
        &mut self,
        cam_pos: [f64; 3],
        pitch_deg: f64,
        yaw_deg: f64,
    ) -> Result<String, SessionError> {
        if cam_pos.iter().any(|v| !v.is_finite()) || !pitch_deg.is_finite() || !yaw_deg.is_finite()
        {
            return Err(SessionError::InvalidConfig(
                "overview camera position and angles must be finite numbers".to_owned(),
            ));
        }
        if is_point_in_3d_skybox(self.map(), cam_pos) {
            return Err(SessionError::InvalidConfig(
                "3D camera is inside the 3D skybox compartment — move into the playable arena first"
                    .to_owned(),
            ));
        }

        let [x, y, z] = cam_pos.map(|v| normalize_f64(v.round()));
        let pitch = normalize_f64((pitch_deg.clamp(-89.0, 90.0) * 10.0).round() / 10.0);
        let yaw = wrap_yaw_deg(yaw_deg);
        let props = BTreeMap::from([
            ("origin".to_owned(), format!("{x:.0} {y:.0} {z:.0}")),
            ("angles".to_owned(), format!("{pitch:.1} {yaw:.1} 0")),
        ]);
        let existing_id = find_overview_entity(self.map()).map(|e| e.id.clone());
        let cmd = match &existing_id {
            Some(target) => Command::Set {
                target: target.clone(),
                properties: props,
                remove: vec!["scale".to_owned()],
            },
            None => Command::Object {
                name: None,
                classname: "emp_info_map_overview".to_owned(),
                origin: Some(PositionSpec::absolute(x, y, z)),
                properties: props,
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            },
        };
        let summary = self.apply(&[cmd])?;
        Ok(existing_id
            .or_else(|| summary.created_ids.into_iter().next())
            .unwrap_or_else(|| "emp_info_map_overview".to_owned()))
    }

    /// Atomically bumps the map release version across `metadata.release.map_name`, `worldspawn.comment`,
    /// and `emp_info_map_overview` (preserving existing overview camera pose if present).
    pub fn atomic_release_bump(
        &mut self,
        stage: Option<ReleaseStage>,
    ) -> Result<(String, String), SessionError> {
        let mut next_cfg = self.resolved_release_config();
        let old_name = next_cfg.map_name.clone();
        let next_name = bump_map_version_stage(&old_name, stage);
        next_cfg.map_name = next_name.clone();

        let (playable_bounds, _) = compute_playable_bounds_excluding_skybox(self.map());
        let z_height = playable_bounds.map_or(OVERVIEW_FALLBACK_Z_HU, |b| {
            b.max.z + OVERVIEW_Z_CLEARANCE_HU
        });
        let default_ent =
            compute_minimap_overview_for_config(self.map(), &next_cfg).to_entity(z_height);

        let overview_cmd = if let Some(existing) = find_overview_entity(self.map()) {
            let prop_ci = |key: &str| {
                existing
                    .properties
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(key))
                    .map(|(_, v)| v.trim().to_owned())
                    .filter(|s| !s.is_empty())
            };
            let fallback_origin = default_ent
                .properties
                .get("origin")
                .cloned()
                .unwrap_or_else(|| format!("0 0 {OVERVIEW_FALLBACK_Z_HU:.0}"));
            Command::Set {
                target: existing.id.clone(),
                properties: BTreeMap::from([
                    (
                        "origin".to_owned(),
                        prop_ci("origin").unwrap_or(fallback_origin),
                    ),
                    (
                        "angles".to_owned(),
                        prop_ci("angles").unwrap_or_else(|| "90 0 0".to_owned()),
                    ),
                ]),
                remove: vec!["scale".to_owned()],
            }
        } else {
            let origin = default_ent
                .origin()
                .map(|p| PositionSpec::absolute(p.x, p.y, p.z));
            Command::Object {
                name: None,
                classname: default_ent.classname,
                origin,
                properties: default_ent.properties,
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            }
        };
        let world_cmd = Command::Set {
            target: "world".to_owned(),
            properties: BTreeMap::from([("comment".to_owned(), next_name.clone())]),
            remove: Vec::new(),
        };

        self.apply(&[world_cmd, overview_cmd])?;
        self.metadata.release.map_name = next_name.clone();
        self.schedule_autosave(true);
        Ok((old_name, next_name))
    }

    /// Snapshots `(Map, MapReleaseConfig)` so heavy VTF/bzip2 bundle generation can run off-lock.
    pub fn prepare_release_bundle_snapshot(&self) -> (Map, MapReleaseConfig) {
        (self.map().clone(), self.resolved_release_config())
    }

    /// Writes the version-synchronized dedicated-server / FastDL release bundle for this session.
    pub fn export_release_bundle(
        &self,
        output_root: &Path,
        compiled_bsp: Option<&Path>,
        write_fastdl_bz2: bool,
    ) -> Result<ReleaseBundleResult, SessionError> {
        let cfg = self.resolved_release_config();
        write_atomic_release_bundle(
            self.map(),
            &cfg,
            output_root,
            compiled_bsp,
            write_fastdl_bz2,
        )
        .map_err(|e| SessionError::Compile(format!("release bundle export failed: {e}")))
    }
}

pub(crate) fn world_comment(map: &Map) -> Option<String> {
    map.world_properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("comment"))
        .map(|(_, v)| v.trim().to_owned())
}

fn find_overview_entity(map: &Map) -> Option<&Entity> {
    map.entities
        .iter()
        .find(|e| e.classname.eq_ignore_ascii_case("emp_info_map_overview"))
}

fn resolve_effective_map_name(session: &Session) -> String {
    let explicit = session.metadata.release.map_name.trim();
    if !explicit.is_empty() && explicit != DEFAULT_RELEASE_MAP_NAME {
        return sanitize_map_name(explicit);
    }
    if let Some(comment) = world_comment(session.map())
        && looks_like_map_name(&comment)
    {
        return comment;
    }
    if let Some(stem) = session
        .project_dir
        .as_deref()
        .and_then(Path::file_stem)
        .and_then(|s| s.to_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return sanitize_map_name(stem);
    }
    "emp_untitled".to_owned()
}

fn looks_like_map_name(raw: &str) -> bool {
    !raw.is_empty()
        && raw.len() <= 64
        && raw
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        && raw
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}

fn wrap_yaw_deg(yaw_deg: f64) -> f64 {
    let mut y = yaw_deg.rem_euclid(360.0);
    if y > 180.0 {
        y -= 360.0;
    }
    let rounded = normalize_f64((y * 10.0).round() / 10.0);
    if rounded <= -180.0 { 180.0 } else { rounded }
}
