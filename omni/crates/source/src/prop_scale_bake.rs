//! Content-addressed SHA-256 disk cache & isolated `studiomdl++` True-Scale rebaker for both
//! custom `.mprefab`s and stock Empires/HL2 VPK props (zero `.phy` patching, zero VPK texture
//! duplication, Paket 7.1b).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use omni_map::{
    PROP_BAKE_RECIPE_VERSION, SCALED_MODEL_NAMESPACE, ScaleBakeOriginKind,
    compute_scaled_prop_cache_key, is_identity_prop_scale, scaled_prop_model_path,
    scaled_prop_qc_modelname, scaled_prop_variant_id, validate_prop_scale,
};
use serde::{Deserialize, Serialize};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::mdl::{ModelLibrary, parse_mdl_header};
use crate::mdl_mesh::parse_mdl_mesh;
use crate::phy::parse_phy_bytes;
use crate::prop_scale_extract::{
    extract_model_for_scale_bake, scale_and_prepare_prop_geometry, write_scaled_collision_smd,
    write_scaled_qc, write_scaled_visual_smd,
};
use crate::studiomdl::{IsolatedQcCompile, compile_isolated_qc, discover_studiomdl};
use crate::vmt::MaterialLibrary;
use crate::vpk::AssetError;

const BAKE_META_FILE: &str = "bake_meta.json";
const ALLOWED_MODEL_SUFFIXES: &[&str] =
    &[".mdl", ".vvd", ".dx90.vtx", ".dx80.vtx", ".sw.vtx", ".phy"];
const REQUIRED_MODEL_SUFFIXES: &[&str] = &[".mdl", ".vvd", ".dx90.vtx"];

/// Cross-platform default SHA-256 cache root for baked scaled static props.
pub fn default_scale_bake_cache_root() -> PathBuf {
    #[cfg(windows)]
    {
        if let Some(local) = env::var_os("LOCALAPPDATA").or_else(|| env::var_os("APPDATA")) {
            return PathBuf::from(local).join("omni").join("baked_models");
        }
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = env::var_os("XDG_CACHE_HOME") {
            return PathBuf::from(xdg).join("omni").join("baked_models");
        }
        if let Some(home) = env::var_os("HOME") {
            return PathBuf::from(home)
                .join(".cache")
                .join("omni")
                .join("baked_models");
        }
    }
    env::temp_dir().join("omni_baked_models")
}

/// Request parameters for [`bake_scaled_prop`].
#[derive(Debug, Clone)]
pub struct ScalePropBakeRequest {
    pub canonical_model_path: String,
    pub scale: f64,
    pub origin_kind: ScaleBakeOriginKind,
    pub asset_root: PathBuf,
    pub cache_root: Option<PathBuf>,
    pub game_dir: Option<PathBuf>,
    pub explicit_studiomdl_dir: Option<PathBuf>,
}

/// Verified compilation or cache-hit output returned by [`bake_scaled_prop`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScalePropBakeResult {
    pub canonical_model_path: String,
    pub scale: f64,
    pub cache_key: String,
    pub variant_id: String,
    pub model_path: String,
    pub cache_hit: bool,
    pub bake_duration_ms: u64,
    pub hull_count: usize,
    pub has_phy: bool,
    pub skin_family_count: usize,
    pub is_foliage: bool,
    pub bounds_min_hu: [f64; 3],
    pub bounds_max_hu: [f64; 3],
    pub staged_files: Vec<PathBuf>,
    pub studiomdl_log: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BakeMeta {
    cache_key: String,
    recipe_version: u32,
    canonical_model_path: String,
    scale: f64,
    variant_id: String,
    model_path: String,
    checksum: i32,
    hull_count: usize,
    has_phy: bool,
    skin_family_count: usize,
    is_foliage: bool,
    bounds_min_hu: [f64; 3],
    bounds_max_hu: [f64; 3],
    files: Vec<String>,
}

/// Bake (or resolve from the SHA-256 disk cache) a uniformly scaled `$staticprop` variant.
///
/// Copies **only** compiled model binaries (`.mdl`/`.vvd`/`.dx90.vtx`/optional `.phy`) into
/// `<asset_root>/models/mapire_scaled/` — strictly zero `.vmt`/`.vtf` texture duplication.
pub fn bake_scaled_prop(
    req: &ScalePropBakeRequest,
    models: &ModelLibrary,
    materials: Option<&MaterialLibrary>,
) -> Result<ScalePropBakeResult, AssetError> {
    let t0 = Instant::now();
    let q_scale = validate_prop_scale(req.scale, false).map_err(AssetError::InvalidFormat)?;
    if is_identity_prop_scale(q_scale) {
        return Err(AssetError::InvalidFormat(
            "identity scale (1.00) does not require rebaking".to_owned(),
        ));
    }

    let source = extract_model_for_scale_bake(models, materials, &req.canonical_model_path)?;
    let stem_hint = if req.origin_kind == ScaleBakeOriginKind::CustomMprefab {
        source
            .canonical_model_path
            .rsplit('/')
            .nth(1)
            .unwrap_or(&source.canonical_model_path)
    } else {
        &source.canonical_model_path
    };
    let cache_key = compute_scaled_prop_cache_key(
        req.origin_kind,
        &source.source_sha256,
        q_scale,
        PROP_BAKE_RECIPE_VERSION,
    )
    .map_err(AssetError::InvalidFormat)?;
    let variant_id = scaled_prop_variant_id(req.origin_kind, stem_hint, q_scale, &cache_key)
        .map_err(AssetError::InvalidFormat)?;
    let qc_modelname = scaled_prop_qc_modelname(req.origin_kind, stem_hint, q_scale, &cache_key)
        .map_err(AssetError::InvalidFormat)?;
    let model_path = scaled_prop_model_path(req.origin_kind, stem_hint, q_scale, &cache_key)
        .map_err(AssetError::InvalidFormat)?;
    let model_stem = model_path.strip_suffix(".mdl").unwrap_or(&model_path);

    let cache_dir = req
        .cache_root
        .clone()
        .unwrap_or_else(default_scale_bake_cache_root)
        .join(&cache_key);

    if let Some((meta, cached_files)) = try_load_cache(&cache_dir, &cache_key, model_stem) {
        let staged_files = stage_model_binaries(&cached_files, &req.asset_root)?;
        return Ok(ScalePropBakeResult {
            canonical_model_path: source.canonical_model_path,
            scale: q_scale,
            cache_key,
            variant_id,
            model_path,
            cache_hit: true,
            bake_duration_ms: t0.elapsed().as_millis() as u64,
            hull_count: meta.hull_count,
            has_phy: meta.has_phy,
            skin_family_count: meta.skin_family_count,
            is_foliage: source.is_foliage || meta.is_foliage,
            bounds_min_hu: meta.bounds_min_hu,
            bounds_max_hu: meta.bounds_max_hu,
            staged_files,
            studiomdl_log: String::new(),
        });
    }

    let geom = scale_and_prepare_prop_geometry(&source, q_scale)?;
    let visual_smd = write_scaled_visual_smd(&geom);
    let collision_smd = write_scaled_collision_smd(&geom);
    let qc_text = write_scaled_qc(
        &qc_modelname,
        "visual.smd",
        collision_smd.as_ref().map(|_| "collision.smd"),
        &geom,
    );
    let expected_hulls = geom.collision.as_ref().map_or(0, |c| c.solid_count);

    let tc = discover_studiomdl(
        req.game_dir.as_deref(),
        req.explicit_studiomdl_dir.as_deref(),
    )
    .ok_or_else(|| {
        AssetError::NotFound(
            "studiomdl++ / studiomdl not found (install in ~/.local/share/omni/tools++)".to_owned(),
        )
    })?;
    let out_rel_stem = format!("{SCALED_MODEL_NAMESPACE}/{variant_id}");
    let (raw_compiled, studiomdl_log) = compile_isolated_qc(
        &tc,
        &IsolatedQcCompile {
            tag: &format!("scale_{variant_id}"),
            out_rel_stem: &out_rel_stem,
            file_stem: &variant_id,
            qc_text: &qc_text,
            visual_smd: &visual_smd,
            collision_smd: collision_smd.as_deref(),
            full_collide: expected_hulls > 20,
        },
    )?;

    // Strictly retain model binaries only (zero .vmt/.vtf texture duplication!).
    let mut compiled: BTreeMap<String, Vec<u8>> = raw_compiled
        .into_iter()
        .filter(|(rel, _)| ALLOWED_MODEL_SUFFIXES.iter().any(|suf| rel.ends_with(suf)))
        .collect();
    if expected_hulls == 0 {
        compiled.remove(&format!("{model_stem}.phy"));
    }

    let verified = verify_compiled_scaled_model(
        &compiled,
        model_stem,
        &source.canonical_model_path,
        source.source_bounds_min_hu,
        source.source_bounds_max_hu,
        q_scale,
        expected_hulls,
    )?;
    let skin_family_count = geom.skin_families.len().max(1);

    // Atomic cache commit: binaries first, bake_meta.json last as commit marker.
    fs::create_dir_all(&cache_dir)?;
    for (rel, payload) in &compiled {
        let name = Path::new(rel)
            .file_name()
            .ok_or_else(|| AssetError::InvalidFormat(format!("bad model path `{rel}`")))?;
        atomic_write_bytes(&cache_dir.join(name), payload)?;
    }
    let meta = BakeMeta {
        cache_key: cache_key.clone(),
        recipe_version: PROP_BAKE_RECIPE_VERSION,
        canonical_model_path: source.canonical_model_path.clone(),
        scale: q_scale,
        variant_id: variant_id.clone(),
        model_path: model_path.clone(),
        checksum: verified.checksum,
        hull_count: verified.hull_count,
        has_phy: verified.has_phy,
        skin_family_count,
        is_foliage: source.is_foliage,
        bounds_min_hu: verified.bounds_min_hu,
        bounds_max_hu: verified.bounds_max_hu,
        files: compiled.keys().cloned().collect(),
    };
    let meta_bytes = serde_json::to_vec_pretty(&meta)
        .map_err(|e| AssetError::InvalidFormat(format!("bake_meta serialize failed: {e}")))?;
    atomic_write_bytes(
        &cache_dir.join(BAKE_META_FILE),
        &[meta_bytes, b"\n".to_vec()].concat(),
    )?;

    let staged_files = stage_model_binaries(&compiled, &req.asset_root)?;
    Ok(ScalePropBakeResult {
        canonical_model_path: source.canonical_model_path,
        scale: q_scale,
        cache_key,
        variant_id,
        model_path,
        cache_hit: false,
        bake_duration_ms: t0.elapsed().as_millis() as u64,
        hull_count: verified.hull_count,
        has_phy: verified.has_phy,
        skin_family_count,
        is_foliage: source.is_foliage,
        bounds_min_hu: verified.bounds_min_hu,
        bounds_max_hu: verified.bounds_max_hu,
        staged_files,
        studiomdl_log,
    })
}

fn try_load_cache(
    cache_dir: &Path,
    expected_key: &str,
    model_stem: &str,
) -> Option<(BakeMeta, BTreeMap<String, Vec<u8>>)> {
    let raw = fs::read(cache_dir.join(BAKE_META_FILE)).ok()?;
    let meta: BakeMeta = serde_json::from_slice(&raw).ok()?;
    if meta.cache_key != expected_key || meta.recipe_version != PROP_BAKE_RECIPE_VERSION {
        return None;
    }
    let mut files = BTreeMap::new();
    for rel in &meta.files {
        if !ALLOWED_MODEL_SUFFIXES.iter().any(|suf| rel.ends_with(suf)) {
            return None;
        }
        let name = Path::new(rel).file_name()?;
        files.insert(rel.clone(), fs::read(cache_dir.join(name)).ok()?);
    }
    for req_suf in REQUIRED_MODEL_SUFFIXES {
        if !files.contains_key(&format!("{model_stem}{req_suf}")) {
            return None;
        }
    }
    Some((meta, files))
}

struct VerifiedScaledModel {
    checksum: i32,
    bounds_min_hu: [f64; 3],
    bounds_max_hu: [f64; 3],
    hull_count: usize,
    has_phy: bool,
}

fn verify_compiled_scaled_model(
    files: &BTreeMap<String, Vec<u8>>,
    model_stem: &str,
    canonical: &str,
    src_min: [f64; 3],
    src_max: [f64; 3],
    scale: f64,
    expected_hulls: usize,
) -> Result<VerifiedScaledModel, AssetError> {
    for req_suf in REQUIRED_MODEL_SUFFIXES {
        if !files.contains_key(&format!("{model_stem}{req_suf}")) {
            return Err(AssetError::InvalidFormat(format!(
                "studiomdl did not emit `{model_stem}{req_suf}`"
            )));
        }
    }
    let mdl = &files[&format!("{model_stem}.mdl")];
    let vvd = &files[&format!("{model_stem}.vvd")];
    let vtx = &files[&format!("{model_stem}.dx90.vtx")];
    let hdr = parse_mdl_header(mdl)?;
    if !hdr.is_static_prop {
        return Err(AssetError::InvalidFormat(format!(
            "scaled .mdl for `{canonical}` lacks $staticprop flag (0x10)"
        )));
    }
    if vvd.len() < 12 || vtx.len() < 20 {
        return Err(AssetError::InvalidFormat(format!(
            "compiled companion binary truncated for `{canonical}` (vvd={} B, vtx={} B)",
            vvd.len(),
            vtx.len()
        )));
    }
    let vvd_chk = i32::from_le_bytes([vvd[8], vvd[9], vvd[10], vvd[11]]);
    let vtx_chk = i32::from_le_bytes([vtx[16], vtx[17], vtx[18], vtx[19]]);
    if vvd_chk != hdr.checksum || vtx_chk != hdr.checksum {
        return Err(AssetError::InvalidFormat(format!(
            "compiled checksum mismatch for `{canonical}` (mdl={}, vvd={vvd_chk}, vtx={vtx_chk})",
            hdr.checksum
        )));
    }
    let mesh = parse_mdl_mesh(&format!("{model_stem}.mdl"), mdl, vvd, vtx, 0)?;
    let bmin = mesh.bounds_min.map(f64::from);
    let bmax = mesh.bounds_max.map(f64::from);
    for axis in 0..3 {
        let exp_min = src_min[axis] * scale;
        let exp_max = src_max[axis] * scale;
        let tol = (exp_max - exp_min).abs().mul_add(0.01, 0.75);
        if (bmin[axis] - exp_min).abs() > tol || (bmax[axis] - exp_max).abs() > tol {
            return Err(AssetError::InvalidFormat(format!(
                "scaled bounds mismatch on axis {axis} for `{canonical}`: got [{:.2}, {:.2}], expected [{exp_min:.2}, {exp_max:.2}]",
                bmin[axis], bmax[axis]
            )));
        }
    }

    let (actual_hulls, has_phy) = if expected_hulls > 0 {
        let phy = files.get(&format!("{model_stem}.phy")).ok_or_else(|| {
            AssetError::InvalidFormat(format!("studiomdl did not emit `{model_stem}.phy`"))
        })?;
        if phy.len() < 16 {
            return Err(AssetError::InvalidFormat(
                "compiled .phy is truncated".to_owned(),
            ));
        }
        let phy_chk = i32::from_le_bytes([phy[12], phy[13], phy[14], phy[15]]);
        if phy_chk != hdr.checksum {
            return Err(AssetError::InvalidFormat(format!(
                "compiled .phy checksum mismatch for `{canonical}` (phy={phy_chk}, mdl={})",
                hdr.checksum
            )));
        }
        let parsed = parse_phy_bytes(phy)
            .map_err(|e| AssetError::InvalidFormat(format!("invalid compiled .phy: {e}")))?
            .ok_or_else(|| {
                AssetError::InvalidFormat("compiled .phy contains zero solids".to_owned())
            })?;
        if parsed.hulls.len() != expected_hulls {
            return Err(AssetError::InvalidFormat(format!(
                "compiled .phy hull count mismatch for `{canonical}`: expected {expected_hulls}, got {}",
                parsed.hulls.len()
            )));
        }
        (parsed.hulls.len(), true)
    } else {
        (0, false)
    };
    Ok(VerifiedScaledModel {
        checksum: hdr.checksum,
        bounds_min_hu: bmin,
        bounds_max_hu: bmax,
        hull_count: actual_hulls,
        has_phy,
    })
}

fn stage_model_binaries(
    files: &BTreeMap<String, Vec<u8>>,
    asset_root: &Path,
) -> Result<Vec<PathBuf>, AssetError> {
    let mut staged = Vec::with_capacity(files.len());
    for (rel, payload) in files {
        let target = asset_root.join(rel);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let same = fs::read(&target).is_ok_and(|existing| existing == *payload);
        if !same {
            atomic_write_bytes(&target, payload)?;
        }
        staged.push(target);
    }
    Ok(staged)
}
