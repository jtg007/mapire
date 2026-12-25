//! Direct `.glb` -> `.smd`/`.qc` + DX9 `VertexLitGeneric` VTF/VMT -> `studiomdl++` -> `.mprefab`
//! compiler with mandatory 3-way collision validation and BLAKE3 cache keying (Paket 7.1a).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use omni_map::{
    GlbCollisionError, GlbCollisionMode, GlbCollisionValidationResult, GlbScalePreset,
    MPREFAB_MODEL_NAMESPACE, MPREFAB_SCHEMA_VERSION, MprefabBoundsHu, MprefabCollisionMeta,
    MprefabGeometryMeta, MprefabManifest, MprefabScaleMeta, derive_glb_asset_id,
    validate_glb_collision, validate_glb_model_path_budget,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::glb_io::{ParsedGlbScene, load_glb_scene};
use crate::glb_preview::{PreviewSubmesh, render_isometric_preview_png};
use crate::glb_vmt::{
    build_collision_smd, build_qc, build_visual_smd, compile_glb_material_to_source,
};
use crate::hash_util::blake3_hex;
use crate::mdl::parse_mdl_header;
use crate::mprefab_bundle::{LoadedMprefabBundle, load_mprefab_bundle, write_mprefab_bundle};
use crate::phy::{PhyParseError, RawPhyHull, parse_phy_bytes};
use crate::studiomdl::{discover_studiomdl, run_studiomdl_with_flags};
use crate::vpk::AssetError;

pub const GLB_COMPILE_RECIPE_VERSION: u32 = 1;
const COMPANION_SUFFIXES: &[&str] = &[".mdl", ".vvd", ".dx90.vtx", ".dx80.vtx", ".sw.vtx", ".phy"];
static STAGE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Parse convex collision hulls from a compiled Source `.phy` payload.
pub fn parse_phy_hulls(bytes: &[u8]) -> Result<Vec<RawPhyHull>, PhyParseError> {
    Ok(parse_phy_bytes(bytes)?.map(|m| m.hulls).unwrap_or_default())
}

/// Request parameters for [`compile_glb_to_mprefab`].
#[derive(Debug, Clone)]
pub struct GlbCompileRequest {
    pub glb_path: PathBuf,
    pub output_path: PathBuf,
    pub asset_id: Option<String>,
    pub scale_preset: GlbScalePreset,
    pub collision_mode: GlbCollisionMode,
    pub kind: String,
    pub surfaceprop: String,
    pub max_texture_px: u32,
    pub render_preview: bool,
    pub force_rebuild: bool,
    pub game_dir: Option<PathBuf>,
    pub studiomdl_dir: Option<PathBuf>,
}

impl GlbCompileRequest {
    pub fn new(glb_path: PathBuf, output_path: PathBuf) -> Self {
        Self {
            glb_path,
            output_path,
            asset_id: None,
            scale_preset: GlbScalePreset::Metric,
            collision_mode: GlbCollisionMode::Auto,
            kind: "auto".to_owned(),
            surfaceprop: "concrete".to_owned(),
            max_texture_px: 1024,
            render_preview: true,
            force_rebuild: false,
            game_dir: None,
            studiomdl_dir: None,
        }
    }
}

/// Headless pre-compile inspection report (runs 3-way collision check before StudioMDL!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlbInspectionReport {
    pub source_path: Option<PathBuf>,
    pub source_sha256: String,
    pub suggested_asset_id: String,
    pub model_path: String,
    pub scale_mode: String,
    pub hu_per_meter: f64,
    pub bounds_min_hu: [f64; 3],
    pub bounds_max_hu: [f64; 3],
    pub triangle_count: usize,
    pub vertex_count: usize,
    pub material_names: Vec<String>,
    pub explicit_hull_names: Vec<String>,
    pub vis_blocker_count: usize,
    pub zone_count: usize,
    pub collision: Option<GlbCollisionValidationResult>,
    pub collision_error: Option<GlbCollisionError>,
}

impl GlbInspectionReport {
    pub fn collision_ok(&self) -> bool {
        self.collision.is_some() && self.collision_error.is_none()
    }
}

/// Verified `.mprefab` compile outcome produced by [`compile_glb_to_mprefab`].
#[derive(Debug, Clone)]
pub struct GlbCompileResult {
    pub asset_id: String,
    pub bundle_path: PathBuf,
    pub model_path: String,
    pub source_sha256: String,
    pub cache_key: String,
    pub cache_hit: bool,
    pub compile_duration_ms: u64,
    pub collision: GlbCollisionValidationResult,
    pub bundle: LoadedMprefabBundle,
    pub studiomdl_log: String,
}

/// Inspect a `.glb` file and run the mandatory 3-way collision validator without invoking StudioMDL.
pub fn inspect_glb_file(
    glb_path: &Path,
    asset_id: Option<&str>,
    scale_preset: GlbScalePreset,
    collision_mode: GlbCollisionMode,
) -> Result<GlbInspectionReport, AssetError> {
    let scene = load_glb_scene(glb_path, scale_preset)?;
    let raw_name = asset_id
        .or_else(|| glb_path.file_stem().and_then(|s| s.to_str()))
        .unwrap_or("glb_asset");
    let resolved_id = derive_glb_asset_id(raw_name).map_err(AssetError::InvalidFormat)?;
    let model_path =
        validate_glb_model_path_budget(&resolved_id).map_err(AssetError::InvalidFormat)?;
    let (vis_v, vis_i) = scene.merged_visual_mesh();
    let (collision, collision_error) =
        match validate_glb_collision(&vis_v, &vis_i, &scene.collision_hulls, collision_mode) {
            Ok(ok) => (Some(ok), None),
            Err(err) => (None, Some(err)),
        };
    Ok(GlbInspectionReport {
        source_path: scene.source_path,
        source_sha256: scene.source_sha256,
        suggested_asset_id: resolved_id,
        model_path,
        scale_mode: scene.scale_mode,
        hu_per_meter: scene.hu_per_meter,
        bounds_min_hu: scene.bounds_min_hu,
        bounds_max_hu: scene.bounds_max_hu,
        triangle_count: scene.triangle_count,
        vertex_count: scene.vertex_count,
        material_names: scene.materials.iter().map(|m| m.slug.clone()).collect(),
        explicit_hull_names: scene
            .collision_hulls
            .iter()
            .map(|h| h.node_name.clone())
            .collect(),
        vis_blocker_count: scene.vis_blockers.len(),
        zone_count: scene.zones.len(),
        collision,
        collision_error,
    })
}

/// Compile a `.glb` directly into a verified deterministic `.mprefab` bundle via `studiomdl++`.
pub fn compile_glb_to_mprefab(req: &GlbCompileRequest) -> Result<GlbCompileResult, AssetError> {
    let t0 = Instant::now();
    let scene = load_glb_scene(&req.glb_path, req.scale_preset)?;
    let raw_name = req
        .asset_id
        .as_deref()
        .or_else(|| req.glb_path.file_stem().and_then(|s| s.to_str()))
        .unwrap_or("glb_asset");
    let asset_id = derive_glb_asset_id(raw_name).map_err(AssetError::InvalidFormat)?;
    let model_path =
        validate_glb_model_path_budget(&asset_id).map_err(AssetError::InvalidFormat)?;
    let model_stem = model_path.strip_suffix(".mdl").unwrap_or(&model_path);

    // 1) Mandatory 3-way collision validator BEFORE StudioMDL (zero silent shrinkwrap!).
    let (vis_v, vis_i) = scene.merged_visual_mesh();
    let collision =
        validate_glb_collision(&vis_v, &vis_i, &scene.collision_hulls, req.collision_mode)
            .map_err(|e| AssetError::InvalidFormat(e.to_string()))?;

    let sp = req.surfaceprop.trim().to_ascii_lowercase();
    let surfaceprop = if sp.is_empty() { "concrete" } else { &sp };
    let size = [
        scene.bounds_max_hu[0] - scene.bounds_min_hu[0],
        scene.bounds_max_hu[1] - scene.bounds_min_hu[1],
        scene.bounds_max_hu[2] - scene.bounds_min_hu[2],
    ];
    let kind = if req.kind.eq_ignore_ascii_case("auto") {
        if size[0].max(size[1]).max(size[2]) >= 160.0
            || !scene.vis_blockers.is_empty()
            || !scene.zones.is_empty()
        {
            "prefab"
        } else {
            "prop"
        }
    } else {
        req.kind.trim()
    };
    let cache_key = blake3_hex(
        format!(
            "omni:glb:v{GLB_COMPILE_RECIPE_VERSION}|{}|{asset_id}|{}|{:.6}|{:?}|{surfaceprop}|{}|{kind}|prev={}",
            scene.source_sha256,
            scene.scale_mode,
            scene.hu_per_meter,
            req.collision_mode,
            req.max_texture_px,
            req.render_preview
        )
        .as_bytes(),
    );

    if !req.force_rebuild
        && req.output_path.is_file()
        && let Ok(cached) = load_mprefab_bundle(&req.output_path)
        && cached.asset_id() == asset_id
        && cached.compile_cache_key.as_deref() == Some(cache_key.as_str())
    {
        return Ok(GlbCompileResult {
            asset_id,
            bundle_path: cached.bundle_path.clone(),
            model_path: cached.model_path().to_owned(),
            source_sha256: scene.source_sha256,
            cache_key,
            cache_hit: true,
            compile_duration_ms: t0.elapsed().as_millis() as u64,
            collision,
            bundle: cached,
            studiomdl_log: String::new(),
        });
    }

    // 2) Convert glTF PBR materials to DX9 VertexLitGeneric .vmt/.vtf.
    let mut game_files = BTreeMap::new();
    let mut mat_vmts = Vec::with_capacity(scene.materials.len());
    let mut all_opaque = true;
    for mat in &scene.materials {
        let cm = compile_glb_material_to_source(mat, &asset_id, surfaceprop, req.max_texture_px)?;
        all_opaque &= cm.is_opaque;
        mat_vmts.push(cm.vmt_relpath);
        game_files.extend(cm.files);
    }

    // 3) Stage isolated temp -game dir and compile via studiomdl++ (zero writes to Empires!).
    let tc = discover_studiomdl(req.game_dir.as_deref(), req.studiomdl_dir.as_deref()).ok_or_else(
        || {
            AssetError::NotFound(
                "studiomdl++ / studiomdl not found (install in ~/.local/share/omni/tools++)"
                    .to_owned(),
            )
        },
    )?;
    let (compiled_models, studiomdl_log) =
        run_studiomdl_isolated(&tc, &asset_id, &scene, &collision, surfaceprop, all_opaque)?;

    let mdl_bytes = compiled_models
        .get(&format!("{model_stem}.mdl"))
        .ok_or_else(|| {
            AssetError::InvalidFormat(format!("studiomdl did not emit `{model_stem}.mdl`"))
        })?;
    let hdr = parse_mdl_header(mdl_bytes)?;
    if !hdr.is_static_prop {
        return Err(AssetError::InvalidFormat(
            "compiled .mdl lacks $staticprop flag".to_owned(),
        ));
    }
    for req_suf in [".vvd", ".dx90.vtx"] {
        if !compiled_models.contains_key(&format!("{model_stem}{req_suf}")) {
            return Err(AssetError::InvalidFormat(format!(
                "studiomdl did not emit `{model_stem}{req_suf}`"
            )));
        }
    }
    let phy_hulls_count = if collision.solid_count > 0 {
        let phy_bytes = compiled_models
            .get(&format!("{model_stem}.phy"))
            .ok_or_else(|| {
                AssetError::InvalidFormat(format!("studiomdl did not emit `{model_stem}.phy`"))
            })?;
        let hulls = parse_phy_hulls(phy_bytes)
            .map_err(|e| AssetError::InvalidFormat(format!("invalid compiled .phy: {e}")))?;
        if hulls.len() != collision.solid_count {
            return Err(AssetError::InvalidFormat(format!(
                "compiled .phy hull count mismatch: expected {}, got {}",
                collision.solid_count,
                hulls.len()
            )));
        }
        hulls.len()
    } else {
        0
    };
    game_files.extend(compiled_models);

    let preview_png = if req.render_preview {
        let subs: Vec<PreviewSubmesh<'_>> = scene
            .visual_submeshes
            .iter()
            .map(|s| PreviewSubmesh {
                vertices: &s.vertices,
                indices: &s.indices,
                material: &scene.materials[s.material_index],
            })
            .collect();
        Some(
            render_isometric_preview_png(scene.bounds_min_hu, scene.bounds_max_hu, &subs, 256)
                .map_err(AssetError::InvalidFormat)?,
        )
    } else {
        None
    };

    let bmin = hdr.hull_min.map(f64::from);
    let bmax = hdr.hull_max.map(f64::from);
    let pak_files: Vec<String> = game_files.keys().cloned().collect();
    let manifest = MprefabManifest {
        schema_version: MPREFAB_SCHEMA_VERSION,
        asset_id: asset_id.clone(),
        kind: kind.to_owned(),
        scale: MprefabScaleMeta {
            mode: scene.scale_mode.clone(),
            hu_per_blender_unit: scene.hu_per_meter,
        },
        bounds_hu: MprefabBoundsHu {
            min: bmin,
            max: bmax,
            size: [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]],
        },
        ground_origin_hu: [0.0, 0.0, 0.0],
        model_path: model_path.clone(),
        surfaceprop: surfaceprop.to_owned(),
        geometry: MprefabGeometryMeta {
            triangle_count: scene.triangle_count as u32,
            lod0_vertices: scene.vertex_count as u32,
            material_count: mat_vmts.len() as u32,
            mdl_version: hdr.version as u32,
            mdl_checksum: i64::from(hdr.checksum),
        },
        collision: MprefabCollisionMeta {
            mode: collision.resolved_mode.clone(),
            solid_count: phy_hulls_count as u32,
            auto_generated: collision.auto_generated,
            phy_concave_flag: collision.concave || phy_hulls_count > 1,
            surfaceprop: surfaceprop.to_owned(),
        },
        materials: mat_vmts,
        pak_files,
        vis_blockers: scene.vis_blockers,
        zones: scene.zones,
        preview: preview_png.as_ref().map(|_| "preview.png".to_owned()),
        source_sha256: Some(scene.source_sha256.clone()),
    };
    let source_meta = json!({
        "format": "glb",
        "path": req.glb_path.to_string_lossy(),
        "sha256": scene.source_sha256,
        "compile_cache_key": cache_key,
        "recipe_version": GLB_COMPILE_RECIPE_VERSION,
    });
    write_mprefab_bundle(
        &req.output_path,
        &manifest,
        Some(source_meta),
        &game_files,
        preview_png.as_deref(),
    )?;
    let bundle = load_mprefab_bundle(&req.output_path)?;
    Ok(GlbCompileResult {
        asset_id,
        bundle_path: bundle.bundle_path.clone(),
        model_path,
        source_sha256: scene.source_sha256,
        cache_key,
        cache_hit: false,
        compile_duration_ms: t0.elapsed().as_millis() as u64,
        collision,
        bundle,
        studiomdl_log,
    })
}

fn run_studiomdl_isolated(
    tc: &crate::studiomdl::StudioMdlToolchain,
    asset_id: &str,
    scene: &ParsedGlbScene,
    collision: &GlbCollisionValidationResult,
    surfaceprop: &str,
    all_opaque: bool,
) -> Result<(BTreeMap<String, Vec<u8>>, String), AssetError> {
    let seq = STAGE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_root = std::env::temp_dir().join(format!(
        "omni_glb_{}_{}_{seq}",
        std::process::id(),
        asset_id
    ));
    let _guard = TempDirGuard(tmp_root.clone());
    let stage_game = tmp_root.join("game");
    let stage_src = tmp_root.join("src");
    let out_dir = stage_game
        .join("models")
        .join(MPREFAB_MODEL_NAMESPACE)
        .join(asset_id);
    fs::create_dir_all(&stage_src)?;
    fs::create_dir_all(&out_dir)?;

    let gi = "\"GameInfo\"\n{\n\tgame\t\"Omni StudioMDL Staging\"\n\tFileSystem\n\t{\n\t\tSteamAppId\t17740\n\t\tSearchPaths\n\t\t{\n\t\t\tmod+mod_write+default_write_path\t|gameinfo_path|.\n\t\t\tgame+game_write\t|gameinfo_path|.\n\t\t}\n\t}\n}\n";
    fs::write(stage_game.join("gameinfo.txt"), gi)?;

    let ref_name = "visual.smd";
    let phys_name = (collision.solid_count > 0).then_some("collision.smd");
    fs::write(stage_src.join(ref_name), build_visual_smd(scene))?;
    if let Some(pn) = phys_name {
        let mat_slug = scene
            .visual_submeshes
            .first()
            .map(|s| s.material_slug.as_str())
            .unwrap_or("default");
        fs::write(stage_src.join(pn), build_collision_smd(collision, mat_slug))?;
    }
    let qc_path = stage_src.join(format!("{asset_id}.qc"));
    fs::write(
        &qc_path,
        build_qc(
            asset_id,
            ref_name,
            phys_name,
            surfaceprop,
            all_opaque,
            collision,
        ),
    )?;

    let run = run_studiomdl_with_flags(tc, &stage_game, &qc_path, collision.solid_count > 20)?;
    let mut out = BTreeMap::new();
    let stem = format!("models/{MPREFAB_MODEL_NAMESPACE}/{asset_id}/{asset_id}");
    for suf in COMPANION_SUFFIXES {
        let f = out_dir.join(format!("{asset_id}{suf}"));
        if f.is_file() {
            out.insert(format!("{stem}{suf}"), fs::read(f)?);
        }
    }
    Ok((out, run.combined_log()))
}

struct TempDirGuard(PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
