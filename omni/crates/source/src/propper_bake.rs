//! 1-Click Propper++ Brush -> `prop_static` compiler with real texture-dimension Valve220 UVs,
//! lightweight `VertexLitGeneric` wrappers (zero `.vtf` copies, zero self-shadowed bump),
//! isolated `studiomdl++` compile, and non-destructive `PropperSourceBackup` output (Paket 7.1b).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use glam::DVec3;
use omni_map::{
    Block, ExplicitHullMesh, GlbCollisionMode, GlbCollisionValidationResult, MAX_CONVEX_HULLS,
    PropperCollisionMode, block_has_displacement, build_propper_backup,
    compute_blockout_bounds_and_anchor_hu, derive_propper_asset_id, propper_model_path,
    propper_qc_modelname, validate_glb_collision,
};

use crate::bsp_autopak_scan::atomic_write_bytes;
use crate::glb_vmt::build_collision_smd;
use crate::hash_util::sha256_hex;
use crate::mdl::parse_mdl_header;
use crate::phy::parse_phy_bytes;
use crate::propper_vmt::{build_propper_visual, is_nonsolid_tool_brush};
use crate::studiomdl::{IsolatedQcCompile, compile_isolated_qc, discover_studiomdl};
use crate::vmt::MaterialLibrary;
use crate::vpk::AssetError;

const PROPPER_NS: &str = "omni_propper";

/// Input parameters for [`bake_brushes_to_prop_static`].
#[derive(Debug, Clone)]
pub struct PropperBakeRequest {
    pub prop_name: String,
    pub blocks: Vec<Block>,
    pub surfaceprop: String,
    pub collision_mode: PropperCollisionMode,
    pub asset_root: PathBuf,
    pub game_dir: Option<PathBuf>,
    pub explicit_studiomdl_dir: Option<PathBuf>,
}

/// Verified Propper++ compilation outcome and non-destructive backup metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct PropperBakeResult {
    pub prop_id: String,
    pub model_path: String,
    pub anchor_hu: [f64; 3],
    pub brush_count: usize,
    pub hull_count: usize,
    pub has_phy: bool,
    pub wrapper_vmt_count: usize,
    pub backup_path: PathBuf,
    pub source_sha256: String,
    pub bounds_min_hu: [f64; 3],
    pub bounds_max_hu: [f64; 3],
    pub studiomdl_log: String,
    pub duration_ms: u64,
}

/// Compile selected `omni_map::Block` brushes into a `$staticprop` `.mdl` (+ `.vvd`/`.dx90.vtx`/
/// optional `.phy`), emit `VertexLitGeneric` wrapper `.vmt`s referencing the original brush
/// `$basetexture`s, and write the non-destructive `PropperSourceBackup` JSON.
pub fn bake_brushes_to_prop_static(
    req: &PropperBakeRequest,
    materials: Option<&MaterialLibrary>,
) -> Result<PropperBakeResult, AssetError> {
    let t0 = Instant::now();
    if req.blocks.is_empty() {
        return Err(AssetError::InvalidFormat(
            "Propper++ bake requires at least one block".to_owned(),
        ));
    }
    if let Some(disp) = req.blocks.iter().find(|b| block_has_displacement(b)) {
        return Err(AssetError::InvalidFormat(format!(
            "block `{}` contains a displacement surface and cannot be baked into a flat Propper++ prop_static",
            disp.id
        )));
    }
    let block_refs: Vec<&Block> = req.blocks.iter().collect();
    let (bmin_hu, bmax_hu, anchor_hu) = compute_blockout_bounds_and_anchor_hu(&block_refs)
        .ok_or_else(|| {
            AssetError::InvalidFormat("selected blocks have degenerate bounds".to_owned())
        })?;

    let sp_raw = req.surfaceprop.trim().to_ascii_lowercase();
    let surfaceprop = if sp_raw.is_empty() {
        "concrete"
    } else {
        &sp_raw
    };

    // Build deterministic source hash from local block geometry + surfaceprop + collision mode.
    let source_sha256 =
        compute_blocks_sha256(&block_refs, anchor_hu, surfaceprop, req.collision_mode)?;
    let prop_id = derive_propper_asset_id(&req.prop_name, &source_sha256);
    let qc_modelname = propper_qc_modelname(&prop_id).map_err(AssetError::InvalidFormat)?;
    let model_path = propper_model_path(&prop_id).map_err(AssetError::InvalidFormat)?;

    let visual = build_propper_visual(&block_refs, anchor_hu, surfaceprop, materials)?;
    let collision = build_propper_collision(&block_refs, anchor_hu, &visual, req.collision_mode)?;
    let collision_smd = collision
        .as_ref()
        .map(|col| build_collision_smd(col, &visual.primary_slug));
    let expected_hulls = collision.as_ref().map_or(0, |c| c.solid_count);

    let qc_text = build_propper_qc(
        &qc_modelname,
        &prop_id,
        surfaceprop,
        visual.all_opaque,
        collision.is_some(),
    );
    let tc = discover_studiomdl(
        req.game_dir.as_deref(),
        req.explicit_studiomdl_dir.as_deref(),
    )
    .ok_or_else(|| {
        AssetError::NotFound(
            "studiomdl++ / studiomdl not found (install in ~/.local/share/omni/tools++)".to_owned(),
        )
    })?;
    let out_rel_stem = format!("{PROPPER_NS}/{prop_id}/{prop_id}");
    let (compiled, studiomdl_log) = compile_isolated_qc(
        &tc,
        &IsolatedQcCompile {
            tag: &format!("propper_{prop_id}"),
            out_rel_stem: &out_rel_stem,
            file_stem: &prop_id,
            qc_text: &qc_text,
            visual_smd: &visual.smd_text,
            collision_smd: collision_smd.as_deref(),
            full_collide: expected_hulls > 20,
        },
    )?;

    let model_stem = model_path.strip_suffix(".mdl").unwrap_or(&model_path);
    let mdl_bytes = compiled.get(&format!("{model_stem}.mdl")).ok_or_else(|| {
        AssetError::InvalidFormat(format!("studiomdl did not emit `{model_stem}.mdl`"))
    })?;
    let hdr = parse_mdl_header(mdl_bytes)?;
    if !hdr.is_static_prop {
        return Err(AssetError::InvalidFormat(
            "compiled Propper++ .mdl lacks $staticprop flag (0x10)".to_owned(),
        ));
    }
    for suf in [".vvd", ".dx90.vtx"] {
        if !compiled.contains_key(&format!("{model_stem}{suf}")) {
            return Err(AssetError::InvalidFormat(format!(
                "studiomdl did not emit `{model_stem}{suf}`"
            )));
        }
    }
    let (hull_count, has_phy) = if expected_hulls > 0 {
        let phy_bytes = compiled.get(&format!("{model_stem}.phy")).ok_or_else(|| {
            AssetError::InvalidFormat(format!("studiomdl did not emit `{model_stem}.phy`"))
        })?;
        let parsed = parse_phy_bytes(phy_bytes)
            .map_err(|e| AssetError::InvalidFormat(format!("invalid compiled .phy: {e}")))?
            .ok_or_else(|| {
                AssetError::InvalidFormat("compiled .phy contains zero solids".to_owned())
            })?;
        if parsed.hulls.len() != expected_hulls {
            return Err(AssetError::InvalidFormat(format!(
                "Propper++ .phy hull count mismatch: expected {expected_hulls}, got {}",
                parsed.hulls.len()
            )));
        }
        (parsed.hulls.len(), true)
    } else {
        (0, false)
    };

    // Atomically write compiled binaries (never copy stock .vtf files).
    for (rel, payload) in &compiled {
        if !has_phy && rel.ends_with(".phy") {
            continue;
        }
        let target = req.asset_root.join(rel);
        write_atomic_mkdir(&target, payload)?;
    }

    // Atomically write lightweight VertexLitGeneric wrapper VMTs.
    let vmt_dir = req
        .asset_root
        .join("materials")
        .join("models")
        .join(PROPPER_NS)
        .join(&prop_id);
    for mat in &visual.materials {
        write_atomic_mkdir(
            &vmt_dir.join(format!("{}.vmt", mat.slug)),
            mat.vmt_text.as_bytes(),
        )?;
    }

    // Write non-destructive PropperSourceBackup JSON next to asset_root (<asset_root>/../propper/).
    let backup = build_propper_backup(
        &prop_id,
        &model_path,
        surfaceprop,
        req.collision_mode,
        &block_refs,
    )
    .map_err(AssetError::InvalidFormat)?;
    let backup_path = propper_backup_path(&req.asset_root, &prop_id);
    let backup_json = serde_json::to_vec_pretty(&backup)
        .map_err(|e| AssetError::InvalidFormat(format!("backup JSON serialize failed: {e}")))?;
    write_atomic_mkdir(&backup_path, &[backup_json, b"\n".to_vec()].concat())?;

    Ok(PropperBakeResult {
        prop_id,
        model_path,
        anchor_hu,
        brush_count: req.blocks.len(),
        hull_count,
        has_phy,
        wrapper_vmt_count: visual.materials.len(),
        backup_path,
        source_sha256,
        bounds_min_hu: bmin_hu,
        bounds_max_hu: bmax_hu,
        studiomdl_log,
        duration_ms: t0.elapsed().as_millis() as u64,
    })
}

fn build_propper_collision(
    blocks: &[&Block],
    anchor_hu: [f64; 3],
    visual: &crate::propper_vmt::PropperVisualBuild,
    mode: PropperCollisionMode,
) -> Result<Option<GlbCollisionValidationResult>, AssetError> {
    match mode {
        PropperCollisionMode::Nonsolid => Ok(None),
        PropperCollisionMode::AutoConvex => {
            let res = validate_glb_collision(
                &visual.visual_vertices_hu,
                &visual.visual_triangles,
                &[],
                GlbCollisionMode::AutoConvex,
            )
            .map_err(|e| AssetError::InvalidFormat(format!("AutoConvex collision failed: {e}")))?;
            Ok(Some(res))
        }
        PropperCollisionMode::PerBrushConvexHulls => {
            let solid_blocks: Vec<&Block> = blocks
                .iter()
                .copied()
                .filter(|b| !is_nonsolid_tool_brush(b))
                .collect();
            if solid_blocks.is_empty() {
                return Ok(None);
            }
            if solid_blocks.len() > MAX_CONVEX_HULLS {
                return Err(AssetError::InvalidFormat(format!(
                    "Propper++ PerBrushConvexHulls received {} solid brushes, exceeding Source VPhysics' {MAX_CONVEX_HULLS}-hull limit; switch to AutoConvex or split into <= {MAX_CONVEX_HULLS} brushes per prop",
                    solid_blocks.len()
                )));
            }
            let mut hulls = Vec::with_capacity(solid_blocks.len());
            for blk in solid_blocks {
                hulls.push(block_to_explicit_hull(blk, anchor_hu)?);
            }
            let res = validate_glb_collision(&[], &[], &hulls, GlbCollisionMode::ExplicitHulls)
                .map_err(|e| {
                    AssetError::InvalidFormat(format!("PerBrushConvexHulls validation failed: {e}"))
                })?;
            Ok(Some(res))
        }
    }
}

fn block_to_explicit_hull(
    blk: &Block,
    anchor_hu: [f64; 3],
) -> Result<ExplicitHullMesh, AssetError> {
    let rec = blk
        .reconstruct()
        .map_err(|e| AssetError::InvalidFormat(format!("block `{}` invalid: {e}", blk.id)))?;
    let mut map: BTreeMap<[i64; 3], u32> = BTreeMap::new();
    let mut verts: Vec<[f64; 3]> = Vec::new();
    let mut tris: Vec<[u32; 3]> = Vec::new();
    let anchor = DVec3::from_array(anchor_hu);
    for rf in &rec.faces {
        if rf.vertices.len() < 3 {
            continue;
        }
        let ring: Vec<u32> = rf
            .vertices
            .iter()
            .map(|pt| {
                let rel = *pt - anchor;
                let key = [
                    (rel.x * 1e3).round() as i64,
                    (rel.y * 1e3).round() as i64,
                    (rel.z * 1e3).round() as i64,
                ];
                *map.entry(key).or_insert_with(|| {
                    let id = verts.len() as u32;
                    verts.push([rel.x, rel.y, rel.z]);
                    id
                })
            })
            .collect();
        for k in 1..ring.len() - 1 {
            let (a, b, c) = (ring[0], ring[k], ring[k + 1]);
            if a != b && b != c && c != a {
                tris.push([a, b, c]);
            }
        }
    }
    Ok(ExplicitHullMesh {
        node_name: blk.id.clone(),
        vertices_hu: verts,
        triangles: tris,
    })
}

fn build_propper_qc(
    qc_modelname: &str,
    prop_id: &str,
    surfaceprop: &str,
    all_opaque: bool,
    has_collision: bool,
) -> String {
    let mut lines = vec![
        format!("$modelname \"{qc_modelname}\""),
        "$origin 0 0 0 -90".to_owned(),
        "$staticprop".to_owned(),
        format!("$surfaceprop \"{surfaceprop}\""),
    ];
    if all_opaque {
        lines.push("$opaque".to_owned());
    }
    lines.push(format!("$cdmaterials \"models/{PROPPER_NS}/{prop_id}/\""));
    lines.push("$body \"studio\" \"visual.smd\"".to_owned());
    lines.push("$sequence \"idle\" \"visual.smd\" fps 1".to_owned());
    if has_collision {
        lines.push("$collisionmodel \"collision.smd\"".to_owned());
        lines.push("{".to_owned());
        lines.push("    $concave".to_owned());
        lines.push(format!("    $maxconvexpieces {MAX_CONVEX_HULLS}"));
        lines.push("    $automass".to_owned());
        lines.push("}".to_owned());
    }
    lines.push(String::new());
    lines.join("\n")
}

fn compute_blocks_sha256(
    blocks: &[&Block],
    anchor_hu: [f64; 3],
    surfaceprop: &str,
    mode: PropperCollisionMode,
) -> Result<String, AssetError> {
    let neg = -DVec3::from_array(anchor_hu);
    let local_blocks: Vec<Block> = blocks
        .iter()
        .map(|b| {
            let mut c = (*b).clone();
            c.clear_vmf_ids();
            c.translate(neg);
            c
        })
        .collect();
    let payload = serde_json::json!({
        "recipe": 1,
        "surfaceprop": surfaceprop,
        "collision_mode": mode,
        "blocks_local": local_blocks,
    });
    let bytes =
        serde_json::to_vec(&payload).map_err(|e| AssetError::InvalidFormat(e.to_string()))?;
    Ok(sha256_hex(&bytes))
}

fn propper_backup_path(asset_root: &Path, prop_id: &str) -> PathBuf {
    asset_root
        .parent()
        .unwrap_or(asset_root)
        .join("propper")
        .join(format!("{prop_id}.blocks.json"))
}

fn write_atomic_mkdir(target: &Path, bytes: &[u8]) -> Result<(), AssetError> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    atomic_write_bytes(target, bytes)
}
