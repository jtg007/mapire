//! Pure-Rust Source BSP -> VMF decompiler (Phase 7, Paket 7.3).
//!
//! Converts compiled Source BSP files (v19/20/21) back into editable Hammer `.vmf` / `omni_map::Map`
//! scenes, reconstructing world & brush-entity solids, `func_detail`, exact 6-sided Displacements,
//! `prop_static`, `env_cubemap`, `info_overlay`, un-patched cubemap materials, and safe custom
//! pakfile assets.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use glam::DVec3;
use omni_map::{Block, Entity, IoConnection, Map};
use serde::{Deserialize, Serialize};

use crate::bsp_decompile_disp::build_displacement_block;
use crate::bsp_decompile_emit::{
    alloc_entity_id, emit_cubemaps, emit_overlays, emit_static_props, extract_pakfile_assets,
};
use crate::bsp_decompile_geom::{
    FaceSpatialIndex, ReconstructedBrush, build_block_from_brush, group_touching_brushes,
    is_worldspawn_detail_brush, reconstruct_brush,
};
use crate::bsp_decompile_lumps::{collect_bmodel_brush_indices, parse_bsp_lumps};
use crate::bsp_decompile_pak::BspMaterialResolver;
use crate::bsp_decompile_sight::{is_portal_brush, restore_sight_blockers};
use crate::goldsource_level::is_goldsource;
use crate::vmf::{VmfError, write_vmf};
use crate::vpk::AssetError;

/// Objects the compiler adds on its own. It adds them again, and the game does not know them all.
const MADE_BY_COMPILER: &[&str] = &["info_ladder", "info_overlay_accessor"];
const WORLDSPAWN_STRIP_KEYS: &[&str] = &["world_mins", "world_maxs"];

/// Configuration toggles for Source BSP -> VMF decompilation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BspDecompileOptions {
    pub fix_cubemap_textures: bool,
    pub restore_tool_materials: bool,
    pub separate_func_detail: bool,
    pub merge_touching_func_detail: bool,
    pub include_displacements: bool,
    pub include_static_props: bool,
    pub include_overlays: bool,
    pub include_cubemaps: bool,
    pub extract_pakfile_assets: bool,
}

impl Default for BspDecompileOptions {
    fn default() -> Self {
        Self {
            fix_cubemap_textures: true,
            restore_tool_materials: true,
            separate_func_detail: true,
            merge_touching_func_detail: true,
            include_displacements: true,
            include_static_props: true,
            include_overlays: true,
            include_cubemaps: true,
            extract_pakfile_assets: true,
        }
    }
}

/// Summary counts emitted by [`decompile_bsp_to_map`] / [`decompile_bsp_to_vmf`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BspDecompileStats {
    pub bsp_version: i32,
    pub map_revision: i32,
    pub world_brushes: usize,
    pub detail_brushes: usize,
    pub detail_entities: usize,
    pub entity_brushes: usize,
    pub displacements: usize,
    pub entities: usize,
    pub static_props: usize,
    pub overlays: usize,
    pub cubemaps: usize,
    pub cubemap_materials_fixed: usize,
    pub tool_materials_restored: usize,
    pub pakfile_assets_extracted: usize,
    pub elapsed_ms: f64,
}

/// What a compiled map remembers about the picture of a material, even if the file is gone.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BspMaterialLook {
    /// Average color, linear.
    pub color: [f32; 3],
    pub size: [u32; 2],
}

/// Outcome of writing a decompiled `.vmf` (plus optional extracted custom pakfile assets).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BspDecompileResult {
    pub source_bsp_path: PathBuf,
    pub output_vmf_path: PathBuf,
    pub stats: BspDecompileStats,
    pub warnings: Vec<String>,
    pub extracted_assets_dir: Option<PathBuf>,
    /// By name in small letters.
    pub material_looks: BTreeMap<String, BspMaterialLook>,
}

/// Return the canonical deterministic `<map>_decompiled.vmf` path for `bsp_path`.
pub fn default_decompiled_vmf_path(bsp_path: &Path, target_dir: Option<&Path>) -> PathBuf {
    let stem = bsp_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("map");
    let out_dir = target_dir
        .or_else(|| bsp_path.parent())
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    out_dir.join(format!("{stem}_decompiled.vmf"))
}

pub(crate) struct DecompileOutput {
    pub map: Map,
    pub stats: BspDecompileStats,
    pub warnings: Vec<String>,
    pub pakfile: BTreeMap<String, Vec<u8>>,
    pub resolver: BspMaterialResolver,
    pub material_looks: BTreeMap<String, BspMaterialLook>,
}

/// Decompile a compiled `.bsp` file into an in-memory [`Map`], stats, and warnings.
pub fn decompile_bsp_to_map(
    bsp_path: &Path,
    opts: &BspDecompileOptions,
) -> Result<(Map, BspDecompileStats, Vec<String>), AssetError> {
    let t0 = Instant::now();
    let mut out = decompile_bsp_inner(bsp_path, opts)?;
    out.stats.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((out.map, out.stats, out.warnings))
}

/// Decompile a compiled `.bsp` into an atomic UTF-8 `.vmf` file without modifying the `.bsp`.
pub fn decompile_bsp_to_vmf(
    bsp_path: &Path,
    out_vmf_path: &Path,
    opts: &BspDecompileOptions,
) -> Result<BspDecompileResult, AssetError> {
    let t0 = Instant::now();
    if let (Ok(src_c), Ok(dst_c)) = (fs::canonicalize(bsp_path), fs::canonicalize(out_vmf_path))
        && src_c == dst_c
    {
        return Err(AssetError::InvalidFormat(
            "output VMF path must not overwrite source BSP".to_owned(),
        ));
    }
    let mut out = decompile_bsp_inner(bsp_path, opts)?;
    write_vmf(&out.map, out_vmf_path).map_err(vmf_err_to_asset)?;

    let mut extracted_assets_dir = None;
    if opts.extract_pakfile_assets && !out.pakfile.is_empty() {
        let out_dir = out_vmf_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let assets_root = out_dir.join(".omni_assets").join("game");
        let count = extract_pakfile_assets(&out.pakfile, &out.resolver, &assets_root)?;
        out.stats.pakfile_assets_extracted = count;
        if count > 0 {
            extracted_assets_dir = Some(assets_root);
        }
    }
    out.stats.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(BspDecompileResult {
        source_bsp_path: bsp_path.to_path_buf(),
        output_vmf_path: out_vmf_path.to_path_buf(),
        stats: out.stats,
        warnings: out.warnings,
        extracted_assets_dir,
        material_looks: out.material_looks,
    })
}

fn decompile_bsp_inner(
    bsp_path: &Path,
    opts: &BspDecompileOptions,
) -> Result<DecompileOutput, AssetError> {
    let bytes = fs::read(bsp_path)?;
    if is_goldsource(&bytes) {
        return crate::goldsource::restore(bsp_path, &bytes);
    }
    if crate::room_restore::is_room_map(&bytes) {
        return crate::room_restore::restore(bsp_path, &bytes);
    }
    let lumps = parse_bsp_lumps(&bytes)?;
    let mut warnings = lumps.warnings.clone();
    let mut mat_resolver = BspMaterialResolver::new(&lumps.pakfile, opts.fix_cubemap_textures);
    let face_index = FaceSpatialIndex::build(&lumps);

    let mut map = Map::new();
    map.vmf_extra.world_id = Some(1);
    map.world_properties
        .insert("classname".to_owned(), "worldspawn".to_owned());
    map.world_properties
        .insert("mapversion".to_owned(), lumps.map_revision.to_string());
    if let Some(ws) = lumps
        .entities
        .iter()
        .find(|e| entity_class(e) == "worldspawn")
    {
        for (k, v) in ws {
            let kl = k.to_ascii_lowercase();
            if kl != "classname"
                && kl != "hammerid"
                && !WORLDSPAWN_STRIP_KEYS.contains(&kl.as_str())
            {
                map.world_properties.insert(k.clone(), v.clone());
            }
        }
    }

    let marked = |key: &str| {
        let mut world = map.world_properties.iter();
        world.any(|(k, v)| k.eq_ignore_ascii_case(key) && v.trim() != "0")
    };
    if marked("no_decomp") || marked("mapdecompile_protect") {
        warnings
            .push("The author asks not to restore this map; ask them before you use it.".into());
    }

    let ws_brush_idxs = lumps
        .models
        .first()
        .map(|m| collect_bmodel_brush_indices(&lumps, m.headnode))
        .unwrap_or_default();
    let (mut next_side_id, mut next_ent_id) = (1u64, 2u64);
    let mut face_to_side_id: BTreeMap<usize, u64> = BTreeMap::new();
    let mut stats = BspDecompileStats {
        bsp_version: lumps.version,
        map_revision: lumps.map_revision,
        ..BspDecompileStats::default()
    };
    let mut skipped_brushes = 0usize;
    let mut detail_recs: Vec<ReconstructedBrush> = Vec::new();
    let mut portal_recs: Vec<ReconstructedBrush> = Vec::new();

    for bi in ws_brush_idxs {
        let Some(rec) = reconstruct_brush(&lumps, bi, DVec3::ZERO) else {
            skipped_brushes += 1;
            continue;
        };
        if is_portal_brush(rec.contents) {
            portal_recs.push(rec);
            continue;
        }
        let prelim: Vec<String> = rec
            .faces
            .iter()
            .map(|f| mat_resolver.resolve(lumps.texinfo_material(f.texinfo)))
            .collect();
        if opts.separate_func_detail && is_worldspawn_detail_brush(rec.contents, &prelim) {
            detail_recs.push(rec);
            continue;
        }
        let (block, restored) = build_block_from_brush(
            format!("w_{}", stats.world_brushes + 1),
            &rec,
            "worldspawn",
            DVec3::ZERO,
            &lumps,
            &mut mat_resolver,
            &face_index,
            &mut next_side_id,
            &mut face_to_side_id,
            opts.restore_tool_materials,
        );
        stats.tool_materials_restored += usize::from(restored);
        map.blocks.push(block);
        stats.world_brushes += 1;
    }

    if !detail_recs.is_empty() {
        let groups = if opts.merge_touching_func_detail {
            group_touching_brushes(&detail_recs, 1.0)
        } else {
            (0..detail_recs.len()).map(|i| vec![i]).collect()
        };
        for grp in groups {
            let eid = alloc_entity_id(&mut next_ent_id);
            let mut ent = Entity::point(format!("fd_{eid}"), "func_detail");
            ent.vmf_entity_id = Some(eid);
            for ri in grp {
                let (block, restored) = build_block_from_brush(
                    format!("d_{}", stats.detail_brushes + 1),
                    &detail_recs[ri],
                    "func_detail",
                    DVec3::ZERO,
                    &lumps,
                    &mut mat_resolver,
                    &face_index,
                    &mut next_side_id,
                    &mut face_to_side_id,
                    opts.restore_tool_materials,
                );
                stats.tool_materials_restored += usize::from(restored);
                ent.blocks.push(block);
                stats.detail_brushes += 1;
            }
            map.entities.push(ent);
            stats.detail_entities += 1;
        }
    }

    if opts.include_displacements {
        let mut skipped_disps = 0usize;
        for (di, disp) in lumps.dispinfos.iter().copied().enumerate() {
            let Some(face) = lumps.faces.get(disp.map_face) else {
                skipped_disps += 1;
                continue;
            };
            if let Some((block, top_sid)) = build_displacement_block(
                format!("disp_{di}"),
                disp,
                face,
                &lumps,
                &mut mat_resolver,
                &mut next_side_id,
            ) {
                face_to_side_id.insert(disp.map_face, top_sid);
                map.blocks.push(block);
                stats.displacements += 1;
            } else {
                skipped_disps += 1;
            }
        }
        if skipped_disps > 0 {
            warnings.push(format!(
                "Skipped {skipped_disps} invalid/non-quad BSP displacement(s)."
            ));
        }
    }

    for raw_ent in &lumps.entities {
        let cls = entity_class(raw_ent);
        if cls.is_empty() || cls == "worldspawn" || MADE_BY_COMPILER.contains(&cls.as_str()) {
            continue;
        }
        let model_idx = find_prop_ci(raw_ent, "model")
            .and_then(|v| v.strip_prefix('*'))
            .and_then(|s| s.parse::<usize>().ok());
        let has_bmodel = model_idx.is_some_and(|i| i > 0 && i < lumps.models.len());
        let eid = alloc_entity_id(&mut next_ent_id);
        let mut ent = Entity::point(format!("e_{eid}"), entity_raw_class(raw_ent));
        ent.vmf_entity_id = Some(eid);
        for (k, v) in raw_ent {
            let kl = k.to_ascii_lowercase();
            if kl == "classname" || kl == "hammerid" || (has_bmodel && kl == "model") {
                continue;
            }
            if is_io_connection_kv(k, v)
                && let Some(conn) = IoConnection::parse_vmf_value(k.clone(), v)
            {
                ent.connections.push(conn);
                continue;
            }
            ent.properties.insert(k.clone(), v.clone());
        }
        if let Some(mi) = model_idx.filter(|&i| i > 0 && i < lumps.models.len()) {
            let bm = lumps.models[mi];
            let offset = ent.origin().unwrap_or(DVec3::ZERO) + bm.origin;
            for bi in collect_bmodel_brush_indices(&lumps, bm.headnode) {
                let Some(rec) = reconstruct_brush(&lumps, bi, offset) else {
                    skipped_brushes += 1;
                    continue;
                };
                let (block, restored) = build_block_from_brush(
                    format!("eb_{}", stats.entity_brushes + 1),
                    &rec,
                    &cls,
                    offset,
                    &lumps,
                    &mut mat_resolver,
                    &face_index,
                    &mut next_side_id,
                    &mut face_to_side_id,
                    opts.restore_tool_materials,
                );
                stats.tool_materials_restored += usize::from(restored);
                ent.blocks.push(block);
                stats.entity_brushes += 1;
            }
        }
        map.entities.push(ent);
    }

    let portal_blocks = portal_recs
        .iter()
        .enumerate()
        .map(|(i, rec)| {
            build_block_from_brush(
                format!("p_{}", i + 1),
                rec,
                "func_areaportal",
                DVec3::ZERO,
                &lumps,
                &mut mat_resolver,
                &face_index,
                &mut next_side_id,
                &mut face_to_side_id,
                opts.restore_tool_materials,
            )
            .0
        })
        .collect();
    restore_sight_blockers(
        &mut map,
        &lumps,
        portal_blocks,
        &mut next_side_id,
        &mut warnings,
    );

    if opts.include_static_props {
        stats.static_props = emit_static_props(&mut map, &lumps, &mut next_ent_id);
    }
    if opts.include_overlays {
        stats.overlays = emit_overlays(
            &mut map,
            &lumps,
            &mut mat_resolver,
            &face_to_side_id,
            &mut next_ent_id,
        );
    }
    if opts.include_cubemaps {
        stats.cubemaps = emit_cubemaps(&mut map, &lumps, &mut next_ent_id);
    }
    let mut material_looks = BTreeMap::new();
    for data in &lumps.texdata {
        let name = usize::try_from(data.string_table_id).ok();
        let name = name.and_then(|id| lumps.texdata_strings.get(id));
        if let Some(name) = name {
            let name = mat_resolver.resolve(Some(name)).to_ascii_lowercase();
            material_looks.entry(name).or_insert(data.look);
        }
    }

    // One broken block would keep the whole map from opening.
    let mut keep_whole = |blocks: &mut Vec<Block>| {
        let before = blocks.len();
        blocks.retain(|block| block.reconstruct().is_ok());
        skipped_brushes += before - blocks.len();
    };
    keep_whole(&mut map.blocks);
    map.entities.retain_mut(|ent| {
        let had_blocks = !ent.blocks.is_empty();
        keep_whole(&mut ent.blocks);
        !had_blocks || !ent.blocks.is_empty()
    });
    if skipped_brushes > 0 {
        warnings.push(format!(
            "Skipped {skipped_brushes} degenerate BSP brush(es)."
        ));
    }

    stats.entities = map.entities.len();
    stats.cubemap_materials_fixed = mat_resolver.fixed_count;
    Ok(DecompileOutput {
        material_looks,
        map,
        stats,
        warnings,
        pakfile: lumps.pakfile,
        resolver: mat_resolver,
    })
}

fn entity_raw_class(ent: &[(String, String)]) -> &str {
    find_prop_ci(ent, "classname").unwrap_or("info_null")
}

fn entity_class(ent: &[(String, String)]) -> String {
    entity_raw_class(ent).trim().to_ascii_lowercase()
}

fn find_prop_ci<'a>(ent: &'a [(String, String)], key: &str) -> Option<&'a str> {
    ent.iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.as_str())
}

fn is_io_connection_kv(key: &str, val: &str) -> bool {
    val.matches('\x1b').count() >= 4
        || (key.len() > 2
            && key.get(..2).is_some_and(|p| p.eq_ignore_ascii_case("on"))
            && val.matches(',').count() >= 4)
}

fn vmf_err_to_asset(err: VmfError) -> AssetError {
    match err {
        VmfError::Io(e) => AssetError::Io(e),
        other => AssetError::InvalidFormat(other.to_string()),
    }
}
