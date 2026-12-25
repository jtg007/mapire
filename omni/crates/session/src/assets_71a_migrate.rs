//! Migrates referenced staged custom `.mprefab` models and `omni_pbr/*` brush textures into
//! `<target_dir>/.omni_assets/game` during `Session::save_as` (Important #4).

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use omni_map::{
    Map, PROPPER_ID_KEY, PROPPER_MODEL_ROOT_POSIX, SCALE_SOURCE_MODEL_KEY, SCALED_MODEL_ROOT_POSIX,
    validate_mprefab_asset_id,
};
use omni_source::{extract_vmt_asset_refs, parse_mdl_header};

use crate::assets_71a_ops::custom_asset_fallback_root;
use crate::atomic::{atomic_write_bytes, canonicalize_for_compare};
use crate::bake_71b_ops::propper_backup_dir_for_staging;
use crate::error::SessionError;

const MODEL_COMPANION_SUFFIXES: &[&str] =
    &[".mdl", ".vvd", ".dx90.vtx", ".dx80.vtx", ".sw.vtx", ".phy"];
const PROPPER_MAT_ROOT_POSIX: &str = "materials/models/omni_propper";

/// Copies referenced `.mdl` custom models (+ companions + referenced VMT/VTF material trees),
/// referenced `omni_pbr/*` brush materials, Propper++ (`models/omni_propper/*`,
/// `materials/models/omni_propper/*`, `../propper/<prop_id>.blocks.json`), and True-Scale
/// (`models/mapire_scaled/*`) assets from `prev_project_dir/.omni_assets/game` or the temp
/// fallback staging root into `target_dir/.omni_assets/game`.
pub(crate) fn migrate_custom_assets_on_save_as(
    map: &Map,
    prev_project_dir: Option<&Path>,
    target_dir: &Path,
) -> Result<usize, SessionError> {
    let dst_root = target_dir.join(".omni_assets").join("game");
    let dst_canon = canonicalize_for_compare(&dst_root);

    let mut sources: Vec<PathBuf> = Vec::new();
    if let Some(prev) = prev_project_dir {
        let prev_assets = prev.join(".omni_assets").join("game");
        if prev_assets.is_dir() && canonicalize_for_compare(&prev_assets) != dst_canon {
            sources.push(prev_assets);
        }
    }
    let fb = custom_asset_fallback_root();
    if fb.is_dir() && canonicalize_for_compare(&fb) != dst_canon {
        sources.push(fb);
    }
    if sources.is_empty() {
        return Ok(0);
    }

    let model_refs = collect_referenced_models(map);
    let pbr_refs = collect_referenced_pbr_materials(map);
    let propper_ids = collect_propper_ids(map);
    let has_baked_trees = sources.iter().any(|s| {
        s.join(PROPPER_MODEL_ROOT_POSIX).is_dir()
            || s.join(PROPPER_MAT_ROOT_POSIX).is_dir()
            || s.join(SCALED_MODEL_ROOT_POSIX).is_dir()
    });
    if model_refs.is_empty() && pbr_refs.is_empty() && propper_ids.is_empty() && !has_baked_trees {
        return Ok(0);
    }

    let mut copied_rel = BTreeSet::new();
    let dst_propper_dir = propper_backup_dir_for_staging(&dst_root);
    for src_root in &sources {
        for model_rel in &model_refs {
            copy_model_and_materials(src_root, &dst_root, model_rel, &mut copied_rel)?;
        }
        for mat_rel in &pbr_refs {
            copy_brush_material_files(src_root, &dst_root, mat_rel, &mut copied_rel)?;
        }
        // Migrate Propper++ models/wrappers and True-Scale compiled model binaries.
        copy_tree_with_suffixes(
            src_root,
            &dst_root,
            PROPPER_MODEL_ROOT_POSIX,
            MODEL_COMPANION_SUFFIXES,
            &mut copied_rel,
        )?;
        copy_dir_recursive_if_exists(src_root, &dst_root, PROPPER_MAT_ROOT_POSIX, &mut copied_rel)?;
        copy_tree_with_suffixes(
            src_root,
            &dst_root,
            SCALED_MODEL_ROOT_POSIX,
            MODEL_COMPANION_SUFFIXES,
            &mut copied_rel,
        )?;
        // Migrate non-destructive `../propper/<prop_id>.blocks.json` backups for map entities.
        let src_propper_dir = propper_backup_dir_for_staging(src_root);
        for prop_id in &propper_ids {
            let filename = format!("{prop_id}.blocks.json");
            let marker = format!("../propper/{filename}");
            if copied_rel.contains(&marker) {
                continue;
            }
            let src = src_propper_dir.join(&filename);
            if !src.is_file() {
                continue;
            }
            let data = fs::read(&src).map_err(|e| {
                SessionError::io(
                    format!("read Propper++ backup `{}` for save_as", src.display()),
                    e,
                )
            })?;
            let dst = dst_propper_dir.join(&filename);
            let identical = fs::read(&dst).is_ok_and(|existing| existing == data);
            if !identical {
                atomic_write_bytes(&dst, &data)?;
            }
            copied_rel.insert(marker);
        }
    }
    Ok(copied_rel.len())
}

/// Folder of an imported `.vmf` that brings its own `materials/` or `models/`.
///
/// A game folder is left out: its files are available anyway and do not belong into the project.
pub(crate) fn vmf_companion_root(vmf: &Path) -> Option<PathBuf> {
    let dir = vmf.parent()?;
    let has_dir = |name: &str| find_any_case(dir, name).into_iter().any(|p| p.is_dir());
    let has_file = |name: &str| find_any_case(dir, name).into_iter().any(|p| p.is_file());
    let brings_assets = has_dir("materials") || has_dir("models");
    (brings_assets && !has_file("gameinfo.txt")).then(|| dir.to_path_buf())
}

/// Copies the materials, models and skies that `map` uses from the folder of an imported `.vmf`
/// into the new project, so the project stays complete when it is moved or shared.
pub(crate) fn copy_vmf_companions(
    map: &Map,
    vmf: &Path,
    target_dir: &Path,
) -> Result<usize, SessionError> {
    let Some(src_root) = vmf_companion_root(vmf) else {
        return Ok(0);
    };
    let dst_root = target_dir.join(".omni_assets").join("game");
    let mut copied_rel = BTreeSet::new();
    for model in collect_referenced_models(map) {
        copy_model_and_materials(&src_root, &dst_root, &model, &mut copied_rel)?;
    }
    for mat in collect_all_materials(map) {
        copy_brush_material_files(&src_root, &dst_root, &mat, &mut copied_rel)?;
    }
    Ok(copied_rel.len())
}

/// Every material `map` names: faces, overlays, decals, grass sprites and the six sky sides.
fn collect_all_materials(map: &Map) -> BTreeSet<String> {
    let mut raw: Vec<String> = Vec::new();
    let entity_blocks = map.entities.iter().flat_map(|e| &e.blocks);
    for face in map
        .blocks
        .iter()
        .chain(entity_blocks)
        .flat_map(|b| &b.faces)
    {
        raw.push(face.material.clone());
    }
    let entity_props = map.entities.iter().flat_map(|e| &e.properties);
    for (key, value) in map.world_properties.iter().chain(entity_props) {
        match key.to_ascii_lowercase().as_str() {
            "material" | "texture" | "detailmaterial" => raw.push(value.clone()),
            "skyname" => raw
                .extend(["rt", "lf", "ft", "bk", "up", "dn"].map(|s| format!("skybox/{value}{s}"))),
            _ => {}
        }
    }
    raw.iter()
        .map(|m| normalize_rel(m).trim_end_matches(".vmt").to_owned())
        .filter(|m| is_safe_rel(m))
        .collect()
}

fn collect_referenced_models(map: &Map) -> BTreeSet<String> {
    let mut models = BTreeSet::new();
    for ent in &map.entities {
        for key in ["model", SCALE_SOURCE_MODEL_KEY] {
            let Some(raw) = ent
                .properties
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| v.as_str())
            else {
                continue;
            };
            let norm = normalize_rel(raw);
            if norm.ends_with(".mdl") && is_safe_rel(&norm) {
                models.insert(norm);
            }
        }
    }
    models
}

fn collect_propper_ids(map: &Map) -> BTreeSet<String> {
    let mut ids = BTreeSet::new();
    for ent in &map.entities {
        let Some(raw) = ent
            .properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(PROPPER_ID_KEY))
            .map(|(_, v)| v.as_str())
        else {
            continue;
        };
        if let Ok(clean) = validate_mprefab_asset_id(raw) {
            ids.insert(clean);
        }
    }
    ids
}

fn collect_referenced_pbr_materials(map: &Map) -> BTreeSet<String> {
    let mut mats = BTreeSet::new();
    let mut visit_block = |blk: &omni_map::Block| {
        for face in &blk.faces {
            let norm = normalize_rel(&face.material);
            let mat = norm.strip_suffix(".vmt").unwrap_or(&norm);
            if mat.starts_with("omni_pbr/") && is_safe_rel(mat) {
                mats.insert(mat.to_owned());
            }
        }
    };
    for blk in &map.blocks {
        visit_block(blk);
    }
    for ent in &map.entities {
        for blk in &ent.blocks {
            visit_block(blk);
        }
    }
    mats
}

fn copy_model_and_materials(
    src_root: &Path,
    dst_root: &Path,
    model_rel: &str,
    copied_rel: &mut BTreeSet<String>,
) -> Result<(), SessionError> {
    let Some(stem) = model_rel.strip_suffix(".mdl") else {
        return Ok(());
    };
    let Some(mdl_src) = find_file(src_root, model_rel) else {
        return Ok(());
    };
    for suf in MODEL_COMPANION_SUFFIXES {
        let rel = format!("{stem}{suf}");
        copy_single_if_exists(src_root, dst_root, &rel, copied_rel)?;
    }

    if let Ok(bytes) = fs::read(&mdl_src)
        && let Ok(hdr) = parse_mdl_header(&bytes)
    {
        for cd in &hdr.cdmaterials {
            let clean_cd = normalize_rel(cd);
            let clean_cd = clean_cd.trim_matches('/');
            if !clean_cd.is_empty() && is_safe_rel(clean_cd) {
                let mat_dir_rel = format!("materials/{clean_cd}");
                copy_dir_recursive_if_exists(src_root, dst_root, &mat_dir_rel, copied_rel)?;
            }
        }
    }
    Ok(())
}

fn copy_brush_material_files(
    src_root: &Path,
    dst_root: &Path,
    mat_rel: &str,
    copied_rel: &mut BTreeSet<String>,
) -> Result<(), SessionError> {
    let vmt_rel = format!("materials/{mat_rel}.vmt");
    let Some(vmt_src) = find_file(src_root, &vmt_rel) else {
        return Ok(());
    };
    copy_single_if_exists(src_root, dst_root, &vmt_rel, copied_rel)?;

    if let Ok(vmt) = fs::read(&vmt_src) {
        // Comments in old files are often not UTF-8.
        let (tex_refs, mat_refs) = extract_vmt_asset_refs(&String::from_utf8_lossy(&vmt));
        for tex in tex_refs {
            let clean = normalize_rel(&tex);
            let rel = if clean.ends_with(".vtf") {
                clean
            } else {
                format!("materials/{clean}.vtf")
            };
            if is_safe_rel(&rel) {
                copy_single_if_exists(src_root, dst_root, &rel, copied_rel)?;
            }
        }
        for mat in mat_refs {
            let clean = normalize_rel(&mat);
            let rel = if clean.ends_with(".vmt") {
                clean
            } else {
                format!("materials/{clean}.vmt")
            };
            if is_safe_rel(&rel) {
                copy_single_if_exists(src_root, dst_root, &rel, copied_rel)?;
            }
        }
    }
    // Also copy sibling `<slug>*.vtf` textures (e.g. `_ssbump.vtf`, `_normal.vtf`, `_envmask.vtf`).
    if let Some(stem) = mat_rel.rsplit('/').next()
        && let Some(parent_rel) = vmt_rel.rsplit_once('/').map(|(p, _)| p)
    {
        let prefix = format!("{stem}_");
        let exact = format!("{stem}.vtf");
        for entry in entries_of(src_root, parent_rel) {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() || !ft.is_file() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
            if name == exact || (name.starts_with(&prefix) && name.ends_with(".vtf")) {
                let rel = format!("{parent_rel}/{name}");
                copy_single_if_exists(src_root, dst_root, &rel, copied_rel)?;
            }
        }
    }
    Ok(())
}

fn copy_tree_with_suffixes(
    src_root: &Path,
    dst_root: &Path,
    rel_dir: &str,
    suffixes: &[&str],
    copied_rel: &mut BTreeSet<String>,
) -> Result<(), SessionError> {
    for entry in entries_of(src_root, rel_dir) {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let child_rel = format!("{rel_dir}/{name}");
        if ft.is_dir() {
            copy_tree_with_suffixes(src_root, dst_root, &child_rel, suffixes, copied_rel)?;
        } else if ft.is_file() {
            let norm = normalize_rel(&child_rel);
            if suffixes.iter().any(|suf| norm.ends_with(suf)) {
                copy_single_if_exists(src_root, dst_root, &child_rel, copied_rel)?;
            }
        }
    }
    Ok(())
}

fn copy_dir_recursive_if_exists(
    src_root: &Path,
    dst_root: &Path,
    rel_dir: &str,
    copied_rel: &mut BTreeSet<String>,
) -> Result<(), SessionError> {
    for entry in entries_of(src_root, rel_dir) {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let child_rel = format!("{rel_dir}/{name}");
        if ft.is_dir() {
            copy_dir_recursive_if_exists(src_root, dst_root, &child_rel, copied_rel)?;
        } else if ft.is_file() {
            let norm = normalize_rel(&child_rel);
            if norm.ends_with(".vmt") || norm.ends_with(".vtf") {
                copy_single_if_exists(src_root, dst_root, &child_rel, copied_rel)?;
            }
        }
    }
    Ok(())
}

fn copy_single_if_exists(
    src_root: &Path,
    dst_root: &Path,
    rel: &str,
    copied_rel: &mut BTreeSet<String>,
) -> Result<(), SessionError> {
    let norm = normalize_rel(rel);
    if !is_safe_rel(&norm) || copied_rel.contains(&norm) {
        return Ok(());
    }
    let Some(src) = find_file(src_root, &norm) else {
        return Ok(());
    };
    let dst = dst_root.join(&norm);
    let data = fs::read(&src).map_err(|e| {
        SessionError::io(
            format!("read custom asset `{}` for save_as", src.display()),
            e,
        )
    })?;
    let identical = fs::read(&dst).is_ok_and(|existing| existing == data);
    if !identical {
        atomic_write_bytes(&dst, &data)?;
    }
    copied_rel.insert(norm);
    Ok(())
}

/// Everything at `rel` below `root`, whatever its capital letters: maps name their files in any
/// case, and on Linux that matters. The exact name comes first.
fn find_any_case(root: &Path, rel: &str) -> Vec<PathBuf> {
    let direct = root.join(rel);
    if cfg!(windows) {
        return Vec::from_iter(direct.exists().then_some(direct));
    }
    let mut found = vec![root.to_path_buf()];
    for part in rel.split('/') {
        let mut next: Vec<PathBuf> = found
            .iter()
            .filter_map(|dir| fs::read_dir(dir).ok())
            .flat_map(|entries| entries.flatten())
            .filter(|e| e.file_name().to_string_lossy().to_lowercase() == part.to_lowercase())
            .map(|e| e.path())
            .collect();
        next.sort();
        found = next;
    }
    found.sort_by_key(|path| *path != direct);
    found
}

fn find_file(root: &Path, rel: &str) -> Option<PathBuf> {
    let direct = root.join(rel);
    if direct.is_file() {
        return Some(direct);
    }
    find_any_case(root, rel).into_iter().find(|p| p.is_file())
}

fn entries_of(root: &Path, rel_dir: &str) -> Vec<fs::DirEntry> {
    find_any_case(root, rel_dir)
        .iter()
        .filter_map(|dir| fs::read_dir(dir).ok())
        .flat_map(|entries| entries.flatten())
        .collect()
}

fn normalize_rel(raw: &str) -> String {
    raw.trim()
        .trim_matches('"')
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
}

fn is_safe_rel(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && !rel.contains('\\')
        && !rel.contains(':')
        && !rel.split('/').any(|seg| seg.is_empty() || seg == "..")
}
