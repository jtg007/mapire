//! Brush-to-SMD visual triangulation, Valve220 UVs, and lightweight `VertexLitGeneric` wrapper
//! VMT builder for Propper++ (zero copied `.vtf` files, zero self-shadowed bump, Paket 7.1b).

use std::collections::{BTreeMap, BTreeSet};

use omni_map::{Block, evaluate_face_uv};

use crate::vmt::MaterialLibrary;
use crate::vmt_parse::parse_vmt_include;
use crate::vpk::AssetError;
use crate::vtf::parse_vtf_header;

const DEFAULT_TEX_DIM: f64 = 512.0;
const SKIP_FACE_MATS: &[&str] = &[
    "tools/toolsnodraw",
    "tools/toolsclip",
    "tools/toolsplayerclip",
    "tools/toolsskybox",
    "tools/toolstrigger",
    "tools/toolshint",
    "tools/toolsskip",
];
const NONSOLID_MATS: &[&str] = &["tools/toolstrigger", "tools/toolshint", "tools/toolsskip"];

/// Extracted brush material keys for Propper++ `VertexLitGeneric` wrapper synthesis.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BrushVmtProps {
    pub basetexture: Option<String>,
    pub bumpmap: Option<String>,
    pub is_ssbump: Option<bool>,
    pub surfaceprop: Option<String>,
    pub alpha_test: bool,
    pub alpha_test_ref: Option<f32>,
    pub translucent: bool,
    pub no_cull: bool,
}

/// Prepared visual material slug and wrapper VMT text for one distinct brush material.
#[derive(Debug, Clone)]
pub struct PropperMaterialEntry {
    pub source_material: String,
    pub slug: String,
    pub vmt_text: String,
    pub is_opaque: bool,
}

/// Triangulated visual geometry and wrapper VMTs ready for isolated StudioMDL compilation.
#[derive(Debug, Clone)]
pub struct PropperVisualBuild {
    pub smd_text: String,
    pub materials: Vec<PropperMaterialEntry>,
    pub visual_vertices_hu: Vec<[f64; 3]>,
    pub visual_triangles: Vec<[u32; 3]>,
    pub all_opaque: bool,
    pub primary_slug: String,
}

pub fn is_propper_tool_material(mat: &str) -> bool {
    let norm = normalize_mat_path(mat);
    SKIP_FACE_MATS.iter().any(|&t| norm == t)
}

pub fn is_nonsolid_tool_brush(block: &Block) -> bool {
    !block.faces.is_empty()
        && block.faces.iter().all(|f| {
            let norm = normalize_mat_path(&f.material);
            NONSOLID_MATS.iter().any(|&t| norm == t)
        })
}

pub fn normalize_mat_path(raw: &str) -> String {
    let mut s = raw
        .trim()
        .replace('\\', "/")
        .trim_matches('/')
        .to_ascii_lowercase();
    if let Some(rest) = s.strip_prefix("materials/") {
        s = rest.to_owned();
    }
    for ext in [".vmt", ".vtf"] {
        if let Some(rest) = s.strip_suffix(ext) {
            s = rest.to_owned();
        }
    }
    s
}

pub fn material_slug(raw: &str) -> String {
    let base = normalize_mat_path(raw);
    let leaf = base.rsplit('/').next().unwrap_or(&base);
    let (mut out, mut prev_us) = (String::new(), false);
    for ch in leaf.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_us = false;
        } else if !prev_us && !out.is_empty() {
            out.push('_');
            prev_us = true;
        }
    }
    let trimmed = out.trim_matches('_').to_owned();
    if trimmed.is_empty() {
        "mat".to_owned()
    } else if trimmed.len() > 40 {
        trimmed[..40].trim_end_matches('_').to_owned()
    } else {
        trimmed
    }
}

pub fn resolve_brush_vmt_props(
    materials: Option<&MaterialLibrary>,
    mat_name: &str,
) -> BrushVmtProps {
    materials.map_or_else(BrushVmtProps::default, |lib| {
        resolve_brush_vmt_rec(lib, &normalize_mat_path(mat_name), 0)
    })
}

fn resolve_brush_vmt_rec(lib: &MaterialLibrary, mat: &str, depth: usize) -> BrushVmtProps {
    if depth > 4 || mat.is_empty() {
        return BrushVmtProps::default();
    }
    let Ok(text) = lib.read_vmt(mat) else {
        return BrushVmtProps::default();
    };
    let mut props = parse_brush_vmt_for_propper(&text);
    if let Some(inc) = parse_vmt_include(&text) {
        let mut base = resolve_brush_vmt_rec(lib, &inc, depth + 1);
        if props.basetexture.is_some() {
            base.basetexture = props.basetexture;
        }
        if props.bumpmap.is_some() {
            base.bumpmap = props.bumpmap;
        }
        if props.is_ssbump.is_some() {
            base.is_ssbump = props.is_ssbump;
        }
        if props.surfaceprop.is_some() {
            base.surfaceprop = props.surfaceprop;
        }
        base.alpha_test |= props.alpha_test;
        if props.alpha_test_ref.is_some() {
            base.alpha_test_ref = props.alpha_test_ref;
        }
        base.translucent |= props.translucent;
        base.no_cull |= props.no_cull;
        props = base;
    }
    props
}

pub fn parse_brush_vmt_for_propper(vmt_text: &str) -> BrushVmtProps {
    let (mut out, mut depth) = (BrushVmtProps::default(), 0usize);
    let (mut active_sub, mut pending_sub, mut shader) =
        (String::new(), String::new(), String::new());
    for raw_line in vmt_text.lines() {
        let line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        for tok in expand_braces(line)
            .lines()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if tok == "{" {
                depth += 1;
                if depth == 2 {
                    active_sub = std::mem::take(&mut pending_sub);
                }
            } else if tok == "}" {
                if depth == 2 {
                    active_sub.clear();
                }
                depth = depth.saturating_sub(1);
            } else if depth == 0 && shader.is_empty() {
                shader = tok.trim_matches('"').to_ascii_lowercase();
            } else if let Some((k, v)) = split_kv(tok) {
                let is_patch =
                    shader == "patch" && matches!(active_sub.as_str(), "insert" | "replace");
                if depth == 1 || (depth == 2 && is_patch) {
                    apply_kv(&k, &v, &mut out);
                }
            } else if depth == 1 {
                pending_sub = tok.trim_matches('"').to_ascii_lowercase();
            }
        }
    }
    out
}

/// Build a `VertexLitGeneric` wrapper VMT pointing directly at the original `$basetexture`.
/// Omits `$bumpmap` whenever the source brush material enables self-shadowed bump mapping.
pub fn build_propper_vertex_lit_vmt(
    props: &BrushVmtProps,
    fallback_basetexture: &str,
    fallback_surfaceprop: &str,
) -> String {
    let base_tex = props
        .basetexture
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(normalize_mat_path)
        .unwrap_or_else(|| normalize_mat_path(fallback_basetexture));
    let sp_raw = props
        .surfaceprop
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(fallback_surfaceprop)
        .trim()
        .to_ascii_lowercase();
    let sp = if sp_raw.is_empty() {
        "concrete"
    } else {
        &sp_raw
    };

    let mut lines = vec![
        "\"VertexLitGeneric\"".to_owned(),
        "{".to_owned(),
        format!("\t\"$basetexture\" \"{base_tex}\""),
    ];
    if props.is_ssbump != Some(true)
        && let Some(bump) = props.bumpmap.as_deref()
        && !bump.trim().is_empty()
    {
        lines.push(format!("\t\"$bumpmap\" \"{}\"", normalize_mat_path(bump)));
    }
    lines.push(format!("\t\"$surfaceprop\" \"{sp}\""));
    if props.alpha_test {
        lines.push("\t\"$alphatest\" \"1\"".to_owned());
        if let Some(r) = props.alpha_test_ref {
            lines.push(format!(
                "\t\"$alphatestreference\" \"{:.2}\"",
                r.clamp(0.01, 0.99)
            ));
        }
    }
    if props.translucent {
        lines.push("\t\"$translucent\" \"1\"".to_owned());
    }
    if props.no_cull {
        lines.push("\t\"$nocull\" \"1\"".to_owned());
    }
    lines.push("\t\"$model\" \"1\"".to_owned());
    lines.push("}".to_owned());
    lines.push(String::new());
    lines.join("\n")
}

/// Triangulate non-tool brush faces relative to `anchor_hu` with real texture-dimension UVs.
pub fn build_propper_visual(
    blocks: &[&Block],
    anchor_hu: [f64; 3],
    surfaceprop: &str,
    materials: Option<&MaterialLibrary>,
) -> Result<PropperVisualBuild, AssetError> {
    let (mut slug_by_mat, mut used_slugs) =
        (BTreeMap::<String, String>::new(), BTreeSet::<String>::new());
    let (mut props_by_mat, mut dim_by_mat) = (
        BTreeMap::<String, BrushVmtProps>::new(),
        BTreeMap::<String, [f64; 2]>::new(),
    );
    let mut smd = String::from(
        "version 1\nnodes\n0 \"root\" -1\nend\nskeleton\ntime 0\n0 0 0 0 0 0 0\nend\ntriangles\n",
    );
    let (mut vis_verts, mut vis_tris, mut tri_count) =
        (Vec::<[f64; 3]>::new(), Vec::<[u32; 3]>::new(), 0usize);

    for blk in blocks {
        let rec = blk
            .reconstruct()
            .map_err(|e| AssetError::InvalidFormat(format!("block `{}` invalid: {e}", blk.id)))?;
        for rf in &rec.faces {
            if rf.vertices.len() < 3 {
                continue;
            }
            let face = &blk.faces[rf.face_index];
            let mat_norm = normalize_mat_path(&face.material);
            if mat_norm.is_empty() || is_propper_tool_material(&mat_norm) {
                continue;
            }
            let slug = slug_by_mat
                .entry(mat_norm.clone())
                .or_insert_with(|| alloc_unique_slug(&mat_norm, &mut used_slugs))
                .clone();
            let vmt_props = props_by_mat
                .entry(mat_norm.clone())
                .or_insert_with(|| resolve_brush_vmt_props(materials, &mat_norm));
            let tex_dim = *dim_by_mat.entry(mat_norm.clone()).or_insert_with(|| {
                query_texture_dims(materials, vmt_props.basetexture.as_deref(), &mat_norm)
            });
            let base_idx = vis_verts.len() as u32;
            let mut uvs = Vec::with_capacity(rf.vertices.len());
            for &pt in &rf.vertices {
                vis_verts.push([
                    pt.x - anchor_hu[0],
                    pt.y - anchor_hu[1],
                    pt.z - anchor_hu[2],
                ]);
                uvs.push(evaluate_face_uv(face, pt, tex_dim));
            }
            let n = rf.normal_out;
            for k in 1..rf.vertices.len() - 1 {
                let (i0, i1, i2) = (base_idx, base_idx + k as u32, base_idx + k as u32 + 1);
                vis_tris.push([i0, i1, i2]);
                smd.push_str(&slug);
                smd.push('\n');
                for (li, gi) in [(0usize, i0), (k, i1), (k + 1, i2)] {
                    let (v, uv) = (vis_verts[gi as usize], uvs[li]);
                    // SMD expects bottom-up V (`1.0 - v`).
                    smd.push_str(&format!(
                        "0 {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\n",
                        v[0],
                        v[1],
                        v[2],
                        n.x,
                        n.y,
                        n.z,
                        uv[0],
                        1.0 - uv[1]
                    ));
                }
                tri_count += 1;
            }
        }
    }
    smd.push_str("end\n");
    if tri_count == 0 {
        return Err(AssetError::InvalidFormat(
            "selected brushes contain zero visible non-tool faces".to_owned(),
        ));
    }

    let (mut all_opaque, mut entries) = (true, Vec::with_capacity(slug_by_mat.len()));
    for (mat_norm, slug) in &slug_by_mat {
        let props = props_by_mat.get(mat_norm).cloned().unwrap_or_default();
        let is_opaque = !props.alpha_test && !props.translucent;
        all_opaque &= is_opaque;
        entries.push(PropperMaterialEntry {
            source_material: mat_norm.clone(),
            slug: slug.clone(),
            vmt_text: build_propper_vertex_lit_vmt(&props, mat_norm, surfaceprop),
            is_opaque,
        });
    }
    let primary_slug = entries
        .first()
        .map(|m| m.slug.clone())
        .unwrap_or_else(|| "mat".to_owned());
    Ok(PropperVisualBuild {
        smd_text: smd,
        materials: entries,
        visual_vertices_hu: vis_verts,
        visual_triangles: vis_tris,
        all_opaque,
        primary_slug,
    })
}

fn query_texture_dims(
    materials: Option<&MaterialLibrary>,
    basetex: Option<&str>,
    fallback: &str,
) -> [f64; 2] {
    let Some(lib) = materials else {
        return [DEFAULT_TEX_DIM, DEFAULT_TEX_DIM];
    };
    let tex = basetex
        .filter(|s| !s.is_empty())
        .map(normalize_mat_path)
        .unwrap_or_else(|| normalize_mat_path(fallback));
    if let Ok(bytes) = lib.read_asset_bytes(&format!("materials/{tex}.vtf"))
        && let Ok(hdr) = parse_vtf_header(&bytes)
        && hdr.width > 0
        && hdr.height > 0
    {
        return [f64::from(hdr.width), f64::from(hdr.height)];
    }
    [DEFAULT_TEX_DIM, DEFAULT_TEX_DIM]
}

fn alloc_unique_slug(mat_norm: &str, used: &mut BTreeSet<String>) -> String {
    let base = material_slug(mat_norm);
    if used.insert(base.clone()) {
        return base;
    }
    (2..=9999)
        .map(|i| format!("{base}_{i}"))
        .find(|c| used.insert(c.clone()))
        .unwrap_or_else(|| format!("{base}_x"))
}

fn apply_kv(key: &str, val: &str, out: &mut BrushVmtProps) {
    match key.to_ascii_lowercase().as_str() {
        "$basetexture" => {
            let n = normalize_mat_path(val);
            if !n.is_empty() {
                out.basetexture = Some(n);
            }
        }
        "$bumpmap" | "$normalmap" => {
            let n = normalize_mat_path(val);
            if !n.is_empty() {
                out.bumpmap = Some(n);
            }
        }
        "$ssbump" => out.is_ssbump = parse_bool(val),
        "$surfaceprop" => {
            let s = val.trim().trim_matches('"').to_ascii_lowercase();
            if !s.is_empty() {
                out.surfaceprop = Some(s);
            }
        }
        "$alphatest" => out.alpha_test = parse_bool(val).unwrap_or(out.alpha_test),
        "$alphatestreference" => {
            out.alpha_test_ref = val.trim().trim_matches('"').parse::<f32>().ok()
        }
        "$translucent" => out.translucent = parse_bool(val).unwrap_or(out.translucent),
        "$nocull" => out.no_cull = parse_bool(val).unwrap_or(out.no_cull),
        _ => {}
    }
}

fn parse_bool(raw: &str) -> Option<bool> {
    let s = raw.trim().trim_matches('"');
    if s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("yes") {
        Some(true)
    } else if s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("no") {
        Some(false)
    } else {
        None
    }
}

fn strip_comment(line: &str) -> &str {
    let (bytes, mut in_q, mut i) = (line.as_bytes(), false, 0usize);
    while i < bytes.len() {
        if bytes[i] == b'"' {
            in_q = !in_q;
        } else if !in_q && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn expand_braces(line: &str) -> String {
    let (mut out, mut in_q) = (String::with_capacity(line.len() + 8), false);
    for ch in line.chars() {
        if ch == '"' {
            in_q = !in_q;
            out.push(ch);
        } else if !in_q && (ch == '{' || ch == '}') {
            out.push('\n');
            out.push(ch);
            out.push('\n');
        } else {
            out.push(ch);
        }
    }
    out
}

fn split_kv(line: &str) -> Option<(String, String)> {
    let s = line.trim();
    let (k, rest) = if let Some(after) = s.strip_prefix('"') {
        let end = after.find('"')?;
        (&after[..end], after[end + 1..].trim())
    } else {
        let sep = s.find(char::is_whitespace)?;
        (&s[..sep], s[sep..].trim())
    };
    if k.is_empty() || rest.is_empty() {
        return None;
    }
    let v = if let Some(after) = rest.strip_prefix('"') {
        after.find('"').map_or(after, |e| &after[..e])
    } else {
        rest.split_whitespace().next().unwrap_or("")
    };
    Some((k.trim().to_owned(), v.trim().to_owned()))
}
