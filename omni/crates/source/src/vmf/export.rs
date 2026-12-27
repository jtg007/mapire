//! Deterministic Source 2013 VMF exporter.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use glam::DVec3;
use omni_map::{Block, Entity, Face, Map, UvAxis, format_dispinfo_vmf};

use super::VmfError;
use super::extra::{
    collect_raw_block_numeric_ids, write_connections_section, write_editor_section,
    write_indented_raw_block, write_visgroups_section,
};

const PLANE_SPAN_HU: f64 = 128.0;
/// Empires 2.39 `server.dll` ships with `emp_sv_resource_multiplier_be = 5` and
/// `emp_sv_resource_multiplier_nf = 5` by default. Mapire stores actual in-game
/// starting resources on `emp_info_params` (`ImpRes` / `NFRes`) and divides by
/// this factor on VMF export (and multiplies on VMF import) so what the mapper
/// enters in Mapire matches what players start with in-game.
const EMPIRES_DEFAULT_RESOURCE_MULTIPLIER: f64 = 5.0;
static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

fn format_vmf_entity_prop<'a>(classname: &str, key: &str, value: &'a str) -> Cow<'a, str> {
    if classname.eq_ignore_ascii_case("emp_info_params")
        && (key.eq_ignore_ascii_case("ImpRes") || key.eq_ignore_ascii_case("NFRes"))
        && let Ok(in_game) = value.trim().parse::<f64>()
        && in_game.is_finite()
        && in_game >= 0.0
    {
        return Cow::Owned(
            ((in_game / EMPIRES_DEFAULT_RESOURCE_MULTIPLIER).round() as i64).to_string(),
        );
    }
    Cow::Borrowed(value)
}

struct IdPool {
    next: u64,
    reserved: BTreeSet<u64>,
    emitted: BTreeSet<u64>,
}

impl IdPool {
    fn new() -> Self {
        Self {
            next: 1,
            reserved: BTreeSet::new(),
            emitted: BTreeSet::new(),
        }
    }

    fn claim_or_alloc(&mut self, preferred: Option<u64>) -> u64 {
        if let Some(id) = preferred.filter(|&id| id > 0)
            && self.emitted.insert(id)
        {
            return id;
        }
        while self.reserved.contains(&self.next) || self.emitted.contains(&self.next) {
            self.next += 1;
        }
        let id = self.next;
        self.next += 1;
        self.emitted.insert(id);
        id
    }
}

/// Conflict-free VMF numeric ID allocator mirroring Hammer's two independent namespaces:
/// `objects` (`world`, `solid`, `entity`, `group`, hidden objects) and `sides` (brush faces,
/// keeping `info_overlay` `sides` references 100% stable across edits and roundtrips).
struct IdAllocator {
    objects: IdPool,
    sides: IdPool,
}

impl IdAllocator {
    fn for_map(map: &Map) -> Self {
        let mut objects = IdPool::new();
        let mut sides = IdPool::new();

        if let Some(wid) = map.vmf_extra.world_id.filter(|&id| id > 0) {
            objects.reserved.insert(wid);
        }
        let reserve_block = |blk: &Block, objs: &mut IdPool, sds: &mut IdPool| {
            if let Some(sid) = blk.vmf_solid_id.filter(|&id| id > 0) {
                objs.reserved.insert(sid);
            }
            for face in &blk.faces {
                if let Some(fid) = face.vmf_side_id.filter(|&id| id > 0) {
                    sds.reserved.insert(fid);
                }
            }
        };
        for blk in &map.blocks {
            reserve_block(blk, &mut objects, &mut sides);
        }
        for ent in &map.entities {
            if let Some(eid) = ent.vmf_entity_id.filter(|&id| id > 0) {
                objects.reserved.insert(eid);
            }
            for blk in &ent.blocks {
                reserve_block(blk, &mut objects, &mut sides);
            }
        }

        // Raw `group` / `hidden` blocks are emitted verbatim, so mark all numeric IDs inside them
        // as already emitted (and reserved) in their respective namespace before allocating.
        for raw_list in [
            &map.vmf_extra.world_groups_raw,
            &map.vmf_extra.world_hidden_raw,
            &map.vmf_extra.world_extra_blocks,
            &map.vmf_extra.top_hidden_raw,
        ] {
            collect_raw_block_numeric_ids(raw_list, &mut objects.emitted, &mut sides.emitted);
        }
        objects.reserved.extend(objects.emitted.iter().copied());
        sides.reserved.extend(sides.emitted.iter().copied());

        Self { objects, sides }
    }

    fn claim_object(&mut self, preferred: Option<u64>) -> u64 {
        self.objects.claim_or_alloc(preferred)
    }

    fn claim_side(&mut self, preferred: Option<u64>) -> u64 {
        self.sides.claim_or_alloc(preferred)
    }
}

/// Export a [`Map`] to deterministic Source 2013 VMF text (`\n` line endings).
pub fn export_vmf(map: &Map) -> Result<String, VmfError> {
    let mut out = String::with_capacity(4096);
    let mut ids = IdAllocator::for_map(map);

    write_versioninfo(&mut out, map)?;
    write_visgroups_section(
        &mut out,
        &map.visgroups,
        map.vmf_extra.visgroups_raw.as_deref(),
    )?;
    write_viewsettings(&mut out, map);
    for raw in &map.vmf_extra.extra_top_blocks {
        write_indented_raw_block(&mut out, raw, 0);
    }
    write_world(&mut out, map, &mut ids)?;
    for entity in &map.entities {
        write_entity(&mut out, entity, &mut ids)?;
    }
    for raw in &map.vmf_extra.top_hidden_raw {
        write_indented_raw_block(&mut out, raw, 0);
    }
    write_cameras(&mut out, map);
    write_cordon_blocks(&mut out, map);

    Ok(out)
}

/// Export a [`Map`] to VMF text and write it atomically as UTF-8 to `path`.
pub fn write_vmf(map: &Map, path: &Path) -> Result<(), VmfError> {
    let text = export_vmf(map)?;
    write_atomic_utf8(path, text.as_bytes())?;
    Ok(())
}

fn write_atomic_utf8(target: &Path, bytes: &[u8]) -> Result<(), std::io::Error> {
    use std::io::Write;

    let parent = match target.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent)?;
    let stem = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("map.vmf");
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path: PathBuf = parent.join(format!(".{stem}.omni_tmp_{}_{}", std::process::id(), seq));

    let write_res = (|| -> Result<(), std::io::Error> {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    let mut attempts = 0u32;
    loop {
        match fs::rename(&tmp_path, target) {
            Ok(()) => return Ok(()),
            Err(err) => {
                attempts += 1;
                let retryable = cfg!(windows)
                    && attempts < 12
                    && (err.kind() == std::io::ErrorKind::PermissionDenied
                        || matches!(err.raw_os_error(), Some(5 | 32 | 33)));
                if retryable {
                    std::thread::sleep(std::time::Duration::from_millis(u64::from(attempts) * 5));
                    continue;
                }
                let _ = fs::remove_file(&tmp_path);
                return Err(err);
            }
        }
    }
}

fn write_versioninfo(out: &mut String, map: &Map) -> Result<(), VmfError> {
    if let Some(raw) = &map.vmf_extra.versioninfo_raw {
        write_indented_raw_block(out, raw, 0);
        return Ok(());
    }
    let mapversion = map
        .world_properties
        .get("mapversion")
        .map(String::as_str)
        .unwrap_or("1");
    open_block(out, 0, "versioninfo");
    write_prop(out, 1, "editorversion", "400")?;
    write_prop(out, 1, "editorbuild", "8864")?;
    write_prop(out, 1, "mapversion", mapversion)?;
    write_prop(out, 1, "formatversion", "100")?;
    write_prop(out, 1, "prefab", "0")?;
    close_block(out, 0);
    Ok(())
}

fn write_viewsettings(out: &mut String, map: &Map) {
    if let Some(raw) = &map.vmf_extra.viewsettings_raw {
        write_indented_raw_block(out, raw, 0);
        return;
    }
    open_block(out, 0, "viewsettings");
    let _ = write_prop(out, 1, "bSnapToGrid", "1");
    let _ = write_prop(out, 1, "bShowGrid", "1");
    let _ = write_prop(out, 1, "bShowLogicalGrid", "0");
    let _ = write_prop(out, 1, "nGridSpacing", "64");
    let _ = write_prop(out, 1, "bShow3DGrid", "0");
    close_block(out, 0);
}

fn prop_ci<'a>(
    props: &'a std::collections::BTreeMap<String, String>,
    key: &str,
) -> Option<&'a str> {
    props.get(key).map(String::as_str).or_else(|| {
        props
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str())
    })
}

fn write_world(out: &mut String, map: &Map, ids: &mut IdAllocator) -> Result<(), VmfError> {
    let world_id = ids.claim_object(map.vmf_extra.world_id);
    let mapversion = prop_ci(&map.world_properties, "mapversion").unwrap_or("1");
    let classname = prop_ci(&map.world_properties, "classname").unwrap_or("worldspawn");
    let skyname = prop_ci(&map.world_properties, "skyname").unwrap_or("sky_day01_01");

    open_block(out, 0, "world");
    write_prop(out, 1, "id", &world_id.to_string())?;
    write_prop(out, 1, "mapversion", mapversion)?;
    write_prop(out, 1, "classname", classname)?;
    write_prop(out, 1, "skyname", skyname)?;

    for (key, value) in &map.world_properties {
        if key.eq_ignore_ascii_case("id")
            || key.eq_ignore_ascii_case("mapversion")
            || key.eq_ignore_ascii_case("classname")
            || key.eq_ignore_ascii_case("skyname")
        {
            continue;
        }
        write_prop(out, 1, key, value)?;
    }

    for block in &map.blocks {
        write_solid(out, block, ids)?;
    }
    for raw in &map.vmf_extra.world_hidden_raw {
        write_indented_raw_block(out, raw, 1);
    }
    for raw in &map.vmf_extra.world_groups_raw {
        write_indented_raw_block(out, raw, 1);
    }
    for raw in &map.vmf_extra.world_extra_blocks {
        write_indented_raw_block(out, raw, 1);
    }

    close_block(out, 0);
    Ok(())
}

fn write_entity(out: &mut String, entity: &Entity, ids: &mut IdAllocator) -> Result<(), VmfError> {
    if entity.classname.trim().is_empty() {
        return Err(VmfError::InvalidFormat(format!(
            "entity `{}` has an empty classname",
            entity.id
        )));
    }
    let entity_id = ids.claim_object(entity.vmf_entity_id);
    open_block(out, 0, "entity");
    write_prop(out, 1, "id", &entity_id.to_string())?;
    write_prop(out, 1, "classname", &entity.classname)?;

    for (key, value) in &entity.properties {
        if key.eq_ignore_ascii_case("id") || key.eq_ignore_ascii_case("classname") {
            continue;
        }
        let emitted = format_vmf_entity_prop(&entity.classname, key, value);
        write_prop(out, 1, key, &emitted)?;
    }
    if let Some(p) = omni_map::missing_pivot(entity) {
        write_prop(out, 1, "origin", &format!("{} {} {}", p.x, p.y, p.z))?;
    }

    for block in &entity.blocks {
        write_solid(out, block, ids)?;
    }

    write_connections_section(out, &entity.connections)?;
    write_editor_section(out, 1, &entity.visgroup_ids, entity.editor_meta.as_ref())?;

    close_block(out, 0);
    Ok(())
}

fn write_solid(out: &mut String, block: &Block, ids: &mut IdAllocator) -> Result<(), VmfError> {
    let reconstructed = block.reconstruct()?;
    let mut centroids: Vec<Option<DVec3>> = vec![None; block.faces.len()];
    for rface in &reconstructed.faces {
        if !rface.vertices.is_empty() && rface.face_index < centroids.len() {
            centroids[rface.face_index] = Some(rface.centroid());
        }
    }
    let fallback_anchor = reconstructed.bounds.center();

    let solid_id = ids.claim_object(block.vmf_solid_id);
    open_block(out, 1, "solid");
    write_prop(out, 2, "id", &solid_id.to_string())?;

    for (face_idx, face) in block.faces.iter().enumerate() {
        let anchor = centroids[face_idx].unwrap_or(fallback_anchor);
        write_side(out, face, anchor, ids)?;
    }

    write_editor_section(out, 2, &block.visgroup_ids, block.editor_meta.as_ref())?;

    close_block(out, 1);
    Ok(())
}

fn write_side(
    out: &mut String,
    face: &Face,
    anchor: DVec3,
    ids: &mut IdAllocator,
) -> Result<(), VmfError> {
    let side_id = ids.claim_side(face.vmf_side_id);
    let pts = face.plane.to_vmf_points(Some(anchor), PLANE_SPAN_HU);
    let plane_str = format_plane(pts)?;
    let uaxis_str = format_uv_axis(&face.u_axis)?;
    let vaxis_str = format_uv_axis(&face.v_axis)?;
    let rot_str = format_f64(face.rotation)?;

    open_block(out, 2, "side");
    write_prop(out, 3, "id", &side_id.to_string())?;
    write_prop(out, 3, "plane", &plane_str)?;
    write_prop(out, 3, "material", &face.material)?;
    write_prop(out, 3, "uaxis", &uaxis_str)?;
    write_prop(out, 3, "vaxis", &vaxis_str)?;
    write_prop(out, 3, "rotation", &rot_str)?;
    write_prop(out, 3, "lightmapscale", &face.lightmap_scale.to_string())?;
    write_prop(
        out,
        3,
        "smoothing_groups",
        &face.smoothing_groups.to_string(),
    )?;
    if let Some(disp) = &face.displacement {
        write_indented_raw_block(out, &format_dispinfo_vmf(disp), 3);
    }
    close_block(out, 2);
    Ok(())
}

fn write_cameras(out: &mut String, map: &Map) {
    if let Some(raw) = &map.vmf_extra.cameras_raw {
        write_indented_raw_block(out, raw, 0);
        return;
    }
    open_block(out, 0, "cameras");
    let _ = write_prop(out, 1, "activecamera", "-1");
    close_block(out, 0);
}

fn write_cordon_blocks(out: &mut String, map: &Map) {
    if map.vmf_extra.cordon_raw.is_none() && map.vmf_extra.cordons_raw.is_none() {
        open_block(out, 0, "cordon");
        let _ = write_prop(out, 1, "mins", "(-1024 -1024 -1024)");
        let _ = write_prop(out, 1, "maxs", "(1024 1024 1024)");
        let _ = write_prop(out, 1, "active", "0");
        close_block(out, 0);
        return;
    }
    if let Some(raw) = &map.vmf_extra.cordon_raw {
        write_indented_raw_block(out, raw, 0);
    }
    if let Some(raw) = &map.vmf_extra.cordons_raw {
        write_indented_raw_block(out, raw, 0);
    }
}

fn format_plane(pts: [DVec3; 3]) -> Result<String, VmfError> {
    Ok(format!(
        "({} {} {}) ({} {} {}) ({} {} {})",
        format_f64(pts[0].x)?,
        format_f64(pts[0].y)?,
        format_f64(pts[0].z)?,
        format_f64(pts[1].x)?,
        format_f64(pts[1].y)?,
        format_f64(pts[1].z)?,
        format_f64(pts[2].x)?,
        format_f64(pts[2].y)?,
        format_f64(pts[2].z)?,
    ))
}

fn format_uv_axis(uv: &UvAxis) -> Result<String, VmfError> {
    Ok(format!(
        "[{} {} {} {}] {}",
        format_f64(uv.axis.x)?,
        format_f64(uv.axis.y)?,
        format_f64(uv.axis.z)?,
        format_f64(uv.offset)?,
        format_f64(uv.scale)?,
    ))
}

/// Format a finite `f64` as fixed decimal with no scientific notation, trimmed
/// trailing zeros, and `-0` normalized to `0`.
pub(crate) fn format_f64(value: f64) -> Result<String, VmfError> {
    if !value.is_finite() {
        return Err(VmfError::InvalidFormat(format!(
            "non-finite floating point value in VMF export: {value}"
        )));
    }
    let mut s = format!("{value:.6}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" || s.is_empty() {
        s.clear();
        s.push('0');
    }
    Ok(s)
}

fn open_block(out: &mut String, indent: usize, name: &str) {
    push_tabs(out, indent);
    out.push_str(name);
    out.push('\n');
    push_tabs(out, indent);
    out.push_str("{\n");
}

fn close_block(out: &mut String, indent: usize) {
    push_tabs(out, indent);
    out.push_str("}\n");
}

fn write_prop(out: &mut String, indent: usize, key: &str, value: &str) -> Result<(), VmfError> {
    push_tabs(out, indent);
    out.push('"');
    push_escaped(out, key)?;
    out.push_str("\" \"");
    push_escaped(out, value)?;
    out.push_str("\"\n");
    Ok(())
}

pub(crate) fn push_tabs(out: &mut String, count: usize) {
    for _ in 0..count {
        out.push('\t');
    }
}

pub(crate) fn push_escaped(out: &mut String, raw: &str) -> Result<(), VmfError> {
    for ch in raw.chars() {
        match ch {
            '\r' | '\n' => {
                return Err(VmfError::InvalidFormat(
                    "VMF property key/value cannot contain line breaks".to_owned(),
                ));
            }
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            other => out.push(other),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_f64_fixed_decimal_no_scientific_or_neg_zero() {
        assert_eq!(format_f64(0.0).unwrap(), "0");
        assert_eq!(format_f64(-0.0).unwrap(), "0");
        assert_eq!(format_f64(-1e-9).unwrap(), "0");
        assert_eq!(format_f64(1e-5).unwrap(), "0.00001");
        assert_eq!(format_f64(128.0).unwrap(), "128");
        assert_eq!(format_f64(-384.25).unwrap(), "-384.25");
        assert_eq!(format_f64(0.25).unwrap(), "0.25");
        assert!(format_f64(f64::NAN).is_err());
        assert!(format_f64(f64::INFINITY).is_err());
    }
}
