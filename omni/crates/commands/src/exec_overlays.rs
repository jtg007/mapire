//! Placing, editing and re-binding of `info_overlay` / `infodecal` surface images.

use std::collections::BTreeSet;

use glam::DVec3;
use omni_map::{
    Block, Entity, Map, OverlayFrame, faces_under_overlay, is_overlay_or_decal, overlay_side_ids,
};

use crate::anchor::{finite_vec3, resolve_position};
use crate::command::{Command, EditOverlayCmd, PlaceOverlayCmd, SurfaceImageKind};
use crate::error::CommandError;
use crate::exec::ExecContext;
use crate::exec_disp::invalid;
use crate::exec_overlay_clip::next_free_vmf_side_id;
use crate::history::ApplyOutcome;
use crate::targets::{find_single_entity_index, format_origin, push_unique_id};

const PLACE_EXP: &str = r#"{"cmd":"place_overlay","kind":"overlay","material":"overlays/darkedge","position":[0,0,0],"normal":[0,0,1],"size":[128,128]}"#;
const EDIT_EXP: &str =
    r#"{"cmd":"edit_overlay","target":"e-xxxxx","size":[256,128],"rotation_deg":45}"#;

pub(crate) fn exec_overlays(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    cmd: &Command,
) -> Result<(), CommandError> {
    match cmd {
        Command::PlaceOverlay(spec) => exec_place(ctx, cmd_bytes, spec),
        Command::EditOverlay(spec) => exec_edit(ctx, spec),
        _ => unreachable!("non-overlay command routed to exec_overlays"),
    }
}

fn exec_place(
    ctx: &mut ExecContext<'_>,
    cmd_bytes: &[u8],
    spec: &PlaceOverlayCmd,
) -> Result<(), CommandError> {
    const CMD: &str = "place_overlay";
    let material = clean_material(&spec.material)
        .ok_or_else(|| invalid(CMD, "material must be non-empty", PLACE_EXP))?;
    let position = resolve_position(ctx.map, &spec.position)?;
    let normal = finite_vec3(spec.normal, CMD)?.normalize_or_zero();
    if normal == DVec3::ZERO {
        return Err(invalid(CMD, "normal must not be zero", PLACE_EXP));
    }
    let id = ctx.next_id('e', cmd_bytes, 0);
    let entity = match spec.kind {
        SurfaceImageKind::Decal => Entity::point(id.clone(), "infodecal")
            .with_property("texture", material)
            .with_property("origin", format_origin(position)),
        SurfaceImageKind::Overlay => {
            check_size(spec.size, CMD, PLACE_EXP)?;
            check_angle(spec.rotation_deg, CMD, PLACE_EXP)?;
            let frame = OverlayFrame::on_surface(position, normal, spec.size, spec.rotation_deg);
            let sides = bind_faces(ctx.map, &frame).ok_or_else(|| {
                invalid(
                    CMD,
                    "no brush or terrain surface at this position with this normal",
                    PLACE_EXP,
                )
            })?;
            let mut entity = Entity::point(id.clone(), "info_overlay")
                .with_property("material", material)
                .with_property("sides", sides)
                .with_property("RenderOrder", "0")
                .with_property("fademindist", "-1")
                .with_property("fademaxdist", "0");
            frame.write_to(&mut entity.properties);
            entity
        }
    };
    ctx.map.entities.push(entity);
    ctx.outcome.created_ids.push(id);
    Ok(())
}

fn exec_edit(ctx: &mut ExecContext<'_>, spec: &EditOverlayCmd) -> Result<(), CommandError> {
    const CMD: &str = "edit_overlay";
    let index = find_single_entity_index(ctx.map, &spec.target)?;
    if !is_overlay_or_decal(&ctx.map.entities[index]) {
        return Err(invalid(
            CMD,
            "target must be an info_overlay or infodecal",
            EDIT_EXP,
        ));
    }
    let frame = OverlayFrame::from_entity(&ctx.map.entities[index]);
    if let Some(raw) = &spec.material {
        let material = clean_material(raw)
            .ok_or_else(|| invalid(CMD, "material must be non-empty", EDIT_EXP))?;
        let is_decal = ctx.map.entities[index]
            .classname
            .eq_ignore_ascii_case("infodecal");
        let want = if is_decal { "texture" } else { "material" };
        let props = &mut ctx.map.entities[index].properties;
        let key = props
            .keys()
            .find(|k| k.eq_ignore_ascii_case(want))
            .cloned()
            .unwrap_or_else(|| want.to_owned());
        props.insert(key, material);
    }
    if spec.size.is_some() || spec.rotation_deg.is_some() {
        let mut frame = frame.ok_or_else(|| {
            invalid(
                CMD,
                "size and rotation only exist on info_overlay; a decal uses its texture size",
                EDIT_EXP,
            )
        })?;
        if let Some(size) = spec.size {
            check_size(size, CMD, EDIT_EXP)?;
            frame.set_size(size);
        }
        if let Some(deg) = spec.rotation_deg {
            check_angle(deg, CMD, EDIT_EXP)?;
            frame.set_rotation_deg(deg);
        }
        let sides = bind_faces(ctx.map, &frame);
        let entity = &mut ctx.map.entities[index];
        frame.write_to(&mut entity.properties);
        if let Some(sides) = sides {
            set_sides(entity, sides);
        }
    }
    let id = ctx.map.entities[index].id.clone();
    push_unique_id(&mut ctx.outcome.modified_ids, id);
    Ok(())
}

/// Binds overlays to the surfaces they lie on after a batch moved, turned, copied, or inserted them
/// alongside new `BlockSpec::Faces` geometry (whose temporary `vmf_side_id`s were cleared on apply).
///
/// Overlays whose surface was replaced by a new one in the same batch move to the new surface.
/// Overlays whose bound brushes were part of the same batch keep their side list untouched, and
/// overlays that ended up away from any surface keep their old binding.
pub(crate) fn rebind_moved_overlays(
    map: &mut Map,
    before: &Map,
    commands: &[Command],
    outcome: &ApplyOutcome,
) {
    let relocates = commands.iter().any(|cmd| {
        matches!(
            cmd,
            Command::Move { .. }
                | Command::Rotate { .. }
                | Command::Flip { .. }
                | Command::Duplicate { .. }
                | Command::PasteSpecial { .. }
                | Command::Align { .. }
                | Command::Distribute { .. }
                | Command::ApplySymmetry { .. }
        )
    });
    let inserts_overlays = commands.iter().any(|cmd| {
        matches!(
            cmd,
            Command::Object { classname, .. } if classname.eq_ignore_ascii_case("info_overlay")
        )
    });
    // Ground that is replaced by new ground, for example a flat floor that becomes terrain.
    let replaces = commands
        .iter()
        .any(|cmd| matches!(cmd, Command::Delete { .. }))
        && commands
            .iter()
            .any(|cmd| matches!(cmd, Command::Block { .. } | Command::StampSubtree { .. }));
    if !relocates && !inserts_overlays && !replaces {
        return;
    }
    let replaced = if replaces {
        overlays_on_removed_blocks(map, before)
    } else {
        BTreeSet::new()
    };
    let touched: BTreeSet<&str> = outcome
        .created_ids
        .iter()
        .chain(&outcome.modified_ids)
        .map(String::as_str)
        .collect();
    let live_sides: BTreeSet<u64> = if !relocates {
        map.blocks
            .iter()
            .chain(map.entities.iter().flat_map(|e| &e.blocks))
            .flat_map(|b| b.faces.iter().filter_map(|f| f.vmf_side_id))
            .collect()
    } else {
        BTreeSet::new()
    };
    let pending: Vec<usize> = map
        .entities
        .iter()
        .enumerate()
        .filter(|(_, e)| e.classname.eq_ignore_ascii_case("info_overlay"))
        .filter(|(_, e)| {
            let sides = overlay_side_ids(e);
            if !touched.contains(e.id.as_str()) {
                return replaced.contains(&e.id);
            }
            if relocates {
                !moved_with_its_faces(map, &sides, &touched)
            } else {
                sides.is_empty() || !sides.iter().any(|id| live_sides.contains(id))
            }
        })
        .map(|(i, _)| i)
        .collect();
    for index in pending {
        if let Some(frame) = OverlayFrame::from_entity(&map.entities[index])
            && let Some(sides) = bind_faces(map, &frame)
        {
            set_sides(&mut map.entities[index], sides);
        }
    }
}

/// Overlays that lay on blocks of `before` that `map` no longer has. New faces may already use the
/// side ids of those blocks, so the ids alone do not tell.
fn overlays_on_removed_blocks(map: &Map, before: &Map) -> BTreeSet<String> {
    fn blocks(m: &Map) -> impl Iterator<Item = &Block> {
        m.blocks
            .iter()
            .chain(m.entities.iter().flat_map(|e| &e.blocks))
    }
    let left: BTreeSet<&str> = blocks(map).map(|b| b.id.as_str()).collect();
    let removed: BTreeSet<u64> = blocks(before)
        .filter(|b| !left.contains(b.id.as_str()))
        .flat_map(|b| b.faces.iter().filter_map(|f| f.vmf_side_id))
        .collect();
    before
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("info_overlay"))
        .filter(|e| overlay_side_ids(e).iter().any(|id| removed.contains(id)))
        .map(|e| e.id.clone())
        .collect()
}

fn moved_with_its_faces(map: &Map, sides: &[u64], touched: &BTreeSet<&str>) -> bool {
    if sides.is_empty() {
        return false;
    }
    let mut open: BTreeSet<u64> = sides.iter().copied().collect();
    let owned = map
        .entities
        .iter()
        .flat_map(|e| e.blocks.iter().map(move |b| (e.id.as_str(), b)));
    for (owner, block) in map.blocks.iter().map(|b| (b.id.as_str(), b)).chain(owned) {
        if touched.contains(owner) || touched.contains(block.id.as_str()) {
            for face in &block.faces {
                if let Some(id) = face.vmf_side_id {
                    open.remove(&id);
                }
            }
        }
    }
    open.is_empty()
}

/// Returns the space-separated side IDs under `frame`, assigning new IDs where faces lack one.
fn bind_faces(map: &mut Map, frame: &OverlayFrame) -> Option<String> {
    let faces = faces_under_overlay(map, frame);
    if faces.is_empty() {
        return None;
    }
    let mut next = next_free_vmf_side_id(map);
    let mut ids = Vec::with_capacity(faces.len());
    for face_ref in faces {
        let block = match face_ref.entity_index {
            None => &mut map.blocks[face_ref.block_index],
            Some(entity) => &mut map.entities[entity].blocks[face_ref.block_index],
        };
        let id = *block.faces[face_ref.face_index]
            .vmf_side_id
            .get_or_insert_with(|| {
                next += 1;
                next - 1
            });
        ids.push(id.to_string());
    }
    Some(ids.join(" "))
}

fn set_sides(entity: &mut Entity, sides: String) {
    let key = entity
        .properties
        .keys()
        .find(|k| k.eq_ignore_ascii_case("sides"))
        .cloned()
        .unwrap_or_else(|| "sides".to_owned());
    entity.properties.insert(key, sides);
}

fn clean_material(raw: &str) -> Option<String> {
    let clean = raw.trim().replace('\\', "/");
    (!clean.is_empty()).then_some(clean)
}

fn check_size(size: [f64; 2], cmd: &'static str, exp: &'static str) -> Result<(), CommandError> {
    if size.iter().all(|v| v.is_finite() && *v > 0.0) {
        Ok(())
    } else {
        Err(invalid(cmd, "size must be two positive numbers", exp))
    }
}

fn check_angle(deg: f64, cmd: &'static str, exp: &'static str) -> Result<(), CommandError> {
    if deg.is_finite() {
        Ok(())
    } else {
        Err(invalid(cmd, "rotation_deg must be finite", exp))
    }
}
