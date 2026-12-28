use std::cell::OnceCell;
use std::collections::BTreeSet;

use omni_map::Map;

use crate::command::Command;
use crate::error::CommandError;
use crate::exec_73::exec_73;
use crate::exec_arch::exec_arch_shape;
use crate::exec_arrange::{exec_align, exec_center_origins, exec_distribute};
use crate::exec_array_clone::{exec_paste_special, exec_stamp_subtree};
use crate::exec_assets_71a::exec_assets_71a;
use crate::exec_bake_71b::exec_bake_71b;
use crate::exec_brush_entity::{exec_move_to_world, exec_tie_to_entity};
use crate::exec_commander_switch::exec_setup_commander_switch;
use crate::exec_csg::{exec_convex_merge, exec_hollow, exec_snap_vertices, exec_stamp_opening};
use crate::exec_disp::exec_displacement_cmd;
use crate::exec_dispatch_ext::{exec_block, exec_object, exec_room};
use crate::exec_empires_61b::exec_empires_61b;
use crate::exec_entity_ops::exec_convert_dynamic_lights;
use crate::exec_face_ops::{FaceEditParams, exec_face_edit, exec_surface_op, exec_wrap_face_uv};
use crate::exec_io_vis_cordon::{exec_set_connections, exec_set_cordon, exec_visgroup_op};
use crate::exec_modify::{
    exec_batch_set, exec_delete, exec_move, exec_rename, exec_set, exec_texture,
};
use crate::exec_motion::{exec_setup_launch_pad, exec_setup_lift};
use crate::exec_opt::exec_optimize_map;
use crate::exec_overlay_clip::exec_clip_block;
use crate::exec_overlays::exec_overlays;
use crate::exec_polygon::exec_polygon_block;
use crate::exec_recipes::exec_build_recipe;
use crate::exec_secret_weapons::{exec_setup_portal_pair, exec_setup_skybox_sync};
use crate::exec_shape::{
    exec_deform_block, exec_duplicate, exec_extrude_face, exec_fit_texture, exec_flip, exec_rotate,
};
use crate::exec_shape_terrain::exec_shape_terrain;
use crate::exec_world_63b::exec_world_63b;
use crate::exec_world_dressing::exec_world_dressing_cmd;
use crate::exec_zones_sym_62::exec_zones_sym_62;
use crate::history::ApplyOutcome;
use crate::ids::{canonical_map_hash, generate_id};

pub(crate) struct ExecContext<'a> {
    pub map: &'a mut Map,
    pub used_ids: &'a mut BTreeSet<String>,
    pub seq: u64,
    pub outcome: &'a mut ApplyOutcome,
    /// Hash of the map for new ids, taken once per batch: hashing a big map takes 20 ms.
    pub id_hash: &'a OnceCell<blake3::Hash>,
}

impl ExecContext<'_> {
    pub(crate) fn map_hash(&self) -> blake3::Hash {
        *self.id_hash.get_or_init(|| canonical_map_hash(self.map))
    }

    pub(crate) fn next_id_with_hash(
        &mut self,
        prefix: char,
        map_hash: &blake3::Hash,
        cmd_bytes: &[u8],
        sub_index: u32,
    ) -> String {
        generate_id(
            prefix,
            map_hash,
            cmd_bytes,
            self.seq,
            sub_index,
            self.used_ids,
        )
    }

    pub(crate) fn next_id(&mut self, prefix: char, cmd_bytes: &[u8], sub_index: u32) -> String {
        let map_hash = self.map_hash();
        self.next_id_with_hash(prefix, &map_hash, cmd_bytes, sub_index)
    }
}

pub(crate) fn execute_single(ctx: &mut ExecContext<'_>, cmd: &Command) -> Result<(), CommandError> {
    let cmd_bytes =
        serde_json::to_vec(cmd).map_err(|e| CommandError::Serialization(e.to_string()))?;
    match cmd {
        Command::Room {
            name,
            origin,
            size,
            wall_thickness,
            wall_material,
            floor_material,
            ceiling_material,
        } => exec_room(
            ctx,
            &cmd_bytes,
            name.as_deref(),
            origin,
            *size,
            *wall_thickness,
            wall_material.as_deref(),
            floor_material.as_deref(),
            ceiling_material.as_deref(),
        ),
        Command::Block { name, shape } => exec_block(ctx, &cmd_bytes, name.as_deref(), shape),
        Command::Object {
            name,
            classname,
            origin,
            properties,
            blocks,
            block_ids,
            connections,
        } => exec_object(
            ctx,
            &cmd_bytes,
            name.as_deref(),
            classname,
            origin.as_ref(),
            properties,
            blocks,
            block_ids,
            connections,
        ),
        Command::Set {
            target,
            properties,
            remove,
        } => exec_set(ctx, target, properties, remove),
        Command::Texture {
            target,
            material,
            face,
            u_offset,
            v_offset,
            u_scale,
            v_scale,
            rotation,
        } => exec_texture(
            ctx,
            target,
            material,
            face.as_ref(),
            *u_offset,
            *v_offset,
            *u_scale,
            *v_scale,
            *rotation,
        ),
        Command::Move {
            target,
            delta,
            to,
            texture_lock,
        } => exec_move(ctx, target, *delta, to.as_ref(), *texture_lock),
        Command::Rename { target, new_name } => exec_rename(ctx, target, new_name),
        Command::Delete { target } => exec_delete(ctx, target),
        Command::Rotate {
            target,
            pivot,
            axis,
            angle_deg,
        } => exec_rotate(ctx, target, pivot.as_ref(), *axis, *angle_deg),
        Command::Duplicate {
            target,
            offset,
            new_name,
        } => exec_duplicate(ctx, &cmd_bytes, target, *offset, new_name.as_deref()),
        Command::ExtrudeFace {
            target,
            face,
            delta,
            texture_lock,
            scale_lock,
        } => exec_extrude_face(ctx, target, face, *delta, *texture_lock, *scale_lock),
        Command::ClipBlock {
            target,
            plane_points,
            flip,
            cap_material,
            keep_both,
        } => exec_clip_block(
            ctx,
            &cmd_bytes,
            target,
            *plane_points,
            flip.unwrap_or(false),
            cap_material.as_deref(),
            *keep_both,
        ),
        Command::FitTexture {
            target,
            face,
            tex_size,
        } => exec_fit_texture(ctx, target, face.as_ref(), *tex_size),
        Command::DeformBlock { target, moves } => exec_deform_block(ctx, target, moves),
        Command::Flip {
            target,
            axis,
            pivot,
        } => exec_flip(ctx, target, *axis, pivot.as_ref()),
        Command::TieToEntity {
            targets,
            classname,
            name,
            properties,
            target_entity,
        } => exec_tie_to_entity(
            ctx,
            &cmd_bytes,
            targets,
            classname,
            name.as_deref(),
            properties,
            target_entity.as_deref(),
        ),
        Command::MoveToWorld { targets } => exec_move_to_world(ctx, targets),
        Command::Hollow {
            target,
            wall_thickness,
        } => exec_hollow(ctx, &cmd_bytes, target, *wall_thickness),
        Command::StampOpening {
            targets,
            cutter_id,
            cutter_box,
            delete_cutter,
            cap_material,
        } => exec_stamp_opening(
            ctx,
            &cmd_bytes,
            targets,
            cutter_id.as_deref(),
            *cutter_box,
            *delete_cutter,
            cap_material.as_deref(),
        ),
        Command::ConvexMerge { targets, new_name } => {
            exec_convex_merge(ctx, &cmd_bytes, targets, new_name.as_deref())
        }
        Command::SnapVertices {
            target,
            grid_hu,
            weld_tolerance,
            weld_to,
            vertices,
        } => exec_snap_vertices(
            ctx,
            target,
            *grid_hu,
            *weld_tolerance,
            weld_to.as_ref(),
            vertices,
        ),
        Command::Align {
            targets,
            axis,
            mode,
            reference,
        } => exec_align(ctx, targets, *axis, *mode, reference.as_deref()),
        Command::Distribute {
            targets,
            axis,
            equal_gaps,
        } => exec_distribute(ctx, targets, *axis, *equal_gaps),
        Command::CenterOrigins { targets } => exec_center_origins(ctx, targets),
        Command::ArchShape {
            name,
            origin,
            shape,
            yaw_deg,
            material,
            tie_to_detail,
        } => exec_arch_shape(
            ctx,
            &cmd_bytes,
            name.as_deref(),
            origin,
            shape,
            *yaw_deg,
            material.as_deref(),
            *tie_to_detail,
        ),
        Command::PolygonBlock {
            name,
            points_xy,
            z_min,
            z_max,
            material,
            tie_classname,
        } => exec_polygon_block(
            ctx,
            &cmd_bytes,
            name.as_deref(),
            points_xy,
            *z_min,
            *z_max,
            material.as_deref(),
            tie_classname.as_deref(),
        ),
        Command::BuildRecipe {
            name,
            recipe,
            origin,
            yaw_deg,
            width_hu,
            length_hu,
            height_hu,
            material,
        } => exec_build_recipe(
            ctx,
            &cmd_bytes,
            name.as_deref(),
            *recipe,
            origin,
            *yaw_deg,
            *width_hu,
            *length_hu,
            *height_hu,
            material.as_deref(),
        ),
        Command::FaceEdit {
            targets,
            material,
            u_scale,
            v_scale,
            u_offset,
            v_offset,
            rotation,
            align,
            justify,
            treat_as_one,
            lightmap_scale,
            smoothing_groups,
            hotspot,
            tex_size,
        } => exec_face_edit(
            ctx,
            targets,
            FaceEditParams {
                material: material.as_deref(),
                u_scale: *u_scale,
                v_scale: *v_scale,
                u_offset: *u_offset,
                v_offset: *v_offset,
                rotation: *rotation,
                align: *align,
                justify: *justify,
                treat_as_one: *treat_as_one,
                lightmap_scale: *lightmap_scale,
                smoothing_groups: *smoothing_groups,
                hotspot: *hotspot,
                tex_size: *tex_size,
            },
        ),
        Command::WrapFaceUv {
            source,
            target,
            planar,
        } => exec_wrap_face_uv(ctx, source, target, *planar),
        Command::SurfaceOp { op } => exec_surface_op(ctx, op),
        Command::BatchSet {
            targets,
            properties,
            remove,
        } => exec_batch_set(ctx, targets, properties, remove),
        Command::ConvertDynamicLights {
            targets,
            with_glow_sprite,
        } => exec_convert_dynamic_lights(ctx, &cmd_bytes, targets, *with_glow_sprite),
        Command::SetConnections {
            target,
            connections,
        } => exec_set_connections(ctx, target, connections),
        Command::VisgroupOp { op } => exec_visgroup_op(ctx, op),
        Command::SetCordon { active, min, max } => exec_set_cordon(ctx, *active, *min, *max),
        Command::PasteSpecial { .. } => exec_paste_special(ctx, &cmd_bytes, cmd),
        Command::StampSubtree { .. } => exec_stamp_subtree(ctx, &cmd_bytes, cmd),
        Command::CreateDisplacement { .. }
        | Command::SculptDisplacement { .. }
        | Command::SubdivideDisplacement { .. }
        | Command::StitchDisplacements { .. }
        | Command::CreateCaveShell { .. }
        | Command::SealDisplacementBacksides { .. }
        | Command::DowngradeDisplacementPower { .. }
        | Command::StitchTerrainToStructures { .. } => exec_displacement_cmd(ctx, &cmd_bytes, cmd),
        Command::ShapeTerrain(spec) => exec_shape_terrain(ctx, &cmd_bytes, spec),
        Command::GradeRoadSpline { .. }
        | Command::SprayProps { .. }
        | Command::ApplyBatchPropFades { .. }
        | Command::DressBaseArea { .. }
        | Command::CreateWaterVolume { .. }
        | Command::BindWaterCubemaps => exec_world_dressing_cmd(ctx, &cmd_bytes, cmd),
        Command::PlaceEmpiresTemplate { .. }
        | Command::RestrictBuildableRoofs { .. }
        | Command::SyncBiomeCamoSkin { .. } => exec_empires_61b(ctx, &cmd_bytes, cmd),
        Command::PlaceZone { .. }
        | Command::ApplySymmetry { .. }
        | Command::SwapSelectionBeNf { .. } => exec_zones_sym_62(ctx, &cmd_bytes, cmd),
        Command::Build3dSkyboxRing { .. }
        | Command::ApplyAtmosphereFinish { .. }
        | Command::PlaceVisHelpers { .. }
        | Command::ResizeMap { .. }
        | Command::PlaceWorldFx { .. } => exec_world_63b(ctx, &cmd_bytes, cmd),
        Command::PlaceMprefab(_)
        | Command::ReplaceBlockoutWithMprefab(_)
        | Command::HotReloadMprefab(_) => exec_assets_71a(ctx, &cmd_bytes, cmd),
        Command::BakeBrushesToProp(_)
        | Command::UnbakePropToBrushes(_)
        | Command::ApplyScaledPropBake(_) => exec_bake_71b(ctx, &cmd_bytes, cmd),
        Command::RebaseMap(_) | Command::ApplyBspRescue(_) => exec_73(ctx, cmd),
        Command::PlaceOverlay(_) | Command::EditOverlay(_) => exec_overlays(ctx, &cmd_bytes, cmd),
        Command::OptimizeMap(spec) => exec_optimize_map(ctx, &cmd_bytes, spec),
        Command::SetupSkyboxSync(spec) => exec_setup_skybox_sync(ctx, &cmd_bytes, spec),
        Command::SetupPortalPair(spec) => exec_setup_portal_pair(ctx, &cmd_bytes, spec),
        Command::SetupLift(spec) => exec_setup_lift(ctx, &cmd_bytes, spec),
        Command::SetupLaunchPad(spec) => exec_setup_launch_pad(ctx, &cmd_bytes, spec),
        Command::SetupCommanderSwitch(spec) => exec_setup_commander_switch(ctx, &cmd_bytes, spec),
        Command::Undo { .. } | Command::Redo { .. } => unreachable!("handled by History::apply"),
    }
}
