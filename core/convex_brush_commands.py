"""Pure-core atomic commands for ``ProjectState.convex_brushes`` (Etappe 3A.1).

Keeps ``core/commands.py`` free of bloat while providing 1-Undo immutable transitions
for procedural convex brushes (preserving ``terrain_result`` because ``convex_brushes``
sit strictly outside ``generation_inputs``).

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

from .brush_entities import (
    BrushEntityRecord,
    DEFAULT_TIE_BRUSH_CLASSNAME,
    move_brushes_to_world,
    prune_orphaned_brush_entities,
    tie_brushes_to_entity,
    translate_brush_entities_for_moved_brushes,
    update_brush_entity,
)
from .convex_brush import (
    BrushTargetClass,
    ConvexBrush,
    remove_convex_brushes,
    upsert_convex_brush,
)
from .errors import StateValidationError, ValidationIssue
from .layout import SymmetryMode
from .project_state import ProjectState
from .symmetry.convex_brushes import mirror_convex_brushes
from .validation import ensure_valid


def _invalid(path: str, code: str, message: str) -> StateValidationError:
    return StateValidationError((ValidationIssue(code, path, message),))


@dataclass(frozen=True)
class AddConvexBrushes:
    """Add one or more :class:`ConvexBrush` instances (optionally with active symmetry partners)."""

    brushes: tuple[ConvexBrush, ...]
    mirror: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        if not self.brushes:
            return state
        cur = state.convex_brushes
        for brush in self.brushes:
            cur = upsert_convex_brush(cur, brush)
            if self.mirror and state.symmetry_mode is not SymmetryMode.OFF:
                for partner in mirror_convex_brushes(brush, state.symmetry_mode, cur):
                    cur = upsert_convex_brush(cur, partner)
        return ensure_valid(replace(state, convex_brushes=cur))


@dataclass(frozen=True)
class UpdateConvexBrush:
    """Replace an existing :class:`ConvexBrush` by ``brush_id``."""

    brush: ConvexBrush

    def apply(self, state: ProjectState) -> ProjectState:
        if not any(b.brush_id == self.brush.brush_id for b in state.convex_brushes):
            raise _invalid("convex_brushes", "not_found", f"convex brush {self.brush.brush_id!r} not found")
        nxt = upsert_convex_brush(state.convex_brushes, self.brush)
        return ensure_valid(replace(state, convex_brushes=nxt))


@dataclass(frozen=True)
class MoveConvexBrush:
    """Translate a :class:`ConvexBrush` by ``(dx, dy, dz)`` with Texture-Lock."""

    brush_id: str
    dx: float
    dy: float
    dz: float
    texture_lock: bool = True

    def apply(self, state: ProjectState) -> ProjectState:
        target = next((b for b in state.convex_brushes if b.brush_id == self.brush_id), None)
        if target is None:
            raise _invalid("convex_brushes", "not_found", f"convex brush {self.brush_id!r} not found")
        moved = target.translated(self.dx, self.dy, self.dz, texture_lock=self.texture_lock)
        nxt_brushes = upsert_convex_brush(state.convex_brushes, moved)
        nxt_ents = translate_brush_entities_for_moved_brushes(
            (self.brush_id,), state.convex_brushes, state.brush_entities, self.dx, self.dy, self.dz
        )
        return ensure_valid(replace(state, convex_brushes=nxt_brushes, brush_entities=nxt_ents))


@dataclass(frozen=True)
class RotateConvexBrush:
    """Rotate a :class:`ConvexBrush` around its center (or explicit pivot) with Texture-Lock."""

    brush_id: str
    angles_pyr: tuple[float, float, float]
    pivot: tuple[float, float, float] | None = None
    texture_lock: bool = True

    def apply(self, state: ProjectState) -> ProjectState:
        target = next((b for b in state.convex_brushes if b.brush_id == self.brush_id), None)
        if target is None:
            raise _invalid("convex_brushes", "not_found", f"convex brush {self.brush_id!r} not found")
        rotated = target.rotated(self.angles_pyr, pivot=self.pivot, texture_lock=self.texture_lock)
        return ensure_valid(replace(state, convex_brushes=upsert_convex_brush(state.convex_brushes, rotated)))


@dataclass(frozen=True)
class SetConvexBrushMaterial:
    """Apply a Source material to one face (``face_index``) or the entire brush."""

    brush_id: str
    material: str
    face_index: int | None = None
    preserve_nodraw: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        target = next((b for b in state.convex_brushes if b.brush_id == self.brush_id), None)
        if target is None:
            raise _invalid("convex_brushes", "not_found", f"convex brush {self.brush_id!r} not found")
        if self.face_index is not None:
            updated = target.with_face_material(self.face_index, self.material)
        else:
            updated = target.with_all_materials(self.material, preserve_nodraw=self.preserve_nodraw)
        return ensure_valid(replace(state, convex_brushes=upsert_convex_brush(state.convex_brushes, updated)))


@dataclass(frozen=True)
class SetConvexBrushTargetClass:
    """Change a brush's Source export role (``func_detail`` vs ``worldspawn``)."""

    brush_id: str
    target_class: BrushTargetClass

    def apply(self, state: ProjectState) -> ProjectState:
        target = next((b for b in state.convex_brushes if b.brush_id == self.brush_id), None)
        if target is None:
            raise _invalid("convex_brushes", "not_found", f"convex brush {self.brush_id!r} not found")
        updated = target.with_target_class(self.target_class)
        return ensure_valid(replace(state, convex_brushes=upsert_convex_brush(state.convex_brushes, updated)))


@dataclass(frozen=True)
class RemoveConvexBrush:
    """Remove one :class:`ConvexBrush` by ID."""

    brush_id: str

    def apply(self, state: ProjectState) -> ProjectState:
        nxt = remove_convex_brushes(state.convex_brushes, (self.brush_id,))
        if len(nxt) == len(state.convex_brushes):
            raise _invalid("convex_brushes", "not_found", f"convex brush {self.brush_id!r} not found")
        nxt_ents = prune_orphaned_brush_entities(nxt, state.brush_entities)
        return ensure_valid(replace(state, convex_brushes=nxt, brush_entities=nxt_ents))


@dataclass(frozen=True)
class RemoveConvexBrushes:
    """Remove one or more :class:`ConvexBrush` instances in 1 atomic Undo step."""

    brush_ids: tuple[str, ...]

    def apply(self, state: ProjectState) -> ProjectState:
        if not self.brush_ids:
            return state
        nxt = remove_convex_brushes(state.convex_brushes, self.brush_ids)
        if len(nxt) == len(state.convex_brushes):
            return state
        nxt_ents = prune_orphaned_brush_entities(nxt, state.brush_entities)
        return ensure_valid(replace(state, convex_brushes=nxt, brush_entities=nxt_ents))


@dataclass(frozen=True)
class ClearConvexBrushes:
    """Remove all :class:`ConvexBrush` instances from the project."""

    def apply(self, state: ProjectState) -> ProjectState:
        if not state.convex_brushes and not state.brush_entities:
            return state
        return ensure_valid(replace(state, convex_brushes=(), brush_entities=()))


@dataclass(frozen=True)
class ReplaceConvexBrushes:
    """Atomically replace ``convex_brushes`` (and optionally ``brush_entities`` / ``added_entities``) in 1 Undo step."""

    brushes: tuple[ConvexBrush, ...]
    brush_entities: tuple[BrushEntityRecord, ...] | None = None
    added_entities: tuple[object, ...] | None = None

    def apply(self, state: ProjectState) -> ProjectState:
        nxt_brushes = tuple(self.brushes)
        nxt_ents = (
            prune_orphaned_brush_entities(nxt_brushes, state.brush_entities)
            if self.brush_entities is None
            else prune_orphaned_brush_entities(nxt_brushes, self.brush_entities)
        )
        nxt_added = state.added_entities if self.added_entities is None else tuple(self.added_entities)
        return ensure_valid(
            replace(state, convex_brushes=nxt_brushes, brush_entities=nxt_ents, added_entities=nxt_added)
        )


@dataclass(frozen=True)
class ReplaceAddedEntities:
    """Atomically replace ``ProjectState.added_entities`` in 1 Undo step."""

    added_entities: tuple[object, ...]

    def apply(self, state: ProjectState) -> ProjectState:
        return ensure_valid(replace(state, added_entities=tuple(self.added_entities)))


@dataclass(frozen=True)
class TieBrushesToEntity:
    """Tie ``1..N`` brushes to a new or co-selected :class:`BrushEntityRecord` (``Ctrl+T``)."""

    brush_ids: tuple[str, ...]
    classname: str = DEFAULT_TIE_BRUSH_CLASSNAME
    properties: tuple[tuple[str, str], ...] | None = None
    origin_hu: tuple[float, float, float] | None = None
    connections: tuple[tuple[str, str], ...] | None = None
    target_entity_id: str | None = None
    apply_tool_material: bool = False
    explicit_classname: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        nxt_b, nxt_e, _rec = tie_brushes_to_entity(
            state.convex_brushes,
            state.brush_entities,
            self.brush_ids,
            classname=self.classname,
            properties=self.properties,
            origin_hu=self.origin_hu,
            connections=self.connections,
            target_entity_id=self.target_entity_id,
            apply_tool_material=self.apply_tool_material,
            explicit_classname=self.explicit_classname,
        )
        return ensure_valid(replace(state, convex_brushes=nxt_b, brush_entities=nxt_e))


@dataclass(frozen=True)
class MoveBrushesToWorld:
    """Detach selected brushes (or an entire brush entity) back to ``worldspawn`` (``Ctrl+Shift+W``)."""

    brush_ids: tuple[str, ...] = ()
    brush_entity_id: str | None = None

    def apply(self, state: ProjectState) -> ProjectState:
        nxt_b, nxt_e, _det = move_brushes_to_world(
            state.convex_brushes,
            state.brush_entities,
            brush_ids=self.brush_ids,
            brush_entity_id=self.brush_entity_id,
        )
        return ensure_valid(replace(state, convex_brushes=nxt_b, brush_entities=nxt_e))


@dataclass(frozen=True)
class UpdateBrushEntity:
    """Modify an existing :class:`BrushEntityRecord` in 1 atomic Undo step."""

    brush_entity_id: str
    classname: str | None = None
    properties: tuple[tuple[str, str], ...] | None = None
    replace_properties: bool = False
    origin_hu: tuple[float, float, float] | None = None
    update_origin: bool = False
    connections: tuple[tuple[str, str], ...] | None = None
    add_brush_ids: tuple[str, ...] = ()
    remove_brush_ids: tuple[str, ...] = ()
    apply_tool_material: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        kwargs: dict[str, object] = {}
        if self.update_origin:
            kwargs["origin_hu"] = self.origin_hu
        nxt_b, nxt_e, _rec = update_brush_entity(
            state.convex_brushes,
            state.brush_entities,
            self.brush_entity_id,
            classname=self.classname,
            properties=self.properties,
            replace_properties=self.replace_properties,
            connections=self.connections,
            add_brush_ids=self.add_brush_ids,
            remove_brush_ids=self.remove_brush_ids,
            apply_tool_material=self.apply_tool_material,
            **kwargs,  # type: ignore[arg-type]
        )
        return ensure_valid(replace(state, convex_brushes=nxt_b, brush_entities=nxt_e))


@dataclass(frozen=True)
class SnapTerrainToBrushes:
    """Conform procedural terrain seamlessly underneath ``1..N`` brushes in 1 atomic Undo step."""

    brush_ids: tuple[str, ...]
    skirt_width_hu: float = 320.0
    embed_offset_hu: float = 3.0
    min_surface_clearance_hu: float = 2.0
    falloff: str = "smoothstep"
    max_slope_deg: float | None = None
    paint_seam_alpha: bool = True
    reground_props: bool = True
    mirror: bool = False

    def apply(self, state: ProjectState) -> ProjectState:
        from .brush_auto_foundation import apply_brush_auto_foundation_procedural

        if not self.brush_ids:
            raise _invalid("convex_brushes", "empty_selection", "expected at least one brush_id")
        try:
            nxt, _res = apply_brush_auto_foundation_procedural(
                state,
                self.brush_ids,
                skirt_width_hu=self.skirt_width_hu,
                embed_offset_hu=self.embed_offset_hu,
                min_surface_clearance_hu=self.min_surface_clearance_hu,
                falloff=self.falloff,  # type: ignore[arg-type]
                max_slope_deg=self.max_slope_deg,
                paint_seam_alpha=self.paint_seam_alpha,
                reground_props=self.reground_props,
                mirror=self.mirror,
            )
        except ValueError as exc:
            raise _invalid("convex_brushes", "invalid_auto_foundation", str(exc)) from exc
        return ensure_valid(nxt)


@dataclass(frozen=True)
class ReplaceBlockoutWithModel:
    """Replace ``1..N`` blockout brushes with a ``.mprefab`` + Auto-VIS-Sealer in 1 atomic Undo step."""

    brush_ids: tuple[str, ...]
    definition: object  # MprefabDefinition
    sealer_mode: str = "worldspawn_vis_nodraw"
    inset_hu: float = 16.0
    scale: float = 1.0
    yaw_degrees: float = 0.0
    anchor_override_hu: tuple[float, float, float] | None = None
    label: str = ""
    terrain_result: object | None = None

    def apply(self, state: ProjectState) -> ProjectState:
        from .blockout_vis_sealer import BlockoutSealerError, apply_replace_blockout_with_model_procedural

        if not self.brush_ids:
            raise _invalid("convex_brushes", "empty_selection", "expected at least one brush_id")
        try:
            nxt, _res = apply_replace_blockout_with_model_procedural(
                state,
                self.brush_ids,
                self.definition,  # type: ignore[arg-type]
                sealer_mode=self.sealer_mode,  # type: ignore[arg-type]
                inset_hu=self.inset_hu,
                scale=self.scale,
                yaw_degrees=self.yaw_degrees,
                anchor_override_hu=self.anchor_override_hu,
                label=self.label,
                terrain_result=self.terrain_result,
            )
        except (BlockoutSealerError, ValueError) as exc:
            raise _invalid("convex_brushes", "invalid_blockout_replace", str(exc)) from exc
        return ensure_valid(nxt)


def upsert_convex_brushes_in_state(
    state: ProjectState,
    brushes: Sequence[ConvexBrush],
) -> ProjectState:
    cur = state.convex_brushes
    for b in brushes:
        cur = upsert_convex_brush(cur, b)
    return ensure_valid(replace(state, convex_brushes=cur))


__all__ = [
    "AddConvexBrushes",
    "ClearConvexBrushes",
    "MoveBrushesToWorld",
    "MoveConvexBrush",
    "RemoveConvexBrush",
    "RemoveConvexBrushes",
    "ReplaceAddedEntities",
    "ReplaceBlockoutWithModel",
    "ReplaceConvexBrushes",
    "RotateConvexBrush",
    "SetConvexBrushMaterial",
    "SetConvexBrushTargetClass",
    "SnapTerrainToBrushes",
    "TieBrushesToEntity",
    "UpdateBrushEntity",
    "UpdateConvexBrush",
    "upsert_convex_brushes_in_state",
]
