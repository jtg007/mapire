"""Pure immutable core commands for V2 prop zones, foliage erase strokes, and batch props.

Kept in a dedicated module to avoid growing ``core/commands.py``.  All commands
operate strictly outside ``generation_inputs`` so editing foliage zones, erasing
foliage, or spraying props never invalidates a committed heightfield.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .errors import StateValidationError, ValidationIssue
from .layout import ManualProp
from .project_state import ProjectState
from .prop_zones import FoliageEraseStroke, PropZone
from .texture_paint import TexturePaintStroke
from .texture_settings import TextureSettings
from .validation import ensure_valid


def _invalid(path: str, code: str, message: str) -> StateValidationError:
    return StateValidationError((ValidationIssue(code, path, message),))


def _missing(entity: str, entity_id: str) -> StateValidationError:
    return StateValidationError((ValidationIssue("not_found", entity_id, f"{entity} does not exist"),))


@dataclass(frozen=True)
class AddPropZones:
    """Append one or more V2 polygon prop zones (forest, bush, rock, exclusion)."""

    zones: tuple[PropZone, ...]

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not self.zones:
            return state
        for idx, zone in enumerate(self.zones):
            if not isinstance(zone, PropZone):
                raise _invalid(f"zones[{idx}]", "invalid_type", "expected PropZone")
        return ensure_valid(replace(state, prop_zones=state.prop_zones + tuple(self.zones)))


@dataclass(frozen=True)
class RemovePropZone:
    """Remove one V2 polygon prop zone by ``zone_id``."""

    zone_id: str

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not any(z.zone_id == self.zone_id for z in state.prop_zones):
            raise _missing("prop_zone", f"prop_zones[{self.zone_id}]")
        kept = tuple(z for z in state.prop_zones if z.zone_id != self.zone_id)
        return ensure_valid(replace(state, prop_zones=kept))


@dataclass(frozen=True)
class ClearPropZones:
    """Remove all V2 polygon prop zones."""

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not state.prop_zones:
            return state
        return ensure_valid(replace(state, prop_zones=()))


@dataclass(frozen=True)
class AddFoliageEraseStrokes:
    """Append non-destructive foliage-erase brush strokes."""

    strokes: tuple[FoliageEraseStroke, ...]

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not self.strokes:
            return state
        for idx, stroke in enumerate(self.strokes):
            if not isinstance(stroke, FoliageEraseStroke):
                raise _invalid(f"strokes[{idx}]", "invalid_type", "expected FoliageEraseStroke")
        return ensure_valid(
            replace(state, foliage_erase_strokes=state.foliage_erase_strokes + tuple(self.strokes))
        )


@dataclass(frozen=True)
class ClearFoliageEraseStrokes:
    """Clear all non-destructive foliage-erase brush strokes."""

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not state.foliage_erase_strokes:
            return state
        return ensure_valid(replace(state, foliage_erase_strokes=()))


@dataclass(frozen=True)
class AddManualProps:
    """Atomically add a batch of manual props (Prop Spray Brush or 4-way symmetric placement)."""

    props: tuple[ManualProp, ...]

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not self.props:
            return state
        for idx, prop in enumerate(self.props):
            if not isinstance(prop, ManualProp):
                raise _invalid(f"props[{idx}]", "invalid_type", "expected ManualProp")
        return ensure_valid(replace(state, manual_props=state.manual_props + tuple(self.props)))


@dataclass(frozen=True)
class AddTexturePaintStrokes:
    """Append non-destructive texture-alpha paint strokes without invalidating terrain heights."""

    strokes: tuple[TexturePaintStroke, ...]

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not self.strokes:
            return state
        for idx, stroke in enumerate(self.strokes):
            if not isinstance(stroke, TexturePaintStroke):
                raise _invalid(f"strokes[{idx}]", "invalid_type", "expected TexturePaintStroke")
        base_tex = state.textures if state.textures is not None else TextureSettings()
        updated = replace(base_tex, paint_strokes=base_tex.paint_strokes + tuple(self.strokes))
        return ensure_valid(replace(state, textures=updated))


@dataclass(frozen=True)
class ClearTexturePaintStrokes:
    """Clear all non-destructive texture-alpha paint strokes without invalidating terrain heights."""

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if state.textures is None or not state.textures.paint_strokes:
            return state
        updated = replace(state.textures, paint_strokes=())
        return ensure_valid(replace(state, textures=None if updated.is_empty() else updated))


__all__ = [
    "AddFoliageEraseStrokes",
    "AddManualProps",
    "AddPropZones",
    "AddTexturePaintStrokes",
    "ClearFoliageEraseStrokes",
    "ClearPropZones",
    "ClearTexturePaintStrokes",
    "RemovePropZone",
]
