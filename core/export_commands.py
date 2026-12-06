"""Pure immutable core commands for Wave-1 export, VIS, map-config, and cubemap settings.

Kept in a dedicated module to avoid growing ``core/commands.py``.  All commands
operate strictly outside ``generation_inputs`` so changing export offsets,
terrain VIS blockers, map config text, or automatic cubemap placement never
invalidates a committed heightfield.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .errors import StateValidationError, ValidationIssue
from .project_state import ProjectState
from .validation import ensure_valid


def _invalid(path: str, code: str, message: str) -> StateValidationError:
    return StateValidationError((ValidationIssue(code, path, message),))


@dataclass(frozen=True)
class SetExportZOffset:
    """Change the Source VMF export vertical Z offset (HU) without invalidating terrain."""

    export_z_offset_hu: float

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if isinstance(self.export_z_offset_hu, bool) or not isinstance(self.export_z_offset_hu, (int, float)):
            raise _invalid("export_z_offset_hu", "invalid_export_setting", "must be a finite number")
        return ensure_valid(replace(state, export_z_offset_hu=float(self.export_z_offset_hu)))


@dataclass(frozen=True)
class SetTerrainVisBlockers:
    """Toggle buried ``tools/toolsnodraw`` VIS blockers for regular terrain VMF export."""

    enabled: bool

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.enabled, bool):
            raise _invalid("enable_terrain_vis_blockers", "invalid_export_setting", "must be a bool")
        return ensure_valid(replace(state, enable_terrain_vis_blockers=self.enabled))


@dataclass(frozen=True)
class SetMapConfig:
    """Set custom Empires map config text (written to ``cfg/maps/<mapname>.cfg`` on export/deploy)."""

    map_config_text: str

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.map_config_text, str):
            raise _invalid("map_config_text", "invalid_map_config", "must be a string")
        normalized = self.map_config_text.replace("\r\n", "\n").replace("\r", "\n")
        return ensure_valid(replace(state, map_config_text=normalized))


@dataclass(frozen=True)
class SetAutoCubemaps:
    """Toggle automatic ``env_cubemap`` placement & procedural fallback cubemap handling."""

    enabled: bool

    def apply(self, state: ProjectState) -> ProjectState:
        ensure_valid(state)
        if not isinstance(self.enabled, bool):
            raise _invalid("auto_cubemaps_enabled", "invalid_export_setting", "must be a bool")
        return ensure_valid(replace(state, auto_cubemaps_enabled=self.enabled))


__all__ = [
    "SetAutoCubemaps",
    "SetExportZOffset",
    "SetMapConfig",
    "SetTerrainVisBlockers",
]
