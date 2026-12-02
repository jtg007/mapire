"""Qt-free single-project and multi-project texture batch search/replace engine.

Supports global and per-zone replacement across ``TextureSlots``, with a strict
read-only dry-run preview before any ``.project.json`` file is atomically overwritten.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Sequence

from .errors import CoreError, SerializationError
from .project_state import ProjectState
from .serialization import load_project, save_project
from .texture_settings import (
    TextureSettings,
    is_valid_material_name,
    normalize_material_name,
)


class TextureBatchZone(str, Enum):
    """Target zone for texture search-and-replace."""

    ALL = "ALL"
    MAIN_TERRAIN = "MAIN_TERRAIN"
    PATHS_AND_BASES = "PATHS_AND_BASES"
    SKYBOX_3D = "SKYBOX_3D"
    TRACK_OVERLAY = "TRACK_OVERLAY"
    BORDER = "BORDER"
    DECALS = "DECALS"


@dataclass(frozen=True)
class TextureReplaceRule:
    """One search-and-replace rule.

    ``find_material`` may be ``"*"`` (or empty) to match every entry in the
    targeted zone (setting/overriding even slots that were still on default when
    a specific single slot zone is chosen).  ``replace_material=None`` resets
    matched slots back to profile default / auto.
    """

    find_material: str
    replace_material: str | None
    zone: TextureBatchZone = TextureBatchZone.ALL

    def __post_init__(self) -> None:
        raw_find = (self.find_material or "").strip()
        if raw_find in ("", "*"):
            object.__setattr__(self, "find_material", "*")
        else:
            object.__setattr__(self, "find_material", normalize_material_name(raw_find))
        if self.replace_material is not None:
            cleaned = self.replace_material.strip()
            if not cleaned:
                object.__setattr__(self, "replace_material", None)
            elif not is_valid_material_name(cleaned):
                raise CoreError(f"Invalid replacement material name: {self.replace_material!r}")
            else:
                object.__setattr__(self, "replace_material", normalize_material_name(cleaned))


@dataclass(frozen=True)
class TextureBatchChange:
    """One recorded material substitution for dry-run preview or summary."""

    zone: TextureBatchZone
    field_label: str
    old_material: str | None
    new_material: str | None


@dataclass(frozen=True)
class ProjectBatchPreview:
    """Dry-run or applied batch outcome for one project."""

    path: Path | None
    map_name: str
    changes: tuple[TextureBatchChange, ...] = ()
    error: str | None = None
    written: bool = False

    @property
    def modified(self) -> bool:
        return bool(self.changes) and self.error is None


_SLOT_ZONES: tuple[tuple[TextureBatchZone, str, str], ...] = (
    (TextureBatchZone.MAIN_TERRAIN, "main_material", "Main Terrain"),
    (TextureBatchZone.PATHS_AND_BASES, "path_material", "Paths & Bases"),
    (TextureBatchZone.SKYBOX_3D, "skybox_3d_material", "3D Skybox"),
    (TextureBatchZone.TRACK_OVERLAY, "track_overlay_material", "Track Overlay"),
    (TextureBatchZone.BORDER, "border_material", "Border"),
)


def _matches(current: str | None, find_material: str, *, allow_none_wildcard: bool) -> bool:
    if find_material == "*":
        return allow_none_wildcard or current is not None
    if current is None:
        return False
    return normalize_material_name(current) == find_material


def apply_texture_batch_to_state(
    state: ProjectState,
    rule: TextureReplaceRule,
) -> tuple[ProjectState, tuple[TextureBatchChange, ...]]:
    """Apply ``rule`` to ``state`` purely (no I/O) and return ``(new_state, changes)``."""

    current_textures = state.textures if state.textures is not None else TextureSettings()
    slots = current_textures.slots
    changes: list[TextureBatchChange] = []
    slot_updates: dict[str, object] = {}

    for zone, attr, label in _SLOT_ZONES:
        if rule.zone not in (TextureBatchZone.ALL, zone):
            continue
        old_val = getattr(slots, attr)
        allow_none = rule.zone is zone and rule.replace_material is not None
        if _matches(old_val, rule.find_material, allow_none_wildcard=allow_none):
            if old_val != rule.replace_material:
                slot_updates[attr] = rule.replace_material
                changes.append(TextureBatchChange(zone, label, old_val, rule.replace_material))

    if rule.zone in (TextureBatchZone.ALL, TextureBatchZone.DECALS) and slots.decal_materials is not None:
        new_decals: list[str] = []
        decals_changed = False
        for idx, mat in enumerate(slots.decal_materials):
            if _matches(mat, rule.find_material, allow_none_wildcard=False):
                if rule.replace_material is None:
                    decals_changed = True
                    changes.append(TextureBatchChange(TextureBatchZone.DECALS, f"Decal #{idx + 1}", mat, None))
                elif rule.replace_material != mat:
                    decals_changed = True
                    new_decals.append(rule.replace_material)
                    changes.append(
                        TextureBatchChange(TextureBatchZone.DECALS, f"Decal #{idx + 1}", mat, rule.replace_material)
                    )
                else:
                    new_decals.append(mat)
            else:
                new_decals.append(mat)
        if decals_changed:
            slot_updates["decal_materials"] = tuple(new_decals) if new_decals else None

    if not changes:
        return state, ()

    new_slots = replace(slots, **slot_updates) if slot_updates else slots
    new_textures: TextureSettings | None = replace(
        current_textures,
        slots=new_slots,
        preset_key=None if slot_updates else current_textures.preset_key,
    )
    if new_textures.is_empty():
        new_textures = None
    return replace(state, textures=new_textures), tuple(changes)


def preview_batch_projects(
    paths: Sequence[str | Path],
    rule: TextureReplaceRule,
) -> tuple[ProjectBatchPreview, ...]:
    """Read-only dry-run across multiple ``.project.json`` files (never writes to disk)."""

    results: list[ProjectBatchPreview] = []
    for raw_path in paths:
        path = Path(raw_path)
        try:
            state = load_project(path)
            _new_state, changes = apply_texture_batch_to_state(state, rule)
            results.append(ProjectBatchPreview(path=path, map_name=state.map_name or path.stem, changes=changes))
        except (CoreError, SerializationError, OSError, ValueError) as error:
            results.append(ProjectBatchPreview(path=path, map_name=path.stem, error=str(error)))
    return tuple(results)


def apply_batch_projects(
    paths: Sequence[str | Path],
    rule: TextureReplaceRule,
) -> tuple[ProjectBatchPreview, ...]:
    """Apply ``rule`` across multiple ``.project.json`` files using atomic ``save_project``."""

    results: list[ProjectBatchPreview] = []
    for raw_path in paths:
        path = Path(raw_path)
        try:
            state = load_project(path)
            new_state, changes = apply_texture_batch_to_state(state, rule)
            written = False
            if changes:
                save_project(new_state, path)
                written = True
            results.append(
                ProjectBatchPreview(
                    path=path,
                    map_name=state.map_name or path.stem,
                    changes=changes,
                    written=written,
                )
            )
        except (CoreError, SerializationError, OSError, ValueError) as error:
            results.append(ProjectBatchPreview(path=path, map_name=path.stem, error=str(error), written=False))
    return tuple(results)


__all__ = [
    "ProjectBatchPreview",
    "TextureBatchChange",
    "TextureBatchZone",
    "TextureReplaceRule",
    "apply_batch_projects",
    "apply_texture_batch_to_state",
    "preview_batch_projects",
]
