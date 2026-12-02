"""Parser-independent immutable structures for imported VMF scenes.

The model deliberately represents structure and provenance only.  It does
not contain Source geometry, engine paths, or game-specific interpretation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceRef:
    """Source location and structural identity for one imported object."""

    section_name: str
    object_id: str | None
    entity_id: str | None
    solid_id: str | None
    side_id: str | None
    occurrence: int
    line_start: int
    column_start: int
    line_end: int
    column_end: int

    def __post_init__(self) -> None:
        if self.occurrence < 0:
            raise ValueError("source occurrences must be non-negative")
        if min(self.line_start, self.column_start, self.line_end, self.column_end) < 1:
            raise ValueError("source positions are one-based")


@dataclass(frozen=True)
class ImportedProperty:
    """One ordered raw property from an imported VMF object."""

    key: str
    value: str
    source_ref: SourceRef


@dataclass(frozen=True)
class ImportedSide:
    """A structural side with direct fields and displacement provenance."""

    side_id: str | None
    properties: tuple[ImportedProperty, ...]
    source_ref: SourceRef
    displacement_refs: tuple[SourceRef, ...] = ()


@dataclass(frozen=True)
class ImportedSolid:
    """A structural solid with ordered direct properties and sides."""

    solid_id: str | None
    properties: tuple[ImportedProperty, ...]
    sides: tuple[ImportedSide, ...]
    source_ref: SourceRef


@dataclass(frozen=True)
class ImportedEntity:
    """An entity with raw properties and structural brush solids."""

    entity_id: str | None
    properties: tuple[ImportedProperty, ...]
    solids: tuple[ImportedSolid, ...]
    source_ref: SourceRef


@dataclass(frozen=True)
class ImportedWorld:
    """The single imported top-level world section."""

    world_id: str | None
    properties: tuple[ImportedProperty, ...]
    solids: tuple[ImportedSolid, ...]
    source_ref: SourceRef


@dataclass(frozen=True)
class UnsupportedSection:
    """Identity and provenance for content outside this phase's model."""

    name: str
    parent_kind: str
    source_ref: SourceRef
    reason: str


@dataclass(frozen=True)
class ImportedMapScene:
    """Minimal neutral imported scene produced by the VMF reader."""

    world: ImportedWorld
    entities: tuple[ImportedEntity, ...]
    unsupported_sections: tuple[UnsupportedSection, ...]


__all__ = [
    "ImportedEntity",
    "ImportedMapScene",
    "ImportedProperty",
    "ImportedSide",
    "ImportedSolid",
    "ImportedWorld",
    "SourceRef",
    "UnsupportedSection",
]
