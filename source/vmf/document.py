"""Minimal immutable VMF structures used by the Phase-7 terrain writer."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

_CTRL_RE = re.compile(r"[\x00-\x08\x0a-\x1f]")


def _safe_text(value: object, name: str, *, allow_quotes: bool = False) -> str:
    text = value if isinstance(value, str) else str(value)
    if not text or (not allow_quotes and '"' in text) or "\n" in text or "\r" in text:
        raise ValueError(f"{name} must be a non-empty VMF-safe string")
    if _CTRL_RE.search(text) is not None:
        raise ValueError(f"{name} must not contain control characters")
    return text


def _properties(
    value: object,
    name: str,
    *,
    allow_value_quotes: bool = False,
) -> tuple[tuple[str, str], ...]:
    if value is None:
        return ()
    try:
        pairs = tuple(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an iterable of key/value pairs") from error
    normalized: list[tuple[str, str]] = []
    keys: set[str] = set()
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"{name} must contain two-item key/value pairs")
        key = _safe_text(pair[0], f"{name}.key")
        value_text = _safe_text(pair[1], f"{name}.{key}", allow_quotes=allow_value_quotes)
        if key in keys:
            raise ValueError(f"{name} contains duplicate key {key!r}")
        keys.add(key)
        normalized.append((key, value_text))
    return tuple(normalized)


def _finite(value: float, name: str) -> float:
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


@dataclass(frozen=True)
class Point3D:
    """A world-space point stored in Source's X/Y/Z coordinate convention."""

    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _finite(self.x, "x"))
        object.__setattr__(self, "y", _finite(self.y, "y"))
        object.__setattr__(self, "z", _finite(self.z, "z"))


@dataclass(frozen=True)
class VersionInfo:
    """The stable, minimal VMF version metadata emitted by this writer."""

    editorversion: str = "400"
    editorbuild: str = "0"
    mapversion: str = "1"
    formatversion: str = "100"
    prefab: str = "0"


@dataclass(frozen=True)
class DisplacementInfo:
    """The displacement data attached to one planar top side.

    Rows are ordered from increasing world Y; values within a row are ordered
    from increasing world X.  With the vertical normal used here, each
    distance is the absolute World-HU Z value above the shared Z=0 brush top.
    """

    power: int
    start_position: Point3D
    normals: tuple[tuple[Point3D, ...], ...]
    distances: tuple[tuple[float, ...], ...]
    flags: int = 0
    elevation: float = 0.0
    subdiv: int = 0
    alphas: tuple[tuple[int, ...], ...] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.power, bool) or not isinstance(self.power, int) or self.power < 1:
            raise ValueError("power must be a positive integer")
        dimension = 2**self.power + 1
        if len(self.normals) != dimension or any(len(row) != dimension for row in self.normals):
            raise ValueError("normals must match the displacement power dimension")
        if len(self.distances) != dimension or any(len(row) != dimension for row in self.distances):
            raise ValueError("distances must match the displacement power dimension")
        isfinite = math.isfinite
        for row in self.distances:
            for distance in row:
                if not isfinite(distance):
                    raise ValueError("distance must be finite")
        if self.alphas is not None:
            if len(self.alphas) != dimension or any(len(row) != dimension for row in self.alphas):
                raise ValueError("alphas must match the displacement power dimension")
            for row in self.alphas:
                for alpha in row:
                    if type(alpha) is not int or alpha < 0 or alpha > 255:
                        if isinstance(alpha, bool) or not isinstance(alpha, int) or alpha < 0 or alpha > 255:
                            raise ValueError("alphas must contain integers in [0, 255]")
        object.__setattr__(self, "elevation", _finite(self.elevation, "elevation"))


@dataclass(frozen=True)
class Side:
    """A single brush side; only a top side optionally owns a displacement."""

    vmf_id: int
    plane: tuple[Point3D, Point3D, Point3D]
    material: str
    uaxis: str = "[1 0 0 0] 0.25"
    vaxis: str = "[0 -1 0 0] 0.25"
    rotation: int = 0
    lightmapscale: int = 16
    smoothing_groups: int = 0
    displacement: DisplacementInfo | None = None

    def __post_init__(self) -> None:
        if isinstance(self.vmf_id, bool) or not isinstance(self.vmf_id, int) or self.vmf_id < 1:
            raise ValueError("vmf_id must be a positive integer")
        if len(self.plane) != 3:
            raise ValueError("plane must contain exactly three points")
        if not isinstance(self.material, str) or not self.material.strip():
            raise ValueError("material must be a non-empty string")


@dataclass(frozen=True)
class Solid:
    """A minimal six-sided terrain underlay brush."""

    vmf_id: int
    sides: tuple[Side, ...]
    visgroup_id: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.vmf_id, bool) or not isinstance(self.vmf_id, int) or self.vmf_id < 1:
            raise ValueError("vmf_id must be a positive integer")
        if len(self.sides) != 6:
            raise ValueError("a Phase-7 terrain solid must contain exactly six sides")
        if self.visgroup_id is not None and (isinstance(self.visgroup_id, bool) or not isinstance(self.visgroup_id, int) or self.visgroup_id < 1):
            raise ValueError("visgroup_id must be a positive integer or None")


@dataclass(frozen=True)
class Visgroup:
    """A named Hammer editor visibility group with an RGB display color."""

    id: int
    name: str
    color: tuple[int, int, int]

    def __post_init__(self) -> None:
        if isinstance(self.id, bool) or not isinstance(self.id, int) or self.id < 1:
            raise ValueError("visgroup id must be a positive integer")
        object.__setattr__(self, "name", _safe_text(self.name, "visgroup.name"))
        if not isinstance(self.color, (tuple, list)) or len(self.color) != 3:
            raise ValueError("visgroup color must contain three RGB integers")
        color = tuple(self.color)
        if any(isinstance(channel, bool) or not isinstance(channel, int) or channel < 0 or channel > 255 for channel in color):
            raise ValueError("visgroup color channels must be integers in [0, 255]")
        object.__setattr__(self, "color", color)


@dataclass(frozen=True)
class World:
    """The minimal worldspawn required to contain terrain solids."""

    vmf_id: int
    solids: tuple[Solid, ...]
    classname: str = "worldspawn"
    mapversion: str = "1"
    properties: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.vmf_id, bool) or not isinstance(self.vmf_id, int) or self.vmf_id < 1:
            raise ValueError("vmf_id must be a positive integer")
        object.__setattr__(self, "properties", _properties(self.properties, "world.properties"))
        reserved = {"id", "classname", "mapversion"}
        if reserved.intersection(key for key, _ in self.properties):
            raise ValueError("world.properties may not redefine VMF world identity properties")


def _connections(value: object, name: str) -> tuple[tuple[str, str], ...]:
    if value is None:
        return ()
    try:
        pairs = tuple(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an iterable of output/target pairs") from error
    normalized: list[tuple[str, str]] = []
    for pair in pairs:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"{name} must contain two-item output/target pairs")
        key = _safe_text(pair[0], f"{name}.output")
        val = _safe_text(pair[1], f"{name}.{key}")
        normalized.append((key, val))
    return tuple(normalized)


@dataclass(frozen=True)
class VMFEntity:
    """A deterministic point or brush entity with string-only Source keyvalues.

    The model deliberately has no generic property editor or raw VMF escape
    hatch.  Source-specific profiles construct a fixed, evidence-backed set
    of entities and the writer serializes the supplied property order.  Brush
    entities (e.g. ``func_viscluster``, ``func_detail``) carry their convex
    solids in ``solids``.
    """

    entity_id: int
    classname: str
    properties: tuple[tuple[str, str], ...] = ()
    visgroup_id: int | None = None
    connections: tuple[tuple[str, str], ...] = ()
    solids: tuple[Solid, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.entity_id, bool) or not isinstance(self.entity_id, int) or self.entity_id < 1:
            raise ValueError("entity_id must be a positive integer")
        object.__setattr__(self, "classname", _safe_text(self.classname, "classname"))
        normalized = _properties(self.properties, "entity.properties", allow_value_quotes=True)
        if any(key in {"id", "classname"} for key, _ in normalized):
            raise ValueError("entity.properties may not redefine id or classname")
        object.__setattr__(self, "properties", normalized)
        if self.visgroup_id is not None and (isinstance(self.visgroup_id, bool) or not isinstance(self.visgroup_id, int) or self.visgroup_id < 1):
            raise ValueError("visgroup_id must be a positive integer or None")
        object.__setattr__(self, "connections", _connections(self.connections, "entity.connections"))
        solids = tuple(self.solids)
        if any(not isinstance(solid, Solid) for solid in solids):
            raise ValueError("entity.solids must contain Solid values")
        object.__setattr__(self, "solids", solids)


@dataclass(frozen=True)
class VMFDocument:
    """The full VMF document; entities are optional for terrain-only output."""

    versioninfo: VersionInfo
    world: World
    entities: tuple[VMFEntity, ...] = ()
    visgroups: tuple[Visgroup, ...] = ()

    def __post_init__(self) -> None:
        entities = tuple(self.entities)
        if any(not isinstance(entity, VMFEntity) for entity in entities):
            raise ValueError("entities must contain VMFEntity values")
        object.__setattr__(self, "entities", entities)
        visgroups = tuple(self.visgroups)
        if any(not isinstance(visgroup, Visgroup) for visgroup in visgroups):
            raise ValueError("visgroups must contain Visgroup values")
        object.__setattr__(self, "visgroups", visgroups)
        visgroup_ids = [visgroup.id for visgroup in visgroups]
        if len(visgroup_ids) != len(set(visgroup_ids)):
            raise ValueError("visgroup ids must be unique")
        known_visgroups = set(visgroup_ids)
        referenced_visgroups = [solid.visgroup_id for solid in self.world.solids if solid.visgroup_id is not None]
        referenced_visgroups.extend(entity.visgroup_id for entity in entities if entity.visgroup_id is not None)
        referenced_visgroups.extend(
            solid.visgroup_id
            for entity in entities
            for solid in entity.solids
            if solid.visgroup_id is not None
        )
        if any(visgroup_id not in known_visgroups for visgroup_id in referenced_visgroups):
            raise ValueError("solid and entity visgroup references must match a document visgroup")
        ids = [self.world.vmf_id]
        ids.extend(solid.vmf_id for solid in self.world.solids)
        ids.extend(side.vmf_id for solid in self.world.solids for side in solid.sides)
        for entity in entities:
            ids.append(entity.entity_id)
            for solid in entity.solids:
                ids.append(solid.vmf_id)
                ids.extend(side.vmf_id for side in solid.sides)
        if len(ids) != len(set(ids)):
            raise ValueError("VMF object ids must be globally unique")
