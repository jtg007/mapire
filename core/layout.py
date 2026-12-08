"""Gameplay layout value objects for Terrain Generator V2."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Faction(str, Enum):
    BE = "BE"
    NF = "NF"


class RouteType(str, Enum):
    MAIN = "MAIN"
    SIDE = "SIDE"


class EndpointKind(str, Enum):
    """Kinds of explicit nodes to which a route may be attached."""

    BASE = "BASE"
    RESOURCE = "RESOURCE"
    JUNCTION = "JUNCTION"


class SymmetryMode(str, Enum):
    """Symmetry transformation around world origin ``(0, 0)``."""

    OFF = "OFF"
    POINT_180 = "POINT_180"
    MIRROR_X = "MIRROR_X"
    MIRROR_Y = "MIRROR_Y"
    QUAD_XY = "QUAD_XY"  # 4-way dihedral symmetry (Mirror X + Mirror Y + 180°)


@dataclass(frozen=True)
class Point2D:
    """A World-Space point in Hammer Units (HU)."""

    x: float
    y: float


@dataclass(frozen=True)
class Base:
    """A faction base identified by its unique faction role.

    ``base_height`` sets the manual elevation offset in HU (0.0 = default,
    negative values lower the plateau, positive values raise a terraced base).
    When ``auto_height`` is ``True`` (default) and no route connects to this
    base, its reference elevation is sampled dynamically from raw terrain
    (averaged across NF/BE when symmetry is active) before applying ``base_height``.
    When ``auto_height`` is ``False``, the archetype's fixed floor is used.
    ``radius_hu`` optionally overrides the global ``base_pad_radius_hu`` for
    this individual base (``None`` inherits the global setting).
    """

    faction: Faction
    x: float
    y: float
    base_height: float = 0.0
    auto_height: bool = True
    radius_hu: float | None = None


@dataclass(frozen=True)
class Resource:
    """A resource point with an explicit, stable identifier.

    ``value_multiplier`` scales the exported ``emp_resource_point`` income rate
    (``1.0`` = normal node, ``1.5`` = +50% high-value risk/reward node).
    ``barracks_spot`` controls whether terrain generation plans an adjacent flat
    Barracks build site right beside this node: ``True`` forces one, ``False``
    omits it, and ``None`` follows ``TerrainSettings.resource_barracks_pad_radius_hu``.
    ``radius_hu`` optionally overrides the global ``resource_pad_radius_hu`` for
    this individual resource node (``None`` inherits the global setting).
    """

    resource_id: str
    x: float
    y: float
    value_multiplier: float = 1.0
    barracks_spot: bool | None = None
    base_height: float = 0.0
    radius_hu: float | None = None

    @property
    def id(self) -> str:
        """Short alias useful to callers handling different editable objects."""

        return self.resource_id


@dataclass(frozen=True)
class Junction:
    """An explicit, stable topology node for connecting route endpoints.

    ``base_height`` sets the target elevation offset in HU (0.0 = default floor,
    negative values carve depressions/craters, positive values raise terraces).
    ``radius`` optionally overrides the global ``junction_basin_radius_hu`` for
    this individual junction (``None`` inherits the global setting).
    ``height_variation`` adds deterministic, drivable floor undulation in HU
    inside this junction (0.0 = strictly level).
    ``prop_tree_multiplier`` / ``prop_rock_multiplier`` / ``prop_bush_multiplier``
    scale local procedural prop density around this junction (1.0 = default).
    ``floor_undulation_hu`` optionally overrides the global ``floor_relief_hu``
    amplitude inside this junction (``None`` inherits global setting).
    """

    junction_id: str
    x: float
    y: float
    base_height: float = 0.0
    radius: float | None = None
    height_variation: float = 0.0
    prop_tree_multiplier: float = 1.0
    prop_rock_multiplier: float = 1.0
    prop_bush_multiplier: float = 1.0
    floor_undulation_hu: float | None = None

    @property
    def id(self) -> str:
        """Short alias useful to callers handling different editable objects."""

        return self.junction_id


@dataclass(frozen=True)
class RouteEndpoint:
    """A typed reference to a node in the gameplay layout graph.

    Connectivity uses this reference, never coordinate proximity. Base
    endpoint IDs are faction values (``BE``/``NF``); resource and junction
    endpoint IDs are their corresponding stable object IDs.
    """

    kind: EndpointKind
    node_id: str

    @classmethod
    def base(cls, faction: Faction) -> "RouteEndpoint":
        return cls(EndpointKind.BASE, faction.value)

    @classmethod
    def resource(cls, resource_id: str) -> "RouteEndpoint":
        return cls(EndpointKind.RESOURCE, resource_id)

    @classmethod
    def junction(cls, junction_id: str) -> "RouteEndpoint":
        return cls(EndpointKind.JUNCTION, junction_id)


@dataclass(frozen=True)
class BuildPlot:
    """A level build site (D-112): ground where a team can place Vehicle Factory, Radar, Armory, ...

    ``radius_hu`` is the radius of the flat pad stamped into the terrain; the default 1536 HU
    gives a flat square larger than the measured Vehicle Factory hull (~1950 HU, D-100).
    ``faction`` is the owner the proposal made it for; ``None`` is a shared plot.
    """

    plot_id: str
    x: float
    y: float
    radius_hu: float = 1536.0
    faction: Faction | None = None

    @property
    def id(self) -> str:
        return self.plot_id


@dataclass(frozen=True)
class ManualProp:
    """One user-placed decoration prop (D-147): sits on terrain, rotates & exports 1:1.

    ``kind_id`` matches ``core.props.PROP_KINDS`` (``tree``, ``tree_small``,
    ``rock_large``, ``rock_medium``, ``bush``, ``cliff_rock``); ``yaw_degrees`` is
    Source Z-axis rotation; ``z_offset_hu`` is an optional offset relative to ground
    snap (0 = flush); ``model_path`` optionally pins an explicit audited StudioMDL
    path (``None`` uses the active biome ecology's catalog variant).
    """

    prop_id: str
    kind_id: str
    x: float
    y: float
    yaw_degrees: float = 0.0
    variant: int = 0
    z_offset_hu: float = 0.0
    model_path: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.model_path, str):
            clean = self.model_path.strip().replace("\\", "/").lstrip("/").lower()
            while "//" in clean:
                clean = clean.replace("//", "/")
            object.__setattr__(self, "model_path", clean or None)

    @property
    def id(self) -> str:
        return self.prop_id


@dataclass(frozen=True)
class GeneratedPropOverride:
    """Persistent edit of a deterministic generated prop; None replacement suppresses it."""

    source_id: str
    replacement: ManualProp | None = None


PROP_CATEGORY_KEYS: tuple[str, ...] = (
    "tree_small",
    "tree",
    "rock_medium",
    "rock_large",
    "bush",
)


def _normalize_prop_model_list(values: object) -> tuple[object, ...]:
    from .source_paths import normalize_model_path

    if not isinstance(values, (list, tuple)):
        return values  # type: ignore[return-value]
    normalized: list[object] = []
    for item in values:
        if isinstance(item, str):
            normalized.append(normalize_model_path(item))
        else:
            normalized.append(item)
    return tuple(normalized)


@dataclass(frozen=True)
class PropCategoryModels:
    """Optional project-wide model lists per automatic prop category.

    Empty tuples inherit the active biome ecology's audited catalog defaults.
    ``rock_large`` also governs ``cliff_rock`` category overrides unless empty.
    """

    tree_small: tuple[str, ...] = ()
    tree: tuple[str, ...] = ()
    rock_medium: tuple[str, ...] = ()
    rock_large: tuple[str, ...] = ()
    bush: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for key in PROP_CATEGORY_KEYS:
            value = getattr(self, key)
            if isinstance(value, (list, tuple)):
                object.__setattr__(self, key, _normalize_prop_model_list(value))

    def is_empty(self) -> bool:
        return not any(getattr(self, key) for key in PROP_CATEGORY_KEYS)

    def models_for_kind(self, kind_id: str) -> tuple[str, ...]:
        resolved = "rock_large" if kind_id == "cliff_rock" else kind_id
        if resolved in PROP_CATEGORY_KEYS:
            return getattr(self, resolved)
        return ()

    def to_dict(self) -> dict[str, list[str]]:
        return {
            key: list(getattr(self, key))
            for key in PROP_CATEGORY_KEYS
            if getattr(self, key)
        }


@dataclass(frozen=True)
class Route:
    """A free-form ordered World-Space route geometry."""

    route_id: str
    route_type: RouteType
    points: tuple[Point2D, ...]
    width_hu: float
    start_endpoint: RouteEndpoint | None = None
    end_endpoint: RouteEndpoint | None = None
    control_points: tuple[Point2D, ...] | None = None
    height_variation: float = 0.0
    prop_tree_multiplier: float = 1.0
    prop_rock_multiplier: float = 1.0
    prop_bush_multiplier: float = 1.0
    floor_undulation_hu: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.points, (list, tuple)):
            object.__setattr__(self, "points", tuple(self.points))
        if isinstance(self.control_points, (list, tuple)):
            object.__setattr__(self, "control_points", tuple(self.control_points))

    @property
    def id(self) -> str:
        """Short alias useful to callers handling different editable objects."""

        return self.route_id

    @property
    def type(self) -> RouteType:
        """Alias for callers that use the specification's ``route type`` wording."""

        return self.route_type
