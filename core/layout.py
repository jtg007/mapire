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


@dataclass(frozen=True)
class Point2D:
    """A World-Space point in Hammer Units (HU)."""

    x: float
    y: float


@dataclass(frozen=True)
class Base:
    """A faction base identified by its unique faction role.

    ``base_height`` sets the target elevation offset in HU (0.0 = default floor,
    negative values lower the plateau, positive values raise a terraced base).
    """

    faction: Faction
    x: float
    y: float
    base_height: float = 0.0


@dataclass(frozen=True)
class Resource:
    """A resource point with an explicit, stable identifier.

    ``value_multiplier`` scales the exported ``emp_resource_point`` income rate
    (``1.0`` = normal node, ``1.5`` = +50% high-value risk/reward node).
    ``barracks_spot`` controls whether terrain generation plans an adjacent flat
    Barracks build site right beside this node: ``True`` forces one, ``False``
    omits it, and ``None`` follows ``TerrainSettings.resource_barracks_pad_radius_hu``.
    """

    resource_id: str
    x: float
    y: float
    value_multiplier: float = 1.0
    barracks_spot: bool | None = None
    base_height: float = 0.0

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
    """

    junction_id: str
    x: float
    y: float
    base_height: float = 0.0
    radius: float | None = None
    height_variation: float = 0.0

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
