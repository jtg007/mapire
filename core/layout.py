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


_MODEL_ID_REF_PREFIX = "model_id:"


def normalize_prop_model_id(value: str | None) -> str | None:
    """Normalize an optional canonical prop ``model_id`` string."""

    if value is None:
        return None
    clean = value.strip().replace("\\", "/").lstrip("/").lower()
    while "//" in clean:
        clean = clean.replace("//", "/")
    return clean or None


def encode_prop_model_ref(model_path: str | None, model_id: str | None) -> str | None:
    """Encode ``(model_path, model_id)`` into ``PropPlacement.model_path`` without altering its schema."""

    if model_path:
        return model_path
    norm_id = normalize_prop_model_id(model_id)
    if norm_id:
        return f"{_MODEL_ID_REF_PREFIX}{norm_id}"
    return None


def decode_prop_model_ref(ref: str | None) -> tuple[str | None, str | None]:
    """Decode a ``PropPlacement.model_path`` reference into ``(model_path, model_id)``."""

    if not ref:
        return (None, None)
    text = str(ref).strip()
    if text.lower().startswith(_MODEL_ID_REF_PREFIX):
        return (None, normalize_prop_model_id(text[len(_MODEL_ID_REF_PREFIX):]))
    return (text, None)


@dataclass(frozen=True)
class ManualProp:
    """One user-placed decoration prop (D-147): sits on terrain, rotates & exports 1:1.

    ``kind_id`` matches ``core.props.PROP_KINDS`` (``tree``, ``tree_small``,
    ``rock_large``, ``rock_medium``, ``bush``, ``cliff_rock``); ``yaw_degrees`` is
    Source Z-axis rotation; ``z_offset_hu`` is an optional offset relative to ground
    snap (0 = flush); ``model_path`` optionally pins an explicit audited StudioMDL
    path; ``model_id`` optionally pins a stable catalog model identifier
    (``None`` falls back to the active biome ecology's fixed-slot catalog).
    """

    prop_id: str
    kind_id: str
    x: float
    y: float
    yaw_degrees: float = 0.0
    variant: int = 0
    z_offset_hu: float = 0.0
    model_path: str | None = None
    model_id: str | None = None
    scale: float = 1.0

    def __post_init__(self) -> None:
        if isinstance(self.model_path, str):
            clean = self.model_path.strip().replace("\\", "/").lstrip("/").lower()
            while "//" in clean:
                clean = clean.replace("//", "/")
            object.__setattr__(self, "model_path", clean or None)
        if isinstance(self.model_id, str):
            object.__setattr__(self, "model_id", normalize_prop_model_id(self.model_id))

    @property
    def id(self) -> str:
        return self.prop_id


@dataclass(frozen=True)
class GeneratedPropOverride:
    """Persistent edit of a deterministic generated prop; None replacement suppresses it."""

    source_id: str
    replacement: ManualProp | None = None


class StarterBuildingKind(str, Enum):
    """Individually editable starter base buildings (including Command Vehicles)."""

    COMMANDER = "commander"
    BARRACKS = "barracks"
    REFINERY = "refinery"
    VEHICLE_FACTORY = "vehicle_factory"


STARTER_BUILDING_KINDS: tuple[StarterBuildingKind, ...] = (
    StarterBuildingKind.COMMANDER,
    StarterBuildingKind.BARRACKS,
    StarterBuildingKind.REFINERY,
    StarterBuildingKind.VEHICLE_FACTORY,
)

STARTER_BUILDING_LABELS: dict[StarterBuildingKind, str] = {
    StarterBuildingKind.COMMANDER: "Command Vehicle",
    StarterBuildingKind.BARRACKS: "Barracks",
    StarterBuildingKind.REFINERY: "Refinery",
    StarterBuildingKind.VEHICLE_FACTORY: "Vehicle Factory",
}

STARTER_BUILDING_SHORT_TAGS: dict[StarterBuildingKind, str] = {
    StarterBuildingKind.COMMANDER: "CV",
    StarterBuildingKind.BARRACKS: "Rax",
    StarterBuildingKind.REFINERY: "Ref",
    StarterBuildingKind.VEHICLE_FACTORY: "VF",
}

# Standard auto-placed starter buildings on every configured faction base.
STANDARD_STARTER_BUILDING_KINDS: tuple[StarterBuildingKind, ...] = (
    StarterBuildingKind.COMMANDER,
    StarterBuildingKind.BARRACKS,
    StarterBuildingKind.REFINERY,
)


class StarterBuildingPreset(str, Enum):
    """High-level per-base starter building setup backed purely by ``StarterBuildingOverride``."""

    FULL = "full"
    COMMANDER_ONLY = "commander_only"
    EMPTY = "empty"

# Approximate oriented bounding-box dimensions (length_x, width_y, height_z) in HU
# for 3D raycast picking, selection highlight cages, and fallback scale volumes.
STARTER_BUILDING_BOX_DIMS_HU: dict[StarterBuildingKind, tuple[float, float, float]] = {
    StarterBuildingKind.COMMANDER: (256.0, 176.0, 152.0),
    StarterBuildingKind.BARRACKS: (460.0, 300.0, 220.0),
    StarterBuildingKind.REFINERY: (320.0, 260.0, 240.0),
    StarterBuildingKind.VEHICLE_FACTORY: (560.0, 380.0, 260.0),
}


def starter_building_id(faction: Faction, kind: StarterBuildingKind) -> str:
    """Return the canonical stable identifier ``'<FACTION>:<kind>'`` for a starter building."""

    return f"{faction.value}:{kind.value}"


def parse_starter_building_id(building_id: str) -> tuple[Faction, StarterBuildingKind]:
    """Parse ``'<FACTION>:<kind>'`` into ``(Faction, StarterBuildingKind)``."""

    if not isinstance(building_id, str) or ":" not in building_id:
        raise ValueError(f"invalid starter building id: {building_id!r}")
    raw_fac, raw_kind = building_id.split(":", 1)
    return Faction(raw_fac), StarterBuildingKind(raw_kind)


def starter_building_label(faction: Faction, kind: StarterBuildingKind) -> str:
    """Return a concise human-readable label such as ``'BE Command Vehicle'``."""

    return f"{faction.value} {STARTER_BUILDING_LABELS[kind]}"


@dataclass(frozen=True)
class StarterBuildingOverride:
    """Persistent user override for one faction starter building or Command Vehicle.

    Stored outside ``generation_inputs(state)`` so manual moves, rotations, Z offsets,
    and deletions survive terrain/seed regenerations and re-ground cleanly.
    """

    faction: Faction
    kind: StarterBuildingKind
    x: float | None = None
    y: float | None = None
    yaw_degrees: float | None = None
    z_offset_hu: float = 0.0
    deleted: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.faction, str) and not isinstance(self.faction, Faction):
            try:
                object.__setattr__(self, "faction", Faction(self.faction))
            except ValueError:
                pass
        if isinstance(self.kind, str) and not isinstance(self.kind, StarterBuildingKind):
            try:
                object.__setattr__(self, "kind", StarterBuildingKind(self.kind))
            except ValueError:
                pass
        if isinstance(self.yaw_degrees, (int, float)) and not isinstance(self.yaw_degrees, bool):
            import math as _math

            if _math.isfinite(float(self.yaw_degrees)):
                object.__setattr__(self, "yaw_degrees", float(self.yaw_degrees) % 360.0)

    @property
    def building_id(self) -> str:
        return starter_building_id(self.faction, self.kind)

    @property
    def is_noop(self) -> bool:
        return (
            not self.deleted
            and self.x is None
            and self.y is None
            and self.yaw_degrees is None
            and abs(float(self.z_offset_hu)) <= 1e-9
        )


def starter_building_override_map(
    overrides: tuple[StarterBuildingOverride, ...],
) -> dict[tuple[Faction, StarterBuildingKind], StarterBuildingOverride]:
    """Index starter building overrides by ``(faction, kind)``."""

    return {(item.faction, item.kind): item for item in overrides}


def starter_building_preset_for_faction(
    overrides: tuple[StarterBuildingOverride, ...],
    faction: Faction,
) -> StarterBuildingPreset | None:
    """Classify a faction's active starter-building state from ``starter_building_overrides``.

    Returns ``FULL`` (CV + Barracks + Refinery), ``COMMANDER_ONLY`` (CV only),
    ``EMPTY`` (no starter buildings), or ``None`` for a custom partial deletion.
    """

    ov_map = starter_building_override_map(overrides)

    def _active(kind: StarterBuildingKind) -> bool:
        ov = ov_map.get((faction, kind))
        return not (ov is not None and ov.deleted)

    cmd_on = _active(StarterBuildingKind.COMMANDER)
    rax_on = _active(StarterBuildingKind.BARRACKS)
    ref_on = _active(StarterBuildingKind.REFINERY)
    if cmd_on and rax_on and ref_on:
        return StarterBuildingPreset.FULL
    if cmd_on and not rax_on and not ref_on:
        return StarterBuildingPreset.COMMANDER_ONLY
    if not cmd_on and not rax_on and not ref_on:
        return StarterBuildingPreset.EMPTY
    return None


def starter_building_overrides_for_preset(
    overrides: tuple[StarterBuildingOverride, ...],
    faction: Faction,
    preset: StarterBuildingPreset,
) -> tuple[StarterBuildingOverride, ...]:
    """Build per-kind ``StarterBuildingOverride`` updates to apply ``preset`` for ``faction``.

    Preserves any manual ``x/y/yaw/z_offset`` so toggling presets never destroys custom
    placements, and emits no-op overrides when reverting to default so ``SetStarterBuildingOverride``
    prunes empty entries cleanly.
    """

    ov_map = starter_building_override_map(overrides)
    if preset is StarterBuildingPreset.FULL:
        active_kinds: frozenset[StarterBuildingKind] = frozenset(STANDARD_STARTER_BUILDING_KINDS)
    elif preset is StarterBuildingPreset.COMMANDER_ONLY:
        active_kinds = frozenset({StarterBuildingKind.COMMANDER})
    elif preset is StarterBuildingPreset.EMPTY:
        active_kinds = frozenset()
    else:
        raise ValueError(f"unsupported StarterBuildingPreset: {preset!r}")

    updates: list[StarterBuildingOverride] = []
    for kind in STANDARD_STARTER_BUILDING_KINDS:
        existing = ov_map.get((faction, kind))
        deleted = kind not in active_kinds
        updates.append(
            StarterBuildingOverride(
                faction=faction,
                kind=kind,
                x=existing.x if existing is not None else None,
                y=existing.y if existing is not None else None,
                yaw_degrees=existing.yaw_degrees if existing is not None else None,
                z_offset_hu=existing.z_offset_hu if existing is not None else 0.0,
                deleted=deleted,
            )
        )
    vf_existing = ov_map.get((faction, StarterBuildingKind.VEHICLE_FACTORY))
    if vf_existing is not None and preset is not StarterBuildingPreset.FULL and not vf_existing.deleted:
        updates.append(
            StarterBuildingOverride(
                faction=faction,
                kind=StarterBuildingKind.VEHICLE_FACTORY,
                x=vf_existing.x,
                y=vf_existing.y,
                yaw_degrees=vf_existing.yaw_degrees,
                z_offset_hu=vf_existing.z_offset_hu,
                deleted=True,
            )
        )
    return tuple(updates)


@dataclass(frozen=True)
class StarterBuildingPlan2D:
    """Resolved 2D footprint of one active starter building or Command Vehicle (works without terrain)."""

    building_id: str
    faction: Faction
    kind: StarterBuildingKind
    x: float
    y: float
    yaw_degrees: float
    length_hu: float
    width_hu: float
    is_overridden: bool = False
    has_explicit_xy: bool = False


def starter_base_auto_yaw_degrees(
    faction: Faction,
    base: Base,
    opposing: Base | None,
) -> float:
    """Return deterministic auto-facing yaw (degrees) for a faction base."""

    import math as _math

    if opposing is not None and _math.hypot(opposing.x - base.x, opposing.y - base.y) > 1e-3:
        tx, ty = float(opposing.x), float(opposing.y)
    elif _math.hypot(base.x, base.y) > 1e-3:
        tx, ty = 0.0, 0.0
    else:
        return 0.0 if faction is Faction.BE else 180.0
    return _math.degrees(_math.atan2(ty - float(base.y), tx - float(base.x))) % 360.0


def resolve_starter_building_plans_2d(
    state: object,
    *,
    building_spacing_hu: float = 512.0,
    behind_lateral_offset_hu: float = 512.0,
    building_layout: str = "behind",
) -> tuple[StarterBuildingPlan2D, ...]:
    """Resolve active 2D starter building footprints directly from ``ProjectState`` (0, 1, or 2 bases).

    Honors every ``StarterBuildingOverride`` (deletions, moves, rotations) and matches the
    deterministic behind/across layout of ``source.empires_starter`` even before terrain generation.
    """

    import math as _math

    be_base = getattr(state, "be_base", None)
    nf_base = getattr(state, "nf_base", None)
    overrides = starter_building_override_map(getattr(state, "starter_building_overrides", ()))
    plans: list[StarterBuildingPlan2D] = []
    for fac, base, other in ((Faction.BE, be_base, nf_base), (Faction.NF, nf_base, be_base)):
        if base is None:
            continue
        auto_yaw = starter_base_auto_yaw_degrees(fac, base, other)
        rad = _math.radians(auto_yaw)
        fwd_x, fwd_y = _math.cos(rad), _math.sin(rad)
        right_x, right_y = -fwd_y, fwd_x
        bx, by = float(base.x), float(base.y)
        if building_layout == "behind":
            back_x = bx - fwd_x * float(building_spacing_hu)
            back_y = by - fwd_y * float(building_spacing_hu)
            side_x = right_x * float(behind_lateral_offset_hu)
            side_y = right_y * float(behind_lateral_offset_hu)
            bar_xy: tuple[float, float] | None = (back_x + side_x, back_y + side_y)
            ref_xy: tuple[float, float] | None = (back_x - side_x, back_y - side_y)
        else:
            bar_xy = (bx + right_x * float(building_spacing_hu), by + right_y * float(building_spacing_hu))
            ref_xy = (bx - right_x * float(building_spacing_hu), by - right_y * float(building_spacing_hu))

        auto_slots: tuple[tuple[StarterBuildingKind, tuple[float, float] | None], ...] = (
            (StarterBuildingKind.COMMANDER, (bx, by)),
            (StarterBuildingKind.BARRACKS, bar_xy),
            (StarterBuildingKind.REFINERY, ref_xy),
            (StarterBuildingKind.VEHICLE_FACTORY, None),
        )
        for kind, auto_xy in auto_slots:
            ov = overrides.get((fac, kind))
            if ov is not None and ov.deleted:
                continue
            has_explicit_xy = ov is not None and ov.x is not None and ov.y is not None
            if has_explicit_xy:
                px, py = float(ov.x), float(ov.y)  # type: ignore[arg-type]
            elif auto_xy is not None:
                px, py = float(auto_xy[0]), float(auto_xy[1])
            else:
                continue
            yaw = float(ov.yaw_degrees) % 360.0 if (ov is not None and ov.yaw_degrees is not None) else auto_yaw
            length_hu, width_hu, _height_hu = STARTER_BUILDING_BOX_DIMS_HU[kind]
            plans.append(
                StarterBuildingPlan2D(
                    building_id=starter_building_id(fac, kind),
                    faction=fac,
                    kind=kind,
                    x=px,
                    y=py,
                    yaw_degrees=yaw,
                    length_hu=float(length_hu),
                    width_hu=float(width_hu),
                    is_overridden=ov is not None and not ov.is_noop,
                    has_explicit_xy=has_explicit_xy,
                )
            )
    return tuple(plans)


def commander_asymmetry_warning(state: object) -> str | None:
    """Return a subtle warning when only one team starts with a Command Vehicle."""

    be_base = getattr(state, "be_base", None)
    nf_base = getattr(state, "nf_base", None)
    if be_base is None or nf_base is None:
        return None
    overrides = starter_building_override_map(getattr(state, "starter_building_overrides", ()))
    be_ov = overrides.get((Faction.BE, StarterBuildingKind.COMMANDER))
    nf_ov = overrides.get((Faction.NF, StarterBuildingKind.COMMANDER))
    be_has_cv = not (be_ov is not None and be_ov.deleted)
    nf_has_cv = not (nf_ov is not None and nf_ov.deleted)
    if be_has_cv == nf_has_cv:
        return None
    with_cv = "BE" if be_has_cv else "NF"
    without_cv = "NF" if be_has_cv else "BE"
    return (
        f"commander_asymmetry: only {with_cv} has a Command Vehicle "
        f"({without_cv} Command Vehicle was removed) — teams start asymmetrically."
    )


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


ALLOWED_SPAWN_PROP_KINDS: tuple[str, ...] = (
    "cliff_rock",
    "rock_large",
    "rock_medium",
    "tree",
    "tree_small",
    "bush",
)


def _normalize_allowed_spawn_list(values: object) -> tuple[object, ...] | None:
    if values is None:
        return None
    if not isinstance(values, (list, tuple)):
        return values  # type: ignore[return-value]
    normalized: list[object] = []
    seen: set[str] = set()
    for item in values:
        if isinstance(item, str):
            norm = normalize_prop_model_id(item)
            if norm is None:
                normalized.append("")
            elif norm not in seen:
                seen.add(norm)
                normalized.append(norm)
        else:
            normalized.append(item)
    return tuple(normalized)


@dataclass(frozen=True)
class AllowedSpawnModels:
    """Per-map allow-list of prop models the procedural generator may spawn per kind.

    Per-kind semantics:
    - ``None``: unfiltered (inherit active biome defaults / ``prop_category_models``).
    - ``()`` (empty tuple): explicitly disabled — generator spawns ``0`` props for this kind.
    - Non-empty ``tuple[str, ...]``: generator selects exclusively from these model IDs/paths.
    """

    cliff_rock: tuple[str, ...] | None = None
    rock_large: tuple[str, ...] | None = None
    rock_medium: tuple[str, ...] | None = None
    tree: tuple[str, ...] | None = None
    tree_small: tuple[str, ...] | None = None
    bush: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        for key in ALLOWED_SPAWN_PROP_KINDS:
            value = getattr(self, key)
            if isinstance(value, (list, tuple)):
                object.__setattr__(self, key, _normalize_allowed_spawn_list(value))

    def is_default(self) -> bool:
        return all(getattr(self, key) is None for key in ALLOWED_SPAWN_PROP_KINDS)

    def models_for_kind(self, kind_id: str) -> tuple[str, ...] | None:
        if kind_id in ALLOWED_SPAWN_PROP_KINDS:
            return getattr(self, kind_id)
        return None

    def is_kind_disabled(self, kind_id: str) -> bool:
        entries = self.models_for_kind(kind_id)
        return entries is not None and len(entries) == 0

    def disabled_kinds(self) -> frozenset[str]:
        return frozenset(key for key in ALLOWED_SPAWN_PROP_KINDS if self.is_kind_disabled(key))

    def with_kind(self, kind_id: str, models: tuple[str, ...] | None) -> "AllowedSpawnModels":
        if kind_id not in ALLOWED_SPAWN_PROP_KINDS:
            return self
        kwargs = {key: getattr(self, key) for key in ALLOWED_SPAWN_PROP_KINDS}
        kwargs[kind_id] = None if models is None else tuple(models)
        return AllowedSpawnModels(**kwargs)

    def to_dict(self) -> dict[str, list[str]]:
        return {
            key: list(entries)
            for key in ALLOWED_SPAWN_PROP_KINDS
            if (entries := getattr(self, key)) is not None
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
