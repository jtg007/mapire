"""Two-tier tool grouping for the docked left tool rail and bottom sub-mode bar (AP 15b).

Maps the 8 logical core tools shown in the left ``TOOLS`` rail bidirectionally onto
the existing fine-grained :class:`~ui.tools.EditorTool` identifiers without renaming
or removing any internal ``EditorTool`` value.

Intentionally Qt-free, ``source.*``-free, and ``tools.*``-free so headless session
code, workspace gating, and unit tests can query tool groups deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from .tools import EditorTool


class ToolGroupId(str, Enum):
    """Canonical 8 primary tool groups displayed in the left ``TOOLS`` rail."""

    SELECT = "select"
    BASES_BUILDINGS = "bases_buildings"
    ROUTES = "routes"
    PROPS = "props"
    SCULPT = "sculpt"
    PAINT_TEX = "paint_tex"
    ZONES = "zones"
    INSPECT = "inspect"


@dataclass(frozen=True)
class ToolSubModeSpec:
    """One sub-mode button inside a multi-tool group's bottom context strip."""

    mode_id: str
    label: str
    shortcut: str
    tools: tuple[EditorTool, ...]
    tooltip: str
    uses_team: bool = False


@dataclass(frozen=True)
class ToolGroupSpec:
    """Declarative specification for one of the 8 core tool groups."""

    group_id: ToolGroupId
    label: str
    shortcut: str
    default_tool: EditorTool
    tools: tuple[EditorTool, ...]
    category: str | None
    description: str
    submodes: tuple[ToolSubModeSpec, ...] = ()

    @property
    def is_multi_tool(self) -> bool:
        return len(self.submodes) > 0


TOOL_GROUPS: tuple[ToolGroupSpec, ...] = (
    ToolGroupSpec(
        group_id=ToolGroupId.SELECT,
        label="Select",
        shortcut="V",
        default_tool=EditorTool.SELECT,
        tools=(EditorTool.SELECT,),
        category=None,
        description=(
            "Click to select, drag to move. Selected objects show contextual options "
            "& Delete (Del / X) in the bottom bar."
        ),
    ),
    ToolGroupSpec(
        group_id=ToolGroupId.BASES_BUILDINGS,
        label="Bases & Buildings",
        shortcut="B",
        default_tool=EditorTool.BE_BASE,
        tools=(
            EditorTool.BE_BASE,
            EditorTool.NF_BASE,
            EditorTool.STRUCTURE,
            EditorTool.BRUSH_BLOCKOUT,
            EditorTool.RESOURCE,
            EditorTool.BUILD_PLOT,
        ),
        category="LAYOUT",
        description=(
            "Place BE/NF Starter Bases (B / N), Structures (U), 3D Convex Brushes (Shift+B), "
            "Resource points (R), and Build Plots (P)."
        ),
        submodes=(
            ToolSubModeSpec(
                mode_id="base",
                label="Base",
                shortcut="B/N",
                tools=(EditorTool.BE_BASE, EditorTool.NF_BASE),
                tooltip="Place or move the BE (B) or NF (N) Starter Base.",
                uses_team=True,
            ),
            ToolSubModeSpec(
                mode_id="structures",
                label="Structures",
                shortcut="U",
                tools=(EditorTool.STRUCTURE,),
                tooltip="Place Tank Bridges, Fortified Bunkers & Retaining Walls (U).",
                uses_team=True,
            ),
            ToolSubModeSpec(
                mode_id="brush_blockout",
                label="Brush",
                shortcut="Shift+B",
                tools=(EditorTool.BRUSH_BLOCKOUT,),
                tooltip="2-Click 3D Convex Brush blockout (Box / Ramp, func_detail / worldspawn, Hammer Grid).",
            ),
            ToolSubModeSpec(
                mode_id="resource",
                label="Resource",
                shortcut="R",
                tools=(EditorTool.RESOURCE,),
                tooltip="Place a Resource point / refinery spot (R).",
            ),
            ToolSubModeSpec(
                mode_id="build_plot",
                label="Build Plot",
                shortcut="P",
                tools=(EditorTool.BUILD_PLOT,),
                tooltip="Place a flat Build Plot pad for barracks, VF or outposts (P).",
            ),
        ),
    ),
    ToolGroupSpec(
        group_id=ToolGroupId.ROUTES,
        label="Routes",
        shortcut="M",
        default_tool=EditorTool.MAIN_ROUTE,
        tools=(EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE, EditorTool.CURVE_ROUTE),
        category=None,
        description=(
            "Draw Main Routes (M), Side Routes (S), or smoothly bend existing lanes "
            "with Curve Route (C) and configure Road tracks."
        ),
        submodes=(
            ToolSubModeSpec(
                mode_id="main_route",
                label="Main",
                shortcut="M",
                tools=(EditorTool.MAIN_ROUTE,),
                tooltip="Draw a primary main lane or ramp (M).",
            ),
            ToolSubModeSpec(
                mode_id="side_route",
                label="Side",
                shortcut="S",
                tools=(EditorTool.SIDE_ROUTE,),
                tooltip="Draw a secondary flank lane or plateau ramp (S).",
            ),
            ToolSubModeSpec(
                mode_id="curve_route",
                label="Curve",
                shortcut="C",
                tools=(EditorTool.CURVE_ROUTE,),
                tooltip="Drag any route segment to bend it smoothly (C).",
            ),
        ),
    ),
    ToolGroupSpec(
        group_id=ToolGroupId.PROPS,
        label="Props",
        shortcut="O",
        default_tool=EditorTool.PROP,
        tools=(EditorTool.PROP,),
        category=None,
        description=(
            "Place single props (with 3D VPK Picker & Blender Prefabs .mprefab), spray prop clusters, "
            "erase foliage or draw polygon forest/rock/exclusion zones (O)."
        ),
    ),
    ToolGroupSpec(
        group_id=ToolGroupId.SCULPT,
        label="Sculpt",
        shortcut="T",
        default_tool=EditorTool.SCULPT,
        tools=(EditorTool.SCULPT,),
        category="TERRAIN",
        description=(
            "Raise, lower, flatten, smooth, build plateaus, grade ramps (A→B), carve cliffs "
            "or add roughen relief (T)."
        ),
    ),
    ToolGroupSpec(
        group_id=ToolGroupId.PAINT_TEX,
        label="Paint Tex",
        shortcut="K",
        default_tool=EditorTool.TEXTURE_PAINT,
        tools=(EditorTool.TEXTURE_PAINT,),
        category=None,
        description=(
            "Paint Cliff/Rock, Grass/Floor, Dirt/Gravel or Erase Paint non-destructively "
            "without rebuilding terrain (K)."
        ),
    ),
    ToolGroupSpec(
        group_id=ToolGroupId.ZONES,
        label="Zones",
        shortcut="Z",
        default_tool=EditorTool.WALKABILITY_ZONE,
        tools=(EditorTool.WALKABILITY_ZONE,),
        category=None,
        description=(
            "Paint or draw Empires Clip, No-Build, Hazard, Vehicle, and Bot Navigation zones "
            "on procedural maps or loaded VMFs (Z)."
        ),
    ),
    ToolGroupSpec(
        group_id=ToolGroupId.INSPECT,
        label="Inspect",
        shortcut="L",
        default_tool=EditorTool.MEASURE,
        tools=(
            EditorTool.MEASURE,
            EditorTool.BUILDING_VISUALIZER,
            EditorTool.ARTILLERY_RANGE,
        ),
        category="INSPECT",
        description=(
            "Measure distance/sightline (L), run Empires Build Check hull validation (H), "
            "or visualize Artillery ranges (Y)."
        ),
        submodes=(
            ToolSubModeSpec(
                mode_id="measure",
                label="Measure",
                shortcut="L",
                tools=(EditorTool.MEASURE,),
                tooltip="Measure distance, height delta, max slope and line of sight (L).",
            ),
            ToolSubModeSpec(
                mode_id="build_check",
                label="Build Check",
                shortcut="H",
                tools=(EditorTool.BUILDING_VISUALIZER,),
                tooltip="Empires 2.39 building hull fit check (Build Check) (H).",
            ),
            ToolSubModeSpec(
                mode_id="artillery",
                label="Artillery",
                shortcut="Y",
                tools=(EditorTool.ARTILLERY_RANGE,),
                tooltip="Display Empires artillery cannon range rings & pins (Y).",
            ),
        ),
    ),
)

TOOL_GROUP_ORDER: tuple[ToolGroupId, ...] = tuple(spec.group_id for spec in TOOL_GROUPS)
TOOL_GROUP_BY_ID: dict[ToolGroupId, ToolGroupSpec] = {spec.group_id: spec for spec in TOOL_GROUPS}
TOOL_TO_GROUP: dict[EditorTool, ToolGroupId] = {
    tool: spec.group_id
    for spec in TOOL_GROUPS
    for tool in spec.tools
}
GROUP_TOOL_TO_SUBMODE: dict[EditorTool, ToolSubModeSpec] = {
    tool: sub
    for spec in TOOL_GROUPS
    for sub in spec.submodes
    for tool in sub.tools
}


def escape_qt_mnemonic(text: str) -> str:
    """Escape literal ampersands for Qt button/label texts so ``&`` never renders as a mnemonic underline."""
    return text.replace("&", "&&")


def group_spec(group_id: ToolGroupId) -> ToolGroupSpec:
    """Return the immutable :class:`ToolGroupSpec` for *group_id*."""
    return TOOL_GROUP_BY_ID[group_id]


def tool_group_for(tool: EditorTool) -> ToolGroupId | None:
    """Return the primary rail group owning *tool* (or ``None`` for contextual tools like ``DELETE``)."""
    return TOOL_TO_GROUP.get(tool)


def submode_for_tool(tool: EditorTool) -> ToolSubModeSpec | None:
    """Return the :class:`ToolSubModeSpec` owning *tool*, or ``None`` for single-tool groups."""
    return GROUP_TOOL_TO_SUBMODE.get(tool)


def effective_allowed_tools(
    allowed: frozenset[EditorTool] | None,
    visible: frozenset[EditorTool] | None = None,
) -> frozenset[EditorTool] | None:
    """Intersect optional capability-allowed and mode-visible tool sets (`None` = unrestricted)."""
    if allowed is None:
        return visible
    if visible is None:
        return allowed
    return allowed & visible


def is_tool_available(
    tool: EditorTool,
    allowed: frozenset[EditorTool] | None,
    visible: frozenset[EditorTool] | None = None,
) -> bool:
    """Return ``True`` iff *tool* is allowed and visible under the current workspace gating."""
    eff = effective_allowed_tools(allowed, visible)
    return True if eff is None else (tool in eff)


def allowed_tools_for_group(
    group_id: ToolGroupId,
    allowed: frozenset[EditorTool] | None,
    visible: frozenset[EditorTool] | None = None,
) -> tuple[EditorTool, ...]:
    """Return all tools of *group_id* that are available under *allowed* / *visible*, preserving order."""
    spec = TOOL_GROUP_BY_ID[group_id]
    eff = effective_allowed_tools(allowed, visible)
    if eff is None:
        return spec.tools
    return tuple(tool for tool in spec.tools if tool in eff)


def is_group_available(
    group_id: ToolGroupId,
    allowed: frozenset[EditorTool] | None,
    visible: frozenset[EditorTool] | None = None,
) -> bool:
    """Return ``True`` iff at least one sub-mode of *group_id* is available."""
    return bool(allowed_tools_for_group(group_id, allowed, visible))


def is_submode_available(
    submode: ToolSubModeSpec,
    allowed: frozenset[EditorTool] | None,
    visible: frozenset[EditorTool] | None = None,
) -> bool:
    """Return ``True`` iff at least one tool of *submode* is available."""
    eff = effective_allowed_tools(allowed, visible)
    if eff is None:
        return True
    return any(tool in eff for tool in submode.tools)


class ToolGroupMemory:
    """Session-scoped memory of the last-used sub-mode per group and active BE/NF team.

    Provides deterministic fallback to the first allowed sub-mode whenever the
    remembered sub-mode is disallowed (e.g. after entering VMF Overlay mode).
    """

    def __init__(self) -> None:
        self._last_tool: dict[ToolGroupId, EditorTool] = {
            spec.group_id: spec.default_tool for spec in TOOL_GROUPS
        }
        self._active_team: str = "BE"

    @property
    def active_team(self) -> str:
        """Currently remembered team for Bases & Buildings (``"BE"`` or ``"NF"``)."""
        return self._active_team

    def remembered_tool(self, group_id: ToolGroupId) -> EditorTool:
        """Return the last-used fine tool recorded for *group_id* (ignoring gating)."""
        return self._last_tool[group_id]

    def record_tool(self, tool: EditorTool) -> ToolGroupId | None:
        """Record *tool* as the most recently used sub-mode of its owning group."""
        gid = TOOL_TO_GROUP.get(tool)
        if gid is None:
            return None
        self._last_tool[gid] = tool
        if tool is EditorTool.BE_BASE:
            self._active_team = "BE"
        elif tool is EditorTool.NF_BASE:
            self._active_team = "NF"
        return gid

    def set_team(self, team: str) -> EditorTool:
        """Remember ``"BE"`` or ``"NF"`` and return the matching Starter Base tool."""
        normalized = "NF" if str(team).strip().upper() == "NF" else "BE"
        self._active_team = normalized
        return EditorTool.NF_BASE if normalized == "NF" else EditorTool.BE_BASE

    def resolve_base_tool(
        self,
        allowed: frozenset[EditorTool] | None = None,
        visible: frozenset[EditorTool] | None = None,
    ) -> EditorTool | None:
        """Resolve the preferred Starter Base tool respecting *allowed* / *visible*."""
        preferred = EditorTool.NF_BASE if self._active_team == "NF" else EditorTool.BE_BASE
        other = EditorTool.BE_BASE if preferred is EditorTool.NF_BASE else EditorTool.NF_BASE
        if is_tool_available(preferred, allowed, visible):
            return preferred
        if is_tool_available(other, allowed, visible):
            return other
        return None

    def resolve_tool_for_group(
        self,
        group_id: ToolGroupId,
        allowed: frozenset[EditorTool] | None = None,
        visible: frozenset[EditorTool] | None = None,
    ) -> EditorTool | None:
        """Return the remembered sub-mode for *group_id*, or deterministically the first allowed one."""
        remembered = self._last_tool[group_id]
        if is_tool_available(remembered, allowed, visible):
            return remembered
        available = allowed_tools_for_group(group_id, allowed, visible)
        return available[0] if available else None

    def resolve_tool_for_submode(
        self,
        submode: ToolSubModeSpec,
        allowed: frozenset[EditorTool] | None = None,
        visible: frozenset[EditorTool] | None = None,
    ) -> EditorTool | None:
        """Resolve which fine :class:`EditorTool` to activate when clicking *submode*."""
        if submode.mode_id == "base":
            return self.resolve_base_tool(allowed, visible)
        for tool in submode.tools:
            if is_tool_available(tool, allowed, visible):
                return tool
        return None

    def resolve_active_tool_after_gating_change(
        self,
        current_tool: EditorTool,
        allowed: frozenset[EditorTool] | None = None,
        visible: frozenset[EditorTool] | None = None,
    ) -> EditorTool:
        """Keep *current_tool* if still allowed, else fall back within its group or to ``SELECT``."""
        if is_tool_available(current_tool, allowed, visible):
            return current_tool
        gid = TOOL_TO_GROUP.get(current_tool)
        if gid is not None:
            fallback = self.resolve_tool_for_group(gid, allowed, visible)
            if fallback is not None:
                return fallback
        return EditorTool.SELECT


__all__ = [
    "GROUP_TOOL_TO_SUBMODE",
    "TOOL_GROUPS",
    "TOOL_GROUP_BY_ID",
    "TOOL_GROUP_ORDER",
    "TOOL_TO_GROUP",
    "ToolGroupId",
    "ToolGroupMemory",
    "ToolGroupSpec",
    "ToolSubModeSpec",
    "allowed_tools_for_group",
    "effective_allowed_tools",
    "escape_qt_mnemonic",
    "group_spec",
    "is_group_available",
    "is_submode_available",
    "is_tool_available",
    "submode_for_tool",
    "tool_group_for",
]
