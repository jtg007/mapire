"""100% Qt-free headless Command-Palette registration, fuzzy search, filtering, MRU & camera bookmarks.

Provides the Single Source of Truth for ``Ctrl+K`` search, goto parsers (world coordinates,
minimap sector grid ``A1``..``E5``, ``#HammerID``), context/mode/selection/playtest filtering,
deterministic MRU ranking, and 9-slot camera bookmarks (persisted in VMF sidecar ``*.mapire.json``
when in VMF mode, or session-scoped in procedural mode).

Boundary rules: 100% free of PySide6/Qt, OpenGL, ``source.*``, and ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable, Literal, Sequence

from core.scene.overlay import VmfCameraBookmark

PaletteMode = Literal["any", "procedural", "vmf"]
PaletteCategory = Literal["goto", "bookmark", "command", "tool", "entity", "asset", "material"]

_COORD_RE = re.compile(
    r"^\s*(?:(?:goto|tp|pos|at)\s+)?@?\s*"
    r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*[,;\s]\s*"
    r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))"
    r"(?:\s*[,;\s]\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+)))?\s*$",
    re.IGNORECASE,
)
_SECTOR_RE = re.compile(
    r"^\s*(?:(?:sector|grid|goto)\s+)?([A-Ea-e])\s*([1-5])\s*$",
    re.IGNORECASE,
)
_HAMMER_ID_RE = re.compile(r"^\s*(?:#|id\s*[:=]\s*)(\d+)\s*$", re.IGNORECASE)

_CATEGORY_ORDER: dict[PaletteCategory, int] = {
    "goto": 0,
    "bookmark": 1,
    "command": 2,
    "tool": 3,
    "entity": 4,
    "asset": 5,
    "material": 6,
}

_CATEGORY_LABELS: dict[PaletteCategory, str] = {
    "goto": "Goto",
    "bookmark": "Bookmark",
    "command": "Command",
    "tool": "Tool",
    "entity": "Entity",
    "asset": "Asset",
    "material": "Material",
}

ACTION_PALETTE_METADATA: dict[str, tuple[PaletteMode, str, tuple[str, ...]]] = {
    "new": ("any", "Create a new procedural project", ("project", "reset")),
    "open": ("any", "Open Mapire project (.json), Source VMF (.vmf), or BSP (.bsp)", ("load", "vmf", "bsp")),
    "save": ("any", "Save active project or VMF sidecar (*.mapire.json)", ("sidecar", "write")),
    "save_as": ("procedural", "Save procedural project to a new .json file", ("export",)),
    "undo": ("any", "Undo the last project or VMF overlay action", ("revert",)),
    "redo": ("any", "Redo the previously undone action", ("repeat",)),
    "copy": ("any", "Copy the active 2D/3D selection to Studio clipboard", ("clipboard",)),
    "paste": ("any", "Paste clipboard items at the current cursor position", ("clipboard",)),
    "duplicate": ("any", "Duplicate the selected object(s)", ("clone",)),
    "fix_symmetry": ("procedural", "Symmetrically balance bases, resources, routes & props", ("mirror", "balance")),
    "open_vmf_scene": ("any", "Open a Source/Empires VMF non-destructively", ("overlay", "hammer")),
    "import_bsp_scene": ("any", "Decompile a compiled .bsp and open in VMF overlay mode", ("rescue", "bspsource")),
    "export_vmf_scene": ("vmf", "Export non-destructive VMF overlay to _mapire.vmf", ("save", "hammer")),
    "close_vmf_scene": ("vmf", "Close VMF overlay and return to Procedural Project Mode (prompts if unsaved)", ("project", "exit", "back", "close", "vmf")),
    "analyze": ("procedural", "Recompute layout & terrain tactical analysis", ("check", "audit")),
    "generate_terrain": ("procedural", "Regenerate procedural heightfield & splatting", ("rebuild", "height")),
    "compare_seeds": ("procedural", "Compare multiple terrain seed variants side-by-side", ("variants",)),
    "batch_textures": ("procedural", "Search & replace terrain/material textures", ("materials",)),
    "blender_prefabs": ("procedural", "Import, hot-reload & place Blender .mprefab bundles", ("mprefab",)),
    "export_minimap": ("procedural", "Export Empires tactical overview minimap VTF/TXT", ("overview",)),
    "export_vmf": ("procedural", "Export terrain VMF to disk", ("hammer",)),
    "compile_vmf": ("procedural", "Compile terrain VMF with VBSP/VVIS/VRAD", ("build", "bsp")),
    "export_starter_vmf": ("procedural", "Export Empires starter candidate VMF", ("build",)),
    "compile_starter": ("procedural", "Compile Empires starter candidate BSP", ("build",)),
    "cancel_compile": ("any", "Cancel an active background VBSP/VVIS/VRAD compile", ("stop", "abort")),
    "launch_empires": ("any", "Launch the compiled map directly in Empires", ("play", "game")),
    "launch_options": ("any", "Configure Empires Steam/direct launch & resolution flags", ("settings",)),
    "build_cubemaps": ("any", "Run DX9 cubemap bake pass in Empires", ("reflections",)),
    "fit": ("any", "Fit full map or reset 3D overview camera", ("camera", "overview", "reset")),
    "props": ("any", "Toggle prop visibility in 2D and 3D views", ("trees", "rocks", "visibility")),
    "skybox": ("any", "Toggle playable skybox walls & ceiling bounds", ("bounds", "visibility")),
    "expert_mode": ("any", "Expand or collapse all Advanced / Fine-Tune drawers", ("advanced", "drawer")),
    "minimap_panel": ("any", "Show or hide the pinned right-side minimap panel", ("overview",)),
    "game_dir": ("any", "Select Empires gameinfo.txt folder for textures & compilers", ("steam", "assets")),
    "controls_guide": ("any", "Open controls, shortcuts & 3D camera quick reference", ("help", "shortcuts")),
}

SELECTION_REQUIRED_ACTIONS: frozenset[str] = frozenset(("copy", "duplicate"))


def build_studio_builtin_commands(
    *,
    is_playtest_active: bool,
    quick_hide_active: bool,
    cutaway_enabled: bool,
) -> tuple[PaletteCommand, ...]:
    """Build standard headless Studio view, playtest, VMF-op & bookmark-save palette entries."""
    cmds: list[PaletteCommand] = [
        PaletteCommand("view:layout", "View: 2D Layout", "Switch active Studio viewport mode", "command", "1", ("view", "viewport", "layout"), "any", False, False, True, (("kind", "view"), ("view_mode", "layout"))),
        PaletteCommand("view:terrain", "View: 2D Terrain", "Switch active Studio viewport mode", "command", "2", ("view", "viewport", "terrain"), "procedural", False, False, True, (("kind", "view"), ("view_mode", "terrain"))),
        PaletteCommand("view:topo", "View: 2D Topo", "Switch active Studio viewport mode", "command", "3", ("view", "viewport", "topo"), "any", False, False, True, (("kind", "view"), ("view_mode", "topo"))),
        PaletteCommand("view:3d", "View: 3D Viewport", "Switch active Studio viewport mode", "command", "4", ("view", "viewport", "3d"), "any", False, False, True, (("kind", "view"), ("view_mode", "3d"))),
        PaletteCommand("camera:ortho_top", "Camera: Ortho Top (Plan View)", "Switch 3D viewport to orthographic Top view (composes with Z-Cutaway)", "command", "F6", ("ortho", "top", "plan", "camera", "grid"), "any", False, False, True, (("kind", "ortho_view"), ("mode", "top"))),
        PaletteCommand("camera:ortho_front", "Camera: Ortho Front (Elevation)", "Switch 3D viewport to orthographic Front view", "command", "F7", ("ortho", "front", "elevation", "camera"), "any", False, False, True, (("kind", "ortho_view"), ("mode", "front"))),
        PaletteCommand("camera:ortho_side", "Camera: Ortho Side (Section)", "Switch 3D viewport to orthographic Side view", "command", "F8", ("ortho", "side", "section", "camera"), "any", False, False, True, (("kind", "ortho_view"), ("mode", "side"))),
        PaletteCommand("camera:perspective", "Camera: 3D Perspective", "Return 3D viewport losslessly to Perspective camera", "command", "Num 5", ("perspective", "3d", "ortho", "camera"), "any", False, False, True, (("kind", "ortho_view"), ("mode", "perspective"))),
        PaletteCommand("grid:smaller", "Hammer Grid: Smaller Step", "Halve active 3D Hammer blockout grid (1..512 HU)", "command", ", / [", ("grid", "snap", "hammer", "smaller", "brush"), "any", False, False, True, (("kind", "hammer_grid"), ("delta", -1))),
        PaletteCommand("grid:larger", "Hammer Grid: Larger Step", "Double active 3D Hammer blockout grid (1..512 HU)", "command", ". / ]", ("grid", "snap", "hammer", "larger", "brush"), "any", False, False, True, (("kind", "hammer_grid"), ("delta", 1))),
        PaletteCommand("brush:clip_3d", "Brush: 3D Laser Clip", "Slice selected ConvexBrush along a 3D plane (Shift+X cycles Split/Front/Back)", "command", "Shift+X", ("brush", "clip", "cut", "slice", "laser", "split"), "any", False, False, True, (("kind", "brush_op"), ("op", "clip"))),
        PaletteCommand("brush:hollow", "Brush: Hollow Brush…", "Hollow selected ConvexBrush into zero-overlap walls/floor/roof (16/32/64 HU)", "command", "", ("brush", "hollow", "bunker", "room", "shell", "walls"), "any", False, False, True, (("kind", "brush_op"), ("op", "hollow"))),
        PaletteCommand("brush:punch_opening", "Brush: Punch Opening (Door / Embrasure / Gate)…", "Stamp splinter-free Empires door, embrasure, or heavy tank hangar gate through wall", "command", "", ("brush", "opening", "door", "window", "embrasure", "gate", "hangar", "punch", "carve"), "any", False, False, True, (("kind", "brush_op"), ("op", "opening"))),
        PaletteCommand("brush:bevel_edge", "Brush: Bevel Selected Edge (45°)", "Chamfer the hovered or top-front edge of the selected ConvexBrush", "command", "", ("brush", "bevel", "chamfer", "edge", "fase"), "any", False, False, True, (("kind", "brush_op"), ("op", "bevel"))),
        PaletteCommand("brush:tie_to_entity", "Brush: Tie to Entity (func_detail / FGD)", "Bind selected brushes into one multi-solid FGD brush entity (or thaw & tie base VMF brush)", "command", "Ctrl+T", ("brush", "tie", "entity", "func_detail", "trigger", "door", "fgd", "group"), "any", False, False, True, (("kind", "brush_op"), ("op", "tie_to_entity"))),
        PaletteCommand("brush:move_to_world", "Brush: Move to World (worldspawn)", "Detach selected brushes back to worldspawn and remove empty brush-entity shells", "command", "Ctrl+Shift+W", ("brush", "world", "worldspawn", "untie", "detach"), "any", False, False, True, (("kind", "brush_op"), ("op", "move_to_world"))),
        PaletteCommand("exclusive:weather_generate", "Outdoor Weather: Generate / Refresh (func_precipitation)", "Generate roof-aware snow/rain/ash volumes with dry interiors & Commander ceiling cap (1 edict · 1 Undo)", "command", "", ("weather", "snow", "rain", "ash", "precipitation", "roof", "outdoor", "bunker"), "any", False, False, True, (("kind", "exclusive_op"), ("op", "weather_generate"))),
        PaletteCommand("exclusive:weather_clear", "Outdoor Weather: Clear (func_precipitation)", "Remove Mapire-generated func_precipitation weather volumes (1 Undo)", "command", "", ("weather", "clear", "remove", "snow", "rain", "precipitation"), "any", False, False, True, (("kind", "exclusive_op"), ("op", "weather_clear"))),
        PaletteCommand("exclusive:snap_terrain_foundation", "Brush: Snap Terrain Foundation (Auto-Foundation)", "Conform terrain/displacements seamlessly under selected brush(es) with ramp poke-through guard (1 Undo)", "command", "", ("foundation", "terrain", "snap", "ramp", "displacement", "brush", "auto", "conform"), "any", True, False, True, (("kind", "exclusive_op"), ("op", "snap_terrain_foundation"))),
        PaletteCommand("exclusive:export_blockout_glb", "Brush: Export Blockout to .glb… (Blender)", "Export selected ConvexBrush blockout to a true-scale glTF 2.0 .glb reference file for Blender", "command", "", ("blockout", "export", "glb", "blender", "brush", "gltf", "reference"), "any", True, False, True, (("kind", "exclusive_op"), ("op", "export_blockout_glb"))),
        PaletteCommand("exclusive:replace_blockout_model", "Brush: Replace Blockout with .glb/.mprefab + VIS-Sealer…", "Swap selected blockout brushes for a Blender model at exact anchor + opening-preserving 16-HU Auto-VIS-Sealer", "command", "", ("blockout", "replace", "model", "glb", "mprefab", "vis", "sealer", "blender", "brush"), "any", True, False, True, (("kind", "exclusive_op"), ("op", "replace_blockout_model"))),
        PaletteCommand("guardian:scan_all", "Guardians: Scan Leaks, VIS Splitters & Areaportals", "Run instant pre-compile Live Leak Radar, VIS-splitter check & areaportal seal guardian (no vbsp)", "command", "", ("guardian", "leak", "radar", "vis", "splitter", "areaportal", "seal", "check", "scan"), "any", False, False, True, (("kind", "guardian_op"), ("op", "scan_all"))),
        PaletteCommand("guardian:fix_vis_splitters", "Guardians: Fix VIS Splitters -> func_detail (1 Undo)", "Convert flagged interior worldspawn VIS splitters to func_detail while shielding skybox/nodraw/areaportals", "command", "", ("guardian", "vis", "splitter", "fix", "func_detail", "heal", "optimize"), "any", False, False, True, (("kind", "guardian_op"), ("op", "fix_vis_splitters"))),
        PaletteCommand("guardian:jump_leak_gap", "Guardians: Jump to Leak Gap", "Run Live Leak Radar, render glowing red leak thread, and focus 3D camera directly on the void exit gap", "command", "", ("guardian", "leak", "gap", "jump", "void", "lin", "pointfile", "radar"), "any", False, False, True, (("kind", "guardian_op"), ("op", "jump_leak_gap"))),
        PaletteCommand("guardian:toggle_clearance_gauge", "Guardians: Toggle Live Vehicle Clearance Gauge", "Show/hide real-time 160-FPS Empires Tank & Ramp clearance overlay (nf_heavy / be_heavy / comm / infantry)", "command", "", ("guardian", "vehicle", "tank", "clearance", "gauge", "ramp", "slope", "gate", "nf_heavy"), "any", False, False, True, (("kind", "guardian_op"), ("op", "toggle_clearance_gauge"))),
        PaletteCommand("source_detail:create_arch", "Create Arch / Tunnel / Silo…", "Generate splinter-free parametric ConvexBrush vault, tunnel, pipe, silo or spiral ramp (func_detail · 1 Undo)", "command", "", ("arch", "tunnel", "silo", "pipe", "cylinder", "vault", "spiral", "ramp", "brush", "bogen"), "any", False, False, True, (("kind", "source_detail_op"), ("op", "create_arch"))),
        PaletteCommand("source_detail:create_rope", "String Cable / Rope…", "Build sagging move_rope -> keyframe_rope overhead cables or gondola haul lines (1 Undo)", "command", "", ("rope", "cable", "wire", "catenary", "powerline", "move_rope", "keyframe_rope", "seil", "kabel"), "any", False, False, True, (("kind", "source_detail_op"), ("op", "create_rope"))),
        PaletteCommand("source_detail:place_overlay", "Place Surface Overlay", "Place 4-corner info_overlay decal across brushes & displacements with auto-sides binding (1 Undo)", "command", "", ("overlay", "info_overlay", "decal", "tire", "soot", "marking", "surface", "4-corner"), "any", False, False, True, (("kind", "source_detail_op"), ("op", "place_overlay"))),
        PaletteCommand("source_detail:create_tracktrain", "Build Tracktrain / Gondola Route…", "Build func_tracktrain + path_track train or gondola enforcing the Source +X orientation law (1 Undo)", "command", "", ("tracktrain", "func_tracktrain", "path_track", "train", "gondola", "cablecar", "zug", "seilbahn"), "any", False, False, True, (("kind", "source_detail_op"), ("op", "create_tracktrain"))),
        PaletteCommand("playtest:walk", "Playtest: Walk Infantry", "Enter first-person Source 32x32x72 infantry playtest in 3D", "command", "F5", ("playtest", "walk", "spawn", "infantry"), "any", False, False, True, (("kind", "playtest"), ("mode", "walk"))),
        PaletteCommand("playtest:tank", "Playtest: Drive Tank / Vehicle", "Enter Empires vehicle playtest in 3D", "command", "Shift+F5", ("playtest", "tank", "vehicle", "drive"), "any", False, False, True, (("kind", "playtest"), ("mode", "tank"))),
        PaletteCommand("playtest:exit", "Playtest: Return to Editor", "Exit active Playtest and restore 3D editor camera", "command", "Esc", ("playtest", "exit", "stop", "editor"), "any", False, True, bool(is_playtest_active), (("kind", "playtest"), ("mode", "editor"))),
        PaletteCommand(
            "agent:copy_scene_dossier",
            "Copy Agent Scene Dossier",
            "Copy live camera, crosshair hit, selection, nearby objects, warnings & bridge status to clipboard",
            "command",
            "",
            ("agent", "dossier", "scene", "context", "mcp", "clipboard", "copy", "agy"),
            "any",
            False,
            True,
            True,
            (("kind", "copy_agent_dossier"),),
        ),
    ]
    vmf_ops = (
        ("toggle_z_cutaway", "Z-Cutaway: Disable" if cutaway_enabled else "Z-Cutaway: Enable Roof Slice", "Slice ceilings/roofs in 2D & 3D without altering export", "", False, True),
        ("quick_hide", "Quick-Hide Selection", "Temporarily hide selected VMF entity or solid in view", "H", True, True),
        ("quick_isolate", "Quick-Isolate Selection", "Temporarily isolate selected VMF entity or solid", "Shift+H", True, True),
        ("quick_unhide_all", "Quick-Hide: Unhide All", "Restore all Quick-Hidden VMF entities and solids", "Alt+H", False, bool(quick_hide_active)),
        ("snap_ground", "VMF: Snap Selection to Ground", "Drop selected VMF entities onto BVH surface", "", True, True),
        ("select_same_model", "VMF: Select Same Model", "Select all VMF entities sharing the active model", "", True, True),
        ("select_same_class", "VMF: Select Same Classname", "Select all VMF entities sharing the active classname", "", True, True),
        ("material_swap", "VMF: Materials & Global Swap…", "Open VMF material inspector & global swap dialog", "", False, True),
        ("bsp_rescue", "VMF: Run 1-Click Empires BSP Repair", "Apply Power-4 sanitizer, banned props, safe farz & spawn unstick", "", False, True),
        ("thaw_world_brush", "Edit World Brush (Thaw)", "Non-destructively thaw the targeted base VMF solid into an editable overlay ConvexBrush", "", False, True),
        ("reset_thawed_brush", "Reset Thawed Brush to Original VMF", "Remove overlay brushes derived from a thawed base VMF solid and restore the original solid", "", False, True),
    )
    for op_id, title, sub, sc, req_sel, en in vmf_ops:
        cmds.append(
            PaletteCommand(
                command_id=f"vmf:{op_id}",
                title=title,
                subtitle=sub,
                category="command",
                shortcut=sc,
                keywords=("vmf", op_id.replace("_", " ")),
                mode="vmf",
                requires_selection=req_sel,
                allowed_in_playtest=False,
                enabled=en,
                payload=(("kind", "vmf_op"), ("op", op_id)),
            )
        )
    for slot in range(1, 10):
        cmds.append(
            PaletteCommand(
                command_id=f"bookmark:save:{slot}",
                title=f"Save Camera Bookmark {slot}",
                subtitle="Store current camera pose in bookmark slot (persisted in VMF sidecar)",
                category="bookmark",
                shortcut=f"Ctrl+{slot}",
                keywords=("bookmark", "save", "camera", str(slot)),
                allowed_in_playtest=False,
                payload=(("kind", "bookmark_save"), ("slot", slot)),
            )
        )
    return tuple(cmds)


@dataclass(frozen=True)
class PaletteContext:
    """Snapshot of the active Studio workspace state used to filter palette entries."""

    is_vmf_mode: bool = False
    is_3d_view: bool = False
    is_playtest_active: bool = False
    has_selection: bool = False
    selection_count: int = 0
    selection_label: str = ""
    world_bounds_xy: tuple[float, float, float, float] = (-8192.0, 8192.0, -8192.0, 8192.0)
    default_ground_z: float = 0.0


@dataclass(frozen=True)
class PaletteCommand:
    """One searchable, executable entry surfaced in the Studio Command Palette."""

    command_id: str
    title: str
    subtitle: str = ""
    category: PaletteCategory = "command"
    shortcut: str = ""
    keywords: tuple[str, ...] = ()
    mode: PaletteMode = "any"
    requires_selection: bool = False
    allowed_in_playtest: bool = False
    enabled: bool = True
    payload: tuple[tuple[str, Any], ...] = ()

    def payload_dict(self) -> dict[str, Any]:
        return dict(self.payload)


@dataclass(frozen=True)
class PaletteMatch:
    """Ranked search match produced by :class:`CommandPaletteService`."""

    command: PaletteCommand
    score: float
    match_positions: tuple[int, ...] = ()


@dataclass(frozen=True)
class PaletteEntityEntry:
    """Lightweight entity descriptor fed into the palette from a VMF scene."""

    object_id: str
    classname: str
    targetname: str = ""
    label: str = ""
    model: str = ""
    hammer_id: int | None = None
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class PaletteAssetEntry:
    """Lightweight placeable catalog asset descriptor."""

    entry_id: str
    display_name: str
    category: str = ""
    classname: str = ""
    model: str = ""
    mode: PaletteMode = "any"


@dataclass(frozen=True)
class CameraBookmarkSnapshot:
    """Canonical 3D/2D camera snapshot for bookmark slots 1..9."""

    slot: int
    name: str
    target_xyz: tuple[float, float, float]
    yaw_deg: float = -45.0
    pitch_deg: float = 38.0
    distance_hu: float = 2400.0
    fov_deg: float = 55.0
    persisted_in_vmf: bool = False

    def to_vmf_bookmark(self) -> VmfCameraBookmark:
        return VmfCameraBookmark(
            slot=self.slot,
            name=self.name,
            target_xyz=self.target_xyz,
            yaw_deg=self.yaw_deg,
            pitch_deg=self.pitch_deg,
            distance_hu=self.distance_hu,
            fov_deg=self.fov_deg,
        )

    @classmethod
    def from_vmf_bookmark(cls, bm: VmfCameraBookmark) -> "CameraBookmarkSnapshot":
        return cls(
            slot=bm.slot,
            name=bm.name,
            target_xyz=bm.target_xyz,
            yaw_deg=bm.yaw_deg,
            pitch_deg=bm.pitch_deg,
            distance_hu=bm.distance_hu,
            fov_deg=bm.fov_deg,
            persisted_in_vmf=True,
        )


def category_display_label(category: PaletteCategory) -> str:
    return _CATEGORY_LABELS.get(category, str(category).title())


def parse_coordinate_query(
    query: str,
    *,
    default_z: float = 0.0,
) -> tuple[float, float, float] | None:
    """Parse ``X Y`` or ``X Y Z`` (whitespace or comma separated) into a 3D world coordinate."""
    text = str(query or "").strip()
    if not text:
        return None
    m = _COORD_RE.match(text)
    if m is None:
        return None
    x = float(m.group(1))
    y = float(m.group(2))
    z = float(m.group(3)) if m.group(3) is not None else float(default_z)
    if not (abs(x) <= 131072.0 and abs(y) <= 131072.0 and abs(z) <= 131072.0):
        return None
    return (x, y, z)


def parse_minimap_sector_query(
    query: str,
    world_bounds_xy: tuple[float, float, float, float],
    *,
    default_z: float = 0.0,
) -> tuple[str, tuple[float, float, float]] | None:
    """Parse an Empires minimap sector code (e.g. ``C4``, ``A1``..``E5``) into world center XYZ.

    Matches :func:`source.minimap_overview.overview_sector_grid` identically without importing
    ``source.*``: columns ``A..`` run west→east, rows ``1..N`` run south→north.
    """
    text = str(query or "").strip()
    if not text:
        return None
    m = _SECTOR_RE.match(text)
    if m is None:
        return None
    col_ch = m.group(1).upper()
    row_num = int(m.group(2))

    min_x, max_x, min_y, max_y = (float(v) for v in world_bounds_xy)
    width = max(256.0, max_x - min_x)
    height = max(256.0, max_y - min_y)
    side = max(width, height)
    sector_px = 256 if side <= 20480.0 else 205
    count = int(round(1024.0 / sector_px))

    col_idx = ord(col_ch) - ord("A")
    if col_idx < 0 or col_idx >= count or row_num < 1 or row_num > count:
        return None

    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    left_hu = cx - 0.5 * side
    top_hu = cy + 0.5 * side
    step_hu = side * sector_px / 1024.0
    row_from_top = count - row_num

    world_x = left_hu + (col_idx + 0.5) * step_hu
    world_y = top_hu - (row_from_top + 0.5) * step_hu
    return (f"{col_ch}{row_num}", (world_x, world_y, float(default_z)))


def parse_hammer_id_query(query: str) -> int | None:
    """Parse ``#42`` or ``id:42`` into a Hammer entity ID."""
    text = str(query or "").strip()
    if not text:
        return None
    m = _HAMMER_ID_RE.match(text)
    if m is None:
        return None
    return int(m.group(1))


def _is_word_boundary(text: str, idx: int) -> bool:
    if idx <= 0:
        return True
    prev = text[idx - 1]
    curr = text[idx]
    if prev in " _-/:.#()[]":
        return True
    if prev.islower() and curr.isupper():
        return True
    return False


def fuzzy_score_token(token: str, text: str) -> tuple[float, tuple[int, ...]] | None:
    """Score a single lowercase *token* against *text* (higher is better; ``None`` = no match)."""
    if not token:
        return (0.0, ())
    if not text:
        return None
    low = text.lower()
    if low == token:
        return (140.0, tuple(range(len(token))))
    if low.startswith(token):
        return (112.0 - min(20.0, 0.25 * (len(text) - len(token))), tuple(range(len(token))))

    # Contiguous substring match — prefer earliest word-boundary occurrence.
    best_sub_idx = -1
    search_start = 0
    while True:
        idx = low.find(token, search_start)
        if idx < 0:
            break
        if _is_word_boundary(text, idx):
            best_sub_idx = idx
            break
        if best_sub_idx < 0:
            best_sub_idx = idx
        search_start = idx + 1
    if best_sub_idx >= 0:
        boundary_bonus = 24.0 if _is_word_boundary(text, best_sub_idx) else 0.0
        pos_penalty = min(18.0, best_sub_idx * 0.45)
        len_penalty = min(12.0, (len(text) - len(token)) * 0.12)
        score = 82.0 + boundary_bonus - pos_penalty - len_penalty
        return (score, tuple(range(best_sub_idx, best_sub_idx + len(token))))

    # Greedy subsequence match with boundary preference.
    positions: list[int] = []
    pos = 0
    for ch in token:
        found = low.find(ch, pos)
        if found < 0:
            return None
        # Prefer a nearby word-boundary match if the character occurs again within 8 chars.
        alt = found
        while alt >= 0 and alt - found <= 8:
            if _is_word_boundary(text, alt):
                found = alt
                break
            alt = low.find(ch, alt + 1)
        positions.append(found)
        pos = found + 1

    span = positions[-1] - positions[0] + 1
    consecutive = sum(1 for i in range(1, len(positions)) if positions[i] == positions[i - 1] + 1)
    boundaries = sum(1 for p in positions if _is_word_boundary(text, p))
    density = len(token) / max(span, 1)
    score = (
        34.0
        + consecutive * 8.5
        + boundaries * 7.0
        + density * 22.0
        - min(16.0, positions[0] * 0.35)
        - min(12.0, len(text) * 0.08)
    )
    return (max(1.0, score), tuple(positions))


def score_palette_command(query: str, cmd: PaletteCommand) -> tuple[float, tuple[int, ...]] | None:
    """Evaluate a multi-token fuzzy query against *cmd* title, subtitle, category & keywords."""
    raw = str(query or "").strip().lower()
    if not raw:
        return (10.0, ())
    tokens = [tok for tok in raw.split() if tok]
    if not tokens:
        return (10.0, ())

    title_positions: set[int] = set()
    total_score = 0.0
    kw_blob = " ".join(cmd.keywords)
    cat_label = category_display_label(cmd.category)

    for tok in tokens:
        best_tok_score: float | None = None
        best_title_pos: tuple[int, ...] = ()

        res_title = fuzzy_score_token(tok, cmd.title)
        if res_title is not None:
            best_tok_score = res_title[0] * 1.25
            best_title_pos = res_title[1]

        if cmd.subtitle:
            res_sub = fuzzy_score_token(tok, cmd.subtitle)
            if res_sub is not None:
                sc = res_sub[0] * 0.85
                if best_tok_score is None or sc > best_tok_score:
                    best_tok_score = sc
                    best_title_pos = ()

        if kw_blob:
            res_kw = fuzzy_score_token(tok, kw_blob)
            if res_kw is not None:
                sc = res_kw[0] * 0.78
                if best_tok_score is None or sc > best_tok_score:
                    best_tok_score = sc
                    best_title_pos = ()

        res_cat = fuzzy_score_token(tok, cat_label)
        if res_cat is not None:
            sc = res_cat[0] * 0.65
            if best_tok_score is None or sc > best_tok_score:
                best_tok_score = sc
                best_title_pos = ()

        if best_tok_score is None:
            return None
        total_score += best_tok_score
        title_positions.update(best_title_pos)

    return (total_score / len(tokens), tuple(sorted(title_positions)))


class CameraBookmarkStore:
    """Headless 9-slot camera bookmark store (session-scoped in procedural, sidecar-backed in VMF)."""

    def __init__(self) -> None:
        self._procedural_slots: dict[int, CameraBookmarkSnapshot] = {}

    def clear_procedural(self) -> None:
        self._procedural_slots.clear()

    def list_bookmarks(
        self,
        *,
        is_vmf_mode: bool,
        vmf_backend: Any = None,
    ) -> tuple[CameraBookmarkSnapshot, ...]:
        if is_vmf_mode and vmf_backend is not None:
            raw = getattr(vmf_backend, "camera_bookmarks", None)
            if raw is None:
                doc = getattr(vmf_backend, "overlay", None)
                raw = getattr(doc, "camera_bookmarks", ()) if doc is not None else ()
            return tuple(
                CameraBookmarkSnapshot.from_vmf_bookmark(bm)
                for bm in sorted(raw, key=lambda b: int(b.slot))
            )
        return tuple(self._procedural_slots[k] for k in sorted(self._procedural_slots))

    def get_slot(
        self,
        slot: int,
        *,
        is_vmf_mode: bool,
        vmf_backend: Any = None,
    ) -> CameraBookmarkSnapshot | None:
        target = int(slot)
        for bm in self.list_bookmarks(is_vmf_mode=is_vmf_mode, vmf_backend=vmf_backend):
            if bm.slot == target:
                return bm
        return None

    def next_free_slot(self, *, is_vmf_mode: bool, vmf_backend: Any = None) -> int:
        used = {bm.slot for bm in self.list_bookmarks(is_vmf_mode=is_vmf_mode, vmf_backend=vmf_backend)}
        for slot in range(1, 10):
            if slot not in used:
                return slot
        return 9

    def save_bookmark(
        self,
        snapshot: CameraBookmarkSnapshot,
        *,
        is_vmf_mode: bool,
        vmf_backend: Any = None,
    ) -> CameraBookmarkSnapshot:
        slot = max(1, min(9, int(snapshot.slot)))
        name = str(snapshot.name or "").strip() or f"Bookmark {slot}"
        if is_vmf_mode and vmf_backend is not None:
            vmf_bm = VmfCameraBookmark(
                slot=slot,
                name=name,
                target_xyz=snapshot.target_xyz,
                yaw_deg=snapshot.yaw_deg,
                pitch_deg=snapshot.pitch_deg,
                distance_hu=snapshot.distance_hu,
                fov_deg=snapshot.fov_deg,
            )
            set_fn = getattr(vmf_backend, "set_camera_bookmark", None)
            if callable(set_fn):
                set_fn(vmf_bm)
            else:
                updated_doc = vmf_backend.overlay.with_camera_bookmark(vmf_bm)
                vmf_backend.apply_overlay(updated_doc, record_history=True)
            return CameraBookmarkSnapshot.from_vmf_bookmark(vmf_bm)
        saved = CameraBookmarkSnapshot(
            slot=slot,
            name=name,
            target_xyz=snapshot.target_xyz,
            yaw_deg=snapshot.yaw_deg,
            pitch_deg=snapshot.pitch_deg,
            distance_hu=snapshot.distance_hu,
            fov_deg=snapshot.fov_deg,
            persisted_in_vmf=False,
        )
        self._procedural_slots[slot] = saved
        return saved

    def remove_slot(
        self,
        slot: int,
        *,
        is_vmf_mode: bool,
        vmf_backend: Any = None,
    ) -> bool:
        target = int(slot)
        if is_vmf_mode and vmf_backend is not None:
            rm_fn = getattr(vmf_backend, "remove_camera_bookmark", None)
            if callable(rm_fn):
                return bool(rm_fn(target))
            doc = vmf_backend.overlay
            updated = doc.without_camera_bookmark(target)
            if updated is doc:
                return False
            vmf_backend.apply_overlay(updated, record_history=True)
            return True
        return self._procedural_slots.pop(target, None) is not None


class CommandPaletteService:
    """Headless registry, context filter, fuzzy matcher, goto synthesizer & MRU ranker."""

    MAX_MRU_ENTRIES: int = 64

    def __init__(self, *, bookmark_store: CameraBookmarkStore | None = None) -> None:
        self._commands: dict[str, PaletteCommand] = {}
        self._mru: list[str] = []
        self.bookmarks = bookmark_store if bookmark_store is not None else CameraBookmarkStore()

    def clear_commands(self) -> None:
        self._commands.clear()

    def register(self, command: PaletteCommand) -> None:
        self._commands[command.command_id] = command

    def register_many(self, commands: Iterable[PaletteCommand]) -> None:
        for cmd in commands:
            self._commands[cmd.command_id] = cmd

    @property
    def registered_commands(self) -> tuple[PaletteCommand, ...]:
        return tuple(self._commands.values())

    @property
    def mru_ids(self) -> tuple[str, ...]:
        return tuple(self._mru)

    def record_execution(self, command_id: str) -> None:
        cid = str(command_id or "").strip()
        if not cid:
            return
        if cid in self._mru:
            self._mru.remove(cid)
        self._mru.insert(0, cid)
        if len(self._mru) > self.MAX_MRU_ENTRIES:
            del self._mru[self.MAX_MRU_ENTRIES :]

    def _mru_bonus(self, command_id: str) -> float:
        try:
            rank = self._mru.index(command_id)
        except ValueError:
            return 0.0
        # Top recent item gets +28, tapering smoothly across history.
        return max(2.0, 28.0 - rank * 1.5)

    def is_command_allowed(self, cmd: PaletteCommand, ctx: PaletteContext) -> bool:
        if not cmd.enabled:
            return False
        if cmd.mode == "vmf" and not ctx.is_vmf_mode:
            return False
        if cmd.mode == "procedural" and ctx.is_vmf_mode:
            return False
        if cmd.requires_selection and not ctx.has_selection:
            return False
        if ctx.is_playtest_active and not cmd.allowed_in_playtest:
            return False
        return True

    def _synthesize_goto_matches(
        self,
        query: str,
        ctx: PaletteContext,
        entities: Sequence[PaletteEntityEntry],
    ) -> list[PaletteMatch]:
        out: list[PaletteMatch] = []
        coords = parse_coordinate_query(query, default_z=ctx.default_ground_z)
        if coords is not None:
            x, y, z = coords
            cmd = PaletteCommand(
                command_id="goto:coord",
                title=f"Jump to Coordinates ({x:.0f}, {y:.0f}, {z:.0f})",
                subtitle="Move 2D & 3D camera to exact world HU coordinates",
                category="goto",
                allowed_in_playtest=False,
                payload=(("kind", "goto_coord"), ("xyz", coords)),
            )
            if self.is_command_allowed(cmd, ctx):
                out.append(PaletteMatch(command=cmd, score=500.0))

        sector = parse_minimap_sector_query(query, ctx.world_bounds_xy, default_z=ctx.default_ground_z)
        if sector is not None:
            code, xyz = sector
            cmd = PaletteCommand(
                command_id=f"goto:sector:{code}",
                title=f"Jump to Minimap Sector {code}",
                subtitle=f"Sector center ({xyz[0]:.0f}, {xyz[1]:.0f}, {xyz[2]:.0f}) HU",
                category="goto",
                allowed_in_playtest=False,
                payload=(("kind", "goto_sector"), ("sector", code), ("xyz", xyz)),
            )
            if self.is_command_allowed(cmd, ctx):
                out.append(PaletteMatch(command=cmd, score=490.0))

        hid = parse_hammer_id_query(query)
        if hid is not None and ctx.is_vmf_mode:
            for ent in entities:
                if ent.hammer_id == hid:
                    title_name = ent.targetname or ent.label or ent.classname
                    cmd = PaletteCommand(
                        command_id=f"entity:{ent.object_id}",
                        title=f"#{hid} · {title_name}",
                        subtitle=f"{ent.classname} @ ({ent.origin[0]:.0f}, {ent.origin[1]:.0f}, {ent.origin[2]:.0f})",
                        category="entity",
                        mode="vmf",
                        allowed_in_playtest=False,
                        payload=(("kind", "entity"), ("object_id", ent.object_id), ("hammer_id", hid)),
                    )
                    if self.is_command_allowed(cmd, ctx):
                        out.append(PaletteMatch(command=cmd, score=520.0))
        return out

    def _build_dynamic_commands(
        self,
        ctx: PaletteContext,
        *,
        entities: Sequence[PaletteEntityEntry] = (),
        assets: Sequence[PaletteAssetEntry] = (),
        materials: Sequence[str] = (),
        bookmarks: Sequence[CameraBookmarkSnapshot] = (),
    ) -> list[PaletteCommand]:
        items: list[PaletteCommand] = []

        for bm in bookmarks:
            tx, ty, tz = bm.target_xyz
            tag = "sidecar" if bm.persisted_in_vmf else "session"
            items.append(
                PaletteCommand(
                    command_id=f"bookmark:goto:{bm.slot}",
                    title=f"Bookmark {bm.slot}: {bm.name}",
                    subtitle=f"Jump camera to ({tx:.0f}, {ty:.0f}, {tz:.0f}) [{tag}]",
                    category="bookmark",
                    shortcut=f"Alt+{bm.slot}",
                    keywords=(str(bm.slot), f"slot{bm.slot}", "bookmark", "camera", bm.name),
                    allowed_in_playtest=False,
                    payload=(("kind", "bookmark_goto"), ("slot", bm.slot)),
                )
            )

        if ctx.is_vmf_mode:
            for ent in entities:
                if ent.object_id.startswith("convex_brush:"):
                    bid = ent.object_id.split(":", 1)[1]
                    display = ent.label or bid
                    kw = ["brush", "convex_brush", bid, ent.classname, ent.model, display]
                    items.append(
                        PaletteCommand(
                            command_id=ent.object_id,
                            title=f"Brush: {display}",
                            subtitle=f"{ent.classname} · ({ent.origin[0]:.0f}, {ent.origin[1]:.0f}, {ent.origin[2]:.0f})"
                            + (f" · {ent.model}" if ent.model else ""),
                            category="entity",
                            mode="any",
                            keywords=tuple(k for k in kw if k),
                            allowed_in_playtest=False,
                            payload=(("kind", "convex_brush"), ("brush_id", bid), ("xyz", ent.origin)),
                        )
                    )
                    continue
                hid_txt = f"#{ent.hammer_id}" if ent.hammer_id is not None else ent.object_id
                display = ent.targetname or ent.label or ent.classname
                kw = [ent.classname, ent.object_id, hid_txt]
                if ent.targetname:
                    kw.append(ent.targetname)
                if ent.model:
                    kw.append(ent.model)
                if ent.hammer_id is not None:
                    kw.append(str(ent.hammer_id))
                items.append(
                    PaletteCommand(
                        command_id=f"entity:{ent.object_id}",
                        title=f"{display} ({hid_txt})",
                        subtitle=f"{ent.classname} · ({ent.origin[0]:.0f}, {ent.origin[1]:.0f}, {ent.origin[2]:.0f})"
                        + (f" · {ent.model}" if ent.model else ""),
                        category="entity",
                        mode="vmf",
                        keywords=tuple(kw),
                        allowed_in_playtest=False,
                        payload=(("kind", "entity"), ("object_id", ent.object_id)),
                    )
                )

        for asset in assets:
            kw = [asset.entry_id, asset.category, asset.classname, asset.model]
            items.append(
                PaletteCommand(
                    command_id=f"asset:{asset.entry_id}",
                    title=f"Place: {asset.display_name}",
                    subtitle=" · ".join(p for p in (asset.category, asset.classname, asset.model) if p),
                    category="asset",
                    mode=asset.mode,
                    keywords=tuple(k for k in kw if k),
                    allowed_in_playtest=False,
                    payload=(("kind", "asset"), ("entry_id", asset.entry_id)),
                )
            )

        seen_mats: set[str] = set()
        for mat in materials:
            m = str(mat or "").strip()
            if not m or m.lower() in seen_mats:
                continue
            seen_mats.add(m.lower())
            short = m.rsplit("/", 1)[-1]
            items.append(
                PaletteCommand(
                    command_id=f"material:{m.lower()}",
                    title=f"Material: {short}",
                    subtitle=m,
                    category="material",
                    keywords=("material", "texture", "paint", m, short),
                    allowed_in_playtest=False,
                    payload=(("kind", "material"), ("material", m)),
                )
            )
        return items

    def search(
        self,
        query: str,
        ctx: PaletteContext,
        *,
        entities: Sequence[PaletteEntityEntry] = (),
        assets: Sequence[PaletteAssetEntry] = (),
        materials: Sequence[str] = (),
        bookmarks: Sequence[CameraBookmarkSnapshot] = (),
        limit: int = 40,
    ) -> tuple[PaletteMatch, ...]:
        """Return deterministically ranked palette matches filtered for *ctx*."""
        q = str(query or "").strip()
        synth = self._synthesize_goto_matches(q, ctx, entities)
        seen_ids: set[str] = {m.command.command_id for m in synth}

        candidates: list[PaletteCommand] = [
            cmd for cmd in self._commands.values() if self.is_command_allowed(cmd, ctx)
        ]
        # On empty query, keep startup view crisp: commands, tools & bookmarks (skip thousands of entities/materials).
        if q:
            dynamic = self._build_dynamic_commands(
                ctx,
                entities=entities,
                assets=assets,
                materials=materials,
                bookmarks=bookmarks,
            )
        else:
            dynamic = self._build_dynamic_commands(ctx, bookmarks=bookmarks)
        for cmd in dynamic:
            if cmd.command_id not in seen_ids and self.is_command_allowed(cmd, ctx):
                candidates.append(cmd)

        scored: list[PaletteMatch] = list(synth)
        for cmd in candidates:
            if cmd.command_id in seen_ids:
                continue
            res = score_palette_command(q, cmd)
            if res is None:
                continue
            base_score, positions = res
            mru_boost = self._mru_bonus(cmd.command_id)
            cat_bias = max(0.0, 6.0 - float(_CATEGORY_ORDER.get(cmd.category, 6)))
            if q and cmd.category == "bookmark" and q.isdigit() and cmd.payload_dict().get("slot") == int(q):
                base_score += 220.0
            scored.append(
                PaletteMatch(
                    command=cmd,
                    score=base_score + mru_boost + cat_bias,
                    match_positions=positions,
                )
            )
            seen_ids.add(cmd.command_id)

        scored.sort(
            key=lambda m: (
                -round(m.score, 4),
                _CATEGORY_ORDER.get(m.command.category, 99),
                m.command.title.lower(),
                m.command.command_id,
            )
        )
        return tuple(scored[: max(1, int(limit))])


__all__ = [
    "ACTION_PALETTE_METADATA",
    "CameraBookmarkSnapshot",
    "CameraBookmarkStore",
    "CommandPaletteService",
    "PaletteAssetEntry",
    "PaletteCategory",
    "PaletteCommand",
    "PaletteContext",
    "PaletteEntityEntry",
    "PaletteMatch",
    "PaletteMode",
    "SELECTION_REQUIRED_ACTIONS",
    "build_studio_builtin_commands",
    "category_display_label",
    "fuzzy_score_token",
    "parse_coordinate_query",
    "parse_hammer_id_query",
    "parse_minimap_sector_query",
    "score_palette_command",
]
