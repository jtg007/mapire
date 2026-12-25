"""Interactive 2D gameplay layout & terrain editor (Phase 3 + D-142/D-144/D-145/D-146)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QBrush, QColor, QFont, QImage, QKeySequence, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QShortcut
from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QFrame, QHBoxLayout, QLineEdit, QPlainTextEdit, QTextEdit, QWidget

from core import (
    AddPropZones, BuildPlot, CompoundCommand, CoreError, Faction, HeightField, MapZoneKind, Point2D,
    PropZoneKind, RemoveManualProp, Route, RouteAttachment, RouteEndpoint, RouteType, SculptKind,
    SculptStroke, SetGeneratedPropOverride, STARTER_BUILDING_SHORT_TAGS, STRUCTURE_KIND_SPECS,
    TerrainStyle, TexturePaintMode, WalkabilityBrushStroke, WalkabilityMode, apply_sculpt_strokes,
    build_map_zones_symmetric, create_structure, map_zone_spec, measure_ramp_metrics_on_field,
    mirror_structures, plateau_target_height_hu, harmonic_pad_smoothing_radius_hu, pad_ring_radii_for_state,
    point_in_polygon, point_inside_structure_footprint, rect_polygon, resolve_starter_building_plans_2d,
    style_pad_reach_params, symmetric_points, symmetric_polylines, symmetric_transforms,
)
from core.prop_zones import collect_excluded_manual_prop_ids, collect_excluded_override_source_ids
from core.props import PROP_KINDS
from core.mprefab import extract_vmf_mprefabs
from core.scene import (
    SceneBackend,
    VmfSelectionRef,
    extract_vmf_instances,
    extract_vmf_structures,
    hit_test_vmf_instance_2d,
    hit_test_vmf_mprefab_2d,
    hit_test_vmf_non_entity_2d,
    hit_test_vmf_structure_2d,
)
from core.terrain.grade_ramp import RAMP_DECK_WIDTH_FRACTION
from source.minimap_overview import overview_sector_grid
from source.world_hull import HULL_CEILING_CLEARANCE_HU, HULL_FLOOR_CLEARANCE_HU, HULL_THICKNESS_HU

from .prop_brush_tool import PropToolMode, build_erase_strokes_symmetric, build_paint_strokes_symmetric, build_prop_zones_symmetric, build_sculpt_strokes_symmetric, collect_erased_manual_prop_ids, generate_spray_props, prop_zone_hex, ramp_grade_hex, ramp_grade_label, selections_in_world_box, texture_paint_hex
from .artillery_range_tool import ArtilleryRangeState, draw_artillery_range_2d
from .building_visualizer_tool import BuildingVisualizerState, draw_building_visualizer_2d
from .mprefab_viewport_bridge import MprefabPlacementState, bind_mprefab_2d_signals, draw_map_editor_mprefabs_2d, handle_mprefab_key_step_2d, hit_test_mprefab_2d
from .prop_snap_controller_3d import is_ctrl_freehand_active
from .prop_picker_dialog import PropPickerDialog
from .structure_tool import draw_structures_2d
from .studio_clipboard import clone_procedural_selection_to, clone_procedural_selections_to
from .vmf_io_overlay_2d import draw_convex_brushes_2d, draw_vmf_io_links_2d, draw_vmf_mirror_axis_2d, draw_vmf_structures_and_instances_2d, draw_vmf_vis_helpers_2d
from .vmf_selection_2d import draw_vmf_selection_highlights_2d, finish_vmf_marquee_2d, handle_vmf_select_press_2d, pick_vmf_object_2d

from core.lane_geometry import (
    bend_influence_span,
    bend_lane,
    evaluate_catmull_rom,
    extract_control_points,
    insert_control_point,
    simplify_route,
    smooth_stroke,
    span_midpoints,
)
from .map_layers import (
    DEFAULT_SNAP_GRID_HU,
    MapOverlayFlags,
    RulerMeasurement,
    SnapMode,
    SymmetryMode,
    TopoRenderResult,
    contour_overlay_rgba,
    measure_line_of_sight,
    measure_surface_line_of_sight,
    probe_surface_at,
    probe_terrain_at,
    render_topo_map,
    slope_overlay_rgba,
    snap_point,
    symmetric_point,
    symmetric_yaw,
    topo_rgb_from_heightfield,
)
from .topo_painter import (
    draw_topo_contour_labels,
    draw_topo_legend_card,
    draw_topo_peaks,
    draw_topo_scale_bar,
    draw_topo_sector_grid,
)
from .map_overlay import (
    SIDEBAR_TOOLS,
    TOOL_INFO,
    VIEW_3D,
    VIEW_LAYOUT,
    VIEW_TERRAIN,
    VIEW_TOPO,
    MapCursorHud,
    MapHint,
    MapLayersBar,
    MapToolOptionsBar,
    MapToolPalette,
    MapViewSwitch,
    draw_map_badge,
    terrain_shade_rgb,
)
from .selection_context_bar import describe_unified_selection_context, node_ramp_warning
from .tool_option_icons import format_delete_attached_routes_prompt, selection_display_label
from .project_controller import ProjectController
from .tool_groups import is_tool_available
from .tools import EditorTool, Selection, SelectionKind
from .viewport_context_menu import RightClickGestureTracker
from .viewport_header_style import (
    ViewportHeaderBar,
    build_viewport_2d_header_overflow,
    configure_viewport_header_bar,
)
from .viewport_quickstart_overlay import draw_layout_cad_grid
from .transforms import ScreenPoint, WorldScreenTransform
from .vmf_route_edit_2d import (
    VmfOverlayEdit2DController,
    commit_vmf_sculpt_or_paint_2d,
    draw_vmf_paint_hover_2d,
    draw_vmf_sculpt_stroke_2d,
    start_vmf_sculpt_or_paint_2d,
    update_vmf_sculpt_or_paint_2d,
    vmf_paint_hover_hint,
    vmf_sculpt_color,
    vmf_sculpt_hover_hint,
)
from .vmf_cordon_overlay import VmfCordonDrag2DController, draw_vmf_cordon_2d
from .vmf_mprefab_bridge import draw_vmf_mprefabs_2d
from .vmf_topdown_cpu import build_prop_topdown_key, build_surface_topdown_key
from .vmf_topdown_renderer import VmfTopDownRenderer
from .z_cutaway_controller import ZCutawayHeaderButton, ZCutawayState
from .walkability_view import heightfield_walkability_rgba, walkability_overlay_options, walkability_overlay_rgba
from .map_zone_visuals import (
    draw_map_zones_2d,
    draw_vmf_block_zones_2d,
    format_zone_tool_context_html,
    hit_test_map_zone,
)


_ROUTE_TOOLS = (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE)
_ROUTE_DRAG_PX = 5.0
_SELECT_ROUTE_DRAG_PX = 14.0
_HANDLE_DRAG_PX = 6.0
_STROKE_SAMPLE_PX = 3.0
_STROKE_TOLERANCE_PX = 2.5
_SNAP_TAIL_PX = 8.0
_ROUTE_ACCENT = "#6cebd6"
_PROP_RADIUS = {kind.kind_id: kind.footprint_radius_hu for kind in PROP_KINDS}
_VMF_PROP_KINDS = ("prop", "resource_prop", "building", "crate")


@dataclass(frozen=True)
class _RouteHit:
    route: Route
    segment: int
    point: Point2D


@dataclass
class _RouteStroke:
    press: ScreenPoint
    start: RouteEndpoint | RouteAttachment | None
    samples: list[Point2D]
    preview: tuple[Point2D, ...] = ()


@dataclass
class _RouteBend:
    hit: _RouteHit
    press: ScreenPoint
    radius_hu: float
    target: Point2D
    points: tuple[Point2D, ...]
    drag_threshold_px: float = _ROUTE_DRAG_PX


@dataclass
class _WaypointDrag:
    route: Route
    controls: tuple[Point2D, ...]
    index: int
    current: Point2D
    inserted: bool = False
    press_screen: ScreenPoint | None = None
    engaged: bool = False


@dataclass
class _PadResize:
    selection: Selection
    center: Point2D
    original_radius_hu: float
    radius_hu: float
    min_hu: float
    max_hu: float
    step_hu: float = 32.0


_PAD_RESIZE_KINDS = frozenset({
    SelectionKind.BASE,
    SelectionKind.BUILD_PLOT,
    SelectionKind.RESOURCE,
    SelectionKind.JUNCTION,
})
_PAD_RESIZE_BOUNDS_HU: dict[SelectionKind, tuple[float, float]] = {
    SelectionKind.BASE: (512.0, 4096.0),
    SelectionKind.BUILD_PLOT: (256.0, 6144.0),
    SelectionKind.RESOURCE: (256.0, 2048.0),
    SelectionKind.JUNCTION: (128.0, 4096.0),
}


@dataclass
class _SculptDrag:
    points: list[Point2D]
    target_height_hu: float | None = None


class MapEditor(QWidget):
    """Render the controller state and turn mouse actions into core commands."""

    tool_changed = Signal(str)
    tactical_overlays_changed = Signal()
    selection_changed = Signal(object)
    message = Signal(str)
    view_mode_changed = Signal(str)
    viewport_changed = Signal(object)
    overlays_changed = Signal(object)
    z_cutaway_changed = Signal(object)  # ZCutawayState
    context_changed = Signal()
    context_menu_requested = Signal(object, object)  # (QPoint global_pos, tuple[float, float, float] | None)
    layout_edited = Signal()
    # Wave-2 & Wave-3 non-destructive VMF editing signals (D-161, D-162, VMF 1)
    vmf_object_selected = Signal(object)                     # str | None
    vmf_io_target_picked = Signal(str)                       # object_id (Visual 2D I/O Pipette)
    vmf_io_pick_cancelled = Signal()
    vmf_object_toggled = Signal(str)                         # object_id (Shift-click)
    vmf_objects_selected = Signal(object)                    # tuple[str, ...] (2D box-select)
    vmf_object_moved = Signal(str, float, float, bool)       # (object_id, x, y, record_history)
    vmf_place_requested = Signal(float, float)               # (x, y)
    vmf_mprefab_place_requested = Signal(str, float, float, float, float)  # (asset_id, x, y, yaw_deg, z_offset_hu)
    vmf_mprefab_rotate_requested = Signal(str, float)        # (instance_id, delta_yaw_deg)
    vmf_structure_requested = Signal(str, float, float, float)  # (kind, x, y, yaw_deg)
    vmf_object_delete_requested = Signal(str)                # object_id
    vmf_objects_delete_requested = Signal(object)            # tuple[str, ...]
    vmf_duplicate_requested = Signal()
    vmf_zone_polygon_drawn = Signal(object)                  # tuple[tuple[float, float], ...]
    vmf_sculpt_stroke = Signal(str, object, float, float, object, str)  # (mode, pts_xy, radius, strength, target_z, falloff)
    vmf_base_requested = Signal(str, float, float)           # (faction, x, y)
    vmf_resource_requested = Signal(float, float)            # (x, y)
    vmf_cordon_changed = Signal(object, bool)                # (VmfCordonBox, record_history)
    vmf_build_plot_requested = Signal(float, float, float)   # (x, y, radius_hu)
    vmf_route_finished = Signal(object)                      # tuple[tuple[float, float], ...]
    vmf_clear_sculpts_requested = Signal()
    vmf_clear_paint_requested = Signal()
    vmf_block_zone_box_requested = Signal(float, float, float, float, object, bool)  # (x0, y0, x1, y1, ref_z, full_height)
    vmf_block_zone_polygon_requested = Signal(object, object, bool)                  # (points_xy, ref_z, full_height)
    vmf_block_zone_erase_requested = Signal(float, float, float, object)             # (x, y, radius_hu, ref_z)
    vmf_clear_block_zones_requested = Signal()
    vmf_zone_selected = Signal(object)                       # str | None (volume_id)
    vmf_zone_vertex_moved = Signal(str, int, float, float)   # (volume_id, vertex_idx, x, y)
    vmf_zone_vertex_insert_requested = Signal(str, int, float, float)
    vmf_zone_vertex_delete_requested = Signal(str, int)
    vmf_zone_delete_requested = Signal(str)
    vmf_route_selected = Signal(object)                      # str | None (route_id)
    vmf_route_waypoint_moved = Signal(str, int, float, float)
    vmf_route_waypoint_insert_requested = Signal(str, int, float, float)
    vmf_route_waypoint_delete_requested = Signal(str, int)
    vmf_route_delete_requested = Signal(str)
    vmf_ref_selected = Signal(object, object)                # (kind | None, item_id | None)
    vmf_ref_moved = Signal(str, str, float, float, bool)     # (kind, item_id, x, y, record_history)
    vmf_ref_cloned = Signal(str, str, float, float)          # (kind, item_id, x, y)
    vmf_ref_delete_requested = Signal(str, str)              # (kind, item_id)
    vmf_active_delete_requested = Signal()                   # unified Del/Backspace in VMF mode
    vmf_mirror_requested = Signal()                          # Mirror button in VMF mode
    vmf_preview_cancelled = Signal()                         # real OverlayHistory.cancel_preview() request

    def __init__(self, controller: ProjectController, parent: QWidget | None = None):
        super().__init__(parent)
        self.controller = controller
        self.current_tool = EditorTool.SELECT
        self.selection: Selection | None = None
        self.transform = WorldScreenTransform(
            controller.draft_state.map_width_hu,
            controller.draft_state.map_height_hu,
            1.0,
            1.0,
        )
        self._panning = False
        self._right_click_tracker = RightClickGestureTracker()
        self._pre_pan_cursor = None
        self._last_screen: ScreenPoint | None = None
        self._hover_screen: ScreenPoint | None = None
        self._hover_world: Point2D | None = None
        self._hover_selection: Selection | None = None
        self._embedded_palette_visible = True
        self._external_banner_active = False
        self._terrain_updating = False
        self._drag_selection: Selection | None = None
        self._drag_start_world: Point2D | None = None
        self._drag_current_world: Point2D | None = None
        self._drag_prop_destination: Point2D | None = None
        self._drag_press_screen: ScreenPoint | None = None
        self._drag_threshold_px: float = 0.0
        self._drag_engaged: bool = False
        self._shift_clone_pending: tuple[Selection, ScreenPoint, Point2D] | None = None
        self._shift_clone_engaged: bool = False
        self._shift_clone_world: Point2D | None = None
        self._waypoint_drag: _WaypointDrag | None = None
        self._hover_control_index: int | None = None
        self._hover_midpoint_index: int | None = None
        self._pad_resize: _PadResize | None = None
        self._hover_pad_resize_handle: bool = False
        self._sculpt_drag: _SculptDrag | None = None
        self._sculpt_preview_image: QImage | None = None
        self._defer_sculpt_views: bool = False
        self._measure_start: Point2D | None = None
        self._measure_result: RulerMeasurement | None = None
        self._vmf_selected_object_id: str | None = None
        self._vmf_selected_object_ids: tuple[str, ...] = ()
        self._vmf_marquee_additive: bool = False
        self._vmf_hover_object_id: str | None = None
        self._vmf_drag_object_id: str | None = None
        self._vmf_drag_last_xy: tuple[float, float] | None = None
        self._vmf_sculpt_points: list[tuple[float, float]] | None = None
        self._vmf_block_box_start: Point2D | None = None
        self._vmf_block_box_current: Point2D | None = None
        self._vmf_sculpt_mode: str = "raise"
        self._vmf_sculpt_target_z: float | None = None
        self._vmf_zone_drawing: bool = False
        self._vmf_zone_draft_points: list[tuple[float, float]] = []
        self._vmf_edit_2d = VmfOverlayEdit2DController()
        self._vmf_cordon_2d = VmfCordonDrag2DController()
        self._vmf_io_graph = None
        self._vmf_io_pick_active: bool = False
        self._vmf_mirror_axis = None
        self._vmf_vis_helpers, self._vmf_vis_helpers_visible = (), True
        self._vmf_structures, self._vmf_instances = (), ()
        self._vmf_selected_refs: tuple[VmfSelectionRef, ...] = ()
        self._walkability_brush_points: list[Point2D] | None = None
        self._walkability_brush_blocked: bool = True
        self._route_drawing = False
        self._route_start_connection: RouteEndpoint | RouteAttachment | None = None
        self._route_points: list[Point2D] = []
        self._route_checkpoints: list[int] = []
        self._route_preview_world: Point2D | None = None
        self._route_snap: Point2D | None = None
        self._stroke: _RouteStroke | None = None
        self._bend: _RouteBend | None = None
        self._bend_hover: _RouteHit | None = None
        self._route_width_preview: tuple[str, float] | None = None
        self._pad_radius_preview: tuple[Selection, float] | None = None
        self._paint_drag_points: list[Point2D] | None = None
        self._prop_spray_points: list[Point2D] | None = None
        self._prop_erase_points: list[Point2D] | None = None
        self._prop_zone_points: list[Point2D] = []
        self._map_zone_points: list[Point2D] = []
        self._map_zone_box_start: Point2D | None = None
        self._map_zone_box_current: Point2D | None = None
        self._multi_selection: list[Selection] = []
        self._marquee_start_screen: ScreenPoint | None = None
        self._marquee_current_screen: ScreenPoint | None = None
        self._game_dir_provider = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(320, 240)
        # D-142/D-146: tools, view switch, layers, options, cursor HUD and hints float on the map.
        self.view_mode = VIEW_LAYOUT
        self._user_chose_view = False
        self.overlay_flags = MapOverlayFlags()
        self.symmetry_mode = self.controller.state.symmetry_mode
        self.snap_grid_hu = DEFAULT_SNAP_GRID_HU
        self.snap_mode = SnapMode.SMART
        self._terrain_image: QImage | None = None
        self._terrain_image_source: object | None = None
        # D-144: in-game look rendered from the game files; used while it belongs to the shown terrain.
        self._appearance_image: QImage | None = None
        self._appearance_source: object | None = None
        self._staged_appearance_qimage: tuple[object, QImage] | None = None
        self._terrain_pixmap: QPixmap | None = None
        self._terrain_pixmap_key: int | None = None
        # Hold-last-frame & smooth crossfade state (prevents gray relief flashes on rebuild).
        self._appearance_pending = False
        self._last_appearance_pixmap: QPixmap | None = None
        self._last_appearance_world_size: tuple[float, float] | None = None
        self._held_appearance_pixmap: QPixmap | None = None
        self._held_appearance_world_size: tuple[float, float] | None = None
        self._held_props: tuple = ()
        self._held_props_world_size: tuple[float, float] | None = None
        self._fade_from_pixmap: QPixmap | None = None
        self._fade_start_time: float = 0.0
        self._fade_progress: float = 1.0
        self._fade_duration_s: float = 0.12
        self._fade_timer = QTimer(self)
        self._fade_timer.setInterval(16)
        self._fade_timer.timeout.connect(self._step_appearance_fade)
        # Pre-allocated prop pens/brushes to avoid per-prop allocations on every paintEvent.
        self._prop_pen_compact = QPen(QColor(18, 24, 22, 130), 1.0)
        self._prop_pen_manual = QPen(QColor(21, 32, 24, 185), 1.2)
        self._prop_pen_selected = QPen(QColor("#ffffff"), 1.8)
        self._prop_pen_footprint = QPen(QColor(255, 255, 255, 130), 1.0, Qt.PenStyle.DashLine)
        self._prop_brushes_compact = (
            QBrush(QColor(152, 162, 174, 72)),   # rock
            QBrush(QColor(84, 186, 108, 78)),    # tree
            QBrush(QColor(132, 188, 88, 68)),    # bush / other
        )
        self._prop_brushes_manual = (
            QBrush(QColor(160, 169, 180, 110)),
            QBrush(QColor(91, 199, 114, 110)),
            QBrush(QColor(140, 199, 91, 110)),
        )
        self._prop_brushes_selected = (
            QBrush(QColor(160, 169, 180, 150)),
            QBrush(QColor(91, 199, 114, 150)),
            QBrush(QColor(140, 199, 91, 150)),
        )
        self._prop_arrow_pen_manual = QPen(QColor("#e5f0d8"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        self._prop_arrow_pen_selected = QPen(QColor("#ffe66d"), 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap)
        self._prop_label_pen = QPen(QColor("#f1f6fa"), 1)
        self._prop_label_font = QFont("Sans", 8)
        # Cached analysis overlays keyed by TerrainResult identity.
        self._contour_image: QImage | None = None
        self._contour_source: object | None = None
        self._slope_image: QImage | None = None
        self._slope_source: object | None = None
        self._walkability_image: QImage | None = None
        self._walkability_source: object | None = None
        self._topo_image: QImage | None = None
        self._topo_result: TopoRenderResult | None = None
        self._topo_source: object | None = None
        self._topo_pixmap: QPixmap | None = None
        self._topo_pixmap_key: int | None = None
        # D-160/D-163: Optional SceneBackend + true-to-game orthographic top-down renderer & cache.
        self._scene_backend: SceneBackend | None = None
        self._scene_preview_package = None
        self._scene_topdown_renderer = VmfTopDownRenderer(max_size_px=1536)
        self._inspection_layers: frozenset[str] = frozenset()
        self._scene_bg_pixmap: QPixmap | None = None
        self._scene_bg_key: tuple[object, ...] | None = None
        self._scene_overlay_cache: dict[str, tuple[tuple[object, ...], QImage]] = {}
        self._scene_topo_cache: tuple[tuple[object, ...], TopoRenderResult, QImage] | None = None

        self.header_bar = ViewportHeaderBar(self)
        hdr_layout = configure_viewport_header_bar(self.header_bar)

        self.tool_palette = MapToolPalette(self)
        self.tool_palette.tool_selected.connect(self.set_tool)
        self.view_switch = MapViewSwitch(self.header_bar, docked=True)
        self.view_switch.view_selected.connect(lambda view: self.set_view_mode(view, user=True))
        self.view_switch.fit_requested.connect(self.fit_map)
        self.layers_bar = MapLayersBar(self.header_bar, docked=True)
        self.layers_bar.set_symmetry(self.symmetry_mode)
        self.layers_bar.overlays_changed.connect(self._on_overlays_changed)
        self.layers_bar.symmetry_changed.connect(self._on_symmetry_changed)
        self.layers_bar.snap_changed.connect(self._on_snap_changed)
        self.layers_bar.snap_mode_changed.connect(self._on_snap_mode_changed)
        self._z_cutaway_state = ZCutawayState()
        self.z_cutaway_button = ZCutawayHeaderButton(self.layers_bar)
        self.z_cutaway_button.state_changed.connect(lambda st: self.set_z_cutaway_state(st, emit=True))
        layers_lay = self.layers_bar.layout()
        if layers_lay is not None and hasattr(layers_lay, "insertWidget"):
            layers_lay.insertWidget(0, self.z_cutaway_button)
        hdr_layout.addWidget(self.view_switch, 0)
        hdr_layout.addStretch(1)
        hdr_layout.addWidget(self.layers_bar, 0)
        self._header_overflow = build_viewport_2d_header_overflow(
            self.header_bar,
            self.layers_bar,
            overlays_button=self.layers_bar.overlays_button,
            sym_divider=self.layers_bar._sym_divider,
            symmetry_button=self.layers_bar.symmetry_button,
            fix_symmetry_button=self.layers_bar.fix_symmetry_button,
            snap_button=self.layers_bar.snap_button,
            show_fix_symmetry=lambda: not self.layers_bar._vmf_mode,
            z_cutaway_button=self.z_cutaway_button,
        )
        self.tool_options_bar = MapToolOptionsBar(self)
        self.tool_options_bar.set_terrain_style(
            self.controller.draft_state.terrain_settings.style,
            self.controller.draft_state.textures,
        )
        self.tool_options_bar.clear_sculpts_requested.connect(self._clear_sculpts)
        self.tool_options_bar.texture_paint_changed.connect(self._on_texture_paint_options_changed)
        self.tool_options_bar.clear_paint_requested.connect(self._clear_texture_paint)
        self.tool_options_bar.propose_plots_requested.connect(self._propose_plots)
        self.tool_options_bar.prop_options_changed.connect(self._on_prop_options_changed)
        self.tool_options_bar.structure_settings_changed.connect(self._on_structure_options_changed)
        self.tool_options_bar.building_visualizer_changed.connect(self._on_tactical_overlay_changed)
        self.tool_options_bar.artillery_range_changed.connect(self._on_tactical_overlay_changed)
        self.tool_options_bar.prop_display_changed.connect(self.context_changed.emit)
        self.tool_options_bar.prop_picker_requested.connect(self._open_prop_picker_dialog)
        self.tool_options_bar.prop_tool_mode_changed.connect(self._on_prop_tool_mode_changed)
        self.tool_options_bar.finish_prop_zone_requested.connect(self.finish_active_prop_zone)
        self.tool_options_bar.finish_map_zone_requested.connect(self.finish_active_map_zone)
        self.tool_options_bar.clear_prop_zones_requested.connect(self._clear_prop_zones)
        self.tool_options_bar.clear_foliage_erases_requested.connect(self._clear_foliage_erases)
        delete_prop = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.tool_options_bar.prop_container)
        delete_prop.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        delete_prop.activated.connect(self._delete_selection)
        self.tool_options_bar.sculpt_changed.connect(self.context_changed.emit)
        self.tool_options_bar.walkability_options_changed.connect(self._on_walkability_options_changed)
        self.tool_options_bar.walkability_auto_toggled.connect(self._on_walkability_auto_toggled)
        self.tool_options_bar.clear_walkability_requested.connect(self._clear_walkability_edits)
        self.tool_options_bar.radius_slider.valueChanged.connect(lambda _v: self.context_changed.emit())
        self.tool_options_bar.plot_radius_slider.valueChanged.connect(lambda _v: self.context_changed.emit())
        self.tool_options_bar.simplify_route_requested.connect(self._simplify_selected_route)
        self.tool_options_bar.finish_route_requested.connect(self.finish_active_route)
        self.tool_options_bar.bend_radius_changed.connect(self._on_bend_radius_changed)
        self.tool_options_bar.route_width_previewed.connect(self._on_route_width_previewed)
        self.tool_options_bar.route_width_committed.connect(self._on_route_width_committed)
        self.tool_options_bar.duplicate_selection_requested.connect(self._duplicate_selection)
        self.tool_options_bar.mirror_selection_requested.connect(self._mirror_selection)
        self.tool_options_bar.focus_selection_requested.connect(self.focus_selection_camera)
        self.tool_options_bar.delete_selection_requested.connect(self._delete_selection)
        sel_bar = self.tool_options_bar.selection_bar
        sel_bar.route_type_changed.connect(self._on_route_type_changed)
        sel_bar.route_variation_committed.connect(self._on_route_variation_committed)
        sel_bar.route_tuning_committed.connect(self._on_route_tuning_committed)
        sel_bar.route_bend_requested.connect(lambda: self.set_tool(EditorTool.CURVE_ROUTE))
        sel_bar.junction_height_committed.connect(self._on_junction_height_committed)
        sel_bar.junction_radius_previewed.connect(self._on_junction_radius_previewed)
        sel_bar.junction_radius_committed.connect(self._on_junction_radius_committed)
        sel_bar.junction_radius_reset_requested.connect(self._on_junction_radius_reset)
        sel_bar.junction_variation_committed.connect(self._on_junction_variation_committed)
        sel_bar.junction_tuning_committed.connect(self._on_junction_tuning_committed)
        sel_bar.resource_height_committed.connect(self._on_resource_height_committed)
        sel_bar.resource_radius_previewed.connect(self._on_resource_radius_previewed)
        sel_bar.resource_radius_committed.connect(self._on_resource_radius_committed)
        sel_bar.resource_radius_reset_requested.connect(self._on_resource_radius_reset)
        sel_bar.resource_value_committed.connect(self._on_resource_value_committed)
        sel_bar.base_height_committed.connect(self._on_base_height_committed)
        sel_bar.base_radius_previewed.connect(self._on_base_radius_previewed)
        sel_bar.base_radius_committed.connect(self._on_base_radius_committed)
        sel_bar.base_radius_reset_requested.connect(self._on_base_radius_reset)
        sel_bar.base_starter_buildings_reset_requested.connect(self._on_base_starter_buildings_reset)
        self.tool_options_bar.base_starter_options_changed.connect(self.refresh)
        sel_bar.build_plot_radius_previewed.connect(self._on_build_plot_radius_previewed)
        sel_bar.build_plot_radius_committed.connect(self._on_build_plot_radius_committed)
        sel_bar.build_plot_faction_committed.connect(self._on_build_plot_faction_committed)
        sel_bar.prop_zone_kind_committed.connect(self._on_prop_zone_kind_committed)
        sel_bar.prop_zone_density_committed.connect(self._on_prop_zone_density_committed)
        sel_bar.prop_zone_mix_committed.connect(self._on_prop_zone_mix_committed)
        sel_bar.map_zone_updated.connect(self._on_map_zone_updated)
        self._mprefab_placement = MprefabPlacementState()
        bind_mprefab_2d_signals(self)
        self.hint = MapHint(self)
        self.cursor_hud = MapCursorHud(self)
        self.message.connect(self._show_hint_text)

        self.tool_actions: dict[EditorTool, QAction] = {}
        for tool in SIDEBAR_TOOLS:
            title, key, _how = TOOL_INFO[tool]
            action = QAction(title, self)
            action.setShortcut(QKeySequence(key))
            action.setShortcutContext(Qt.ShortcutContext.WindowShortcut)
            action.triggered.connect(lambda _checked=False, chosen=tool: self.set_tool(chosen))
            self.addAction(action)
            self.tool_actions[tool] = action
        fit_shortcut = QShortcut(QKeySequence("F"), self)
        fit_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        fit_shortcut.activated.connect(self._on_focus_or_fit_shortcut)
        for key, mode in (("1", VIEW_LAYOUT), ("2", VIEW_TERRAIN), ("3", VIEW_TOPO), ("4", VIEW_3D)):
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(lambda m=mode: self.set_view_mode(m, user=True))
        shrink_sc = QShortcut(QKeySequence("["), self)
        shrink_sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shrink_sc.activated.connect(lambda: self._nudge_brush(-1))
        grow_sc = QShortcut(QKeySequence("]"), self)
        grow_sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        grow_sc.activated.connect(lambda: self._nudge_brush(1))
        self._show_tool_hint()

    def _nudge_brush(self, delta: int) -> None:
        if not self.isVisible():
            return
        if self.current_tool is EditorTool.SCULPT:
            self.tool_options_bar.adjust_sculpt_radius(delta)
            self._position_floating_controls()
            self.update()
        elif self.current_tool is EditorTool.TEXTURE_PAINT:
            self.tool_options_bar.adjust_texture_paint_radius(delta)
            self._position_floating_controls()
            self.update()
        elif self.current_tool is EditorTool.WALKABILITY_ZONE:
            if self.tool_options_bar.walkability_brush_mode in ("block", "unblock"):
                self.tool_options_bar.adjust_walkability_radius(delta)
                self._position_floating_controls()
                self.update()
        elif self.current_tool is EditorTool.CURVE_ROUTE or (
            self.current_tool is EditorTool.SELECT
            and self.selection is not None
            and self.selection.kind is SelectionKind.ROUTE
        ):
            self.tool_options_bar.adjust_bend_radius(delta)
            self._position_floating_controls()
            self.update()
        elif self.current_tool is EditorTool.PROP and self.tool_options_bar.prop_tool_mode in (
            PropToolMode.SPRAY,
            PropToolMode.ERASE,
        ):
            self.tool_options_bar.adjust_prop_brush_radius(delta)
            self._position_floating_controls()
            self.update()
        elif self.current_tool is EditorTool.SELECT and self._selected_props():
            self._rotate_selected_props(delta * 15.0)
        elif self.current_tool is EditorTool.PROP or (self.selection is not None and self.selection.kind is SelectionKind.PROP):
            self.tool_options_bar.rotate_prop_yaw(delta * 15.0)
            self.update()
        elif self.current_tool is EditorTool.BUILDING_VISUALIZER:
            self.tool_options_bar.building_visualizer_widget.rotate_yaw(delta * 15.0)
            self.update()

    @property
    def building_visualizer_state(self) -> BuildingVisualizerState:
        return self.tool_options_bar.building_visualizer_widget.state

    @property
    def artillery_range_state(self) -> ArtilleryRangeState:
        return self.tool_options_bar.artillery_range_widget.state

    def set_tactical_overlay_states(
        self,
        building_state: BuildingVisualizerState,
        artillery_state: ArtilleryRangeState,
    ) -> None:
        self.tool_options_bar.building_visualizer_widget.set_state(building_state)
        self.tool_options_bar.artillery_range_widget.set_state(artillery_state)
        self.update()

    def sync_tactical_overlay_widgets(self) -> None:
        self.tool_options_bar.building_visualizer_widget.sync_from_state()
        self.tool_options_bar.artillery_range_widget.sync_from_state()
        self.update()

    def _on_tactical_overlay_changed(self) -> None:
        self.tactical_overlays_changed.emit()
        self.context_changed.emit()
        self.update()

    def _press_building_visualizer(self, world: Point2D) -> None:
        snapped = self._snap_world(self._limit_world(world))
        bstate = self.building_visualizer_state
        removed = bstate.unpin_near(snapped.x, snapped.y, max_dist_hu=240.0)
        if removed is not None:
            self.message.emit(f"Unpinned #{removed.pin_id} ({removed.faction.value} {removed.kind.value}).")
        else:
            pin = bstate.pin_at(snapped.x, snapped.y)
            spec = bstate.current_spec
            self.message.emit(
                f"Pinned #{pin.pin_id} {spec.display_title} ({pin.yaw_degrees:.0f}°). Click near pin to remove."
            )
        self.tool_options_bar.building_visualizer_widget.sync_from_state()
        self._on_tactical_overlay_changed()

    def _press_artillery_range(self, world: Point2D) -> None:
        pt = self._limit_world(world)
        astate = self.artillery_range_state
        removed = astate.unpin_near(pt.x, pt.y, max_dist_hu=340.0)
        if removed is not None:
            self.message.emit(f"Unpinned Artillery #{removed[0]}.")
        else:
            pin = astate.pin_at(pt.x, pt.y)
            self.message.emit(
                f"Pinned Artillery #{pin[0]} at ({pin[1]:.0f}, {pin[2]:.0f}). Click near pin to remove."
            )
        self.tool_options_bar.artillery_range_widget.sync_from_state()
        self._on_tactical_overlay_changed()

    def _on_bend_radius_changed(self, _radius_hu: float) -> None:
        self._position_floating_controls()
        self.context_changed.emit()
        self.update()

    def set_route_width_preview(self, route_id: str | None, width_hu: float | None) -> None:
        """Preview a route's corridor width live on the 2D map before committing."""

        if route_id is None or width_hu is None:
            if self._route_width_preview is not None:
                self._route_width_preview = None
                self.update()
            return
        self._route_width_preview = (route_id, float(width_hu))
        self.update()

    def set_pad_radius_preview(self, selection: Selection | None, radius_hu: float | None) -> None:
        """Preview any pad's flat + harmonic smoothing rings live on the 2D map before committing."""

        if selection is None or radius_hu is None:
            if self._pad_radius_preview is not None:
                self._pad_radius_preview = None
                self.update()
            return
        self._pad_radius_preview = (selection, float(radius_hu))
        self.update()

    def set_junction_radius_preview(self, junction_id: str | None, radius_hu: float | None) -> None:
        """Preview one junction's individual basin radius live on the 2D map before committing."""

        if junction_id is None or radius_hu is None:
            self.set_pad_radius_preview(None, None)
            return
        self.set_pad_radius_preview(Selection.junction(junction_id), radius_hu)

    def _on_route_width_previewed(self, width_hu: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.ROUTE:
            return
        self._position_floating_controls()
        self.set_route_width_preview(self.selection.object_id, width_hu)

    def _on_route_width_committed(self, width_hu: float) -> None:
        self._route_width_preview = None
        if self.selection is None or self.selection.kind is not SelectionKind.ROUTE:
            return
        try:
            route = self.controller.route(self.selection.object_id)
        except StopIteration:
            return
        width = float(width_hu)
        if width <= 0.0 or abs(width - float(route.width_hu)) < 1e-6:
            self.update()
            return
        updated = self._try_result(
            lambda: self.controller.set_route_width(route.route_id, width, symmetry_mode=self.symmetry_mode)
        )
        if updated:
            if len(updated) > 1:
                self.message.emit(
                    f"Set {updated[0].route_id} & {updated[1].route_id} width to {width:.0f} HU (mirrored). Ctrl+Z undoes."
                )
            else:
                self.message.emit(f"Set {route.route_id} width to {width:.0f} HU. Ctrl+Z undoes.")
            self.layout_edited.emit()
        self.refresh()

    # ------------------------------------------------------------ Unified bottom selection handlers
    def _on_route_type_changed(self, value: str) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.ROUTE:
            return
        try:
            route = self.controller.route(self.selection.object_id)
            new_type = RouteType(value)
        except (StopIteration, ValueError):
            return
        if route.route_type is new_type:
            return
        if self._try(lambda: self.controller.update_route(replace(route, route_type=new_type))):
            self.layout_edited.emit()
        self.refresh()

    def _on_route_variation_committed(self, height_variation: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.ROUTE:
            return
        try:
            route = self.controller.route(self.selection.object_id)
        except StopIteration:
            return
        if abs(float(route.height_variation) - float(height_variation)) < 1e-6:
            return
        if self._try(
            lambda: self.controller.set_route_height_variation(
                route.route_id, float(height_variation), symmetry_mode=self.symmetry_mode
            )
        ):
            self.layout_edited.emit()
        self.refresh()

    def _on_route_tuning_committed(self, payload: dict) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.ROUTE:
            return
        try:
            route = self.controller.route(self.selection.object_id)
        except StopIteration:
            return
        if self._try(
            lambda: self.controller.update_route_tuning(
                route.route_id,
                prop_tree_multiplier=payload.get("prop_tree_multiplier"),
                prop_rock_multiplier=payload.get("prop_rock_multiplier"),
                prop_bush_multiplier=payload.get("prop_bush_multiplier"),
                floor_undulation_hu=payload.get("floor_undulation_hu"),
                clear_floor_undulation=bool(payload.get("clear_floor_undulation", False)),
                symmetry_mode=self.symmetry_mode,
            )
        ):
            self.layout_edited.emit()
        self.refresh()

    def _on_junction_height_committed(self, base_height: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.JUNCTION:
            return
        try:
            j = self.controller.junction(self.selection.object_id)
        except StopIteration:
            return
        if abs(float(j.base_height) - float(base_height)) < 1e-6:
            return
        if self._try(
            lambda: self.controller.update_junction(
                j.junction_id, base_height=float(base_height), symmetry_mode=self.symmetry_mode
            )
        ):
            warn = node_ramp_warning(self.controller.draft_state, "JUNCTION", j.junction_id)
            if warn:
                self.message.emit(warn)
            self.layout_edited.emit()
        self.refresh()

    def _on_junction_radius_previewed(self, radius: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.JUNCTION:
            return
        self.set_junction_radius_preview(self.selection.object_id, radius)

    def _on_junction_radius_committed(self, radius: float) -> None:
        self.set_junction_radius_preview(None, None)
        if self.selection is None or self.selection.kind is not SelectionKind.JUNCTION:
            return
        try:
            j = self.controller.junction(self.selection.object_id)
        except StopIteration:
            return
        if j.radius is not None and abs(float(j.radius) - float(radius)) < 1e-6:
            return
        if self._try(
            lambda: self.controller.update_junction(
                j.junction_id, radius=float(radius), symmetry_mode=self.symmetry_mode
            )
        ):
            self.layout_edited.emit()
        self.refresh()

    def _on_junction_radius_reset(self) -> None:
        self.set_junction_radius_preview(None, None)
        if self.selection is None or self.selection.kind is not SelectionKind.JUNCTION:
            return
        try:
            j = self.controller.junction(self.selection.object_id)
        except StopIteration:
            return
        if j.radius is None:
            return
        if self._try(
            lambda: self.controller.update_junction(
                j.junction_id, clear_radius=True, symmetry_mode=self.symmetry_mode
            )
        ):
            self.layout_edited.emit()
        self.refresh()

    def _on_junction_variation_committed(self, height_variation: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.JUNCTION:
            return
        try:
            j = self.controller.junction(self.selection.object_id)
        except StopIteration:
            return
        if abs(float(j.height_variation) - float(height_variation)) < 1e-6:
            return
        if self._try(
            lambda: self.controller.update_junction(
                j.junction_id, height_variation=float(height_variation), symmetry_mode=self.symmetry_mode
            )
        ):
            self.layout_edited.emit()
        self.refresh()

    def _on_junction_tuning_committed(self, payload: dict) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.JUNCTION:
            return
        try:
            j = self.controller.junction(self.selection.object_id)
        except StopIteration:
            return
        if self._try(
            lambda: self.controller.update_junction(
                j.junction_id,
                prop_tree_multiplier=payload.get("prop_tree_multiplier"),
                prop_rock_multiplier=payload.get("prop_rock_multiplier"),
                prop_bush_multiplier=payload.get("prop_bush_multiplier"),
                floor_undulation_hu=payload.get("floor_undulation_hu"),
                clear_floor_undulation=bool(payload.get("clear_floor_undulation", False)),
                symmetry_mode=self.symmetry_mode,
            )
        ):
            self.layout_edited.emit()
        self.refresh()

    def _on_resource_height_committed(self, base_height: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.RESOURCE:
            return
        try:
            res = self.controller.resource(self.selection.object_id)
        except StopIteration:
            return
        if abs(float(res.base_height) - float(base_height)) < 1e-6:
            return
        if self._try(
            lambda: self.controller.update_resource(
                res.resource_id,
                base_height=float(base_height),
                keep_barracks_spot=True,
                symmetry_mode=self.symmetry_mode,
            )
        ):
            warn = node_ramp_warning(self.controller.draft_state, "RESOURCE", res.resource_id)
            if warn:
                self.message.emit(warn)
            self.layout_edited.emit()
        self.refresh()

    def _on_resource_value_committed(self, value_multiplier: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.RESOURCE:
            return
        try:
            res = self.controller.resource(self.selection.object_id)
        except StopIteration:
            return
        if abs(float(res.value_multiplier) - float(value_multiplier)) < 1e-6:
            return
        if self._try(
            lambda: self.controller.update_resource(
                res.resource_id,
                value_multiplier=float(value_multiplier),
                keep_barracks_spot=True,
                symmetry_mode=self.symmetry_mode,
            )
        ):
            self.message.emit(f"Set {res.resource_id} income multiplier to {value_multiplier:.2f}×. Ctrl+Z undoes.")
            self.layout_edited.emit()
        self.refresh()

    def _on_resource_radius_previewed(self, radius_hu: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.RESOURCE:
            return
        self.set_pad_radius_preview(self.selection, radius_hu)

    def _on_resource_radius_committed(self, radius_hu: float) -> None:
        self.set_pad_radius_preview(None, None)
        if self.selection is None or self.selection.kind is not SelectionKind.RESOURCE:
            return
        try:
            res = self.controller.resource(self.selection.object_id)
        except StopIteration:
            return
        if res.radius_hu is not None and abs(float(res.radius_hu) - float(radius_hu)) < 1e-6:
            return
        if self._try(
            lambda: self.controller.update_resource(
                res.resource_id,
                radius_hu=float(radius_hu),
                keep_barracks_spot=True,
                symmetry_mode=self.symmetry_mode,
            )
        ):
            self.message.emit(f"Set {res.resource_id} pad radius to {radius_hu:.0f} HU. Ctrl+Z undoes.")
            self.layout_edited.emit()
        self.refresh()

    def _on_resource_radius_reset(self) -> None:
        self.set_pad_radius_preview(None, None)
        if self.selection is None or self.selection.kind is not SelectionKind.RESOURCE:
            return
        try:
            res = self.controller.resource(self.selection.object_id)
        except StopIteration:
            return
        if res.radius_hu is None:
            return
        if self._try(
            lambda: self.controller.update_resource(
                res.resource_id,
                clear_radius=True,
                keep_barracks_spot=True,
                symmetry_mode=self.symmetry_mode,
            )
        ):
            self.layout_edited.emit()
        self.refresh()

    def _on_base_height_committed(self, base_height: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.BASE:
            return
        try:
            base = self.controller.base(self.selection.object_id)
        except ValueError:
            return
        if base is None or abs(float(base.base_height) - float(base_height)) < 1e-6:
            return
        if self._try(
            lambda: self.controller.update_base(
                base.faction, base_height=float(base_height), symmetry_mode=self.symmetry_mode
            )
        ):
            warn = node_ramp_warning(self.controller.draft_state, "BASE", base.faction.value)
            if warn:
                self.message.emit(warn)
            self.layout_edited.emit()
        self.refresh()

    def _on_base_radius_previewed(self, radius_hu: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.BASE:
            return
        self.set_pad_radius_preview(self.selection, radius_hu)

    def _on_base_radius_committed(self, radius_hu: float) -> None:
        self.set_pad_radius_preview(None, None)
        if self.selection is None or self.selection.kind is not SelectionKind.BASE:
            return
        try:
            base = self.controller.base(self.selection.object_id)
        except ValueError:
            return
        if base is None or (base.radius_hu is not None and abs(float(base.radius_hu) - float(radius_hu)) < 1e-6):
            return
        if self._try(
            lambda: self.controller.update_base(
                base.faction, radius_hu=float(radius_hu), symmetry_mode=self.symmetry_mode
            )
        ):
            self.message.emit(f"Set {base.faction.value} Base pad radius to {radius_hu:.0f} HU. Ctrl+Z undoes.")
            self.layout_edited.emit()
        self.refresh()

    def _on_base_radius_reset(self) -> None:
        self.set_pad_radius_preview(None, None)
        if self.selection is None or self.selection.kind is not SelectionKind.BASE:
            return
        try:
            base = self.controller.base(self.selection.object_id)
        except ValueError:
            return
        if base is None or base.radius_hu is None:
            return
        if self._try(
            lambda: self.controller.update_base(
                base.faction, clear_radius=True, symmetry_mode=self.symmetry_mode
            )
        ):
            self.layout_edited.emit()
        self.refresh()

    def _on_base_starter_buildings_reset(self) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.BASE:
            return
        try:
            fac = Faction(self.selection.object_id)
        except ValueError:
            return
        if self._try(lambda: self.controller.reset_starter_buildings(faction=fac, symmetry_mode=self.symmetry_mode)):
            self.message.emit(f"Reset {fac.value} starter buildings to auto-layout. Ctrl+Z undoes.")
        self.refresh()

    def _on_build_plot_radius_previewed(self, radius_hu: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.BUILD_PLOT:
            return
        self.set_pad_radius_preview(self.selection, radius_hu)

    def _on_build_plot_radius_committed(self, radius_hu: float) -> None:
        self.set_pad_radius_preview(None, None)
        if self.selection is None or self.selection.kind is not SelectionKind.BUILD_PLOT:
            return
        try:
            plot = self.controller.build_plot(self.selection.object_id)
        except StopIteration:
            return
        if abs(float(plot.radius_hu) - float(radius_hu)) < 1e-6:
            return
        if self._try(
            lambda: self.controller.update_build_plot(
                plot.plot_id, radius_hu=float(radius_hu), symmetry_mode=self.symmetry_mode
            )
        ):
            self.message.emit(f"Set {plot.plot_id} radius to {radius_hu:.0f} HU. Ctrl+Z undoes.")
            self.layout_edited.emit()
        self.refresh()

    def _on_build_plot_faction_committed(self, faction: Faction | None) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.BUILD_PLOT:
            return
        try:
            plot = self.controller.build_plot(self.selection.object_id)
        except StopIteration:
            return
        if plot.faction is faction:
            return
        if self._try(
            lambda: self.controller.update_build_plot(
                plot.plot_id,
                faction=faction,
                clear_faction=(faction is None),
                symmetry_mode=self.symmetry_mode,
            )
        ):
            label = "Auto" if faction is None else faction.value
            self.message.emit(f"Assigned {plot.plot_id} to {label}. Ctrl+Z undoes.")
            self.layout_edited.emit()
        self.refresh()

    def _on_prop_zone_kind_committed(self, kind: PropZoneKind) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.PROP_ZONE:
            return
        try:
            zone = self.controller.prop_zone(self.selection.object_id)
        except StopIteration:
            return
        if zone.kind is kind:
            return
        if self._try(
            lambda: self.controller.update_prop_zone(
                zone.zone_id, kind=kind, symmetry_mode=self.symmetry_mode
            )
        ):
            self.message.emit(f"Changed {zone.zone_id} to {kind.value.title()} zone. Ctrl+Z undoes.")
        self.refresh()

    def _on_prop_zone_density_committed(self, density: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.PROP_ZONE:
            return
        try:
            zone = self.controller.prop_zone(self.selection.object_id)
        except StopIteration:
            return
        if abs(float(zone.density) - float(density)) < 1e-6:
            return
        if self._try(
            lambda: self.controller.update_prop_zone(
                zone.zone_id, density=float(density), symmetry_mode=self.symmetry_mode
            )
        ):
            self.message.emit(f"Set {zone.zone_id} density to {density:.1f}×. Ctrl+Z undoes.")
        self.refresh()

    def _on_prop_zone_mix_committed(self, mix: tuple) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.PROP_ZONE:
            return
        try:
            zone = self.controller.prop_zone(self.selection.object_id)
        except StopIteration:
            return
        if tuple(zone.mix) == tuple(mix):
            return
        if self._try(
            lambda: self.controller.update_prop_zone(
                zone.zone_id,
                mix=mix if mix else None,
                clear_mix=(not mix),
                symmetry_mode=self.symmetry_mode,
            )
        ):
            self.message.emit(
                f"Updated {zone.zone_id} mix ({len(mix)} entries). Ctrl+Z undoes."
                if mix
                else f"Reset {zone.zone_id} mix to biome default. Ctrl+Z undoes."
            )
        self.refresh()

    def _on_map_zone_updated(self, patch: dict) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.MAP_ZONE:
            return
        try:
            zone = self.controller.map_zone(self.selection.object_id)
        except StopIteration:
            return
        if self._try(
            lambda: self.controller.update_map_zone(
                zone.zone_id,
                team=patch.get("team"),
                damage=patch.get("damage"),
                nav_tags=patch.get("nav_tags"),
                symmetry_mode=self.symmetry_mode,
            )
        ):
            self.message.emit(f"Updated {zone.zone_id}. Ctrl+Z undoes.")
        self.refresh()

    def _duplicate_selection(self) -> None:
        if self._is_vmf_mode():
            self.vmf_duplicate_requested.emit()
            return
        sels = self.active_selections
        if not sels:
            return
        created = self._try_result(
            lambda: self.controller.duplicate_selections(sels, symmetry_mode=self.symmetry_mode)
        )
        if not created:
            return
        self._multi_selection = list(created)
        self._set_selection(created[0], preserve_multi=True)
        if any(s.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE, SelectionKind.STRUCTURE, SelectionKind.MPREFAB) for s in created):
            self.layout_edited.emit()
        self.message.emit(
            f"Duplicated {len(created)} object{'s' if len(created) != 1 else ''}. Drag to reposition · Ctrl+Z undoes."
        )
        self.refresh()

    def _mirror_selection(self) -> None:
        if self._is_vmf_mode():
            self.vmf_mirror_requested.emit()
            return
        sels = self.active_selections
        if not sels:
            return
        result = self._try_result(
            lambda: self.controller.mirror_selections(sels, symmetry_mode=self.symmetry_mode)
        )
        if result is None:
            return
        if not result.changed:
            self.message.emit("Selected object(s) lie on the symmetry axis — nothing to mirror.")
            return
        parts = []
        if result.created:
            parts.append(f"{result.created} created")
        if result.synced:
            parts.append(f"{result.synced} synced")
        if any(s.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE, SelectionKind.STRUCTURE, SelectionKind.MPREFAB) for s in sels):
            self.layout_edited.emit()
        self.message.emit(f"Mirror / Sync ({result.mode.value}): {', '.join(parts)}. Ctrl+Z undoes.")
        self.refresh()

    def focus_selection_camera(self) -> bool:
        """Center the 2D viewport directly on the currently selected object(s)."""

        info = describe_unified_selection_context(
            self.controller,
            self.active_selections,
            vmf_backend=self._scene_backend if self._is_vmf_mode() else None,
            vmf_selected_object_id=self._vmf_selected_object_id if self._is_vmf_mode() else None,
            vmf_selected_object_ids=self._vmf_selected_object_ids if self._is_vmf_mode() else (),
        )
        if info.focus_target is None:
            return False
        wx, wy, _span = info.focus_target
        self._apply_viewport()
        if self.transform.zoom_factor < 2.0:
            self.transform.zoom_at(
                2.0 / max(self.transform.zoom_factor, 1e-6),
                self.width() / 2.0,
                self.height() / 2.0,
            )
        self.pan_to_world(wx, wy)
        return True

    def _on_focus_or_fit_shortcut(self) -> None:
        focus = QApplication.focusWidget()
        if isinstance(focus, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)):
            return
        if self.current_tool is EditorTool.SELECT and self.focus_selection_camera():
            return
        self.fit_map()

    @staticmethod
    def _route_curve_step_hu(route: Route) -> float:
        return max(160.0, float(route.width_hu) * 0.35)

    @staticmethod
    def _route_control_points(route: Route) -> tuple[Point2D, ...]:
        if route.control_points is not None:
            return route.control_points
        return extract_control_points(
            route.points,
            tolerance_hu=max(140.0, float(route.width_hu) * 0.25),
            max_interior=8,
            min_spacing_hu=max(280.0, float(route.width_hu) * 0.45),
        )

    def _drag_endpoint_shift(self) -> tuple[RouteEndpoint, float, float] | None:
        if (
            self._drag_selection is None
            or self._drag_current_world is None
            or self._drag_start_world is None
        ):
            return None
        kind = self._drag_selection.kind
        obj_id = self._drag_selection.object_id
        if kind is SelectionKind.JUNCTION:
            reference = RouteEndpoint.junction(obj_id)
        elif kind is SelectionKind.RESOURCE:
            reference = RouteEndpoint.resource(obj_id)
        elif kind is SelectionKind.BASE:
            try:
                reference = RouteEndpoint.base(Faction(obj_id))
            except ValueError:
                return None
        else:
            return None
        dx = self._drag_current_world.x - self._drag_start_world.x
        dy = self._drag_current_world.y - self._drag_start_world.y
        return reference, dx, dy

    def _effective_control_points(self, route: Route) -> tuple[Point2D, ...]:
        if self._waypoint_drag is not None and self._waypoint_drag.route.route_id == route.route_id:
            updated = list(self._waypoint_drag.controls)
            updated[self._waypoint_drag.index] = self._waypoint_drag.current
            return tuple(updated)
        controls = self._route_control_points(route)
        shift = self._drag_endpoint_shift()
        if shift is not None and len(controls) >= 2:
            reference, dx, dy = shift
            moved = list(controls)
            changed = False
            if route.start_endpoint == reference:
                moved[0] = Point2D(moved[0].x + dx, moved[0].y + dy)
                changed = True
            if route.end_endpoint == reference:
                moved[-1] = Point2D(moved[-1].x + dx, moved[-1].y + dy)
                changed = True
            if changed:
                return tuple(moved)
        return controls

    def _simplify_selected_route(self) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.ROUTE:
            return
        try:
            route = self.controller.route(self.selection.object_id)
        except StopIteration:
            return
        new_points, new_controls = simplify_route(route.points, width_hu=route.width_hu)
        if new_points == route.points and new_controls == route.control_points:
            self.message.emit(f"{route.route_id} is already clean and smooth.")
            return
        updated = replace(route, points=new_points, control_points=new_controls)
        if self._try(lambda: self.controller.update_route(updated)):
            interior = max(0, len(new_controls) - 2)
            self.message.emit(f"Smoothed {route.route_id} to {interior} curve handle(s). Ctrl+Z undoes.")
            self.layout_edited.emit()
        self.refresh()

    def _on_snap_changed(self, grid_hu: float) -> None:
        self.snap_grid_hu = max(0.0, float(grid_hu))
        self._position_floating_controls()
        self.message.emit("Grid snap off." if self.snap_grid_hu <= 0.0 else f"Grid snap: {self.snap_grid_hu:.0f} HU active (hold Ctrl for freehand).")
        self.update()

    def _on_snap_mode_changed(self, mode: SnapMode) -> None:
        self.snap_mode = mode
        self._position_floating_controls()
        self.update()

    def set_snap_grid_hu(self, grid_hu: float) -> None:
        self.snap_grid_hu = max(0.0, float(grid_hu))
        self.layers_bar.set_snap_grid(self.snap_grid_hu)
        self._position_floating_controls()
        self.update()

    def set_snap_mode(self, mode: SnapMode) -> None:
        self.snap_mode = mode
        self.layers_bar.set_snap_mode(mode)
        self._position_floating_controls()
        self.update()

    def _snap_world(self, point: Point2D, *, modifiers: Any = None) -> Point2D:
        if is_ctrl_freehand_active(modifiers):
            return self._limit_world(point)
        return self._limit_world(snap_point(point, self.snap_grid_hu))

    def set_embedded_palette_visible(self, visible: bool) -> None:
        self._embedded_palette_visible = bool(visible)
        self.tool_palette.setVisible(self._embedded_palette_visible)
        self._position_floating_controls()

    def set_external_banner_active(self, active: bool) -> None:
        self._external_banner_active = bool(active)
        if self._external_banner_active:
            self.hint.setVisible(False)
        else:
            self.hint.show_text(self.hint.text())

    def set_terrain_updating(self, updating: bool) -> None:
        self._terrain_updating = bool(updating)
        self.update()

    def _show_hint_text(self, text: str) -> None:
        self.hint.show_text(text)
        if self._external_banner_active:
            self.hint.setVisible(False)

    def set_game_dir_provider(self, provider) -> None:
        self._game_dir_provider = provider

    @property
    def active_selections(self) -> tuple[Selection, ...]:
        if self._multi_selection:
            return tuple(self._multi_selection)
        return (self.selection,) if self.selection is not None else ()

    def _selected_props(self) -> tuple[Selection, ...]:
        return tuple(s for s in self.active_selections if s.kind is SelectionKind.PROP)

    def _rotate_selected_props(self, delta_deg: float) -> None:
        selected = self._selected_props()
        if not selected:
            return
        if self._try(lambda: self.controller.rotate_prop_selections(selected, delta_deg)):
            if len(selected) == 1:
                try:
                    p = self.controller.prop(selected[0].object_id)
                    self.tool_options_bar.set_prop_values(
                        p.kind_id, p.variant, p.yaw_degrees, p.z_offset_hu, model_path=p.model_path
                    )
                except StopIteration:
                    pass
            self.message.emit(f"Rotated {len(selected)} prop{'s' if len(selected) != 1 else ''} by {delta_deg:+.0f}°. Ctrl+Z undoes.")
            self.refresh()

    def _open_prop_picker_dialog(self) -> None:
        game_dir = self._game_dir_provider() if callable(self._game_dir_provider) else None
        dialog = PropPickerDialog(
            current_model_path=self.tool_options_bar.prop_model_path,
            current_kind_id=self.tool_options_bar.prop_kind_id,
            game_dir=game_dir,
            parent=self,
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        if dialog.cleared_to_auto:
            self.tool_options_bar.set_prop_model_path(None, emit=True)
            self.message.emit("Prop model reset to Auto (active biome catalog).")
        elif dialog.selected_model_path is not None:
            self.tool_options_bar.set_prop_model_path(
                dialog.selected_model_path,
                kind_id=dialog.selected_kind_id,
                emit=True,
            )
            self.message.emit(f"Selected audited 3D model: {dialog.selected_model_path}")

    def _on_texture_paint_options_changed(self) -> None:
        self._position_floating_controls()
        self.context_changed.emit()
        self.update()

    def _clear_texture_paint(self) -> None:
        if self._is_vmf_mode():
            self.vmf_clear_paint_requested.emit()
            return
        if self._try(self.controller.clear_texture_paint_strokes):
            self.message.emit("All manual texture paint strokes cleared. Ctrl+Z undoes.")
            self.refresh()

    def _on_prop_tool_mode_changed(self) -> None:
        self._prop_zone_points.clear()
        self._prop_spray_points = None
        self._prop_erase_points = None
        self._sync_prop_options()
        self._position_floating_controls()
        self.context_changed.emit()
        self.update()

    def _clear_prop_zones(self) -> None:
        if self._try(self.controller.clear_prop_zones):
            self._prop_zone_points.clear()
            self.message.emit("Cleared all V2 polygon prop zones. Ctrl+Z undoes.")
            self.refresh()

    def _clear_foliage_erases(self) -> None:
        if self._try(self.controller.clear_foliage_erase_strokes):
            self.message.emit("Cleared all foliage erase brush strokes. Ctrl+Z undoes.")
            self.refresh()

    def finish_active_prop_zone(self) -> None:
        cleaned: list[Point2D] = []
        for pt in self._prop_zone_points:
            if not cleaned or math.hypot(pt.x - cleaned[-1].x, pt.y - cleaned[-1].y) >= 1.0:
                cleaned.append(pt)
        if len(cleaned) >= 2 and math.hypot(cleaned[0].x - cleaned[-1].x, cleaned[0].y - cleaned[-1].y) < 1.0:
            cleaned.pop()
        self._prop_zone_points.clear()
        if len(cleaned) < 3:
            self._sync_prop_options()
            self._position_floating_controls()
            self.context_changed.emit()
            self.update()
            return
        pts = tuple(cleaned)
        zkind = self.tool_options_bar.prop_zone_kind
        if not isinstance(zkind, PropZoneKind):
            try:
                zkind = PropZoneKind(str(zkind))
            except ValueError:
                zkind = PropZoneKind.FOREST
        density = self.tool_options_bar.prop_density
        mix = () if zkind is PropZoneKind.EXCLUSION else self.tool_options_bar.prop_mix
        existing_ids = [z.zone_id for z in self.controller.draft_state.prop_zones]
        zones = build_prop_zones_symmetric(
            zkind, pts, density, self.symmetry_mode, existing_ids, mix=mix
        )
        if zkind is PropZoneKind.EXCLUSION:
            state_now = self.controller.draft_state
            manual_ids = collect_excluded_manual_prop_ids(state_now, zones)
            override_ids = collect_excluded_override_source_ids(state_now, zones)
            cmds = [AddPropZones(zones)]
            cmds.extend(RemoveManualProp(pid) for pid in manual_ids)
            cmds.extend(SetGeneratedPropOverride(sid, None) for sid in override_ids)
            cmd = cmds[0] if len(cmds) == 1 else CompoundCommand(tuple(cmds))
            if self._try(lambda: self.controller.execute(cmd)):
                cleared_extra = len(manual_ids) + len(override_ids)
                extra_txt = (
                    f" ({cleared_extra} manual/edited prop{'s' if cleared_extra != 1 else ''} cleared)"
                    if cleared_extra
                    else ""
                )
                self.message.emit(
                    f"Added {len(zones)} exclusion clearing zone{'s' if len(zones) != 1 else ''}{extra_txt}. Ctrl+Z undoes."
                )
        else:
            if self._try(lambda: self.controller.add_prop_zones(zones)):
                if not self.overlay_flags.props:
                    self.set_overlay_flags(replace(self.overlay_flags, props=True))
                self.message.emit(
                    f"Added {len(zones)} {zkind.value} prop zone{'s' if len(zones) != 1 else ''}. Ctrl+Z undoes."
                )
        self._sync_prop_options()
        self._position_floating_controls()
        self.refresh()

    def _on_structure_options_changed(self) -> None:
        if self.current_tool is EditorTool.SELECT and self.selection is not None and self.selection.kind is SelectionKind.STRUCTURE:
            try:
                struct = self.controller.structure(self.selection.object_id)
            except StopIteration:
                return
            updated = replace(
                struct,
                kind=self.tool_options_bar.structure_kind,
                yaw_degrees=self.tool_options_bar.structure_yaw_degrees,
                length_hu=self.tool_options_bar.structure_length_hu,
                width_hu=self.tool_options_bar.structure_width_hu,
                height_hu=self.tool_options_bar.structure_height_hu,
            )
            if updated != struct:
                self._try(
                    lambda: self.controller.update_structure(updated, symmetry_mode=self.symmetry_mode)
                )
                self.refresh()
        self.context_changed.emit()
        self.update()

    def _place_structure(self, world: Point2D) -> None:
        snapped = self._snap_world(self._limit_world(world))
        kind = self.tool_options_bar.structure_kind
        yaw = self.tool_options_bar.structure_yaw_degrees
        length_hu = self.tool_options_bar.structure_length_hu
        width_hu = self.tool_options_bar.structure_width_hu
        height_hu = self.tool_options_bar.structure_height_hu
        created = [None]

        def _do():
            created[0] = self.controller.add_structure(
                kind,
                snapped.x,
                snapped.y,
                yaw_degrees=yaw,
                length_hu=length_hu,
                width_hu=width_hu,
                height_hu=height_hu,
                symmetry_mode=self.symmetry_mode,
            )

        if self._try(_do) and created[0] is not None:
            self._set_selection(Selection.structure(created[0].structure_id))
            label = STRUCTURE_KIND_SPECS[kind].label
            self.message.emit(f"Placed {label} ({yaw:.0f}°). Q/E rotates, Ctrl+Z undoes.")
            self.refresh()

    def _on_prop_options_changed(self) -> None:
        selected_props = self._selected_props()
        if self.current_tool is EditorTool.SELECT and selected_props:
            if len(selected_props) == 1:
                try:
                    prop = self.controller.prop(selected_props[0].object_id)
                except StopIteration:
                    return
                updated = replace(
                    prop,
                    kind_id=self.tool_options_bar.prop_kind_id,
                    variant=self.tool_options_bar.prop_variant,
                    yaw_degrees=self.tool_options_bar.prop_yaw_degrees,
                    z_offset_hu=self.tool_options_bar.prop_z_offset_hu,
                    model_path=self.tool_options_bar.prop_model_path,
                )
                if updated != prop:
                    self._try(lambda: self.controller.update_prop(updated))
                    self.refresh()
            else:
                self._try(
                    lambda: self.controller.update_prop_selections(
                        selected_props,
                        kind_id=self.tool_options_bar.prop_kind_id,
                        variant=self.tool_options_bar.prop_variant,
                        yaw_degrees=self.tool_options_bar.prop_yaw_degrees,
                        z_offset_hu=self.tool_options_bar.prop_z_offset_hu,
                        model_path=self.tool_options_bar.prop_model_path,
                        update_model_path=True,
                    )
                )
                self.refresh()
        self.context_changed.emit()
        self.update()

    def _clear_hidden_prop_selection(self) -> None:
        if self._hover_selection is not None and self._hover_selection.kind is SelectionKind.PROP:
            self._hover_selection = None
        if self._drag_selection is not None and self._drag_selection.kind is SelectionKind.PROP:
            self._clear_drag()
        if self.selection is not None and self.selection.kind is SelectionKind.PROP:
            self._set_selection(None)

    def _on_overlays_changed(self, flags: MapOverlayFlags) -> None:
        self.overlay_flags = flags
        if not flags.props:
            self._clear_hidden_prop_selection()
        self.overlays_changed.emit(flags)
        self.update()

    def _on_symmetry_changed(self, mode: SymmetryMode) -> None:
        self.symmetry_mode = mode
        self._sync_prop_options()
        self._position_floating_controls()
        label = {
            SymmetryMode.OFF: "Symmetry off.",
            SymmetryMode.POINT_180: "Symmetry: 180° point reflection active for resources, plots, sculpts, paint & foliage.",
            SymmetryMode.MIRROR_X: "Symmetry: Left-right X mirror active for resources, plots, sculpts, paint & foliage.",
            SymmetryMode.MIRROR_Y: "Symmetry: North-south Y mirror active for resources, plots, sculpts, paint & foliage.",
            SymmetryMode.QUAD_XY: "Symmetry: 4-Way (↔ X + ↕ Y + 180°) active for sculpts, texture paint, props & foliage zones.",
        }[mode]
        self.message.emit(label)
        self.update()

    def set_overlay_flags(self, flags: MapOverlayFlags) -> None:
        self.overlay_flags = flags
        if not flags.props:
            self._clear_hidden_prop_selection()
        self.layers_bar.set_flags(flags)
        self.overlays_changed.emit(flags)
        self.update()

    def set_symmetry_mode(self, mode: SymmetryMode) -> None:
        self.symmetry_mode = mode
        self.layers_bar.set_symmetry(mode)
        self._sync_prop_options()
        self._position_floating_controls()
        self.update()

    def set_allowed_tools(
        self,
        allowed: frozenset[EditorTool] | None,
        *,
        visible: frozenset[EditorTool] | None = None,
    ) -> None:
        """Apply declarative workspace tool availability to shortcuts, palette, and sub-mode bar."""
        for tool, action in self.tool_actions.items():
            action.setEnabled(is_tool_available(tool, allowed, visible))
        self.tool_palette.set_enabled_tools(allowed, visible=visible)
        self._sync_prop_options()

    def start_mprefab_placement(self, asset_id: str, *, yaw_degrees: float = 0.0, z_offset_hu: float = 0.0) -> None:
        if self.current_tool is not EditorTool.PROP:
            self.set_tool(EditorTool.PROP)
        self._mprefab_placement = MprefabPlacementState(active_asset_id=asset_id, yaw_degrees=float(yaw_degrees) % 360.0, z_offset_hu=float(z_offset_hu))
        self.tool_options_bar.mprefab_placement_chip.set_active_prefab(asset_id, yaw_degrees=yaw_degrees, z_offset_hu=z_offset_hu)
        self._sync_prop_options()
        self.update()

    def cancel_mprefab_placement(self) -> None:
        if self._mprefab_placement.active_asset_id is not None:
            self._mprefab_placement = MprefabPlacementState()
            self.tool_options_bar.mprefab_placement_chip.set_active_prefab(None)
            self._sync_prop_options()
            self.update()

    def set_tool(self, tool: EditorTool) -> None:
        if self.current_tool is tool:
            return
        if tool is not EditorTool.PROP:
            self.cancel_mprefab_placement()
        self.cancel_route()
        self._clear_drag()
        self._measure_start = None
        self._measure_result = None
        self.current_tool = tool
        cross_tools = (
            *_ROUTE_TOOLS,
            EditorTool.BUILD_PLOT,
            EditorTool.PROP,
            EditorTool.STRUCTURE,
            EditorTool.SCULPT,
            EditorTool.TEXTURE_PAINT,
            EditorTool.MEASURE,
            EditorTool.BUILDING_VISUALIZER,
            EditorTool.ARTILLERY_RANGE,
        )
        if tool in cross_tools:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif tool is EditorTool.WALKABILITY_ZONE:
            mode = self.tool_options_bar.walkability_brush_mode
            self.setCursor(
                Qt.CursorShape.CrossCursor
                if (self._is_vmf_mode() or mode in ("block", "unblock"))
                else Qt.CursorShape.PointingHandCursor
            )
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self.tool_palette.set_current(tool)
        self._sync_prop_options()
        has_surface = self.controller.terrain_result is not None or self._is_vmf_mode()
        if tool is EditorTool.WALKABILITY_ZONE and has_surface:
            if self.view_mode == VIEW_LAYOUT:
                self.set_view_mode(VIEW_TERRAIN, user=True)
        elif tool in (EditorTool.SCULPT, EditorTool.TEXTURE_PAINT) and has_surface and self.view_mode == VIEW_LAYOUT:
            self.set_view_mode(VIEW_TERRAIN, user=True)
        self._position_floating_controls()
        self._show_tool_hint()
        self.tool_changed.emit(tool.value)
        self.context_changed.emit()
        self.update()

    def _show_tool_hint(self) -> None:
        title, _key, how = TOOL_INFO[self.current_tool]
        self._show_hint_text(f"{title}: {how}")

    def has_active_gesture(self) -> bool:
        return (
            self._vmf_edit_2d.is_dragging
            or self._vmf_cordon_2d.is_dragging
            or any(
                x is not None
                for x in (
                    self._stroke,
                    self._route_drawing or None,
                    self._route_start_connection,
                    self._bend,
                    self._sculpt_drag,
                    self._vmf_sculpt_points,
                    self._vmf_drag_object_id,
                    self._paint_drag_points,
                    self._prop_spray_points,
                    self._prop_erase_points,
                    self._prop_zone_points or None,
                    self._map_zone_points or None,
                    self._map_zone_box_start,
                    self._vmf_block_box_start,
                    self._marquee_start_screen,
                    self._walkability_brush_points,
                    self._shift_clone_pending,
                    self._drag_selection,
                    self._waypoint_drag,
                    self._pad_resize,
                    self._measure_start,
                    self._measure_result,
                )
            )
        )

    def _has_active_left_drag(self) -> bool:
        return (
            self._vmf_edit_2d.is_dragging
            or self._vmf_cordon_2d.is_dragging
            or any(
                x is not None
                for x in (
                    self._map_zone_box_start,
                    self._vmf_block_box_start,
                    self._vmf_sculpt_points,
                    self._vmf_drag_object_id,
                    self._sculpt_drag,
                    self._paint_drag_points,
                    self._prop_spray_points,
                    self._prop_erase_points,
                    self._marquee_start_screen,
                    self._walkability_brush_points,
                    self._measure_start,
                    self._waypoint_drag,
                    self._pad_resize,
                    self._bend,
                    self._shift_clone_pending,
                    self._drag_selection,
                    self._stroke,
                )
            )
        )

    def _cancel_active_mouse_drags(self) -> bool:
        had_pan = self._panning
        if had_pan:
            self._end_panning()
        if not self._has_active_left_drag():
            return had_pan
        had_vmf_sculpt = self._vmf_sculpt_points is not None
        had_vmf_preview = (
            self._vmf_drag_object_id is not None
            or self._vmf_edit_2d.is_dragging
            or self._vmf_cordon_2d.is_dragging
        )
        self._clear_drag(clear_polygons=False)
        self._stroke = None
        self._measure_start = None
        if had_vmf_sculpt and hasattr(self._scene_backend, "cancel_displacement_preview"):
            self._scene_backend.cancel_displacement_preview()  # type: ignore[union-attr]
        if had_vmf_preview:
            self.vmf_preview_cancelled.emit()
        self.context_changed.emit()
        self.update()
        return True

    def handle_escape(self) -> None:
        """Cancel active gesture first; on a clean Escape return safely to Select."""

        if self._vmf_io_pick_active:
            self.set_vmf_io_pick_mode(False)
            self.vmf_io_pick_cancelled.emit()
            return
        if self._mprefab_placement.active_asset_id is not None:
            self.cancel_mprefab_placement()
            return
        if self.has_active_gesture():
            had_vmf_sculpt = self._vmf_sculpt_points is not None
            had_vmf_preview = (
                self._vmf_drag_object_id is not None
                or self._vmf_edit_2d.is_dragging
                or self._vmf_cordon_2d.is_dragging
            )
            self.cancel_route()
            self._clear_drag()
            if had_vmf_sculpt and hasattr(self._scene_backend, "cancel_displacement_preview"):
                self._scene_backend.cancel_displacement_preview()  # type: ignore[union-attr]
            if had_vmf_preview:
                self.vmf_preview_cancelled.emit()
            self._measure_start = None
            self._measure_result = None
            self._show_tool_hint()
            self.context_changed.emit()
            self.update()
            return
        if self.current_tool is not EditorTool.SELECT:
            self.set_tool(EditorTool.SELECT)
            return
        if self.selection is not None:
            self._set_selection(None)
            self.context_changed.emit()

    def active_context(self) -> tuple[EditorTool, str, bool]:
        """Return ``(tool, rich_action_html, gesture_active)`` for the live status-bar tool context."""

        tool = self.current_tool
        gesture = self.has_active_gesture()
        if tool is EditorTool.SELECT:
            if len(self._multi_selection) > 1:
                prop_cnt = sum(1 for s in self._multi_selection if s.kind is SelectionKind.PROP)
                extra = " · <b>[ / ]</b> rotate props" if prop_cnt else ""
                return (
                    tool,
                    f"<b>{len(self._multi_selection)} objects selected</b> · Drag to move group{extra} · <b>Del</b> delete · <b>Esc</b> clear",
                    gesture,
                )
            if self.selection is not None:
                if self.selection.kind is SelectionKind.PROP:
                    try:
                        p = self.controller.prop(self.selection.object_id)
                        name = self.tool_options_bar.prop_kind_combo.currentText()
                        return (
                            tool,
                            f"<b>{name}</b> ({p.yaw_degrees:.0f}°) · Drag to move · Choose model to replace · <b>Del</b> delete",
                            gesture,
                        )
                    except StopIteration:
                        pass
                if self.selection.kind is SelectionKind.ROUTE:
                    r = self.tool_options_bar.bend_radius_hu
                    return (
                        tool,
                        f"<b>Selected {self.selection.object_id}</b> · Drag handles or line to curve (bend {r:.0f}) · <b>+</b> or <b>Shift+click</b> add · <b>Alt+click</b> remove · <b>[ / ]</b> size",
                        False,
                    )
                if self.selection.kind is SelectionKind.BUILD_PLOT:
                    return (
                        tool,
                        f"<b>Selected {self.selection.object_id}</b> · Drag centre to move · Drag rim to resize · <b>Del</b> delete",
                        False,
                    )
                return (
                    tool,
                    f"<b>Selected {self.selection.object_id}</b> · Drag to move · <b>Del</b> delete · <b>Esc</b> deselect",
                    False,
                )
            return (tool, "<b>Click</b> select · <b>Drag</b> move object · <b>Right-drag</b> pan · <b>Wheel</b> zoom", False)

        if tool is EditorTool.BE_BASE:
            return (tool, "<b>Click map</b> to place or move the <b>BE Base</b> · <b>Right-drag</b> pan", gesture)
        if tool is EditorTool.NF_BASE:
            return (tool, "<b>Click map</b> to place or move the <b>NF Base</b> · <b>Right-drag</b> pan", gesture)
        if tool is EditorTool.RESOURCE:
            return (tool, "<b>Click map</b> to place a <b>Resource point</b> (refinery) · <b>Right-drag</b> pan", gesture)
        if tool is EditorTool.BUILD_PLOT:
            r = self.tool_options_bar.plot_radius_hu
            return (tool, f"<b>Click map</b> to place a flat <b>Build Plot</b> (size {r:.0f}) · Use bar below for team/size", gesture)
        if tool is EditorTool.PROP:
            pmode = self.tool_options_bar.prop_tool_mode
            if pmode is PropToolMode.SPRAY:
                r = self.tool_options_bar.prop_brush_radius_hu
                return (tool, f"<b>Left-drag</b> to <b>spray</b> {self.tool_options_bar.prop_kind_combo.currentText()} (brush {r:.0f}) · <b>[ / ]</b> size", gesture)
            if pmode is PropToolMode.ERASE:
                r = self.tool_options_bar.prop_brush_radius_hu
                return (tool, f"<b>Left-drag</b> to <b>erase foliage &amp; props</b> (brush {r:.0f}) · <b>[ / ]</b> size · <b>Ctrl+Z</b> undoes", gesture)
            if pmode is PropToolMode.ZONE:
                zname = self.tool_options_bar.prop_zone_kind.value.title()
                if self._prop_zone_points:
                    return (tool, f"<b>{zname} Zone ({len(self._prop_zone_points)} pts):</b> Click vertices · <b>Double-click / Enter</b> close · <b>Esc</b> cancel", True)
                return (tool, f"<b>Click vertices</b> to trace a polygon <b>{zname} Zone</b> (supports 180°/X/Y/4-way symmetry)", False)
            kind_title = self.tool_options_bar.prop_kind_combo.currentText()
            yaw = self.tool_options_bar.prop_yaw_degrees
            return (tool, f"<b>Click map</b> to place <b>{kind_title}</b> ({yaw:.0f}°) · <b>Pick 3D…</b> for VPK browser · <b>[ / ]</b> rotate ±15°", gesture)
        if tool in _ROUTE_TOOLS:
            kind_name = "Main Route" if tool is EditorTool.MAIN_ROUTE else "Side Route"
            if self._route_drawing or self._stroke is not None:
                pts = len(self._route_points)
                return (
                    tool,
                    f"<b>Step 2/2 ({pts} pts):</b> Click waypoints, <b>double-click / Enter</b> to finish freely, or click a <b>node/route</b> · <b>Backspace</b> undo · <b>Esc</b> cancel",
                    True,
                )
            return (
                tool,
                f"<b>Step 1/2:</b> Click or drag <b>anywhere</b> to start a free {kind_name}, or snap to a <b>base, resource, junction or route</b>",
                False,
            )
        if tool is EditorTool.CURVE_ROUTE:
            r = self.tool_options_bar.bend_radius_hu
            return (
                tool,
                f"<b>Drag any route line</b> in any direction to bend smoothly (radius {r:.0f}) · <b>[ / ]</b> bend size · Endpoints stay connected",
                gesture,
            )
        if tool is EditorTool.WALKABILITY_ZONE:
            if not self._is_vmf_mode() and self.controller.terrain_result is None and self.tool_options_bar.walkability_draw_shape == "brush":
                return (tool, "<b>Generate Terrain first</b> to paint terrain block brushes, or switch to <b>Box / Poly</b> to place zones", False)
            return format_zone_tool_context_html(
                tool,
                is_vmf=self._is_vmf_mode(),
                mode=self.tool_options_bar.walkability_brush_mode,
                shape=self.tool_options_bar.walkability_draw_shape,
                zone_kind=self.tool_options_bar.walkability_zone_kind,
                team=self.tool_options_bar.walkability_zone_team,
                damage=self.tool_options_bar.walkability_zone_damage,
                radius_hu=self.tool_options_bar.walkability_radius_hu,
                full_height=self.tool_options_bar.walkability_vmf_full_height,
                raise_cliff=self.tool_options_bar.walkability_raise_cliff,
                draft_vertex_count=len(self._map_zone_points),
                dragging_box=(self._map_zone_box_start is not None or self._vmf_block_box_start is not None),
            )
        if tool is EditorTool.SCULPT:
            if self.controller.terrain_result is None:
                return (tool, "<b>Generate Terrain first</b> (orange button on right) before sculpting", False)
            kind = self.tool_options_bar.sculpt_kind
            if kind is SculptKind.RAMP:
                if self._sculpt_drag is not None and len(self._sculpt_drag.points) >= 2:
                    metrics = measure_ramp_metrics_on_field(
                        self.controller.terrain_result.heightfield,
                        self._sculpt_drag.points[0],
                        self._sculpt_drag.points[-1],
                    )
                    return (tool, f"<b>Ramp A→B:</b> {ramp_grade_label(metrics)} · Release to grade · <b>Esc</b> cancel", True)
                r = self.tool_options_bar.sculpt_radius_hu
                return (tool, f"<b>Click A and drag to B</b> to grade a tank-drivable ramp (width {r * 2:.0f}) · Green ≤20°, Yellow 20–28°, Red &gt;28°", gesture)
            mode_verb = {
                SculptKind.RAISE: "raise",
                SculptKind.LOWER: "lower",
                SculptKind.FLATTEN: "flatten",
                SculptKind.SMOOTH: "smooth",
                SculptKind.PLATEAU: "build a flat plateau on",
                SculptKind.ROUGHEN: "add local micro-relief to",
                SculptKind.CLIFF: "carve a cliff escarpment along",
            }.get(kind, "sculpt")
            r = self.tool_options_bar.sculpt_radius_hu
            return (tool, f"<b>Left-drag</b> to <b>{mode_verb}</b> terrain (size {r:.0f}) · <b>[ / ]</b> brush size · <b>Right-drag</b> pan", gesture)
        if tool is EditorTool.TEXTURE_PAINT:
            if self._is_vmf_mode():
                r = self.tool_options_bar.texture_paint_radius_hu
                return (tool, f"<b>VMF Blend Paint:</b> Left-drag to paint displacement blend alpha (size {r:.0f}) · <b>Auto-Slope</b> fills cliffs · <b>[ / ]</b> size", gesture)
            if self.controller.terrain_result is None:
                return (tool, "<b>Generate Terrain first</b> before painting surface textures", False)
            mode_name = {
                TexturePaintMode.CLIFF_ROCK: "Cliff / Rock",
                TexturePaintMode.GRASS_FLOOR: "Grass / Floor",
                TexturePaintMode.DIRT_GRAVEL: "Dirt / Gravel",
                TexturePaintMode.ERASE_PAINT: "Erase Paint",
            }[self.tool_options_bar.texture_paint_mode]
            r = self.tool_options_bar.texture_paint_radius_hu
            return (tool, f"<b>Left-drag</b> to paint <b>{mode_name}</b> (size {r:.0f}, no terrain rebuild) · <b>[ / ]</b> size", gesture)
        if tool is EditorTool.MEASURE:
            if self._measure_result is not None and self._measure_result.distance_hu > 1.0:
                m = self._measure_result
                los = "LOS clear" if m.clear_sightline is True else ("LOS blocked" if m.clear_sightline is False else "")
                extra = f" · {los}" if los else ""
                return (tool, f"<b>Measured {m.distance_hu:,.0f} HU</b>{extra} · Drag again to re-measure · <b>Esc</b> clear".replace(",", " "), True)
            return (tool, "<b>Left-drag between 2 points</b> to measure distance, height change, slope &amp; line of sight", gesture)
        if tool is EditorTool.BUILDING_VISUALIZER:
            bstate = self.building_visualizer_state
            spec = bstate.current_spec
            ev = bstate.last_live_evaluation
            fit_part = f" · <b>{ev.summary_text}</b>" if ev is not None else ""
            pins_part = f" · {len(bstate.pinned_ghosts)} pinned" if bstate.pinned_ghosts else ""
            return (
                tool,
                f"<b>{spec.display_title}</b> ({spec.length_hu:.0f}×{spec.width_hu:.0f} HU, {bstate.yaw_degrees:.0f}°){fit_part}{pins_part} · "
                "<b>Q / E</b> rotate 15° · <b>Click</b> pin/unpin ghost",
                bool(bstate.pinned_ghosts),
            )
        if tool is EditorTool.ARTILLERY_RANGE:
            astate = self.artillery_range_state
            mode = "Terrain ΔZ" if astate.terrain_adjusted else "Flat nominal"
            pins_part = f" · <b>{len(astate.pinned_origins)} pinned</b>" if astate.pinned_origins else ""
            return (
                tool,
                f"<b>Artillery Range ({mode})</b> · Small 7.6k · Med 10.3k · HE 12.1k · Ranged 16.3k HU{pins_part} · "
                "<b>Click</b> pin/unpin position",
                bool(astate.pinned_origins),
            )
        if tool is EditorTool.DELETE:
            return (tool, "<b>Click any base, resource, build plot, prop, junction or route</b> to delete it · <b>Ctrl+Z</b> undoes", False)
        return (tool, TOOL_INFO[tool][2], gesture)

    def commit_active_sculpt(self) -> None:
        """Commit any in-progress 2D sculpt drag before switching views or closing."""
        commit_vmf_sculpt_or_paint_2d(self)
        if self._sculpt_drag is not None:
            self._release_sculpt()
        elif self._sculpt_preview_image is not None:
            self._sculpt_preview_image = None

    def set_view_mode(self, view: str, *, user: bool = False) -> None:
        """Layout only, generated 2D terrain, or 3D viewport (display only)."""

        self.commit_active_sculpt()
        has_surface = self.controller.terrain_result is not None or self._scene_backend is not None
        if view in (VIEW_TERRAIN, VIEW_TOPO, VIEW_3D) and not has_surface:
            view = VIEW_LAYOUT
        if user:
            self._user_chose_view = True
        changed = view != self.view_mode
        self.view_mode = view
        self.view_switch.set_view(view, has_surface)
        if changed:
            self.view_mode_changed.emit(view)
        self.update()

    def _is_vmf_mode(self) -> bool:
        return self._scene_backend is not None and not self._scene_backend.capabilities.supports_procedural_generation

    def cleanup_scene_renderer(self) -> None:
        """Release offscreen OpenGL resources held by the VMF 2D top-down renderer."""
        self._scene_topdown_renderer.cleanup()

    def set_scene_backend(
        self,
        backend: SceneBackend | None,
        inspection_layers: frozenset[str] | None = None,
        *,
        preview_package=None,
    ) -> None:
        """Attach an external ``SceneBackend`` (e.g. non-destructive VMF) or ``None`` for procedural mode."""
        self._scene_backend = backend
        self._scene_preview_package = preview_package
        is_vmf = backend is not None and not backend.capabilities.supports_procedural_generation
        self.tool_options_bar.set_vmf_mode(is_vmf)
        self.view_switch.set_vmf_mode(is_vmf)
        self.layers_bar.set_vmf_mode(is_vmf)
        if inspection_layers is not None:
            self._inspection_layers = frozenset(inspection_layers)
        self._scene_bg_pixmap = None
        self._scene_bg_key = None
        self._scene_topdown_renderer.clear_cache()
        self._scene_overlay_cache.clear()
        self._scene_topo_cache = None
        self._measure_start = None
        self._measure_result = None
        self._vmf_sculpt_points = None
        self._vmf_block_box_start = None
        self._vmf_block_box_current = None
        self._vmf_hover_object_id = None
        self._vmf_io_pick_active = False
        self._vmf_selected_object_id = None
        self._vmf_selected_object_ids = ()
        self._vmf_selected_refs = ()
        self._vmf_cordon_2d.set_cordon(backend.overlay.cordon if (backend is not None and getattr(backend, "overlay", None) is not None) else None)
        self._vmf_edit_2d.reset()
        if backend is not None:
            ov = getattr(backend, "overlay", None)
            self.tool_options_bar.clear_sculpts_button.setEnabled(bool(ov and ov.displacement_deltas))
            self.tool_options_bar.clear_walkability_button.setEnabled(bool(ov and ov.block_volumes()))
            b = backend.surface.bounds
            self.transform.set_map_dimensions(b.width_hu, b.height_hu, center_x_hu=b.center_x, center_y_hu=b.center_y)
            self.transform.fit_map()
            self.view_mode = VIEW_TERRAIN
            self.view_switch.set_view(self.view_mode, True)
            self.layers_bar.set_terrain_available(True, True)
        else:
            state = self.controller.draft_state
            self.transform.set_map_dimensions(
                state.map_width_hu,
                state.map_height_hu,
                center_x_hu=0.0,
                center_y_hu=0.0,
            )
            self.transform.fit_map()
            has_terrain = self.controller.terrain_result is not None
            self.view_mode = VIEW_TERRAIN if has_terrain else VIEW_LAYOUT
            self.view_switch.set_view(self.view_mode, has_terrain)
        self.refresh()

    def set_inspection_layers(self, layers: frozenset[str]) -> None:
        """Toggle visibility of non-floor inspection volumes (clip, trigger, comm_restrict, etc.)."""
        self._inspection_layers = frozenset(layers)
        self.update()

    def refresh(self) -> None:
        if self._is_vmf_mode() and self._scene_backend is not None:
            ov = getattr(self._scene_backend, "overlay", None)
            self.tool_options_bar.clear_sculpts_button.setEnabled(bool(ov and ov.displacement_deltas))
            self.tool_options_bar.clear_walkability_button.setEnabled(bool(ov and ov.block_volumes()))
            b = self._scene_backend.surface.bounds
            self.transform.set_map_dimensions(
                b.width_hu,
                b.height_hu,
                center_x_hu=b.center_x,
                center_y_hu=b.center_y,
            )
            self.view_switch.set_view(self.view_mode, True)
            self.layers_bar.set_terrain_available(True, True)
            self._sync_prop_options()
            self._position_floating_controls()
            self._emit_viewport_bounds()
            self.context_changed.emit()
            self.update()
            return
        state = self.controller.draft_state
        self.transform.set_map_dimensions(state.map_width_hu, state.map_height_hu)
        self._discard_missing_selection()
        self._sync_prop_options()
        self._position_floating_controls()
        terrain = self.controller.terrain_result
        has_terrain = terrain is not None
        has_walkability = has_terrain
        previous_view = self.view_mode
        if has_terrain and not self._user_chose_view:
            self.view_mode = VIEW_TERRAIN
        elif not has_terrain:
            self.view_mode = VIEW_LAYOUT
        self.view_switch.set_view(self.view_mode, has_terrain)
        self.layers_bar.set_terrain_available(has_terrain, has_walkability)
        self.tool_options_bar.set_terrain_style(state.terrain_settings.style, state.textures)
        self.tool_options_bar.clear_sculpts_button.setEnabled(bool(state.terrain_settings.sculpt_strokes))
        self.tool_options_bar.clear_paint_button.setEnabled(
            bool(state.textures is not None and state.textures.paint_strokes)
        )
        self.tool_options_bar.clear_prop_zones_button.setEnabled(
            bool(state.foliage_erase_strokes)
            if self.tool_options_bar.prop_tool_mode is PropToolMode.ERASE
            else bool(state.prop_zones)
        )
        self.tool_options_bar.set_walkability_auto_checked(
            state.terrain_settings.walkability_mode is WalkabilityMode.AUTO
        )
        self.tool_options_bar.clear_walkability_button.setEnabled(
            bool(
                state.terrain_settings.walkability_overrides
                or state.terrain_settings.walkability_brush_strokes
                or state.map_zones
            )
        )
        if self.view_mode != previous_view:
            self.view_mode_changed.emit(self.view_mode)
        self._emit_viewport_bounds()
        self.context_changed.emit()
        self.update()

    def fit_map(self) -> None:
        self.transform.fit_map()
        self._emit_viewport_bounds()
        self.update()

    def pan_to_world(self, world_x: float, world_y: float) -> None:
        """Center the 2D viewport on world coordinates ``(world_x, world_y)`` (interactive minimap)."""

        self._apply_viewport()
        target = self.transform.world_to_screen(Point2D(world_x, world_y))
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        self.transform.pan(cx - target.x, cy - target.y)
        self._emit_viewport_bounds()
        self.update()

    def _emit_viewport_bounds(self) -> None:
        if self.width() <= 1 or self.height() <= 1:
            return
        tl = self.transform.screen_to_world(ScreenPoint(0.0, 0.0))
        br = self.transform.screen_to_world(ScreenPoint(float(self.width()), float(self.height())))
        self.viewport_changed.emit((min(tl.x, br.x), min(tl.y, br.y), max(tl.x, br.x), max(tl.y, br.y)))

    def cancel_route(self) -> None:
        self._route_drawing = False
        self._route_start_connection = None
        self._route_points.clear()
        self._route_checkpoints.clear()
        self._route_preview_world = None
        self._route_snap = None
        self._stroke = None
        self._sync_prop_options()
        self._position_floating_controls()
        self.context_changed.emit()
        self.update()

    def _position_floating_controls(self) -> None:
        header_h = self.header_bar.height()
        self.header_bar.setGeometry(0, 0, self.width(), header_h)
        self._header_overflow.relayout()
        self.header_bar.raise_()
        if self._embedded_palette_visible:
            self.tool_palette.move(12, header_h + 10)
        bar_h = 0
        if not self.tool_options_bar.isHidden():
            bar_h = self.tool_options_bar.height()
            self.tool_options_bar.setGeometry(0, max(header_h, self.height() - bar_h), self.width(), bar_h)
            self.tool_options_bar.raise_()
        hud_bottom = (bar_h + 10) if bar_h > 0 else 12
        if not self._external_banner_active:
            self.hint.show_text(self.hint.text(), bottom_offset=hud_bottom)
        else:
            self.hint.setVisible(False)
        if self.cursor_hud.isVisible():
            self.cursor_hud.show_text(self.cursor_hud.text(), bottom_offset=hud_bottom)
        else:
            self.cursor_hud._bottom_offset = hud_bottom

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._apply_viewport()
        super().resizeEvent(event)
        self._position_floating_controls()
        self._emit_viewport_bounds()
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        self._apply_viewport()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#151618"))
        if self._is_vmf_mode() and self._scene_backend is not None:
            self._draw_scene_backend(painter, self._scene_backend)
            self._draw_route_draft(painter)
            self._draw_tool_previews(painter)
            self._draw_tactical_overlays(painter)
            self._draw_measurement(painter)
            painter.end()
            return
        self._draw_map(painter)
        self._draw_pad_guides(painter)
        self._draw_build_plots(painter)
        self._draw_prop_zones(painter)
        self._draw_map_zones(painter)
        self._draw_props(painter)
        if self.view_mode == VIEW_LAYOUT or self.overlay_flags.routes or self.current_tool in (*_ROUTE_TOOLS, EditorTool.CURVE_ROUTE):
            self._draw_routes(painter)
            self._draw_route_draft(painter)
            self._draw_nodes(painter)
            self._draw_route_waypoints(painter)
        self._draw_structures(painter)
        self._draw_route_guides(painter)
        if self.view_mode == VIEW_TOPO:
            self._draw_topo_hud(painter)
        self._draw_tool_previews(painter)
        self._draw_tactical_overlays(painter)
        self._draw_measurement(painter)
        painter.end()

    def _draw_tactical_overlays(self, painter: QPainter) -> None:
        bstate = self.building_visualizer_state
        astate = self.artillery_range_state
        b_active = self.current_tool is EditorTool.BUILDING_VISUALIZER
        a_active = self.current_tool is EditorTool.ARTILLERY_RANGE
        show_b_pins = bool(bstate.pinned_ghosts) and (b_active or bstate.keep_pins_visible)
        show_a_pins = bool(astate.pinned_origins) and (a_active or astate.keep_pins_visible)
        if not (b_active or show_b_pins or a_active or show_a_pins):
            return

        w2s = lambda x, y: QPointF(*((sc := self.transform.world_to_screen(Point2D(x, y))).x, sc.y))
        px_per_hu = float(self.transform.scale_px_per_hu)
        terrain = None if self._is_vmf_mode() else self.controller.terrain_result
        field = terrain.heightfield if terrain is not None else None

        # 1) Building Visualizer (live ghost when active + pinned ghosts when kept visible)
        if b_active or show_b_pins:
            hover_xy = None
            if b_active and self._hover_world is not None:
                snapped = self._snap_world(self._hover_world)
                hover_xy = (snapped.x, snapped.y)
            live_ev, pin_evals = bstate.evaluate_all(
                self.controller.draft_state,
                terrain,
                hover_xy,
                revision=self.controller.document_revision,
                include_live=b_active,
                scene_backend=self._scene_backend if self._is_vmf_mode() else None,
            )
            if b_active:
                self.tool_options_bar.building_visualizer_widget.update_live_status(live_ev)
            draw_building_visualizer_2d(
                painter,
                w2s,
                px_per_hu,
                live_ev if b_active else None,
                pin_evals if show_b_pins else (),
                show_trace_ring=bstate.show_trace_ring,
                show_clearance=bstate.show_clearance,
            )

        # 2) Artillery Range Finder (live circles when active + pinned origins when kept visible)
        if a_active or show_a_pins:
            hover_xy = (self._hover_world.x, self._hover_world.y) if (a_active and self._hover_world is not None) else None
            live_rings, pin_sets = astate.compute_all(
                field,
                hover_xy,
                include_live=a_active,
            )
            draw_artillery_range_2d(
                painter,
                w2s,
                px_per_hu,
                live_rings if a_active else (),
                pin_sets if show_a_pins else (),
                show_min_range=astate.show_min_range,
            )

    @property
    def z_cutaway_state(self) -> ZCutawayState:
        return self._z_cutaway_state

    def effective_cutaway_z(self) -> float | None:
        return self._z_cutaway_state.effective_cut_z()

    def set_z_cutaway_state(self, state: ZCutawayState, *, emit: bool = False) -> None:
        if state == self._z_cutaway_state:
            self.z_cutaway_button.set_state(state, emit=False)
            return
        self._z_cutaway_state = state
        self.z_cutaway_button.set_state(state, emit=False)
        self._scene_bg_key = None
        self._scene_bg_pixmap = None
        self.update()
        if emit:
            self.z_cutaway_changed.emit(state)

    def render_scene_topdown_qimage(self, backend: SceneBackend | None = None) -> QImage | None:
        """Return the cached north-up 2D top-down ``QImage`` for the active VMF/BSP ``SceneBackend``."""
        target = self._scene_backend if backend is None else backend
        if target is None or target is not self._scene_backend or not self._is_vmf_mode():
            return None
        cut_z = self.effective_cutaway_z()
        if cut_z is not None:
            return self._scene_topdown_renderer.render(
                target, self._scene_preview_package, show_props=bool(self.overlay_flags.props), cutaway_z=cut_z
            )
        return self._scene_topdown_renderer.render(
            target, self._scene_preview_package, show_props=bool(self.overlay_flags.props)
        )

    def _ensure_scene_bg_pixmap(self, backend: SceneBackend) -> QPixmap:
        """Build & cache the true-to-game orthographic top-down 2D map image for a loaded VMF (D-163)."""
        show_props = bool(self.overlay_flags.props)
        cut_z = self.effective_cutaway_z()
        surface_key = build_surface_topdown_key(backend, self._scene_preview_package, cutaway_z=cut_z)
        renderer = self._scene_topdown_renderer
        uses_gpu = (
            renderer.will_use_gpu(self._scene_preview_package)
            if hasattr(renderer, "will_use_gpu")
            else bool(getattr(renderer, "last_used_gpu", False))
        )
        prop_key = build_prop_topdown_key(backend, show_props=show_props) if uses_gpu else None
        key = (surface_key, prop_key)
        if self._scene_bg_key == key and self._scene_bg_pixmap is not None and not self._scene_bg_pixmap.isNull():
            return self._scene_bg_pixmap

        if cut_z is not None:
            qimg = self._scene_topdown_renderer.render(
                backend, self._scene_preview_package, show_props=show_props, cutaway_z=cut_z
            )
        else:
            qimg = self._scene_topdown_renderer.render(
                backend, self._scene_preview_package, show_props=show_props
            )
        pix = QPixmap.fromImage(qimg)
        self._scene_bg_pixmap = pix
        self._scene_bg_key = key
        return pix

    def _scene_topo_bundle(self, backend: SceneBackend) -> tuple[TopoRenderResult, QImage]:
        disp_rev = int(getattr(backend, "displacement_revision", backend.surface.terrain_revision))
        pkg = self._scene_preview_package
        water_level: float | None = None
        if pkg is not None and getattr(pkg, "water", None) is not None:
            water_level = float(pkg.water.water_level_hu)
        else:
            wvols = [v for v in backend.inspection_volumes() if v.category == "water"]
            if wvols:
                water_level = float(max(v.bounds_max[2] for v in wvols))
        key = (id(backend), backend.surface.terrain_revision, disp_rev, water_level)
        cached = self._scene_topo_cache
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        field = backend.surface.primary_heightfield
        topo = render_topo_map(field, water_level_hu=water_level, max_size_px=1024, include_annotations=True)
        rgb = topo.rgb
        qimg = QImage(
            rgb.data,
            rgb.shape[1],
            rgb.shape[0],
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        self._scene_topo_cache = (key, topo, qimg)
        return topo, qimg

    def _scene_overlay_qimage(self, backend: SceneBackend, kind: str) -> QImage | None:
        disp_rev = int(getattr(backend, "displacement_revision", backend.surface.terrain_revision))
        key = (id(backend), backend.surface.terrain_revision, disp_rev)
        cached = self._scene_overlay_cache.get(kind)
        if cached is not None and cached[0] == key:
            return cached[1]
        field = backend.surface.primary_heightfield
        if kind == "slope":
            rgba = slope_overlay_rgba(field)
        elif kind == "contours":
            rgba = contour_overlay_rgba(field, max_size_px=1024)
        elif kind == "topo":
            _topo, qimg = self._scene_topo_bundle(backend)
            return qimg
        elif kind == "walkability":
            walkable = np.asarray(backend.surface.walkable_mask(35.0), dtype=bool)[::-1]
            rows, cols = walkable.shape
            rgba = np.zeros((rows, cols, 4), dtype=np.uint8)
            rgba[walkable] = (76, 206, 122, 68)
            rgba[~walkable] = (224, 72, 68, 125)
            # Mark underwater terrain distinctly when water is present
            water_level: float | None = None
            pkg = self._scene_preview_package
            if pkg is not None and getattr(pkg, "water", None) is not None:
                water_level = float(pkg.water.water_level_hu)
            else:
                wvols = [v for v in backend.inspection_volumes() if v.category == "water"]
                if wvols:
                    water_level = float(max(v.bounds_max[2] for v in wvols))
            if water_level is not None:
                h_north = np.asarray(field.values, dtype=np.float64)[::-1]
                rgba[h_north < water_level - 8.0] = (46, 134, 210, 92)
            rgba = np.ascontiguousarray(rgba)
        else:
            return None
        qimg = QImage(
            rgba.data,
            rgba.shape[1],
            rgba.shape[0],
            rgba.strides[0],
            QImage.Format.Format_RGBA8888,
        ).copy()
        self._scene_overlay_cache[kind] = (key, qimg)
        return qimg

    def _draw_scene_backend(self, painter: QPainter, backend: SceneBackend) -> None:
        left, top, right, bottom = self.transform.map_rect_screen()
        map_rect = QRectF(left, top, right - left, bottom - top)
        scale = self.transform.scale_px_per_hu
        is_layout = self.view_mode == VIEW_LAYOUT

        # ---- 1) Map canvas background (clipped to map_rect) ----
        painter.save()
        painter.setClipRect(map_rect)
        painter.fillRect(map_rect, QColor("#202a31"))

        scene_topo: TopoRenderResult | None = None
        if not is_layout:
            is_topo = self.view_mode == VIEW_TOPO
            if is_topo:
                scene_topo, topo_img = self._scene_topo_bundle(backend)
                painter.save()
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                painter.drawImage(map_rect, topo_img)
                painter.restore()
                b = backend.surface.bounds
                vis_rect = self._visible_map_rect(map_rect)
                draw_topo_sector_grid(
                    painter,
                    map_rect,
                    world_min_x=b.min_x,
                    world_max_y=b.max_y,
                    world_width_hu=b.width_hu,
                    world_height_hu=b.height_hu,
                    show_labels=True,
                    visible_rect=vis_rect,
                )
            else:
                pix = self._ensure_scene_bg_pixmap(backend)
                painter.save()
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
                painter.drawPixmap(map_rect, pix, QRectF(0.0, 0.0, float(pix.width()), float(pix.height())))
                painter.restore()
            if self.overlay_flags.slope:
                ov = self._scene_overlay_qimage(backend, "slope")
                if ov is not None:
                    painter.drawImage(map_rect, ov)
            if self.overlay_flags.walkability:
                ov = self._scene_overlay_qimage(backend, "walkability")
                if ov is not None:
                    painter.drawImage(map_rect, ov)
            if self.overlay_flags.contours and not is_topo:
                ov = self._scene_overlay_qimage(backend, "contours")
                if ov is not None:
                    painter.drawImage(map_rect, ov)
        else:
            # Clean schematic Layout mode matching the normal editor: dark canvas + origin axes + subtle water/contours
            vis_vols = backend.visible_inspection_volumes() if hasattr(backend, "visible_inspection_volumes") else backend.inspection_volumes()
            for vol in vis_vols:
                if vol.category != "water":
                    continue
                tl = self.transform.world_to_screen(Point2D(vol.bounds_min[0], vol.bounds_max[1]))
                br = self.transform.world_to_screen(Point2D(vol.bounds_max[0], vol.bounds_min[1]))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor(26, 62, 92, 95)))
                painter.drawRect(QRectF(tl.x, tl.y, max(2.0, br.x - tl.x), max(2.0, br.y - tl.y)))
            if self.overlay_flags.contours:
                ov = self._scene_overlay_qimage(backend, "contours")
                if ov is not None:
                    painter.drawImage(map_rect, ov)
            painter.setPen(QPen(QColor("#33434c"), 1))
            origin = self.transform.world_to_screen(Point2D(0.0, 0.0))
            painter.drawLine(QPointF(left, origin.y), QPointF(right, origin.y))
            painter.drawLine(QPointF(origin.x, top), QPointF(origin.x, bottom))

        # Symmetry axis guide (identical to normal editor)
        if self.symmetry_mode is not SymmetryMode.OFF:
            b = backend.surface.bounds
            center = self.transform.world_to_screen(Point2D(b.center_x, b.center_y))
            painter.save()
            painter.setPen(QPen(QColor(108, 235, 214, 90), 1.2, Qt.PenStyle.DashLine))
            if self.symmetry_mode in (SymmetryMode.MIRROR_X, SymmetryMode.POINT_180):
                painter.drawLine(QPointF(center.x, top), QPointF(center.x, bottom))
            if self.symmetry_mode in (SymmetryMode.MIRROR_Y, SymmetryMode.POINT_180):
                painter.drawLine(QPointF(left, center.y), QPointF(right, center.y))
            if self.symmetry_mode is SymmetryMode.POINT_180:
                painter.drawEllipse(QPointF(center.x, center.y), 6, 6)
            painter.restore()

        # Toggleable non-floor inspection volumes (clip/playerclip/blockbullets/trigger/comm_restrict/func_instance/water)
        if self._inspection_layers:
            cat_colors = {
                "playerclip": QColor(235, 92, 165, 90),
                "clip": QColor(220, 75, 110, 85),
                "blockbullets": QColor(255, 150, 50, 90),
                "trigger": QColor(240, 210, 60, 80),
                "comm_restrict": QColor(255, 70, 70, 105),
                "eng_restrict": QColor(255, 120, 70, 90),
                "areaportal": QColor(75, 225, 235, 95),
                "occluder": QColor(175, 110, 240, 90),
                "hint": QColor(120, 235, 120, 70),
                "func_instance": QColor(255, 225, 90, 150),
                "water": QColor(50, 150, 230, 85),
            }
            vis_vols = backend.visible_inspection_volumes() if hasattr(backend, "visible_inspection_volumes") else backend.inspection_volumes()
            for vol in vis_vols:
                if vol.category not in self._inspection_layers:
                    continue
                if vol.volume_id.startswith("block_"):
                    continue
                tl = self.transform.world_to_screen(Point2D(vol.bounds_min[0], vol.bounds_max[1]))
                br = self.transform.world_to_screen(Point2D(vol.bounds_max[0], vol.bounds_min[1]))
                col = cat_colors.get(vol.category, QColor(200, 200, 200, 80))
                painter.setPen(QPen(col.lighter(135), 1.3))
                painter.setBrush(QBrush(col))
                painter.drawRect(QRectF(tl.x, tl.y, max(3.0, br.x - tl.x), max(3.0, br.y - tl.y)))

        # Non-destructive Mapire VMF Zones (world clips, Empires rules, and Bot Nav boxes/polygons)
        overlay = getattr(backend, "overlay", None)
        cut_z = self.effective_cutaway_z()
        qh_state = getattr(backend, "quick_hide_state", None)
        block_vols = (
            tuple(
                v
                for v in overlay.block_volumes()
                if (qh_state is None or not qh_state.is_ref_hidden(VmfSelectionRef("block_volume", v.volume_id)))
                and (cut_z is None or float(v.bounds_min[2]) <= cut_z)
            )
            if overlay is not None
            else ()
        )
        vmf_draft_box = (
            (self._vmf_block_box_start, self._vmf_block_box_current or self._hover_world)
            if (self._vmf_block_box_start is not None and (self._vmf_block_box_current or self._hover_world) is not None)
            else None
        )
        if block_vols or vmf_draft_box is not None or self._map_zone_points:
            draw_vmf_block_zones_2d(
                painter,
                self.transform,
                block_vols,
                label_font=self._prop_label_font,
                draft_points=self._map_zone_points,
                draft_box=vmf_draft_box,
                hover=self._hover_world,
                active_kind=self.tool_options_bar.walkability_zone_kind,
                active_team=self.tool_options_bar.walkability_zone_team,
                active_damage=self.tool_options_bar.walkability_zone_damage,
            )

        # Procedural polygon zones + active draft polygon (Wave 2, D-161)
        if overlay is not None and getattr(overlay, "procedural_zones", ()):
            for zone in overlay.procedural_zones:
                if len(zone.polygon) < 3:
                    continue
                if qh_state is not None and qh_state.is_ref_hidden(VmfSelectionRef("procedural_zone", zone.zone_id)):
                    continue
                if cut_z is not None:
                    zcx = sum(p[0] for p in zone.polygon) / float(len(zone.polygon))
                    zcy = sum(p[1] for p in zone.polygon) / float(len(zone.polygon))
                    zhit = backend.surface.sample_ground(zcx, zcy)
                    if zhit is not None and float(zhit.z) > cut_z:
                        continue
                qpoly = QPolygonF(
                    [
                        QPointF(
                            self.transform.world_to_screen(Point2D(px, py)).x,
                            self.transform.world_to_screen(Point2D(px, py)).y,
                        )
                        for px, py in zone.polygon
                    ]
                )
                fill = QColor(72, 224, 118, 52) if zone.enabled else QColor(140, 148, 152, 34)
                edge = QColor(98, 245, 145, 220) if zone.enabled else QColor(165, 175, 180, 160)
                pen = QPen(edge, 1.8, Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.setBrush(QBrush(fill))
                painter.drawPolygon(qpoly)
                cx = sum(p.x() for p in qpoly) / float(len(qpoly))
                cy = sum(p.y() for p in qpoly) / float(len(qpoly))
                painter.setPen(QColor("#e8fff0"))
                painter.setFont(QFont("Sans", 8, QFont.Weight.DemiBold))
                painter.drawText(QPointF(cx - 24.0, cy), f"{zone.zone_id} ({zone.rule_preset})")

        if self._vmf_zone_drawing and self._vmf_zone_draft_points:
            pts_sc = [
                QPointF(
                    self.transform.world_to_screen(Point2D(px, py)).x,
                    self.transform.world_to_screen(Point2D(px, py)).y,
                )
                for px, py in self._vmf_zone_draft_points
            ]
            if self._hover_world is not None:
                h_sc = self.transform.world_to_screen(self._hover_world)
                pts_sc.append(QPointF(h_sc.x, h_sc.y))
            painter.setPen(QPen(QColor("#62f591"), 2.0))
            painter.setBrush(QBrush(QColor(98, 245, 145, 45)))
            if len(pts_sc) >= 3:
                painter.drawPolygon(QPolygonF(pts_sc))
            elif len(pts_sc) == 2:
                painter.drawLine(pts_sc[0], pts_sc[1])
            for pt_s in pts_sc[:-1] if self._hover_world is not None else pts_sc:
                painter.setBrush(QBrush(QColor("#ffffff")))
                painter.drawEllipse(pt_s, 4.0, 4.0)

        # Committed VMF overlay routes & interactive Map-Zone / Route corner handles (VMF 3c)
        self._vmf_edit_2d.draw_overlays(
            painter,
            self.transform,
            backend,
            show_routes=bool(self.overlay_flags.routes or is_layout or self.current_tool in _ROUTE_TOOLS),
            max_z=cut_z,
        )

        # Base pad & refinery scale guides when Pads layer or Layout view is active (matching _draw_pad_guides)
        anchors = backend.analysis_anchors()
        if self.overlay_flags.footprints or is_layout:
            left, top, right, bottom = self.transform.map_rect_screen()
            painter.save()
            painter.setClipRect(QRectF(left, top, right - left, bottom - top))
            for base in anchors.bases:
                base_col = QColor("#4ea3ff") if base.faction == "BE" else QColor("#ff6767")
                pt_b = self.transform.world_to_screen(Point2D(base.x, base.y))
                pad_r_px = 1100.0 * scale
                if pad_r_px >= 6.0:
                    fill = QColor(base_col)
                    fill.setAlpha(20 if is_layout else 9)
                    stroke = QColor(base_col)
                    stroke.setAlpha(115 if is_layout else 72)
                    pen = QPen(stroke, 1.15 if is_layout else 1.0, Qt.PenStyle.DashLine)
                    pen.setDashPattern([4.0, 4.0])
                    painter.setBrush(QBrush(fill))
                    painter.setPen(pen)
                    painter.drawEllipse(QPointF(pt_b.x, pt_b.y), pad_r_px, pad_r_px)
                cv_w, cv_h = 240.0 * scale, 160.0 * scale
                if cv_w >= 6.0:
                    cv_rect = QRectF(pt_b.x - cv_w / 2.0, pt_b.y - cv_h / 2.0, cv_w, cv_h)
                    fill = QColor(base_col)
                    fill.setAlpha(45)
                    painter.setBrush(QBrush(fill))
                    painter.setPen(QPen(QColor(235, 242, 248, 170), 1.1))
                    painter.drawRect(cv_rect)
            for res in anchors.resources:
                ref_px = 240.0 * scale
                if ref_px >= 5.0:
                    pt_r = self.transform.world_to_screen(Point2D(res.x, res.y))
                    painter.setBrush(QBrush(QColor(99, 214, 154, 42)))
                    painter.setPen(QPen(QColor(215, 245, 228, 150), 1.0))
                    painter.drawRect(QRectF(pt_r.x - ref_px / 2.0, pt_r.y - ref_px / 2.0, ref_px, ref_px))
            painter.restore()

        # Props & editable VMF objects:
        # - In Layout mode (or CPU fallback), draw clean categorized footprints like normal editor _draw_props.
        # - In Terrain GPU true-to-game mode, real StudioMDL props are already rendered in the top-down image;
        #   only draw crisp markers for overlay edits/additions/zones/fallbacks to keep the map uncluttered.
        show_props = bool(self.overlay_flags.props)
        show_all_base_footprints = show_props and (is_layout or not self._scene_topdown_renderer.last_used_gpu)
        sel_obj = None
        sel_objs: list = []
        sel_id_set = set(self._vmf_selected_object_ids)
        if self._vmf_selected_object_id is not None:
            sel_id_set.add(self._vmf_selected_object_id)
        hover_obj = None
        compact_buckets: tuple[list[tuple[float, float, float]], ...] = ([], [], [])
        hidden_vg_oids = backend.visgroup_hidden_object_ids() if hasattr(backend, "visgroup_hidden_object_ids") else frozenset()
        cut_z = self.effective_cutaway_z()
        for obj in backend.objects.active_objects():
            if obj.object_id in hidden_vg_oids:
                continue
            if cut_z is not None and float(obj.origin[2]) > cut_z:
                continue
            hidden_prop = (not show_props) and (obj.kind in _VMF_PROP_KINDS)
            if not hidden_prop:
                if obj.object_id == self._vmf_selected_object_id:
                    sel_obj = obj
                if obj.object_id in sel_id_set:
                    sel_objs.append(obj)
                if obj.object_id == self._vmf_hover_object_id:
                    hover_obj = obj
            if hidden_prop or obj.kind not in ("prop", "resource_prop", "building", "crate", "spawn", "entity"):
                continue
            pt = self.transform.world_to_screen(Point2D(obj.origin[0], obj.origin[1]))
            if obj.origin_layer == "override":
                r_px = max(5.0, min(14.0, obj.footprint_radius_hu * scale))
                painter.setPen(QPen(QColor("#38e4ff"), 1.8))
                painter.setBrush(QBrush(QColor(56, 228, 255, 110)))
                painter.drawEllipse(QPointF(pt.x, pt.y), r_px, r_px)
                yaw_rad = math.radians(float(obj.angles[1]))
                al = max(11.0, r_px * 1.3)
                painter.drawLine(QPointF(pt.x, pt.y), QPointF(pt.x + math.cos(yaw_rad) * al, pt.y - math.sin(yaw_rad) * al))
            elif obj.origin_layer == "added":
                r_px = max(5.5, min(14.0, obj.footprint_radius_hu * scale))
                painter.setPen(QPen(QColor("#9bff78"), 1.8))
                painter.setBrush(QBrush(QColor(91, 220, 118, 130)))
                painter.drawEllipse(QPointF(pt.x, pt.y), r_px, r_px)
                yaw_rad = math.radians(float(obj.angles[1]))
                al = max(11.0, r_px * 1.3)
                painter.setPen(QPen(QColor("#e8f8d8"), 1.8))
                painter.drawLine(QPointF(pt.x, pt.y), QPointF(pt.x + math.cos(yaw_rad) * al, pt.y - math.sin(yaw_rad) * al))
            elif obj.origin_layer == "procedural_zone":
                r_px = max(3.0, min(9.0, obj.footprint_radius_hu * scale))
                painter.setPen(QPen(QColor("#14301d"), 1.0))
                painter.setBrush(QBrush(QColor(96, 228, 132, 165)))
                painter.drawEllipse(QPointF(pt.x, pt.y), r_px, r_px)
            elif obj.bounds_is_fallback and obj.kind == "prop":
                r_px = max(3.5, min(12.0, obj.footprint_radius_hu * scale))
                painter.setPen(QPen(QColor(255, 168, 52, 220), 1.3, Qt.PenStyle.DashLine))
                painter.setBrush(QBrush(QColor(255, 159, 67, 70)))
                painter.drawRect(QRectF(pt.x - r_px, pt.y - r_px, 2.0 * r_px, 2.0 * r_px))
            elif show_all_base_footprints and obj.kind in ("prop", "building", "crate"):
                r_px = max(2.8, min(18.0, obj.footprint_radius_hu * scale))
                mdl_low = (obj.model or "").lower()
                if any(tok in mdl_low for tok in ("rock", "cliff", "stone", "boulder")) or obj.kind == "building":
                    cat = 0
                elif any(tok in mdl_low for tok in ("tree", "palm", "pine", "foliage")):
                    cat = 1
                else:
                    cat = 2
                compact_buckets[cat].append((pt.x, pt.y, r_px))

        if any(compact_buckets):
            painter.setPen(self._prop_pen_compact)
            for cat, items in enumerate(compact_buckets):
                if not items:
                    continue
                painter.setBrush(self._prop_brushes_compact[cat])
                for sx, sy, r_px in items:
                    painter.drawEllipse(QPointF(sx, sy), r_px, r_px)

        # Live VMF sculpt / blend-paint stroke preview while dragging in 2D
        draw_vmf_sculpt_stroke_2d(painter, self)

        painter.restore()

        # ---- 2) Map border & badge (identical to normal editor _draw_map) ----
        painter.setPen(QPen(QColor("#485364"), 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(map_rect)

        if self.overlay_flags.skybox:
            self._draw_skybox_overlay_2d(painter, backend=backend)

        b = backend.surface.bounds
        badge = f"{b.width_hu / 1024:g}k × {b.height_hu / 1024:g}k units  ·  VMF"
        if is_layout:
            badge += "  ·  Layout"
        if overlay is not None:
            n_edits = (
                len(getattr(overlay, "entity_overrides", ()))
                + len(getattr(overlay, "added_entities", ()))
            )
            n_sculpts = len(getattr(overlay, "displacement_deltas", ()))
            if n_edits:
                badge += f"  ·  {n_edits} edit{'s' if n_edits != 1 else ''}"
            if n_sculpts:
                badge += f"  ·  {n_sculpts} sculpted disp{'s' if n_sculpts != 1 else ''}"
        painter.setFont(QFont("Sans", 9))
        draw_map_badge(painter, map_rect, badge)

        # ---- 3) Empires gameplay anchors (unclipped, identical visual language to normal editor) ----
        if is_layout or self.overlay_flags.routes or self.overlay_flags.footprints:
            for res in anchors.resources:
                pt = self.transform.world_to_screen(Point2D(res.x, res.y))
                painter.setPen(QPen(QColor("#102018"), 2.0))
                painter.setBrush(QBrush(QColor("#63d69a")))
                painter.drawEllipse(QPointF(pt.x, pt.y), 8.5, 8.5)
            for cap in anchors.cap_points:
                pt = self.transform.world_to_screen(Point2D(cap.x, cap.y))
                painter.setPen(QPen(QColor("#121820"), 2.0))
                painter.setBrush(QBrush(QColor("#48d9b8")))
                painter.drawRect(QRectF(pt.x - 6.0, pt.y - 6.0, 12.0, 12.0))
            for base in anchors.bases:
                pt = self.transform.world_to_screen(Point2D(base.x, base.y))
                color = QColor("#4ea3ff") if base.faction == "BE" else QColor("#ff6767")
                painter.setPen(QPen(QColor("#121820"), 2.5))
                painter.setBrush(QBrush(color))
                painter.drawPolygon(
                    QPolygonF(
                        [
                            QPointF(pt.x, pt.y - 13.0),
                            QPointF(pt.x + 13.0, pt.y),
                            QPointF(pt.x, pt.y + 13.0),
                            QPointF(pt.x - 13.0, pt.y),
                        ]
                    )
                )
                label = base.faction if base.faction in ("BE", "NF") else base.anchor_id
                painter.setFont(QFont("Sans", 9, QFont.Weight.Bold))
                metrics = painter.fontMetrics()
                tw = metrics.horizontalAdvance(label)
                tx = pt.x - 16.0 - tw if (pt.x + 16.0 + tw > self.width() - 8.0) else (pt.x + 16.0)
                # Subtle dark halo so label stays crisp on bright sandy beaches or snow
                painter.setPen(QPen(QColor(15, 20, 26, 210), 1))
                painter.drawText(QPointF(tx + 1.0, pt.y + 5.0), label)
                painter.setPen(QPen(QColor("#f1f4f6"), 1))
                painter.drawText(QPointF(tx, pt.y + 4.0), label)

        # ---- 4) Structures/Instances, VIS helpers, Entity I/O links, mirror symmetry axis & selection ----
        draw_vmf_structures_and_instances_2d(
            painter, self.transform, self._vmf_structures, self._vmf_instances,
            selected_structure_id=self._vmf_selected_structure_id, selected_instance_id=self._vmf_selected_instance_id,
            max_z=cut_z,
        )
        draw_vmf_mprefabs_2d(
            painter,
            self.transform,
            backend,
            self.controller.draft_state.mprefab_definitions,
            selected_id=self._vmf_selected_mprefab_id,
            placement=self._mprefab_placement if self.current_tool is EditorTool.PROP else None,
            hover_world=self._hover_world,
            mirror_axis=self._vmf_mirror_axis,
            max_z=cut_z,
        )
        qhs = getattr(backend, "quick_hide_state", None)
        hidden_brush_ids = (
            frozenset(
                br.brush_id
                for br in backend.overlay.convex_brushes
                if qhs.is_ref_hidden(VmfSelectionRef("convex_brush", br.brush_id))
            )
            if (qhs is not None and getattr(qhs, "is_active", False))
            else frozenset()
        )
        draw_convex_brushes_2d(
            painter,
            self.transform,
            backend.overlay.convex_brushes,
            selected_ids=frozenset(r.item_id for r in self._vmf_selected_refs if r.kind == "convex_brush"),
            hidden_ids=hidden_brush_ids,
            hide_clip_volumes=bool(self.overlay_flags.hide_clip_volumes),
            max_z=cut_z,
        )
        draw_vmf_vis_helpers_2d(painter, self.transform, self._vmf_vis_helpers, visible=self._vmf_vis_helpers_visible)
        draw_vmf_mirror_axis_2d(painter, self.transform, self._vmf_mirror_axis, backend.surface.bounds)
        draw_vmf_io_links_2d(painter, self.transform, self._vmf_io_graph)
        draw_vmf_cordon_2d(
            painter,
            self.transform,
            self._vmf_cordon_2d.cordon,
            hovered_handle=self._vmf_cordon_2d.hovered_handle,
            active_handle=self._vmf_cordon_2d.active_handle,
            canvas_width=self.width(),
            canvas_height=self.height(),
        )
        draw_vmf_selection_highlights_2d(
            painter, self.transform, self.width(),
            primary_obj=sel_obj, selected_objs=sel_objs,
            hover_obj=hover_obj if self.current_tool in (EditorTool.SELECT, EditorTool.DELETE) else None,
            hover_is_delete=self.current_tool is EditorTool.DELETE,
            dragging=self._vmf_drag_object_id is not None,
            marquee_start=self._marquee_start_screen, marquee_current=self._marquee_current_screen,
        )

        if scene_topo is not None:
            vis_rect = self._visible_map_rect(map_rect)
            legend_rect = draw_topo_legend_card(painter, scene_topo, vis_rect)
            scale_rect = draw_topo_scale_bar(
                painter,
                self.transform.scale_px_per_hu,
                vis_rect,
                bottom_clearance_px=34.0 if abs(vis_rect.bottom() - map_rect.bottom()) < 4.0 else 10.0,
            )
            avoid_pts: list[tuple[float, float]] = []
            for res in anchors.resources:
                p = self.transform.world_to_screen(Point2D(res.x, res.y))
                avoid_pts.append((p.x, p.y))
            for base in anchors.bases:
                p = self.transform.world_to_screen(Point2D(base.x, base.y))
                avoid_pts.append((p.x, p.y))
            avoid_rects = [r for r in (legend_rect, scale_rect) if not r.isEmpty()]
            peak_pts = draw_topo_peaks(
                painter,
                scene_topo,
                lambda wx, wy: (
                    (p := self.transform.world_to_screen(Point2D(wx, wy))).x,
                    p.y,
                ),
                vis_rect,
                compact=False,
                avoid_screen_points=avoid_pts,
                avoid_rects=avoid_rects,
            )
            draw_topo_contour_labels(
                painter,
                scene_topo,
                lambda wx, wy: (
                    (p := self.transform.world_to_screen(Point2D(wx, wy))).x,
                    p.y,
                ),
                vis_rect,
                avoid_screen_points=(*avoid_pts, *peak_pts),
                avoid_rects=avoid_rects,
            )

    FIT_MARGIN_X_PX = 72
    FIT_MARGIN_Y_PX = 70

    def _apply_viewport(self) -> None:
        self.transform.set_viewport_size(max(1, self.width()), max(1, self.height()))
        roomy = self.width() > 4 * self.FIT_MARGIN_X_PX and self.height() > 4 * self.FIT_MARGIN_Y_PX
        self.transform.fit_margin_x_px = self.FIT_MARGIN_X_PX if roomy else 0.0
        self.transform.fit_margin_y_px = self.FIT_MARGIN_Y_PX if roomy else 0.0

    def _step_appearance_fade(self) -> None:
        if self._fade_from_pixmap is None:
            self._fade_timer.stop()
            self._fade_progress = 1.0
            return
        elapsed = time.perf_counter() - self._fade_start_time
        if elapsed >= self._fade_duration_s or self._fade_duration_s <= 0.0:
            self._fade_progress = 1.0
            self._fade_from_pixmap = None
            self._fade_timer.stop()
        else:
            self._fade_progress = max(0.0, min(1.0, elapsed / self._fade_duration_s))
        self.update()

    def _stop_appearance_fade(self) -> None:
        self._fade_timer.stop()
        self._fade_from_pixmap = None
        self._fade_progress = 1.0

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._stop_appearance_fade()
        super().hideEvent(event)

    def set_appearance_pending(self, pending: bool) -> None:
        """Hold the previous textured map frame while an updated in-game appearance is rendering."""

        pending = bool(pending)
        if pending:
            self._appearance_pending = True
            if self._held_appearance_pixmap is None:
                if self._last_appearance_pixmap is not None and not self._last_appearance_pixmap.isNull():
                    self._held_appearance_pixmap = self._last_appearance_pixmap
                    self._held_appearance_world_size = self._last_appearance_world_size
                elif self._appearance_image is not None and self._appearance_source is not None:
                    hf = getattr(self._appearance_source, "heightfield", None)
                    if hf is not None:
                        self._held_appearance_pixmap = QPixmap.fromImage(self._appearance_image)
                        self._held_appearance_world_size = (hf.world_width_hu, hf.world_height_hu)
        else:
            was_held = self._held_appearance_pixmap is not None
            self._appearance_pending = False
            self._held_appearance_pixmap = None
            self._held_appearance_world_size = None
            if was_held and not self.showing_game_look:
                self.update()

    def stage_appearance_qimage(self, rgb, qimage: QImage | None) -> None:
        """Stage a worker-built Format_RGB32 QImage for zero-copy adoption by ``set_terrain_appearance``."""

        self._staged_appearance_qimage = None if (rgb is None or qimage is None) else (rgb, qimage)

    def set_terrain_appearance(self, rgb, terrain) -> None:
        """Show ``rgb`` (uint8, row 0 = north) as the look of ``terrain``; ``None`` falls back to relief shading."""

        staged = self._staged_appearance_qimage
        self._staged_appearance_qimage = None
        if rgb is None:
            if not self._appearance_pending:
                self._stop_appearance_fade()
                self._last_appearance_pixmap = None
                self._last_appearance_world_size = None
            if self._appearance_image is None and self._appearance_source is None:
                return
            self._appearance_image = None
            self._appearance_source = None
            self._terrain_pixmap = None
            self._terrain_pixmap_key = None
        else:
            hf = getattr(terrain, "heightfield", None)
            new_world_size = (hf.world_width_hu, hf.world_height_hu) if hf is not None else None
            prev_pixmap = None
            if (
                self._held_appearance_pixmap is not None
                and not self._held_appearance_pixmap.isNull()
                and self._held_appearance_world_size == new_world_size
            ):
                prev_pixmap = self._held_appearance_pixmap
            elif (
                self._last_appearance_pixmap is not None
                and not self._last_appearance_pixmap.isNull()
                and self._last_appearance_world_size == new_world_size
            ):
                prev_pixmap = self._last_appearance_pixmap

            if staged is not None and staged[0] is rgb:
                self._appearance_image = staged[1]
            else:
                contiguous = np.ascontiguousarray(rgb)
                self._appearance_image = QImage(
                    contiguous.data,
                    contiguous.shape[1],
                    contiguous.shape[0],
                    contiguous.strides[0],
                    QImage.Format.Format_RGB888,
                ).convertToFormat(QImage.Format.Format_RGB32)
            self._appearance_source = terrain
            new_pixmap = QPixmap.fromImage(self._appearance_image)
            self._terrain_pixmap = new_pixmap if not new_pixmap.isNull() else None
            self._terrain_pixmap_key = self._appearance_image.cacheKey() if self._terrain_pixmap is not None else None
            self._last_appearance_pixmap = self._terrain_pixmap
            self._last_appearance_world_size = new_world_size
            self._appearance_pending = False
            self._held_appearance_pixmap = None
            self._held_appearance_world_size = None

            if prev_pixmap is not None and self._terrain_pixmap is not None and self.isVisible():
                self._fade_from_pixmap = prev_pixmap
                self._fade_start_time = time.perf_counter()
                self._fade_progress = 0.0
                if not self._fade_timer.isActive():
                    self._fade_timer.start()
            else:
                self._stop_appearance_fade()
        self.update()

    @property
    def appearance_qimage(self) -> QImage | None:
        return self._appearance_image if self.showing_game_look else None

    @property
    def showing_game_look(self) -> bool:
        terrain = self.controller.terrain_result
        return terrain is not None and self._appearance_source is terrain and self._appearance_image is not None

    def _terrain_qimage(self) -> QImage | None:
        if self._sculpt_preview_image is not None:
            return self._sculpt_preview_image
        terrain = self.controller.terrain_result
        if terrain is None:
            return None
        if self.showing_game_look:
            return self._appearance_image
        if self._terrain_image_source is not terrain:
            rgb = terrain_shade_rgb(terrain.heightfield.values)
            self._terrain_image = QImage(
                rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888
            ).convertToFormat(QImage.Format.Format_RGB32)
            self._terrain_image_source = terrain
            self._terrain_pixmap = None
            self._terrain_pixmap_key = None
        return self._terrain_image

    def _overlay_qimage(self, kind: str) -> QImage | None:
        terrain = self.controller.terrain_result
        if terrain is None:
            return None
        if kind == "contours":
            if self._contour_source is not terrain:
                rgba = contour_overlay_rgba(terrain.heightfield, max_size_px=1024)
                self._contour_image = QImage(
                    rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0], QImage.Format.Format_RGBA8888
                ).copy()
                self._contour_source = terrain
            return self._contour_image
        if kind == "slope":
            if self._slope_source is not terrain:
                rgba = slope_overlay_rgba(terrain.heightfield)
                self._slope_image = QImage(
                    rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0], QImage.Format.Format_RGBA8888
                ).copy()
                self._slope_source = terrain
            return self._slope_image
        if kind == "walkability":
            _show_w, include_auto = walkability_overlay_options(
                self.overlay_flags.walkability,
                self.current_tool,
                self.tool_options_bar.walkability_brush_mode,
                is_vmf_mode=self._is_vmf_mode(),
            )
            cache_key = (terrain, include_auto)
            if self._walkability_source != cache_key:
                raw_rgba = (
                    walkability_overlay_rgba(terrain.walkability, include_auto_walkable=include_auto)
                    if terrain.walkability is not None
                    else heightfield_walkability_rgba(terrain.heightfield)
                )
                rgba = np.ascontiguousarray(raw_rgba[::-1])
                self._walkability_image = QImage(
                    rgba.data, rgba.shape[1], rgba.shape[0], rgba.strides[0], QImage.Format.Format_RGBA8888
                ).copy()
                self._walkability_source = cache_key
            return self._walkability_image
        return None

    def _terrain_rect_screen(self) -> QRectF | None:
        terrain = self.controller.terrain_result
        if terrain is None:
            return None
        hf = terrain.heightfield
        a = self.transform.world_to_screen(Point2D(-hf.world_width_hu / 2.0, hf.world_height_hu / 2.0))
        b = self.transform.world_to_screen(Point2D(hf.world_width_hu / 2.0, -hf.world_height_hu / 2.0))
        return QRectF(a.x, a.y, b.x - a.x, b.y - a.y)

    def _visible_map_rect(self, map_rect: QRectF) -> QRectF:
        """Intersection of ``map_rect`` with the unobstructed viewport area below the header bar."""

        top_clear = float(self.header_bar.height()) if self.header_bar.isVisible() else 0.0
        left_clear = (
            float(self.tool_palette.geometry().right() + 6)
            if (self._embedded_palette_visible and self.tool_palette.isVisible())
            else 0.0
        )
        vp = QRectF(
            left_clear,
            top_clear,
            max(1.0, float(self.width()) - left_clear),
            max(1.0, float(self.height()) - top_clear),
        )
        vis = map_rect.intersected(vp)
        return vis if not vis.isEmpty() else map_rect

    def _ensure_topo_bundle(self) -> tuple[TopoRenderResult | None, QImage | None]:
        terrain = self.controller.terrain_result
        if terrain is None:
            return None, None
        if self._topo_source is not terrain or self._topo_image is None or self._topo_result is None:
            topo = render_topo_map(
                terrain.heightfield,
                water_level_hu=getattr(terrain, "water_level_hu", None),
                max_size_px=1024,
                include_annotations=True,
            )
            rgb = topo.rgb
            self._topo_result = topo
            self._topo_image = QImage(
                rgb.data,
                rgb.shape[1],
                rgb.shape[0],
                rgb.strides[0],
                QImage.Format.Format_RGB888,
            ).copy()
            self._topo_source = terrain
            self._topo_pixmap = None
            self._topo_pixmap_key = None
        return self._topo_result, self._topo_image

    def _topo_qimage(self) -> QImage | None:
        if self._sculpt_preview_image is not None:
            return self._sculpt_preview_image
        _topo, image = self._ensure_topo_bundle()
        return image

    def _topo_avoid_points_and_rects(self) -> tuple[list[tuple[float, float]], list[QRectF]]:
        state = self.controller.draft_state
        pts: list[tuple[float, float]] = []
        rects: list[QRectF] = []
        for base in (state.be_base, state.nf_base):
            if base is not None:
                p = self.transform.world_to_screen(Point2D(base.x, base.y))
                pts.append((p.x, p.y))
                rects.append(QRectF(p.x - 16.0, p.y - 16.0, 118.0, 32.0))
        for res in state.resources:
            p = self.transform.world_to_screen(Point2D(res.x, res.y))
            pts.append((p.x, p.y))
            rects.append(QRectF(p.x - 12.0, p.y - 12.0, 134.0, 24.0))
        for junc in state.junctions:
            p = self.transform.world_to_screen(Point2D(junc.x, junc.y))
            pts.append((p.x, p.y))
        return pts, rects

    def _draw_topo_hud(self, painter: QPainter) -> None:
        """Draw crisp elevation colorbar legend, dynamic HU scale bar, peak heights & contour numbers."""

        topo, _img = self._ensure_topo_bundle()
        if topo is None:
            return
        left, top, right, bottom = self.transform.map_rect_screen()
        map_rect = QRectF(left, top, right - left, bottom - top)
        vis_rect = self._visible_map_rect(map_rect)

        legend_rect = draw_topo_legend_card(painter, topo, vis_rect)
        bottom_clear = 34.0 if abs(vis_rect.bottom() - map_rect.bottom()) < 4.0 else 10.0
        scale_rect = draw_topo_scale_bar(
            painter,
            self.transform.scale_px_per_hu,
            vis_rect,
            bottom_clearance_px=bottom_clear,
        )
        if self._sculpt_preview_image is not None:
            return
        avoid_pts, label_rects = self._topo_avoid_points_and_rects()
        avoid_rects = [r for r in (legend_rect, scale_rect, *label_rects) if not r.isEmpty()]
        peak_pts = draw_topo_peaks(
            painter,
            topo,
            lambda wx, wy: (
                (p := self.transform.world_to_screen(Point2D(wx, wy))).x,
                p.y,
            ),
            vis_rect,
            compact=False,
            avoid_screen_points=avoid_pts,
            avoid_rects=avoid_rects,
        )
        draw_topo_contour_labels(
            painter,
            topo,
            lambda wx, wy: (
                (p := self.transform.world_to_screen(Point2D(wx, wy))).x,
                p.y,
            ),
            vis_rect,
            avoid_screen_points=(*avoid_pts, *peak_pts),
            avoid_rects=avoid_rects,
        )

    def _draw_map(self, painter: QPainter) -> None:
        left, top, right, bottom = self.transform.map_rect_screen()
        map_rect = QRectF(left, top, right - left, bottom - top)
        painter.fillRect(map_rect, QColor("#191d24"))
        is_topo = self.view_mode == VIEW_TOPO
        image = self._topo_qimage() if is_topo else (self._terrain_qimage() if self.view_mode == VIEW_TERRAIN else None)
        t_rect = self._terrain_rect_screen()
        if image is not None and t_rect is not None:
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            terrain = self.controller.terrain_result
            world_size = (
                (terrain.heightfield.world_width_hu, terrain.heightfield.world_height_hu)
                if terrain is not None
                else None
            )
            use_held = (
                not is_topo
                and self._sculpt_preview_image is None
                and not self.showing_game_look
                and self._appearance_pending
                and self._held_appearance_pixmap is not None
                and not self._held_appearance_pixmap.isNull()
                and self._held_appearance_world_size == world_size
            )
            if use_held:
                held = self._held_appearance_pixmap
                painter.drawPixmap(
                    t_rect,
                    held,
                    QRectF(0.0, 0.0, float(held.width()), float(held.height())),
                )
            elif is_topo:
                img_key = image.cacheKey()
                if self._topo_pixmap_key != img_key or self._topo_pixmap is None:
                    self._topo_pixmap = QPixmap.fromImage(image)
                    self._topo_pixmap_key = img_key
                if self._topo_pixmap is not None and not self._topo_pixmap.isNull():
                    painter.drawPixmap(
                        t_rect,
                        self._topo_pixmap,
                        QRectF(0.0, 0.0, float(self._topo_pixmap.width()), float(self._topo_pixmap.height())),
                    )
                else:
                    painter.drawImage(t_rect, image)
            else:
                img_key = image.cacheKey()
                if self._terrain_pixmap_key != img_key or self._terrain_pixmap is None:
                    self._terrain_pixmap = QPixmap.fromImage(image)
                    self._terrain_pixmap_key = img_key
                if self._terrain_pixmap is not None and not self._terrain_pixmap.isNull():
                    if (
                        self.showing_game_look
                        and self._sculpt_preview_image is None
                        and self._fade_from_pixmap is not None
                        and not self._fade_from_pixmap.isNull()
                        and self._fade_progress < 1.0
                    ):
                        prev = self._fade_from_pixmap
                        painter.drawPixmap(
                            t_rect,
                            prev,
                            QRectF(0.0, 0.0, float(prev.width()), float(prev.height())),
                        )
                        eased = 1.0 - (1.0 - self._fade_progress) ** 3
                        painter.setOpacity(eased)
                        painter.drawPixmap(
                            t_rect,
                            self._terrain_pixmap,
                            QRectF(0.0, 0.0, float(self._terrain_pixmap.width()), float(self._terrain_pixmap.height())),
                        )
                        painter.setOpacity(1.0)
                    else:
                        painter.drawPixmap(
                            t_rect,
                            self._terrain_pixmap,
                            QRectF(0.0, 0.0, float(self._terrain_pixmap.width()), float(self._terrain_pixmap.height())),
                        )
                else:
                    painter.drawImage(t_rect, image)
            # Optional analysis overlays directly on top of the terrain.
            if self.overlay_flags.slope:
                slope_img = self._overlay_qimage("slope")
                if slope_img is not None:
                    painter.drawImage(t_rect, slope_img)
            show_walkability, _ = walkability_overlay_options(
                self.overlay_flags.walkability,
                self.current_tool,
                self.tool_options_bar.walkability_brush_mode,
                is_vmf_mode=self._is_vmf_mode(),
            )
            if show_walkability:
                walk_img = self._overlay_qimage("walkability")
                if walk_img is not None:
                    painter.drawImage(t_rect, walk_img)
            if self.overlay_flags.contours and (not is_topo or self._sculpt_preview_image is not None):
                contour_img = self._overlay_qimage("contours")
                if contour_img is not None:
                    painter.drawImage(t_rect, contour_img)
            painter.restore()
            if is_topo and terrain is not None and self._topo_result is not None:
                hf = terrain.heightfield
                draw_topo_sector_grid(
                    painter,
                    t_rect,
                    world_min_x=hf.min_x_hu,
                    world_max_y=hf.min_y_hu + hf.world_height_hu,
                    world_width_hu=hf.world_width_hu,
                    world_height_hu=hf.world_height_hu,
                    show_labels=True,
                    visible_rect=self._visible_map_rect(map_rect),
                )
        else:
            st = self.controller.draft_state
            draw_layout_cad_grid(
                painter,
                map_rect,
                self.transform,
                st.map_width_hu,
                st.map_height_hu,
            )
        # Subtle symmetry axis guide only when the user explicitly enabled symmetry.
        if self.symmetry_mode is not SymmetryMode.OFF:
            center = self.transform.world_to_screen(Point2D(0, 0))
            painter.save()
            painter.setPen(QPen(QColor(108, 235, 214, 90), 1.2, Qt.PenStyle.DashLine))
            if self.symmetry_mode in (SymmetryMode.MIRROR_X, SymmetryMode.POINT_180, SymmetryMode.QUAD_XY):
                painter.drawLine(QPointF(center.x, top), QPointF(center.x, bottom))
            if self.symmetry_mode in (SymmetryMode.MIRROR_Y, SymmetryMode.POINT_180, SymmetryMode.QUAD_XY):
                painter.drawLine(QPointF(left, center.y), QPointF(right, center.y))
            if self.symmetry_mode in (SymmetryMode.POINT_180, SymmetryMode.QUAD_XY):
                painter.drawEllipse(QPointF(center.x, center.y), 6, 6)
            painter.restore()
        painter.setPen(QPen(QColor("#485364"), 1.5))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(map_rect)
        if self.overlay_flags.wireframe and terrain is not None:
            self._draw_displacement_tile_grid_2d(painter, map_rect, terrain)
        if self.overlay_flags.skybox:
            self._draw_skybox_overlay_2d(painter, backend=None)
        state = self.controller.draft_state
        badge = f"{state.map_width_hu / 1024:g}k × {state.map_height_hu / 1024:g}k units"
        if state.terrain_settings.sculpt_strokes:
            badge += f"  ·  {len(state.terrain_settings.sculpt_strokes)} sculpts"
        if image is not None and self._terrain_updating:
            badge += "  ·  updating terrain…"
        elif image is not None and self.controller.terrain_generation_pending:
            badge += "  ·  terrain outdated – generate again"
        painter.setFont(QFont("Sans", 9))
        draw_map_badge(painter, map_rect, badge)

    def _draw_displacement_tile_grid_2d(self, painter: QPainter, map_rect: QRectF, terrain: TerrainResult) -> None:
        """Overlay exact Source displacement brush tile boundaries on the 2D map."""

        try:
            from source.export import resolve_gui_export_settings

            cfg = resolve_gui_export_settings(self.controller.draft_state, terrain)
            tx, ty = max(1, int(cfg.tiles_x)), max(1, int(cfg.tiles_y))
        except Exception:
            tx, ty = 8, 8
        painter.save()
        painter.setPen(QPen(QColor(42, 232, 248, 130), 1.0))
        for i in range(1, tx):
            x = map_rect.left() + map_rect.width() * (i / tx)
            painter.drawLine(QPointF(x, map_rect.top()), QPointF(x, map_rect.bottom()))
        for j in range(1, ty):
            y = map_rect.top() + map_rect.height() * (j / ty)
            painter.drawLine(QPointF(map_rect.left(), y), QPointF(map_rect.right(), y))
        painter.restore()

    def _draw_skybox_corner_brackets(self, painter: QPainter, rect: QRectF, color: QColor, *, length: float = 14.0) -> None:
        """Draw crisp L-shaped architectural corner brackets and edge mid-ticks around ``rect``."""

        arm = min(length, rect.width() * 0.22, rect.height() * 0.22)
        if arm < 3.0:
            return
        l, t, r, b = rect.left(), rect.top(), rect.right(), rect.bottom()
        pen = QPen(color, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.MiterJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        # Top-left, top-right, bottom-left, bottom-right L brackets
        painter.drawPolyline(QPolygonF([QPointF(l, t + arm), QPointF(l, t), QPointF(l + arm, t)]))
        painter.drawPolyline(QPolygonF([QPointF(r - arm, t), QPointF(r, t), QPointF(r, t + arm)]))
        painter.drawPolyline(QPolygonF([QPointF(l, b - arm), QPointF(l, b), QPointF(l + arm, b)]))
        painter.drawPolyline(QPolygonF([QPointF(r - arm, b), QPointF(r, b), QPointF(r, b - arm)]))
        # Subtle cardinal midpoint ticks
        mid_x, mid_y = 0.5 * (l + r), 0.5 * (t + b)
        tick = min(6.0, arm * 0.55)
        tick_col = QColor(color)
        tick_col.setAlpha(155)
        painter.setPen(QPen(tick_col, 1.3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(mid_x, t - tick * 0.5), QPointF(mid_x, t + tick * 0.5))
        painter.drawLine(QPointF(mid_x, b - tick * 0.5), QPointF(mid_x, b + tick * 0.5))
        painter.drawLine(QPointF(l - tick * 0.5, mid_y), QPointF(l + tick * 0.5, mid_y))
        painter.drawLine(QPointF(r - tick * 0.5, mid_y), QPointF(r + tick * 0.5, mid_y))

    def _draw_skybox_pill(self, painter: QPainter, anchor_rect: QRectF, label: str) -> None:
        """Draw a compact translucent dark pill with sky-cyan accent at top-right of ``anchor_rect``."""

        font = QFont("Sans", 8, QFont.Weight.DemiBold)
        painter.setFont(font)
        fm = painter.fontMetrics()
        text_w = fm.horizontalAdvance(label)
        text_h = fm.height()
        pad_x, pad_y = 9.0, 4.0
        dot_gap = 12.0
        pill_w = text_w + pad_x * 2.0 + dot_gap
        pill_h = text_h + pad_y * 2.0
        px = min(float(self.width()) - pill_w - 14.0, anchor_rect.right() - pill_w)
        px = max(14.0, px)
        py = max(56.0, anchor_rect.top() - pill_h - 8.0)
        pill = QRectF(px, py, pill_w, pill_h)
        painter.setPen(QPen(QColor(110, 214, 255, 165), 1.1))
        painter.setBrush(QBrush(QColor(13, 22, 32, 215)))
        painter.drawRoundedRect(pill, 5.0, 5.0)
        # Luminous sky-blue indicator dot
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor("#74dcff")))
        painter.drawEllipse(QPointF(px + pad_x + 3.0, py + pill_h * 0.5), 3.1, 3.1)
        painter.setPen(QColor("#d9f4ff"))
        painter.drawText(
            QRectF(px + pad_x + dot_gap, py, text_w + 4.0, pill_h),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            label,
        )

    def _draw_skybox_overlay_2d(self, painter: QPainter, *, backend: SceneBackend | None = None) -> None:
        """Render a clean, modern architectural skybox boundary overlay (never opaque Hammer blocks)."""

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        sky_accent = QColor(116, 220, 255, 225)
        sky_outer = QColor(82, 186, 248, 130)
        sky_glass = QColor(78, 198, 255, 34)
        sky_hatch = QColor(126, 226, 255, 62)

        if backend is not None:
            sky_vols = [v for v in backend.inspection_volumes() if v.category == "skybox"]
            b = backend.surface.bounds
            play_area = max(1.0, b.width_hu * b.height_hu)
            if sky_vols:
                # Classify horizontal ceiling/floor slabs vs vertical perimeter wall brushes
                wall_vols = []
                cap_vols = []
                max_z = max(float(v.bounds_max[2]) for v in sky_vols)
                min_z = min(float(v.bounds_min[2]) for v in sky_vols)
                env_x0 = min(float(v.bounds_min[0]) for v in sky_vols)
                env_x1 = max(float(v.bounds_max[0]) for v in sky_vols)
                env_y0 = min(float(v.bounds_min[1]) for v in sky_vols)
                env_y1 = max(float(v.bounds_max[1]) for v in sky_vols)
                for vol in sky_vols:
                    vw = max(0.0, float(vol.bounds_max[0] - vol.bounds_min[0]))
                    vh = max(0.0, float(vol.bounds_max[1] - vol.bounds_min[1]))
                    if (vw * vh) >= 0.55 * play_area:
                        cap_vols.append(vol)
                    else:
                        wall_vols.append(vol)

                # Soft atmospheric outer halo around full skybox envelope
                env_tl = self.transform.world_to_screen(Point2D(env_x0, env_y1))
                env_br = self.transform.world_to_screen(Point2D(env_x1, env_y0))
                env_rect = QRectF(env_tl.x, env_tl.y, max(4.0, env_br.x - env_tl.x), max(4.0, env_br.y - env_tl.y))
                for expand, alpha in ((10.0, 18), (5.0, 32)):
                    painter.setPen(QPen(QColor(90, 204, 255, alpha), 3.0))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(env_rect.adjusted(-expand, -expand, expand, expand))

                # Overhead cap brushes: crisp perimeter frame only (keeps map interior crystal-clear)
                for vol in cap_vols:
                    tl = self.transform.world_to_screen(Point2D(vol.bounds_min[0], vol.bounds_max[1]))
                    br = self.transform.world_to_screen(Point2D(vol.bounds_max[0], vol.bounds_min[1]))
                    rect = QRectF(tl.x, tl.y, max(3.0, br.x - tl.x), max(3.0, br.y - tl.y))
                    painter.setPen(QPen(sky_outer, 1.2, Qt.PenStyle.DashLine))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(rect)

                # Perimeter wall skybox brushes: subtle frosted glass + micro-hatching
                for vol in wall_vols:
                    tl = self.transform.world_to_screen(Point2D(vol.bounds_min[0], vol.bounds_max[1]))
                    br = self.transform.world_to_screen(Point2D(vol.bounds_max[0], vol.bounds_min[1]))
                    rect = QRectF(tl.x, tl.y, max(4.0, br.x - tl.x), max(4.0, br.y - tl.y))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QBrush(sky_glass))
                    painter.drawRect(rect)
                    painter.setBrush(QBrush(sky_hatch, Qt.BrushStyle.BDiagPattern))
                    painter.drawRect(rect)
                    painter.setPen(QPen(sky_accent, 1.35))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(rect)

                self._draw_skybox_corner_brackets(painter, env_rect, QColor("#a6ecff"))
                ceil_str = f"{max_z:+,.0f}".replace(",", " ")
                floor_str = f"{min_z:+,.0f}".replace(",", " ")
                label = f"SKYBOX · {len(sky_vols)} brush{'es' if len(sky_vols) != 1 else ''} · Z {floor_str} … {ceil_str} HU"
                self._draw_skybox_pill(painter, env_rect, label)
                painter.restore()
                return

            # Fallback for VMF scenes without explicit toolsskybox brushes: playable bounds envelope
            left, top, right, bottom = self.transform.map_rect_screen()
            inner_rect = QRectF(left, top, right - left, bottom - top)
            ceil_str = f"{b.max_z:+,.0f}".replace(",", " ")
            label = f"SKYBOX (bounds) · Z up to {ceil_str} HU"
        else:
            state = self.controller.draft_state
            half_x = state.map_width_hu / 2.0
            half_y = state.map_height_hu / 2.0
            in_tl = self.transform.world_to_screen(Point2D(-half_x, half_y))
            in_br = self.transform.world_to_screen(Point2D(half_x, -half_y))
            inner_rect = QRectF(in_tl.x, in_tl.y, max(4.0, in_br.x - in_tl.x), max(4.0, in_br.y - in_tl.y))
            terrain = self.controller.terrain_result
            if terrain is not None:
                ceil_z = float(terrain.heightfield.values.max()) + HULL_CEILING_CLEARANCE_HU
                floor_z = float(terrain.heightfield.values.min()) - HULL_FLOOR_CLEARANCE_HU
            else:
                ceil_z = HULL_CEILING_CLEARANCE_HU
                floor_z = -HULL_FLOOR_CLEARANCE_HU
            ceil_str = f"{ceil_z:+,.0f}".replace(",", " ")
            floor_str = f"{floor_z:+,.0f}".replace(",", " ")
            label = f"SKYBOX · Ceiling {ceil_str} HU · Floor {floor_str} HU"

        # Procedural (or VMF fallback) hollow outer skybox wall band — keeps interior 100% unobstructed
        wall_px = max(7.0, HULL_THICKNESS_HU * self.transform.scale_px_per_hu)
        outer_rect = inner_rect.adjusted(-wall_px, -wall_px, wall_px, wall_px)

        # 1) Soft atmospheric outer halo
        for expand, alpha in ((11.0, 16), (5.5, 30)):
            painter.setPen(QPen(QColor(86, 202, 255, alpha), 3.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(outer_rect.adjusted(-expand, -expand, expand, expand))

        # 2) Frosted glass + fine diagonal hatching strictly in the hollow skybox wall band
        band_path = QPainterPath()
        band_path.setFillRule(Qt.FillRule.OddEvenFill)
        band_path.addRect(outer_rect)
        band_path.addRect(inner_rect)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(sky_glass))
        painter.drawPath(band_path)
        painter.setBrush(QBrush(sky_hatch, Qt.BrushStyle.BDiagPattern))
        painter.drawPath(band_path)

        # 3) Crisp inner playable seam + dashed outer hull rim
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(sky_outer, 1.1, Qt.PenStyle.DashLine))
        painter.drawRect(outer_rect)
        painter.setPen(QPen(sky_accent, 1.7))
        painter.drawRect(inner_rect)

        # 4) Precision CAD corner brackets & compact skybox pill
        self._draw_skybox_corner_brackets(painter, outer_rect, QColor("#b0eeff"))
        self._draw_skybox_pill(painter, outer_rect, label)
        painter.restore()

    def _preview_radius_for_selection(self, sel: Selection) -> float | None:
        """Return live preview flat-pad radius (HU) for ``sel`` or its symmetric partner during drag/scrub."""

        active_sel: Selection | None = None
        active_r: float | None = None
        if self._pad_resize is not None:
            active_sel = self._pad_resize.selection
            active_r = float(self._pad_resize.radius_hu)
        elif self._pad_radius_preview is not None:
            active_sel, active_r = self._pad_radius_preview
        if active_sel is None or active_r is None or sel.kind is not active_sel.kind:
            return None
        if sel == active_sel:
            return active_r
        if self.symmetry_mode is not SymmetryMode.OFF:
            partner_ids = self.controller._symmetric_partner_ids(active_sel, self.symmetry_mode)
            if sel.object_id in partner_ids:
                return active_r
        return None

    def _pad_double_rings_with_selection(
        self,
        *,
        include_non_layout_selected: bool = False,
    ) -> tuple[tuple[Point2D, float, float, QColor, Selection, bool], ...]:
        """Exact concentric pad rings ``(center, flat_r_hu, smooth_r_hu, color, sel, is_barracks)``."""

        state = self.controller.draft_state
        settings = state.terrain_settings
        from core.terrain_settings import LAYOUT_SHAPED_STYLES

        is_layout_style = settings.style in LAYOUT_SHAPED_STYLES
        if not is_layout_style and not include_non_layout_selected:
            return ()
        guides: list[tuple[Point2D, float, float, QColor, Selection, bool]] = []

        def _should_include(sel: Selection) -> bool:
            if is_layout_style:
                return True
            if sel == self.selection or sel == self._drag_selection:
                return True
            return self._preview_radius_for_selection(sel) is not None

        for faction_key, base, color in (
            ("BE", state.be_base, QColor("#4ea3ff")),
            ("NF", state.nf_base, QColor("#ff6767")),
        ):
            if base is None:
                continue
            sel = Selection.base(faction_key)
            if not _should_include(sel):
                continue
            preview_r = self._preview_radius_for_selection(sel)
            radii = pad_ring_radii_for_state(state, "BASE", faction_key, flat_radius_override_hu=preview_r)
            if radii is not None and radii.flat_radius_hu > 0.0:
                point = self._effective_node_point(sel, Point2D(base.x, base.y))
                guides.append((point, radii.flat_radius_hu, radii.smoothing_radius_hu, color, sel, False))

        for junction in state.junctions:
            sel = Selection.junction(junction.junction_id)
            if not _should_include(sel):
                continue
            preview_r = self._preview_radius_for_selection(sel)
            radii = pad_ring_radii_for_state(state, "JUNCTION", junction.junction_id, flat_radius_override_hu=preview_r)
            if radii is not None and radii.flat_radius_hu > 0.0:
                point = self._effective_node_point(sel, Point2D(junction.x, junction.y))
                guides.append((point, radii.flat_radius_hu, radii.smoothing_radius_hu, QColor("#b477e8"), sel, False))

        for resource in state.resources:
            sel = Selection.resource(resource.resource_id)
            if not _should_include(sel):
                continue
            preview_r = self._preview_radius_for_selection(sel)
            radii = pad_ring_radii_for_state(state, "RESOURCE", resource.resource_id, flat_radius_override_hu=preview_r)
            if radii is not None and radii.flat_radius_hu > 0.0:
                point = self._effective_node_point(sel, Point2D(resource.x, resource.y))
                color = QColor("#f2c14e") if resource.value_multiplier > 1.01 else QColor("#63d69a")
                guides.append((point, radii.flat_radius_hu, radii.smoothing_radius_hu, color, sel, False))

        if is_layout_style:
            from core.build_plots import resource_barracks_pads

            r_scale, out_scale = style_pad_reach_params(settings.style, isolated_auto=False)
            for resource, pad_center, pad_radius in resource_barracks_pads(state):
                sel = Selection.resource(resource.resource_id)
                eff_res = self._effective_node_point(sel, Point2D(resource.x, resource.y))
                shifted = Point2D(pad_center.x + (eff_res.x - resource.x), pad_center.y + (eff_res.y - resource.y))
                flat_r = float(pad_radius)
                smooth_r = harmonic_pad_smoothing_radius_hu(flat_r, reach_scale=r_scale, outward_scale=out_scale)
                guides.append((shifted, flat_r, smooth_r, QColor("#52b8d8"), sel, True))
        return tuple(guides)

    def _pad_footprints_with_selection(self) -> tuple[tuple[Point2D, float, QColor, Selection], ...]:
        """Exact 100% flat-pad footprints (HU) stamped by bases, junctions, and resources."""

        return tuple(
            (point, flat_r, color, sel)
            for point, flat_r, _smooth_r, color, sel, _is_b in self._pad_double_rings_with_selection()
        )

    def _pad_footprints(self) -> tuple[tuple[Point2D, float, QColor], ...]:
        """Exact 100% flat-pad footprints (HU) stamped by bases, junctions, and resources."""

        return tuple((point, radius, color) for point, radius, color, _sel in self._pad_footprints_with_selection())

    def _draw_pad_resize_handle(
        self,
        painter: QPainter,
        screen: ScreenPoint,
        flat_px: float,
        flat_r_hu: float,
        smooth_r_hu: float,
        *,
        resizing: bool,
    ) -> None:
        handle = QPointF(screen.x + flat_px, screen.y)
        if resizing:
            line_pen = QPen(QColor("#6cebd6"), 1.4, Qt.PenStyle.DashLine)
            painter.setPen(line_pen)
            painter.drawLine(QPointF(screen.x, screen.y), handle)
        painter.setBrush(QBrush(QColor("#a8fff0") if resizing else QColor("#6cebd6")))
        painter.setPen(QPen(QColor("#121820"), 1.8))
        painter.drawEllipse(handle, 6.5 if resizing else 6.0, 6.5 if resizing else 6.0)
        if resizing:
            label = (
                f"Flat {flat_r_hu:.0f} · Smooth {smooth_r_hu:.0f} HU"
                if smooth_r_hu > flat_r_hu + 1.0
                else f"Flat {flat_r_hu:.0f} HU"
            )
            painter.setFont(QFont("Sans", 8, QFont.Weight.DemiBold))
            metrics = painter.fontMetrics()
            tw = metrics.horizontalAdvance(label) + 12
            th = metrics.height() + 6
            box = QRectF(handle.x() + 10.0, handle.y() - th * 0.5, float(tw), float(th))
            painter.setBrush(QBrush(QColor(15, 22, 30, 225)))
            painter.setPen(QPen(QColor("#6cebd6"), 1.0))
            painter.drawRoundedRect(box, 4.0, 4.0)
            painter.setPen(QPen(QColor("#eef7ff"), 1.0))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, label)

    def _draw_pad_guides(self, painter: QPainter) -> None:
        show_all = self.overlay_flags.footprints or self.view_mode == VIEW_LAYOUT
        dragging_pad = self._drag_selection is not None and self._drag_selection.kind in (
            SelectionKind.BASE,
            SelectionKind.RESOURCE,
            SelectionKind.JUNCTION,
        )
        selected_pad = (
            self.current_tool is EditorTool.SELECT
            and self.selection is not None
            and self.selection.kind in (SelectionKind.BASE, SelectionKind.RESOURCE, SelectionKind.JUNCTION)
        )
        resizing_pad = (
            self._pad_resize is not None
            and self._pad_resize.selection.kind in (SelectionKind.BASE, SelectionKind.RESOURCE, SelectionKind.JUNCTION)
        )
        previewing_pad = (
            self._pad_radius_preview is not None
            and self._pad_radius_preview[0].kind in (SelectionKind.BASE, SelectionKind.RESOURCE, SelectionKind.JUNCTION)
        )
        active_base_tool = self.current_tool in (EditorTool.BE_BASE, EditorTool.NF_BASE)
        selected_starter = self.selection is not None and self.selection.kind is SelectionKind.STARTER_BUILDING
        if not (show_all or dragging_pad or selected_pad or resizing_pad or previewing_pad or active_base_tool or selected_starter):
            return
        scale = self.transform.scale_px_per_hu
        left, top, right, bottom = self.transform.map_rect_screen()
        map_rect = QRectF(left, top, right - left, bottom - top)
        painter.save()
        painter.setClipRect(map_rect)
        pending_handle: tuple[ScreenPoint, float, float, float, bool] | None = None
        for point, flat_r_hu, smooth_r_hu, base_color, sel, is_barracks in self._pad_double_rings_with_selection(
            include_non_layout_selected=True
        ):
            active = (
                sel == self.selection
                or sel == self._drag_selection
                or self._preview_radius_for_selection(sel) is not None
            )
            if not show_all and not active:
                continue
            flat_px = flat_r_hu * scale
            if flat_px < 4.0:
                continue
            screen = self.transform.world_to_screen(point)
            # 1) Outer dashed ring: real harmonic smoothing run-out (reach_scale) from core/terrain/geology.py
            if smooth_r_hu > flat_r_hu + 1.0:
                smooth_px = smooth_r_hu * scale
                if smooth_px >= 5.0:
                    outer_stroke = QColor(base_color)
                    if active:
                        outer_stroke.setAlpha(155)
                        outer_w = 1.4
                    elif self.view_mode in (VIEW_TERRAIN, VIEW_TOPO):
                        outer_stroke.setAlpha(60)
                        outer_w = 1.0
                    else:
                        outer_stroke.setAlpha(92)
                        outer_w = 1.1
                    outer_pen = QPen(outer_stroke, outer_w, Qt.PenStyle.DashLine)
                    outer_pen.setDashPattern([6.0, 5.0])
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(outer_pen)
                    painter.drawEllipse(QPointF(screen.x, screen.y), smooth_px, smooth_px)

            # 2) Inner solid ring: 100% flat buildable core pad
            fill = QColor(base_color)
            if active:
                fill.setAlpha(30)
            elif self.view_mode in (VIEW_TERRAIN, VIEW_TOPO):
                fill.setAlpha(10)
            else:
                fill.setAlpha(20)
            stroke = QColor("#ffffff") if (active and not is_barracks and sel == self.selection) else QColor(base_color)
            if active:
                stroke.setAlpha(215 if sel == self.selection else 185)
                pen_w = 2.0 if not is_barracks else 1.4
            elif self.view_mode in (VIEW_TERRAIN, VIEW_TOPO):
                stroke.setAlpha(98)
                pen_w = 1.15
            else:
                stroke.setAlpha(155)
                pen_w = 1.35
            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(stroke, pen_w, Qt.PenStyle.SolidLine))
            painter.drawEllipse(QPointF(screen.x, screen.y), flat_px, flat_px)

            if not is_barracks and self.current_tool is EditorTool.SELECT and sel == self.selection:
                is_resizing = self._pad_resize is not None and self._pad_resize.selection == sel
                pending_handle = (screen, flat_px, flat_r_hu, smooth_r_hu, is_resizing)

        if pending_handle is not None:
            sc_h, fpx, fr, sr, is_res = pending_handle
            self._draw_pad_resize_handle(painter, sc_h, fpx, fr, sr, resizing=is_res)

        # Resolved starter building footprints inside base pads (honors AP 10d StarterBuildingOverride).
        show_starter_footprints = (
            show_all
            or self.current_tool in (EditorTool.BE_BASE, EditorTool.NF_BASE)
            or selected_pad
            or dragging_pad
            or (self.selection is not None and self.selection.kind is SelectionKind.STARTER_BUILDING)
        )
        if show_starter_footprints:
            state = self.controller.draft_state
            base_drag_deltas: dict[Faction, tuple[float, float]] = {}
            for fac, base in ((Faction.BE, state.be_base), (Faction.NF, state.nf_base)):
                if base is None:
                    continue
                eff = self._effective_node_point(Selection.base(fac.value), Point2D(base.x, base.y))
                base_drag_deltas[fac] = (eff.x - float(base.x), eff.y - float(base.y))
            for plan in resolve_starter_building_plans_2d(state):
                w_px = plan.length_hu * scale
                h_px = plan.width_hu * scale
                if max(w_px, h_px) < 6.0:
                    continue
                dx, dy = (0.0, 0.0) if plan.has_explicit_xy else base_drag_deltas.get(plan.faction, (0.0, 0.0))
                cx = plan.x + dx
                cy = plan.y + dy
                hl = plan.length_hu * 0.5
                hw = plan.width_hu * 0.5
                rad = math.radians(plan.yaw_degrees)
                cos_y, sin_y = math.cos(rad), math.sin(rad)
                poly_pts = []
                for lx, ly in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)):
                    wx = cx + lx * cos_y - ly * sin_y
                    wy = cy + lx * sin_y + ly * cos_y
                    sc = self.transform.world_to_screen(Point2D(wx, wy))
                    poly_pts.append(QPointF(sc.x, sc.y))
                base_color = QColor("#4ea3ff") if plan.faction is Faction.BE else QColor("#ff6767")
                fill = QColor(base_color)
                fill.setAlpha(58 if plan.is_overridden else 46)
                painter.setBrush(QBrush(fill))
                painter.setPen(QPen(QColor(235, 242, 248, 190), 1.15))
                painter.drawPolygon(QPolygonF(poly_pts))
                if min(w_px, h_px) >= 14.0 or max(w_px, h_px) >= 20.0:
                    center_sc = self.transform.world_to_screen(Point2D(cx, cy))
                    tag = STARTER_BUILDING_SHORT_TAGS.get(plan.kind, plan.kind.value[:3].upper())
                    painter.setFont(QFont("Sans", 7))
                    painter.drawText(
                        QRectF(center_sc.x - 18.0, center_sc.y - 9.0, 36.0, 18.0),
                        Qt.AlignmentFlag.AlignCenter,
                        tag,
                    )
        if self.overlay_flags.footprints:
            state = self.controller.draft_state
            for resource in state.resources:
                ref_px = 240.0 * scale
                if ref_px < 5.0:
                    continue
                pt = self.transform.world_to_screen(
                    self._effective_node_point(Selection.resource(resource.resource_id), Point2D(resource.x, resource.y))
                )
                painter.setBrush(QBrush(QColor(99, 214, 154, 42)))
                painter.setPen(QPen(QColor(215, 245, 228, 150), 1.0))
                painter.drawRect(QRectF(pt.x - ref_px / 2.0, pt.y - ref_px / 2.0, ref_px, ref_px))
        painter.restore()

    def _draw_build_plots(self, painter: QPainter) -> None:
        selected_plot = self.selection is not None and self.selection.kind is SelectionKind.BUILD_PLOT
        resizing_plot = self._pad_resize is not None and self._pad_resize.selection.kind is SelectionKind.BUILD_PLOT
        previewing_plot = (
            self._pad_radius_preview is not None and self._pad_radius_preview[0].kind is SelectionKind.BUILD_PLOT
        )
        if not (
            self.overlay_flags.footprints
            or self.current_tool is EditorTool.BUILD_PLOT
            or self.view_mode == VIEW_LAYOUT
            or selected_plot
            or resizing_plot
            or previewing_plot
        ):
            return
        scale = self.transform.scale_px_per_hu
        left, top, right, bottom = self.transform.map_rect_screen()
        map_rect = QRectF(left, top, right - left, bottom - top)
        state = self.controller.draft_state
        for plot in state.build_plots:
            sel = Selection.build_plot(plot.plot_id)
            center = self._effective_node_point(sel, Point2D(plot.x, plot.y))
            preview_r = self._preview_radius_for_selection(sel)
            radii = pad_ring_radii_for_state(state, "BUILD_PLOT", plot.plot_id, flat_radius_override_hu=preview_r)
            radius_hu = radii.flat_radius_hu if radii is not None else float(preview_r or plot.radius_hu)
            smooth_r_hu = radii.smoothing_radius_hu if radii is not None else radius_hu
            radius_px = max(8.0, radius_hu * scale)
            screen = self.transform.world_to_screen(center)
            base_color = (
                QColor("#4ea3ff") if plot.faction is Faction.BE
                else QColor("#ff6767") if plot.faction is Faction.NF
                else QColor("#5ec7f5")
            )
            selected = self.selection == sel
            active = selected or preview_r is not None
            fill = QColor(base_color)
            fill.setAlpha(44 if active else (14 if self.view_mode in (VIEW_TERRAIN, VIEW_TOPO) else 24))
            stroke = QColor("#ffffff") if selected else QColor(base_color)
            if not selected:
                stroke.setAlpha(135 if self.view_mode in (VIEW_TERRAIN, VIEW_TOPO) else 185)
            painter.save()
            painter.setClipRect(map_rect)
            # Outer dashed harmonic smoothing run-out ring (reach_scale)
            if smooth_r_hu > radius_hu + 1.0:
                smooth_px = smooth_r_hu * scale
                if smooth_px >= 5.0:
                    outer_stroke = QColor(base_color)
                    outer_stroke.setAlpha(155 if active else (65 if self.view_mode in (VIEW_TERRAIN, VIEW_TOPO) else 100))
                    outer_pen = QPen(outer_stroke, 1.4 if active else 1.1, Qt.PenStyle.DashLine)
                    outer_pen.setDashPattern([6.0, 5.0])
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(outer_pen)
                    painter.drawEllipse(QPointF(screen.x, screen.y), smooth_px, smooth_px)
            # Inner solid 100% flat build-pad ring
            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(stroke, 2.0 if active else 1.35, Qt.PenStyle.SolidLine))
            painter.drawEllipse(QPointF(screen.x, screen.y), radius_px, radius_px)
            painter.restore()
            # Center marker + label
            painter.setBrush(QBrush(base_color))
            painter.setPen(QPen(QColor("#121820"), 1.5))
            painter.drawRect(QRectF(screen.x - 4.5, screen.y - 4.5, 9.0, 9.0))
            painter.setFont(QFont("Sans", 8))
            plot_txt = f"{plot.plot_id} ({radius_hu:.0f})"
            if self.view_mode == VIEW_TOPO:
                painter.setPen(QPen(QColor(14, 18, 22, 220), 1))
                for dx, dy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)):
                    painter.drawText(QPointF(screen.x + 8 + dx, screen.y - 6 + dy), plot_txt)
            painter.setPen(QPen(QColor("#e6f2fa"), 1))
            painter.drawText(QPointF(screen.x + 8, screen.y - 6), plot_txt)
            # Interactive resize handle on the east rim when selected
            if selected and self.current_tool is EditorTool.SELECT:
                is_resizing = self._pad_resize is not None and self._pad_resize.selection == sel
                self._draw_pad_resize_handle(painter, screen, radius_px, radius_hu, smooth_r_hu, resizing=is_resizing)

    def _draw_structures(self, painter: QPainter) -> None:
        draw_map_editor_mprefabs_2d(self, painter)
        state = self.controller.draft_state
        if state.convex_brushes:
            sel_b_ids = frozenset(
                s.object_id
                for s in ((self.selection,) if self.selection is not None else ()) + tuple(self._multi_selection)
                if s.kind is SelectionKind.CONVEX_BRUSH
            )
            draw_convex_brushes_2d(
                painter,
                self.transform,
                state.convex_brushes,
                selected_ids=sel_b_ids,
                hide_clip_volumes=bool(self.overlay_flags.hide_clip_volumes),
            )
        ghosts = ()
        if self.current_tool is EditorTool.STRUCTURE and self._hover_world is not None:
            snapped = self._snap_world(self._hover_world)
            primary = create_structure(
                "__preview__",
                self.tool_options_bar.structure_kind,
                snapped.x,
                snapped.y,
                yaw_degrees=self.tool_options_bar.structure_yaw_degrees,
                length_hu=self.tool_options_bar.structure_length_hu,
                width_hu=self.tool_options_bar.structure_width_hu,
                height_hu=self.tool_options_bar.structure_height_hu,
            )
            ghosts = mirror_structures(primary, self.symmetry_mode)
        if not state.structures and not ghosts:
            return
        selected_ids = {
            s.object_id
            for s in ((self.selection,) if self.selection is not None else ()) + tuple(self._multi_selection)
            if s.kind is SelectionKind.STRUCTURE
        }
        hovered_id = (
            self._hover_selection.object_id
            if self._hover_selection is not None and self._hover_selection.kind is SelectionKind.STRUCTURE
            else None
        )
        draw_structures_2d(
            painter,
            state.structures,
            lambda x, y: QPointF(*((sc := self.transform.world_to_screen(Point2D(x, y))).x, sc.y)),
            selected_ids=selected_ids,
            hovered_id=hovered_id,
            ghost_structures=ghosts,
        )

    @staticmethod
    def _draw_world_pill_badge(painter: QPainter, center: QPointF, text: str, accent: QColor) -> None:
        """Draw a compact pill label centered at ``center`` with an accent border."""

        painter.save()
        font = QFont("Sans", 8)
        font.setBold(True)
        painter.setFont(font)
        metrics = painter.fontMetrics()
        w = float(metrics.horizontalAdvance(text)) + 14.0
        h = float(metrics.height()) + 6.0
        box = QRectF(center.x() - w * 0.5, center.y() - h * 0.5, w, h)
        border = QColor(accent)
        border.setAlpha(210)
        painter.setPen(QPen(border, 1.2))
        painter.setBrush(QColor(18, 22, 26, 205))
        painter.drawRoundedRect(box, 4.0, 4.0)
        painter.setPen(QColor("#eef3f7"))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _draw_map_zones(self, painter: QPainter) -> None:
        show_zones, _ = walkability_overlay_options(
            self.overlay_flags.walkability,
            self.current_tool,
            self.tool_options_bar.walkability_brush_mode,
            is_vmf_mode=False,
        )
        selected_ids = frozenset(
            s.object_id for s in self.active_selections if s.kind is SelectionKind.MAP_ZONE
        )
        show_existing = bool(show_zones or selected_ids or self.current_tool is EditorTool.DELETE)
        draft_box = (
            (self._map_zone_box_start, self._map_zone_box_current or self._hover_world)
            if (self._map_zone_box_start is not None and (self._map_zone_box_current or self._hover_world) is not None)
            else None
        )
        zones = self.controller.draft_state.map_zones
        if not ((show_existing and zones) or draft_box is not None or self._map_zone_points):
            return
        draw_map_zones_2d(
            painter,
            self.transform,
            zones,
            selected_ids=selected_ids,
            label_font=self._prop_label_font,
            show_existing=show_existing,
            draft_points=self._map_zone_points,
            draft_box=draft_box,
            hover=self._hover_world,
            active_kind=self.tool_options_bar.walkability_zone_kind,
            active_team=self.tool_options_bar.walkability_zone_team,
            active_damage=self.tool_options_bar.walkability_zone_damage,
            symmetry_mode=self.symmetry_mode,
        )

    def _draw_prop_zones(self, painter: QPainter) -> None:
        zones = self.controller.draft_state.prop_zones
        if not zones:
            return
        if not self.overlay_flags.props and self.current_tool not in (EditorTool.PROP, EditorTool.DELETE):
            return
        is_terrain_view = self.view_mode == VIEW_TERRAIN
        editing_zones = (
            self.current_tool is EditorTool.PROP
            and self.tool_options_bar.prop_tool_mode is PropToolMode.ZONE
        ) or self.current_tool is EditorTool.DELETE
        painter.save()
        for zone in zones:
            if len(zone.points) < 3:
                continue
            qpoly = QPolygonF([QPointF(s.x, s.y) for s in (self.transform.world_to_screen(p) for p in zone.points)])
            zone_sel = Selection.prop_zone(zone.zone_id)
            selected = self.selection == zone_sel or zone_sel in self._multi_selection
            hovered = self._hover_selection == zone_sel
            col = QColor(prop_zone_hex(zone.kind))
            is_exclusion = zone.kind == PropZoneKind.EXCLUSION
            if is_terrain_view:
                # Keep the 'Terrain' view ground pixels/materials completely clean: outline only for
                # unselected exclusion zones and unselected zones when not actively editing zones.
                if selected:
                    fc = QColor(col)
                    fc.setAlpha(30)
                    painter.setBrush(QBrush(fc))
                elif editing_zones and not is_exclusion:
                    fc = QColor(col)
                    fc.setAlpha(14)
                    painter.setBrush(QBrush(fc))
                else:
                    painter.setBrush(Qt.BrushStyle.NoBrush)
            else:
                fc = QColor(col)
                fc.setAlpha(56 if selected else (28 if not is_exclusion else 20))
                painter.setBrush(QBrush(fc))
            pc = QColor("#ffffff" if selected else col)
            pc.setAlpha(235 if selected else (200 if (editing_zones or hovered or not is_terrain_view) else 140))
            pen_w = 2.2 if selected else (1.6 if (editing_zones or hovered or not is_terrain_view) else 1.25)
            painter.setPen(QPen(pc, pen_w, Qt.PenStyle.SolidLine if selected else Qt.PenStyle.DashLine))
            painter.drawPolygon(qpoly)
            if not is_terrain_view or selected or hovered or editing_zones:
                cx = sum(p.x for p in zone.points) / len(zone.points)
                cy = sum(p.y for p in zone.points) / len(zone.points)
                sc = self.transform.world_to_screen(Point2D(cx, cy))
                label = (
                    f"{zone.kind.value.upper()} {zone.density:.1f}x"
                    if not is_exclusion
                    else "CLEARING"
                )
                self._draw_world_pill_badge(painter, QPointF(sc.x, sc.y), label, col)
        painter.restore()

    def _draw_props(self, painter: QPainter) -> None:
        if not self.overlay_flags.props:
            return
        state = self.controller.draft_state
        world_size = (state.map_width_hu, state.map_height_hu)
        if self.controller.terrain_result is None:
            self._held_props = ()
            self._held_props_world_size = None
        holding_appearance_frame = (
            self.view_mode == VIEW_TERRAIN
            and self._appearance_pending
            and self._held_appearance_pixmap is not None
            and not self._held_appearance_pixmap.isNull()
            and self._held_appearance_world_size == world_size
            and not self.showing_game_look
            and self._sculpt_preview_image is None
        )
        if (
            (self.controller.terrain_views_pending and not self.controller.has_cached_base_props())
            or holding_appearance_frame
        ):
            if self._held_props and self._held_props_world_size == world_size:
                props = self._held_props
            else:
                props = self.controller.props_for_edit(allow_compute=False)
        else:
            props = self.controller.props_for_edit(allow_compute=True)
            if self.controller.terrain_result is not None:
                self._held_props = props
                self._held_props_world_size = world_size
        if not props:
            return
        scale = self.transform.scale_px_per_hu
        ox = self.transform.viewport_width_px * 0.5 + self.transform.pan_x_px
        oy = self.transform.viewport_height_px * 0.5 + self.transform.pan_y_px
        width = float(self.width())
        height = float(self.height())
        manual_ids = {prop.prop_id for prop in self.controller.draft_state.manual_props}
        selected_prop_id = (
            self.selection.object_id
            if self.selection is not None and self.selection.kind is SelectionKind.PROP
            else None
        )
        drag_prop_id = (
            self._drag_selection.object_id
            if (
                self._drag_selection is not None
                and self._drag_selection.kind is SelectionKind.PROP
                and self._drag_current_world is not None
                and self._drag_start_world is not None
            )
            else None
        )
        drag_dx = (
            self._drag_current_world.x - self._drag_start_world.x
            if drag_prop_id is not None and self._drag_current_world is not None and self._drag_start_world is not None
            else 0.0
        )
        drag_dy = (
            self._drag_current_world.y - self._drag_start_world.y
            if drag_prop_id is not None and self._drag_current_world is not None and self._drag_start_world is not None
            else 0.0
        )

        # Group compact generated props by brush category so Qt changes pen/brush only 3 times total.
        compact_buckets: tuple[list[tuple[float, float, float]], ...] = ([], [], [])
        detailed: list[tuple[object, float, float, float, float, int, bool]] = []
        for prop in props:
            pid = prop.prop_id
            wx = prop.x + drag_dx if pid == drag_prop_id else prop.x
            wy = prop.y + drag_dy if pid == drag_prop_id else prop.y
            sx = ox + wx * scale
            sy = oy - wy * scale
            kind_id = prop.kind_id
            radius_hu = _PROP_RADIUS.get(kind_id, 140.0)
            full_r_px = radius_hu * scale
            selected = pid == selected_prop_id
            compact = not selected and pid not in manual_ids
            r_px = max(2.5, full_r_px * 0.58) if compact else max(5.5, full_r_px * 0.68)
            cull_r = max(r_px, full_r_px) if selected else r_px
            if not (-cull_r <= sx <= width + cull_r and -cull_r <= sy <= height + cull_r):
                continue
            category = 0 if "rock" in kind_id else 1 if "tree" in kind_id else 2
            if compact:
                compact_buckets[category].append((sx, sy, r_px))
            else:
                detailed.append((prop, sx, sy, r_px, full_r_px, category, selected))

        left, top, right, bottom = self.transform.map_rect_screen()
        map_rect = QRectF(left, top, right - left, bottom - top)
        painter.save()
        painter.setClipRect(map_rect)
        if self.view_mode == VIEW_TOPO:
            painter.setOpacity(0.42)
        painter.setPen(self._prop_pen_compact)
        for category, items in enumerate(compact_buckets):
            if not items:
                continue
            painter.setBrush(self._prop_brushes_compact[category])
            for sx, sy, r_px in items:
                painter.drawEllipse(QPointF(sx, sy), r_px, r_px)
        painter.restore()

        for prop, sx, sy, r_px, full_r_px, category, selected in detailed:
            center = QPointF(sx, sy)
            if selected and full_r_px > r_px + 1.5:
                # Show exact full collision/footprint hull ring when selected.
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(self._prop_pen_footprint)
                painter.drawEllipse(center, full_r_px, full_r_px)
            painter.setBrush(
                self._prop_brushes_selected[category] if selected else self._prop_brushes_manual[category]
            )
            painter.setPen(self._prop_pen_selected if selected else self._prop_pen_manual)
            painter.drawEllipse(center, r_px, r_px)
            # Facing arrow showing Source yaw (0° = +X east, 90° = +Y north -> screen -Y)
            rad = math.radians(prop.yaw_degrees)
            arrow_len = max(11.0, r_px * 1.35)
            tip = QPointF(sx + math.cos(rad) * arrow_len, sy - math.sin(rad) * arrow_len)
            painter.setPen(self._prop_arrow_pen_selected if selected else self._prop_arrow_pen_manual)
            painter.drawLine(center, tip)
            if selected:
                painter.setFont(self._prop_label_font)
                painter.setPen(self._prop_label_pen)
                label_r = max(r_px, full_r_px)
                painter.drawText(QPointF(sx + label_r + 6, sy + 4), f"{prop.yaw_degrees:.0f}°")

    def _draw_routes(self, painter: QPainter) -> None:
        for route in self.controller.draft_state.routes:
            points = self._effective_route_points(route.route_id, route.points)
            if len(points) < 2:
                continue
            color = self._route_color(route.route_type)
            bending = self._bend is not None and self._bend.hit.route.route_id == route.route_id
            curving_handle = self._waypoint_drag is not None and self._waypoint_drag.route.route_id == route.route_id
            if (bending or curving_handle) and points != route.points:
                painter.setPen(QPen(QColor("#a4b9bf"), 2, Qt.PenStyle.DashLine))
                self._draw_polyline(painter, route.points)
                color = QColor(_ROUTE_ACCENT)
            selected = bending or self.selection == Selection.route(route.route_id)
            effective_width_hu = (
                self._route_width_preview[1]
                if self._route_width_preview is not None and self._route_width_preview[0] == route.route_id
                else float(route.width_hu)
            )
            if selected:
                corridor_px = max(6.0, effective_width_hu * self.transform.scale_px_per_hu)
                corridor_color = QColor(108, 235, 214, 42) if route.route_type is RouteType.MAIN else QColor(242, 206, 114, 38)
                painter.setPen(
                    QPen(corridor_color, corridor_px, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                )
                self._draw_polyline(painter, points)
            width = max(2.0, min(28.0, effective_width_hu * self.transform.scale_px_per_hu))
            if self.view_mode in (VIEW_TERRAIN, VIEW_TOPO):
                line = 4.0 if route.route_type is RouteType.MAIN else 3.0
                casing = QColor("#ffffff") if selected else QColor(10, 14, 18, 180)
                painter.setPen(QPen(casing, line + 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                self._draw_polyline(painter, points)
                painter.setPen(QPen(color, line, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                self._draw_polyline(painter, points)
            else:
                if selected:
                    painter.setPen(QPen(QColor("#ffffff"), width + 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                    self._draw_polyline(painter, points)
                painter.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                self._draw_polyline(painter, points)
            if self._route_width_preview is not None and self._route_width_preview[0] == route.route_id:
                mid_pt = points[len(points) // 2]
                sc_mid = self.transform.world_to_screen(mid_pt)
                badge_text = f"Width: {effective_width_hu:.0f} HU"
                fm = painter.fontMetrics()
                bw = fm.horizontalAdvance(badge_text) + 16.0
                box = QRectF(sc_mid.x - bw * 0.5, sc_mid.y - 30.0, bw, 22.0)
                painter.setPen(QPen(QColor(_ROUTE_ACCENT), 1.2))
                painter.setBrush(QColor(21, 27, 33, 235))
                painter.drawRoundedRect(box, 6.0, 6.0)
                painter.setPen(QColor("#f1f5f8"))
                painter.drawText(box, Qt.AlignmentFlag.AlignCenter, badge_text)

        # Draw bend influence span preview in CURVE_ROUTE (hover or active bend) and active SELECT line-bend.
        bend_source = (
            (self._bend.hit.route, self._bend.hit.segment, self._bend.hit.point, self._bend.radius_hu, self._bend.target)
            if self._bend is not None
            else (
                (
                    self._bend_hover.route,
                    self._bend_hover.segment,
                    self._bend_hover.point,
                    self._effective_bend_radius_hu(),
                    self._bend_hover.point,
                )
                if self.current_tool is EditorTool.CURVE_ROUTE and self._bend_hover is not None
                else None
            )
        )
        if bend_source is not None:
            b_route, b_seg, b_grab, b_radius, b_target = bend_source
            if self._bend is None:
                span_pts = bend_influence_span(b_route.points, b_seg, b_grab, b_radius)
                if len(span_pts) >= 2:
                    painter.setPen(
                        QPen(QColor(108, 235, 214, 200), 6.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                    )
                    self._draw_polyline(painter, span_pts)
            sc_center = self.transform.world_to_screen(b_target)
            r_px = max(14.0, b_radius * self.transform.scale_px_per_hu)
            painter.setBrush(QBrush(QColor(108, 235, 214, 18)))
            painter.setPen(QPen(QColor(108, 235, 214, 140), 1.4, Qt.PenStyle.DashLine))
            painter.drawEllipse(QPointF(sc_center.x, sc_center.y), r_px, r_px)
            painter.setBrush(QBrush(QColor(_ROUTE_ACCENT)))
            painter.setPen(QPen(QColor("#121820"), 1.8))
            painter.drawEllipse(QPointF(sc_center.x, sc_center.y), 5.0, 5.0)

    def _draw_route_waypoints(self, painter: QPainter) -> None:
        """Draw sparse spline control handles and '+' midpoint insert handles for a selected route."""

        if (
            self.current_tool is not EditorTool.SELECT
            or self.selection is None
            or self.selection.kind is not SelectionKind.ROUTE
            or self._bend is not None
        ):
            return
        try:
            route = self.controller.route(self.selection.object_id)
        except StopIteration:
            return
        controls = self._effective_control_points(route)
        if len(controls) < 2:
            return

        # Draw subtle '+' insert handles on spans with enough screen length (hidden while dragging).
        if self._waypoint_drag is None:
            for insert_idx, mid_pt in span_midpoints(controls):
                a_sc = self.transform.world_to_screen(controls[insert_idx - 1])
                b_sc = self.transform.world_to_screen(controls[insert_idx])
                if math.hypot(b_sc.x - a_sc.x, b_sc.y - a_sc.y) < 44.0:
                    continue
                sc = self.transform.world_to_screen(mid_pt)
                hovered = self._hover_midpoint_index == insert_idx
                radius = 6.5 if hovered else 5.0
                painter.setPen(QPen(QColor("#6cebd6") if hovered else QColor(210, 224, 232, 185), 1.6))
                painter.setBrush(QBrush(QColor(22, 34, 42, 235 if hovered else 190)))
                painter.drawEllipse(QPointF(sc.x, sc.y), radius, radius)
                cross = 3.0 if hovered else 2.5
                painter.setPen(QPen(QColor("#6cebd6") if hovered else QColor("#e3edf2"), 1.6))
                painter.drawLine(QPointF(sc.x - cross, sc.y), QPointF(sc.x + cross, sc.y))
                painter.drawLine(QPointF(sc.x, sc.y - cross), QPointF(sc.x, sc.y + cross))

        for idx in self._editable_control_indices(route, controls):
            sc = self.transform.world_to_screen(controls[idx])
            dragging = self._waypoint_drag is not None and self._waypoint_drag.index == idx
            hovered = self._hover_control_index == idx and self._waypoint_drag is None
            active = dragging or hovered
            is_free_end = (idx == 0 and route.start_endpoint is None) or (
                idx == len(controls) - 1 and route.end_endpoint is None
            )
            radius = 7.5 if active else (6.5 if is_free_end else 5.5)
            if is_free_end:
                painter.setPen(QPen(QColor("#6cebd6") if active else QColor("#f0a04b"), 2.4))
                painter.setBrush(QBrush(QColor("#1a242c")))
            else:
                painter.setPen(QPen(QColor("#121820"), 2.0))
                painter.setBrush(QBrush(QColor("#6cebd6") if active else QColor("#ffffff")))
            painter.drawEllipse(QPointF(sc.x, sc.y), radius, radius)

    @staticmethod
    def _route_color(route_type: RouteType) -> QColor:
        return QColor("#f0a04b") if route_type is RouteType.MAIN else QColor("#d5c15f")

    def _draw_polyline(self, painter: QPainter, points: tuple[Point2D, ...] | list[Point2D]) -> None:
        screen = [self.transform.world_to_screen(point) for point in points]
        painter.drawPolyline(QPolygonF([QPointF(point.x, point.y) for point in screen]))

    def _draw_nodes(self, painter: QPainter) -> None:
        state = self.controller.draft_state
        if state.be_base is not None:
            self._draw_base(painter, state.be_base.faction, state.be_base.x, state.be_base.y, state.be_base.base_height)
        if state.nf_base is not None:
            self._draw_base(painter, state.nf_base.faction, state.nf_base.x, state.nf_base.y, state.nf_base.base_height)
        for resource in state.resources:
            is_high_value = float(resource.value_multiplier) > 1.01
            node_color = QColor("#f2c14e") if is_high_value else QColor("#63d69a")
            pct = round((float(resource.value_multiplier) - 1.0) * 100.0)
            label = f"{resource.resource_id} (+{pct}%)" if is_high_value else resource.resource_id
            if abs(float(resource.base_height)) >= 1.0:
                label = f"{label} [{float(resource.base_height):+.0f}]"
            self._draw_circle_node(
                painter,
                Selection.resource(resource.resource_id),
                Point2D(resource.x, resource.y),
                node_color,
                label,
            )
        for junction in state.junctions:
            point = self._effective_node_point(Selection.junction(junction.junction_id), Point2D(junction.x, junction.y))
            screen = self.transform.world_to_screen(point)
            selected = self.selection == Selection.junction(junction.junction_id)
            connected = self._junction_is_connected(junction.junction_id)
            radius = 6.0 if connected else 4.0
            painter.setPen(QPen(QColor("#ffffff") if selected else (QColor("#e0c6ff") if connected else QColor("#788892")), 2))
            painter.setBrush(QBrush(QColor("#b477e8") if connected else QColor("#202a31")))
            painter.drawEllipse(QPointF(screen.x, screen.y), radius, radius)
            if abs(float(junction.base_height)) >= 1.0:
                painter.setPen(QColor("#e9d8ff"))
                painter.drawText(QPointF(screen.x + 8.0, screen.y - 6.0), f"{float(junction.base_height):+.0f}")

    def _junction_is_connected(self, junction_id: str) -> bool:
        reference = RouteEndpoint.junction(junction_id)
        return any(
            route.start_endpoint == reference or route.end_endpoint == reference
            for route in self.controller.draft_state.routes
        )

    def _draw_base(self, painter: QPainter, faction: Faction, x: float, y: float, base_height: float = 0.0) -> None:
        selection = Selection.base(faction.value)
        world_pt = self._effective_node_point(selection, Point2D(x, y))
        screen = self.transform.world_to_screen(world_pt)
        color = QColor("#4ea3ff") if faction is Faction.BE else QColor("#ff6767")
        selected = self.selection == selection
        painter.setPen(QPen(QColor("#ffffff") if selected else QColor("#121820"), 2.5))
        painter.setBrush(QBrush(color))
        painter.drawPolygon(
            QPolygonF([
                QPointF(screen.x, screen.y - 13),
                QPointF(screen.x + 13, screen.y),
                QPointF(screen.x, screen.y + 13),
                QPointF(screen.x - 13, screen.y),
            ])
        )
        label = faction.value
        if self.view_mode == VIEW_TOPO and self.controller.terrain_result is not None:
            z_hu = self.controller.terrain_result.heightfield.sample_world(world_pt.x, world_pt.y)
            label = f"{faction.value} · {z_hu:.0f} HU"
        elif abs(float(base_height)) >= 1.0:
            label = f"{faction.value} [{float(base_height):+.0f}]"
        painter.setFont(QFont("Sans", 9, QFont.Weight.Bold))
        pos = QPointF(screen.x + 16, screen.y + 4)
        if self.view_mode == VIEW_TOPO:
            painter.setPen(QPen(QColor(14, 18, 22, 225), 1))
            for dx, dy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)):
                painter.drawText(QPointF(pos.x() + dx, pos.y() + dy), label)
        painter.setPen(QPen(QColor("#f1f4f6"), 1))
        painter.drawText(pos, label)

    def _draw_circle_node(
        self,
        painter: QPainter,
        selection: Selection,
        point: Point2D,
        color: QColor,
        label: str,
    ) -> None:
        world_pt = self._effective_node_point(selection, point)
        screen = self.transform.world_to_screen(world_pt)
        selected = self.selection == selection
        painter.setPen(QPen(QColor("#ffffff") if selected else QColor("#102018"), 2.0))
        painter.setBrush(QBrush(color))
        painter.drawEllipse(QPointF(screen.x, screen.y), 9, 9)
        text = label
        if self.view_mode == VIEW_TOPO and self.controller.terrain_result is not None:
            z_hu = self.controller.terrain_result.heightfield.sample_world(world_pt.x, world_pt.y)
            text = f"{label} · {z_hu:.0f} HU"
        painter.setFont(QFont("Sans", 8))
        pos = QPointF(screen.x + 12, screen.y + 4)
        if self.view_mode == VIEW_TOPO:
            painter.setPen(QPen(QColor(14, 18, 22, 220), 1))
            for dx, dy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)):
                painter.drawText(QPointF(pos.x() + dx, pos.y() + dy), text)
        painter.setPen(QPen(QColor("#e8f6ee") if self.view_mode == VIEW_TOPO else QColor("#d7efe2"), 1))
        painter.drawText(pos, text)

    def _draw_route_draft(self, painter: QPainter) -> None:
        if self._stroke is not None and self._stroke.preview:
            points = (*self._route_points[:-1], *self._stroke.preview)
        elif self._route_preview_world is not None and self._route_points:
            points = (*self._route_points, self._route_preview_world)
        else:
            points = tuple(self._route_points)
        if len(points) < 2:
            return
        if self._is_vmf_mode():
            width = float(self.tool_options_bar.vmf_options_strip.route_width_hu)
        else:
            width = self.controller.draft_state.terrain_settings.route_width_for_type(self._drawing_route_type())
        width_px = max(3.0, width * self.transform.scale_px_per_hu)
        color = self._route_color(self._drawing_route_type())
        band = QColor(color)
        band.setAlpha(115)
        painter.setPen(QPen(band, width_px, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        self._draw_polyline(painter, points)
        painter.setPen(QPen(QColor("#e9f4f3"), 2, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
        self._draw_polyline(painter, points)
        if self.symmetry_mode is not SymmetryMode.OFF:
            mirrored = tuple(symmetric_point(p, self.symmetry_mode) or p for p in points)
            ghost_band = QColor("#7dd3fc")
            ghost_band.setAlpha(68)
            painter.setPen(
                QPen(ghost_band, width_px, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            )
            self._draw_polyline(painter, mirrored)
            painter.setPen(QPen(QColor(186, 230, 253, 185), 1.6, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap))
            self._draw_polyline(painter, mirrored)

    def _draw_route_guides(self, painter: QPainter) -> None:
        target = self._route_snap
        radius = 20.0
        if self._bend is not None:
            target = self._bend.target
            radius = 7.0
        elif self._bend_hover is not None:
            target = self._bend_hover.point
            radius = 7.0
        if target is None:
            return
        screen = self.transform.world_to_screen(target)
        centre = QPointF(screen.x, screen.y)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#11191e"), 4))
        painter.drawEllipse(centre, radius, radius)
        painter.setPen(QPen(QColor(_ROUTE_ACCENT), 2))
        painter.drawEllipse(centre, radius, radius)

    def _draw_tool_previews(self, painter: QPainter) -> None:
        """Draw live hover brush ring, build-plot preview, and symmetry ghost."""

        hover = self._hover_world
        if hover is None:
            return
        scale = self.transform.scale_px_per_hu
        is_vmf = self._is_vmf_mode()
        mirror = None if is_vmf else symmetric_point(hover, self.symmetry_mode)
        if self.current_tool is EditorTool.SCULPT:
            r_px = max(6.0, self.tool_options_bar.sculpt_radius_hu * scale)
            if is_vmf:
                color = vmf_sculpt_color(self.tool_options_bar.vmf_sculpt_mode)
                is_plateau = self.tool_options_bar.vmf_sculpt_mode == "plateau"
                is_ramp = False
            else:
                kind = self.tool_options_bar.sculpt_kind
                is_plateau = kind is SculptKind.PLATEAU
                is_ramp = kind is SculptKind.RAMP
                color = {
                    SculptKind.RAISE: QColor("#f0a04b"),
                    SculptKind.LOWER: QColor("#ff6b6b"),
                    SculptKind.FLATTEN: QColor("#5ec7f5"),
                    SculptKind.SMOOTH: QColor("#8fe37a"),
                    SculptKind.PLATEAU: QColor("#b892ff"),
                    SculptKind.RAMP: QColor("#45d483"),
                    SculptKind.ROUGHEN: QColor("#e8b86d"),
                    SculptKind.CLIFF: QColor("#d97757"),
                }.get(kind, QColor("#f0a04b"))
            if is_ramp and self._sculpt_drag is not None and len(self._sculpt_drag.points) >= 2:
                a_pt, b_pt = self._sculpt_drag.points[0], self._sculpt_drag.points[-1]
                terrain = self.controller.terrain_result
                metrics = (
                    measure_ramp_metrics_on_field(terrain.heightfield, a_pt, b_pt)
                    if terrain is not None
                    else None
                )
                rcol = QColor(ramp_grade_hex(metrics.grade_class) if metrics is not None else "#45d483")
                all_pairs = ((a_pt, b_pt),) + tuple(
                    (mp[0], mp[-1]) for mp in symmetric_polylines((a_pt, b_pt), self.symmetry_mode)
                )
                outer_half = self.tool_options_bar.sculpt_radius_hu
                deck_half = max(32.0, outer_half * RAMP_DECK_WIDTH_FRACTION)
                for idx_p, (pa, pb) in enumerate(all_pairs):
                    dx, dy = pb.x - pa.x, pb.y - pa.y
                    seg_len = math.hypot(dx, dy)
                    if seg_len < 1.0:
                        continue
                    nx, ny = -dy / seg_len, dx / seg_len
                    alpha_main = 225 if idx_p == 0 else 120
                    for hw, fill_a, line_style in ((outer_half, 26, Qt.PenStyle.DashLine), (deck_half, 52, Qt.PenStyle.SolidLine)):
                        corners = (
                            self.transform.world_to_screen(Point2D(pa.x + nx * hw, pa.y + ny * hw)),
                            self.transform.world_to_screen(Point2D(pb.x + nx * hw, pb.y + ny * hw)),
                            self.transform.world_to_screen(Point2D(pb.x - nx * hw, pb.y - ny * hw)),
                            self.transform.world_to_screen(Point2D(pa.x - nx * hw, pa.y - ny * hw)),
                        )
                        quad = QPolygonF([QPointF(c.x, c.y) for c in corners])
                        fc = QColor(rcol)
                        fc.setAlpha(fill_a if idx_p == 0 else fill_a // 2)
                        pc = QColor(rcol)
                        pc.setAlpha(alpha_main)
                        painter.setBrush(QBrush(fc))
                        painter.setPen(QPen(pc, 1.8 if idx_p == 0 else 1.2, line_style))
                        painter.drawPolygon(quad)
                    sa = self.transform.world_to_screen(pa)
                    sb = self.transform.world_to_screen(pb)
                    pc = QColor(rcol)
                    pc.setAlpha(alpha_main)
                    painter.setPen(QPen(pc, 2.2))
                    painter.drawLine(QPointF(sa.x, sa.y), QPointF(sb.x, sb.y))
                if metrics is not None:
                    mid = self.transform.world_to_screen(Point2D(0.5 * (a_pt.x + b_pt.x), 0.5 * (a_pt.y + b_pt.y)))
                    self._draw_world_pill_badge(painter, QPointF(mid.x, mid.y - 16.0), ramp_grade_label(metrics), rcol)
            else:
                mirrors = () if is_vmf else symmetric_points(hover, self.symmetry_mode)
                for idx_m, pt in enumerate((hover, *mirrors)):
                    alpha = 210 if idx_m == 0 else 110
                    sc = self.transform.world_to_screen(pt)
                    pen_col = QColor(color)
                    pen_col.setAlpha(alpha)
                    fill_col = QColor(color)
                    fill_col.setAlpha(28 if alpha == 210 else 16)
                    painter.setBrush(QBrush(fill_col))
                    painter.setPen(QPen(pen_col, 2.0, Qt.PenStyle.SolidLine if alpha == 210 else Qt.PenStyle.DashLine))
                    painter.drawEllipse(QPointF(sc.x, sc.y), r_px, r_px)
                    if is_plateau:
                        inner_px = max(4.0, r_px * 0.62)
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        painter.setPen(QPen(pen_col, 1.4, Qt.PenStyle.DashLine))
                        painter.drawEllipse(QPointF(sc.x, sc.y), inner_px, inner_px)
        elif is_vmf and self.current_tool is EditorTool.TEXTURE_PAINT:
            draw_vmf_paint_hover_2d(painter, self, hover)
        elif (not is_vmf) and self.current_tool is EditorTool.TEXTURE_PAINT:
            pmode = self.tool_options_bar.texture_paint_mode
            r_px = max(6.0, self.tool_options_bar.texture_paint_radius_hu * scale)
            pcol = QColor(texture_paint_hex(pmode))
            if self._paint_drag_points:
                all_trails = (tuple(self._paint_drag_points),) + symmetric_polylines(self._paint_drag_points, self.symmetry_mode)
                for idx_t, pts_src in enumerate(all_trails):
                    tc = QColor(pcol)
                    tc.setAlpha(72 if idx_t == 0 else 38)
                    if len(pts_src) >= 2:
                        painter.setPen(QPen(tc, max(4.0, r_px * 2.0), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                        painter.setBrush(Qt.BrushStyle.NoBrush)
                        for a_pt, b_pt in zip(pts_src, pts_src[1:]):
                            sa, sb = self.transform.world_to_screen(a_pt), self.transform.world_to_screen(b_pt)
                            painter.drawLine(QPointF(sa.x, sa.y), QPointF(sb.x, sb.y))
                    else:
                        sc0 = self.transform.world_to_screen(pts_src[0])
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(QBrush(tc))
                        painter.drawEllipse(QPointF(sc0.x, sc0.y), r_px, r_px)
            for idx_m, pt in enumerate((hover, *symmetric_points(hover, self.symmetry_mode))):
                alpha = 220 if idx_m == 0 else 115
                sc = self.transform.world_to_screen(pt)
                pc = QColor(pcol)
                pc.setAlpha(alpha)
                fc = QColor(pcol)
                fc.setAlpha(34 if idx_m == 0 else 18)
                painter.setBrush(QBrush(fc))
                painter.setPen(QPen(pc, 2.0, Qt.PenStyle.SolidLine if idx_m == 0 else Qt.PenStyle.DashLine))
                painter.drawEllipse(QPointF(sc.x, sc.y), r_px, r_px)
        elif is_vmf and self.current_tool is EditorTool.WALKABILITY_ZONE:
            mode = self.tool_options_bar.walkability_brush_mode
            shape = self.tool_options_bar.walkability_draw_shape
            zspec = map_zone_spec(self.tool_options_bar.walkability_zone_kind)
            zcol = QColor(zspec.color_hex)
            if mode == "unblock":
                r_px = max(6.0, self.tool_options_bar.walkability_radius_hu * scale)
                sc = self.transform.world_to_screen(hover)
                painter.setBrush(QBrush(QColor(76, 201, 240, 34)))
                painter.setPen(QPen(QColor("#4cc9f0"), 2.0, Qt.PenStyle.DashLine))
                painter.drawEllipse(QPointF(sc.x, sc.y), r_px, r_px)
            elif self._vmf_block_box_start is not None:
                p0 = self._vmf_block_box_start
                p1 = self._vmf_block_box_current or hover
                tl = self.transform.world_to_screen(Point2D(min(p0.x, p1.x), max(p0.y, p1.y)))
                br = self.transform.world_to_screen(Point2D(max(p0.x, p1.x), min(p0.y, p1.y)))
                rect = QRectF(tl.x, tl.y, max(4.0, br.x - tl.x), max(4.0, br.y - tl.y))
                w_hu = abs(p1.x - p0.x)
                h_hu = abs(p1.y - p0.y)
                if rect.width() >= 48.0 and rect.height() >= 18.0:
                    painter.setPen(QPen(QColor("#fff0f5"), 1.0))
                    painter.setFont(self._prop_label_font)
                    painter.drawText(rect, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter, f"{w_hu:.0f}×{h_hu:.0f}")
            elif shape == "box":
                r_px = max(8.0, self.tool_options_bar.walkability_radius_hu * scale)
                sc = self.transform.world_to_screen(hover)
                fc = QColor(zcol)
                fc.setAlpha(34)
                painter.setBrush(QBrush(fc))
                painter.setPen(QPen(zcol, 2.0, Qt.PenStyle.DashLine))
                painter.drawRect(QRectF(sc.x - r_px, sc.y - r_px, r_px * 2.0, r_px * 2.0))
            else:
                sc = self.transform.world_to_screen(hover)
                painter.setPen(QPen(zcol, 2.0))
                painter.setBrush(QBrush(QColor(zcol.red(), zcol.green(), zcol.blue(), 48)))
                painter.drawEllipse(QPointF(sc.x, sc.y), 5.0, 5.0)
        elif (not is_vmf) and self.current_tool is EditorTool.WALKABILITY_ZONE:
            mode = self.tool_options_bar.walkability_brush_mode
            shape = self.tool_options_bar.walkability_draw_shape
            zspec = map_zone_spec(self.tool_options_bar.walkability_zone_kind)
            use_brush = (mode == "unblock") or (mode == "block" and shape == "brush")
            if use_brush:
                r_px = max(6.0, self.tool_options_bar.walkability_radius_hu * scale)
                color = QColor(zspec.color_hex) if mode == "block" else QColor("#4cc9f0")
                # Draw live painted stroke preview trail while dragging
                if self._walkability_brush_points:
                    for is_mirror in (False, True):
                        if is_mirror and self.symmetry_mode is SymmetryMode.OFF:
                            continue
                        pts_src = (
                            [symmetric_point(p, self.symmetry_mode) or p for p in self._walkability_brush_points]
                            if is_mirror
                            else self._walkability_brush_points
                        )
                        trail_col = QColor(color)
                        trail_col.setAlpha(68 if not is_mirror else 38)
                        if len(pts_src) >= 2:
                            pen = QPen(trail_col, max(4.0, r_px * 2.0), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                            painter.setPen(pen)
                            painter.setBrush(Qt.BrushStyle.NoBrush)
                            for a_pt, b_pt in zip(pts_src, pts_src[1:]):
                                sa = self.transform.world_to_screen(a_pt)
                                sb = self.transform.world_to_screen(b_pt)
                                painter.drawLine(QPointF(sa.x, sa.y), QPointF(sb.x, sb.y))
                        else:
                            sc0 = self.transform.world_to_screen(pts_src[0])
                            painter.setPen(Qt.PenStyle.NoPen)
                            painter.setBrush(QBrush(trail_col))
                            painter.drawEllipse(QPointF(sc0.x, sc0.y), r_px, r_px)
                for pt, alpha in ((hover, 220), (mirror, 120)):
                    if pt is None:
                        continue
                    sc = self.transform.world_to_screen(pt)
                    pen_col = QColor(color)
                    pen_col.setAlpha(alpha)
                    fill_col = QColor(color)
                    fill_col.setAlpha(36 if alpha == 220 else 18)
                    painter.setBrush(QBrush(fill_col))
                    painter.setPen(QPen(pen_col, 2.0, Qt.PenStyle.SolidLine if alpha == 220 else Qt.PenStyle.DashLine))
                    painter.drawEllipse(QPointF(sc.x, sc.y), r_px, r_px)
            elif mode == "block" and self._map_zone_box_start is None:
                sc = self.transform.world_to_screen(hover)
                zcol = QColor(zspec.color_hex)
                painter.setPen(QPen(zcol, 1.8))
                painter.setBrush(QBrush(QColor(zcol.red(), zcol.green(), zcol.blue(), 44)))
                painter.drawEllipse(QPointF(sc.x, sc.y), 5.0, 5.0)
        elif self.current_tool is EditorTool.BUILD_PLOT:
            r_px = max(8.0, self.tool_options_bar.plot_radius_hu * scale)
            for pt, alpha in ((hover, 180), (mirror, 100)):
                if pt is None:
                    continue
                sc = self.transform.world_to_screen(pt)
                painter.setBrush(QBrush(QColor(94, 199, 245, 32 if alpha == 180 else 18)))
                painter.setPen(QPen(QColor(94, 199, 245, alpha), 1.8, Qt.PenStyle.DashLine))
                painter.drawEllipse(QPointF(sc.x, sc.y), r_px, r_px)
        elif is_vmf and self.current_tool is EditorTool.PROP:
            strip = self.tool_options_bar.vmf_options_strip
            snapped = self._snap_world(hover)
            sc = self.transform.world_to_screen(snapped)
            if strip.prop_mode == "spray":
                r_px = max(8.0, float(strip.spray_radius_hu) * scale)
                painter.setBrush(QBrush(QColor(91, 199, 114, 34)))
                painter.setPen(QPen(QColor(91, 199, 114, 215), 2.0, Qt.PenStyle.DashLine))
                painter.drawEllipse(QPointF(sc.x, sc.y), r_px, r_px)
            elif strip.prop_mode == "foliage":
                painter.setBrush(QBrush(QColor(91, 199, 114, 180)))
                painter.setPen(QPen(QColor("#ffffff"), 1.2))
                painter.drawEllipse(QPointF(sc.x, sc.y), 5.0, 5.0)
            else:
                r_px = max(8.0, 64.0 * scale)
                yaw = float(strip.prop_yaw_degrees)
                painter.setBrush(QBrush(QColor(91, 199, 114, 55)))
                painter.setPen(QPen(QColor(91, 199, 114, 210), 1.8, Qt.PenStyle.DashLine))
                painter.drawEllipse(QPointF(sc.x, sc.y), r_px, r_px)
                rad = math.radians(yaw)
                tip = QPointF(sc.x + math.cos(rad) * max(16.0, r_px * 1.4), sc.y - math.sin(rad) * max(16.0, r_px * 1.4))
                painter.setPen(QPen(QColor(255, 230, 109, 220), 2.0))
                painter.drawLine(QPointF(sc.x, sc.y), tip)
        elif is_vmf and self.current_tool is EditorTool.STRUCTURE:
            strip = self.tool_options_bar.vmf_options_strip
            if strip.structure_mode in ("structure", "instance"):
                snapped = self._snap_world(hover)
                l_hu, w_hu, _h_hu = strip.structure_dims_hu if strip.structure_mode == "structure" else (128.0, 128.0, 128.0)
                hl, hw = max(16.0, 0.5 * l_hu), max(16.0, 0.5 * w_hu)
                rad = math.radians(float(strip.structure_yaw_degrees))
                c, s = math.cos(rad), math.sin(rad)
                corners = []
                for lx, ly in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw)):
                    pt = Point2D(snapped.x + lx * c - ly * s, snapped.y + lx * s + ly * c)
                    sc_pt = self.transform.world_to_screen(pt)
                    corners.append(QPointF(sc_pt.x, sc_pt.y))
                painter.setBrush(QBrush(QColor(108, 235, 214, 42)))
                painter.setPen(QPen(QColor(108, 235, 214, 220), 1.8, Qt.PenStyle.DashLine))
                painter.drawPolygon(QPolygonF(corners))
                sc0 = self.transform.world_to_screen(snapped)
                tip_w = Point2D(snapped.x + (hl + 32.0) * c, snapped.y + (hl + 32.0) * s)
                sc_tip = self.transform.world_to_screen(tip_w)
                painter.setPen(QPen(QColor(255, 230, 109, 220), 2.0))
                painter.drawLine(QPointF(sc0.x, sc0.y), QPointF(sc_tip.x, sc_tip.y))
        elif self.current_tool is EditorTool.PROP:
            pmode = self.tool_options_bar.prop_tool_mode
            if pmode in (PropToolMode.SPRAY, PropToolMode.ERASE):
                r_px = max(6.0, self.tool_options_bar.prop_brush_radius_hu * scale)
                bcol = QColor("#5bc772") if pmode is PropToolMode.SPRAY else QColor("#ff5c5c")
                trail = self._prop_spray_points if pmode is PropToolMode.SPRAY else self._prop_erase_points
                if trail:
                    for idx_t, pts_src in enumerate((tuple(trail),) + symmetric_polylines(trail, self.symmetry_mode)):
                        tc = QColor(bcol)
                        tc.setAlpha(60 if idx_t == 0 else 32)
                        if len(pts_src) >= 2:
                            painter.setPen(QPen(tc, max(4.0, r_px * 2.0), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                            painter.setBrush(Qt.BrushStyle.NoBrush)
                            for a_pt, b_pt in zip(pts_src, pts_src[1:]):
                                sa, sb = self.transform.world_to_screen(a_pt), self.transform.world_to_screen(b_pt)
                                painter.drawLine(QPointF(sa.x, sa.y), QPointF(sb.x, sb.y))
                for idx_m, pt in enumerate((hover, *symmetric_points(hover, self.symmetry_mode))):
                    alpha = 215 if idx_m == 0 else 115
                    sc = self.transform.world_to_screen(pt)
                    pc = QColor(bcol)
                    pc.setAlpha(alpha)
                    fc = QColor(bcol)
                    fc.setAlpha(30 if idx_m == 0 else 16)
                    painter.setBrush(QBrush(fc))
                    painter.setPen(QPen(pc, 2.0, Qt.PenStyle.SolidLine if idx_m == 0 else Qt.PenStyle.DashLine))
                    painter.drawEllipse(QPointF(sc.x, sc.y), r_px, r_px)
            elif pmode is PropToolMode.ZONE:
                zkind = self.tool_options_bar.prop_zone_kind
                zcol = QColor(prop_zone_hex(zkind))
                draft_pts = (*self._prop_zone_points, hover) if self._prop_zone_points else ()
                if draft_pts:
                    is_excl_draft = zkind == PropZoneKind.EXCLUSION
                    for idx_z, poly_pts in enumerate((draft_pts,) + symmetric_polylines(draft_pts, self.symmetry_mode)):
                        qpoly = QPolygonF([QPointF(s.x, s.y) for s in (self.transform.world_to_screen(p) for p in poly_pts)])
                        fc = QColor(zcol)
                        fc.setAlpha((16 if is_excl_draft else 36) if idx_z == 0 else (10 if is_excl_draft else 20))
                        pc = QColor(zcol)
                        pc.setAlpha(220 if idx_z == 0 else 120)
                        painter.setBrush(QBrush(fc) if len(poly_pts) >= 3 else Qt.BrushStyle.NoBrush)
                        painter.setPen(QPen(pc, 2.0 if idx_z == 0 else 1.4, Qt.PenStyle.DashLine))
                        if len(poly_pts) >= 3:
                            painter.drawPolygon(qpoly)
                        else:
                            painter.drawPolyline(qpoly)
                sc = self.transform.world_to_screen(hover)
                painter.setBrush(QBrush(zcol))
                painter.setPen(QPen(QColor("#ffffff"), 1.2))
                painter.drawEllipse(QPointF(sc.x, sc.y), 4.5, 4.5)
            else:
                snapped = self._snap_world(hover)
                r_px = max(7.0, _PROP_RADIUS.get(self.tool_options_bar.prop_kind_id, 140.0) * scale)
                yaw = self.tool_options_bar.prop_yaw_degrees
                transforms = ((snapped, yaw),) + symmetric_transforms(snapped, yaw, self.symmetry_mode)
                for idx_m, (pt, ang) in enumerate(transforms):
                    alpha = 210 if idx_m == 0 else 120
                    sc = self.transform.world_to_screen(pt)
                    painter.setBrush(QBrush(QColor(91, 199, 114, 55 if alpha == 210 else 32)))
                    painter.setPen(QPen(QColor(91, 199, 114, alpha), 1.8, Qt.PenStyle.DashLine))
                    painter.drawEllipse(QPointF(sc.x, sc.y), r_px, r_px)
                    rad = math.radians(ang)
                    tip = QPointF(sc.x + math.cos(rad) * max(14.0, r_px * 1.4), sc.y - math.sin(rad) * max(14.0, r_px * 1.4))
                    painter.setPen(QPen(QColor(255, 230, 109, alpha), 2.0))
                    painter.drawLine(QPointF(sc.x, sc.y), tip)
        if self._marquee_start_screen is not None and self._marquee_current_screen is not None:
            rect = QRectF(
                QPointF(self._marquee_start_screen.x, self._marquee_start_screen.y),
                QPointF(self._marquee_current_screen.x, self._marquee_current_screen.y),
            ).normalized()
            painter.setBrush(QBrush(QColor(94, 199, 245, 36)))
            painter.setPen(QPen(QColor("#5ec7f5"), 1.5, Qt.PenStyle.DashLine))
            painter.drawRect(rect)
        if len(self._multi_selection) > 1:
            for sel in self._multi_selection:
                pt = self._selection_world_point(sel)
                if pt is None:
                    continue
                sc = self.transform.world_to_screen(pt)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor("#ffe66d"), 2.0, Qt.PenStyle.SolidLine))
                painter.drawEllipse(QPointF(sc.x, sc.y), 11.0, 11.0)
        elif self.current_tool is EditorTool.RESOURCE:
            snapped = self._snap_world(hover)
            snapped_mirror = self._snap_world(mirror) if mirror is not None else None
            for pt, alpha in ((snapped, 210), (snapped_mirror, 130)):
                if pt is None:
                    continue
                sc = self.transform.world_to_screen(pt)
                painter.setBrush(QBrush(QColor(99, 214, 154, 70 if alpha == 210 else 45)))
                painter.setPen(QPen(QColor(99, 214, 154, alpha), 1.8, Qt.PenStyle.DashLine))
                painter.drawEllipse(QPointF(sc.x, sc.y), 9, 9)
        elif self.current_tool in (EditorTool.BE_BASE, EditorTool.NF_BASE):
            snapped = self._snap_world(hover)
            sc = self.transform.world_to_screen(snapped)
            color = QColor("#4d9cff") if self.current_tool is EditorTool.BE_BASE else QColor("#ff5c5c")
            pad_r_hu = 1100.0 if is_vmf else float(self.controller.draft_state.terrain_settings.base_pad_radius_hu or 1200.0)
            pad_r = max(14.0, pad_r_hu * scale)
            painter.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 26)))
            painter.setPen(QPen(QColor(color.red(), color.green(), color.blue(), 170), 1.6, Qt.PenStyle.DashLine))
            painter.drawEllipse(QPointF(sc.x, sc.y), pad_r, pad_r)
            r = 10.0
            painter.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 170)))
            painter.setPen(QPen(QColor("#e3e8ec"), 1.5))
            painter.drawPolygon(QPolygonF([
                QPointF(sc.x, sc.y - r),
                QPointF(sc.x + r, sc.y),
                QPointF(sc.x, sc.y + r),
                QPointF(sc.x - r, sc.y),
            ]))
        elif (
            not is_vmf
            and self.current_tool in (EditorTool.DELETE, EditorTool.SELECT)
            and self._hover_selection is not None
            and not self.has_active_gesture()
        ):
            pt = self._selection_world_point(self._hover_selection)
            if pt is not None:
                sc = self.transform.world_to_screen(pt)
                ring_col = QColor("#ff5c5c") if self.current_tool is EditorTool.DELETE else QColor("#6cebd6")
                painter.setBrush(QBrush(QColor(ring_col.red(), ring_col.green(), ring_col.blue(), 42)))
                painter.setPen(QPen(ring_col, 2.2))
                painter.drawEllipse(QPointF(sc.x, sc.y), 16.0, 16.0)

        self._draw_cursor_action_tag(painter)

    def _selection_world_point(self, sel: Selection) -> Point2D | None:
        state = self.controller.draft_state
        if sel.kind is SelectionKind.BASE:
            base = state.be_base if sel.object_id == "BE" else state.nf_base
            return Point2D(base.x, base.y) if base is not None else None
        if sel.kind is SelectionKind.RESOURCE:
            for r in state.resources:
                if r.resource_id == sel.object_id:
                    return Point2D(r.x, r.y)
        elif sel.kind is SelectionKind.BUILD_PLOT:
            for p in state.build_plots:
                if p.plot_id == sel.object_id:
                    return Point2D(p.x, p.y)
        elif sel.kind is SelectionKind.PROP:
            try:
                prop = self.controller.prop(sel.object_id)
                return Point2D(prop.x, prop.y)
            except StopIteration:
                return None
        elif sel.kind is SelectionKind.PROP_ZONE:
            for z in state.prop_zones:
                if z.zone_id == sel.object_id and z.points:
                    return Point2D(
                        sum(p.x for p in z.points) / len(z.points),
                        sum(p.y for p in z.points) / len(z.points),
                    )
        elif sel.kind is SelectionKind.JUNCTION:
            for j in state.junctions:
                if j.junction_id == sel.object_id:
                    return Point2D(j.x, j.y)
        elif sel.kind is SelectionKind.ROUTE:
            for r in state.routes:
                if r.route_id == sel.object_id and r.points:
                    mid = r.points[len(r.points) // 2]
                    return mid
        return None

    def _hover_action_text(self) -> tuple[str, QColor] | None:
        """Return a short contextual tag + accent color describing what clicking at the cursor will do."""

        if self._hover_world is None or self._panning:
            return None
        tool = self.current_tool
        muted = QColor("#8fa1ad")
        if self._is_vmf_mode() and self._scene_backend is not None:
            if self._vmf_zone_drawing:
                return ("Click: Add polygon vertex · Right-click: Finish", QColor("#62f591"))
            if tool is EditorTool.SELECT:
                if self._vmf_drag_object_id is not None:
                    return None
                if self._vmf_hover_object_id is not None:
                    obj = self._scene_backend.objects.get(self._vmf_hover_object_id)
                    lbl = (obj.label or obj.classname) if obj is not None else "Object"
                    return (f"{lbl} · Click to select · Drag to move", QColor("#6cebd6"))
                return None
            if tool is EditorTool.DELETE:
                if self._vmf_hover_object_id is not None:
                    obj = self._scene_backend.objects.get(self._vmf_hover_object_id)
                    lbl = (obj.label or obj.classname) if obj is not None else "Object"
                    return (f"Click: Delete {lbl}", QColor("#ff5c5c"))
                return ("Hover a VMF prop or entity to delete", muted)
            if tool is EditorTool.SCULPT:
                return vmf_sculpt_hover_hint(self.tool_options_bar)
            if tool is EditorTool.TEXTURE_PAINT:
                return vmf_paint_hover_hint(self.tool_options_bar)
            if tool is EditorTool.WALKABILITY_ZONE:
                return ("Drag: Raise plateau on VMF displacements", QColor("#8fe37a"))
            if tool is EditorTool.BUILD_PLOT:
                return (f"Click: Flatten build plot ({self.tool_options_bar.plot_radius_hu:.0f} HU)", QColor("#5ec7f5"))
            if tool is EditorTool.BE_BASE:
                return ("Click: Place BE base & flatten pad", QColor("#4d9cff"))
            if tool is EditorTool.NF_BASE:
                return ("Click: Place NF base & flatten pad", QColor("#ff5c5c"))
            if tool is EditorTool.RESOURCE:
                return ("Click: Place resource node", QColor("#63d69a"))
            if tool is EditorTool.PROP:
                strip = self.tool_options_bar.vmf_options_strip
                if strip.prop_mode == "spray":
                    return (
                        f"Click: Spray {strip.spray_count}× VMF props (R={strip.spray_radius_hu:.0f} HU, Z{strip.prop_z_offset_hu:+.0f})",
                        QColor("#5bc772"),
                    )
                if strip.prop_mode == "foliage":
                    return ("Click: Draw VMF foliage polygon zone", QColor("#5bc772"))
                return (
                    f"Click: Place VMF prop (Yaw {strip.prop_yaw_degrees:.0f}°, Z{strip.prop_z_offset_hu:+.0f})",
                    QColor("#5bc772"),
                )
            if tool is EditorTool.STRUCTURE:
                strip = self.tool_options_bar.vmf_options_strip
                if strip.structure_mode == "instance":
                    return (f"Click: Place func_instance (Yaw {strip.structure_yaw_degrees:.0f}°)", QColor("#6cebd6"))
                if strip.structure_mode == "structure":
                    l_hu, w_hu, h_hu = strip.structure_dims_hu
                    return (
                        f"Click: Place {strip.structure_kind} ({l_hu:.0f}×{w_hu:.0f}×{h_hu:.0f}, Yaw {strip.structure_yaw_degrees:.0f}°)",
                        QColor("#6cebd6"),
                    )
                return ("Click: Open Blender .mprefab Library", QColor("#6cebd6"))
            if tool is EditorTool.MEASURE:
                return None if self._measure_start is not None else ("Drag: Measure 3D distance & sightline", QColor("#6cebd6"))
            if tool is EditorTool.BUILDING_VISUALIZER:
                spec = self.building_visualizer_state.current_spec
                return (f"Click: Pin {spec.display_title} ({self.building_visualizer_state.yaw_degrees:.0f}°) · Q/E rotates", QColor("#35d07f"))
            if tool is EditorTool.ARTILLERY_RANGE:
                return ("Click: Pin/unpin Artillery range rings", QColor("#f59f45"))
            return None
        if tool is EditorTool.SELECT:
            if self.has_active_gesture():
                return None
            if self._hover_control_index is not None:
                return ("Drag: Curve handle · Alt+click: Remove", QColor("#6cebd6"))
            if self._hover_midpoint_index is not None:
                return ("Drag: Insert & bend curve", QColor("#6cebd6"))
            if self._hover_selection is None:
                return None
            sel = self._hover_selection
            if sel.kind is SelectionKind.BASE:
                return (f"{sel.object_id} Base · Drag to move", QColor("#6cebd6"))
            if sel.kind is SelectionKind.PROP:
                return ("Prop · Click to select · Drag to move", QColor("#6cebd6"))
            if sel.kind is SelectionKind.STRUCTURE:
                return ("Structure · Click to select · Drag to move · Q/E rotate", QColor("#6cebd6"))
            if sel.kind is SelectionKind.ROUTE:
                if self.selection == sel:
                    return (f"{sel.object_id} · Drag line to bend · Shift+click: Add handle", QColor("#6cebd6"))
                return (f"{sel.object_id} · Click to select", QColor("#6cebd6"))
            return (f"{sel.object_id} · Drag to move", QColor("#6cebd6"))
        if tool is EditorTool.BE_BASE:
            return ("Click: Place BE Base", QColor("#4d9cff"))
        if tool is EditorTool.NF_BASE:
            return ("Click: Place NF Base", QColor("#ff5c5c"))
        if tool is EditorTool.RESOURCE:
            return ("Click: Place Resource", QColor("#63d69a"))
        if tool is EditorTool.BUILD_PLOT:
            return (f"Click: Place Build Plot ({self.tool_options_bar.plot_radius_hu:.0f})", QColor("#5ec7f5"))
        if tool is EditorTool.PROP:
            if self._mprefab_placement.active_asset_id:
                return (f"Click: Place Prefab {self._mprefab_placement.active_asset_id} ({self._mprefab_placement.yaw_degrees:.0f}°) · [ / ] rotates", QColor("#38bdf8"))
            kind_title = self.tool_options_bar.prop_kind_combo.currentText()
            yaw = self.tool_options_bar.prop_yaw_degrees
            return (f"Click: Place {kind_title} ({yaw:.0f}°)", QColor("#5bc772"))
        if tool is EditorTool.STRUCTURE:
            spec = STRUCTURE_KIND_SPECS[self.tool_options_bar.structure_kind]
            yaw = self.tool_options_bar.structure_yaw_degrees
            return (f"Click: Place {spec.label} ({yaw:.0f}°) · Q/E rotates", QColor("#6cebd6"))
        if tool in _ROUTE_TOOLS:
            if self._route_drawing or self._stroke is not None:
                ramp_hint = self._active_route_ramp_hint()
                if self._route_snap is not None:
                    if ramp_hint is not None:
                        return (f"Click: Snap finish · {ramp_hint[0]}", ramp_hint[1])
                    return ("Click: Finish route here", QColor("#6cebd6"))
                if ramp_hint is not None:
                    return (f"{ramp_hint[0]} · Double-click/Enter finishes", ramp_hint[1])
                return ("Click: Add waypoint · Double-click/Enter finishes · Esc cancels", QColor("#f0a04b"))
            if self._route_snap is not None:
                return ("Click/drag: Snap start here", QColor("#6cebd6"))
            return ("Click/drag: Start free lane anywhere", QColor("#f0a04b"))
        if tool is EditorTool.CURVE_ROUTE:
            if self._bend is not None:
                return ("Release to apply bend · Esc cancels", QColor("#6cebd6"))
            if self._bend_hover is not None:
                return (f"Drag: Bend route (radius {self.tool_options_bar.bend_radius_hu:.0f})", QColor("#6cebd6"))
            return ("Hover a route line to bend it", muted)
        if tool is EditorTool.WALKABILITY_ZONE:
            terrain = self.controller.terrain_result
            if terrain is None or terrain.walkability is None:
                return ("Generate terrain first", muted)
            probe = probe_terrain_at(terrain, self._hover_world.x, self._hover_world.y)
            if probe is not None and probe.walkable is False:
                return ("Click: Make zone walkable", QColor("#8fe37a"))
            if probe is not None and probe.walkable is True:
                return ("Click: Block this zone", QColor("#f0a04b"))
            return ("Hover a coloured raised zone", muted)
        if tool is EditorTool.SCULPT:
            if self.controller.terrain_result is None:
                return ("Generate terrain first", muted)
            kind = self.tool_options_bar.sculpt_kind
            label_map = {
                SculptKind.RAISE: (f"Drag: Raise (+{self.tool_options_bar.sculpt_strength:.0f})", QColor("#f0a04b")),
                SculptKind.LOWER: (f"Drag: Lower (-{self.tool_options_bar.sculpt_strength:.0f})", QColor("#ff6b6b")),
                SculptKind.FLATTEN: ("Drag: Flatten to start height", QColor("#5ec7f5")),
                SculptKind.SMOOTH: ("Drag: Smooth terrain", QColor("#8fe37a")),
                SculptKind.PLATEAU: (f"Drag: Build plateau (+{self.tool_options_bar.sculpt_strength:.0f})", QColor("#b892ff")),
                SculptKind.RAMP: ("Drag A→B: Grade drivable ramp", QColor("#45d483")),
                SculptKind.ROUGHEN: (f"Drag: Roughen (±{self.tool_options_bar.sculpt_strength:.0f})", QColor("#e8b86d")),
                SculptKind.CLIFF: (f"Drag: Carve cliff (+{self.tool_options_bar.sculpt_strength:.0f})", QColor("#d97757")),
            }
            return label_map.get(kind, ("Drag: Sculpt terrain", QColor("#f0a04b")))
        if tool is EditorTool.MEASURE:
            if self._measure_start is not None:
                return None  # live ruler label already drawn on the line
            return ("Drag: Measure distance & sightline", QColor("#6cebd6"))
        if tool is EditorTool.BUILDING_VISUALIZER:
            return None  # live Green/Red building pill badge already drawn on ghost
        if tool is EditorTool.ARTILLERY_RANGE:
            return ("Click: Pin/unpin Artillery range rings", QColor("#f59f45"))
        if tool is EditorTool.DELETE:
            if self._hover_selection is not None:
                return (f"Click: Delete {selection_display_label(self._hover_selection)}", QColor("#ff5c5c"))
            return ("Hover an object to delete", muted)
        return None

    def _draw_cursor_action_tag(self, painter: QPainter) -> None:
        if self._hover_screen is None:
            return
        info = self._hover_action_text()
        if info is None:
            return
        text, accent = info
        painter.save()
        painter.setFont(QFont("Sans", 8, QFont.Weight.DemiBold))
        metrics = painter.fontMetrics()
        w = metrics.horizontalAdvance(text) + 16
        h = 22.0
        x = self._hover_screen.x + 16.0
        y = self._hover_screen.y + 18.0
        if x + w > self.width() - 8:
            x = max(8.0, self._hover_screen.x - w - 12.0)
        if y + h > self.height() - 40:
            y = max(8.0, self._hover_screen.y - h - 10.0)
        box = QRectF(x, y, w, h)
        painter.setBrush(QColor(17, 23, 28, 228))
        painter.setPen(QPen(accent, 1.1))
        painter.drawRoundedRect(box, 6, 6)
        painter.setPen(QColor("#eef4f7"))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        painter.restore()

    def _draw_measurement(self, painter: QPainter) -> None:
        m = self._measure_result
        if m is None:
            return
        a = self.transform.world_to_screen(m.start)
        b = self.transform.world_to_screen(m.end)
        clear = m.clear_sightline is not False
        line_color = QColor("#63e69e") if clear else QColor("#ff6b6b")
        painter.save()
        painter.setPen(QPen(QColor(12, 16, 20, 200), 5.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(a.x, a.y), QPointF(b.x, b.y))
        painter.setPen(QPen(line_color, 2.5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(a.x, a.y), QPointF(b.x, b.y))
        for pt in (a, b):
            painter.setBrush(QBrush(QColor("#ffffff")))
            painter.setPen(QPen(QColor("#121820"), 1.6))
            painter.drawEllipse(QPointF(pt.x, pt.y), 5.0, 5.0)
        if m.obstruction is not None:
            obs = self.transform.world_to_screen(m.obstruction)
            painter.setPen(QPen(QColor("#ff5252"), 2.6))
            painter.drawLine(QPointF(obs.x - 6, obs.y - 6), QPointF(obs.x + 6, obs.y + 6))
            painter.drawLine(QPointF(obs.x + 6, obs.y - 6), QPointF(obs.x - 6, obs.y + 6))
        parts = [f"{m.distance_hu:,.0f} HU".replace(",", " ")]
        if m.delta_z_hu is not None:
            parts.append(f"ΔZ {m.delta_z_hu:+.0f}")
        if m.max_slope_degrees is not None:
            parts.append(f"max {m.max_slope_degrees:.0f}°")
        if m.clear_sightline is not None:
            parts.append("LOS clear" if m.clear_sightline else "LOS blocked")
        label = "  ·  ".join(parts)
        painter.setFont(QFont("Sans", 9, QFont.Weight.DemiBold))
        metrics = painter.fontMetrics()
        mid_x = (a.x + b.x) / 2.0
        mid_y = (a.y + b.y) / 2.0 - 18.0
        w = metrics.horizontalAdvance(label) + 18
        box = QRectF(mid_x - w / 2.0, mid_y - 12.0, w, 24.0)
        painter.setPen(QPen(line_color, 1.2))
        painter.setBrush(QColor(21, 27, 33, 235))
        painter.drawRoundedRect(box, 7, 7)
        painter.setPen(QColor("#f1f5f8"))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, label)
        painter.restore()

    def _effective_route_points(self, route_id: str, points: tuple[Point2D, ...]) -> tuple[Point2D, ...]:
        if self._waypoint_drag is not None and self._waypoint_drag.route.route_id == route_id:
            updated = list(self._waypoint_drag.controls)
            updated[self._waypoint_drag.index] = self._waypoint_drag.current
            return evaluate_catmull_rom(updated, step_hu=self._route_curve_step_hu(self._waypoint_drag.route))
        if self._bend is not None and self._bend.hit.route.route_id == route_id:
            return self._bend.points
        if self._drag_selection == Selection.route(route_id) and self._drag_current_world is not None and self._drag_start_world is not None:
            dx = self._drag_current_world.x - self._drag_start_world.x
            dy = self._drag_current_world.y - self._drag_start_world.y
            return tuple(Point2D(point.x + dx, point.y + dy) for point in points)
        shift = self._drag_endpoint_shift()
        if shift is not None:
            reference, dx, dy = shift
            route = next((r for r in self.controller.draft_state.routes if r.route_id == route_id), None)
            if route is not None and (route.start_endpoint == reference or route.end_endpoint == reference):
                if route.control_points is not None and len(route.control_points) >= 3:
                    controls = list(route.control_points)
                    if route.start_endpoint == reference:
                        controls[0] = Point2D(controls[0].x + dx, controls[0].y + dy)
                    if route.end_endpoint == reference:
                        controls[-1] = Point2D(controls[-1].x + dx, controls[-1].y + dy)
                    return evaluate_catmull_rom(controls, step_hu=self._route_curve_step_hu(route))
                moved = list(points)
                if route.start_endpoint == reference:
                    moved[0] = Point2D(moved[0].x + dx, moved[0].y + dy)
                if route.end_endpoint == reference:
                    moved[-1] = Point2D(moved[-1].x + dx, moved[-1].y + dy)
                return tuple(moved)
        return points

    def _effective_node_point(self, selection: Selection, point: Point2D) -> Point2D:
        if self._drag_selection == selection and self._drag_current_world is not None and self._drag_start_world is not None:
            return Point2D(
                point.x + self._drag_current_world.x - self._drag_start_world.x,
                point.y + self._drag_current_world.y - self._drag_start_world.y,
            )
        return point

    @staticmethod
    def _editable_control_indices(route: Route, controls: tuple[Point2D, ...]) -> tuple[int, ...]:
        """Return control-point indices draggable in Select mode (interior handles + any free endpoints)."""

        indices: list[int] = []
        if route.start_endpoint is None and len(controls) >= 2:
            indices.append(0)
        indices.extend(range(1, len(controls) - 1))
        if route.end_endpoint is None and len(controls) >= 2:
            indices.append(len(controls) - 1)
        return tuple(indices)

    def _active_route_ramp_hint(self) -> tuple[str, QColor] | None:
        """Estimate live ramp elevation climb and grade while sketching a lane on generated terrain."""

        terrain = self.controller.terrain_result
        if terrain is None:
            return None
        pts = list(self._route_points)
        if self._stroke is not None and self._stroke.preview:
            pts = [*pts[:-1], *self._stroke.preview] if pts else list(self._stroke.preview)
        elif self._hover_world is not None and pts and self._hover_world != pts[-1]:
            pts.append(self._hover_world)
        if len(pts) < 2:
            return None
        hf = terrain.heightfield
        z0 = float(hf.sample_world(pts[0].x, pts[0].y))
        z1 = float(hf.sample_world(pts[-1].x, pts[-1].y))
        dz = z1 - z0
        if abs(dz) < 96.0:
            return None
        total = sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(pts, pts[1:]))
        if total < 32.0:
            return None
        deg = math.degrees(math.atan2(abs(dz), total))
        arrow = "↑" if dz > 0.0 else "↓"
        col = QColor("#8fe37a") if deg <= 20.0 else (QColor("#f0a04b") if deg <= 28.0 else QColor("#ff6b6b"))
        return (f"Auto ramp {arrow}{abs(dz):.0f} HU (~{deg:.0f}°)", col)

    def _waypoint_hit_at(self, screen: ScreenPoint) -> tuple[Route, tuple[Point2D, ...], int] | None:
        if self.selection is None or self.selection.kind is not SelectionKind.ROUTE:
            return None
        try:
            route = self.controller.route(self.selection.object_id)
        except StopIteration:
            return None
        controls = self._route_control_points(route)
        best: tuple[Route, tuple[Point2D, ...], int] | None = None
        best_dist = 11.5
        for idx in self._editable_control_indices(route, controls):
            sc = self.transform.world_to_screen(controls[idx])
            dist = math.hypot(screen.x - sc.x, screen.y - sc.y)
            if dist <= best_dist:
                best_dist = dist
                best = (route, controls, idx)
        return best

    def _midpoint_handle_hit_at(self, screen: ScreenPoint) -> tuple[Route, tuple[Point2D, ...], int, Point2D] | None:
        if self.selection is None or self.selection.kind is not SelectionKind.ROUTE:
            return None
        try:
            route = self.controller.route(self.selection.object_id)
        except StopIteration:
            return None
        controls = self._route_control_points(route)
        if len(controls) < 2:
            return None
        best: tuple[Route, tuple[Point2D, ...], int, Point2D] | None = None
        best_dist = 10.5
        for insert_idx, mid_pt in span_midpoints(controls):
            a_sc = self.transform.world_to_screen(controls[insert_idx - 1])
            b_sc = self.transform.world_to_screen(controls[insert_idx])
            if math.hypot(b_sc.x - a_sc.x, b_sc.y - a_sc.y) < 44.0:
                continue
            sc = self.transform.world_to_screen(mid_pt)
            dist = math.hypot(screen.x - sc.x, screen.y - sc.y)
            if dist <= best_dist:
                best_dist = dist
                best = (route, controls, insert_idx, mid_pt)
        return best

    def _effective_bend_radius_hu(self) -> float:
        return max(self.tool_options_bar.bend_radius_hu, 48.0 / max(self.transform.scale_px_per_hu, 1e-6))

    def _pad_resize_handle_at(self, screen: ScreenPoint) -> _PadResize | None:
        sel = self.selection
        if sel is None or sel.kind not in _PAD_RESIZE_KINDS:
            return None
        state = self.controller.draft_state
        center: Point2D | None = None
        if sel.kind is SelectionKind.BASE:
            base = self.controller.base(sel.object_id)
            if base is not None:
                center = Point2D(base.x, base.y)
        elif sel.kind is SelectionKind.BUILD_PLOT:
            try:
                plot = self.controller.build_plot(sel.object_id)
                center = Point2D(plot.x, plot.y)
            except StopIteration:
                return None
        elif sel.kind is SelectionKind.RESOURCE:
            try:
                res = self.controller.resource(sel.object_id)
                center = Point2D(res.x, res.y)
            except StopIteration:
                return None
        elif sel.kind is SelectionKind.JUNCTION:
            try:
                junc = self.controller.junction(sel.object_id)
                center = Point2D(junc.x, junc.y)
            except StopIteration:
                return None
        if center is None:
            return None
        radii = pad_ring_radii_for_state(state, sel.kind.value, sel.object_id)
        if radii is None or radii.flat_radius_hu <= 0.0:
            return None
        sc = self.transform.world_to_screen(center)
        min_px = 8.0 if sel.kind is SelectionKind.BUILD_PLOT else 4.0
        radius_px = max(min_px, radii.flat_radius_hu * self.transform.scale_px_per_hu)
        if math.hypot(screen.x - (sc.x + radius_px), screen.y - sc.y) <= 11.5:
            min_hu, max_hu = _PAD_RESIZE_BOUNDS_HU[sel.kind]
            return _PadResize(
                selection=sel,
                center=center,
                original_radius_hu=radii.flat_radius_hu,
                radius_hu=radii.flat_radius_hu,
                min_hu=min_hu,
                max_hu=max_hu,
                step_hu=32.0,
            )
        return None

    def _plot_resize_handle_at(self, screen: ScreenPoint) -> BuildPlot | None:
        hit = self._pad_resize_handle_at(screen)
        if hit is None or hit.selection.kind is not SelectionKind.BUILD_PLOT:
            return None
        try:
            return self.controller.build_plot(hit.selection.object_id)
        except StopIteration:
            return None

    def _build_plot_selection_at(self, screen: ScreenPoint) -> Selection | None:
        best: Selection | None = None
        best_dist = math.inf
        scale = self.transform.scale_px_per_hu
        for plot in self.controller.draft_state.build_plots:
            sc = self.transform.world_to_screen(Point2D(plot.x, plot.y))
            radius_px = max(12.0, plot.radius_hu * scale)
            dist = math.hypot(screen.x - sc.x, screen.y - sc.y)
            if dist <= radius_px and dist < best_dist:
                best = Selection.build_plot(plot.plot_id)
                best_dist = dist
        return best

    def _node_selection_at(self, screen: ScreenPoint) -> Selection | None:
        state = self.controller.draft_state
        candidates: list[tuple[Selection, Point2D]] = []
        if state.be_base is not None:
            candidates.append((Selection.base(Faction.BE.value), Point2D(state.be_base.x, state.be_base.y)))
        if state.nf_base is not None:
            candidates.append((Selection.base(Faction.NF.value), Point2D(state.nf_base.x, state.nf_base.y)))
        candidates.extend(
            (Selection.resource(resource.resource_id), Point2D(resource.x, resource.y))
            for resource in state.resources
        )
        candidates.extend(
            (Selection.junction(junction.junction_id), Point2D(junction.x, junction.y))
            for junction in state.junctions
        )
        nearest = None
        nearest_distance = math.inf
        for selection, point in candidates:
            rendered = self.transform.world_to_screen(point)
            distance = math.hypot(screen.x - rendered.x, screen.y - rendered.y)
            if distance <= 16 and distance < nearest_distance:
                nearest = selection
                nearest_distance = distance
        return nearest

    def _prop_selection_at(self, screen: ScreenPoint) -> Selection | None:
        if not self.overlay_flags.props:
            return None
        best: Selection | None = None
        best_dist = math.inf
        scale = self.transform.scale_px_per_hu
        props = (
            self.controller.draft_state.manual_props
            if self.current_tool is EditorTool.RESOURCE
            else self.controller.props_for_edit(allow_compute=not self.controller.terrain_views_pending)
        )
        for prop in props:
            sc = self.transform.world_to_screen(Point2D(prop.x, prop.y))
            r_px = max(9.0, _PROP_RADIUS.get(prop.kind_id, 140.0) * 0.65 * scale + 3.0)
            dist = math.hypot(screen.x - sc.x, screen.y - sc.y)
            if dist <= r_px and dist < best_dist:
                best = Selection.prop(prop.prop_id)
                best_dist = dist
        return best

    def _selection_at(self, screen: ScreenPoint) -> Selection | None:
        node = self._node_selection_at(screen)
        if node is not None:
            return node
        prop = self._prop_selection_at(screen)
        if prop is not None:
            return prop
        world = self.transform.screen_to_world(screen)
        for struct in reversed(self.controller.draft_state.structures):
            if point_inside_structure_footprint(struct, world.x, world.y, margin_hu=24.0):
                return Selection.structure(struct.structure_id)
        mp_hit = hit_test_mprefab_2d(self.controller.draft_state, world)
        if mp_hit is not None:
            return mp_hit
        hit = self._route_hit_at(screen)
        if hit is not None:
            return Selection.route(hit.route.route_id)
        plot = self._build_plot_selection_at(screen)
        if plot is not None:
            return plot
        world = self.transform.screen_to_world(screen)
        if self.overlay_flags.walkability or self.current_tool in (EditorTool.WALKABILITY_ZONE, EditorTool.DELETE):
            mzone = hit_test_map_zone(self.controller.draft_state.map_zones, world.x, world.y)
            if mzone is not None:
                return Selection.map_zone(mzone.zone_id)
        for zone in reversed(self.controller.draft_state.prop_zones):
            if len(zone.points) >= 3 and point_in_polygon(world.x, world.y, zone.points):
                return Selection.prop_zone(zone.zone_id)
        return None

    def _route_hit_at(self, screen: ScreenPoint) -> _RouteHit | None:
        best = None
        best_distance = math.inf
        for route in reversed(self.controller.draft_state.routes):
            points = tuple(self.transform.world_to_screen(point) for point in route.points)
            threshold = max(10.0, min(28.0, route.width_hu * self.transform.scale_px_per_hu) / 2.0 + 5.0)
            for index, (first, second) in enumerate(zip(points, points[1:])):
                projected, distance = self._project_to_segment(screen, first, second)
                if distance <= threshold and distance < best_distance:
                    best_distance = distance
                    best = _RouteHit(route, index, self.transform.screen_to_world(projected))
        return best

    @staticmethod
    def _project_to_segment(point: ScreenPoint, first: ScreenPoint, second: ScreenPoint) -> tuple[ScreenPoint, float]:
        dx = second.x - first.x
        dy = second.y - first.y
        length_squared = dx * dx + dy * dy
        if length_squared == 0:
            return first, math.hypot(point.x - first.x, point.y - first.y)
        projection = ((point.x - first.x) * dx + (point.y - first.y) * dy) / length_squared
        projection = max(0.0, min(1.0, projection))
        closest_x = first.x + projection * dx
        closest_y = first.y + projection * dy
        return ScreenPoint(closest_x, closest_y), math.hypot(point.x - closest_x, point.y - closest_y)

    def _endpoint_at(self, screen: ScreenPoint) -> tuple[RouteEndpoint, Point2D] | None:
        selection = self._node_selection_at(screen)
        if selection is None:
            return None
        return self._endpoint_for_selection(selection), self._node_position(selection)

    def _connection_at(self, screen: ScreenPoint) -> tuple[RouteEndpoint | RouteAttachment, Point2D] | None:
        if self._is_vmf_mode():
            return None
        endpoint = self._endpoint_at(screen)
        if endpoint is not None:
            return endpoint
        hit = self._route_hit_at(screen)
        return None if hit is None else (RouteAttachment(hit.route.route_id, hit.point), hit.point)

    def _endpoint_for_selection(self, selection: Selection) -> RouteEndpoint:
        if selection.kind is SelectionKind.BASE:
            return RouteEndpoint.base(Faction(selection.object_id))
        if selection.kind is SelectionKind.RESOURCE:
            return RouteEndpoint.resource(selection.object_id)
        if selection.kind is SelectionKind.JUNCTION:
            return RouteEndpoint.junction(selection.object_id)
        raise ValueError("routes can only use explicit layout nodes as endpoints")

    def _node_position(self, selection: Selection) -> Point2D:
        state = self.controller.draft_state
        if selection.kind is SelectionKind.BASE:
            base = state.be_base if selection.object_id == Faction.BE.value else state.nf_base
            if base is None:
                raise ValueError(f"base {selection.object_id} is not configured")
            return Point2D(base.x, base.y)
        if selection.kind is SelectionKind.RESOURCE:
            resource = next(item for item in state.resources if item.resource_id == selection.object_id)
            return Point2D(resource.x, resource.y)
        if selection.kind is SelectionKind.BUILD_PLOT:
            plot = next(item for item in state.build_plots if item.plot_id == selection.object_id)
            return Point2D(plot.x, plot.y)
        if selection.kind is SelectionKind.PROP:
            prop = self.controller.prop(selection.object_id)
            return Point2D(prop.x, prop.y)
        if selection.kind is SelectionKind.JUNCTION:
            junction = next(item for item in state.junctions if item.junction_id == selection.object_id)
            return Point2D(junction.x, junction.y)
        raise ValueError("selection is not a node")

    def _discard_missing_selection(self) -> None:
        if self._multi_selection:
            self._multi_selection = [s for s in self._multi_selection if self.controller.selection_exists(s)]
        if self.selection is None:
            return
        if not self.controller.selection_exists(self.selection):
            if self._drag_selection == self.selection:
                self._clear_drag()
            self._set_selection(None)

    def _set_selection(self, selection: Selection | None, *, preserve_multi: bool = False) -> None:
        if not preserve_multi:
            self._multi_selection = [selection] if selection is not None else []
        if self.selection == selection:
            if not preserve_multi:
                self.context_changed.emit()
                self.update()
            return
        self._route_width_preview = None
        self.selection = selection
        self._sync_prop_options()
        self._position_floating_controls()
        self.selection_changed.emit(selection)
        self.context_changed.emit()
        self.update()

    def _sync_prop_options(self) -> None:
        selection = self.selection
        selected_props = self._selected_props()
        prop_sel = bool(selected_props)
        route_sel = selection is not None and selection.kind is SelectionKind.ROUTE
        structure_sel = selection is not None and selection.kind is SelectionKind.STRUCTURE
        if structure_sel and self.current_tool is EditorTool.SELECT:
            try:
                struct = self.controller.structure(selection.object_id)
                self.tool_options_bar.sync_from_structure(struct)
            except StopIteration:
                structure_sel = False
        if prop_sel and self.current_tool is EditorTool.SELECT:
            try:
                prop = self.controller.prop(selected_props[0].object_id)
                self.tool_options_bar.set_prop_values(
                    prop.kind_id, prop.variant, prop.yaw_degrees, prop.z_offset_hu, model_path=prop.model_path
                )
            except StopIteration:
                prop_sel = False
        if route_sel:
            try:
                route = self.controller.route(selection.object_id)
                self.tool_options_bar.set_route_width(route.width_hu)
            except StopIteration:
                route_sel = False
        if self._pad_radius_preview is not None and selection != self._pad_radius_preview[0]:
            self.set_pad_radius_preview(None, None)
        is_vmf = self._is_vmf_mode()
        self.tool_options_bar.show_for_tool(
            self.current_tool,
            prop_selected=prop_sel,
            structure_selected=structure_sel,
            route_selected=route_sel,
            route_drawing=self._route_drawing and len(self._route_points) >= 2,
            prop_zone_drawing=bool(self._prop_zone_points),
            can_finish_prop_zone=len(self._prop_zone_points) >= 3,
            map_zone_drawing=bool(self._map_zone_points),
            can_finish_map_zone=len(self._map_zone_points) >= 3,
            controller=self.controller,
            selections=self.active_selections,
            symmetry_mode=self.symmetry_mode,
            vmf_backend=self._scene_backend if is_vmf else None,
            vmf_selected_object_id=self._vmf_selected_object_id if is_vmf else None,
            vmf_selected_object_ids=self._vmf_selected_object_ids if is_vmf else (),
        )

    def _screen_point(self, event) -> ScreenPoint:
        position = event.position()
        return ScreenPoint(position.x(), position.y())

    def _update_cursor_hud(self, world: Point2D) -> None:
        if self._scene_backend is not None and not self._scene_backend.capabilities.supports_procedural_generation:
            surface = self._scene_backend.surface
            if not surface.bounds.contains_xy(world.x, world.y):
                self.cursor_hud.setVisible(False)
                return
            probe = probe_surface_at(surface, world.x, world.y)
            layers = surface.sample_layers_at(world.x, world.y)
            if probe is None:
                self.cursor_hud.show_text(f"X {world.x:+.0f}  Y {world.y:+.0f} HU")
            else:
                layer_txt = f"  ·  {len(layers)} levels" if len(layers) > 1 else ""
                sector_prefix = ""
                if self.view_mode == VIEW_TOPO:
                    b = surface.bounds
                    sec = overview_sector_grid(
                        b.width_hu,
                        b.height_hu,
                        center_x_hu=b.min_x + b.width_hu / 2.0,
                        center_y_hu=b.max_y - b.height_hu / 2.0,
                    ).code_at(probe.x_hu, probe.y_hu)
                    sector_prefix = f"[{sec}]  "
                self.cursor_hud.show_text(
                    f"{sector_prefix}X {probe.x_hu:+.0f}  Y {probe.y_hu:+.0f}  Z {probe.z_hu:.0f} HU  ·  {probe.slope_degrees:.1f}°{layer_txt}"
                )
            return
        state = self.controller.draft_state
        if abs(world.x) > state.map_width_hu / 2.0 or abs(world.y) > state.map_height_hu / 2.0:
            self.cursor_hud.setVisible(False)
            return
        probe = probe_terrain_at(self.controller.terrain_result, world.x, world.y)
        if probe is None:
            self.cursor_hud.show_text(f"X {world.x:+.0f}  Y {world.y:+.0f} HU")
        else:
            zone_txt = ""
            if probe.walkable is True:
                zone_txt = "  ·  walkable"
            elif probe.walkable is False:
                zone_txt = "  ·  blocked"
            sector_prefix = ""
            if self.view_mode == VIEW_TOPO:
                sec = overview_sector_grid(state.map_width_hu, state.map_height_hu).code_at(probe.x_hu, probe.y_hu)
                sector_prefix = f"[{sec}]  "
            self.cursor_hud.show_text(
                f"{sector_prefix}X {probe.x_hu:+.0f}  Y {probe.y_hu:+.0f}  Z {probe.z_hu:.0f} HU  ·  {probe.slope_degrees:.1f}°{zone_txt}"
            )

    @property
    def _vmf_selected_structure_id(self) -> str | None:
        return next((r.item_id for r in self._vmf_selected_refs if r.kind == "structure"), None)

    @property
    def _vmf_selected_instance_id(self) -> str | None:
        return next((r.item_id for r in self._vmf_selected_refs if r.kind == "instance"), None)

    @property
    def _vmf_selected_mprefab_id(self) -> str | None:
        return next((r.item_id for r in self._vmf_selected_refs if r.kind == "mprefab"), None)

    def set_vmf_selected_zone(self, volume_id: str | None) -> None:
        if volume_id is not None:
            self.set_vmf_selected_refs((VmfSelectionRef("block_volume", volume_id),))
        elif any(r.kind == "block_volume" for r in self._vmf_selected_refs):
            self.set_vmf_selected_refs(tuple(r for r in self._vmf_selected_refs if r.kind != "block_volume"))

    def set_vmf_io_overlay(self, graph, mirror_axis) -> None:
        self._vmf_io_graph, self._vmf_mirror_axis = graph, mirror_axis
        self.update()

    def set_vmf_io_pick_mode(self, enabled: bool) -> None:
        self._vmf_io_pick_active = bool(enabled)
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
        self.update()

    def set_vmf_vis_helpers(self, volumes, *, visible: bool = True) -> None:
        self._vmf_vis_helpers, self._vmf_vis_helpers_visible = tuple(volumes) if volumes else (), bool(visible)
        self.update()

    def set_vmf_cordon(self, cordon) -> None:
        self._vmf_cordon_2d.set_cordon(cordon)
        self.update()

    def set_vmf_structures_and_instances(
        self, structures, instances, *, selected_structure_id: str | None = None, selected_instance_id: str | None = None,
    ) -> None:
        self._vmf_structures = tuple(structures) if structures else ()
        self._vmf_instances = tuple(instances) if instances else ()
        self.update()

    def set_vmf_preview_package(self, preview_package) -> None:
        self._scene_preview_package, self._scene_bg_key, self._scene_bg_pixmap = preview_package, None, None
        self._scene_topdown_renderer.clear_cache()
        self.update()

    def set_vmf_selected_route(self, route_id: str | None) -> None:
        if route_id is not None:
            self.set_vmf_selected_refs((VmfSelectionRef("overlay_route", route_id),))
        elif any(r.kind == "overlay_route" for r in self._vmf_selected_refs):
            self.set_vmf_selected_refs(tuple(r for r in self._vmf_selected_refs if r.kind != "overlay_route"))

    def set_vmf_selected_refs(self, refs: Sequence[VmfSelectionRef]) -> None:
        norm = tuple(refs)
        ent_ids = tuple(r.item_id for r in norm if r.kind == "entity")
        primary_ent = ent_ids[0] if ent_ids else None
        changed = (
            self._vmf_selected_refs != norm
            or self._vmf_selected_object_id != primary_ent
            or self._vmf_selected_object_ids != ent_ids
        )
        self._vmf_selected_refs = norm
        self._vmf_edit_2d.set_selected_refs(norm)
        self._vmf_selected_object_id = primary_ent
        self._vmf_selected_object_ids = ent_ids
        if changed:
            self._sync_prop_options()
            self._position_floating_controls()
        self.update()

    def set_vmf_selected_ref(self, ref: VmfSelectionRef | None) -> None:
        self.set_vmf_selected_refs((ref,) if ref is not None else ())

    def cursor_world_xyz(self) -> tuple[float, float, float]:
        """Return the last 2D mouse cursor world coordinates (or viewport center) with sampled Z."""
        pt = self._hover_world
        if pt is None:
            pt = self.transform.screen_to_world(ScreenPoint(self.width() * 0.5, self.height() * 0.5))
        wx, wy = float(pt.x), float(pt.y)
        if self._is_vmf_mode() and self._scene_backend is not None:
            hit = self._scene_backend.surface.sample_ground(wx, wy)
            wz = float(hit.z) if hit is not None else float(self._scene_backend.surface.bounds.min_z)
            return (wx, wy, wz)
        wz = 0.0
        if self.controller.terrain_result is not None:
            wz = float(self.controller.terrain_result.heightfield.sample_world(wx, wy))
        return (wx, wy, wz)

    def set_vmf_selected_object(self, object_id: str | None, selected_ids: tuple[str, ...] | None = None) -> None:
        ids = tuple(selected_ids) if selected_ids is not None else ((object_id,) if object_id is not None else ())
        if object_id is not None and object_id not in ids:
            ids = (object_id, *ids)
        elif object_id is not None and ids and ids[0] != object_id:
            ids = (object_id, *(oid for oid in ids if oid != object_id))
        if ids:
            self.set_vmf_selected_refs(tuple(VmfSelectionRef("entity", oid) for oid in ids))
        elif any(r.kind == "entity" for r in self._vmf_selected_refs):
            self.set_vmf_selected_refs(tuple(r for r in self._vmf_selected_refs if r.kind != "entity"))

    def start_vmf_zone_draw(self) -> None:
        self._vmf_zone_drawing = True
        self._vmf_zone_draft_points = []
        self.message.emit("Click polygon vertices in 2D · Right-click or Double-click to finish (Esc cancels)")
        self.update()

    def cancel_vmf_zone_draw(self) -> None:
        if self._vmf_zone_drawing or self._vmf_zone_draft_points:
            self._vmf_zone_drawing = False
            self._vmf_zone_draft_points = []
            self.update()

    def _finish_vmf_zone_draw(self) -> None:
        pts = tuple(self._vmf_zone_draft_points)
        self._vmf_zone_drawing = False
        self._vmf_zone_draft_points = []
        self.update()
        if len(pts) >= 3:
            self.vmf_zone_polygon_drawn.emit(pts)

    def _pick_vmf_object_2d(self, screen: ScreenPoint) -> str | None:
        return pick_vmf_object_2d(
            self._scene_backend, self.transform, screen,
            show_props=bool(self.overlay_flags.props), prop_kinds=_VMF_PROP_KINDS, screen_point_cls=ScreenPoint,
            max_z=self.effective_cutaway_z(),
        )

    def _begin_panning(self) -> None:
        if not self.transform.is_zoomed:
            return
        if not self._panning:
            self._pre_pan_cursor = self.cursor()
            self._panning = True
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def _end_panning(self) -> None:
        if not self._panning:
            return
        self._panning = False
        if self._pre_pan_cursor is not None:
            self.setCursor(self._pre_pan_cursor)
            self._pre_pan_cursor = None

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        screen = self._screen_point(event)
        self._last_screen = screen
        if event.button() == Qt.MouseButton.RightButton and self._vmf_zone_drawing:
            if len(self._vmf_zone_draft_points) >= 3:
                self._finish_vmf_zone_draw()
            else:
                self.cancel_vmf_zone_draw()
            return
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._stroke = None
            self._route_snap = None
            self._route_preview_world = None
            self._clear_drag()
            if event.button() == Qt.MouseButton.RightButton:
                self._right_click_tracker.begin(screen.x, screen.y)
            self._begin_panning()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        world = self.transform.screen_to_world(screen)
        alt_held = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        if self._scene_backend is not None and not self._scene_backend.capabilities.supports_procedural_generation:
            if self._vmf_io_pick_active:
                oid = self._pick_vmf_object_2d(screen)
                if oid is not None:
                    self.vmf_io_target_picked.emit(oid)
                return
            if self._vmf_zone_drawing:
                clamped = self._limit_world(world)
                self._vmf_zone_draft_points.append((float(clamped.x), float(clamped.y)))
                self.update()
                return
            if alt_held and self._try_alt_quick_erase_vmf_2d(screen, world):
                return
            if self.current_tool is EditorTool.MEASURE:
                self._measure_start = self._limit_world(world)
                self._measure_result = measure_surface_line_of_sight(
                    self._scene_backend.surface, self._measure_start, self._measure_start
                )
                self.update()
            elif self.current_tool is EditorTool.BUILDING_VISUALIZER:
                self._press_building_visualizer(world)
                return
            elif self.current_tool is EditorTool.ARTILLERY_RANGE:
                self._press_artillery_range(world)
                return
            elif self.current_tool in _ROUTE_TOOLS:
                self._press_route(screen)
                return
            elif self.current_tool is EditorTool.WALKABILITY_ZONE:
                clamped = self._limit_world(world)
                if self.tool_options_bar.walkability_brush_mode == "unblock":
                    self.vmf_block_zone_erase_requested.emit(
                        float(clamped.x),
                        float(clamped.y),
                        float(self.tool_options_bar.walkability_radius_hu),
                        None,
                    )
                elif self.tool_options_bar.walkability_draw_shape == "polygon":
                    self._add_map_zone_polygon_vertex(clamped)
                else:
                    self._vmf_block_box_start = clamped
                    self._vmf_block_box_current = clamped
                self.update()
            elif (
                self.current_tool in (EditorTool.SCULPT, EditorTool.TEXTURE_PAINT)
                and self._scene_backend.capabilities.supports_displacement_deltas
            ):
                start_vmf_sculpt_or_paint_2d(self, world)
            elif (
                self.current_tool is EditorTool.BUILD_PLOT
                and self._scene_backend.capabilities.supports_displacement_deltas
            ):
                clamped = self._snap_world(world)
                self.vmf_build_plot_requested.emit(
                    float(clamped.x), float(clamped.y), float(self.tool_options_bar.plot_radius_hu)
                )
            elif (
                self.current_tool in (EditorTool.BE_BASE, EditorTool.NF_BASE)
                and self._scene_backend.capabilities.supports_entity_kv_edit
            ):
                clamped = self._snap_world(world)
                fac = "BE" if self.current_tool is EditorTool.BE_BASE else "NF"
                self.vmf_base_requested.emit(fac, float(clamped.x), float(clamped.y))
            elif (
                self.current_tool is EditorTool.RESOURCE
                and self._scene_backend.capabilities.supports_entity_kv_edit
            ):
                clamped = self._snap_world(world)
                self.vmf_resource_requested.emit(float(clamped.x), float(clamped.y))
            elif self.current_tool is EditorTool.PROP and self._scene_backend.capabilities.supports_entity_kv_edit:
                if not self.overlay_flags.props:
                    self.set_overlay_flags(replace(self.overlay_flags, props=True))
                clamped = self._snap_world(world)
                if self._mprefab_placement.active_asset_id:
                    pl = self._mprefab_placement
                    self.vmf_mprefab_place_requested.emit(
                        str(pl.active_asset_id),
                        float(clamped.x),
                        float(clamped.y),
                        float(pl.yaw_degrees),
                        float(pl.z_offset_hu),
                    )
                else:
                    self.vmf_place_requested.emit(float(clamped.x), float(clamped.y))
            elif self.current_tool is EditorTool.STRUCTURE and self._scene_backend.capabilities.supports_brush_groups:
                clamped = self._snap_world(world)
                self.vmf_structure_requested.emit(
                    str(self.tool_options_bar.structure_kind.value),
                    float(clamped.x), float(clamped.y), float(self.tool_options_bar.structure_yaw_degrees),
                )
            elif self.current_tool is EditorTool.DELETE and self._scene_backend.capabilities.supports_entity_kv_edit:
                oid = self._pick_vmf_object_2d(screen)
                if oid is not None:
                    self.vmf_object_delete_requested.emit(oid)
                elif getattr(self._scene_backend, "overlay", None) is not None:
                    non_ent = hit_test_vmf_non_entity_2d(
                        self._scene_backend.overlay,
                        float(world.x),
                        float(world.y),
                        max_z=self.effective_cutaway_z(),
                        quick_hide=getattr(self._scene_backend, "quick_hide_state", None),
                        surface=self._scene_backend.surface,
                    )
                    if non_ent is not None:
                        self.vmf_ref_delete_requested.emit(non_ent.kind, non_ent.item_id)
            elif self.current_tool is EditorTool.SELECT and self._scene_backend.capabilities.supports_entity_kv_edit:
                if self._vmf_cordon_2d.try_begin_press(world, self.transform):
                    self.update()
                    return
                self._vmf_edit_2d.handle_select_press(
                    self,
                    screen,
                    world,
                    shift=bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier),
                    alt=bool(event.modifiers() & Qt.KeyboardModifier.AltModifier),
                )
            else:
                self._begin_panning()
            return
        if alt_held and self._try_alt_quick_erase_procedural_2d(screen, world):
            return
        if self.current_tool in _ROUTE_TOOLS:
            self._press_route(screen)
            return
        if self.current_tool is EditorTool.CURVE_ROUTE:
            self._press_bend(screen)
            return
        if self.current_tool is EditorTool.BE_BASE:
            self._set_base(Faction.BE, world)
            return
        if self.current_tool is EditorTool.NF_BASE:
            self._set_base(Faction.NF, world)
            return
        if self.current_tool is EditorTool.BUILD_PLOT:
            self._place_build_plot(world)
            return
        if self.current_tool is EditorTool.PROP:
            self._press_prop_tool(world)
            return
        if self.current_tool is EditorTool.STRUCTURE:
            self._place_structure(world)
            return
        if self.current_tool is EditorTool.WALKABILITY_ZONE:
            self._click_walkability_zone(world)
            return
        if self.current_tool is EditorTool.SCULPT:
            self._press_sculpt(world)
            return
        if self.current_tool is EditorTool.TEXTURE_PAINT:
            self._press_texture_paint(world)
            return
        if self.current_tool is EditorTool.MEASURE:
            self._measure_start = self._limit_world(world)
            field = self.controller.terrain_result.heightfield if self.controller.terrain_result is not None else None
            self._measure_result = measure_line_of_sight(field, self._measure_start, self._measure_start)
            self.update()
            return
        if self.current_tool is EditorTool.BUILDING_VISUALIZER:
            self._press_building_visualizer(world)
            return
        if self.current_tool is EditorTool.ARTILLERY_RANGE:
            self._press_artillery_range(world)
            return
        if self.current_tool is EditorTool.DELETE:
            self._delete_at(screen)
            return
        if self.current_tool in (EditorTool.SELECT, EditorTool.RESOURCE):
            self._select_or_start_action(screen, world, event.modifiers())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        buttons = event.buttons()
        if self._panning and not (
            buttons & (Qt.MouseButton.LeftButton | Qt.MouseButton.MiddleButton | Qt.MouseButton.RightButton)
        ):
            self._end_panning()
        if not (buttons & Qt.MouseButton.LeftButton) and self._has_active_left_drag():
            self._cancel_active_mouse_drags()
        screen = self._screen_point(event)
        world = self.transform.screen_to_world(screen)
        self._hover_screen = screen
        self._hover_world = self._limit_world(world)
        self._update_cursor_hud(world)
        if self._is_vmf_mode():
            self._hover_selection = None
            self._hover_control_index = None
            self._hover_midpoint_index = None
            if (
                (self._vmf_io_pick_active or self.current_tool in (EditorTool.SELECT, EditorTool.DELETE))
                and not self._panning
                and self._vmf_drag_object_id is None
            ):
                self._vmf_hover_object_id = self._pick_vmf_object_2d(screen)
                if self._vmf_io_pick_active:
                    self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self._vmf_hover_object_id = None
        elif self.current_tool in (EditorTool.SELECT, EditorTool.DELETE) and not self._panning:
            self._hover_selection = self._selection_at(screen)
            if self.current_tool is EditorTool.SELECT and not self.has_active_gesture():
                wp_hit = self._waypoint_hit_at(screen)
                self._hover_control_index = wp_hit[2] if wp_hit is not None else None
                if self._hover_control_index is None:
                    mid_hit = self._midpoint_handle_hit_at(screen)
                    self._hover_midpoint_index = mid_hit[2] if mid_hit is not None else None
                else:
                    self._hover_midpoint_index = None
            else:
                self._hover_control_index = None
                self._hover_midpoint_index = None
        else:
            self._hover_selection = None
            self._hover_control_index = None
            self._hover_midpoint_index = None

        if self._map_zone_box_start is not None:
            self._map_zone_box_current = self._limit_world(world)
            self.update()
            return
        if self._vmf_block_box_start is not None:
            self._vmf_block_box_current = self._limit_world(world)
            self.update()
            return
        if self._is_vmf_mode() and self.current_tool is EditorTool.SELECT and not self._panning:
            c_consumed, c_preview, c_cursor = self._vmf_cordon_2d.handle_move(world, self.transform)
            if c_cursor is not None:
                self.setCursor(c_cursor)
            if c_consumed:
                if c_preview is not None:
                    self.vmf_cordon_changed.emit(c_preview, False)
                self.update()
                return
        if self._vmf_edit_2d.handle_move(self, world, screen=screen):
            return
        if update_vmf_sculpt_or_paint_2d(self, world):
            return
        if self._vmf_drag_object_id is not None:
            clamped = self._snap_world(world)
            self._vmf_drag_last_xy = (float(clamped.x), float(clamped.y))
            self.vmf_object_moved.emit(self._vmf_drag_object_id, float(clamped.x), float(clamped.y), False)
            self.update()
            return
        if self._panning and self._last_screen is not None:
            if self._right_click_tracker.active:
                self._right_click_tracker.move(screen.x, screen.y)
            self.transform.pan(screen.x - self._last_screen.x, screen.y - self._last_screen.y)
            self._last_screen = screen
            self._emit_viewport_bounds()
            self.update()
            return
        if self._sculpt_drag is not None:
            self._update_sculpt(self._limit_world(world))
            return
        if self._paint_drag_points is not None:
            self._update_texture_paint(self._limit_world(world))
            return
        if self._prop_spray_points is not None:
            self._update_prop_spray(self._limit_world(world))
            return
        if self._prop_erase_points is not None:
            self._update_prop_erase(self._limit_world(world))
            return
        if self._marquee_start_screen is not None:
            self._marquee_current_screen = screen
            self.update()
            return
        if self._walkability_brush_points is not None:
            self._update_walkability_brush(self._limit_world(world))
            return
        if self._measure_start is not None:
            end = self._limit_world(world)
            if self._scene_backend is not None and not self._scene_backend.capabilities.supports_procedural_generation:
                self._measure_result = measure_surface_line_of_sight(
                    self._scene_backend.surface, self._measure_start, end
                )
            else:
                field = self.controller.terrain_result.heightfield if self.controller.terrain_result is not None else None
                self._measure_result = measure_line_of_sight(field, self._measure_start, end)
            self.context_changed.emit()
            self.update()
            return
        if self._waypoint_drag is not None:
            drag = self._waypoint_drag
            if not drag.engaged and drag.press_screen is not None:
                if math.hypot(screen.x - drag.press_screen.x, screen.y - drag.press_screen.y) < _HANDLE_DRAG_PX:
                    return
                drag.engaged = True
            drag.current = self._limit_world(world)
            self.update()
            return
        if self._pad_resize is not None:
            dx = world.x - self._pad_resize.center.x
            dy = world.y - self._pad_resize.center.y
            step = self._pad_resize.step_hu
            snapped = round(math.hypot(dx, dy) / step) * step
            new_r = max(self._pad_resize.min_hu, min(self._pad_resize.max_hu, float(snapped)))
            self._pad_resize.radius_hu = new_r
            self.tool_options_bar.selection_bar.preview_pad_radius(self._pad_resize.selection.kind, new_r)
            self.update()
            return
        if self._bend is not None:
            self._update_bend(screen)
            return
        if self.current_tool is EditorTool.CURVE_ROUTE:
            self._update_bend_hover(screen)
            return
        if self._shift_clone_pending is not None:
            _sel, press_sc, _start_w = self._shift_clone_pending
            if not self._shift_clone_engaged and math.hypot(screen.x - press_sc.x, screen.y - press_sc.y) >= 4.0:
                self._shift_clone_engaged = True
            if self._shift_clone_engaged:
                self._shift_clone_world = self._snap_world(world)
            self.update()
            return
        if self._drag_selection is not None and self._drag_start_world is not None:
            if not self._drag_engaged and self._drag_threshold_px > 0.0 and self._drag_press_screen is not None:
                if math.hypot(screen.x - self._drag_press_screen.x, screen.y - self._drag_press_screen.y) < self._drag_threshold_px:
                    return
                self._drag_engaged = True
            if self._drag_selection.kind is SelectionKind.PROP:
                start = self._drag_start_world
                position = self._node_position(self._drag_selection)
                destination = self._snap_world(Point2D(position.x + world.x - start.x, position.y + world.y - start.y))
                self._drag_prop_destination = destination if world != start else None
                self._drag_current_world = (
                    Point2D(start.x + destination.x - position.x, start.y + destination.y - position.y)
                    if world != start else start
                )
            else:
                self._drag_prop_destination = None
                self._drag_current_world = self._snap_world(world) if self.snap_grid_hu > 0.0 else world
            self.update()
            return
        if self.current_tool in _ROUTE_TOOLS:
            connection_hit = self._connection_at(screen)
            self._route_snap = connection_hit[1] if connection_hit is not None else None
            self._route_preview_world = self._route_snap or self._route_world(screen)
            self._update_stroke(screen, self._route_preview_world)
            self.update()
            return
        if self.current_tool is EditorTool.SELECT and not self._is_vmf_mode():
            over_handle = self._pad_resize_handle_at(screen) is not None
            if over_handle != self._hover_pad_resize_handle:
                self._hover_pad_resize_handle = over_handle
                self.setCursor(
                    Qt.CursorShape.SizeHorCursor if over_handle else Qt.CursorShape.ArrowCursor
                )
        elif self._hover_pad_resize_handle:
            self._hover_pad_resize_handle = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            screen = self._screen_point(event)
            short_rc = (
                event.button() == Qt.MouseButton.RightButton
                and self._right_click_tracker.finish(screen.x, screen.y)
            )
            self._end_panning()
            if short_rc:
                self._handle_short_right_click_2d(event, screen)
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._panning:
            self._end_panning()
            return
        if self._map_zone_box_start is not None:
            p0 = self._map_zone_box_start
            p1 = self._map_zone_box_current or p0
            self._map_zone_box_start = None
            self._map_zone_box_current = None
            if abs(p1.x - p0.x) < 16.0 and abs(p1.y - p0.y) < 16.0:
                r = max(128.0, float(self.tool_options_bar.walkability_radius_hu))
                pts = rect_polygon(p0.x - r, p0.y - r, p0.x + r, p0.y + r)
            else:
                pts = rect_polygon(p0.x, p0.y, p1.x, p1.y)
            self._commit_procedural_map_zone_polygon(pts)
            return
        if self._vmf_block_box_start is not None:
            p0 = self._vmf_block_box_start
            p1 = self._vmf_block_box_current or p0
            self._vmf_block_box_start = None
            self._vmf_block_box_current = None
            if abs(p1.x - p0.x) < 16.0 and abs(p1.y - p0.y) < 16.0:
                r = float(self.tool_options_bar.walkability_radius_hu)
                x0, y0, x1, y1 = p0.x - r, p0.y - r, p0.x + r, p0.y + r
            else:
                x0, y0, x1, y1 = p0.x, p0.y, p1.x, p1.y
            self.vmf_block_zone_box_requested.emit(
                float(x0),
                float(y0),
                float(x1),
                float(y1),
                None,
                bool(self.tool_options_bar.walkability_vmf_full_height),
            )
            self.update()
            return
        if self._vmf_cordon_2d.is_dragging:
            final_cordon = self._vmf_cordon_2d.handle_release()
            if final_cordon is not None:
                self.vmf_cordon_changed.emit(final_cordon, True)
            self.update()
            return
        if self._vmf_edit_2d.handle_release(self):
            return
        if commit_vmf_sculpt_or_paint_2d(self):
            return
        if self._vmf_drag_object_id is not None:
            oid = self._vmf_drag_object_id
            last_xy = self._vmf_drag_last_xy
            self._vmf_drag_object_id = None
            self._vmf_drag_last_xy = None
            if last_xy is not None:
                self.vmf_object_moved.emit(oid, last_xy[0], last_xy[1], True)
            self.update()
            return
        if self._sculpt_drag is not None:
            self._release_sculpt()
            return
        if self._paint_drag_points is not None:
            self._release_texture_paint()
            return
        if self._prop_spray_points is not None:
            self._release_prop_spray()
            return
        if self._prop_erase_points is not None:
            self._release_prop_erase()
            return
        if self._marquee_start_screen is not None:
            start_sc = self._marquee_start_screen
            end_sc = self._marquee_current_screen or start_sc
            additive = self._vmf_marquee_additive
            self._marquee_start_screen = None
            self._marquee_current_screen = None
            self._vmf_marquee_additive = False
            if self._is_vmf_mode() and self._scene_backend is not None:
                finish_vmf_marquee_2d(self, start_sc, end_sc, additive=additive)
                return
            if math.hypot(end_sc.x - start_sc.x, end_sc.y - start_sc.y) >= 6.0:
                w0 = self.transform.screen_to_world(start_sc)
                w1 = self.transform.screen_to_world(end_sc)
                hits = selections_in_world_box(
                    self.controller, w0.x, w0.y, w1.x, w1.y, include_props=bool(self.overlay_flags.props)
                )
                self._multi_selection = list(hits)
                self._set_selection(hits[0] if hits else None, preserve_multi=True)
                if hits:
                    self.message.emit(f"Selected {len(hits)} object{'s' if len(hits) != 1 else ''}. Drag to move or [ / ] to rotate props.")
            else:
                self._set_selection(None)
            self.update()
            return
        if self._walkability_brush_points is not None:
            self._release_walkability_brush()
            return
        if self._measure_start is not None:
            self._measure_start = None
            self.context_changed.emit()
            self.update()
            return
        if self._waypoint_drag is not None:
            drag = self._waypoint_drag
            self._waypoint_drag = None
            new_controls = list(drag.controls)
            new_controls[drag.index] = drag.current
            updated_controls = tuple(new_controls)
            new_points = evaluate_catmull_rom(updated_controls, step_hu=self._route_curve_step_hu(drag.route))
            if drag.inserted or new_points != drag.route.points or updated_controls != drag.route.control_points:
                updated_route = replace(drag.route, points=new_points, control_points=updated_controls)
                if self._try(lambda: self.controller.update_route(updated_route)):
                    self.layout_edited.emit()
            self.refresh()
            return
        if self._pad_resize is not None:
            resize = self._pad_resize
            self._pad_resize = None
            if abs(resize.radius_hu - resize.original_radius_hu) > 1e-3:
                sel = resize.selection
                new_r = float(resize.radius_hu)
                committed = False
                if sel.kind is SelectionKind.BASE:
                    committed = self._try(
                        lambda: self.controller.update_base(
                            Faction(sel.object_id), radius_hu=new_r, symmetry_mode=self.symmetry_mode
                        )
                    )
                elif sel.kind is SelectionKind.BUILD_PLOT:
                    committed = self._try(
                        lambda: self.controller.update_build_plot(
                            sel.object_id, radius_hu=new_r, symmetry_mode=self.symmetry_mode
                        )
                    )
                elif sel.kind is SelectionKind.RESOURCE:
                    committed = self._try(
                        lambda: self.controller.update_resource(
                            sel.object_id,
                            radius_hu=new_r,
                            keep_barracks_spot=True,
                            symmetry_mode=self.symmetry_mode,
                        )
                    )
                elif sel.kind is SelectionKind.JUNCTION:
                    committed = self._try(
                        lambda: self.controller.update_junction(
                            sel.object_id, radius=new_r, symmetry_mode=self.symmetry_mode
                        )
                    )
                if committed:
                    self.message.emit(f"Resized {sel.object_id} flat pad radius to {new_r:.0f} HU. Ctrl+Z undoes.")
                    self.layout_edited.emit()
            self.refresh()
            return
        if self._stroke is not None:
            self._release_route(self._screen_point(event))
            return
        if self._bend is not None:
            self._release_bend(self._screen_point(event))
            return
        if self._shift_clone_pending is not None:
            sel, _press_sc, _start_w = self._shift_clone_pending
            engaged = self._shift_clone_engaged
            dest_w = self._shift_clone_world
            self._shift_clone_pending = None
            self._shift_clone_engaged = False
            self._shift_clone_world = None
            if engaged and dest_w is not None:
                if sel in self._multi_selection and len(self._multi_selection) > 1:
                    cloned_many = self._try_result(
                        lambda: clone_procedural_selections_to(
                            self.controller, tuple(self._multi_selection), sel, dest_w, symmetry_mode=self.symmetry_mode
                        )
                    ) or ()
                else:
                    one = self._try_result(
                        lambda: clone_procedural_selection_to(
                            self.controller, sel, dest_w, symmetry_mode=self.symmetry_mode
                        )
                    )
                    cloned_many = (one,) if one is not None else ()
                if cloned_many:
                    self._multi_selection = list(cloned_many)
                    self._set_selection(cloned_many[0], preserve_multi=len(cloned_many) > 1)
                    if any(
                        c.kind
                        not in (
                            SelectionKind.PROP,
                            SelectionKind.PROP_ZONE,
                            SelectionKind.MAP_ZONE,
                            SelectionKind.STRUCTURE,
                            SelectionKind.MPREFAB,
                        )
                        for c in cloned_many
                    ):
                        self.layout_edited.emit()
                    self.message.emit("Cloned object(s) via Shift+Drag. Ctrl+Z undoes.")
                self.refresh()
            else:
                if sel in self._multi_selection:
                    self._multi_selection.remove(sel)
                    self._set_selection(self._multi_selection[-1] if self._multi_selection else None, preserve_multi=True)
                else:
                    if self.selection is not None and self.selection not in self._multi_selection:
                        self._multi_selection.append(self.selection)
                    self._multi_selection.append(sel)
                    self._set_selection(sel, preserve_multi=True)
                self.update()
            return
        if self._drag_selection is not None and self._drag_start_world is not None:
            current = self._drag_current_world or self._drag_start_world
            delta_x = current.x - self._drag_start_world.x
            delta_y = current.y - self._drag_start_world.y
            selection = self._drag_selection
            prop_dest = self._drag_prop_destination
            group = tuple(self._multi_selection) if len(self._multi_selection) > 1 and selection in self._multi_selection else (selection,)
            self._clear_drag()
            if len(group) > 1 and (delta_x != 0 or delta_y != 0):
                if self._try(
                    lambda: self.controller.move_selections(
                        group, delta_x, delta_y, symmetry_mode=self.symmetry_mode
                    )
                ):
                    if any(s.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE, SelectionKind.STRUCTURE, SelectionKind.MPREFAB) for s in group):
                        self.layout_edited.emit()
                    self.message.emit(f"Moved {len(group)} selected objects. Ctrl+Z undoes.")
            elif selection.kind is SelectionKind.PROP and prop_dest is not None and (delta_x != 0 or delta_y != 0):
                self._try(lambda: self.controller.move_prop(selection.object_id, prop_dest.x, prop_dest.y))
            elif delta_x != 0 or delta_y != 0:
                if self._try(
                    lambda: self.controller.move_selection(
                        selection, delta_x, delta_y, symmetry_mode=self.symmetry_mode
                    )
                ):
                    if selection.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE, SelectionKind.STRUCTURE, SelectionKind.MPREFAB):
                        self.layout_edited.emit()
            self.refresh()

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._right_click_tracker.active:
            self._right_click_tracker.suppress()
        if self._stroke is not None or self._bend is not None or self._sculpt_drag is not None:
            return
        screen = self._screen_point(event)
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        self.transform.zoom_at(factor, screen.x, screen.y)
        self._emit_viewport_bounds()
        self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.MiddleButton:
            self._end_panning()
            self.fit_map()
            event.accept()
            return
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.current_tool is EditorTool.WALKABILITY_ZONE
            and self.tool_options_bar.walkability_brush_mode == "block"
            and self.tool_options_bar.walkability_draw_shape == "polygon"
            and len(self._map_zone_points) >= 3
        ):
            self.finish_active_map_zone()
            return
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.current_tool is EditorTool.PROP
            and self.tool_options_bar.prop_tool_mode is PropToolMode.ZONE
            and len(self._prop_zone_points) >= 3
        ):
            self.finish_active_prop_zone()
            return
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.current_tool in _ROUTE_TOOLS
            and self._route_drawing
            and len(self._route_points) >= 2
        ):
            self._stroke = None
            self.finish_active_route(None)
            return
        super().mouseDoubleClickEvent(event)

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._cancel_active_mouse_drags()
        super().focusOutEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.key() == Qt.Key.Key_Escape:
            self.handle_escape()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and len(self._map_zone_points) >= 3:
            self.finish_active_map_zone()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and len(self._prop_zone_points) >= 3:
            self.finish_active_prop_zone()
            return
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and self._route_drawing and len(self._route_points) >= 2:
            self._stroke = None
            self.finish_active_route(None)
            return
        if event.key() == Qt.Key.Key_Backspace and (self._stroke is not None or self._route_drawing):
            if self._route_checkpoints and self._stroke is None:
                del self._route_points[self._route_checkpoints.pop():]
                self._sync_prop_options()
                self._position_floating_controls()
                self.context_changed.emit()
                self.update()
            elif self._stroke is None and len(self._route_points) <= 1:
                self.cancel_route()
            return
        is_delete_key = event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) or (
            event.key() == Qt.Key.Key_X and self.current_tool is EditorTool.SELECT
        )
        if is_delete_key and (
            self._stroke is not None
            or self._route_drawing
            or self._bend is not None
            or self._has_active_left_drag()
            or self._panning
        ):
            return
        if is_delete_key and self._is_vmf_mode():
            self.vmf_active_delete_requested.emit()
            return
        if event.key() == Qt.Key.Key_Control:
            self.update()
            super().keyPressEvent(event)
            return
        if event.key() == Qt.Key.Key_R and not (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)):
            step_90 = -6 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 6
            if handle_mprefab_key_step_2d(self, step_90):
                return
            delta90 = -90.0 if step_90 < 0 else 90.0
            if self.current_tool is EditorTool.PROP:
                self.tool_options_bar.rotate_prop_yaw(delta90)
                self.update()
                return
        if event.key() in (Qt.Key.Key_Q, Qt.Key.Key_E, Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight):
            step_dir = -1 if event.key() in (Qt.Key.Key_Q, Qt.Key.Key_BracketLeft) else 1
            if handle_mprefab_key_step_2d(self, step_dir):
                return
            delta = -15.0 if step_dir < 0 else 15.0
            if self.current_tool is EditorTool.STRUCTURE:
                self.tool_options_bar.rotate_structure_yaw(delta)
                self.update()
                return
            if self.current_tool is EditorTool.BUILDING_VISUALIZER:
                self.tool_options_bar.building_visualizer_widget.rotate_yaw(delta)
                self.update()
                return
            if self.selection is not None and self.selection.kind is SelectionKind.STRUCTURE:
                self._try(
                    lambda: self.controller.rotate_structure_selections(
                        (self.selection,), delta, symmetry_mode=self.symmetry_mode
                    )
                )
                self._sync_prop_options()
                self.refresh()
                return
        if is_delete_key and self.selection is not None:
            self._delete_selection()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.key() == Qt.Key.Key_Control:
            self.update()
        super().keyReleaseEvent(event)

    def _delete_selection_with_confirmation(self, selection: Selection) -> bool:
        sym = self.symmetry_mode
        attached = self.controller.attached_routes_for_selection(selection, symmetry_mode=sym)
        cascade = False
        label = selection_display_label(selection)
        if attached:
            from PySide6.QtWidgets import QMessageBox

            has_sym_partner = bool(self.controller._symmetric_partner_ids(selection, sym))
            title, body = format_delete_attached_routes_prompt(
                selection, len(attached), include_symmetric=has_sym_partner
            )
            answer = QMessageBox.question(
                self,
                title,
                body,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self.message.emit("Deletion cancelled.")
                return False
            cascade = True
        if not self._try(
            lambda: self.controller.delete_selection(selection, cascade_routes=cascade, symmetry_mode=sym)
        ):
            return False
        if cascade:
            count = len(attached)
            plural = "s" if count != 1 else ""
            self.message.emit(f"Deleted {label} and {count} attached route{plural}. Ctrl+Z undoes.")
        return True

    def _delete_selection(self) -> None:
        if self._is_vmf_mode():
            if len(self._vmf_selected_object_ids) > 1:
                self.vmf_objects_delete_requested.emit(self._vmf_selected_object_ids)
            elif self._vmf_selected_object_id is not None:
                self.vmf_object_delete_requested.emit(self._vmf_selected_object_id)
            else:
                self.vmf_active_delete_requested.emit()
            return
        if len(self._multi_selection) > 1:
            group = tuple(self._multi_selection)
            if not group:
                return
            sym = self.symmetry_mode
            if self._try(lambda: self.controller.delete_selections(group, cascade_routes=True, symmetry_mode=sym)):
                self._set_selection(None)
                if any(s.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE, SelectionKind.STRUCTURE, SelectionKind.MPREFAB) for s in group):
                    self.layout_edited.emit()
                self.message.emit(f"Deleted {len(group)} selected objects. Ctrl+Z undoes.")
            self.refresh()
            return
        selection = self.selection
        if selection is None:
            return
        if self._delete_selection_with_confirmation(selection):
            self._set_selection(None)
            if selection.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE, SelectionKind.STRUCTURE, SelectionKind.MPREFAB):
                self.layout_edited.emit()
        self.refresh()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._hover_screen = None
        self._hover_world = None
        self._hover_selection = None
        self._vmf_hover_object_id = None
        self._route_snap = None
        self._route_preview_world = None
        self._bend_hover = None
        self.cursor_hud.setVisible(False)
        self.update()
        super().leaveEvent(event)

    # ------------------------------------------------------------ sculpt, texture paint & prop brush tools
    def _build_sculpt_strokes(self, points: list[Point2D], target_height_hu: float | None) -> tuple[SculptStroke, ...]:
        return build_sculpt_strokes_symmetric(
            self.tool_options_bar.sculpt_kind,
            points,
            self.tool_options_bar.sculpt_radius_hu,
            self.tool_options_bar.sculpt_strength,
            target_height_hu,
            self.symmetry_mode,
            falloff=self.tool_options_bar.sculpt_falloff,
        )

    def _press_sculpt(self, world: Point2D) -> None:
        if self.controller.terrain_result is None:
            self.message.emit("Generate terrain first before sculpting.")
            return
        pt = self._limit_world(world)
        target_h: float | None = None
        if self.tool_options_bar.sculpt_kind is SculptKind.FLATTEN:
            probe = probe_terrain_at(self.controller.terrain_result, pt.x, pt.y)
            target_h = probe.z_hu if probe is not None else 0.0
        elif self.tool_options_bar.sculpt_kind is SculptKind.PLATEAU:
            probe = probe_terrain_at(self.controller.terrain_result, pt.x, pt.y)
            ground_z = probe.z_hu if probe is not None else 0.0
            water_level = getattr(self.controller.terrain_result, "water_level_hu", None)
            target_h = plateau_target_height_hu(
                ground_z,
                self.tool_options_bar.sculpt_strength,
                water_level_hu=water_level,
            )
        self._sculpt_drag = _SculptDrag(points=[pt], target_height_hu=target_h)
        if self.tool_options_bar.sculpt_kind not in (SculptKind.RAMP, SculptKind.CLIFF):
            self._update_sculpt_preview()
        else:
            self.context_changed.emit()
            self.update()

    def _update_sculpt(self, pt: Point2D) -> None:
        drag = self._sculpt_drag
        if drag is None:
            return
        if self.tool_options_bar.sculpt_kind is SculptKind.RAMP:
            if len(drag.points) == 1:
                drag.points.append(pt)
            else:
                drag.points[1] = pt
            self._update_sculpt_preview()
            self.context_changed.emit()
            return
        last = drag.points[-1]
        min_step = max(32.0, self.tool_options_bar.sculpt_radius_hu * 0.12)
        if math.hypot(pt.x - last.x, pt.y - last.y) >= min_step:
            drag.points.append(pt)
            self._update_sculpt_preview()

    def _press_texture_paint(self, world: Point2D) -> None:
        if self.controller.terrain_result is None:
            self.message.emit("Generate terrain first before painting textures.")
            return
        self._paint_drag_points = [self._limit_world(world)]
        self.update()

    def _update_texture_paint(self, pt: Point2D) -> None:
        if not self._paint_drag_points:
            return
        last = self._paint_drag_points[-1]
        min_step = max(32.0, self.tool_options_bar.texture_paint_radius_hu * 0.15)
        if math.hypot(pt.x - last.x, pt.y - last.y) >= min_step:
            self._paint_drag_points.append(pt)
            self.update()

    def _release_texture_paint(self) -> None:
        pts = self._paint_drag_points
        self._paint_drag_points = None
        if not pts:
            self.update()
            return
        strokes = build_paint_strokes_symmetric(
            self.tool_options_bar.texture_paint_mode,
            pts,
            self.tool_options_bar.texture_paint_radius_hu,
            self.tool_options_bar.texture_paint_strength,
            0.35,
            self.symmetry_mode,
        )
        if self._try(lambda: self.controller.add_texture_paint_strokes(strokes)):
            pmode = self.tool_options_bar.texture_paint_mode
            pbtn = self.tool_options_bar.texture_paint_buttons.get(pmode)
            mode_label = pbtn.text() if pbtn is not None else pmode.value.replace("_", " ").title()
            self.message.emit(
                f"Painted {mode_label} ({len(strokes)} stroke{'s' if len(strokes) != 1 else ''}). Ctrl+Z undoes."
            )
        self.refresh()

    def _press_prop_tool(self, world: Point2D) -> None:
        if self._mprefab_placement.active_asset_id:
            snapped = self._snap_world(world)
            aid = self._mprefab_placement.active_asset_id
            inst = self._try_result(lambda: self.controller.add_mprefab_instance(aid, snapped.x, snapped.y, yaw_degrees=self._mprefab_placement.yaw_degrees, z_offset_hu=self._mprefab_placement.z_offset_hu, symmetry_mode=self.symmetry_mode))
            if inst is not None:
                self.message.emit(f"Placed prefab {inst.asset_id} (yaw {inst.yaw_degrees:.0f}°). [ / ] rotates ±15°.")
                self.refresh()
            return
        pmode = self.tool_options_bar.prop_tool_mode
        if pmode is PropToolMode.PLACE:
            self._place_manual_prop(world)
            return
        if pmode is PropToolMode.SPRAY:
            self._prop_spray_points = [self._limit_world(world)]
            self.update()
            return
        if pmode is PropToolMode.ERASE:
            self._prop_erase_points = [self._limit_world(world)]
            self.update()
            return
        if pmode is PropToolMode.ZONE:
            pt = self._snap_world(self._limit_world(world))
            if len(self._prop_zone_points) >= 3:
                first_sc = self.transform.world_to_screen(self._prop_zone_points[0])
                cur_sc = self.transform.world_to_screen(pt)
                if math.hypot(cur_sc.x - first_sc.x, cur_sc.y - first_sc.y) <= 14.0:
                    self.finish_active_prop_zone()
                    return
            if not self._prop_zone_points or math.hypot(pt.x - self._prop_zone_points[-1].x, pt.y - self._prop_zone_points[-1].y) >= 1.0:
                self._prop_zone_points.append(pt)
            self._sync_prop_options()
            self._position_floating_controls()
            self.context_changed.emit()
            self.update()

    def _update_prop_spray(self, pt: Point2D) -> None:
        if not self._prop_spray_points:
            return
        last = self._prop_spray_points[-1]
        if math.hypot(pt.x - last.x, pt.y - last.y) >= max(48.0, self.tool_options_bar.prop_brush_radius_hu * 0.20):
            self._prop_spray_points.append(pt)
            self.update()

    def _release_prop_spray(self) -> None:
        pts = self._prop_spray_points
        self._prop_spray_points = None
        if not pts:
            self.update()
            return
        state = self.controller.draft_state
        existing_pos = tuple((p.x, p.y) for p in self.controller.props_for_edit())
        terrain = self.controller.terrain_result
        created = generate_spray_props(
            pts,
            radius_hu=self.tool_options_bar.prop_brush_radius_hu,
            density=self.tool_options_bar.prop_density,
            kind_id=self.tool_options_bar.prop_kind_id,
            model_path=self.tool_options_bar.prop_model_path,
            z_offset_hu=self.tool_options_bar.prop_z_offset_hu,
            symmetry_mode=self.symmetry_mode,
            existing_prop_ids=[p.prop_id for p in state.manual_props],
            existing_positions=existing_pos,
            half_width_hu=state.map_width_hu / 2.0,
            half_height_hu=state.map_height_hu / 2.0,
            seed=state.seed + len(state.manual_props),
            field=terrain.heightfield if terrain is not None else None,
            water_level_hu=terrain.water_level_hu if terrain is not None else None,
            state=state,
            mix=self.tool_options_bar.prop_mix,
            scale=self.tool_options_bar.prop_scale,
        )
        if created and self._try(lambda: self.controller.add_manual_props_batch(created)):
            if not self.overlay_flags.props:
                self.set_overlay_flags(replace(self.overlay_flags, props=True))
            self.message.emit(f"Sprayed {len(created)} prop{'s' if len(created) != 1 else ''}. Ctrl+Z undoes.")
        self.refresh()

    def _update_prop_erase(self, pt: Point2D) -> None:
        if not self._prop_erase_points:
            return
        last = self._prop_erase_points[-1]
        if math.hypot(pt.x - last.x, pt.y - last.y) >= max(36.0, self.tool_options_bar.prop_brush_radius_hu * 0.16):
            self._prop_erase_points.append(pt)
            self.update()

    def _release_prop_erase(self) -> None:
        pts = self._prop_erase_points
        self._prop_erase_points = None
        if not pts:
            self.update()
            return
        strokes = build_erase_strokes_symmetric(
            pts, self.tool_options_bar.prop_brush_radius_hu, self.symmetry_mode
        )
        manual_ids = collect_erased_manual_prop_ids(self.controller.draft_state, strokes)
        if self._try(lambda: self.controller.add_foliage_erase_strokes(strokes, remove_manual_prop_ids=manual_ids)):
            self.message.emit(
                f"Erased foliage along brush ({len(manual_ids)} manual removed). Ctrl+Z undoes."
            )
        self.refresh()

    def _update_sculpt_preview(self) -> None:
        drag = self._sculpt_drag
        terrain = self.controller.terrain_result
        if drag is None or terrain is None:
            return
        strokes = self._build_sculpt_strokes(drag.points, drag.target_height_hu)
        hf = terrain.heightfield
        preview_values = apply_sculpt_strokes(hf.values, hf.world_width_hu, hf.world_height_hu, strokes)
        if self.view_mode == VIEW_TOPO:
            preview_hf = HeightField(
                preview_values,
                hf.world_width_hu,
                hf.world_height_hu,
                origin_x_hu=hf.origin_x_hu,
                origin_y_hu=hf.origin_y_hu,
            )
            rgb = topo_rgb_from_heightfield(
                preview_hf,
                water_level_hu=getattr(terrain, "water_level_hu", None),
                max_size_px=448,
            )
        else:
            rgb = terrain_shade_rgb(preview_values)
        self._sculpt_preview_image = QImage(
            rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888
        ).copy()
        self.update()

    def set_defer_sculpt_views(self, enabled: bool) -> None:
        """Enable/disable deferred terrain analysis/minimap/sightlines after live sculpt strokes."""

        self._defer_sculpt_views = bool(enabled)

    def _release_sculpt(self) -> None:
        drag = self._sculpt_drag
        self._sculpt_drag = None
        self._sculpt_preview_image = None
        self._vmf_sculpt_points = None
        self._vmf_sculpt_target_z = None
        self._paint_drag_points = None
        self._prop_spray_points = None
        self._prop_erase_points = None
        self._prop_zone_points.clear()
        self._map_zone_points.clear()
        self._map_zone_box_start = None
        self._map_zone_box_current = None
        self._marquee_start_screen = None
        self._marquee_current_screen = None
        self._vmf_marquee_additive = False
        self._vmf_drag_object_id = None
        self._vmf_drag_last_xy = None
        self._vmf_edit_2d.cancel_drag()
        self._walkability_brush_points = None
        self._vmf_block_box_start = None
        self._vmf_block_box_current = None
        if drag is None or not drag.points:
            self.update()
            return
        if self.tool_options_bar.sculpt_kind in (SculptKind.RAMP, SculptKind.CLIFF) and len(drag.points) < 2:
            self.message.emit("Drag from ramp start to end to grade a ramp.")
            self.update()
            return
        strokes = self._build_sculpt_strokes(drag.points, drag.target_height_hu)
        if self._try(
            lambda: self.controller.apply_sculpt_strokes(strokes, defer_views=self._defer_sculpt_views)
        ):
            self.message.emit("Terrain sculpted (applied to preview & export). Ctrl+Z undoes.")
            if self.controller.terrain_generation_pending:
                self.layout_edited.emit()
        self.refresh()

    def _clear_sculpts(self) -> None:
        if self._scene_backend is not None and not self._scene_backend.capabilities.supports_procedural_generation:
            self.vmf_clear_sculpts_requested.emit()
            return
        if self._try(self.controller.clear_sculpt_strokes):
            self.message.emit("All manual sculpt strokes cleared.")
            self.layout_edited.emit()
            self.refresh()

    # ------------------------------------------------------------ build plots, props & walkability
    def _place_manual_prop(self, world: Point2D) -> None:
        pt = self._snap_world(world)
        kind_id = self.tool_options_bar.prop_kind_id
        variant = self.tool_options_bar.prop_variant
        yaw = self.tool_options_bar.prop_yaw_degrees
        z_off = self.tool_options_bar.prop_z_offset_hu
        model_path = self.tool_options_bar.prop_model_path
        scale = self.tool_options_bar.prop_scale
        prop = self._try_result(
            lambda: self.controller.add_manual_prop(
                kind_id,
                pt.x,
                pt.y,
                yaw_degrees=yaw,
                variant=variant,
                z_offset_hu=z_off,
                model_path=model_path,
                scale=scale,
                symmetry_mode=self.symmetry_mode,
            )
        )
        if prop is not None:
            if not self.overlay_flags.props:
                self.set_overlay_flags(replace(self.overlay_flags, props=True))
            self._set_selection(Selection.prop(prop.prop_id))
            model_note = f" [{model_path.rsplit('/', 1)[-1]}]" if model_path else ""
            self.message.emit(f"Placed {prop.prop_id} ({kind_id}{model_note}, yaw {yaw:.0f}°). [ / ] rotates ±15°.")
            self.refresh()

    def _place_build_plot(self, world: Point2D) -> None:
        pt = self._snap_world(world)
        faction = self.tool_options_bar.plot_faction
        if faction is None:
            state = self.controller.draft_state
            if state.be_base is not None and state.nf_base is not None:
                d_be = math.hypot(pt.x - state.be_base.x, pt.y - state.be_base.y)
                d_nf = math.hypot(pt.x - state.nf_base.x, pt.y - state.nf_base.y)
                faction = Faction.BE if d_be <= d_nf else Faction.NF
        mirror = symmetric_point(pt, self.symmetry_mode)
        if mirror is not None:
            mirror = self._limit_world(mirror)
        radius = self.tool_options_bar.plot_radius_hu
        plot = self._try_result(lambda: self.controller.add_build_plot(pt.x, pt.y, radius, faction, mirror=mirror))
        if plot is not None:
            self._set_selection(Selection.build_plot(plot.plot_id))
            self.message.emit(f"Placed build plot {plot.plot_id} (radius {radius:.0f} HU).")
            self.layout_edited.emit()
            self.refresh()

    def _propose_plots(self) -> None:
        radius = self.tool_options_bar.plot_radius_hu
        plots = self._try_result(lambda: self.controller.propose_fair_build_plots(radius_hu=radius))
        if plots is not None:
            self.message.emit(f"Proposed {len(plots)} symmetric build plots along the main routes.")
            self.layout_edited.emit()
            self.refresh()

    def _on_walkability_options_changed(self) -> None:
        self._map_zone_points.clear()
        self._map_zone_box_start = None
        self._map_zone_box_current = None
        if self.current_tool is EditorTool.WALKABILITY_ZONE:
            mode = self.tool_options_bar.walkability_brush_mode
            self.setCursor(
                Qt.CursorShape.CrossCursor
                if (self._is_vmf_mode() or mode in ("block", "unblock"))
                else Qt.CursorShape.PointingHandCursor
            )
        self._sync_prop_options()
        self._position_floating_controls()
        self.context_changed.emit()
        self.update()

    def _add_map_zone_polygon_vertex(self, pt: Point2D) -> None:
        if len(self._map_zone_points) >= 3:
            first_sc = self.transform.world_to_screen(self._map_zone_points[0])
            cur_sc = self.transform.world_to_screen(pt)
            if math.hypot(cur_sc.x - first_sc.x, cur_sc.y - first_sc.y) <= 14.0:
                self.finish_active_map_zone()
                return
        if not self._map_zone_points or math.hypot(pt.x - self._map_zone_points[-1].x, pt.y - self._map_zone_points[-1].y) >= 1.0:
            self._map_zone_points.append(pt)
        self._sync_prop_options()
        self._position_floating_controls()
        self.context_changed.emit()
        self.update()

    def _commit_procedural_map_zone_polygon(self, points: tuple[Point2D, ...]) -> None:
        zkind = self.tool_options_bar.walkability_zone_kind
        zteam = self.tool_options_bar.walkability_zone_team
        zdmg = self.tool_options_bar.walkability_zone_damage
        existing_ids = [z.zone_id for z in self.controller.draft_state.map_zones]
        zones = build_map_zones_symmetric(
            zkind,
            points,
            existing_ids=existing_ids,
            symmetry_mode=self.symmetry_mode,
            team=zteam,
            damage=zdmg,
            nav_tags=self.tool_options_bar.walkability_nav_tags,
        )
        if self._try(lambda: self.controller.add_map_zones(zones)):
            self._set_selection(Selection.map_zone(zones[0].zone_id))
            sym_note = f" (+{len(zones) - 1} mirrored)" if len(zones) > 1 else ""
            self.message.emit(f"Added {zones[0].display_label} zone{sym_note}. Ctrl+Z undoes.")
            self.refresh()
        else:
            self.update()

    def finish_active_map_zone(self) -> None:
        cleaned: list[Point2D] = []
        for pt in self._map_zone_points:
            if not cleaned or math.hypot(pt.x - cleaned[-1].x, pt.y - cleaned[-1].y) >= 1.0:
                cleaned.append(pt)
        if len(cleaned) >= 2 and math.hypot(cleaned[0].x - cleaned[-1].x, cleaned[0].y - cleaned[-1].y) < 1.0:
            cleaned.pop()
        self._map_zone_points.clear()
        if len(cleaned) < 3:
            self._sync_prop_options()
            self._position_floating_controls()
            self.context_changed.emit()
            self.update()
            return
        if self._is_vmf_mode():
            pts_xy = tuple((float(p.x), float(p.y)) for p in cleaned)
            self.vmf_block_zone_polygon_requested.emit(
                pts_xy,
                None,
                bool(self.tool_options_bar.walkability_vmf_full_height),
            )
            self._sync_prop_options()
            self._position_floating_controls()
            self.context_changed.emit()
            self.update()
            return
        self._commit_procedural_map_zone_polygon(tuple(cleaned))
        self._sync_prop_options()
        self._position_floating_controls()
        self.context_changed.emit()

    def _on_walkability_auto_toggled(self, checked: bool) -> None:
        mode = WalkabilityMode.AUTO if checked else WalkabilityMode.OFF
        if self._try(lambda: self.controller.set_walkability_mode(mode)):
            self.message.emit(
                "Auto-blocked rim & plateaus enabled."
                if checked
                else "Auto-blocked rim disabled (manual Block + / Unblock - zones only)."
            )
            self.layout_edited.emit()
            self.refresh()

    def _clear_walkability_edits(self) -> None:
        if self._is_vmf_mode():
            self.vmf_clear_block_zones_requested.emit()
            return
        if self._try(lambda: self.controller.clear_walkability_edits()):
            self.message.emit("Cleared all manual block-zone paints and overrides.")
            self.layout_edited.emit()
            self.refresh()

    def _build_walkability_brush_strokes(
        self, points: list[Point2D], blocked: bool
    ) -> tuple[WalkabilityBrushStroke, ...]:
        radius = self.tool_options_bar.walkability_radius_hu
        raise_cliff = bool(blocked and self.tool_options_bar.walkability_raise_cliff)
        primary = WalkabilityBrushStroke(
            blocked=blocked, points=tuple(points), radius_hu=radius, raise_terrain=raise_cliff
        )
        if self.symmetry_mode is SymmetryMode.OFF:
            return (primary,)
        mirrored_pts = tuple(symmetric_point(pt, self.symmetry_mode) or pt for pt in points)
        partner = WalkabilityBrushStroke(
            blocked=blocked, points=mirrored_pts, radius_hu=radius, raise_terrain=raise_cliff
        )
        return (primary, partner)

    def _update_walkability_brush(self, pt: Point2D) -> None:
        pts = self._walkability_brush_points
        if pts is None:
            return
        last = pts[-1]
        min_step = max(32.0, self.tool_options_bar.walkability_radius_hu * 0.14)
        if math.hypot(pt.x - last.x, pt.y - last.y) >= min_step:
            pts.append(pt)
            self.update()

    def _release_walkability_brush(self) -> None:
        pts = self._walkability_brush_points
        blocked = self._walkability_brush_blocked
        self._walkability_brush_points = None
        self._vmf_block_box_start = None
        self._vmf_block_box_current = None
        if not pts:
            self.update()
            return
        strokes = self._build_walkability_brush_strokes(pts, blocked)
        if self._try(lambda: self.controller.add_walkability_brush_strokes(strokes)):
            verb = "Blocked zone painted" if blocked else "Blocked zone cleared"
            count = len(self.controller.draft_state.terrain_settings.walkability_brush_strokes)
            self.message.emit(f"{verb} ({count} brush edit{'s' if count != 1 else ''}). Ctrl+Z undoes.")
            self.layout_edited.emit()
            self.refresh()
        else:
            self.update()

    def _click_walkability_zone(self, world: Point2D) -> None:
        mode = self.tool_options_bar.walkability_brush_mode
        shape = self.tool_options_bar.walkability_draw_shape
        clamped = self._limit_world(world)
        if mode == "block" and shape == "box":
            self._map_zone_box_start = clamped
            self._map_zone_box_current = clamped
            self.update()
            return
        if mode == "block" and shape == "polygon":
            self._add_map_zone_polygon_vertex(clamped)
            return
        if mode == "unblock":
            removed = self._try_result(
                lambda: self.controller.remove_map_zones_at(clamped.x, clamped.y, symmetry_mode=self.symmetry_mode)
            )
            if removed:
                self.message.emit(f"Removed {removed} placed zone{'s' if removed != 1 else ''}. Ctrl+Z undoes.")
                self.refresh()
                return
        if self.controller.terrain_result is None:
            self.message.emit("Generate terrain first to paint terrain block brushes (or use Box / Poly for zones).")
            return
        if self.controller.terrain_generation_pending:
            self.message.emit("Updating terrain — try again once ready.")
            return
        if mode in ("block", "unblock"):
            self._walkability_brush_blocked = mode == "block"
            self._walkability_brush_points = [clamped]
            self.update()
            return
        if self.controller.terrain_result.walkability is None:
            self.message.emit("Auto rim is off — switch to Block + to paint blocked zones freely, or enable Auto rim.")
            return
        result = self._try_result(lambda: self.controller.toggle_walkability_at_world(world.x, world.y))
        if result is None:
            self.message.emit("Clicked playable ground or water — switch to Block + to paint a blocked zone here.")
        else:
            count = len(self.controller.draft_state.terrain_settings.walkability_overrides)
            self.message.emit(f"Zone toggled ({count} override{'s' if count != 1 else ''}).")
            self.layout_edited.emit()
            self.refresh()

    # ------------------------------------------------------------ routes & selection
    def _limit_world(self, point: Point2D) -> Point2D:
        half_width = self.transform.map_width_hu / 2.0
        half_height = self.transform.map_height_hu / 2.0
        cx = self.transform.center_x_hu
        cy = self.transform.center_y_hu
        return Point2D(
            min(cx + half_width, max(cx - half_width, point.x)),
            min(cy + half_height, max(cy - half_height, point.y)),
        )

    def _route_world(self, screen: ScreenPoint) -> Point2D:
        return self._limit_world(self.transform.screen_to_world(screen))

    def _drawing_route_type(self) -> RouteType:
        return RouteType.MAIN if self.current_tool is EditorTool.MAIN_ROUTE else RouteType.SIDE

    def _press_route(self, screen: ScreenPoint) -> None:
        if not self._route_drawing:
            hit = self._connection_at(screen)
            if hit is not None:
                start, anchor = hit
                self._route_snap = anchor
            else:
                start = None
                anchor = self._snap_world(self._route_world(screen))
                self._route_snap = None
        else:
            start, anchor = None, self._route_points[-1]
        self._stroke = _RouteStroke(screen, start, [anchor])
        self.update()

    def _update_stroke(self, screen: ScreenPoint, endpoint: Point2D) -> None:
        stroke = self._stroke
        if stroke is None:
            return
        if not stroke.preview and math.hypot(screen.x - stroke.press.x, screen.y - stroke.press.y) < _ROUTE_DRAG_PX:
            return
        scale = self.transform.scale_px_per_hu
        raw = self._route_world(screen)
        last = stroke.samples[-1]
        if math.hypot(raw.x - last.x, raw.y - last.y) * scale >= _STROKE_SAMPLE_PX:
            stroke.samples.append(raw)
        samples = stroke.samples.copy()
        if endpoint != raw:
            while (
                len(samples) > 1
                and math.hypot(samples[-1].x - endpoint.x, samples[-1].y - endpoint.y) * scale <= _SNAP_TAIL_PX
            ):
                samples.pop()
        stroke.preview = smooth_stroke((*samples, endpoint), _STROKE_TOLERANCE_PX / scale)

    def _release_route(self, screen: ScreenPoint) -> None:
        stroke = self._stroke
        if stroke is None:
            return
        hit = self._connection_at(screen)
        self._update_stroke(screen, hit[1] if hit is not None else self._route_world(screen))
        self._stroke = None
        if not stroke.preview:
            self._route_click(stroke.press, self._route_world(stroke.press))
            return
        if not self._route_drawing:
            self._route_drawing = True
            self._route_start_connection = stroke.start
        if len(stroke.preview) > 1:
            self._route_checkpoints.append(max(1, len(self._route_points)))
        self._route_points = [*self._route_points[:-1], *stroke.preview]
        self._route_snap = hit[1] if hit is not None else None
        self._route_preview_world = None
        if hit is not None:
            self._finish_route(tuple(self._route_points), hit[0])
        else:
            self._sync_prop_options()
            self._position_floating_controls()
            self.context_changed.emit()
            self.message.emit("Continue drawing, double-click or press Enter to finish freely, or click a connection. Backspace undoes last stroke.")
        self.update()

    def _update_bend_hover(self, screen: ScreenPoint) -> None:
        self._bend_hover = self._route_hit_at(screen)
        self.setCursor(Qt.CursorShape.OpenHandCursor if self._bend_hover is not None else Qt.CursorShape.ArrowCursor)
        self.update()

    def _press_bend(self, screen: ScreenPoint) -> None:
        hit = self._route_hit_at(screen)
        if hit is None:
            self._set_selection(None)
            return
        radius = self._effective_bend_radius_hu()
        self._bend = _RouteBend(hit, screen, radius, hit.point, hit.route.points)
        self.setCursor(Qt.CursorShape.ClosedHandCursor)
        self.update()

    def _update_bend(self, screen: ScreenPoint) -> None:
        bend = self._bend
        if bend is None:
            return
        hit = bend.hit
        offset_x, offset_y = screen.x - bend.press.x, screen.y - bend.press.y
        if math.hypot(offset_x, offset_y) < bend.drag_threshold_px:
            bend.target, bend.points = hit.point, hit.route.points
        else:
            world = self._limit_world(self.transform.screen_to_world(screen))
            press_world = self.transform.screen_to_world(bend.press)
            bend.target = self._limit_world(
                Point2D(hit.point.x + (world.x - press_world.x), hit.point.y + (world.y - press_world.y))
            )
            delta = Point2D(bend.target.x - hit.point.x, bend.target.y - hit.point.y)
            bend.points = bend_lane(hit.route.points, hit.segment, hit.point, delta, bend.radius_hu)
        self.update()

    def _release_bend(self, screen: ScreenPoint) -> None:
        bend = self._bend
        if bend is None:
            return
        self._update_bend(screen)
        self._bend = None
        route = bend.hit.route
        if bend.points != route.points:
            def commit_bend() -> None:
                if self.controller.route(route.route_id) != route:
                    raise ValueError("The route changed during the drag. Grab it again to bend it.")
                self.controller.update_route(replace(route, points=bend.points, control_points=None))

            if self._try(commit_bend):
                self.message.emit("Route reshaped. Ctrl+Z undoes the drag.")
                self.layout_edited.emit()
        self._set_selection(Selection.route(route.route_id))
        self.refresh()
        if self.current_tool is EditorTool.CURVE_ROUTE:
            self._update_bend_hover(screen)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _route_click(self, screen: ScreenPoint, world: Point2D) -> None:
        if not self._route_drawing:
            connection_hit = self._connection_at(screen)
            if connection_hit is not None:
                connection, node_position = connection_hit
                self._route_start_connection = connection
                start_pt = node_position
            else:
                self._route_start_connection = None
                start_pt = self._snap_world(world)
            self._route_drawing = True
            self._route_points = [start_pt]
            self._route_preview_world = start_pt
            self._sync_prop_options()
            self._position_floating_controls()
            self.message.emit("Click waypoints or drag to sketch. Double-click or press Enter to finish freely, or snap to a node/route. Esc cancels.")
            self.context_changed.emit()
            self.update()
            return
        connection_hit = self._connection_at(screen)
        if connection_hit is None:
            snapped = self._snap_world(world)
            if snapped != self._route_points[-1]:
                self._route_checkpoints.append(len(self._route_points))
                self._route_points.append(snapped)
            self._route_preview_world = snapped
            self._sync_prop_options()
            self._position_floating_controls()
            self.context_changed.emit()
            self.update()
            return
        end_connection, end_position = connection_hit
        points = tuple(self._route_points if self._route_points[-1] == end_position else [*self._route_points, end_position])
        self._finish_route(points, end_connection)

    def finish_active_route(self, end_connection: RouteEndpoint | RouteAttachment | None = None) -> None:
        """Commit the currently sketched route (with optional or free ``end_connection``)."""

        if not self._route_drawing or len(self._route_points) < 2:
            return
        self._finish_route(tuple(self._route_points), end_connection)

    def _finish_route(self, points: tuple[Point2D, ...], end_connection: RouteEndpoint | RouteAttachment | None) -> None:
        if not self._route_drawing or len(points) < 2:
            return
        if self._scene_backend is not None and not self._scene_backend.capabilities.supports_procedural_generation:
            pts_xy = tuple((float(p.x), float(p.y)) for p in points)
            self.cancel_route()
            self.vmf_route_finished.emit(pts_xy)
            self.refresh()
            return
        start = self._route_start_connection
        before_count = len(self.controller.draft_state.routes)
        route = self._try_result(
            lambda: self.controller.add_route_with_connections(
                self._drawing_route_type(),
                points,
                start,
                end_connection,
                symmetry_mode=self.symmetry_mode,
            )
        )
        if route is not None:
            is_free = start is None or end_connection is None
            self.cancel_route()
            self._set_selection(Selection.route(route.route_id))
            added_delta = len(self.controller.draft_state.routes) - before_count
            if self.symmetry_mode is not SymmetryMode.OFF and added_delta >= 2:
                kind_msg = "Free lane + mirrored partner placed" if is_free else "Route + mirrored partner connected"
                self.message.emit(f"{kind_msg}. Ctrl+Z undoes both.")
            else:
                kind_msg = "Free lane placed" if is_free else "Route connected"
                self.message.emit(f"{kind_msg}. Ctrl+Z undoes the whole route.")
            self.layout_edited.emit()
            self.refresh()

    def _set_base(self, faction: Faction, world: Point2D) -> None:
        pt = self._snap_world(world)
        if self._try(lambda: self.controller.set_base(faction, pt.x, pt.y)):
            self._set_selection(Selection.base(faction.value))
            self.layout_edited.emit()
        self.refresh()

    def _select_or_start_action(self, screen: ScreenPoint, world: Point2D, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
        previous_selection = self.selection
        if self.current_tool is EditorTool.SELECT:
            # 1) Check interactive pad-radius resize handle first (Base, Build Plot, Resource, Junction)
            pad_resize = self._pad_resize_handle_at(screen)
            if pad_resize is not None:
                self._pad_resize = pad_resize
                self.update()
                return
            # 2) Check selected route interior curve handle
            wp = self._waypoint_hit_at(screen)
            if wp is not None:
                route, controls, idx = wp
                is_endpoint = idx == 0 or idx == len(controls) - 1
                if (modifiers & Qt.KeyboardModifier.AltModifier) and not is_endpoint and len(controls) > 2:
                    trimmed_controls = tuple(pt for i, pt in enumerate(controls) if i != idx)
                    new_points = evaluate_catmull_rom(trimmed_controls, step_hu=self._route_curve_step_hu(route))
                    if self._try(
                        lambda: self.controller.update_route(
                            replace(route, points=new_points, control_points=trimmed_controls)
                        )
                    ):
                        self.message.emit("Removed route curve handle.")
                        self.layout_edited.emit()
                    self.refresh()
                    return
                self._waypoint_drag = _WaypointDrag(route, controls, idx, controls[idx], press_screen=screen)
                return
            # 3) Check '+' midpoint handle on selected route: insert and bend in one drag
            mid = self._midpoint_handle_hit_at(screen)
            if mid is not None:
                route, controls, insert_idx, mid_pt = mid
                new_controls = (*controls[:insert_idx], mid_pt, *controls[insert_idx:])
                self._waypoint_drag = _WaypointDrag(
                    route, new_controls, insert_idx, mid_pt, inserted=True, press_screen=screen, engaged=True
                )
                self.update()
                return
            # 4) Shift+click on selected route inserts a curve handle
            if (modifiers & Qt.KeyboardModifier.ShiftModifier) and self.selection is not None and self.selection.kind is SelectionKind.ROUTE:
                hit = self._route_hit_at(screen)
                if hit is not None and hit.route.route_id == self.selection.object_id:
                    controls = self._route_control_points(hit.route)
                    new_controls, _idx = insert_control_point(controls, hit.point)
                    new_points = evaluate_catmull_rom(new_controls, step_hu=self._route_curve_step_hu(hit.route))
                    if self._try(
                        lambda: self.controller.update_route(
                            replace(hit.route, points=new_points, control_points=new_controls)
                        )
                    ):
                        self.message.emit("Inserted route curve handle — drag to reshape.")
                        self.layout_edited.emit()
                    self.refresh()
                    return
            # 5) Deliberate drag directly on an already-selected connected route bends it smoothly
            if (
                self.selection is not None
                and self.selection.kind is SelectionKind.ROUTE
                and self._selection_at(screen) == self.selection
            ):
                hit = self._route_hit_at(screen)
                if (
                    hit is not None
                    and hit.route.route_id == self.selection.object_id
                    and (hit.route.start_endpoint is not None or hit.route.end_endpoint is not None)
                ):
                    radius = self._effective_bend_radius_hu()
                    self._bend = _RouteBend(
                        hit, screen, radius, hit.point, hit.route.points, drag_threshold_px=_SELECT_ROUTE_DRAG_PX
                    )
                    self.setCursor(Qt.CursorShape.ClosedHandCursor)
                    self.update()
                    return

        hit = self._selection_at(screen)
        if self.current_tool is EditorTool.RESOURCE and hit is None:
            pt = self._snap_world(world)
            mirror = symmetric_point(pt, self.symmetry_mode)
            if mirror is not None:
                mirror = self._snap_world(mirror)
            resource = self._try_result(lambda: self.controller.add_resource(pt.x, pt.y, mirror=mirror))
            if resource is not None:
                self._set_selection(Selection.resource(resource.resource_id))
                self.layout_edited.emit()
                self.refresh()
            return
        if self.current_tool is EditorTool.SELECT and (modifiers & Qt.KeyboardModifier.ShiftModifier) and hit is not None:
            if hit.kind is not SelectionKind.BASE:
                self._shift_clone_pending = (hit, screen, world)
                self._shift_clone_engaged = False
                self._shift_clone_world = None
                self.update()
                return
            if hit in self._multi_selection:
                self._multi_selection.remove(hit)
                self._set_selection(self._multi_selection[-1] if self._multi_selection else None, preserve_multi=True)
            else:
                if self.selection is not None and self.selection not in self._multi_selection:
                    self._multi_selection.append(self.selection)
                self._multi_selection.append(hit)
                self._set_selection(hit, preserve_multi=True)
            self.update()
            return
        if self.current_tool is EditorTool.SELECT and hit is None:
            self._marquee_start_screen = screen
            self._marquee_current_screen = screen
            self.update()
            return
        keep_group = hit is not None and len(self._multi_selection) > 1 and hit in self._multi_selection
        self._set_selection(hit, preserve_multi=keep_group)
        if hit is not None:
            if hit.kind is SelectionKind.ROUTE:
                # Clicking an unselected lane only selects it; moving an unconnected lane requires
                # clicking an already-selected lane and dragging past the deliberate threshold.
                if hit != previous_selection:
                    return
                try:
                    route = self.controller.route(hit.object_id)
                except StopIteration:
                    return
                if route.start_endpoint is not None or route.end_endpoint is not None:
                    return
                self._drag_threshold_px = _SELECT_ROUTE_DRAG_PX
                self._drag_engaged = False
            else:
                self._drag_threshold_px = 0.0
                self._drag_engaged = True
            self._drag_selection = hit
            self._drag_press_screen = screen
            anchor = world if hit.kind is SelectionKind.PROP else self._snap_world(world)
            self._drag_start_world = anchor
            self._drag_current_world = anchor

    def _handle_short_right_click_2d(self, event, screen: ScreenPoint) -> None:
        """Select object under cursor (if any) and emit studio context menu request."""
        self._end_panning()
        self._right_click_tracker.cancel()
        self._clear_drag()
        world = self.transform.screen_to_world(screen)
        gpos = event.globalPosition().toPoint() if hasattr(event, "globalPosition") else self.mapToGlobal(event.pos())
        if self._is_vmf_mode() and self._scene_backend is not None:
            oid = self._pick_vmf_object_2d(screen)
            if oid is not None:
                if oid not in self._vmf_selected_object_ids:
                    self.vmf_object_selected.emit(oid)
            elif getattr(self._scene_backend, "overlay", None) is not None:
                non_ent = hit_test_vmf_non_entity_2d(
                    self._scene_backend.overlay,
                    float(world.x),
                    float(world.y),
                    max_z=self.effective_cutaway_z(),
                    quick_hide=getattr(self._scene_backend, "quick_hide_state", None),
                    surface=self._scene_backend.surface,
                )
                if non_ent is not None:
                    self.vmf_ref_selected.emit(non_ent.kind, non_ent.item_id)
            hit = self._scene_backend.surface.sample_ground(float(world.x), float(world.y))
            wz = float(hit.z) if hit is not None else float(self._scene_backend.surface.bounds.min_z)
            self.context_menu_requested.emit(gpos, (float(world.x), float(world.y), wz))
            return
        sel = self._selection_at(screen)
        if sel is not None:
            existing = self._multi_selection or ([self.selection] if self.selection is not None else [])
            if sel not in existing:
                self._set_selection(sel)
        else:
            self._set_selection(None)
        wz = 0.0
        if self.controller.terrain_result is not None:
            wz = float(self.controller.terrain_result.heightfield.sample_world(float(world.x), float(world.y)))
        self.context_menu_requested.emit(gpos, (float(world.x), float(world.y), wz))

    def _try_alt_quick_erase_vmf_2d(self, screen: ScreenPoint, world: Point2D) -> bool:
        """Alt+Left-Click quick eraser in 2D VMF across Prop/.mprefab/Zone/Route/Structure/Select tools."""
        from .vmf_selection_2d import try_alt_quick_erase_vmf_2d

        return try_alt_quick_erase_vmf_2d(self, screen, world)

    def _try_alt_quick_erase_procedural_2d(self, screen: ScreenPoint, world: Point2D) -> bool:
        """Alt+Left-Click quick eraser in 2D Procedural Prop, Zone, and Structure placement tools."""
        del world
        if self.current_tool not in (EditorTool.PROP, EditorTool.WALKABILITY_ZONE, EditorTool.STRUCTURE):
            return False
        sel = self._selection_at(screen)
        if sel is None:
            return False
        allowed = {
            EditorTool.PROP: (SelectionKind.PROP, SelectionKind.PROP_ZONE),
            EditorTool.WALKABILITY_ZONE: (SelectionKind.MAP_ZONE,),
            EditorTool.STRUCTURE: (SelectionKind.STRUCTURE, SelectionKind.MPREFAB),
        }[self.current_tool]
        if sel.kind not in allowed:
            return False
        if self._delete_selection_with_confirmation(sel):
            if self.selection == sel:
                self._set_selection(None)
            self.refresh()
            return True
        return False

    def _delete_at(self, screen: ScreenPoint) -> None:
        selection = self._selection_at(screen)
        if selection is None:
            return
        if self._delete_selection_with_confirmation(selection):
            if self.selection is not None and not self.controller.selection_exists(self.selection):
                self._set_selection(None)
            if selection.kind is not SelectionKind.PROP:
                self.layout_edited.emit()
        self.refresh()

    def _clear_drag(self, *, clear_polygons: bool = True) -> None:
        self._drag_selection = None
        self._drag_start_world = None
        self._drag_current_world = None
        self._drag_prop_destination = None
        self._drag_press_screen = None
        self._drag_threshold_px = 0.0
        self._drag_engaged = False
        self._shift_clone_pending = None
        self._shift_clone_engaged = False
        self._shift_clone_world = None
        self._waypoint_drag = None
        self._pad_resize = None
        self._hover_pad_resize_handle = False
        self._sculpt_drag = None
        self._sculpt_preview_image = None
        self._vmf_sculpt_points = None
        self._vmf_sculpt_target_z = None
        self._paint_drag_points = None
        self._prop_spray_points = None
        self._prop_erase_points = None
        if clear_polygons:
            self._prop_zone_points.clear()
            self._map_zone_points.clear()
        self._map_zone_box_start = None
        self._map_zone_box_current = None
        self._marquee_start_screen = None
        self._marquee_current_screen = None
        self._vmf_marquee_additive = False
        self._vmf_drag_object_id = None
        self._vmf_drag_last_xy = None
        self._vmf_edit_2d.cancel_drag()
        self._vmf_cordon_2d.cancel()
        self._walkability_brush_points = None
        self._vmf_block_box_start = None
        self._vmf_block_box_current = None
        self._bend = None
        self._bend_hover = None
        if self.current_tool is EditorTool.CURVE_ROUTE:
            self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def _try(self, callback) -> bool:
        try:
            callback()
        except (CoreError, ValueError, StopIteration) as error:
            self.message.emit(str(error))
            return False
        return True

    def _try_result(self, callback):
        try:
            return callback()
        except (CoreError, ValueError, StopIteration) as error:
            self.message.emit(str(error))
            return None
