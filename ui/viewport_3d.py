"""Interactive hardware-accelerated 3D OpenGL terrain viewport & direct 3D editor (D-146, D-147).

Renders the exact exported ``HeightField`` mesh with Empires game textures (or
relief fallback), live analysis overlays (Slope, Walkability Zones, Contours),
atmospheric sky dome + sun + horizon fog, the deterministic 3D-skybox mountain
ring (or fortified wall border), 3D props, base/refinery/build-plot scale
silhouettes, and 3D route ribbons.

Direct 3D editing shares the exact ``ProjectController`` commands, undo/redo,
symmetry modes, and tools as the 2D editor:
- Select / Orbit (V): drag empty terrain to orbit; select props to move, replace or delete them.
- Sculpt (T): live 3D terrain sculpting (Raise/Lower/Flatten/Smooth) with 3D brush rings & symmetry.
- Bases (B/N), Resources (R), Build Plots (P), Routes (M/S), Curve Route (C),
  Walkability Zones (Z), Sightline Ruler (L), Delete (X).
- Camera is always accessible: Alt+Left-drag orbits, Right-drag + WASD/QE flies,
  Middle-drag / Shift+Left-drag pans, Wheel zooms, Double-click focuses, G snaps to ground.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from threading import Event
import time

import numpy as np
from shiboken6 import VoidPtr
from PySide6.QtCore import QPointF, QRect, QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QImage, QKeySequence, QMatrix4x4, QOffscreenSurface, QOpenGLContext, QPainter, QShortcut, QSurfaceFormat, QVector2D, QVector3D
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat, QOpenGLShader, QOpenGLShaderProgram, QOpenGLTexture, QOpenGLVersionFunctionsFactory, QOpenGLVersionProfile, QOpenGLVertexArrayObject
from PySide6.QtWidgets import QApplication, QFrame, QHBoxLayout, QMenu, QSizePolicy, QToolButton, QVBoxLayout, QWidget, QWidgetAction

from core import (
    AddPropZones,
    CompoundCommand,
    CoreError,
    Faction,
    HeightField,
    ManualProp,
    Point2D,
    ProjectState,
    PropZoneKind,
    RemoveManualProp,
    Route,
    RouteAttachment,
    RouteEndpoint,
    RouteType,
    SculptKind,
    SculptStroke,
    SetGeneratedPropOverride,
    STRUCTURE_KIND_SPECS,
    TerrainResult,
    TexturePaintMode,
    WalkabilityBrushStroke,
    WalkabilityMode,
    apply_texture_paint_to_splat_rgba,
    create_structure,
    mirror_structures,
    point_in_polygon,
    point_inside_structure_footprint,
    symmetric_points,
    symmetric_polylines,
    symmetric_transforms,
)
from core.prop_zones import collect_excluded_manual_prop_ids, collect_excluded_override_source_ids
from core.playtest_sim import PlaytestMode, PlaytestWorld, find_playtest_spawn_point, get_vehicle_spec
from core.props import PROP_KINDS
from core.scene import SceneBackend, TriangleMeshData, VmfSelectionRef
from source.empires_starter import EmpiresStarterProfile
from source.game_paths import find_empires_game_dir
from source.mdl_read import GameModelLibrary, ScopedModelLibrary, game_model_library
from source.preview_assets import PropInstance, SkyboxCubemap, TerrainGPUAssets, build_splat_rgba, build_terrain_gpu_assets, load_skybox_cubemap, resolve_ecology_key, resolve_gameplay_model_instances, reground_prop_instances_in_aabb, resolve_prop_instances, resolve_skybox_tree_instances, resolve_starter_building_previews
from .prop_brush_tool import PropToolMode, build_erase_strokes_symmetric, build_paint_strokes_symmetric, build_prop_zones_symmetric, collect_erased_manual_prop_ids, generate_spray_props, texture_paint_rgb
from .sculpt_controller_3d import SculptController3D, append_aabb_box, border_heights_changed, build_prop_zone_overlay_mesh, build_sculpt_overlay_mesh_3d, build_vmf_route_draft_mesh, build_vmf_zones_and_selection_mesh, can_use_sculpt_fast_path, compute_heightfield_diff_aabb, format_sculpt_context_html, prune_viewport_selections
from .vis_blocker_overlay_3d import VisBlockerOverlayRenderer
from .transform_gizmo_3d import TransformGizmo3DController
from .vmf_io_overlay_3d import VmfIoOverlayRenderer
from .vmf_collision_ghost_3d import CollisionGhostRenderer3D
from .vmf_cordon_overlay import VmfCordonOverlay3DRenderer
from .vmf_leak_overlay_3d import VmfLeakOverlayRenderer, apply_vmf_atmosphere_to_canvas
from .vmf_live_lights_3d import sync_vmf_live_lights_3d
from .vmf_mprefab_bridge import build_vmf_mprefab_placed_render_3d
from .vmf_vis_overlay_3d import VmfVisOverlayRenderer
from .vmf_structures_overlay_3d import VmfStructuresOverlay3DRenderer
from .viewport_3d_gl_passes import draw_mdl_prop_groups_3d, render_shadow_map_3d
from .viewport_3d_scene_sync import apply_vmf_selected_refs_3d, sync_canvas_scene_backend_3d
from .viewport_3d_vmf_mesh import (
    bind_mvp_z_and_cutaway_3d, destroy_gl_batches_3d, draw_colored_layers_3d, draw_vmf_material_batches_3d,
    flush_canvas_uploads_3d, scene_objects_to_colored_3d, scene_props_to_colored_3d, scene_volumes_to_colored_3d,
    triangle_mesh_to_colored_3d,
)
from .z_cutaway_controller import ZCutawayState, mount_z_cutaway_button_3d
from .viewport_context_menu import RightClickGestureTracker
from .vmf_sculpt_tools_3d import VmfSculpt3DSessionController, format_vmf_paint_context_html, handle_vmf_canvas_press_3d, update_vmf_canvas_overlay_3d
from .vmf_viewport_3d_controller import (
    VmfSelection3DBridge, apply_vmf_preview_package_3d, apply_vmf_skybox_cubemap_3d, cancel_vmf_canvas_drag_3d,
    draw_canvas_marquee_3d, handle_canvas_shift_or_ctrl_press_3d, handle_canvas_wheel_3d,
    handle_vmf_canvas_active_drag_move_3d, handle_vmf_canvas_hover_move_3d, handle_vmf_canvas_release_3d,
    has_active_vmf_canvas_gesture_3d, pick_vmf_object_3d, pick_vmf_plane_z_3d, pick_vmf_surface_3d,
    pick_vmf_surface_hit_3d, reset_canvas_input_state_3d,
)
from .artillery_range_tool import ArtilleryRangeState, build_artillery_range_mesh_3d, draw_artillery_range_hud_3d
from .building_visualizer_tool import BuildingVisualizerState, build_building_visualizer_mesh_3d, draw_building_visualizer_hud_3d
from .mprefab_service import MPREFAB_GL_SCOPE
from .mprefab_viewport_bridge import MprefabViewportBridge3D, bind_mprefab_3d_signals, hit_test_mprefab_2d
from .prop_snap_controller_3d import PropSnapController3D, SnapMenuButton, is_ctrl_freehand_active
from .prop_picker_dialog import PropPickerDialog
from .structure_tool import StructureMeshBundle, TexturedStructureBatch, build_structure_ghost_mesh, build_structures_mesh, build_textured_structure_batches
from source.skybox_assets import gui_starter_profile
from source.terrain_appearance import sun_vector
from source.world_hull import HULL_CEILING_CLEARANCE_HU, HULL_FLOOR_CLEARANCE_HU

from .camera_3d import OrbitFlyCamera, intersect_heightfield, platform_fly_scancode_map, resolve_fly_action_from_scancode
from .cloud_sea_3d import cleanup_canvas_cloud_sea_gpu_cache, draw_canvas_cloud_sea_and_sky_props
from .accent_lights_3d import AccentLights3DState, bind_gpu_terrain_uniforms
from .gl_scene_3d import (
    COLOR_FRAG,
    COLOR_VERT,
    GLPropCache,
    GLPropInstanceCache,
    GLVmfMaterialBatch,
    GL_BLEND,
    GL_COLOR_BUFFER_BIT,
    GL_CULL_FACE,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_FLOAT,
    GL_LEQUAL,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_RGBA8,
    GL_SRC_ALPHA,
    GL_TEXTURE_CUBE_MAP_SEAMLESS,
    GL_TRIANGLES,
    GL_UNSIGNED_INT,
    HORIZON_FRAG,
    HORIZON_VERT,
    PROP_FRAG,
    PROP_INSTANCE_STRIDE,
    PROP_VERT,
    SKYBOX_BOUNDS_FRAG,
    SKYBOX_BOUNDS_VERT,
    SKY_FRAG,
    SKY_VERT,
    TERRAIN_FRAG,
    TERRAIN_VERT,
    VMF_MAT_FRAG,
    VMF_MAT_VERT,
    WATER_FRAG,
    WATER_VERT,
    source_angle_matrix_qmat3,
    upload_2d_texture,
    upload_skybox_cubemap,
)
from .gl_shadows_3d import (
    GLShadowMap,
    GL_POLYGON_OFFSET_FILL,
    GRASS_FRAG,
    GRASS_VERT,
    GrassTuftMesh,
    build_grass_tuft_mesh,
    compute_sun_light_mvp,
)
from .playtest_mode_3d import (
    PlaytestController3D,
    PlaytestModeBar,
    PlaytestTelemetryHud,
    build_tank_preview_mesh,
    build_vehicle_mdl_instances,
    draw_playtest_reticle,
)
from .playtest_spawn_3d import build_playtest_world_3d, default_playtest_spawn_3d, spawn_playtest_here_3d
from core.lane_geometry import bend_lane, simplify_route
from .map_layers import (
    DEFAULT_SNAP_GRID_HU,
    MapOverlayFlags,
    RulerMeasurement,
    SNAP_STEPS_HU,
    SnapMode,
    SymmetryMode,
    composite_terrain_overlays,
    measure_line_of_sight,
    probe_terrain_at,
    snap_point,
    symmetric_point,
    symmetric_yaw,
)
from .branding import ui_icon
from .map_overlay import (
    FixSymmetryMenuButton,
    TOOL_INFO,
    VIEW_3D,
    MapCursorHud,
    MapHint,
    MapToolOptionsBar,
    MapToolPalette,
    MapViewSwitch,
    add_popover_section,
    add_popover_toggle_row,
    terrain_shade_rgb,
)
from .selection_context_bar import describe_unified_selection_context, node_ramp_warning
from .tool_option_icons import format_delete_attached_routes_prompt, selection_display_label
from .mesh_3d import (
    ColoredMesh,
    HorizonTerrainMesh,
    PropMesh,
    SkyboxBoundsMesh,
    TerrainMesh,
    WaterMesh,
    build_brush_ring_mesh,
    build_gameplay_markers_mesh,
    build_horizon_mesh,
    build_polyline_ribbon_mesh,
    build_prop_mesh,
    reground_prop_mesh_in_aabb,
    build_routes_mesh,
    build_sightline_beam_mesh,
    build_skybox_bounds_mesh,
    build_terrain_mesh,
    build_textured_horizon_mesh,
    build_water_mesh,
)
from .ghost_gizmo_3d import GhostGizmoController3D, build_starter_scale_boxes_mesh, group_ghosts_for_render
from .pad_gizmo_3d import PAD_GIZMO_KINDS, PadGizmoController3D, tool_pad_preview_spec
from .project_controller import ProjectController
from .tools import EditorTool, Selection, SelectionKind
from .viewport_header_style import (
    ELEVATION_SCALE_OPTIONS,
    HEADER_GROUP_SPACING,
    ElevationScaleMenuRow,
    ElevationScaleWarningPill,
    StudioDropdownButton,
    ViewportHeaderBar,
    apply_header_control_height,
    build_viewport_3d_header_overflow,
    configure_viewport_header_bar,
    create_header_divider,
)
from .vpk_asset_worker import VpkGhostModelPrefetcher
from .walkability_view import walkability_overlay_options
from .map_zone_visuals import (
    MapZoneToolController3D,
    append_vmf_zone_volume_mesh,
    build_map_zones_mesh_3d,
    format_zone_tool_context_html,
    hit_test_map_zone,
)


_LOGICAL_ARROW_FLY_ACTIONS: dict[int, str] = {
    int(Qt.Key.Key_Up): "forward",
    int(Qt.Key.Key_Down): "back",
    int(Qt.Key.Key_Left): "left",
    int(Qt.Key.Key_Right): "right",
    int(Qt.Key.Key_Shift): "boost",
}

_LOGICAL_WASD_FLY_ACTIONS: dict[int, str] = {
    int(Qt.Key.Key_W): "forward",
    int(Qt.Key.Key_S): "back",
    int(Qt.Key.Key_A): "left",
    int(Qt.Key.Key_D): "right",
    int(Qt.Key.Key_Q): "down",
    int(Qt.Key.Key_E): "up",
}

_COMMAND_MODIFIERS = (
    Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.MetaModifier
)


def resolve_fly_action_for_key_event(event, *, platform: str | None = None) -> str | None:
    """Resolve a Qt key press/release event to a canonical 3D fly action.

    Uses physical hardware scancodes when ``event.nativeScanCode() > 0`` on
    platforms with a known scancode table (Windows / Linux) so QWERTY, QWERTZ,
    and AZERTY share the exact same physical movement block. Falls back to
    logical ``Qt.Key_W/A/S/D/Q/E`` when ``nativeScanCode() == 0`` (e.g.
    synthetic test events) or on unsupported platforms, and always supports
    arrow keys + Shift boost.
    """

    key = int(event.key())
    arrow_or_boost = _LOGICAL_ARROW_FLY_ACTIONS.get(key)
    if arrow_or_boost is not None:
        return arrow_or_boost

    scancode = int(event.nativeScanCode()) if hasattr(event, "nativeScanCode") else 0
    if scancode > 0 and platform_fly_scancode_map(platform) is not None:
        return resolve_fly_action_from_scancode(scancode, platform=platform)

    return _LOGICAL_WASD_FLY_ACTIONS.get(key)


def _qmat4(mat: np.ndarray) -> QMatrix4x4:
    """Convert a 4x4 row-major NumPy matrix to ``QMatrix4x4``."""

    return QMatrix4x4(*[float(v) for v in mat.ravel()])


def _parse_rgb_01(text: str, fallback: tuple[float, float, float]) -> tuple[float, float, float]:
    parts = text.split()
    if len(parts) < 3:
        return fallback
    try:
        return (
            max(0.0, min(1.0, float(parts[0]) / 255.0)),
            max(0.0, min(1.0, float(parts[1]) / 255.0)),
            max(0.0, min(1.0, float(parts[2]) / 255.0)),
        )
    except ValueError:
        return fallback


def _project_point_to_segment_2d(point: Point2D, a: Point2D, b: Point2D) -> tuple[Point2D, float]:
    dx, dy = b.x - a.x, b.y - a.y
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-9:
        return a, math.hypot(point.x - a.x, point.y - a.y)
    t = max(0.0, min(1.0, ((point.x - a.x) * dx + (point.y - a.y) * dy) / len_sq))
    proj = Point2D(a.x + t * dx, a.y + t * dy)
    return proj, math.hypot(point.x - proj.x, point.y - proj.y)


@dataclass
class _Bend3D:
    route: Route
    segment: int
    anchor: Point2D
    radius_hu: float
    points: tuple[Point2D, ...]


class _GLCanvas3D(QWidget):
    """Hardware-accelerated OpenGL renderer blitted via an offscreen GPU FBO (D-146/D-147).

    Using a private ``QOpenGLContext`` + ``QOffscreenSurface`` + ``QOpenGLFramebufferObject``
    instead of ``QOpenGLWidget`` keeps ``QMainWindow`` on a native opaque raster
    backingstore on Wayland/KWin, preventing EGL surface hijacking, flickering,
    black frames, and desktop-background alpha bleed-through while retaining full
    hardware GPU acceleration (~1–2 ms per frame).
    """

    hovered = Signal(object)           # TerrainProbe | None
    camera_changed = Signal()
    terrain_pressed = Signal(object, object, object)  # (Point2D, Qt.KeyboardModifier, Selection | None)
    terrain_dragged = Signal(object)           # Point2D
    terrain_released = Signal(object)          # Point2D | None
    terrain_hovered = Signal(object, object)   # (Point2D | None, Selection | None)
    empty_clicked = Signal()
    context_menu_requested = Signal(object, object)  # (QPoint global_pos, tuple[float, float, float] | None)
    # Wave-2 & Wave-3 non-destructive VMF overlay editing signals (D-161, D-162, VMF 1)
    vmf_object_selected = Signal(object)       # str | None
    vmf_face_picked = Signal(int, float, float, float, str)  # (side_id, x, y, z, surface_kind)
    vmf_io_target_picked = Signal(str)         # object_id (Visual 3D I/O Pipette)
    vmf_object_toggled = Signal(str)           # object_id (Shift-click)
    vmf_object_moved = Signal(str, float, float, float, bool)  # (object_id, x, y, z, record_history)
    vmf_entity_transform_preview = Signal(str, object, object, bool)  # (oid, origin, angles, record_history)
    vmf_place_requested = Signal(float, float, float)          # (x, y, z)
    vmf_mprefab_place_requested = Signal(str, float, float, float, float, float)  # (asset_id, x, y, z, yaw, z_off)
    vmf_structure_requested = Signal(str, float, float, float, float)  # (kind, x, y, z, yaw_deg)
    vmf_object_delete_requested = Signal(str)                  # object_id
    vmf_sculpt_dab = Signal(str, float, float, float, float, object, str)  # (mode, x, y, radius, strength, target_z, falloff)
    vmf_sculpt_stroke_preview = Signal(str, object, float, float, object, str)  # (mode, pts_xy, radius, strength, target_z, falloff)
    vmf_sculpt_committed = Signal()
    vmf_sculpt_cancelled = Signal()
    vmf_base_requested = Signal(str, float, float, float)      # (faction, x, y, z)
    vmf_resource_requested = Signal(float, float, float)       # (x, y, z)
    vmf_cordon_changed = Signal(object, bool)                  # (VmfCordonBox, record_history)
    vmf_build_plot_requested = Signal(float, float, float, float)  # (x, y, z, radius_hu)
    vmf_block_zone_box_requested = Signal(float, float, float, float, object, bool)  # (x0, y0, x1, y1, ref_z, full_height)
    vmf_block_zone_erase_requested = Signal(float, float, float, object)             # (x, y, radius_hu, ref_z)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.camera = OrbitFlyCamera()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

        self._gl_ctx: QOpenGLContext | None = None
        self._gl_surface: QOffscreenSurface | None = None
        self._gl_funcs = None
        self._gl_fbo: QOpenGLFramebufferObject | None = None
        self._gl_fbo_size: tuple[int, int] = (0, 0)
        self._gl_init_attempted = False
        self._gl_ready = False
        self._gl_error: str | None = None
        self._last_frame: QImage | None = None
        self._frame_dirty = True
        self._last_render_time: float = 0.0
        self._frame_timer = QTimer(self)
        self._frame_timer.setSingleShot(True)
        self._frame_timer.timeout.connect(self._flush_scheduled_frame)

        self._sky_prog: QOpenGLShaderProgram | None = None
        self._terrain_prog: QOpenGLShaderProgram | None = None
        self._horizon_prog: QOpenGLShaderProgram | None = None
        self._water_prog: QOpenGLShaderProgram | None = None
        self._prop_prog: QOpenGLShaderProgram | None = None
        self._color_prog: QOpenGLShaderProgram | None = None
        self._vmf_mat_prog: QOpenGLShaderProgram | None = None
        self._vmf_gl_batches: list[GLVmfMaterialBatch] = []
        self._pending_vmf_batches: tuple | None = None
        self._pending_vmf_batches_dirty: bool = False
        self._pending_vmf_disp_refresh: bool = False
        self._scene_disp_revision: int = -1
        self._scene_overlay_key: object | None = None
        self._selected_scene_object_id: str | None = None
        self._selected_scene_object_ids: tuple[str, ...] = ()
        self._vmf_has_textured_base: bool = False
        self._vmf_drag_object_id: str | None = None
        self._vmf_drag_last_xyz: tuple[float, float, float] | None = None
        self._vmf_sculpt = VmfSculpt3DSessionController()
        self._z_cutaway_state = ZCutawayState()
        self._selection_3d = VmfSelection3DBridge(self)
        self._vmf_block_box_start_xyz: tuple[float, float, float] | None = None
        self._vmf_block_box_curr_xyz: tuple[float, float, float] | None = None
        self._vmf_hover_xyz: tuple[float, float, float] | None = None
        self._vao: QOpenGLVertexArrayObject | None = None
        self._sky_vbo: QOpenGLBuffer | None = None

        self._terrain_vbo: QOpenGLBuffer | None = None
        self._terrain_ibo: QOpenGLBuffer | None = None
        self._terrain_index_count: int = 0
        self._base_tex: QOpenGLTexture | None = None
        self._overlay_tex: QOpenGLTexture | None = None
        self._has_overlay_tex: bool = False
        self._pre_lit: bool = False
        self.show_wireframe: bool = False
        self._retained_appearance_rgb: np.ndarray | None = None
        self._wireframe_grid_cells: tuple[float, float] = (64.0, 64.0)
        self._wireframe_tile_cells: tuple[float, float] = (8.0, 8.0)

        # True-to-game GPU resources (D-158)
        self._game_dir: Path | None = find_empires_game_dir()
        self._model_lib: GameModelLibrary | None = None
        self._prop_cache = GLPropCache()
        self._prop_instance_cache = GLPropInstanceCache()
        self._sky_cube_tex: QOpenGLTexture | None = None
        self._loaded_sky_key: tuple[str, str | None] | None = None
        self._pending_sky_cubemap: SkyboxCubemap | None = None
        self._pending_sky_dirty: bool = False

        self._gpu_terrain_ready: bool = False
        self._pending_gpu_assets: TerrainGPUAssets | None = None
        self._pending_gpu_dirty: bool = False
        self._deferred_gpu_grass_terrain: TerrainResult | None = None
        self._pending_splat_preview_rgba: np.ndarray | None = None
        self._cached_splat_rgba: np.ndarray | None = None
        self._cached_procedural_splat_rgba: np.ndarray | None = None
        self._gpu_main_tex0: QOpenGLTexture | None = None
        self._gpu_main_tex1: QOpenGLTexture | None = None
        self._gpu_path_tex0: QOpenGLTexture | None = None
        self._gpu_path_tex1: QOpenGLTexture | None = None
        self._gpu_sky_tex0: QOpenGLTexture | None = None
        self._gpu_sky_tex1: QOpenGLTexture | None = None
        self._gpu_splat_tex: QOpenGLTexture | None = None
        self._gpu_light_tex: QOpenGLTexture | None = None
        self._gpu_track_tex: QOpenGLTexture | None = None
        self._gpu_main_scale0: float = 1.0 / 512.0
        self._gpu_main_scale1: float = 1.0 / 512.0
        self._gpu_main_seamless0: int = 1
        self._gpu_main_seamless1: int = 1
        self._gpu_path_scale0: float = 1.0 / 512.0
        self._gpu_path_scale1: float = 1.0 / 512.0
        self._gpu_path_seamless0: int = 1
        self._gpu_path_seamless1: int = 1
        self._gpu_has_path: bool = False
        self._gpu_sky_scale0: float = 1.0 / 512.0
        self._gpu_sky_scale1: float = 1.0 / 512.0
        self._gpu_sun_rgb: tuple[float, float, float] = (1.0, 0.90, 0.72)
        self._gpu_sun_gain: float = 1.28
        self._gpu_ambient_rgb: tuple[float, float, float] = (0.64, 0.74, 0.84)
        self._gpu_ambient_gain: float = 0.75
        self._gpu_water_level: float | None = None
        # D-160: static external SceneBackend (e.g. read-only VMF 3D mesh) uploaded once.
        self._scene_backend: SceneBackend | None = None
        self._scene_inspection_layers: frozenset[str] = frozenset()
        self._scene_mesh_key: tuple[object, ...] | None = None
        self._gpu_water_tropical: bool = False
        self._world_size_hu: tuple[float, float] = (28672.0, 20480.0)

        self._horizon_vbo: QOpenGLBuffer | None = None
        self._horizon_vert_count: int = 0
        self._pending_horizon_mesh: HorizonTerrainMesh | None = None

        self._water_vbo: QOpenGLBuffer | None = None
        self._water_vert_count: int = 0
        self._water_tropical: bool = False
        self._pending_water_mesh: WaterMesh | None = None
        self._pending_water_dirty: bool = False

        self._skybox_bounds_prog: QOpenGLShaderProgram | None = None
        self._skybox_bounds_vbo: QOpenGLBuffer | None = None
        self._skybox_bounds_vert_count: int = 0
        self._pending_skybox_bounds_mesh: SkyboxBoundsMesh | None = None
        self._pending_skybox_bounds_dirty: bool = False
        self._vis_overlay = VisBlockerOverlayRenderer()
        self._leak_overlay = VmfLeakOverlayRenderer()
        self._io_overlay = VmfIoOverlayRenderer()
        self._vmf_vis_overlay = VmfVisOverlayRenderer()
        self._vmf_cordon_overlay = VmfCordonOverlay3DRenderer()
        self._vmf_structures_overlay = VmfStructuresOverlay3DRenderer()
        self._vmf_face_pick_active: bool = False
        self._vmf_io_pick_active: bool = False

        self._prop_instances_by_model: dict[str, list[PropInstance]] = {}
        self._gameplay_instances_by_model: dict[str, list[PropInstance]] = {}
        self._ghost_gizmo_3d = GhostGizmoController3D()
        self._mprefab_3d = MprefabViewportBridge3D()
        self._selected_mprefab_ids: frozenset[str] = frozenset()
        self._selected_vmf_refs: tuple[VmfSelectionRef, ...] = ()
        self._vmf_mirror_axis: Any = None
        self._sky_tree_instances_by_model: dict[str, list[PropInstance]] = {}
        self._playtest_vehicle_mdl_groups: dict[str, list[PropInstance]] = {}
        self._vmf_model_library: ScopedModelLibrary | GameModelLibrary | None = None
        self._start_time: float = time.monotonic()

        self._layer_vbos: dict[str, tuple[QOpenGLBuffer, int]] = {}

        self._pending_terrain_mesh: TerrainMesh | None = None
        self._pending_terrain_mark_shadows_dirty: bool = True
        self._pending_base_rgb: np.ndarray | None = None
        self._pending_overlay_rgba: np.ndarray | None = None
        self._pending_overlay_dirty: bool = False
        self._pending_colored: dict[str, ColoredMesh] = {}

        self.show_props = True
        self.show_routes = True
        self.show_markers = True
        self.show_horizon = True
        self.show_fog = True
        self.show_skybox = False
        self.show_vis_blockers = False
        self.show_shadows = True
        self.show_grass = True
        self.in_game_mode = False
        self._playtest_active = False
        self._playtest_mouselook_unlocked = False
        self._playtest_ignore_warp = False
        self._playtest_last_mouse: QPointF | None = None
        self.z_scale = 1.0
        self._shadow_map = GLShadowMap(); self._accent_lights = AccentLights3DState(); self._collision_ghost_3d = CollisionGhostRenderer3D(); self._transform_gizmo_3d = TransformGizmo3DController()
        self._shadow_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = ((-14336.0, -10240.0, -512.0), (14336.0, 10240.0, 2048.0))
        self._grass_prog: QOpenGLShaderProgram | None = None
        self._grass_vbo: QOpenGLBuffer | None = None
        self._grass_vert_count: int = 0
        self._grass_root_rgb: tuple[float, float, float] = (0.15, 0.29, 0.13)
        self._grass_tip_rgb: tuple[float, float, float] = (0.39, 0.57, 0.24)
        self._pending_grass_mesh: GrassTuftMesh | None = None
        self._pending_grass_dirty: bool = False
        self._sun_dir = np.array([0.5, -0.5, 0.7], dtype=np.float32)
        self._fog_color = (0.72, 0.78, 0.84)
        self._fog_color2 = (0.78, 0.82, 0.84)
        self._fog_dir = (0.707, -0.707, 0.0)
        self._fog_max_density = 0.70
        self._zenith_color = (0.28, 0.46, 0.74)
        self._sun_color, self._env_sun_enabled = (1.0, 0.94, 0.82), True
        self._fog_start = 8000.0
        self._fog_end = 42000.0

        self._terrain_result: TerrainResult | None = None
        self._edit_tool = EditorTool.SELECT
        self._overlay_flags = MapOverlayFlags()
        self._walkability_brush_mode: str = "block"
        self._claiming_left_drag = False
        self._empty_select_click = False
        self._object_at_world = None
        self._props: tuple[ManualProp, ...] = ()
        self._prop_placements: tuple[object, ...] = ()
        self._scene_state: ProjectState | None = None
        self._prop_mesh: PropMesh | None = None
        self._structure_bundle: StructureMeshBundle | None = None
        self._structures_by_id: dict[str, StructurePrefab] = {}
        self._selected_structure_ids: frozenset[str] = frozenset()
        self._structure_gl_batches: list[GLVmfMaterialBatch] = []
        self._pending_structure_batches: tuple[TexturedStructureBatch, ...] | None = None
        self._pending_structure_batches_dirty: bool = False
        self._structure_prop_instances_by_model: dict[str, list[PropInstance]] = {}
        self._grass_anchor_xy: tuple[float, float] | None = None
        self._grass_state_ref: ProjectState | None = None
        self._shadow_focus_cell: tuple[int, int, int] | None = None
        self._cached_horizon_key: tuple | None = None
        self._cached_horizon_terrain_ref: TerrainResult | None = None
        self._horizon_gen_id: int = 0
        self._horizon_thread: QThread | None = None
        self._horizon_worker: object | None = None
        self._horizon_cancel_event: Event | None = None
        self._retired_horizon_workers: list[tuple[QThread, object]] = []

        self._drag_mode: str | None = None
        self._last_pos: QPointF | None = None
        self._right_click_tracker = RightClickGestureTracker()
        self._alt_erase_tracker = RightClickGestureTracker()
        self._keys_down: set[str] = set()
        self._last_fly_time: float = 0.0
        self._fly_timer = QTimer(self)
        self._fly_timer.setInterval(16)
        self._fly_timer.timeout.connect(self._fly_step)

    def _monitor_refresh_hz(self) -> float:
        """Query the active monitor's refresh rate (Hz) so 3D rendering stays synced to the display."""

        screen = self.screen()
        if screen is None:
            app = QApplication.instance()
            screen = app.primaryScreen() if app is not None else None
        hz = float(screen.refreshRate()) if screen is not None else 60.0
        if not math.isfinite(hz) or hz < 24.0:
            return 60.0
        return max(30.0, min(240.0, hz))

    def _flush_scheduled_frame(self) -> None:
        if self._frame_dirty:
            super().update()

    # ------------------------------------------------------------ data setters
    def _refresh_terrain_overlay(self) -> None:
        if self._terrain_result is None:
            return
        be = self._scene_backend
        is_vmf = be is not None and not be.capabilities.supports_procedural_generation
        show_walk, include_auto = walkability_overlay_options(
            self._overlay_flags.walkability,
            self._edit_tool,
            self._walkability_brush_mode,
            is_vmf_mode=is_vmf,
            in_game_mode=self.in_game_mode,
        )
        eff = replace(self._overlay_flags, walkability=show_walk)
        self._pending_overlay_rgba = composite_terrain_overlays(
            self._terrain_result, eff, include_auto_walkable=include_auto
        )
        self._pending_overlay_dirty = True

    def set_edit_tool(self, tool: EditorTool, *, walkability_brush_mode: str | None = None) -> None:
        changed = (tool is not self._edit_tool) or (
            walkability_brush_mode is not None and walkability_brush_mode != self._walkability_brush_mode
        )
        self._edit_tool = tool
        if walkability_brush_mode is not None:
            self._walkability_brush_mode = walkability_brush_mode
        if changed and self._terrain_result is not None:
            self._refresh_terrain_overlay()
            self._mark_dirty_and_update()

    def set_tool_overlay_mesh(self, mesh: ColoredMesh | None) -> None:
        """Upload/clear transient 3D brush rings, route draft ribbons, or sightline beams."""

        if mesh is None:
            if "tool_overlay" not in self._pending_colored and self._layer_vbos.get("tool_overlay", (None, 0))[1] == 0:
                self.update()
                return
            mesh = ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        self._pending_colored["tool_overlay"] = mesh
        self.update()

    def set_tactical_overlay_mesh(self, mesh: ColoredMesh | None) -> None:
        """Upload/clear persistent 3D Building Visualizer and Artillery Range overlays."""

        if mesh is None:
            mesh = ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        self._pending_colored["tactical_overlay"] = mesh
        self.update()

    def set_playtest_vehicle_mesh(
        self,
        mesh: ColoredMesh | None,
        mdl_groups: dict[str, list[PropInstance]] | None = None,
    ) -> None:
        """Upload/clear the 3rd-person Empires vehicle MDL instances & fallback colored mesh."""

        self._playtest_vehicle_mdl_groups = dict(mdl_groups) if mdl_groups else {}
        if mesh is None:
            mesh = ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        self._pending_colored["playtest_vehicle"] = mesh
        if self.show_shadows and (self._playtest_vehicle_mdl_groups or mesh.vertex_count > 0):
            self._shadow_map.mark_dirty()
        self.update()

    def set_game_dir(self, game_dir: str | Path | None) -> None:
        """Override the Empires game directory used for skyboxes, GPU textures, and 3D MDL props."""

        self._game_dir = Path(game_dir).resolve() if game_dir is not None else None
        self._model_lib = None
        self._loaded_sky_key = None
        self._prop_cache.clear_staged(preserve_scopes=(MPREFAB_GL_SCOPE,))

    def _active_prop_scope(self) -> str:
        return (getattr(self._vmf_model_library, "scope_id", "") or "") if (self._scene_backend is not None and self._vmf_model_library is not None) else ""

    def has_cached_prop_model(self, model_path: str | None, skin: int = 0, *, scope: str | None = None) -> bool:
        eff_scope = self._active_prop_scope() if scope is None else scope
        return bool(model_path and self._prop_cache.has_model(model_path, scope=eff_scope, skin=skin))

    def cached_prop_model_bounds(self, model_path: str | None, skin: int = 0, *, scope: str | None = None):
        eff_scope = self._active_prop_scope() if scope is None else scope
        return self._prop_cache.get_cached_bounds(model_path, scope=eff_scope, skin=skin) if model_path else None

    def stage_parsed_prop_model(self, model_path: str, parsed, *, skin: int = 0, scope: str | None = None, force_replace: bool = False) -> None:
        eff_scope = self._active_prop_scope() if scope is None else scope
        self._prop_cache.stage_parsed_model(model_path, parsed, scope=eff_scope, skin=skin, force_replace=force_replace)
        self.update()

    def refresh_mprefab_render(self) -> None:
        has_cached = lambda mp, sk: self.has_cached_prop_model(mp, sk, scope=MPREFAB_GL_SCOPE)
        if self._scene_backend is not None and not self._scene_backend.capabilities.supports_procedural_generation:
            groups, fb = build_vmf_mprefab_placed_render_3d(
                self._scene_backend,
                selected_id=self._vmf_selected_mprefab_id,
                has_cached_fn=has_cached,
            )
            self._mprefab_3d.placed_mdl_groups = groups
            self._mprefab_3d.fallback_mesh = fb
            self._pending_colored["mprefabs"] = fb if fb is not None else ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
            self._mark_dirty_and_update()
            return
        field = self._terrain_result.heightfield if self._terrain_result is not None else None
        fb = self._mprefab_3d.sync_scene(self._scene_state, field, selected_ids=self._selected_mprefab_ids, has_cached_fn=has_cached)
        self._accent_lights.sync_scene(self._scene_state, field)
        self._pending_colored["mprefabs"] = fb if fb is not None else ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        self._mark_dirty_and_update()

    def _get_model_library(self) -> GameModelLibrary | ScopedModelLibrary | None:
        if self._scene_backend is not None and self._vmf_model_library is not None:
            return self._vmf_model_library
        if self._game_dir is None:
            return None
        if self._model_lib is None:
            try:
                self._model_lib = game_model_library(self._game_dir, max_texture_px=512)
            except Exception:
                self._model_lib = None
        return self._model_lib

    def set_preview_heightfield(
        self, preview_field: HeightField, *, mark_shadows_dirty: bool = False,
        affected_aabb: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Live-update the 3D terrain mesh VBO while sculpting (keeps GPU/retained textures active)."""
        self._pending_terrain_mesh = build_terrain_mesh(preview_field)
        self._pending_terrain_mark_shadows_dirty = bool(mark_shadows_dirty)
        if not self._gpu_terrain_ready:
            if self._retained_appearance_rgb is not None:
                self._pending_base_rgb, self._pre_lit = self._retained_appearance_rgb, True
            else:
                self._pending_base_rgb, self._pre_lit = np.ascontiguousarray(terrain_shade_rgb(preview_field.values)), False
        hw, hh = float(preview_field.world_width_hu) * 0.5, float(preview_field.world_height_hu) * 0.5
        max_z = float(preview_field.values.max())
        if self._structure_bundle is not None and self._structure_bundle.bounds.size > 0:
            max_z = max(max_z, float(self._structure_bundle.bounds[:, 1, 2].max()))
        self._shadow_bounds = ((-hw, -hh, float(preview_field.values.min())), (hw, hh, max_z))
        if self._scene_state is not None and self._prop_placements:
            self._prop_mesh = reground_prop_mesh_in_aabb(
                self._prop_mesh, preview_field, self._prop_placements, affected_aabb
            )
            if self._prop_mesh is not None:
                self._pending_colored["props"] = self._prop_mesh.mesh
            if self._game_dir is not None and self._prop_instances_by_model is not None:
                updated_groups, changed_models = reground_prop_instances_in_aabb(
                    self._scene_state, preview_field, gui_starter_profile(self._scene_state),
                    self._prop_placements, self._prop_instances_by_model, affected_aabb,
                )
                if updated_groups is not self._prop_instances_by_model:
                    self._prop_instances_by_model.clear()
                    self._prop_instances_by_model.update(updated_groups)
                if changed_models:
                    self._prop_instance_cache.invalidate_models(changed_models)
        if self._scene_state is not None and self._scene_state.mprefab_instances:
            mp_chg, mp_fb = self._mprefab_3d.reground_in_aabb(self._scene_state, preview_field, affected_aabb, selected_ids=self._selected_mprefab_ids, has_cached_fn=lambda mp, sk: self.has_cached_prop_model(mp, sk, scope=MPREFAB_GL_SCOPE))
            if mp_chg:
                self._prop_instance_cache.invalidate_models(mp_chg)
                self._pending_colored["mprefabs"] = mp_fb if mp_fb is not None else ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        if mark_shadows_dirty:
            self._shadow_map.mark_dirty()
        self.update()

    def update_splat_preview(self, splat_rgba: np.ndarray) -> None:
        """Fast GPU splat-only live update during 3D Texture-Alpha-Painting drag (zero scene rebuild)."""

        self._pending_splat_preview_rgba = np.ascontiguousarray(splat_rgba, dtype=np.uint8)
        self.update()

    @staticmethod
    def _build_vmf_preview_package_lazy(backend: SceneBackend, game_dir):
        from source.vmf_scene.vmf_preview_assets import build_vmf_preview_package

        return build_vmf_preview_package(backend, game_dir=game_dir, max_texture_px=512)

    @staticmethod
    def _build_vmf_prop_overlay_lazy(backend: SceneBackend, game_dir, model_library):
        from source.vmf_scene.vmf_preview_assets import build_vmf_prop_overlay

        return build_vmf_prop_overlay(backend, game_dir=game_dir, model_library=model_library)

    @property
    def _vmf_selected_mprefab_id(self) -> str | None:
        return next((r.item_id for r in self._selected_vmf_refs if r.kind == "mprefab"), None)

    def set_scene_backend(
        self, backend: SceneBackend | None, inspection_layers: frozenset[str] = frozenset(), *,
        reset_camera: bool = False, selected_object_id: str | None = None,
        selected_object_ids: tuple[str, ...] = (), selected_refs: tuple[VmfSelectionRef, ...] | None = None,
        preview_package=None,
    ) -> None:
        """Upload a ``SceneBackend`` 3D scene once to GPU; overlay edits update props/zones only."""
        sync_canvas_scene_backend_3d(
            self, backend, inspection_layers, reset_camera=reset_camera,
            selected_object_id=selected_object_id, selected_object_ids=selected_object_ids,
            selected_refs=selected_refs, preview_package=preview_package,
            build_preview_package_fn=self._build_vmf_preview_package_lazy,
            build_prop_overlay_fn=self._build_vmf_prop_overlay_lazy,
        )

    _triangle_mesh_to_colored = staticmethod(triangle_mesh_to_colored_3d)
    _append_aabb_box = staticmethod(append_aabb_box)
    _scene_objects_to_colored = staticmethod(scene_objects_to_colored_3d)
    _scene_props_to_colored = staticmethod(scene_props_to_colored_3d)

    def _scene_zones_and_selection_to_colored(
        self, backend: SceneBackend, selected_object_id: str | None, selected_object_ids: tuple[str, ...] = (),
    ) -> ColoredMesh:
        return build_vmf_zones_and_selection_mesh(backend, selected_object_id, selected_object_ids, selected_refs=self._selected_vmf_refs)

    _scene_volumes_to_colored = staticmethod(scene_volumes_to_colored_3d)

    def _make_horizon_key(
        self, state: ProjectState, terrain: TerrainResult, profile, *, include_water: bool
    ) -> tuple[object, ...]:
        return (
            id(terrain),
            state.seed,
            state.border_style,
            state.terrain_settings.style,
            (round(state.be_base.x, 1), round(state.be_base.y, 1)) if state.be_base is not None else None,
            (round(state.nf_base.x, 1), round(state.nf_base.y, 1)) if state.nf_base is not None else None,
            state.textures,
            self._game_dir,
            bool(include_water),
            bool(getattr(state, "skybox_3d_enabled", True)),
            round(float(getattr(state, "skybox_3d_ridge_scale", 1.0)), 3),
            int(getattr(state, "skybox_3d_inner_power", 3)),
            round(float(profile.prop_density), 3),
            resolve_ecology_key(state, profile),
        )

    def set_scene(
        self, state: ProjectState, terrain: TerrainResult | None, appearance_rgb: np.ndarray | None,
        overlay_flags: MapOverlayFlags, props: tuple[ManualProp, ...], *,
        reset_camera: bool = False, prop_placements: tuple[object, ...] | None = None,
    ) -> None:
        self._deferred_gpu_grass_terrain = None
        self._terrain_result = terrain
        self._props = props
        placements = tuple(prop_placements) if prop_placements is not None else tuple(props)
        self._prop_placements = placements
        self.show_skybox = bool(overlay_flags.skybox)
        self.show_vis_blockers = bool(overlay_flags.vis_blockers)
        self.show_props = bool(overlay_flags.props)
        if terrain is None:
            self._vis_overlay.clear()
            self._scene_state = None
            self._prop_placements = ()
            self._terrain_index_count = 0
            self._cached_horizon_key = None
            self._cached_horizon_terrain_ref = None
            self._prop_mesh = None
            self._prop_instances_by_model = {}
            self._gameplay_instances_by_model = {}
            self._sky_tree_instances_by_model = {}
            self.update()
            return
        if state.terrain_result is not terrain:
            # A pending edit carries no terrain: without it water level and open sea edges would be lost.
            state = replace(state, terrain_result=terrain)
        self._scene_state = state
        field = terrain.heightfield
        self._world_size_hu = (float(field.world_width_hu), float(field.world_height_hu))
        profile = gui_starter_profile(state)
        self._update_atmosphere(profile, state=state, field=field)
        self._accent_lights.sync_scene(state, field)

        self._pending_terrain_mesh = build_terrain_mesh(field)
        self._pending_terrain_mark_shadows_dirty = True
        if appearance_rgb is not None:
            self._pending_base_rgb = np.ascontiguousarray(appearance_rgb)
            self._pre_lit = True
        else:
            self._pending_base_rgb = np.ascontiguousarray(terrain_shade_rgb(field.values))
            self._pre_lit = False

        self._overlay_flags = overlay_flags
        self._refresh_terrain_overlay()

        # Load true-to-game skybox cubemap, GPU terrain textures, reflective water & StudioMDL props (D-158)
        sky_key = (profile.skyname, state.skybox.panorama_sha256 if state.skybox is not None else None)
        if sky_key != self._loaded_sky_key:
            self._loaded_sky_key = sky_key
            self._pending_sky_cubemap = load_skybox_cubemap(state, profile, self._game_dir, max_face_px=512)
            self._pending_sky_dirty = True

        gpu_assets = build_terrain_gpu_assets(
            state, terrain, profile, self._game_dir,
            placements=placements, control_size_px=1024, max_texture_px=1024,
        )
        self._pending_gpu_assets = gpu_assets
        self._pending_gpu_dirty = True
        self._pending_splat_preview_rgba = None
        self._cached_splat_rgba = gpu_assets.splat_rgba if gpu_assets is not None else None
        self._cached_procedural_splat_rgba = None

        water_mesh = build_water_mesh(state, field)
        self._pending_water_mesh = water_mesh
        self._pending_water_dirty = True

        half_x = float(field.world_width_hu) * 0.5
        half_y = float(field.world_height_hu) * 0.5
        min_z = float(field.values.min())
        max_z = float(field.values.max())
        self._shadow_bounds = ((-half_x, -half_y, min_z), (half_x, half_y, max_z))
        self._shadow_map.mark_dirty()
        floor_z = min_z - HULL_FLOOR_CLEARANCE_HU
        ceil_z = max_z + HULL_CEILING_CLEARANCE_HU
        self._pending_skybox_bounds_mesh = build_skybox_bounds_mesh(
            [(( -half_x, -half_y, floor_z), (half_x, half_y, ceil_z))]
        )
        self._pending_skybox_bounds_dirty = True
        self.show_skybox = bool(overlay_flags.skybox)
        self._vis_overlay.sync_scene(state, terrain, visible=self.show_vis_blockers)

        horizon_key = self._make_horizon_key(state, terrain, profile, include_water=(water_mesh is None))
        if horizon_key != self._cached_horizon_key:
            self._cached_horizon_key = horizon_key
            self._cached_horizon_terrain_ref = terrain
            self._start_horizon_build(
                horizon_key=horizon_key, state=state, terrain=terrain,
                profile=profile, include_water=(water_mesh is None),
            )
        self._prop_mesh = build_prop_mesh(field, placements)
        self._pending_colored["props"] = self._prop_mesh.mesh
        self._structures_by_id = {s.structure_id: s for s in state.structures}
        valid_sel_ids = frozenset(sid for sid in self._selected_structure_ids if sid in self._structures_by_id)
        self._selected_structure_ids = valid_sel_ids
        self._structure_bundle = build_structures_mesh(
            state.structures, field, selected_ids=valid_sel_ids, water_level_hu=terrain.water_level_hu,
        )
        self._pending_colored["structures"] = self._structure_bundle.mesh
        tex_batches, struct_props = build_textured_structure_batches(
            state.structures, field, self._game_dir, selected_ids=valid_sel_ids, water_level_hu=terrain.water_level_hu,
        )
        self._pending_structure_batches = tex_batches
        self._pending_structure_batches_dirty = True
        self._structure_prop_instances_by_model = struct_props
        if self._structure_bundle.bounds.size > 0:
            s_max_z = float(self._structure_bundle.bounds[:, 1, 2].max())
            if s_max_z > max_z:
                max_z = s_max_z
                self._shadow_bounds = ((-half_x, -half_y, min_z), (half_x, half_y, max_z))

        self._grass_state_ref = state
        self._grass_anchor_xy = None
        excl_zones = tuple(z for z in state.prop_zones if z.kind == PropZoneKind.EXCLUSION)
        self._pending_grass_mesh = build_grass_tuft_mesh(
            field, style=state.terrain_settings.style, water_level_hu=terrain.water_level_hu, seed=state.seed,
            splat_rgba=self._cached_splat_rgba, structures=state.structures, exclusion_zones=excl_zones,
            erase_strokes=state.foliage_erase_strokes, textures=state.textures,
        )
        self._pending_grass_dirty = True

        # Always resolve editable starter buildings (pure heightfield math, 0 disk I/O)
        starter_boxes = self._ghost_gizmo_3d.set_starter_records(
            resolve_starter_building_previews(state, field, profile)
        )
        grouped_props: dict[str, list[PropInstance]] = {}
        grouped_gameplay: dict[str, list[PropInstance]] = {}
        if self._game_dir is not None:
            for inst in resolve_prop_instances(state, field, profile, placements):
                grouped_props.setdefault(inst.model_path, []).append(inst)
            for inst in resolve_gameplay_model_instances(state, field, profile):
                grouped_gameplay.setdefault(inst.model_path, []).append(inst)
        self._prop_instances_by_model = grouped_props
        self._gameplay_instances_by_model = grouped_gameplay
        mp_fb = self._mprefab_3d.sync_scene(state, field, selected_ids=self._selected_mprefab_ids, has_cached_fn=lambda mp, sk: self.has_cached_prop_model(mp, sk, scope=MPREFAB_GL_SCOPE))
        self._pending_colored["mprefabs"] = mp_fb if mp_fb is not None else ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        self._pending_colored["markers"] = build_gameplay_markers_mesh(
            state,
            field,
            include_scale_boxes=not bool(grouped_gameplay),
            starter_scale_boxes=build_starter_scale_boxes_mesh(starter_boxes) if not grouped_gameplay else None,
        )
        self._pending_colored["routes"] = build_routes_mesh(state, field)

        if reset_camera:
            mean_z = float(np.median(field.values))
            self.camera.preset_overview(field.world_width_hu, field.world_height_hu, mean_z * self.z_scale)
            self.camera_changed.emit()
        self.update()

    def apply_sculpt_fast_update(
        self, state: ProjectState, terrain: TerrainResult, overlay_flags: MapOverlayFlags,
        props: tuple[ManualProp, ...], prop_placements: tuple[object, ...] | None = None,
        *, affected_aabb: tuple[float, float, float, float] | None, border_changed: bool,
    ) -> None:
        """Incremental post-sculpt 3D refresh: updates mesh/local props now, defers 1024px GPU splat & grass."""
        if state.terrain_result is not terrain:
            state = replace(state, terrain_result=terrain)
        field = terrain.heightfield
        placements = tuple(prop_placements) if prop_placements is not None else tuple(props)
        profile = gui_starter_profile(state)
        self._terrain_result = terrain
        self._scene_state = state
        self._grass_state_ref = state
        self._props = props
        self._prop_placements = placements
        self.show_skybox, self.show_vis_blockers, self.show_props = bool(overlay_flags.skybox), bool(overlay_flags.vis_blockers), bool(overlay_flags.props)
        self._vis_overlay.sync_scene(state, terrain, visible=self.show_vis_blockers)
        self._pending_terrain_mesh = build_terrain_mesh(field)
        self._pending_terrain_mark_shadows_dirty = True
        if not self._gpu_terrain_ready:
            if self._retained_appearance_rgb is not None:
                self._pending_base_rgb, self._pre_lit = self._retained_appearance_rgb, True
            else:
                self._pending_base_rgb, self._pre_lit = np.ascontiguousarray(terrain_shade_rgb(field.values)), False
        half_x, half_y = float(field.world_width_hu) * 0.5, float(field.world_height_hu) * 0.5
        min_z, max_z = float(field.values.min()), float(field.values.max())
        if self._structure_bundle is not None and self._structure_bundle.bounds.size > 0:
            max_z = max(max_z, float(self._structure_bundle.bounds[:, 1, 2].max()))
        self._shadow_bounds = ((-half_x, -half_y, min_z), (half_x, half_y, max_z))
        self._shadow_map.mark_dirty()
        count_changed = self._prop_mesh is None or len(placements) != len(self._prop_mesh.bounds)
        if count_changed:
            self._prop_mesh = build_prop_mesh(field, placements)
        elif affected_aabb is not None:
            self._prop_mesh = reground_prop_mesh_in_aabb(self._prop_mesh, field, placements, affected_aabb)
        if self._prop_mesh is not None:
            self._pending_colored["props"] = self._prop_mesh.mesh
        if self._game_dir is not None and (count_changed or affected_aabb is not None):
            updated_groups, changed_models = reground_prop_instances_in_aabb(
                state, field, profile, placements, self._prop_instances_by_model,
                None if count_changed else affected_aabb,
            )
            if updated_groups is not self._prop_instances_by_model:
                self._prop_instances_by_model = updated_groups
            if changed_models:
                self._prop_instance_cache.invalidate_models(changed_models)
        if state.mprefab_instances:
            mp_chg, mp_fb = self._mprefab_3d.reground_in_aabb(state, field, None if count_changed else affected_aabb, selected_ids=self._selected_mprefab_ids, has_cached_fn=lambda mp, sk: self.has_cached_prop_model(mp, sk, scope=MPREFAB_GL_SCOPE))
            if mp_chg:
                self._prop_instance_cache.invalidate_models(mp_chg)
                self._pending_colored["mprefabs"] = mp_fb if mp_fb is not None else ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        water_mesh = build_water_mesh(state, field) if terrain.water_level_hu is not None else None
        if terrain.water_level_hu is not None:
            self._pending_water_mesh = water_mesh
            self._pending_water_dirty = True
        if border_changed:
            hkey = self._make_horizon_key(state, terrain, profile, include_water=(water_mesh is None))
            self._cached_horizon_key = hkey
            self._cached_horizon_terrain_ref = terrain
            self._start_horizon_build(
                horizon_key=hkey, state=state, terrain=terrain, profile=profile, include_water=(water_mesh is None),
            )
        else:
            self._cached_horizon_terrain_ref = terrain
            if self._cached_horizon_key is not None:
                self._cached_horizon_key = (id(terrain), *self._cached_horizon_key[1:])
        starter_boxes = self._ghost_gizmo_3d.set_starter_records(
            resolve_starter_building_previews(state, field, profile)
        )
        if self._game_dir is not None:
            grouped_gameplay_fast: dict[str, list[PropInstance]] = {}
            for inst in resolve_gameplay_model_instances(state, field, profile):
                grouped_gameplay_fast.setdefault(inst.model_path, []).append(inst)
            self._gameplay_instances_by_model = grouped_gameplay_fast
        self._overlay_flags = overlay_flags
        self._refresh_terrain_overlay()
        self._pending_colored["markers"] = build_gameplay_markers_mesh(
            state,
            field,
            include_scale_boxes=not bool(self._gameplay_instances_by_model),
            starter_scale_boxes=(
                build_starter_scale_boxes_mesh(starter_boxes) if not self._gameplay_instances_by_model else None
            ),
        )
        self._pending_colored["routes"] = build_routes_mesh(state, field)
        self._deferred_gpu_grass_terrain = terrain
        self.update()

    def apply_deferred_gpu_and_grass(
        self, terrain: TerrainResult, gpu_assets: TerrainGPUAssets | None, grass_mesh: GrassTuftMesh | None,
    ) -> None:
        """Apply background-computed GPU splat/textures and grass tufts if still displaying ``terrain``."""
        if self._scene_backend is not None or self._terrain_result is not terrain:
            return
        self._pending_gpu_assets = gpu_assets
        self._pending_gpu_dirty = True
        self._pending_splat_preview_rgba = None
        self._cached_splat_rgba = gpu_assets.splat_rgba if gpu_assets is not None else None
        self._cached_procedural_splat_rgba = None
        self._pending_grass_mesh = grass_mesh
        self._pending_grass_dirty = True
        self._grass_anchor_xy = None
        self._deferred_gpu_grass_terrain = None
        self.update()

    def _start_horizon_build(
        self,
        *,
        horizon_key: tuple[object, ...],
        state: ProjectState,
        terrain: TerrainResult,
        profile,
        include_water: bool,
    ) -> None:
        from .horizon_worker import HorizonBuildRequest, HorizonBuildWorker, compute_horizon_build

        self._horizon_gen_id += 1
        gen_id = self._horizon_gen_id
        if self._horizon_cancel_event is not None:
            self._horizon_cancel_event.set()
        cancel_ev = Event()
        self._horizon_cancel_event = cancel_ev
        req = HorizonBuildRequest(
            generation_id=gen_id,
            horizon_key=horizon_key,
            state=state,
            terrain=terrain,
            profile=profile,
            game_dir=self._game_dir,
            include_water=include_water,
            cancel_event=cancel_ev,
        )
        app = QApplication.instance()
        is_offscreen = app is None or QApplication.platformName().lower() == "offscreen" or (self.parentWidget() is None and not self.isVisible())
        if is_offscreen:
            result = compute_horizon_build(req)
            if result is not None:
                self._apply_horizon_build(result)
            return

        if self._horizon_thread is not None and self._horizon_worker is not None:
            self._retired_horizon_workers.append((self._horizon_thread, self._horizon_worker))
        worker = HorizonBuildWorker(req)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.ready.connect(self._on_horizon_build_ready, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(lambda t=thread, w=worker: self._on_horizon_thread_finished(t, w), Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._horizon_worker = worker
        self._horizon_thread = thread
        thread.start()

    def _apply_horizon_build(self, result) -> None:
        self._pending_horizon_mesh = result.tex_horizon
        self._pending_colored["horizon"] = result.colored_horizon
        self._sky_tree_instances_by_model = result.sky_tree_instances
        self._mark_dirty_and_update()

    def _on_horizon_build_ready(self, result) -> None:
        if result.request.generation_id != self._horizon_gen_id:
            return
        if self._scene_backend is not None or self._terrain_result is not result.request.terrain:
            return
        self._apply_horizon_build(result)

    def _on_horizon_thread_finished(self, thread: QThread, worker: object) -> None:
        if self._horizon_thread is thread:
            self._horizon_thread = None
            self._horizon_worker = None
        self._retired_horizon_workers = [
            pair for pair in self._retired_horizon_workers if pair[0] is not thread
        ]

    def _shutdown_horizon_workers(self) -> None:
        self._horizon_gen_id += 1
        if self._horizon_cancel_event is not None:
            self._horizon_cancel_event.set()
        threads: list[QThread] = []
        if self._horizon_thread is not None:
            threads.append(self._horizon_thread)
        for t, _w in self._retired_horizon_workers:
            if t not in threads:
                threads.append(t)
        for t in threads:
            if t.isRunning():
                t.quit()
                t.wait(3000)
        self._horizon_thread = None
        self._horizon_worker = None
        self._retired_horizon_workers.clear()

    def update_props_only(
        self, state: ProjectState, terrain: TerrainResult, props: tuple[ManualProp, ...],
        *, prop_placements: tuple[object, ...] | None = None,
    ) -> None:
        """Fast incremental prop update when Stage B props arrive for the active terrain."""

        if self._scene_backend is not None or self._terrain_result is not terrain:
            return
        if state.terrain_result is not terrain:
            state = replace(state, terrain_result=terrain)
        field = terrain.heightfield
        profile = gui_starter_profile(state)
        placements = tuple(prop_placements) if prop_placements is not None else tuple(props)
        self._scene_state = state
        self._props = tuple(props)
        self._prop_placements = placements
        self._prop_mesh = build_prop_mesh(field, placements)
        self._pending_colored["props"] = self._prop_mesh.mesh
        grouped_props: dict[str, list[PropInstance]] = {}
        if self._game_dir is not None:
            for inst in resolve_prop_instances(state, field, profile, placements):
                grouped_props.setdefault(inst.model_path, []).append(inst)
            gpu_assets = build_terrain_gpu_assets(
                state, terrain, profile, self._game_dir,
                placements=placements, control_size_px=1024, max_texture_px=1024,
            )
            if gpu_assets is not None:
                self._pending_gpu_assets = gpu_assets
                self._pending_gpu_dirty = True
                self._cached_splat_rgba = gpu_assets.splat_rgba
        self._prop_instances_by_model = grouped_props
        self._shadow_map.mark_dirty()
        self._mark_dirty_and_update()

    def set_selected_structures(self, selected_ids: frozenset[str]) -> None:
        """Update 3D golden selection highlight on placed structures without rebuilding terrain."""

        norm = frozenset(selected_ids)
        if norm == self._selected_structure_ids:
            return
        self._selected_structure_ids = norm
        if self._terrain_result is None or self._grass_state_ref is None or self._scene_backend is not None:
            return
        state = self._grass_state_ref
        field = self._terrain_result.heightfield
        water_z = self._terrain_result.water_level_hu
        self._structure_bundle = build_structures_mesh(
            state.structures,
            field,
            selected_ids=norm,
            water_level_hu=water_z,
        )
        self._pending_colored["structures"] = self._structure_bundle.mesh
        tex_batches, struct_props = build_textured_structure_batches(
            state.structures,
            field,
            self._game_dir,
            selected_ids=norm,
            water_level_hu=water_z,
        )
        self._pending_structure_batches = tex_batches
        self._pending_structure_batches_dirty = True
        self._structure_prop_instances_by_model = struct_props
        self._mark_dirty_and_update()

    def set_appearance_rgb(self, rgb: np.ndarray | None, terrain: TerrainResult | None) -> None:
        if terrain is None or terrain is not self._terrain_result:
            return
        if rgb is not None:
            arr = np.ascontiguousarray(rgb)
            self._retained_appearance_rgb = arr
            if self._scene_backend is not None:
                return
            self._pending_base_rgb = arr
            self._pre_lit = True
        else:
            self._retained_appearance_rgb = None
            if self._scene_backend is not None:
                return
            self._pending_base_rgb = np.ascontiguousarray(terrain_shade_rgb(terrain.heightfield.values))
            self._pre_lit = False
        self.update()

    def set_overlay_flags(self, flags: MapOverlayFlags, *, walkability_brush_mode: str | None = None) -> None:
        self._overlay_flags = flags
        if walkability_brush_mode is not None:
            self._walkability_brush_mode = walkability_brush_mode
        self.show_skybox = bool(flags.skybox)
        self.show_vis_blockers = bool(flags.vis_blockers)
        self.show_props = bool(flags.props)
        self._vis_overlay.sync_scene(self._scene_state, self._terrain_result, visible=self.show_vis_blockers)
        if self._terrain_result is None:
            self._mark_dirty_and_update()
            return
        self._refresh_terrain_overlay()
        self._mark_dirty_and_update()

    def _update_atmosphere(
        self,
        profile: EmpiresStarterProfile,
        *,
        state: ProjectState | None = None,
        field: HeightField | None = None,
    ) -> None:
        from core.skybox_settings import (
            DEFAULT_FOG_MAX_DENSITY,
            clamp_fog_max_density,
            derive_secondary_fog_color,
            sun_fog_direction,
        )
        from core.terrain.skybox_ring import SkyboxRingSettings
        from source.compiler.lighting import (
            compute_dynamic_skybox_fog_distances,
            compute_valley_sun_angles,
            resolve_skybox_horizon_color,
        )
        from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE

        eff_pitch = float(profile.sun_pitch_degrees)
        eff_yaw = float(profile.sun_yaw_degrees)
        if (
            state is not None
            and state.be_base is not None
            and state.nf_base is not None
            and math.isclose(eff_pitch, DEFAULT_EMPIRES_STARTER_PROFILE.sun_pitch_degrees, abs_tol=1e-6)
            and math.isclose(eff_yaw, DEFAULT_EMPIRES_STARTER_PROFILE.sun_yaw_degrees, abs_tol=1e-6)
        ):
            eff_pitch, eff_yaw = compute_valley_sun_angles(
                ((float(state.be_base.x), float(state.be_base.y)), (float(state.nf_base.x), float(state.nf_base.y)))
            )
            eff_profile = replace(profile, sun_pitch_degrees=eff_pitch, sun_yaw_degrees=eff_yaw)
        else:
            eff_profile = profile

        sv = sun_vector(eff_profile)
        self._sun_dir = np.array([sv[0], sv[1], max(sv[2], 0.08)], dtype=np.float32)
        self._sun_dir /= float(np.linalg.norm(self._sun_dir))
        self._shadow_map.mark_dirty()

        if profile.fog_color == DEFAULT_EMPIRES_STARTER_PROFILE.fog_color:
            fog_str = resolve_skybox_horizon_color(profile.skyname, fallback=profile.fog_color)
        else:
            fog_str = profile.fog_color
        fog2_str = getattr(profile, "fog_color2", None) or derive_secondary_fog_color(fog_str, sun_light=profile.sun_light)
        self._fog_color = _parse_rgb_01(fog_str, (0.72, 0.78, 0.84))
        self._fog_color2 = _parse_rgb_01(fog2_str, self._fog_color)
        fog_dir_parts = [float(v) for v in sun_fog_direction(eff_yaw).split()[:3]]
        f_len = math.sqrt(sum(v * v for v in fog_dir_parts)) or 1.0
        self._fog_dir = (fog_dir_parts[0] / f_len, fog_dir_parts[1] / f_len, fog_dir_parts[2] / f_len)
        self._fog_max_density = float(clamp_fog_max_density(getattr(profile, "fog_max_density", DEFAULT_FOG_MAX_DENSITY)))
        self._env_sun_enabled = bool(profile.env_sun_enabled)

        amb = _parse_rgb_01(profile.ambient_light, (0.62, 0.72, 0.84))
        self._zenith_color = (max(0.08, amb[0] * 0.55), max(0.14, amb[1] * 0.72), min(1.0, max(0.28, amb[2] * 0.96)))
        self._sun_color = _parse_rgb_01(profile.sun_light, (1.0, 0.94, 0.82))
        if getattr(profile, "preserve_fog_distances", False):
            self._fog_start = float(profile.sky_fog_start_hu) if profile.sky_fog_start_hu is not None else float(profile.fog_start_hu)
            self._fog_end = float(profile.sky_fog_end_hu) if profile.sky_fog_end_hu is not None else float(profile.fog_end_hu)
        elif field is not None and profile.enable_3d_skybox:
            ring_cfg = SkyboxRingSettings()
            hx, hy = field.world_width_hu * 0.5, field.world_height_hu * 0.5
            ov = min(float(ring_cfg.inner_overlap_hu), hx * 0.25, hy * 0.25)
            dyn_s, dyn_e = compute_dynamic_skybox_fog_distances(
                field.world_width_hu, field.world_height_hu, (hx - ov) + ring_cfg.total_reach_hu,
                (hy - ov) + ring_cfg.total_reach_hu, base_fog_start_hu=float(profile.fog_start_hu), base_fog_end_hu=float(profile.fog_end_hu),
            )
            self._fog_start = float(profile.sky_fog_start_hu) if profile.sky_fog_start_hu is not None else dyn_s
            self._fog_end = float(profile.sky_fog_end_hu) if profile.sky_fog_end_hu is not None else dyn_e
        else:
            self._fog_start = max(4000.0, float(profile.fog_start_hu))
            self._fog_end = max(self._fog_start + 8000.0, float(profile.fog_end_hu))

    def effective_cutaway_z(self) -> float | None: return self._z_cutaway_state.effective_cut_z()
    def set_z_cutaway_state(self, state: ZCutawayState) -> None:
        if state != self._z_cutaway_state:
            self._z_cutaway_state = state; self._mark_dirty_and_update()
    # ------------------------------------------------------------ OpenGL offscreen GPU lifecycle
    def _mark_dirty_and_update(self) -> None:
        self._frame_dirty = True
        self.update()

    def _compile_program(self, vert_src: str, frag_src: str) -> QOpenGLShaderProgram | None:
        prog = QOpenGLShaderProgram(self)
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, vert_src):
            return None
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, frag_src):
            return None
        if not prog.link():
            return None
        return prog

    def _ensure_gl(self) -> bool:
        if self._gl_ready:
            return True
        if self._gl_init_attempted:
            return False
        self._gl_init_attempted = True
        app = QApplication.instance()
        if app is not None and app.platformName() == "offscreen":
            self._gl_error = "OpenGL disabled in offscreen test platform"
            return False
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setAlphaBufferSize(0)
        ctx = QOpenGLContext(self)
        ctx.setFormat(fmt)
        if not ctx.create():
            self._gl_error = "Could not create OpenGL 3.3 context"
            return False
        surface = QOffscreenSurface()
        surface.setFormat(ctx.format())
        surface.create()
        if not surface.isValid() or not ctx.makeCurrent(surface):
            surface.destroy()
            self._gl_error = "Could not activate offscreen OpenGL surface"
            return False
        try:
            prof = QOpenGLVersionProfile()
            prof.setVersion(3, 3)
            prof.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
            funcs = QOpenGLVersionFunctionsFactory.get(prof, ctx)
            if funcs is None or not funcs.initializeOpenGLFunctions():
                self._gl_error = "Could not load OpenGL 3.3 Core functions"
                return False
            self._sky_prog = self._compile_program(SKY_VERT, SKY_FRAG)
            self._terrain_prog = self._compile_program(TERRAIN_VERT, TERRAIN_FRAG)
            self._horizon_prog = self._compile_program(HORIZON_VERT, HORIZON_FRAG)
            self._water_prog = self._compile_program(WATER_VERT, WATER_FRAG)
            if self._water_prog is not None:
                # OpenGL 3.3 Core forbids samplerCube (uSkyCube) and sampler2D (uShadowMap) sharing
                # default texture unit 0 (causes GL_INVALID_OPERATION when shadows or skybox are off).
                self._water_prog.bind()
                funcs.glUniform1i(self._water_prog.uniformLocation("uSkyCube"), 0)
                funcs.glUniform1i(self._water_prog.uniformLocation("uShadowMap"), 1)
                self._water_prog.release()
            self._prop_prog = self._compile_program(PROP_VERT, PROP_FRAG)
            self._color_prog = self._compile_program(COLOR_VERT, COLOR_FRAG)
            self._vmf_mat_prog = self._compile_program(VMF_MAT_VERT, VMF_MAT_FRAG)
            self._skybox_bounds_prog = self._compile_program(SKYBOX_BOUNDS_VERT, SKYBOX_BOUNDS_FRAG)
            self._grass_prog = self._compile_program(GRASS_VERT, GRASS_FRAG)
            self._shadow_map.initialize(self, funcs)
            if not (
                self._sky_prog
                and self._terrain_prog
                and self._horizon_prog
                and self._water_prog
                and self._prop_prog
                and self._color_prog
                and self._vmf_mat_prog
                and self._skybox_bounds_prog
            ):
                self._gl_error = "GLSL shader compilation failed"
                return False
            funcs.glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS)
            vao = QOpenGLVertexArrayObject(self)
            if not vao.create():
                self._gl_error = "Could not create OpenGL VAO"
                return False
            vao.bind()
            quad = np.array(
                [-1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, 1.0],
                dtype=np.float32,
            )
            sky_vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            sky_vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            if not sky_vbo.create():
                vao.release()
                self._gl_error = "Could not create OpenGL sky buffer"
                return False
            sky_vbo.bind()
            sky_vbo.allocate(quad.tobytes(), quad.nbytes)
            sky_vbo.release()
            vao.release()
            self._gl_ctx = ctx
            self._gl_surface = surface
            self._gl_funcs = funcs
            self._vao = vao
            self._sky_vbo = sky_vbo
            self._gl_ready = True
            if app is not None:
                app.aboutToQuit.connect(self._cleanup_gl)
            return True
        finally:
            ctx.doneCurrent()
            if not self._gl_ready:
                surface.destroy()

    def _ensure_fbo(self, w: int, h: int) -> QOpenGLFramebufferObject | None:
        if self._gl_fbo is not None and self._gl_fbo_size == (w, h):
            return self._gl_fbo
        if self._gl_fbo is not None:
            del self._gl_fbo
            self._gl_fbo = None
        fbo_fmt = QOpenGLFramebufferObjectFormat()
        fbo_fmt.setAttachment(QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
        fbo_fmt.setInternalTextureFormat(GL_RGBA8)
        fbo = QOpenGLFramebufferObject(QSize(w, h), fbo_fmt)
        if not fbo.isValid():
            return None
        self._gl_fbo = fbo
        self._gl_fbo_size = (w, h)
        return fbo

    def grabFramebuffer(self) -> QImage:  # noqa: N802 - compatible with QOpenGLWidget API
        """Render the current 3D view into a crisp opaque ``QImage``."""

        self._render_to_image()
        if self._last_frame is not None:
            return self._last_frame
        fallback = QImage(max(1, self.width()), max(1, self.height()), QImage.Format.Format_RGB888)
        fallback.fill(QColor("#151618"))
        return fallback

    def _render_to_image(self) -> None:
        if not self._ensure_gl():
            return
        if self._gl_ctx is None or self._gl_surface is None:
            return
        dpr = min(2.0, max(1.0, self.devicePixelRatioF()))
        w = max(2, int(round(self.width() * dpr)))
        h = max(2, int(round(self.height() * dpr)))
        if not self._gl_ctx.makeCurrent(self._gl_surface):
            return
        try:
            fbo = self._ensure_fbo(w, h)
            if fbo is None:
                return
            self._prepare_gl_frame()
            fbo.bind()
            self._draw_gl_scene(w, h)
            img = fbo.toImage()
            fbo.release()
            img.reinterpretAsFormat(QImage.Format.Format_RGB32)
            self._last_frame = img
            self._frame_dirty = False
            self._last_render_time = time.monotonic()
        finally:
            self._gl_ctx.doneCurrent()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        full_repaint = event.rect().contains(self.rect())
        if self._last_frame is None or (self._frame_dirty and full_repaint):
            self._render_to_image()
        elif self._frame_dirty and not self._frame_timer.isActive():
            super().update()
        painter = QPainter(self)
        if self._last_frame is not None:
            painter.drawImage(QRect(0, 0, self.width(), self.height()), self._last_frame)
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                if self._playtest_active:
                    draw_playtest_reticle(painter, self.rect(), parent._playtest.state)
                elif not self.in_game_mode:
                    parent._draw_tactical_hud_3d(painter, self.width(), self.height())
                    draw_canvas_marquee_3d(painter, self)
        else:
            painter.fillRect(self.rect(), QColor("#151618"))
            painter.setPen(QColor("#848a96"))
            msg = self._gl_error or "3D OpenGL preview initializing…"
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, msg)
        painter.end()

    def _cleanup_gl(self) -> None:
        self._frame_timer.stop()
        self._fly_timer.stop()
        self._shutdown_horizon_workers()
        if not self._gl_ready or self._gl_ctx is None or self._gl_surface is None:
            if self._gl_surface is not None:
                self._gl_surface.destroy()
                self._gl_surface = None
            return
        app = QApplication.instance()
        if app is not None:
            try:
                app.aboutToQuit.disconnect(self._cleanup_gl)
            except (RuntimeError, TypeError):
                pass
        if self._gl_ctx.makeCurrent(self._gl_surface):
            try:
                for tex_attr in (
                    "_base_tex", "_overlay_tex", "_sky_cube_tex",
                    "_gpu_main_tex0", "_gpu_main_tex1", "_gpu_path_tex0", "_gpu_path_tex1",
                    "_gpu_sky_tex0", "_gpu_sky_tex1", "_gpu_splat_tex", "_gpu_light_tex", "_gpu_track_tex",
                ):
                    tex = getattr(self, tex_attr, None)
                    if tex is not None:
                        tex.destroy()
                        setattr(self, tex_attr, None)
                cleanup_canvas_cloud_sea_gpu_cache(self)
                self._has_overlay_tex = False
                self._gpu_terrain_ready = False
                self._prop_cache.clear()
                self._prop_instance_cache.clear()
                self._destroy_structure_gl_batches()
                self._destroy_vmf_gl_batches()
                for vbo, _count in self._layer_vbos.values():
                    vbo.destroy()
                self._layer_vbos.clear()
                for overlay in (
                    self._shadow_map, self._vis_overlay, self._leak_overlay, self._io_overlay,
                    self._vmf_vis_overlay, self._vmf_cordon_overlay, self._vmf_structures_overlay,
                    self._collision_ghost_3d, self._transform_gizmo_3d,
                ):
                    overlay.destroy()
                for buf_attr in ("_terrain_vbo", "_terrain_ibo", "_sky_vbo", "_horizon_vbo", "_water_vbo", "_skybox_bounds_vbo", "_grass_vbo", "_vao"):
                    buf = getattr(self, buf_attr, None)
                    if buf is not None:
                        buf.destroy()
                        setattr(self, buf_attr, None)
                if self._gl_fbo is not None:
                    del self._gl_fbo
                    self._gl_fbo = None
            finally:
                self._gl_ctx.doneCurrent()
        self._gl_surface.destroy()
        self._gl_surface = self._gl_ctx = self._gl_funcs = None
        self._gl_ready = False

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._cleanup_gl()
        super().closeEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._frame_dirty = True
        super().resizeEvent(event)

    def update(self) -> None:  # type: ignore[override]
        self._frame_dirty = True
        min_interval = 1.0 / self._monitor_refresh_hz()
        elapsed = time.monotonic() - self._last_render_time
        if elapsed >= min_interval:
            if self._frame_timer.isActive():
                self._frame_timer.stop()
            super().update()
        elif not self._frame_timer.isActive():
            wait_ms = max(1, int(math.ceil((min_interval - elapsed) * 1000.0)))
            self._frame_timer.start(wait_ms)

    def _upload_texture(
        self,
        old_tex: QOpenGLTexture | None,
        img: np.ndarray,
        *,
        has_alpha: bool,
    ) -> QOpenGLTexture:
        return upload_2d_texture(old_tex, img, has_alpha=has_alpha, repeat=False, mipmaps=(not has_alpha))

    def _flush_uploads(self) -> None:
        self._prop_cache.drain_deferred_destroy(); self._prop_instance_cache.drain_deferred_destroy(); flush_canvas_uploads_3d(self)

    def _destroy_structure_gl_batches(self) -> None:
        destroy_gl_batches_3d(self._structure_gl_batches)

    def _destroy_vmf_gl_batches(self) -> None:
        destroy_gl_batches_3d(self._vmf_gl_batches)

    def _desired_shadow_focus(self) -> tuple[tuple[float, float] | None, float | None, tuple[int, int, int] | None]:
        """Compute snapped local shadow frustum for Playtest & close zoom (sharper texel density)."""

        if self._playtest_active:
            eye = self.camera.eye()
            cx = round(float(eye[0]) / 512.0) * 512.0
            cy = round(float(eye[1]) / 512.0) * 512.0
            r = 4400.0
            return (cx, cy), r, (int(cx), int(cy), int(r))
        cam_dist = float(self.camera.distance_hu)
        if cam_dist < 7500.0 and self._world_size_hu[0] > 0.0:
            map_half_diag = math.hypot(self._world_size_hu[0], self._world_size_hu[1]) * 0.5
            r = max(4400.0, min(cam_dist * 1.45, map_half_diag))
            if r < map_half_diag * 0.88:
                cx = round(float(self.camera.target_x) / 512.0) * 512.0
                cy = round(float(self.camera.target_y) / 512.0) * 512.0
                r_snap = round(r / 512.0) * 512.0
                return (cx, cy), r_snap, (int(cx), int(cy), int(r_snap))
        return None, None, None

    def _prepare_gl_frame(self) -> None:
        gl = self._gl_funcs
        if gl is None or self._vao is None:
            return
        self._vao.bind()
        self._flush_uploads()
        if self.show_shadows and self._shadow_map.available:
            _fc, _fr, focus_cell = self._desired_shadow_focus()
            if focus_cell != self._shadow_focus_cell:
                self._shadow_map.mark_dirty()
            if self._shadow_map.dirty:
                self._render_shadow_map(gl)
        if self._scene_backend is None and self.show_vis_blockers and not self.in_game_mode and not self._playtest_active:
            self._vis_overlay.paint(gl, q_mvp, float(self.z_scale))

        self._vao.release()

    def _render_shadow_map(self, gl) -> None:
        render_shadow_map_3d(self, gl)

    def _draw_mdl_prop_groups(
        self,
        gl,
        groups: dict[str, list[PropInstance]],
        q_mvp: QMatrix4x4,
        sun_vec: QVector3D,
        eye_vec: QVector3D,
        fog_vec: QVector3D,
        fog_start: float,
        fog_end: float,
        *,
        ghost_alpha: float = 1.0,
        ghost_tint: tuple[float, float, float] | None = None,
        cache_only: bool = False,
        scope_override: str | None = None,
    ) -> bool:
        """Draw grouped StudioMDL props or translucent ghosts on GPU."""
        return draw_mdl_prop_groups_3d(
            self,
            gl,
            groups,
            q_mvp,
            sun_vec,
            eye_vec,
            fog_vec,
            fog_start,
            fog_end,
            ghost_alpha=ghost_alpha,
            ghost_tint=ghost_tint,
            cache_only=cache_only,
            scope_override=scope_override,
        )

    def _draw_gl_scene(self, w: int, h: int) -> None:
        gl = self._gl_funcs
        if gl is None or self._vao is None:
            return
        self._vao.bind()
        gl.glViewport(0, 0, w, h)
        gl.glClearColor(self._fog_color[0], self._fog_color[1], self._fog_color[2], 1.0)
        gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        gl.glDisable(GL_BLEND)
        gl.glDisable(GL_CULL_FACE)

        aspect = w / float(h)
        mvp = self.camera.mvp_matrix(aspect)
        inv_vp = np.linalg.inv(mvp.astype(np.float64)).astype(np.float32)
        eye = self.camera.eye().astype(np.float32)
        sun_vec = QVector3D(float(self._sun_dir[0]), float(self._sun_dir[1]), float(self._sun_dir[2]))
        eye_vec = QVector3D(float(eye[0]), float(eye[1]), float(eye[2]))
        fog_vec = QVector3D(*self._fog_color)

        # 1) Skybox (real 6-face Source cubemap when loaded, else procedural atmospheric gradient)
        gl.glDisable(GL_DEPTH_TEST)
        gl.glDepthMask(False)
        if self._sky_prog is not None and self._sky_vbo is not None:
            self._sky_prog.bind()
            self._sky_prog.setUniformValue("uInvVP", _qmat4(inv_vp))
            self._sky_prog.setUniformValue("uSunDir", sun_vec)
            self._sky_prog.setUniformValue("uFogColor", fog_vec)
            self._sky_prog.setUniformValue("uZenithColor", QVector3D(*self._zenith_color))
            self._sky_prog.setUniformValue("uSunColor", QVector3D(*self._sun_color))
            has_cube = self._sky_cube_tex is not None
            gl.glUniform1i(self._sky_prog.uniformLocation("uHasSkyCube"), 1 if has_cube else 0)
            gl.glUniform1i(self._sky_prog.uniformLocation("uShowSunDisc"), 1 if self._env_sun_enabled else 0)
            if has_cube and self._sky_cube_tex is not None:
                self._sky_cube_tex.bind(0)
                gl.glUniform1i(self._sky_prog.uniformLocation("uSkyCube"), 0)
            self._sky_vbo.bind()
            pos_loc = self._sky_prog.attributeLocation("aPos")
            self._sky_prog.enableAttributeArray(pos_loc)
            self._sky_prog.setAttributeBuffer(pos_loc, GL_FLOAT, 0, 2, 8)
            gl.glDrawArrays(GL_TRIANGLES, 0, 6)
            self._sky_prog.disableAttributeArray(pos_loc)
            self._sky_vbo.release()
            if has_cube and self._sky_cube_tex is not None:
                self._sky_cube_tex.release(0)
            self._sky_prog.release()

        gl.glDepthMask(True)
        gl.glEnable(GL_DEPTH_TEST)
        gl.glDepthFunc(GL_LEQUAL)

        # Authentic in-game fog vs overview-pushed fog (identical across world, horizon, props & water)
        cam_dist = float(self.camera.distance_hu)
        if self.in_game_mode or self._playtest_active:
            dyn_fog_start = float(self._fog_start)
            dyn_fog_end = float(self._fog_end)
        else:
            dyn_fog_start = max(float(self._fog_start), cam_dist * 0.75)
            dyn_fog_end = max(float(self._fog_end), dyn_fog_start + 42000.0)
        shadows_on = self.show_shadows and self._shadow_map.available
        q_light_mvp = _qmat4(self._shadow_map.light_mvp)
        shadow_texel = float(self._shadow_map.texel_size)
        fog2_vec = QVector3D(*self._fog_color2)
        fog_dir_vec = QVector3D(*self._fog_dir)
        fog_max_d = float(self._fog_max_density)
        q_mvp = _qmat4(mvp)

        # 2) Textured 3D-skybox mountain horizon ring (when GPU biome textures are available)
        used_textured_horizon = False
        if (
            self._scene_backend is None
            and self.show_horizon
            and self._horizon_prog is not None
            and self._horizon_vbo is not None
            and self._horizon_vert_count > 0
            and self._gpu_sky_tex0 is not None
            and self._gpu_sky_tex1 is not None
        ):
            used_textured_horizon = True
            hprog = self._horizon_prog
            hprog.bind()
            hprog.setUniformValue("uMVP", q_mvp)
            gl.glUniform1f(hprog.uniformLocation("uZScale"), float(self.z_scale))
            self._gpu_sky_tex0.bind(0)
            self._gpu_sky_tex1.bind(1)
            has_sky_sand = (
                self._gpu_water_level is not None
                and self._gpu_has_path
                and self._gpu_path_tex1 is not None
            )
            sand_tex = self._gpu_path_tex1 if has_sky_sand else self._gpu_sky_tex0
            sand_tex.bind(2)
            has_border_maps = (
                self._gpu_terrain_ready
                and self._gpu_light_tex is not None
                and self._gpu_splat_tex is not None
            )
            if has_border_maps:
                self._gpu_light_tex.bind(3)
                self._gpu_splat_tex.bind(4)
            gl.glUniform1i(hprog.uniformLocation("uSkyTex0"), 0)
            gl.glUniform1i(hprog.uniformLocation("uSkyTex1"), 1)
            gl.glUniform1i(hprog.uniformLocation("uSkySandTex"), 2)
            gl.glUniform1i(hprog.uniformLocation("uLightTex"), 3)
            gl.glUniform1i(hprog.uniformLocation("uSplatTex"), 4)
            gl.glUniform1i(hprog.uniformLocation("uHasBorderMaps"), 1 if has_border_maps else 0)
            gl.glUniform1f(hprog.uniformLocation("uSkyScale0"), float(self._gpu_sky_scale0))
            gl.glUniform1f(hprog.uniformLocation("uSkyScale1"), float(self._gpu_sky_scale1))
            gl.glUniform1f(
                hprog.uniformLocation("uSkySandScale"),
                float(self._gpu_path_scale1 if has_sky_sand else self._gpu_sky_scale0),
            )
            gl.glUniform1i(hprog.uniformLocation("uHasSand"), 1 if has_sky_sand else 0)
            gl.glUniform1i(hprog.uniformLocation("uHasWater"), 1 if self._gpu_water_level is not None else 0)
            gl.glUniform1f(hprog.uniformLocation("uWaterLevel"), float(self._gpu_water_level or 0.0))
            gl.glUniform2f(
                hprog.uniformLocation("uMapHalfSize"),
                float(self._world_size_hu[0]) * 0.5,
                float(self._world_size_hu[1]) * 0.5,
            )
            hprog.setUniformValue("uSunDir", sun_vec)
            hprog.setUniformValue("uSunRgb", QVector3D(*self._gpu_sun_rgb))
            gl.glUniform1f(hprog.uniformLocation("uSunGain"), float(self._gpu_sun_gain))
            hprog.setUniformValue("uAmbientRgb", QVector3D(*self._gpu_ambient_rgb))
            gl.glUniform1f(hprog.uniformLocation("uAmbientGain"), float(self._gpu_ambient_gain))
            hprog.setUniformValue("uEyePos", eye_vec)
            hprog.setUniformValue("uFogColor", fog_vec)
            hprog.setUniformValue("uFogColor2", fog2_vec)
            hprog.setUniformValue("uFogDir", fog_dir_vec)
            gl.glUniform1f(hprog.uniformLocation("uFogMaxDensity"), fog_max_d)
            gl.glUniform1i(hprog.uniformLocation("uUseFog"), 1 if self.show_fog else 0)
            gl.glUniform1f(hprog.uniformLocation("uFogStart"), float(dyn_fog_start))
            gl.glUniform1f(hprog.uniformLocation("uFogEnd"), float(dyn_fog_end))

            self._horizon_vbo.bind()
            a_pos = hprog.attributeLocation("aPos")
            a_nrm = hprog.attributeLocation("aNormal")
            a_alp = hprog.attributeLocation("aAlpha")
            h_stride = 7 * 4
            hprog.enableAttributeArray(a_pos)
            hprog.enableAttributeArray(a_nrm)
            hprog.enableAttributeArray(a_alp)
            hprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, h_stride)
            hprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, h_stride)
            hprog.setAttributeBuffer(a_alp, GL_FLOAT, 24, 1, h_stride)
            gl.glDrawArrays(GL_TRIANGLES, 0, self._horizon_vert_count)
            hprog.disableAttributeArray(a_pos)
            hprog.disableAttributeArray(a_nrm)
            hprog.disableAttributeArray(a_alp)
            self._horizon_vbo.release()
            if has_border_maps:
                self._gpu_splat_tex.release(4)
                self._gpu_light_tex.release(3)
            sand_tex.release(2)
            self._gpu_sky_tex1.release(1)
            self._gpu_sky_tex0.release(0)
            hprog.release()

        # 3) Main terrain heightfield mesh (high-res GPU world-space tiling or fallback base texture)
        if (
            self._scene_backend is None
            and self._terrain_prog is not None
            and self._terrain_index_count > 0
            and self._base_tex is not None
            and self._terrain_vbo is not None
            and self._terrain_ibo is not None
        ):
            tprog = self._terrain_prog
            tprog.bind()
            bind_mvp_z_and_cutaway_3d(gl, tprog, q_mvp, self)
            tprog.setUniformValue("uSunDir", sun_vec)
            tprog.setUniformValue("uEyePos", eye_vec)
            tprog.setUniformValue("uFogColor", fog_vec)
            tprog.setUniformValue("uFogColor2", fog2_vec)
            tprog.setUniformValue("uFogDir", fog_dir_vec)
            gl.glUniform1f(tprog.uniformLocation("uFogMaxDensity"), fog_max_d)
            gl.glUniform1i(tprog.uniformLocation("uUseFog"), 1 if self.show_fog else 0)
            gl.glUniform1f(tprog.uniformLocation("uFogStart"), float(dyn_fog_start))
            gl.glUniform1f(tprog.uniformLocation("uFogEnd"), float(dyn_fog_end))
            gl.glUniform1i(tprog.uniformLocation("uPreLit"), 1 if self._pre_lit else 0)
            gl.glUniform1i(tprog.uniformLocation("uUseOverlay"), 1 if self._has_overlay_tex else 0)
            gl.glUniform1i(tprog.uniformLocation("uShadowsEnabled"), 1 if shadows_on else 0)
            tprog.setUniformValue("uLightMVP", q_light_mvp)
            gl.glUniform1f(tprog.uniformLocation("uShadowTexelSize"), shadow_texel)
            if shadows_on:
                self._shadow_map.bind_texture(gl, 9)
                gl.glUniform1i(tprog.uniformLocation("uShadowMap"), 9)

            use_gpu = (
                self._gpu_terrain_ready
                and self._gpu_main_tex0 is not None
                and self._gpu_main_tex1 is not None
                and self._gpu_splat_tex is not None
                and self._gpu_light_tex is not None
                and self._gpu_track_tex is not None
            )
            gl.glUniform1i(tprog.uniformLocation("uUseGpuTerrain"), 1 if use_gpu else 0)
            gl.glUniform1i(tprog.uniformLocation("uShowWireframe"), 1 if self.show_wireframe else 0)
            if self._terrain_result is not None:
                hf_wf = self._terrain_result.heightfield
                gx_c = float(max(1, hf_wf.grid_width - 1))
                gy_c = float(max(1, hf_wf.grid_height - 1))
                tprog.setUniformValue("uGridCells", QVector2D(gx_c, gy_c))
                tx_c = max(1.0, round(gx_c / 8.0))
                ty_c = max(1.0, round(gy_c / 8.0))
                tprog.setUniformValue("uTileCells", QVector2D(tx_c, ty_c))
            else:
                tprog.setUniformValue("uGridCells", QVector2D(*self._wireframe_grid_cells))
                tprog.setUniformValue("uTileCells", QVector2D(*self._wireframe_tile_cells))

            self._base_tex.bind(0)
            gl.glUniform1i(tprog.uniformLocation("uBaseTex"), 0)
            if self._has_overlay_tex and self._overlay_tex is not None:
                self._overlay_tex.bind(1)
                gl.glUniform1i(tprog.uniformLocation("uOverlayTex"), 1)

            if use_gpu:
                p0, p1 = bind_gpu_terrain_uniforms(gl, tprog, self, QVector3D)
                self._accent_lights.upload_uniforms(gl, tprog, z_scale=float(self.z_scale), focus_xyz=(float(self.camera.target_x), float(self.camera.target_y), float(self.camera.target_z) * float(self.z_scale)))

            stride = 8 * 4
            self._terrain_vbo.bind()
            self._terrain_ibo.bind()
            a_pos = tprog.attributeLocation("aPos")
            a_nrm = tprog.attributeLocation("aNormal")
            a_uv = tprog.attributeLocation("aUv")
            tprog.enableAttributeArray(a_pos)
            tprog.enableAttributeArray(a_nrm)
            tprog.enableAttributeArray(a_uv)
            tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, stride)
            tprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, stride)
            tprog.setAttributeBuffer(a_uv, GL_FLOAT, 24, 2, stride)
            gl.glDrawElements(GL_TRIANGLES, self._terrain_index_count, GL_UNSIGNED_INT, VoidPtr(0))
            tprog.disableAttributeArray(a_pos)
            tprog.disableAttributeArray(a_nrm)
            tprog.disableAttributeArray(a_uv)
            self._terrain_ibo.release()
            self._terrain_vbo.release()
            if shadows_on:
                self._shadow_map.release_texture(gl, 9)
            if use_gpu:
                self._gpu_track_tex.release(8)
                self._gpu_light_tex.release(7)
                self._gpu_splat_tex.release(6)
                p1.release(5)
                p0.release(4)
                self._gpu_main_tex1.release(3)
                self._gpu_main_tex0.release(2)
            if self._has_overlay_tex and self._overlay_tex is not None:
                self._overlay_tex.release(1)
            self._base_tex.release(0)
            tprog.release()

        # 3b) True-to-Game VMF textured material batches OR procedural textured Structure Prefabs
        draw_vmf_material_batches_3d(
            self, gl, q_mvp=q_mvp, sun_vec=sun_vec, eye_vec=eye_vec, fog_vec=fog_vec, fog2_vec=fog2_vec,
            fog_dir_vec=fog_dir_vec, fog_max_d=fog_max_d, dyn_fog_start=dyn_fog_start, dyn_fog_end=dyn_fog_end,
            shadows_on=shadows_on, q_light_mvp=q_light_mvp, shadow_texel=shadow_texel,
        )

        # 4) Real Empires/HL2 StudioMDL 3D Props, Gameplay Buildings/Commanders & Horizon Trees
        draw_mdl = lambda groups, **kw: self._draw_mdl_prop_groups(
            gl, groups, q_mvp, sun_vec, eye_vec, fog_vec, dyn_fog_start, dyn_fog_end, **kw
        )
        used_real_props = draw_mdl(self._prop_instances_by_model) if (self.show_props and self._prop_instances_by_model) else False
        if self._scene_backend is None and self._gameplay_instances_by_model and (self.show_props or self.in_game_mode or self.show_markers):
            draw_mdl(self._gameplay_instances_by_model)
        if self._scene_backend is None and self._ghost_gizmo_3d.active_ghosts:
            for g_alpha, g_tint, g_groups in group_ghosts_for_render(self._ghost_gizmo_3d.active_ghosts):
                draw_mdl(g_groups, ghost_alpha=g_alpha, ghost_tint=g_tint, cache_only=True)
        if self._mprefab_3d.placed_mdl_groups:
            draw_mdl(self._mprefab_3d.placed_mdl_groups, cache_only=True, scope_override=MPREFAB_GL_SCOPE)
        if self._mprefab_3d.active_ghosts:
            for g_alpha, g_tint, g_groups in group_ghosts_for_render(self._mprefab_3d.active_ghosts):
                draw_mdl(g_groups, ghost_alpha=g_alpha, ghost_tint=g_tint, cache_only=True, scope_override=MPREFAB_GL_SCOPE)
        if self._scene_backend is None and self._structure_prop_instances_by_model:
            draw_mdl(self._structure_prop_instances_by_model)
        if self._scene_backend is None and self.show_horizon:
            draw_canvas_cloud_sea_and_sky_props(self, gl, q_mvp, sun_vec, eye_vec, fog_vec, dyn_fog_start, dyn_fog_end, draw_mdl)
        used_real_vehicle = draw_mdl(self._playtest_vehicle_mdl_groups) if (self._playtest_active and self._playtest_vehicle_mdl_groups) else False

        # 4b) Near-camera animated detail grass tufts (focused dense patch near ground + cl_detaildist fade)
        eye_x, eye_y = float(eye_vec.x()), float(eye_vec.y())
        eye_agl = float(cam_dist)
        if self._terrain_result is not None and self._scene_backend is None:
            hf = self._terrain_result.heightfield
            hx = float(hf.world_width_hu) * 0.5
            hy = float(hf.world_height_hu) * 0.5
            cx_eye = max(-hx, min(hx, eye_x))
            cy_eye = max(-hy, min(hy, eye_y))
            gz_eye = float(hf.sample_world(cx_eye, cy_eye))
            eye_agl = max(0.0, float(eye_vec.z()) / max(0.05, float(self.z_scale)) - gz_eye)
            self._maybe_refresh_local_grass(eye_x, eye_y, eye_agl)
        if (
            self.show_grass
            and self._grass_prog is not None
            and self._grass_vbo is not None
            and self._grass_vert_count > 0
            and self._scene_backend is None
            and (self._playtest_active or cam_dist < 4200.0 or eye_agl < 2400.0)
        ):
            gl.glEnable(GL_BLEND)
            gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            gprog = self._grass_prog
            gprog.bind()
            gprog.setUniformValue("uMVP", q_mvp)
            gl.glUniform1f(gprog.uniformLocation("uZScale"), float(self.z_scale))
            gprog.setUniformValue("uEyePos", eye_vec)
            gl.glUniform1f(gprog.uniformLocation("uTime"), float(time.monotonic() - self._start_time))
            gprog.setUniformValue("uRootRgb", QVector3D(*self._grass_root_rgb))
            gprog.setUniformValue("uTipRgb", QVector3D(*self._grass_tip_rgb))
            gprog.setUniformValue("uSunDir", sun_vec)
            gprog.setUniformValue("uSunRgb", QVector3D(*self._gpu_sun_rgb))
            gl.glUniform1f(gprog.uniformLocation("uSunGain"), float(self._gpu_sun_gain))
            gprog.setUniformValue("uAmbientRgb", QVector3D(*self._gpu_ambient_rgb))
            gl.glUniform1f(gprog.uniformLocation("uAmbientGain"), float(self._gpu_ambient_gain))
            gprog.setUniformValue("uFogColor", fog_vec)
            gprog.setUniformValue("uFogColor2", fog2_vec)
            gprog.setUniformValue("uFogDir", fog_dir_vec)
            gl.glUniform1f(gprog.uniformLocation("uFogMaxDensity"), fog_max_d)
            gl.glUniform1i(gprog.uniformLocation("uUseFog"), 1 if self.show_fog else 0)
            gl.glUniform1f(gprog.uniformLocation("uFogStart"), float(dyn_fog_start))
            gl.glUniform1f(gprog.uniformLocation("uFogEnd"), float(dyn_fog_end))
            gl.glUniform1i(gprog.uniformLocation("uShadowsEnabled"), 1 if shadows_on else 0)
            gprog.setUniformValue("uLightMVP", q_light_mvp)
            gl.glUniform1f(gprog.uniformLocation("uShadowTexelSize"), shadow_texel)
            if shadows_on:
                self._shadow_map.bind_texture(gl, 0)
                gl.glUniform1i(gprog.uniformLocation("uShadowMap"), 0)

            self._grass_vbo.bind()
            ga_pos = gprog.attributeLocation("aPos")
            ga_nrm = gprog.attributeLocation("aNormal")
            ga_meta = gprog.attributeLocation("aMeta")
            g_stride = 8 * 4
            gprog.enableAttributeArray(ga_pos)
            gprog.enableAttributeArray(ga_nrm)
            gprog.enableAttributeArray(ga_meta)
            gprog.setAttributeBuffer(ga_pos, GL_FLOAT, 0, 3, g_stride)
            gprog.setAttributeBuffer(ga_nrm, GL_FLOAT, 12, 3, g_stride)
            gprog.setAttributeBuffer(ga_meta, GL_FLOAT, 24, 2, g_stride)
            gl.glDrawArrays(GL_TRIANGLES, 0, self._grass_vert_count)
            gprog.disableAttributeArray(ga_pos)
            gprog.disableAttributeArray(ga_nrm)
            gprog.disableAttributeArray(ga_meta)
            self._grass_vbo.release()
            if shadows_on:
                self._shadow_map.release_texture(gl, 0)
            gprog.release()
            gl.glDisable(GL_BLEND)

        # 5) Colored editor layers (fallback horizon/props + markers, routes, active 3D tool overlays)
        draw_colored_layers_3d(
            self, gl, q_mvp=q_mvp, sun_vec=sun_vec, eye_vec=eye_vec, fog_vec=fog_vec,
            dyn_fog_start=dyn_fog_start, dyn_fog_end=dyn_fog_end, shadows_on=shadows_on,
            q_light_mvp=q_light_mvp, shadow_texel=shadow_texel,
            used_textured_horizon=used_textured_horizon, used_real_props=used_real_props,
            used_real_vehicle=used_real_vehicle,
        )

        # 6) Reflective translucent 3D ocean surface pass (drawn last over submerged sand & rocks)
        if (
            self._water_prog is not None
            and self._water_vbo is not None
            and self._water_vert_count > 0
        ):
            gl.glEnable(GL_BLEND)
            gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            gl.glDepthMask(False)
            wprog = self._water_prog
            wprog.bind()
            bind_mvp_z_and_cutaway_3d(gl, wprog, q_mvp, self)
            has_cube = self._sky_cube_tex is not None
            gl.glUniform1i(wprog.uniformLocation("uHasSkyCube"), 1 if has_cube else 0)
            gl.glUniform1i(wprog.uniformLocation("uSkyCube"), 0)
            if has_cube and self._sky_cube_tex is not None:
                self._sky_cube_tex.bind(0)
            wprog.setUniformValue("uSunDir", sun_vec)
            wprog.setUniformValue("uSunColor", QVector3D(*self._sun_color))
            wprog.setUniformValue("uFogColor", fog_vec)
            wprog.setUniformValue("uFogColor2", fog2_vec)
            wprog.setUniformValue("uFogDir", fog_dir_vec)
            gl.glUniform1f(wprog.uniformLocation("uFogMaxDensity"), fog_max_d)
            wprog.setUniformValue("uZenithColor", QVector3D(*self._zenith_color))
            wprog.setUniformValue("uEyePos", eye_vec)
            gl.glUniform1i(wprog.uniformLocation("uUseFog"), 1 if self.show_fog else 0)
            gl.glUniform1f(wprog.uniformLocation("uFogStart"), float(dyn_fog_start))
            gl.glUniform1f(wprog.uniformLocation("uFogEnd"), float(dyn_fog_end))
            gl.glUniform1i(wprog.uniformLocation("uTropical"), 1 if self._water_tropical else 0)
            gl.glUniform1f(wprog.uniformLocation("uTime"), float(time.monotonic() - self._start_time))
            gl.glUniform1i(wprog.uniformLocation("uShadowsEnabled"), 1 if shadows_on else 0)
            wprog.setUniformValue("uLightMVP", q_light_mvp)
            gl.glUniform1f(wprog.uniformLocation("uShadowTexelSize"), shadow_texel)
            gl.glUniform1i(wprog.uniformLocation("uShadowMap"), 1)
            if shadows_on:
                self._shadow_map.bind_texture(gl, 1)

            self._water_vbo.bind()
            a_pos = wprog.attributeLocation("aPos")
            a_dep = wprog.attributeLocation("aDepth")
            w_stride = 4 * 4
            wprog.enableAttributeArray(a_pos)
            wprog.enableAttributeArray(a_dep)
            wprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, w_stride)
            wprog.setAttributeBuffer(a_dep, GL_FLOAT, 12, 1, w_stride)
            gl.glDrawArrays(GL_TRIANGLES, 0, self._water_vert_count)
            wprog.disableAttributeArray(a_pos)
            wprog.disableAttributeArray(a_dep)
            self._water_vbo.release()
            if shadows_on:
                self._shadow_map.release_texture(gl, 1)
            if has_cube and self._sky_cube_tex is not None:
                self._sky_cube_tex.release(0)
            wprog.release()
            gl.glDepthMask(True)
            gl.glDisable(GL_BLEND)

        # 7) Translucent architectural Skybox Bounds pass (sleek Fresnel glass + AA grid, never Hammer blocks)
        if self._scene_backend is None and self.show_skybox and not self.in_game_mode and not self._playtest_active and self._skybox_bounds_prog is not None and self._skybox_bounds_vbo is not None and self._skybox_bounds_vert_count > 0:
            gl.glEnable(GL_BLEND)
            gl.glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            gl.glDepthMask(False)
            gl.glDisable(GL_CULL_FACE)
            sprog = self._skybox_bounds_prog
            sprog.bind()
            sprog.setUniformValue("uMVP", q_mvp)
            gl.glUniform1f(sprog.uniformLocation("uZScale"), float(self.z_scale))
            sprog.setUniformValue("uEyePos", eye_vec)

            self._skybox_bounds_vbo.bind()
            a_pos = sprog.attributeLocation("aPos")
            a_nrm = sprog.attributeLocation("aNormal")
            a_uv = sprog.attributeLocation("aUv")
            s_stride = 8 * 4
            sprog.enableAttributeArray(a_pos)
            sprog.enableAttributeArray(a_nrm)
            sprog.enableAttributeArray(a_uv)
            sprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, s_stride)
            sprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, s_stride)
            sprog.setAttributeBuffer(a_uv, GL_FLOAT, 24, 2, s_stride)
            gl.glDrawArrays(GL_TRIANGLES, 0, self._skybox_bounds_vert_count)
            sprog.disableAttributeArray(a_pos)
            sprog.disableAttributeArray(a_nrm)
            sprog.disableAttributeArray(a_uv)
            self._skybox_bounds_vbo.release()
            sprog.release()
            gl.glDepthMask(True)
            gl.glDisable(GL_BLEND)

        if not self.in_game_mode and not self._playtest_active:
            if self._scene_backend is None and self.show_vis_blockers:
                self._vis_overlay.paint(gl, q_mvp, float(self.z_scale))
            if self._scene_backend is not None:
                self._vmf_structures_overlay.paint(gl, q_mvp, float(self.z_scale), cutaway_z=self.effective_cutaway_z())
                self._leak_overlay.paint(gl, q_mvp, float(self.z_scale))
                self._io_overlay.paint(gl, q_mvp, float(self.z_scale))
                self._vmf_vis_overlay.paint(gl, q_mvp, float(self.z_scale))
                self._vmf_cordon_overlay.paint(gl, q_mvp, float(self.z_scale))
            self._transform_gizmo_3d.draw_gl(self, gl, q_mvp, eye_vec)

        self._vao.release()

    def _maybe_refresh_local_grass(self, eye_x: float, eye_y: float, eye_agl: float) -> None:
        """Stream a dense near-camera grass patch in Playtest or close low-altitude flythrough."""

        if not self.show_grass or self._terrain_result is None or self._grass_state_ref is None:
            return
        if not (self._playtest_active or eye_agl < 2600.0):
            return
        hf = self._terrain_result.heightfield
        hx = float(hf.world_width_hu) * 0.5
        hy = float(hf.world_height_hu) * 0.5
        if abs(eye_x) > hx + 2400.0 or abs(eye_y) > hy + 2400.0:
            return
        if self._grass_anchor_xy is not None:
            ax, ay = self._grass_anchor_xy
            if math.hypot(eye_x - ax, eye_y - ay) <= 900.0:
                return
        snapped = (
            max(-hx, min(hx, round(eye_x / 512.0) * 512.0)),
            max(-hy, min(hy, round(eye_y / 512.0) * 512.0)),
        )
        self._grass_anchor_xy = snapped
        st = self._grass_state_ref
        excl_zones = tuple(z for z in st.prop_zones if z.kind == PropZoneKind.EXCLUSION)
        gmesh = build_grass_tuft_mesh(
            self._terrain_result.heightfield,
            style=st.terrain_settings.style,
            water_level_hu=self._terrain_result.water_level_hu,
            seed=st.seed,
            splat_rgba=self._cached_splat_rgba,
            structures=st.structures,
            exclusion_zones=excl_zones,
            erase_strokes=st.foliage_erase_strokes,
            focus_center_xy=snapped,
            focus_radius_hu=2400.0,
            max_tufts=4200,
            textures=st.textures,
        )
        if gmesh.vertex_count > 0:
            if self._grass_vbo is None:
                gvbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                gvbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                gvbo.create()
                self._grass_vbo = gvbo
            self._grass_vbo.bind()
            self._grass_vbo.allocate(gmesh.vertices.tobytes(), gmesh.vertices.nbytes)
            self._grass_vbo.release()
            self._grass_vert_count = gmesh.vertex_count
            self._grass_root_rgb = gmesh.root_rgb
            self._grass_tip_rgb = gmesh.tip_rgb
        else:
            self._grass_vert_count = 0

    # ------------------------------------------------------------ interactive pointer routing
    def pick_terrain(self, pos: QPointF) -> tuple[Point2D, float] | None:
        return self._pick_pointer(pos, pick_props=False)[0]

    def _pick_pointer(
        self, pos: QPointF, *, pick_props: bool
    ) -> tuple[tuple[Point2D, float] | None, ManualProp | None]:
        if self._terrain_result is None or self.width() <= 1 or self.height() <= 1:
            return None, None
        origin, direction = self.camera.ray_from_screen(pos.x(), pos.y(), self.width(), self.height())
        hit = intersect_heightfield(self._terrain_result.heightfield, origin, direction, z_scale=self.z_scale)
        if not pick_props or not self.show_props or self._prop_mesh is None:
            return hit, None
        max_distance = math.inf
        if hit is not None:
            ground, z = hit
            max_distance = float((np.array([ground.x, ground.y, z * self.z_scale]) - origin) @ direction)
        scale = np.array([1.0, 1.0, self.z_scale])
        index = self._prop_mesh.pick(origin / scale, direction / scale, max_distance)
        return hit, self._props[index] if index is not None else None

    def _pick_structure_3d(self, pos: QPointF, terrain_hit: tuple[Point2D, float] | None) -> str | None:
        if self._structure_bundle is None or self.width() <= 1 or self.height() <= 1:
            return None
        origin, direction = self.camera.ray_from_screen(pos.x(), pos.y(), self.width(), self.height())
        max_distance = math.inf
        if terrain_hit is not None:
            ground, z = terrain_hit
            max_distance = float((np.array([ground.x, ground.y, z * self.z_scale]) - origin) @ direction) + 64.0
        scale = np.array([1.0, 1.0, max(0.05, self.z_scale)])
        return self._structure_bundle.pick(origin / scale, direction / scale, max_distance)

    def _pick_starter_3d(self, pos: QPointF, terrain_hit: tuple[Point2D, float] | None) -> Selection | None:
        if not self._ghost_gizmo_3d.starter_boxes or self.width() <= 1 or self.height() <= 1:
            return None
        origin, direction = self.camera.ray_from_screen(pos.x(), pos.y(), self.width(), self.height())
        max_distance = math.inf
        if terrain_hit is not None:
            ground, z = terrain_hit
            max_distance = float((np.array([ground.x, ground.y, z * self.z_scale]) - origin) @ direction)
        return self._ghost_gizmo_3d.pick_starter_3d(origin, direction, z_scale=self.z_scale, max_distance=max_distance)

    def _pointer_selection(
        self,
        world: Point2D | None,
        prop: ManualProp | None,
        structure_id: str | None = None,
        starter_sel: Selection | None = None,
    ) -> Selection | None:
        if prop is not None:
            return Selection.prop(prop.prop_id)
        if structure_id is not None:
            return Selection.structure(structure_id)
        if starter_sel is not None:
            return starter_sel
        if world is not None and self._object_at_world is not None:
            return self._object_at_world(world)
        return None

    def _pick_vmf_surface_hit(self, pos: QPointF):
        return pick_vmf_surface_hit_3d(self, pos)

    def _pick_vmf_surface(self, pos: QPointF) -> tuple[float, float, float] | None:
        return pick_vmf_surface_3d(self, pos)

    def _pick_vmf_plane_z(self, pos: QPointF, plane_z: float) -> tuple[float, float, float] | None:
        return pick_vmf_plane_z_3d(self, pos, plane_z)

    def _pick_vmf_object(self, pos: QPointF) -> str | None:
        return pick_vmf_object_3d(self, pos)

    def _vmf_brush_params(self) -> tuple[str, float, float, float]:
        parent = self.parentWidget()
        if isinstance(parent, TerrainViewport3D):
            bar = parent.tool_options_bar
            return (
                bar.vmf_sculpt_mode,
                float(bar.sculpt_radius_hu),
                float(bar.vmf_sculpt_strength),
                float(bar.plot_radius_hu),
            )
        return ("raise", 1024.0, 96.0, 1536.0)

    def _vmf_walkability_params(self) -> tuple[str, float, bool]:
        parent = self.parentWidget()
        if isinstance(parent, TerrainViewport3D):
            bar = parent.tool_options_bar
            return (
                str(bar.walkability_brush_mode),
                float(bar.walkability_radius_hu),
                bool(bar.walkability_vmf_full_height),
            )
        return ("block", 768.0, False)

    @property
    def _vmf_sculpt_active(self) -> bool:
        return self._vmf_sculpt.active

    @_vmf_sculpt_active.setter
    def _vmf_sculpt_active(self, value: bool) -> None:
        self._vmf_sculpt.active = bool(value)

    @property
    def _vmf_sculpt_last_xy(self) -> tuple[float, float] | None:
        return self._vmf_sculpt.last_xy

    @_vmf_sculpt_last_xy.setter
    def _vmf_sculpt_last_xy(self, value: tuple[float, float] | None) -> None:
        self._vmf_sculpt.last_xy = value

    def _update_vmf_brush_overlay(self) -> None:
        update_vmf_canvas_overlay_3d(self, TerrainViewport3D)

    def _supports_cursor_warp(self) -> bool:
        app = QApplication.instance()
        if app is None:
            return False
        plat = app.platformName().lower()
        return (not plat.startswith("wayland")) and plat not in ("offscreen", "minimal")

    def set_playtest_mouselook(self, active: bool, *, unlocked: bool = False) -> None:
        self._playtest_active = bool(active)
        self._playtest_mouselook_unlocked = bool(unlocked)
        self._playtest_last_mouse = None
        if active and not unlocked and self._supports_cursor_warp():
            self.setCursor(Qt.CursorShape.BlankCursor)
            self._warp_cursor_to_center()
        else:
            self.setCursor(Qt.CursorShape.CrossCursor if (active and not unlocked) else Qt.CursorShape.ArrowCursor)

    def _warp_cursor_to_center(self) -> None:
        if not self._supports_cursor_warp() or self.width() <= 2 or self.height() <= 2:
            return
        center_local = QPointF(self.width() * 0.5, self.height() * 0.5)
        self._playtest_ignore_warp = True
        self._playtest_last_mouse = center_local
        QCursor.setPos(self.mapToGlobal(center_local.toPoint()))

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self.setFocus()
        self._last_pos = event.position()
        if self._playtest_active:
            if self._playtest_mouselook_unlocked:
                self.set_playtest_mouselook(True, unlocked=False)
                return
            if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
                self._drag_mode = "playtest_look"
            return
        mods = event.modifiers()
        if event.button() == Qt.MouseButton.RightButton:
            self._drag_mode = "look"
            self._right_click_tracker.begin(event.position().x(), event.position().y(), suppressed=bool(self._keys_down - {"boost"}))
            return
        if event.button() == Qt.MouseButton.MiddleButton:
            self._drag_mode = "pan"
            return
        if event.button() == Qt.MouseButton.LeftButton:
            # Alt+Left orbits on drag (>= 4 px), or quick-erases on short click (< 4 px) in Prop/Zone/Structure tools
            if mods & Qt.KeyboardModifier.AltModifier:
                self._drag_mode = "orbit"
                if self._edit_tool in (EditorTool.SELECT, EditorTool.PROP, EditorTool.WALKABILITY_ZONE, EditorTool.STRUCTURE, EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE, EditorTool.CURVE_ROUTE):
                    self._alt_erase_tracker.begin(event.position().x(), event.position().y())
                return
            if handle_canvas_shift_or_ctrl_press_3d(self, event, mods, TerrainViewport3D):
                return
            # Wave-2 & Wave-3 non-destructive VMF interactive editing directly on 3D TriangleBVH
            if self._scene_backend is not None and not self._scene_backend.capabilities.supports_procedural_generation:
                handle_vmf_canvas_press_3d(self, event, mods, TerrainViewport3D)
                return
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                parent._prop_snap_3d.update_pointer_ray(self, event.position())
            if self._transform_gizmo_3d.try_begin_drag(self, event.position(), mods):
                return
            if self._edit_tool is EditorTool.SELECT and isinstance(parent, TerrainViewport3D) and parent._pad_gizmo_3d.try_begin_viewport_drag(parent, event.position()):
                self._claiming_left_drag = True
                return
            selects = self._edit_tool in (EditorTool.SELECT, EditorTool.DELETE)
            hit, prop = self._pick_pointer(event.position(), pick_props=selects)
            struct_id = self._pick_structure_3d(event.position(), hit) if (selects and prop is None) else None
            mp_sel = self._mprefab_3d.pick_canvas_3d(self, event.position(), hit) if (selects and prop is None and struct_id is None) else None
            starter_sel = mp_sel or (self._pick_starter_3d(event.position(), hit) if (selects and prop is None and struct_id is None) else None)
            starter_box = self._ghost_gizmo_3d.starter_box(starter_sel.object_id) if (starter_sel is not None and starter_sel.kind is SelectionKind.STARTER_BUILDING) else None
            mp_pt = self._mprefab_3d.box_center(mp_sel.object_id) if mp_sel is not None else None
            world = hit[0] if hit is not None else (Point2D(prop.x, prop.y) if prop is not None else (Point2D(self._structures_by_id[struct_id].x, self._structures_by_id[struct_id].y) if struct_id is not None and struct_id in self._structures_by_id else (mp_pt if mp_pt is not None else (Point2D(starter_box.x, starter_box.y) if starter_box is not None else None))))
            selection = self._pointer_selection(world, prop, struct_id, starter_sel) if selects else None
            if world is not None and (selection is not None or self._edit_tool is not EditorTool.SELECT):
                self._claiming_left_drag = True
                self.terrain_pressed.emit(world, mods, selection)
                return
            if self._edit_tool is EditorTool.SELECT:
                self._drag_mode = "orbit"
                self._empty_select_click = True

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self._edit_tool is EditorTool.WALKABILITY_ZONE:
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D) and parent._map_zone_3d.active_vertex_count >= 3:
                parent._map_zone_3d.finish_polygon(parent)
                event.accept()
                return
        if event.button() == Qt.MouseButton.LeftButton and self._edit_tool is EditorTool.PROP:
            parent = self.parentWidget()
            if (
                isinstance(parent, TerrainViewport3D)
                and parent.tool_options_bar.prop_tool_mode is PropToolMode.ZONE
                and len(parent._prop_zone_points) >= 3
            ):
                parent.finish_active_prop_zone_3d()
                event.accept()
                return
        if event.button() == Qt.MouseButton.LeftButton and self._edit_tool in (
            EditorTool.MAIN_ROUTE,
            EditorTool.SIDE_ROUTE,
        ):
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D) and parent._route_drawing and len(parent._route_points) >= 2:
                parent.finish_active_route_3d()
                event.accept()
                return
        if event.button() == Qt.MouseButton.LeftButton and self._edit_tool is EditorTool.SELECT:
            if (
                self._scene_backend is not None
                and not self._scene_backend.capabilities.supports_procedural_generation
            ):
                hit_xyz = self._pick_vmf_surface(event.position())
                if hit_xyz is not None:
                    self.camera.set_target(hit_xyz[0], hit_xyz[1], hit_xyz[2] * self.z_scale)
                    self.camera.distance_hu = min(self.camera.distance_hu, 4800.0)
                    self.camera_changed.emit()
                    self.update()
                return
            hit = self.pick_terrain(event.position())
            if hit is not None:
                pt, z = hit
                self.camera.set_target(pt.x, pt.y, z * self.z_scale)
                self.camera.distance_hu = min(self.camera.distance_hu, 4800.0)
                self.camera_changed.emit()
                self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        pos = event.position()
        if handle_vmf_canvas_active_drag_move_3d(self, pos, event.modifiers(), event.buttons()):
            return
        if self._drag_mode is not None and self._last_pos is not None:
            dx = pos.x() - self._last_pos.x()
            dy = pos.y() - self._last_pos.y()
            self._last_pos = pos
            if dx or dy:
                self._empty_select_click = False
            if self._drag_mode == "playtest_look":
                parent = self.parentWidget()
                if isinstance(parent, TerrainViewport3D):
                    parent._handle_playtest_look(dx, dy)
                return
            if self._drag_mode == "orbit":
                if self._alt_erase_tracker.active:
                    self._alt_erase_tracker.move(pos.x(), pos.y())
                self.camera.orbit(dx, dy)
            elif self._drag_mode == "look":
                self._right_click_tracker.move(pos.x(), pos.y())
                self.camera.look_in_place(dx, dy)
            elif self._drag_mode == "pan":
                self.camera.pan(dx, dy, max(self.height(), 1))
            self.camera_changed.emit()
            self.update()
            return
        if self._playtest_active:
            if self._playtest_mouselook_unlocked:
                self._playtest_last_mouse = pos
                return
            cx, cy = self.width() * 0.5, self.height() * 0.5
            if self._playtest_ignore_warp:
                self._playtest_ignore_warp = False
                if math.hypot(pos.x() - cx, pos.y() - cy) <= 2.5:
                    self._playtest_last_mouse = pos
                    return
            if self._playtest_last_mouse is None:
                self._playtest_last_mouse = pos
                return
            dx = pos.x() - self._playtest_last_mouse.x()
            dy = pos.y() - self._playtest_last_mouse.y()
            self._playtest_last_mouse = pos
            if dx or dy:
                parent = self.parentWidget()
                if isinstance(parent, TerrainViewport3D):
                    parent._handle_playtest_look(dx, dy)
                if self._supports_cursor_warp() and (
                    abs(pos.x() - cx) > self.width() * 0.15 or abs(pos.y() - cy) > self.height() * 0.15
                ):
                    self._warp_cursor_to_center()
            return
        if self._claiming_left_drag:
            if pos == self._last_pos:
                return
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                parent._prop_snap_3d.update_pointer_ray(self, pos)
            if isinstance(parent, TerrainViewport3D) and parent._pad_gizmo_3d.is_dragging:
                parent._pad_gizmo_3d.update_viewport_drag(parent, pos)
                return
            hit = self.pick_terrain(pos)
            if hit is not None:
                self.terrain_dragged.emit(hit[0])
            return
        if handle_vmf_canvas_hover_move_3d(self, pos):
            return
        selects = self._edit_tool in (EditorTool.SELECT, EditorTool.DELETE)
        parent = self.parentWidget()
        if isinstance(parent, TerrainViewport3D):
            parent._prop_snap_3d.update_pointer_ray(self, pos)
        if self._edit_tool is EditorTool.SELECT and isinstance(parent, TerrainViewport3D):
            over_handle = parent._pad_gizmo_3d.update_viewport_hover(parent, pos)
            self.setCursor(Qt.CursorShape.SizeAllCursor if over_handle else Qt.CursorShape.ArrowCursor)
        hit, prop = self._pick_pointer(pos, pick_props=selects)
        struct_id = self._pick_structure_3d(pos, hit) if (selects and prop is None) else None
        mp_sel = self._mprefab_3d.pick_canvas_3d(self, pos, hit) if (selects and prop is None and struct_id is None) else None
        starter_sel = mp_sel or (self._pick_starter_3d(pos, hit) if (selects and prop is None and struct_id is None) else None)
        world = hit[0] if hit is not None else None
        selection = self._pointer_selection(world, prop, struct_id, starter_sel) if selects else None
        if prop is not None:
            world = Point2D(prop.x, prop.y)
        elif world is None and struct_id is not None and struct_id in self._structures_by_id:
            st_obj = self._structures_by_id[struct_id]
            world = Point2D(st_obj.x, st_obj.y)
        elif world is None and mp_sel is not None:
            world = self._mprefab_3d.box_center(mp_sel.object_id)
        elif world is None and starter_sel is not None:
            sbox = self._ghost_gizmo_3d.starter_box(starter_sel.object_id)
            if sbox is not None:
                world = Point2D(sbox.x, sbox.y)
        if world is not None:
            self._selection_3d.last_hover_world_xyz = (float(world.x), float(world.y), float(hit[1]) if hit is not None else 0.0)
        self.terrain_hovered.emit(world, selection)
        self.hovered.emit(probe_terrain_at(self._terrain_result, world.x, world.y) if world is not None else None)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if handle_vmf_canvas_release_3d(self, event, TerrainViewport3D):
            return
        if event.button() == Qt.MouseButton.LeftButton and self._claiming_left_drag:
            self._claiming_left_drag = False
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D) and parent._pad_gizmo_3d.is_dragging:
                self._last_pos = None
                parent._pad_gizmo_3d.finish_viewport_drag(parent)
                return
            hit = self.pick_terrain(event.position()) if event.position() != self._last_pos else None
            self._last_pos = None
            self.terrain_released.emit(hit[0] if hit is not None else None)
            return
        if event.button() == Qt.MouseButton.LeftButton and self._empty_select_click and event.position() == self._last_pos:
            self.empty_clicked.emit()
        self._empty_select_click = False
        self._drag_mode = None
        self._last_pos = None

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API name
        handle_canvas_wheel_3d(self, event, TerrainViewport3D)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        key = event.key()
        if key == Qt.Key.Key_F5:
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                want = PlaytestMode.TANK if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else (PlaytestMode.EDITOR if self._playtest_active else PlaytestMode.WALK)
                ok, msg, _ev = spawn_playtest_here_3d(parent, want, use_cursor=(want is not PlaytestMode.EDITOR))
                if not ok:
                    parent._show_hint_text(f"Cannot spawn here: {msg}")
                event.accept(); return
        if self._playtest_active:
            if event.isAutoRepeat():
                event.accept()
                return
            parent = self.parentWidget()
            if key == Qt.Key.Key_Escape:
                if isinstance(parent, TerrainViewport3D):
                    parent.set_playtest_mode(PlaytestMode.EDITOR)
                event.accept()
                return
            if key in (Qt.Key.Key_Alt, Qt.Key.Key_Tab):
                self.set_playtest_mouselook(True, unlocked=not self._playtest_mouselook_unlocked)
                event.accept()
                return
            if key in (Qt.Key.Key_C, Qt.Key.Key_F) and not (event.modifiers() & _COMMAND_MODIFIERS):
                if isinstance(parent, TerrainViewport3D):
                    parent.toggle_playtest_tank_camera()
                event.accept()
                return
            if key == Qt.Key.Key_R and not (event.modifiers() & _COMMAND_MODIFIERS):
                if isinstance(parent, TerrainViewport3D):
                    parent.unstuck_playtest_vehicle()
                event.accept()
                return
            if key in (Qt.Key.Key_BracketLeft, Qt.Key.Key_BracketRight) and not (event.modifiers() & _COMMAND_MODIFIERS):
                if isinstance(parent, TerrainViewport3D):
                    parent.cycle_playtest_vehicle(-1 if key == Qt.Key.Key_BracketLeft else 1)
                event.accept()
                return
            if key == Qt.Key.Key_Space:
                if isinstance(parent, TerrainViewport3D):
                    parent._playtest.set_action_pressed("jump", True)
                event.accept()
                return
            if key == Qt.Key.Key_Control:
                if isinstance(parent, TerrainViewport3D):
                    parent._playtest.set_action_pressed("crouch", True)
                event.accept()
                return
            if not (event.modifiers() & (Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier)):
                action = resolve_fly_action_for_key_event(event)
                if action is not None and isinstance(parent, TerrainViewport3D):
                    parent._playtest.set_action_pressed(action, True)
                    event.accept()
                    return
            return
        if event.modifiers() & _COMMAND_MODIFIERS:
            super().keyPressEvent(event)
            return
        action = resolve_fly_action_for_key_event(event)
        if action is not None:
            if self._drag_mode == "look" and action != "boost":
                self._right_click_tracker.suppress()
            self._keys_down.add(action)
            if (self._keys_down - {"boost"}) and not self._fly_timer.isActive():
                self._last_fly_time = time.monotonic()
                self._fly_timer.setInterval(max(4, int(round(1000.0 / self._monitor_refresh_hz()))))
                self._fly_timer.start()
            event.accept(); return
        if key == Qt.Key.Key_G:
            self.snap_to_ground()
            return
        if key == Qt.Key.Key_F:
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                parent._on_focus_or_overview_shortcut_3d()
            return
        if key == Qt.Key.Key_Escape:
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                parent.handle_escape()
            return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                if parent._map_zone_3d.active_vertex_count >= 3:
                    parent._map_zone_3d.finish_polygon(parent)
                elif len(parent._prop_zone_points) >= 3:
                    parent.finish_active_prop_zone_3d()
                elif parent._route_drawing and len(parent._route_points) >= 2:
                    parent.finish_active_route_3d()
            return
        if key == Qt.Key.Key_Backspace:
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                if parent._route_drawing or parent._route_points:
                    parent._pop_route_point()
                elif not parent._playtest.active:
                    parent._delete_selected_3d()
            return
        if key == Qt.Key.Key_BracketLeft:
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                parent._nudge_brush(-1)
            return
        if key == Qt.Key.Key_BracketRight:
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                parent._nudge_brush(1)
            return
        parent = self.parentWidget()
        if key == Qt.Key.Key_Control and isinstance(parent, TerrainViewport3D):
            parent._refresh_tool_overlay()
            parent.context_changed.emit()
        elif isinstance(parent, TerrainViewport3D) and parent._prop_snap_3d.handle_quick_key_3d(parent, int(key), event.modifiers()):
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._playtest_active:
            if event.isAutoRepeat():
                event.accept()
                return
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                key = event.key()
                if key in (Qt.Key.Key_Alt, Qt.Key.Key_Tab):
                    event.accept()
                    return
                if key == Qt.Key.Key_Space:
                    parent._playtest.set_action_pressed("jump", False)
                elif key == Qt.Key.Key_Control:
                    parent._playtest.set_action_pressed("crouch", False)
                else:
                    action = resolve_fly_action_for_key_event(event)
                    if action is not None:
                        parent._playtest.set_action_pressed(action, False)
            super().keyReleaseEvent(event)
            return
        if event.key() == Qt.Key.Key_Control and isinstance(self.parentWidget(), TerrainViewport3D):
            self.parentWidget()._refresh_tool_overlay()
            self.parentWidget().context_changed.emit()
        action = resolve_fly_action_for_key_event(event)
        if action is not None:
            self._keys_down.discard(action)
        if not (self._keys_down - {"boost"}):
            self._fly_timer.stop()
        super().keyReleaseEvent(event)

    def focusNextPrevChild(self, next_child: bool) -> bool:  # noqa: N802 - Qt API name
        if self._playtest_active:
            return False
        return super().focusNextPrevChild(next_child)

    def focusOutEvent(self, event) -> None:  # noqa: N802 - Qt API name
        reset_canvas_input_state_3d(self, TerrainViewport3D)
        super().focusOutEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._playtest_last_mouse = None
        self.hovered.emit(None)
        self.terrain_hovered.emit(None, None)
        super().leaveEvent(event)

    def _fly_step(self) -> None:
        now = time.monotonic()
        dt = max(0.001, min(0.1, now - self._last_fly_time)) if self._last_fly_time > 0.0 else (1.0 / 60.0)
        self._last_fly_time = now
        # Frame-rate independent, sublinearly damped speed (identical feel on 60/144/240 Hz monitors).
        speed_per_sec = self.camera.fly_speed_hu_per_sec(boost=("boost" in self._keys_down))
        step = speed_per_sec * dt
        fwd = (1.0 if "forward" in self._keys_down else 0.0) - (1.0 if "back" in self._keys_down else 0.0)
        right = (1.0 if "right" in self._keys_down else 0.0) - (1.0 if "left" in self._keys_down else 0.0)
        up = (1.0 if "up" in self._keys_down else 0.0) - (1.0 if "down" in self._keys_down else 0.0)
        if fwd or right or up:
            self.camera.fly(fwd * step, right * step, up * step)
            self.camera_changed.emit()
            self.update()

    def snap_to_ground(self) -> None:
        yaw_rad = math.radians(self.camera.yaw_deg)
        sx = self.camera.target_x + math.sin(yaw_rad) * 320.0
        sy = self.camera.target_y + math.cos(yaw_rad) * 320.0
        if self._scene_backend is not None and not self._scene_backend.capabilities.supports_procedural_generation:
            b = self._scene_backend.surface.bounds
            sx = max(b.min_x + 64.0, min(b.max_x - 64.0, sx))
            sy = max(b.min_y + 64.0, min(b.max_y - 64.0, sy))
            hit = self._scene_backend.surface.sample_ground(sx, sy)
            if hit is not None:
                gz = float(hit.z)
            else:
                hf = self._scene_backend.surface.primary_heightfield
                gz = float(np.median(hf.values)) if hf.values.size > 0 else float(b.center_z)
            self.camera.preset_ground_eye(sx, sy, gz * self.z_scale, yaw_deg=self.camera.yaw_deg, eye_height_hu=96.0)
            self.camera_changed.emit()
            self._mark_dirty_and_update()
            return
        if self._terrain_result is None:
            return
        hf = self._terrain_result.heightfield
        sx = max(-hf.world_width_hu * 0.48, min(hf.world_width_hu * 0.48, sx))
        sy = max(-hf.world_height_hu * 0.48, min(hf.world_height_hu * 0.48, sy))
        probe = probe_terrain_at(self._terrain_result, sx, sy)
        gz = probe.z_hu if probe is not None else float(np.median(hf.values))
        self.camera.preset_ground_eye(sx, sy, gz * self.z_scale, yaw_deg=self.camera.yaw_deg, eye_height_hu=96.0)
        self.camera_changed.emit()
        self.update()


class TerrainViewport3D(QWidget):
    """Complete interactive 3D terrain viewport & direct 3D map editor."""

    view_selected = Signal(str)
    overlays_changed = Signal(object)
    viewport_changed = Signal(object)
    tool_changed = Signal(object)       # EditorTool
    tactical_overlays_changed = Signal()
    selection_changed = Signal(object)  # Selection | None
    symmetry_changed = Signal(object)   # SymmetryMode
    fix_symmetry_requested = Signal(object)  # SymmetryFixOptions
    snap_changed = Signal(float)        # grid_hu
    snap_mode_changed = Signal(object)  # SnapMode
    message = Signal(str)
    context_changed = Signal()
    context_menu_requested = Signal(object, object)  # (QPoint global_pos, tuple[float, float, float] | None)
    layout_edited = Signal()
    vmf_object_selected = Signal(object)
    vmf_face_picked = Signal(int, float, float, float, str)
    vmf_io_target_picked = Signal(str)
    vmf_io_pick_cancelled = Signal()
    vmf_object_toggled = Signal(str)
    vmf_object_moved = Signal(str, float, float, float, bool)
    vmf_entity_transform_preview = Signal(str, object, object, bool)
    vmf_place_requested = Signal(float, float, float)
    vmf_mprefab_place_requested = Signal(str, float, float, float, float, float)
    vmf_mprefab_rotate_requested = Signal(str, float)
    vmf_structure_requested = Signal(str, float, float, float, float)
    vmf_route_finished = Signal(object)  # tuple[tuple[float, float], ...]
    vmf_object_delete_requested = Signal(str)
    vmf_objects_delete_requested = Signal(object)
    vmf_duplicate_requested = Signal()
    vmf_sculpt_dab = Signal(str, float, float, float, float, object, str)
    vmf_sculpt_stroke_preview = Signal(str, object, float, float, object, str)
    vmf_sculpt_committed = Signal()
    vmf_sculpt_cancelled = Signal()
    vmf_base_requested = Signal(str, float, float, float)
    vmf_resource_requested = Signal(float, float, float)
    vmf_cordon_changed = Signal(object, bool)
    vmf_build_plot_requested = Signal(float, float, float, float)
    vmf_clear_sculpts_requested = Signal()
    vmf_clear_paint_requested = Signal()
    vmf_block_zone_box_requested = Signal(float, float, float, float, object, bool)
    vmf_block_zone_polygon_requested = Signal(object, object, bool)
    vmf_block_zone_erase_requested = Signal(float, float, float, object)
    vmf_clear_block_zones_requested = Signal()
    z_cutaway_changed = Signal(object)  # ZCutawayState

    _PROP_RADIUS = {kind.kind_id: kind.footprint_radius_hu for kind in PROP_KINDS}

    _SYMMETRY_CYCLE = (
        (SymmetryMode.OFF, "Sym"),
        (SymmetryMode.POINT_180, "Sym: 180°"),
        (SymmetryMode.MIRROR_X, "Sym: ↔ X"),
        (SymmetryMode.MIRROR_Y, "Sym: ↕ Y"),
        (SymmetryMode.QUAD_XY, "Sym: 4-Way"),
    )

    _SUN_SHADOWS_SETTINGS_KEY = "viewport3d/sun_shadows"
    _GRASS_PREVIEW_SETTINGS_KEY = "viewport3d/grass_preview"
    _WIREFRAME_SETTINGS_KEY = "viewport3d/wireframe_overlay"

    def __init__(
        self,
        controller: ProjectController,
        parent: QWidget | None = None,
        *,
        settings: QSettings | None = None,
    ):
        super().__init__(parent)
        self.controller = controller
        app = QApplication.instance()
        if settings is not None:
            self._settings: QSettings | None = settings
        elif app is not None and app.platformName() != "offscreen":
            self._settings = QSettings()
        else:
            self._settings = None
        self._state: ProjectState | None = None
        self._terrain: TerrainResult | None = None
        self._appearance_rgb: np.ndarray | None = None
        self._appearance_source: object | None = None
        self._overlay_flags = MapOverlayFlags()
        self._camera_initialized_for: object | None = None
        self._defer_sculpt_views: bool = False

        self.current_tool = EditorTool.SELECT
        self.symmetry_mode = self.controller.state.symmetry_mode
        self.snap_grid_hu = DEFAULT_SNAP_GRID_HU
        self.selection: Selection | None = None
        self._hover_world: Point2D | None = None
        self._hover_selection: Selection | None = None
        self._embedded_palette_visible = True
        self._external_banner_active = False

        # Active 3D editing gestures
        self._sculpt_3d = SculptController3D(
            self,
            get_terrain=lambda: self._terrain,
            get_options=lambda: self.tool_options_bar,
            get_symmetry_mode=lambda: self.symmetry_mode,
        )
        self._sculpt_3d.preview_ready.connect(self._on_sculpt_preview_ready_3d)
        self._pad_gizmo_3d = PadGizmoController3D()
        self._ghost_gizmo_3d = GhostGizmoController3D()
        self._mprefab_3d = MprefabViewportBridge3D()
        self._prop_snap_3d = PropSnapController3D()
        self._ghost_prefetcher = VpkGhostModelPrefetcher(self)
        self._ghost_prefetcher.model_ready.connect(lambda m, s, p: self._ghost_prefetcher.apply_ready_to_viewport(self, m, s, p))
        self._paint_points: list[Point2D] | None = None
        self._live_paint_splat: np.ndarray | None = None
        self._playtest_idle_ticks: int = 0
        self._prop_spray_points: list[Point2D] | None = None
        self._prop_erase_points: list[Point2D] | None = None
        self._prop_zone_points: list[Point2D] = []
        self._multi_selection: list[Selection] = []
        self._map_zone_3d = MapZoneToolController3D()
        self._drag_selection: Selection | None = None
        self._drag_start_world: Point2D | None = None
        self._drag_origin_world: Point2D | None = None
        self._drag_current_world: Point2D | None = None
        self._route_drawing: bool = False
        self._route_start: RouteEndpoint | RouteAttachment | None = None
        self._route_points: list[Point2D] = []
        self._bend_3d: _Bend3D | None = None
        self._measure_start: Point2D | None = None
        self._measure_result: RulerMeasurement | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Single docked 36px viewport header bar (identical geometry to 2D MapEditor)
        self.header_bar = ViewportHeaderBar(self)
        hdr_layout = configure_viewport_header_bar(self.header_bar)
        layout.addWidget(self.header_bar, 0)

        self.canvas = _GLCanvas3D(self)
        self.selection_3d = self.canvas._selection_3d
        self.canvas._ghost_gizmo_3d = self._ghost_gizmo_3d
        self.canvas._mprefab_3d = self._mprefab_3d
        self.canvas._object_at_world = self._object_at_world
        layout.addWidget(self.canvas, 1)

        # Floating tool palette (only visible when embedded without the docked MainWindow rail)
        self.tool_palette = MapToolPalette(self)
        self.tool_palette.tool_selected.connect(self.set_tool)

        # Docked view switch (exact 1:1 position & height with 2D MapEditor)
        self.view_switch = MapViewSwitch(self.header_bar, docked=True)
        self.view_switch.view_selected.connect(self.view_selected)
        self.view_switch.fit_requested.connect(self.reset_overview)
        hdr_layout.addWidget(self.view_switch, 0)
        self._playtest_divider = create_header_divider(self.header_bar)
        hdr_layout.addWidget(self._playtest_divider, 0)

        # Docked Play-in-Editor switcher (Editor | Walk | Drive + Vehicle Picker)
        self._playtest = PlaytestController3D(self)
        self._playtest_world: PlaytestWorld | None = None
        self._playtest_saved_z_scale: float = 1.0
        self._playtest_timer = QTimer(self)
        self._playtest_timer.setInterval(16)
        self._playtest_timer.timeout.connect(self._on_playtest_tick)
        self.playtest_bar = PlaytestModeBar(self.header_bar)
        self.playtest_bar.mode_requested.connect(self.set_playtest_mode)
        self.playtest_bar.vehicle_selected.connect(self.set_playtest_vehicle)
        self.playtest_bar.vehicle_menu.aboutToHide.connect(self._restore_playtest_focus)
        hdr_layout.addWidget(self.playtest_bar, 0)

        hdr_layout.addStretch(1)

        # Right side of header: In-Game | [Height >1× Pill] Overlays | Sym + Fix Sym + Snap
        self.controls_bar = QFrame(self.header_bar)
        self.controls_bar.setObjectName("mapOverlay")
        self.controls_bar.setProperty("docked", True)
        self.controls_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar = QHBoxLayout(self.controls_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(HEADER_GROUP_SPACING)

        self.in_game_button = QToolButton(self.controls_bar)
        self.in_game_button.setObjectName("mapLayerButton")
        self.in_game_button.setCheckable(True)
        self.in_game_button.setText("In-Game")
        self.in_game_button.setToolTip(
            "Clean Empires in-game preview: hides editor ribbons/markers/overlays, locks 1× scale, and uses authentic Source fog & FOV."
        )
        apply_header_control_height(self.in_game_button)
        self.in_game_button.toggled.connect(self.set_in_game_mode)
        bar.addWidget(self.in_game_button)
        self._in_game_divider = create_header_divider(self.controls_bar)
        bar.addWidget(self._in_game_divider)
        self._saved_editor_state: dict[str, object] | None = None

        self.z_scale_warn_pill = ElevationScaleWarningPill(self.controls_bar)
        self.z_scale_warn_pill.reset_requested.connect(self._reset_z_scale)
        bar.addWidget(self.z_scale_warn_pill)
        self.z_cutaway_button = mount_z_cutaway_button_3d(self, bar)

        self.overlays_menu = QMenu(self.controls_bar)
        self.toggle_buttons: dict[str, QToolButton] = {}
        init_shadows = self._load_bool_setting(self._SUN_SHADOWS_SETTINGS_KEY, True)
        init_grass = self._load_bool_setting(self._GRASS_PREVIEW_SETTINGS_KEY, True)
        init_wireframe = self._load_bool_setting(self._WIREFRAME_SETTINGS_KEY, False)
        self.canvas.show_shadows = init_shadows
        self.canvas.show_grass = init_grass
        self.canvas.show_wireframe = init_wireframe
        add_popover_section(self.overlays_menu, "SCENE VISIBILITY", first=True)
        for key, title, sub, tip, checked in (
            ("props", "Props (Trees & Rocks)", "3D vegetation and cover models", "Show 3D trees, rocks and bushes.", True),
            ("shadows", "Sun Shadows", "Real-time directional 3D shadows", "Render real-time directional shadows from cliffs, trees, and buildings.", init_shadows),
            ("grass", "Grass Preview", "Near-camera detail grass tufts", "Show animated near-camera grass tufts matching detail.vbsp.", init_grass),
            ("routes", "Routes & Waypoints", "3D lane ribbons over terrain", "Show 3D route ribbons.", True),
            ("markers", "Base & Build Pads", "BE/NF scale buildings & plots", "Show BE/NF base scale buildings, refineries and build plots.", True),
            ("fog", "Atmospheric Fog", "Source horizon distance fog", "Atmospheric distance fog matching the skybox.", True),
            ("skybox", "Skybox Bounds", "Playable skybox walls & ceiling", "Show translucent architectural skybox walls and ceiling bounds.", False),
        ):
            btn = add_popover_toggle_row(self.overlays_menu, title=title, subtitle=sub, tooltip=tip, checked=checked)
            btn.toggled.connect(self._on_toggle_changed)
            self.toggle_buttons[key] = btn

        add_popover_section(self.overlays_menu, "TERRAIN ANALYSIS")
        for key, title, sub, tip, checked in (
            ("slope", "Slope Heatmap", "Tank & infantry steepness angles", "Blend slope angle heatmap onto 3D terrain.", False),
            ("walkability", "Walkability Zones", "Blocked & reopened zones", "Blend blocked zones (red hatched) and reopened zones (blue) onto 3D terrain.", False),
            ("contours", "Contour Lines", "Elevation steps (256 / 1024 HU)", "Blend contour lines onto 3D terrain.", False),
            ("wireframe", "Wireframe Mesh", "Displacement & triangle grid", "Overlay wireframe mesh and tile boundaries on 3D terrain.", init_wireframe),
            ("vis_blockers", "VIS Blockers", "Buried nodraw cores & hint plane", "Show translucent buried VVIS mountain cores and horizontal toolshint plane.", False),
        ):
            btn = add_popover_toggle_row(self.overlays_menu, title=title, subtitle=sub, tooltip=tip, checked=checked)
            btn.toggled.connect(self._on_toggle_changed)
            self.toggle_buttons[key] = btn

        add_popover_section(self.overlays_menu, "ELEVATION SCALE")
        self.elevation_scale_row = ElevationScaleMenuRow(self.overlays_menu, scales=ELEVATION_SCALE_OPTIONS)
        self.elevation_scale_row.scale_selected.connect(self.set_elevation_scale)
        z_scale_action = QWidgetAction(self.overlays_menu)
        z_scale_action.setDefaultWidget(self.elevation_scale_row)
        self.overlays_menu.addAction(z_scale_action)

        self.overlays_button = StudioDropdownButton(self.controls_bar)
        self.overlays_button.setIcon(ui_icon("layers", 12))
        self.overlays_button.setIconSize(QSize(12, 12))
        self.overlays_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.overlays_button.setMenu(self.overlays_menu)
        self.overlays_button.setToolTip("Show or hide 3D scene layers, terrain analysis overlays, and elevation scale.")
        bar.addWidget(self.overlays_button)
        self._sym_divider = create_header_divider(self.controls_bar)
        bar.addWidget(self._sym_divider)

        self.symmetry_button = QToolButton(self.controls_bar)
        self.symmetry_button.setObjectName("mapLayerButton")
        self.symmetry_button.setCheckable(True)
        self.symmetry_button.setText("Sym")
        self.symmetry_button.setToolTip("Cycle symmetry mode (Off → 180° → Mirror X → Mirror Y).")
        apply_header_control_height(self.symmetry_button)
        self.symmetry_button.clicked.connect(self._cycle_symmetry)
        bar.addWidget(self.symmetry_button)

        self.fix_symmetry_button = FixSymmetryMenuButton(self.controls_bar)
        self.fix_symmetry_button.fix_requested.connect(self.fix_symmetry_requested.emit)
        bar.addWidget(self.fix_symmetry_button)

        self.snap_button = SnapMenuButton(self.controls_bar)
        self.snap_button.set_snap_grid(self.snap_grid_hu)
        self.snap_button.grid_changed.connect(lambda g: self.set_snap_grid_hu(g, emit=True))
        self.snap_button.snap_mode_changed.connect(lambda m: self.set_snap_mode(m, emit=True))
        bar.addWidget(self.snap_button)
        hdr_layout.addWidget(self.controls_bar, 0)
        self._header_overflow = build_viewport_3d_header_overflow(
            self, is_drive_mode=lambda: self.playtest_mode is PlaytestMode.TANK, show_fix_symmetry=lambda: not self._is_vmf_mode()
        )
        self._update_overlays_badge()
        self._sync_z_scale_controls()

        self.tool_options_bar = MapToolOptionsBar(self)
        self.tool_options_bar.clear_sculpts_requested.connect(self._clear_sculpts)
        self.tool_options_bar.texture_paint_changed.connect(self._on_texture_paint_options_changed_3d)
        self.tool_options_bar.clear_paint_requested.connect(self._clear_texture_paint_3d)
        self.tool_options_bar.propose_plots_requested.connect(self._propose_plots)
        self.tool_options_bar.sculpt_changed.connect(self._refresh_tool_overlay)
        self.tool_options_bar.sculpt_changed.connect(self.context_changed.emit)
        self.tool_options_bar.walkability_options_changed.connect(self._on_walkability_options_changed_3d)
        self.tool_options_bar.walkability_auto_toggled.connect(self._on_walkability_auto_toggled_3d)
        self.tool_options_bar.clear_walkability_requested.connect(self._clear_walkability_edits_3d)
        self.tool_options_bar.radius_slider.valueChanged.connect(lambda _v: self.context_changed.emit())
        self.tool_options_bar.plot_radius_slider.valueChanged.connect(lambda _v: self.context_changed.emit())
        self.tool_options_bar.prop_options_changed.connect(self._on_prop_options_changed)
        self.tool_options_bar.structure_settings_changed.connect(self._on_structure_options_changed_3d)
        self.tool_options_bar.building_visualizer_changed.connect(self._on_tactical_overlay_changed_3d)
        self.tool_options_bar.artillery_range_changed.connect(self._on_tactical_overlay_changed_3d)
        self._tactical_hud_cache: tuple = (None, (), (), ())
        self.tool_options_bar.prop_display_changed.connect(self.context_changed.emit)
        self.tool_options_bar.prop_picker_requested.connect(self._open_prop_picker_dialog_3d)
        self.tool_options_bar.prop_tool_mode_changed.connect(self._on_prop_tool_mode_changed_3d)
        self.tool_options_bar.finish_prop_zone_requested.connect(self.finish_active_prop_zone_3d)
        self.tool_options_bar.finish_map_zone_requested.connect(lambda: self._map_zone_3d.finish_polygon(self))
        self.tool_options_bar.clear_prop_zones_requested.connect(self._clear_prop_zones_3d)
        self.tool_options_bar.clear_foliage_erases_requested.connect(self._clear_foliage_erases_3d)
        self.tool_options_bar.simplify_route_requested.connect(self._simplify_selected_route_3d)
        self.tool_options_bar.finish_route_requested.connect(self.finish_active_route_3d)
        self.tool_options_bar.bend_radius_changed.connect(lambda _r: (self._position_floating(), self.context_changed.emit()))
        self.tool_options_bar.route_width_committed.connect(self._on_route_width_committed_3d)
        self.tool_options_bar.duplicate_selection_requested.connect(self._duplicate_selected_3d)
        self.tool_options_bar.mirror_selection_requested.connect(self._mirror_selected_3d)
        self.tool_options_bar.focus_selection_requested.connect(self.focus_selection_camera)
        self.tool_options_bar.delete_selection_requested.connect(self._delete_selected_3d)
        sel_bar = self.tool_options_bar.selection_bar
        sel_bar.route_type_changed.connect(self._on_route_type_changed_3d)
        sel_bar.route_variation_committed.connect(self._on_route_variation_committed_3d)
        sel_bar.route_tuning_committed.connect(self._on_route_tuning_committed_3d)
        sel_bar.route_bend_requested.connect(lambda: self.set_tool(EditorTool.CURVE_ROUTE, emit=True))
        sel_bar.junction_height_committed.connect(self._on_junction_height_committed_3d)
        sel_bar.junction_radius_previewed.connect(lambda r: self._pad_gizmo_3d.handle_slider_preview(self, SelectionKind.JUNCTION, r))
        sel_bar.junction_radius_committed.connect(lambda r: self._pad_gizmo_3d.handle_slider_commit(self, SelectionKind.JUNCTION, r))
        sel_bar.junction_radius_reset_requested.connect(lambda: self._pad_gizmo_3d.handle_slider_reset(self, SelectionKind.JUNCTION))
        sel_bar.junction_variation_committed.connect(self._on_junction_variation_committed_3d)
        sel_bar.junction_tuning_committed.connect(self._on_junction_tuning_committed_3d)
        sel_bar.resource_height_committed.connect(self._on_resource_height_committed_3d)
        sel_bar.resource_radius_previewed.connect(lambda r: self._pad_gizmo_3d.handle_slider_preview(self, SelectionKind.RESOURCE, r))
        sel_bar.resource_radius_committed.connect(lambda r: self._pad_gizmo_3d.handle_slider_commit(self, SelectionKind.RESOURCE, r))
        sel_bar.resource_radius_reset_requested.connect(lambda: self._pad_gizmo_3d.handle_slider_reset(self, SelectionKind.RESOURCE))
        sel_bar.resource_value_committed.connect(self._on_resource_value_committed_3d)
        sel_bar.base_height_committed.connect(self._on_base_height_committed_3d)
        sel_bar.base_radius_previewed.connect(lambda r: self._pad_gizmo_3d.handle_slider_preview(self, SelectionKind.BASE, r))
        sel_bar.base_radius_committed.connect(lambda r: self._pad_gizmo_3d.handle_slider_commit(self, SelectionKind.BASE, r))
        sel_bar.base_radius_reset_requested.connect(lambda: self._pad_gizmo_3d.handle_slider_reset(self, SelectionKind.BASE))
        sel_bar.base_starter_buildings_reset_requested.connect(lambda: self._ghost_gizmo_3d.handle_reset_base_buildings(self))
        sel_bar.starter_yaw_previewed.connect(lambda y: self._ghost_gizmo_3d.handle_yaw_preview(self, y))
        sel_bar.starter_yaw_committed.connect(lambda y: self._ghost_gizmo_3d.handle_yaw_commit(self, y))
        sel_bar.starter_z_offset_previewed.connect(lambda z: self._ghost_gizmo_3d.handle_z_offset_preview(self, z))
        sel_bar.starter_z_offset_committed.connect(lambda z: self._ghost_gizmo_3d.handle_z_offset_commit(self, z))
        sel_bar.starter_reset_requested.connect(lambda: self._ghost_gizmo_3d.handle_reset_selected(self))
        sel_bar.build_plot_radius_previewed.connect(lambda r: self._pad_gizmo_3d.handle_slider_preview(self, SelectionKind.BUILD_PLOT, r))
        sel_bar.build_plot_radius_committed.connect(lambda r: self._pad_gizmo_3d.handle_slider_commit(self, SelectionKind.BUILD_PLOT, r))
        sel_bar.build_plot_faction_committed.connect(self._on_build_plot_faction_committed_3d)
        sel_bar.prop_zone_kind_committed.connect(self._on_prop_zone_kind_committed_3d)
        sel_bar.prop_zone_density_committed.connect(self._on_prop_zone_density_committed_3d)
        sel_bar.prop_zone_mix_committed.connect(self._on_prop_zone_mix_committed_3d)
        sel_bar.map_zone_updated.connect(self._on_map_zone_updated_3d)
        bind_mprefab_3d_signals(self)
        self.tool_options_bar.mprefab_placement_chip.line_mode_toggled.connect(
            lambda on: (self._prop_snap_3d.set_line_mode(on), self._refresh_tool_overlay(), self.context_changed.emit())
        )
        layout.addWidget(self.tool_options_bar, 0)

        self.hint = MapHint(self)
        self.cursor_hud = MapCursorHud(self)
        self.playtest_hud = PlaytestTelemetryHud(self)
        self._playtest.state_updated.connect(self._on_playtest_state_updated)
        self._playtest.mode_changed.connect(self.playtest_bar.set_mode)

        # Wire canvas signals
        self.canvas.hovered.connect(self._on_hover_probe)
        self.canvas.camera_changed.connect(self._emit_minimap_box)
        self.canvas.terrain_hovered.connect(self._on_terrain_hovered)
        self.canvas.context_menu_requested.connect(self.context_menu_requested.emit)
        self.canvas.empty_clicked.connect(lambda: self._set_selection_3d(None))
        self.canvas.terrain_pressed.connect(self._on_terrain_pressed)
        self.canvas.terrain_dragged.connect(self._on_terrain_dragged)
        self.canvas.terrain_released.connect(self._on_terrain_released)
        self.canvas.vmf_object_selected.connect(self.vmf_object_selected.emit)
        self.canvas.vmf_face_picked.connect(self.vmf_face_picked.emit)
        self.canvas.vmf_io_target_picked.connect(self.vmf_io_target_picked.emit)
        self.canvas.vmf_object_toggled.connect(self.vmf_object_toggled.emit)
        self.canvas.vmf_object_moved.connect(self.vmf_object_moved.emit)
        self.canvas.vmf_entity_transform_preview.connect(self.vmf_entity_transform_preview.emit)
        self.canvas.vmf_place_requested.connect(self.vmf_place_requested.emit)
        self.canvas.vmf_mprefab_place_requested.connect(self.vmf_mprefab_place_requested.emit)
        self.canvas.vmf_structure_requested.connect(self.vmf_structure_requested.emit)
        self.canvas.vmf_object_delete_requested.connect(self.vmf_object_delete_requested.emit)
        self.canvas.vmf_sculpt_dab.connect(self.vmf_sculpt_dab.emit)
        self.canvas.vmf_sculpt_stroke_preview.connect(self.vmf_sculpt_stroke_preview.emit)
        self.canvas.vmf_sculpt_committed.connect(self.vmf_sculpt_committed.emit)
        self.canvas.vmf_sculpt_cancelled.connect(self.vmf_sculpt_cancelled.emit)
        self.canvas.vmf_base_requested.connect(self.vmf_base_requested.emit)
        self.canvas.vmf_resource_requested.connect(self.vmf_resource_requested.emit)
        self.canvas.vmf_cordon_changed.connect(self.vmf_cordon_changed.emit)
        self.canvas.vmf_build_plot_requested.connect(self.vmf_build_plot_requested.emit)
        self.canvas.vmf_block_zone_box_requested.connect(self.vmf_block_zone_box_requested.emit)
        self.canvas.vmf_block_zone_erase_requested.connect(self.vmf_block_zone_erase_requested.emit)
        delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self)
        delete_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        delete_shortcut.activated.connect(self._delete_selected_3d)
        delete_x_shortcut = QShortcut(QKeySequence(Qt.Key.Key_X), self.canvas)
        delete_x_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        delete_x_shortcut.activated.connect(lambda: self._delete_selected_3d() if (self.current_tool is EditorTool.SELECT and not self._playtest.active) else None)
        self._focus_shortcut = QShortcut(QKeySequence("F"), self)
        self._focus_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._focus_shortcut.activated.connect(self._on_focus_or_overview_shortcut_3d)
        self._ground_shortcut = QShortcut(QKeySequence("G"), self)
        self._ground_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._ground_shortcut.activated.connect(self._on_ground_level_shortcut_3d)
        playtest_shortcut = QShortcut(QKeySequence(Qt.Key.Key_F5), self)
        playtest_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        playtest_shortcut.activated.connect(lambda: self.set_playtest_mode(PlaytestMode.EDITOR if self._playtest.active else PlaytestMode.WALK))
        drive_shortcut = QShortcut(QKeySequence("Shift+F5"), self)
        drive_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        drive_shortcut.activated.connect(lambda: self.set_playtest_mode(PlaytestMode.EDITOR if (self._playtest.active and self._playtest.mode is PlaytestMode.TANK) else PlaytestMode.TANK))

        self._show_tool_hint()
        self.set_symmetry_mode(self.symmetry_mode, emit=False)

    @property
    def camera(self) -> OrbitFlyCamera:
        return self.canvas.camera

    @property
    def transform_gizmo_3d(self) -> TransformGizmo3DController:
        return self.canvas._transform_gizmo_3d

    def set_transform_gizmo_mode(self, mode: str) -> None:
        self.canvas._transform_gizmo_3d.set_mode(mode)
        self.canvas._mark_dirty_and_update()

    def set_transform_normal_snap(self, enabled: bool) -> None:
        self.canvas._transform_gizmo_3d.set_normal_snap_enabled(bool(enabled))
        self.canvas._mark_dirty_and_update()

    def set_embedded_palette_visible(self, visible: bool) -> None:
        self._embedded_palette_visible = bool(visible)
        self.tool_palette.setVisible(self._embedded_palette_visible)
        self._position_floating()

    def set_external_banner_active(self, active: bool) -> None:
        self._external_banner_active = bool(active)
        if self._external_banner_active:
            self.hint.setVisible(False)
        else:
            self.hint.show_text(self.hint.text())

    def _show_hint_text(self, text: str) -> None:
        self.hint.show_text(text)
        if self._external_banner_active:
            self.hint.setVisible(False)

    # ------------------------------------------------------------ tool & state sync
    def start_mprefab_placement(self, asset_id: str, *, yaw_degrees: float = 0.0, z_offset_hu: float = 0.0) -> None:
        if self.current_tool is not EditorTool.PROP:
            self.set_tool(EditorTool.PROP, emit=True)
        self._mprefab_3d.start_placement(asset_id, yaw_degrees=yaw_degrees, z_offset_hu=z_offset_hu)
        self.tool_options_bar.mprefab_placement_chip.set_active_prefab(asset_id, yaw_degrees=yaw_degrees, z_offset_hu=z_offset_hu)
        self._sync_prop_options()
        self._position_floating()
        self._refresh_tool_overlay()
        self.context_changed.emit()

    def cancel_mprefab_placement(self) -> None:
        self._prop_snap_3d.cancel_line()
        if self._mprefab_3d.cancel_placement():
            self._mprefab_3d.active_ghosts = ()
            if self._is_vmf_mode():
                self.canvas.set_tool_overlay_mesh(None)
                self.canvas._mark_dirty_and_update()
            self.tool_options_bar.mprefab_placement_chip.set_active_prefab(None)
            self._sync_prop_options()
            self._position_floating()
            self._refresh_tool_overlay()
            self.context_changed.emit()

    def set_tool(self, tool: EditorTool, *, emit: bool = True) -> None:
        if self.current_tool is tool:
            return
        if tool is not EditorTool.PROP:
            self.cancel_mprefab_placement()
        self._cancel_active_gesture()
        self.current_tool = tool
        self.tool_palette.set_current(tool)
        self._sync_prop_options()
        self.canvas.set_edit_tool(tool, walkability_brush_mode=self.tool_options_bar.walkability_brush_mode)
        self._position_floating()
        self._show_tool_hint()
        self._ghost_prefetcher.prefetch_for_viewport(self)
        self._refresh_tool_overlay()
        self.context_changed.emit()
        if emit:
            self.tool_changed.emit(tool)

    def set_symmetry_mode(self, mode: SymmetryMode, *, emit: bool = False) -> None:
        self.symmetry_mode = mode
        for m, label in self._SYMMETRY_CYCLE:
            if m is mode:
                self.symmetry_button.blockSignals(True)
                self.symmetry_button.setText(label)
                self.symmetry_button.setChecked(mode is not SymmetryMode.OFF)
                self.symmetry_button.blockSignals(False)
                break
        self.controls_bar.adjustSize()
        self._sync_prop_options()
        self._position_floating()
        self._refresh_tool_overlay()
        if emit:
            self.symmetry_changed.emit(mode)

    def _cycle_symmetry(self) -> None:
        modes = [m for m, _ in self._SYMMETRY_CYCLE]
        nxt = modes[(modes.index(self.symmetry_mode) + 1) % len(modes)]
        self.set_symmetry_mode(nxt, emit=True)

    def set_snap_grid_hu(self, grid_hu: float, *, emit: bool = False) -> None:
        self.snap_grid_hu = max(0.0, float(grid_hu))
        self.snap_button.set_snap_grid(self.snap_grid_hu)
        self.controls_bar.adjustSize()
        self._sync_prop_options()
        self._position_floating()
        self._refresh_tool_overlay()
        if emit:
            self.snap_changed.emit(self.snap_grid_hu)

    def set_snap_mode(self, mode: SnapMode, *, emit: bool = False) -> None:
        self._prop_snap_3d.set_snap_mode(mode)
        self.snap_button.set_snap_mode(mode)
        self.controls_bar.adjustSize()
        self._refresh_tool_overlay()
        if emit:
            self.snap_mode_changed.emit(mode)

    def _snap_world(self, point: Point2D, *, modifiers: Any = None) -> Point2D:
        if is_ctrl_freehand_active(modifiers):
            return self._limit_world(point)
        return self._limit_world(snap_point(point, self.snap_grid_hu))

    def _nudge_brush(self, delta: int) -> None:
        if self._is_vmf_mode() and self.current_tool is EditorTool.SELECT and self.canvas._vmf_selected_mprefab_id:
            self.vmf_mprefab_rotate_requested.emit(self.canvas._vmf_selected_mprefab_id, float(delta) * 15.0)
            return
        if self._mprefab_3d.handle_step_3d(self, delta):
            return
        if self.current_tool is EditorTool.SCULPT:
            self.tool_options_bar.adjust_sculpt_radius(delta)
            self._position_floating()
            self._refresh_tool_overlay()
        elif self.current_tool is EditorTool.TEXTURE_PAINT:
            self.tool_options_bar.adjust_texture_paint_radius(delta)
            self._position_floating()
            self._refresh_tool_overlay()
        elif self.current_tool is EditorTool.WALKABILITY_ZONE:
            if self.tool_options_bar.walkability_brush_mode in ("block", "unblock"):
                self.tool_options_bar.adjust_walkability_radius(delta)
                if self._is_vmf_mode():
                    self.canvas._update_vmf_brush_overlay()
                self._position_floating()
                self._refresh_tool_overlay()
        elif self.current_tool is EditorTool.CURVE_ROUTE or (
            self.current_tool is EditorTool.SELECT
            and self.selection is not None
            and self.selection.kind is SelectionKind.ROUTE
        ):
            self.tool_options_bar.adjust_bend_radius(delta)
            self._position_floating()
            self._refresh_tool_overlay()
        elif self.current_tool is EditorTool.PROP and self.tool_options_bar.prop_tool_mode in (
            PropToolMode.SPRAY,
            PropToolMode.ERASE,
        ):
            self.tool_options_bar.adjust_prop_brush_radius(delta)
            self._position_floating()
            self._refresh_tool_overlay()
        elif self.current_tool is EditorTool.SELECT and self._selected_props_3d():
            selected = self._selected_props_3d()
            if self._try(lambda: self.controller.rotate_prop_selections(selected, delta * 15.0)):
                self._emit_status(f"Rotated {len(selected)} prop{'s' if len(selected) != 1 else ''} by {delta * 15:+.0f}° in 3D.")
            self._refresh_tool_overlay()
        elif self.current_tool is EditorTool.PROP or (self.selection is not None and self.selection.kind is SelectionKind.PROP):
            self.tool_options_bar.rotate_prop_yaw(delta * 15.0)
            self._refresh_tool_overlay()
        elif self.current_tool is EditorTool.STRUCTURE:
            self.tool_options_bar.rotate_structure_yaw(delta * 15.0)
            self._refresh_tool_overlay()
        elif self.current_tool is EditorTool.BUILDING_VISUALIZER:
            self.tool_options_bar.building_visualizer_widget.rotate_yaw(delta * 15.0)
            self._refresh_tool_overlay()
        elif self.current_tool is EditorTool.SELECT and self.selection is not None and self.selection.kind is SelectionKind.STARTER_BUILDING:
            self._ghost_gizmo_3d.nudge_selected_yaw(self, delta * 15.0)
            self._sync_prop_options()
            self._refresh_tool_overlay()
        elif self.current_tool is EditorTool.SELECT and self.selection is not None and self.selection.kind is SelectionKind.STRUCTURE:
            if self._try(
                lambda: self.controller.rotate_structure_selections(
                    (self.selection,), delta * 15.0, symmetry_mode=self.symmetry_mode
                )
            ):
                self._emit_status(f"Rotated structure by {delta * 15:+.0f}° in 3D.")
            self._sync_prop_options()
            self._refresh_tool_overlay()

    def _simplify_selected_route_3d(self) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.ROUTE:
            return
        try:
            route = self.controller.route(self.selection.object_id)
        except StopIteration:
            return
        new_points, new_controls = simplify_route(route.points, width_hu=route.width_hu)
        if new_points == route.points and new_controls == route.control_points:
            self._emit_status(f"{route.route_id} is already clean and smooth.")
            return
        updated = replace(route, points=new_points, control_points=new_controls)
        if self._try(lambda: self.controller.update_route(updated)):
            interior = max(0, len(new_controls) - 2)
            self._emit_status(f"Smoothed {route.route_id} to {interior} curve handle(s). Ctrl+Z undoes.")
            self.layout_edited.emit()
        self._refresh_tool_overlay()

    def _on_route_width_committed_3d(self, width_hu: float) -> None:
        if self.selection is None or self.selection.kind is not SelectionKind.ROUTE:
            return
        try:
            route = self.controller.route(self.selection.object_id)
        except StopIteration:
            return
        width = float(width_hu)
        if width <= 0.0 or abs(width - float(route.width_hu)) < 1e-6:
            return
        updated = self._try_result(
            lambda: self.controller.set_route_width(route.route_id, width, symmetry_mode=self.symmetry_mode)
        )
        if updated:
            if len(updated) > 1:
                self._emit_status(
                    f"Set {updated[0].route_id} & {updated[1].route_id} width to {width:.0f} HU (mirrored). Ctrl+Z undoes."
                )
            else:
                self._emit_status(f"Set {route.route_id} width to {width:.0f} HU. Ctrl+Z undoes.")
            self.layout_edited.emit()
        self._sync_prop_options()
        self._refresh_tool_overlay()

    # ------------------------------------------------------------ Unified bottom selection handlers (3D)
    def _active_selections_3d(self) -> tuple[Selection, ...]:
        if self._multi_selection:
            return tuple(self._multi_selection)
        return (self.selection,) if self.selection is not None else ()

    def _is_vmf_backend_3d(self) -> bool:
        return (
            self.canvas._scene_backend is not None
            and not self.canvas._scene_backend.capabilities.supports_procedural_generation
        )

    def _on_route_type_changed_3d(self, value: str) -> None:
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
        self._sync_prop_options()

    def _on_route_variation_committed_3d(self, height_variation: float) -> None:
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
        self._sync_prop_options()

    def _on_route_tuning_committed_3d(self, payload: dict) -> None:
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
        self._sync_prop_options()

    def _on_junction_height_committed_3d(self, base_height: float) -> None:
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
                self._emit_status(warn)
            self.layout_edited.emit()
        self._sync_prop_options()

    def _on_junction_variation_committed_3d(self, height_variation: float) -> None:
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
        self._sync_prop_options()

    def _on_junction_tuning_committed_3d(self, payload: dict) -> None:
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
        self._sync_prop_options()

    def _on_resource_height_committed_3d(self, base_height: float) -> None:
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
                self._emit_status(warn)
            self.layout_edited.emit()
        self._sync_prop_options()

    def _on_resource_value_committed_3d(self, value_multiplier: float) -> None:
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
            self._emit_status(f"Set {res.resource_id} income multiplier to {value_multiplier:.2f}×. Ctrl+Z undoes.")
            self.layout_edited.emit()
        self._sync_prop_options()

    def _on_base_height_committed_3d(self, base_height: float) -> None:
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
                self._emit_status(warn)
            self.layout_edited.emit()
        self._sync_prop_options()

    def _on_build_plot_faction_committed_3d(self, faction: Faction | None) -> None:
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
            self._emit_status(f"Assigned {plot.plot_id} to {label}. Ctrl+Z undoes.")
            self.layout_edited.emit()
        self._sync_prop_options()

    def _on_prop_zone_kind_committed_3d(self, kind: PropZoneKind) -> None:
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
            self._emit_status(f"Changed {zone.zone_id} to {kind.value.title()} zone. Ctrl+Z undoes.")
        self._sync_prop_options()

    def _on_prop_zone_density_committed_3d(self, density: float) -> None:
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
            self._emit_status(f"Set {zone.zone_id} density to {density:.1f}×. Ctrl+Z undoes.")
        self._sync_prop_options()

    def _on_prop_zone_mix_committed_3d(self, mix: tuple) -> None:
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
            self._emit_status(
                f"Updated {zone.zone_id} mix ({len(mix)} entries). Ctrl+Z undoes."
                if mix
                else f"Reset {zone.zone_id} mix to biome default. Ctrl+Z undoes."
            )
        self._sync_prop_options()

    def _on_map_zone_updated_3d(self, patch: dict) -> None:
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
            self._emit_status(f"Updated {zone.zone_id}. Ctrl+Z undoes.")
        self._sync_prop_options()

    def _duplicate_selected_3d(self) -> None:
        if self._is_vmf_backend_3d():
            self.vmf_duplicate_requested.emit()
            return
        sels = self._active_selections_3d()
        if not sels:
            return
        created = self._try_result(
            lambda: self.controller.duplicate_selections(sels, symmetry_mode=self.symmetry_mode)
        )
        if not created:
            return
        self._multi_selection = list(created)
        self._set_selection_3d(created[0], preserve_multi=True)
        if any(s.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE, SelectionKind.STRUCTURE, SelectionKind.STARTER_BUILDING, SelectionKind.MPREFAB) for s in created):
            self.layout_edited.emit()
        self._emit_status(
            f"Duplicated {len(created)} object{'s' if len(created) != 1 else ''} in 3D. Ctrl+Z undoes."
        )

    def _mirror_selected_3d(self) -> None:
        if self._is_vmf_backend_3d():
            self.selection_3d.vmf_mirror_requested.emit()
            return
        sels = self._active_selections_3d()
        if not sels:
            return
        result = self._try_result(
            lambda: self.controller.mirror_selections(sels, symmetry_mode=self.symmetry_mode)
        )
        if result is None:
            return
        if not result.changed:
            self._emit_status("Selected object(s) lie on the symmetry axis — nothing to mirror.")
            return
        parts = []
        if result.created:
            parts.append(f"{result.created} created")
        if result.synced:
            parts.append(f"{result.synced} synced")
        if any(s.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE, SelectionKind.STRUCTURE, SelectionKind.STARTER_BUILDING, SelectionKind.MPREFAB) for s in sels):
            self.layout_edited.emit()
        self._emit_status(f"Mirror / Sync ({result.mode.value}): {', '.join(parts)}. Ctrl+Z undoes.")
        self._sync_prop_options()

    def focus_selection_camera(self) -> bool:
        """Fly the 3D camera directly to frame the currently selected object(s)."""

        is_vmf = self._is_vmf_backend_3d()
        info = describe_unified_selection_context(
            self.controller,
            self._active_selections_3d(),
            vmf_backend=self.canvas._scene_backend if is_vmf else None,
            vmf_selected_object_id=self.canvas._selected_scene_object_id if is_vmf else None,
            vmf_selected_object_ids=self.canvas._selected_scene_object_ids if is_vmf else (),
            starter_building_boxes=self._ghost_gizmo_3d._starter_by_id,
        )
        if info.focus_target is None:
            return False
        wx, wy, span = info.focus_target
        dist = max(1400.0, min(6400.0, float(span) * 2.4))
        pitch = min(42.0, max(24.0, float(self.canvas.camera.pitch_deg)))
        yaw = float(self.canvas.camera.yaw_deg)
        if is_vmf and self.canvas._scene_backend is not None:
            be = self.canvas._scene_backend
            hit = be.surface.sample_ground(wx, wy)
            if hit is not None:
                z = float(hit.z)
            else:
                hf = be.surface.primary_heightfield
                z = float(np.median(hf.values)) if hf.values.size > 0 else float(be.surface.bounds.center_z)
            self.canvas.camera.preset_focus(wx, wy, z * self.canvas.z_scale, yaw_deg=yaw, pitch_deg=pitch, distance_hu=dist)
            self._emit_minimap_box()
            self.canvas._mark_dirty_and_update()
            return True
        if self._terrain is not None:
            probe = probe_terrain_at(self._terrain, wx, wy)
            z = float(probe.z_hu) if probe is not None else float(np.median(self._terrain.heightfield.values))
        else:
            z = 0.0
        self.canvas.camera.preset_focus(wx, wy, z * self.canvas.z_scale, yaw_deg=yaw, pitch_deg=pitch, distance_hu=dist)
        self._emit_minimap_box()
        self.canvas.update()
        return True

    def _on_focus_or_overview_shortcut_3d(self) -> None:
        if self._playtest.active:
            return
        from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QLineEdit, QPlainTextEdit, QTextEdit

        focus = QApplication.focusWidget()
        if isinstance(focus, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)):
            return
        if self.current_tool is EditorTool.SELECT and self.focus_selection_camera():
            return
        self.reset_overview()

    def _on_ground_level_shortcut_3d(self) -> None:
        if self._playtest.active:
            return
        from PySide6.QtWidgets import QAbstractSpinBox, QApplication, QLineEdit, QPlainTextEdit, QTextEdit

        focus = QApplication.focusWidget()
        if isinstance(focus, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)):
            return
        self.canvas.snap_to_ground()

    def _selected_props_3d(self) -> tuple[Selection, ...]:
        pool = tuple(self._multi_selection) if self._multi_selection else ((self.selection,) if self.selection is not None else ())
        return tuple(s for s in pool if s.kind is SelectionKind.PROP)

    def _open_prop_picker_dialog_3d(self) -> None:
        dialog = PropPickerDialog(
            current_model_path=self.tool_options_bar.prop_model_path,
            current_kind_id=self.tool_options_bar.prop_kind_id,
            game_dir=self.canvas._game_dir,
            parent=self,
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        if dialog.cleared_to_auto:
            self.tool_options_bar.set_prop_model_path(None, emit=True)
            self._emit_status("Prop model reset to Auto (active biome catalog).")
        elif dialog.selected_model_path is not None:
            self.tool_options_bar.set_prop_model_path(
                dialog.selected_model_path,
                kind_id=dialog.selected_kind_id,
                emit=True,
            )
            self._emit_status(f"Selected audited 3D model: {dialog.selected_model_path}")

    def _on_texture_paint_options_changed_3d(self) -> None:
        self._position_floating()
        self._refresh_tool_overlay()
        self.context_changed.emit()

    def _clear_texture_paint_3d(self) -> None:
        if self._is_vmf_mode():
            self.vmf_clear_paint_requested.emit()
            return
        if self._try(self.controller.clear_texture_paint_strokes):
            self._emit_status("All manual texture paint strokes cleared. Ctrl+Z undoes.")

    def _on_prop_tool_mode_changed_3d(self) -> None:
        self._prop_zone_points.clear()
        self._prop_spray_points = None
        self._prop_erase_points = None
        self._sync_prop_options()
        self._position_floating()
        self._ghost_prefetcher.prefetch_for_viewport(self)
        self._refresh_tool_overlay()
        self.context_changed.emit()

    def _clear_prop_zones_3d(self) -> None:
        if self._try(self.controller.clear_prop_zones):
            self._prop_zone_points.clear()
            self._emit_status("Cleared all V2 polygon prop zones in 3D. Ctrl+Z undoes.")

    def _clear_foliage_erases_3d(self) -> None:
        if self._try(self.controller.clear_foliage_erase_strokes):
            self._emit_status("Cleared all foliage erase strokes in 3D. Ctrl+Z undoes.")

    def finish_active_prop_zone_3d(self) -> None:
        cleaned: list[Point2D] = []
        for pt in self._prop_zone_points:
            if not cleaned or math.hypot(pt.x - cleaned[-1].x, pt.y - cleaned[-1].y) >= 1.0:
                cleaned.append(pt)
        if len(cleaned) >= 2 and math.hypot(cleaned[0].x - cleaned[-1].x, cleaned[0].y - cleaned[-1].y) < 1.0:
            cleaned.pop()
        self._prop_zone_points.clear()
        if len(cleaned) < 3:
            self._sync_prop_options()
            self._position_floating()
            self._refresh_tool_overlay()
            self.context_changed.emit()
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
                self._emit_status(
                    f"Added {len(zones)} exclusion clearing zone{'s' if len(zones) != 1 else ''} in 3D{extra_txt}. Ctrl+Z undoes."
                )
        else:
            if self._try(lambda: self.controller.add_prop_zones(zones)):
                self.toggle_buttons["props"].setChecked(True)
                self._emit_status(f"Added {len(zones)} {zkind.value} prop zone{'s' if len(zones) != 1 else ''} in 3D. Ctrl+Z undoes.")
        self._sync_prop_options()
        self._position_floating()
        self._refresh_tool_overlay()
        self.context_changed.emit()

    def _on_structure_options_changed_3d(self) -> None:
        if (
            self.current_tool is EditorTool.SELECT
            and self.selection is not None
            and self.selection.kind is SelectionKind.STRUCTURE
        ):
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
        self._refresh_tool_overlay()

    def _place_structure_3d(self, world: Point2D) -> None:
        snapped = self._snap_world(world)
        kind = self.tool_options_bar.structure_kind
        yaw = self.tool_options_bar.structure_yaw_degrees
        length_hu = self.tool_options_bar.structure_length_hu
        width_hu = self.tool_options_bar.structure_width_hu
        height_hu = self.tool_options_bar.structure_height_hu
        created = self._try_result(
            lambda: self.controller.add_structure(
                kind,
                snapped.x,
                snapped.y,
                yaw_degrees=yaw,
                length_hu=length_hu,
                width_hu=width_hu,
                height_hu=height_hu,
                symmetry_mode=self.symmetry_mode,
            )
        )
        if created is not None:
            self._set_selection_3d(Selection.structure(created.structure_id))
            label = STRUCTURE_KIND_SPECS[kind].label
            self._emit_status(f"Placed {label} ({yaw:.0f}°) in 3D. [ / ] rotates, Ctrl+Z undoes.")
            self._refresh_tool_overlay()

    def _on_prop_options_changed(self) -> None:
        selected_props = self._selected_props_3d()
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
                    if not self._try(lambda: self.controller.update_prop(updated)):
                        self._sync_prop_options()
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
        self._ghost_prefetcher.prefetch_for_viewport(self)
        self._refresh_tool_overlay()
        self.context_changed.emit()

    def _delete_selection_with_confirmation_3d(self, sel: Selection) -> bool:
        sym = self.symmetry_mode
        attached = self.controller.attached_routes_for_selection(sel, symmetry_mode=sym)
        cascade, label = False, selection_display_label(sel)
        if attached:
            from PySide6.QtWidgets import QMessageBox

            has_sym = bool(self.controller._symmetric_partner_ids(sel, sym))
            title, body = format_delete_attached_routes_prompt(sel, len(attached), include_symmetric=has_sym)
            answer = QMessageBox.question(
                self, title, body,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._emit_status("Deletion cancelled.")
                return False
            cascade = True
        if not self._try(lambda: self.controller.delete_selection(sel, cascade_routes=cascade, symmetry_mode=sym)):
            return False
        if cascade:
            plural = "s" if len(attached) != 1 else ""
            self._emit_status(f"Deleted {label} and {len(attached)} attached route{plural} in 3D. Ctrl+Z undoes.")
        else:
            self._emit_status(f"Deleted {label} in 3D. Ctrl+Z undoes.")
        return True

    def _delete_selected_3d(self) -> None:
        if has_active_vmf_canvas_gesture_3d(self.canvas) or self._drag_selection is not None:
            return
        if self._is_vmf_backend_3d():
            if len(self.canvas._selected_scene_object_ids) > 1:
                self.vmf_objects_delete_requested.emit(self.canvas._selected_scene_object_ids)
            elif self.canvas._selected_scene_object_id is not None:
                self.vmf_object_delete_requested.emit(self.canvas._selected_scene_object_id)
            else:
                self.selection_3d.vmf_active_delete_requested.emit()
            return
        if len(self._multi_selection) > 1:
            group = tuple(self._multi_selection)
            if not group:
                return
            sym = self.symmetry_mode
            if self._try(lambda: self.controller.delete_selections(group, cascade_routes=True, symmetry_mode=sym)):
                self._set_selection_3d(None)
                if any(s.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE, SelectionKind.STRUCTURE, SelectionKind.STARTER_BUILDING, SelectionKind.MPREFAB) for s in group):
                    self.layout_edited.emit()
                self._emit_status(f"Deleted {len(group)} selected objects in 3D. Ctrl+Z undoes.")
            return
        if self.selection is None:
            return
        sel = self.selection
        if self._delete_selection_with_confirmation_3d(sel):
            self._set_selection_3d(None)
            if sel.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE, SelectionKind.STRUCTURE, SelectionKind.STARTER_BUILDING, SelectionKind.MPREFAB):
                self.layout_edited.emit()

    def _set_selection_3d(self, sel: Selection | None, *, preserve_multi: bool = False) -> None:
        if not preserve_multi:
            self._multi_selection = [sel] if sel is not None else []
        if sel != self.selection:
            self._pad_gizmo_3d.cancel()
            self._ghost_gizmo_3d.clear_live_previews()
        self.selection = sel
        sel_struct_ids = frozenset(s.object_id for s in (self._multi_selection or ([sel] if sel is not None else [])) if s.kind is SelectionKind.STRUCTURE)
        self.canvas._selected_mprefab_ids = frozenset(s.object_id for s in (self._multi_selection or ([sel] if sel is not None else [])) if s.kind is SelectionKind.MPREFAB)
        self.canvas.set_selected_structures(sel_struct_ids)
        self._sync_prop_options()
        self._position_floating()
        self._refresh_tool_overlay()
        self.selection_changed.emit(sel)
        self.context_changed.emit()

    def _sync_prop_options(self) -> None:
        selected_props = self._selected_props_3d()
        prop_sel = bool(selected_props)
        route_sel = self.selection is not None and self.selection.kind is SelectionKind.ROUTE
        if prop_sel and self.current_tool is EditorTool.SELECT:
            try:
                prop = self.controller.prop(selected_props[0].object_id)
                self.tool_options_bar.set_prop_values(
                    prop.kind_id, prop.variant, prop.yaw_degrees, prop.z_offset_hu, model_path=prop.model_path
                )
            except StopIteration:
                self.selection = None
                self._multi_selection.clear()
                prop_sel = False
                if self._drag_selection is not None:
                    self._cancel_active_gesture()
        structure_sel = self.selection is not None and self.selection.kind is SelectionKind.STRUCTURE
        if structure_sel and self.current_tool is EditorTool.SELECT:
            try:
                struct = self.controller.structure(self.selection.object_id)
                self.tool_options_bar.sync_from_structure(struct)
            except StopIteration:
                self.selection = None
                structure_sel = False
        if route_sel:
            try:
                route = self.controller.route(self.selection.object_id)
                self.tool_options_bar.set_route_width(route.width_hu)
            except StopIteration:
                route_sel = False
        is_vmf = self._is_vmf_backend_3d()
        active_sels = self._active_selections_3d()
        self.tool_options_bar.show_for_tool(
            self.current_tool,
            prop_selected=prop_sel,
            structure_selected=structure_sel,
            route_selected=route_sel,
            route_drawing=self._route_drawing and len(self._route_points) >= 2,
            prop_zone_drawing=bool(self._prop_zone_points),
            can_finish_prop_zone=len(self._prop_zone_points) >= 3,
            map_zone_drawing=self._map_zone_3d.active_vertex_count > 0,
            can_finish_map_zone=self._map_zone_3d.active_vertex_count >= 3,
            controller=self.controller,
            selections=active_sels,
            symmetry_mode=self.symmetry_mode,
            vmf_backend=self.canvas._scene_backend if is_vmf else None,
            vmf_selected_object_id=self.canvas._selected_scene_object_id if is_vmf else None,
            vmf_selected_object_ids=self.canvas._selected_scene_object_ids if is_vmf else (),
            starter_building_boxes=self._ghost_gizmo_3d._starter_by_id,
        )

    def has_active_gesture(self) -> bool:
        return (
            self._route_drawing
            or has_active_vmf_canvas_gesture_3d(self.canvas)
            or bool(self._route_points)
            or bool(self._prop_zone_points)
            or self._map_zone_3d.has_active_gesture()
            or any(
                x is not None
                for x in (
                    self._sculpt_points,
                    self._paint_points,
                    self._prop_spray_points,
                    self._prop_erase_points,
                    self._drag_selection,
                    self._route_start,
                    self._bend_3d,
                    self._pad_gizmo_3d.active_resize,
                    self._measure_start,
                    self._measure_result,
                )
            )
        )

    def handle_escape(self) -> None:
        """Exit Walk/Tank playtest or cancel active 3D gesture; return safely to Select/Orbit."""

        if self._playtest.active:
            self.set_playtest_mode(PlaytestMode.EDITOR)
            return
        if self.canvas._vmf_io_pick_active:
            self.set_vmf_io_pick_mode(False)
            self.vmf_io_pick_cancelled.emit()
            return
        if self.canvas._transform_gizmo_3d.cancel_drag(self.canvas):
            return
        if self._prop_snap_3d.cancel_line():
            self._refresh_tool_overlay()
            self.context_changed.emit()
            return
        if self._mprefab_3d.is_placing:
            self.cancel_mprefab_placement()
            return
        if self.has_active_gesture():
            self._cancel_active_gesture()
            self._show_tool_hint()
            self.context_changed.emit()
            return
        if self.current_tool is not EditorTool.SELECT:
            self.set_tool(EditorTool.SELECT, emit=True)
            return
        if self.selection is not None:
            self._set_selection_3d(None)

    def active_context(self) -> tuple[EditorTool, str, bool]:
        """Return ``(tool, rich_action_html, gesture_active)`` for the live status-bar tool context."""

        tool = self.current_tool
        gesture = self.has_active_gesture()
        cam_hint = "<b>Alt+drag</b> orbit · <b>Right+WASD</b> fly"
        if tool is EditorTool.SELECT:
            if self.selection is not None and self.selection.kind is SelectionKind.PROP:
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
            if self.selection is not None:
                return (
                    tool,
                    f"<b>Selected {self.selection.object_id}</b> · Drag move · <b>Del</b> delete · <b>Esc</b> deselect",
                    False,
                )
            return (
                tool,
                "<b>Left-drag</b> orbit · <b>Drag object</b> move · <b>Right+WASD</b> fly · <b>G</b> ground",
                False,
            )
        if tool is EditorTool.BE_BASE:
            return (tool, f"<b>Click</b> move BE Base · {cam_hint}", gesture)
        if tool is EditorTool.NF_BASE:
            return (tool, f"<b>Click</b> move NF Base · {cam_hint}", gesture)
        if tool is EditorTool.RESOURCE:
            return (tool, f"<b>Click</b> place Resource · {cam_hint}", gesture)
        if tool is EditorTool.BUILD_PLOT:
            r = self.tool_options_bar.plot_radius_hu
            return (tool, f"<b>Click</b> place Build Plot ({r:.0f}) · {cam_hint}", gesture)
        if tool is EditorTool.PROP:
            sol = self._prop_snap_3d.last_solution
            snap_tag = f" · <b>{sol.hud_badge}</b>" if (sol is not None and sol.hud_badge) else ""
            if self._mprefab_3d.is_placing:
                pl = self._mprefab_3d.placement
                return (tool, f"<b>Click</b> place <b>{pl.active_asset_id}</b> ({pl.yaw_degrees:.0f}°){snap_tag} · <b>R</b> +90° · <b>[ / ]</b> ±15° · <b>Ctrl</b> free · {cam_hint}", True)
            pmode = self.tool_options_bar.prop_tool_mode
            if pmode is PropToolMode.SPRAY:
                r = self.tool_options_bar.prop_brush_radius_hu
                return (tool, f"<b>Left-drag</b> spray {self.tool_options_bar.prop_kind_combo.currentText()} (brush {r:.0f}) · <b>[ / ]</b> size · {cam_hint}", gesture)
            if pmode is PropToolMode.ERASE:
                r = self.tool_options_bar.prop_brush_radius_hu
                return (tool, f"<b>Left-drag</b> erase foliage &amp; props (brush {r:.0f}) · <b>[ / ]</b> size · {cam_hint}", gesture)
            if pmode is PropToolMode.ZONE:
                zname = self.tool_options_bar.prop_zone_kind.value.title()
                if self._prop_zone_points:
                    return (tool, f"<b>3D {zname} Zone ({len(self._prop_zone_points)} pts):</b> Click vertices · <b>Enter</b> finish · <b>Esc</b> cancel", True)
                return (tool, f"<b>Click terrain</b> to trace polygon <b>{zname} Zone</b> · {cam_hint}", False)
            kind_title = self.tool_options_bar.prop_kind_combo.currentText()
            yaw = self.tool_options_bar.prop_yaw_degrees
            return (tool, f"<b>Click</b> place <b>{kind_title}</b> ({yaw:.0f}°) · <b>Pick 3D…</b> VPK browser · <b>[ / ]</b> rot · {cam_hint}", gesture)
        if tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE):
            if self._route_drawing:
                return (
                    tool,
                    f"<b>3D Lane ({len(self._route_points)} pts):</b> Click waypoints, <b>double-click / Enter</b> to finish freely, or click a <b>node/route</b> · <b>Backspace</b> undo · <b>Esc</b> cancel",
                    True,
                )
            return (tool, f"<b>3D Lane:</b> Click <b>anywhere</b> (or snap to a base/resource/route) to draw a lane or ramp · {cam_hint}", False)
        if tool is EditorTool.CURVE_ROUTE:
            r = self.tool_options_bar.bend_radius_hu
            return (tool, f"<b>Left-drag any route line</b> to bend smoothly (radius {r:.0f}) · <b>[ / ]</b> size · {cam_hint}", gesture)
        if tool is EditorTool.WALKABILITY_ZONE:
            bar = self.tool_options_bar
            return format_zone_tool_context_html(
                tool,
                is_vmf=self._is_vmf_mode(),
                mode=bar.walkability_brush_mode,
                shape=bar.walkability_draw_shape,
                zone_kind=bar.walkability_zone_kind,
                team=bar.walkability_zone_team,
                damage=bar.walkability_zone_damage,
                radius_hu=bar.walkability_radius_hu,
                full_height=bar.walkability_vmf_full_height,
                raise_cliff=bar.walkability_raise_cliff,
                draft_vertex_count=self._map_zone_3d.active_vertex_count,
                dragging_box=(self._map_zone_3d.box_start is not None or self.canvas._vmf_block_box_start_xyz is not None),
                cam_hint=cam_hint,
            )
        if tool is EditorTool.SCULPT:
            return format_sculpt_context_html(
                tool,
                self.tool_options_bar.sculpt_kind,
                self.tool_options_bar.sculpt_radius_hu,
                points=self._sculpt_3d.points,
                terrain=self._terrain,
                cam_hint=cam_hint,
                gesture=gesture,
            )
        if tool is EditorTool.TEXTURE_PAINT:
            if self._is_vmf_mode():
                return format_vmf_paint_context_html(tool, self.tool_options_bar, cam_hint=cam_hint, gesture=gesture)
            mode_name = {
                TexturePaintMode.CLIFF_ROCK: "Cliff / Rock",
                TexturePaintMode.GRASS_FLOOR: "Grass / Floor",
                TexturePaintMode.DIRT_GRAVEL: "Dirt / Gravel",
                TexturePaintMode.ERASE_PAINT: "Erase Paint",
            }[self.tool_options_bar.texture_paint_mode]
            r = self.tool_options_bar.texture_paint_radius_hu
            return (tool, f"<b>Left-drag</b> live GPU paint <b>{mode_name}</b> (size {r:.0f}) · <b>[ / ]</b> size · {cam_hint}", gesture)
        if tool is EditorTool.MEASURE:
            if self._measure_result is not None and self._measure_result.distance_hu > 1.0:
                m = self._measure_result
                los = "LOS clear" if m.clear_sightline is True else ("LOS blocked" if m.clear_sightline is False else "")
                extra = f" · {los}" if los else ""
                return (tool, f"<b>Measured {m.distance_hu:,.0f} HU</b>{extra} · Drag again · <b>Esc</b> clear".replace(",", " "), True)
            return (tool, f"<b>Left-drag 2 points</b> to measure distance, slope &amp; sightline · {cam_hint}", gesture)
        if tool is EditorTool.BUILDING_VISUALIZER:
            bstate = self.building_visualizer_state
            spec = bstate.current_spec
            ev = bstate.last_live_evaluation
            fit_part = f" · <b>{ev.summary_text}</b>" if ev is not None else ""
            pins_part = f" · {len(bstate.pinned_ghosts)} pinned" if bstate.pinned_ghosts else ""
            return (
                tool,
                f"<b>3D {spec.display_title}</b> ({spec.length_hu:.0f}×{spec.width_hu:.0f} HU, {bstate.yaw_degrees:.0f}°){fit_part}{pins_part} · "
                f"<b>[ / ]</b> rotate 15° · <b>Click</b> pin/unpin · {cam_hint}",
                bool(bstate.pinned_ghosts),
            )
        if tool is EditorTool.ARTILLERY_RANGE:
            astate = self.artillery_range_state
            mode = "Terrain ΔZ" if astate.terrain_adjusted else "Flat nominal"
            pins_part = f" · <b>{len(astate.pinned_origins)} pinned</b>" if astate.pinned_origins else ""
            return (
                tool,
                f"<b>3D Artillery Range ({mode})</b> · Small 7.6k · Med 10.3k · HE 12.1k · Ranged 16.3k HU{pins_part} · "
                f"<b>Click</b> pin/unpin · {cam_hint}",
                bool(astate.pinned_origins),
            )
        if tool is EditorTool.DELETE:
            return (tool, f"<b>Click any object</b> to delete it · <b>Ctrl+Z</b> undoes · {cam_hint}", False)
        return (tool, f"{TOOL_INFO[tool][2]} · {cam_hint}", gesture)

    def _show_tool_hint(self) -> None:
        if self.current_tool is EditorTool.SELECT:
            self._show_hint_text("3D Select/Orbit: Drag ground to orbit · Drag an object to move it · Right-drag+WASD flies · G=Ground")
            return
        title, _key, how = TOOL_INFO[self.current_tool]
        self._show_hint_text(f"3D {title}: {how}  (Alt+drag orbits, Right-drag+WASD flies)")

    def _emit_status(self, text: str) -> None:
        self._show_hint_text(text)
        self.message.emit(text)

    def set_scene_backend(
        self, backend: SceneBackend | None, inspection_layers: frozenset[str] = frozenset(), *,
        reset_camera: bool = True, selected_object_id: str | None = None,
        selected_object_ids: tuple[str, ...] = (), selected_refs: tuple[VmfSelectionRef, ...] | None = None,
        preview_package=None,
    ) -> None:
        is_vmf = backend is not None and not backend.capabilities.supports_procedural_generation
        self.tool_options_bar.set_vmf_mode(is_vmf)
        self.view_switch.set_vmf_mode(is_vmf)
        self.fix_symmetry_button.setVisible(not is_vmf)
        if is_vmf:
            ov = getattr(backend, "overlay", None)
            self.tool_options_bar.clear_sculpts_button.setEnabled(bool(ov and ov.displacement_deltas))
            self.tool_options_bar.clear_walkability_button.setEnabled(bool(ov and ov.block_volumes()))
        self.view_switch.set_view(VIEW_3D, backend is not None or self._terrain is not None)
        self.canvas.set_scene_backend(
            backend, inspection_layers, reset_camera=reset_camera, selected_object_id=selected_object_id,
            selected_object_ids=selected_object_ids, selected_refs=selected_refs, preview_package=preview_package,
        )
        if reset_camera:
            self._emit_minimap_box()
        self._sync_prop_options()
        if self._playtest.active:
            self._playtest_world = self._build_playtest_world()
            if self._playtest_world is None:
                self.set_playtest_mode(PlaytestMode.EDITOR)
        self._position_floating()

    def set_vmf_leak_pointfile(self, pointfile) -> None:
        self.canvas._leak_overlay.set_pointfile(pointfile)
        self.canvas.update()

    def set_vmf_io_overlay(self, graph, mirror_axis, scene_bounds) -> None:
        self.canvas._vmf_mirror_axis = mirror_axis
        self.canvas._io_overlay.set_overlay_data(graph, mirror_axis=mirror_axis, scene_bounds=scene_bounds)
        self.canvas._mark_dirty_and_update()

    def set_vmf_selected_refs(self, refs: tuple[VmfSelectionRef, ...]) -> None:
        apply_vmf_selected_refs_3d(self.canvas, refs)

    def set_vmf_vis_helpers(self, volumes, *, visible: bool = True) -> None:
        self.canvas._vmf_vis_overlay.set_volumes(volumes, visible=visible)
        self.canvas._mark_dirty_and_update()

    def set_vmf_cordon(self, cordon) -> None:
        self.canvas._vmf_cordon_overlay.set_cordon(cordon)
        self.canvas._mark_dirty_and_update()

    def set_vmf_structures_and_instances(
        self, structures, instances, *, selected_structure_id: str | None = None, selected_instance_id: str | None = None,
    ) -> None:
        self.canvas._vmf_structures_overlay.set_items(
            structures, instances, selected_structure_id=selected_structure_id, selected_instance_id=selected_instance_id,
        )
        self.canvas.update()

    def set_vmf_face_pick_mode(self, enabled: bool) -> None:
        self.canvas._vmf_face_pick_active = bool(enabled)
        self.canvas.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def set_vmf_io_pick_mode(self, enabled: bool) -> None:
        self.canvas._vmf_io_pick_active = bool(enabled)
        self.canvas.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)

    def set_vmf_preview_package(self, preview_package) -> None:
        apply_vmf_preview_package_3d(self.canvas, preview_package)

    def set_vmf_skybox_cubemap(self, skybox) -> None:
        apply_vmf_skybox_cubemap_3d(self.canvas, skybox)

    def set_defer_sculpt_views(self, enabled: bool) -> None:
        """Enable/disable deferred post-sculpt derived views and incremental 3D sculpt fast-path."""
        self._defer_sculpt_views = bool(enabled)

    def apply_deferred_gpu_and_grass(
        self, terrain: TerrainResult, gpu_assets: TerrainGPUAssets | None, grass_mesh: GrassTuftMesh | None,
    ) -> None:
        """Forward background-computed GPU terrain splat/textures and grass tufts to the GL canvas."""
        self.canvas.apply_deferred_gpu_and_grass(terrain, gpu_assets, grass_mesh)

    def has_deferred_gpu_grass(self) -> bool:
        """Return True when the active sculpted terrain still awaits deferred GPU splat/grass rebuild."""
        return self._terrain is not None and self.canvas._deferred_gpu_grass_terrain is self._terrain

    def flush_deferred_gpu_and_grass_sync(self) -> bool:
        """Synchronously rebuild deferred GPU terrain textures & grass tufts when forced before export/save."""
        if not self.has_deferred_gpu_grass() or self._state is None or self._terrain is None:
            return False
        app_rgb = self._appearance_rgb if self._appearance_source is self._terrain else None
        self.canvas.set_scene(
            self._state, self._terrain, app_rgb, self._overlay_flags,
            self.controller.props_for_edit(), reset_camera=False,
            prop_placements=self.controller.prop_placements(),
        )
        return True

    def set_scene(self, state: ProjectState, terrain: TerrainResult | None, overlay_flags: MapOverlayFlags) -> None:
        prev_state, prev_terrain, prev_flags = self._state, self._terrain, self._overlay_flags
        self._state = state
        self._terrain = terrain
        self._overlay_flags = overlay_flags
        self._sync_overlay_buttons(overlay_flags)
        self.view_switch.set_view(VIEW_3D, terrain is not None)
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
            bool(state.terrain_settings.walkability_overrides or state.terrain_settings.walkability_brush_strokes or state.map_zones)
        )
        reset_cam = terrain is not None and self._camera_initialized_for is None
        props_edit = self.controller.props_for_edit()
        if reset_cam:
            self._camera_initialized_for = terrain
            self._multi_selection.clear()
        else:
            self._multi_selection, self.selection = prune_viewport_selections(
                state, props_edit, self._multi_selection, self.selection
            )
        if hasattr(self.tool_options_bar, "set_terrain_style"):
            self.tool_options_bar.set_terrain_style(state.terrain_settings.style, state.textures)
        placements = self.controller.prop_placements()
        if (
            not reset_cam
            and self._defer_sculpt_views
            and prev_terrain is not None
            and terrain is not None
            and self.canvas._terrain_result is prev_terrain
            and can_use_sculpt_fast_path(prev_state, prev_terrain, state, terrain, prev_flags, overlay_flags)
        ):
            self.canvas.apply_sculpt_fast_update(
                state, terrain, overlay_flags, props_edit, placements,
                affected_aabb=compute_heightfield_diff_aabb(prev_terrain.heightfield, terrain.heightfield),
                border_changed=border_heights_changed(prev_terrain.heightfield, terrain.heightfield),
            )
        else:
            app_rgb = self._appearance_rgb if self._appearance_source is terrain else None
            self.canvas.set_scene(
                state, terrain, app_rgb, overlay_flags, props_edit,
                reset_camera=reset_cam, prop_placements=placements,
            )
        self._sync_prop_options()
        self._position_floating()
        self._refresh_tool_overlay()
        if self._playtest.active:
            self._playtest_world = self._build_playtest_world()
            if self._playtest_world is None:
                self.set_playtest_mode(PlaytestMode.EDITOR)
        self._emit_minimap_box()

    def set_selected_structures(self, selected_ids: frozenset[str]) -> None:
        """Update 3D golden selection highlight on placed structures without rebuilding terrain."""

        self.canvas.set_selected_structures(selected_ids)

    def update_props_only(self, state: ProjectState, terrain: TerrainResult) -> None:
        """Fast incremental 3D prop refresh when Stage B props finish for the current terrain."""

        self._state = state
        self._terrain = terrain
        self.canvas.update_props_only(state, terrain, self.controller.props_for_edit(), prop_placements=self.controller.prop_placements())

    def set_appearance_rgb(self, rgb: np.ndarray | None, terrain: TerrainResult | None) -> None:
        self._appearance_rgb = rgb
        self._appearance_source = terrain
        self.canvas.set_appearance_rgb(rgb, terrain)

    def _clear_hidden_prop_selection_3d(self) -> None:
        if self._hover_selection is not None and self._hover_selection.kind is SelectionKind.PROP:
            self._hover_selection = None
            self._hover_world = None
            self.cursor_hud.setVisible(False)
        if self.selection is not None and self.selection.kind is SelectionKind.PROP:
            self._cancel_active_gesture()
            self._set_selection_3d(None)
        else:
            self._refresh_tool_overlay()

    def set_overlay_flags(self, flags: MapOverlayFlags) -> None:
        hiding_props = self.canvas.show_props and not flags.props
        self._overlay_flags = flags
        self._sync_overlay_buttons(flags)
        if hiding_props:
            self.canvas.show_props = False
            self._clear_hidden_prop_selection_3d()
        self.canvas.set_overlay_flags(flags, walkability_brush_mode=self.tool_options_bar.walkability_brush_mode)

    # ------------------------------------------------------------ 3D hit testing
    def _limit_world(self, point: Point2D) -> Point2D:
        be = self.canvas._scene_backend
        if be is not None and not be.capabilities.supports_procedural_generation:
            b = be.surface.bounds
            return Point2D(
                max(b.min_x, min(b.max_x, point.x)),
                max(b.min_y, min(b.max_y, point.y)),
            )
        state = self.controller.draft_state
        hw, hh = state.map_width_hu / 2.0, state.map_height_hu / 2.0
        return Point2D(max(-hw, min(hw, point.x)), max(-hh, min(hh, point.y)))

    def _node_at_world(self, pt: Point2D) -> tuple[Selection, Point2D] | None:
        state = self.controller.draft_state
        best: tuple[Selection, Point2D] | None = None
        best_dist = math.inf
        candidates: list[tuple[Selection, Point2D, float]] = []
        if state.be_base is not None:
            candidates.append((Selection.base(Faction.BE.value), Point2D(state.be_base.x, state.be_base.y), 680.0))
        if state.nf_base is not None:
            candidates.append((Selection.base(Faction.NF.value), Point2D(state.nf_base.x, state.nf_base.y), 680.0))
        for res in state.resources:
            candidates.append((Selection.resource(res.resource_id), Point2D(res.x, res.y), 480.0))
        for j in state.junctions:
            candidates.append((Selection.junction(j.junction_id), Point2D(j.x, j.y), 420.0))
        for sel, pos, radius in candidates:
            d = math.hypot(pt.x - pos.x, pt.y - pos.y)
            if d <= radius and d < best_dist:
                best = (sel, pos)
                best_dist = d
        return best

    def _route_hit_at_world(self, pt: Point2D) -> tuple[Route, int, Point2D] | None:
        best = None
        best_dist = math.inf
        for route in self.controller.draft_state.routes:
            thresh = max(320.0, route.width_hu * 0.55)
            for idx, (a, b) in enumerate(zip(route.points, route.points[1:])):
                proj, dist = _project_point_to_segment_2d(pt, a, b)
                if dist <= thresh and dist < best_dist:
                    best = (route, idx, proj)
                    best_dist = dist
        return best

    def _object_at_world(self, pt: Point2D) -> Selection | None:
        node = self._node_at_world(pt)
        if node is not None:
            return node[0]
        state = self.controller.draft_state
        best_plot: Selection | None = None
        best_dist = math.inf
        for plot in state.build_plots:
            d = math.hypot(pt.x - plot.x, pt.y - plot.y)
            if d <= plot.radius_hu and d < best_dist:
                best_plot = Selection.build_plot(plot.plot_id)
                best_dist = d
        if best_plot is not None:
            return best_plot
        for struct in reversed(state.structures):
            if point_inside_structure_footprint(struct, pt.x, pt.y, margin_hu=24.0):
                return Selection.structure(struct.structure_id)
        mp_hit = hit_test_mprefab_2d(state, pt)
        if mp_hit is not None:
            return mp_hit
        rhit = self._route_hit_at_world(pt)
        if rhit is not None:
            return Selection.route(rhit[0].route_id)
        if state.map_zones and (self._overlay_flags.walkability or self.current_tool in (EditorTool.WALKABILITY_ZONE, EditorTool.DELETE)):
            mzone = hit_test_map_zone(state.map_zones, pt.x, pt.y)
            if mzone is not None:
                return Selection.map_zone(mzone.zone_id)
        if state.prop_zones and (self.canvas.show_props or self.current_tool in (EditorTool.PROP, EditorTool.DELETE)):
            for zone in reversed(state.prop_zones):
                if len(zone.points) >= 3 and point_in_polygon(pt.x, pt.y, zone.points):
                    return Selection.prop_zone(zone.zone_id)
        return None

    def _connection_at_world(self, pt: Point2D) -> tuple[RouteEndpoint | RouteAttachment, Point2D] | None:
        be = self.canvas._scene_backend
        if be is not None and not be.capabilities.supports_procedural_generation:
            return None
        node = self._node_at_world(pt)
        if node is not None:
            sel, pos = node
            if sel.kind is SelectionKind.BASE:
                return RouteEndpoint.base(Faction(sel.object_id)), pos
            if sel.kind is SelectionKind.RESOURCE:
                return RouteEndpoint.resource(sel.object_id), pos
            if sel.kind is SelectionKind.JUNCTION:
                return RouteEndpoint.junction(sel.object_id), pos
        rhit = self._route_hit_at_world(pt)
        if rhit is not None:
            return RouteAttachment(rhit[0].route_id, rhit[2]), rhit[2]
        return None

    # ------------------------------------------------------------ 3D editing handlers
    def _try(self, callback) -> bool:
        try:
            callback()
        except (CoreError, ValueError, StopIteration) as error:
            self._emit_status(str(error))
            return False
        return True

    def _try_result(self, callback):
        try:
            return callback()
        except (CoreError, ValueError, StopIteration) as error:
            self._emit_status(str(error))
            return None

    @property
    def _sculpt_points(self) -> list[Point2D] | None:
        return self._sculpt_3d.points

    @_sculpt_points.setter
    def _sculpt_points(self, value: list[Point2D] | None) -> None:
        self._sculpt_3d.points = value

    @property
    def _sculpt_target_h(self) -> float | None:
        return self._sculpt_3d.target_height_hu

    @_sculpt_target_h.setter
    def _sculpt_target_h(self, value: float | None) -> None:
        self._sculpt_3d.target_height_hu = value

    def _build_sculpt_strokes(self, points: list[Point2D], target_h: float | None) -> tuple[SculptStroke, ...]:
        return self._sculpt_3d.build_strokes(points, target_h)

    def _on_terrain_hovered(self, pt: Point2D | None, selection: Selection | None) -> None:
        self._hover_world = self._limit_world(pt) if pt is not None else None
        self._hover_selection = selection
        self._refresh_tool_overlay()

    def _on_terrain_pressed(self, pt: Point2D, modifiers, selection: Selection | None = None) -> None:
        world = self._limit_world(pt)
        tool = self.current_tool
        if tool is EditorTool.SELECT:
            sel = selection or self._object_at_world(world)
            if (modifiers & Qt.KeyboardModifier.ShiftModifier) and sel is not None:
                if sel in self._multi_selection:
                    self._multi_selection.remove(sel)
                    self._set_selection_3d(self._multi_selection[-1] if self._multi_selection else None, preserve_multi=True)
                else:
                    if self.selection is not None and self.selection not in self._multi_selection:
                        self._multi_selection.append(self.selection)
                    self._multi_selection.append(sel)
                    self._set_selection_3d(sel, preserve_multi=True)
                return
            keep_group = sel is not None and len(self._multi_selection) > 1 and sel in self._multi_selection
            self._set_selection_3d(sel, preserve_multi=keep_group)
            if sel is not None and sel.kind not in (SelectionKind.ROUTE, SelectionKind.PROP_ZONE):
                if sel.kind is SelectionKind.PROP:
                    prop = self.controller.prop(sel.object_id)
                    anchor = Point2D(prop.x, prop.y)
                elif sel.kind is SelectionKind.STRUCTURE:
                    struct = self.controller.structure(sel.object_id)
                    anchor = Point2D(struct.x, struct.y)
                elif sel.kind is SelectionKind.MPREFAB:
                    mp = next((m for m in self.controller.draft_state.mprefab_instances if m.instance_id == sel.object_id), None)
                    anchor = Point2D(mp.x, mp.y) if mp is not None else self._snap_world(world)
                elif sel.kind is SelectionKind.STARTER_BUILDING:
                    sbox = self._ghost_gizmo_3d.starter_box(sel.object_id)
                    anchor = Point2D(sbox.x, sbox.y) if sbox is not None else self._snap_world(world)
                else:
                    anchor = self._snap_world(world)
                self._drag_selection = sel
                self._drag_start_world = world
                self._drag_origin_world = anchor
                self._drag_current_world = anchor
                self._refresh_tool_overlay()
            return
        if tool is EditorTool.SCULPT:
            self._start_sculpt_3d(world)
            return
        if tool is EditorTool.TEXTURE_PAINT:
            self._start_texture_paint_3d(world)
            return
        if tool is EditorTool.BE_BASE:
            snapped = self._snap_world(world, modifiers=modifiers)
            if self._try(lambda: self.controller.set_base(Faction.BE, snapped.x, snapped.y)):
                self._emit_status("Moved BE base in 3D.")
                self.layout_edited.emit()
            return
        if tool is EditorTool.NF_BASE:
            snapped = self._snap_world(world, modifiers=modifiers)
            if self._try(lambda: self.controller.set_base(Faction.NF, snapped.x, snapped.y)):
                self._emit_status("Moved NF base in 3D.")
                self.layout_edited.emit()
            return
        if tool is EditorTool.RESOURCE:
            snapped = self._snap_world(world, modifiers=modifiers)
            mirror = symmetric_point(snapped, self.symmetry_mode)
            if mirror is not None:
                mirror = self._snap_world(mirror, modifiers=modifiers)
            res = self._try_result(lambda: self.controller.add_resource(snapped.x, snapped.y, mirror=mirror))
            if res is not None:
                self._emit_status(f"Placed {res.resource_id} in 3D. Ctrl+Z undoes.")
                self.layout_edited.emit()
            return
        if tool is EditorTool.BUILD_PLOT:
            self._place_build_plot_3d(self._snap_world(world, modifiers=modifiers))
            return
        if tool is EditorTool.PROP:
            self._press_prop_tool_3d(world, modifiers)
            return
        if tool is EditorTool.STRUCTURE:
            self._place_structure_3d(world)
            return
        if tool is EditorTool.WALKABILITY_ZONE:
            self._click_walkability_3d(world)
            return
        if tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE):
            self._click_route_3d(world)
            return
        if tool is EditorTool.CURVE_ROUTE:
            rhit = self._route_hit_at_world(world)
            if rhit is not None:
                route, seg, anchor = rhit
                radius = max(self.tool_options_bar.bend_radius_hu, route.width_hu)
                self._bend_3d = _Bend3D(route, seg, anchor, radius, route.points)
                self._refresh_tool_overlay()
            return
        if tool is EditorTool.MEASURE:
            self._measure_start = world
            field = self._terrain.heightfield if self._terrain is not None else None
            self._measure_result = measure_line_of_sight(field, world, world)
            self._refresh_tool_overlay()
            return
        if tool is EditorTool.BUILDING_VISUALIZER:
            self._press_building_visualizer_3d(world)
            return
        if tool is EditorTool.ARTILLERY_RANGE:
            self._press_artillery_range_3d(world)
            return
        if tool is EditorTool.DELETE:
            sel = selection or self._object_at_world(world)
            if sel is not None and self._delete_selection_with_confirmation_3d(sel):
                if self.selection is not None and not self.controller.selection_exists(self.selection):
                    self._set_selection_3d(None)
                if sel.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE, SelectionKind.STRUCTURE, SelectionKind.STARTER_BUILDING, SelectionKind.MPREFAB):
                    self.layout_edited.emit()

    def _drag_destination(self, world: Point2D) -> Point2D:
        origin, start = self._drag_origin_world, self._drag_start_world
        if origin is None or start is None or self._drag_selection is None:
            return world
        if world == start:
            return origin
        if self._drag_selection.kind in (SelectionKind.PROP, SelectionKind.MPREFAB):
            return self._limit_world(Point2D(origin.x + world.x - start.x, origin.y + world.y - start.y))
        if self._drag_selection.kind is SelectionKind.STARTER_BUILDING:
            return self._snap_world(Point2D(origin.x + world.x - start.x, origin.y + world.y - start.y))
        return self._snap_world(world)

    def _on_terrain_dragged(self, pt: Point2D) -> None:
        world = self._limit_world(pt)
        self._hover_world = world
        handled, emit_ctx = self._sculpt_3d.update_stroke(world)
        if handled:
            if emit_ctx:
                self.context_changed.emit()
            if self._sculpt_3d.needs_overlay_refresh:
                self._refresh_tool_overlay(field_override=self._sculpt_3d.preview_heightfield)
            return
        if self._paint_points is not None:
            last = self._paint_points[-1]
            min_step = max(36.0, self.tool_options_bar.texture_paint_radius_hu * 0.14)
            if math.hypot(world.x - last.x, world.y - last.y) >= min_step:
                self._paint_points.append(world)
                self._apply_live_paint_preview_3d()
            return
        if self._prop_spray_points is not None:
            last = self._prop_spray_points[-1]
            if math.hypot(world.x - last.x, world.y - last.y) >= max(48.0, self.tool_options_bar.prop_brush_radius_hu * 0.20):
                self._prop_spray_points.append(world)
                self._refresh_tool_overlay()
            return
        if self._prop_erase_points is not None:
            last = self._prop_erase_points[-1]
            if math.hypot(world.x - last.x, world.y - last.y) >= max(36.0, self.tool_options_bar.prop_brush_radius_hu * 0.16):
                self._prop_erase_points.append(world)
                self._refresh_tool_overlay()
            return
        if self._map_zone_3d.drag_procedural(self, world):
            return
        if self._drag_selection is not None:
            self._drag_current_world = self._drag_destination(world)
            self._refresh_tool_overlay()
            return
        if self._bend_3d is not None:
            bend = self._bend_3d
            delta = Point2D(world.x - bend.anchor.x, world.y - bend.anchor.y)
            bend.points = bend_lane(bend.route.points, bend.segment, bend.anchor, delta, bend.radius_hu)
            self._refresh_tool_overlay()
            return
        if self._measure_start is not None:
            field = self._terrain.heightfield if self._terrain is not None else None
            self._measure_result = measure_line_of_sight(field, self._measure_start, world)
            self._show_measure_hint()
            self._refresh_tool_overlay()

    def _on_terrain_released(self, pt: Point2D | None) -> None:
        if self._sculpt_3d.is_active:
            strokes, err = self._sculpt_3d.finish_stroke()
            self.canvas._shadow_map.mark_dirty()
            if err is not None:
                self._emit_status(err)
                self._refresh_tool_overlay()
                return
            if strokes and self._try(
                lambda: self.controller.apply_sculpt_strokes(strokes, defer_views=self._defer_sculpt_views)
            ):
                self._emit_status("Terrain sculpted in 3D (live & exported). Ctrl+Z undoes.")
                if self.controller.terrain_generation_pending:
                    self.layout_edited.emit()
            self._refresh_tool_overlay()
            return
        if self._paint_points is not None:
            pts = self._paint_points
            self._paint_points = None
            self._live_paint_splat = None
            strokes = build_paint_strokes_symmetric(
                self.tool_options_bar.texture_paint_mode,
                pts,
                self.tool_options_bar.texture_paint_radius_hu,
                self.tool_options_bar.texture_paint_strength,
                0.35,
                self.symmetry_mode,
            )
            if self._try(lambda: self.controller.add_texture_paint_strokes(strokes)):
                self._emit_status("Painted surface texture in 3D (live GPU & export). Ctrl+Z undoes.")
            self._refresh_tool_overlay()
            return
        if self._prop_spray_points is not None:
            pts = self._prop_spray_points
            self._prop_spray_points = None
            state = self.controller.draft_state
            existing_pos = tuple((p.x, p.y) for p in self.controller.props_for_edit())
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
                field=self._terrain.heightfield if self._terrain is not None else None,
                water_level_hu=self._terrain.water_level_hu if self._terrain is not None else None,
                state=state,
                mix=self.tool_options_bar.prop_mix,
            )
            if created and self._try(lambda: self.controller.add_manual_props_batch(created)):
                self.toggle_buttons["props"].setChecked(True)
                self._emit_status(f"Sprayed {len(created)} prop{'s' if len(created) != 1 else ''} in 3D. Ctrl+Z undoes.")
            self._refresh_tool_overlay()
            return
        if self._prop_erase_points is not None:
            pts = self._prop_erase_points
            self._prop_erase_points = None
            strokes = build_erase_strokes_symmetric(
                pts, self.tool_options_bar.prop_brush_radius_hu, self.symmetry_mode
            )
            manual_ids = collect_erased_manual_prop_ids(self.controller.draft_state, strokes)
            if self._try(lambda: self.controller.add_foliage_erase_strokes(strokes, remove_manual_prop_ids=manual_ids)):
                self._emit_status(f"Erased foliage in 3D ({len(manual_ids)} manual removed). Ctrl+Z undoes.")
            self._refresh_tool_overlay()
            return
        if self._map_zone_3d.release_procedural(self):
            return
        if self._drag_selection is not None and self._drag_origin_world is not None:
            origin = self._drag_origin_world
            end = self._drag_destination(self._limit_world(pt)) if pt is not None else (self._drag_current_world or origin)
            dx = end.x - origin.x
            dy = end.y - origin.y
            sel = self._drag_selection
            group = tuple(self._multi_selection) if len(self._multi_selection) > 1 and sel in self._multi_selection else (sel,)
            self._drag_selection = None
            self._drag_start_world = None
            self._drag_origin_world = None
            self._drag_current_world = None
            if dx or dy:
                if sel.kind is SelectionKind.STARTER_BUILDING and len(group) == 1:
                    if self._ghost_gizmo_3d.commit_starter_move(self, sel.object_id, dx, dy):
                        self._emit_status(f"Moved {selection_display_label(sel)} in 3D. Ctrl+Z undoes.")
                elif sel.kind in (SelectionKind.MPREFAB, SelectionKind.PROP) and len(group) == 1:
                    self._prop_snap_3d.commit_single_drag_3d(self, sel, end, None)
                elif self._try(
                    lambda: self.controller.move_selections(
                        group, dx, dy, symmetry_mode=self.symmetry_mode
                    )
                ):
                    label = f"{len(group)} objects" if len(group) > 1 else ("prop" if sel.kind is SelectionKind.PROP else sel.object_id)
                    self._emit_status(f"Moved {label} in 3D. Ctrl+Z undoes.")
                    if any(s.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.MAP_ZONE, SelectionKind.STRUCTURE, SelectionKind.STARTER_BUILDING, SelectionKind.MPREFAB) for s in group):
                        self.layout_edited.emit()
            self._refresh_tool_overlay()
            return
        if self._bend_3d is not None:
            bend = self._bend_3d
            self._bend_3d = None
            if bend.points != bend.route.points:
                if self._try(lambda: self.controller.update_route(replace(bend.route, points=bend.points, control_points=None))):
                    self._emit_status("Route reshaped in 3D. Ctrl+Z undoes.")
                    self.layout_edited.emit()
            self._refresh_tool_overlay()
            return
        if self._measure_start is not None:
            self._measure_start = None
            self._show_measure_hint()

    def _start_sculpt_3d(self, world: Point2D) -> None:
        if not self._sculpt_3d.begin_stroke(world):
            self._emit_status("Generate terrain first before sculpting.")

    def _on_sculpt_preview_ready_3d(self, preview_hf: HeightField) -> None:
        self.canvas.set_preview_heightfield(preview_hf, mark_shadows_dirty=False, affected_aabb=self._sculpt_3d.last_affected_aabb)
        self._refresh_tool_overlay(field_override=preview_hf)

    def _flush_live_sculpt_preview_3d(self) -> None:
        self._sculpt_3d.flush_preview()

    def _start_texture_paint_3d(self, world: Point2D) -> None:
        if self._terrain is None or self._state is None:
            self._emit_status("Generate terrain first before painting textures.")
            return
        self._paint_points = [world]
        base_splat = self.canvas._cached_splat_rgba
        self._live_paint_splat = base_splat.copy() if base_splat is not None else None
        self._apply_live_paint_preview_3d()

    def _apply_live_paint_preview_3d(self) -> None:
        if self._terrain is None or self._state is None or not self._paint_points:
            return
        hf = self._terrain.heightfield
        seg_pts = self._paint_points[-2:] if len(self._paint_points) >= 2 else self._paint_points[-1:]
        strokes = build_paint_strokes_symmetric(
            self.tool_options_bar.texture_paint_mode,
            seg_pts,
            self.tool_options_bar.texture_paint_radius_hu,
            self.tool_options_bar.texture_paint_strength,
            0.35,
            self.symmetry_mode,
        )
        cur_splat = self._live_paint_splat if self._live_paint_splat is not None else self.canvas._cached_splat_rgba
        if cur_splat is not None:
            proc_splat = self.canvas._cached_procedural_splat_rgba
            if (
                self.tool_options_bar.texture_paint_mode is TexturePaintMode.ERASE_PAINT
                and proc_splat is None
                and self._state.textures is not None
                and self._state.textures.paint_strokes
            ):
                stripped = replace(self._state.textures, paint_strokes=())
                base_state = replace(self._state, textures=None if stripped.is_empty() else stripped)
                proc_splat = build_splat_rgba(
                    base_state, hf, gui_starter_profile(base_state), control_size_px=max(cur_splat.shape[:2])
                )
                self.canvas._cached_procedural_splat_rgba = proc_splat
            updated_splat = apply_texture_paint_to_splat_rgba(
                cur_splat,
                proc_splat if proc_splat is not None else cur_splat,
                hf.world_width_hu,
                hf.world_height_hu,
                strokes,
            )
            self._live_paint_splat = updated_splat
            self.canvas.update_splat_preview(updated_splat)
        self._refresh_tool_overlay()

    def _press_prop_tool_3d(self, world: Point2D, modifiers: Any = None) -> None:
        if self._prop_snap_3d.handle_press_mprefab_3d(self, world, modifiers):
            return
        pmode = self.tool_options_bar.prop_tool_mode
        if pmode is PropToolMode.PLACE:
            self._place_manual_prop_3d(world, modifiers)
            return
        if pmode is PropToolMode.SPRAY:
            self._prop_spray_points = [world]
            self._refresh_tool_overlay()
            return
        if pmode is PropToolMode.ERASE:
            self._prop_erase_points = [world]
            self._refresh_tool_overlay()
            return
        if pmode is PropToolMode.ZONE:
            pt = self._snap_world(world)
            if len(self._prop_zone_points) >= 3:
                first = self._prop_zone_points[0]
                if math.hypot(pt.x - first.x, pt.y - first.y) <= 220.0:
                    self.finish_active_prop_zone_3d()
                    return
            if not self._prop_zone_points or math.hypot(pt.x - self._prop_zone_points[-1].x, pt.y - self._prop_zone_points[-1].y) >= 1.0:
                self._prop_zone_points.append(pt)
            self._sync_prop_options()
            self._position_floating()
            self._refresh_tool_overlay()
            self.context_changed.emit()

    def _place_manual_prop_3d(self, world: Point2D, modifiers: Any = None) -> None:
        self._prop_snap_3d.place_manual_prop_3d(self, world, modifiers)

    def _place_build_plot_3d(self, world: Point2D) -> None:
        faction = self.tool_options_bar.plot_faction
        if faction is None:
            state = self.controller.draft_state
            if state.be_base is not None and state.nf_base is not None:
                d_be = math.hypot(world.x - state.be_base.x, world.y - state.be_base.y)
                d_nf = math.hypot(world.x - state.nf_base.x, world.y - state.nf_base.y)
                faction = Faction.BE if d_be <= d_nf else Faction.NF
        mirror = symmetric_point(world, self.symmetry_mode)
        if mirror is not None:
            mirror = self._limit_world(mirror)
        radius = self.tool_options_bar.plot_radius_hu
        plot = self._try_result(lambda: self.controller.add_build_plot(world.x, world.y, radius, faction, mirror=mirror))
        if plot is not None:
            self._emit_status(f"Placed build plot {plot.plot_id} in 3D (radius {radius:.0f} HU).")
            self.layout_edited.emit()

    def _on_walkability_options_changed_3d(self) -> None:
        self._map_zone_3d.cancel()
        self.canvas.set_edit_tool(self.current_tool, walkability_brush_mode=self.tool_options_bar.walkability_brush_mode)
        self._sync_prop_options()
        self._position_floating()
        if self._is_vmf_mode():
            self.canvas._update_vmf_brush_overlay()
        self._refresh_tool_overlay()
        self.context_changed.emit()

    def _on_walkability_auto_toggled_3d(self, checked: bool) -> None:
        mode = WalkabilityMode.AUTO if checked else WalkabilityMode.OFF
        if self._try(lambda: self.controller.set_walkability_mode(mode)):
            self._emit_status(
                "Auto-blocked rim & plateaus enabled."
                if checked
                else "Auto-blocked rim disabled (manual Block + / Unblock - zones only)."
            )
            self.layout_edited.emit()

    def _clear_walkability_edits_3d(self) -> None:
        if self._is_vmf_mode():
            self.vmf_clear_block_zones_requested.emit()
            return
        if self._try(lambda: self.controller.clear_walkability_edits()):
            self._emit_status("Cleared all manual block-zone paints and overrides.")
            self.layout_edited.emit()

    def _click_walkability_3d(self, world: Point2D) -> None:
        self._map_zone_3d.press_procedural(self, world)

    def _click_route_3d(self, world: Point2D) -> None:
        if not self._route_drawing:
            conn = self._connection_at_world(world)
            if conn is not None:
                self._route_start = conn[0]
                start_pt = conn[1]
            else:
                self._route_start = None
                start_pt = world
            self._route_drawing = True
            self._route_points = [start_pt]
            self._sync_prop_options()
            self._position_floating()
            self._emit_status(
                "3D Lane started: click waypoints, double-click / Enter to finish freely, or click a node/route. Esc cancels."
            )
            self._refresh_tool_overlay()
            self.context_changed.emit()
            return
        conn = self._connection_at_world(world)
        if conn is None:
            if world != self._route_points[-1]:
                self._route_points.append(world)
            self._sync_prop_options()
            self._position_floating()
            if self._terrain is not None and len(self._route_points) >= 2:
                hf = self._terrain.heightfield
                dz = hf.sample_world(self._route_points[-1].x, self._route_points[-1].y) - hf.sample_world(
                    self._route_points[0].x, self._route_points[0].y
                )
                dist = sum(
                    math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(self._route_points, self._route_points[1:])
                )
                if abs(dz) >= 96.0 and dist > 64.0:
                    deg = math.degrees(math.atan2(abs(dz), dist))
                    self._emit_status(
                        f"3D Auto Ramp ({'↑' if dz > 0 else '↓'} {abs(dz):.0f} HU, ~{deg:.0f}°) — double-click / Enter to finish."
                    )
            self._refresh_tool_overlay()
            self.context_changed.emit()
            return
        end_conn, end_pos = conn
        pts = tuple(self._route_points if self._route_points[-1] == end_pos else [*self._route_points, end_pos])
        self._commit_route_3d(pts, end_conn)

    def finish_active_route_3d(self) -> None:
        """Finish the active 3D lane freely without requiring an endpoint anchor."""

        if not self._route_drawing or len(self._route_points) < 2:
            return
        self._commit_route_3d(tuple(self._route_points), None)

    def _commit_route_3d(
        self,
        pts: tuple[Point2D, ...],
        end_conn: RouteEndpoint | RouteAttachment | None,
    ) -> None:
        if len(pts) < 2:
            return
        if self.canvas._scene_backend is not None and not self.canvas._scene_backend.capabilities.supports_procedural_generation:
            pts_xy = tuple((float(p.x), float(p.y)) for p in pts)
            self._route_drawing = False
            self._route_start = None
            self._route_points.clear()
            self._sync_prop_options()
            self._position_floating()
            self._refresh_tool_overlay()
            self.context_changed.emit()
            self.vmf_route_finished.emit(pts_xy)
            return
        start = self._route_start
        rtype = RouteType.MAIN if self.current_tool is EditorTool.MAIN_ROUTE else RouteType.SIDE
        route = self._try_result(
            lambda: self.controller.add_route_with_connections(
                rtype, pts, start, end_conn, symmetry_mode=self.symmetry_mode
            )
        )
        if route is not None:
            self._route_drawing = False
            self._route_start = None
            self._route_points.clear()
            self._sync_prop_options()
            self._position_floating()
            kind = "free lane" if (start is None or end_conn is None) else "route"
            self._emit_status(f"Placed {kind} {route.route_id} in 3D. Ctrl+Z undoes.")
            self._refresh_tool_overlay()
            self.context_changed.emit()
            self.layout_edited.emit()

    def _pop_route_point(self) -> None:
        if len(self._route_points) > 1:
            self._route_points.pop()
            self._sync_prop_options()
            self._position_floating()
            self._refresh_tool_overlay()
            self.context_changed.emit()
        elif self._route_points or self._route_drawing:
            self._cancel_active_gesture()

    def commit_active_sculpt(self) -> None:
        """Commit any in-progress 3D sculpt drag before switching back to 2D/Topo/Layout."""
        if self.canvas._vmf_sculpt.reset():
            self.canvas._last_pos = None
            self.vmf_sculpt_committed.emit()
        if self._sculpt_3d.is_active:
            self._on_terrain_released(None)

    def _is_vmf_mode(self) -> bool:
        backend = self.canvas._scene_backend
        return backend is not None and not backend.capabilities.supports_procedural_generation

    def _cancel_active_gesture(self) -> None:
        had_vmf_sculpt = self.canvas._vmf_sculpt.reset()
        had_sculpt_preview = self._sculpt_3d.cancel()
        self._pad_gizmo_3d.cancel()
        self._ghost_gizmo_3d.clear_live_previews()
        self._ghost_gizmo_3d.clear_ghosts()
        self._mprefab_3d.clear_ghosts()
        had_paint_preview = self._paint_points is not None
        if had_vmf_sculpt:
            self.canvas._last_pos = None
        self._paint_points = None
        self._live_paint_splat = None
        self._prop_spray_points = None
        self._prop_erase_points = None
        self._prop_zone_points.clear()
        self._map_zone_3d.cancel()
        cancel_vmf_canvas_drag_3d(self.canvas)
        self._drag_selection = None
        self._drag_start_world = None
        self._drag_origin_world = None
        self._drag_current_world = None
        self._route_drawing = False
        self._route_start = None
        self._route_points.clear()
        self._bend_3d = None
        self._measure_start = None
        self._measure_result = None
        self._sync_prop_options()
        self._position_floating()
        if had_vmf_sculpt:
            self.vmf_sculpt_cancelled.emit()
        if had_paint_preview and self.canvas._cached_splat_rgba is not None:
            self.canvas.update_splat_preview(self.canvas._cached_splat_rgba)
        if had_sculpt_preview and self._state is not None and self._terrain is not None:
            self.set_scene(self._state, self._terrain, self._overlay_flags)
            return
        self._refresh_tool_overlay()
        self.context_changed.emit()

    def _clear_sculpts(self) -> None:
        be = self.canvas._scene_backend
        if be is not None and not be.capabilities.supports_procedural_generation:
            self.vmf_clear_sculpts_requested.emit()
            return
        if self._try(self.controller.clear_sculpt_strokes):
            self._emit_status("All manual sculpt strokes cleared.")
            self.layout_edited.emit()

    def _propose_plots(self) -> None:
        radius = self.tool_options_bar.plot_radius_hu
        plots = self._try_result(lambda: self.controller.propose_fair_build_plots(radius_hu=radius))
        if plots is not None:
            self._emit_status(f"Proposed {len(plots)} symmetric build plots.")
            self.layout_edited.emit()

    def _show_measure_hint(self) -> None:
        m = self._measure_result
        if m is None:
            return
        parts = [f"3D Ruler: {m.distance_hu:,.0f} HU".replace(",", " ")]
        if m.delta_z_hu is not None:
            parts.append(f"ΔZ {m.delta_z_hu:+.0f} HU")
        if m.max_slope_degrees is not None:
            parts.append(f"max {m.max_slope_degrees:.0f}°")
        if m.clear_sightline is not None:
            parts.append("LOS CLEAR" if m.clear_sightline else "LOS BLOCKED")
        self._show_hint_text("  ·  ".join(parts))
        self.context_changed.emit()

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
        self._refresh_tool_overlay()

    def sync_tactical_overlay_widgets(self) -> None:
        self.tool_options_bar.building_visualizer_widget.sync_from_state()
        self.tool_options_bar.artillery_range_widget.sync_from_state()
        self._refresh_tool_overlay()

    def _on_tactical_overlay_changed_3d(self) -> None:
        self.tactical_overlays_changed.emit()
        self._refresh_tool_overlay()
        self.context_changed.emit()

    def _press_building_visualizer_3d(self, world: Point2D) -> None:
        snapped = self._snap_world(self._limit_world(world))
        bstate = self.building_visualizer_state
        removed = bstate.unpin_near(snapped.x, snapped.y, max_dist_hu=240.0)
        if removed is not None:
            self._emit_status(f"Unpinned #{removed.pin_id} in 3D.")
        else:
            pin = bstate.pin_at(snapped.x, snapped.y)
            spec = bstate.current_spec
            self._emit_status(f"Pinned #{pin.pin_id} {spec.display_title} ({pin.yaw_degrees:.0f}°) in 3D.")
        self.tool_options_bar.building_visualizer_widget.sync_from_state()
        self._on_tactical_overlay_changed_3d()

    def _press_artillery_range_3d(self, world: Point2D) -> None:
        pt = self._limit_world(world)
        astate = self.artillery_range_state
        removed = astate.unpin_near(pt.x, pt.y, max_dist_hu=340.0)
        if removed is not None:
            self._emit_status(f"Unpinned Artillery #{removed[0]} in 3D.")
        else:
            pin = astate.pin_at(pt.x, pt.y)
            self._emit_status(f"Pinned Artillery #{pin[0]} at ({pin[1]:.0f}, {pin[2]:.0f}) in 3D.")
        self.tool_options_bar.artillery_range_widget.sync_from_state()
        self._on_tactical_overlay_changed_3d()

    def _refresh_tactical_overlay_3d(self, field: HeightField | None) -> None:
        bstate = self.building_visualizer_state
        astate = self.artillery_range_state
        b_active = self.current_tool is EditorTool.BUILDING_VISUALIZER
        a_active = self.current_tool is EditorTool.ARTILLERY_RANGE
        show_b_pins = bool(bstate.pinned_ghosts) and (b_active or bstate.keep_pins_visible)
        show_a_pins = bool(astate.pinned_origins) and (a_active or astate.keep_pins_visible)
        if not (b_active or show_b_pins or a_active or show_a_pins):
            self._tactical_hud_cache = (None, (), (), ())
            self.canvas.set_tactical_overlay_mesh(None)
            return

        is_vmf = self._is_vmf_mode()
        terrain = None if is_vmf else self._terrain
        water_z = float(terrain.water_level_hu) if (terrain is not None and terrain.water_level_hu is not None) else None
        live_b_ev, pin_b_evals = None, ()
        if b_active or show_b_pins:
            hover_xy = (snapped.x, snapped.y) if (b_active and self._hover_world is not None and (snapped := self._snap_world(self._hover_world))) else None
            live_b_ev, pin_b_evals = bstate.evaluate_all(
                self.controller.draft_state, terrain, hover_xy,
                revision=self.controller.document_revision, include_live=b_active,
                scene_backend=self.canvas._scene_backend if is_vmf else None,
            )
            if b_active:
                self.tool_options_bar.building_visualizer_widget.update_live_status(live_b_ev)

        live_a_rings = ()
        pin_a_sets = ()
        if a_active or show_a_pins:
            hover_xy = (self._hover_world.x, self._hover_world.y) if (a_active and self._hover_world is not None) else None
            live_a_rings, pin_a_sets = astate.compute_all(
                field,
                hover_xy,
                include_live=a_active,
            )

        self._tactical_hud_cache = (
            live_b_ev if b_active else None,
            pin_b_evals if show_b_pins else (),
            live_a_rings if a_active else (),
            pin_a_sets if show_a_pins else (),
        )

        if field is None:
            self.canvas.set_tactical_overlay_mesh(None)
            self.canvas.update()
            return

        chunks: list[np.ndarray] = []
        if (b_active and live_b_ev is not None) or show_b_pins:
            b_mesh = build_building_visualizer_mesh_3d(
                field,
                live_b_ev if b_active else None,
                pin_b_evals if show_b_pins else (),
                show_trace_ring=bstate.show_trace_ring,
                show_clearance=bstate.show_clearance,
                water_level_hu=water_z,
            )
            if b_mesh.vertex_count > 0:
                chunks.append(b_mesh.vertices)
        if (a_active and live_a_rings) or show_a_pins:
            a_mesh = build_artillery_range_mesh_3d(
                field,
                live_a_rings if a_active else (),
                pin_a_sets if show_a_pins else (),
                show_min_range=astate.show_min_range,
                water_level_hu=water_z,
            )
            if a_mesh.vertex_count > 0:
                chunks.append(a_mesh.vertices)

        if chunks:
            stacked = np.ascontiguousarray(np.vstack(chunks).astype(np.float32))
            self.canvas.set_tactical_overlay_mesh(ColoredMesh(stacked, int(stacked.shape[0])))
        else:
            self.canvas.set_tactical_overlay_mesh(None)

    def _draw_tactical_hud_3d(self, painter: QPainter, width: int, height: int) -> None:
        live_b_ev, pin_b_evals, live_a_rings, pin_a_sets = self._tactical_hud_cache
        if live_b_ev is None and not pin_b_evals and not live_a_rings and not pin_a_sets:
            return
        w = max(float(width), 1.0)
        h = max(float(height), 1.0)
        mvp = self.canvas.camera.mvp_matrix(w / h).astype(np.float64)
        if self.canvas.z_scale != 1.0:
            mvp[:, 2] *= float(self.canvas.z_scale)
        field = self._terrain.heightfield if self._terrain is not None else None
        water_z = (
            float(self._terrain.water_level_hu)
            if (self._terrain is not None and self._terrain.water_level_hu is not None)
            else None
        )
        draw_building_visualizer_hud_3d(painter, w, h, mvp, live_b_ev, pin_b_evals)
        draw_artillery_range_hud_3d(
            painter,
            w,
            h,
            mvp,
            field,
            live_a_rings,
            pin_a_sets,
            water_level_hu=water_z,
        )

    def _refresh_tool_overlay(self, *, field_override: HeightField | None = None) -> None:
        self._ghost_gizmo_3d.clear_ghosts()
        self._mprefab_3d.clear_ghosts()
        be = self.canvas._scene_backend
        if be is not None and not be.capabilities.supports_procedural_generation:
            self._refresh_tactical_overlay_3d(be.surface.primary_heightfield)
            if self.current_tool in (EditorTool.BUILDING_VISUALIZER, EditorTool.ARTILLERY_RANGE):
                self.canvas.set_tool_overlay_mesh(None)
                return
            if self._route_points and self.current_tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE):
                mesh = build_vmf_route_draft_mesh(
                    be, self._route_points, self._hover_world,
                    is_main_route=(self.current_tool is EditorTool.MAIN_ROUTE), width_hu=self.tool_options_bar.vmf_options_strip.route_width_hu,
                )
                self.canvas.set_tool_overlay_mesh(mesh)
                return
            self.canvas._update_vmf_brush_overlay()
            return
        field = field_override or self._sculpt_3d.preview_heightfield or (self._terrain.heightfield if self._terrain is not None else None)
        self._refresh_tactical_overlay_3d(field)
        if field is None:
            self.canvas.set_tool_overlay_mesh(None)
            return
        if self.current_tool in (EditorTool.BUILDING_VISUALIZER, EditorTool.ARTILLERY_RANGE):
            self.canvas.set_tool_overlay_mesh(None)
            return

        # 1) Active sightline beam
        if self._measure_result is not None and self.current_tool is EditorTool.MEASURE:
            m = self._measure_result
            obs = (m.obstruction.x, m.obstruction.y) if m.obstruction is not None else None
            mesh = build_sightline_beam_mesh(
                field,
                (m.start.x, m.start.y),
                (m.end.x, m.end.y),
                clear=m.clear_sightline is not False,
                obstruction_xy=obs,
            )
            self.canvas.set_tool_overlay_mesh(mesh)
            return

        # 2) Active 3D bend preview ribbon
        if self._bend_3d is not None:
            pts = tuple((p.x, p.y) for p in self._bend_3d.points)
            self.canvas.set_tool_overlay_mesh(build_polyline_ribbon_mesh(field, pts, (0.42, 0.92, 0.84), half_width_hu=64.0))
            return

        # 3) Active 3D route draft ribbon
        if self._route_points and self.current_tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE):
            pts = [(p.x, p.y) for p in self._route_points]
            if self._hover_world is not None:
                pts.append((self._hover_world.x, self._hover_world.y))
            rgb = (0.98, 0.68, 0.30) if self.current_tool is EditorTool.MAIN_ROUTE else (0.90, 0.82, 0.38)
            self.canvas.set_tool_overlay_mesh(build_polyline_ribbon_mesh(field, tuple(pts), rgb, half_width_hu=60.0))
            return

        # 4) Dragging an object (double rings for pads, shared ghost/gizmo layer for starter buildings/structures/props/mprefabs)
        mp_handled, mp_mesh = self._prop_snap_3d.build_mprefab_overlay_3d(self, field)
        if mp_handled:
            self.canvas.set_tool_overlay_mesh(mp_mesh)
            return
        if self._drag_selection is not None and self._drag_current_world is not None:
            p = self._drag_current_world
            sel = self._drag_selection
            if sel.kind in PAD_GIZMO_KINDS:
                verts = self._pad_gizmo_3d.build_pad_move_or_place_vertices(
                    field, self.controller.draft_state, center=p, kind=sel.kind, object_id=sel.object_id,
                    z_scale=self.canvas.z_scale, min_z_hu=self._terrain.water_level_hu if self._terrain else None,
                )
                self.canvas.set_tool_overlay_mesh(ColoredMesh(verts, int(verts.shape[0])) if len(verts) else None)
                return
            if sel.kind is SelectionKind.PROP:
                self.canvas.set_tool_overlay_mesh(self._prop_snap_3d.build_manual_prop_drag_overlay_3d(self, field, sel, p))
                return
            self.canvas.set_tool_overlay_mesh(self._ghost_gizmo_3d.build_drag_overlay(self, field, sel, p))
            return

        if self.current_tool is EditorTool.SELECT:
            if (
                self._pad_gizmo_3d.is_dragging
                or self._pad_gizmo_3d.preview_selection is not None
                or (self.selection is not None and self.selection.kind in PAD_GIZMO_KINDS)
            ):
                verts, pad_hint = self._pad_gizmo_3d.build_selection_or_resize_vertices(
                    field, self.controller.draft_state, self.selection, self.controller,
                    symmetry_mode=self.symmetry_mode, z_scale=self.canvas.z_scale,
                    min_z_hu=self._terrain.water_level_hu if self._terrain else None,
                )
                if pad_hint is not None:
                    self._show_hint_text(pad_hint)
                if len(verts):
                    self.canvas.set_tool_overlay_mesh(ColoredMesh(verts, int(verts.shape[0])))
                    return
            sel_mesh = self._ghost_gizmo_3d.build_selection_overlay(self, field)
            if sel_mesh is not None:
                self.canvas.set_tool_overlay_mesh(sel_mesh)
                return

        # 5) Hover rings for Sculpt / Build Plot / Prop / Resource / Base tools
        hover = self._hover_world
        if hover is None:
            show_mz = self.current_tool is EditorTool.WALKABILITY_ZONE or self._overlay_flags.walkability
            if show_mz and (self.controller.draft_state.map_zones or self._map_zone_3d.poly_points):
                sel_id = self.selection.object_id if (self.selection is not None and self.selection.kind is SelectionKind.MAP_ZONE) else None
                self.canvas.set_tool_overlay_mesh(
                    build_map_zones_mesh_3d(
                        field, self.controller.draft_state.map_zones, selected_zone_id=sel_id,
                        draft_points=self._map_zone_3d.poly_points, active_kind=self.tool_options_bar.walkability_zone_kind,
                        symmetry_mode=self.symmetry_mode,
                    )
                )
            else:
                self.canvas.set_tool_overlay_mesh(None)
            return
        snapped = self._snap_world(hover)
        mirror = symmetric_point(snapped, self.symmetry_mode)
        if mirror is not None:
            mirror = self._snap_world(mirror)
        if self.current_tool is EditorTool.PROP and self.tool_options_bar.prop_tool_mode is PropToolMode.PLACE:
            self.canvas.set_tool_overlay_mesh(self._prop_snap_3d.build_manual_prop_hover_overlay_3d(self, field, hover))
            return
        if self.current_tool in (EditorTool.PROP, EditorTool.STRUCTURE):
            handled, hover_mesh = self._ghost_gizmo_3d.build_hover_overlay(self, field, hover, snapped)
            if handled:
                self.canvas.set_tool_overlay_mesh(hover_mesh)
                return
        if self.current_tool is EditorTool.TEXTURE_PAINT:
            r = self.tool_options_bar.texture_paint_radius_hu
            rgb = texture_paint_rgb(self.tool_options_bar.texture_paint_mode)
            dim = (rgb[0] * 0.7, rgb[1] * 0.7, rgb[2] * 0.7)
            rings = [(hover.x, hover.y, r, rgb)]
            for mp in symmetric_points(hover, self.symmetry_mode):
                rings.append((mp.x, mp.y, r, dim))
            self.canvas.set_tool_overlay_mesh(
                build_brush_ring_mesh(field, tuple(rings), min_z_hu=self._terrain.water_level_hu, z_scale=self.canvas.z_scale)
            )
            return
        if self.current_tool is EditorTool.SCULPT:
            mesh, hint_text = build_sculpt_overlay_mesh_3d(
                field,
                hover=hover,
                radius_hu=self.tool_options_bar.sculpt_radius_hu,
                kind=self.tool_options_bar.sculpt_kind,
                symmetry_mode=self.symmetry_mode,
                water_level_hu=self._terrain.water_level_hu if self._terrain is not None else None,
                points=self._sculpt_3d.points,
                terrain=self._terrain,
                falloff=self.tool_options_bar.sculpt_falloff,
                z_scale=self.canvas.z_scale,
            )
            if hint_text is not None:
                self._show_hint_text(hint_text)
            self.canvas.set_tool_overlay_mesh(mesh)
            return
        if self.current_tool is EditorTool.WALKABILITY_ZONE and not self._is_vmf_mode():
            self.canvas.set_tool_overlay_mesh(self._map_zone_3d.build_overlay_mesh(self, field, hover))
            return
        pad_spec = tool_pad_preview_spec(
            self.controller.draft_state, self.current_tool, self.tool_options_bar.plot_radius_hu
        )
        if pad_spec is not None:
            p_kind, p_rad, p_rgb = pad_spec
            verts = self._pad_gizmo_3d.build_pad_move_or_place_vertices(
                field, self.controller.draft_state, center=snapped, kind=p_kind,
                flat_radius_hu=p_rad, rgb=p_rgb, symmetry_mode=self.symmetry_mode,
                z_scale=self.canvas.z_scale, min_z_hu=self._terrain.water_level_hu if self._terrain else None,
            )
            self.canvas.set_tool_overlay_mesh(ColoredMesh(verts, int(verts.shape[0])) if len(verts) else None)
            return
        handled, hover_mesh = self._ghost_gizmo_3d.build_hover_overlay(self, field, hover, snapped)
        self.canvas.set_tool_overlay_mesh(hover_mesh if handled else None)

    # ------------------------------------------------------------ camera presets & UI layout
    def focus_world(self, world_x: float, world_y: float, world_z: float | None = None) -> None:
        be = self.canvas._scene_backend
        if be is not None and not be.capabilities.supports_procedural_generation:
            if world_z is not None:
                z = float(world_z)
            else:
                hit = be.surface.sample_ground(world_x, world_y)
                hf = be.surface.primary_heightfield
                z = float(hit.z) if hit is not None else (float(np.median(hf.values)) if hf.values.size > 0 else float(be.surface.bounds.center_z))
            self.canvas.camera.set_target(world_x, world_y, z * self.canvas.z_scale)
            self._emit_minimap_box()
            self.canvas._mark_dirty_and_update()
            return
        if self._terrain is None:
            return
        probe = probe_terrain_at(self._terrain, world_x, world_y)
        z = probe.z_hu if probe is not None else float(np.median(self._terrain.heightfield.values))
        self.canvas.camera.set_target(world_x, world_y, z * self.canvas.z_scale)
        self._emit_minimap_box()
        self.canvas.update()

    def reset_overview(self) -> None:
        be = self.canvas._scene_backend
        if be is not None and not be.capabilities.supports_procedural_generation:
            b = be.surface.bounds
            hf = be.surface.primary_heightfield
            target_z = float(np.median(hf.values)) if hf.values.size > 0 else float(b.center_z)
            span_z = max(0.0, float(b.max_z - b.min_z))
            self.canvas.camera.set_target(b.center_x, b.center_y, target_z * self.canvas.z_scale)
            self.canvas.camera.distance_hu = min(
                self.canvas.camera.MAX_DISTANCE_HU,
                max(2048.0, max(b.width_hu, b.height_hu, span_z * 1.6) * 0.90),
            )
            self.canvas.camera.pitch_deg = 38.0
            self.canvas.camera.yaw_deg = -45.0
            self._emit_minimap_box()
            self.canvas._mark_dirty_and_update()
            return
        if self._terrain is None:
            return
        hf = self._terrain.heightfield
        self.canvas.camera.preset_overview(hf.world_width_hu, hf.world_height_hu, float(np.median(hf.values)) * self.canvas.z_scale)
        self._emit_minimap_box()
        self.canvas.update()

    def focus_base(self, faction_code: str) -> None:
        be = self.canvas._scene_backend
        if be is not None and not be.capabilities.supports_procedural_generation:
            anchor = next((a for a in be.analysis_anchors().bases if a.faction == faction_code), None)
            if anchor is None:
                return
            yaw = 90.0 if faction_code == "BE" else -90.0
            self.canvas.camera.preset_focus(
                float(anchor.x),
                float(anchor.y),
                float(anchor.z) * self.canvas.z_scale,
                yaw_deg=yaw,
                pitch_deg=26.0,
                distance_hu=4200.0,
            )
            self._emit_minimap_box()
            self.canvas._mark_dirty_and_update()
            return
        if self._state is None or self._terrain is None:
            return
        base = self._state.be_base if faction_code == "BE" else self._state.nf_base
        if base is None:
            return
        probe = probe_terrain_at(self._terrain, base.x, base.y)
        z = probe.z_hu if probe is not None else 0.0
        yaw = 90.0 if faction_code == "BE" else -90.0
        self.canvas.camera.preset_focus(base.x, base.y, z * self.canvas.z_scale, yaw_deg=yaw, pitch_deg=26.0, distance_hu=4200.0)
        self._emit_minimap_box()
        self.canvas.update()

    def _update_overlays_badge(self) -> None:
        active = sum(1 for btn in self.toggle_buttons.values() if btn.isChecked())
        self.overlays_button.setText(f"Overlays ({active})")

    def _sync_overlay_buttons(self, flags: MapOverlayFlags) -> None:
        for key in ("props", "slope", "walkability", "contours", "skybox", "vis_blockers"):
            btn = self.toggle_buttons[key]
            btn.blockSignals(True)
            btn.setChecked(bool(getattr(flags, key)))
            btn.blockSignals(False)
        self._update_overlays_badge()

    def _load_bool_setting(self, key: str, default: bool) -> bool:
        if self._settings is None:
            return bool(default)
        raw = self._settings.value(key, default)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            return raw.strip().lower() in ("1", "true", "yes", "on")
        return bool(raw)

    def _save_bool_setting(self, key: str, value: bool) -> None:
        if self._settings is not None:
            self._settings.setValue(key, bool(value))

    def _build_playtest_world(self) -> PlaytestWorld | None:
        return build_playtest_world_3d(self)

    def _restore_playtest_focus(self) -> None:
        if self._playtest.active:
            QTimer.singleShot(0, self.canvas.setFocus)

    def _default_playtest_spawn(
        self,
        world: PlaytestWorld,
        mode: PlaytestMode,
        vehicle_id: str,
    ) -> tuple[float, float, float]:
        """Compute a flat, unobstructed base-adjacent spawn facing the enemy base / map center."""
        return default_playtest_spawn_3d(self, world, mode, vehicle_id)

    @property
    def playtest_mode(self) -> PlaytestMode:
        return self._playtest.mode

    def set_playtest_mode(self, mode: PlaytestMode, *, spawn_xy: tuple[float, float] | None = None) -> None:
        """Switch between 3D Editor, Infantry Walk (64 HU), and Heavy Tank Drive modes."""

        if mode is PlaytestMode.EDITOR:
            self._focus_shortcut.setEnabled(True)
            self._ground_shortcut.setEnabled(True)
            self._playtest_timer.stop()
            was_active = self._playtest.stop(self.canvas.camera)
            self._playtest_world = None
            self.canvas.set_playtest_mouselook(False)
            self.canvas.set_playtest_vehicle_mesh(None)
            if was_active:
                self.canvas.z_scale = self._playtest_saved_z_scale
                self.canvas._shadow_map.mark_dirty()
            self._sync_z_scale_controls()
            self.playtest_bar.set_mode(PlaytestMode.EDITOR)
            self.playtest_hud.update_state(None)
            self.canvas.camera_changed.emit()
            self._position_floating()
            self.canvas._mark_dirty_and_update()
            return

        world = self._build_playtest_world()
        if world is None:
            self.playtest_bar.set_mode(PlaytestMode.EDITOR)
            return

        entering_fresh = not self._playtest.active
        if entering_fresh:
            self._cancel_active_gesture()
            self._playtest_saved_z_scale = float(self.canvas.z_scale)
            self.canvas.z_scale = 1.0
            self.canvas._shadow_map.mark_dirty()

        spawn_yaw_deg: float | None = None
        if entering_fresh and spawn_xy is None:
            sx, sy, spawn_yaw_deg = self._default_playtest_spawn(world, mode, self._playtest.vehicle_id)
            spawn_xy = (sx, sy)

        self._focus_shortcut.setEnabled(False)
        self._ground_shortcut.setEnabled(False)
        self._playtest_world = world
        self.canvas.set_playtest_mouselook(True, unlocked=False)
        self.cursor_hud.setVisible(False)
        self._playtest.start(
            mode,
            world,
            self.canvas.camera,
            spawn_xy=spawn_xy,
            spawn_yaw_deg=spawn_yaw_deg,
            z_scale=1.0,
        )
        self._sync_z_scale_controls()
        self._playtest_timer.setInterval(16)
        if not self._playtest_timer.isActive():
            self._playtest_timer.start()
        self.canvas.setFocus()
        QTimer.singleShot(0, self.canvas.setFocus)
        self.canvas.camera_changed.emit()
        self._position_floating()
        self.canvas._mark_dirty_and_update()

    def set_playtest_vehicle(self, vehicle_id: str) -> None:
        """Select an Empires BE/NF vehicle and enter (or hot-swap in) Drive mode."""

        self._playtest.vehicle_id = vehicle_id
        self.playtest_bar.set_vehicle_id(vehicle_id)
        if self._playtest.active and self._playtest.mode is PlaytestMode.TANK and self._playtest_world is not None:
            self._playtest.start(
                PlaytestMode.TANK,
                self._playtest_world,
                self.canvas.camera,
                z_scale=1.0,
                vehicle_id=vehicle_id,
            )
            self.canvas.setFocus()
            QTimer.singleShot(0, self.canvas.setFocus)
            self.canvas.camera_changed.emit()
            self._position_floating()
            self.canvas._mark_dirty_and_update()
            return
        self.set_playtest_mode(PlaytestMode.TANK)

    def cycle_playtest_vehicle(self, delta: int) -> None:
        if self._playtest_world is None or not self._playtest.active or self._playtest.mode is not PlaytestMode.TANK:
            return
        vid = self._playtest.cycle_vehicle(delta, self._playtest_world, self.canvas.camera, z_scale=1.0)
        self.playtest_bar.set_vehicle_id(vid)
        self.canvas.camera_changed.emit()
        self.canvas._mark_dirty_and_update()

    def unstuck_playtest_vehicle(self) -> None:
        if self._playtest_world is None:
            return
        if self._playtest.unstuck(self._playtest_world, self.canvas.camera, z_scale=self.canvas.z_scale):
            self.canvas.camera_changed.emit()
            self.canvas._mark_dirty_and_update()

    def toggle_playtest_tank_camera(self) -> None:
        if self._playtest_world is None:
            return
        if self._playtest.toggle_tank_camera(self._playtest_world, self.canvas.camera, z_scale=self.canvas.z_scale):
            self.canvas.camera_changed.emit()
            self.canvas._mark_dirty_and_update()

    def _handle_playtest_look(self, dx_px: float, dy_px: float) -> None:
        if self._playtest_world is None:
            return
        if self._playtest.apply_mouse_look(dx_px, dy_px, self._playtest_world, self.canvas.camera, z_scale=self.canvas.z_scale) is not None:
            self.canvas.camera_changed.emit()
            self.canvas._mark_dirty_and_update()

    def _handle_playtest_wheel(self, steps: float) -> None:
        if self._playtest_world is None:
            return
        if self._playtest.apply_wheel(steps, self._playtest_world, self.canvas.camera, z_scale=self.canvas.z_scale):
            self.canvas.camera_changed.emit()
            self.canvas._mark_dirty_and_update()

    def _on_playtest_tick(self) -> None:
        if not self._playtest.active or self._playtest_world is None:
            self._playtest_timer.stop()
            return
        prev = self._playtest.state
        nxt = self._playtest.tick(self._playtest_world, self.canvas.camera, z_scale=self.canvas.z_scale)
        if nxt is not None and nxt != prev:
            self._playtest_idle_ticks = 0
            self.canvas.camera_changed.emit()
            self.canvas._mark_dirty_and_update()
        elif self.canvas.show_grass or self.canvas._water_vert_count > 0:
            self._playtest_idle_ticks += 1
            if self._playtest_idle_ticks % 2 == 0:
                self.canvas.update()

    def _on_playtest_state_updated(self, state) -> None:
        self.playtest_hud.update_state(state)
        if state is not None and state.mode is PlaytestMode.TANK and state.third_person:
            self.canvas.set_playtest_vehicle_mesh(
                build_tank_preview_mesh(state),
                build_vehicle_mdl_instances(state),
            )
        else:
            self.canvas.set_playtest_vehicle_mesh(None, None)
        self._position_floating()

    def _on_toggle_changed(self) -> None:
        self._update_overlays_badge()
        show_props = self.toggle_buttons["props"].isChecked()
        if self.canvas.show_props and not show_props:
            self.canvas.show_props = False
            self._clear_hidden_prop_selection_3d()
            self.canvas._shadow_map.mark_dirty()
        elif not self.canvas.show_props and show_props:
            self.canvas._shadow_map.mark_dirty()
        self.canvas.show_props = show_props
        show_shadows = self.toggle_buttons["shadows"].isChecked()
        if show_shadows != self.canvas.show_shadows:
            self.canvas.show_shadows = show_shadows
            self._save_bool_setting(self._SUN_SHADOWS_SETTINGS_KEY, show_shadows)
            if show_shadows:
                self.canvas._shadow_map.mark_dirty()
        show_grass = self.toggle_buttons["grass"].isChecked()
        if show_grass != self.canvas.show_grass:
            self.canvas.show_grass = show_grass
            self._save_bool_setting(self._GRASS_PREVIEW_SETTINGS_KEY, show_grass)
        show_wireframe = self.toggle_buttons["wireframe"].isChecked()
        if show_wireframe != self.canvas.show_wireframe:
            self.canvas.show_wireframe = show_wireframe
            self._save_bool_setting(self._WIREFRAME_SETTINGS_KEY, show_wireframe)
        self.canvas.show_routes = self.toggle_buttons["routes"].isChecked()
        self.canvas.show_markers = self.toggle_buttons["markers"].isChecked()
        self.canvas.show_fog = self.toggle_buttons["fog"].isChecked()
        new_flags = replace(
            self._overlay_flags,
            props=show_props,
            slope=self.toggle_buttons["slope"].isChecked(),
            walkability=self.toggle_buttons["walkability"].isChecked(),
            contours=self.toggle_buttons["contours"].isChecked(),
            skybox=self.toggle_buttons["skybox"].isChecked(),
            wireframe=show_wireframe,
            vis_blockers=self.toggle_buttons["vis_blockers"].isChecked(),
        )
        if new_flags != self._overlay_flags:
            self._overlay_flags = new_flags
            self.canvas.set_overlay_flags(new_flags)
            self.overlays_changed.emit(new_flags)
        else:
            self.canvas._mark_dirty_and_update()

    def set_in_game_mode(self, enabled: bool) -> None:
        """Toggle clean in-game preview mode (hides editor helpers, sets authentic Source fog & FOV)."""

        want = bool(enabled)
        if self.in_game_button.isChecked() != want:
            self.in_game_button.blockSignals(True)
            self.in_game_button.setChecked(want)
            self.in_game_button.blockSignals(False)
        if want == self.canvas.in_game_mode:
            return
        in_game_keys = ("props", "fog", "routes", "markers", "slope", "walkability", "contours", "skybox", "vis_blockers")
        if want:
            self._saved_editor_state = {k: self.toggle_buttons[k].isChecked() for k in in_game_keys}
            self._saved_editor_state.update({"z_scale": float(self.canvas.z_scale), "fov_deg": float(self.canvas.camera.fov_deg)})
            self.canvas.in_game_mode = True
            self._set_canvas_z_scale(1.0)
            self.canvas.camera.fov_deg = 62.0
            for key in in_game_keys:
                btn = self.toggle_buttons[key]
                btn.blockSignals(True)
                btn.setChecked(key in ("props", "fog"))
                btn.blockSignals(False)
        else:
            self.canvas.in_game_mode = False
            saved = self._saved_editor_state or {}
            self._saved_editor_state = None
            self._set_canvas_z_scale(1.0 if self._playtest.active else float(saved.get("z_scale", 1.0)))
            self.canvas.camera.fov_deg = float(saved.get("fov_deg", 55.0))
            for key in in_game_keys:
                if key in saved:
                    btn = self.toggle_buttons[key]
                    btn.blockSignals(True)
                    btn.setChecked(bool(saved[key]))
                    btn.blockSignals(False)
        self._on_toggle_changed()
        self.canvas.set_overlay_flags(self._overlay_flags, walkability_brush_mode=self.tool_options_bar.walkability_brush_mode)
        self._sync_z_scale_controls()
        self._position_floating()

    def _sync_z_scale_controls(self) -> None:
        scale = float(self.canvas.z_scale)
        locked = self._playtest.active or self.canvas.in_game_mode
        self.elevation_scale_row.set_scale(scale)
        self.elevation_scale_row.setEnabled(not locked)
        self.z_scale_warn_pill.set_scale(1.0 if locked else scale)

    def _set_canvas_z_scale(self, new_scale: float) -> None:
        old_scale = float(self.canvas.z_scale)
        nxt = float(new_scale)
        if abs(nxt - old_scale) > 1e-6:
            if old_scale > 0.05:
                self.canvas.camera.target_z *= nxt / old_scale
            self.canvas.z_scale = nxt
            self.canvas._shadow_map.mark_dirty()
            self.canvas.camera_changed.emit()
        self._sync_z_scale_controls()

    def set_elevation_scale(self, new_scale: float) -> None:
        if self._playtest.active or self.canvas.in_game_mode:
            return
        self._set_canvas_z_scale(float(new_scale))
        self._position_floating()
        self._refresh_tool_overlay()
        self.canvas._mark_dirty_and_update()

    @property
    def z_cutaway_state(self) -> ZCutawayState: return self.canvas._z_cutaway_state
    def effective_cutaway_z(self) -> float | None: return self.canvas.effective_cutaway_z()
    def set_z_cutaway_state(self, state: ZCutawayState, *, emit: bool = False) -> None:
        changed = state != self.canvas._z_cutaway_state
        self.z_cutaway_button.set_state(state, emit=False); self.canvas.set_z_cutaway_state(state)
        if emit and changed: self.z_cutaway_changed.emit(state)
    def _reset_z_scale(self) -> None:
        self.set_elevation_scale(1.0)

    def _cycle_z_scale(self) -> None:
        if self._playtest.active or self.canvas.in_game_mode:
            return
        scales = ELEVATION_SCALE_OPTIONS
        idx = next((i for i, s in enumerate(scales) if abs(s - self.canvas.z_scale) < 0.05), 0)
        self.set_elevation_scale(scales[(idx + 1) % len(scales)])

    def _on_hover_probe(self, probe) -> None:
        if self._playtest.active or probe is None:
            self.cursor_hud.setVisible(False)
            return
        zone_txt = ""
        if probe.walkable is True:
            zone_txt = "  ·  walkable"
        elif probe.walkable is False:
            zone_txt = "  ·  blocked"
        target_txt = ""
        if self._hover_selection is not None:
            verb = "Click to delete" if self.current_tool is EditorTool.DELETE else "Hover"
            label = "Prop" if self._hover_selection.kind is SelectionKind.PROP else selection_display_label(self._hover_selection)
            target_txt = f"{verb}: {label}  ·  "
        self.cursor_hud.show_text(
            f"{target_txt}3D  X {probe.x_hu:+.0f}  Y {probe.y_hu:+.0f}  Z {probe.z_hu:.0f} HU  ·  {probe.slope_degrees:.1f}°{zone_txt}"
        )

    def _emit_minimap_box(self) -> None:
        be = self.canvas._scene_backend
        if be is not None and not be.capabilities.supports_procedural_generation:
            span_hu = max(be.surface.bounds.width_hu, be.surface.bounds.height_hu)
        elif self._terrain is not None:
            span_hu = max(self._terrain.heightfield.world_width_hu, self._terrain.heightfield.world_height_hu)
        else:
            return
        cam = self.canvas.camera
        half = max(800.0, min(span_hu * 0.48, cam.distance_hu * 0.42))
        self.viewport_changed.emit((cam.target_x - half, cam.target_y - half, cam.target_x + half, cam.target_y + half))

    def _position_floating(self) -> None:
        self._header_overflow.relayout()
        header_h = self.header_bar.height()
        if self._embedded_palette_visible:
            self.tool_palette.move(12, header_h + 10)
        bar_h = self.tool_options_bar.height() if not self.tool_options_bar.isHidden() else 0
        hud_bottom = (bar_h + 10) if bar_h > 0 else 12
        if not self._external_banner_active:
            self.hint.show_text(self.hint.text(), bottom_offset=hud_bottom)
        else:
            self.hint.setVisible(False)
        if self.cursor_hud.isVisible():
            self.cursor_hud.show_text(self.cursor_hud.text(), bottom_offset=hud_bottom)
        else:
            self.cursor_hud._bottom_offset = hud_bottom
        if self.playtest_hud.isVisible():
            self.playtest_hud.adjustSize()
            px = max(12, (self.width() - self.playtest_hud.width()) // 2)
            py = max(header_h + 10, self.height() - self.playtest_hud.height() - hud_bottom - 2)
            if self.playtest_hud.pos().x() != px or self.playtest_hud.pos().y() != py:
                self.playtest_hud.move(px, py)
            self.playtest_hud.raise_()

    def shutdown(self) -> None:
        self._playtest_timer.stop()
        self._sculpt_3d.preview_timer.stop()
        self._ghost_prefetcher.shutdown()
        self.canvas._cleanup_gl()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self.shutdown()
        super().closeEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().resizeEvent(event)
        self._position_floating()


__all__ = ["TerrainViewport3D"]
