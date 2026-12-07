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
from PySide6.QtOpenGL import (
    QOpenGLBuffer,
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLShader,
    QOpenGLShaderProgram,
    QOpenGLTexture,
    QOpenGLVersionFunctionsFactory,
    QOpenGLVersionProfile,
    QOpenGLVertexArrayObject,
)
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
    apply_sculpt_strokes,
    apply_texture_paint_to_splat_rgba,
    create_structure,
    measure_ramp_metrics_on_field,
    mirror_structures,
    plateau_target_height_hu,
    point_in_polygon,
    point_inside_structure_footprint,
    symmetric_points,
    symmetric_polylines,
    symmetric_transforms,
)
from core.prop_zones import (
    collect_excluded_manual_prop_ids,
    collect_excluded_override_source_ids,
)
from core.playtest_sim import PlaytestMode, PlaytestWorld, find_playtest_spawn_point, get_vehicle_spec
from core.props import PROP_KINDS
from core.scene import SceneBackend, TriangleMeshData
from source.empires_starter import EmpiresStarterProfile
from source.game_paths import find_empires_game_dir
from source.mdl_read import GameModelLibrary, ScopedModelLibrary, game_model_library
from source.preview_assets import (
    PropInstance,
    SkyboxCubemap,
    TerrainGPUAssets,
    build_splat_rgba,
    build_terrain_gpu_assets,
    load_skybox_cubemap,
    resolve_ecology_key,
    resolve_gameplay_model_instances,
    resolve_prop_instances,
    resolve_skybox_tree_instances,
)
from .prop_brush_tool import (
    PropToolMode,
    build_erase_strokes_symmetric,
    build_paint_strokes_symmetric,
    build_prop_zones_symmetric,
    build_sculpt_strokes_symmetric,
    collect_erased_manual_prop_ids,
    generate_spray_props,
    prop_zone_rgb,
    ramp_grade_label,
    ramp_grade_rgb,
    texture_paint_rgb,
)
from .artillery_range_tool import (
    ArtilleryRangeState,
    build_artillery_range_mesh_3d,
    draw_artillery_range_hud_3d,
)
from .building_visualizer_tool import (
    BuildingVisualizerState,
    build_building_visualizer_mesh_3d,
    draw_building_visualizer_hud_3d,
)
from .prop_picker_dialog import PropPickerDialog
from .structure_tool import (
    StructureMeshBundle,
    TexturedStructureBatch,
    build_structure_ghost_mesh,
    build_structures_mesh,
    build_textured_structure_batches,
)
from source.skybox_assets import gui_starter_profile
from source.terrain_appearance import sun_vector
from source.world_hull import HULL_CEILING_CLEARANCE_HU, HULL_FLOOR_CLEARANCE_HU

from .camera_3d import (
    OrbitFlyCamera,
    intersect_heightfield,
    platform_fly_scancode_map,
    resolve_fly_action_from_scancode,
)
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
from core.lane_geometry import bend_lane, simplify_route
from .map_layers import (
    MapOverlayFlags,
    RulerMeasurement,
    SNAP_STEPS_HU,
    SymmetryMode,
    contour_overlay_rgba,
    measure_line_of_sight,
    probe_terrain_at,
    slope_overlay_rgba,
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
    build_routes_mesh,
    build_sightline_beam_mesh,
    build_skybox_bounds_mesh,
    build_terrain_mesh,
    build_textured_horizon_mesh,
    build_water_mesh,
)
from .project_controller import ProjectController
from .tools import EditorTool, Selection, SelectionKind
from .walkability_view import heightfield_walkability_rgba, walkability_overlay_rgba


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


def _composite_overlays(terrain: TerrainResult, flags: MapOverlayFlags) -> np.ndarray | None:
    """Blend active RGBA overlays (Slope, Walkability, Contours) into one north-up RGBA uint8 texture."""

    layers: list[np.ndarray] = []
    if flags.slope:
        layers.append(slope_overlay_rgba(terrain.heightfield))
    if flags.walkability:
        raw_rgba = (
            walkability_overlay_rgba(terrain.walkability)
            if terrain.walkability is not None
            else heightfield_walkability_rgba(terrain.heightfield)
        )
        layers.append(np.ascontiguousarray(raw_rgba[::-1]))
    if flags.contours:
        layers.append(contour_overlay_rgba(terrain.heightfield))
    if not layers:
        return None
    if len(layers) == 1:
        return layers[0]
    acc = layers[0].astype(np.float32) / 255.0
    for layer in layers[1:]:
        src = layer.astype(np.float32) / 255.0
        sa = src[..., 3:4]
        da = acc[..., 3:4]
        out_a = sa + da * (1.0 - sa)
        safe = np.maximum(out_a, 1e-6)
        out_rgb = (src[..., :3] * sa + acc[..., :3] * da * (1.0 - sa)) / safe
        acc = np.concatenate([out_rgb, out_a], axis=-1)
    return np.ascontiguousarray(np.clip(acc * 255.0 + 0.5, 0, 255).astype(np.uint8))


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
    # Wave-2 & Wave-3 non-destructive VMF overlay editing signals (D-161, D-162)
    vmf_object_selected = Signal(object)       # str | None
    vmf_object_moved = Signal(str, float, float, float, bool)  # (object_id, x, y, z, record_history)
    vmf_place_requested = Signal(float, float, float)          # (x, y, z)
    vmf_object_delete_requested = Signal(str)                  # object_id
    vmf_sculpt_dab = Signal(str, float, float, float, float, object)  # (mode, x, y, radius, strength, target_z)
    vmf_sculpt_committed = Signal()
    vmf_sculpt_cancelled = Signal()
    vmf_base_requested = Signal(str, float, float, float)      # (faction, x, y, z)
    vmf_resource_requested = Signal(float, float, float)       # (x, y, z)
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
        self._vmf_has_textured_base: bool = False
        self._vmf_drag_object_id: str | None = None
        self._vmf_drag_last_xyz: tuple[float, float, float] | None = None
        self._vmf_sculpt_active: bool = False
        self._vmf_sculpt_mode: str = "raise"
        self._vmf_sculpt_radius: float = 1024.0
        self._vmf_sculpt_strength: float = 96.0
        self._vmf_sculpt_target_z: float | None = None
        self._vmf_sculpt_last_xy: tuple[float, float] | None = None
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

        self._prop_instances_by_model: dict[str, list[PropInstance]] = {}
        self._gameplay_instances_by_model: dict[str, list[PropInstance]] = {}
        self._sky_tree_instances_by_model: dict[str, list[PropInstance]] = {}
        self._playtest_vehicle_mdl_groups: dict[str, list[PropInstance]] = {}
        self._vmf_model_library: ScopedModelLibrary | GameModelLibrary | None = None
        self._start_time: float = time.monotonic()

        self._layer_vbos: dict[str, tuple[QOpenGLBuffer, int]] = {}

        self._pending_terrain_mesh: TerrainMesh | None = None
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
        self.show_shadows = True
        self.show_grass = True
        self.in_game_mode = False
        self._playtest_active = False
        self._playtest_mouselook_unlocked = False
        self._playtest_ignore_warp = False
        self._playtest_last_mouse: QPointF | None = None
        self.z_scale = 1.0
        self._shadow_map = GLShadowMap()
        self._shadow_bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = (
            (-14336.0, -10240.0, -512.0),
            (14336.0, 10240.0, 2048.0),
        )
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
        self._sun_color = (1.0, 0.94, 0.82)
        self._fog_start = 8000.0
        self._fog_end = 42000.0

        self._terrain_result: TerrainResult | None = None
        self._edit_tool = EditorTool.SELECT
        self._claiming_left_drag = False
        self._empty_select_click = False
        self._object_at_world = None
        self._props: tuple[ManualProp, ...] = ()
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
    def set_edit_tool(self, tool: EditorTool) -> None:
        self._edit_tool = tool

    def set_tool_overlay_mesh(self, mesh: ColoredMesh | None) -> None:
        """Upload/clear transient 3D brush rings, route draft ribbons, or sightline beams."""

        if mesh is None:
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
        self,
        preview_field: HeightField,
        *,
        mark_shadows_dirty: bool = False,
    ) -> None:
        """Live-update the 3D terrain mesh VBO while sculpting (keeps GPU/retained textures active)."""

        self._pending_terrain_mesh = build_terrain_mesh(preview_field)
        if not self._gpu_terrain_ready:
            if self._retained_appearance_rgb is not None:
                self._pending_base_rgb = self._retained_appearance_rgb
                self._pre_lit = True
            else:
                self._pending_base_rgb = np.ascontiguousarray(terrain_shade_rgb(preview_field.values))
                self._pre_lit = False
        hw = float(preview_field.world_width_hu) * 0.5
        hh = float(preview_field.world_height_hu) * 0.5
        self._shadow_bounds = (
            (-hw, -hh, float(preview_field.values.min())),
            (hw, hh, float(preview_field.values.max())),
        )
        if mark_shadows_dirty:
            self._shadow_map.mark_dirty()
        self.update()

    def update_splat_preview(self, splat_rgba: np.ndarray) -> None:
        """Fast GPU splat-only live update during 3D Texture-Alpha-Painting drag (zero scene rebuild)."""

        self._pending_splat_preview_rgba = np.ascontiguousarray(splat_rgba, dtype=np.uint8)
        self.update()

    def set_scene_backend(
        self,
        backend: SceneBackend | None,
        inspection_layers: frozenset[str] = frozenset(),
        *,
        reset_camera: bool = False,
        selected_object_id: str | None = None,
        preview_package=None,
    ) -> None:
        """Upload a ``SceneBackend`` 3D scene once to GPU; overlay edits update props/zones only."""
        self._scene_backend = backend
        self._scene_inspection_layers = frozenset(inspection_layers)
        self._selected_scene_object_id = selected_object_id
        if backend is None:
            self._scene_mesh_key = None
            self._scene_overlay_key = None
            self._scene_disp_revision = -1
            self._pending_vmf_disp_refresh = False
            self._vmf_has_textured_base = False
            self._vmf_model_library = None
            self._pending_vmf_batches = ()
            self._pending_vmf_batches_dirty = True
            self._pending_water_mesh = None
            self._pending_water_dirty = True
            self._prop_instances_by_model = {}
            self._loaded_sky_key = None
            empty = ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
            for layer in ("scene_mesh", "scene_props", "scene_volumes", "scene_zones"):
                self._pending_colored[layer] = empty
            self._mark_dirty_and_update()
            return

        b = backend.surface.bounds
        self._world_size_hu = (float(b.width_hu), float(b.height_hu))
        self._shadow_bounds = (
            (float(b.min_x), float(b.min_y), float(b.min_z)),
            (float(b.max_x), float(b.max_y), float(b.max_z)),
        )
        self._pending_grass_mesh = None
        self._pending_grass_dirty = True
        self._pending_horizon_mesh = HorizonTerrainMesh(np.zeros((0, 7), dtype=np.float32), 0)
        self._horizon_vert_count = 0
        self._pending_skybox_bounds_mesh = SkyboxBoundsMesh(np.zeros((0, 8), dtype=np.float32), 0)
        self._pending_skybox_bounds_dirty = True
        self._skybox_bounds_vert_count = 0
        self._shadow_map.mark_dirty()
        self._terrain_index_count = 0
        self._gpu_terrain_ready = False
        self._gameplay_instances_by_model = {}
        self._sky_tree_instances_by_model = {}
        self._structure_prop_instances_by_model = {}

        # 1) Base geometry, materials, skybox, and water: compiled & uploaded ONCE per VMF load
        mesh_key = id(backend)
        disp_rev = int(getattr(backend, "displacement_revision", backend.surface.terrain_revision))
        base_rebuilt = False
        if self._scene_mesh_key != mesh_key:
            self._scene_mesh_key = mesh_key
            self._scene_disp_revision = disp_rev
            self._pending_vmf_disp_refresh = False
            base_rebuilt = True
            pkg = preview_package
            if pkg is None:
                try:
                    from source.vmf_scene.vmf_preview_assets import build_vmf_preview_package

                    pkg = build_vmf_preview_package(backend, game_dir=self._game_dir, max_texture_px=512)
                except Exception:
                    pkg = None

            if pkg is not None:
                self._vmf_has_textured_base = True
                atm = pkg.atmosphere
                self._sun_dir = np.array(atm.sun_dir, dtype=np.float64)
                self._gpu_sun_rgb = atm.sun_rgb
                self._gpu_sun_gain = atm.sun_gain
                self._gpu_ambient_rgb = atm.ambient_rgb
                self._gpu_ambient_gain = atm.ambient_gain
                self._fog_color = atm.fog_rgb
                self._fog_color2 = atm.fog_rgb
                self._fog_max_density = 0.70
                self._zenith_color = atm.zenith_rgb
                self._fog_start = atm.fog_start
                self._fog_end = atm.fog_end
                self._pending_sky_cubemap = pkg.skybox
                self._pending_sky_dirty = True
                self._loaded_sky_key = ("vmf", pkg.skybox.skyname if pkg.skybox is not None else None)
                self._pending_vmf_batches = pkg.material_batches
                self._pending_vmf_batches_dirty = True
                self._pending_water_mesh = (
                    WaterMesh(
                        pkg.water.vertices,
                        pkg.water.vertex_count,
                        pkg.water.water_level_hu,
                        pkg.water.tropical,
                    )
                    if pkg.water is not None
                    else None
                )
                self._pending_water_dirty = True
                self._vmf_model_library = pkg.model_library
                self._prop_instances_by_model = {k: list(v) for k, v in pkg.prop_groups.items()}
                # Textured batches replace flat scene_mesh; only unresolved props stay as fallback boxes
                self._pending_colored["scene_mesh"] = ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
                self._pending_colored["scene_props"] = self._scene_objects_to_colored(pkg.fallback_objects)
                if disp_rev > 0:
                    self._pending_vmf_disp_refresh = True
            else:
                self._vmf_has_textured_base = False
                self._vmf_model_library = None
                self._pending_vmf_batches = ()
                self._pending_vmf_batches_dirty = True
                self._pending_water_mesh = None
                self._pending_water_dirty = True
                self._prop_instances_by_model = {}
                tmesh = backend.surface.triangle_mesh
                self._pending_colored["scene_mesh"] = self._triangle_mesh_to_colored(tmesh)
                self._pending_colored["scene_props"] = self._scene_props_to_colored(backend)

        # 1b) Fast in-place displacement VBO refresh (< 3 ms, zero VTF/skybox reload!)
        if not base_rebuilt and self._scene_disp_revision != disp_rev:
            self._scene_disp_revision = disp_rev
            if self._vmf_has_textured_base:
                self._pending_vmf_disp_refresh = True
            else:
                self._pending_colored["scene_mesh"] = self._triangle_mesh_to_colored(
                    backend.surface.triangle_mesh
                )

        # 2) Lightweight overlay delta (O(active_objects), < 2 ms): ZERO VTF/VMT/base-VBO work!
        overlay_blocks_sig = (
            tuple((v.volume_id, v.bounds_min, v.bounds_max) for v in backend.overlay.block_volumes())
            if getattr(backend, "overlay", None) is not None
            else ()
        )
        overlay_key = (id(backend), backend.objects.overlay_revision, selected_object_id, overlay_blocks_sig)
        if not base_rebuilt and self._scene_overlay_key != overlay_key:
            if self._vmf_has_textured_base:
                try:
                    from source.vmf_scene.vmf_preview_assets import build_vmf_prop_overlay

                    prop_groups, fallback_objs, _cnt = build_vmf_prop_overlay(
                        backend, game_dir=self._game_dir, model_library=self._vmf_model_library
                    )
                    self._prop_instances_by_model = {k: list(v) for k, v in prop_groups.items()}
                    self._pending_colored["scene_props"] = self._scene_objects_to_colored(fallback_objs)
                except Exception:
                    self._pending_colored["scene_props"] = self._scene_props_to_colored(backend)
            else:
                self._pending_colored["scene_props"] = self._scene_props_to_colored(backend)
        if base_rebuilt or self._scene_overlay_key != overlay_key:
            self._scene_overlay_key = overlay_key
            self._pending_colored["scene_zones"] = self._scene_zones_and_selection_to_colored(
                backend, selected_object_id
            )

        self._pending_colored["scene_volumes"] = self._scene_volumes_to_colored(
            backend, self._scene_inspection_layers
        )
        if base_rebuilt:
            sky_boxes = [
                (vol.bounds_min, vol.bounds_max)
                for vol in backend.inspection_volumes()
                if vol.category == "skybox"
            ]
            if not sky_boxes:
                sky_boxes = [((b.min_x, b.min_y, b.min_z), (b.max_x, b.max_y, b.max_z))]
            self._pending_skybox_bounds_mesh = build_skybox_bounds_mesh(sky_boxes)
            self._pending_skybox_bounds_dirty = True
        if reset_camera:
            hf = backend.surface.primary_heightfield
            target_z = float(np.median(hf.values)) if hf.values.size > 0 else float(b.center_z)
            span_z = max(0.0, float(b.max_z - b.min_z))
            self.camera.set_target(b.center_x, b.center_y, target_z)
            self.camera.distance_hu = min(
                self.camera.MAX_DISTANCE_HU,
                max(2048.0, max(b.width_hu, b.height_hu, span_z * 1.6) * 0.90),
            )
            self.camera.pitch_deg = 38.0
            self.camera.yaw_deg = -45.0
        self._mark_dirty_and_update()

    @staticmethod
    def _triangle_mesh_to_colored(tmesh: TriangleMeshData | None) -> ColoredMesh:
        if tmesh is None or tmesh.triangle_count == 0:
            return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        verts = tmesh.vertices
        idx = tmesh.indices
        v0 = verts[idx[:, 0]]
        v1 = verts[idx[:, 1]]
        v2 = verts[idx[:, 2]]
        nrm = np.cross(v1 - v0, v2 - v0)
        nlen = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = np.where(nlen > 1e-6, nrm / np.maximum(nlen, 1e-6), np.array([[0.0, 0.0, 1.0]], dtype=np.float32))
        if tmesh.face_colors is not None and tmesh.face_colors.shape == (tmesh.triangle_count, 3):
            cols = tmesh.face_colors
        else:
            cols = np.full((tmesh.triangle_count, 3), 0.52, dtype=np.float32)
        m = tmesh.triangle_count
        out = np.empty((m * 3, 9), dtype=np.float32)
        out[0::3, 0:3] = v0
        out[1::3, 0:3] = v1
        out[2::3, 0:3] = v2
        out[0::3, 3:6] = nrm
        out[1::3, 3:6] = nrm
        out[2::3, 3:6] = nrm
        out[0::3, 6:9] = cols
        out[1::3, 6:9] = cols
        out[2::3, 6:9] = cols
        return ColoredMesh(out, int(out.shape[0]))

    @staticmethod
    def _append_aabb_box(
        chunks: list[np.ndarray],
        bmin: tuple[float, float, float],
        bmax: tuple[float, float, float],
        rgb: tuple[float, float, float],
    ) -> None:
        x0, y0, z0 = bmin
        x1, y1, z1 = bmax
        faces = (
            ((0, 0, 1), ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1))),
            ((0, 0, -1), ((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0))),
            ((0, -1, 0), ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1))),
            ((0, 1, 0), ((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1))),
            ((-1, 0, 0), ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1))),
            ((1, 0, 0), ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))),
        )
        rows = np.empty((36, 9), dtype=np.float32)
        k = 0
        for nrm, (p0, p1, p2, p3) in faces:
            for tri in ((p0, p1, p2), (p0, p2, p3)):
                for pt in tri:
                    rows[k, 0:3] = pt
                    rows[k, 3:6] = nrm
                    rows[k, 6:9] = rgb
                    k += 1
        chunks.append(rows)

    def _scene_objects_to_colored(self, objects) -> ColoredMesh:
        chunks: list[np.ndarray] = []
        for obj in objects:
            if obj.kind not in ("prop", "commander", "resource", "cap_point", "building"):
                continue
            ox, oy, oz = obj.origin
            if obj.bounds_min is not None and obj.bounds_max is not None:
                bmin = (ox + obj.bounds_min[0], oy + obj.bounds_min[1], oz + obj.bounds_min[2])
                bmax = (ox + obj.bounds_max[0], oy + obj.bounds_max[1], oz + obj.bounds_max[2])
            else:
                bmin = (ox - 24.0, oy - 24.0, oz)
                bmax = (ox + 24.0, oy + 24.0, oz + 48.0)
            if obj.kind == "commander":
                rgb = (0.24, 0.58, 1.0) if obj.faction == "BE" else (1.0, 0.35, 0.35)
            elif obj.kind == "resource":
                rgb = (0.96, 0.78, 0.25)
            elif obj.kind == "cap_point":
                rgb = (0.28, 0.85, 0.72)
            elif obj.bounds_is_fallback:
                rgb = (1.0, 0.62, 0.18)  # Visible amber marker for missing .mdl fallback box
            else:
                rgb = (0.34, 0.64, 0.40)
            self._append_aabb_box(chunks, bmin, bmax, rgb)
        if not chunks:
            return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        stacked = np.vstack(chunks)
        return ColoredMesh(stacked, int(stacked.shape[0]))

    def _scene_props_to_colored(self, backend: SceneBackend) -> ColoredMesh:
        return self._scene_objects_to_colored(backend.objects.active_objects())

    def _scene_zones_and_selection_to_colored(
        self,
        backend: SceneBackend,
        selected_object_id: str | None,
    ) -> ColoredMesh:
        """Build lightweight 3D visual guides for procedural zone polygons and the selected VMF entity."""
        chunks: list[np.ndarray] = []

        # 1) Selected object bright yellow beacon + bounding frame
        if selected_object_id is not None:
            sel = backend.objects.get(selected_object_id)
            if sel is not None:
                ox, oy, oz = sel.origin
                r = max(24.0, min(180.0, sel.footprint_radius_hu))
                z_top = oz + (
                    max(64.0, float(sel.bounds_max[2]))
                    if sel.bounds_max is not None
                    else 128.0
                )
                # Selection ring pillars at 4 corners + top beacon bar
                hl = (1.0, 0.92, 0.22)
                t = max(6.0, r * 0.08)
                for sx in (-1.0, 1.0):
                    for sy in (-1.0, 1.0):
                        px = ox + sx * r
                        py = oy + sy * r
                        self._append_aabb_box(
                            chunks,
                            (px - t, py - t, oz - 8.0),
                            (px + t, py + t, z_top + 24.0),
                            hl,
                        )
                # Yaw direction arrow bar pointing along angles[1]
                yaw_rad = math.radians(float(sel.angles[1]))
                ax = ox + math.cos(yaw_rad) * (r + 48.0)
                ay = oy + math.sin(yaw_rad) * (r + 48.0)
                self._append_aabb_box(
                    chunks,
                    (ax - 10.0, ay - 10.0, oz + 8.0),
                    (ax + 10.0, ay + 10.0, oz + 36.0),
                    (0.25, 0.95, 1.0),
                )

        # 2) Procedural zone polygon ribbons draped onto the 3D surface
        overlay = getattr(backend, "overlay", None)
        if overlay is not None and getattr(overlay, "procedural_zones", ()):
            for zone in overlay.procedural_zones:
                poly = zone.polygon
                if len(poly) < 3:
                    continue
                rgb = (0.28, 0.92, 0.45) if zone.enabled else (0.58, 0.62, 0.60)
                n_pts = len(poly)
                for i in range(n_pts):
                    x0, y0 = poly[i]
                    x1, y1 = poly[(i + 1) % n_pts]
                    seg_len = math.hypot(x1 - x0, y1 - y0)
                    steps = max(2, min(16, int(math.ceil(seg_len / 256.0))))
                    for s in range(steps):
                        t0 = s / float(steps)
                        t1 = (s + 1) / float(steps)
                        mx = x0 + (x1 - x0) * 0.5 * (t0 + t1)
                        my = y0 + (y1 - y0) * 0.5 * (t0 + t1)
                        hit = backend.surface.sample_ground(mx, my)
                        gz = hit.z if hit is not None else backend.surface.bounds.min_z
                        p0x = x0 + (x1 - x0) * t0
                        p0y = y0 + (y1 - y0) * t0
                        p1x = x0 + (x1 - x0) * t1
                        p1y = y0 + (y1 - y0) * t1
                        bx0, bx1 = min(p0x, p1x) - 10.0, max(p0x, p1x) + 10.0
                        by0, by1 = min(p0y, p1y) - 10.0, max(p0y, p1y) + 10.0
                        self._append_aabb_box(chunks, (bx0, by0, gz + 4.0), (bx1, by1, gz + 44.0), rgb)

        # 3) Non-destructive VMF overlay routes draped onto the 3D surface
        if overlay is not None and getattr(overlay, "routes", ()):
            route_rgb = (0.96, 0.64, 0.28)
            for route in overlay.routes:
                pts = route.points
                if len(pts) < 2:
                    continue
                for i in range(len(pts) - 1):
                    x0, y0 = pts[i]
                    x1, y1 = pts[i + 1]
                    seg_len = math.hypot(x1 - x0, y1 - y0)
                    steps = max(2, min(20, int(math.ceil(seg_len / 224.0))))
                    for s in range(steps):
                        t0 = s / float(steps)
                        t1 = (s + 1) / float(steps)
                        mx = x0 + (x1 - x0) * 0.5 * (t0 + t1)
                        my = y0 + (y1 - y0) * 0.5 * (t0 + t1)
                        hit = backend.surface.sample_ground(mx, my)
                        gz = hit.z if hit is not None else backend.surface.bounds.min_z
                        p0x = x0 + (x1 - x0) * t0
                        p0y = y0 + (y1 - y0) * t0
                        p1x = x0 + (x1 - x0) * t1
                        p1y = y0 + (y1 - y0) * t1
                        bx0, bx1 = min(p0x, p1x) - 14.0, max(p0x, p1x) + 14.0
                        by0, by1 = min(p0y, p1y) - 14.0, max(p0y, p1y) + 14.0
                        self._append_aabb_box(chunks, (bx0, by0, gz + 6.0), (bx1, by1, gz + 34.0), route_rgb)

        if not chunks:
            return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        stacked = np.vstack(chunks)
        return ColoredMesh(stacked, int(stacked.shape[0]))

    def _scene_volumes_to_colored(
        self,
        backend: SceneBackend,
        enabled: frozenset[str],
    ) -> ColoredMesh:
        palette = {
            "playerclip": (0.92, 0.36, 0.65),
            "clip": (0.86, 0.29, 0.43),
            "blockbullets": (1.0, 0.58, 0.20),
            "trigger": (0.94, 0.82, 0.24),
            "comm_restrict": (1.0, 0.27, 0.27),
            "eng_restrict": (1.0, 0.47, 0.27),
            "areaportal": (0.29, 0.88, 0.92),
            "occluder": (0.68, 0.43, 0.94),
            "hint": (0.47, 0.92, 0.47),
            "func_instance": (1.0, 0.88, 0.35),
            "water": (0.20, 0.59, 0.90),
        }
        chunks: list[np.ndarray] = []
        if enabled:
            for vol in backend.inspection_volumes():
                if vol.category not in enabled or vol.volume_id.startswith("block_"):
                    continue
                self._append_aabb_box(chunks, vol.bounds_min, vol.bounds_max, palette.get(vol.category, (0.8, 0.8, 0.8)))
        # Always render non-destructive Mapire Block Zones in 3D so roof/building clips stay visible immediately.
        overlay = getattr(backend, "overlay", None)
        if overlay is not None:
            for bvol in overlay.block_volumes():
                self._append_aabb_box(chunks, bvol.bounds_min, bvol.bounds_max, (0.95, 0.28, 0.50))
        if not chunks:
            return ColoredMesh(np.zeros((0, 9), dtype=np.float32), 0)
        stacked = np.vstack(chunks)
        return ColoredMesh(stacked, int(stacked.shape[0]))

    def set_scene(
        self,
        state: ProjectState,
        terrain: TerrainResult | None,
        appearance_rgb: np.ndarray | None,
        overlay_flags: MapOverlayFlags,
        props: tuple[ManualProp, ...],
        *,
        reset_camera: bool = False,
    ) -> None:
        self._terrain_result = terrain
        self._props = props
        self.show_skybox = bool(overlay_flags.skybox)
        self.show_props = bool(overlay_flags.props)
        if terrain is None:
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
        field = terrain.heightfield
        self._world_size_hu = (float(field.world_width_hu), float(field.world_height_hu))
        profile = gui_starter_profile(state)
        self._update_atmosphere(profile, state=state, field=field)

        self._pending_terrain_mesh = build_terrain_mesh(field)
        if appearance_rgb is not None:
            self._pending_base_rgb = np.ascontiguousarray(appearance_rgb)
            self._pre_lit = True
        else:
            self._pending_base_rgb = np.ascontiguousarray(terrain_shade_rgb(field.values))
            self._pre_lit = False

        self._pending_overlay_rgba = _composite_overlays(terrain, overlay_flags)
        self._pending_overlay_dirty = True

        # Load true-to-game skybox cubemap, GPU terrain textures, reflective water & StudioMDL props (D-158)
        sky_key = (profile.skyname, state.skybox.panorama_sha256 if state.skybox is not None else None)
        if sky_key != self._loaded_sky_key:
            self._loaded_sky_key = sky_key
            self._pending_sky_cubemap = load_skybox_cubemap(state, profile, self._game_dir, max_face_px=512)
            self._pending_sky_dirty = True

        gpu_assets = build_terrain_gpu_assets(
            state,
            terrain,
            profile,
            self._game_dir,
            placements=props,
            control_size_px=1024,
            max_texture_px=1024,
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

        horizon_key = (
            id(terrain),
            state.seed,
            state.border_style,
            state.terrain_settings.style,
            (round(state.be_base.x, 1), round(state.be_base.y, 1)) if state.be_base is not None else None,
            (round(state.nf_base.x, 1), round(state.nf_base.y, 1)) if state.nf_base is not None else None,
            state.textures,
            self._game_dir,
            water_mesh is None,
            bool(getattr(state, "skybox_3d_enabled", True)),
            round(float(getattr(state, "skybox_3d_ridge_scale", 1.0)), 3),
            int(getattr(state, "skybox_3d_inner_power", 3)),
            round(float(profile.prop_density), 3),
            resolve_ecology_key(state, profile),
        )
        if horizon_key != self._cached_horizon_key:
            self._cached_horizon_key = horizon_key
            self._cached_horizon_terrain_ref = terrain
            self._start_horizon_build(
                horizon_key=horizon_key,
                state=state,
                terrain=terrain,
                profile=profile,
                include_water=(water_mesh is None),
            )
        self._prop_mesh = build_prop_mesh(field, props)
        self._pending_colored["props"] = self._prop_mesh.mesh
        self._structures_by_id = {s.structure_id: s for s in state.structures}
        valid_sel_ids = frozenset(sid for sid in self._selected_structure_ids if sid in self._structures_by_id)
        self._selected_structure_ids = valid_sel_ids
        self._structure_bundle = build_structures_mesh(
            state.structures,
            field,
            selected_ids=valid_sel_ids,
            water_level_hu=terrain.water_level_hu,
        )
        self._pending_colored["structures"] = self._structure_bundle.mesh
        tex_batches, struct_props = build_textured_structure_batches(
            state.structures,
            field,
            self._game_dir,
            selected_ids=valid_sel_ids,
            water_level_hu=terrain.water_level_hu,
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
            field,
            style=state.terrain_settings.style,
            water_level_hu=terrain.water_level_hu,
            seed=state.seed,
            splat_rgba=self._cached_splat_rgba,
            structures=state.structures,
            exclusion_zones=excl_zones,
            erase_strokes=state.foliage_erase_strokes,
            textures=state.textures,
        )
        self._pending_grass_dirty = True

        # Group exact StudioMDL prop instances, gameplay buildings/commanders/resources,
        # and distant skybox trees by model path for fast GPU drawing (feature parity with VMF mode).
        grouped_props: dict[str, list[PropInstance]] = {}
        grouped_gameplay: dict[str, list[PropInstance]] = {}
        if self._game_dir is not None:
            for inst in resolve_prop_instances(state, field, profile, props):
                grouped_props.setdefault(inst.model_path, []).append(inst)
            for inst in resolve_gameplay_model_instances(state, field, profile):
                grouped_gameplay.setdefault(inst.model_path, []).append(inst)
        self._prop_instances_by_model = grouped_props
        self._gameplay_instances_by_model = grouped_gameplay
        self._pending_colored["markers"] = build_gameplay_markers_mesh(
            state, field, include_scale_boxes=not bool(grouped_gameplay)
        )
        self._pending_colored["routes"] = build_routes_mesh(state, field)

        if reset_camera:
            mean_z = float(np.median(field.values))
            self.camera.preset_overview(field.world_width_hu, field.world_height_hu, mean_z)
            self.camera_changed.emit()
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
        is_offscreen = app is None or QApplication.platformName().lower() == "offscreen"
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
        self,
        state: ProjectState,
        terrain: TerrainResult,
        props: tuple[ManualProp, ...],
    ) -> None:
        """Fast incremental prop update when Stage B props arrive for the active terrain."""

        if self._scene_backend is not None or self._terrain_result is not terrain:
            return
        if state.terrain_result is not terrain:
            state = replace(state, terrain_result=terrain)
        field = terrain.heightfield
        profile = gui_starter_profile(state)
        self._props = tuple(props)
        self._prop_mesh = build_prop_mesh(field, props)
        self._pending_colored["props"] = self._prop_mesh.mesh
        grouped_props: dict[str, list[PropInstance]] = {}
        if self._game_dir is not None:
            for inst in resolve_prop_instances(state, field, profile, props):
                grouped_props.setdefault(inst.model_path, []).append(inst)
            gpu_assets = build_terrain_gpu_assets(
                state,
                terrain,
                profile,
                self._game_dir,
                placements=props,
                control_size_px=1024,
                max_texture_px=1024,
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

    def set_overlay_flags(self, flags: MapOverlayFlags) -> None:
        self.show_skybox = bool(flags.skybox)
        self.show_props = bool(flags.props)
        if self._terrain_result is None:
            self._mark_dirty_and_update()
            return
        self._pending_overlay_rgba = _composite_overlays(self._terrain_result, flags)
        self._pending_overlay_dirty = True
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
        fog2_str = derive_secondary_fog_color(fog_str, sun_light=profile.sun_light)
        self._fog_color = _parse_rgb_01(fog_str, (0.72, 0.78, 0.84))
        self._fog_color2 = _parse_rgb_01(fog2_str, self._fog_color)
        fog_dir_parts = [float(v) for v in sun_fog_direction(eff_yaw).split()[:3]]
        f_len = math.sqrt(sum(v * v for v in fog_dir_parts)) or 1.0
        self._fog_dir = (fog_dir_parts[0] / f_len, fog_dir_parts[1] / f_len, fog_dir_parts[2] / f_len)
        self._fog_max_density = float(clamp_fog_max_density(DEFAULT_FOG_MAX_DENSITY))

        amb = _parse_rgb_01(profile.ambient_light, (0.62, 0.72, 0.84))
        self._zenith_color = (
            max(0.08, amb[0] * 0.55),
            max(0.14, amb[1] * 0.72),
            min(1.0, max(0.28, amb[2] * 0.96)),
        )
        self._sun_color = _parse_rgb_01(profile.sun_light, (1.0, 0.94, 0.82))
        if field is not None and profile.enable_3d_skybox:
            ring_cfg = SkyboxRingSettings()
            hx = field.world_width_hu * 0.5
            hy = field.world_height_hu * 0.5
            ov = min(float(ring_cfg.inner_overlap_hu), hx * 0.25, hy * 0.25)
            dyn_s, dyn_e = compute_dynamic_skybox_fog_distances(
                field.world_width_hu,
                field.world_height_hu,
                (hx - ov) + ring_cfg.total_reach_hu,
                (hy - ov) + ring_cfg.total_reach_hu,
                base_fog_start_hu=float(profile.fog_start_hu),
                base_fog_end_hu=float(profile.fog_end_hu),
            )
            self._fog_start = float(profile.sky_fog_start_hu) if profile.sky_fog_start_hu is not None else dyn_s
            self._fog_end = float(profile.sky_fog_end_hu) if profile.sky_fog_end_hu is not None else dyn_e
        else:
            self._fog_start = max(4000.0, float(profile.fog_start_hu))
            self._fog_end = max(self._fog_start + 8000.0, float(profile.fog_end_hu))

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
        else:
            painter.fillRect(self.rect(), QColor("#151618"))
            painter.setPen(QColor("#848a96"))
            msg = self._gl_error or "3D OpenGL preview initializing…"
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, msg)
        painter.end()

    def _cleanup_gl(self) -> None:
        self._shutdown_horizon_workers()
        if not self._gl_ready or self._gl_ctx is None or self._gl_surface is None:
            return
        if self._gl_ctx.makeCurrent(self._gl_surface):
            try:
                for tex_attr in (
                    "_base_tex",
                    "_overlay_tex",
                    "_sky_cube_tex",
                    "_gpu_main_tex0",
                    "_gpu_main_tex1",
                    "_gpu_path_tex0",
                    "_gpu_path_tex1",
                    "_gpu_sky_tex0",
                    "_gpu_sky_tex1",
                    "_gpu_splat_tex",
                    "_gpu_light_tex",
                    "_gpu_track_tex",
                ):
                    tex = getattr(self, tex_attr, None)
                    if tex is not None:
                        tex.destroy()
                        setattr(self, tex_attr, None)
                self._has_overlay_tex = False
                self._gpu_terrain_ready = False
                self._prop_cache.clear()
                self._prop_instance_cache.clear()
                self._destroy_structure_gl_batches()
                self._destroy_vmf_gl_batches()
                for vbo, _count in self._layer_vbos.values():
                    vbo.destroy()
                self._layer_vbos.clear()
                self._shadow_map.destroy()
                for buf_attr in (
                    "_terrain_vbo",
                    "_terrain_ibo",
                    "_sky_vbo",
                    "_horizon_vbo",
                    "_water_vbo",
                    "_skybox_bounds_vbo",
                    "_grass_vbo",
                ):
                    buf = getattr(self, buf_attr, None)
                    if buf is not None:
                        buf.destroy()
                        setattr(self, buf_attr, None)
                if self._vao is not None:
                    self._vao.destroy()
                    self._vao = None
                if self._gl_fbo is not None:
                    del self._gl_fbo
                    self._gl_fbo = None
            finally:
                self._gl_ctx.doneCurrent()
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
        if self._pending_sky_dirty:
            self._pending_sky_dirty = False
            if self._pending_sky_cubemap is not None:
                self._sky_cube_tex = upload_skybox_cubemap(self._sky_cube_tex, self._pending_sky_cubemap)
            elif self._sky_cube_tex is not None:
                self._sky_cube_tex.destroy()
                self._sky_cube_tex = None
            self._pending_sky_cubemap = None

        if self._pending_gpu_dirty:
            self._pending_gpu_dirty = False
            assets = self._pending_gpu_assets
            self._pending_gpu_assets = None
            if assets is not None:
                self._gpu_main_tex0 = upload_2d_texture(
                    self._gpu_main_tex0, assets.main_slot0.rgb, has_alpha=False, repeat=True, mipmaps=True
                )
                self._gpu_main_tex1 = upload_2d_texture(
                    self._gpu_main_tex1, assets.main_slot1.rgb, has_alpha=False, repeat=True, mipmaps=True
                )
                self._gpu_main_scale0 = float(assets.main_slot0.uv_per_hu)
                self._gpu_main_scale1 = float(assets.main_slot1.uv_per_hu)
                self._gpu_main_seamless0 = 1 if assets.main_slot0.seamless else 0
                self._gpu_main_seamless1 = 1 if assets.main_slot1.seamless else 0

                if assets.path_slot0 is not None and assets.path_slot1 is not None:
                    self._gpu_path_tex0 = upload_2d_texture(
                        self._gpu_path_tex0, assets.path_slot0.rgb, has_alpha=False, repeat=True, mipmaps=True
                    )
                    self._gpu_path_tex1 = upload_2d_texture(
                        self._gpu_path_tex1, assets.path_slot1.rgb, has_alpha=False, repeat=True, mipmaps=True
                    )
                    self._gpu_path_scale0 = float(assets.path_slot0.uv_per_hu)
                    self._gpu_path_scale1 = float(assets.path_slot1.uv_per_hu)
                    self._gpu_path_seamless0 = 1 if assets.path_slot0.seamless else 0
                    self._gpu_path_seamless1 = 1 if assets.path_slot1.seamless else 0
                    self._gpu_has_path = True
                else:
                    self._gpu_has_path = False

                sky0 = assets.skybox_slot0 or assets.main_slot0
                sky1 = assets.skybox_slot1 or assets.main_slot1
                self._gpu_sky_tex0 = upload_2d_texture(
                    self._gpu_sky_tex0, sky0.rgb, has_alpha=False, repeat=True, mipmaps=True
                )
                self._gpu_sky_tex1 = upload_2d_texture(
                    self._gpu_sky_tex1, sky1.rgb, has_alpha=False, repeat=True, mipmaps=True
                )
                self._gpu_sky_scale0 = float(sky0.uv_per_hu)
                self._gpu_sky_scale1 = float(sky1.uv_per_hu)

                self._gpu_splat_tex = upload_2d_texture(
                    self._gpu_splat_tex, assets.splat_rgba, has_alpha=True, repeat=False, mipmaps=False
                )
                self._gpu_light_tex = upload_2d_texture(
                    self._gpu_light_tex, assets.light_rgba, has_alpha=True, repeat=False, mipmaps=False
                )
                self._gpu_track_tex = upload_2d_texture(
                    self._gpu_track_tex, assets.track_rgba, has_alpha=True, repeat=False, mipmaps=True
                )
                self._gpu_sun_rgb = assets.sun_rgb
                self._gpu_sun_gain = float(assets.sun_gain)
                self._gpu_ambient_rgb = assets.ambient_rgb
                self._gpu_ambient_gain = float(assets.ambient_gain)
                self._gpu_water_level = assets.water_level_hu
                self._gpu_water_tropical = bool(assets.water_tropical)
                self._gpu_terrain_ready = True
            else:
                self._gpu_terrain_ready = False

        if self._pending_splat_preview_rgba is not None:
            splat_arr = self._pending_splat_preview_rgba
            self._pending_splat_preview_rgba = None
            if self._gpu_terrain_ready:
                self._gpu_splat_tex = upload_2d_texture(
                    self._gpu_splat_tex, splat_arr, has_alpha=True, repeat=False, mipmaps=False
                )

        if self._pending_horizon_mesh is not None:
            hmesh = self._pending_horizon_mesh
            self._pending_horizon_mesh = None
            if self._horizon_vbo is None:
                hvbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                hvbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                hvbo.create()
                self._horizon_vbo = hvbo
            if hmesh.vertex_count > 0:
                self._horizon_vbo.bind()
                self._horizon_vbo.allocate(hmesh.vertices.tobytes(), hmesh.vertices.nbytes)
                self._horizon_vbo.release()
            self._horizon_vert_count = hmesh.vertex_count

        if self._pending_water_dirty:
            self._pending_water_dirty = False
            wmesh = self._pending_water_mesh
            self._pending_water_mesh = None
            if wmesh is not None and wmesh.vertex_count > 0:
                if self._water_vbo is None:
                    wvbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                    wvbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                    wvbo.create()
                    self._water_vbo = wvbo
                self._water_vbo.bind()
                self._water_vbo.allocate(wmesh.vertices.tobytes(), wmesh.vertices.nbytes)
                self._water_vbo.release()
                self._water_vert_count = wmesh.vertex_count
                self._water_tropical = bool(wmesh.tropical)
            else:
                self._water_vert_count = 0

        if self._pending_skybox_bounds_dirty:
            self._pending_skybox_bounds_dirty = False
            smesh = self._pending_skybox_bounds_mesh
            self._pending_skybox_bounds_mesh = None
            if smesh is not None and smesh.vertex_count > 0:
                if self._skybox_bounds_vbo is None:
                    svbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                    svbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                    svbo.create()
                    self._skybox_bounds_vbo = svbo
                self._skybox_bounds_vbo.bind()
                self._skybox_bounds_vbo.allocate(smesh.vertices.tobytes(), smesh.vertices.nbytes)
                self._skybox_bounds_vbo.release()
                self._skybox_bounds_vert_count = smesh.vertex_count
            else:
                self._skybox_bounds_vert_count = 0

        if self._pending_terrain_mesh is not None:
            mesh = self._pending_terrain_mesh
            self._pending_terrain_mesh = None
            if self._terrain_vbo is None:
                vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                vbo.create()
                self._terrain_vbo = vbo
            if self._terrain_ibo is None:
                ibo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
                ibo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                ibo.create()
                self._terrain_ibo = ibo
            self._terrain_vbo.bind()
            self._terrain_vbo.allocate(mesh.vertices.tobytes(), mesh.vertices.nbytes)
            self._terrain_vbo.release()
            self._terrain_ibo.bind()
            self._terrain_ibo.allocate(mesh.indices.tobytes(), mesh.indices.nbytes)
            self._terrain_ibo.release()
            self._terrain_index_count = mesh.index_count
            self._shadow_map.mark_dirty()

        if self._pending_grass_dirty:
            self._pending_grass_dirty = False
            gmesh = self._pending_grass_mesh
            self._pending_grass_mesh = None
            if gmesh is not None and gmesh.vertex_count > 0:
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

        if self._pending_base_rgb is not None:
            self._base_tex = self._upload_texture(self._base_tex, self._pending_base_rgb, has_alpha=False)
            self._pending_base_rgb = None

        if self._pending_overlay_dirty:
            self._pending_overlay_dirty = False
            if self._pending_overlay_rgba is not None:
                self._overlay_tex = self._upload_texture(
                    self._overlay_tex, self._pending_overlay_rgba, has_alpha=True
                )
                self._has_overlay_tex = True
            else:
                self._has_overlay_tex = False
            self._pending_overlay_rgba = None

        if self._pending_colored:
            for name, mesh in self._pending_colored.items():
                old = self._layer_vbos.get(name)
                if old is not None:
                    vbo = old[0]
                else:
                    vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                    vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                    vbo.create()
                if mesh.vertex_count > 0:
                    vbo.bind()
                    vbo.allocate(mesh.vertices.tobytes(), mesh.vertices.nbytes)
                    vbo.release()
                self._layer_vbos[name] = (vbo, mesh.vertex_count)
            self._pending_colored = {}

        if self._pending_structure_batches_dirty:
            self._pending_structure_batches_dirty = False
            self._shadow_map.mark_dirty()
            self._destroy_structure_gl_batches()
            pending_s = self._pending_structure_batches or ()
            self._pending_structure_batches = None
            for batch in pending_s:
                if batch.vertex_count <= 0:
                    continue
                vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
                if not vbo.create():
                    continue
                vbo.bind()
                vbo.allocate(batch.vertices.tobytes(), batch.vertices.nbytes)
                vbo.release()
                tex0 = (
                    upload_2d_texture(None, batch.texture_rgba, has_alpha=True, repeat=True, mipmaps=True)
                    if batch.texture_rgba is not None
                    else None
                )
                self._structure_gl_batches.append(
                    GLVmfMaterialBatch(
                        vbo=vbo,
                        vertex_count=batch.vertex_count,
                        tex0=tex0,
                        tex1=None,
                        tex0_inv_size=batch.tex_inv_size,
                        tex1_inv_size=(1.0, 1.0),
                        scale0=1.0,
                        scale1=1.0,
                        seamless_scale=0.0,
                        tint_rgb=batch.tint_rgb,
                    )
                )

        if self._pending_vmf_batches_dirty:
            self._pending_vmf_batches_dirty = False
            self._shadow_map.mark_dirty()
            self._destroy_vmf_gl_batches()
            pending = self._pending_vmf_batches or ()
            self._pending_vmf_batches = None
            for batch in pending:
                if batch.vertex_count <= 0:
                    continue
                vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
                vbo.setUsagePattern(
                    QOpenGLBuffer.UsagePattern.DynamicDraw
                    if batch.source_vertex_indices is not None
                    else QOpenGLBuffer.UsagePattern.StaticDraw
                )
                if not vbo.create():
                    continue
                vbo.bind()
                vbo.allocate(batch.vertices.tobytes(), batch.vertices.nbytes)
                vbo.release()
                tex0 = upload_2d_texture(None, batch.rgba0, has_alpha=True, repeat=True, mipmaps=True) if batch.rgba0 is not None else None
                tex1 = upload_2d_texture(None, batch.rgba1, has_alpha=True, repeat=True, mipmaps=True) if batch.rgba1 is not None else None
                self._vmf_gl_batches.append(
                    GLVmfMaterialBatch(
                        vbo=vbo,
                        vertex_count=batch.vertex_count,
                        tex0=tex0,
                        tex1=tex1,
                        tex0_inv_size=batch.tex0_inv_size,
                        tex1_inv_size=batch.tex1_inv_size,
                        scale0=batch.scale0,
                        scale1=batch.scale1,
                        seamless_scale=batch.seamless_scale,
                        tint_rgb=batch.tint_rgb,
                        source_vertex_indices=batch.source_vertex_indices,
                        vertices_buf=(
                            np.array(batch.vertices, dtype=np.float32, copy=True)
                            if batch.source_vertex_indices is not None
                            else None
                        ),
                    )
                )

        if self._pending_vmf_disp_refresh:
            self._pending_vmf_disp_refresh = False
            self._shadow_map.mark_dirty()
            be = self._scene_backend
            disp_eng = getattr(be, "displacement_engine", None) if be is not None else None
            if disp_eng is not None and self._vmf_gl_batches:
                verts_arr, norms_arr, alphas_arr = disp_eng.current_channels_readonly()
                for batch in self._vmf_gl_batches:
                    fi = batch.source_vertex_indices
                    buf = batch.vertices_buf
                    if fi is None or buf is None or buf.shape[0] != fi.size:
                        continue
                    buf[:, 0:3] = verts_arr[fi]
                    buf[:, 3:6] = norms_arr[fi]
                    buf[:, 8] = alphas_arr[fi]
                    batch.vbo.bind()
                    batch.vbo.write(0, buf.tobytes(), buf.nbytes)
                    batch.vbo.release()

    def _destroy_structure_gl_batches(self) -> None:
        for batch in self._structure_gl_batches:
            batch.vbo.destroy()
            if batch.tex0 is not None:
                batch.tex0.destroy()
            if batch.tex1 is not None:
                batch.tex1.destroy()
        self._structure_gl_batches.clear()

    def _destroy_vmf_gl_batches(self) -> None:
        for batch in self._vmf_gl_batches:
            batch.vbo.destroy()
            if batch.tex0 is not None:
                batch.tex0.destroy()
            if batch.tex1 is not None:
                batch.tex1.destroy()
        self._vmf_gl_batches.clear()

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
        self._vao.release()

    def _render_shadow_map(self, gl) -> None:
        sm = self._shadow_map
        if not sm.available or sm.fbo is None or sm.terrain_prog is None or sm.prop_prog is None:
            return
        focus_center_xy, focus_radius_hu, focus_cell = self._desired_shadow_focus()
        self._shadow_focus_cell = focus_cell
        sm.light_mvp = compute_sun_light_mvp(
            self._sun_dir,
            self._shadow_bounds[0],
            self._shadow_bounds[1],
            z_scale=self.z_scale,
            shadow_map_size=sm.size,
            focus_center_xy=focus_center_xy,
            focus_radius_hu=focus_radius_hu,
        )
        q_light_mvp = _qmat4(sm.light_mvp)
        sm.fbo.bind()
        gl.glViewport(0, 0, sm.size, sm.size)
        gl.glClearColor(1.0, 1.0, 1.0, 1.0)
        gl.glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        gl.glEnable(GL_DEPTH_TEST)
        gl.glDepthFunc(GL_LEQUAL)
        gl.glDepthMask(True)
        gl.glDisable(GL_BLEND)
        gl.glDisable(GL_CULL_FACE)
        gl.glEnable(GL_POLYGON_OFFSET_FILL)
        gl.glPolygonOffset(1.1, 2.0)

        # 1) Terrain heightfield shadow caster
        tprog = sm.terrain_prog
        tprog.bind()
        tprog.setUniformValue("uLightMVP", q_light_mvp)
        gl.glUniform1f(tprog.uniformLocation("uZScale"), float(self.z_scale))
        a_pos = tprog.attributeLocation("aPos")
        if (
            self._scene_backend is None
            and self._terrain_index_count > 0
            and self._terrain_vbo is not None
            and self._terrain_ibo is not None
        ):
            self._terrain_vbo.bind()
            self._terrain_ibo.bind()
            tprog.enableAttributeArray(a_pos)
            tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 8 * 4)
            gl.glDrawElements(GL_TRIANGLES, self._terrain_index_count, GL_UNSIGNED_INT, VoidPtr(0))
            tprog.disableAttributeArray(a_pos)
            self._terrain_ibo.release()
            self._terrain_vbo.release()

        # 2) VMF brush/displacement shadow casters
        if self._vmf_gl_batches and self._scene_backend is not None:
            for batch in self._vmf_gl_batches:
                batch.vbo.bind()
                tprog.enableAttributeArray(a_pos)
                tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 9 * 4)
                gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
                tprog.disableAttributeArray(a_pos)
                batch.vbo.release()
        # 2b) Placed architectural structure prefabs (textured VBOs or fallback colored mesh)
        if self._scene_backend is None:
            if self._structure_gl_batches:
                for batch in self._structure_gl_batches:
                    batch.vbo.bind()
                    tprog.enableAttributeArray(a_pos)
                    tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 9 * 4)
                    gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
                    tprog.disableAttributeArray(a_pos)
                    batch.vbo.release()
            else:
                struct_entry = self._layer_vbos.get("structures")
                if struct_entry and struct_entry[1] > 0:
                    svbo, scount = struct_entry
                    svbo.bind()
                    tprog.enableAttributeArray(a_pos)
                    tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 9 * 4)
                    gl.glDrawArrays(GL_TRIANGLES, 0, scount)
                    tprog.disableAttributeArray(a_pos)
                    svbo.release()
        # 2c) Fallback playtest vehicle box shadow caster when no real MDL is loaded
        if self._playtest_active and not self._playtest_vehicle_mdl_groups:
            veh_entry = self._layer_vbos.get("playtest_vehicle")
            if veh_entry and veh_entry[1] > 0:
                vvbo, vcount = veh_entry
                vvbo.bind()
                tprog.enableAttributeArray(a_pos)
                tprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, 9 * 4)
                gl.glDrawArrays(GL_TRIANGLES, 0, vcount)
                tprog.disableAttributeArray(a_pos)
                vvbo.release()
        tprog.release()

        # 3) Real StudioMDL props & buildings (including alpha-tested foliage silhouettes)
        lib = self._get_model_library()
        if lib is not None:
            pprog = sm.prop_prog
            pprog.bind()
            pprog.setUniformValue("uLightMVP", q_light_mvp)
            gl.glUniform1f(pprog.uniformLocation("uZScale"), float(self.z_scale))
            pa_pos = pprog.attributeLocation("aPos")
            pa_uv = pprog.attributeLocation("aUv")
            pa_inst_ps = pprog.attributeLocation("aInstPosScale")
            pa_inst_r0 = pprog.attributeLocation("aInstRot0")
            pa_inst_r1 = pprog.attributeLocation("aInstRot1")
            pa_inst_r2 = pprog.attributeLocation("aInstRot2")
            loc_use_inst = pprog.uniformLocation("uUseInstancing")
            loc_pos = pprog.uniformLocation("uPos")
            loc_rot = pprog.uniformLocation("uRotMat")
            loc_scale = pprog.uniformLocation("uScale")
            loc_alpha = pprog.uniformLocation("uAlphaTest")
            loc_has_tex = pprog.uniformLocation("uHasPropTex")
            loc_tex = pprog.uniformLocation("uPropTex")
            can_instance = (
                hasattr(gl, "glDrawElementsInstanced")
                and hasattr(gl, "glVertexAttribDivisor")
                and pa_inst_ps >= 0
                and pa_inst_r0 >= 0
                and pa_inst_r1 >= 0
                and pa_inst_r2 >= 0
            )
            stride = 8 * 4
            caster_groups = []
            if self.show_props and self._prop_instances_by_model:
                caster_groups.append(self._prop_instances_by_model)
            if self._gameplay_instances_by_model and (self.show_props or self.in_game_mode or self._playtest_active or self.show_markers):
                caster_groups.append(self._gameplay_instances_by_model)
            if self._scene_backend is None and self._structure_prop_instances_by_model:
                caster_groups.append(self._structure_prop_instances_by_model)
            if self._playtest_active and self._playtest_vehicle_mdl_groups:
                caster_groups.append(self._playtest_vehicle_mdl_groups)
            for groups in caster_groups:
                for model_path, instances in groups.items():
                    by_skin: dict[int, list[PropInstance]] = {}
                    for inst in instances:
                        by_skin.setdefault(int(inst.skin), []).append(inst)
                    for skin_idx, skin_instances in by_skin.items():
                        gl_model = self._prop_cache.get_or_upload(model_path, lib, skin=skin_idx)
                        if gl_model is None:
                            continue
                        inst_entry = (
                            self._prop_instance_cache.get_or_upload(groups, model_path, skin_idx, skin_instances)
                            if can_instance and len(skin_instances) > 1
                            else None
                        )
                        for sub in gl_model.submeshes:
                            gl.glUniform1i(loc_alpha, 1 if sub.alpha_test else 0)
                            if sub.alpha_test and sub.texture is not None:
                                sub.texture.bind(0)
                                gl.glUniform1i(loc_tex, 0)
                                gl.glUniform1i(loc_has_tex, 1)
                            else:
                                gl.glUniform1i(loc_has_tex, 0)
                            sub.vbo.bind()
                            sub.ibo.bind()
                            pprog.enableAttributeArray(pa_pos)
                            pprog.enableAttributeArray(pa_uv)
                            pprog.setAttributeBuffer(pa_pos, GL_FLOAT, 0, 3, stride)
                            pprog.setAttributeBuffer(pa_uv, GL_FLOAT, 24, 2, stride)
                            if inst_entry is not None:
                                inst_vbo, inst_count = inst_entry
                                gl.glUniform1i(loc_use_inst, 1)
                                inst_vbo.bind()
                                pprog.enableAttributeArray(pa_inst_ps)
                                pprog.enableAttributeArray(pa_inst_r0)
                                pprog.enableAttributeArray(pa_inst_r1)
                                pprog.enableAttributeArray(pa_inst_r2)
                                pprog.setAttributeBuffer(pa_inst_ps, GL_FLOAT, 0, 4, PROP_INSTANCE_STRIDE)
                                pprog.setAttributeBuffer(pa_inst_r0, GL_FLOAT, 16, 3, PROP_INSTANCE_STRIDE)
                                pprog.setAttributeBuffer(pa_inst_r1, GL_FLOAT, 28, 3, PROP_INSTANCE_STRIDE)
                                pprog.setAttributeBuffer(pa_inst_r2, GL_FLOAT, 40, 3, PROP_INSTANCE_STRIDE)
                                gl.glVertexAttribDivisor(pa_inst_ps, 1)
                                gl.glVertexAttribDivisor(pa_inst_r0, 1)
                                gl.glVertexAttribDivisor(pa_inst_r1, 1)
                                gl.glVertexAttribDivisor(pa_inst_r2, 1)
                                gl.glDrawElementsInstanced(
                                    GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0), inst_count
                                )
                                gl.glVertexAttribDivisor(pa_inst_ps, 0)
                                gl.glVertexAttribDivisor(pa_inst_r0, 0)
                                gl.glVertexAttribDivisor(pa_inst_r1, 0)
                                gl.glVertexAttribDivisor(pa_inst_r2, 0)
                                pprog.disableAttributeArray(pa_inst_ps)
                                pprog.disableAttributeArray(pa_inst_r0)
                                pprog.disableAttributeArray(pa_inst_r1)
                                pprog.disableAttributeArray(pa_inst_r2)
                                inst_vbo.release()
                            else:
                                gl.glUniform1i(loc_use_inst, 0)
                                for inst in skin_instances:
                                    gl.glUniform3f(loc_pos, inst.x, inst.y, inst.z)
                                    pprog.setUniformValue(
                                        loc_rot,
                                        source_angle_matrix_qmat3(inst.pitch_degrees, inst.yaw_degrees, inst.roll_degrees),
                                    )
                                    gl.glUniform1f(loc_scale, inst.scale)
                                    gl.glDrawElements(GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0))
                            pprog.disableAttributeArray(pa_pos)
                            pprog.disableAttributeArray(pa_uv)
                            sub.ibo.release()
                            sub.vbo.release()
                            if sub.alpha_test and sub.texture is not None:
                                sub.texture.release(0)
            pprog.release()

        gl.glDisable(GL_POLYGON_OFFSET_FILL)
        sm.fbo.release()
        sm.dirty = False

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
    ) -> bool:
        """Draw grouped StudioMDL props on GPU; returns True if real MDL models were rendered."""

        if self._prop_prog is None or not groups:
            return False
        lib = self._get_model_library()
        if lib is None:
            return False

        prog = self._prop_prog
        prog.bind()
        prog.setUniformValue("uMVP", q_mvp)
        gl.glUniform1f(prog.uniformLocation("uZScale"), float(self.z_scale))
        gl.glUniform2f(prog.uniformLocation("uWorldSize"), float(self._world_size_hu[0]), float(self._world_size_hu[1]))
        prog.setUniformValue("uSunDir", sun_vec)
        prog.setUniformValue("uSunRgb", QVector3D(*self._gpu_sun_rgb))
        gl.glUniform1f(prog.uniformLocation("uSunGain"), float(self._gpu_sun_gain))
        prog.setUniformValue("uAmbientRgb", QVector3D(*self._gpu_ambient_rgb))
        gl.glUniform1f(prog.uniformLocation("uAmbientGain"), float(self._gpu_ambient_gain))
        prog.setUniformValue("uEyePos", eye_vec)
        prog.setUniformValue("uFogColor", fog_vec)
        prog.setUniformValue("uFogColor2", QVector3D(*self._fog_color2))
        prog.setUniformValue("uFogDir", QVector3D(*self._fog_dir))
        gl.glUniform1f(prog.uniformLocation("uFogMaxDensity"), float(self._fog_max_density))
        gl.glUniform1i(prog.uniformLocation("uUseFog"), 1 if self.show_fog else 0)
        gl.glUniform1f(prog.uniformLocation("uFogStart"), float(fog_start))
        gl.glUniform1f(prog.uniformLocation("uFogEnd"), float(fog_end))

        has_light = self._gpu_light_tex is not None and self._scene_backend is None
        gl.glUniform1i(prog.uniformLocation("uHasLightTex"), 1 if has_light else 0)
        if has_light and self._gpu_light_tex is not None:
            self._gpu_light_tex.bind(1)
            gl.glUniform1i(prog.uniformLocation("uLightTex"), 1)
        shadows_on = self.show_shadows and self._shadow_map.available
        gl.glUniform1i(prog.uniformLocation("uShadowsEnabled"), 1 if shadows_on else 0)
        prog.setUniformValue("uLightMVP", _qmat4(self._shadow_map.light_mvp))
        gl.glUniform1f(prog.uniformLocation("uShadowTexelSize"), float(self._shadow_map.texel_size))
        if shadows_on:
            self._shadow_map.bind_texture(gl, 2)
            gl.glUniform1i(prog.uniformLocation("uShadowMap"), 2)

        a_pos = prog.attributeLocation("aPos")
        a_nrm = prog.attributeLocation("aNormal")
        a_uv = prog.attributeLocation("aUv")
        a_inst_ps = prog.attributeLocation("aInstPosScale")
        a_inst_r0 = prog.attributeLocation("aInstRot0")
        a_inst_r1 = prog.attributeLocation("aInstRot1")
        a_inst_r2 = prog.attributeLocation("aInstRot2")
        loc_use_inst = prog.uniformLocation("uUseInstancing")
        loc_pos = prog.uniformLocation("uPos")
        loc_rot = prog.uniformLocation("uRotMat")
        loc_scale = prog.uniformLocation("uScale")
        loc_has_tex = prog.uniformLocation("uHasPropTex")
        loc_tex = prog.uniformLocation("uPropTex")
        loc_alpha = prog.uniformLocation("uAlphaTest")
        loc_tint = prog.uniformLocation("uTintRgb")
        can_instance = (
            hasattr(gl, "glDrawElementsInstanced")
            and hasattr(gl, "glVertexAttribDivisor")
            and a_inst_ps >= 0
            and a_inst_r0 >= 0
            and a_inst_r1 >= 0
            and a_inst_r2 >= 0
        )
        stride = 8 * 4

        drew_any = False
        for model_path, instances in groups.items():
            # Partition by StudioMDL skin family (usually 1 skin -> zero overhead)
            by_skin: dict[int, list[PropInstance]] = {}
            for inst in instances:
                by_skin.setdefault(int(inst.skin), []).append(inst)
            for skin_idx, skin_instances in by_skin.items():
                gl_model = self._prop_cache.get_or_upload(model_path, lib, skin=skin_idx)
                if gl_model is None:
                    continue
                drew_any = True
                inst_entry = (
                    self._prop_instance_cache.get_or_upload(groups, model_path, skin_idx, skin_instances)
                    if can_instance and len(skin_instances) > 1
                    else None
                )
                for sub in gl_model.submeshes:
                    if sub.no_cull:
                        gl.glDisable(GL_CULL_FACE)
                    else:
                        gl.glDisable(GL_CULL_FACE)
                    gl.glUniform1i(loc_alpha, 1 if sub.alpha_test else 0)
                    prog.setUniformValue(loc_tint, QVector3D(*sub.tint_rgb))
                    if sub.texture is not None:
                        sub.texture.bind(0)
                        gl.glUniform1i(loc_tex, 0)
                        gl.glUniform1i(loc_has_tex, 1)
                    else:
                        gl.glUniform1i(loc_has_tex, 0)

                    sub.vbo.bind()
                    sub.ibo.bind()
                    prog.enableAttributeArray(a_pos)
                    prog.enableAttributeArray(a_nrm)
                    prog.enableAttributeArray(a_uv)
                    prog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, stride)
                    prog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, stride)
                    prog.setAttributeBuffer(a_uv, GL_FLOAT, 24, 2, stride)

                    if inst_entry is not None:
                        inst_vbo, inst_count = inst_entry
                        gl.glUniform1i(loc_use_inst, 1)
                        inst_vbo.bind()
                        prog.enableAttributeArray(a_inst_ps)
                        prog.enableAttributeArray(a_inst_r0)
                        prog.enableAttributeArray(a_inst_r1)
                        prog.enableAttributeArray(a_inst_r2)
                        prog.setAttributeBuffer(a_inst_ps, GL_FLOAT, 0, 4, PROP_INSTANCE_STRIDE)
                        prog.setAttributeBuffer(a_inst_r0, GL_FLOAT, 16, 3, PROP_INSTANCE_STRIDE)
                        prog.setAttributeBuffer(a_inst_r1, GL_FLOAT, 28, 3, PROP_INSTANCE_STRIDE)
                        prog.setAttributeBuffer(a_inst_r2, GL_FLOAT, 40, 3, PROP_INSTANCE_STRIDE)
                        gl.glVertexAttribDivisor(a_inst_ps, 1)
                        gl.glVertexAttribDivisor(a_inst_r0, 1)
                        gl.glVertexAttribDivisor(a_inst_r1, 1)
                        gl.glVertexAttribDivisor(a_inst_r2, 1)
                        gl.glDrawElementsInstanced(
                            GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0), inst_count
                        )
                        gl.glVertexAttribDivisor(a_inst_ps, 0)
                        gl.glVertexAttribDivisor(a_inst_r0, 0)
                        gl.glVertexAttribDivisor(a_inst_r1, 0)
                        gl.glVertexAttribDivisor(a_inst_r2, 0)
                        prog.disableAttributeArray(a_inst_ps)
                        prog.disableAttributeArray(a_inst_r0)
                        prog.disableAttributeArray(a_inst_r1)
                        prog.disableAttributeArray(a_inst_r2)
                        inst_vbo.release()
                    else:
                        gl.glUniform1i(loc_use_inst, 0)
                        for inst in skin_instances:
                            gl.glUniform3f(loc_pos, inst.x, inst.y, inst.z)
                            prog.setUniformValue(
                                loc_rot,
                                source_angle_matrix_qmat3(inst.pitch_degrees, inst.yaw_degrees, inst.roll_degrees),
                            )
                            gl.glUniform1f(loc_scale, inst.scale)
                            gl.glDrawElements(GL_TRIANGLES, sub.index_count, GL_UNSIGNED_INT, VoidPtr(0))

                    prog.disableAttributeArray(a_pos)
                    prog.disableAttributeArray(a_nrm)
                    prog.disableAttributeArray(a_uv)
                    sub.ibo.release()
                    sub.vbo.release()
                    if sub.texture is not None:
                        sub.texture.release(0)

        if shadows_on:
            self._shadow_map.release_texture(gl, 2)
        if has_light and self._gpu_light_tex is not None:
            self._gpu_light_tex.release(1)
        prog.release()
        return drew_any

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
            tprog.setUniformValue("uMVP", q_mvp)
            gl.glUniform1f(tprog.uniformLocation("uZScale"), float(self.z_scale))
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
                self._gpu_main_tex0.bind(2)
                self._gpu_main_tex1.bind(3)
                p0 = self._gpu_path_tex0 if (self._gpu_has_path and self._gpu_path_tex0 is not None) else self._gpu_main_tex0
                p1 = self._gpu_path_tex1 if (self._gpu_has_path and self._gpu_path_tex1 is not None) else self._gpu_main_tex1
                p0.bind(4)
                p1.bind(5)
                self._gpu_splat_tex.bind(6)
                self._gpu_light_tex.bind(7)
                self._gpu_track_tex.bind(8)
                gl.glUniform1i(tprog.uniformLocation("uMainTex0"), 2)
                gl.glUniform1i(tprog.uniformLocation("uMainTex1"), 3)
                gl.glUniform1i(tprog.uniformLocation("uPathTex0"), 4)
                gl.glUniform1i(tprog.uniformLocation("uPathTex1"), 5)
                gl.glUniform1i(tprog.uniformLocation("uSplatTex"), 6)
                gl.glUniform1i(tprog.uniformLocation("uLightTex"), 7)
                gl.glUniform1i(tprog.uniformLocation("uTrackTex"), 8)
                gl.glUniform1f(tprog.uniformLocation("uMainScale0"), float(self._gpu_main_scale0))
                gl.glUniform1f(tprog.uniformLocation("uMainScale1"), float(self._gpu_main_scale1))
                gl.glUniform1i(tprog.uniformLocation("uMainSeamless0"), int(self._gpu_main_seamless0))
                gl.glUniform1i(tprog.uniformLocation("uMainSeamless1"), int(self._gpu_main_seamless1))
                gl.glUniform1f(tprog.uniformLocation("uPathScale0"), float(self._gpu_path_scale0))
                gl.glUniform1f(tprog.uniformLocation("uPathScale1"), float(self._gpu_path_scale1))
                gl.glUniform1i(tprog.uniformLocation("uPathSeamless0"), int(self._gpu_path_seamless0))
                gl.glUniform1i(tprog.uniformLocation("uPathSeamless1"), int(self._gpu_path_seamless1))
                gl.glUniform1i(tprog.uniformLocation("uHasPath"), 1 if self._gpu_has_path else 0)
                tprog.setUniformValue("uSunRgb", QVector3D(*self._gpu_sun_rgb))
                gl.glUniform1f(tprog.uniformLocation("uSunGain"), float(self._gpu_sun_gain))
                tprog.setUniformValue("uAmbientRgb", QVector3D(*self._gpu_ambient_rgb))
                gl.glUniform1f(tprog.uniformLocation("uAmbientGain"), float(self._gpu_ambient_gain))
                gl.glUniform1i(tprog.uniformLocation("uHasWater"), 1 if self._gpu_water_level is not None else 0)
                gl.glUniform1f(tprog.uniformLocation("uWaterLevel"), float(self._gpu_water_level or 0.0))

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
        active_mat_batches = (
            self._vmf_gl_batches
            if (self._scene_backend is not None and self._vmf_gl_batches)
            else (self._structure_gl_batches if (self._scene_backend is None and self._structure_gl_batches) else [])
        )
        if self._vmf_mat_prog is not None and active_mat_batches:
            vprog = self._vmf_mat_prog
            vprog.bind()
            vprog.setUniformValue("uMVP", q_mvp)
            gl.glUniform1f(vprog.uniformLocation("uZScale"), float(self.z_scale))
            vprog.setUniformValue("uSunDir", sun_vec)
            vprog.setUniformValue("uSunRgb", QVector3D(*self._gpu_sun_rgb))
            gl.glUniform1f(vprog.uniformLocation("uSunGain"), float(self._gpu_sun_gain))
            vprog.setUniformValue("uAmbientRgb", QVector3D(*self._gpu_ambient_rgb))
            gl.glUniform1f(vprog.uniformLocation("uAmbientGain"), float(self._gpu_ambient_gain))
            vprog.setUniformValue("uEyePos", eye_vec)
            vprog.setUniformValue("uFogColor", fog_vec)
            vprog.setUniformValue("uFogColor2", fog2_vec)
            vprog.setUniformValue("uFogDir", fog_dir_vec)
            gl.glUniform1f(vprog.uniformLocation("uFogMaxDensity"), fog_max_d)
            gl.glUniform1i(vprog.uniformLocation("uUseDirFog"), 1)
            gl.glUniform1i(vprog.uniformLocation("uUseFog"), 1 if self.show_fog else 0)
            gl.glUniform1f(vprog.uniformLocation("uFogStart"), float(dyn_fog_start))
            gl.glUniform1f(vprog.uniformLocation("uFogEnd"), float(dyn_fog_end))
            gl.glUniform1i(vprog.uniformLocation("uShowWireframe"), 1 if self.show_wireframe else 0)
            gl.glUniform1i(vprog.uniformLocation("uShadowsEnabled"), 1 if shadows_on else 0)
            vprog.setUniformValue("uLightMVP", q_light_mvp)
            gl.glUniform1f(vprog.uniformLocation("uShadowTexelSize"), shadow_texel)
            if shadows_on:
                self._shadow_map.bind_texture(gl, 2)
                gl.glUniform1i(vprog.uniformLocation("uShadowMap"), 2)

            a_pos = vprog.attributeLocation("aPos")
            a_nrm = vprog.attributeLocation("aNormal")
            a_uv = vprog.attributeLocation("aUv")
            a_alp = vprog.attributeLocation("aAlpha")
            loc_t0 = vprog.uniformLocation("uTex0")
            loc_t1 = vprog.uniformLocation("uTex1")
            loc_h0 = vprog.uniformLocation("uHasTex0")
            loc_h1 = vprog.uniformLocation("uHasTex1")
            loc_inv0 = vprog.uniformLocation("uTex0InvSize")
            loc_inv1 = vprog.uniformLocation("uTex1InvSize")
            loc_s0 = vprog.uniformLocation("uScale0")
            loc_s1 = vprog.uniformLocation("uScale1")
            loc_seam = vprog.uniformLocation("uSeamlessScale")
            loc_tint = vprog.uniformLocation("uTintRgb")
            v_stride = 9 * 4

            for batch in active_mat_batches:
                if batch.tex0 is not None:
                    batch.tex0.bind(0)
                    gl.glUniform1i(loc_t0, 0)
                    gl.glUniform1i(loc_h0, 1)
                else:
                    gl.glUniform1i(loc_h0, 0)
                if batch.tex1 is not None:
                    batch.tex1.bind(1)
                    gl.glUniform1i(loc_t1, 1)
                    gl.glUniform1i(loc_h1, 1)
                else:
                    gl.glUniform1i(loc_h1, 0)
                gl.glUniform2f(loc_inv0, float(batch.tex0_inv_size[0]), float(batch.tex0_inv_size[1]))
                gl.glUniform2f(loc_inv1, float(batch.tex1_inv_size[0]), float(batch.tex1_inv_size[1]))
                gl.glUniform1f(loc_s0, float(batch.scale0))
                gl.glUniform1f(loc_s1, float(batch.scale1))
                gl.glUniform1f(loc_seam, float(batch.seamless_scale))
                vprog.setUniformValue(loc_tint, QVector3D(*batch.tint_rgb))

                batch.vbo.bind()
                vprog.enableAttributeArray(a_pos)
                vprog.enableAttributeArray(a_nrm)
                vprog.enableAttributeArray(a_uv)
                vprog.enableAttributeArray(a_alp)
                vprog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, v_stride)
                vprog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, v_stride)
                vprog.setAttributeBuffer(a_uv, GL_FLOAT, 24, 2, v_stride)
                vprog.setAttributeBuffer(a_alp, GL_FLOAT, 32, 1, v_stride)
                gl.glDrawArrays(GL_TRIANGLES, 0, batch.vertex_count)
                vprog.disableAttributeArray(a_pos)
                vprog.disableAttributeArray(a_nrm)
                vprog.disableAttributeArray(a_uv)
                vprog.disableAttributeArray(a_alp)
                batch.vbo.release()
                if batch.tex1 is not None:
                    batch.tex1.release(1)
                if batch.tex0 is not None:
                    batch.tex0.release(0)
            if shadows_on:
                self._shadow_map.release_texture(gl, 2)
            vprog.release()

        # 4) Real Empires/HL2 StudioMDL 3D Props, Gameplay Buildings/Commanders & Horizon Trees
        used_real_props = False
        if self.show_props and self._prop_instances_by_model:
            used_real_props = self._draw_mdl_prop_groups(
                gl,
                self._prop_instances_by_model,
                q_mvp,
                sun_vec,
                eye_vec,
                fog_vec,
                dyn_fog_start,
                dyn_fog_end,
            )
        if self._scene_backend is None and self._gameplay_instances_by_model and (self.show_props or self.in_game_mode or self.show_markers):
            self._draw_mdl_prop_groups(
                gl,
                self._gameplay_instances_by_model,
                q_mvp,
                sun_vec,
                eye_vec,
                fog_vec,
                dyn_fog_start,
                dyn_fog_end,
            )
        if self._scene_backend is None and self._structure_prop_instances_by_model:
            self._draw_mdl_prop_groups(
                gl,
                self._structure_prop_instances_by_model,
                q_mvp,
                sun_vec,
                eye_vec,
                fog_vec,
                dyn_fog_start,
                dyn_fog_end,
            )
        if self._scene_backend is None and self.show_horizon and self._sky_tree_instances_by_model:
            self._draw_mdl_prop_groups(
                gl,
                self._sky_tree_instances_by_model,
                q_mvp,
                sun_vec,
                eye_vec,
                fog_vec,
                dyn_fog_start,
                dyn_fog_end,
            )

        used_real_vehicle = False
        if self._playtest_active and self._playtest_vehicle_mdl_groups:
            used_real_vehicle = self._draw_mdl_prop_groups(
                gl,
                self._playtest_vehicle_mdl_groups,
                q_mvp,
                sun_vec,
                eye_vec,
                fog_vec,
                dyn_fog_start,
                dyn_fog_end,
            )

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
        layers_to_draw = []
        clean_view = self.in_game_mode or self._playtest_active
        if self._scene_backend is not None and not self._scene_backend.capabilities.supports_procedural_generation:
            layers_to_draw.append("scene_mesh")
            if self.show_props:
                layers_to_draw.append("scene_props")
            if not clean_view:
                if self.show_markers:
                    layers_to_draw.append("scene_zones")
                layers_to_draw.append("scene_volumes")
                layers_to_draw.append("tool_overlay")
                layers_to_draw.append("tactical_overlay")
        else:
            if self.show_horizon and not used_textured_horizon:
                layers_to_draw.append("horizon")
            if self.show_props and not used_real_props:
                layers_to_draw.append("props")
            if not self._structure_gl_batches:
                layers_to_draw.append("structures")
            if self.show_markers and not clean_view:
                layers_to_draw.append("markers")
            if self.show_routes and not clean_view:
                layers_to_draw.append("routes")
            if not clean_view:
                layers_to_draw.append("tool_overlay")
                layers_to_draw.append("tactical_overlay")
        if self._playtest_active and not used_real_vehicle:
            layers_to_draw.append("playtest_vehicle")

        if self._color_prog is not None and layers_to_draw:
            self._color_prog.bind()
            self._color_prog.setUniformValue("uMVP", q_mvp)
            gl.glUniform1f(self._color_prog.uniformLocation("uZScale"), float(self.z_scale))
            self._color_prog.setUniformValue("uSunDir", sun_vec)
            self._color_prog.setUniformValue("uEyePos", eye_vec)
            self._color_prog.setUniformValue("uFogColor", fog_vec)
            gl.glUniform1i(self._color_prog.uniformLocation("uUseFog"), 1 if self.show_fog else 0)
            gl.glUniform1f(self._color_prog.uniformLocation("uFogStart"), float(dyn_fog_start))
            gl.glUniform1f(self._color_prog.uniformLocation("uFogEnd"), float(dyn_fog_end * 1.25))
            gl.glUniform1i(self._color_prog.uniformLocation("uShadowsEnabled"), 1 if shadows_on else 0)
            self._color_prog.setUniformValue("uLightMVP", q_light_mvp)
            gl.glUniform1f(self._color_prog.uniformLocation("uShadowTexelSize"), shadow_texel)
            loc_recv_shadow = self._color_prog.uniformLocation("uReceiveShadows")
            if shadows_on:
                self._shadow_map.bind_texture(gl, 0)
                gl.glUniform1i(self._color_prog.uniformLocation("uShadowMap"), 0)

            a_pos = self._color_prog.attributeLocation("aPos")
            a_nrm = self._color_prog.attributeLocation("aNormal")
            a_col = self._color_prog.attributeLocation("aColor")
            stride = 9 * 4
            for name in layers_to_draw:
                entry = self._layer_vbos.get(name)
                if not entry or entry[1] <= 0:
                    continue
                gl.glUniform1i(loc_recv_shadow, 1 if name in ("structures", "playtest_vehicle") else 0)
                vbo, count = entry
                vbo.bind()
                self._color_prog.enableAttributeArray(a_pos)
                self._color_prog.enableAttributeArray(a_nrm)
                self._color_prog.enableAttributeArray(a_col)
                self._color_prog.setAttributeBuffer(a_pos, GL_FLOAT, 0, 3, stride)
                self._color_prog.setAttributeBuffer(a_nrm, GL_FLOAT, 12, 3, stride)
                self._color_prog.setAttributeBuffer(a_col, GL_FLOAT, 24, 3, stride)
                gl.glDrawArrays(GL_TRIANGLES, 0, count)
                self._color_prog.disableAttributeArray(a_pos)
                self._color_prog.disableAttributeArray(a_nrm)
                self._color_prog.disableAttributeArray(a_col)
                vbo.release()
            if shadows_on:
                self._shadow_map.release_texture(gl, 0)
            self._color_prog.release()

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
            wprog.setUniformValue("uMVP", q_mvp)
            gl.glUniform1f(wprog.uniformLocation("uZScale"), float(self.z_scale))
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
        if (
            self._scene_backend is None
            and self.show_skybox
            and not self.in_game_mode
            and not self._playtest_active
            and self._skybox_bounds_prog is not None
            and self._skybox_bounds_vbo is not None
            and self._skybox_bounds_vert_count > 0
        ):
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

    def _pointer_selection(
        self,
        world: Point2D | None,
        prop: ManualProp | None,
        structure_id: str | None = None,
    ) -> Selection | None:
        if prop is not None:
            return Selection.prop(prop.prop_id)
        if structure_id is not None:
            return Selection.structure(structure_id)
        if world is not None and self._object_at_world is not None:
            return self._object_at_world(world)
        return None

    def _pick_vmf_surface(self, pos: QPointF) -> tuple[float, float, float] | None:
        backend = self._scene_backend
        if backend is None:
            return None
        origin, direction = self.camera.ray_from_screen(
            float(pos.x()), float(pos.y()), max(self.width(), 1), max(self.height(), 1)
        )
        # Unscale Z back to raw HU coordinates before raycasting the 3D BVH
        zs = max(0.05, float(self.z_scale))
        ro = (float(origin[0]), float(origin[1]), float(origin[2]) / zs)
        rd_raw = np.array([direction[0], direction[1], direction[2] / zs], dtype=np.float64)
        nrm = float(np.linalg.norm(rd_raw))
        if nrm < 1e-8:
            return None
        rd = (float(rd_raw[0] / nrm), float(rd_raw[1] / nrm), float(rd_raw[2] / nrm))
        hit = backend.surface.raycast(ro, rd, 240000.0)
        if hit is not None:
            return (float(hit.x), float(hit.y), float(hit.z))
        return None

    def _pick_vmf_plane_z(self, pos: QPointF, plane_z: float) -> tuple[float, float, float] | None:
        """Intersect screen ray with horizontal plane ``z = plane_z`` (smooth 3D roof-box dragging)."""
        origin, direction = self.camera.ray_from_screen(
            float(pos.x()), float(pos.y()), max(self.width(), 1), max(self.height(), 1)
        )
        zs = max(0.05, float(self.z_scale))
        oz = float(origin[2]) / zs
        dz = float(direction[2]) / zs
        if abs(dz) < 1e-6:
            return None
        t = (float(plane_z) - oz) / dz
        if t <= 0.0 or t > 240000.0:
            return None
        return (
            float(origin[0]) + float(direction[0]) * t,
            float(origin[1]) + float(direction[1]) * t,
            float(plane_z),
        )

    def _pick_vmf_object(self, pos: QPointF) -> str | None:
        backend = self._scene_backend
        if backend is None:
            return None
        origin, direction = self.camera.ray_from_screen(
            float(pos.x()), float(pos.y()), max(self.width(), 1), max(self.height(), 1)
        )
        zs = max(0.05, float(self.z_scale))
        ro = np.array([origin[0], origin[1], origin[2] / zs], dtype=np.float64)
        rd = np.array([direction[0], direction[1], direction[2] / zs], dtype=np.float64)
        nrm = float(np.linalg.norm(rd))
        if nrm < 1e-8:
            return None
        rd /= nrm

        best_exact_id: str | None = None
        best_exact_t = float("inf")
        best_near_id: str | None = None
        best_near_ang = float("inf")
        for obj in backend.objects.active_objects():
            if obj.locked or obj.origin_layer == "procedural_zone":
                continue
            if not self.show_props and obj.kind in ("prop", "resource_prop", "building", "crate"):
                continue
            if obj.kind not in ("prop", "commander", "resource", "resource_prop", "building", "crate", "spawn", "entity"):
                continue
            r = max(36.0, min(220.0, obj.footprint_radius_hu * 1.15))
            cz = obj.origin[2] + (
                0.5 * (obj.bounds_min[2] + obj.bounds_max[2])
                if (obj.bounds_min is not None and obj.bounds_max is not None)
                else 36.0
            )
            center = np.array([obj.origin[0], obj.origin[1], cz], dtype=np.float64)
            rel = center - ro
            t = float(np.dot(rel, rd))
            if t <= 0.0:
                continue
            perp_sq = max(0.0, float(np.dot(rel, rel) - t * t))
            if perp_sq <= r * r and t < best_exact_t:
                best_exact_t = t
                best_exact_id = obj.object_id
                continue
            # Fallback widened cone for small props viewed from far overview distance
            pick_r = t * 0.016
            if perp_sq <= pick_r * pick_r:
                ang = perp_sq / (t * t)
                if ang < best_near_ang:
                    best_near_ang = ang
                    best_near_id = obj.object_id
        return best_exact_id if best_exact_id is not None else best_near_id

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

    def _update_vmf_brush_overlay(self) -> None:
        be = self._scene_backend
        if be is None or be.capabilities.supports_procedural_generation:
            self.set_tool_overlay_mesh(None)
            return
        if self._edit_tool is EditorTool.WALKABILITY_ZONE and self._vmf_block_box_start_xyz is not None:
            p0 = self._vmf_block_box_start_xyz
            p1 = self._vmf_block_box_curr_xyz or p0
            _wmode, _wrad, full_h = self._vmf_walkability_params()
            b = be.surface.bounds
            lo_x, hi_x = min(p0[0], p1[0]), max(p0[0], p1[0])
            lo_y, hi_y = min(p0[1], p1[1]), max(p0[1], p1[1])
            if (hi_x - lo_x) < 16.0:
                cx = 0.5 * (lo_x + hi_x)
                lo_x, hi_x = cx - 8.0, cx + 8.0
            if (hi_y - lo_y) < 16.0:
                cy = 0.5 * (lo_y + hi_y)
                lo_y, hi_y = cy - 8.0, cy + 8.0
            z0 = float(b.min_z) - 32.0 if full_h else (float(p0[2]) - 16.0)
            z1 = max(float(b.max_z) + 128.0, float(p0[2]) + 512.0)
            chunks: list[np.ndarray] = []
            self._append_aabb_box(chunks, (lo_x, lo_y, z0), (hi_x, hi_y, z1), (0.98, 0.36, 0.58))
            stacked = np.vstack(chunks)
            self.set_tool_overlay_mesh(ColoredMesh(stacked, int(stacked.shape[0])))
            return
        xyz = self._vmf_hover_xyz
        if (
            xyz is None
            or self._edit_tool
            not in (
                EditorTool.SCULPT,
                EditorTool.WALKABILITY_ZONE,
                EditorTool.BUILD_PLOT,
                EditorTool.BE_BASE,
                EditorTool.NF_BASE,
                EditorTool.RESOURCE,
            )
        ):
            self.set_tool_overlay_mesh(None)
            return
        mode, radius, _strength, plot_r = self._vmf_brush_params()
        if self._edit_tool is EditorTool.WALKABILITY_ZONE:
            wmode, wrad, _full_h = self._vmf_walkability_params()
            cx, cy, cz = xyz
            if wmode == "block":
                # Crisp square clip-box preview on the hovered roof/building surface
                band = max(14.0, wrad * 0.05)
                z_ring = cz + 18.0
                cr, cg, cb = (0.96, 0.34, 0.56)
                outer = ((cx - wrad, cy - wrad), (cx + wrad, cy - wrad), (cx + wrad, cy + wrad), (cx - wrad, cy + wrad))
                ri = max(8.0, wrad - band)
                inner = ((cx - ri, cy - ri), (cx + ri, cy - ri), (cx + ri, cy + ri), (cx - ri, cy + ri))
                rows_sq: list[tuple[float, ...]] = []
                for i in range(4):
                    j = (i + 1) % 4
                    a0 = (inner[i][0], inner[i][1], z_ring)
                    a1 = (outer[i][0], outer[i][1], z_ring)
                    b1 = (outer[j][0], outer[j][1], z_ring)
                    b0 = (inner[j][0], inner[j][1], z_ring)
                    for tri in ((a0, a1, b1), (a0, b1, b0)):
                        for pt in tri:
                            rows_sq.append((pt[0], pt[1], pt[2], 0.0, 0.0, 1.0, cr, cg, cb))
                arr = np.asarray(rows_sq, dtype=np.float32)
                self.set_tool_overlay_mesh(ColoredMesh(arr, int(arr.shape[0])))
                return
            r = wrad
            rgb = (0.30, 0.79, 0.94)
        elif self._edit_tool is EditorTool.SCULPT:
            r = radius
            rgb = (
                (0.95, 0.56, 0.24)
                if mode == "raise"
                else (0.36, 0.66, 0.98)
                if mode == "lower"
                else (0.46, 0.90, 0.64)
                if mode == "flatten"
                else (0.86, 0.80, 0.42)
                if mode == "smooth"
                else (0.88, 0.54, 0.96)
            )
        elif self._edit_tool is EditorTool.BUILD_PLOT:
            r = plot_r
            rgb = (0.36, 0.84, 0.96)
        elif self._edit_tool is EditorTool.BE_BASE:
            r = 420.0
            rgb = (0.30, 0.64, 1.0)
        elif self._edit_tool is EditorTool.NF_BASE:
            r = 420.0
            rgb = (1.0, 0.38, 0.38)
        else:
            r = 220.0
            rgb = (0.38, 0.88, 0.60)
        # Build lightweight ring around xyz directly on the 3D VMF surface
        cx, cy, cz = xyz
        segs = 32
        band = max(14.0, r * 0.045)
        r_in = max(8.0, r - band)
        r_out = r + band
        rows: list[tuple[float, ...]] = []
        pts_in: list[tuple[float, float, float]] = []
        pts_out: list[tuple[float, float, float]] = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            ca, sa = math.cos(ang), math.sin(ang)
            ix, iy = cx + ca * r_in, cy + sa * r_in
            ox, oy = cx + ca * r_out, cy + sa * r_out
            hi = be.surface.sample_ground(ox, oy, ref_z=cz)
            z_ring = (float(hi.z) if hi is not None else cz) + 20.0
            pts_in.append((ix, iy, z_ring))
            pts_out.append((ox, oy, z_ring))
        cr, cg, cb = rgb
        for i in range(segs):
            j = (i + 1) % segs
            a0, a1, b1, b0 = pts_in[i], pts_out[i], pts_out[j], pts_in[j]
            for tri in ((a0, a1, b1), (a0, b1, b0)):
                for p in tri:
                    rows.append((p[0], p[1], p[2], 0.0, 0.0, 1.0, cr, cg, cb))
        arr = np.asarray(rows, dtype=np.float32)
        self.set_tool_overlay_mesh(ColoredMesh(arr, int(arr.shape[0])))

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
            return
        if event.button() == Qt.MouseButton.MiddleButton:
            self._drag_mode = "pan"
            return
        if event.button() == Qt.MouseButton.LeftButton:
            # Alt+Left always orbits, Shift+Left always pans — even when an editing tool is active!
            if mods & Qt.KeyboardModifier.AltModifier:
                self._drag_mode = "orbit"
                return
            if mods & Qt.KeyboardModifier.ShiftModifier:
                self._drag_mode = "pan"
                return
            # Wave-2 & Wave-3 non-destructive VMF interactive editing directly on 3D TriangleBVH
            if (
                self._scene_backend is not None
                and not self._scene_backend.capabilities.supports_procedural_generation
            ):
                caps = self._scene_backend.capabilities
                if self._edit_tool is EditorTool.WALKABILITY_ZONE:
                    hit_xyz = self._pick_vmf_surface(event.position())
                    if hit_xyz is not None:
                        wmode, wrad, _full_h = self._vmf_walkability_params()
                        if wmode == "unblock":
                            self.vmf_block_zone_erase_requested.emit(hit_xyz[0], hit_xyz[1], wrad, hit_xyz[2])
                        else:
                            self._vmf_block_box_start_xyz = hit_xyz
                            self._vmf_block_box_curr_xyz = hit_xyz
                            self._vmf_hover_xyz = hit_xyz
                            self._update_vmf_brush_overlay()
                        return
                elif self._edit_tool is EditorTool.SCULPT and caps.supports_displacement_deltas:
                    hit_xyz = self._pick_vmf_surface(event.position())
                    if hit_xyz is not None:
                        mode, radius, strength, _plot_r = self._vmf_brush_params()
                        if mode == "plateau":
                            target_z = float(hit_xyz[2] + max(48.0, strength * 1.5))
                        elif mode == "flatten":
                            target_z = float(hit_xyz[2])
                        else:
                            target_z = None
                        self._vmf_sculpt_active = True
                        self._vmf_sculpt_mode = mode
                        self._vmf_sculpt_radius = radius
                        self._vmf_sculpt_strength = strength
                        self._vmf_sculpt_target_z = target_z
                        self._vmf_sculpt_last_xy = (hit_xyz[0], hit_xyz[1])
                        self._vmf_hover_xyz = hit_xyz
                        dab_str = strength * 0.45 if mode in ("raise", "lower", "alpha_raise", "alpha_lower") else strength
                        self.vmf_sculpt_dab.emit(mode, hit_xyz[0], hit_xyz[1], radius, dab_str, target_z)
                        return
                elif self._edit_tool is EditorTool.BUILD_PLOT and caps.supports_displacement_deltas:
                    hit_xyz = self._pick_vmf_surface(event.position())
                    if hit_xyz is not None:
                        _m, _r, _s, plot_r = self._vmf_brush_params()
                        self.vmf_build_plot_requested.emit(hit_xyz[0], hit_xyz[1], hit_xyz[2], plot_r)
                        return
                elif self._edit_tool in (EditorTool.BE_BASE, EditorTool.NF_BASE) and caps.supports_entity_kv_edit:
                    hit_xyz = self._pick_vmf_surface(event.position())
                    if hit_xyz is not None:
                        fac = "BE" if self._edit_tool is EditorTool.BE_BASE else "NF"
                        self.vmf_base_requested.emit(fac, hit_xyz[0], hit_xyz[1], hit_xyz[2])
                        return
                elif self._edit_tool is EditorTool.RESOURCE and caps.supports_entity_kv_edit:
                    hit_xyz = self._pick_vmf_surface(event.position())
                    if hit_xyz is not None:
                        self.vmf_resource_requested.emit(hit_xyz[0], hit_xyz[1], hit_xyz[2])
                        return
                elif self._edit_tool in (
                    EditorTool.MAIN_ROUTE,
                    EditorTool.SIDE_ROUTE,
                    EditorTool.BUILDING_VISUALIZER,
                    EditorTool.ARTILLERY_RANGE,
                ):
                    hit_xyz = self._pick_vmf_surface(event.position())
                    if hit_xyz is not None:
                        self._claiming_left_drag = True
                        self.terrain_pressed.emit(Point2D(hit_xyz[0], hit_xyz[1]), mods, None)
                        return
                elif self._edit_tool is EditorTool.PROP and caps.supports_entity_kv_edit:
                    hit_xyz = self._pick_vmf_surface(event.position())
                    if hit_xyz is not None:
                        self.vmf_place_requested.emit(hit_xyz[0], hit_xyz[1], hit_xyz[2])
                        return
                elif self._edit_tool is EditorTool.DELETE and caps.supports_entity_kv_edit:
                    oid = self._pick_vmf_object(event.position())
                    if oid is not None:
                        self.vmf_object_delete_requested.emit(oid)
                        return
                elif self._edit_tool is EditorTool.SELECT and caps.supports_entity_kv_edit:
                    oid = self._pick_vmf_object(event.position())
                    if oid is not None:
                        self.vmf_object_selected.emit(oid)
                        self._vmf_drag_object_id = oid
                        self._vmf_drag_last_xyz = None
                        return
                self._drag_mode = "orbit"
                self._empty_select_click = True
                return
            selects = self._edit_tool in (EditorTool.SELECT, EditorTool.DELETE)
            hit, prop = self._pick_pointer(event.position(), pick_props=selects)
            struct_id = self._pick_structure_3d(event.position(), hit) if (selects and prop is None) else None
            world = (
                hit[0]
                if hit is not None
                else (
                    Point2D(prop.x, prop.y)
                    if prop is not None
                    else (
                        Point2D(self._structures_by_id[struct_id].x, self._structures_by_id[struct_id].y)
                        if struct_id is not None and struct_id in self._structures_by_id
                        else None
                    )
                )
            )
            selection = self._pointer_selection(world, prop, struct_id) if selects else None
            if world is not None and (selection is not None or self._edit_tool is not EditorTool.SELECT):
                self._claiming_left_drag = True
                self.terrain_pressed.emit(world, mods, selection)
                return
            if self._edit_tool is EditorTool.SELECT:
                self._drag_mode = "orbit"
                self._empty_select_click = True

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API name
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
        if self._vmf_block_box_start_xyz is not None:
            start_z = self._vmf_block_box_start_xyz[2]
            plane_hit = self._pick_vmf_plane_z(pos, start_z)
            hit_xyz = plane_hit if plane_hit is not None else self._pick_vmf_surface(pos)
            if hit_xyz is not None:
                self._vmf_block_box_curr_xyz = (hit_xyz[0], hit_xyz[1], start_z)
                self._vmf_hover_xyz = self._vmf_block_box_curr_xyz
                self._update_vmf_brush_overlay()
            return
        if self._vmf_sculpt_active:
            hit_xyz = self._pick_vmf_surface(pos)
            if hit_xyz is not None:
                self._vmf_hover_xyz = hit_xyz
                self._update_vmf_brush_overlay()
                step = max(24.0, self._vmf_sculpt_radius * 0.22)
                lx, ly = self._vmf_sculpt_last_xy or (hit_xyz[0] + step * 2.0, hit_xyz[1])
                if math.hypot(hit_xyz[0] - lx, hit_xyz[1] - ly) >= step:
                    self._vmf_sculpt_last_xy = (hit_xyz[0], hit_xyz[1])
                    dab_str = (
                        self._vmf_sculpt_strength * 0.35
                        if self._vmf_sculpt_mode in ("raise", "lower", "alpha_raise", "alpha_lower")
                        else self._vmf_sculpt_strength
                    )
                    self.vmf_sculpt_dab.emit(
                        self._vmf_sculpt_mode,
                        hit_xyz[0],
                        hit_xyz[1],
                        self._vmf_sculpt_radius,
                        dab_str,
                        self._vmf_sculpt_target_z,
                    )
            return
        if self._vmf_drag_object_id is not None:
            hit_xyz = self._pick_vmf_surface(pos)
            if hit_xyz is not None:
                self._vmf_drag_last_xyz = hit_xyz
                self.vmf_object_moved.emit(
                    self._vmf_drag_object_id, hit_xyz[0], hit_xyz[1], hit_xyz[2], False
                )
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
                self.camera.orbit(dx, dy)
            elif self._drag_mode == "look":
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
            hit = self.pick_terrain(pos)
            if hit is not None:
                self.terrain_dragged.emit(hit[0])
            return
        if (
            self._scene_backend is not None
            and not self._scene_backend.capabilities.supports_procedural_generation
            and self._scene_backend.capabilities.supports_entity_kv_edit
        ):
            if self._edit_tool in (EditorTool.SELECT, EditorTool.DELETE):
                self._vmf_hover_xyz = None
                self.set_tool_overlay_mesh(None)
                hit_oid = self._pick_vmf_object(pos)
                self.setCursor(
                    Qt.CursorShape.PointingHandCursor if hit_oid is not None else Qt.CursorShape.ArrowCursor
                )
            elif self._edit_tool in (
                EditorTool.SCULPT,
                EditorTool.WALKABILITY_ZONE,
                EditorTool.BUILD_PLOT,
                EditorTool.BE_BASE,
                EditorTool.NF_BASE,
                EditorTool.RESOURCE,
            ):
                self._vmf_hover_xyz = self._pick_vmf_surface(pos)
                self._update_vmf_brush_overlay()
                self.setCursor(Qt.CursorShape.CrossCursor)
            elif self._edit_tool is EditorTool.PROP:
                self._vmf_hover_xyz = None
                self.set_tool_overlay_mesh(None)
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self._vmf_hover_xyz = None
                self.set_tool_overlay_mesh(None)
                self.setCursor(Qt.CursorShape.ArrowCursor)
            return
        selects = self._edit_tool in (EditorTool.SELECT, EditorTool.DELETE)
        hit, prop = self._pick_pointer(pos, pick_props=selects)
        struct_id = self._pick_structure_3d(pos, hit) if (selects and prop is None) else None
        world = hit[0] if hit is not None else None
        selection = self._pointer_selection(world, prop, struct_id) if selects else None
        if prop is not None:
            world = Point2D(prop.x, prop.y)
        elif world is None and struct_id is not None and struct_id in self._structures_by_id:
            st_obj = self._structures_by_id[struct_id]
            world = Point2D(st_obj.x, st_obj.y)
        self.terrain_hovered.emit(world, selection)
        self.hovered.emit(probe_terrain_at(self._terrain_result, world.x, world.y) if world is not None else None)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.button() == Qt.MouseButton.LeftButton and self._vmf_block_box_start_xyz is not None:
            p0 = self._vmf_block_box_start_xyz
            p1 = self._vmf_block_box_curr_xyz or p0
            self._vmf_block_box_start_xyz = None
            self._vmf_block_box_curr_xyz = None
            self._last_pos = None
            _wmode, wrad, full_h = self._vmf_walkability_params()
            if abs(p1[0] - p0[0]) < 16.0 and abs(p1[1] - p0[1]) < 16.0:
                x0, y0, x1, y1 = p0[0] - wrad, p0[1] - wrad, p0[0] + wrad, p0[1] + wrad
            else:
                x0, y0, x1, y1 = p0[0], p0[1], p1[0], p1[1]
            self._update_vmf_brush_overlay()
            self.vmf_block_zone_box_requested.emit(float(x0), float(y0), float(x1), float(y1), float(p0[2]), bool(full_h))
            return
        if event.button() == Qt.MouseButton.LeftButton and self._vmf_sculpt_active:
            self._vmf_sculpt_active = False
            self._vmf_sculpt_last_xy = None
            self._vmf_sculpt_target_z = None
            self._last_pos = None
            self.vmf_sculpt_committed.emit()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._vmf_drag_object_id is not None:
            oid = self._vmf_drag_object_id
            last_xyz = self._vmf_drag_last_xyz
            self._vmf_drag_object_id = None
            self._vmf_drag_last_xyz = None
            self._last_pos = None
            if last_xyz is not None:
                self.vmf_object_moved.emit(oid, last_xyz[0], last_xyz[1], last_xyz[2], True)
            return
        if event.button() == Qt.MouseButton.LeftButton and self._claiming_left_drag:
            self._claiming_left_drag = False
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
        steps = event.angleDelta().y() / 120.0
        if steps == 0:
            return
        if self._playtest_active:
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                parent._handle_playtest_wheel(steps)
            return
        self.camera.zoom(steps)
        self.camera_changed.emit()
        self.update()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        key = event.key()
        if key == Qt.Key.Key_F5:
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                want = (
                    PlaytestMode.TANK
                    if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                    else (PlaytestMode.EDITOR if self._playtest_active else PlaytestMode.WALK)
                )
                parent.set_playtest_mode(want)
                event.accept()
                return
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
            self._keys_down.add(action)
            if (self._keys_down - {"boost"}) and not self._fly_timer.isActive():
                self._last_fly_time = time.monotonic()
                interval_ms = max(4, int(round(1000.0 / self._monitor_refresh_hz())))
                self._fly_timer.setInterval(interval_ms)
                self._fly_timer.start()
            event.accept()
            return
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
                if len(parent._prop_zone_points) >= 3:
                    parent.finish_active_prop_zone_3d()
                elif parent._route_drawing and len(parent._route_points) >= 2:
                    parent.finish_active_route_3d()
            return
        if key == Qt.Key.Key_Backspace:
            parent = self.parentWidget()
            if isinstance(parent, TerrainViewport3D):
                parent._pop_route_point()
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
        self._keys_down.clear()
        self._fly_timer.stop()
        if self._vmf_sculpt_active:
            self._vmf_sculpt_active = False
            self._vmf_sculpt_last_xy = None
            self._vmf_sculpt_target_z = None
            self._last_pos = None
            self.vmf_sculpt_cancelled.emit()
        parent = self.parentWidget()
        if isinstance(parent, TerrainViewport3D):
            parent._playtest.clear_keys()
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
        # Frame-rate independent speed (calibrated to feel identical on 60 Hz, 144 Hz, 240 Hz monitors).
        speed_per_sec = max(4200.0, self.camera.distance_hu * 0.90)
        if "boost" in self._keys_down:
            speed_per_sec *= 2.8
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
    message = Signal(str)
    context_changed = Signal()
    layout_edited = Signal()
    vmf_object_selected = Signal(object)
    vmf_object_moved = Signal(str, float, float, float, bool)
    vmf_place_requested = Signal(float, float, float)
    vmf_route_finished = Signal(object)  # tuple[tuple[float, float], ...]
    vmf_object_delete_requested = Signal(str)
    vmf_sculpt_dab = Signal(str, float, float, float, float, object)
    vmf_sculpt_committed = Signal()
    vmf_sculpt_cancelled = Signal()
    vmf_base_requested = Signal(str, float, float, float)
    vmf_resource_requested = Signal(float, float, float)
    vmf_build_plot_requested = Signal(float, float, float, float)
    vmf_clear_sculpts_requested = Signal()
    vmf_block_zone_box_requested = Signal(float, float, float, float, object, bool)
    vmf_block_zone_erase_requested = Signal(float, float, float, object)
    vmf_clear_block_zones_requested = Signal()

    _PROP_RADIUS = {kind.kind_id: kind.footprint_radius_hu for kind in PROP_KINDS}

    _SYMMETRY_CYCLE = (
        (SymmetryMode.OFF, "Sym: Off"),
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

        self.current_tool = EditorTool.SELECT
        self.symmetry_mode = self.controller.state.symmetry_mode
        self.snap_grid_hu = 0.0
        self.selection: Selection | None = None
        self._hover_world: Point2D | None = None
        self._hover_selection: Selection | None = None
        self._embedded_palette_visible = True
        self._external_banner_active = False

        # Active 3D editing gestures
        self._sculpt_points: list[Point2D] | None = None
        self._sculpt_target_h: float | None = None
        self._sculpt_working_values: np.ndarray | None = None
        self._sculpt_applied_count: int = 0
        self._sculpt_last_preview_ts: float = 0.0
        self._sculpt_preview_timer = QTimer(self)
        self._sculpt_preview_timer.setSingleShot(True)
        self._sculpt_preview_timer.setInterval(16)
        self._sculpt_preview_timer.timeout.connect(self._flush_live_sculpt_preview_3d)
        self._paint_points: list[Point2D] | None = None
        self._live_paint_splat: np.ndarray | None = None
        self._playtest_idle_ticks: int = 0
        self._prop_spray_points: list[Point2D] | None = None
        self._prop_erase_points: list[Point2D] | None = None
        self._prop_zone_points: list[Point2D] = []
        self._multi_selection: list[Selection] = []
        self._walkability_brush_points: list[Point2D] | None = None
        self._walkability_brush_blocked: bool = True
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

        # Single docked 36px viewport header bar (replaces multi-row floating pills over the 3D scene)
        self.header_bar = QFrame(self)
        self.header_bar.setObjectName("viewportHeader")
        self.header_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.header_bar.setFixedHeight(36)
        hdr_layout = QHBoxLayout(self.header_bar)
        hdr_layout.setContentsMargins(8, 0, 8, 0)
        hdr_layout.setSpacing(6)
        layout.addWidget(self.header_bar, 0)

        self.canvas = _GLCanvas3D(self)
        self.canvas._object_at_world = self._object_at_world
        layout.addWidget(self.canvas, 1)

        # Floating tool palette (only visible when embedded without the docked MainWindow rail)
        self.tool_palette = MapToolPalette(self)
        self.tool_palette.tool_selected.connect(self.set_tool)

        # Docked view switch (synced with 2D MapEditor)
        self.view_switch = MapViewSwitch(self.header_bar, docked=True)
        self.view_switch.view_selected.connect(self.view_selected)
        self.view_switch.fit_requested.connect(self.reset_overview)
        hdr_layout.addWidget(self.view_switch, 0)

        # Docked Camera dropdown popover (Overview / BE / NF / Ground + Height Scale)
        self.camera_bar = QFrame(self.header_bar)
        self.camera_bar.setObjectName("mapOverlay")
        self.camera_bar.setProperty("docked", True)
        self.camera_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        cam_layout = QHBoxLayout(self.camera_bar)
        cam_layout.setContentsMargins(0, 0, 0, 0)
        cam_layout.setSpacing(5)

        self.camera_menu = QMenu(self.camera_bar)
        add_popover_section(self.camera_menu, "CAMERA VIEWPOINTS", first=True)
        act_overview = self.camera_menu.addAction("Overview (Whole Map)    F")
        act_overview.triggered.connect(lambda: (self.reset_overview(), self._set_camera_label("Overview")))
        act_be = self.camera_menu.addAction(ui_icon("dot_be", 12), "Brenodi Empire Base")
        act_be.triggered.connect(lambda: (self.focus_base("BE"), self._set_camera_label("BE Base")))
        act_nf = self.camera_menu.addAction(ui_icon("dot_nf", 12), "Northern Faction Base")
        act_nf.triggered.connect(lambda: (self.focus_base("NF"), self._set_camera_label("NF Base")))
        act_ground = self.camera_menu.addAction("Ground Level (Eye Height)    G")
        act_ground.triggered.connect(lambda: (self.canvas.snap_to_ground(), self._set_camera_label("Ground")))

        add_popover_section(self.camera_menu, "ELEVATION SCALE")
        z_holder = QWidget(self.camera_menu)
        z_box = QHBoxLayout(z_holder)
        z_box.setContentsMargins(6, 3, 6, 4)
        self.z_scale_button = QToolButton(z_holder)
        self.z_scale_button.setObjectName("mapLayerButton")
        self.z_scale_button.setText("Height 1×")
        self.z_scale_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.z_scale_button.setToolTip(
            "Vertical height exaggeration (1× = exact Source scale). Click to cycle 1× / 1.5× / 2×."
        )
        self.z_scale_button.clicked.connect(self._cycle_z_scale)
        z_box.addWidget(self.z_scale_button)
        z_act = QWidgetAction(self.camera_menu)
        z_act.setDefaultWidget(z_holder)
        self.camera_menu.addAction(z_act)

        self.camera_menu_button = QToolButton(self.camera_bar)
        self.camera_menu_button.setObjectName("mapLayerButton")
        self.camera_menu_button.setIcon(ui_icon("camera", 14))
        self.camera_menu_button.setIconSize(QSize(14, 14))
        self.camera_menu_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.camera_menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.camera_menu_button.setMenu(self.camera_menu)
        self.camera_menu_button.setText(" Overview ▾")
        self.camera_menu_button.setToolTip("Jump to map viewpoints or adjust vertical elevation scale.")
        cam_layout.addWidget(self.camera_menu_button)
        hdr_layout.addWidget(self.camera_bar, 0)

        # Docked Play-in-Editor switcher (Editor | Walk | Tank)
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

        # Right side of header: In-Game + Overlays popover + Symmetry + Snap
        self.controls_bar = QFrame(self.header_bar)
        self.controls_bar.setObjectName("mapOverlay")
        self.controls_bar.setProperty("docked", True)
        self.controls_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar = QHBoxLayout(self.controls_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(4)

        self.in_game_button = QToolButton(self.controls_bar)
        self.in_game_button.setObjectName("mapLayerButton")
        self.in_game_button.setCheckable(True)
        self.in_game_button.setText("In-Game")
        self.in_game_button.setToolTip(
            "Clean Empires in-game preview: hides editor ribbons/markers/overlays, locks 1× scale, and uses authentic Source fog & FOV."
        )
        self.in_game_button.toggled.connect(self.set_in_game_mode)
        bar.addWidget(self.in_game_button)
        self._saved_editor_state: dict[str, object] | None = None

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
            ("walkability", "Walkability Zones", "Playable vs blocked plateaus", "Blend walkability zones onto 3D terrain.", False),
            ("contours", "Contour Lines", "Elevation steps (256 / 1024 HU)", "Blend contour lines onto 3D terrain.", False),
            ("wireframe", "Wireframe Mesh", "Displacement & triangle grid", "Overlay wireframe mesh and tile boundaries on 3D terrain.", init_wireframe),
        ):
            btn = add_popover_toggle_row(self.overlays_menu, title=title, subtitle=sub, tooltip=tip, checked=checked)
            btn.toggled.connect(self._on_toggle_changed)
            self.toggle_buttons[key] = btn

        self.overlays_button = QToolButton(self.controls_bar)
        self.overlays_button.setObjectName("mapLayerButton")
        self.overlays_button.setIcon(ui_icon("layers", 14))
        self.overlays_button.setIconSize(QSize(14, 14))
        self.overlays_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.overlays_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.overlays_button.setMenu(self.overlays_menu)
        self.overlays_button.setToolTip("Show or hide 3D scene layers and terrain analysis overlays.")
        bar.addWidget(self.overlays_button)

        self.symmetry_button = QToolButton(self.controls_bar)
        self.symmetry_button.setObjectName("mapLayerButton")
        self.symmetry_button.setCheckable(True)
        self.symmetry_button.setText("Sym: Off")
        self.symmetry_button.setToolTip("Cycle symmetry mode (Off → 180° → Mirror X → Mirror Y).")
        self.symmetry_button.clicked.connect(self._cycle_symmetry)
        bar.addWidget(self.symmetry_button)

        self.fix_symmetry_button = FixSymmetryMenuButton(self.controls_bar)
        self.fix_symmetry_button.fix_requested.connect(self.fix_symmetry_requested.emit)
        bar.addWidget(self.fix_symmetry_button)

        self.snap_button = QToolButton(self.controls_bar)
        self.snap_button.setObjectName("mapLayerButton")
        self.snap_button.setCheckable(True)
        self.snap_button.setText("Snap: Off")
        self.snap_button.setToolTip("Grid snap when placing or moving props, resources, bases & plots.")
        self.snap_button.clicked.connect(self._cycle_snap)
        bar.addWidget(self.snap_button)
        hdr_layout.addWidget(self.controls_bar, 0)
        self._update_overlays_badge()

        # Contextual tool options bar (Sculpt / Build Plot / Prop)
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
        sel_bar.junction_radius_committed.connect(self._on_junction_radius_committed_3d)
        sel_bar.junction_radius_reset_requested.connect(self._on_junction_radius_reset_3d)
        sel_bar.junction_variation_committed.connect(self._on_junction_variation_committed_3d)
        sel_bar.junction_tuning_committed.connect(self._on_junction_tuning_committed_3d)
        sel_bar.resource_height_committed.connect(self._on_resource_height_committed_3d)
        sel_bar.resource_value_committed.connect(self._on_resource_value_committed_3d)
        sel_bar.base_height_committed.connect(self._on_base_height_committed_3d)
        sel_bar.build_plot_radius_committed.connect(self._on_build_plot_radius_committed_3d)
        sel_bar.build_plot_faction_committed.connect(self._on_build_plot_faction_committed_3d)
        sel_bar.prop_zone_kind_committed.connect(self._on_prop_zone_kind_committed_3d)
        sel_bar.prop_zone_density_committed.connect(self._on_prop_zone_density_committed_3d)
        sel_bar.prop_zone_mix_committed.connect(self._on_prop_zone_mix_committed_3d)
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
        self.canvas.empty_clicked.connect(lambda: self._set_selection_3d(None))
        self.canvas.terrain_pressed.connect(self._on_terrain_pressed)
        self.canvas.terrain_dragged.connect(self._on_terrain_dragged)
        self.canvas.terrain_released.connect(self._on_terrain_released)
        self.canvas.vmf_object_selected.connect(self.vmf_object_selected.emit)
        self.canvas.vmf_object_moved.connect(self.vmf_object_moved.emit)
        self.canvas.vmf_place_requested.connect(self.vmf_place_requested.emit)
        self.canvas.vmf_object_delete_requested.connect(self.vmf_object_delete_requested.emit)
        self.canvas.vmf_sculpt_dab.connect(self.vmf_sculpt_dab.emit)
        self.canvas.vmf_sculpt_committed.connect(self.vmf_sculpt_committed.emit)
        self.canvas.vmf_sculpt_cancelled.connect(self.vmf_sculpt_cancelled.emit)
        self.canvas.vmf_base_requested.connect(self.vmf_base_requested.emit)
        self.canvas.vmf_resource_requested.connect(self.vmf_resource_requested.emit)
        self.canvas.vmf_build_plot_requested.connect(self.vmf_build_plot_requested.emit)
        self.canvas.vmf_block_zone_box_requested.connect(self.vmf_block_zone_box_requested.emit)
        self.canvas.vmf_block_zone_erase_requested.connect(self.vmf_block_zone_erase_requested.emit)
        delete_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self)
        delete_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        delete_shortcut.activated.connect(self._delete_selected_3d)
        delete_x_shortcut = QShortcut(QKeySequence(Qt.Key.Key_X), self.canvas)
        delete_x_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        delete_x_shortcut.activated.connect(
            lambda: self._delete_selected_3d()
            if (self.current_tool is EditorTool.SELECT and not self._playtest.active)
            else None
        )
        self._focus_shortcut = QShortcut(QKeySequence("F"), self)
        self._focus_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self._focus_shortcut.activated.connect(self._on_focus_or_overview_shortcut_3d)
        playtest_shortcut = QShortcut(QKeySequence(Qt.Key.Key_F5), self)
        playtest_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        playtest_shortcut.activated.connect(
            lambda: self.set_playtest_mode(
                PlaytestMode.EDITOR if self._playtest.active else PlaytestMode.WALK
            )
        )
        drive_shortcut = QShortcut(QKeySequence("Shift+F5"), self)
        drive_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        drive_shortcut.activated.connect(
            lambda: self.set_playtest_mode(
                PlaytestMode.EDITOR
                if (self._playtest.active and self._playtest.mode is PlaytestMode.TANK)
                else PlaytestMode.TANK
            )
        )

        self._show_tool_hint()
        self.set_symmetry_mode(self.symmetry_mode, emit=False)

    @property
    def camera(self) -> OrbitFlyCamera:
        return self.canvas.camera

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
    def set_tool(self, tool: EditorTool, *, emit: bool = True) -> None:
        if self.current_tool is tool:
            return
        self._cancel_active_gesture()
        self.current_tool = tool
        self.tool_palette.set_current(tool)
        self._sync_prop_options()
        self.canvas.set_edit_tool(tool)
        if tool is EditorTool.WALKABILITY_ZONE and not self._overlay_flags.walkability:
            new_flags = replace(self._overlay_flags, walkability=True)
            self.set_overlay_flags(new_flags)
            self.overlays_changed.emit(new_flags)
        self._position_floating()
        self._show_tool_hint()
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
        self.snap_grid_hu = float(grid_hu)
        self.snap_button.blockSignals(True)
        self.snap_button.setText("Snap: Off" if self.snap_grid_hu <= 0.0 else f"Snap: {self.snap_grid_hu:.0f}")
        self.snap_button.setChecked(self.snap_grid_hu > 0.0)
        self.snap_button.blockSignals(False)
        self.controls_bar.adjustSize()
        self._sync_prop_options()
        self._position_floating()
        self._refresh_tool_overlay()
        if emit:
            self.snap_changed.emit(self.snap_grid_hu)

    def _cycle_snap(self) -> None:
        idx = next((i for i, v in enumerate(SNAP_STEPS_HU) if abs(v - self.snap_grid_hu) < 0.5), 0)
        nxt = SNAP_STEPS_HU[(idx + 1) % len(SNAP_STEPS_HU)]
        self.set_snap_grid_hu(nxt, emit=True)

    def _snap_world(self, point: Point2D) -> Point2D:
        return self._limit_world(snap_point(point, self.snap_grid_hu))

    def _nudge_brush(self, delta: int) -> None:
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

    def _on_junction_radius_committed_3d(self, radius: float) -> None:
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
        self._sync_prop_options()

    def _on_junction_radius_reset_3d(self) -> None:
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

    def _on_build_plot_radius_committed_3d(self, radius_hu: float) -> None:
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
            self._emit_status(f"Set {plot.plot_id} radius to {radius_hu:.0f} HU. Ctrl+Z undoes.")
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

    def _duplicate_selected_3d(self) -> None:
        if self._is_vmf_backend_3d():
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
        if any(s.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.STRUCTURE) for s in created):
            self.layout_edited.emit()
        self._emit_status(
            f"Duplicated {len(created)} object{'s' if len(created) != 1 else ''} in 3D. Ctrl+Z undoes."
        )

    def _mirror_selected_3d(self) -> None:
        if self._is_vmf_backend_3d():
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
        if any(s.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.STRUCTURE) for s in sels):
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
        if self._try(self.controller.clear_texture_paint_strokes):
            self._emit_status("All manual texture paint strokes cleared. Ctrl+Z undoes.")

    def _on_prop_tool_mode_changed_3d(self) -> None:
        self._prop_zone_points.clear()
        self._prop_spray_points = None
        self._prop_erase_points = None
        self._sync_prop_options()
        self._position_floating()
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
        self._refresh_tool_overlay()
        self.context_changed.emit()

    def _delete_selection_with_confirmation_3d(self, sel: Selection) -> bool:
        sym = self.symmetry_mode
        attached = self.controller.attached_routes_for_selection(sel, symmetry_mode=sym)
        cascade = False
        if attached:
            from PySide6.QtWidgets import QMessageBox

            kind_label = "resource" if sel.kind is SelectionKind.RESOURCE else "junction"
            count = len(attached)
            plural = "s" if count != 1 else ""
            sym_note = " (including symmetric counterpart)" if sym is not SymmetryMode.OFF else ""
            answer = QMessageBox.question(
                self,
                f"Delete {kind_label} with attached routes?",
                f"{sel.object_id}{sym_note} has {count} attached route{plural}.\n"
                f"Delete the {kind_label} together with its attached route{plural}?\n\n"
                "(You can undo this with Ctrl+Z.)",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                self._emit_status("Deletion cancelled.")
                return False
            cascade = True
        if not self._try(
            lambda: self.controller.delete_selection(sel, cascade_routes=cascade, symmetry_mode=sym)
        ):
            return False
        if cascade:
            count = len(attached)
            plural = "s" if count != 1 else ""
            self._emit_status(f"Deleted {sel.object_id} and {count} attached route{plural} in 3D. Ctrl+Z undoes.")
        else:
            label = "prop" if sel.kind is SelectionKind.PROP else sel.object_id
            self._emit_status(f"Deleted {label} in 3D. Ctrl+Z undoes.")
        return True

    def _delete_selected_3d(self) -> None:
        if (
            self.canvas._scene_backend is not None
            and not self.canvas._scene_backend.capabilities.supports_procedural_generation
            and self.canvas._selected_scene_object_id is not None
        ):
            self.vmf_object_delete_requested.emit(self.canvas._selected_scene_object_id)
            return
        if len(self._multi_selection) > 1:
            group = tuple(s for s in self._multi_selection if s.kind is not SelectionKind.BASE)
            if not group:
                return
            sym = self.symmetry_mode
            if self._try(lambda: self.controller.delete_selections(group, cascade_routes=True, symmetry_mode=sym)):
                self._set_selection_3d(None)
                if any(s.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.STRUCTURE) for s in group):
                    self.layout_edited.emit()
                self._emit_status(f"Deleted {len(group)} selected objects in 3D. Ctrl+Z undoes.")
            return
        if self.selection is None:
            return
        sel = self.selection
        if self._delete_selection_with_confirmation_3d(sel):
            self._set_selection_3d(None)
            if sel.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.STRUCTURE):
                self.layout_edited.emit()

    def _set_selection_3d(self, sel: Selection | None, *, preserve_multi: bool = False) -> None:
        if not preserve_multi:
            self._multi_selection = [sel] if sel is not None else []
        self.selection = sel
        sel_struct_ids = frozenset(
            s.object_id
            for s in (self._multi_selection if self._multi_selection else ([sel] if sel is not None else []))
            if s.kind is SelectionKind.STRUCTURE
        )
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
            controller=self.controller,
            selections=active_sels,
            symmetry_mode=self.symmetry_mode,
            vmf_backend=self.canvas._scene_backend if is_vmf else None,
            vmf_selected_object_id=self.canvas._selected_scene_object_id if is_vmf else None,
        )

    def has_active_gesture(self) -> bool:
        return (
            self._route_drawing
            or self.canvas._vmf_sculpt_active
            or bool(self._route_points)
            or bool(self._prop_zone_points)
            or any(
                x is not None
                for x in (
                    self._sculpt_points,
                    self._paint_points,
                    self._prop_spray_points,
                    self._prop_erase_points,
                    self._walkability_brush_points,
                    self.canvas._vmf_block_box_start_xyz,
                    self._drag_selection,
                    self._route_start,
                    self._bend_3d,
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
        """Return ``(tool, rich_action_html, gesture_active)`` for the live ActiveToolBanner."""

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
            mode = self.tool_options_bar.walkability_brush_mode
            r = self.tool_options_bar.walkability_radius_hu
            if mode == "block":
                return (
                    tool,
                    f"<b>Left-drag</b> to <b>paint flat clip block zones</b> (no terrain lift · size {r:.0f}) · <b>[ / ]</b> size · {cam_hint}",
                    bool(self._walkability_brush_points),
                )
            if mode == "unblock":
                return (
                    tool,
                    f"<b>Left-drag</b> to <b>erase / open</b> any blocked zone freely (size {r:.0f}) · <b>[ / ]</b> size · {cam_hint}",
                    bool(self._walkability_brush_points),
                )
            return (
                tool,
                f"<b>Click a coloured zone</b> to toggle Walkable ↔ Blocked · Use <b>Block + / Unblock -</b> to paint freely · {cam_hint}",
                False,
            )
        if tool is EditorTool.SCULPT:
            kind = self.tool_options_bar.sculpt_kind
            if kind is SculptKind.RAMP:
                if self._sculpt_points and len(self._sculpt_points) >= 2 and self._terrain is not None:
                    metrics = measure_ramp_metrics_on_field(
                        self._terrain.heightfield, self._sculpt_points[0], self._sculpt_points[-1]
                    )
                    return (tool, f"<b>3D Ramp A→B:</b> {ramp_grade_label(metrics)} · Release to grade · <b>Esc</b> cancel", True)
                r = self.tool_options_bar.sculpt_radius_hu
                return (tool, f"<b>Click A and drag to B</b> to grade a tank-drivable ramp (width {r * 2:.0f}) · Green ≤20°, Yellow 20–28°, Red &gt;28° · {cam_hint}", gesture)
            mode_verb = {
                SculptKind.RAISE: "raise",
                SculptKind.LOWER: "lower",
                SculptKind.FLATTEN: "flatten",
                SculptKind.SMOOTH: "smooth",
                SculptKind.PLATEAU: "build a flat plateau on",
                SculptKind.ROUGHEN: "add micro-relief to",
                SculptKind.CLIFF: "carve a cliff escarpment along",
            }.get(kind, "sculpt")
            r = self.tool_options_bar.sculpt_radius_hu
            return (tool, f"<b>Left-drag</b> to <b>{mode_verb}</b> terrain (size {r:.0f}) · <b>[ / ]</b> size · {cam_hint}", gesture)
        if tool is EditorTool.TEXTURE_PAINT:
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
        self,
        backend: SceneBackend | None,
        inspection_layers: frozenset[str] = frozenset(),
        *,
        reset_camera: bool = True,
        selected_object_id: str | None = None,
        preview_package=None,
    ) -> None:
        is_vmf = backend is not None and not backend.capabilities.supports_procedural_generation
        self.tool_options_bar.set_vmf_mode(is_vmf)
        self.fix_symmetry_button.setVisible(not is_vmf)
        if is_vmf:
            ov = getattr(backend, "overlay", None)
            self.tool_options_bar.clear_sculpts_button.setEnabled(bool(ov and ov.displacement_deltas))
            self.tool_options_bar.clear_walkability_button.setEnabled(bool(ov and ov.block_volumes()))
        self.view_switch.set_view(VIEW_3D, backend is not None or self._terrain is not None)
        self.canvas.set_scene_backend(
            backend,
            inspection_layers,
            reset_camera=reset_camera,
            selected_object_id=selected_object_id,
            preview_package=preview_package,
        )
        self._sync_prop_options()
        if self._playtest.active:
            self._playtest_world = self._build_playtest_world()
            if self._playtest_world is None:
                self.set_playtest_mode(PlaytestMode.EDITOR)
        self._position_floating()

    def set_scene(self, state: ProjectState, terrain: TerrainResult | None, overlay_flags: MapOverlayFlags) -> None:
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
            bool(state.terrain_settings.walkability_overrides or state.terrain_settings.walkability_brush_strokes)
        )
        reset_cam = terrain is not None and self._camera_initialized_for is None
        if reset_cam:
            self._camera_initialized_for = terrain
            self._multi_selection.clear()
        else:
            valid_prop_ids = {p.prop_id for p in self.controller.props_for_edit()}
            valid_struct_ids = {s.structure_id for s in state.structures}
            valid_zone_ids = {z.zone_id for z in state.prop_zones}
            valid_res_ids = {r.resource_id for r in state.resources}
            valid_plot_ids = {p.plot_id for p in state.build_plots}
            valid_junc_ids = {j.junction_id for j in state.junctions}
            valid_route_ids = {r.route_id for r in state.routes}

            def _sel_exists(s: Selection) -> bool:
                if s.kind is SelectionKind.PROP:
                    return s.object_id in valid_prop_ids
                if s.kind is SelectionKind.STRUCTURE:
                    return s.object_id in valid_struct_ids
                if s.kind is SelectionKind.PROP_ZONE:
                    return s.object_id in valid_zone_ids
                if s.kind is SelectionKind.RESOURCE:
                    return s.object_id in valid_res_ids
                if s.kind is SelectionKind.BUILD_PLOT:
                    return s.object_id in valid_plot_ids
                if s.kind is SelectionKind.JUNCTION:
                    return s.object_id in valid_junc_ids
                if s.kind is SelectionKind.ROUTE:
                    return s.object_id in valid_route_ids
                return True

            self._multi_selection = [s for s in self._multi_selection if _sel_exists(s)]
            if self.selection is not None and not _sel_exists(self.selection):
                self.selection = self._multi_selection[-1] if self._multi_selection else None
        if hasattr(self.tool_options_bar, "set_terrain_style"):
            self.tool_options_bar.set_terrain_style(state.terrain_settings.style, state.textures)
        app_rgb = self._appearance_rgb if self._appearance_source is terrain else None
        self.canvas.set_scene(state, terrain, app_rgb, overlay_flags, self.controller.props_for_edit(), reset_camera=reset_cam)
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
        self.canvas.update_props_only(state, terrain, self.controller.props_for_edit())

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
        self.canvas.set_overlay_flags(flags)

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
        rhit = self._route_hit_at_world(pt)
        if rhit is not None:
            return Selection.route(rhit[0].route_id)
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

    def _build_sculpt_strokes(self, points: list[Point2D], target_h: float | None) -> tuple[SculptStroke, ...]:
        return build_sculpt_strokes_symmetric(
            self.tool_options_bar.sculpt_kind,
            points,
            self.tool_options_bar.sculpt_radius_hu,
            self.tool_options_bar.sculpt_strength,
            target_h,
            self.symmetry_mode,
            falloff=self.tool_options_bar.sculpt_falloff,
        )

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
            snapped = self._snap_world(world)
            if self._try(lambda: self.controller.set_base(Faction.BE, snapped.x, snapped.y)):
                self._emit_status("Moved BE base in 3D.")
                self.layout_edited.emit()
            return
        if tool is EditorTool.NF_BASE:
            snapped = self._snap_world(world)
            if self._try(lambda: self.controller.set_base(Faction.NF, snapped.x, snapped.y)):
                self._emit_status("Moved NF base in 3D.")
                self.layout_edited.emit()
            return
        if tool is EditorTool.RESOURCE:
            snapped = self._snap_world(world)
            mirror = symmetric_point(snapped, self.symmetry_mode)
            if mirror is not None:
                mirror = self._snap_world(mirror)
            res = self._try_result(lambda: self.controller.add_resource(snapped.x, snapped.y, mirror=mirror))
            if res is not None:
                self._emit_status(f"Placed {res.resource_id} in 3D. Ctrl+Z undoes.")
                self.layout_edited.emit()
            return
        if tool is EditorTool.BUILD_PLOT:
            self._place_build_plot_3d(self._snap_world(world))
            return
        if tool is EditorTool.PROP:
            self._press_prop_tool_3d(world)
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
                if sel.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.STRUCTURE):
                    self.layout_edited.emit()

    def _drag_destination(self, world: Point2D) -> Point2D:
        origin, start = self._drag_origin_world, self._drag_start_world
        if origin is None or start is None or self._drag_selection is None:
            return world
        if world == start:
            return origin
        if self._drag_selection.kind is SelectionKind.PROP:
            return self._snap_world(Point2D(origin.x + world.x - start.x, origin.y + world.y - start.y))
        return self._snap_world(world)

    def _on_terrain_dragged(self, pt: Point2D) -> None:
        world = self._limit_world(pt)
        self._hover_world = world
        if self._sculpt_points is not None:
            if self.tool_options_bar.sculpt_kind is SculptKind.RAMP:
                if len(self._sculpt_points) == 1:
                    self._sculpt_points.append(world)
                else:
                    self._sculpt_points[1] = world
                self._apply_live_sculpt_preview_3d()
                self.context_changed.emit()
                return
            last = self._sculpt_points[-1]
            min_step = max(40.0, self.tool_options_bar.sculpt_radius_hu * 0.14)
            if math.hypot(world.x - last.x, world.y - last.y) >= min_step:
                self._sculpt_points.append(world)
                self._apply_live_sculpt_preview_3d()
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
        if self._walkability_brush_points is not None:
            last = self._walkability_brush_points[-1]
            min_step = max(40.0, self.tool_options_bar.walkability_radius_hu * 0.14)
            if math.hypot(world.x - last.x, world.y - last.y) >= min_step:
                self._walkability_brush_points.append(world)
                self._refresh_tool_overlay()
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
        if self._sculpt_points is not None:
            self._sculpt_preview_timer.stop()
            points = self._sculpt_points
            target_h = self._sculpt_target_h
            self._sculpt_points = None
            self._sculpt_target_h = None
            self._sculpt_working_values = None
            self._sculpt_applied_count = 0
            self.canvas._shadow_map.mark_dirty()
            if self.tool_options_bar.sculpt_kind in (SculptKind.RAMP, SculptKind.CLIFF) and len(points) < 2:
                self._emit_status("Drag along the desired line to shape a ramp or cliff.")
                self._refresh_tool_overlay()
                return
            strokes = self._build_sculpt_strokes(points, target_h)
            if self._try(lambda: self.controller.apply_sculpt_strokes(strokes)):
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
        if self._walkability_brush_points is not None:
            pts = self._walkability_brush_points
            blocked = self._walkability_brush_blocked
            self._walkability_brush_points = None
            radius = self.tool_options_bar.walkability_radius_hu
            primary = WalkabilityBrushStroke(blocked=blocked, points=tuple(pts), radius_hu=radius)
            if self.symmetry_mode is SymmetryMode.OFF:
                strokes = (primary,)
            else:
                mirrored = tuple(symmetric_point(p, self.symmetry_mode) or p for p in pts)
                strokes = (primary, WalkabilityBrushStroke(blocked=blocked, points=mirrored, radius_hu=radius))
            if self._try(lambda: self.controller.add_walkability_brush_strokes(strokes)):
                verb = "Blocked zone painted" if blocked else "Blocked zone cleared"
                count = len(self.controller.draft_state.terrain_settings.walkability_brush_strokes)
                self._emit_status(f"3D {verb} ({count} brush edit{'s' if count != 1 else ''}). Ctrl+Z undoes.")
                self.layout_edited.emit()
            self._refresh_tool_overlay()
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
                if self._try(
                    lambda: self.controller.move_selections(
                        group, dx, dy, symmetry_mode=self.symmetry_mode
                    )
                ):
                    label = f"{len(group)} objects" if len(group) > 1 else ("prop" if sel.kind is SelectionKind.PROP else sel.object_id)
                    self._emit_status(f"Moved {label} in 3D. Ctrl+Z undoes.")
                    if any(s.kind not in (SelectionKind.PROP, SelectionKind.PROP_ZONE, SelectionKind.STRUCTURE) for s in group):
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
        if self._terrain is None:
            self._emit_status("Generate terrain first before sculpting.")
            return
        target_h: float | None = None
        if self.tool_options_bar.sculpt_kind is SculptKind.FLATTEN:
            probe = probe_terrain_at(self._terrain, world.x, world.y)
            target_h = probe.z_hu if probe is not None else 0.0
        elif self.tool_options_bar.sculpt_kind is SculptKind.PLATEAU:
            probe = probe_terrain_at(self._terrain, world.x, world.y)
            ground_z = probe.z_hu if probe is not None else 0.0
            target_h = plateau_target_height_hu(
                ground_z,
                self.tool_options_bar.sculpt_strength,
                water_level_hu=self._terrain.water_level_hu,
            )
        self._sculpt_points = [world]
        self._sculpt_target_h = target_h
        self._sculpt_working_values = self._terrain.heightfield.values.copy()
        self._sculpt_applied_count = 0
        self._sculpt_last_preview_ts = 0.0
        if self.tool_options_bar.sculpt_kind not in (SculptKind.RAMP, SculptKind.CLIFF):
            self._apply_live_sculpt_preview_3d()

    def _apply_live_sculpt_preview_3d(self) -> None:
        if self._terrain is None or not self._sculpt_points:
            return
        now = time.monotonic()
        if self._sculpt_last_preview_ts > 0.0 and (now - self._sculpt_last_preview_ts) < 0.015:
            if not self._sculpt_preview_timer.isActive():
                self._sculpt_preview_timer.start(16)
            return
        self._flush_live_sculpt_preview_3d()

    def _flush_live_sculpt_preview_3d(self) -> None:
        if self._terrain is None or not self._sculpt_points:
            return
        self._sculpt_last_preview_ts = time.monotonic()
        hf = self._terrain.heightfield
        kind = self.tool_options_bar.sculpt_kind
        incremental = (
            kind not in (SculptKind.RAMP,)
            and getattr(kind, "value", None) != "CLIFF"
            and self._sculpt_working_values is not None
        )
        if incremental:
            new_pts = self._sculpt_points[self._sculpt_applied_count:]
            if new_pts:
                strokes = self._build_sculpt_strokes(new_pts, self._sculpt_target_h)
                self._sculpt_working_values = apply_sculpt_strokes(
                    self._sculpt_working_values, hf.world_width_hu, hf.world_height_hu, strokes
                )
                self._sculpt_applied_count = len(self._sculpt_points)
            new_vals = self._sculpt_working_values
        else:
            strokes = self._build_sculpt_strokes(self._sculpt_points, self._sculpt_target_h)
            new_vals = apply_sculpt_strokes(hf.values, hf.world_width_hu, hf.world_height_hu, strokes)
        preview_hf = HeightField(
            values=new_vals,
            world_width_hu=hf.world_width_hu,
            world_height_hu=hf.world_height_hu,
            grid_width=hf.grid_width,
            grid_height=hf.grid_height,
        )
        self.canvas.set_preview_heightfield(preview_hf, mark_shadows_dirty=False)
        self._refresh_tool_overlay(field_override=preview_hf)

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

    def _press_prop_tool_3d(self, world: Point2D) -> None:
        pmode = self.tool_options_bar.prop_tool_mode
        if pmode is PropToolMode.PLACE:
            self._place_manual_prop_3d(self._snap_world(world))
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

    def _place_manual_prop_3d(self, world: Point2D) -> None:
        kind_id = self.tool_options_bar.prop_kind_id
        variant = self.tool_options_bar.prop_variant
        yaw = self.tool_options_bar.prop_yaw_degrees
        z_off = self.tool_options_bar.prop_z_offset_hu
        model_path = self.tool_options_bar.prop_model_path
        prop = self._try_result(
            lambda: self.controller.add_manual_prop(
                kind_id,
                world.x,
                world.y,
                yaw_degrees=yaw,
                variant=variant,
                z_offset_hu=z_off,
                model_path=model_path,
                symmetry_mode=self.symmetry_mode,
            )
        )
        if prop is not None:
            self.toggle_buttons["props"].setChecked(True)
            self._set_selection_3d(Selection.prop(prop.prop_id))
            model_note = f" [{model_path.rsplit('/', 1)[-1]}]" if model_path else ""
            self._emit_status(f"Placed {prop.prop_id} ({kind_id}{model_note}, yaw {yaw:.0f}°) in 3D. [ / ] rotates ±15°.")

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
        if self._terrain is None:
            self._emit_status("Generate terrain first to edit blocked zones.")
            return
        if self.controller.terrain_generation_pending:
            self._emit_status("Updating terrain — try again once ready.")
            return
        mode = self.tool_options_bar.walkability_brush_mode
        if mode in ("block", "unblock"):
            self._walkability_brush_blocked = mode == "block"
            self._walkability_brush_points = [self._limit_world(world)]
            self._refresh_tool_overlay()
            return
        if self._terrain.walkability is None:
            self._emit_status("Auto rim is off — switch to Block + to paint blocked zones freely, or enable Auto rim.")
            return
        res = self._try_result(lambda: self.controller.toggle_walkability_at_world(world.x, world.y))
        if res is None:
            self._emit_status("Clicked playable ground or water — switch to Block + to paint a blocked zone here.")
        else:
            count = len(self.controller.draft_state.terrain_settings.walkability_overrides)
            self._emit_status(f"3D zone toggled ({count} override{'s' if count != 1 else ''}).")
            self.layout_edited.emit()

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
        if self.canvas._vmf_sculpt_active:
            self.canvas._vmf_sculpt_active = False
            self.canvas._vmf_sculpt_last_xy = None
            self.canvas._vmf_sculpt_target_z = None
            self.canvas._last_pos = None
            self.vmf_sculpt_committed.emit()
        if self._sculpt_points is not None:
            self._on_terrain_released(None)

    def _is_vmf_mode(self) -> bool:
        backend = self.canvas._scene_backend
        return backend is not None and not backend.capabilities.supports_procedural_generation

    def _cancel_active_gesture(self) -> None:
        had_vmf_sculpt = self.canvas._vmf_sculpt_active
        had_sculpt_preview = self._sculpt_points is not None
        had_paint_preview = self._paint_points is not None
        if had_vmf_sculpt:
            self.canvas._vmf_sculpt_active = False
            self.canvas._vmf_sculpt_last_xy = None
            self.canvas._vmf_sculpt_target_z = None
            self.canvas._last_pos = None
        self._sculpt_points = None
        self._sculpt_target_h = None
        self._paint_points = None
        self._live_paint_splat = None
        self._prop_spray_points = None
        self._prop_erase_points = None
        self._prop_zone_points.clear()
        self._walkability_brush_points = None
        self.canvas._vmf_block_box_start_xyz = None
        self.canvas._vmf_block_box_curr_xyz = None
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

        terrain = None if self._is_vmf_mode() else self._terrain
        water_z = (
            float(terrain.water_level_hu)
            if (terrain is not None and terrain.water_level_hu is not None)
            else None
        )
        live_b_ev = None
        pin_b_evals = ()
        if b_active or show_b_pins:
            hover_xy = None
            if b_active and self._hover_world is not None:
                snapped = self._snap_world(self._hover_world)
                hover_xy = (snapped.x, snapped.y)
            live_b_ev, pin_b_evals = bstate.evaluate_all(
                self.controller.draft_state,
                terrain,
                hover_xy,
                revision=self.controller.document_revision,
                include_live=b_active,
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
        be = self.canvas._scene_backend
        if be is not None and not be.capabilities.supports_procedural_generation:
            self._refresh_tactical_overlay_3d(None)
            if self.current_tool in (EditorTool.BUILDING_VISUALIZER, EditorTool.ARTILLERY_RANGE):
                self.canvas.set_tool_overlay_mesh(None)
                return
            if self._route_points and self.current_tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE):
                pts = [(p.x, p.y) for p in self._route_points]
                if self._hover_world is not None:
                    pts.append((self._hover_world.x, self._hover_world.y))
                rgb = (0.98, 0.68, 0.30) if self.current_tool is EditorTool.MAIN_ROUTE else (0.90, 0.82, 0.38)
                chunks: list[np.ndarray] = []
                for i in range(len(pts) - 1):
                    x0, y0 = pts[i]
                    x1, y1 = pts[i + 1]
                    seg_len = math.hypot(x1 - x0, y1 - y0)
                    steps = max(2, min(16, int(math.ceil(seg_len / 224.0))))
                    for s in range(steps):
                        t0, t1 = s / float(steps), (s + 1) / float(steps)
                        mx = x0 + (x1 - x0) * 0.5 * (t0 + t1)
                        my = y0 + (y1 - y0) * 0.5 * (t0 + t1)
                        hit = be.surface.sample_ground(mx, my)
                        gz = hit.z if hit is not None else be.surface.bounds.min_z
                        p0x, p0y = x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0
                        p1x, p1y = x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1
                        self.canvas._append_aabb_box(
                            chunks,
                            (min(p0x, p1x) - 14.0, min(p0y, p1y) - 14.0, gz + 8.0),
                            (max(p0x, p1x) + 14.0, max(p0y, p1y) + 14.0, gz + 38.0),
                            rgb,
                        )
                mesh = ColoredMesh(np.vstack(chunks), int(sum(c.shape[0] for c in chunks))) if chunks else None
                self.canvas.set_tool_overlay_mesh(mesh)
                return
            self.canvas._update_vmf_brush_overlay()
            return
        field = field_override or (self._terrain.heightfield if self._terrain is not None else None)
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

        # 4) Dragging an object (show exact cleared-pad radius for bases, resources, plots, junctions)
        if self._drag_selection is not None and self._drag_current_world is not None:
            p = self._drag_current_world
            sel = self._drag_selection
            settings = self.controller.draft_state.terrain_settings
            if sel.kind is SelectionKind.PROP:
                yaw_opt = None
                try:
                    prop = self.controller.prop(sel.object_id)
                    radius = max(180.0, self._PROP_RADIUS[prop.kind_id] * 1.2)
                    yaw_opt = prop.yaw_degrees
                except StopIteration:
                    radius = 180.0
                ring = (p.x, p.y, radius, (0.42, 0.92, 0.84), yaw_opt)
            elif sel.kind is SelectionKind.BASE:
                r = float(settings.base_pad_radius_hu or 1200.0)
                rgb = (0.30, 0.64, 1.0) if sel.object_id == "BE" else (1.0, 0.38, 0.38)
                ring = (p.x, p.y, r, rgb)
            elif sel.kind is SelectionKind.RESOURCE:
                r = float(settings.resource_pad_radius_hu or 512.0)
                ring = (p.x, p.y, r, (0.39, 0.86, 0.60))
            elif sel.kind is SelectionKind.BUILD_PLOT:
                plot_r = 1536.0
                for pl in self.controller.draft_state.build_plots:
                    if pl.plot_id == sel.object_id:
                        plot_r = pl.radius_hu
                        break
                ring = (p.x, p.y, plot_r, (0.38, 0.80, 0.98))
            elif sel.kind is SelectionKind.JUNCTION:
                junc_r = float(settings.junction_basin_radius_hu or 640.0)
                for jn in self.controller.draft_state.junctions:
                    if jn.junction_id == sel.object_id and jn.radius is not None:
                        junc_r = float(jn.radius)
                        break
                r = max(128.0, junc_r)
                ring = (p.x, p.y, r, (0.72, 0.48, 0.92))
            elif sel.kind is SelectionKind.STRUCTURE:
                try:
                    st_item = self.controller.structure(sel.object_id)
                except StopIteration:
                    st_item = None
                if st_item is not None:
                    moved = replace(st_item, x=p.x, y=p.y)
                    state = self.controller.draft_state
                    ghosts = mirror_structures(
                        moved,
                        self.symmetry_mode,
                        be_base=state.be_base,
                        nf_base=state.nf_base,
                    )
                    self.canvas.set_tool_overlay_mesh(
                        build_structure_ghost_mesh(ghosts, field, water_level_hu=self._terrain.water_level_hu)
                    )
                    return
                ring = (p.x, p.y, 460.0, (0.42, 0.92, 0.84))
            else:
                ring = (p.x, p.y, 460.0, (0.42, 0.92, 0.84))
            self.canvas.set_tool_overlay_mesh(build_brush_ring_mesh(field, (ring,)))
            return

        if self.current_tool is EditorTool.SELECT:
            sel_props = self._selected_props_3d()
            if sel_props:
                rings = []
                for psel in sel_props:
                    try:
                        sel_prop = self.controller.prop(psel.object_id)
                        r = max(180.0, self._PROP_RADIUS.get(sel_prop.kind_id, 140.0) * 1.2)
                        rings.append((sel_prop.x, sel_prop.y, r, (0.42, 0.94, 0.86), sel_prop.yaw_degrees))
                    except StopIteration:
                        continue
                if rings:
                    self.canvas.set_tool_overlay_mesh(build_brush_ring_mesh(field, tuple(rings)))
                    return
            if self.selection is not None and self.selection.kind is SelectionKind.PROP_ZONE:
                zone = next(
                    (z for z in self.controller.draft_state.prop_zones if z.zone_id == self.selection.object_id),
                    None,
                )
                if zone is not None and len(zone.points) >= 3:
                    pts = tuple((p.x, p.y) for p in zone.points) + ((zone.points[0].x, zone.points[0].y),)
                    self.canvas.set_tool_overlay_mesh(
                        build_polyline_ribbon_mesh(
                            field, pts, prop_zone_rgb(zone.kind), half_width_hu=42.0, z_offset_hu=30.0
                        )
                    )
                    return

        # 5) Hover rings for Sculpt / Build Plot / Prop / Resource / Base tools
        hover = self._hover_world
        if hover is None:
            self.canvas.set_tool_overlay_mesh(None)
            return
        snapped = self._snap_world(hover)
        mirror = symmetric_point(snapped, self.symmetry_mode)
        if mirror is not None:
            mirror = self._snap_world(mirror)
        if self.current_tool is EditorTool.PROP:
            pmode = self.tool_options_bar.prop_tool_mode
            if pmode in (PropToolMode.SPRAY, PropToolMode.ERASE):
                r = self.tool_options_bar.prop_brush_radius_hu
                rgb = (0.36, 0.88, 0.48) if pmode is PropToolMode.SPRAY else (0.98, 0.36, 0.36)
                dim = (rgb[0] * 0.7, rgb[1] * 0.7, rgb[2] * 0.7)
                rings = [(hover.x, hover.y, r, rgb)]
                for mp in symmetric_points(hover, self.symmetry_mode):
                    rings.append((mp.x, mp.y, r, dim))
                self.canvas.set_tool_overlay_mesh(
                    build_brush_ring_mesh(field, tuple(rings), min_z_hu=self._terrain.water_level_hu)
                )
                return
            if pmode is PropToolMode.ZONE:
                zrgb = prop_zone_rgb(self.tool_options_bar.prop_zone_kind)
                dim_zrgb = (zrgb[0] * 0.72, zrgb[1] * 0.72, zrgb[2] * 0.72)
                ribbon_chunks: list[np.ndarray] = []
                for zone in self.controller.draft_state.prop_zones:
                    if len(zone.points) >= 3:
                        z_pts = tuple((p.x, p.y) for p in zone.points) + ((zone.points[0].x, zone.points[0].y),)
                        z_col = prop_zone_rgb(zone.kind)
                        zm = build_polyline_ribbon_mesh(
                            field,
                            z_pts,
                            (z_col[0] * 0.85, z_col[1] * 0.85, z_col[2] * 0.85),
                            half_width_hu=28.0,
                            z_offset_hu=24.0,
                        )
                        if zm.vertex_count > 0:
                            ribbon_chunks.append(zm.vertices)
                draft_pts = (*self._prop_zone_points, hover) if self._prop_zone_points else ()
                if draft_pts:
                    for idx_z, poly_pts in enumerate((draft_pts,) + symmetric_polylines(draft_pts, self.symmetry_mode)):
                        pts_xy = [(p.x, p.y) for p in poly_pts]
                        if len(pts_xy) >= 3:
                            pts_xy.append(pts_xy[0])
                        if len(pts_xy) >= 2:
                            dm = build_polyline_ribbon_mesh(
                                field,
                                tuple(pts_xy),
                                zrgb if idx_z == 0 else dim_zrgb,
                                half_width_hu=38.0 if idx_z == 0 else 28.0,
                                z_offset_hu=28.0,
                            )
                            if dm.vertex_count > 0:
                                ribbon_chunks.append(dm.vertices)
                if ribbon_chunks:
                    verts = np.vstack(ribbon_chunks)
                    self.canvas.set_tool_overlay_mesh(ColoredMesh(verts, int(verts.shape[0])))
                    return
                self.canvas.set_tool_overlay_mesh(build_brush_ring_mesh(field, ((hover.x, hover.y, 128.0, zrgb),)))
                return
            r = max(140.0, self._PROP_RADIUS.get(self.tool_options_bar.prop_kind_id, 140.0))
            yaw = self.tool_options_bar.prop_yaw_degrees
            rings = [(snapped.x, snapped.y, r, (0.36, 0.88, 0.48), yaw)]
            for mp, m_yaw in symmetric_transforms(snapped, yaw, self.symmetry_mode):
                rings.append((mp.x, mp.y, r, (0.26, 0.68, 0.36), m_yaw))
            self.canvas.set_tool_overlay_mesh(build_brush_ring_mesh(field, tuple(rings)))
            return
        if self.current_tool is EditorTool.STRUCTURE:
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
            self.canvas.set_tool_overlay_mesh(
                build_structure_ghost_mesh(ghosts, field, water_level_hu=self._terrain.water_level_hu)
            )
            return
        if self.current_tool is EditorTool.TEXTURE_PAINT:
            r = self.tool_options_bar.texture_paint_radius_hu
            rgb = texture_paint_rgb(self.tool_options_bar.texture_paint_mode)
            dim = (rgb[0] * 0.7, rgb[1] * 0.7, rgb[2] * 0.7)
            rings = [(hover.x, hover.y, r, rgb)]
            for mp in symmetric_points(hover, self.symmetry_mode):
                rings.append((mp.x, mp.y, r, dim))
            self.canvas.set_tool_overlay_mesh(
                build_brush_ring_mesh(field, tuple(rings), min_z_hu=self._terrain.water_level_hu)
            )
            return
        if self.current_tool is EditorTool.SCULPT:
            r = self.tool_options_bar.sculpt_radius_hu
            kind = self.tool_options_bar.sculpt_kind
            if kind is SculptKind.RAMP and self._sculpt_points and len(self._sculpt_points) >= 2 and self._terrain is not None:
                a_pt, b_pt = self._sculpt_points[0], self._sculpt_points[-1]
                metrics = measure_ramp_metrics_on_field(self._terrain.heightfield, a_pt, b_pt)
                rgb = ramp_grade_rgb(metrics.grade_class)
                self._show_hint_text(f"3D Ramp A→B: {ramp_grade_label(metrics)}")
                self.canvas.set_tool_overlay_mesh(
                    build_polyline_ribbon_mesh(
                        field,
                        ((a_pt.x, a_pt.y), (b_pt.x, b_pt.y)),
                        rgb,
                        half_width_hu=max(48.0, r * 0.56),
                        z_offset_hu=26.0,
                    )
                )
                return
            rgb = {
                SculptKind.RAISE: (0.96, 0.64, 0.30),
                SculptKind.LOWER: (1.0, 0.42, 0.42),
                SculptKind.FLATTEN: (0.38, 0.78, 0.96),
                SculptKind.SMOOTH: (0.56, 0.90, 0.48),
                SculptKind.PLATEAU: (0.72, 0.57, 1.0),
                SculptKind.RAMP: (0.27, 0.83, 0.51),
                SculptKind.ROUGHEN: (0.91, 0.72, 0.43),
                SculptKind.CLIFF: (0.85, 0.47, 0.34),
            }.get(kind, (0.96, 0.64, 0.30))
            rings = [(hover.x, hover.y, r, rgb)]
            if kind is SculptKind.PLATEAU:
                rings.append((hover.x, hover.y, r * 0.62, (0.86, 0.76, 1.0)))
            dim = (rgb[0] * 0.7, rgb[1] * 0.7, rgb[2] * 0.7)
            for mp in symmetric_points(hover, self.symmetry_mode):
                rings.append((mp.x, mp.y, r, dim))
                if kind is SculptKind.PLATEAU:
                    rings.append((mp.x, mp.y, r * 0.62, dim))
            self.canvas.set_tool_overlay_mesh(
                build_brush_ring_mesh(field, tuple(rings), min_z_hu=self._terrain.water_level_hu)
            )
            return
        if self.current_tool is EditorTool.WALKABILITY_ZONE and not self._is_vmf_mode():
            mode = self.tool_options_bar.walkability_brush_mode
            if mode in ("block", "unblock"):
                r = self.tool_options_bar.walkability_radius_hu
                rgb = (0.98, 0.30, 0.30) if mode == "block" else (0.30, 0.80, 0.96)
                dim = (rgb[0] * 0.72, rgb[1] * 0.72, rgb[2] * 0.72)
                if self._walkability_brush_points and len(self._walkability_brush_points) >= 2:
                    pts = tuple((p.x, p.y) for p in self._walkability_brush_points)
                    self.canvas.set_tool_overlay_mesh(
                        build_polyline_ribbon_mesh(field, pts, rgb, half_width_hu=max(48.0, r * 0.65), z_offset_hu=34.0)
                    )
                    return
                rings = [(hover.x, hover.y, r, rgb)]
                if mirror is not None:
                    rings.append((mirror.x, mirror.y, r, dim))
                self.canvas.set_tool_overlay_mesh(
                    build_brush_ring_mesh(field, tuple(rings), min_z_hu=self._terrain.water_level_hu)
                )
                return
        if self.current_tool is EditorTool.BUILD_PLOT:
            r = self.tool_options_bar.plot_radius_hu
            rings = [(hover.x, hover.y, r, (0.38, 0.80, 0.98))]
            if mirror is not None:
                rings.append((mirror.x, mirror.y, r, (0.28, 0.62, 0.80)))
            self.canvas.set_tool_overlay_mesh(
                build_brush_ring_mesh(field, tuple(rings), min_z_hu=self._terrain.water_level_hu)
            )
            return
        if self.current_tool is EditorTool.RESOURCE:
            rings = [(hover.x, hover.y, 380.0, (0.39, 0.86, 0.60))]
            if mirror is not None:
                rings.append((mirror.x, mirror.y, 380.0, (0.28, 0.68, 0.46)))
            self.canvas.set_tool_overlay_mesh(build_brush_ring_mesh(field, tuple(rings)))
            return
        if self.current_tool is EditorTool.STRUCTURE:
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
            self.canvas.set_tool_overlay_mesh(
                build_structure_ghost_mesh(ghosts, field, water_level_hu=self._terrain.water_level_hu)
            )
            return
        if self.current_tool in (EditorTool.BE_BASE, EditorTool.NF_BASE):
            rgb = (0.30, 0.64, 1.0) if self.current_tool is EditorTool.BE_BASE else (1.0, 0.38, 0.38)
            r = float(self.controller.draft_state.terrain_settings.base_pad_radius_hu or 1200.0)
            self.canvas.set_tool_overlay_mesh(build_brush_ring_mesh(field, ((hover.x, hover.y, r, rgb),)))
            return
        if self.current_tool in (EditorTool.DELETE, EditorTool.SELECT) and self._hover_selection is not None:
            rgb = (1.0, 0.34, 0.34) if self.current_tool is EditorTool.DELETE else (0.42, 0.92, 0.84)
            radius = 440.0
            if self._hover_selection.kind is SelectionKind.PROP:
                try:
                    prop = self.controller.prop(self._hover_selection.object_id)
                    radius = max(180.0, self._PROP_RADIUS[prop.kind_id] * 1.2)
                except StopIteration:
                    self.canvas.set_tool_overlay_mesh(None)
                    return
            self.canvas.set_tool_overlay_mesh(build_brush_ring_mesh(field, ((hover.x, hover.y, radius, rgb),)))
            return
        self.canvas.set_tool_overlay_mesh(None)

    # ------------------------------------------------------------ camera presets & UI layout
    def focus_world(self, world_x: float, world_y: float) -> None:
        be = self.canvas._scene_backend
        if be is not None and not be.capabilities.supports_procedural_generation:
            hit = be.surface.sample_ground(world_x, world_y)
            if hit is not None:
                z = float(hit.z)
            else:
                hf = be.surface.primary_heightfield
                z = float(np.median(hf.values)) if hf.values.size > 0 else float(be.surface.bounds.center_z)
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

    def _set_camera_label(self, name: str) -> None:
        self.camera_menu_button.setText(f" {name} ▾")

    def _update_overlays_badge(self) -> None:
        active = sum(1 for btn in self.toggle_buttons.values() if btn.isChecked())
        self.overlays_button.setText(f" Overlays ({active}) ▾")

    def _sync_overlay_buttons(self, flags: MapOverlayFlags) -> None:
        for key in ("props", "slope", "walkability", "contours", "skybox"):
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
        be = self.canvas._scene_backend
        if be is not None and not be.capabilities.supports_procedural_generation:
            b = be.surface.bounds
            hf = be.surface.primary_heightfield
            fallback_z = float(np.median(hf.values)) if hf.values.size > 0 else float(b.center_z)

            def _vmf_sample(x: float, y: float, ref_z: float | None = None) -> float:
                hit = be.surface.sample_ground(x, y, ref_z=ref_z)
                return float(hit.z) if hit is not None else fallback_z

            water_z = getattr(be.surface, "water_level_hu", None)
            vmf_clips = tuple(
                (
                    float(v.bounds_min[0]),
                    float(v.bounds_min[1]),
                    float(v.bounds_min[2]),
                    float(v.bounds_max[0]),
                    float(v.bounds_max[1]),
                    float(v.bounds_max[2]),
                )
                for v in be.inspection_volumes()
                if v.category in ("clip", "playerclip")
            )
            return PlaytestWorld(
                sample_z=_vmf_sample,
                bounds_xy=(float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y)),
                water_level_hu=float(water_z) if water_z is not None else None,
                border_margin_hu=128.0,
                clip_boxes=vmf_clips,
            )
        if self._terrain is None:
            return None
        obstacles: list[tuple[float, float, float]] = []
        for p in self.canvas._props:
            mp = (p.model_path or "").lower()
            if mp:
                if any(tok in mp for tok in ("grass", "bush", "fern", "shrub", "weed", "flower", "reed")):
                    continue
                if any(tok in mp for tok in ("tree", "pine", "oak", "palm", "spruce")):
                    obstacles.append((float(p.x), float(p.y), 28.0))
                    continue
                if any(tok in mp for tok in ("rock", "boulder", "cliff", "stone")):
                    r = self._PROP_RADIUS.get(p.kind_id, 96.0)
                    obstacles.append((float(p.x), float(p.y), max(36.0, float(r) * 0.52)))
                    continue
                if any(tok in mp for tok in ("barrel", "crate", "barrier", "sandbag", "hedgehog", "wall", "bunker")):
                    obstacles.append((float(p.x), float(p.y), 32.0))
                    continue
            r = self._PROP_RADIUS.get(p.kind_id, 0.0)
            if p.kind_id == "tree":
                obstacles.append((float(p.x), float(p.y), 30.0))
            elif p.kind_id == "tree_small":
                obstacles.append((float(p.x), float(p.y), 20.0))
            elif p.kind_id == "rock_large" and r > 0.0:
                obstacles.append((float(p.x), float(p.y), float(r) * 0.62))
            elif p.kind_id == "rock_medium" and r > 0.0:
                obstacles.append((float(p.x), float(p.y), float(r) * 0.55))
            elif p.kind_id == "cliff_rock" and r > 0.0:
                obstacles.append((float(p.x), float(p.y), float(r) * 0.48))
        # Include solid starter buildings (barracks, factories, refineries) excluding Command Vehicle spawn pads
        for model_path, instances in self.canvas._gameplay_instances_by_model.items():
            low = model_path.lower()
            if any(tok in low for tok in ("command", "/cv", "cv_", "flag", "capture", "spawn")):
                continue
            for inst in instances:
                br = max(48.0, min(220.0, float(inst.footprint_radius_hu) * 0.55))
                obstacles.append((float(inst.x), float(inst.y), br))
        from core.block_zones import procedural_clip_boxes

        proc_clips = (
            procedural_clip_boxes(
                self._terrain.heightfield,
                self._state.terrain_settings.walkability_brush_strokes,
                water_level_hu=self._terrain.water_level_hu,
            )
            if self._state is not None and self._state.terrain_settings.walkability_brush_strokes
            else ()
        )
        return PlaytestWorld.from_heightfield(
            self._terrain.heightfield,
            water_level_hu=self._terrain.water_level_hu,
            obstacles=obstacles,
            structures=self._state.structures if self._state is not None else (),
            clip_boxes=proc_clips,
        )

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

        want_faction = get_vehicle_spec(vehicle_id).faction if mode is PlaytestMode.TANK else "BE"
        be_xy: tuple[float, float] | None = None
        nf_xy: tuple[float, float] | None = None

        be_backend = self.canvas._scene_backend
        if be_backend is not None and not be_backend.capabilities.supports_procedural_generation:
            for anchor in be_backend.analysis_anchors().bases:
                if anchor.faction == "BE" and be_xy is None:
                    be_xy = (float(anchor.x), float(anchor.y))
                elif anchor.faction == "NF" and nf_xy is None:
                    nf_xy = (float(anchor.x), float(anchor.y))
        elif self._state is not None:
            if self._state.be_base is not None:
                be_xy = (float(self._state.be_base.x), float(self._state.be_base.y))
            if self._state.nf_base is not None:
                nf_xy = (float(self._state.nf_base.x), float(self._state.nf_base.y))

        if want_faction == "NF":
            anchor_xy = nf_xy if nf_xy is not None else be_xy
            look_xy = be_xy if (nf_xy is not None and be_xy is not None) else (0.0, 0.0)
        else:
            anchor_xy = be_xy if be_xy is not None else nf_xy
            look_xy = nf_xy if (be_xy is not None and nf_xy is not None) else (0.0, 0.0)

        return find_playtest_spawn_point(
            world,
            mode,
            anchor_xy=anchor_xy,
            look_target_xy=look_xy,
            vehicle_id=vehicle_id,
        )

    @property
    def playtest_mode(self) -> PlaytestMode:
        return self._playtest.mode

    def set_playtest_mode(self, mode: PlaytestMode, *, spawn_xy: tuple[float, float] | None = None) -> None:
        """Switch between 3D Editor, Infantry Walk (64 HU), and Heavy Tank Drive modes."""

        if mode is PlaytestMode.EDITOR:
            self._focus_shortcut.setEnabled(True)
            self._playtest_timer.stop()
            was_active = self._playtest.stop(self.canvas.camera)
            self._playtest_world = None
            self.canvas.set_playtest_mouselook(False)
            self.canvas.set_playtest_vehicle_mesh(None)
            if was_active:
                self.canvas.z_scale = self._playtest_saved_z_scale
                self.z_scale_button.setText(f"Height {self.canvas.z_scale:g}×")
                self.canvas._shadow_map.mark_dirty()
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
            self.z_scale_button.setText("Height 1×")
            self.canvas._shadow_map.mark_dirty()

        spawn_yaw_deg: float | None = None
        if entering_fresh and spawn_xy is None:
            sx, sy, spawn_yaw_deg = self._default_playtest_spawn(world, mode, self._playtest.vehicle_id)
            spawn_xy = (sx, sy)

        self._focus_shortcut.setEnabled(False)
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
        if want:
            self._saved_editor_state = {
                "routes": self.toggle_buttons["routes"].isChecked(),
                "markers": self.toggle_buttons["markers"].isChecked(),
                "fog": self.toggle_buttons["fog"].isChecked(),
                "props": self.toggle_buttons["props"].isChecked(),
                "slope": self.toggle_buttons["slope"].isChecked(),
                "walkability": self.toggle_buttons["walkability"].isChecked(),
                "contours": self.toggle_buttons["contours"].isChecked(),
                "skybox": self.toggle_buttons["skybox"].isChecked(),
                "z_scale": float(self.canvas.z_scale),
                "fov_deg": float(self.canvas.camera.fov_deg),
            }
            self.canvas.in_game_mode = True
            self.canvas.z_scale = 1.0
            self.z_scale_button.setText("Height 1×")
            self.canvas.camera.fov_deg = 62.0
            for key, val in (
                ("props", True),
                ("fog", True),
                ("routes", False),
                ("markers", False),
                ("slope", False),
                ("walkability", False),
                ("contours", False),
                ("skybox", False),
            ):
                btn = self.toggle_buttons[key]
                btn.blockSignals(True)
                btn.setChecked(val)
                btn.blockSignals(False)
            self._on_toggle_changed()
        else:
            self.canvas.in_game_mode = False
            saved = self._saved_editor_state or {}
            self._saved_editor_state = None
            self.canvas.z_scale = 1.0 if self._playtest.active else float(saved.get("z_scale", 1.0))
            self.z_scale_button.setText(f"Height {self.canvas.z_scale:g}×")
            self.canvas.camera.fov_deg = float(saved.get("fov_deg", 55.0))
            for key in ("props", "fog", "routes", "markers", "slope", "walkability", "contours", "skybox"):
                if key in saved:
                    btn = self.toggle_buttons[key]
                    btn.blockSignals(True)
                    btn.setChecked(bool(saved[key]))
                    btn.blockSignals(False)
            self._on_toggle_changed()
        self.camera_bar.adjustSize()
        self._position_floating()

    def _cycle_z_scale(self) -> None:
        if self._playtest.active:
            return
        scales = (1.0, 1.5, 2.0)
        idx = next((i for i, s in enumerate(scales) if abs(s - self.canvas.z_scale) < 0.05), 0)
        nxt = scales[(idx + 1) % len(scales)]
        self.canvas.z_scale = nxt
        self.canvas._shadow_map.mark_dirty()
        self.z_scale_button.setText(f"Height {nxt:g}×")
        self.camera_bar.adjustSize()
        self._position_floating()
        self.canvas._mark_dirty_and_update()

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
            label = "Prop" if self._hover_selection.kind is SelectionKind.PROP else self._hover_selection.object_id
            target_txt = f"{verb}: {label}  ·  "
        self.cursor_hud.show_text(
            f"{target_txt}3D  X {probe.x_hu:+.0f}  Y {probe.y_hu:+.0f}  Z {probe.z_hu:.0f} HU  ·  {probe.slope_degrees:.1f}°{zone_txt}"
        )

    def _emit_minimap_box(self) -> None:
        if self._terrain is None:
            return
        cam = self.canvas.camera
        half = max(800.0, min(self._terrain.heightfield.world_width_hu * 0.48, cam.distance_hu * 0.42))
        self.viewport_changed.emit((cam.target_x - half, cam.target_y - half, cam.target_x + half, cam.target_y + half))

    def _position_floating(self) -> None:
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

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._playtest_timer.stop()
        self.canvas._cleanup_gl()
        super().closeEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().resizeEvent(event)
        self._position_floating()


__all__ = ["TerrainViewport3D"]
