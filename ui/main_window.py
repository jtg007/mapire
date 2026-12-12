"""Thin Qt view shell around WorkspaceCoordinator and EditorSession (Stage 6c).

``MainWindow`` owns zero domain, document, artifact, or compile side caches and
imports zero ``source.*`` or ``tools.*`` modules directly.  All active session
state, mode switching, undo/redo/dirty/save routing, and revision-bound export/
compile/preview caches reside exclusively in :class:`WorkspaceCoordinator` and
:class:`EditorSession`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import weakref

from PySide6.QtCore import QSettings, Qt, QThread, QTimer
import shiboken6
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QWidget,
)

from core import CoreError, SymmetryFixOptions, SymmetryMode
from core.release_info import load_release_info

from .analysis_panel import AnalysisPanel
from .appearance_view_bridge import (
    APPEARANCE_FULL_PX,
    APPEARANCE_PREVIEW_PX,
    AppearanceViewBridge,
)
from .artifacts_panel import ArtifactsPanel
from .artillery_range_tool import ArtilleryRangeState
from .batch_textures_dialog import BatchTexturesDialog
from .blender_prefabs_dialog import BlenderPrefabsDialog
from .branding import mapire_icon
from .building_visualizer_tool import BuildingVisualizerState
from .compile_worker import CompileWorker
from .editor_session import EditorSession
from .export_compile_presenter import ExportCompilePresenter
from .mprefab_service import MprefabLibraryService
from .mprefab_worker import MprefabModelPrefetcher
from .inspector_ui import (
    BaseInspector,
    JunctionInspector,
    ResourceInspector,
    RouteInspector,
)
from .main_window_chrome import (
    build_main_window_actions, confirm_overwrite_dialog, populate_menus_and_toolbar,
    setup_status_bar_tool_chrome,
)
from .map_editor import MapEditor
from .map_overlay import ControlsGuideDialog, MapToolPalette, VIEW_LAYOUT
from .minimap_dock import MinimapDockController, MinimapPanel, MinimapPreviewWidget
from .notifications import DesktopNotifier
from .post_sculpt_worker import PostSculptRefreshBridge
from .project_controller import ProjectController, new_project_state
from .rush_timing_worker import RushTimingViewBridge
from .scene_controller import SceneController
from .seed_sweep_dialog import SeedSweepDialog
from .selection_context_bar import BuildPlotInlineEditor, PropZoneInlineEditor, SelectionContextBar
from .simple_mode import MapCheckPanel
from .skybox_panel import SkyboxPanel
from .studio_tab_pages import (
    STUDIO_MIN_SIDEBAR_WIDTH_PX,
    ProceduralBuildTabWidget,
    ProceduralCheckTabWidget,
    ProceduralWorldStyleTabWidget,
)
from .studio_workspace_tabs import StudioWorkspaceTabsController
from .terrain_generation_bridge import TerrainGenerationViewBridge
from .terrain_panel import TerrainAnalysisPanel, TerrainWorkflowPanel
from .terrain_worker import TerrainWorkflowWorker
from .textures_panel import TexturesPanel
from .tools import EditorTool, Selection
from .viewport_3d import TerrainViewport3D
from .viewport_quickstart_overlay import ViewportQuickStartHostFilter, ViewportQuickStartOverlay
from .vmf_inspector_panel import VmfInspectorPanel
from .vmf_overlay_presenter import VmfOverlayViewPresenter
from .workspace_coordinator import UNIFIED_OPEN_FILE_FILTER, WorkspaceCoordinator


EXPERT_MODE_KEY = "ui/expert_mode"
GAME_DIR_KEY = "paths/empires_game_dir"
PROJECT_DIR_KEY = "paths/last_project_dir"
COMPILER_PATH_KEY = "paths/vbsp_executable"
COMPILE_PROFILE_KEY = "compile/profile"
LAUNCH_OPTIONS_KEY = "launch/empires_options_json"
AUTO_REGEN_DEBOUNCE_MS = 110


class MainWindow(QMainWindow):
    """Thin Qt view shell backed by :class:`WorkspaceCoordinator` and :class:`EditorSession`."""

    def __init__(
        self,
        controller: ProjectController,
        parent: QWidget | None = None,
        *,
        host_platform: str | None = None,
        configured_launcher: tuple[str, ...] | None = None,
        wine_executable: str | Path | None = None,
        settings: QSettings | None = None,
        expert_mode: bool | None = None,
        game_dir: str | Path | None = None,
        notifier: DesktopNotifier | None = None,
        workspace: WorkspaceCoordinator | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._release_info = load_release_info()
        self.setWindowIcon(mapire_icon())
        self._notifier = notifier if notifier is not None else DesktopNotifier(self, icon=mapire_icon())
        self.setMinimumSize(900, 650)
        self.setAcceptDrops(True)

        stored_project_dir: Path | None = None
        stored_profile: str | None = None
        stored_launch_json = ""
        if settings is not None:
            raw_proj = settings.value(PROJECT_DIR_KEY, "", type=str)
            if raw_proj and Path(raw_proj).is_dir():
                stored_project_dir = Path(raw_proj)
            stored_profile = settings.value(COMPILE_PROFILE_KEY, "", type=str) or None
            stored_launch_json = settings.value(LAUNCH_OPTIONS_KEY, "", type=str)

        if workspace is not None:
            self._workspace = workspace
        else:
            self._workspace = WorkspaceCoordinator(
                controller,
                game_dir=game_dir if game_dir is not None else None,
                project_dir=stored_project_dir,
                compile_profile=stored_profile,
                launch_options=WorkspaceCoordinator.deserialize_launch_options(stored_launch_json),
                host_platform=host_platform,
                configured_launcher=configured_launcher,
                wine_executable=wine_executable,
            )
            if game_dir is None and settings is not None:
                stored_gd = settings.value(GAME_DIR_KEY, "", type=str)
                self._workspace.set_game_dir(stored_gd or None, fallback_to_autodetect=True)

        self._map_config_timer = QTimer(self)
        self._map_config_timer.setSingleShot(True)
        self._map_config_timer.setInterval(350)
        self._map_config_timer.timeout.connect(self._flush_pending_map_config)

        self._viewport_3d: TerrainViewport3D | None = None
        self._building_visualizer_state = BuildingVisualizerState()
        self._artillery_range_state = ArtilleryRangeState()
        self._mprefab_service = MprefabLibraryService()
        self._mprefab_prefetcher = MprefabModelPrefetcher(self._mprefab_service, self)
        self._mprefab_prefetcher.model_ready.connect(self._on_mprefab_model_ready)
        self._blender_prefabs_dialog: BlenderPrefabsDialog | None = None
        self._closing = False
        self._workers_shut_down = False
        self._destroyed_handler: Callable[..., None] | None = None
        self._studio_tabs = StudioWorkspaceTabsController(self)

        self._actions: dict[str, QAction] = build_main_window_actions(self)
        self._build_ui()
        self._sync_symmetry_from_state(force=True)
        self.project_controller.subscribe(self._on_controller_changed)
        if expert_mode is None:
            expert_mode = bool(settings.value(EXPERT_MODE_KEY, False, type=bool)) if settings is not None else False
        self.set_expert_mode(expert_mode)
        self._refresh()
        self._request_appearance()

    # ------------------------------------------------------------------ Stateless Facade Properties

    @property
    def workspace(self) -> WorkspaceCoordinator:
        return self._workspace

    @property
    def session(self) -> EditorSession:
        return self._workspace.session

    @property
    def project_controller(self) -> ProjectController:
        return self._workspace.project_controller

    @property
    def controller(self) -> ProjectController:
        return self._workspace.project_controller

    @property
    def scene_controller(self) -> SceneController:
        return self._workspace.scene_controller

    @property
    def viewport_3d(self) -> TerrainViewport3D | None:
        return self._viewport_3d

    @property
    def command_palette_controller(self):
        return self._studio_tabs.command_palette_controller

    def open_command_palette(self, initial_query: str = ""):
        return self._studio_tabs.command_palette_controller.open_palette(initial_query)

    @property
    def active_selection_bar(self) -> SelectionContextBar:
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            return self._viewport_3d.tool_options_bar.selection_bar
        return self.map_editor.tool_options_bar.selection_bar

    @property
    def route_inspector(self) -> RouteInspector:
        return self.active_selection_bar.route_inspector

    @property
    def junction_inspector(self) -> JunctionInspector:
        return self.active_selection_bar.junction_inspector

    @property
    def resource_inspector(self) -> ResourceInspector:
        return self.active_selection_bar.resource_inspector

    @property
    def base_inspector(self) -> BaseInspector:
        return self.active_selection_bar.base_inspector

    @property
    def build_plot_editor(self) -> BuildPlotInlineEditor:
        return self.active_selection_bar.build_plot_editor

    @property
    def prop_zone_editor(self) -> PropZoneInlineEditor:
        return self.active_selection_bar.prop_zone_editor

    @property
    def minimap_widget(self) -> MinimapPreviewWidget:
        return self.minimap_panel.minimap_widget

    @property
    def expert_mode(self) -> bool:
        return self._actions["expert_mode"].isChecked()

    @property
    def _auto_regen_timer(self) -> QTimer:
        return self._terrain_bridge.auto_regen_timer

    @property
    def _generation_running(self) -> bool:
        return self._terrain_bridge.running

    @property
    def _generation_id(self) -> int:
        return self._terrain_bridge.generation_id

    @_generation_id.setter
    def _generation_id(self, value: int) -> None:
        self._terrain_bridge.generation_id = value

    @property
    def _generation_thread(self) -> Any:
        return self._terrain_bridge.active_thread

    @_generation_thread.setter
    def _generation_thread(self, thread: Any) -> None:
        self._terrain_bridge.active_thread = thread

    @property
    def _generation_worker(self) -> TerrainWorkflowWorker | None:
        return self._terrain_bridge.active_worker

    @property
    def _appearance_request(self):
        return self._appearance_bridge.current_request

    @property
    def _appearance_thread(self):
        return self._appearance_bridge.active_thread

    @_appearance_thread.setter
    def _appearance_thread(self, thread) -> None:
        self._appearance_bridge.active_thread = thread

    @property
    def _compile_thread(self) -> QThread | None:
        return self._export_presenter.compile_thread

    @property
    def _compile_worker(self) -> CompileWorker | None:
        return self._export_presenter.compile_worker

    @property
    def _compile_error_dialog(self) -> QMessageBox | None:
        return self._export_presenter.compile_error_dialog

    @property
    def _compile_warning_dialog(self) -> QMessageBox | None:
        return self._export_presenter.compile_warning_dialog

    @property
    def _game_popen_fn(self) -> Callable[..., Any] | None:
        return self._export_presenter.game_popen_fn

    @_game_popen_fn.setter
    def _game_popen_fn(self, fn: Callable[..., Any] | None) -> None:
        self._export_presenter.game_popen_fn = fn

    @property
    def io_busy(self) -> bool:
        return self._vmf_presenter.io_running or self._export_presenter.export_running

    def wait_for_pending_io(self) -> None:
        """Deterministically drain background post-sculpt, VMF, export, rush-timing, and VPK workers."""
        self._post_sculpt_bridge.wait_for_refresh()
        self._vmf_presenter.wait_for_io()
        self._export_presenter.wait_for_export()
        self._rush_bridge.wait_for_rush_timing()
        self._mprefab_prefetcher.wait_for_idle()
        self.textures_panel.wait_for_catalog()

    def flush_pending_post_sculpt_sync(self) -> None:
        """Commit any active sculpt drag and synchronously materialize deferred post-sculpt views & GPU assets."""
        self._commit_active_sculpt_before_history()
        flushed = self._post_sculpt_bridge.flush_sync()
        if flushed and not self._closing:
            self._refresh()

    # ------------------------------------------------------------------ UI Assembly

    def _build_ui(self) -> None:
        self._expert_menu_action, self.vmf_mode_banner = populate_menus_and_toolbar(
            self,
            self._actions,
            product_name=self._release_info.product_name,
            qa_scenarios=self._workspace.list_qa_scenarios(),
            on_open_qa_scenario=self._open_qa_scenario,
            on_close_vmf_scene=self._actions["close_vmf_scene"].trigger,
        )

        workflow_tabs = QTabWidget(self)
        workflow_tabs.setObjectName("studioWorkflowTabs")
        workflow_tabs.setDocumentMode(True)
        workflow_tabs.tabBar().setExpanding(True)
        self.workflow_tabs = workflow_tabs
        self.minimap_dock = MinimapDockController(workflow_tabs, self, settings=self._settings)
        self.minimap_panel: MinimapPanel = self.minimap_dock.panel
        self.right_splitter = self.minimap_dock.splitter
        self._sync_minimap_panel_action(self.minimap_dock.is_panel_visible)
        self.minimap_dock.visibility_changed.connect(self._sync_minimap_panel_action)

        self.map_editor = MapEditor(self.project_controller, self)
        self.minimap_panel.set_scene_topdown_provider(self.map_editor.render_scene_topdown_qimage)
        self.map_editor.set_defer_sculpt_views(True)
        self.map_editor.set_game_dir_provider(lambda: self.session.game_dir)
        self.map_editor.set_tactical_overlay_states(
            self._building_visualizer_state,
            self._artillery_range_state,
        )
        self.map_editor.tactical_overlays_changed.connect(self._on_2d_tactical_overlays_changed)
        self.map_editor.tool_options_bar.blender_prefabs_requested.connect(self._open_blender_prefabs_dialog)
        self.analysis_panel = AnalysisPanel(self)
        self.terrain_workflow_panel = TerrainWorkflowPanel(
            self.project_controller,
            self,
            minimap_panel=self.minimap_panel,
            game_dir_provider=lambda: self.session.game_dir,
            settings=self._settings,
            embed_preview=False,
            embed_build_controls=False,
        )
        self.terrain_analysis_panel = TerrainAnalysisPanel(self)
        self.artifacts_panel = ArtifactsPanel(
            self,
            settings=self._settings,
            show_launch_options=False,
        )
        self.map_check_panel = MapCheckPanel(self)
        self.vmf_inspector_panel = VmfInspectorPanel(
            self,
            catalog_entries=self._workspace.vmf_editing.placeable_catalog(),
            settings=self._settings,
        )
        self.vmf_inspector_panel.hide()
        self.skybox_panel = SkyboxPanel(
            self.project_controller,
            self,
            embed_scroll=False,
            settings=self._settings,
        )
        self.skybox_panel.message.connect(self.statusBar().showMessage)
        self.textures_panel = TexturesPanel(
            self.project_controller,
            game_dir_provider=lambda: self.session.game_dir,
            settings=self._settings,
            parent=self,
        )
        self.textures_panel.batch_requested.connect(self._open_batch_textures_dialog)
        self.textures_panel.message.connect(self.statusBar().showMessage)

        self.procedural_world_style_tab = ProceduralWorldStyleTabWidget(
            self.textures_panel,
            self.skybox_panel,
            self,
        )
        self.procedural_check_tab = ProceduralCheckTabWidget(
            self.map_check_panel,
            self.analysis_panel,
            self.terrain_analysis_panel,
            self,
            settings=self._settings,
        )
        self.procedural_build_tab = ProceduralBuildTabWidget(
            self.terrain_workflow_panel.build_controls_widget,
            self.artifacts_panel,
            self,
        )

        self.tool_rail = MapToolPalette(self, labeled=True, collapsible=True)
        self.tool_rail.tool_selected.connect(self.map_editor.set_tool)
        self.map_stack = QStackedWidget(self)
        self.map_stack.addWidget(self.map_editor)
        self.minimap_dock.attach_viewport_host(self.map_stack)
        self.quickstart_overlay = ViewportQuickStartOverlay(self.map_stack)
        self._quickstart_host_filter = ViewportQuickStartHostFilter(self.map_stack, self.quickstart_overlay)
        self.quickstart_overlay.generate_random_map_requested.connect(
            self.terrain_workflow_panel.simple_panel._roll_random_map_clicked
        )
        self.quickstart_overlay.draw_manually_requested.connect(self._on_quickstart_draw_manually)
        self.quickstart_overlay.open_file_requested.connect(self._open_project)

        self._terrain_bridge = TerrainGenerationViewBridge(
            self,
            self._workspace,
            debounce_ms=AUTO_REGEN_DEBOUNCE_MS,
            map_editor=self.map_editor,
            terrain_workflow_panel=self.terrain_workflow_panel,
            get_viewport_3d=lambda: self._viewport_3d,
            is_viewport_3d_active=lambda: (
                self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d
            ),
            sync_viewport_3d_scene=self._sync_viewport_3d_scene,
            get_notifier=lambda: self._notifier,
            is_closing=lambda: self._closing,
            refresh_window=self._refresh,
            request_appearance=lambda: self._request_appearance(),
            worker_factory=lambda *args, **kwargs: TerrainWorkflowWorker(*args, **kwargs),
        )
        self._appearance_bridge = AppearanceViewBridge(
            self,
            self._workspace,
            map_editor=self.map_editor,
            minimap_widget=self.minimap_widget,
            get_viewport_3d=lambda: self._viewport_3d,
            is_closing=lambda: self._closing,
            is_generation_running=lambda: self._terrain_bridge.running,
            request_appearance_callback=lambda: self._request_appearance(),
        )
        self._rush_bridge = RushTimingViewBridge(
            self,
            self._workspace,
            analysis_panel=self.analysis_panel,
            is_closing=lambda: self._closing,
        )
        self._post_sculpt_bridge = PostSculptRefreshBridge(
            self,
            self._workspace,
            get_viewport_3d=lambda: self._viewport_3d,
            is_closing=lambda: self._closing,
        )
        self._export_presenter = ExportCompilePresenter(
            self, self._workspace, settings=self._settings, game_dir_key=GAME_DIR_KEY,
            compiler_path_key=COMPILER_PATH_KEY, compile_profile_key=COMPILE_PROFILE_KEY,
            launch_options_key=LAUNCH_OPTIONS_KEY, actions=self._actions,
            terrain_workflow_panel=self.terrain_workflow_panel, artifacts_panel=self.artifacts_panel,
            textures_panel=self.textures_panel, minimap_widget=self.minimap_widget,
            get_notifier=lambda: self._notifier, is_closing=lambda: self._closing,
            refresh_window=self._refresh,
            compile_worker_factory=lambda *args, **kwargs: CompileWorker(*args, **kwargs),
            before_export_or_compile=self.flush_pending_post_sculpt_sync,
            on_vmf_compile_leak_detected=lambda p, log: self._vmf_presenter.on_compile_leak_detected(p, log),
        )
        self._vmf_presenter = VmfOverlayViewPresenter(
            self, self._workspace, product_name=self._release_info.product_name, actions=self._actions,
            map_editor=self.map_editor, map_stack=self.map_stack, workflow_tabs=self.workflow_tabs,
            vmf_inspector_panel=self.vmf_inspector_panel, minimap_panel=self.minimap_panel,
            get_viewport_3d=lambda: self._viewport_3d, sync_viewport_3d_scene=self._sync_viewport_3d_scene,
            refresh_window=self._refresh, refresh_tool_banner=self._refresh_active_tool_banner,
            cancel_appearance=self._appearance_bridge.cancel_active,
            compile_vmf_scene=self._export_presenter.compile_vmf_scene,
            cancel_terrain_generation=self._terrain_bridge.cancel_active,
            set_studio_vmf_mode=self._studio_tabs.set_workspace_mode,
            is_closing=lambda: self._closing,
        )
        self._vmf_presenter.connect_signals()
        self._studio_tabs.connect_panel_and_editor_signals()

        application = QApplication.instance()
        if application is not None:
            application.aboutToQuit.connect(self._shutdown_background_workers)

        win_ref = weakref.ref(self)

        def _on_window_destroyed(*_args: object) -> None:
            win = win_ref()
            if win is not None:
                win._shutdown_background_workers()

        self._destroyed_handler = _on_window_destroyed
        self.destroyed.connect(_on_window_destroyed, Qt.ConnectionType.DirectConnection)
        self._expert_tab_indices = self._studio_tabs.populate_workflow_tabs()

        workspace_row = QWidget(self)
        workspace_layout = QHBoxLayout(workspace_row)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(0)
        workspace_layout.addWidget(self.tool_rail, 0)
        workspace_layout.addWidget(self.map_stack, 1)

        workflow_tabs.setMinimumWidth(STUDIO_MIN_SIDEBAR_WIDTH_PX)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(1)
        splitter.addWidget(workspace_row)
        splitter.addWidget(self.right_splitter)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setChildrenCollapsible(False)
        self.main_splitter = splitter
        self._studio_tabs.apply_initial_sidebar_width()

        central = QWidget(self)
        central_layout = QHBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(splitter, 1)
        self.setCentralWidget(central)
        self.status_tool_hint_label, self.status_map_size_label, self.status_guide_button = (
            setup_status_bar_tool_chrome(self, self._show_controls_guide)
        )
        self.statusBar().showMessage(f"Ready — {self._release_info.product_name}", 3000)
        self.terrain_workflow_panel.settings_panel.binding_error.connect(self.statusBar().showMessage)
        self._refresh_active_tool_banner()

    # ------------------------------------------------------------------ Mode, Chrome & Viewport Sync

    def _sync_minimap_panel_action(self, visible: bool) -> None:
        self._studio_tabs.sync_checkable_action("minimap_panel", visible)

    def _on_minimap_panel_action_toggled(self, checked: bool) -> None:
        self.minimap_dock.set_panel_visible(bool(checked))

    def set_expert_mode(self, expert: bool) -> None:
        self._studio_tabs.set_expert_mode(expert, expert_mode_key=EXPERT_MODE_KEY)

    def _on_controller_changed(self, state, analysis) -> None:
        del state, analysis
        self._terrain_bridge.on_project_changed()
        ctrl = self.project_controller
        if ctrl.sculpt_views_pending and not self._terrain_bridge.running:
            self._refresh()
            vp = self._viewport_3d
            is_3d_deferred = (
                vp is not None
                and self.map_stack.currentWidget() is vp
                and vp.has_deferred_gpu_grass()
            )
            self._post_sculpt_bridge.schedule_refresh(include_3d_gpu=is_3d_deferred)
            return
        if self._post_sculpt_bridge.is_obsolete_for(ctrl.terrain_result) or self._terrain_bridge.running:
            self._post_sculpt_bridge.cancel_active()
        self._refresh()
        vp = self._viewport_3d
        needs_3d_gpu = (
            not self._terrain_bridge.running
            and vp is not None
            and self.map_stack.currentWidget() is vp
            and vp.has_deferred_gpu_grass()
        )
        if needs_3d_gpu:
            self._post_sculpt_bridge.schedule_refresh(include_3d_gpu=True)
        elif self._post_sculpt_bridge.has_pending_work:
            self._post_sculpt_bridge.cancel_active()
        self._request_appearance()

    def _ensure_viewport_3d(self) -> TerrainViewport3D:
        return self._studio_tabs.ensure_viewport_3d()

    def _refresh_active_tool_banner(self, *, push_status: bool = False) -> None:
        self._studio_tabs.refresh_active_tool_banner(push_status=push_status)

    def _show_controls_guide(self) -> None:
        ControlsGuideDialog(self).exec()

    def _sync_viewport_3d_scene(self) -> None:
        self._studio_tabs.sync_viewport_3d_scene()

    def _on_map_view_mode_changed(self, view: str) -> None:
        self._studio_tabs.on_map_view_mode_changed(view)

    def _on_skybox_action_toggled(self, checked: bool) -> None:
        self._studio_tabs.toggle_overlay_flag(skybox=checked)

    def _on_props_action_toggled(self, checked: bool) -> None:
        self._studio_tabs.toggle_overlay_flag(props=checked)

    def _on_2d_overlays_changed(self, flags) -> None:
        self._studio_tabs.on_2d_overlays_changed(flags)

    def _on_3d_overlays_changed(self, flags) -> None:
        self._studio_tabs.on_3d_overlays_changed(flags)

    def _on_2d_tool_changed(self, _tool_value: str) -> None:
        self._studio_tabs.on_2d_tool_changed()

    def _on_3d_tool_changed(self, tool: EditorTool) -> None:
        self._studio_tabs.on_3d_tool_changed(tool)

    def _on_2d_tactical_overlays_changed(self) -> None:
        if self._viewport_3d is not None:
            self._viewport_3d.sync_tactical_overlay_widgets()

    def _on_3d_tactical_overlays_changed(self) -> None:
        self.map_editor.sync_tactical_overlay_widgets()

    def _clear_tactical_overlay_pins(self) -> None:
        self._studio_tabs.clear_tactical_overlay_pins()

    # ------------------------------------------------------------------ Symmetry & Grid Sync

    def _sync_symmetry_from_state(self, *, force: bool = False) -> None:
        self._studio_tabs.sync_symmetry_from_state(force=force)

    def _on_2d_symmetry_changed(self, mode: SymmetryMode) -> None:
        self._studio_tabs.on_symmetry_changed(mode, from_3d=False)

    def _on_3d_symmetry_changed(self, mode: SymmetryMode) -> None:
        self._studio_tabs.on_symmetry_changed(mode, from_3d=True)

    def _symmetry_status_summary(self, requested: SymmetryMode) -> str:
        return self._studio_tabs.symmetry_status_summary(requested)

    def _on_fix_symmetry_requested(self, options: SymmetryFixOptions) -> None:
        self._studio_tabs.on_fix_symmetry_requested(options)

    def _on_2d_snap_changed(self, grid_hu: float) -> None:
        if self._viewport_3d is not None:
            self._viewport_3d.set_snap_grid_hu(grid_hu, emit=False)

    def _on_3d_snap_changed(self, grid_hu: float) -> None:
        self.map_editor.set_snap_grid_hu(grid_hu)

    def _on_minimap_pan(self, world_x: float, world_y: float) -> None:
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            self._viewport_3d.focus_world(world_x, world_y)
        else:
            self.map_editor.pan_to_world(world_x, world_y)

    # ------------------------------------------------------------------ Appearance, Game Dir & Texture Dialogs

    def _request_appearance(self) -> None:
        self._appearance_bridge.request_appearance()

    def _apply_2d_appearance_for_props(self, *, force: bool = False) -> None:
        self._appearance_bridge.apply_2d_appearance_for_props(force=force)

    def wait_for_appearance(self) -> None:
        self._appearance_bridge.wait_for_appearance()

    def _choose_game_dir(self) -> None:
        start = str(self.session.game_dir) if self.session.game_dir is not None else ""
        chosen = QFileDialog.getExistingDirectory(
            self, "Choose the Empires game folder (contains gameinfo.txt)", start
        )
        if not chosen:
            return
        if not self._workspace.validate_game_dir(chosen):
            QMessageBox.warning(self, "Not an Empires game folder", f"{chosen} has no gameinfo.txt.")
            return
        resolved = self._workspace.set_game_dir(chosen)
        if self._settings is not None:
            self._settings.setValue(GAME_DIR_KEY, chosen)
        if self._viewport_3d is not None:
            self._viewport_3d.canvas._game_dir = resolved
            self._sync_viewport_3d_scene()
        self.textures_panel.refresh_catalog()
        self._request_appearance()

    def _open_batch_textures_dialog(self) -> None:
        catalog, thumb_cache = self.textures_panel.catalog_and_cache()
        BatchTexturesDialog(
            self.project_controller,
            catalog=catalog,
            thumbnail_cache=thumb_cache,
            entries=self.textures_panel.usable_entries(),
            game_dir=self.session.game_dir,
            parent=self,
        ).exec()

    def _open_blender_prefabs_dialog(self) -> None:
        if self._blender_prefabs_dialog is not None:
            self._blender_prefabs_dialog.raise_()
            self._blender_prefabs_dialog.activateWindow()
            return
        dlg = BlenderPrefabsDialog(
            self.project_controller,
            service=self._mprefab_service,
            project_dir_provider=lambda: self.session.project_dir,
            parent=self,
        )
        self._blender_prefabs_dialog = dlg
        dlg.message.connect(self.statusBar().showMessage)
        dlg.definition_reloaded.connect(self._on_mprefab_definition_reloaded)
        dlg.place_requested.connect(self._start_mprefab_placement)
        try:
            dlg.exec()
        finally:
            dlg.shutdown()
            if self._blender_prefabs_dialog is dlg:
                self._blender_prefabs_dialog = None
            dlg.deleteLater()

    def _start_mprefab_placement(self, asset_id: str) -> None:
        if self.session.is_vmf_overlay_mode and self.scene_controller.selected_object_ids:
            self.workspace_coordinator.vmf_editing.select_objects(())
            self._vmf_presenter.sync_views(refresh_panel=True)
        self.map_editor.start_mprefab_placement(asset_id)
        if self._viewport_3d is not None:
            self._viewport_3d.start_mprefab_placement(asset_id)
            if self.map_stack.currentWidget() is self._viewport_3d:
                self._viewport_3d.canvas.setFocus()
        else:
            self.map_editor.setFocus()
        self._mprefab_prefetcher.prefetch_state_definitions(
            self.project_controller.draft_state,
            canvas=self._viewport_3d.canvas if self._viewport_3d is not None else None,
        )
        self._refresh_active_tool_banner()
        mode_tag = "VMF scene" if self.session.is_vmf_overlay_mode else "map"
        self.statusBar().showMessage(
            f"Placing Blender prefab {asset_id} in {mode_tag} — click in 2D/3D viewport ([ / ] rotate, Esc cancel)."
        )

    def _on_mprefab_definition_reloaded(self, asset_id: str) -> None:
        defn = next((d for d in self.project_controller.draft_state.mprefab_definitions if d.asset_id == asset_id), None)
        if defn is not None and defn.bundle_path:
            self._mprefab_prefetcher.invalidate_bundle(defn.bundle_path)
            self._mprefab_prefetcher.prefetch_definition(
                defn, force_reload=True, canvas=self._viewport_3d.canvas if self._viewport_3d is not None else None
            )
            if self.session.is_vmf_overlay_mode:
                self._vmf_presenter.selection_presenter.on_mprefab_definition_reloaded(defn)

    def _on_mprefab_model_ready(self, model_path: str, skin: int, parsed: Any, force_replace: bool) -> None:
        if self._closing or self._viewport_3d is None:
            return
        self._mprefab_prefetcher.apply_ready_to_canvas(self._viewport_3d.canvas, model_path, skin, parsed, force_replace)
        self._viewport_3d.canvas.refresh_mprefab_render()
        self._viewport_3d._refresh_tool_overlay()

    # ------------------------------------------------------------------ Declarative View Refresh

    def _refresh(self) -> None:
        self._studio_tabs.refresh_window()

    # ------------------------------------------------------------------ VMF Overlay Presenter Forwarding

    def open_vmf_scene(self, vmf_path: str | Path, *, use_disk_cache: bool = True) -> bool:
        return self._vmf_presenter.open_vmf_scene(vmf_path, use_disk_cache=use_disk_cache)

    def import_bsp_scene(
        self, bsp_path: str | Path, *, output_vmf_path: str | Path | None = None, use_disk_cache: bool = True, **opts: Any,
    ) -> bool:
        return self._vmf_presenter.import_bsp_scene(bsp_path, output_vmf_path=output_vmf_path, use_disk_cache=use_disk_cache, **opts)

    def _open_vmf_scene_dialog(self) -> None:
        self._vmf_presenter.open_vmf_scene_dialog()

    def _import_bsp_scene_dialog(self) -> None:
        self._vmf_presenter.import_bsp_scene_dialog()

    def _export_vmf_scene_dialog(self) -> None:
        self.flush_pending_post_sculpt_sync()
        self._vmf_presenter.export_vmf_scene_dialog()

    def close_vmf_scene(self, *, check_dirty: bool = True) -> bool:
        """Single canonical VMF-close command guarding unsaved overlay/sidecar edits."""
        if self.session.is_vmf_overlay_mode:
            self._vmf_presenter.commit_active_preview(refresh_panel=False)
        plan = self._workspace.plan_close_vmf_scene()
        if not plan.allowed:
            if plan.error_message:
                self.statusBar().showMessage(plan.error_message)
            return False
        if check_dirty and plan.requires_dirty_confirmation:
            if not self._confirm_discard_for_mode(plan.dirty_mode_value):
                return False
        self._vmf_presenter.close_vmf_scene()
        return True

    def _close_vmf_scene(self) -> bool:
        return self.close_vmf_scene(check_dirty=True)

    # ------------------------------------------------------------------ Export, Compile & Generation Forwarding

    def _export_minimap(self) -> None:
        self._export_presenter.export_minimap()

    def _export_terrain_vmf(self) -> None:
        self._export_presenter.export_terrain_vmf()

    def _export_starter_vmf(self) -> None:
        self._export_presenter.export_starter_vmf()

    def _compile_vmf(self) -> None:
        self._export_presenter.compile_vmf()

    def _compile_starter(self) -> None:
        self._export_presenter.compile_starter()

    def _compile_and_play(self) -> None:
        self._export_presenter.compile_and_play()

    def _cancel_compile(self) -> None:
        self._export_presenter.cancel_compile()

    def _open_launch_options_dialog(self) -> None:
        self._export_presenter.open_launch_options_dialog()

    def _launch_map_in_empires(self) -> None:
        self._export_presenter.launch_map_in_empires()

    def _build_cubemaps_via_empires(self) -> None:
        self._export_presenter.build_cubemaps_via_empires()

    def _schedule_auto_terrain_update(self) -> None:
        self._terrain_bridge.schedule_auto_update()

    def _generate_terrain(self, _checked: bool = False, *, auto: bool = False) -> None:
        self._terrain_bridge.generate_terrain(_checked, auto=auto)

    def _walkability_zone_clicked(self, grid_x: int, grid_y: int) -> None:
        ctrl = self.project_controller
        if ctrl.toggle_walkability_zone(grid_x, grid_y) is None:
            if ctrl.terrain_result is not None and ctrl.terrain_result.walkability is not None:
                self.statusBar().showMessage("play area cannot be made unwalkable")
            return
        self.statusBar().showMessage("Walkability zone changed — updating terrain…")
        self._schedule_auto_terrain_update()

    def _compare_seeds(self) -> int | None:
        if not self.terrain_workflow_panel.settings_panel.apply_controls_to_draft():
            return None
        dialog = SeedSweepDialog(self.project_controller.generation_state, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.selected_seed is None:
            return None
        self.project_controller.set_seed(dialog.selected_seed)
        self.statusBar().showMessage(f"Seed set to {dialog.selected_seed}; generate terrain to apply it.")
        return dialog.selected_seed

    # ------------------------------------------------------------------ Document Lifecycle, Undo/Redo & Map Config

    def _selection_changed(self, selection: Selection | None) -> None:
        del selection
        self._refresh_active_tool_banner()

    def _update_route_inspector(self, selection: Selection | None = None) -> None:
        del selection
        self._studio_tabs.update_route_inspector()

    def _persist_project_dir(self) -> None:
        if self._settings is not None and self.session.project_dir is not None:
            self._settings.setValue(PROJECT_DIR_KEY, str(self.session.project_dir))

    def _on_quickstart_draw_manually(self) -> None:
        self.quickstart_overlay.dismiss()
        self.map_editor.set_tool(EditorTool.BE_BASE)
        self.map_editor.setFocus()

    def _new_project(self) -> None:
        if self.session.is_vmf_overlay_mode and not self._confirm_discard_for_mode("vmf_overlay"):
            return
        if not self._confirm_discard_if_dirty():
            return
        self._vmf_presenter.cancel_active_io()
        self._export_presenter.cancel_active_export()
        self._post_sculpt_bridge.cancel_active()
        self._rush_bridge.cancel_active()
        if self.session.is_vmf_overlay_mode:
            self._vmf_presenter.close_vmf_scene()
        self._studio_tabs.command_palette_controller.service.bookmarks.clear_procedural()
        self._workspace.new_project(new_project_state())
        self.map_stack.setCurrentWidget(self.map_editor)
        self.map_editor.set_tool(EditorTool.SELECT)
        self.map_editor._set_selection(None)
        self._clear_tactical_overlay_pins()
        self._sync_symmetry_from_state(force=True)
        self.map_editor.set_view_mode(VIEW_LAYOUT)
        self.map_editor.fit_map()
        self.quickstart_overlay.reset_dismissed()
        self._refresh()

    def _open_qa_scenario(self, identifier: str) -> None:
        if self._terrain_bridge.running or self.io_busy:
            return
        if self.session.is_vmf_overlay_mode and not self._confirm_discard_for_mode("vmf_overlay"):
            return
        if not self._confirm_discard_if_dirty():
            return
        self._vmf_presenter.cancel_active_io()
        self._export_presenter.cancel_active_export()
        self._post_sculpt_bridge.cancel_active()
        self._rush_bridge.cancel_active()
        if self.session.is_vmf_overlay_mode:
            self._vmf_presenter.close_vmf_scene()
        try:
            self._workspace.open_qa_scenario(identifier)
        except (CoreError, OSError, ValueError) as error:
            QMessageBox.critical(self, "QA scenario could not be loaded", str(error))
            return
        self.map_editor.set_tool(EditorTool.SELECT)
        self.map_editor._set_selection(None)
        self._sync_symmetry_from_state(force=True)
        self.statusBar().showMessage(
            f"Loaded {identifier} from data configuration; generating its flat terrain. "
            "Build regions remain candidates until Empires accepts native placement."
        )
        self._generate_terrain()

    def open_project_file(self, path: str | Path) -> bool:
        try:
            self._vmf_presenter.cancel_active_io()
            self._export_presenter.cancel_active_export()
            self._post_sculpt_bridge.cancel_active()
            self._rush_bridge.cancel_active()
            if self.session.is_vmf_overlay_mode:
                self._vmf_presenter.close_vmf_scene()
            self._studio_tabs.command_palette_controller.service.bookmarks.clear_procedural()
            self._workspace.open_project(path)
            self._persist_project_dir()
            self.map_editor.set_tool(EditorTool.SELECT)
            self.map_editor._set_selection(None)
            self._clear_tactical_overlay_pins()
            self._sync_symmetry_from_state(force=True)
            return True
        except (CoreError, OSError, ValueError) as error:
            QMessageBox.critical(self, "Open failed", str(error))
            return False

    def _confirm_discard_for_mode(self, dirty_mode_value: str | None) -> bool:
        if dirty_mode_value is None:
            return True
        if dirty_mode_value == "vmf_overlay":
            if not self.session.is_vmf_overlay_dirty:
                return True
            answer = QMessageBox.warning(
                self,
                "Unsaved VMF overlay changes",
                "The current VMF overlay has unsaved changes.",
                QMessageBox.StandardButton.Save
                | QMessageBox.StandardButton.Discard
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save,
            )
            if answer == QMessageBox.StandardButton.Save:
                return self._save_project()
            return answer == QMessageBox.StandardButton.Discard
        return self._confirm_discard_if_dirty()

    def open_workspace_file(
        self,
        path: str | Path,
        *,
        interactive_bsp: bool = False,
        check_dirty: bool = True,
    ) -> bool:
        """Unified Open/Drop entrypoint delegating format, dirty, and mode routing to ``WorkspaceCoordinator``."""
        plan = self._workspace.plan_open_file(path)
        if not plan.supported:
            if plan.error_message:
                self.statusBar().showMessage(plan.error_message)
                if self.isVisible():
                    QMessageBox.warning(self, "Cannot open file", plan.error_message)
            return False
        if check_dirty and plan.requires_dirty_confirmation:
            if not self._confirm_discard_for_mode(plan.dirty_mode_value):
                return False
        if plan.kind == "project_json":
            return self.open_project_file(plan.path)
        if plan.kind == "vmf_scene":
            return self.open_vmf_scene(plan.path)
        if plan.kind == "bsp_scene":
            if interactive_bsp:
                self._vmf_presenter.import_bsp_scene_dialog(plan.path)
                return True
            return self.import_bsp_scene(plan.path)
        if plan.kind == "sidecar_json":
            try:
                applied = self._workspace.load_vmf_sidecar(plan.path)
                self._vmf_presenter.sync_views(refresh_panel=True)
                self.statusBar().showMessage(applied.status_message)
                return True
            except Exception as error:
                QMessageBox.critical(self, "Overlay load failed", str(error))
                return False
        return False

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt API name
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            paths = [u.toLocalFile() for u in mime.urls() if u.isLocalFile()]
            if self._workspace.select_dropped_file(paths) is not None:
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt API name
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            paths = [u.toLocalFile() for u in mime.urls() if u.isLocalFile()]
            chosen = self._workspace.select_dropped_file(paths, require_existing_file=True)
            if chosen is not None:
                event.acceptProposedAction()
                self.open_workspace_file(chosen, interactive_bsp=True)
                return
        event.ignore()

    def _open_project(self) -> None:
        proj_dir = self.session.project_dir
        start_dir = str(proj_dir) if proj_dir is not None and proj_dir.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Mapire Project or Source Map",
            start_dir,
            UNIFIED_OPEN_FILE_FILTER,
        )
        if path:
            self.open_workspace_file(path, interactive_bsp=True)

    def _save_project(self) -> bool:
        self.flush_pending_post_sculpt_sync()
        if self.session.is_vmf_overlay_mode:
            try:
                saved = self._workspace.save()
                self._vmf_presenter.sync_views(refresh_panel=True)
                self.statusBar().showMessage(saved.status_message)
                return True
            except Exception as error:
                QMessageBox.critical(self, "Overlay save failed", str(error))
                return False
        if self.session.project_path is None:
            return self._save_project_as()
        self._flush_pending_map_config()
        try:
            saved = self._workspace.save()
        except (CoreError, OSError, ValueError) as error:
            QMessageBox.critical(self, "Save failed", str(error))
            return False
        self._persist_project_dir()
        self.statusBar().showMessage(saved.status_message)
        self._refresh()
        return True

    def _save_project_as(self) -> bool:
        self.flush_pending_post_sculpt_sync()
        self._flush_pending_map_config()
        proj_dir = self.session.project_dir
        suggested_name = self._workspace.suggested_project_filename()
        start_path = (
            str(proj_dir / suggested_name)
            if proj_dir is not None and proj_dir.is_dir()
            else suggested_name
        )
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Mapire Project",
            start_path,
            "Mapire Project (*.json);;All files (*)",
        )
        if not path:
            return False
        target = Path(path)
        if not target.suffix and (
            not selected_filter or selected_filter.startswith(("Mapire Project", "V2 Project"))
        ):
            target = target.with_suffix(".json")
            if not confirm_overwrite_dialog(self, target):
                return False
        try:
            saved = self._workspace.save(target)
        except (CoreError, OSError, ValueError) as error:
            QMessageBox.critical(self, "Save failed", str(error))
            return False
        self._persist_project_dir()
        self.statusBar().showMessage(saved.status_message)
        self._refresh()
        return True

    def _commit_active_sculpt_before_history(self) -> None:
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            self._viewport_3d.commit_active_sculpt()
        else:
            self.map_editor.commit_active_sculpt()

    def has_active_drag_gesture(self) -> bool:
        """Return True while any continuous 2D/3D drag, gizmo, or marquee gesture is active."""
        return self._studio_tabs.has_active_drag_gesture()

    def _undo(self) -> None:
        if self.has_active_drag_gesture():
            return
        self._commit_active_sculpt_before_history()
        if self.session.is_vmf_overlay_mode:
            if self._vmf_presenter.undo_overlay_edit():
                self.statusBar().showMessage("Undid VMF overlay edit")
            return
        self._workspace.undo()
        if self.project_controller.terrain_generation_pending:
            self._schedule_auto_terrain_update()

    def _redo(self) -> None:
        if self.has_active_drag_gesture():
            return
        self._commit_active_sculpt_before_history()
        if self.session.is_vmf_overlay_mode:
            if self._vmf_presenter.redo_overlay_edit():
                self.statusBar().showMessage("Redid VMF overlay edit")
            return
        self._workspace.redo()
        if self.project_controller.terrain_generation_pending:
            self._schedule_auto_terrain_update()

    def _duplicate_selection(self) -> None:
        if self.has_active_drag_gesture():
            return
        if self.session.is_vmf_overlay_mode:
            self._vmf_presenter.on_duplicate_selected()
            return
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            self._viewport_3d._duplicate_selected_3d()
        else:
            self.map_editor._duplicate_selection()

    def has_clipboard_items(self) -> bool:
        return self._studio_tabs.has_clipboard_items()

    def copy_selection(self, *, from_shortcut: bool = True) -> bool:
        return self._studio_tabs.copy_selection(from_shortcut=from_shortcut)

    def paste_clipboard_at(self, world_xyz: tuple[float, float, float] | None = None) -> bool:
        return self._studio_tabs.paste_clipboard_at(world_xyz)

    def _on_map_config_edited(self, text: str) -> None:
        self._workspace.stage_pending_map_config(text)
        self._map_config_timer.start()

    def _flush_pending_map_config(self) -> None:
        if self._map_config_timer.isActive():
            self._map_config_timer.stop()
        err = self._workspace.flush_pending_map_config()
        if err is not None:
            self.statusBar().showMessage(err)

    def _analyze(self) -> None:
        self.project_controller.recompute_analysis()
        self.statusBar().showMessage("Analysis updated")

    def _fit_map(self) -> None:
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            self._viewport_3d.reset_overview()
        else:
            self.map_editor.fit_map()

    # ------------------------------------------------------------------ Dirty Prompt & Shutdown

    def _confirm_discard_if_dirty(self) -> bool:
        if not self.project_controller.dirty:
            return True
        answer = QMessageBox.warning(
            self,
            "Unsaved changes",
            "The current project has unsaved changes.",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Save,
        )
        if answer == QMessageBox.StandardButton.Save:
            if self.session.is_vmf_overlay_mode:
                self._vmf_presenter.close_vmf_scene()
            return self._save_project()
        return answer == QMessageBox.StandardButton.Discard

    def _shutdown_background_workers(self) -> None:
        if self._workers_shut_down:
            return
        self._workers_shut_down = True
        self._closing = True
        application = QApplication.instance()
        if application is not None:
            try:
                application.aboutToQuit.disconnect(self._shutdown_background_workers)
            except (RuntimeError, TypeError):
                pass
        if self._destroyed_handler is not None and shiboken6.isValid(self):
            try:
                self.destroyed.disconnect(self._destroyed_handler)
            except (RuntimeError, TypeError):
                pass
            self._destroyed_handler = None
        if shiboken6.isValid(self._map_config_timer):
            self._map_config_timer.stop()
        if shiboken6.isValid(self.minimap_dock):
            self.minimap_dock.shutdown()
        self._notifier.shutdown()
        if shiboken6.isValid(self.map_editor):
            self.map_editor._stop_appearance_fade()
            self.map_editor.cleanup_scene_renderer()
        if self._viewport_3d is not None and shiboken6.isValid(self._viewport_3d):
            self._viewport_3d.shutdown()
        if shiboken6.isValid(self.vmf_inspector_panel):
            self.vmf_inspector_panel.shutdown()
        for sub in (self._terrain_bridge, self._vmf_presenter, self._export_presenter, self._appearance_bridge, self._post_sculpt_bridge, self._rush_bridge, self._mprefab_prefetcher):
            sub.shutdown()
        if self._blender_prefabs_dialog is not None and shiboken6.isValid(self._blender_prefabs_dialog):
            self._blender_prefabs_dialog.shutdown()
        if shiboken6.isValid(self.skybox_panel):
            self.skybox_panel.wait_for_shutdown()
        if shiboken6.isValid(self.textures_panel):
            self.textures_panel.wait_for_shutdown()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._confirm_discard_if_dirty():
            self._shutdown_background_workers()
            self.project_controller.unsubscribe(self._on_controller_changed)
            self._workspace.dispose()
            event.accept()
        else:
            event.ignore()
