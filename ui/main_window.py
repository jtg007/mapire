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
    QMainWindow,
    QMessageBox,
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
from .mprefab_window_bridge import MprefabWindowBridge
from .mprefab_worker import MprefabModelPrefetcher
from .inspector_ui import (
    BaseInspector,
    JunctionInspector,
    ResourceInspector,
    RouteInspector,
)
from .main_window_chrome import (
    assemble_central_workspace_splitter,
    build_main_window_actions,
    confirm_overwrite_dialog,
    populate_menus_and_toolbar,
    prompt_discard_unsaved_dialog,
    read_persisted_workspace_settings,
    setup_status_bar_tool_chrome,
)
from .main_window_file_ops import (
    choose_game_dir as _choose_game_dir_op,
    compare_seeds_dialog as _compare_seeds_dialog_op,
    confirm_discard_for_mode as _confirm_discard_for_mode_op,
    confirm_discard_if_dirty as _confirm_discard_if_dirty_op,
    new_blank_vmf_action as _new_blank_vmf_action_op,
    new_project_action as _new_project_action_op,
    open_batch_textures_dialog as _open_batch_textures_dialog_op,
    open_project_dialog as _open_project_dialog_op,
    open_project_file_action as _open_project_file_action_op,
    open_qa_scenario_action as _open_qa_scenario_action_op,
    save_project_action as _save_project_action_op,
    save_project_as_dialog as _save_project_as_dialog_op,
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
from .studio_live_bridge import StudioLiveBridge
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

        stored_project_dir, stored_profile, stored_launch_json = read_persisted_workspace_settings(
            settings,
            project_dir_key=PROJECT_DIR_KEY,
            compile_profile_key=COMPILE_PROFILE_KEY,
            launch_options_key=LAUNCH_OPTIONS_KEY,
        )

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
        self._mprefab_window_bridge = MprefabWindowBridge(self)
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
        self._live_bridge = StudioLiveBridge(self)
        self.mcp_live_hud.bind_bridge(self._live_bridge, self)

    # ------------------------------------------------------------------ Stateless Facade Properties

    @property
    def live_bridge(self) -> StudioLiveBridge:
        return self._live_bridge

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

        self.main_splitter = assemble_central_workspace_splitter(
            self,
            self.tool_rail,
            self.map_stack,
            self.right_splitter,
            workflow_tabs,
            min_sidebar_width_px=STUDIO_MIN_SIDEBAR_WIDTH_PX,
        )
        self._studio_tabs.apply_initial_sidebar_width()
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
        _choose_game_dir_op(self, file_dialog_cls=QFileDialog, game_dir_key=GAME_DIR_KEY)

    def _open_batch_textures_dialog(self) -> None:
        _open_batch_textures_dialog_op(self)

    def _open_blender_prefabs_dialog(self) -> None:
        self._mprefab_window_bridge.open_blender_prefabs_dialog()

    def _start_mprefab_placement(self, asset_id: str) -> None:
        self._mprefab_window_bridge.start_mprefab_placement(asset_id)

    def _on_mprefab_definition_reloaded(self, asset_id: str) -> None:
        self._mprefab_window_bridge.on_mprefab_definition_reloaded(asset_id)

    def _on_mprefab_model_ready(self, model_path: str, skin: int, parsed: Any, force_replace: bool) -> None:
        self._mprefab_window_bridge.on_mprefab_model_ready(model_path, skin, parsed, force_replace)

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

    def _new_blank_vmf_dialog(self) -> None:
        _new_blank_vmf_action_op(self)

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
        return _compare_seeds_dialog_op(self, seed_sweep_dialog_cls=SeedSweepDialog)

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
        _new_project_action_op(self)

    def _open_qa_scenario(self, identifier: str) -> None:
        _open_qa_scenario_action_op(self, identifier)

    def open_project_file(self, path: str | Path) -> bool:
        return _open_project_file_action_op(self, path)

    def _confirm_discard_for_mode(self, dirty_mode_value: str | None) -> bool:
        return _confirm_discard_for_mode_op(self, dirty_mode_value)

    def open_workspace_file(
        self,
        path: str | Path,
        *,
        interactive_bsp: bool = False,
        check_dirty: bool = True,
    ) -> bool:
        """Unified Open/Drop entrypoint delegating format, dirty, and mode routing to ``WorkspaceCoordinator``."""
        return self._mprefab_window_bridge.open_workspace_file(
            path,
            interactive_bsp=interactive_bsp,
            check_dirty=check_dirty,
        )

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._mprefab_window_bridge.handle_drag_enter(event)

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt API name
        self._mprefab_window_bridge.handle_drop(event)

    def _open_project(self) -> None:
        _open_project_dialog_op(self, file_dialog_cls=QFileDialog)

    def _save_project(self) -> bool:
        return _save_project_action_op(self)

    def _save_project_as(self) -> bool:
        return _save_project_as_dialog_op(self, file_dialog_cls=QFileDialog)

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
        return _confirm_discard_if_dirty_op(self)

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
        for sub in (self._live_bridge, self._terrain_bridge, self._vmf_presenter, self._export_presenter, self._appearance_bridge, self._post_sculpt_bridge, self._rush_bridge, self._mprefab_prefetcher, self._mprefab_window_bridge):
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
