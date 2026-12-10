"""Thin Qt view shell around WorkspaceCoordinator and EditorSession (Stage 6c).

``MainWindow`` owns zero domain, document, artifact, or compile side caches and
imports zero ``source.*`` or ``tools.*`` modules directly.  All active session
state, mode switching, undo/redo/dirty/save routing, and revision-bound export/
compile/preview caches reside exclusively in :class:`WorkspaceCoordinator` and
:class:`EditorSession`.
"""

from __future__ import annotations

from dataclasses import replace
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
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core import CoreError, SymmetryFixOptions, SymmetryMode, resolve_symmetry_mode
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
from .branding import mapire_icon
from .building_visualizer_tool import BuildingVisualizerState
from .compile_worker import CompileWorker
from .editor_session import EditorSession
from .export_compile_presenter import ExportCompilePresenter
from .inspector_ui import (
    BaseInspector,
    JunctionInspector,
    ResourceInspector,
    RouteInspector,
)
from .main_window_chrome import (
    build_main_window_actions, confirm_overwrite_dialog, format_fix_symmetry_outcome_message,
    format_status_bar_tool_hint, format_symmetry_measurement_summary,
    format_vmf_overlay_tool_banner_html, populate_menus_and_toolbar,
    setup_status_bar_tool_chrome, sync_workspace_tool_availability,
)
from .map_editor import MapEditor
from .map_overlay import ControlsGuideDialog, MapToolPalette, VIEW_3D, VIEW_LAYOUT
from .minimap_dock import MinimapDockController, MinimapPanel, MinimapPreviewWidget
from .notifications import DesktopNotifier
from .post_sculpt_worker import PostSculptRefreshBridge
from .project_controller import ProjectController, new_project_state
from .rush_timing_worker import RushTimingViewBridge
from .scene_controller import SceneController
from .seed_sweep_dialog import SeedSweepDialog
from .selection_context_bar import BuildPlotInlineEditor, PropZoneInlineEditor, SelectionContextBar
from .simple_mode import MapCheckPanel, map_check_items
from .skybox_panel import SkyboxPanel
from .terrain_generation_bridge import TerrainGenerationViewBridge
from .terrain_panel import TerrainAnalysisPanel, TerrainWorkflowPanel
from .terrain_worker import TerrainStageAResult, TerrainWorkflowWorker
from .textures_panel import TexturesPanel
from .tools import EditorTool, Selection
from .viewport_3d import TerrainViewport3D
from .vmf_inspector_panel import VmfInspectorPanel
from .vmf_overlay_presenter import VmfOverlayViewPresenter
from .workspace_coordinator import WorkspaceCoordinator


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
        self._closing = False
        self._workers_shut_down = False
        self._destroyed_handler: Callable[..., None] | None = None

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
        self.textures_panel.wait_for_catalog()

    def flush_pending_post_sculpt_sync(self) -> None:
        """Commit any active sculpt drag and synchronously materialize deferred post-sculpt views & GPU assets."""
        self._commit_active_sculpt_before_history()
        flushed = self._post_sculpt_bridge.flush_sync()
        if flushed and not self._closing:
            self._refresh()

    # ------------------------------------------------------------------ UI Assembly

    def _build_ui(self) -> None:
        self._expert_menu_action = populate_menus_and_toolbar(
            self,
            self._actions,
            product_name=self._release_info.product_name,
            qa_scenarios=self._workspace.list_qa_scenarios(),
            on_open_qa_scenario=self._open_qa_scenario,
        )

        workflow_tabs = QTabWidget(self)
        workflow_tabs.setDocumentMode(True)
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
        self.analysis_panel = AnalysisPanel(self)
        self.terrain_workflow_panel = TerrainWorkflowPanel(
            self.project_controller,
            self,
            minimap_panel=self.minimap_panel,
            game_dir_provider=lambda: self.session.game_dir,
        )
        self.terrain_analysis_panel = TerrainAnalysisPanel(self)
        self.artifacts_panel = ArtifactsPanel(self)
        self.map_check_panel = MapCheckPanel(self)
        self.vmf_inspector_panel = VmfInspectorPanel(
            self,
            catalog_entries=self._workspace.vmf_editing.placeable_catalog(),
        )
        self.vmf_inspector_panel.hide()
        self.skybox_panel = SkyboxPanel(self.project_controller, self)
        self.skybox_panel.message.connect(self.statusBar().showMessage)
        self.textures_panel = TexturesPanel(
            self.project_controller,
            game_dir_provider=lambda: self.session.game_dir,
            parent=self,
        )
        self.textures_panel.batch_requested.connect(self._open_batch_textures_dialog)
        self.textures_panel.message.connect(self.statusBar().showMessage)

        self.tool_rail = MapToolPalette(self, labeled=True, collapsible=True)
        self.tool_rail.tool_selected.connect(self.map_editor.set_tool)
        self.map_stack = QStackedWidget(self)
        self.map_stack.addWidget(self.map_editor)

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
            cancel_terrain_generation=self._terrain_bridge.cancel_active, is_closing=lambda: self._closing,
        )
        self._vmf_presenter.connect_signals()

        self.terrain_workflow_panel.generate_requested.connect(self._generate_terrain)
        self.terrain_workflow_panel.export_minimap_requested.connect(self._export_minimap)
        self.terrain_workflow_panel.export_vmf_requested.connect(self._export_terrain_vmf)
        self.terrain_workflow_panel.export_starter_vmf_requested.connect(self._export_starter_vmf)
        self.terrain_workflow_panel.compile_requested.connect(self._compile_vmf)
        self.terrain_workflow_panel.compile_starter_requested.connect(self._compile_starter)
        self.terrain_workflow_panel.cancel_compile_requested.connect(self._cancel_compile)
        self.terrain_workflow_panel.launch_empires_requested.connect(self._launch_map_in_empires)
        self.terrain_workflow_panel.launch_options_requested.connect(self._open_launch_options_dialog)
        self.terrain_workflow_panel.build_cubemaps_requested.connect(self._build_cubemaps_via_empires)
        self.terrain_workflow_panel.compile_profile_changed.connect(
            self._export_presenter.on_compile_profile_changed
        )
        self.artifacts_panel.map_config_changed.connect(self._on_map_config_edited)
        self.artifacts_panel.launch_options_requested.connect(self._open_launch_options_dialog)
        self.artifacts_panel.build_cubemaps_requested.connect(self._build_cubemaps_via_empires)
        self.terrain_workflow_panel.set_compile_profile(self.session.compile_profile)
        self.terrain_workflow_panel.walkability_zone_clicked.connect(self._walkability_zone_clicked)
        self.terrain_workflow_panel.compare_variants_requested.connect(self._compare_seeds)
        self.terrain_workflow_panel.vegetation_changed.connect(
            lambda: self._schedule_auto_terrain_update()
        )
        self.terrain_workflow_panel.random_variant_applied.connect(
            self._terrain_bridge.on_random_variant_applied
        )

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

        self.map_editor.set_embedded_palette_visible(False)
        self.map_editor.set_external_banner_active(True)
        self.map_editor.selection_changed.connect(self._selection_changed)
        self.map_editor.message.connect(self.statusBar().showMessage)
        self.map_editor.context_changed.connect(self._refresh_active_tool_banner)
        self.map_editor.layout_edited.connect(lambda: self._schedule_auto_terrain_update())
        self.map_editor.view_mode_changed.connect(self._on_map_view_mode_changed)
        self.map_editor.overlays_changed.connect(self._on_2d_overlays_changed)
        self.map_editor.tool_changed.connect(self._on_2d_tool_changed)
        self.map_editor.layers_bar.symmetry_changed.connect(self._on_2d_symmetry_changed)
        self.map_editor.layers_bar.fix_symmetry_requested.connect(self._on_fix_symmetry_requested)
        self.map_editor.layers_bar.set_symmetry_status_provider(self._symmetry_status_summary)
        self.map_editor.layers_bar.snap_changed.connect(self._on_2d_snap_changed)
        self.map_editor.viewport_changed.connect(self.minimap_widget.set_viewport_bounds)
        self.minimap_widget.pan_requested.connect(self._on_minimap_pan)

        workflow_tabs.addTab(self._scrollable(self.terrain_workflow_panel), "Terrain")
        workflow_tabs.addTab(self._scrollable(self.map_check_panel), "Map check")
        workflow_tabs.addTab(self._scrollable(self.analysis_panel), "Layout Analysis")
        workflow_tabs.addTab(self._scrollable(self.terrain_analysis_panel), "Terrain Analysis")
        workflow_tabs.addTab(self.skybox_panel, "Sky && light")
        workflow_tabs.addTab(self._scrollable(self.textures_panel), "Textures")
        workflow_tabs.addTab(self._scrollable(self.artifacts_panel), "Export / Test")
        self._expert_tab_indices = (2, 3, 6)

        workspace_row = QWidget(self)
        workspace_layout = QHBoxLayout(workspace_row)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(0)
        workspace_layout.addWidget(self.tool_rail, 0)
        workspace_layout.addWidget(self.map_stack, 1)

        workflow_tabs.setMinimumWidth(400)
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(1)
        splitter.addWidget(workspace_row)
        splitter.addWidget(self.right_splitter)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setChildrenCollapsible(False)
        self.main_splitter = splitter

        central = QWidget(self)
        central_layout = QHBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)
        central_layout.addWidget(splitter, 1)
        self.setCentralWidget(central)
        self.status_tool_hint_label, self.status_guide_button = setup_status_bar_tool_chrome(
            self, self._show_controls_guide
        )
        self.statusBar().showMessage(f"Ready — {self._release_info.product_name}")
        self.terrain_workflow_panel.settings_panel.binding_error.connect(self.statusBar().showMessage)
        self._refresh_active_tool_banner()

    def _scrollable(self, widget: QWidget) -> QScrollArea:
        area = QScrollArea(self)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(widget)
        return area

    # ------------------------------------------------------------------ Mode, Chrome & Viewport Sync

    def _sync_minimap_panel_action(self, visible: bool) -> None:
        action = self._actions.get("minimap_panel")
        if action is not None and action.isChecked() != bool(visible):
            action.blockSignals(True)
            action.setChecked(bool(visible))
            action.blockSignals(False)

    def _on_minimap_panel_action_toggled(self, checked: bool) -> None:
        self.minimap_dock.set_panel_visible(bool(checked))

    def set_expert_mode(self, expert: bool) -> None:
        expert = bool(expert)
        action = self._actions["expert_mode"]
        if action.isChecked() != expert:
            action.blockSignals(True)
            action.setChecked(expert)
            action.blockSignals(False)
        self._expert_menu_action.setVisible(expert)
        for index in self._expert_tab_indices:
            self.workflow_tabs.setTabVisible(index, expert)
        self.terrain_workflow_panel.set_expert_mode(expert)
        self.skybox_panel.set_expert_mode(expert)
        self.textures_panel.set_expert_mode(expert)
        total = max(self.main_splitter.width(), self.width() - 12, 900)
        column = 700 if expert else 470
        self.main_splitter.setSizes([total - column, column])
        self.minimap_dock.set_expert_mode(expert)
        sync_workspace_tool_availability(self.tool_rail, self.map_editor, self._viewport_3d, self.session.allowed_editor_tools())
        if self._settings is not None:
            self._settings.setValue(EXPERT_MODE_KEY, expert)
        self.statusBar().showMessage(
            "Expert mode on – every raw setting is visible."
            if expert
            else "Simple mode – draw bases, routes and resources, pick a landscape, generate."
        )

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
        if self._viewport_3d is None:
            vp = TerrainViewport3D(self.project_controller, self)
            vp.set_defer_sculpt_views(True)
            vp.set_embedded_palette_visible(False)
            vp.set_external_banner_active(True)
            vp.view_selected.connect(lambda view: self.map_editor.set_view_mode(view, user=True))
            vp.overlays_changed.connect(self._on_3d_overlays_changed)
            vp.tool_changed.connect(self._on_3d_tool_changed)
            vp.selection_changed.connect(self._selection_changed)
            vp.symmetry_changed.connect(self._on_3d_symmetry_changed)
            vp.fix_symmetry_requested.connect(self._on_fix_symmetry_requested)
            vp.fix_symmetry_button.set_status_provider(self._symmetry_status_summary)
            vp.snap_changed.connect(self._on_3d_snap_changed)
            vp.message.connect(self.statusBar().showMessage)
            vp.context_changed.connect(self._refresh_active_tool_banner)
            vp.layout_edited.connect(lambda: self._schedule_auto_terrain_update())
            vp.viewport_changed.connect(self.minimap_widget.set_viewport_bounds)
            self._vmf_presenter.connect_viewport_3d(vp)
            vp.set_tool(self.map_editor.current_tool, emit=False)
            vp.set_symmetry_mode(self.map_editor.symmetry_mode, emit=False)
            vp.set_snap_grid_hu(self.map_editor.snap_grid_hu, emit=False)
            vp.set_tactical_overlay_states(
                self._building_visualizer_state,
                self._artillery_range_state,
            )
            vp.tactical_overlays_changed.connect(self._on_3d_tactical_overlays_changed)
            if self.session.game_dir is not None:
                vp.canvas._game_dir = self.session.game_dir
            self.map_stack.addWidget(vp)
            self._viewport_3d = vp
            cache = self.session.appearance_cache
            if cache.rgb_3d is not None and cache.terrain_ref is self.project_controller.terrain_result:
                vp.set_appearance_rgb(cache.rgb_3d, cache.terrain_ref)
        return self._viewport_3d

    def _refresh_active_tool_banner(self, *, push_status: bool = False) -> None:
        is_3d = self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d
        if self.session.is_vmf_overlay_mode:
            tool = self.map_editor.current_tool
            bar = (
                self._viewport_3d.tool_options_bar
                if (is_3d and self._viewport_3d is not None)
                else self.map_editor.tool_options_bar
            )
            html = format_vmf_overlay_tool_banner_html(
                tool,
                is_3d=is_3d,
                tool_options_bar=bar,
                building_visualizer_state=self._building_visualizer_state,
            )
            gesture = False
        elif is_3d and self._viewport_3d is not None:
            tool, html, gesture = self._viewport_3d.active_context()
        else:
            tool, html, gesture = self.map_editor.active_context()
        self.tool_rail.set_current(tool)
        hint = format_status_bar_tool_hint(tool, html, is_3d=is_3d, gesture_active=gesture)
        self.status_tool_hint_label.setText(hint)
        if push_status:
            self.statusBar().showMessage(hint)

    def _exit_active_tool(self) -> None:
        self.map_editor.cancel_vmf_zone_draw()
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            self._viewport_3d.handle_escape()
        else:
            self.map_editor.handle_escape()
        self._refresh_active_tool_banner(push_status=True)

    def _show_controls_guide(self) -> None:
        ControlsGuideDialog(self).exec()

    def _sync_viewport_3d_scene(self) -> None:
        if self._viewport_3d is None:
            return
        vmf_backend = self.scene_controller.vmf_backend
        if vmf_backend is not None:
            prev_key = self.session.last_synced_viewport_3d_key
            same_vmf = (
                prev_key is not None
                and len(prev_key) >= 2
                and prev_key[0] == "vmf"
                and getattr(prev_key[1], "target", None) is vmf_backend
            )
            self._viewport_3d.set_scene_backend(
                vmf_backend,
                self.scene_controller.enabled_inspection_layers,
                reset_camera=not same_vmf,
                selected_object_id=self.scene_controller.selected_object_id,
                selected_object_ids=self.scene_controller.selected_object_ids,
                preview_package=self.session.vmf_preview_package,
            )
            self.session.mark_viewport_3d_synced()
            return
        if self.session.is_viewport_3d_synced:
            return
        self.session.mark_viewport_3d_synced()
        if self._viewport_3d.canvas._scene_backend is not None:
            self._viewport_3d.set_scene_backend(None)
        self._viewport_3d.set_scene(
            self.project_controller.state,
            self.project_controller.terrain_result,
            self.map_editor.overlay_flags,
        )

    def _on_map_view_mode_changed(self, view: str) -> None:
        has_3d = self.project_controller.terrain_result is not None or self.session.is_vmf_overlay_mode
        if view == VIEW_3D and has_3d:
            self.map_editor.commit_active_sculpt()
            vp = self._ensure_viewport_3d()
            vp.set_tool(self.map_editor.current_tool, emit=False)
            vp.tool_options_bar.sync_sculpt_options_from(self.map_editor.tool_options_bar)
            vp.set_symmetry_mode(self.map_editor.symmetry_mode, emit=False)
            vp.set_snap_grid_hu(self.map_editor.snap_grid_hu, emit=False)
            vp.set_overlay_flags(self.map_editor.overlay_flags)
            self._sync_viewport_3d_scene()
            if vp.has_deferred_gpu_grass() and not self._terrain_bridge.running:
                self._post_sculpt_bridge.schedule_refresh(include_3d_gpu=True)
            self.map_stack.setCurrentWidget(vp)
            vp.view_switch.set_view(VIEW_3D, True)
            vp._emit_minimap_box()
            vp.canvas.setFocus()
        else:
            if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
                self._viewport_3d.commit_active_sculpt()
                self.map_editor.tool_options_bar.sync_sculpt_options_from(self._viewport_3d.tool_options_bar)
            self.map_stack.setCurrentWidget(self.map_editor)
            self.map_editor._emit_viewport_bounds()
            self.map_editor.setFocus()
        self._update_route_inspector()
        self._refresh_active_tool_banner()

    def _sync_skybox_action(self, enabled: bool) -> None:
        act = self._actions.get("skybox")
        if act is not None and act.isChecked() != bool(enabled):
            act.blockSignals(True)
            act.setChecked(bool(enabled))
            act.blockSignals(False)

    def _sync_props_action(self, enabled: bool) -> None:
        act = self._actions.get("props")
        if act is not None and act.isChecked() != bool(enabled):
            act.blockSignals(True)
            act.setChecked(bool(enabled))
            act.blockSignals(False)

    def _on_skybox_action_toggled(self, checked: bool) -> None:
        new_flags = replace(self.map_editor.overlay_flags, skybox=bool(checked))
        self.map_editor.set_overlay_flags(new_flags)
        if self._viewport_3d is not None:
            self._viewport_3d.set_overlay_flags(new_flags)

    def _on_props_action_toggled(self, checked: bool) -> None:
        new_flags = replace(self.map_editor.overlay_flags, props=bool(checked))
        self.map_editor.set_overlay_flags(new_flags)
        if self._viewport_3d is not None:
            self._viewport_3d.set_overlay_flags(new_flags)

    def _on_2d_overlays_changed(self, flags) -> None:
        self._sync_skybox_action(bool(flags.skybox))
        self._sync_props_action(bool(flags.props))
        self._apply_2d_appearance_for_props()
        self.minimap_widget.update()
        if self._viewport_3d is not None:
            self._viewport_3d.set_overlay_flags(flags)

    def _on_3d_overlays_changed(self, flags) -> None:
        self._sync_skybox_action(bool(flags.skybox))
        self._sync_props_action(bool(flags.props))
        self.map_editor.set_overlay_flags(flags)
        self.minimap_widget.update()

    def _on_2d_tool_changed(self, _tool_value: str) -> None:
        self.tool_rail.set_current(self.map_editor.current_tool)
        if self._viewport_3d is not None:
            self._viewport_3d.set_tool(self.map_editor.current_tool, emit=False)
        self._refresh_active_tool_banner(push_status=True)

    def _on_3d_tool_changed(self, tool: EditorTool) -> None:
        self.tool_rail.set_current(tool)
        self.map_editor.set_tool(tool)
        self._refresh_active_tool_banner(push_status=True)

    def _on_2d_tactical_overlays_changed(self) -> None:
        if self._viewport_3d is not None:
            self._viewport_3d.sync_tactical_overlay_widgets()

    def _on_3d_tactical_overlays_changed(self) -> None:
        self.map_editor.sync_tactical_overlay_widgets()

    def _clear_tactical_overlay_pins(self) -> None:
        self._building_visualizer_state.clear_pins()
        self._building_visualizer_state.invalidate_cache()
        self._artillery_range_state.clear_pins()
        self._artillery_range_state.invalidate_cache()
        self.map_editor.sync_tactical_overlay_widgets()
        if self._viewport_3d is not None:
            self._viewport_3d.sync_tactical_overlay_widgets()

    # ------------------------------------------------------------------ Symmetry & Grid Sync

    def _sync_symmetry_from_state(self, *, force: bool = False) -> None:
        key = (self.project_controller.document_revision, self.project_controller.state.symmetry_mode)
        if not force and key == self.session.last_synced_symmetry_key:
            return
        self.session.mark_symmetry_synced()
        mode = self.project_controller.state.symmetry_mode
        if self.map_editor.symmetry_mode is not mode:
            self.map_editor.set_symmetry_mode(mode)
        if self._viewport_3d is not None and self._viewport_3d.symmetry_mode is not mode:
            self._viewport_3d.set_symmetry_mode(mode, emit=False)

    def _on_2d_symmetry_changed(self, mode: SymmetryMode) -> None:
        if self._viewport_3d is not None:
            self._viewport_3d.set_symmetry_mode(mode, emit=False)
        if self.session.is_procedural_mode:
            self.project_controller.set_symmetry_mode(mode)
            self.session.mark_symmetry_synced()

    def _on_3d_symmetry_changed(self, mode: SymmetryMode) -> None:
        self.map_editor.set_symmetry_mode(mode)
        if self.session.is_procedural_mode:
            self.project_controller.set_symmetry_mode(mode)
            self.session.mark_symmetry_synced()

    def _effective_symmetry_mode(self, requested: SymmetryMode) -> SymmetryMode:
        if requested is not SymmetryMode.OFF:
            return requested
        if self.map_editor.symmetry_mode is not SymmetryMode.OFF:
            return self.map_editor.symmetry_mode
        return resolve_symmetry_mode(self.project_controller.state, SymmetryMode.OFF)

    def _symmetry_status_summary(self, requested: SymmetryMode) -> str:
        mode = self._effective_symmetry_mode(requested)
        return format_symmetry_measurement_summary(self.project_controller.measure_symmetry(mode))

    def _on_fix_symmetry_requested(self, options: SymmetryFixOptions) -> None:
        if self.session.is_vmf_overlay_mode:
            return
        had_terrain = self.project_controller.terrain_result is not None
        effective_opts = replace(options, mode=self._effective_symmetry_mode(options.mode))
        try:
            result = self.project_controller.fix_symmetry(effective_opts)
        except CoreError as exc:
            msg = f"Fix Symmetry failed: {exc}"
            self.statusBar().showMessage(msg)
            return
        quad_sym = (
            self.project_controller.measure_symmetry(SymmetryMode.QUAD_XY).is_symmetric
            if not result.changed and result.report.mode is SymmetryMode.POINT_180
            else False
        )
        msg = format_fix_symmetry_outcome_message(result, quad_xy_is_symmetric=quad_sym)
        self.statusBar().showMessage(msg)
        if result.changed and had_terrain and result.terrain_invalidated:
            if self.project_controller.terrain_generation_pending:
                self._schedule_auto_terrain_update()
            else:
                self._generate_terrain()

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

    # ------------------------------------------------------------------ Declarative View Refresh

    def _refresh(self) -> None:
        ctrl = self.project_controller
        session = self.session
        gen_running = self._terrain_bridge.running
        self._sync_symmetry_from_state()
        self.map_editor.refresh()
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            if ctrl.terrain_result is None and not session.is_vmf_overlay_mode:
                self.map_stack.setCurrentWidget(self.map_editor)
            else:
                self._sync_viewport_3d_scene()

        sculpt_pending = ctrl.sculpt_views_pending
        self.analysis_panel.set_result(ctrl.analysis)
        if not sculpt_pending:
            self._rush_bridge.sync_or_request()
        self.map_check_panel.set_items(
            map_check_items(
                ctrl.analysis,
                ctrl.terrain_result,
                ctrl.terrain_analysis,
                ctrl.sightlines,
                terrain_stale=ctrl.terrain_generation_pending,
                vmf_backend=session.scene_controller.vmf_backend if session.is_vmf_overlay_mode else None,
            )
        )

        io_running = self.io_busy
        act = self._workspace.action_state(
            generation_running=gen_running,
            cubemap_running=self._export_presenter.cubemap_running,
            io_running=io_running,
            product_name=self._release_info.product_name,
        )
        display_art = session.display_artifacts

        self.terrain_workflow_panel.refresh(
            ctrl.state,
            ctrl.terrain_result,
            ctrl.minimap_result,
            gen_running,
            act.compile_terrain_available,
            draft_state=ctrl.state,
            terrain_stale=ctrl.terrain_generation_pending,
            starter_compile_available=act.compile_starter_available,
            launch_empires_available=act.launch_empires_available,
            launch_empires_tooltip=act.launch_empires_tooltip,
            build_cubemaps_available=act.build_cubemaps_available,
            build_cubemaps_tooltip=act.build_cubemaps_tooltip,
            vis_status_text=(
                "Updating VIS summary…" if sculpt_pending else self._workspace.vis_status_text()
            ),
        )
        self.terrain_workflow_panel.set_compile_resolution(display_art.launch_resolution)
        self.terrain_analysis_panel.set_result(
            ctrl.terrain_result,
            ctrl.terrain_analysis,
            ctrl.terrain_analysis_error,
            sightlines=ctrl.sightlines,
            sightlines_error=ctrl.sightlines_error,
        )
        if session.pending_map_config_text is None:
            self.artifacts_panel.set_map_config(ctrl.state.map_name, ctrl.state.map_config_text)
        else:
            self.artifacts_panel.map_config_widget.set_map_name(ctrl.state.map_name)
        self.artifacts_panel.set_cubemap_action_state(
            act.build_cubemaps_available,
            act.build_cubemaps_tooltip,
            busy=self._export_presenter.cubemap_running,
            status_text=display_art.cubemap_status_text,
        )
        self.artifacts_panel.set_state(display_art, terrain_stale=ctrl.terrain_generation_pending)

        self._actions["save"].setEnabled(act.can_save)
        self._actions["undo"].setEnabled(act.can_undo)
        self._actions["redo"].setEnabled(act.can_redo)
        self._actions["generate_terrain"].setEnabled(act.procedural_active and not gen_running)
        self._actions["compare_seeds"].setEnabled(act.procedural_active and not gen_running)
        self._actions["batch_textures"].setEnabled(act.procedural_active)
        self._actions["fix_symmetry"].setEnabled(act.procedural_active)
        self._actions["open_vmf_scene"].setEnabled(not io_running and not session.compile_state.running)
        self._actions["import_bsp_scene"].setEnabled(not io_running and not session.compile_state.running)
        self._actions["export_vmf_scene"].setEnabled(act.can_export_vmf_scene)
        self._actions["close_vmf_scene"].setEnabled(act.vmf_overlay_active and not io_running)
        self._actions["export_minimap"].setEnabled(act.can_export_minimap)
        self._actions["export_vmf"].setEnabled(act.can_export_terrain_vmf)
        self._actions["compile_vmf"].setEnabled(act.compile_vmf_action_enabled)
        self._actions["export_starter_vmf"].setEnabled(act.can_export_starter_vmf)
        self._actions["compile_starter"].setEnabled(
            act.procedural_active and not gen_running and act.compile_starter_available
        )
        self._actions["cancel_compile"].setEnabled(act.cancel_compile_enabled)
        self._actions["launch_empires"].setEnabled(act.launch_empires_available)
        self._actions["build_cubemaps"].setEnabled(act.build_cubemaps_available)

        self.terrain_workflow_panel.setEnabled(act.procedural_active)
        self.minimap_panel.setEnabled(True)
        self.minimap_panel.set_scene_backend(
            self.scene_controller.vmf_backend if act.vmf_overlay_active else None,
            preview_package=session.vmf_preview_package if act.vmf_overlay_active else None,
        )
        self.skybox_panel.setEnabled(act.procedural_active)
        self.textures_panel.setEnabled(act.procedural_active)
        sync_workspace_tool_availability(self.tool_rail, self.map_editor, self._viewport_3d, act.allowed_tools)
        self._update_route_inspector()
        self.setWindowTitle(act.window_title)

    # ------------------------------------------------------------------ VMF Overlay Presenter Forwarding

    def open_vmf_scene(self, vmf_path: str | Path, *, use_disk_cache: bool = True) -> bool:
        return self._vmf_presenter.open_vmf_scene(vmf_path, use_disk_cache=use_disk_cache)

    def import_bsp_scene(
        self,
        bsp_path: str | Path,
        *,
        output_vmf_path: str | Path | None = None,
        use_disk_cache: bool = True,
        **opts: Any,
    ) -> bool:
        return self._vmf_presenter.import_bsp_scene(
            bsp_path, output_vmf_path=output_vmf_path, use_disk_cache=use_disk_cache, **opts
        )

    def _open_vmf_scene_dialog(self) -> None:
        self._vmf_presenter.open_vmf_scene_dialog()

    def _import_bsp_scene_dialog(self) -> None:
        self._vmf_presenter.import_bsp_scene_dialog()

    def _export_vmf_scene_dialog(self) -> None:
        self.flush_pending_post_sculpt_sync()
        self._vmf_presenter.export_vmf_scene_dialog()

    def _close_vmf_scene(self) -> None:
        self._vmf_presenter.close_vmf_scene()

    def _on_vmf_object_selected(self, object_id: str | None) -> None:
        self._vmf_presenter.on_object_selected(object_id)

    def _on_vmf_object_moved_2d(self, object_id: str, x: float, y: float, record_history: bool) -> None:
        self._vmf_presenter.on_object_moved_2d(object_id, x, y, record_history)

    def _on_vmf_entity_kv_applied(self, object_id: str, values: dict[str, str]) -> None:
        self._vmf_presenter.on_entity_kv_applied(object_id, values)

    def _on_vmf_auto_slope_alpha(self, slope_start: float, slope_full: float, invert: bool) -> None:
        self._vmf_presenter.on_auto_slope_alpha(slope_start, slope_full, invert)

    def _on_vmf_route_finished(self, points_xy: tuple[tuple[float, float], ...]) -> None:
        self._vmf_presenter.on_route_finished(points_xy)

    def _on_vmf_place_2d(self, x: float, y: float) -> None:
        self._vmf_presenter.on_place_2d(x, y)

    def _on_vmf_sculpt_dab_3d(
        self, mode: str, x: float, y: float, radius_hu: float, strength: float, target_z: float | None, falloff: str = "soft"
    ) -> None:
        self._vmf_presenter.on_sculpt_dab_3d(mode, x, y, radius_hu, strength, target_z, falloff)

    def _on_vmf_sculpt_committed_3d(self) -> None:
        self._vmf_presenter.on_sculpt_committed_3d()

    def _on_vmf_sculpt_stroke_2d(
        self,
        mode: str,
        points: tuple[tuple[float, float], ...],
        radius_hu: float,
        strength: float,
        target_z: float | None,
        falloff: str = "soft",
    ) -> None:
        self._vmf_presenter.on_sculpt_stroke_2d(mode, points, radius_hu, strength, target_z, falloff)

    def _on_vmf_clear_sculpts(self) -> None:
        self._vmf_presenter.on_clear_sculpts()

    def _on_vmf_build_plot_2d(self, x: float, y: float, radius_hu: float) -> None:
        self._vmf_presenter.on_build_plot_2d(x, y, radius_hu)

    def _on_vmf_base_3d(self, faction: str, x: float, y: float, z: float) -> None:
        self._vmf_presenter.on_base_3d(faction, x, y, z)

    def _on_vmf_resource_3d(self, x: float, y: float, z: float) -> None:
        self._vmf_presenter.on_resource_3d(x, y, z)

    def _on_vmf_create_center_zone(self) -> None:
        self._vmf_presenter.on_create_center_zone()

    def _on_vmf_inspection_layers_changed(self, categories: frozenset[str]) -> None:
        self._vmf_presenter.on_inspection_layers_changed(categories)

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

    def _cancel_compile(self) -> None:
        self._export_presenter.cancel_compile()

    def _compile_succeeded(self, result: Any) -> None:
        self._export_presenter.on_compile_succeeded(result)

    def _open_launch_options_dialog(self) -> None:
        self._export_presenter.open_launch_options_dialog()

    def _launch_map_in_empires(self) -> None:
        self._export_presenter.launch_map_in_empires()

    def _current_empires_launch_plan(self):
        return self._workspace.current_empires_launch_plan()

    def _build_cubemaps_via_empires(self) -> None:
        self._export_presenter.build_cubemaps_via_empires()

    def _on_cubemap_build_completed(self, result: Any) -> None:
        self._export_presenter.on_cubemap_build_completed(result)

    def _schedule_auto_terrain_update(self) -> None:
        self._terrain_bridge.schedule_auto_update()

    def _generate_terrain(self, _checked: bool = False, *, auto: bool = False) -> None:
        self._terrain_bridge.generate_terrain(_checked, auto=auto)

    def _terrain_stage_a_ready(self, stage_a: TerrainStageAResult) -> None:
        self._terrain_bridge.on_stage_a_ready(stage_a)

    def _terrain_generation_finished(self) -> None:
        self._terrain_bridge.on_finished()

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
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            self._viewport_3d._sync_prop_options()
            self._viewport_3d._position_floating()
        else:
            self.map_editor._sync_prop_options()
            self.map_editor._position_floating_controls()

    def _route_width_changed(self) -> None:
        self.route_inspector._on_width_edit_finished()

    def _persist_project_dir(self) -> None:
        if self._settings is not None and self.session.project_dir is not None:
            self._settings.setValue(PROJECT_DIR_KEY, str(self.session.project_dir))

    def _new_project(self) -> None:
        if not self._confirm_discard_if_dirty():
            return
        self._vmf_presenter.cancel_active_io()
        self._export_presenter.cancel_active_export()
        self._post_sculpt_bridge.cancel_active()
        self._rush_bridge.cancel_active()
        if self.session.is_vmf_overlay_mode:
            self._vmf_presenter.close_vmf_scene()
        self._workspace.new_project(new_project_state())
        self.map_stack.setCurrentWidget(self.map_editor)
        self.map_editor.set_tool(EditorTool.SELECT)
        self.map_editor._set_selection(None)
        self._clear_tactical_overlay_pins()
        self._sync_symmetry_from_state(force=True)
        self.map_editor.set_view_mode(VIEW_LAYOUT)
        self.map_editor.fit_map()
        self._refresh()

    def _open_qa_scenario(self, identifier: str) -> None:
        if self._terrain_bridge.running or self.io_busy or not self._confirm_discard_if_dirty():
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

    def _open_project(self) -> None:
        if not self._confirm_discard_if_dirty():
            return
        proj_dir = self.session.project_dir
        start_dir = str(proj_dir) if proj_dir is not None and proj_dir.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Mapire Project",
            start_dir,
            "Mapire Project (*.json);;All files (*)",
        )
        if path:
            self.open_project_file(path)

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

    def _undo(self) -> None:
        self._commit_active_sculpt_before_history()
        if self.session.is_vmf_overlay_mode:
            if self._workspace.undo():
                self._vmf_presenter.sync_views(refresh_panel=True)
                self.statusBar().showMessage("Undid VMF overlay edit")
            return
        self._workspace.undo()
        if self.project_controller.terrain_generation_pending:
            self._schedule_auto_terrain_update()

    def _redo(self) -> None:
        self._commit_active_sculpt_before_history()
        if self.session.is_vmf_overlay_mode:
            if self._workspace.redo():
                self._vmf_presenter.sync_views(refresh_panel=True)
                self.statusBar().showMessage("Redid VMF overlay edit")
            return
        self._workspace.redo()
        if self.project_controller.terrain_generation_pending:
            self._schedule_auto_terrain_update()

    def _duplicate_selection(self) -> None:
        if self.session.is_vmf_overlay_mode:
            self._vmf_presenter.on_duplicate_selected()
            return
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            self._viewport_3d._duplicate_selected_3d()
        else:
            self.map_editor._duplicate_selection()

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
        self._terrain_bridge.shutdown()
        self._vmf_presenter.shutdown()
        self._export_presenter.shutdown()
        self._appearance_bridge.shutdown()
        self._post_sculpt_bridge.shutdown()
        self._rush_bridge.shutdown()
        if shiboken6.isValid(self.skybox_panel):
            self.skybox_panel.wait_for_shutdown()
        if shiboken6.isValid(self.textures_panel):
            self.textures_panel.wait_for_shutdown()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._confirm_discard_if_dirty():
            self._closing = True
            self.minimap_dock.shutdown()
            self._notifier.shutdown()
            self._map_config_timer.stop()
            self.map_editor._stop_appearance_fade()
            self.map_editor.cleanup_scene_renderer()
            if self._viewport_3d is not None:
                self._viewport_3d._playtest_timer.stop()
                self._viewport_3d.canvas._cleanup_gl()
            self._shutdown_background_workers()
            self.project_controller.unsubscribe(self._on_controller_changed)
            self._workspace.dispose()
            event.accept()
        else:
            event.ignore()
