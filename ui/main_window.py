"""Main window for the V2 2D design and terrain workflow."""

from __future__ import annotations

from dataclasses import replace
import json
import platform
from pathlib import Path
from threading import Event
import time

from PySide6.QtCore import QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QApplication,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core import (
    CoreError,
    RouteType,
    SymmetryFixOptions,
    SymmetryMode,
    TerrainResult,
    analyze_rush_timing,
    format_symmetry_report,
    resolve_symmetry_mode,
    validate_ramp_feasibility,
    validate_water_clearance,
)
from source import (
    SourceExportError,
    build_empires_starter_document,
    build_styled_terrain_vmf_document,
    build_vmf_document,
    resolve_gui_export_settings,
    stage_fallback_cubemaps,
    summarize_terrain_vis_blockers,
    write_map_config,
    write_vmf_file,
)
from source.compiler.detail_vbsp import install_detail_vbsp
from source.terrain_materials import install_custom_terrain_materials
from source.vmf.writer import VMFWriter
from source.game_paths import (
    find_empires_game_dir,
    find_lighting_executables,
    find_vbsp_executable,
    is_empires_game_dir,
)
from source.smoke import add_smoke_enclosure
from source.minimap_overview import (
    export_minimap_image,
    overview_root_for_vmf,
    sanitize_map_name,
    write_map_res_file,
    write_overview_assets,
)
from source.skybox_assets import SKYBOX_GAME_SUBDIR, SkyboxAssetError, copy_skybox_files, ensure_skybox_files, gui_starter_profile
from source.qa_scenarios import list_qa_scenarios, load_qa_scenario
from source.compiler import (
    CompileDiagnostic,
    CompileProfile,
    CubemapBuildPlan,
    CubemapBuildResult,
    DEFAULT_COMPILE_PROFILE,
    DiagnosticSeverity,
    GameLaunchOptions,
    GameLaunchPlan,
    LightingCompileRequest,
    PakRequest,
    VBSPCompileRequest,
    VBSPCompileService,
    VBSPLaunchMode,
    VBSPLaunchResolution,
    cleanup_compile_artifacts,
    get_compile_profile_spec,
    launch_map_in_empires,
    parse_compile_profile,
    plan_cubemap_build,
    resolve_empires_launch_plan,
    resolve_vbsp_launcher,
)
from tools.release_info import load_release_info

from .analysis_panel import AnalysisPanel
from .appearance_worker import (
    AppearanceRequest,
    AppearanceResult,
    AppearanceWorker,
    appearance_base_inputs,
    appearance_prop_key,
)
from .artifacts_panel import ArtifactState, ArtifactsPanel
from .batch_textures_dialog import BatchTexturesDialog
from .branding import mapire_icon, mapire_pixmap, ui_icon
from .compile_worker import CompileWorker, CompileWorkerFailure
from .cubemap_worker import CubemapBuildWorker
from .imported_geometry_panel import ImportedMapGeometryPanel
from .launch_options_dialog import LaunchOptionsDialog
from .inspector_ui import (
    BaseInspector,
    HEIGHT_VARIATION_MAX_HU,
    HEIGHT_VARIATION_STEP_HU,
    JunctionInspector,
    ResourceInspector,
    ScrubSlider,
)
from .map_editor import MapEditor
from .map_overlay import ActiveToolBanner, ControlsGuideDialog, MapToolPalette, VIEW_3D, VIEW_LAYOUT
from .notifications import DesktopNotifier
from .project_controller import ProjectController, new_project_state
from .terrain_panel import MINIMAP_VIEW_TERRAIN, TerrainAnalysisPanel, TerrainWorkflowPanel
from .seed_sweep_dialog import SeedSweepDialog
from .simple_mode import MapCheckPanel, map_check_items
from .skybox_panel import SkyboxPanel
from .terrain_worker import (
    TerrainPropsReadyResult,
    TerrainStageAResult,
    TerrainWorkflowFailure,
    TerrainWorkflowRequest,
    TerrainWorkflowResult,
    TerrainWorkflowWorker,
)
from .textures_panel import TexturesPanel
from .scene_controller import SceneController
from .tools import EditorTool, Selection, SelectionKind
from .viewport_3d import TerrainViewport3D
from .vmf_inspector_panel import VmfInspectorPanel


EXPERT_MODE_KEY = "ui/expert_mode"
GAME_DIR_KEY = "paths/empires_game_dir"
PROJECT_DIR_KEY = "paths/last_project_dir"
COMPILER_PATH_KEY = "paths/vbsp_executable"
COMPILE_PROFILE_KEY = "compile/profile"
LAUNCH_OPTIONS_KEY = "launch/empires_options_json"
AUTO_REGEN_DEBOUNCE_MS = 110
APPEARANCE_PREVIEW_PX = 1024
APPEARANCE_FULL_PX = 2048


class RouteInspector(QFrame):
    """Compact editor for the selected route's type and width."""

    width_previewed = Signal(float)
    width_committed = Signal(float)
    height_variation_committed = Signal(float)

    _WIDTH_PRESETS_HU: tuple[int, ...] = (512, 1024, 1536, 2048, 3072)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("routeInspectorBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.type_combo = QComboBox(self)
        self.type_combo.setObjectName("toolOptionCombo")
        self.type_combo.setFixedHeight(26)
        self.type_combo.addItem("Main route", RouteType.MAIN.value)
        self.type_combo.addItem("Side route", RouteType.SIDE.value)
        self.width_edit = QLineEdit(self)
        self.width_edit.setFixedHeight(26)
        self.width_edit.setPlaceholderText("positive number")
        self.width_edit.setToolTip("Route width in Hammer units (a tank is roughly 200 wide)")
        self.width_edit.setMaximumWidth(78)
        self.width_slider = ScrubSlider(self)
        self.width_slider.setRange(4, 64)  # * 64 HU -> 256..4096 HU
        self.width_slider.setValue(32)
        self.width_slider.setFixedWidth(124)
        self.width_slider.set_emphasize_value(True)
        self.width_slider.set_wheel_scrub(True)
        self.width_slider.set_default_value(32)
        self.width_slider.set_display_text("Width", "2048")
        self.width_slider.setToolTip("Drag or scroll to adjust this route's corridor width (256–4096 HU).")
        self.width_slider.valueChanged.connect(self._on_slider_changed)
        self.width_slider.sliderReleased.connect(self._on_slider_released)
        self.preset_buttons: dict[int, QToolButton] = {}
        self.variation_spin = QDoubleSpinBox(self)
        self.variation_spin.setFixedHeight(26)
        self.variation_spin.setRange(0.0, HEIGHT_VARIATION_MAX_HU)
        self.variation_spin.setSingleStep(HEIGHT_VARIATION_STEP_HU)
        self.variation_spin.setDecimals(0)
        self.variation_spin.setSuffix(" HU")
        self.variation_spin.setToolTip("Floor height variation along this route (0 = completely flat).")
        self.variation_spin.editingFinished.connect(
            lambda: self.height_variation_committed.emit(float(self.variation_spin.value()))
        )
        self.bend_button = QPushButton("Bend on map", self)
        self.bend_button.setObjectName("toolOptionAction")
        self.bend_button.setFixedHeight(26)
        self.bend_button.setToolTip("Switch to the curve tool (C) and pull the route sideways.")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(6)
        title_badge = QLabel("Selected route:", self)
        title_badge.setObjectName("inspectorContextBadge")
        layout.addWidget(title_badge)
        layout.addWidget(self.type_combo)
        layout.addWidget(self.width_slider)
        layout.addWidget(self.width_edit)
        for preset in self._WIDTH_PRESETS_HU:
            btn = QToolButton(self)
            btn.setObjectName("toolOptionChip")
            btn.setFixedHeight(26)
            btn.setText(str(preset))
            btn.setCheckable(True)
            btn.setToolTip(f"Set this route's width to {preset} HU.")
            btn.clicked.connect(lambda _c=False, w=float(preset): self._apply_preset(w))
            layout.addWidget(btn)
            self.preset_buttons[preset] = btn
        var_lbl = QLabel("Var:", self)
        var_lbl.setObjectName("inspectorFieldLabel")
        layout.addWidget(var_lbl)
        layout.addWidget(self.variation_spin)
        layout.addWidget(self.bend_button)
        layout.addStretch(1)
        self.setVisible(False)

    def _sync_slider_and_presets(self, width_hu: float) -> None:
        step = max(
            self.width_slider.minimum(),
            min(self.width_slider.maximum(), round(float(width_hu) / 64.0)),
        )
        self.width_slider.blockSignals(True)
        self.width_slider.setValue(step)
        self.width_slider.blockSignals(False)
        self.width_slider.set_display_text("Width", f"{float(width_hu):g}")
        for preset, btn in self.preset_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(abs(float(width_hu) - float(preset)) < 0.5)
            btn.blockSignals(False)

    def _on_slider_changed(self, value: int) -> None:
        width = float(value * 64)
        self.width_edit.blockSignals(True)
        self.width_edit.setText(f"{width:g}")
        self.width_edit.blockSignals(False)
        self.width_slider.set_display_text("Width", f"{width:g}")
        for preset, btn in self.preset_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(abs(width - float(preset)) < 0.5)
            btn.blockSignals(False)
        if self.width_slider.isSliderDown():
            self.width_previewed.emit(width)
        else:
            self.width_committed.emit(width)

    def _on_slider_released(self) -> None:
        width = float(self.width_slider.value() * 64)
        self.width_slider.set_display_text("Width", f"{width:g}")
        self.width_committed.emit(width)

    def _apply_preset(self, width_hu: float) -> None:
        self.width_edit.blockSignals(True)
        self.width_edit.setText(f"{width_hu:g}")
        self.width_edit.blockSignals(False)
        self._sync_slider_and_presets(width_hu)
        self.width_committed.emit(width_hu)

    def set_route(self, route) -> None:
        visible = route is not None
        self.setVisible(visible)
        if not visible:
            return
        self.type_combo.blockSignals(True)
        self.width_edit.blockSignals(True)
        self.type_combo.setCurrentIndex(self.type_combo.findData(route.route_type.value))
        self.width_edit.setText(f"{route.width_hu:g}")
        self.type_combo.blockSignals(False)
        self.width_edit.blockSignals(False)
        self.variation_spin.blockSignals(True)
        self.variation_spin.setValue(float(route.height_variation))
        self.variation_spin.blockSignals(False)
        self._sync_slider_and_presets(route.width_hu)


class _Identity:
    """Keeps ``target`` alive and compares by identity inside cache keys."""

    def __init__(self, target: object):
        self.target = target

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Identity) and other.target is self.target

    __hash__ = None


class MainWindow(QMainWindow):
    """Application shell around the controller-backed V2 workflow."""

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
    ):
        super().__init__(parent)
        self.controller = controller
        self.scene_controller = SceneController(controller)
        self._vmf_tab_widget: QWidget | None = None
        self._vmf_preview_package = None
        # UI preference only (not project state); None = no persistence (tests).
        self._settings = settings
        self._release_info = load_release_info()
        self.setWindowIcon(mapire_icon())
        self._notifier = notifier if notifier is not None else DesktopNotifier(self, icon=mapire_icon())
        self.setMinimumSize(900, 650)
        self._actions: dict[str, QAction] = {}
        self._generation_running = False
        self._generation_started_at: float | None = None
        self._generation_is_auto = False
        self._generation_thread: QThread | None = None
        self._generation_worker: TerrainWorkflowWorker | None = None
        self._generation_id = 0
        self._generation_cancel_event: Event | None = None
        self._stage_a_committed_generation_id: int | None = None
        self._committing_stage_a = False
        self._regenerate_again_after_finish = False
        self._auto_regen_timer = QTimer(self)
        self._auto_regen_timer.setSingleShot(True)
        self._auto_regen_timer.setInterval(AUTO_REGEN_DEBOUNCE_MS)
        self._auto_regen_timer.timeout.connect(self._run_auto_terrain_update)
        self._compile_running = False
        self._compile_target_kind = "terrain"
        self._compile_run_id = 0
        self._compile_cancel_event: Event | None = None
        self._compile_error_dialog: QMessageBox | None = None
        self._compile_warning_dialog: QMessageBox | None = None
        self._last_compile_error_details: str = ""
        self._rush_cache_key: tuple[int, int] | None = None
        self._rush_cache_refs: tuple[object, object] | None = None
        self._rush_cache_result = None
        self._compile_thread: QThread | None = None
        self._compile_worker: CompileWorker | None = None
        self._compile_host_platform = host_platform
        self._configured_launcher = configured_launcher
        self._wine_executable = wine_executable
        self._compile_profile: CompileProfile = (
            parse_compile_profile(self._settings.value(COMPILE_PROFILE_KEY, DEFAULT_COMPILE_PROFILE.value, type=str))
            if self._settings is not None
            else DEFAULT_COMPILE_PROFILE
        )
        self._launch_options: GameLaunchOptions = self._load_launch_options()
        self._cubemap_running = False
        self._cubemap_thread: QThread | None = None
        self._cubemap_worker: CubemapBuildWorker | None = None
        self._cubemap_cancel_event: Event | None = None
        self._pending_map_config_text: str | None = None
        self._map_config_timer = QTimer(self)
        self._map_config_timer.setSingleShot(True)
        self._map_config_timer.setInterval(350)
        self._map_config_timer.timeout.connect(self._flush_pending_map_config)
        self._vis_status_cache_key: tuple[object, ...] | None = None
        self._vis_status_text: str = "VIS blockers: generate terrain to inspect coverage."
        self._game_popen_fn = None
        self._terrain_vmf_document = None
        self._starter_vmf_document = None
        self._artifacts = ArtifactState()
        self._last_state = self.controller.state
        # D-144: in-game terrain look (background render from the local Empires files).
        self._appearance_thread: QThread | None = None
        self._appearance_worker: AppearanceWorker | None = None
        self._appearance_request: AppearanceRequest | None = None
        self._appearance_generation_id = 0
        self._appearance_cancel_event: Event | None = None
        self._last_appearance_px = 0
        self._last_2d_appearance_rgb = None
        self._last_2d_appearance_qimage = None
        self._last_2d_appearance_props_shown: bool | None = None
        self._last_3d_appearance_rgb = None
        self._last_appearance_terrain = None
        self._last_appearance_prop_key: tuple[object, ...] | None = None
        self._viewport_3d: TerrainViewport3D | None = None
        self._viewport_3d_scene_key: tuple | None = None
        self._closing = False
        if self._settings is not None:
            stored_project_dir = self._settings.value(PROJECT_DIR_KEY, "", type=str)
            self._project_dir: Path | None = (
                Path(stored_project_dir) if stored_project_dir and Path(stored_project_dir).is_dir() else None
            )
        else:
            self._project_dir = None
        # Only the real app (with settings) searches Steam; tests pass ``game_dir`` explicitly or render nothing.
        if game_dir is not None:
            self._game_dir: Path | None = Path(game_dir) if is_empires_game_dir(game_dir) else None
        elif settings is not None:
            stored = settings.value(GAME_DIR_KEY, "", type=str)
            self._game_dir = Path(stored) if is_empires_game_dir(stored) else find_empires_game_dir()
        else:
            self._game_dir = None
        self._build_actions()
        self._build_ui()
        self.controller.subscribe(self._on_controller_changed)
        if expert_mode is None:
            expert_mode = bool(settings.value(EXPERT_MODE_KEY, False, type=bool)) if settings is not None else False
        self.set_expert_mode(expert_mode)
        self._refresh()
        self._request_appearance()

    def _build_actions(self) -> None:
        self._actions["new"] = QAction(ui_icon("new", 14), "New", self)
        self._actions["new"].setShortcut(QKeySequence.StandardKey.New)
        self._actions["new"].triggered.connect(self._new_project)
        self._actions["open"] = QAction(ui_icon("open", 14), "Open…", self)
        self._actions["open"].setShortcut(QKeySequence.StandardKey.Open)
        self._actions["open"].triggered.connect(self._open_project)
        self._actions["save"] = QAction(ui_icon("save", 14), "Save", self)
        self._actions["save"].setShortcut(QKeySequence.StandardKey.Save)
        self._actions["save"].triggered.connect(self._save_project)
        self._actions["save_as"] = QAction("Save As…", self)
        self._actions["save_as"].setShortcut(QKeySequence("Ctrl+Shift+S"))
        self._actions["save_as"].triggered.connect(self._save_project_as)
        self._actions["undo"] = QAction(ui_icon("undo", 14), "Undo", self)
        undo_shortcuts = list(QKeySequence.keyBindings(QKeySequence.StandardKey.Undo))
        ctrl_z = QKeySequence("Ctrl+Z")
        if ctrl_z not in undo_shortcuts:
            undo_shortcuts.append(ctrl_z)
        self._actions["undo"].setShortcuts(undo_shortcuts)
        self._actions["undo"].triggered.connect(self._undo)
        self._actions["redo"] = QAction(ui_icon("redo", 14), "Redo", self)
        redo_shortcuts = [QKeySequence("Ctrl+Shift+Z"), QKeySequence("Ctrl+Y")]
        for seq in QKeySequence.keyBindings(QKeySequence.StandardKey.Redo):
            if seq not in redo_shortcuts:
                redo_shortcuts.append(seq)
        self._actions["redo"].setShortcuts(redo_shortcuts)
        self._actions["redo"].triggered.connect(self._redo)
        self._actions["fix_symmetry"] = QAction("Fix Symmetry", self)
        self._actions["fix_symmetry"].setShortcut(QKeySequence("Ctrl+Shift+M"))
        self._actions["fix_symmetry"].setToolTip(
            "Balance bases, resources, junctions, routes, plots, props & sculpts symmetrically without destroying layout structure (Ctrl+Shift+M)."
        )
        self._actions["fix_symmetry"].triggered.connect(lambda: self._on_fix_symmetry_requested(SymmetryFixOptions()))
        self._actions["open_vmf_scene"] = QAction("Open VMF Scene (Non-Destructive Overlay)…", self)
        self._actions["open_vmf_scene"].setToolTip(
            "Load an existing Source/Empires VMF non-destructively for 2D/3D inspection & analysis."
        )
        self._actions["open_vmf_scene"].triggered.connect(self._open_vmf_scene_dialog)
        self._actions["export_vmf_scene"] = QAction("Export VMF Scene (_mapire.vmf)…", self)
        self._actions["export_vmf_scene"].setToolTip(
            "Export the loaded VMF scene deterministically to a new file without overwriting the original."
        )
        self._actions["export_vmf_scene"].triggered.connect(self._export_vmf_scene_dialog)
        self._actions["close_vmf_scene"] = QAction("Close VMF Scene (Project Mode)", self)
        self._actions["close_vmf_scene"].triggered.connect(self._close_vmf_scene)
        self._actions["analyze"] = QAction("Analyze", self)
        self._actions["analyze"].triggered.connect(self._analyze)
        self._actions["analyze_vmf_geometry"] = QAction("Analyze VMF Geometry…", self)
        self._actions["analyze_vmf_geometry"].setToolTip(
            "Legacy raw VMF brush-shell & plane validator (separate from File → Open VMF Scene)."
        )
        self._actions["analyze_vmf_geometry"].triggered.connect(
            self._show_imported_geometry_panel
        )
        self._actions["generate_terrain"] = QAction("Generate Terrain", self)
        self._actions["generate_terrain"].triggered.connect(self._generate_terrain)
        self._actions["compare_seeds"] = QAction("Compare Seeds…", self)
        self._actions["compare_seeds"].triggered.connect(self._compare_seeds)
        self._actions["batch_textures"] = QAction("Batch Textures…", self)
        self._actions["batch_textures"].setToolTip("Search & replace textures in this project or across multiple Mapire project (.json) files.")
        self._actions["batch_textures"].triggered.connect(self._open_batch_textures_dialog)
        self._actions["export_minimap"] = QAction("Export Minimap…", self)
        self._actions["export_minimap"].triggered.connect(self._export_minimap)
        self._actions["export_vmf"] = QAction("Export Terrain VMF…", self)
        self._actions["export_vmf"].triggered.connect(self._export_terrain_vmf)
        self._actions["compile_vmf"] = QAction("Compile Terrain VMF…", self)
        self._actions["compile_vmf"].triggered.connect(self._compile_vmf)
        self._actions["export_starter_vmf"] = QAction("Export Empires Starter VMF…", self)
        self._actions["export_starter_vmf"].triggered.connect(self._export_starter_vmf)
        self._actions["compile_starter"] = QAction("Compile Starter Candidate…", self)
        self._actions["compile_starter"].triggered.connect(self._compile_starter)
        self._actions["cancel_compile"] = QAction("Cancel Compile", self)
        self._actions["cancel_compile"].setEnabled(False)
        self._actions["cancel_compile"].triggered.connect(self._cancel_compile)
        self._actions["launch_empires"] = QAction("Launch Map in Empires", self)
        self._actions["launch_empires"].setEnabled(False)
        self._actions["launch_empires"].triggered.connect(self._launch_map_in_empires)
        self._actions["launch_options"] = QAction("Empires Launch Options…", self)
        self._actions["launch_options"].setToolTip(
            "Configure how Empires launches (Steam vs direct, Windowed/Borderless/Fullscreen, resolution, extra flags)."
        )
        self._actions["launch_options"].triggered.connect(self._open_launch_options_dialog)
        self._actions["build_cubemaps"] = QAction("Build Cubemaps (DX9)…", self)
        self._actions["build_cubemaps"].setEnabled(False)
        self._actions["build_cubemaps"].setToolTip(
            "Optional post-compile pass: runs Empires DX9 client to bake real HDR+LDR env_cubemap reflections."
        )
        self._actions["build_cubemaps"].triggered.connect(self._build_cubemaps_via_empires)
        self._actions["fit"] = QAction("Fit Map", self)
        self._actions["fit"].triggered.connect(self._fit_map)
        self._actions["props"] = QAction(ui_icon("props", 14), "Props", self)
        self._actions["props"].setCheckable(True)
        self._actions["props"].setChecked(True)
        self._actions["props"].setShortcut(QKeySequence("Ctrl+Shift+P"))
        self._actions["props"].setToolTip(
            "Show or hide trees, rocks, bushes and placed props in 2D and 3D views (Ctrl+Shift+P)."
        )
        self._actions["props"].toggled.connect(self._on_props_action_toggled)
        self._actions["skybox"] = QAction(ui_icon("skybox", 14), "Skybox", self)
        self._actions["skybox"].setCheckable(True)
        self._actions["skybox"].setChecked(False)
        self._actions["skybox"].setShortcut(QKeySequence("Ctrl+Shift+B"))
        self._actions["skybox"].setToolTip(
            "Show or hide the playable skybox walls & ceiling bounds in 2D and 3D views (Ctrl+Shift+B)."
        )
        self._actions["skybox"].toggled.connect(self._on_skybox_action_toggled)
        self._actions["expert_mode"] = QAction("Expert mode", self)
        self._actions["expert_mode"].setCheckable(True)
        self._actions["expert_mode"].setShortcut(QKeySequence("Ctrl+E"))
        self._actions["expert_mode"].setToolTip(
            "Show every raw setting (Hammer units, minimap pixels, terrain-only export, analysis dumps)."
        )
        self._actions["expert_mode"].toggled.connect(self.set_expert_mode)
        self._actions["compare_seeds"].setText("Compare Variants…")
        self._actions["game_dir"] = QAction("Empires Game Folder…", self)
        self._actions["game_dir"].setToolTip("Folder with Empires' gameinfo.txt; its textures give the terrain view the in-game look.")
        self._actions["game_dir"].triggered.connect(self._choose_game_dir)
        self._actions["controls_guide"] = QAction("Controls && Tools Guide…", self)
        self._actions["controls_guide"].setShortcut(QKeySequence("F1"))
        self._actions["controls_guide"].setToolTip("Show quick reference for workflow, mouse controls, 3D camera & all tools (F1).")
        self._actions["controls_guide"].triggered.connect(self._show_controls_guide)

    def _build_ui(self) -> None:
        file_menu = self.menuBar().addMenu("File")
        for name in ("new", "open", "save", "save_as"):
            file_menu.addAction(self._actions[name])
        file_menu.addSeparator()
        file_menu.addAction(self._actions["open_vmf_scene"])
        file_menu.addAction(self._actions["export_vmf_scene"])
        file_menu.addAction(self._actions["close_vmf_scene"])
        file_menu.addSeparator()
        file_menu.addAction(self._actions["export_starter_vmf"])
        edit_menu = self.menuBar().addMenu("Edit")
        edit_menu.addAction(self._actions["undo"])
        edit_menu.addAction(self._actions["redo"])
        edit_menu.addSeparator()
        edit_menu.addAction(self._actions["fix_symmetry"])
        # Keep Ctrl+Shift+P / Ctrl+Shift+B active on the window while removing duplicates from View menu
        self.addAction(self._actions["props"])
        self.addAction(self._actions["skybox"])
        view_menu = self.menuBar().addMenu("View")
        view_menu.addAction(self._actions["game_dir"])
        view_menu.addAction(self._actions["expert_mode"])
        terrain_menu = self.menuBar().addMenu("Terrain")
        terrain_menu.addAction(self._actions["generate_terrain"])
        terrain_menu.addAction(self._actions["compare_seeds"])
        terrain_menu.addSeparator()
        terrain_menu.addAction(self._actions["batch_textures"])
        build_menu = self.menuBar().addMenu("Build")
        build_menu.addAction(self._actions["export_starter_vmf"])
        build_menu.addAction(self._actions["compile_starter"])
        build_menu.addAction(self._actions["cancel_compile"])
        build_menu.addSeparator()
        build_menu.addAction(self._actions["launch_empires"])
        build_menu.addAction(self._actions["launch_options"])
        build_menu.addAction(self._actions["build_cubemaps"])
        # D-142: raw tools live in one menu that only expert mode shows (hidden QActions would be disabled).
        expert_menu = self.menuBar().addMenu("Expert")
        self._expert_menu_action = expert_menu.menuAction()
        expert_menu.addAction(self._actions["analyze"])
        expert_menu.addAction(self._actions["analyze_vmf_geometry"])
        expert_menu.addSeparator()
        expert_menu.addAction(self._actions["export_minimap"])
        expert_menu.addAction(self._actions["export_vmf"])
        expert_menu.addAction(self._actions["compile_vmf"])
        expert_menu.addSeparator()
        qa_menu = expert_menu.addMenu("New QA Scenario")
        for scenario_id, display_name in list_qa_scenarios():
            action = QAction(display_name, self)
            action.triggered.connect(
                lambda checked=False, identifier=scenario_id: self._open_qa_scenario(identifier)
            )
            qa_menu.addAction(action)
        help_menu = self.menuBar().addMenu("Help")
        help_menu.addAction(self._actions["controls_guide"])

        toolbar = QToolBar("File / Edit", self)
        toolbar.setMovable(False)
        toolbar.setIconSize(QSize(14, 14))
        toolbar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)

        brand_wrap = QWidget(toolbar)
        brand_layout = QHBoxLayout(brand_wrap)
        brand_layout.setContentsMargins(4, 0, 8, 0)
        brand_layout.setSpacing(6)
        brand_ico = QLabel(brand_wrap)
        brand_ico.setPixmap(mapire_pixmap(20))
        brand_ico.setFixedSize(20, 20)
        brand_lbl = QLabel(self._release_info.product_name, brand_wrap)
        brand_lbl.setObjectName("brandBadge")
        brand_layout.addWidget(brand_ico)
        brand_layout.addWidget(brand_lbl)
        toolbar.addWidget(brand_wrap)
        toolbar.addSeparator()

        toolbar.addAction(self._actions["new"])
        toolbar.addAction(self._actions["open"])
        toolbar.addAction(self._actions["save"])
        toolbar.addSeparator()
        toolbar.addAction(self._actions["undo"])
        toolbar.addAction(self._actions["redo"])
        spacer = QWidget(toolbar)
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        toolbar.addAction(self._actions["expert_mode"])
        expert_button = toolbar.widgetForAction(self._actions["expert_mode"])
        if expert_button is not None:
            expert_button.setObjectName("expertToggle")
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, toolbar)

        self.map_editor = MapEditor(self.controller, self)
        self.map_editor.set_game_dir_provider(lambda: self._game_dir)
        self.analysis_panel = AnalysisPanel(self)
        self.terrain_workflow_panel = TerrainWorkflowPanel(self.controller, self)
        self.terrain_analysis_panel = TerrainAnalysisPanel(self)
        self.artifacts_panel = ArtifactsPanel(self)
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
        self.terrain_workflow_panel.compile_profile_changed.connect(self._on_compile_profile_changed)
        self.artifacts_panel.map_config_changed.connect(self._on_map_config_edited)
        self.artifacts_panel.launch_options_requested.connect(self._open_launch_options_dialog)
        self.artifacts_panel.build_cubemaps_requested.connect(self._build_cubemaps_via_empires)
        self.terrain_workflow_panel.set_compile_profile(self._compile_profile)
        self.terrain_workflow_panel.walkability_zone_clicked.connect(self._walkability_zone_clicked)
        self.terrain_workflow_panel.compare_variants_requested.connect(self._compare_seeds)
        self.terrain_workflow_panel.vegetation_changed.connect(self._schedule_auto_terrain_update)
        self.terrain_workflow_panel.random_variant_applied.connect(self._on_random_variant_applied)
        self.map_check_panel = MapCheckPanel(self)
        self.vmf_inspector_panel = VmfInspectorPanel(self)
        self.vmf_inspector_panel.hide()
        self.vmf_inspector_panel.inspection_layers_changed.connect(self._on_vmf_inspection_layers_changed)
        self.vmf_inspector_panel.save_sidecar_requested.connect(self._save_vmf_sidecar_dialog)
        self.vmf_inspector_panel.load_sidecar_requested.connect(self._load_vmf_sidecar_dialog)
        self.vmf_inspector_panel.export_vmf_requested.connect(self._export_vmf_scene_dialog)
        self.vmf_inspector_panel.compile_vmf_requested.connect(self._compile_vmf_scene)
        self.vmf_inspector_panel.close_vmf_requested.connect(self._close_vmf_scene)
        self.vmf_inspector_panel.entity_transform_applied.connect(self._on_vmf_entity_transform_applied)
        self.vmf_inspector_panel.entity_kv_applied.connect(self._on_vmf_entity_kv_applied)
        self.vmf_inspector_panel.entity_delete_requested.connect(self._on_vmf_object_delete)
        self.vmf_inspector_panel.entity_restore_requested.connect(self._on_vmf_object_restore)
        self.vmf_inspector_panel.place_catalog_mode_requested.connect(self._on_vmf_place_mode_requested)
        self.vmf_inspector_panel.browse_3d_models_requested.connect(self._browse_vmf_3d_prop_model)
        self.vmf_inspector_panel.auto_slope_alpha_requested.connect(self._on_vmf_auto_slope_alpha)
        self.vmf_inspector_panel.draw_zone_requested.connect(self._on_vmf_draw_zone_requested)
        self.vmf_inspector_panel.create_center_zone_requested.connect(self._on_vmf_create_center_zone)
        self.vmf_inspector_panel.zone_upserted.connect(self._on_vmf_zone_upserted)
        self.vmf_inspector_panel.zone_delete_requested.connect(self._on_vmf_zone_deleted)
        self.vmf_inspector_panel.clear_sculpts_requested.connect(self._on_vmf_clear_sculpts)
        self.map_editor.vmf_object_selected.connect(self._on_vmf_object_selected)
        self.map_editor.vmf_object_moved.connect(self._on_vmf_object_moved_2d)
        self.map_editor.vmf_place_requested.connect(self._on_vmf_place_2d)
        self.map_editor.vmf_object_delete_requested.connect(self._on_vmf_object_delete)
        self.map_editor.vmf_zone_polygon_drawn.connect(self._on_vmf_zone_polygon_drawn)
        self.map_editor.vmf_sculpt_stroke.connect(self._on_vmf_sculpt_stroke_2d)
        self.map_editor.vmf_base_requested.connect(self._on_vmf_base_2d)
        self.map_editor.vmf_resource_requested.connect(self._on_vmf_resource_2d)
        self.map_editor.vmf_build_plot_requested.connect(self._on_vmf_build_plot_2d)
        self.map_editor.vmf_route_finished.connect(self._on_vmf_route_finished)
        self.map_editor.vmf_clear_sculpts_requested.connect(self._on_vmf_clear_sculpts)
        self.map_editor.vmf_block_zone_box_requested.connect(self._on_vmf_block_zone_box)
        self.map_editor.vmf_block_zone_erase_requested.connect(self._on_vmf_block_zone_erase)
        self.map_editor.vmf_clear_block_zones_requested.connect(self._on_vmf_clear_block_zones)
        self.imported_geometry_panel = ImportedMapGeometryPanel(self)
        self.skybox_panel = SkyboxPanel(self.controller, self)
        self.skybox_panel.message.connect(self.statusBar().showMessage)
        self.textures_panel = TexturesPanel(
            self.controller,
            game_dir_provider=lambda: self._game_dir,
            parent=self,
        )
        self.textures_panel.batch_requested.connect(self._open_batch_textures_dialog)
        self.textures_panel.paint_tool_requested.connect(self._open_texture_paint_tool)
        self.textures_panel.message.connect(self.statusBar().showMessage)
        # D-141: a VMF chosen for geometry analysis is the natural default target for the sky patch.
        self.imported_geometry_panel.vmf_path_edit.textChanged.connect(
            lambda text: self.skybox_panel.set_vmf_path(text) if text and not self.skybox_panel.vmf_edit.text() else None
        )
        self.imported_geometry_panel.busy_changed.connect(
            lambda busy: self._actions["analyze_vmf_geometry"].setEnabled(not busy)
        )
        application = QApplication.instance()
        if application is not None:
            application.aboutToQuit.connect(
                self.imported_geometry_panel.wait_for_analysis_shutdown
            )
            application.aboutToQuit.connect(self.skybox_panel.wait_for_shutdown)
        self.route_inspector = RouteInspector(self)
        self.junction_inspector = JunctionInspector(self)
        self.resource_inspector = ResourceInspector(self)
        self.base_inspector = BaseInspector(self)
        self.active_tool_banner = ActiveToolBanner(self)
        self.active_tool_banner.exit_tool_requested.connect(self._exit_active_tool)
        self.active_tool_banner.guide_requested.connect(self._show_controls_guide)
        self.tool_rail = MapToolPalette(self, labeled=True, collapsible=True)
        self.tool_rail.tool_selected.connect(self.map_editor.set_tool)
        self.map_editor.set_embedded_palette_visible(False)
        self.map_editor.set_external_banner_active(True)
        self.map_editor.selection_changed.connect(self._selection_changed)
        self.map_editor.message.connect(self.statusBar().showMessage)
        self.map_editor.message.connect(self.active_tool_banner.show_feedback)
        self.map_editor.context_changed.connect(self._refresh_active_tool_banner)
        self.map_editor.layout_edited.connect(self._schedule_auto_terrain_update)
        self.map_editor.view_mode_changed.connect(self._on_map_view_mode_changed)
        self.map_editor.overlays_changed.connect(self._on_2d_overlays_changed)
        self.map_editor.tool_changed.connect(self._on_2d_tool_changed)
        self.map_editor.layers_bar.symmetry_changed.connect(self._on_2d_symmetry_changed)
        self.map_editor.layers_bar.fix_symmetry_requested.connect(self._on_fix_symmetry_requested)
        self.map_editor.layers_bar.set_symmetry_status_provider(self._symmetry_status_summary)
        self.map_editor.layers_bar.snap_changed.connect(self._on_2d_snap_changed)
        self.map_editor.viewport_changed.connect(self.terrain_workflow_panel.minimap_widget.set_viewport_bounds)
        self.terrain_workflow_panel.minimap_widget.pan_requested.connect(self._on_minimap_pan)

        workflow_tabs = QTabWidget(self)
        workflow_tabs.setDocumentMode(True)
        self.workflow_tabs = workflow_tabs
        # Scroll areas keep every control at its natural height instead of squeezing it (D-141 UI pass).
        workflow_tabs.addTab(self._scrollable(self.terrain_workflow_panel), "Terrain")
        workflow_tabs.addTab(self._scrollable(self.map_check_panel), "Map check")
        workflow_tabs.addTab(self._scrollable(self.analysis_panel), "Layout Analysis")
        workflow_tabs.addTab(self._scrollable(self.terrain_analysis_panel), "Terrain Analysis")
        workflow_tabs.addTab(self.skybox_panel, "Sky && light")
        workflow_tabs.addTab(self._scrollable(self.textures_panel), "Textures")
        workflow_tabs.addTab(self._scrollable(self.artifacts_panel), "Export / Test")
        # D-142: raw dumps and terrain-only export are expert tabs.
        self._expert_tab_indices = (2, 3, 6)

        # D-164: flush docked 3-pane workspace — full-height left tool rail, clean viewport + bottom context bar, right inspector.
        self.map_stack = QStackedWidget(self)
        self.map_stack.addWidget(self.map_editor)

        viewport_column = QWidget(self)
        viewport_layout = QVBoxLayout(viewport_column)
        viewport_layout.setContentsMargins(0, 0, 0, 0)
        viewport_layout.setSpacing(0)
        viewport_layout.addWidget(self.route_inspector)
        viewport_layout.addWidget(self.junction_inspector)
        viewport_layout.addWidget(self.resource_inspector)
        viewport_layout.addWidget(self.base_inspector)
        viewport_layout.addWidget(self.map_stack, 1)
        viewport_layout.addWidget(self.active_tool_banner)

        workspace_row = QWidget(self)
        workspace_layout = QHBoxLayout(workspace_row)
        workspace_layout.setContentsMargins(0, 0, 0, 0)
        workspace_layout.setSpacing(0)
        workspace_layout.addWidget(self.tool_rail, 0)
        workspace_layout.addWidget(viewport_column, 1)

        workflow_tabs.setMinimumWidth(400)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setHandleWidth(1)
        splitter.addWidget(workspace_row)
        splitter.addWidget(workflow_tabs)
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
        self.statusBar().showMessage(f"Ready — {self._release_info.product_name}")
        self.terrain_workflow_panel.settings_panel.binding_error.connect(self.statusBar().showMessage)

        self.route_inspector.type_combo.currentIndexChanged.connect(
            lambda _index: self._route_type_changed(self.route_inspector.type_combo.currentData())
        )
        self.route_inspector.width_edit.editingFinished.connect(self._route_width_changed)
        self.route_inspector.width_previewed.connect(self._route_width_previewed)
        self.route_inspector.width_committed.connect(self._apply_selected_route_width)
        self.route_inspector.height_variation_committed.connect(self._apply_selected_route_variation)
        self.route_inspector.bend_button.clicked.connect(lambda: self.map_editor.set_tool(EditorTool.CURVE_ROUTE))
        self.junction_inspector.height_committed.connect(self._apply_selected_junction_height)
        self.junction_inspector.radius_previewed.connect(self._junction_radius_previewed)
        self.junction_inspector.radius_committed.connect(self._apply_selected_junction_radius)
        self.junction_inspector.radius_reset_requested.connect(self._reset_selected_junction_radius)
        self.junction_inspector.height_variation_committed.connect(self._apply_selected_junction_variation)
        self.resource_inspector.height_committed.connect(self._apply_selected_resource_height)
        self.base_inspector.height_committed.connect(self._apply_selected_base_height)
        self._refresh_active_tool_banner()

    @property
    def expert_mode(self) -> bool:
        return self._actions["expert_mode"].isChecked()

    def set_expert_mode(self, expert: bool) -> None:
        """D-142: simple mode hides raw Source settings; expert mode shows everything (UI preference only)."""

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
        # Expert settings need a wider column; the map keeps the rest.
        total = max(self.main_splitter.width(), self.width() - 12, 900)
        column = 700 if expert else 470
        self.main_splitter.setSizes([total - column, column])
        if self._settings is not None:
            self._settings.setValue(EXPERT_MODE_KEY, expert)
        self.statusBar().showMessage(
            "Expert mode on – every raw setting is visible." if expert
            else "Simple mode – draw bases, routes and resources, pick a landscape, generate."
        )

    def _scrollable(self, widget: QWidget) -> QScrollArea:
        area = QScrollArea(self)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidget(widget)
        return area

    def _cancel_active_generation(self, *, bump_id: bool = True) -> None:
        if bump_id:
            self._generation_id += 1
        if self._generation_cancel_event is not None:
            self._generation_cancel_event.set()
        self._stage_a_committed_generation_id = None

    def _on_controller_changed(self, state, analysis) -> None:
        del analysis
        terrain_changed = state.terrain_result is not self._last_state.terrain_result
        if self._generation_running and not self._committing_stage_a:
            if terrain_changed:
                self._cancel_active_generation()
            elif (
                self._generation_worker is not None
                and self._generation_inputs(self.controller.generation_state)
                != self._generation_inputs(self._generation_worker.request.state)
            ):
                self._cancel_active_generation()
        export_geometry_changed = (
            state.export_disp_power != self._last_state.export_disp_power
            or state.export_tile_width_hu != self._last_state.export_tile_width_hu
            or state.export_brush_depth_hu != self._last_state.export_brush_depth_hu
            or state.export_z_offset_hu != self._last_state.export_z_offset_hu
            or state.enable_terrain_vis_blockers != self._last_state.enable_terrain_vis_blockers
        )
        skybox_3d_changed = (
            state.skybox_3d_enabled != self._last_state.skybox_3d_enabled
            or state.skybox_3d_ridge_scale != self._last_state.skybox_3d_ridge_scale
            or state.skybox_3d_inner_power != self._last_state.skybox_3d_inner_power
        )
        textures_changed = state.textures != self._last_state.textures
        border_changed = (
            state.border_style != self._last_state.border_style
            or state.skybox != self._last_state.skybox
            or textures_changed
            or skybox_3d_changed
        )
        starter_only_changed = (
            state.manual_props != self._last_state.manual_props
            or state.generated_prop_overrides != self._last_state.generated_prop_overrides
            or state.prop_zones != self._last_state.prop_zones
            or state.foliage_erase_strokes != self._last_state.foliage_erase_strokes
            or state.structures != self._last_state.structures
            or state.starting_tickets != self._last_state.starting_tickets
            or state.starting_resources != self._last_state.starting_resources
            or state.map_name != self._last_state.map_name
            or state.auto_cubemaps_enabled != self._last_state.auto_cubemaps_enabled
            or state.map_config_text != self._last_state.map_config_text
            or export_geometry_changed
        )
        minimap_size_changed = (
            state.minimap_width_px != self._last_state.minimap_width_px
            or state.minimap_height_px != self._last_state.minimap_height_px
        )
        if not self._compile_running:
            if (terrain_changed and not self._generation_running) or (state.terrain_result is None and not self._generation_running):
                self._terrain_vmf_document = None
                self._starter_vmf_document = None
                self._artifacts = ArtifactState(project_path=self.controller.project_path)
            else:
                if minimap_size_changed:
                    self._artifacts = replace(self._artifacts, minimap_path=None)
                if export_geometry_changed or textures_changed:
                    self._terrain_vmf_document = None
                    self._artifacts = replace(
                        self._artifacts,
                        terrain_vmf_path=None,
                        compile_input_vmf_path=None,
                        bsp_path=None,
                        compile_result=None,
                        compile_target=None if self._artifacts.compile_target == "terrain" else self._artifacts.compile_target,
                    )
                if border_changed or starter_only_changed:
                    self._starter_vmf_document = None
                if border_changed:
                    self._artifacts = replace(
                        self._artifacts,
                        starter_vmf_path=None,
                        starter_compile_input_vmf_path=None,
                        starter_bsp_path=None,
                        deployed_bsp_path=None,
                        deployed_minimap_path=None,
                        starter_compile_result=None,
                        compile_target=None if self._artifacts.compile_target == "starter" else self._artifacts.compile_target,
                    )
        else:
            if export_geometry_changed or textures_changed:
                self._terrain_vmf_document = None
            if border_changed or starter_only_changed:
                self._starter_vmf_document = None
        self._last_state = state
        self._refresh()
        self._request_appearance()

    # ------------------------------------------------------------ 3D viewport & minimap sync (D-146)
    @property
    def viewport_3d(self) -> TerrainViewport3D | None:
        return self._viewport_3d

    def _ensure_viewport_3d(self) -> TerrainViewport3D:
        if self._viewport_3d is None:
            vp = TerrainViewport3D(self.controller, self)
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
            vp.message.connect(self.active_tool_banner.show_feedback)
            vp.context_changed.connect(self._refresh_active_tool_banner)
            vp.layout_edited.connect(self._schedule_auto_terrain_update)
            vp.viewport_changed.connect(self.terrain_workflow_panel.minimap_widget.set_viewport_bounds)
            vp.vmf_object_selected.connect(self._on_vmf_object_selected)
            vp.vmf_object_moved.connect(self._on_vmf_object_moved_3d)
            vp.vmf_place_requested.connect(self._on_vmf_place_3d)
            vp.vmf_object_delete_requested.connect(self._on_vmf_object_delete)
            vp.vmf_sculpt_dab.connect(self._on_vmf_sculpt_dab_3d)
            vp.vmf_sculpt_committed.connect(self._on_vmf_sculpt_committed_3d)
            vp.vmf_base_requested.connect(self._on_vmf_base_3d)
            vp.vmf_resource_requested.connect(self._on_vmf_resource_3d)
            vp.vmf_build_plot_requested.connect(self._on_vmf_build_plot_3d)
            vp.vmf_route_finished.connect(self._on_vmf_route_finished)
            vp.vmf_clear_sculpts_requested.connect(self._on_vmf_clear_sculpts)
            vp.vmf_block_zone_box_requested.connect(self._on_vmf_block_zone_box)
            vp.vmf_block_zone_erase_requested.connect(self._on_vmf_block_zone_erase)
            vp.vmf_clear_block_zones_requested.connect(self._on_vmf_clear_block_zones)
            vp.set_tool(self.map_editor.current_tool, emit=False)
            vp.set_symmetry_mode(self.map_editor.symmetry_mode, emit=False)
            vp.set_snap_grid_hu(self.map_editor.snap_grid_hu, emit=False)
            if self._game_dir is not None:
                vp.canvas._game_dir = self._game_dir
            self.map_stack.addWidget(vp)
            self._viewport_3d = vp
            if self._last_3d_appearance_rgb is not None and self._last_appearance_terrain is self.controller.terrain_result:
                vp.set_appearance_rgb(self._last_3d_appearance_rgb, self._last_appearance_terrain)
        return self._viewport_3d

    def _refresh_active_tool_banner(self) -> None:
        is_3d = self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d
        if self.scene_controller.is_external_scene_active:
            tool = self.map_editor.current_tool
            if tool is EditorTool.MEASURE:
                html = "<b>VMF Overlay · Measure (L):</b> Drag across the map for 3D BVH distance, slope &amp; sightline check."
            elif tool is EditorTool.SCULPT:
                bar = self._viewport_3d.tool_options_bar if (is_3d and self._viewport_3d is not None) else self.map_editor.tool_options_bar
                html = (
                    f"<b>VMF Sculpt ({bar.vmf_sculpt_mode}):</b> Left-drag directly on VMF displacements "
                    f"(size {bar.sculpt_radius_hu:.0f}, auto seam-stitching · <b>[ / ]</b> size · <b>Alt+drag</b> orbit · <b>Ctrl+Z</b> undo)."
                )
            elif tool is EditorTool.WALKABILITY_ZONE:
                bar = self._viewport_3d.tool_options_bar if (is_3d and self._viewport_3d is not None) else self.map_editor.tool_options_bar
                z_label = "Full Height" if bar.walkability_vmf_full_height else "Roof → Sky"
                if bar.walkability_brush_mode == "unblock":
                    html = (
                        f"<b>VMF Block Zones (Unblock -):</b> Click any pink/red Mapire clip box to remove it "
                        f"(radius {bar.walkability_radius_hu:.0f} · <b>[ / ]</b> size · <b>Ctrl+Z</b> undo)."
                    )
                else:
                    html = (
                        f"<b>VMF Block Zones ({z_label}, tools/toolsclip):</b> Left-drag a box (or click) over any "
                        "building, roof, or street to make it unwalkable without raising terrain · "
                        "<b>Roof → Sky</b> keeps rooms below walkable · <b>Ctrl+Z</b> undo."
                    )
            elif tool is EditorTool.BUILD_PLOT:
                html = "<b>VMF Build Plot:</b> Click on VMF displacements to flatten a smooth circular build pad at ground height."
            elif tool is EditorTool.BE_BASE:
                html = "<b>VMF BE Base (B):</b> Click in 2D or 3D to place/move <code>emp_imp_commander</code> snapped to the surface."
            elif tool is EditorTool.NF_BASE:
                html = "<b>VMF NF Base (N):</b> Click in 2D or 3D to place/move <code>emp_nf_commander</code> snapped to the surface."
            elif tool is EditorTool.RESOURCE:
                html = "<b>VMF Resource (R):</b> Click in 2D or 3D to add a linked <code>emp_resource_point</code> + prop pair."
            elif tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE):
                html = (
                    "<b>VMF Overlay · Road Route:</b> Click waypoints on VMF terrain · "
                    "<b>Double-click / Enter</b> to finish road overlay &amp; blend path · <b>Esc</b> cancel."
                )
            elif tool is EditorTool.PROP:
                html = "<b>VMF Overlay · Place Prop/Entity (G):</b> Click in 2D or 3D to place the selected Empires asset (ground-snapped)."
            elif tool is EditorTool.DELETE:
                html = "<b>VMF Overlay · Delete (X):</b> Click a prop/entity to non-destructively hide/remove it (Ctrl+Z undoes)."
            elif is_3d:
                html = "<b>VMF Overlay · 3D Edit:</b> Click/drag prop to move on 3D mesh · Drag ground to orbit · Right-drag + WASD to fly."
            else:
                html = "<b>VMF Overlay · 2D Edit:</b> Click/drag prop to move · Drag empty space to pan · Scroll to zoom · Switch to <b>3D</b>."
            self.tool_rail.set_current(tool)
            self.active_tool_banner.set_context(tool, html, is_3d=is_3d, gesture_active=False)
            return
        if is_3d and self._viewport_3d is not None:
            tool, html, gesture = self._viewport_3d.active_context()
        else:
            tool, html, gesture = self.map_editor.active_context()
        self.tool_rail.set_current(tool)
        self.active_tool_banner.set_context(tool, html, is_3d=is_3d, gesture_active=gesture)

    def _exit_active_tool(self) -> None:
        self.map_editor.cancel_vmf_zone_draw()
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            self._viewport_3d.handle_escape()
        else:
            self.map_editor.handle_escape()
        self._refresh_active_tool_banner()

    def _show_controls_guide(self) -> None:
        dialog = ControlsGuideDialog(self)
        dialog.exec()

    def _sync_viewport_3d_scene(self) -> None:
        if self._viewport_3d is None:
            return
        vmf_backend = self.scene_controller.vmf_backend
        if vmf_backend is not None:
            self._viewport_3d.set_scene_backend(
                vmf_backend,
                self.scene_controller.enabled_inspection_layers,
                reset_camera=(self._viewport_3d_scene_key != ("vmf", id(vmf_backend))),
                selected_object_id=self.scene_controller.selected_object_id,
                preview_package=self._vmf_preview_package,
            )
            self._viewport_3d_scene_key = ("vmf", id(vmf_backend))
            return
        state = self.controller.draft_state
        terrain = self.controller.terrain_result
        key = (
            # Identity, not value: a prop-only regeneration yields equal heights but new props.
            None if terrain is None else _Identity(terrain),
            state.border_style,
            state.skybox,
            state.skybox_3d_enabled,
            state.skybox_3d_ridge_scale,
            state.skybox_3d_inner_power,
            state.export_disp_power,
            state.export_tile_width_hu,
            state.export_brush_depth_hu,
            state.textures,
            state.be_base,
            state.nf_base,
            state.resources,
            state.build_plots,
            state.manual_props,
            state.generated_prop_overrides,
            state.prop_zones,
            state.foliage_erase_strokes,
            state.structures,
            state.junctions,
            state.routes,
            state.terrain_settings.cover_density,
            state.terrain_settings.tree_amount,
            state.terrain_settings.bush_amount,
            state.terrain_settings.rock_amount,
            state.terrain_settings.field_tree_amount,
            state.terrain_settings.sculpt_strokes,
            state.terrain_settings.walkability_mode,
            state.terrain_settings.walkability_overrides,
            state.terrain_settings.walkability_brush_strokes,
        )
        if key == self._viewport_3d_scene_key:
            return
        self._viewport_3d_scene_key = key
        if self._viewport_3d.canvas._scene_backend is not None:
            self._viewport_3d.set_scene_backend(None)
        self._viewport_3d.set_scene(state, terrain, self.map_editor.overlay_flags)

    def _on_map_view_mode_changed(self, view: str) -> None:
        has_3d = self.controller.terrain_result is not None or self.scene_controller.is_external_scene_active
        if view == VIEW_3D and has_3d:
            self.map_editor.commit_active_sculpt()
            vp = self._ensure_viewport_3d()
            vp.set_tool(self.map_editor.current_tool, emit=False)
            vp.tool_options_bar.sync_sculpt_options_from(self.map_editor.tool_options_bar)
            vp.set_symmetry_mode(self.map_editor.symmetry_mode, emit=False)
            vp.set_snap_grid_hu(self.map_editor.snap_grid_hu, emit=False)
            vp.set_overlay_flags(self.map_editor.overlay_flags)
            self._sync_viewport_3d_scene()
            self.map_stack.setCurrentWidget(vp)
            vp.view_switch.set_view(VIEW_3D, True)
            vp.canvas.setFocus()
        else:
            if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
                self._viewport_3d.commit_active_sculpt()
                self.map_editor.tool_options_bar.sync_sculpt_options_from(self._viewport_3d.tool_options_bar)
            self.map_stack.setCurrentWidget(self.map_editor)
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
        if self._viewport_3d is not None:
            self._viewport_3d.set_overlay_flags(flags)

    def _on_3d_overlays_changed(self, flags) -> None:
        self._sync_skybox_action(bool(flags.skybox))
        self._sync_props_action(bool(flags.props))
        self.map_editor.set_overlay_flags(flags)

    def _apply_2d_appearance_for_props(self, *, force: bool = False) -> None:
        terrain = self._last_appearance_terrain
        if terrain is None or terrain is not self.controller.terrain_result:
            return
        show_props = bool(self.map_editor.overlay_flags.props)
        if not force and self._last_2d_appearance_props_shown == show_props:
            return
        if (
            not force
            and show_props
            and self._appearance_thread is not None
            and self._appearance_request is not None
            and self._last_appearance_prop_key != self._appearance_request.prop_key
        ):
            return
        if show_props or self._last_3d_appearance_rgb is None:
            rgb = self._last_2d_appearance_rgb
            if rgb is None:
                return
            if self._last_2d_appearance_qimage is not None:
                self.map_editor.stage_appearance_qimage(rgb, self._last_2d_appearance_qimage)
        else:
            rgb = self._last_3d_appearance_rgb
        self._last_2d_appearance_props_shown = show_props
        self.map_editor.set_terrain_appearance(rgb, terrain)
        self.terrain_workflow_panel.minimap_widget.set_appearance_image(
            self.map_editor.appearance_qimage, terrain
        )

    def _on_2d_tool_changed(self, _tool_value: str) -> None:
        self.tool_rail.set_current(self.map_editor.current_tool)
        if self._viewport_3d is not None:
            self._viewport_3d.set_tool(self.map_editor.current_tool, emit=False)
        self._refresh_active_tool_banner()

    def _on_3d_tool_changed(self, tool: EditorTool) -> None:
        self.tool_rail.set_current(tool)
        self.map_editor.set_tool(tool)
        self._refresh_active_tool_banner()

    def _on_2d_symmetry_changed(self, mode) -> None:
        if self._viewport_3d is not None:
            self._viewport_3d.set_symmetry_mode(mode, emit=False)

    def _on_3d_symmetry_changed(self, mode) -> None:
        self.map_editor.set_symmetry_mode(mode)

    def _effective_symmetry_mode(self, requested: SymmetryMode) -> SymmetryMode:
        if requested is not SymmetryMode.OFF:
            return requested
        if self.map_editor.symmetry_mode is not SymmetryMode.OFF:
            return self.map_editor.symmetry_mode
        return resolve_symmetry_mode(self.controller.draft_state, SymmetryMode.OFF)

    def _symmetry_status_summary(self, requested: SymmetryMode) -> str:
        mode = self._effective_symmetry_mode(requested)
        m = self.controller.measure_symmetry(mode)
        label = {
            SymmetryMode.POINT_180: "180°",
            SymmetryMode.MIRROR_X: "Mirror X",
            SymmetryMode.MIRROR_Y: "Mirror Y",
            SymmetryMode.QUAD_XY: "4-Way",
            SymmetryMode.OFF: "Auto",
        }[m.mode]
        if m.is_symmetric:
            return f"Already symmetric ({label})"
        parts = [f"max Δ {m.max_position_error_hu:.0f} HU"]
        if m.total_unmatched:
            parts.append(f"{m.total_unmatched} unmatched")
        return f"{label} · {' · '.join(parts)}"

    def _on_fix_symmetry_requested(self, options: SymmetryFixOptions) -> None:
        if self.scene_controller.is_external_scene_active:
            return
        had_terrain = self.controller.terrain_result is not None
        effective_mode = self._effective_symmetry_mode(options.mode)
        effective_opts = replace(options, mode=effective_mode)
        try:
            result = self.controller.fix_symmetry(effective_opts)
        except CoreError as exc:
            msg = f"Fix Symmetry failed: {exc}"
            self.statusBar().showMessage(msg)
            self.active_tool_banner.show_feedback(msg)
            return
        if not result.changed:
            label = {
                SymmetryMode.POINT_180: "180° Point",
                SymmetryMode.MIRROR_X: "Mirror X",
                SymmetryMode.MIRROR_Y: "Mirror Y",
                SymmetryMode.QUAD_XY: "4-Way (↔ X + ↕ Y)",
                SymmetryMode.OFF: "Auto",
            }[result.report.mode]
            if result.report.warnings:
                msg = f"Warning: {result.report.warnings[0]}"
            elif (
                result.report.mode is SymmetryMode.POINT_180
                and not self.controller.measure_symmetry(SymmetryMode.QUAD_XY).is_symmetric
            ):
                msg = (
                    "Already 180° symmetric (BE = NF distance). "
                    "Use Fix Sym ▾ → Straighten 4-Way (↔ X + ↕ Y) to align axes."
                )
            else:
                msg = f"Map is already symmetric ({label})."
            self.statusBar().showMessage(msg)
            self.active_tool_banner.show_feedback(msg)
            return
        msg = format_symmetry_report(result.report)
        self.statusBar().showMessage(msg)
        self.active_tool_banner.show_feedback(msg)
        if had_terrain and result.terrain_invalidated:
            if self.controller.terrain_generation_pending:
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

    # ------------------------------------------------------------ in-game look (D-144)
    def _request_appearance(self) -> None:
        if self._closing:
            return
        state = self.controller.state
        terrain = state.terrain_result
        game_dir = self._game_dir
        previous = self._appearance_request
        views_pending = self.controller.terrain_views_pending
        props_ready = (not views_pending) or self.controller.has_cached_base_props()
        includes_generated = props_ready
        # When Stage A just committed and procedural props are ~90 ms away in Stage B1,
        # hold the previous textured frame rather than flashing a bare treeless map.
        if (
            terrain is not None
            and game_dir is not None
            and views_pending
            and not props_ready
            and self._generation_running
            and float(state.terrain_settings.cover_density) > 0.0
        ):
            self.map_editor.set_appearance_pending(True)
            self.terrain_workflow_panel.minimap_widget.set_appearance_pending(True)
            return
        same_base = (
            previous is not None
            and terrain is previous.terrain
            and appearance_base_inputs(state, game_dir) == previous.base_inputs
        )
        prop_key = appearance_prop_key(state, includes_generated_props=includes_generated)
        if same_base and prop_key == previous.prop_key:
            return
        reuse_base_rgb = (
            self._last_3d_appearance_rgb
            if same_base and self._last_3d_appearance_rgb is not None and self._last_appearance_terrain is terrain
            else None
        )
        if terrain is None:
            placements = None
        elif self.controller.has_cached_base_props():
            placements = self.controller.prop_placements()
        elif views_pending:
            placements = self.controller.prop_placements(allow_compute=False)
        else:
            placements = None
        if terrain is None or game_dir is None:
            request = None
            cancel_event = None
        else:
            target_px = (
                self._last_appearance_px
                if reuse_base_rgb is not None and self._last_appearance_px > 0
                else APPEARANCE_PREVIEW_PX
            )
            self._appearance_generation_id += 1
            cancel_event = Event()
            request = AppearanceRequest(
                state,
                terrain,
                game_dir,
                longest_side_px=target_px,
                placements=placements,
                base_rgb=reuse_base_rgb,
                generation_id=self._appearance_generation_id,
                cancel_event=cancel_event,
                includes_generated_props=includes_generated,
            )
        if request is None and previous is None:
            return
        if self._appearance_cancel_event is not None:
            self._appearance_cancel_event.set()
        if request is None:
            self._appearance_generation_id += 1
        self._appearance_request = request
        self._appearance_cancel_event = cancel_event
        hold_visual = (
            request is not None
            and previous is not None
            and previous.game_dir == game_dir
            and self._last_appearance_terrain is not None
        )
        self.map_editor.set_appearance_pending(hold_visual)
        self.terrain_workflow_panel.minimap_widget.set_appearance_pending(hold_visual)
        if not same_base:
            self._last_2d_appearance_rgb = None
            self._last_2d_appearance_qimage = None
            self._last_2d_appearance_props_shown = None
            self._last_3d_appearance_rgb = None
            self._last_appearance_terrain = None
            self._last_appearance_prop_key = None
            self._last_appearance_px = 0
            if self._viewport_3d is not None and not hold_visual:
                self._viewport_3d.set_appearance_rgb(None, terrain)
        if not same_base or reuse_base_rgb is None:
            self.map_editor.set_terrain_appearance(self._last_3d_appearance_rgb, self._last_appearance_terrain)
            self.terrain_workflow_panel.minimap_widget.set_appearance_image(
                self.map_editor.appearance_qimage, self._last_appearance_terrain
            )
        if request is not None and self._appearance_thread is None:
            self._start_appearance(request)

    def _start_appearance(self, request: AppearanceRequest) -> None:
        worker = AppearanceWorker(request)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.succeeded.connect(self._appearance_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._appearance_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        # No worker.deleteLater (D-143): the reference dropped in _appearance_finished deletes it once.
        thread.finished.connect(self._appearance_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._appearance_worker = worker
        self._appearance_thread = thread
        self.map_editor.hint.show_text("Rendering the in-game look from the Empires textures…")
        thread.start()

    def _appearance_succeeded(self, result: AppearanceResult) -> None:
        if (
            self._closing
            or result.request is not self._appearance_request
            or result.request.generation_id != self._appearance_generation_id
        ):
            return
        self._last_2d_appearance_rgb = result.image.rgb
        self._last_2d_appearance_qimage = result.qimage
        self._last_3d_appearance_rgb = result.image.rgb_without_props
        self._last_appearance_terrain = result.request.terrain
        self._last_appearance_prop_key = result.request.prop_key
        self._last_appearance_px = max(result.image.rgb.shape[:2])
        self.terrain_workflow_panel.minimap_widget.set_appearance_pending(False)
        self._apply_2d_appearance_for_props(force=True)
        if self._viewport_3d is not None and not self.scene_controller.is_external_scene_active:
            self._viewport_3d.set_appearance_rgb(self._last_3d_appearance_rgb, result.request.terrain)
        # Progressive 1024 -> 2048 px background upgrade once props are included.
        if (
            result.request.includes_generated_props
            and result.request.longest_side_px < APPEARANCE_FULL_PX
            and self._last_appearance_px >= APPEARANCE_PREVIEW_PX
        ):
            self._appearance_generation_id += 1
            upgrade_cancel = Event()
            self._appearance_cancel_event = upgrade_cancel
            self._appearance_request = AppearanceRequest(
                result.request.state,
                result.request.terrain,
                result.request.game_dir,
                longest_side_px=APPEARANCE_FULL_PX,
                placements=result.request.placements,
                base_rgb=None,
                generation_id=self._appearance_generation_id,
                cancel_event=upgrade_cancel,
                includes_generated_props=True,
            )
            self.map_editor.hint.show_text("Terrain preview ready – refining detail…")
            return
        self.map_editor.hint.show_text("Terrain view previews materials, lighting, tracks and props.")

    def _appearance_failed(self, request: AppearanceRequest, message: str) -> None:
        if (
            self._closing
            or request is not self._appearance_request
            or request.generation_id != self._appearance_generation_id
        ):
            return
        self._last_2d_appearance_rgb = None
        self._last_2d_appearance_qimage = None
        self._last_2d_appearance_props_shown = None
        self._last_appearance_prop_key = None
        self.map_editor.set_appearance_pending(False)
        self.terrain_workflow_panel.minimap_widget.set_appearance_pending(False)
        self.terrain_workflow_panel.minimap_widget.set_appearance_image(None, None)
        if self._viewport_3d is not None:
            self._viewport_3d.set_appearance_rgb(None, self.controller.terrain_result)
        self.map_editor.hint.show_text(f"In-game look unavailable: {message} – showing relief shading.")

    def _appearance_finished(self) -> None:
        thread = self._appearance_thread
        worker = self._appearance_worker
        self._appearance_thread = None
        self._appearance_worker = None
        if thread is not None:
            thread.deleteLater()
        request = self._appearance_request
        if not self._closing and request is not None and worker is not None and request is not worker.request:
            self._start_appearance(request)
        elif not self._closing and self._appearance_thread is None and self.map_editor._appearance_pending:
            self._request_appearance()

    def wait_for_appearance(self) -> None:
        """Wait for the current render and any replacement queued by the UI."""

        while self._appearance_thread is not None:
            self._appearance_thread.wait()
            QApplication.processEvents()

    def _choose_game_dir(self) -> None:
        start = str(self._game_dir) if self._game_dir else ""
        chosen = QFileDialog.getExistingDirectory(self, "Choose the Empires game folder (contains gameinfo.txt)", start)
        if not chosen:
            return
        if not is_empires_game_dir(chosen):
            QMessageBox.warning(self, "Not an Empires game folder", f"{chosen} has no gameinfo.txt.")
            return
        self._game_dir = Path(chosen)
        if self._settings is not None:
            self._settings.setValue(GAME_DIR_KEY, chosen)
        if self._viewport_3d is not None:
            self._viewport_3d.canvas._game_dir = self._game_dir
            self._viewport_3d_scene_key = None
            self._sync_viewport_3d_scene()
        self.textures_panel.refresh_catalog()
        self._request_appearance()

    def _open_texture_paint_tool(self) -> None:
        if self.scene_controller.is_external_scene_active:
            return
        self.map_editor.set_tool(EditorTool.TEXTURE_PAINT)
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            self._viewport_3d.set_tool(EditorTool.TEXTURE_PAINT, emit=False)
            self._viewport_3d.canvas.setFocus()
        else:
            self.map_editor.setFocus()
        self._refresh_active_tool_banner()

    def _open_batch_textures_dialog(self) -> None:
        catalog, thumb_cache = self.textures_panel.catalog_and_cache()
        entries = self.textures_panel.usable_entries()
        dialog = BatchTexturesDialog(
            self.controller,
            catalog=catalog,
            thumbnail_cache=thumb_cache,
            entries=entries,
            parent=self,
        )
        dialog.exec()

    def _refresh(self) -> None:
        self.map_editor.refresh()
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            if self.controller.terrain_result is None and not self.scene_controller.is_external_scene_active:
                self.map_stack.setCurrentWidget(self.map_editor)
            else:
                self._sync_viewport_3d_scene()
        self.analysis_panel.set_result(self.controller.analysis)
        rush_key = (id(self.controller.state), id(self.controller.terrain_result))
        if rush_key != self._rush_cache_key:
            try:
                rush_result = analyze_rush_timing(
                    self.controller.state,
                    terrain=self.controller.terrain_result,
                )
            except CoreError:
                rush_result = None
            self._rush_cache_key = rush_key
            self._rush_cache_refs = (self.controller.state, self.controller.terrain_result)
            self._rush_cache_result = rush_result
        self.analysis_panel.set_rush_timing(self._rush_cache_result)
        self.map_check_panel.set_items(
            map_check_items(
                self.controller.analysis,
                self.controller.terrain_result,
                self.controller.terrain_analysis,
                self.controller.sightlines,
                terrain_stale=self.controller.terrain_generation_pending,
            )
        )
        compile_available = (
            not self.controller.terrain_generation_pending
            and self.controller.terrain_result is not None
            and self._terrain_vmf_document is not None
            and self._artifacts.terrain_vmf_path is not None
            and self._artifacts.terrain_vmf_path.is_file()
            and (
                self._artifacts.launch_resolution is None
                or self._artifacts.launch_resolution.available
            )
            and not self._compile_running
        )
        starter_compile_available = (
            not self.controller.terrain_generation_pending
            and self.controller.terrain_result is not None
            and (
                self._artifacts.launch_resolution is None
                or self._artifacts.launch_resolution.available
            )
            and not self._compile_running
        )
        launch_plan = self._current_empires_launch_plan()
        launch_available = (
            not self._compile_running
            and not self._generation_running
            and launch_plan is not None
            and launch_plan.available
        )
        stale_note = (
            " (Project has uncompiled changes — recompile to test latest edits.)"
            if (self.controller.terrain_generation_pending or self.controller.dirty)
            else ""
        )
        launch_tip = (
            f"Launch Empires directly into {launch_plan.map_name} ({launch_plan.display_text}).{stale_note}"
            if launch_plan is not None and launch_plan.available
            else (
                launch_plan.diagnostic_message
                if launch_plan is not None and launch_plan.diagnostic_message
                else "Compile & deploy the map first to enable Launch Map in Empires."
            )
        )
        cubemap_plan = self._current_cubemap_build_plan()
        cubemap_available = (
            not self._compile_running
            and not self._generation_running
            and not self._cubemap_running
            and cubemap_plan is not None
            and cubemap_plan.available
        )
        cubemap_tip = (
            f"Run Empires DX9 client to bake real HDR+LDR cubemaps for {cubemap_plan.map_name} ({cubemap_plan.display_text})."
            if cubemap_plan is not None and cubemap_plan.available
            else (
                cubemap_plan.diagnostic_message
                if cubemap_plan is not None and cubemap_plan.diagnostic_message
                else "Compile & deploy the map first to enable optional DX9 cubemap baking."
            )
        )
        vis_status = self._cached_vis_status_text(self.controller.draft_state, self.controller.terrain_result)
        self.terrain_workflow_panel.refresh(
            self.controller.state,
            self.controller.terrain_result,
            self.controller.minimap_result,
            self._generation_running,
            compile_available,
            draft_state=self.controller.draft_state,
            terrain_stale=self.controller.terrain_generation_pending,
            starter_compile_available=starter_compile_available,
            launch_empires_available=launch_available,
            launch_empires_tooltip=launch_tip,
            build_cubemaps_available=cubemap_available,
            build_cubemaps_tooltip=cubemap_tip,
            vis_status_text=vis_status,
        )
        self.terrain_workflow_panel.set_compile_resolution(self._artifacts.launch_resolution)
        self.terrain_analysis_panel.set_result(
            self.controller.terrain_result,
            self.controller.terrain_analysis,
            self.controller.terrain_analysis_error,
            sightlines=self.controller.sightlines,
            sightlines_error=self.controller.sightlines_error,
        )
        if self._pending_map_config_text is None:
            self.artifacts_panel.set_map_config(
                self.controller.draft_state.map_name,
                self.controller.draft_state.map_config_text,
            )
        else:
            self.artifacts_panel.map_config_widget.set_map_name(self.controller.draft_state.map_name)
        self.artifacts_panel.set_cubemap_action_state(
            cubemap_available,
            cubemap_tip,
            busy=self._cubemap_running,
            status_text=self._artifacts.cubemap_status_text,
        )
        self.artifacts_panel.set_state(
            self._artifacts.with_project_path(self.controller.project_path),
            terrain_stale=self.controller.terrain_generation_pending,
        )
        caps = self.scene_controller.capabilities
        proc_ok = caps.supports_procedural_generation
        vmf_active = self.scene_controller.is_external_scene_active
        self._actions["save"].setEnabled(
            (proc_ok and (self.controller.dirty or self.controller.project_path is not None))
            or vmf_active
        )
        self._actions["undo"].setEnabled(
            (proc_ok and self.controller.can_undo) or (vmf_active and self.scene_controller.can_undo_overlay)
        )
        self._actions["redo"].setEnabled(
            (proc_ok and self.controller.can_redo) or (vmf_active and self.scene_controller.can_redo_overlay)
        )
        self._actions["generate_terrain"].setEnabled(proc_ok and not self._generation_running)
        self._actions["compare_seeds"].setEnabled(proc_ok and not self._generation_running)
        self._actions["batch_textures"].setEnabled(proc_ok)
        self._actions["fix_symmetry"].setEnabled(proc_ok)
        self._actions["export_vmf_scene"].setEnabled(vmf_active)
        self._actions["close_vmf_scene"].setEnabled(vmf_active)
        self.terrain_workflow_panel.setEnabled(proc_ok)
        self.skybox_panel.setEnabled(proc_ok)
        self.textures_panel.setEnabled(proc_ok)
        if proc_ok:
            allowed_tools = None
        elif caps.supports_displacement_deltas:
            allowed_tools = frozenset({
                EditorTool.SELECT,
                EditorTool.BE_BASE,
                EditorTool.NF_BASE,
                EditorTool.RESOURCE,
                EditorTool.MAIN_ROUTE,
                EditorTool.SIDE_ROUTE,
                EditorTool.BUILD_PLOT,
                EditorTool.PROP,
                EditorTool.WALKABILITY_ZONE,
                EditorTool.SCULPT,
                EditorTool.MEASURE,
            })
        elif caps.supports_entity_kv_edit:
            allowed_tools = frozenset({
                EditorTool.SELECT,
                EditorTool.BE_BASE,
                EditorTool.NF_BASE,
                EditorTool.RESOURCE,
                EditorTool.MAIN_ROUTE,
                EditorTool.SIDE_ROUTE,
                EditorTool.PROP,
                EditorTool.WALKABILITY_ZONE,
                EditorTool.MEASURE,
            })
        else:
            allowed_tools = frozenset({EditorTool.SELECT, EditorTool.MEASURE})
        self.tool_rail.set_enabled_tools(allowed_tools)
        terrain_stale = self.controller.terrain_generation_pending
        self._actions["export_minimap"].setEnabled(
            proc_ok and not self._generation_running and not terrain_stale and self.controller.terrain_result is not None
        )
        self._actions["export_vmf"].setEnabled(
            proc_ok and not self._generation_running and not terrain_stale and self.controller.terrain_result is not None
        )
        self._actions["compile_vmf"].setEnabled(
            (proc_ok and not self._generation_running and compile_available)
            or (vmf_active and not self._compile_running)
        )
        self._actions["export_starter_vmf"].setEnabled(
            proc_ok and not self._generation_running and not terrain_stale and self.controller.terrain_result is not None
        )
        self._actions["compile_starter"].setEnabled(proc_ok and not self._generation_running and starter_compile_available)
        self._actions["cancel_compile"].setEnabled(self._compile_running)
        self._actions["launch_empires"].setEnabled(proc_ok and launch_available)
        self._actions["build_cubemaps"].setEnabled(proc_ok and cubemap_available)
        self._update_route_inspector()
        if vmf_active and self.scene_controller.vmf_backend is not None:
            vmf_name = self.scene_controller.vmf_backend.scene_name
            ov_dirty = " *" if self.scene_controller.is_overlay_dirty else ""
            self.setWindowTitle(
                f"{self._release_info.product_name} — "
                f"[VMF Overlay] {vmf_name}.vmf{ov_dirty}"
            )
        else:
            path_name = self.controller.project_path.name if self.controller.project_path else "untitled"
            dirty_marker = " *" if self.controller.dirty else ""
            self.setWindowTitle(
                f"{self._release_info.product_name} — "
                f"{path_name}{dirty_marker}"
            )

    # ------------------------------------------------------------ Non-Destructive VMF Scene (D-160)
    def open_vmf_scene(
        self,
        vmf_path: str | Path,
        *,
        use_disk_cache: bool = True,
    ) -> None:
        """Load a Source/Empires VMF into read-only scene mode and lock procedural generators."""
        if self._appearance_cancel_event is not None:
            self._appearance_cancel_event.set()
        backend, report = self.scene_controller.open_vmf_scene(
            vmf_path,
            game_dir=self._game_dir,
            use_disk_cache=use_disk_cache,
        )
        # Build true-to-game VTF/VMT/StudioMDL preview package once and share between 2D & 3D (D-163).
        pkg = None
        try:
            from source.vmf_scene.vmf_preview_assets import build_vmf_preview_package

            pkg = build_vmf_preview_package(backend, game_dir=self._game_dir, max_texture_px=512)
        except Exception:
            pkg = None
        self._vmf_preview_package = pkg
        self.map_editor.set_tool(EditorTool.SELECT)
        self.map_editor.set_scene_backend(backend, preview_package=pkg)
        self.map_editor.view_switch.set_view(self.map_editor.view_mode, True)
        self.vmf_inspector_panel.set_scene(backend, report)
        self.vmf_inspector_panel.show()
        if self._vmf_tab_widget is None:
            self._vmf_tab_widget = self._scrollable(self.vmf_inspector_panel)
            self.workflow_tabs.addTab(self._vmf_tab_widget, "VMF Scene")
        self.workflow_tabs.setCurrentWidget(self._vmf_tab_widget)
        if self._viewport_3d is not None:
            self._viewport_3d_scene_key = None
            self._sync_viewport_3d_scene()
        self._refresh()
        self.statusBar().showMessage(
            f"Loaded VMF scene '{backend.scene_name}' ({backend.base_data.stats.triangles:,} tris, "
            f"{backend.base_data.stats.load_time_ms:.0f} ms)"
        )

    def _open_vmf_scene_dialog(self) -> None:
        start_dir = str(self._project_dir) if self._project_dir is not None else ""
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Open Source VMF Scene (Non-Destructive Overlay)",
            start_dir,
            "Valve Map Files (*.vmf);;All Files (*)",
        )
        if not selected:
            return
        try:
            self.open_vmf_scene(selected)
        except Exception as error:
            QMessageBox.critical(self, "Failed to load VMF scene", str(error))

    def _export_vmf_scene_dialog(self) -> None:
        backend = self.scene_controller.vmf_backend
        if backend is None:
            return
        from source.vmf_scene import default_mapire_export_path

        default_out = default_mapire_export_path(backend.base_data.source_vmf_path)
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Export VMF Scene (Non-Destructive)",
            str(default_out),
            "Valve Map Files (*.vmf)",
        )
        if not selected:
            return
        try:
            exported = self.scene_controller.export_vmf_scene(selected)
            rep = self.scene_controller.last_export_report
            if rep is not None:
                self.statusBar().showMessage(
                    f"Exported VMF to {exported} "
                    f"(moved {rep.moved_count}, kv {rep.kv_edited_count}, deleted {rep.deleted_count}, "
                    f"added {rep.added_count}, procedural {rep.procedural_count}, "
                    f"sculpted disps {rep.displacements_edited_count}, "
                    f"block clips {rep.block_volumes_added_count})"
                )
            else:
                self.statusBar().showMessage(f"Exported VMF cleanly to {exported}")
        except Exception as error:
            QMessageBox.critical(self, "VMF export failed", str(error))

    def _save_vmf_sidecar_dialog(self) -> bool:
        backend = self.scene_controller.vmf_backend
        if backend is None:
            return False
        from core.scene import default_sidecar_path

        default_sc = self.scene_controller.sidecar_path or default_sidecar_path(
            backend.base_data.source_vmf_path
        )
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Save VMF Overlay Sidecar (*.mapire.json)",
            str(default_sc),
            "Mapire Overlay (*.mapire.json);;JSON (*.json)",
        )
        if not selected:
            return False
        try:
            saved = self.scene_controller.save_sidecar(selected)
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(f"Saved VMF overlay sidecar to {saved}")
            return True
        except Exception as error:
            QMessageBox.critical(self, "Overlay save failed", str(error))
            return False

    def _load_vmf_sidecar_dialog(self) -> None:
        backend = self.scene_controller.vmf_backend
        if backend is None:
            return
        start_dir = str(Path(backend.base_data.source_vmf_path).parent)
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Load VMF Overlay Sidecar (*.mapire.json)",
            start_dir,
            "Mapire Overlay (*.mapire.json);;JSON (*.json)",
        )
        if not selected:
            return
        try:
            recon = self.scene_controller.load_sidecar(selected)
            self._sync_vmf_overlay_views(refresh_panel=True)
            msg = f"Loaded overlay {Path(selected).name} ({recon.applied_override_count} overrides"
            if recon.conflicts:
                msg += f", {len(recon.conflicts)} orphaned Hammer-ID conflicts"
            if not recon.sha256_matches:
                msg += ", SHA-256 mismatch!"
            msg += ")"
            self.statusBar().showMessage(msg)
        except Exception as error:
            QMessageBox.critical(self, "Overlay load failed", str(error))

    def _sync_vmf_overlay_views(self, *, refresh_panel: bool = True) -> None:
        backend = self.scene_controller.vmf_backend
        if backend is None:
            return
        sel_id = self.scene_controller.selected_object_id
        self.map_editor.set_vmf_selected_object(sel_id)
        self.map_editor.update()
        if self._viewport_3d is not None:
            self._viewport_3d.set_scene_backend(
                backend,
                self.scene_controller.enabled_inspection_layers,
                reset_camera=False,
                selected_object_id=sel_id,
                preview_package=self._vmf_preview_package,
            )
        if refresh_panel:
            self.map_editor.tool_options_bar.clear_sculpts_button.setEnabled(
                bool(backend.overlay.displacement_deltas)
            )
            self.map_editor.tool_options_bar.clear_walkability_button.setEnabled(
                bool(backend.overlay.block_volumes())
            )
            self.vmf_inspector_panel.set_scene(
                backend,
                self.scene_controller.analysis_report,
                selected_object=self.scene_controller.selected_object,
            )
            self._actions["undo"].setEnabled(self.scene_controller.can_undo_overlay)
            self._actions["redo"].setEnabled(self.scene_controller.can_redo_overlay)
            ov_dirty = " *" if self.scene_controller.is_overlay_dirty else ""
            self.setWindowTitle(
                f"{self._release_info.product_name} — "
                f"[VMF Overlay] {backend.scene_name}.vmf{ov_dirty}"
            )

    def _on_vmf_object_selected(self, object_id: str | None) -> None:
        self.scene_controller.select_object(object_id)
        self._sync_vmf_overlay_views(refresh_panel=True)

    def _on_vmf_object_moved_2d(self, object_id: str, x: float, y: float, record_history: bool) -> None:
        cur = self.scene_controller.vmf_backend.objects.get(object_id) if self.scene_controller.vmf_backend else None
        if cur is None:
            return
        self.scene_controller.move_object(
            object_id,
            origin=(x, y, cur.origin[2]),
            ground_snap=True,
            record_history=record_history,
        )
        self._sync_vmf_overlay_views(refresh_panel=record_history)

    def _on_vmf_object_moved_3d(
        self, object_id: str, x: float, y: float, z: float, record_history: bool
    ) -> None:
        self.scene_controller.move_object(
            object_id,
            origin=(x, y, z),
            ground_snap=False,
            record_history=record_history,
        )
        self._sync_vmf_overlay_views(refresh_panel=record_history)

    def _on_vmf_entity_transform_applied(
        self, object_id: str, origin: tuple[float, float, float], angles: tuple[float, float, float], ground_snap: bool
    ) -> None:
        self.scene_controller.move_object(
            object_id, origin=origin, angles=angles, ground_snap=ground_snap, record_history=True
        )
        self._sync_vmf_overlay_views(refresh_panel=True)

    def _on_vmf_entity_kv_applied(self, object_id: str, values: dict[str, str]) -> None:
        self.scene_controller.set_object_kv(object_id, values)
        self._sync_vmf_overlay_views(refresh_panel=True)
        self.statusBar().showMessage(f"Updated KV on {object_id}: {values}")

    def _on_vmf_object_delete(self, object_id: str) -> None:
        if self.scene_controller.delete_object(object_id):
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(f"Deleted {object_id} in overlay (Ctrl+Z to undo)")

    def _on_vmf_object_restore(self, hammer_id: int) -> None:
        if self.scene_controller.restore_base_object(hammer_id):
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(f"Reverted Hammer ID #{hammer_id} to base VMF")

    def _on_vmf_place_mode_requested(self) -> None:
        self.map_editor.set_tool(EditorTool.PROP)
        if self._viewport_3d is not None:
            self._viewport_3d.set_tool(EditorTool.PROP, emit=False)
        self._refresh_active_tool_banner()

    def _browse_vmf_3d_prop_model(self) -> None:
        from .prop_picker_dialog import PropPickerDialog

        dlg = PropPickerDialog(game_dir=self._game_dir, parent=self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        entry = dlg.selected_entry
        if entry is None:
            return
        low = entry.model_path.lower()
        is_foliage = (
            entry.kind_id in ("tree", "tree_small", "bush")
            or "foliage" in low
            or "/trees/" in low
        )
        self.vmf_inspector_panel.set_custom_catalog_model(
            entry.model_path,
            skin=entry.skin,
            is_foliage=is_foliage,
        )
        self._on_vmf_place_mode_requested()
        self.statusBar().showMessage(f"Selected 3D prop model: {entry.model_path} (click in 2D/3D to place)")

    def _on_vmf_auto_slope_alpha(self, slope_start: float, slope_full: float, invert: bool) -> None:
        count = self.scene_controller.apply_vmf_auto_slope_alpha(
            slope_start_deg=slope_start,
            slope_full_deg=slope_full,
            invert=invert,
        )
        if count > 0:
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(
                f"Applied slope blend alpha ({slope_start:.0f}°–{slope_full:.0f}°"
                f"{', inverted' if invert else ''}) to {count:,} displacement vertices. Ctrl+Z undoes."
            )
        else:
            self.statusBar().showMessage("No VMF displacement vertices available for slope blend alpha.")

    def _on_vmf_route_finished(self, points_xy: tuple[tuple[float, float], ...]) -> None:
        if len(points_xy) < 2:
            return
        from source.empires_starter import effective_track_options

        track_w, _ = effective_track_options(self.controller.state)
        eff_w = float(track_w) if track_w >= 64.0 else 384.0
        route = self.scene_controller.add_vmf_overlay_route(
            points_xy,
            width_hu=eff_w,
            add_decal=True,
            paint_blend_alpha=True,
        )
        if route is not None:
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(
                f"Placed VMF overlay route {route.route_id} ({len(points_xy)} pts). Ctrl+Z undoes."
            )

    def _on_vmf_place_2d(self, x: float, y: float) -> None:
        entry = self.vmf_inspector_panel.active_catalog_entry()
        if entry is None:
            return
        created = self.scene_controller.add_entity(
            entry.classname,
            (x, y, 0.0),
            model=entry.model,
            keyvalues=entry.default_keyvalues,
            kind=entry.kind,
            ground_snap=True,
            z_offset_hu=entry.z_offset_hu,
        )
        if created is not None:
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(f"Placed {created.classname} ({created.object_id}) at ({created.origin[0]:.0f}, {created.origin[1]:.0f}, {created.origin[2]:.0f})")

    def _on_vmf_place_3d(self, x: float, y: float, z: float) -> None:
        entry = self.vmf_inspector_panel.active_catalog_entry()
        if entry is None:
            return
        created = self.scene_controller.add_entity(
            entry.classname,
            (x, y, z + entry.z_offset_hu),
            model=entry.model,
            keyvalues=entry.default_keyvalues,
            kind=entry.kind,
            ground_snap=False,
        )
        if created is not None:
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(f"Placed {created.classname} ({created.object_id}) on 3D mesh")

    # ------------------------------------------------------------ Wave-3 VMF Sculpt, Plot, Base & Resource handlers
    def _on_vmf_sculpt_dab_3d(
        self,
        mode: str,
        x: float,
        y: float,
        radius_hu: float,
        strength: float,
        target_z: float | None,
    ) -> None:
        if self.scene_controller.preview_vmf_displacement_brush(
            mode, x, y, radius_hu=radius_hu, strength=strength, target_z=target_z
        ):
            self._sync_vmf_overlay_views(refresh_panel=False)

    def _on_vmf_sculpt_committed_3d(self) -> None:
        if self.scene_controller.commit_vmf_displacement_preview():
            self._sync_vmf_overlay_views(refresh_panel=True)
            be = self.scene_controller.vmf_backend
            cnt = len(be.overlay.displacement_deltas) if be is not None else 0
            self.statusBar().showMessage(f"Sculpted VMF terrain ({cnt} displacement(s) modified · Ctrl+Z to undo)")

    def _on_vmf_sculpt_stroke_2d(
        self,
        mode: str,
        points: tuple[tuple[float, float], ...],
        radius_hu: float,
        strength: float,
        target_z: float | None,
    ) -> None:
        if self.scene_controller.apply_vmf_displacement_stroke(
            mode, points, radius_hu=radius_hu, strength=strength, target_z=target_z
        ):
            self._sync_vmf_overlay_views(refresh_panel=True)
            be = self.scene_controller.vmf_backend
            cnt = len(be.overlay.displacement_deltas) if be is not None else 0
            self.statusBar().showMessage(f"Sculpted VMF terrain ({mode}, {cnt} displacement(s) modified · Ctrl+Z to undo)")

    def _on_vmf_clear_sculpts(self) -> None:
        if self.scene_controller.clear_vmf_displacement_deltas():
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage("Reverted all VMF displacement sculpt & blend-alpha edits (Ctrl+Z to redo)")

    def _on_vmf_block_zone_box(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        ref_z: object,
        full_height: bool,
    ) -> None:
        rz = float(ref_z) if isinstance(ref_z, (int, float)) else None
        vol = self.scene_controller.add_vmf_block_volume_box(
            x0,
            y0,
            x1,
            y1,
            ref_z=rz,
            full_height=bool(full_height),
        )
        if vol is None:
            return
        self._sync_vmf_overlay_views(refresh_panel=True)
        w = vol.bounds_max[0] - vol.bounds_min[0]
        h = vol.bounds_max[1] - vol.bounds_min[1]
        z_desc = "Full Height" if full_height else f"Z={vol.bounds_min[2]:.0f}→{vol.bounds_max[2]:.0f}"
        self.statusBar().showMessage(
            f"Added VMF Block Zone clip ({vol.volume_id}: {w:.0f}×{h:.0f} HU, {z_desc} · Ctrl+Z to undo)"
        )

    def _on_vmf_block_zone_erase(
        self,
        x: float,
        y: float,
        radius_hu: float,
        ref_z: object,
    ) -> None:
        rz = float(ref_z) if isinstance(ref_z, (int, float)) else None
        removed = self.scene_controller.remove_vmf_block_volumes_at(x, y, radius_hu=radius_hu, z=rz)
        if removed > 0:
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(
                f"Removed {removed} VMF Block Zone clip{'s' if removed != 1 else ''} (Ctrl+Z to undo)"
            )
        else:
            self.statusBar().showMessage("No Mapire Block Zone clip found at click position.")

    def _on_vmf_clear_block_zones(self) -> None:
        removed = self.scene_controller.clear_vmf_block_volumes()
        if removed > 0:
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(
                f"Cleared {removed} VMF Block Zone clip{'s' if removed != 1 else ''} (Ctrl+Z to undo)"
            )

    def _on_vmf_build_plot_2d(self, x: float, y: float, radius_hu: float) -> None:
        be = self.scene_controller.vmf_backend
        if be is None:
            return
        hit = be.surface.sample_ground(x, y)
        tz = float(hit.z) if hit is not None else None
        if self.scene_controller.apply_vmf_displacement_stroke(
            "build_plot", ((x, y),), radius_hu=radius_hu, strength=100.0, target_z=tz
        ):
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(f"Flattened VMF build pad (radius {radius_hu:.0f} HU · Ctrl+Z to undo)")

    def _on_vmf_build_plot_3d(self, x: float, y: float, z: float, radius_hu: float) -> None:
        if self.scene_controller.apply_vmf_displacement_stroke(
            "build_plot", ((x, y),), radius_hu=radius_hu, strength=100.0, target_z=z
        ):
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(f"Flattened VMF build pad at Z={z:.0f} (radius {radius_hu:.0f} HU · Ctrl+Z to undo)")

    def _on_vmf_base_2d(self, faction: str, x: float, y: float) -> None:
        obj = self.scene_controller.place_vmf_commander(faction, x, y)
        if obj is not None:
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(f"Placed/moved {faction} commander ({obj.classname}) to ({obj.origin[0]:.0f}, {obj.origin[1]:.0f}, {obj.origin[2]:.0f})")

    def _on_vmf_base_3d(self, faction: str, x: float, y: float, z: float) -> None:
        obj = self.scene_controller.place_vmf_commander(faction, x, y, z=z)
        if obj is not None:
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(f"Placed/moved {faction} commander ({obj.classname}) on 3D mesh")

    def _on_vmf_resource_2d(self, x: float, y: float) -> None:
        pair = self.scene_controller.add_vmf_resource_node(x, y)
        if pair is not None:
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(f"Added Empires resource node ({pair[0].object_id} + {pair[1].object_id})")

    def _on_vmf_resource_3d(self, x: float, y: float, z: float) -> None:
        pair = self.scene_controller.add_vmf_resource_node(x, y, z=z)
        if pair is not None:
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(f"Added Empires resource node on 3D mesh ({pair[0].object_id} + {pair[1].object_id})")

    def _on_vmf_draw_zone_requested(self) -> None:
        self.map_stack.setCurrentWidget(self.map_editor)
        self.map_editor.start_vmf_zone_draw()

    def _on_vmf_zone_polygon_drawn(self, polygon: tuple[tuple[float, float], ...]) -> None:
        backend = self.scene_controller.vmf_backend
        if backend is None or len(polygon) < 3:
            return
        from core.scene import ZONE_RULE_PRESETS, ProceduralZone

        preset_id = self.vmf_inspector_panel.active_zone_preset_id()
        preset = ZONE_RULE_PRESETS.get(preset_id, ZONE_RULE_PRESETS["temperate_forest"])
        zid = backend.overlay.next_zone_id()
        zone = ProceduralZone(
            zone_id=zid,
            polygon=polygon,
            rule_preset=preset.preset_id,
            seed=int(self.vmf_inspector_panel.zone_seed_spin.value()),
            density=float(preset.default_density),
            min_spacing_hu=float(preset.default_spacing_hu),
            max_slope_deg=float(preset.default_max_slope_deg),
        )
        objs = self.scene_controller.upsert_procedural_zone(zone)
        self._sync_vmf_overlay_views(refresh_panel=True)
        self.statusBar().showMessage(f"Created procedural zone '{zid}' ({len(objs)} props placed on 3D mesh)")

    def _on_vmf_create_center_zone(self) -> None:
        backend = self.scene_controller.vmf_backend
        if backend is None:
            return
        b = backend.surface.bounds
        half = min(b.width_hu, b.height_hu) * 0.12
        cx, cy = b.center_x, b.center_y
        poly = (
            (cx - half, cy - half),
            (cx + half, cy - half),
            (cx + half, cy + half),
            (cx - half, cy + half),
        )
        self._on_vmf_zone_polygon_drawn(poly)

    def _on_vmf_zone_upserted(self, zone) -> None:
        objs = self.scene_controller.upsert_procedural_zone(zone)
        self._sync_vmf_overlay_views(refresh_panel=True)
        self.statusBar().showMessage(f"Updated zone '{zone.zone_id}' ({len(objs)} props)")

    def _on_vmf_zone_deleted(self, zone_id: str) -> None:
        if self.scene_controller.delete_procedural_zone(zone_id):
            self._sync_vmf_overlay_views(refresh_panel=True)
            self.statusBar().showMessage(f"Deleted procedural zone '{zone_id}'")

    def _close_vmf_scene(self) -> None:
        if not self.scene_controller.is_external_scene_active:
            return
        self.scene_controller.close_vmf_scene()
        self._vmf_preview_package = None
        self.map_editor.set_scene_backend(None)
        self.vmf_inspector_panel.set_scene(None, None)
        if self._vmf_tab_widget is not None:
            tab_widget = self._vmf_tab_widget
            self._vmf_tab_widget = None
            idx = self.workflow_tabs.indexOf(tab_widget)
            if idx >= 0:
                self.workflow_tabs.removeTab(idx)
            self.vmf_inspector_panel.setParent(self)
            self.vmf_inspector_panel.hide()
            tab_widget.hide()
            tab_widget.deleteLater()
        else:
            self.vmf_inspector_panel.hide()
        if self._viewport_3d is not None:
            self._viewport_3d_scene_key = None
            self._viewport_3d.set_scene_backend(None)
            if self._last_3d_appearance_rgb is not None and self._last_appearance_terrain is self.controller.terrain_result:
                self._viewport_3d.set_appearance_rgb(self._last_3d_appearance_rgb, self._last_appearance_terrain)
        self._refresh()
        self.statusBar().showMessage("Returned to procedural project mode.")

    def _on_vmf_inspection_layers_changed(self, categories: frozenset[str]) -> None:
        self.scene_controller.set_enabled_inspection_layers(categories)
        self.map_editor.set_inspection_layers(categories)
        if self._viewport_3d is not None and self.scene_controller.vmf_backend is not None:
            self._viewport_3d.set_scene_backend(
                self.scene_controller.vmf_backend,
                categories,
                reset_camera=False,
                preview_package=self._vmf_preview_package,
            )

    def _active_route_selection(self) -> Selection | None:
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            return self._viewport_3d.selection
        return self.map_editor.selection

    def _selection_changed(self, selection: Selection | None) -> None:
        self._update_route_inspector(selection)

    def _ramp_warning_for_node(self, kind_name: str, node_id: str) -> str:
        state = self.controller.draft_state
        water_warnings = validate_water_clearance(state)
        for warn in water_warnings:
            if kind_name == "BASE" and warn.path == f"{node_id.lower()}_base.base_height":
                return f"Warning: {warn.message}"
            if kind_name in ("JUNCTION", "RESOURCE") and f"'{node_id}'" in warn.message:
                return f"Warning: {warn.message}"
        warnings = validate_ramp_feasibility(state)
        if not warnings:
            return ""
        attached_route_ids = {
            r.route_id
            for r in state.routes
            if (r.start_endpoint is not None and r.start_endpoint.kind.value == kind_name and r.start_endpoint.node_id == node_id)
            or (r.end_endpoint is not None and r.end_endpoint.kind.value == kind_name and r.end_endpoint.node_id == node_id)
        }
        for warn in warnings:
            if any(f"'{rid}'" in warn.message for rid in attached_route_ids):
                return f"Warning: {warn.message}"
        return ""

    def _update_route_inspector(self, selection: Selection | None = None) -> None:
        selection = self._active_route_selection() if selection is None else selection
        state = self.controller.draft_state
        max_height = max(512.0, float(state.terrain_settings.terrain_height_hu or 2048.0))
        route = None
        junction = None
        resource = None
        base = None
        if selection is not None:
            if selection.kind is SelectionKind.ROUTE:
                try:
                    route = self.controller.route(selection.object_id)
                except StopIteration:
                    route = None
            elif selection.kind is SelectionKind.JUNCTION:
                try:
                    junction = self.controller.junction(selection.object_id)
                except StopIteration:
                    junction = None
            elif selection.kind is SelectionKind.RESOURCE:
                try:
                    resource = self.controller.resource(selection.object_id)
                except StopIteration:
                    resource = None
            elif selection.kind is SelectionKind.BASE:
                try:
                    base = self.controller.base(selection.object_id)
                except ValueError:
                    base = None
        self.route_inspector.set_route(route)
        self.junction_inspector.set_junction(
            junction,
            default_radius_hu=float(state.terrain_settings.junction_basin_radius_hu or 640.0),
            max_height_hu=max_height,
            warning_text=self._ramp_warning_for_node("JUNCTION", junction.junction_id) if junction is not None else "",
        )
        self.resource_inspector.set_resource(
            resource,
            max_height_hu=max_height,
            warning_text=self._ramp_warning_for_node("RESOURCE", resource.resource_id) if resource is not None else "",
        )
        self.base_inspector.set_base(
            base,
            max_height_hu=max_height,
            warning_text=self._ramp_warning_for_node("BASE", base.faction.value) if base is not None else "",
        )
        if junction is None:
            self.map_editor.set_junction_radius_preview(None, None)

    def _apply_selected_route_variation(self, height_variation: float) -> None:
        selection = self._active_route_selection()
        if selection is None or selection.kind is not SelectionKind.ROUTE:
            return
        try:
            route = self.controller.route(selection.object_id)
            if abs(float(route.height_variation) - float(height_variation)) < 1e-6:
                return
            self.controller.set_route_height_variation(
                route.route_id,
                float(height_variation),
                symmetry_mode=self.map_editor.symmetry_mode,
            )
            self._schedule_auto_terrain_update()
        except (CoreError, ValueError, StopIteration) as error:
            self.statusBar().showMessage(str(error))
            self._update_route_inspector()

    def _apply_selected_junction_height(self, base_height: float) -> None:
        selection = self._active_route_selection()
        if selection is None or selection.kind is not SelectionKind.JUNCTION:
            return
        try:
            junction = self.controller.junction(selection.object_id)
            if abs(float(junction.base_height) - float(base_height)) < 1e-6:
                return
            self.controller.update_junction(
                junction.junction_id,
                base_height=float(base_height),
                symmetry_mode=self.map_editor.symmetry_mode,
            )
            warning = self._ramp_warning_for_node("JUNCTION", junction.junction_id)
            if warning:
                self.statusBar().showMessage(warning)
            self._update_route_inspector(selection)
            self._schedule_auto_terrain_update()
        except (CoreError, ValueError, StopIteration) as error:
            self.statusBar().showMessage(str(error))
            self._update_route_inspector()

    def _junction_radius_previewed(self, radius: float) -> None:
        selection = self._active_route_selection()
        if selection is None or selection.kind is not SelectionKind.JUNCTION:
            return
        self.map_editor.set_junction_radius_preview(selection.object_id, radius)

    def _apply_selected_junction_radius(self, radius: float) -> None:
        self.map_editor.set_junction_radius_preview(None, None)
        selection = self._active_route_selection()
        if selection is None or selection.kind is not SelectionKind.JUNCTION:
            return
        try:
            junction = self.controller.junction(selection.object_id)
            if junction.radius is not None and abs(float(junction.radius) - float(radius)) < 1e-6:
                return
            self.controller.update_junction(
                junction.junction_id,
                radius=float(radius),
                symmetry_mode=self.map_editor.symmetry_mode,
            )
            self._update_route_inspector(selection)
            self._schedule_auto_terrain_update()
        except (CoreError, ValueError, StopIteration) as error:
            self.statusBar().showMessage(str(error))
            self._update_route_inspector()

    def _reset_selected_junction_radius(self) -> None:
        self.map_editor.set_junction_radius_preview(None, None)
        selection = self._active_route_selection()
        if selection is None or selection.kind is not SelectionKind.JUNCTION:
            return
        try:
            junction = self.controller.junction(selection.object_id)
            if junction.radius is None:
                return
            self.controller.update_junction(
                junction.junction_id,
                clear_radius=True,
                symmetry_mode=self.map_editor.symmetry_mode,
            )
            self._update_route_inspector(selection)
            self._schedule_auto_terrain_update()
        except (CoreError, ValueError, StopIteration) as error:
            self.statusBar().showMessage(str(error))
            self._update_route_inspector()

    def _apply_selected_junction_variation(self, height_variation: float) -> None:
        selection = self._active_route_selection()
        if selection is None or selection.kind is not SelectionKind.JUNCTION:
            return
        try:
            junction = self.controller.junction(selection.object_id)
            if abs(float(junction.height_variation) - float(height_variation)) < 1e-6:
                return
            self.controller.update_junction(
                junction.junction_id,
                height_variation=float(height_variation),
                symmetry_mode=self.map_editor.symmetry_mode,
            )
            self._update_route_inspector(selection)
            self._schedule_auto_terrain_update()
        except (CoreError, ValueError, StopIteration) as error:
            self.statusBar().showMessage(str(error))
            self._update_route_inspector()

    def _apply_selected_resource_height(self, base_height: float) -> None:
        selection = self._active_route_selection()
        if selection is None or selection.kind is not SelectionKind.RESOURCE:
            return
        try:
            resource = self.controller.resource(selection.object_id)
            if abs(float(resource.base_height) - float(base_height)) < 1e-6:
                return
            self.controller.update_resource(
                resource.resource_id,
                base_height=float(base_height),
                keep_barracks_spot=True,
                symmetry_mode=self.map_editor.symmetry_mode,
            )
            warning = self._ramp_warning_for_node("RESOURCE", resource.resource_id)
            if warning:
                self.statusBar().showMessage(warning)
            self._update_route_inspector(selection)
            self._schedule_auto_terrain_update()
        except (CoreError, ValueError, StopIteration) as error:
            self.statusBar().showMessage(str(error))
            self._update_route_inspector()

    def _apply_selected_base_height(self, base_height: float) -> None:
        selection = self._active_route_selection()
        if selection is None or selection.kind is not SelectionKind.BASE:
            return
        try:
            base = self.controller.base(selection.object_id)
            if base is None:
                return
            if abs(float(base.base_height) - float(base_height)) < 1e-6:
                return
            self.controller.update_base(
                base.faction,
                base_height=float(base_height),
                symmetry_mode=self.map_editor.symmetry_mode,
            )
            warning = self._ramp_warning_for_node("BASE", base.faction.value)
            if warning:
                self.statusBar().showMessage(warning)
            self._update_route_inspector(selection)
            self._schedule_auto_terrain_update()
        except (CoreError, ValueError, StopIteration) as error:
            self.statusBar().showMessage(str(error))
            self._update_route_inspector()

    def _route_type_changed(self, value: str) -> None:
        selection = self._active_route_selection()
        if selection is None or selection.kind is not SelectionKind.ROUTE:
            return
        try:
            route = self.controller.route(selection.object_id)
            self.controller.update_route(replace(route, route_type=RouteType(value)))
            self._schedule_auto_terrain_update()
        except (CoreError, ValueError, StopIteration) as error:
            self.statusBar().showMessage(str(error))

    def _route_width_previewed(self, width: float) -> None:
        selection = self._active_route_selection()
        if selection is None or selection.kind is not SelectionKind.ROUTE:
            return
        self.map_editor.set_route_width_preview(selection.object_id, width)

    def _apply_selected_route_width(self, width: float) -> None:
        self.map_editor.set_route_width_preview(None, None)
        selection = self._active_route_selection()
        if selection is None or selection.kind is not SelectionKind.ROUTE:
            return
        try:
            if width <= 0:
                raise ValueError("route width must be > 0 HU")
            route = self.controller.route(selection.object_id)
            if abs(float(route.width_hu) - float(width)) < 1e-6:
                self._update_route_inspector(selection)
                return
            self.controller.set_route_width(
                route.route_id,
                float(width),
                symmetry_mode=self.map_editor.symmetry_mode,
            )
            self.map_editor.tool_options_bar.set_route_width(float(width))
            if self._viewport_3d is not None:
                self._viewport_3d.tool_options_bar.set_route_width(float(width))
            self._schedule_auto_terrain_update()
        except (CoreError, ValueError, StopIteration) as error:
            self.statusBar().showMessage(str(error))
            self._update_route_inspector()

    def _route_width_changed(self) -> None:
        selection = self._active_route_selection()
        if selection is None or selection.kind is not SelectionKind.ROUTE:
            return
        try:
            width = float(self.route_inspector.width_edit.text())
        except ValueError as error:
            self.statusBar().showMessage(str(error))
            self._update_route_inspector()
            return
        self._apply_selected_route_width(width)

    def _new_project(self) -> None:
        if not self._confirm_discard_if_dirty():
            return
        if self.scene_controller.is_external_scene_active:
            self._close_vmf_scene()
        self.controller.new_project(new_project_state())
        self._terrain_vmf_document = None
        self._starter_vmf_document = None
        self._artifacts = ArtifactState(project_path=None)
        self._viewport_3d_scene_key = None
        self.map_stack.setCurrentWidget(self.map_editor)
        self.map_editor.set_tool(EditorTool.SELECT)
        self.map_editor._set_selection(None)
        self.map_editor.set_view_mode(VIEW_LAYOUT)
        self.map_editor.fit_map()
        self._refresh()

    def _open_qa_scenario(self, identifier: str) -> None:
        """Replace the current document with a configured QA map and generate terrain."""

        if self._generation_running or not self._confirm_discard_if_dirty():
            return
        if self.scene_controller.is_external_scene_active:
            self._close_vmf_scene()
        try:
            definition = load_qa_scenario(identifier)
            self.controller.new_project(definition.project_state)
        except (CoreError, OSError, ValueError) as error:
            QMessageBox.critical(self, "QA scenario could not be loaded", str(error))
            return
        self._terrain_vmf_document = None
        self._starter_vmf_document = None
        self._artifacts = ArtifactState(project_path=None)
        self.map_editor.set_tool(EditorTool.SELECT)
        self.map_editor._set_selection(None)
        self.statusBar().showMessage(
            f"Loaded {identifier} from data configuration; generating its flat terrain. "
            "Build regions remain candidates until Empires accepts native placement."
        )
        self._generate_terrain()

    def _project_dialog_dir(self) -> Path | None:
        if self.controller.project_path is not None and self.controller.project_path.parent.is_dir():
            return self.controller.project_path.parent
        if self._project_dir is not None and self._project_dir.is_dir():
            return self._project_dir
        return None

    def _remember_project_dir(self, path: Path) -> None:
        folder = path.parent
        self._project_dir = folder
        if self._settings is not None:
            self._settings.setValue(PROJECT_DIR_KEY, str(folder))

    def open_project_file(self, path: str | Path) -> bool:
        """Open a Mapire project JSON file directly without showing a file dialog."""
        try:
            if self.scene_controller.is_external_scene_active:
                self._close_vmf_scene()
            target = Path(path)
            self.controller.open(target)
            self._remember_project_dir(target)
            self._terrain_vmf_document = None
            self._starter_vmf_document = None
            self._artifacts = ArtifactState(project_path=target)
            self.map_editor.set_tool(EditorTool.SELECT)
            self.map_editor._set_selection(None)
            return True
        except (CoreError, OSError, ValueError) as error:
            QMessageBox.critical(self, "Open failed", str(error))
            return False

    def _open_project(self) -> None:
        if not self._confirm_discard_if_dirty():
            return
        start_dir = self._project_dialog_dir()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Mapire Project",
            str(start_dir) if start_dir is not None else "",
            "Mapire Project (*.json);;All files (*)",
        )
        if not path:
            return
        self.open_project_file(path)

    def _save_project(self) -> bool:
        if self.scene_controller.is_external_scene_active:
            try:
                saved = self.scene_controller.save_sidecar()
                self._sync_vmf_overlay_views(refresh_panel=True)
                self.statusBar().showMessage(f"Saved VMF overlay sidecar to {saved}")
                return True
            except Exception as error:
                QMessageBox.critical(self, "Overlay save failed", str(error))
                return False
        if self.controller.project_path is None:
            return self._save_project_as()
        self._flush_pending_map_config()
        try:
            self.controller.save()
        except (CoreError, OSError, ValueError) as error:
            QMessageBox.critical(self, "Save failed", str(error))
            return False
        self._remember_project_dir(self.controller.project_path)
        self.statusBar().showMessage(f"Saved {self.controller.project_path}")
        self._artifacts = self._artifacts.with_project_path(self.controller.project_path)
        self._refresh()
        return True

    def _save_project_as(self) -> bool:
        self._flush_pending_map_config()
        start_dir = self._project_dialog_dir()
        if self.controller.project_path is not None:
            suggested_name = self.controller.project_path.name
        else:
            raw_name = (self.controller.draft_state.map_name or "untitled").strip()
            stem = Path(raw_name).name.removesuffix(".json") or "untitled"
            suggested_name = f"{stem}.json"
        start_path = str(start_dir / suggested_name) if start_dir is not None else suggested_name
        path, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Save Mapire Project",
            start_path,
            "Mapire Project (*.json);;All files (*)",
        )
        if not path:
            return False
        target = Path(path)
        if not target.suffix and (not selected_filter or selected_filter.startswith(("Mapire Project", "V2 Project"))):
            target = target.with_suffix(".json")
            if not self._confirm_overwrite(self, target):
                return False
        try:
            self.controller.save(target)
        except (CoreError, OSError, ValueError) as error:
            QMessageBox.critical(self, "Save failed", str(error))
            return False
        self._remember_project_dir(target)
        self.statusBar().showMessage(f"Saved {target}")
        self._artifacts = self._artifacts.with_project_path(target)
        self._refresh()
        return True

    def _commit_active_sculpt_before_history(self) -> None:
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            self._viewport_3d.commit_active_sculpt()
        else:
            self.map_editor.commit_active_sculpt()

    def _undo(self) -> None:
        self._commit_active_sculpt_before_history()
        if self.scene_controller.is_external_scene_active:
            if self.scene_controller.undo_overlay():
                self._sync_vmf_overlay_views(refresh_panel=True)
                self.statusBar().showMessage("Undid VMF overlay edit")
            return
        self.controller.undo()
        if self.controller.terrain_generation_pending:
            self._schedule_auto_terrain_update()

    def _redo(self) -> None:
        self._commit_active_sculpt_before_history()
        if self.scene_controller.is_external_scene_active:
            if self.scene_controller.redo_overlay():
                self._sync_vmf_overlay_views(refresh_panel=True)
                self.statusBar().showMessage("Redid VMF overlay edit")
            return
        self.controller.redo()
        if self.controller.terrain_generation_pending:
            self._schedule_auto_terrain_update()

    def _analyze(self) -> None:
        self.controller.recompute_analysis()
        self.statusBar().showMessage("Analysis updated")

    def _show_imported_geometry_panel(self) -> None:
        self.imported_geometry_panel.focus_workflow()

    def _fit_map(self) -> None:
        if self._viewport_3d is not None and self.map_stack.currentWidget() is self._viewport_3d:
            self._viewport_3d.reset_overview()
        else:
            self.map_editor.fit_map()

    @staticmethod
    def _source_export_settings(state, terrain: TerrainResult):
        """Derive terrain tiling from the actual ProjectState via the GUI budget profile."""

        return resolve_gui_export_settings(state, terrain)

    @staticmethod
    def _confirm_overwrite(parent: QWidget, path: Path) -> bool:
        if not path.exists():
            return True
        answer = QMessageBox.question(
            parent,
            "Overwrite existing file?",
            f"{path} already exists. Replace it?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _walkability_zone_clicked(self, grid_x: int, grid_y: int) -> None:
        """Flip the zone under a click on the walkability overlay (D-103)."""

        if self.controller.toggle_walkability_zone(grid_x, grid_y) is None:
            if self.controller.terrain_result is not None and self.controller.terrain_result.walkability is not None:
                self.statusBar().showMessage("play area cannot be made unwalkable")
            return
        self.statusBar().showMessage("Walkability zone changed — updating terrain…")
        self._schedule_auto_terrain_update()

    def _schedule_auto_terrain_update(self) -> None:
        """Automatically refresh terrain & cleared pads after interactive map edits (D-149)."""

        if self._closing:
            return
        if self.controller.terrain_result is None or not self.controller.terrain_generation_pending:
            return
        self.map_editor.set_terrain_updating(True)
        if self._generation_running:
            self._cancel_active_generation()
            self._regenerate_again_after_finish = True
            return
        self._auto_regen_timer.start()

    def _run_auto_terrain_update(self) -> None:
        if self._closing or self.controller.terrain_result is None or not self.controller.terrain_generation_pending:
            self.map_editor.set_terrain_updating(False)
            return
        self.active_tool_banner.show_feedback("Updating terrain & cleared areas…")
        self._generate_terrain(auto=True)

    def _generate_terrain(self, _checked: bool = False, *, auto: bool = False) -> None:
        if self._generation_running:
            return
        self._auto_regen_timer.stop()
        self._regenerate_again_after_finish = False
        if not self.terrain_workflow_panel.settings_panel.apply_controls_to_draft():
            if not auto:
                self.map_editor.set_terrain_updating(False)
                return
        self._generation_id += 1
        generation_id = self._generation_id
        cancel_event = Event()
        self._generation_cancel_event = cancel_event
        self._stage_a_committed_generation_id = None
        request = TerrainWorkflowRequest(
            self.controller.generation_state,
            generation_id=generation_id,
            cancel_event=cancel_event,
        )
        self._generation_running = True
        self._generation_started_at = time.monotonic()
        self._generation_is_auto = bool(auto)
        self.map_editor.set_terrain_updating(True)
        self.terrain_workflow_panel.set_generation_progress(8, "Shaping terrain…")
        self._refresh()
        worker = TerrainWorkflowWorker(request)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.progress.connect(
            lambda pct, msg, gid=generation_id: self._on_terrain_generation_progress(gid, pct, msg),
            Qt.ConnectionType.QueuedConnection,
        )
        worker.terrain_ready.connect(self._terrain_stage_a_ready, Qt.ConnectionType.QueuedConnection)
        worker.props_ready.connect(self._terrain_props_ready, Qt.ConnectionType.QueuedConnection)
        worker.succeeded.connect(self._terrain_generation_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._terrain_generation_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        # No worker.deleteLater: Python owns the worker; dropping the reference in the
        # finished handler deletes it once. Both together double-deleted it (segfault).
        thread.finished.connect(self._terrain_generation_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._generation_worker = worker
        self._generation_thread = thread
        thread.start()

    def _on_random_variant_applied(self, message: str) -> None:
        """Immediately generate terrain after clicking the Random dice button (D-159)."""

        self.statusBar().showMessage(message)
        self.active_tool_banner.show_feedback(message)
        if self._generation_running:
            self._cancel_active_generation()
            self._regenerate_again_after_finish = True
            return
        self._generate_terrain()

    def _compare_seeds(self) -> int | None:
        """Measure several seeds of the current layout (D-129); the chosen seed is one undoable command."""

        if not self.terrain_workflow_panel.settings_panel.apply_controls_to_draft():
            return None
        dialog = SeedSweepDialog(self.controller.generation_state, self)
        if dialog.exec() != QDialog.DialogCode.Accepted or dialog.selected_seed is None:
            return None
        self.controller.set_seed(dialog.selected_seed)
        self.statusBar().showMessage(f"Seed set to {dialog.selected_seed}; generate terrain to apply it.")
        return dialog.selected_seed

    @staticmethod
    def _generation_inputs(state):
        return (
            state.map_width_hu,
            state.map_height_hu,
            state.seed,
            state.be_base,
            state.nf_base,
            state.resources,
            state.build_plots,
            state.routes,
            state.terrain_settings,
            state.junctions,
        )

    def _terrain_stage_a_ready(self, stage_a: TerrainStageAResult) -> None:
        if (
            self._closing
            or self._generation_thread is None
            or stage_a.request.generation_id != self._generation_id
        ):
            return
        if self._generation_inputs(self.controller.generation_state) != self._generation_inputs(stage_a.request.state):
            self._cancel_active_generation()
            self._regenerate_again_after_finish = True
            self.statusBar().showMessage("Terrain generation finished for an older project snapshot; updating…")
            return
        self._committing_stage_a = True
        try:
            self.controller.commit_terrain_stage_a(stage_a.request.state, stage_a.terrain)
        finally:
            self._committing_stage_a = False
        self._stage_a_committed_generation_id = stage_a.request.generation_id
        self._terrain_vmf_document = None
        self._starter_vmf_document = None
        self._artifacts = ArtifactState(project_path=self.controller.project_path)
        self.map_editor.set_terrain_updating(False)
        self.statusBar().showMessage("Terrain generated; finishing analysis, minimap, and props…")
        self.active_tool_banner.show_feedback("Terrain & cleared areas updated")

    def _terrain_props_ready(self, props_ready: TerrainPropsReadyResult) -> None:
        if (
            self._closing
            or self._generation_thread is None
            or props_ready.request.generation_id != self._generation_id
        ):
            return
        if self.controller.attach_base_props(props_ready.terrain, props_ready.base_props):
            self.map_editor.update()
            if self._viewport_3d is not None:
                if (
                    self.map_stack.currentWidget() is self._viewport_3d
                    and self._viewport_3d._terrain is props_ready.terrain
                    and self._viewport_3d.canvas._scene_backend is None
                ):
                    self._viewport_3d.update_props_only(self.controller.state, props_ready.terrain)
                else:
                    self._viewport_3d_scene_key = None
                    self._sync_viewport_3d_scene()
            self._request_appearance()

    def _on_terrain_generation_progress(self, generation_id: int, percent: int, label: str) -> None:
        if self._closing or not self._generation_running or generation_id != self._generation_id:
            return
        self.terrain_workflow_panel.set_generation_progress(percent, label)

    def _notify_manual_terrain_ready(self) -> None:
        if (
            not self._generation_is_auto
            and not self.isActiveWindow()
            and self._generation_started_at is not None
            and (time.monotonic() - self._generation_started_at) >= 2.5
        ):
            self._notifier.notify(
                "Mapire — Terrain Ready",
                f"{self.controller.state.map_name} terrain generation finished.",
                level="info",
            )

    def _terrain_generation_succeeded(self, result: TerrainWorkflowResult) -> None:
        if (
            self._closing
            or self._generation_thread is None
            or result.request.generation_id != self._generation_id
        ):
            return
        if (
            self._stage_a_committed_generation_id == result.request.generation_id
            and self.controller.terrain_result is result.terrain
        ):
            self.controller.attach_terrain_views(
                result.terrain,
                terrain_analysis=result.analysis,
                minimap_result=result.minimap,
                sightlines=result.sightlines,
                base_props=result.base_props,
            )
            self.terrain_workflow_panel.finish_generation_progress(success=True)
            self._notify_manual_terrain_ready()
            self.statusBar().showMessage("Terrain generated; preview, analysis, and minimap updated.")
            return
        if self._generation_inputs(self.controller.generation_state) != self._generation_inputs(result.request.state):
            self._regenerate_again_after_finish = True
            self.statusBar().showMessage("Terrain generation finished for an older project snapshot; updating…")
            return
        self.controller.commit_terrain_workflow(
            result.request.state,
            result.terrain,
            terrain_analysis=result.analysis,
            minimap_result=result.minimap,
            sightlines=result.sightlines,
            base_props=result.base_props,
        )
        self._terrain_vmf_document = None
        self._starter_vmf_document = None
        self._artifacts = ArtifactState(project_path=self.controller.project_path)
        self.terrain_workflow_panel.finish_generation_progress(success=True)
        self._notify_manual_terrain_ready()
        self.statusBar().showMessage("Terrain generated; preview, analysis, and minimap updated.")
        self.active_tool_banner.show_feedback("Terrain & cleared areas updated")

    def _terrain_generation_failed(self, failure: TerrainWorkflowFailure) -> None:
        if self._closing or failure.request.generation_id != self._generation_id:
            return
        if self.controller.terrain_views_pending:
            self.controller.clear_terrain_views_pending()
        self.terrain_workflow_panel.finish_generation_progress(success=False)
        self.statusBar().showMessage(f"Terrain generation failed: {failure.message}")
        QMessageBox.critical(self, "Terrain generation failed", failure.message)

    def _terrain_generation_finished(self) -> None:
        self._generation_running = False
        thread = self._generation_thread
        self._generation_worker = None
        self._generation_thread = None
        self._generation_cancel_event = None
        self._stage_a_committed_generation_id = None
        if self.controller.terrain_views_pending:
            self.controller.clear_terrain_views_pending()
        if thread is not None:
            thread.deleteLater()
        if (
            not self._closing
            and self._regenerate_again_after_finish
            and (self.controller.terrain_result is None or self.controller.terrain_generation_pending)
        ):
            self._regenerate_again_after_finish = False
            self._generate_terrain()
            return
        self._regenerate_again_after_finish = False
        self.map_editor.set_terrain_updating(False)
        self._refresh()
        if not self._closing and self.map_editor._appearance_pending:
            self._request_appearance()

    def _install_exported_vmf_assets(self, vmf_path: Path, document, *, include_detail_vbsp: bool = False) -> None:
        """Write custom terrain VMTs/synthesized VTFs (and detail_tg.vbsp) next to an exported VMF for Hammer."""

        overview_root = overview_root_for_vmf(vmf_path, self._game_dir)
        vmf_text = VMFWriter().to_text(document)
        source_game_dir = self._game_dir if is_empires_game_dir(self._game_dir) else None
        install_custom_terrain_materials(overview_root, vmf_text, source_game_dir=source_game_dir)
        if include_detail_vbsp:
            if (overview_root / "detail.vbsp").is_file():
                install_detail_vbsp(overview_root, vmf_text=vmf_text)
            elif source_game_dir is not None and (source_game_dir / "detail.vbsp").is_file():
                detail_file = install_detail_vbsp(source_game_dir, vmf_text=vmf_text)
                if detail_file is not None and overview_root.resolve() != source_game_dir.resolve():
                    import shutil

                    target_detail = overview_root / detail_file.name
                    target_detail.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(detail_file, target_detail)

    def _export_minimap(self) -> None:
        if self.controller.terrain_generation_pending:
            self.statusBar().showMessage("Terrain settings changed — generate again before exporting.")
            self._refresh()
            return
        terrain = self.controller.terrain_result
        if terrain is None:
            self.statusBar().showMessage("No terrain generated.")
            return
        path_text, selected_filter = QFileDialog.getSaveFileName(
            self,
            "Export Minimap",
            "",
            "PNG image (*.png);;TGA image (*.tga);;All files (*)",
        )
        if not path_text:
            return
        path = Path(path_text)
        if path.suffix.lower() not in (".png", ".tga"):
            path = path.with_suffix(".tga" if "*.tga" in selected_filter else ".png")
        if not self._confirm_overwrite(self, path):
            return
        try:
            state = self.controller.state
            mini_widget = self.terrain_workflow_panel.minimap_widget
            view_mode = mini_widget.view_mode
            include_markers = mini_widget.show_layout_overlay
            if view_mode == MINIMAP_VIEW_TERRAIN:
                starter_profile = gui_starter_profile(state)
                written_path = export_minimap_image(
                    state,
                    terrain.heightfield,
                    path,
                    terrain=terrain,
                    appearance_rgb=None if is_empires_game_dir(self._game_dir) else self._cached_appearance_rgb_for(terrain),
                    texture_game_dir=self._game_dir,
                    profile=starter_profile,
                    size_px=max(1024, int(state.minimap_width_px), int(state.minimap_height_px)),
                    include_overlays=include_markers,
                )
            else:
                from PIL import Image as _PILImage

                rendered = mini_widget.render_export_image(state.minimap_width_px, state.minimap_height_px)
                if rendered is None:
                    raise ValueError("Selected minimap mode could not be rendered.")
                rgb_img = rendered.convertToFormat(rendered.Format.Format_RGB888)
                ptr = rgb_img.constBits()
                w, h, bpl = rgb_img.width(), rgb_img.height(), rgb_img.bytesPerLine()
                raw = bytes(ptr[: h * bpl])
                pil_img = _PILImage.frombytes("RGB", (w, h), raw, "raw", "RGB", bpl, 1)
                path.parent.mkdir(parents=True, exist_ok=True)
                fmt = "TGA" if path.suffix.lower() == ".tga" else "PNG"
                pil_img.save(path, format=fmt)
                written_path = path
        except (CoreError, OSError, ValueError) as error:
            QMessageBox.critical(self, "Minimap export failed", str(error))
            self._refresh()
            return
        self._artifacts = replace(self._artifacts, minimap_path=written_path)
        self.statusBar().showMessage(f"Minimap exported to {written_path}")
        self._refresh()

    def _export_terrain_vmf(self) -> None:
        if self.controller.terrain_generation_pending:
            self.statusBar().showMessage("Terrain settings changed — generate again before exporting.")
            self._refresh()
            return
        terrain = self.controller.terrain_result
        if terrain is None:
            self.statusBar().showMessage("No terrain generated.")
            return
        path_text, _ = QFileDialog.getSaveFileName(self, "Export Terrain VMF", "", "VMF map (*.vmf);;All files (*)")
        if not path_text:
            return
        path = Path(path_text)
        if not self._confirm_overwrite(self, path):
            return
        try:
            state = self.controller.state
            catalog, _thumb_cache = self.textures_panel.catalog_and_cache()
            starter_profile = gui_starter_profile(state)
            document = build_styled_terrain_vmf_document(
                state,
                terrain,
                starter_profile,
                catalog=catalog,
            )
            write_vmf_file(document, path, overwrite=True)
            self._install_exported_vmf_assets(path, document, include_detail_vbsp=False)
            vis_summary = summarize_terrain_vis_blockers(state, terrain)
        except (CoreError, OSError, ValueError) as error:
            QMessageBox.critical(self, "Terrain VMF export failed", str(error))
            self._refresh()
            return
        self._terrain_vmf_document = document
        self._artifacts = replace(
            self._artifacts,
            terrain_vmf_path=path,
            compile_input_vmf_path=None,
            compile_result=None,
            launch_resolution=None,
            vis_summary_text=vis_summary.status_text,
        )
        self.statusBar().showMessage(
            f"Terrain VMF exported to {path} ({vis_summary.status_text})."
        )
        self._notifier.notify(
            "Mapire — VMF Export Complete",
            f"Exported {path.name}.",
            level="info",
            flash_taskbar=False,
        )
        self._refresh()

    def _starter_export_start_path(self) -> str:
        """Default path for Export map for Empires: detected/saved Empires folder + map name."""

        export_dir: Path | None = None
        if is_empires_game_dir(self._game_dir):
            export_dir = self._game_dir
        elif self._settings is not None:
            detected = find_empires_game_dir()
            if detected is not None:
                self._game_dir = detected
                export_dir = detected
        if export_dir is None and self._artifacts.starter_vmf_path is not None:
            export_dir = self._artifacts.starter_vmf_path.parent
        raw_name = (self.controller.state.map_name or "untitled").strip()
        stem = Path(raw_name).name.removesuffix(".vmf") or "untitled"
        filename = f"{stem}.vmf"
        return str(export_dir / filename) if export_dir is not None else filename

    def _cached_appearance_rgb_for(self, terrain: TerrainResult):
        if self._last_appearance_terrain is terrain and self._last_2d_appearance_rgb is not None:
            return self._last_2d_appearance_rgb
        return None

    def _export_starter_vmf(self) -> None:
        if self.controller.terrain_generation_pending:
            self.statusBar().showMessage("Terrain settings changed — generate again before exporting.")
            self._refresh()
            return
        terrain = self.controller.terrain_result
        if terrain is None:
            self.statusBar().showMessage("No terrain generated.")
            return
        path_text, _ = QFileDialog.getSaveFileName(
            self,
            "Export Empires Starter Candidate VMF",
            self._starter_export_start_path(),
            "VMF map (*.vmf);;All files (*)",
        )
        if not path_text:
            return
        path = Path(path_text)
        if not self._confirm_overwrite(self, path):
            return
        try:
            self._flush_pending_map_config()
            state = self.controller.state
            catalog, _thumb_cache = self.textures_panel.catalog_and_cache()
            profile_spec = get_compile_profile_spec(self._compile_profile)
            starter_profile = replace(
                gui_starter_profile(state),
                enable_vis_optimization=bool(profile_spec.enable_vis_optimization),
            )
            result = build_empires_starter_document(
                state,
                terrain,
                # D-127: decoration is exported when the project asks for it; D-141: custom sky + atmosphere.
                starter_profile,
                catalog=catalog,
            )
            document = result.require_document()
            write_vmf_file(document, path, overwrite=True)
            self._install_exported_vmf_assets(path, document, include_detail_vbsp=True)
            clean_map_name = sanitize_map_name(path.stem)
            overview_root = overview_root_for_vmf(path, self._game_dir)
            if result.cubemap_fallback is not None:
                stage_fallback_cubemaps(overview_root, result.cubemap_fallback)
            deployed_cfg = write_map_config(
                clean_map_name,
                state.map_config_text,
                overview_root,
                remove_if_blank=False,
                overwrite=True,
            )
            if state.skybox is not None:
                # Ship the 12 sky files in game layout (materials/skybox/).
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    copy_skybox_files(ensure_skybox_files(state.skybox), overview_root / SKYBOX_GAME_SUBDIR)
                finally:
                    QApplication.restoreOverrideCursor()
            # Generate Empires overview minimap (.vtf, .vmt, resource/maps/<map>.txt) and maps/<map>.res download list.
            _vtf, _vmt, overview_txt = write_overview_assets(
                state,
                terrain.heightfield,
                clean_map_name,
                overview_root,
                terrain=terrain,
                appearance_rgb=None if is_empires_game_dir(self._game_dir) else self._cached_appearance_rgb_for(terrain),
                texture_game_dir=self._game_dir,
                profile=starter_profile,
            )
            write_map_res_file(clean_map_name, overview_root)
            cubemap_count = result.cubemap_plan.count if result.cubemap_plan is not None else 0
            cubemap_status = (
                f"Cubemaps: {cubemap_count} env_cubemaps placed (offline HDR/LDR fallback staged)."
                if cubemap_count > 0
                else "Cubemaps: automatic placement disabled."
            )
        except (CoreError, OSError, ValueError, SkyboxAssetError) as error:
            QMessageBox.critical(self, "Empires starter export failed", str(error))
            self._refresh()
            return
        self._starter_vmf_document = document
        self._artifacts = replace(
            self._artifacts,
            starter_vmf_path=path,
            starter_compile_input_vmf_path=None,
            starter_bsp_path=None,
            deployed_bsp_path=None,
            deployed_minimap_path=overview_txt,
            deployed_map_cfg_path=deployed_cfg,
            vis_summary_text=result.vis_optimization_summary.status_text,
            cubemap_status_text=cubemap_status,
            starter_compile_result=None,
            compile_target=None,
        )
        self.statusBar().showMessage(
            f"Empires starter candidate exported to {path}. Not verified in a running Empires match."
        )
        self._notifier.notify(
            "Mapire — VMF Export Complete",
            f"Exported {path.name}.",
            level="info",
            flash_taskbar=False,
        )
        self._refresh()

    def _compile_vmf(self) -> None:
        if self.scene_controller.is_external_scene_active:
            self._compile_vmf_scene()
            return
        self._compile_target(False)

    def _compile_vmf_scene(self) -> None:
        """Non-destructively export a merged temporary VMF and compile it to BSP."""
        if self._compile_running or self.scene_controller.vmf_backend is None:
            return
        backend = self.scene_controller.vmf_backend
        resolved_paths = self._resolve_starter_compile_paths()
        if resolved_paths is None:
            return
        compiler_path, game_path = resolved_paths
        if not compiler_path.is_file():
            resolution = resolve_vbsp_launcher(
                compiler_path,
                host_platform=self._compile_host_platform or platform.system(),
                configured_launcher=self._configured_launcher,
                wine_executable=self._wine_executable,
            )
            self._artifacts = replace(self._artifacts, launch_resolution=resolution)
            self._refresh()
            self._compile_setup_failed(
                resolution.diagnostic_message or "Selected VBSP executable is unavailable.", refresh=False
            )
            return
        if not game_path.is_dir():
            self._set_compile_preflight_unavailable(
                compiler_path, "game_path_missing", "selected game directory does not exist"
            )
            return
        if not (game_path / "gameinfo.txt").is_file():
            self._set_compile_preflight_unavailable(
                compiler_path, "gameinfo_missing", "selected game directory must contain gameinfo.txt"
            )
            return
        resolution = resolve_vbsp_launcher(
            compiler_path,
            host_platform=self._compile_host_platform or platform.system(),
            configured_launcher=self._configured_launcher,
            wine_executable=self._wine_executable,
        )
        self._artifacts = replace(self._artifacts, launch_resolution=resolution)
        self._refresh()
        if not resolution.available:
            self._compile_setup_failed(
                resolution.diagnostic_message or "Compiler launch is unavailable.", refresh=False
            )
            return
        if self._settings is not None:
            self._settings.setValue(COMPILER_PATH_KEY, str(compiler_path))

        import tempfile

        clean_map_name = sanitize_map_name(f"{backend.base_data.scene_name}_mapire")
        staging_dir = Path(tempfile.gettempdir()) / "mapire_compile" / clean_map_name
        staging_dir.mkdir(parents=True, exist_ok=True)
        staged_vmf_path = staging_dir / f"{clean_map_name}.vmf"
        try:
            self.scene_controller.export_vmf_scene(staged_vmf_path)
            install_custom_terrain_materials(
                staging_dir,
                source_game_dir=game_path if is_empires_game_dir(game_path) else None,
            )
            cleanup_compile_artifacts(staged_vmf_path, strict_bsp=True)
            request = VBSPCompileRequest(
                input_vmf_path=staged_vmf_path,
                compiler_executable=compiler_path,
                game_path=game_path,
                launcher=resolution.launcher,
                working_directory=staging_dir,
                reject_leaks=False,
            )
        except (CoreError, OSError, ValueError, RuntimeError) as error:
            QMessageBox.critical(self, "VMF compile setup failed", str(error))
            return

        if self._compile_error_dialog is not None:
            self._compile_error_dialog.close()
            self._compile_error_dialog = None
        self._compile_run_id += 1
        cancel_event = Event()
        self._compile_cancel_event = cancel_event
        self._compile_running = True
        self._compile_target_kind = "starter"
        self._compile_staged_in_temp = True
        active_profile_spec = get_compile_profile_spec(self._compile_profile)
        self._artifacts = replace(
            self._artifacts,
            starter_compile_input_vmf_path=staged_vmf_path,
            starter_compile_result=None,
            compile_target="starter",
            compile_profile_label=active_profile_spec.short_label,
        )
        self._refresh()
        lighting_request = None
        lighting_warning = None
        vvis, vrad = find_lighting_executables(compiler_path, game_path)
        if vvis is not None and vrad is not None:
            lighting_request = LightingCompileRequest.from_profile(
                self._compile_profile,
                bsp_path=request.output_bsp_path,
                vvis_executable=vvis,
                vrad_executable=vrad,
                game_path=game_path,
                launcher=resolution.launcher,
                working_directory=staging_dir,
            )
        else:
            lighting_warning = CompileDiagnostic(
                "lighting_tools_missing",
                "vvis.exe/vrad.exe not found beside VBSP or in the Empires bin folder; the BSP is not lit",
                DiagnosticSeverity.WARNING,
            )
        pak_request = (
            PakRequest(
                request.output_bsp_path,
                game_path,
                search_roots=(staging_dir,),
                map_name=clean_map_name,
            )
            if lighting_request is not None
            else None
        )
        deploy_config = (game_path, clean_map_name, staging_dir)
        self.statusBar().showMessage(
            f"Compiling VMF overlay {staged_vmf_path.name} ({active_profile_spec.short_label})…"
        )
        worker = CompileWorker(
            request,
            VBSPCompileService(),
            lighting_request,
            lighting_warning=lighting_warning,
            pak_request=pak_request,
            deploy_config=deploy_config,
            cancel_event=cancel_event,
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        self.terrain_workflow_panel.set_compile_progress(
            starter=True,
            active=True,
            percent=8,
            label="Preparing VMF compile…",
        )
        worker.progress.connect(
            lambda pct, msg: self._on_compile_progress(True, pct, msg),
            Qt.ConnectionType.QueuedConnection,
        )
        worker.succeeded.connect(self._compile_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._compile_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._compile_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._compile_worker = worker
        self._compile_thread = thread
        thread.start()

    def _compile_starter(self) -> None:
        self._compile_target(True)

    def _resolve_starter_compile_paths(self) -> tuple[Path, Path] | None:
        """Resolve (compiler_path, game_path) from the Empires install, prompting only when missing."""

        game_path: Path | None = None
        if is_empires_game_dir(self._game_dir):
            game_path = self._game_dir
        elif self._settings is not None:
            detected = find_empires_game_dir()
            if detected is not None:
                self._game_dir = detected
                self._settings.setValue(GAME_DIR_KEY, str(detected))
                game_path = detected

        if game_path is None:
            game_text = QFileDialog.getExistingDirectory(self, "Choose game directory containing gameinfo.txt", "")
            if not game_text:
                return None
            game_path = Path(game_text)
            if is_empires_game_dir(game_path):
                self._game_dir = game_path
                if self._settings is not None:
                    self._settings.setValue(GAME_DIR_KEY, str(game_path))

        compiler_path = find_vbsp_executable(game_path)
        if compiler_path is None and self._settings is not None:
            saved_compiler = self._settings.value(COMPILER_PATH_KEY, "", type=str)
            if saved_compiler and Path(saved_compiler).is_file():
                compiler_path = Path(saved_compiler)

        if compiler_path is None:
            bin_dir = game_path.parent / "bin"
            compiler_start = str(bin_dir) if bin_dir.is_dir() else ""
            compiler_text, _ = QFileDialog.getOpenFileName(
                self,
                "Choose VBSP executable for starter candidate",
                compiler_start,
                "Executables (*.exe);;All files (*)",
            )
            if not compiler_text:
                return None
            compiler_path = Path(compiler_text)

        return compiler_path, game_path

    def _compile_target(self, starter: bool) -> None:
        if self._compile_running:
            return
        self._flush_pending_map_config()
        if self.controller.terrain_generation_pending:
            self.statusBar().showMessage("Terrain settings changed — generate again before compiling.")
            self._refresh()
            return
        vmf_path = self._artifacts.starter_vmf_path if starter else self._artifacts.terrain_vmf_path
        terrain = self.controller.terrain_result
        source_document = self._starter_vmf_document if starter else self._terrain_vmf_document
        if terrain is None:
            self.statusBar().showMessage("Generate terrain before compiling.")
            return
        if starter and (vmf_path is None or not vmf_path.is_file() or source_document is None):
            # One-click direct BSP compile: auto-build & stage the Empires starter VMF in temp.
            import tempfile

            state = self.controller.state
            catalog, _thumb_cache = self.textures_panel.catalog_and_cache()
            profile_spec = get_compile_profile_spec(self._compile_profile)
            starter_profile = replace(
                gui_starter_profile(state),
                enable_vis_optimization=bool(profile_spec.enable_vis_optimization),
            )
            starter_result = build_empires_starter_document(
                state,
                terrain,
                starter_profile,
                catalog=catalog,
            )
            if not starter_result.success or starter_result.document is None:
                detail = "; ".join(f"{d.code}: {d.message}" for d in starter_result.diagnostics)
                self._compile_setup_failed(detail or "Empires starter candidate could not be built.")
                return
            source_document = starter_result.document
            raw_name = (state.map_name or "untitled").strip()
            clean_name = sanitize_map_name(Path(raw_name).name.removesuffix(".vmf") or "untitled")
            staging_dir = Path(tempfile.gettempdir()) / "mapire_compile" / clean_name
            staging_dir.mkdir(parents=True, exist_ok=True)
            vmf_path = staging_dir / f"{clean_name}.vmf"
            try:
                write_vmf_file(source_document, vmf_path, overwrite=True)
                self._install_exported_vmf_assets(vmf_path, source_document, include_detail_vbsp=True)
            except (CoreError, OSError, ValueError) as error:
                self._compile_setup_failed(f"Starter VMF staging failed: {error}")
                return
        elif vmf_path is None or not vmf_path.is_file() or source_document is None:
            self.statusBar().showMessage("Export a terrain VMF before compiling.")
            return
        if starter:
            resolved_paths = self._resolve_starter_compile_paths()
            if resolved_paths is None:
                return
            compiler_path, game_path = resolved_paths
            compiler_text = str(compiler_path)
        else:
            compiler_start = self._settings.value(COMPILER_PATH_KEY, "", type=str) if self._settings is not None else ""
            if compiler_start and not Path(compiler_start).is_file():
                compiler_start = ""
            if not compiler_start:
                auto_vbsp = find_vbsp_executable(self._game_dir)
                if auto_vbsp is not None:
                    compiler_start = str(auto_vbsp)
            compiler_text, _ = QFileDialog.getOpenFileName(
                self,
                "Choose VBSP executable",
                compiler_start,
                "Executables (*.exe);;All files (*)",
            )
            if not compiler_text:
                return
            game_start = str(self._game_dir) if is_empires_game_dir(self._game_dir) else ""
            game_text = QFileDialog.getExistingDirectory(self, "Choose game directory containing gameinfo.txt", game_start)
            if not game_text:
                return
            compiler_path = Path(compiler_text)
            game_path = Path(game_text)
        if not compiler_path.is_file():
            resolution = resolve_vbsp_launcher(
                compiler_path,
                host_platform=self._compile_host_platform or platform.system(),
                configured_launcher=self._configured_launcher,
                wine_executable=self._wine_executable,
            )
            self._artifacts = replace(self._artifacts, launch_resolution=resolution)
            self._refresh()
            self._compile_setup_failed(resolution.diagnostic_message or "Selected VBSP executable is unavailable.", refresh=False)
            return
        if not game_path.is_dir():
            self._set_compile_preflight_unavailable(
                compiler_path,
                "game_path_missing",
                "selected game directory does not exist",
            )
            return
        if not (game_path / "gameinfo.txt").is_file():
            self._set_compile_preflight_unavailable(
                compiler_path,
                "gameinfo_missing",
                "selected game directory must contain gameinfo.txt",
            )
            return
        resolution = resolve_vbsp_launcher(
            compiler_path,
            host_platform=self._compile_host_platform or platform.system(),
            configured_launcher=self._configured_launcher,
            wine_executable=self._wine_executable,
        )
        self._artifacts = replace(self._artifacts, launch_resolution=resolution)
        self._refresh()
        if not resolution.available:
            self._compile_setup_failed(resolution.diagnostic_message or "Compiler launch is unavailable.", refresh=False)
            return
        if self._settings is not None:
            self._settings.setValue(COMPILER_PATH_KEY, compiler_text)
        if starter and self.controller.state.skybox is not None:
            # D-141: the client needs the custom sky files in <game>/materials/skybox/.
            try:
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
                try:
                    copy_skybox_files(
                        ensure_skybox_files(self.controller.state.skybox), game_path / SKYBOX_GAME_SUBDIR
                    )
                finally:
                    QApplication.restoreOverrideCursor()
            except (OSError, SkyboxAssetError) as error:
                self._compile_setup_failed(f"Skybox files could not be deployed: {error}")
                return
        clean_map_name = sanitize_map_name(vmf_path.stem)
        saving_in_game_maps = False
        saving_in_game_custom = False
        if starter:
            try:
                resolved_vmf_parent = vmf_path.parent.resolve()
                saving_in_game_maps = resolved_vmf_parent == (game_path / "maps").resolve()
                custom_root = (game_path / "custom").resolve()
                saving_in_game_custom = resolved_vmf_parent == custom_root or custom_root in resolved_vmf_parent.parents
            except OSError:
                saving_in_game_maps = False
                saving_in_game_custom = False
            # VVIS and VRAD interpret dots in the map name as extension separators.
            wrapper_name = f"{vmf_path.stem.replace('.', '_')}_compile_starter.vmf"
            if saving_in_game_maps or saving_in_game_custom:
                # Stage intermediate compile files outside <game>/maps/ and <game>/custom/ so Empires never mounts
                # a stray *_compile_starter.bsp (whose stem would not match resource/maps/<map>.txt).
                import tempfile

                staging_dir = Path(tempfile.gettempdir()) / "mapire_compile" / clean_map_name
                staging_dir.mkdir(parents=True, exist_ok=True)
                wrapper_path = staging_dir / wrapper_name
                overview_root = game_path if saving_in_game_maps else overview_root_for_vmf(vmf_path, game_path)
            else:
                wrapper_path = vmf_path.with_name(wrapper_name)
                overview_root = overview_root_for_vmf(wrapper_path, game_path)
        else:
            wrapper_name = f"{vmf_path.stem}.compile-smoke.vmf"
            wrapper_path = vmf_path.with_name(wrapper_name)
            overview_root = wrapper_path.parent
        if starter:
            try:
                # Generate/refresh the Empires minimap files so pakfile embeds them into the BSP
                # and deploy copies them into <game>/materials/maps & resource/maps.
                write_overview_assets(
                    self.controller.state,
                    terrain.heightfield,
                    clean_map_name,
                    overview_root,
                    terrain=terrain,
                    appearance_rgb=None if is_empires_game_dir(game_path) else self._cached_appearance_rgb_for(terrain),
                    texture_game_dir=game_path,
                    profile=gui_starter_profile(self.controller.state),
                )
            except (CoreError, OSError, ValueError) as error:
                self._compile_setup_failed(f"Minimap overview files could not be generated: {error}")
                return
        try:
            # Remove any stale intermediate BSP/sidecars from prior compiles so VBSP
            # preflight never fails with output_bsp_exists on a re-compile.
            try:
                cleanup_compile_artifacts(wrapper_path, strict_bsp=True)
            except OSError as lock_error:
                self._compile_setup_failed(
                    f"Previous compiled BSP is locked by another process (close Empires if the map is loaded): {lock_error}"
                )
                return
            wrapper = source_document if starter else add_smoke_enclosure(source_document, terrain.heightfield)
            write_vmf_file(wrapper, wrapper_path, overwrite=True)
            request = VBSPCompileRequest(
                input_vmf_path=wrapper_path,
                compiler_executable=compiler_path,
                game_path=game_path,
                launcher=resolution.launcher,
                working_directory=wrapper_path.parent,
                reject_leaks=starter,
            )
        except (CoreError, OSError, ValueError) as error:
            QMessageBox.critical(self, "Compile setup failed", str(error))
            return
        if self._compile_error_dialog is not None:
            self._compile_error_dialog.close()
            self._compile_error_dialog = None
        self._compile_run_id += 1
        cancel_event = Event()
        self._compile_cancel_event = cancel_event
        self._compile_running = True
        self._compile_target_kind = "starter" if starter else "terrain"
        self._compile_staged_in_temp = bool(saving_in_game_maps or saving_in_game_custom)
        active_profile_spec = get_compile_profile_spec(self._compile_profile)
        if starter:
            self._artifacts = replace(
                self._artifacts,
                starter_compile_input_vmf_path=wrapper_path,
                starter_compile_result=None,
                compile_target="starter",
                compile_profile_label=active_profile_spec.short_label,
            )
        else:
            self._artifacts = replace(
                self._artifacts,
                compile_input_vmf_path=wrapper_path,
                compile_result=None,
                compile_target="terrain",
                compile_profile_label=None,
            )
        self._refresh()
        lighting_request = None
        lighting_warning = None
        if starter:
            vvis, vrad = find_lighting_executables(compiler_path, game_path)
            if vvis is not None and vrad is not None:
                lighting_request = LightingCompileRequest.from_profile(
                    self._compile_profile,
                    bsp_path=request.output_bsp_path,
                    vvis_executable=vvis,
                    vrad_executable=vrad,
                    game_path=game_path,
                    launcher=resolution.launcher,
                    working_directory=wrapper_path.parent,
                )
            else:
                lighting_warning = CompileDiagnostic(
                    "lighting_tools_missing",
                    "vvis.exe/vrad.exe not found beside VBSP or in the Empires bin folder; the BSP is not lit",
                    DiagnosticSeverity.WARNING,
                )
        self.statusBar().showMessage(
            f"Compiling & lighting ({active_profile_spec.short_label}) {vmf_path.name} with {compiler_path}…"
            if lighting_request is not None
            else f"Compiling {vmf_path.name} with {compiler_path}…"
        )
        # D-152: a shared starter BSP must carry its own custom sky, seamless materials, and minimap.
        pak_roots = (overview_root,) if overview_root == wrapper_path.parent else (overview_root, wrapper_path.parent)
        pak_request = (
            PakRequest(
                request.output_bsp_path,
                game_path,
                search_roots=pak_roots,
                map_name=clean_map_name,
            )
            if starter and lighting_request is not None
            else None
        )
        deploy_config = (game_path, clean_map_name, overview_root) if starter else None
        cubemap_fog = (
            gui_starter_profile(self.controller.state).fog_color
            if starter and self.controller.state.auto_cubemaps_enabled
            else None
        )
        worker = CompileWorker(
            request,
            VBSPCompileService(),
            lighting_request,
            lighting_warning=lighting_warning,
            pak_request=pak_request,
            deploy_config=deploy_config,
            cancel_event=cancel_event,
            map_config_text=self.controller.state.map_config_text if starter else "",
            cubemap_fallback_fog_color=cubemap_fog,
        )
        thread = QThread(self)
        worker.moveToThread(thread)
        self.terrain_workflow_panel.set_compile_progress(
            starter=starter,
            active=True,
            percent=8,
            label="Preparing compile…",
        )
        worker.progress.connect(
            lambda pct, msg, is_starter=starter: self._on_compile_progress(is_starter, pct, msg),
            Qt.ConnectionType.QueuedConnection,
        )
        worker.succeeded.connect(self._compile_succeeded, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._compile_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        # No worker.deleteLater: Python owns the worker; dropping the reference in the
        # finished handler deletes it once. Both together double-deleted it (segfault).
        thread.finished.connect(self._compile_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._compile_worker = worker
        self._compile_thread = thread
        thread.start()

    def _compile_setup_failed(self, message: str, *, refresh: bool = True) -> None:
        """Report preflight failure without writing a wrapper or starting a worker."""

        if refresh:
            self._refresh()
        self.statusBar().showMessage(message)
        QMessageBox.critical(self, "Compile setup failed", message)

    def _set_compile_preflight_unavailable(self, compiler_path: Path, code: str, message: str) -> None:
        resolution = VBSPLaunchResolution(
            launcher=(),
            mode=VBSPLaunchMode.UNAVAILABLE,
            compiler_path=compiler_path,
            display_text=f"Unavailable — {message}",
            diagnostic_code=code,
            diagnostic_message=message,
        )
        self._artifacts = replace(self._artifacts, launch_resolution=resolution)
        self._refresh()
        self._compile_setup_failed(message, refresh=False)

    def _on_compile_progress(self, starter: bool, percent: int, label: str) -> None:
        if self._closing or not self._compile_running:
            return
        self.terrain_workflow_panel.set_compile_progress(
            starter=starter,
            active=True,
            percent=percent,
            label=label,
        )

    def _on_compile_profile_changed(self, value: str) -> None:
        self._compile_profile = parse_compile_profile(value)
        if self._settings is not None:
            self._settings.setValue(COMPILE_PROFILE_KEY, self._compile_profile.value)
        spec = get_compile_profile_spec(self._compile_profile)
        self.statusBar().showMessage(f"Compile profile set to {spec.short_label}.")

    def _current_empires_launch_plan(self) -> GameLaunchPlan | None:
        if not is_empires_game_dir(self._game_dir):
            return None
        deployed = self._artifacts.deployed_bsp_path
        if deployed is None:
            # Recover an existing deployed BSP across sessions (e.g. after restarting Mapire or loading a project).
            raw_stem = (
                self._artifacts.starter_vmf_path.stem
                if self._artifacts.starter_vmf_path is not None
                else (
                    self.controller.project_path.stem
                    if self.controller.project_path is not None
                    else self.controller.state.map_name
                )
            )
            candidate_name = sanitize_map_name(raw_stem)
            candidate_bsp = Path(self._game_dir) / "maps" / f"{candidate_name}.bsp"
            if candidate_bsp.is_file():
                deployed = candidate_bsp
            else:
                return None
        return resolve_empires_launch_plan(
            self._game_dir,
            deployed.stem,
            deployed_bsp_path=deployed,
            host_platform=self._compile_host_platform or platform.system(),
            wine_executable=self._wine_executable,
            options=self._launch_options,
        )

    def _load_launch_options(self) -> GameLaunchOptions:
        if self._settings is None:
            return GameLaunchOptions()
        raw = self._settings.value(LAUNCH_OPTIONS_KEY, "", type=str)
        if not raw:
            return GameLaunchOptions()
        try:
            payload = json.loads(raw)
            if isinstance(payload, dict):
                return GameLaunchOptions.from_dict(payload)
        except (ValueError, TypeError):
            pass
        return GameLaunchOptions()

    def _save_launch_options(self, options: GameLaunchOptions) -> None:
        self._launch_options = options
        if self._settings is not None:
            self._settings.setValue(LAUNCH_OPTIONS_KEY, json.dumps(options.to_dict(), sort_keys=True))

    def _open_launch_options_dialog(self) -> None:
        plan = self._current_empires_launch_plan()
        map_name = plan.map_name if plan is not None else sanitize_map_name(self.controller.state.map_name or "emp_map")
        dialog = LaunchOptionsDialog(
            self._launch_options,
            map_name=map_name,
            game_dir=self._game_dir,
            host_platform=self._compile_host_platform or platform.system(),
            parent=self,
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._save_launch_options(dialog.options())
            self.statusBar().showMessage("Updated Empires launch options.")
            self._refresh()

    def _on_map_config_edited(self, text: str) -> None:
        self._pending_map_config_text = text
        self._map_config_timer.start()

    def _flush_pending_map_config(self) -> None:
        if self._map_config_timer.isActive():
            self._map_config_timer.stop()
        pending = self._pending_map_config_text
        self._pending_map_config_text = None
        if pending is None:
            return
        normalized = pending.replace("\r\n", "\n").replace("\r", "\n")
        if normalized == self.controller.draft_state.map_config_text:
            return
        try:
            self.controller.set_map_config(normalized)
        except (CoreError, ValueError) as error:
            self.statusBar().showMessage(f"Map config invalid: {error}")

    def _cached_vis_status_text(self, state, terrain: TerrainResult | None) -> str:
        if terrain is None:
            return "VIS blockers: generate terrain to inspect coverage."
        key = (
            id(terrain),
            state.export_disp_power,
            float(state.export_tile_width_hu),
            float(state.export_brush_depth_hu),
            float(state.export_z_offset_hu),
            bool(state.enable_terrain_vis_blockers),
        )
        if key == self._vis_status_cache_key:
            return self._vis_status_text
        try:
            summary = summarize_terrain_vis_blockers(state, terrain.heightfield)
            text = summary.status_text
        except (CoreError, SourceExportError, ValueError):
            text = "VIS blockers: status unavailable for current terrain."
        self._vis_status_cache_key = key
        self._vis_status_text = text
        return text

    def _current_cubemap_build_plan(self) -> CubemapBuildPlan | None:
        if not is_empires_game_dir(self._game_dir):
            return None
        launch_plan = self._current_empires_launch_plan()
        if launch_plan is None or launch_plan.bsp_path is None:
            return None
        return plan_cubemap_build(
            self._game_dir,
            launch_plan.map_name,
            deployed_bsp_path=launch_plan.bsp_path,
            host_platform=self._compile_host_platform or platform.system(),
            wine_executable=self._wine_executable,
        )

    def _build_cubemaps_via_empires(self) -> None:
        if self._cubemap_running or self._compile_running:
            return
        plan = self._current_cubemap_build_plan()
        if plan is None:
            message = "Compile and deploy the map into the Empires folder before baking cubemaps."
            self.statusBar().showMessage(message)
            if self.isVisible():
                QMessageBox.information(self, "Build Cubemaps (DX9)", message)
            return
        if not plan.available:
            message = plan.diagnostic_message or "Empires DX9 cubemap builder is unavailable on this system."
            self.statusBar().showMessage(message)
            if self.isVisible():
                QMessageBox.warning(self, "Build Cubemaps (DX9)", message)
            return
        cancel_event = Event()
        self._cubemap_cancel_event = cancel_event
        self._cubemap_running = True
        worker = CubemapBuildWorker(plan, cancel_event=cancel_event)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.completed.connect(self._on_cubemap_build_completed, Qt.ConnectionType.QueuedConnection)
        worker.failed.connect(self._on_cubemap_build_failed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_cubemap_build_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._cubemap_worker = worker
        self._cubemap_thread = thread
        self._artifacts = replace(
            self._artifacts,
            cubemap_status_text=f"Cubemaps: baking HDR+LDR reflections via Empires DX9 ({plan.map_name})…",
        )
        self.statusBar().showMessage(f"Building DX9 cubemaps for {plan.map_name} via Empires…")
        self._refresh()
        thread.start()

    def _on_cubemap_build_completed(self, result: CubemapBuildResult) -> None:
        if result.success:
            hdr_n = int(result.hdr_cubemaps_packed)
            ldr_n = int(result.ldr_cubemaps_packed)
            status = f"Cubemaps: baked via Empires DX9 ({hdr_n} HDR, {ldr_n} LDR in {result.duration_seconds:.1f}s)."
            self._artifacts = replace(self._artifacts, cubemap_status_text=status)
            self.statusBar().showMessage(status)
            self._notifier.notify("Mapire — Cubemaps Baked", status, level="info", flash_taskbar=False)
        else:
            msg = result.diagnostic_message or (
                "Cubemap build cancelled." if result.cancelled else "Empires DX9 cubemap build failed."
            )
            self._artifacts = replace(self._artifacts, cubemap_status_text=f"Cubemaps: {msg}")
            self.statusBar().showMessage(msg)
            if self.isVisible() and not result.cancelled:
                QMessageBox.warning(self, "Build Cubemaps (DX9)", msg)

    def _on_cubemap_build_failed(self, message: str) -> None:
        self._artifacts = replace(self._artifacts, cubemap_status_text=f"Cubemaps: {message}")
        self.statusBar().showMessage(message)
        if self.isVisible():
            QMessageBox.critical(self, "Build Cubemaps (DX9)", message)

    def _on_cubemap_build_finished(self) -> None:
        self._cubemap_running = False
        self._cubemap_cancel_event = None
        thread = self._cubemap_thread
        self._cubemap_worker = None
        self._cubemap_thread = None
        if thread is not None:
            thread.deleteLater()
        self._refresh()

    def _cancel_cubemap_build(self) -> None:
        if self._cubemap_cancel_event is not None:
            self._cubemap_cancel_event.set()
        if self._cubemap_worker is not None:
            self._cubemap_worker.cancel()

    def _launch_map_in_empires(self) -> None:
        """Launch Empires directly into the compiled & deployed BSP map."""

        plan = self._current_empires_launch_plan()
        if plan is None:
            message = "Compile and deploy the map into the Empires folder first."
            self.statusBar().showMessage(message)
            if self.isVisible():
                QMessageBox.information(self, "Launch Map in Empires", message)
            return
        if not plan.available:
            message = plan.diagnostic_message or "Empires launch plan is unavailable."
            self.statusBar().showMessage(message)
            if self.isVisible():
                QMessageBox.warning(self, "Launch Map in Empires", message)
            return
        if self._game_popen_fn is not None:
            outcome = launch_map_in_empires(plan, popen_fn=self._game_popen_fn)
        else:
            outcome = launch_map_in_empires(plan)
        if not outcome.launched:
            message = outcome.error_message or "Could not start Empires."
            self.statusBar().showMessage(message)
            if self.isVisible():
                QMessageBox.critical(self, "Launch Map in Empires", message)
            return
        self.statusBar().showMessage(f"Launched Empires with +map {plan.map_name} ({plan.display_text}).")

    def _cancel_compile(self) -> None:
        """Cooperatively cancel the running VBSP/VVIS/VRAD/pakfile compile."""

        if not self._compile_running:
            return
        if self._compile_cancel_event is not None:
            self._compile_cancel_event.set()
        if self._compile_worker is not None:
            self._compile_worker.cancel()
        self.terrain_workflow_panel.cancel_compile_button.setEnabled(False)
        self._actions["cancel_compile"].setEnabled(False)
        starter = self._compile_target_kind == "starter"
        btn = (
            self.terrain_workflow_panel.compile_starter_button
            if starter
            else self.terrain_workflow_panel.compile_button
        )
        if btn.is_progress_active:
            btn.set_progress(max(btn.progress_percent, 10), "Cancelling compile…", creep_to=btn.progress_percent)
        self.statusBar().showMessage("Cancelling compile…")

    @staticmethod
    def _format_compile_failure(result) -> tuple[str, str]:
        """Return ``(headline, details_text)`` summarizing a failed ``CompileResult``."""

        stage_label = result.stage.value
        first_diag = result.diagnostics[0] if result.diagnostics else None
        if first_diag is not None:
            headline = f"Compile failed at {stage_label}: {first_diag.message}"
        else:
            headline = f"Compile failed at {stage_label} (exit code {result.return_code})"
        lines = [
            f"Stage: {stage_label}",
            f"Exit code: {result.return_code}",
        ]
        if result.diagnostics:
            lines.append("")
            lines.append("Diagnostics:")
            for diag in result.diagnostics:
                lines.append(f"  [{diag.code}] {diag.message}")
        tail_lines: list[str] = []
        for label, text in (("stderr", result.stderr), ("stdout", result.stdout)):
            non_empty = [ln.rstrip() for ln in (text or "").splitlines() if ln.strip()]
            if non_empty:
                tail_lines.append(f"--- {label} (last lines) ---")
                tail_lines.extend(non_empty[-30:])
        if tail_lines:
            lines.append("")
            lines.extend(tail_lines)
        return headline, "\n".join(lines)

    def _show_compile_failure_dialog(self, headline: str, details_text: str) -> None:
        """Show a non-modal error dialog with expandable details (never blocks offscreen tests)."""

        if self._compile_error_dialog is not None:
            self._compile_error_dialog.close()
            self._compile_error_dialog = None
        dialog = QMessageBox(
            QMessageBox.Icon.Critical,
            "Map compile failed",
            headline,
            QMessageBox.StandardButton.Ok,
            self,
        )
        dialog.setWindowModality(Qt.WindowModality.NonModal)
        dialog.setDetailedText(details_text)
        self._compile_error_dialog = dialog
        if self.isVisible():
            dialog.show()

    def _compile_succeeded(self, result) -> None:
        starter = self._compile_target_kind == "starter"
        if getattr(result, "cancelled", False):
            if starter:
                self._artifacts = replace(
                    self._artifacts,
                    starter_compile_result=result,
                    compile_target="starter",
                )
            else:
                self._artifacts = replace(
                    self._artifacts,
                    compile_result=result,
                    compile_target="terrain",
                )
            self.terrain_workflow_panel.set_compile_progress(
                starter=starter,
                active=False,
                success=False,
                cancelled=True,
            )
            self.artifacts_panel.set_state(self._artifacts.with_project_path(self.controller.project_path))
            self.statusBar().showMessage("Compile cancelled.")
            return
        if not result.success:
            # A normal VBSP/VVIS/VRAD/pakfile invocation can fail while still returning a typed
            # CompileResult. Preserve the last successful BSP and show structured stage/diagnostic
            # details both in the artifact panel and via a non-modal dialog (visible in Simple Mode).
            if starter:
                self._artifacts = replace(
                    self._artifacts,
                    starter_compile_result=result,
                    compile_target="starter",
                )
            else:
                self._artifacts = replace(
                    self._artifacts,
                    compile_result=result,
                    compile_target="terrain",
                )
            headline, details_text = self._format_compile_failure(result)
            self._last_compile_error_details = details_text
            self.terrain_workflow_panel.set_compile_progress(starter=starter, active=False, success=False)
            self.artifacts_panel.set_state(self._artifacts.with_project_path(self.controller.project_path))
            self.statusBar().showMessage(headline)
            self._notifier.notify(
                "Mapire — Map Compile Failed",
                headline,
                level="error",
            )
            self._show_compile_failure_dialog(headline, details_text)
            return
        deployed = self._compile_worker.deployed_bundle if self._compile_worker is not None else None
        deployed_cfg = self._compile_worker.deployed_map_cfg_path if self._compile_worker is not None else None
        fallback_added = len(self._compile_worker.fallback_cubemaps_added) if self._compile_worker is not None else 0
        if starter:
            staged_in_temp = getattr(self, "_compile_staged_in_temp", False)
            cubemap_status = (
                f"Cubemaps: seeded {fallback_added} offline HDR/LDR fallback entries (optional DX9 bake available)."
                if fallback_added > 0
                else self._artifacts.cubemap_status_text
            )
            self._artifacts = replace(
                self._artifacts,
                starter_bsp_path=(
                    (deployed.local_bsp_path or deployed.bsp_path)
                    if (staged_in_temp and deployed is not None)
                    else result.output_bsp_path
                ),
                deployed_bsp_path=deployed.bsp_path if deployed is not None else None,
                deployed_minimap_path=(deployed.txt_path if deployed is not None else self._artifacts.deployed_minimap_path),
                deployed_map_cfg_path=(deployed_cfg if deployed_cfg is not None else self._artifacts.deployed_map_cfg_path),
                cubemap_status_text=cubemap_status,
                starter_compile_result=result,
                compile_target="starter",
            )
        else:
            self._artifacts = replace(
                self._artifacts,
                bsp_path=result.output_bsp_path,
                compile_result=result,
                compile_target="terrain",
            )
        self.terrain_workflow_panel.set_compile_progress(starter=starter, active=False, success=True)
        self.artifacts_panel.set_state(self._artifacts.with_project_path(self.controller.project_path))
        deploy_warning = next(
            (d for d in getattr(result, "diagnostics", ()) if d.code == "client_deploy_failed"),
            None,
        )
        if starter and deploy_warning is not None:
            warn_msg = (
                f"BSP compiled to {result.output_bsp_path}, but copying to the Empires maps folder failed: "
                f"{deploy_warning.message} (Close Empires if the .bsp file is locked, then recompile.)"
            )
            self.statusBar().showMessage(warn_msg)
            self._notifier.notify(
                "Mapire — Deploy to Empires Failed",
                warn_msg,
                level="warning",
            )
            if self._compile_warning_dialog is not None:
                self._compile_warning_dialog.close()
                self._compile_warning_dialog = None
            wdlg = QMessageBox(
                QMessageBox.Icon.Warning,
                "Deploy to Empires failed",
                warn_msg,
                QMessageBox.StandardButton.Ok,
                self,
            )
            wdlg.setWindowModality(Qt.WindowModality.NonModal)
            self._compile_warning_dialog = wdlg
            if self.isVisible():
                wdlg.show()
        elif starter and deployed is not None:
            self.statusBar().showMessage(
                f"Compiled & installed {deployed.bsp_path.name} (+ minimap) into {deployed.bsp_path.parent}"
            )
            self._notifier.notify(
                "Mapire — Map Ready for Empires",
                f"{deployed.bsp_path.name} + minimap installed to maps/ ({result.duration_seconds:.1f}s).",
                level="info",
            )
        else:
            self.statusBar().showMessage(f"Compiled BSP to {result.output_bsp_path}")
            bsp_name = result.output_bsp_path.name if result.output_bsp_path is not None else "map.bsp"
            self._notifier.notify(
                "Mapire — Map Compile Complete",
                f"{bsp_name} is ready ({result.duration_seconds:.1f}s).",
                level="info",
            )

    def _compile_failed(self, failure: CompileWorkerFailure) -> None:
        starter = self._compile_target_kind == "starter"
        if starter:
            self._artifacts = replace(self._artifacts, starter_compile_result=None, compile_target="starter")
        else:
            self._artifacts = replace(self._artifacts, compile_result=None, compile_target="terrain")
        self.terrain_workflow_panel.set_compile_progress(starter=starter, active=False, success=False)
        self.artifacts_panel.set_state(self._artifacts.with_project_path(self.controller.project_path))
        self._notifier.notify("Mapire — Map Compile Failed", failure.message, level="error")
        QMessageBox.critical(self, "Map compile failed", failure.message)
        self.statusBar().showMessage(failure.message)

    def _compile_finished(self) -> None:
        starter = self._compile_target_kind == "starter"
        btn = (
            self.terrain_workflow_panel.compile_starter_button
            if starter
            else self.terrain_workflow_panel.compile_button
        )
        if btn.is_progress_active:
            btn.reset_progress()
        self.terrain_workflow_panel.cancel_compile_button.setVisible(False)
        self._compile_running = False
        self._compile_cancel_event = None
        thread = self._compile_thread
        self._compile_worker = None
        self._compile_thread = None
        if thread is not None:
            thread.deleteLater()
        self._refresh()

    def _confirm_discard_if_dirty(self) -> bool:
        if not self.controller.dirty:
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
            if self.scene_controller.is_external_scene_active:
                self._close_vmf_scene()
            return self._save_project()
        return answer == QMessageBox.StandardButton.Discard

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._confirm_discard_if_dirty():
            self._closing = True
            self._notifier.shutdown()
            self._auto_regen_timer.stop()
            self._map_config_timer.stop()
            self.map_editor._stop_appearance_fade()
            self.map_editor.cleanup_scene_renderer()
            if self._viewport_3d is not None:
                self._viewport_3d._playtest_timer.stop()
                self._viewport_3d.canvas._cleanup_gl()
            self._regenerate_again_after_finish = False
            self._cancel_active_generation()
            self._cancel_compile()
            self._cancel_cubemap_build()
            if self._compile_error_dialog is not None:
                self._compile_error_dialog.close()
                self._compile_error_dialog = None
            if self._appearance_cancel_event is not None:
                self._appearance_cancel_event.set()
            self.imported_geometry_panel.wait_for_analysis_shutdown()
            if self._generation_thread is not None and self._generation_thread.isRunning():
                self._generation_thread.wait()
            if self._compile_thread is not None and self._compile_thread.isRunning():
                self._compile_thread.wait()
            if self._cubemap_thread is not None and self._cubemap_thread.isRunning():
                self._cubemap_thread.wait()
            if self._appearance_thread is not None and self._appearance_thread.isRunning():
                self._appearance_thread.wait()
            event.accept()
        else:
            event.ignore()
