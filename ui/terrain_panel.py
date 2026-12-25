"""Qt widgets for the retained V2 terrain workflow."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import QRect, QSettings, QSize, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QFileDialog,
)

from core import (
    ACTIVE_LANDSCAPE_STYLES,
    BUILTIN_TEXTURE_PRESETS,
    BorderStyle,
    CompoundCommand,
    EXPORT_Z_OFFSET_RANGE_HU,
    LAYOUT_SHAPED_STYLES,
    LEGACY_TERRAIN_STYLES,
    MinimapResult,
    ProjectState,
    SetBorderStyle,
    SetTerrainSettings,
    SetTextures,
    TerrainAnalysisResult,
    TerrainAnalysisSettings,
    TerrainResult,
    TerrainSettings,
    TerrainStyle,
    TerrainVariation,
    TextureSettings,
    WalkabilityMode,
    WallShape,
    archetype_default_texture_preset,
    ensure_valid,
    landscape_profile,
)
from core.analysis.sightlines import SightlineResult
from source.compiler import (
    COMPILE_PROFILE_ORDER,
    COMPILE_PROFILE_SPECS,
    CompileProfile,
    DEFAULT_COMPILE_PROFILE,
    VBSPLaunchResolution,
    parse_compile_profile,
)

from .branding import ui_icon
from .collapsible_drawer import CollapsibleAdvancedSection
from .inspector_filter_bar import InspectorFilterBar, apply_inspector_filter
from .inspector_ui import ProgressButton, inspector_field_label, inspector_section
from .minimap_dock import (
    MINIMAP_VIEWS,
    MINIMAP_VIEW_LAYOUT,
    MINIMAP_VIEW_SLOPE,
    MINIMAP_VIEW_TERRAIN,
    MINIMAP_VIEW_TOPO,
    MINIMAP_VIEW_WALKABLE,
    MinimapPanel,
    MinimapPreviewWidget,
)
from .project_controller import ProjectController
from .procedural_selection_card import ProceduralSelectionCard
from .prop_categories_dialog import PropCategoriesDialog, summarize_prop_spawn_settings
from .studio_controls import studio_hero_card
from .walkability_view import (
    fit_rect,
    grid_point_at,
    walkability_overlay_rgba,
    walkability_summary_line,
)


def _number_box(*, minimum: float, maximum: float, decimals: int = 1) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setSingleStep(1.0)
    return box


class TerrainPreviewWidget(QFrame):
    """North-up grayscale view of the exact retained HeightField.

    The walkability overlay (D-103) is drawn on the same grid.  Its visibility
    is display-only state of this widget; the zone assignment itself lives in
    the Core project state.  A click on a visible overlay emits the grid vertex.
    """

    zone_clicked = Signal(int, int)

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._terrain: TerrainResult | None = None
        self._project_state: ProjectState | None = None
        self._overlay_visible = False
        self._click_enabled = False
        self._overlay_source: object | None = None
        self._overlay_image: QImage | None = None
        self.setMinimumSize(260, 190)
        self.setFrameShape(QFrame.Shape.StyledPanel)

    @property
    def terrain_result(self) -> TerrainResult | None:
        return self._terrain

    @property
    def state_text(self) -> str:
        return "Terrain generated" if self._terrain is not None else "No terrain generated"

    def set_terrain(self, terrain: TerrainResult | None) -> None:
        self._terrain = terrain
        self.update()

    def set_project_state(self, state: ProjectState) -> None:
        """Set the saved map dimensions and border appearance for the preview."""
        self._project_state = state
        self.update()

    @property
    def overlay_visible(self) -> bool:
        return self._overlay_visible

    def set_overlay_visible(self, visible: bool) -> None:
        self._overlay_visible = bool(visible)
        self.update()

    def set_click_enabled(self, enabled: bool) -> None:
        """Clicks are accepted only for a committed, non-stale walkability result."""

        self._click_enabled = bool(enabled)

    def _walkability_overlay(self, terrain: TerrainResult) -> QImage | None:
        if terrain.walkability is None:
            return None
        if self._overlay_source is not terrain:
            rgba = np.ascontiguousarray(walkability_overlay_rgba(terrain.walkability)[::-1])
            rows, columns = rgba.shape[0], rgba.shape[1]
            self._overlay_image = QImage(rgba.data, columns, rows, rgba.strides[0], QImage.Format.Format_RGBA8888).copy()
            self._overlay_source = terrain
        return self._overlay_image

    def _grid_rect(self, terrain: TerrainResult) -> QRect:
        rows, columns = terrain.heightfield.values.shape
        x, y, width, height = fit_rect(self.width(), self.height(), columns, rows)
        return QRect(x, y, width, height)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        terrain = self._terrain
        if (
            terrain is None
            or terrain.walkability is None
            or not self._overlay_visible
            or not self._click_enabled
            or event.button() != Qt.MouseButton.LeftButton
        ):
            super().mousePressEvent(event)
            return
        rows, columns = terrain.heightfield.values.shape
        position = event.position()
        point = grid_point_at(self.width(), self.height(), columns, rows, position.x(), position.y())
        if point is not None:
            self.zone_clicked.emit(point[0], rows - 1 - point[1])

    def _height_image(self, terrain: TerrainResult) -> QImage:
        values = terrain.heightfield.values
        minimum = float(np.min(values))
        maximum = float(np.max(values))
        if maximum == minimum:
            intensity = np.full(values.shape, 128, dtype=np.uint8)
        else:
            intensity = np.rint(np.clip((values - minimum) / (maximum - minimum), 0.0, 1.0) * 255.0).astype(np.uint8)
        # The byte image is a transient display buffer.  The widget retains
        # only the immutable TerrainResult, never a second numeric terrain grid.
        intensity = np.ascontiguousarray(intensity[::-1])
        return QImage(intensity.data, intensity.shape[1], intensity.shape[0], intensity.strides[0], QImage.Format.Format_Grayscale8).copy()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(24, 27, 31))
        if self._terrain is None:
            painter.setPen(QColor(205, 210, 216))
            state = self._project_state
            if state is None:
                painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No terrain generated")
                return
            width = max(2, round(state.map_width_hu))
            height = max(2, round(state.map_height_hu))
            x, y, fitted_width, fitted_height = fit_rect(self.width(), self.height(), width, height)
            target = QRect(x, y, fitted_width, fitted_height)
            painter.drawText(target, Qt.AlignmentFlag.AlignCenter, "No terrain generated")
        else:
            image = self._height_image(self._terrain)
            target = self._grid_rect(self._terrain)
            painter.drawImage(target, image)
            if self._overlay_visible:
                overlay = self._walkability_overlay(self._terrain)
                if overlay is not None:
                    painter.drawImage(target, overlay)
        painter.setPen(QPen(QColor(232, 236, 240), 1))
        painter.drawRect(target.adjusted(0, 0, -1, -1))
        state = self._project_state
        if state is not None:
            border = target.adjusted(2, 2, -3, -3)
            width = max(3, min(9, round(min(target.width(), target.height()) * 0.025)))
            if state.border_style is BorderStyle.FORTIFIED_WALL:
                painter.setPen(QPen(QColor(55, 63, 69), width, Qt.PenStyle.SolidLine))
                painter.drawRect(border)
                inset = max(2, width // 2)
                painter.setPen(QPen(QColor(185, 194, 197), 2, Qt.PenStyle.SolidLine))
                painter.drawRect(border.adjusted(inset, inset, -inset, -inset))
            else:
                painter.setPen(QPen(QColor(116, 89, 65), width, Qt.PenStyle.SolidLine))
                painter.drawRect(border)
                inset = max(2, width // 2)
                painter.setPen(QPen(QColor(228, 177, 109), 1, Qt.PenStyle.DotLine))
                painter.drawRect(border.adjusted(inset, inset, -inset, -inset))


# (TerrainSettings field, label, maximum, decimals, tooltip).  Every field changes the generated
# heights, props or exported materials (tests/test_canyon_shaping.py); 0 switches it off (except spacing >= 256).
LANDSCAPE_FIELDS: tuple[tuple[str, str, float, int, str], ...] = (
    ("cover_density", "All props", 4.0, 1, "Overall amount of trees, bushes and rocks (0 = no props at all, 2 = normal, 4 = dense)."),
    ("tree_amount", "Trees", 2.0, 2, "Trees relative to the overall amount (1 = normal). Woods stand on plateaus, rims and along walls."),
    ("bush_amount", "Bushes", 2.0, 2, "Bushes relative to the overall amount (1 = normal). Vehicles drive through them."),
    ("rock_amount", "Rocks", 4.0, 2, "Rocks at cliff faces and wall feet relative to the overall amount (1 = normal, up to 4 = heavy rock cover)."),
    ("field_tree_amount", "Trees in open field", 1.0, 2, "Single trees and pairs spread over the driving area (0.5 = normal, 0 = none). Routes and pads stay free."),
    ("floor_detail_hu", "Small terrain bumps (HU)", 300.0, 0, "Fine rolling height differences across routes and playable ground (pads stay flat; survives smoothing)."),
    ("floor_relief_hu", "Floor undulation (HU)", 1000.0, 0, "Smooth elevation swells across routes and playable ground (pads stay flat)."),
    ("floor_relief_wavelength_hu", "Undulation spacing (HU)", 8192.0, 0, "Horizontal size of floor undulations (smaller = tighter rolling hills, larger = long gradual rises)."),
    ("wall_roughness_hu", "Rocky walls (HU)", 2000.0, 0, "Ridges and gullies on wall faces and plateaus."),
    ("wall_erosion_hu", "Erosion gullies (HU)", 1000.0, 0, "Depth of drainage channels in walls."),
    ("wall_terrace_hu", "Rock ledge spacing (HU)", 2000.0, 0, "Height between horizontal ledges."),
    ("slope_irregularity_hu", "Irregular wall lines (HU)", 2000.0, 0, "Bends the wall lines; floors never narrow."),
    ("smoothing_sigma_hu", "Smoothing (HU)", 1000.0, 0, "Gaussian smoothing of all heights."),
    ("junction_basin_radius_hu", "Junction basin radius (HU)", 4000.0, 0, "Open flat disc at every junction."),
    ("floor_hills_hu", "Floor mounds (HU)", 600.0, 0, "Mounds on open ground, away from route lines."),
    ("edge_ridge_hu", "Skyline ridge (HU)", 4000.0, 0, "Raises the terrain towards the map edge."),
    ("route_track_width_hu", "Wheel track width (HU)", 1024.0, 0, "Track decals along the routes."),
    ("route_path_width_hu", "Dirt blend path width (HU)", 1024.0, 0, "Earth stripe in the terrain blend instead of decals."),
    ("route_path_jitter_hu", "Ragged path edge (HU)", 400.0, 0, "Irregular edge of the dirt blend path."),
    ("ground_patch_strength", "Ground patches (0-1)", 1.0, 2, "Second texture showing through on flat ground."),
)
_LANDSCAPE_FIELD_MINIMA: dict[str, float] = {"floor_relief_wavelength_hu": 256.0}
# Expert sections: (title, LANDSCAPE_FIELDS names).  "ROUTES" also holds the route width controls.
VEGETATION_FIELDS = ("cover_density", "tree_amount", "bush_amount", "rock_amount", "field_tree_amount")
_ROUTE_FIELDS = ("route_track_width_hu", "route_path_width_hu", "route_path_jitter_hu", "junction_basin_radius_hu")
_GROUND_FIELDS = (
    "floor_detail_hu", "floor_relief_hu", "floor_relief_wavelength_hu", "floor_hills_hu", "smoothing_sigma_hu",
    "ground_patch_strength",
)
_WALL_FIELDS = ("wall_roughness_hu", "wall_erosion_hu", "wall_terrace_hu", "slope_irregularity_hu", "edge_ridge_hu")
# Fields the generator of a landscape never reads: their rows are hidden there (tests/test_landscape_ui.py).
FIELDS_WITHOUT_EFFECT: dict[TerrainStyle, frozenset[str]] = {
    TerrainStyle.COAST: frozenset({"wall_roughness_hu", "slope_irregularity_hu", "edge_ridge_hu"}),
    TerrainStyle.ISLANDS: frozenset({"wall_roughness_hu", "slope_irregularity_hu", "edge_ridge_hu"}),
    TerrainStyle.HIGHLANDS: frozenset({"wall_roughness_hu", "slope_irregularity_hu", "wall_terrace_hu"}),
    TerrainStyle.MESA: frozenset({"wall_roughness_hu", "slope_irregularity_hu"}),
    TerrainStyle.MOUNTAIN_FORTRESS: frozenset({"slope_irregularity_hu"}),
}

WIP_LANDSCAPE_STYLES: frozenset[TerrainStyle] = frozenset({TerrainStyle.MOUNTAIN_FORTRESS})
# Fields that only refine another one: hidden while that one is 0.
_DEPENDENT_FIELDS = {
    "floor_relief_wavelength_hu": "floor_relief_hu",
    "route_path_jitter_hu": "route_path_width_hu",
    "tree_amount": "cover_density",
    "bush_amount": "cover_density",
    "rock_amount": "cover_density",
    "field_tree_amount": "cover_density",
}


class TerrainSettingsPanel(QFrame):
    """Controls mapped one-to-one to existing Core project properties."""

    binding_error = Signal(str)
    vegetation_changed = Signal()
    terrain_edited = Signal()

    def __init__(
        self,
        controller: ProjectController,
        parent: QWidget | None = None,
        *,
        game_dir_provider=None,
        hide_simple_duplicates: bool = False,
    ):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.controller = controller
        self._game_dir_provider = game_dir_provider
        self._hide_simple_duplicates = bool(hide_simple_duplicates)
        self._resource_pad_stored: float | None = 512.0
        self._resource_pad_displayed: float = 512.0
        self.style_combo = QComboBox(self)
        for style in (*ACTIVE_LANDSCAPE_STYLES, TerrainStyle.CUSTOM_HEIGHTMAP):
            if style in WIP_LANDSCAPE_STYLES:
                self.style_combo.addItem("Work in Progress", style)
                idx = self.style_combo.count() - 1
                self.style_combo.setItemData(
                    idx,
                    "Work in Progress — upcoming landscape archetype currently in development.",
                    Qt.ItemDataRole.ToolTipRole,
                )
                model = self.style_combo.model()
                item_getter = getattr(model, "item", None)
                if callable(item_getter):
                    model_item = item_getter(idx)
                    if model_item is not None:
                        model_item.setEnabled(False)
            else:
                self.style_combo.addItem(style.value, style)
        self.border_style_combo = QComboBox(self)
        self.border_style_combo.addItem("Rock edge", BorderStyle.ROCK_EDGE)
        self.border_style_combo.addItem("Fortified wall", BorderStyle.FORTIFIED_WALL)
        self.seed_spin = QSpinBox(self)
        self.seed_spin.setRange(-2147483648, 2147483647)
        self.map_width_spin = _number_box(minimum=0.01, maximum=1_000_000_000.0, decimals=2)
        self.map_height_spin = _number_box(minimum=0.01, maximum=1_000_000_000.0, decimals=2)
        self.terrain_height_spin = _number_box(minimum=0.0, maximum=1_000_000_000.0, decimals=2)
        self.route_width_spin = _number_box(minimum=0.01, maximum=1_000_000_000.0, decimals=2)
        self.route_width_spin.setToolTip("Default corridor width for newly placed Main Routes.")
        self.side_route_width_spin = _number_box(minimum=64.0, maximum=1_000_000_000.0, decimals=2)
        self.side_route_width_spin.setToolTip("Default corridor width for newly placed Side Routes (defaults to half of Main route width).")
        self.default_height_variation_spin = _number_box(minimum=0.0, maximum=256.0, decimals=0)
        self.default_height_variation_spin.setSingleStep(8.0)
        self.default_height_variation_spin.setSuffix(" HU")
        self.default_height_variation_spin.setToolTip(
            "Default local height variation (HU) applied automatically to newly created routes and junctions (0 = flat)."
        )
        self.apply_variation_all_button = QPushButton("Apply to all", self)
        self.apply_variation_all_button.setToolTip(
            "Save this default variation and apply it to every existing route and junction in one undo step."
        )
        self._default_variation_wrap = QWidget(self)
        var_def_row = QHBoxLayout(self._default_variation_wrap)
        var_def_row.setContentsMargins(0, 0, 0, 0)
        var_def_row.setSpacing(6)
        var_def_row.addWidget(self.default_height_variation_spin, 1)
        var_def_row.addWidget(self.apply_variation_all_button, 0)
        self.prop_categories_button = QPushButton("Prop Models… (Biome defaults)", self)
        self.prop_categories_button.setToolTip(
            "Choose which 3D prop models may spawn per category (Cliff Rocks, Large & Small Boulders, "
            "Large & Small Trees, Bushes) with live 3D preview. Non-destructive: terrain and manual props stay intact."
        )
        self.wall_combo = QComboBox(self)
        for value in WallShape:
            self.wall_combo.addItem(value.value, value)
        self.variation_combo = QComboBox(self)
        for value in TerrainVariation:
            self.variation_combo.addItem(value.value, value)
        self.analysis_slope_spin = _number_box(minimum=0.0, maximum=180.0, decimals=2)
        self.resource_pad_spin = _number_box(minimum=340.0, maximum=512.0, decimals=0)
        self.resource_pad_spin.setSingleStep(16.0)
        self.resource_pad_spin.setToolTip(
            "Clearing & flat build pad radius around each resource node (340–512 HU; keeps terrain & props clear for Refineries)."
        )
        self.resource_barracks_pad_spin = _number_box(minimum=0.0, maximum=4096.0, decimals=0)
        self.resource_barracks_pad_spin.setSingleStep(64.0)
        self.resource_barracks_pad_spin.setSpecialValueText("Off")
        self.resource_barracks_pad_spin.setToolTip(
            "Radius (HU) of the flat Barracks build site planned beside each standard resource node (0 = off)."
        )
        self.ramp_slope_spin = _number_box(minimum=0.0, maximum=45.0, decimals=1)
        self.ramp_slope_spin.setSingleStep(1.0)
        self.ramp_slope_spin.setSpecialValueText("Free only")
        self.ramp_slope_spin.setToolTip(
            "Maximum longitudinal grade (°) enforced by automatic terrain ramps along routes (0 = free lanes only)."
        )
        self.minimap_width_spin = QSpinBox(self)
        self.minimap_width_spin.setRange(2, 16384)
        self.minimap_height_spin = QSpinBox(self)
        self.minimap_height_spin.setRange(2, 16384)
        self.export_power_combo = QComboBox(self)
        self.export_power_combo.addItem("Auto (Power 2 / 3)", None)
        self.export_power_combo.addItem("Power 2 (5×5)", 2)
        self.export_power_combo.addItem("Power 3 (9×9)", 3)
        self.export_power_combo.setToolTip(
            "Displacement power for exported playable terrain brushes (Power 4 is unsafe on Empires servers)."
        )
        self.export_tile_width_spin = _number_box(minimum=256.0, maximum=2000.0, decimals=0)
        self.export_tile_width_spin.setSingleStep(128.0)
        self.export_tile_width_spin.setToolTip("Maximum displacement brush width in HU (lightmap-safe up to 2000 HU).")
        self.export_brush_depth_spin = _number_box(minimum=1.0, maximum=4096.0, decimals=0)
        self.export_brush_depth_spin.setSingleStep(1.0)
        self.export_brush_depth_spin.setToolTip("Thickness of exported displacement base brushes in HU (e.g. 1 or 16 HU).")
        z_lo, z_hi = EXPORT_Z_OFFSET_RANGE_HU
        self.export_z_offset_spin = _number_box(minimum=z_lo, maximum=z_hi, decimals=0)
        self.export_z_offset_spin.setSingleStep(128.0)
        self.export_z_offset_spin.setToolTip(
            "Vertical Z shift (HU) applied on VMF export (default +1024 HU) so playable roads never intersect "
            "world origin (0, 0, 0) where Empires spawns stray ammo boxes."
        )
        self.enable_terrain_vis_blockers_check = QCheckBox("Bury toolsnodraw VIS blockers in Terrain VMF", self)
        self.enable_terrain_vis_blockers_check.setToolTip(
            "Also bury tools/toolsnodraw VIS blockers inside hills and canyon walls for raw Terrain VMF export "
            "(Starter VMF export already enables VIS blockers automatically)."
        )
        self.vis_blocker_status_label = QLabel("VIS blockers: generate terrain to inspect coverage.", self)
        self.vis_blocker_status_label.setObjectName("hintLabel")
        self.vis_blocker_status_label.setWordWrap(True)
        self.auto_cubemaps_check = QCheckBox("Auto-place env_cubemaps && HDR fallback", self)
        self.auto_cubemaps_check.setToolTip(
            "Automatically place landmark env_cubemap entities (bases, water, corridors) and pack offline "
            "HDR/LDR fallback cubemaps so compiled maps never show glare or checkerboard reflections."
        )

        self.heightmap_path_edit = QLineEdit(self)
        self.heightmap_path_edit.setReadOnly(True)
        self.heightmap_range_checkbox = QCheckBox("Use explicit HU range", self)
        self.heightmap_min_spin = _number_box(minimum=-1_000_000_000.0, maximum=1_000_000_000.0, decimals=2)
        self.heightmap_max_spin = _number_box(minimum=-1_000_000_000.0, maximum=1_000_000_000.0, decimals=2)
        self.heightmap_blend_spin = _number_box(minimum=0.0, maximum=1.0, decimals=2)
        self.heightmap_blend_spin.setSingleStep(0.1)
        self.heightmap_blend_spin.setValue(1.0)
        self.heightmap_blend_spin.setToolTip(
            "Blend between procedural archetype terrain (0.0) and the imported heightmap (1.0 = full override)."
        )
        self.water_level_checkbox = QCheckBox("Custom water level (HU)", self)
        self.water_level_checkbox.setToolTip("Enable or override the water plane elevation (including in Custom Heightmap mode).")
        self.water_level_spin = _number_box(minimum=-4096.0, maximum=4096.0, decimals=1)
        self.water_level_spin.setSingleStep(16.0)
        self.heightmap_browse_button = QPushButton("Browse…", self)
        self.heightmap_browse_button.clicked.connect(self._choose_heightmap)
        self.heightmap_clear_button = QPushButton("Clear", self)
        self.heightmap_clear_button.clicked.connect(self._clear_heightmap)
        # D-103 walkability switch.  Property: TerrainSettings.walkability_mode
        # (WalkabilityMode.AUTO closes raised zones, OFF keeps the raw heights),
        # changed through SetWalkabilityModeCommand, which clears the terrain
        # result like other generation inputs.  Effect is proven by
        # tests/test_walkability.py (test_mode_off_keeps_previous_terrain and the
        # rim/plateau tests); UI binding by tests/test_walkability_ui.py.
        self.walkability_checkbox = QCheckBox("Close raised zones automatically (plateaus, map edge)", self)
        heightmap_wrap = QWidget(self)
        heightmap_row = QHBoxLayout(heightmap_wrap)
        heightmap_row.setContentsMargins(0, 0, 0, 0)
        heightmap_row.setSpacing(6)
        heightmap_row.addWidget(self.heightmap_path_edit, 1)
        heightmap_row.addWidget(self.heightmap_browse_button)
        heightmap_row.addWidget(self.heightmap_clear_button)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        self.landscape_spins: dict[str, QDoubleSpinBox] = {}
        for name, _label, maximum, decimals, tip in LANDSCAPE_FIELDS:
            spin = _number_box(minimum=_LANDSCAPE_FIELD_MINIMA.get(name, 0.0), maximum=maximum, decimals=decimals)
            spin.setSingleStep(128.0 if name == "floor_relief_wavelength_hu" else (10.0 if decimals == 0 else 0.1))
            spin.setToolTip(tip)
            self.landscape_spins[name] = spin
        field_labels = {name: label for name, label, *_rest in LANDSCAPE_FIELDS}
        self._landscape_rows: list[tuple[str, QFormLayout, QWidget]] = []

        def section(title: str, *, divider: bool = True) -> tuple[QFrame, QFormLayout, QVBoxLayout]:
            frame, outer = inspector_section(self, title, divider=divider)
            form = QFormLayout()
            form.setContentsMargins(0, 0, 0, 0)
            form.setHorizontalSpacing(10)
            form.setVerticalSpacing(6)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            outer.addLayout(form)
            root.addWidget(frame)
            return frame, form, outer

        def row(form: QFormLayout, text: str, widget: QWidget) -> QLabel:
            label = inspector_field_label(self, text, min_width=116)
            label.setToolTip(widget.toolTip())
            form.addRow(label, widget)
            return label

        def landscape_rows(form: QFormLayout, names: tuple[str, ...]) -> None:
            for name in names:
                row(form, field_labels[name], self.landscape_spins[name])
                self._landscape_rows.append((name, form, self.landscape_spins[name]))

        self._vegetation_section, vegetation, _veg_outer = section("VEGETATION & PROPS")
        landscape_rows(vegetation, VEGETATION_FIELDS)
        row(vegetation, "Prop models", self.prop_categories_button)
        if self._hide_simple_duplicates:
            self._vegetation_section.setVisible(False)

        _frame, form, _outer = section("MAP & HEIGHT")
        self._map_form = form
        row(form, "Style", self.style_combo)
        row(form, "Seed", self.seed_spin)
        row(form, "Map width (HU)", self.map_width_spin)
        row(form, "Map height (HU)", self.map_height_spin)
        row(form, "Terrain height (HU)", self.terrain_height_spin)
        row(form, "Map border", self.border_style_combo)
        self.wall_label = row(form, "Wall shape", self.wall_combo)
        self.variation_label = row(form, "Terrain variation", self.variation_combo)
        row(form, "Custom heightmap", heightmap_wrap)
        self.heightmap_blend_label = row(form, "Heightmap blend", self.heightmap_blend_spin)
        form.addRow(self.heightmap_range_checkbox)
        self.heightmap_min_label = row(form, "Lowest elevation (HU)", self.heightmap_min_spin)
        self.heightmap_max_label = row(form, "Highest elevation (HU)", self.heightmap_max_spin)
        form.addRow(self.water_level_checkbox)
        self.water_level_label = row(form, "Water elevation (HU)", self.water_level_spin)
        self._heightmap_wrap = heightmap_wrap

        _frame, form, _outer = section("ROUTES & PADS")
        self._routes_form = form
        row(form, "Main route width (HU)", self.route_width_spin)
        row(form, "Side route width (HU)", self.side_route_width_spin)
        row(form, "Default variation", self._default_variation_wrap)
        row(form, "Max. ramp slope (°)", self.ramp_slope_spin)
        row(form, "Resource pad (HU)", self.resource_pad_spin)
        row(form, "Barracks pad (HU)", self.resource_barracks_pad_spin)
        landscape_rows(form, _ROUTE_FIELDS)

        self.ground_group, form, _outer = section("GROUND")
        self._ground_form = form
        landscape_rows(form, _GROUND_FIELDS)
        self.wall_group, form, _outer = section("WALLS & MAP EDGE")
        landscape_rows(form, _WALL_FIELDS)

        if self._hide_simple_duplicates:
            self._map_form.setRowVisible(self.terrain_height_spin, False)
            self._map_form.setRowVisible(self.border_style_combo, False)
            self._routes_form.setRowVisible(self._default_variation_wrap, False)
            self._routes_form.setRowVisible(self.resource_pad_spin, False)

        _frame, form, _outer = section("CHECKS & MINIMAP EXPORT")
        form.addRow(self.walkability_checkbox)
        row(form, "Slope threshold (°)", self.analysis_slope_spin)
        row(form, "Minimap width (px)", self.minimap_width_spin)
        row(form, "Minimap height (px)", self.minimap_height_spin)

        _frame, form, _outer = section("EXPORT GEOMETRY")
        row(form, "Displacement power", self.export_power_combo)
        row(form, "Max tile size (HU)", self.export_tile_width_spin)
        row(form, "Brush thickness (HU)", self.export_brush_depth_spin)
        row(form, "Export Z offset (HU)", self.export_z_offset_spin)
        form.addRow(self.enable_terrain_vis_blockers_check)
        form.addRow(self.vis_blocker_status_label)
        form.addRow(self.auto_cubemaps_check)

        self._connect_controls()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))

    def _connect_controls(self) -> None:
        self.style_combo.currentIndexChanged.connect(self._commit_terrain_settings)
        self.border_style_combo.currentIndexChanged.connect(self._commit_border_style)
        self.wall_combo.currentIndexChanged.connect(self._commit_terrain_settings)
        self.variation_combo.currentIndexChanged.connect(self._commit_terrain_settings)
        self.seed_spin.editingFinished.connect(self._commit_seed)
        self.map_width_spin.editingFinished.connect(self._commit_dimensions)
        self.map_height_spin.editingFinished.connect(self._commit_dimensions)
        self.terrain_height_spin.editingFinished.connect(self._commit_terrain_settings)
        self.route_width_spin.editingFinished.connect(self._commit_terrain_settings)
        self.side_route_width_spin.editingFinished.connect(self._commit_terrain_settings)
        self.heightmap_range_checkbox.toggled.connect(self._commit_terrain_settings)
        self.heightmap_min_spin.editingFinished.connect(self._commit_terrain_settings)
        self.heightmap_max_spin.editingFinished.connect(self._commit_terrain_settings)
        self.heightmap_blend_spin.editingFinished.connect(self._commit_terrain_settings)
        self.water_level_checkbox.toggled.connect(self._commit_terrain_settings)
        self.water_level_spin.editingFinished.connect(self._commit_terrain_settings)
        self.analysis_slope_spin.editingFinished.connect(self._commit_analysis_settings)
        self.resource_pad_spin.editingFinished.connect(self._commit_terrain_settings)
        self.resource_barracks_pad_spin.editingFinished.connect(self._commit_terrain_settings)
        self.default_height_variation_spin.editingFinished.connect(self._commit_default_height_variation)
        self.apply_variation_all_button.clicked.connect(self._apply_default_variation_to_all)
        self.prop_categories_button.clicked.connect(self.open_prop_categories_dialog)
        self.ramp_slope_spin.editingFinished.connect(self._commit_terrain_settings)
        self.minimap_width_spin.editingFinished.connect(self._commit_minimap_settings)
        self.minimap_height_spin.editingFinished.connect(self._commit_minimap_settings)
        self.export_power_combo.currentIndexChanged.connect(self._commit_export_geometry)
        self.export_tile_width_spin.editingFinished.connect(self._commit_export_geometry)
        self.export_brush_depth_spin.editingFinished.connect(self._commit_export_geometry)
        self.export_z_offset_spin.editingFinished.connect(self._commit_export_geometry)
        self.enable_terrain_vis_blockers_check.toggled.connect(self._commit_export_geometry)
        self.auto_cubemaps_check.toggled.connect(self._commit_auto_cubemaps)
        self.walkability_checkbox.toggled.connect(self._commit_walkability_mode)
        for spin in self.landscape_spins.values():
            spin.editingFinished.connect(self._commit_terrain_settings)

    @staticmethod
    def _enum_from_combo(combo: QComboBox, enum_type: type, label: str):
        """Read one exact Core Enum from Qt item data.

        Core Enum values intentionally do not inherit from ``str``.  PySide6
        otherwise converts string-like Enum members to display strings while
        storing QVariant data, which is precisely the UI/Core boundary this
        adapter protects.
        """

        value = combo.currentData()
        if type(value) is not enum_type:
            raise ValueError(f"Terrain settings could not be applied: invalid {label} selection.")
        return value

    @staticmethod
    def _state_combo_index(combo: QComboBox, value: object, enum_type: type, label: str) -> int:
        if type(value) is not enum_type:
            raise ValueError(f"Terrain settings could not be displayed: invalid {label} state.")
        index = combo.findData(value)
        if index < 0:
            raise ValueError(f"Terrain settings could not be displayed: unsupported {label} state.")
        return index

    def _report_binding_error(self, message: str) -> None:
        self.binding_error.emit(message)

    def _clear_combo_selections(self) -> None:
        for combo in (self.style_combo, self.wall_combo, self.variation_combo, self.border_style_combo):
            combo.blockSignals(True)
            combo.setCurrentIndex(-1)
            combo.blockSignals(False)

    def set_state(self, state: ProjectState, *, report_error: bool = True) -> bool:
        try:
            settings = state.terrain_settings
            if (
                type(settings.style) is TerrainStyle
                and settings.style in LEGACY_TERRAIN_STYLES
                and self.style_combo.findData(settings.style) < 0
            ):
                self.style_combo.blockSignals(True)
                self.style_combo.addItem(f"{settings.style.value} (legacy)", settings.style)
                self.style_combo.blockSignals(False)
            combo_indices = (
                (
                    self.style_combo,
                    self._state_combo_index(self.style_combo, settings.style, TerrainStyle, "terrain style"),
                ),
                (
                    self.wall_combo,
                    self._state_combo_index(self.wall_combo, settings.wall_shape, WallShape, "wall shape"),
                ),
                (
                    self.variation_combo,
                    self._state_combo_index(self.variation_combo, settings.variation, TerrainVariation, "terrain variation"),
                ),
                (
                    self.border_style_combo,
                    self._state_combo_index(self.border_style_combo, state.border_style, BorderStyle, "map border"),
                ),
            )
        except (AttributeError, TypeError, ValueError) as error:
            self._clear_combo_selections()
            if report_error:
                self._report_binding_error(str(error))
            return False
        for combo, index in combo_indices:
            combo.blockSignals(True)
            combo.setCurrentIndex(index)
            combo.blockSignals(False)
        self._resource_pad_stored = settings.resource_pad_radius_hu
        displayed_res_pad = (
            min(512.0, max(340.0, float(settings.resource_pad_radius_hu)))
            if settings.resource_pad_radius_hu is not None
            else 512.0
        )
        self._resource_pad_displayed = displayed_res_pad
        for widget, value in (
            (self.seed_spin, state.seed),
            (self.map_width_spin, state.map_width_hu),
            (self.map_height_spin, state.map_height_hu),
            (self.terrain_height_spin, settings.terrain_height_hu),
            (self.route_width_spin, settings.default_route_width_hu),
            (self.side_route_width_spin, settings.effective_side_route_width_hu),
            (self.default_height_variation_spin, float(state.default_height_variation_hu)),
            (self.resource_pad_spin, displayed_res_pad),
            (self.resource_barracks_pad_spin, float(settings.resource_barracks_pad_radius_hu or 0.0)),
            (self.ramp_slope_spin, float(settings.route_ramp_max_slope_deg or 0.0)),
            (self.analysis_slope_spin, state.terrain_analysis_settings.max_slope_degrees or 0.0),
            (self.minimap_width_spin, state.minimap_width_px),
            (self.minimap_height_spin, state.minimap_height_px),
        ):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        spawn_options = self.controller.spawn_model_options_for_state(state)
        self.prop_categories_button.setText(
            f"Prop Models… ({summarize_prop_spawn_settings(state.allowed_spawn_models, state.prop_category_models, spawn_options)})"
        )
        self.heightmap_path_edit.setText(settings.heightmap_path or "")
        self.heightmap_range_checkbox.blockSignals(True)
        self.heightmap_range_checkbox.setChecked(
            settings.heightmap_min_hu is not None
            and settings.heightmap_max_hu is not None
        )
        self.heightmap_range_checkbox.blockSignals(False)
        self.water_level_checkbox.blockSignals(True)
        self.water_level_checkbox.setChecked(settings.water_level_hu is not None)
        self.water_level_checkbox.blockSignals(False)
        for widget, value in (
            (self.heightmap_min_spin, settings.heightmap_min_hu if settings.heightmap_min_hu is not None else 0.0),
            (self.heightmap_max_spin, settings.heightmap_max_hu if settings.heightmap_max_hu is not None else 1024.0),
            (self.heightmap_blend_spin, float(settings.heightmap_blend)),
            (self.water_level_spin, float(settings.water_level_hu) if settings.water_level_hu is not None else 0.0),
        ):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        for name, spin in self.landscape_spins.items():
            spin.blockSignals(True)
            spin.setValue(getattr(settings, name))
            spin.blockSignals(False)
        self.walkability_checkbox.blockSignals(True)
        self.walkability_checkbox.setChecked(settings.walkability_mode is WalkabilityMode.AUTO)
        self.walkability_checkbox.blockSignals(False)
        self.export_power_combo.blockSignals(True)
        p_idx = self.export_power_combo.findData(state.export_disp_power)
        self.export_power_combo.setCurrentIndex(p_idx if p_idx >= 0 else 0)
        self.export_power_combo.blockSignals(False)
        for widget, value in (
            (self.export_tile_width_spin, float(state.export_tile_width_hu)),
            (self.export_brush_depth_spin, float(state.export_brush_depth_hu)),
            (self.export_z_offset_spin, float(state.export_z_offset_hu)),
        ):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        self.enable_terrain_vis_blockers_check.blockSignals(True)
        self.enable_terrain_vis_blockers_check.setChecked(bool(state.enable_terrain_vis_blockers))
        self.enable_terrain_vis_blockers_check.blockSignals(False)
        self.auto_cubemaps_check.blockSignals(True)
        self.auto_cubemaps_check.setChecked(bool(state.auto_cubemaps_enabled))
        self.auto_cubemaps_check.blockSignals(False)
        self._update_heightmap_controls(settings.style)
        return True

    def set_vis_blocker_status(self, text: str) -> None:
        self.vis_blocker_status_label.setText(text)

    def set_busy(self, busy: bool) -> None:
        self.setEnabled(not busy)

    def _settings_from_controls(self) -> TerrainSettings:
        current = self.controller.draft_state.terrain_settings
        style = self._enum_from_combo(self.style_combo, TerrainStyle, "terrain style")
        hm_path = self.heightmap_path_edit.text() or None
        hm_active = style is TerrainStyle.CUSTOM_HEIGHTMAP or hm_path is not None
        use_explicit_range = hm_active and self.heightmap_range_checkbox.isChecked()
        if use_explicit_range:
            hm_min: float | None = self.heightmap_min_spin.value()
            hm_max: float | None = self.heightmap_max_spin.value()
        elif style is TerrainStyle.CUSTOM_HEIGHTMAP and hm_path is not None:
            hm_min = 0.0
            hm_max = self.terrain_height_spin.value()
        else:
            hm_min = None
            hm_max = None
        water_level = self.water_level_spin.value() if self.water_level_checkbox.isChecked() else None
        side_spin_val = self.side_route_width_spin.value()
        if abs(side_spin_val - current.effective_side_route_width_hu) < 1e-3:
            side_route_width_hu = current.side_route_width_hu
        else:
            side_route_width_hu = side_spin_val
        res_pad_val = self.resource_pad_spin.value()
        if abs(res_pad_val - self._resource_pad_displayed) < 1e-3:
            resource_pad_radius_hu = self._resource_pad_stored
        else:
            resource_pad_radius_hu = res_pad_val
        bks_spin_val = self.resource_barracks_pad_spin.value()
        if bks_spin_val <= 0.0:
            resource_barracks_pad_radius_hu = None
        elif current.resource_barracks_pad_radius_hu is not None and abs(bks_spin_val - current.resource_barracks_pad_radius_hu) < 1.0:
            resource_barracks_pad_radius_hu = current.resource_barracks_pad_radius_hu
        else:
            resource_barracks_pad_radius_hu = bks_spin_val
        ramp_spin_val = self.ramp_slope_spin.value()
        if ramp_spin_val <= 0.0:
            route_ramp_max_slope_deg = None
        elif current.route_ramp_max_slope_deg is not None and abs(ramp_spin_val - current.route_ramp_max_slope_deg) < 0.05:
            route_ramp_max_slope_deg = current.route_ramp_max_slope_deg
        else:
            route_ramp_max_slope_deg = ramp_spin_val
        return replace(
            current,
            style=style,
            terrain_height_hu=self.terrain_height_spin.value(),
            wall_shape=self._enum_from_combo(self.wall_combo, WallShape, "wall shape"),
            variation=self._enum_from_combo(self.variation_combo, TerrainVariation, "terrain variation"),
            default_route_width_hu=self.route_width_spin.value(),
            side_route_width_hu=side_route_width_hu,
            resource_pad_radius_hu=resource_pad_radius_hu,
            resource_barracks_pad_radius_hu=resource_barracks_pad_radius_hu,
            route_ramp_max_slope_deg=route_ramp_max_slope_deg,
            heightmap_path=hm_path,
            heightmap_min_hu=hm_min,
            heightmap_max_hu=hm_max,
            heightmap_blend=self.heightmap_blend_spin.value(),
            water_level_hu=water_level,
            # A spin box rounds to its decimals; keep the stored value unless the user changed it.
            **{
                name: getattr(current, name)
                if abs(spin.value() - getattr(current, name)) < 10.0 ** -spin.decimals() else spin.value()
                for name, spin in self.landscape_spins.items()
            },
        )

    def _restore_controls_after_error(self, state: ProjectState) -> None:
        """Restore the exact prior state after rejecting a malformed payload."""

        settings = state.terrain_settings
        for combo, value, enum_type in (
            (self.style_combo, settings.style, TerrainStyle),
            (self.wall_combo, settings.wall_shape, WallShape),
            (self.variation_combo, settings.variation, TerrainVariation),
        ):
            if type(value) is not enum_type or combo.findData(value) >= 0:
                continue
            # This is recovery after an explicit error, not a default choice:
            # restore the item slot that was populated from this Enum type.
            ordered = (*ACTIVE_LANDSCAPE_STYLES, TerrainStyle.CUSTOM_HEIGHTMAP) if enum_type is TerrainStyle else tuple(enum_type)
            if value in ordered:
                combo.setItemData(ordered.index(value), value)
            else:
                combo.addItem(f"{value.value} (legacy)", value)
        self.set_state(state, report_error=False)

    def terrain_state_from_controls(
        self,
        *,
        extra_terrain_settings: dict[str, object] | None = None,
    ) -> ProjectState:
        """Build one fully typed, validated snapshot from every visible control."""

        current = self.controller.draft_state
        settings = self._settings_from_controls()
        if extra_terrain_settings:
            settings = replace(settings, **extra_terrain_settings)
        candidate = replace(
            current,
            seed=self.seed_spin.value(),
            map_width_hu=self.map_width_spin.value(),
            map_height_hu=self.map_height_spin.value(),
            terrain_settings=settings,
            terrain_analysis_settings=replace(
                current.terrain_analysis_settings,
                max_slope_degrees=self.analysis_slope_spin.value(),
            ),
            minimap_width_px=self.minimap_width_spin.value(),
            minimap_height_px=self.minimap_height_spin.value(),
            export_disp_power=self.export_power_combo.currentData(),
            export_tile_width_hu=self.export_tile_width_spin.value(),
            export_brush_depth_hu=self.export_brush_depth_spin.value(),
            export_z_offset_hu=self.export_z_offset_spin.value(),
            enable_terrain_vis_blockers=self.enable_terrain_vis_blockers_check.isChecked(),
            auto_cubemaps_enabled=self.auto_cubemaps_check.isChecked(),
            terrain_result=None,
        )
        return ensure_valid(candidate)

    def apply_controls_to_draft(
        self,
        *,
        extra_terrain_settings: dict[str, object] | None = None,
    ) -> bool:
        """Apply one complete control snapshot through the existing controller."""

        try:
            target = self.terrain_state_from_controls(extra_terrain_settings=extra_terrain_settings)
            current = self.controller.draft_state
            if target.seed != current.seed:
                self.controller.set_seed(target.seed)
                terrain_mutated = True
            else:
                terrain_mutated = False
            current = self.controller.draft_state
            if (target.map_width_hu, target.map_height_hu) != (current.map_width_hu, current.map_height_hu):
                self.controller.set_map_dimensions(target.map_width_hu, target.map_height_hu)
                terrain_mutated = True
            current = self.controller.draft_state
            if target.terrain_settings != current.terrain_settings:
                terrain_mutated = True
                changed = {
                    name for name in VEGETATION_FIELDS
                    if getattr(target.terrain_settings, name) != getattr(current.terrain_settings, name)
                }
                only_vegetation = target.terrain_settings == replace(
                    current.terrain_settings, **{name: getattr(target.terrain_settings, name) for name in changed}
                )
                style_changed = target.terrain_settings.style != current.terrain_settings.style
                synced_tex = None
                apply_tex_sync = False
                if style_changed:
                    builtin_keys = {p.key for p in BUILTIN_TEXTURE_PRESETS}
                    cur_tex = current.textures
                    is_auto_or_builtin = (
                        cur_tex is None
                        or not cur_tex.has_surface_overrides()
                        or (cur_tex.preset_key is not None and cur_tex.preset_key in builtin_keys)
                    )
                    if is_auto_or_builtin:
                        preset = archetype_default_texture_preset(target.terrain_settings.style)
                        if preset is not None and (cur_tex is not None or target.terrain_settings.style is not TerrainStyle.CANYON):
                            synced_tex = (
                                None
                                if target.terrain_settings.style is TerrainStyle.CANYON and cur_tex is None
                                else TextureSettings(
                                    slots=preset.slots,
                                    look=preset.look,
                                    atmosphere=preset.atmosphere,
                                    preset_key=preset.key,
                                    paint_strokes=cur_tex.paint_strokes if cur_tex is not None else (),
                                )
                            )
                            apply_tex_sync = synced_tex != cur_tex
                if apply_tex_sync:
                    self.controller.execute(
                        CompoundCommand((SetTerrainSettings(target.terrain_settings), SetTextures(synced_tex)))
                    )
                else:
                    self.controller.set_terrain_settings(target.terrain_settings)
                if only_vegetation:
                    self.vegetation_changed.emit()
            current = self.controller.draft_state
            if target.terrain_analysis_settings != current.terrain_analysis_settings:
                self.controller.set_terrain_analysis_settings(target.terrain_analysis_settings)
            current = self.controller.draft_state
            if (target.minimap_width_px, target.minimap_height_px) != (
                current.minimap_width_px,
                current.minimap_height_px,
            ):
                self.controller.set_minimap_settings(target.minimap_width_px, target.minimap_height_px)
            current = self.controller.draft_state
            if (
                target.export_disp_power,
                target.export_tile_width_hu,
                target.export_brush_depth_hu,
                target.export_z_offset_hu,
                target.enable_terrain_vis_blockers,
            ) != (
                current.export_disp_power,
                current.export_tile_width_hu,
                current.export_brush_depth_hu,
                current.export_z_offset_hu,
                current.enable_terrain_vis_blockers,
            ):
                self.controller.set_export_geometry_settings(
                    target.export_disp_power,
                    target.export_tile_width_hu,
                    target.export_brush_depth_hu,
                    export_z_offset_hu=target.export_z_offset_hu,
                    enable_terrain_vis_blockers=target.enable_terrain_vis_blockers,
                )
            current = self.controller.draft_state
            if target.auto_cubemaps_enabled != current.auto_cubemaps_enabled:
                self.controller.set_auto_cubemaps(target.auto_cubemaps_enabled)
            self._update_heightmap_controls(target.terrain_settings.style)
            if terrain_mutated:
                self.terrain_edited.emit()
            return True
        except (AttributeError, TypeError, ValueError) as error:
            self._restore_controls_after_error(self.controller.draft_state)
            self._report_binding_error(str(error))
            return False

    def _update_heightmap_controls(self, style: TerrainStyle | None = None) -> None:
        style = self.style_combo.currentData() if style is None else style
        custom = type(style) is TerrainStyle and style is TerrainStyle.CUSTOM_HEIGHTMAP
        archetype_hm = type(style) is TerrainStyle and style in ACTIVE_LANDSCAPE_STYLES
        has_path = bool(self.heightmap_path_edit.text().strip())
        show_hm_row = custom or archetype_hm
        show_range_cb = custom or (archetype_hm and has_path)
        enabled = show_range_cb and self.heightmap_range_checkbox.isChecked()
        show_blend = archetype_hm and has_path
        water_enabled = self.water_level_checkbox.isChecked()
        self.heightmap_browse_button.setEnabled(show_hm_row)
        self.heightmap_clear_button.setEnabled(show_hm_row and has_path)
        self.heightmap_range_checkbox.setEnabled(show_range_cb)
        self.heightmap_blend_spin.setEnabled(show_blend)
        self.water_level_spin.setEnabled(water_enabled)
        for widget, visible in (
            (self._heightmap_wrap, show_hm_row),
            (self.heightmap_blend_spin, show_blend),
            (self.heightmap_range_checkbox, show_range_cb),
            (self.heightmap_min_spin, enabled),
            (self.heightmap_max_spin, enabled),
            (self.water_level_spin, water_enabled),
        ):
            self._map_form.setRowVisible(widget, visible)
        self.heightmap_min_spin.setEnabled(enabled)
        self.heightmap_max_spin.setEnabled(enabled)
        # Controls only enabled where they change the result (V2_SPEC 4.2: wall shape is
        # Canyon-only, variation is Hills/Canyon-only; AGENTS 5.2 "no control without effect").
        known = type(style) is TerrainStyle
        wall_active = known and style is TerrainStyle.CANYON
        variation_active = known and style in (TerrainStyle.CANYON, TerrainStyle.HILLS)
        shaped = known and style in LAYOUT_SHAPED_STYLES
        unused = FIELDS_WITHOUT_EFFECT.get(style, frozenset()) if known else frozenset()
        for name, form, spin in self._landscape_rows:
            parent = _DEPENDENT_FIELDS.get(name)
            spin.setEnabled(shaped)
            hide_dup = self._hide_simple_duplicates and name in (*VEGETATION_FIELDS, "floor_detail_hu")
            form.setRowVisible(
                spin,
                (not hide_dup)
                and shaped
                and name not in unused
                and (parent is None or self.landscape_spins[parent].value() > 0.0),
            )
        self.ground_group.setVisible(shaped)
        self.wall_group.setVisible(shaped)
        self._map_form.setRowVisible(self.wall_combo, wall_active)
        self._map_form.setRowVisible(self.variation_combo, variation_active)
        for widget in (self.wall_label, self.wall_combo):
            widget.setEnabled(wall_active)
        for widget in (self.variation_label, self.variation_combo):
            widget.setEnabled(variation_active)

    def _commit_terrain_settings(self) -> None:
        self.apply_controls_to_draft()

    def _commit_border_style(self) -> None:
        try:
            style = self._enum_from_combo(self.border_style_combo, BorderStyle, "map border")
            self.controller.execute(SetBorderStyle(style))
        except (AttributeError, TypeError, ValueError) as error:
            self._restore_controls_after_error(self.controller.draft_state)
            self._report_binding_error(str(error))

    def _commit_seed(self) -> None:
        self.apply_controls_to_draft()

    def _commit_dimensions(self) -> None:
        self.apply_controls_to_draft()

    def _commit_analysis_settings(self) -> None:
        self.apply_controls_to_draft()

    def _commit_minimap_settings(self) -> None:
        self.apply_controls_to_draft()

    def _commit_export_geometry(self) -> None:
        self.apply_controls_to_draft()

    def _commit_auto_cubemaps(self, _checked: bool = False) -> None:
        self.apply_controls_to_draft()

    def _commit_walkability_mode(self, checked: bool) -> None:
        mode = WalkabilityMode.AUTO if checked else WalkabilityMode.OFF
        try:
            self.controller.set_walkability_mode(mode)
        except (AttributeError, TypeError, ValueError) as error:
            self._restore_controls_after_error(self.controller.draft_state)
            self._report_binding_error(str(error))

    def _commit_default_height_variation(self) -> None:
        try:
            val = float(self.default_height_variation_spin.value())
            self.controller.set_default_height_variation(val)
        except (AttributeError, TypeError, ValueError) as error:
            self._restore_controls_after_error(self.controller.draft_state)
            self._report_binding_error(str(error))

    def _apply_default_variation_to_all(self) -> None:
        try:
            val = float(self.default_height_variation_spin.value())
            self.controller.apply_height_variation_to_all(val)
        except (AttributeError, TypeError, ValueError) as error:
            self._restore_controls_after_error(self.controller.draft_state)
            self._report_binding_error(str(error))

    def set_game_dir_provider(self, provider) -> None:
        self._game_dir_provider = provider

    def commit_allowed_spawn_models(self, models, *, clear_category_models: bool = False) -> bool:
        """Persist per-map allowed generator prop models without invalidating terrain or manual props."""

        state = self.controller.draft_state
        if models == state.allowed_spawn_models and not (clear_category_models and not state.prop_category_models.is_empty()):
            return False
        try:
            self.controller.set_allowed_spawn_models(models, clear_category_models=clear_category_models)
            return True
        except (AttributeError, TypeError, ValueError) as error:
            self._report_binding_error(str(error))
            return False

    def open_prop_categories_dialog(self) -> bool:
        """Open the unified 6-category 3D Prop Models dialog and commit via controller."""

        state = self.controller.draft_state
        ecology = str(landscape_profile(state.terrain_settings.style).ecology)
        game_dir = self._game_dir_provider() if callable(self._game_dir_provider) else None
        dialog = PropCategoriesDialog(
            state.prop_category_models,
            allowed_models=state.allowed_spawn_models,
            ecology=ecology,
            game_dir=game_dir,
            parent=self,
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        updated = dialog.result_allowed_models()
        clear_legacy = not state.prop_category_models.is_empty()
        return self.commit_allowed_spawn_models(updated, clear_category_models=clear_legacy)

    def _choose_heightmap(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose heightmap", "", "Images (*.png *.jpg *.jpeg *.bmp);;All files (*)")
        if not path:
            return
        try:
            self.heightmap_path_edit.setText(path)
            self.apply_controls_to_draft()
        except (ValueError, TypeError) as error:
            self._report_binding_error(str(error))

    def _clear_heightmap(self) -> None:
        if not self.heightmap_path_edit.text():
            return
        try:
            self.heightmap_path_edit.clear()
            self.apply_controls_to_draft()
        except (ValueError, TypeError) as error:
            self._report_binding_error(str(error))


def sightline_summary_lines(result: SightlineResult | None, error: str | None = None) -> list[str]:
    """Read-only lines for the sightline measurements (D-128); terrain is the only occluder."""

    if error:
        return [f"Sightline analysis failed: {error}"]
    if result is None:
        return []
    settings = result.settings
    lines = [
        f"Sightlines (terrain only, eye {settings.eye_height_hu:.0f} HU / target {settings.target_height_hu:.0f} HU, hypothesis):"
    ]
    if result.bases_see_each_other is not None:
        lines.append(f"  Bases see each other: {'yes' if result.bases_see_each_other else 'no'}")
    lines.append(f"  Longest clear sightline: {result.max_clear_distance_hu:.0f} HU")
    if result.route_mean_visible_area_fraction is not None:
        lines.append(f"  Map seen from routes (mean): {result.route_mean_visible_area_fraction * 100.0:.1f}%")
    for line in result.longest_sightlines[:3]:
        lines.append(
            f"  {line.clear_distance_hu:.0f} HU from {line.observer_id} at {line.direction_degrees:.0f}°"
        )
    return lines


class TerrainAnalysisPanel(QFrame):
    """Separate read-only presentation of actual TerrainAnalysisResult fields."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        sec, sec_layout = inspector_section(self, "TERRAIN ANALYSIS", divider=False)
        self._text = QLabel(sec)
        self._text.setWordWrap(True)
        self._text.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        sec_layout.addWidget(self._text, 0)
        sec_layout.addStretch(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(sec, 1)

    @property
    def text(self) -> str:
        return self._text.text()

    def set_result(
        self,
        terrain: TerrainResult | None,
        result: TerrainAnalysisResult | None,
        error: str | None = None,
        *,
        sightlines: SightlineResult | None = None,
        sightlines_error: str | None = None,
    ) -> None:
        if terrain is None:
            self._text.setText("No terrain generated. Generate terrain to inspect measurements.")
            return
        if error:
            self._text.setText(f"Terrain analysis failed:\n{error}")
            return
        if result is None:
            self._text.setText("Analysis has not completed.")
            return
        relief = result.relief
        slope = result.slope_statistics
        lines = [
            "Analysis succeeded (measurements of the retained HeightField).",
            f"Elevation: {relief.min_height_hu:.2f}–{relief.max_height_hu:.2f} HU; relief {relief.elevation_range_hu:.2f} HU; mean {relief.mean_height_hu:.2f} HU",
            f"Slope: mean {slope.mean_slope_degrees:.2f}°; maximum {slope.max_slope_degrees:.2f}°",
        ]
        if result.traversability is not None:
            traversal = result.traversability
            lines.append(
                f"Geometric slope profile ≤ {traversal.max_slope_degrees:.2f}°: {traversal.passable_area_fraction * 100.0:.2f}% passable area; {traversal.component_count} component(s)"
            )
        if result.flat_candidate_area is not None:
            lines.append(f"Flat candidate area: {result.flat_candidate_area.area_hu2:.2f} HU² in {result.flat_candidate_area.component_count} component(s)")
        if result.terrain_connectivity is not None:
            connected = result.terrain_connectivity.connected_under_slope_threshold
            lines.append(f"BE/NF terrain connectivity under profile: {'connected' if connected else 'not connected' if connected is False else 'unavailable'}")
            unreachable = sorted(
                set(result.terrain_connectivity.unreachable_from_be) | set(result.terrain_connectivity.unreachable_from_nf)
            )
            if unreachable:
                lines.append(f"WARNING resources not reachable over terrain under profile: {', '.join(unreachable)}")
        if terrain.walkability is not None:
            lines.append(walkability_summary_line(terrain.walkability))
        if result.routes:
            lines.append("Route measurements:")
            lines.extend(
                f"  {route.route_id}: {route.route_length_hu:.1f} HU, max centerline slope {route.max_centerline_slope_degrees:.2f}°"
                for route in result.routes
            )
        lines.extend(sightline_summary_lines(sightlines, sightlines_error))
        self._text.setText("\n".join(lines))


class TerrainWorkflowPanel(QFrame):
    """Single visible Terrain tab containing settings, previews, and actions."""

    generate_requested = Signal()
    export_minimap_requested = Signal()
    export_vmf_requested = Signal()
    export_starter_vmf_requested = Signal()
    compile_requested = Signal()
    compile_starter_requested = Signal()
    cancel_compile_requested = Signal()
    launch_empires_requested = Signal()
    launch_options_requested = Signal()
    build_cubemaps_requested = Signal()
    compile_profile_changed = Signal(str)
    terrain_settings_edited = Signal()
    # Grid vertex (x, y) clicked on the visible walkability overlay (D-103).
    walkability_zone_clicked = Signal(int, int)

    def __init__(
        self,
        controller: ProjectController,
        parent: QWidget | None = None,
        *,
        minimap_panel: MinimapPanel | None = None,
        game_dir_provider=None,
        settings: QSettings | None = None,
        embed_preview: bool = False,
        embed_build_controls: bool = True,
    ):
        super().__init__(parent)
        self.controller = controller
        self._embed_preview = bool(embed_preview)
        self._embed_build_controls = bool(embed_build_controls)
        self._auto_update_enabled = True
        self._filter_baseline: dict[int, bool] = {}
        self.settings_panel = TerrainSettingsPanel(
            controller,
            self,
            game_dir_provider=game_dir_provider,
            hide_simple_duplicates=True,
        )
        self.preview_widget = TerrainPreviewWidget(self)
        # Display-only toggle: which overlay the preview draws and accepts clicks on.
        self.walkability_overlay_checkbox = QCheckBox("Show walkability zones", self)
        self.walkability_overlay_checkbox.toggled.connect(self.preview_widget.set_overlay_visible)
        self.preview_widget.zone_clicked.connect(self.walkability_zone_clicked)
        self._minimap_embedded = minimap_panel is None
        self._minimap_panel = (
            minimap_panel
            if minimap_panel is not None
            else MinimapPanel(self, pinned=False, collapsible=False, floatable=False)
        )
        self.minimap_group = self._minimap_panel
        self.minimap_widget = self._minimap_panel.minimap_widget
        self.minimap_hint_label = self._minimap_panel.minimap_hint_label
        self.minimap_view_buttons: dict[str, QToolButton] = self._minimap_panel.minimap_view_buttons
        self.minimap_overlay_button = self._minimap_panel.minimap_overlay_button
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.generate_button = ProgressButton(" Generate Terrain", self)
        self.generate_button.setIcon(ui_icon("generate", 14, "#0f141c"))
        self.generate_button.setIconSize(QSize(14, 14))
        self.generate_button.setObjectName("primaryButton")
        self.export_minimap_button = QPushButton("Export Minimap…", self)
        self.export_vmf_button = QPushButton("Export Terrain VMF…", self)
        self.export_starter_vmf_button = QPushButton("Export map for Empires…", self)
        self.compile_button = ProgressButton("Compile Terrain VMF…", self)
        self.compile_starter_button = ProgressButton("Compile && light map…", self)
        self.compile_starter_button.setObjectName("primaryButton")
        self.cancel_compile_button = QPushButton("Cancel Compile", self)
        self.cancel_compile_button.setObjectName("dangerButton")
        self.cancel_compile_button.setToolTip("Stop the running VBSP / VVIS / VRAD compile process.")
        self.cancel_compile_button.setVisible(False)
        self.compile_profile_label = QLabel("Compile profile", self)
        self.compile_profile_label.setObjectName("hintLabel")
        self.compile_profile_combo = QComboBox(self)
        for prof in COMPILE_PROFILE_ORDER:
            spec = COMPILE_PROFILE_SPECS[prof]
            self.compile_profile_combo.addItem(spec.short_label, prof.value)
            idx = self.compile_profile_combo.count() - 1
            self.compile_profile_combo.setItemData(idx, spec.description, Qt.ItemDataRole.ToolTipRole)
        self.compile_profile_combo.setToolTip(
            "Fast Draft uses VVIS -fast & VRAD -fast for rapid testing; "
            "Final HDR Release compiles full VVIS and full HDR+LDR lighting."
        )
        self.set_compile_profile(DEFAULT_COMPILE_PROFILE)
        self.launch_empires_button = QPushButton("Launch Map in Empires", self)
        self.launch_empires_button.setToolTip(
            "Launch Empires directly into the compiled & deployed map (+map <name>)."
        )
        self.launch_empires_button.setEnabled(False)
        self.launch_options_button = QPushButton("Options…", self)
        self.launch_options_button.setToolTip(
            "Configure Empires launch options (Steam vs direct, Windowed/Borderless/Fullscreen, resolution, extra flags)."
        )
        self.build_cubemaps_button = QPushButton("Build Cubemaps (DX9)…", self)
        self.build_cubemaps_button.setToolTip(
            "Run Empires DX9 client post-compile to bake real HDR+LDR env_cubemap reflections into the deployed BSP."
        )
        self.build_cubemaps_button.setEnabled(False)
        self.status_label = QLabel("No terrain generated", self)
        self.status_label.setObjectName("hintLabel")
        self.status_label.setWordWrap(True)
        self.compiler_execution_label = QLabel(
            "Compiler execution: Auto — select a VBSP executable to resolve the launch method.", self
        )
        self.compiler_execution_label.setObjectName("compilerExecutionLabel")
        self.compiler_execution_label.setWordWrap(True)
        self.limitations_label = QLabel(
            "Exports terrain/world geometry for further editing in Hammer. "
            "The Empires starter candidate is structurally ready for runtime smoke, "
            "but has not been verified in a running Empires match.",
            self,
        )
        self.limitations_label.setWordWrap(True)
        self.limitations_label.setObjectName("hintLabel")
        self.generate_button.clicked.connect(self.generate_requested)
        self.export_minimap_button.clicked.connect(self.export_minimap_requested)
        self.export_vmf_button.clicked.connect(self.export_vmf_requested)
        self.export_starter_vmf_button.clicked.connect(self.export_starter_vmf_requested)
        self.compile_button.clicked.connect(self.compile_requested)
        self.compile_starter_button.clicked.connect(self.compile_starter_requested)
        self.cancel_compile_button.clicked.connect(self.cancel_compile_requested)
        self.launch_empires_button.clicked.connect(self.launch_empires_requested)
        self.launch_options_button.clicked.connect(self.launch_options_requested)
        self.build_cubemaps_button.clicked.connect(self.build_cubemaps_requested)
        self.compile_profile_combo.currentIndexChanged.connect(self._on_compile_profile_combo_changed)

        preview_group, preview_layout = inspector_section(self, "EXACT TERRAIN PREVIEW", divider=True)
        self.preview_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        preview_layout.addWidget(self.walkability_overlay_checkbox, 0)
        preview_layout.addWidget(self.preview_widget, 1)

        self.preview_group = preview_group
        self.preview_widget.setMinimumHeight(190)
        if not self._embed_preview:
            self.preview_group.hide()

        # Primary Map-tab generate CTA footer
        gen_footer = QFrame(self)
        gen_footer.setObjectName("inspectorFooter")
        gen_footer.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        gen_box = QVBoxLayout(gen_footer)
        gen_box.setContentsMargins(12, 8, 12, 8)
        gen_box.setSpacing(5)
        self.generate_button.setMinimumHeight(34)
        gen_box.addWidget(self.generate_button)
        gen_box.addWidget(self.status_label)
        self.generate_footer = gen_footer

        # Dedicated Build-tab controls widget (mounted into Tab 3 'Build' in Studio mode)
        build_frame = QFrame(self)
        build_frame.setFrameShape(QFrame.Shape.NoFrame)
        build_frame.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        build_outer = QVBoxLayout(build_frame)
        build_outer.setContentsMargins(0, 0, 0, 0)
        build_outer.setSpacing(8)
        build_sec, build_sec_layout, _build_title, _build_sub = studio_hero_card(
            build_frame,
            "Compile & Launch",
            subtitle="Export a playable Empires .vmf, compile VBSP/VVIS/VRAD, or launch directly.",
            tone="accent",
        )
        profile_row = QHBoxLayout()
        profile_row.setContentsMargins(0, 0, 0, 0)
        profile_row.setSpacing(6)
        profile_row.addWidget(self.compile_profile_label, 0)
        profile_row.addWidget(self.compile_profile_combo, 1)
        build_sec_layout.addLayout(profile_row)

        primary_build_row = QHBoxLayout()
        primary_build_row.setContentsMargins(0, 0, 0, 0)
        primary_build_row.setSpacing(6)
        self.compile_starter_button.setMinimumHeight(32)
        self.export_starter_vmf_button.setMinimumHeight(32)
        primary_build_row.addWidget(self.compile_starter_button, 1)
        primary_build_row.addWidget(self.export_starter_vmf_button, 1)
        build_sec_layout.addLayout(primary_build_row)

        launch_row = QHBoxLayout()
        launch_row.setContentsMargins(0, 0, 0, 0)
        launch_row.setSpacing(6)
        self.launch_empires_button.setMinimumHeight(28)
        self.launch_options_button.setMinimumHeight(28)
        launch_row.addWidget(self.launch_empires_button, 1)
        launch_row.addWidget(self.launch_options_button, 0)
        build_sec_layout.addLayout(launch_row)
        build_sec_layout.addWidget(self.cancel_compile_button)
        build_outer.addWidget(build_sec)

        self.advanced_export_drawer = CollapsibleAdvancedSection(
            "Terrain-Only Export & Compiler Details",
            build_frame,
            settings=settings,
            settings_key="studio/adv_terrain_export",
            subtitle="Raw terrain VMF, minimap export & compiler status",
            badge="Advanced",
        )
        raw_exp_grid = QGridLayout()
        raw_exp_grid.setContentsMargins(0, 0, 0, 0)
        raw_exp_grid.setHorizontalSpacing(6)
        raw_exp_grid.setVerticalSpacing(6)
        raw_exp_grid.setColumnStretch(0, 1)
        raw_exp_grid.setColumnStretch(1, 1)
        for btn in (
            self.export_vmf_button,
            self.compile_button,
            self.export_minimap_button,
            self.build_cubemaps_button,
        ):
            btn.setMinimumHeight(28)
            btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        raw_exp_grid.addWidget(self.export_vmf_button, 0, 0)
        raw_exp_grid.addWidget(self.compile_button, 0, 1)
        raw_exp_grid.addWidget(self.export_minimap_button, 1, 0)
        raw_exp_grid.addWidget(self.build_cubemaps_button, 1, 1)
        self.advanced_export_drawer.add_layout(raw_exp_grid)
        self.advanced_export_drawer.add_widget(self.compiler_execution_label)
        self.advanced_export_drawer.add_widget(self.limitations_label)
        build_outer.addWidget(self.advanced_export_drawer)
        self.build_controls_widget = build_frame

        # Progressive-disclosure Simple controls + collapsible Advanced Shaping drawer
        from .simple_mode import SimpleTerrainPanel

        self.simple_panel = SimpleTerrainPanel(self.settings_panel, self)
        self.compare_variants_requested = self.simple_panel.compare_variants_requested
        self.random_variant_applied = self.simple_panel.variant_applied
        self.simple_panel.terrain_edited.connect(self.terrain_settings_edited.emit)
        self.settings_panel.terrain_edited.connect(self.terrain_settings_edited.emit)
        self.selection_card = ProceduralSelectionCard(controller, self)
        self.filter_bar = InspectorFilterBar(self)
        self.filter_bar.setVisible(False)
        self.filter_bar.filter_changed.connect(self._on_filter_changed)
        self.advanced_shaping_drawer = CollapsibleAdvancedSection(
            "Advanced Shaping, Heightmap & Export",
            self,
            settings=settings,
            settings_key="studio/adv_terrain_shaping",
            subtitle="Raw heightmap, wall slopes, pads & displacement geometry",
            badge="Advanced",
        )
        self.advanced_shaping_drawer.add_widget(self.settings_panel)
        self._expert_mode = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 10)
        layout.setSpacing(8)
        layout.addWidget(self.selection_card, 0)
        layout.addWidget(self.filter_bar, 0)
        layout.addWidget(self.simple_panel, 0)
        layout.addWidget(self.advanced_shaping_drawer, 0)
        self.vegetation_changed = self.settings_panel.vegetation_changed
        if self._embed_preview:
            layout.addWidget(preview_group, 1)
        if self._minimap_embedded:
            self.minimap_widget.setMinimumHeight(220)
            layout.addWidget(self._minimap_panel, 1)
        layout.addWidget(gen_footer, 0)
        if self._embed_build_controls:
            layout.addWidget(self.build_controls_widget, 0)
        layout.addStretch(1)
        self._minimap_panel.update_hint(self.minimap_widget.view_mode)
        self.set_expert_mode(False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))

    @property
    def expert_mode(self) -> bool:
        return self._expert_mode

    @property
    def auto_update_enabled(self) -> bool:
        return self._auto_update_enabled

    def set_auto_update_enabled(self, enabled: bool) -> None:
        self._auto_update_enabled = bool(enabled)

    def _on_filter_changed(self, query: str, modified_only: bool) -> None:
        matches = apply_inspector_filter(
            (self.simple_panel, self.settings_panel),
            query,
            modified_only=modified_only,
            baseline_store=self._filter_baseline,
        )
        self.filter_bar.set_match_count(matches)

    @property
    def advanced_drawers(self) -> tuple[CollapsibleAdvancedSection, ...]:
        return (
            self.simple_panel.shape_details_drawer,
            self.simple_panel.vegetation_details_drawer,
            self.simple_panel.layout_section_drawer,
            self.simple_panel.layout_advanced_drawer,
            self.advanced_shaping_drawer,
            self.advanced_export_drawer,
        )

    def set_expert_mode(self, expert: bool) -> None:
        """Progressive disclosure: expand or collapse all Advanced drawers without layout jumps."""

        flag = bool(expert)
        self._expert_mode = flag
        self.filter_bar.setVisible(flag)
        if not flag and self.filter_bar.is_filtering:
            self.filter_bar.clear_filter()
        self.simple_panel.set_expert_mode(flag)
        self.settings_panel.setVisible(True)
        self.advanced_shaping_drawer.set_expanded(flag, persist=False)
        self.advanced_export_drawer.set_expanded(flag, persist=False)
        if self._minimap_embedded:
            self.minimap_widget.setMinimumHeight(160 if flag else 220)
        if self._embed_preview:
            self.preview_group.setVisible(flag)
            self.walkability_overlay_checkbox.setVisible(flag)
        else:
            self.preview_group.setVisible(False)
        if not flag and self.walkability_overlay_checkbox.isChecked():
            self.walkability_overlay_checkbox.setChecked(False)
        self.export_starter_vmf_button.setText("Export Empires Starter VMF…" if flag else "Export map for Empires…")
        self.compile_starter_button.setText("Compile Starter Candidate" if flag else "Compile && light map…")
        self.export_starter_vmf_button.setToolTip(
            "" if flag else "Writes a complete Empires map (.vmf) with bases, resources, light and sky."
        )
        self.compile_starter_button.setToolTip(
            "" if flag else "Runs VBSP, VVIS and VRAD on the exported map and creates the playable .bsp."
        )

    def set_compile_resolution(self, resolution: VBSPLaunchResolution | None) -> None:
        if resolution is None:
            text = "Compiler execution: Auto — select a VBSP executable to resolve the launch method."
        elif resolution.available:
            text = f"Compiler execution: {resolution.display_text}"
        else:
            text = f"Compiler execution unavailable — {resolution.diagnostic_message}"
        self.compiler_execution_label.setText(text)

    @property
    def compile_profile(self) -> CompileProfile:
        return parse_compile_profile(self.compile_profile_combo.currentData())

    def set_compile_profile(self, profile: CompileProfile | str) -> None:
        normalized = parse_compile_profile(profile)
        idx = self.compile_profile_combo.findData(normalized.value)
        if idx >= 0 and idx != self.compile_profile_combo.currentIndex():
            self.compile_profile_combo.blockSignals(True)
            self.compile_profile_combo.setCurrentIndex(idx)
            self.compile_profile_combo.blockSignals(False)

    def _on_compile_profile_combo_changed(self, _index: int) -> None:
        self.compile_profile_changed.emit(self.compile_profile.value)

    def refresh(
        self,
        state: ProjectState,
        terrain: TerrainResult | None,
        minimap: MinimapResult | None,
        busy: bool,
        compile_available: bool = False,
        *,
        draft_state: ProjectState | None = None,
        terrain_stale: bool = False,
        starter_compile_available: bool = False,
        launch_empires_available: bool = False,
        launch_empires_tooltip: str | None = None,
        build_cubemaps_available: bool = False,
        build_cubemaps_tooltip: str | None = None,
        vis_status_text: str | None = None,
    ) -> None:
        self.settings_panel.set_state(draft_state or state)
        if vis_status_text is not None:
            self.settings_panel.set_vis_blocker_status(vis_status_text)
        self.simple_panel.set_state(draft_state or state)
        self.simple_panel.setEnabled(not busy)
        self.preview_widget.set_terrain(terrain)
        self.preview_widget.set_project_state(draft_state or state)
        # Zones of a stale or busy result must not be edited: the click would
        # refer to terrain the user no longer sees.
        self.preview_widget.set_click_enabled(not busy and not terrain_stale)
        self.walkability_overlay_checkbox.setEnabled(terrain is not None and terrain.walkability is not None)
        self._minimap_panel.refresh(draft_state or state, terrain, minimap)
        if busy:
            status = "Generating…"
        elif terrain_stale:
            status = "Terrain settings changed — generate again to apply them."
        else:
            status = "Terrain generated" if terrain is not None else "No terrain generated"
        self.status_label.setText(status)
        self.settings_panel.set_busy(busy)
        if busy:
            if not self.generate_button.is_progress_active:
                self.generate_button.start_progress("Shaping terrain…", 8, creep_to=55)
        elif self.generate_button.is_progress_active:
            self.generate_button.reset_progress()
        self.generate_button.setEnabled(not busy)
        show_gen_footer = bool(
            busy or terrain is None or (terrain_stale and not self._auto_update_enabled)
        )
        self.generate_footer.setVisible(show_gen_footer)
        if self.filter_bar.is_filtering:
            self._on_filter_changed(self.filter_bar.query, self.filter_bar.modified_only)
        self.export_minimap_button.setEnabled(not busy and not terrain_stale and terrain is not None)
        self.export_vmf_button.setEnabled(not busy and not terrain_stale and terrain is not None)
        self.export_starter_vmf_button.setEnabled(not busy and not terrain_stale and terrain is not None)
        self.compile_button.setEnabled(not busy and not terrain_stale and compile_available)
        self.compile_starter_button.setEnabled(not busy and not terrain_stale and starter_compile_available)
        self.compile_profile_combo.setEnabled(not busy)
        self.launch_empires_button.setEnabled(not busy and launch_empires_available)
        if launch_empires_tooltip:
            self.launch_empires_button.setToolTip(launch_empires_tooltip)
        self.build_cubemaps_button.setEnabled(not busy and build_cubemaps_available)
        if build_cubemaps_tooltip:
            self.build_cubemaps_button.setToolTip(build_cubemaps_tooltip)

    def set_generation_progress(self, percent: int, label: str) -> None:
        """Update the Generate button's integrated progress bar."""

        creep_to = 55 if percent < 50 else min(96, percent + 8)
        self.generate_button.set_progress(percent, label, creep_to=creep_to)

    def finish_generation_progress(self, *, success: bool = True) -> None:
        """Show completion pulse (or reset on failure/cancel) in the Generate button."""

        self.generate_button.finish_progress(success=success, done_label="Terrain ready")

    def set_compile_progress(
        self,
        *,
        starter: bool,
        active: bool,
        percent: int = 0,
        label: str = "",
        success: bool = True,
        cancelled: bool = False,
    ) -> None:
        """Update or finish the Compile button's integrated progress bar."""

        btn = self.compile_starter_button if starter else self.compile_button
        if active:
            creep_to = min(94, max(percent + 20, 45))
            btn.set_progress(percent, label, creep_to=creep_to)
            self.cancel_compile_button.setVisible(True)
            self.cancel_compile_button.setEnabled(True)
        else:
            self.cancel_compile_button.setVisible(False)
            if cancelled:
                btn.reset_progress()
            else:
                btn.finish_progress(success=success, done_label="Compiled")


__all__ = [
    "MINIMAP_VIEWS",
    "MINIMAP_VIEW_LAYOUT",
    "MINIMAP_VIEW_SLOPE",
    "MINIMAP_VIEW_TERRAIN",
    "MINIMAP_VIEW_TOPO",
    "MINIMAP_VIEW_WALKABLE",
    "MinimapPanel",
    "MinimapPreviewWidget",
    "TerrainAnalysisPanel",
    "TerrainPreviewWidget",
    "TerrainSettingsPanel",
    "TerrainWorkflowPanel",
]
