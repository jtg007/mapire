"""Docked studio contextual tool-options & selection action bar (2D & 3D).

Replaces the legacy floating pill over the viewport with a flush, full-width
40 px studio context bar that never overlaps the map canvas, dimension badge,
or cursor HUD.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from core import (
    DEFAULT_HURT_DAMAGE,
    Faction,
    MAP_ZONE_KIND_ORDER,
    MAP_ZONE_SPECS,
    MapZoneKind,
    PropZoneKind,
    SculptFalloff,
    SculptKind,
    STRUCTURE_KIND_ORDER,
    STRUCTURE_KIND_SPECS,
    StructureKind,
    StructurePrefab,
    SymmetryMode,
    TerrainStyle,
    TexturePaintMode,
    TextureSettings,
    default_structure_dimensions,
    map_zone_spec,
)
from source.prop_catalog import variant_slot_count

from .branding import BE_BLUE
from .artillery_range_tool import ArtilleryRangeOptionsWidget
from .base_starter_options import (
    BaseStarterOptionsWidget,
    resolve_base_starter_context,
)
from .building_visualizer_tool import BuildingVisualizerOptionsWidget
from .mprefab_inline_editor import MprefabPlacementChip
from .project_controller import ProjectController
from .prop_brush_tool import PropToolMode
from .route_track_options import RouteTrackOptionsWidget
from .selection_context_bar import SelectionContextBar, selection_bar_icon
from .tool_option_icons import (
    BarScrollArea,
    INK_ACTIVE,
    PAINT_SWATCHES_BY_LABEL,
    bar_divider,
    make_scrub_slider,
    option_bar_icon,
    paint_swatch_icon,
    segment_group_frame,
    texture_paint_labels_for_style,
)
from .tools import EditorTool
from .tool_options_sections import (
    apply_responsive_density as apply_tool_options_responsive_density,
    build_sculpt_section as build_tool_options_sculpt_section,
    build_structure_section as build_tool_options_structure_section,
    build_texture_paint_section as build_tool_options_texture_paint_section,
    build_walkability_section as build_tool_options_walkability_section,
    update_tool_options_idle_hint,
)
from .vmf_tool_options_strip import (
    VmfBaseOptionsWidget,
    VmfToolOptionsStrip,
    apply_vmf_mode_to_tool_options_bar,
    can_use_walkability_brush_in_mode,
    resolve_vmf_sculpt_mode,
    resolve_vmf_sculpt_strength,
    sync_vmf_paint_clear_enabled,
    sync_vmf_tool_options_strip,
)


class MapToolOptionsBar(QFrame):
    """Docked studio contextual strip for active tool parameters and selected-object actions."""

    sculpt_changed = Signal()
    auto_reground_toggled = Signal(bool)
    clear_sculpts_requested = Signal()
    texture_paint_changed = Signal()
    auto_slope_blend_requested = Signal()
    clear_paint_requested = Signal()
    walkability_options_changed = Signal()
    walkability_auto_toggled = Signal(bool)
    clear_walkability_requested = Signal()
    finish_map_zone_requested = Signal()
    propose_plots_requested = Signal()
    prop_options_changed = Signal()
    prop_display_changed = Signal()
    prop_picker_requested = Signal()
    blender_prefabs_requested = Signal()
    prop_tool_mode_changed = Signal()
    structure_settings_changed = Signal()
    building_visualizer_changed = Signal()
    artillery_range_changed = Signal()
    finish_prop_zone_requested = Signal()
    clear_prop_zones_requested = Signal()
    clear_foliage_erases_requested = Signal()
    simplify_route_requested = Signal()
    finish_route_requested = Signal()
    bend_radius_changed = Signal(float)
    route_width_previewed = Signal(float)
    route_width_committed = Signal(float)
    base_starter_options_changed = Signal()
    duplicate_selection_requested = Signal()
    mirror_selection_requested = Signal()
    focus_selection_requested = Signal()
    delete_selection_requested = Signal()

    BAR_HEIGHT = 40

    _PROP_CHOICES: tuple[tuple[str, str], ...] = (
        ("tree", "Tree (large)"),
        ("tree_small", "Tree (small)"),
        ("rock_large", "Rock (large)"),
        ("rock_medium", "Rock (medium)"),
        ("cliff_rock", "Cliff rock"),
        ("bush", "Bush"),
    )

    _PROP_ZONE_CHOICES: tuple[tuple[PropZoneKind, str], ...] = (
        (PropZoneKind.FOREST, "Forest zone"),
        (PropZoneKind.BUSH, "Bush zone"),
        (PropZoneKind.ROCK, "Rock zone"),
        (PropZoneKind.EXCLUSION, "Exclusion (clearing)"),
    )

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("toolContextBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedHeight(self.BAR_HEIGHT)

        self._outer = QHBoxLayout(self)
        self._outer.setContentsMargins(8, 0, 8, 0)
        self._outer.setSpacing(6)

        self._scroll = BarScrollArea(self)
        self._strip = QWidget(self._scroll)
        self._strip.setObjectName("toolContextStrip")
        self._strip_layout = QHBoxLayout(self._strip)
        self._strip_layout.setContentsMargins(0, 0, 0, 0)
        self._strip_layout.setSpacing(6)
        self._compact_sculpt = False
        self._compact_prop_modes = False

        self.selection_bar = SelectionContextBar(self, strip_parent=self._strip, actions_parent=self)
        self.selection_bar.duplicate_selection_requested.connect(self.duplicate_selection_requested)
        self.selection_bar.mirror_selection_requested.connect(self.mirror_selection_requested)
        self.selection_bar.focus_selection_requested.connect(self.focus_selection_requested)
        self.selection_bar.delete_selection_requested.connect(self.delete_selection_requested)
        self.selection_bar.route_width_previewed.connect(self.route_width_previewed)
        self.selection_bar.route_width_committed.connect(self.route_width_committed)
        self._strip_layout.addWidget(self.selection_bar.selection_chip, 0, Qt.AlignmentFlag.AlignVCenter)
        self._strip_layout.addWidget(self.selection_bar.selection_divider, 0, Qt.AlignmentFlag.AlignVCenter)
        self._strip_layout.addWidget(self.selection_bar.inline_container, 0, Qt.AlignmentFlag.AlignVCenter)

        self._build_sculpt_section()
        self._build_texture_paint_section()
        self._build_plot_section()
        self._build_prop_section()
        self._build_route_section()
        self._build_walkability_section()
        self._build_structure_section()
        self._build_base_starter_section()
        self.building_visualizer_widget = BuildingVisualizerOptionsWidget(self._strip)
        self.building_visualizer_widget.settings_changed.connect(self.building_visualizer_changed)
        self.artillery_range_widget = ArtilleryRangeOptionsWidget(self._strip)
        self.artillery_range_widget.settings_changed.connect(self.artillery_range_changed)
        self.mprefab_placement_chip = MprefabPlacementChip(self._strip)
        self.mprefab_placement_chip.library_requested.connect(self.blender_prefabs_requested)
        self.vmf_options_strip = VmfToolOptionsStrip(self._strip)
        self.idle_hint_label = QLabel(
            "Select (V) · Click to select · Right-click for menu · Del deletes · Ctrl+C / Ctrl+V",
            self._strip,
        )
        self.idle_hint_label.setObjectName("hintLabel")
        self.idle_hint_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        for container in (
            self.sculpt_container,
            self.texture_paint_container,
            self.walkability_container,
            self.plot_container,
            self.prop_container,
            self.mprefab_placement_chip,
            self.structure_container,
            self.route_container,
            self.base_starter_container,
            self.vmf_options_strip,
            self.building_visualizer_widget,
            self.artillery_range_widget,
            self.idle_hint_label,
        ):
            self._strip_layout.addWidget(container, 0, Qt.AlignmentFlag.AlignVCenter)
        self._strip_layout.addStretch(1)

        self._scroll.setWidget(self._strip)
        self._outer.addWidget(self._scroll, 1, Qt.AlignmentFlag.AlignVCenter)

        self._outer.addWidget(self.selection_bar.actions_divider, 0, Qt.AlignmentFlag.AlignVCenter)
        self._outer.addWidget(self.selection_bar.actions_container, 0, Qt.AlignmentFlag.AlignVCenter)

        self._update_prop_mode_visibility()
        self._update_labels()
        self.setVisible(True)

    @property
    def selection_chip(self) -> QFrame:
        return self.selection_bar.selection_chip

    @property
    def selection_dot(self):
        return self.selection_bar.selection_dot

    @property
    def selection_label(self) -> QLabel:
        return self.selection_bar.selection_label

    @property
    def duplicate_selection_button(self) -> QToolButton:
        return self.selection_bar.duplicate_button

    @property
    def mirror_selection_button(self) -> QToolButton:
        return self.selection_bar.mirror_button

    @property
    def focus_selection_button(self) -> QToolButton:
        return self.selection_bar.focus_button

    # ------------------------------------------------------------ Section builders
    def _make_segment_btn(
        self,
        parent: QWidget,
        title: str,
        icon_name: str | None,
        tip: str,
        *,
        swatch_hex: str | None = None,
    ) -> QToolButton:
        btn = QToolButton(parent)
        btn.setObjectName("toolOptionSegment")
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        if swatch_hex is not None:
            btn.setIcon(paint_swatch_icon(swatch_hex, 13))
            btn.setIconSize(QSize(13, 13))
        elif icon_name is not None:
            btn.setIcon(option_bar_icon(icon_name, 14))
            btn.setIconSize(QSize(14, 14))
        btn.setText(title)
        btn.setToolTip(tip)
        btn.setCheckable(True)
        btn.setFixedHeight(24)
        btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        return btn

    def _make_reset_btn(self, parent: QWidget, tip: str) -> QPushButton:
        btn = QPushButton("Reset", parent)
        btn.setObjectName("toolOptionGhost")
        btn.setIcon(option_bar_icon("reset", 13))
        btn.setIconSize(QSize(13, 13))
        btn.setFixedHeight(26)
        btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        btn.setToolTip(tip)
        return btn

    def _build_sculpt_section(self) -> None:
        build_tool_options_sculpt_section(self)

    def _build_texture_paint_section(self) -> None:
        build_tool_options_texture_paint_section(self)

    def _build_plot_section(self) -> None:
        self.plot_container = QWidget(self._strip)
        layout = QHBoxLayout(self.plot_container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)

        self.plot_faction_combo = QComboBox(self.plot_container)
        self.plot_faction_combo.setObjectName("toolOptionCombo")
        self.plot_faction_combo.setFixedHeight(26)
        self.plot_faction_combo.setToolTip("Choose which team owns the placed build plot (Auto picks nearest base).")
        self.plot_faction_combo.addItem("Auto team", None)
        self.plot_faction_combo.addItem("BE plot", Faction.BE)
        self.plot_faction_combo.addItem("NF plot", Faction.NF)

        self.plot_radius_slider = make_scrub_slider(
            self.plot_container, minimum=4, maximum=24, value=12, width=126,
            tooltip="Radius of the flat build area in Hammer units (drag or scroll).", default_value=12,
        )
        self.plot_radius_slider.valueChanged.connect(self._update_labels)

        self.propose_plots_button = QPushButton("Auto-place fair plots", self.plot_container)
        self.propose_plots_button.setObjectName("toolOptionAction")
        self.propose_plots_button.setIcon(option_bar_icon("sparkle", 13))
        self.propose_plots_button.setIconSize(QSize(13, 13))
        self.propose_plots_button.setFixedHeight(26)
        self.propose_plots_button.setToolTip("Place symmetric build plots along BE and NF main routes.")
        self.propose_plots_button.clicked.connect(self.propose_plots_requested)

        self._plot_divider = bar_divider(self.plot_container)
        for w in (self.plot_faction_combo, self.plot_radius_slider, self._plot_divider, self.propose_plots_button):
            layout.addWidget(w)

    def _build_prop_section(self) -> None:
        self.prop_container = QWidget(self._strip)
        layout = QHBoxLayout(self.prop_container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._prop_tool_mode = PropToolMode.PLACE
        self._prop_variant = 0
        self._prop_yaw = 0.0
        self._prop_z_offset = 0.0
        self._prop_model_path: str | None = None
        self._prop_mix: tuple = ()

        self._prop_mode_seg, seg_l = segment_group_frame(self.prop_container)
        self.prop_mode_buttons: dict[PropToolMode, QToolButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for pmode, title, icon_name, tip in (
            (PropToolMode.PLACE, "Place", "prop_place", "Click to place one prop at exact yaw & Z offset."),
            (PropToolMode.SPRAY, "Spray", "prop_spray", "Drag to spray organically spaced prop clusters."),
            (PropToolMode.ERASE, "Erase", "erase", "Drag to erase procedural & manual foliage/rocks in brush radius."),
            (PropToolMode.ZONE, "Zone", "prop_zone", "Click vertices to draw a polygon Forest, Bush, Rock or Exclusion zone."),
        ):
            mbtn = self._make_segment_btn(self._prop_mode_seg, title, icon_name, tip)
            mbtn.clicked.connect(lambda _c=False, m=pmode: self._set_prop_tool_mode(m))
            group.addButton(mbtn)
            seg_l.addWidget(mbtn)
            self.prop_mode_buttons[pmode] = mbtn
        self.prop_mode_buttons[PropToolMode.PLACE].setChecked(True)
        layout.addWidget(self._prop_mode_seg)

        self._prop_mode_divider = bar_divider(self.prop_container)
        layout.addWidget(self._prop_mode_divider)

        self.prop_kind_combo = QComboBox(self.prop_container)
        self.prop_kind_combo.setObjectName("toolOptionCombo")
        self.prop_kind_combo.setFixedHeight(26)
        self.prop_kind_combo.setMaximumWidth(116)
        self.prop_kind_combo.setToolTip("Choose which Empires 3D prop family to place or spray.")
        for kind_id, title in self._PROP_CHOICES:
            self.prop_kind_combo.addItem(title, kind_id)
        self.prop_kind_combo.currentIndexChanged.connect(self._on_prop_kind_changed)

        self.prop_picker_button = QPushButton("Pick 3D…", self.prop_container)
        self.prop_picker_button.setObjectName("toolOptionAction")
        self.prop_picker_button.setIcon(option_bar_icon("cube_3d", 13))
        self.prop_picker_button.setIconSize(QSize(13, 13))
        self.prop_picker_button.setFixedHeight(26)
        self.prop_picker_button.setToolTip("Open searchable 3D VPK Prop Picker over all audited catalog models.")
        self.prop_picker_button.clicked.connect(self.prop_picker_requested)

        self.blender_prefabs_button = QPushButton("Blender Prefabs…", self.prop_container)
        self.blender_prefabs_button.setObjectName("toolOptionAction")
        self.blender_prefabs_button.setFixedHeight(26)
        self.blender_prefabs_button.setToolTip("Open Blender Prefabs (.mprefab) library to import, hot-reload, and place custom buildings.")
        self.blender_prefabs_button.clicked.connect(self.blender_prefabs_requested)

        self.prop_mix_button = QPushButton("Mix…", self.prop_container)
        self.prop_mix_button.setObjectName("toolOptionAction")
        self.prop_mix_button.setIcon(option_bar_icon("mix", 13))
        self.prop_mix_button.setIconSize(QSize(13, 13))
        self.prop_mix_button.setFixedHeight(26)
        self.prop_mix_button.setToolTip("Configure weighted multi-model ratios for Spray clusters and Prop Zones.")
        self.prop_mix_button.clicked.connect(self._open_prop_mix_dialog)

        self.prop_variant_button = QPushButton("Style #1", self.prop_container)
        self.prop_variant_button.setObjectName("toolOptionAction")
        self.prop_variant_button.setFixedHeight(26)
        self.prop_variant_button.setToolTip("Cycle verified Empires model variant for this prop kind.")
        self.prop_variant_button.clicked.connect(self._cycle_prop_variant)

        self.prop_zone_kind_combo = QComboBox(self.prop_container)
        self.prop_zone_kind_combo.setObjectName("toolOptionCombo")
        self.prop_zone_kind_combo.setFixedHeight(26)
        self.prop_zone_kind_combo.setToolTip("Select polygon zone type: Forest, Bush, Rock, or Exclusion clearing.")
        for zkind, zlabel in self._PROP_ZONE_CHOICES:
            self.prop_zone_kind_combo.addItem(zlabel, zkind)
        self.prop_zone_kind_combo.currentIndexChanged.connect(self._on_prop_brush_changed)

        self.prop_brush_radius_slider = make_scrub_slider(
            self.prop_container, minimum=2, maximum=24, value=6, width=114,
            tooltip="Prop Spray / Foliage Erase brush radius in HU (drag, scroll, or [ / ]).", default_value=6,
        )
        self.prop_brush_radius_slider.valueChanged.connect(self._on_prop_brush_changed)

        self.prop_density_slider = make_scrub_slider(
            self.prop_container, minimum=2, maximum=30, value=10, width=116,
            tooltip="Prop density multiplier for Spray brush and additive Polygon Zones (double-click resets to 1.0x).",
            default_value=10,
        )
        self.prop_density_slider.valueChanged.connect(self._on_prop_brush_changed)

        self.finish_prop_zone_button = QPushButton("Finish Zone", self.prop_container)
        self.finish_prop_zone_button.setObjectName("toolOptionPrimary")
        self.finish_prop_zone_button.setIcon(option_bar_icon("check", 13, normal_color=INK_ACTIVE, active_color=INK_ACTIVE))
        self.finish_prop_zone_button.setIconSize(QSize(13, 13))
        self.finish_prop_zone_button.setFixedHeight(26)
        self.finish_prop_zone_button.setToolTip("Close the current polygon prop zone (Enter, requires >= 3 points).")
        self.finish_prop_zone_button.clicked.connect(self.finish_prop_zone_requested)

        self.clear_prop_zones_button = self._make_reset_btn(self.prop_container, "Clear polygon prop zones or foliage erase strokes.")
        self.clear_prop_zones_button.clicked.connect(self._on_clear_prop_zones_or_erases)

        self._prop_transform_divider = bar_divider(self.prop_container)

        def _rot_btn(text: str, delta: float, tip: str) -> QToolButton:
            b = QToolButton(self.prop_container)
            b.setObjectName("toolOptionStepper")
            b.setFixedHeight(26)
            b.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, d=delta: self.rotate_prop_yaw(d))
            return b

        self.rot_m45 = _rot_btn("-45°", -45.0, "Rotate prop 45° counter-clockwise.")
        self.rot_m15 = _rot_btn("-15°", -15.0, "Rotate prop 15° counter-clockwise (shortcut: [).")
        self.prop_yaw_slider = make_scrub_slider(
            self.prop_container, minimum=0, maximum=23, value=0, width=78,
            tooltip="Prop facing angle in degrees (drag, scroll, or [ / ]; double-click resets to 0°).", default_value=0,
        )
        self.prop_yaw_slider.valueChanged.connect(self._on_prop_yaw_changed)
        self.rot_p15 = _rot_btn("+15°", 15.0, "Rotate prop 15° clockwise (shortcut: ]). ")
        self.rot_p45 = _rot_btn("+45°", 45.0, "Rotate prop 45° clockwise.")

        self.prop_z_slider = make_scrub_slider(
            self.prop_container, minimum=-8, maximum=16, value=0, width=70,
            tooltip="Height offset relative to ground snap (double-click resets to 0).", bipolar=True, default_value=0,
        )
        self.prop_z_slider.valueChanged.connect(self._on_prop_z_changed)

        self.prop_ground_button = QToolButton(self.prop_container)
        self.prop_ground_button.setObjectName("toolOptionChip")
        self.prop_ground_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.prop_ground_button.setIcon(option_bar_icon("ground", 13))
        self.prop_ground_button.setIconSize(QSize(13, 13))
        self.prop_ground_button.setFixedHeight(26)
        self.prop_ground_button.setText("Ground")
        self.prop_ground_button.setToolTip("Reset height offset to 0 (flush on terrain).")
        self.prop_ground_button.clicked.connect(lambda: self._on_prop_z_changed(0))

        for w in (
            self.prop_kind_combo, self.prop_picker_button, self.blender_prefabs_button, self.prop_variant_button,
            self.prop_zone_kind_combo, self.prop_mix_button, self.prop_brush_radius_slider,
            self.prop_density_slider, self.finish_prop_zone_button, self.clear_prop_zones_button,
            self._prop_transform_divider, self.rot_m45, self.rot_m15, self.prop_yaw_slider,
            self.rot_p15, self.rot_p45, self.prop_z_slider, self.prop_ground_button,
        ):
            layout.addWidget(w)

    def _build_route_section(self) -> None:
        self.route_container = QWidget(self._strip)
        layout = QHBoxLayout(self.route_container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        self._route_width_hu = 2048.0

        self.finish_route_button = QPushButton("Finish lane (Enter)", self.route_container)
        self.finish_route_button.setObjectName("toolOptionPrimary")
        self.finish_route_button.setIcon(option_bar_icon("check", 13, normal_color=INK_ACTIVE, active_color=INK_ACTIVE))
        self.finish_route_button.setIconSize(QSize(13, 13))
        self.finish_route_button.setFixedHeight(26)
        self.finish_route_button.setToolTip(
            "Finish the current free lane at its last point (automatic terrain ramps carve between elevation levels)."
        )
        self.finish_route_button.clicked.connect(self.finish_route_requested)

        self._curve_route_width_slider = make_scrub_slider(
            self.route_container, minimum=4, maximum=64, value=32, width=126,
            tooltip="Corridor width of the selected route in Hammer units (drag or scroll).", default_value=32,
        )
        self._curve_route_width_slider.valueChanged.connect(self._on_route_width_slider_changed)
        self._curve_route_width_slider.sliderReleased.connect(self._on_route_width_slider_released)

        self.bend_radius_slider = make_scrub_slider(
            self.route_container, minimum=2, maximum=16, value=6, width=118,
            tooltip="Bend influence radius in Hammer units (drag, scroll, or [ / ]).", default_value=6,
        )
        self.bend_radius_slider.valueChanged.connect(self._on_bend_radius_changed)

        self.simplify_route_button = QPushButton("Smooth && simplify", self.route_container)
        self.simplify_route_button.setObjectName("toolOptionAction")
        self.simplify_route_button.setIcon(option_bar_icon("simplify", 13))
        self.simplify_route_button.setIconSize(QSize(13, 13))
        self.simplify_route_button.setFixedHeight(26)
        self.simplify_route_button.setToolTip("Reduce dense or jagged route points into a few clean smooth curve handles.")
        self.simplify_route_button.clicked.connect(self.simplify_route_requested)

        self._route_track_divider = bar_divider(self.route_container)
        parent_controller = getattr(self.parentWidget(), "controller", None)
        initial_ctrl = parent_controller if isinstance(parent_controller, ProjectController) else None
        self.route_track_options = RouteTrackOptionsWidget(self.route_container, controller=initial_ctrl)
        self.track_mode_combo = self.route_track_options.track_mode_combo
        self.track_width_slider = self.route_track_options.track_width_slider
        self.track_width_value = self.route_track_options.track_width_value

        for w in (
            self.finish_route_button,
            self._curve_route_width_slider,
            self.bend_radius_slider,
            self.simplify_route_button,
            self._route_track_divider,
            self.route_track_options,
        ):
            layout.addWidget(w)

    def _build_base_starter_section(self) -> None:
        self.base_starter_container = QWidget(self._strip)
        layout = QHBoxLayout(self.base_starter_container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._base_starter_divider = bar_divider(self.base_starter_container)
        parent_controller = getattr(self.parentWidget(), "controller", None)
        initial_ctrl = parent_controller if isinstance(parent_controller, ProjectController) else None
        self.base_starter_options = BaseStarterOptionsWidget(
            self.base_starter_container,
            controller=initial_ctrl,
        )
        self.base_starter_options.starter_options_changed.connect(self.base_starter_options_changed)
        self.vmf_base_options = VmfBaseOptionsWidget(self.base_starter_container)
        self.vmf_base_options.setVisible(False)
        layout.addWidget(self._base_starter_divider, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.base_starter_options, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.vmf_base_options, 0, Qt.AlignmentFlag.AlignVCenter)

    _ZONE_TEAM_CYCLE: tuple[str, ...] = ("ALL", "BE", "NF")
    _ZONE_DAMAGE_CYCLE: tuple[int, ...] = (50, 100, 200, 500, 1000)

    def _build_walkability_section(self) -> None:
        build_tool_options_walkability_section(self)

    def _build_structure_section(self) -> None:
        build_tool_options_structure_section(self)

    # ------------------------------------------------------------ Structure accessors
    @property
    def structure_kind(self) -> StructureKind:
        return self._structure_kind

    @property
    def structure_yaw_degrees(self) -> float:
        return float(self.structure_yaw_slider.value() * 15) % 360.0

    @property
    def structure_length_hu(self) -> float:
        return float(self.structure_length_slider.value() * 64)

    @property
    def structure_width_hu(self) -> float:
        return float(self.structure_width_slider.value() * 32)

    @property
    def structure_height_hu(self) -> float:
        return float(self.structure_height_slider.value() * 16)

    def _set_structure_kind(self, kind: StructureKind) -> None:
        self._structure_kind = kind
        if kind in self.structure_kind_buttons:
            self.structure_kind_buttons[kind].setChecked(True)
        d_len, d_wid, d_hei = default_structure_dimensions(kind)
        for slider, val in (
            (self.structure_length_slider, int(round(d_len / 64.0))),
            (self.structure_width_slider, int(round(d_wid / 32.0))),
            (self.structure_height_slider, int(round(d_hei / 16.0))),
        ):
            blocked = slider.blockSignals(True)
            slider.setValue(max(slider.minimum(), min(slider.maximum(), val)))
            slider.blockSignals(blocked)
        self._update_labels()
        self.structure_settings_changed.emit()

    def rotate_structure_yaw(self, delta_deg: float) -> None:
        new_yaw = (self.structure_yaw_degrees + float(delta_deg)) % 360.0
        self.structure_yaw_slider.setValue(int(round(new_yaw / 15.0)) % 24)

    def sync_from_structure(self, structure: StructurePrefab) -> None:
        self._structure_kind = structure.kind
        if structure.kind in self.structure_kind_buttons:
            self.structure_kind_buttons[structure.kind].setChecked(True)
        for slider, val in (
            (self.structure_yaw_slider, int(round((structure.yaw_degrees % 360.0) / 15.0)) % 24),
            (self.structure_length_slider, int(round(structure.length_hu / 64.0))),
            (self.structure_width_slider, int(round(structure.width_hu / 32.0))),
            (self.structure_height_slider, int(round(structure.height_hu / 16.0))),
        ):
            blocked = slider.blockSignals(True)
            slider.setValue(max(slider.minimum(), min(slider.maximum(), val)))
            slider.blockSignals(blocked)
        self._update_labels()

    def _on_structure_control_changed(self, _value: int = 0) -> None:
        self._update_labels()
        self.structure_settings_changed.emit()

    # ------------------------------------------------------------ Sculpt & VMF accessors
    @property
    def sculpt_kind(self) -> SculptKind:
        return self._sculpt_kind

    @property
    def sculpt_falloff(self) -> SculptFalloff:
        return self._sculpt_falloff

    def set_sculpt_falloff(self, falloff: SculptFalloff, *, emit: bool = True) -> None:
        self._sculpt_falloff = falloff
        btn = self.sculpt_falloff_buttons.get(falloff)
        if btn is not None:
            was = btn.blockSignals(True)
            btn.setChecked(True)
            btn.blockSignals(was)
        if emit:
            self.sculpt_changed.emit()

    def set_reground_props_checked(self, enabled: bool) -> None:
        was = self.reground_props_button.blockSignals(True)
        self.reground_props_button.setChecked(bool(enabled))
        self.reground_props_button.blockSignals(was)

    @property
    def vmf_sculpt_mode(self) -> str:
        return resolve_vmf_sculpt_mode(self._sculpt_kind, self._vmf_alpha_mode)

    @property
    def vmf_sculpt_strength(self) -> float:
        return resolve_vmf_sculpt_strength(self.vmf_sculpt_mode, self.strength_slider.value())

    def set_vmf_mode(self, enabled: bool) -> None:
        apply_vmf_mode_to_tool_options_bar(self, enabled)

    @property
    def sculpt_radius_hu(self) -> float:
        return float(self.radius_slider.value() * 128)

    @property
    def sculpt_strength(self) -> float:
        if self._sculpt_kind in (SculptKind.FLATTEN, SculptKind.SMOOTH, SculptKind.RAMP):
            return min(1.0, self.strength_slider.value() * 0.05)
        if self._sculpt_kind is SculptKind.ROUGHEN:
            return float(self.strength_slider.value() * 16)
        return float(self.strength_slider.value() * 32)

    # ------------------------------------------------------------ Texture paint accessors
    @property
    def texture_paint_mode(self) -> TexturePaintMode:
        return self._texture_paint_mode

    @property
    def texture_paint_radius_hu(self) -> float:
        return float(self.paint_radius_slider.value() * 128)

    @property
    def texture_paint_strength(self) -> float:
        return min(1.0, max(0.05, self.paint_strength_slider.value() * 0.05))

    def adjust_texture_paint_radius(self, delta_steps: int) -> None:
        self.paint_radius_slider.setValue(
            max(self.paint_radius_slider.minimum(), min(self.paint_radius_slider.maximum(), self.paint_radius_slider.value() + delta_steps))
        )

    def set_terrain_style(self, style: TerrainStyle, textures: TextureSettings | None = None) -> None:
        """Update texture-paint button labels, swatches & tooltips to match the active biome & preset."""

        has_ov = bool(textures is not None and textures.has_surface_overrides())
        key = (
            style,
            textures.preset_key if has_ov else None,
            textures.slots.main_material if has_ov else None,
            textures.slots.path_material if has_ov else None,
        )
        if getattr(self, "_active_paint_label_key", None) == key:
            return
        self._active_paint_label_key = key
        self._active_terrain_style = style
        labels = texture_paint_labels_for_style(style, textures)
        for pmode, (title, tip) in labels.items():
            btn = self.texture_paint_buttons.get(pmode)
            if btn is not None:
                btn.setText(title)
                btn.setToolTip(tip)
                if pmode is TexturePaintMode.ERASE_PAINT:
                    btn.setIcon(option_bar_icon("erase", 14))
                else:
                    btn.setIcon(paint_swatch_icon(PAINT_SWATCHES_BY_LABEL.get(title, "#7b8089"), 13))

    def _set_texture_paint_mode(self, mode: TexturePaintMode) -> None:
        self._texture_paint_mode = mode
        if mode in self.texture_paint_buttons:
            self.texture_paint_buttons[mode].setChecked(True)
        self._update_labels()
        self.texture_paint_changed.emit()

    def _on_texture_paint_option_changed(self, _val: int = 0) -> None:
        self._update_labels()
        self.texture_paint_changed.emit()

    # ------------------------------------------------------------ Prop accessors
    @property
    def prop_mix(self) -> tuple:
        return self._prop_mix

    def _open_prop_mix_dialog(self) -> None:
        from .prop_mix_dialog import PropMixDialog

        dlg = PropMixDialog(self._prop_mix, parent=self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._prop_mix = dlg.mix_entries()
            self.prop_mix_button.setText(f"Mix ({len(self._prop_mix)})…" if self._prop_mix else "Mix…")
            self.prop_options_changed.emit()

    @property
    def prop_tool_mode(self) -> PropToolMode:
        return self._prop_tool_mode

    @property
    def prop_model_path(self) -> str | None:
        return self._prop_model_path

    @property
    def prop_brush_radius_hu(self) -> float:
        return float(self.prop_brush_radius_slider.value() * 128)

    @property
    def prop_density(self) -> float:
        return round(self.prop_density_slider.value() * 0.1, 2)

    @property
    def prop_zone_kind(self) -> PropZoneKind:
        data = self.prop_zone_kind_combo.currentData()
        if isinstance(data, PropZoneKind):
            return data
        if isinstance(data, str):
            try:
                return PropZoneKind(data)
            except ValueError:
                pass
        return PropZoneKind.FOREST

    def adjust_prop_brush_radius(self, delta_steps: int) -> None:
        self.prop_brush_radius_slider.setValue(
            max(self.prop_brush_radius_slider.minimum(), min(self.prop_brush_radius_slider.maximum(), self.prop_brush_radius_slider.value() + delta_steps))
        )

    def set_prop_model_path(self, model_path: str | None, *, kind_id: str | None = None, emit: bool = True) -> None:
        self._prop_model_path = model_path.strip().replace("\\", "/").lstrip("/").lower() if model_path else None
        if kind_id is not None:
            idx = self.prop_kind_combo.findData(kind_id)
            if idx >= 0:
                was = self.prop_kind_combo.blockSignals(True)
                self.prop_kind_combo.setCurrentIndex(idx)
                self.prop_kind_combo.blockSignals(was)
        self._update_labels()
        if emit:
            self.prop_options_changed.emit()

    def _set_prop_tool_mode(self, mode: PropToolMode) -> None:
        self._prop_tool_mode = mode
        if mode in self.prop_mode_buttons:
            self.prop_mode_buttons[mode].setChecked(True)
        self._update_prop_mode_visibility()
        self._update_labels()
        self.prop_tool_mode_changed.emit()

    def _on_prop_brush_changed(self, _val: int = 0) -> None:
        self._update_prop_mode_visibility()
        self._update_labels()
        self.prop_tool_mode_changed.emit()

    def _on_clear_prop_zones_or_erases(self) -> None:
        if self._prop_tool_mode is PropToolMode.ERASE:
            self.clear_foliage_erases_requested.emit()
        else:
            self.clear_prop_zones_requested.emit()

    def _update_prop_mode_visibility(self, *, select_mode: bool = False, zone_drawing: bool = False) -> None:
        mode = PropToolMode.PLACE if select_mode else self._prop_tool_mode
        self._prop_mode_seg.setVisible(not select_mode)
        self._prop_mode_divider.setVisible(not select_mode)
        for btn in self.prop_mode_buttons.values():
            btn.setVisible(not select_mode)
        is_place = mode is PropToolMode.PLACE
        is_spray = mode is PropToolMode.SPRAY
        is_erase = mode is PropToolMode.ERASE
        is_zone = mode is PropToolMode.ZONE
        self.prop_kind_combo.setVisible(is_place or is_spray)
        self.prop_picker_button.setVisible(is_place or is_spray)
        self.blender_prefabs_button.setVisible(is_place and not select_mode)
        self.prop_variant_button.setVisible(is_place)
        self.prop_zone_kind_combo.setVisible(is_zone)
        self.prop_brush_radius_slider.setVisible(is_spray or is_erase)
        show_density = is_spray or (is_zone and self.prop_zone_kind is not PropZoneKind.EXCLUSION)
        self.prop_mix_button.setVisible(show_density)
        self.prop_density_slider.setVisible(show_density)
        self.finish_prop_zone_button.setVisible(is_zone and zone_drawing)
        self.clear_prop_zones_button.setVisible(is_zone or is_erase)
        self.clear_prop_zones_button.setText("Reset Erases" if is_erase else "Reset Zones")
        for w in (
            self._prop_transform_divider, self.rot_m45, self.rot_m15, self.prop_yaw_slider,
            self.rot_p15, self.rot_p45, self.prop_z_slider, self.prop_ground_button,
        ):
            w.setVisible(is_place)

    @property
    def plot_radius_hu(self) -> float:
        return float(self.plot_radius_slider.value() * 128)

    @property
    def plot_faction(self) -> Faction | None:
        return self.plot_faction_combo.currentData()

    @property
    def prop_kind_id(self) -> str:
        return str(self.prop_kind_combo.currentData() or "tree")

    @property
    def prop_variant(self) -> int:
        return self._prop_variant

    @property
    def prop_yaw_degrees(self) -> float:
        return self._prop_yaw

    @property
    def prop_z_offset_hu(self) -> float:
        return self._prop_z_offset

    # ------------------------------------------------------------ Route accessors
    @property
    def route_width_slider(self):
        if not self.selection_bar.route_inspector.isHidden():
            return self.selection_bar.route_inspector.width_slider
        return self._curve_route_width_slider

    @property
    def bend_radius_hu(self) -> float:
        return float(self.bend_radius_slider.value() * 256)

    @property
    def route_width_hu(self) -> float:
        return self._route_width_hu

    def set_route_width(self, width_hu: float) -> None:
        self._route_width_hu = max(1.0, float(width_hu))
        step = max(
            self._curve_route_width_slider.minimum(),
            min(self._curve_route_width_slider.maximum(), round(self._route_width_hu / 64.0)),
        )
        was_blocked = self._curve_route_width_slider.blockSignals(True)
        self._curve_route_width_slider.setValue(step)
        self._curve_route_width_slider.blockSignals(was_blocked)
        self._curve_route_width_slider.set_display_text("Width", f"{self._route_width_hu:g}")
        if not self.selection_bar.route_inspector.isHidden():
            self.selection_bar.route_inspector.set_width_display(self._route_width_hu)

    def _on_route_width_slider_changed(self, value: int) -> None:
        self._route_width_hu = float(value * 64)
        self._curve_route_width_slider.set_display_text("Width", f"{self._route_width_hu:.0f}")
        if self._curve_route_width_slider.isSliderDown():
            self.route_width_previewed.emit(self._route_width_hu)
        else:
            self.route_width_committed.emit(self._route_width_hu)

    def _on_route_width_slider_released(self) -> None:
        self._route_width_hu = float(self._curve_route_width_slider.value() * 64)
        self._curve_route_width_slider.set_display_text("Width", f"{self._route_width_hu:.0f}")
        self.route_width_committed.emit(self._route_width_hu)

    # ------------------------------------------------------------ Walkability & MapZone accessors
    @property
    def walkability_brush_mode(self) -> str:
        return self._walkability_mode

    @property
    def walkability_zone_kind(self) -> MapZoneKind:
        data = self.walkability_zone_kind_combo.currentData()
        if isinstance(data, MapZoneKind):
            return data
        if isinstance(data, str):
            try:
                return MapZoneKind(data)
            except ValueError:
                pass
        return MapZoneKind.CLIP_ALL

    @property
    def walkability_draw_shape(self) -> str:
        if self._vmf_mode or self.walkability_zone_kind is not MapZoneKind.CLIP_ALL:
            return "polygon" if self._walkability_shape == "polygon" else "box"
        return self._walkability_shape

    @property
    def walkability_zone_team(self) -> str:
        return self._walkability_zone_team

    @property
    def walkability_zone_damage(self) -> int:
        return int(self._walkability_zone_damage)

    @property
    def walkability_nav_tags(self) -> str:
        return self.walkability_nav_tags_edit.text().strip()

    @property
    def walkability_raise_cliff(self) -> bool:
        return bool(
            (not self._vmf_mode)
            and self.walkability_zone_kind is MapZoneKind.CLIP_ALL
            and self.walkability_draw_shape == "brush"
            and self.walkability_cliff_button.isChecked()
        )

    @property
    def walkability_radius_hu(self) -> float:
        return float(self.walkability_radius_slider.value() * 128)

    def adjust_walkability_radius(self, delta_steps: int) -> None:
        self.walkability_radius_slider.setValue(
            max(self.walkability_radius_slider.minimum(), min(self.walkability_radius_slider.maximum(), self.walkability_radius_slider.value() + delta_steps))
        )

    def set_walkability_auto_checked(self, enabled: bool) -> None:
        was = self.walkability_auto_button.blockSignals(True)
        self.walkability_auto_button.setChecked(bool(enabled))
        self.walkability_auto_button.blockSignals(was)

    def _sync_walkability_subcontrols(self, *, map_zone_drawing: bool = False) -> None:
        mode = self._walkability_mode
        kind = self.walkability_zone_kind
        spec = map_zone_spec(kind)
        allow_brush = can_use_walkability_brush_in_mode(self._vmf_mode, kind)
        self.walkability_shape_buttons["brush"].setVisible(allow_brush)
        if not allow_brush and self._walkability_shape == "brush":
            self._walkability_shape = "box"
        if self._walkability_shape in self.walkability_shape_buttons:
            self.walkability_shape_buttons[self._walkability_shape].setChecked(True)

        adding = mode == "block"
        self.walkability_zone_kind_combo.setVisible(mode != "toggle")
        self._walkability_shape_seg.setVisible(adding)
        show_radius = (mode == "unblock") or (adding and self.walkability_draw_shape == "brush")
        self.walkability_radius_slider.setVisible(show_radius)
        self.walkability_team_button.setVisible(adding and spec.supports_team)
        self.walkability_damage_button.setVisible(adding and kind is MapZoneKind.TRIGGER_HURT)
        self.walkability_nav_tags_edit.setVisible(
            adding and kind in (MapZoneKind.NAV_AVOID, MapZoneKind.NAV_PREFER)
        )
        self.walkability_cliff_button.setVisible(adding and allow_brush and self.walkability_draw_shape == "brush")
        self.finish_map_zone_button.setVisible(adding and self.walkability_draw_shape == "polygon" and map_zone_drawing)
        self._refresh_walkability_chip_labels()

    def _refresh_walkability_chip_labels(self) -> None:
        kind = self.walkability_zone_kind
        team = self._walkability_zone_team
        if kind is MapZoneKind.INFANTRY_RESTRICT:
            text = "Allow: None" if team == "ALL" else f"Allow: {team} Only"
        else:
            text = f"Team: {team.title() if team == 'ALL' else team}"
        self.walkability_team_button.setText(text)
        self.walkability_damage_button.setText(f"{self._walkability_zone_damage} DMG")

    def _on_walkability_zone_kind_changed(self, _index: int = 0) -> None:
        self._sync_walkability_subcontrols()
        self._update_labels()
        self.walkability_options_changed.emit()

    def _set_walkability_shape(self, shape: str) -> None:
        self._walkability_shape = shape
        self._sync_walkability_subcontrols()
        self._update_labels()
        self.walkability_options_changed.emit()

    def _cycle_walkability_zone_team(self) -> None:
        idx = self._ZONE_TEAM_CYCLE.index(self._walkability_zone_team) if self._walkability_zone_team in self._ZONE_TEAM_CYCLE else 0
        self._walkability_zone_team = self._ZONE_TEAM_CYCLE[(idx + 1) % len(self._ZONE_TEAM_CYCLE)]
        self._refresh_walkability_chip_labels()
        self.walkability_options_changed.emit()

    def _cycle_walkability_zone_damage(self) -> None:
        idx = self._ZONE_DAMAGE_CYCLE.index(self._walkability_zone_damage) if self._walkability_zone_damage in self._ZONE_DAMAGE_CYCLE else 2
        self._walkability_zone_damage = self._ZONE_DAMAGE_CYCLE[(idx + 1) % len(self._ZONE_DAMAGE_CYCLE)]
        self._refresh_walkability_chip_labels()
        self.walkability_options_changed.emit()

    def _set_walkability_brush_mode(self, mode: str) -> None:
        self._walkability_mode = mode
        if mode in self.walkability_buttons:
            self.walkability_buttons[mode].setChecked(True)
        self._sync_walkability_subcontrols()
        self._update_labels()
        self.walkability_options_changed.emit()

    @property
    def walkability_vmf_full_height(self) -> bool:
        return bool(self.walkability_full_height_button.isChecked())

    def _on_walkability_full_height_toggled(self, checked: bool) -> None:
        self.walkability_full_height_button.setText("Full Height" if checked else "Roof → Sky")
        self._update_labels()
        self.walkability_options_changed.emit()

    def _on_walkability_radius_changed(self, _value: int) -> None:
        self._update_labels()
        self.walkability_options_changed.emit()

    # ------------------------------------------------------------ Nudge & sync helpers
    def adjust_sculpt_radius(self, delta_steps: int) -> None:
        self.radius_slider.setValue(
            max(self.radius_slider.minimum(), min(self.radius_slider.maximum(), self.radius_slider.value() + delta_steps))
        )

    def adjust_bend_radius(self, delta_steps: int) -> None:
        self.bend_radius_slider.setValue(
            max(self.bend_radius_slider.minimum(), min(self.bend_radius_slider.maximum(), self.bend_radius_slider.value() + delta_steps))
        )

    def rotate_prop_yaw(self, delta_degrees: float) -> None:
        self._prop_yaw = (self._prop_yaw + delta_degrees) % 360.0
        self._sync_prop_sliders()
        self.prop_options_changed.emit()

    def set_prop_values(
        self,
        kind_id: str,
        variant: int,
        yaw_degrees: float,
        z_offset_hu: float,
        *,
        model_path: str | None = None,
    ) -> None:
        idx = self.prop_kind_combo.findData(kind_id)
        if idx >= 0:
            was_blocked = self.prop_kind_combo.blockSignals(True)
            self.prop_kind_combo.setCurrentIndex(idx)
            self.prop_kind_combo.blockSignals(was_blocked)
        self._prop_variant = int(variant)
        self._prop_yaw = float(yaw_degrees) % 360.0
        self._prop_z_offset = float(z_offset_hu)
        self._prop_model_path = model_path
        self._sync_prop_sliders()
        self.prop_display_changed.emit()

    def _cycle_prop_variant(self) -> None:
        self._prop_model_path = None
        self._prop_variant = (self._prop_variant + 1) % variant_slot_count(self.prop_kind_id)
        self._update_labels()
        self.prop_options_changed.emit()

    def _sync_prop_sliders(self) -> None:
        for slider, value in (
            (self.prop_yaw_slider, round(self._prop_yaw / 15.0) % 24),
            (self.prop_z_slider, round(self._prop_z_offset / 8.0)),
        ):
            was_blocked = slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(was_blocked)
        self._update_labels()

    def _on_prop_yaw_changed(self, value: int) -> None:
        self._prop_yaw = float(value * 15)
        self._update_labels()
        self.prop_options_changed.emit()

    def _on_prop_z_changed(self, value: int) -> None:
        self._prop_z_offset = float(value * 8)
        self._sync_prop_sliders()
        self.prop_options_changed.emit()

    def _on_prop_kind_changed(self) -> None:
        self._prop_model_path = None
        self._update_labels()
        self.prop_options_changed.emit()

    def _on_bend_radius_changed(self, _value: int) -> None:
        self._update_labels()
        self.bend_radius_changed.emit(self.bend_radius_hu)

    def _set_sculpt_kind(self, kind: SculptKind) -> None:
        self._vmf_alpha_mode = None
        self._sculpt_kind = kind
        self.sculpt_buttons[kind].setChecked(True)
        if kind is SculptKind.RAMP:
            self.strength_slider.blockSignals(True)
            self.strength_slider.setValue(self.strength_slider.maximum())
            self.strength_slider.blockSignals(False)
        self._update_labels()
        self.sculpt_changed.emit()

    def _set_vmf_alpha_mode(self, mode: str) -> None:
        self._vmf_alpha_mode = mode
        self._update_labels()
        self.sculpt_changed.emit()

    def sync_sculpt_options_from(self, other: "MapToolOptionsBar") -> None:
        """Mirror sculpt, texture-paint, walkability, and prop tool options from another view without signals."""

        self._sculpt_kind = other._sculpt_kind
        self.set_sculpt_falloff(other._sculpt_falloff, emit=False)
        self.set_reground_props_checked(other.reground_props_button.isChecked())
        self._vmf_alpha_mode = other._vmf_alpha_mode
        if self._vmf_alpha_mode == "alpha_raise":
            self.alpha_raise_button.setChecked(True)
        elif self._vmf_alpha_mode == "alpha_lower":
            self.alpha_lower_button.setChecked(True)
        else:
            self.sculpt_buttons[self._sculpt_kind].setChecked(True)
        for dst, src in (
            (self.radius_slider, other.radius_slider),
            (self.strength_slider, other.strength_slider),
            (self.paint_radius_slider, other.paint_radius_slider),
            (self.paint_strength_slider, other.paint_strength_slider),
            (self.prop_brush_radius_slider, other.prop_brush_radius_slider),
            (self.prop_density_slider, other.prop_density_slider),
            (self.structure_yaw_slider, other.structure_yaw_slider),
            (self.structure_length_slider, other.structure_length_slider),
            (self.structure_width_slider, other.structure_width_slider),
            (self.structure_height_slider, other.structure_height_slider),
        ):
            blocked = dst.blockSignals(True)
            dst.setValue(src.value())
            dst.blockSignals(blocked)
        self._structure_kind = other._structure_kind
        if self._structure_kind in self.structure_kind_buttons:
            self.structure_kind_buttons[self._structure_kind].setChecked(True)
        self._texture_paint_mode = other._texture_paint_mode
        if self._texture_paint_mode in self.texture_paint_buttons:
            self.texture_paint_buttons[self._texture_paint_mode].setChecked(True)
        self._prop_tool_mode = other._prop_tool_mode
        if self._prop_tool_mode in self.prop_mode_buttons:
            self.prop_mode_buttons[self._prop_tool_mode].setChecked(True)
        self._prop_model_path = other._prop_model_path
        z_blocked = self.prop_zone_kind_combo.blockSignals(True)
        self.prop_zone_kind_combo.setCurrentIndex(other.prop_zone_kind_combo.currentIndex())
        self.prop_zone_kind_combo.blockSignals(z_blocked)
        if other.route_track_options.controller is not None:
            self.route_track_options.bind_controller(other.route_track_options.controller)
        if other.base_starter_options.controller is not None:
            self.base_starter_options.bind_controller(other.base_starter_options.controller)
        self.sync_walkability_options_from(other)
        self._update_prop_mode_visibility()
        self._update_labels()

    def sync_walkability_options_from(self, other: "MapToolOptionsBar") -> None:
        """Mirror Zones tool kind, action, shape, team, damage, size, and toggles without emitting signals."""

        self._walkability_mode = other._walkability_mode
        self._walkability_shape = other._walkability_shape
        self._walkability_zone_team = other._walkability_zone_team
        self._walkability_zone_damage = other._walkability_zone_damage
        zk_blocked = self.walkability_zone_kind_combo.blockSignals(True)
        self.walkability_zone_kind_combo.setCurrentIndex(other.walkability_zone_kind_combo.currentIndex())
        self.walkability_zone_kind_combo.blockSignals(zk_blocked)
        if self._walkability_mode in self.walkability_buttons:
            self.walkability_buttons[self._walkability_mode].setChecked(True)
        cliff_blocked = self.walkability_cliff_button.blockSignals(True)
        self.walkability_cliff_button.setChecked(other.walkability_cliff_button.isChecked())
        self.walkability_cliff_button.blockSignals(cliff_blocked)
        fh_blocked = self.walkability_full_height_button.blockSignals(True)
        fh_checked = other.walkability_full_height_button.isChecked()
        self.walkability_full_height_button.setChecked(fh_checked)
        self.walkability_full_height_button.setText("Full Height" if fh_checked else "Roof → Sky")
        self.walkability_full_height_button.blockSignals(fh_blocked)
        nt_blocked = self.walkability_nav_tags_edit.blockSignals(True)
        self.walkability_nav_tags_edit.setText(other.walkability_nav_tags_edit.text())
        self.walkability_nav_tags_edit.blockSignals(nt_blocked)
        blocked = self.walkability_radius_slider.blockSignals(True)
        self.walkability_radius_slider.setValue(other.walkability_radius_slider.value())
        self.walkability_radius_slider.blockSignals(blocked)
        self.set_walkability_auto_checked(other.walkability_auto_button.isChecked())
        self.clear_walkability_button.setEnabled(other.clear_walkability_button.isEnabled())
        self._sync_walkability_subcontrols()
        self._update_labels()

    def _update_labels(self) -> None:
        self.radius_slider.set_display_text("Size", f"{self.sculpt_radius_hu:.0f}")
        self.walkability_radius_slider.set_display_text("Size", f"{self.walkability_radius_hu:.0f}")
        if self._vmf_alpha_mode == "alpha_raise":
            self.strength_slider.set_display_text("Alpha", f"+{self.strength_slider.value() * 5}%")
        elif self._vmf_alpha_mode == "alpha_lower":
            self.strength_slider.set_display_text("Alpha", f"-{self.strength_slider.value() * 5}%")
        elif self._sculpt_kind in (SculptKind.FLATTEN, SculptKind.SMOOTH, SculptKind.RAMP):
            self.strength_slider.set_display_text("Blend", f"{self.sculpt_strength:.0%}")
        elif self._sculpt_kind is SculptKind.ROUGHEN:
            self.strength_slider.set_display_text("Relief", f"±{self.sculpt_strength:.0f}")
        elif self._sculpt_kind is SculptKind.LOWER:
            self.strength_slider.set_display_text("Depth", f"-{self.sculpt_strength:.0f}")
        else:
            self.strength_slider.set_display_text("Height", f"+{self.sculpt_strength:.0f}")

        self.paint_radius_slider.set_display_text("Size", f"{self.texture_paint_radius_hu:.0f}")
        self.paint_strength_slider.set_display_text("Strength", f"{self.texture_paint_strength:.0%}")
        self.prop_brush_radius_slider.set_display_text("Brush", f"{self.prop_brush_radius_hu:.0f}")
        self.prop_density_slider.set_display_text("Density", f"{self.prop_density:.1f}×")

        if self._prop_model_path:
            stem = self._prop_model_path.rsplit("/", 1)[-1]
            if stem.endswith(".mdl"):
                stem = stem[:-4]
            self.prop_picker_button.setText(f"3D: {stem[:14]}…" if len(stem) > 15 else f"3D: {stem}")
            self.prop_picker_button.setToolTip(
                f"Pinned audited model: {self._prop_model_path}\nClick to pick another or reset to Auto."
            )
        else:
            self.prop_picker_button.setText("Pick 3D…")
            self.prop_picker_button.setToolTip("Open searchable 3D VPK Prop Picker over all audited catalog models.")

        self.plot_radius_slider.set_display_text("Size", f"{self.plot_radius_hu:.0f}")
        self.prop_yaw_slider.set_display_text("Yaw", f"{self.prop_yaw_degrees:.0f}°")
        self.prop_z_slider.set_display_text("Z", f"{self.prop_z_offset_hu:+.0f}")
        self.structure_yaw_slider.set_display_text("Yaw", f"{self.structure_yaw_degrees:.0f}°")
        self.structure_length_slider.set_display_text("Len", f"{self.structure_length_hu:.0f}")
        self.structure_width_slider.set_display_text("Wid", f"{self.structure_width_hu:.0f}")
        self.structure_height_slider.set_display_text("Hgt", f"{self.structure_height_hu:.0f}")
        self._curve_route_width_slider.set_display_text("Width", f"{self._route_width_hu:g}")
        self.bend_radius_slider.set_display_text("Bend", f"{self.bend_radius_hu:.0f}")
        variant = self._prop_variant % variant_slot_count(self.prop_kind_id)
        self.prop_variant_button.setText(f"Style #{variant + 1}")

    def show_for_tool(
        self,
        tool: EditorTool,
        *,
        prop_selected: bool = False,
        structure_selected: bool = False,
        route_selected: bool = False,
        route_drawing: bool = False,
        can_finish_route: bool = True,
        prop_zone_drawing: bool = False,
        can_finish_prop_zone: bool = False,
        map_zone_drawing: bool = False,
        can_finish_map_zone: bool = False,
        selection_label: str = "",
        selection_accent: str = "",
        selection_count: int = 0,
        can_delete: bool = False,
        selection_synced: bool = False,
        controller=None,
        selections: tuple = (),
        symmetry_mode: SymmetryMode = SymmetryMode.OFF,
        vmf_backend=None,
        vmf_selected_object_id: str | None = None,
        vmf_selected_object_ids: tuple[str, ...] = (),
        starter_building_boxes: dict[str, object] | None = None,
    ) -> None:
        show_sculpt = tool is EditorTool.SCULPT
        show_paint = tool is EditorTool.TEXTURE_PAINT
        show_walkability = tool is EditorTool.WALKABILITY_ZONE
        show_plot = tool is EditorTool.BUILD_PLOT
        show_mprefab_place = (tool is EditorTool.PROP) and bool(self.mprefab_placement_chip.active_asset_id)
        show_prop = (not self._vmf_mode) and (not show_mprefab_place) and (tool is EditorTool.PROP or (tool is EditorTool.SELECT and prop_selected))
        show_structure = (not self._vmf_mode) and (
            tool is EditorTool.STRUCTURE or (tool is EditorTool.SELECT and structure_selected)
        )
        is_route_tool = tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE, EditorTool.CURVE_ROUTE)
        show_curve_controls = (not self._vmf_mode) and (
            tool is EditorTool.CURVE_ROUTE or (tool is EditorTool.SELECT and route_selected)
        )
        show_finish = route_drawing and tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE)
        show_road_tracks = (not self._vmf_mode) and is_route_tool
        show_route = show_curve_controls or show_finish or show_road_tracks
        show_building_visualizer = tool is EditorTool.BUILDING_VISUALIZER
        show_artillery_range = tool is EditorTool.ARTILLERY_RANGE
        is_base_starter_ctx, base_starter_faction = resolve_base_starter_context(tool, selections)
        show_base_starter = (not self._vmf_mode) and is_base_starter_ctx
        show_vmf_base = self._vmf_mode and tool in (EditorTool.BE_BASE, EditorTool.NF_BASE)
        show_vmf_strip = (not show_mprefab_place) and sync_vmf_tool_options_strip(
            self,
            tool,
            vmf_backend=vmf_backend,
            vmf_selected_object_id=vmf_selected_object_id,
            vmf_selected_object_ids=vmf_selected_object_ids,
        )

        has_tool_controls = any((
            show_sculpt, show_paint, show_walkability, show_plot,
            show_prop, show_mprefab_place, show_structure, show_route,
            show_base_starter, show_vmf_base, show_vmf_strip,
            show_building_visualizer, show_artillery_range,
        ))
        if controller is not None:
            self.route_track_options.bind_controller(controller)
            self.base_starter_options.bind_controller(controller)
            if self._vmf_mode and vmf_backend is not None:
                self.clear_paint_button.setEnabled(sync_vmf_paint_clear_enabled(vmf_backend))
            else:
                self.clear_paint_button.setEnabled(
                    bool(controller.state.textures is not None and controller.state.textures.paint_strokes)
                )
            self.selection_bar.sync_selection(
                tool,
                controller,
                selections,
                symmetry_mode=symmetry_mode,
                vmf_backend=vmf_backend,
                vmf_selected_object_id=vmf_selected_object_id,
                vmf_selected_object_ids=vmf_selected_object_ids,
                has_extra_tool_controls=has_tool_controls,
                starter_building_boxes=starter_building_boxes,
            )
        elif not selection_synced:
            self.selection_bar.sync_legacy_selection(
                tool,
                selection_label=selection_label,
                selection_accent=selection_accent,
                selection_count=selection_count,
                can_delete=can_delete,
                has_extra_tool_controls=has_tool_controls,
            )
        if show_base_starter:
            self.base_starter_options.set_context(
                faction=base_starter_faction,
                symmetry_mode=symmetry_mode,
            )
        if show_vmf_base:
            self.vmf_base_options.set_context(
                faction=base_starter_faction,
                backend=vmf_backend,
            )
        self.base_starter_options.setVisible(show_base_starter)
        self.vmf_base_options.setVisible(show_vmf_base)
        self._base_starter_divider.setVisible(
            (show_base_starter or show_vmf_base) and (not self.selection_bar.inline_container.isHidden())
        )

        self.prop_kind_combo.setToolTip(
            "Replace the selected prop(s) with this model type."
            if tool is EditorTool.SELECT
            else "Choose the prop model type to place or spray."
        )
        if show_prop:
            self._update_prop_mode_visibility(
                select_mode=(tool is EditorTool.SELECT),
                zone_drawing=prop_zone_drawing,
            )
            self.finish_prop_zone_button.setEnabled(bool(can_finish_prop_zone))
        self.finish_route_button.setVisible(show_finish)
        self.finish_route_button.setEnabled(show_finish and bool(can_finish_route))
        inline_route_visible = not self.selection_bar.route_inspector.isHidden()
        self._curve_route_width_slider.setVisible(
            show_curve_controls and route_selected and not inline_route_visible
        )
        self.bend_radius_slider.setVisible(show_curve_controls and (tool is EditorTool.CURVE_ROUTE))
        self.simplify_route_button.setVisible(show_curve_controls)
        self.simplify_route_button.setEnabled(route_selected)
        self._route_track_divider.setVisible(show_road_tracks and (show_finish or show_curve_controls))
        self.route_track_options.setVisible(show_road_tracks)

        if show_walkability:
            self._sync_walkability_subcontrols(map_zone_drawing=map_zone_drawing)
            self.finish_map_zone_button.setEnabled(bool(can_finish_map_zone))
        self.sculpt_container.setVisible(show_sculpt)
        self.texture_paint_container.setVisible(show_paint)
        self.walkability_container.setVisible(show_walkability)
        self.plot_container.setVisible(show_plot)
        self.prop_container.setVisible(show_prop)
        self.mprefab_placement_chip.setVisible(show_mprefab_place)
        self.structure_container.setVisible(show_structure)
        self.route_container.setVisible(show_route)
        self.base_starter_container.setVisible(show_base_starter or show_vmf_base)
        self.building_visualizer_widget.setVisible(show_building_visualizer)
        self.artillery_range_widget.setVisible(show_artillery_range)

        has_any_active = has_tool_controls or self.selection_bar.has_any_visible()
        update_tool_options_idle_hint(self, tool, has_any_active=has_any_active)
        self.setVisible(True)
        self._apply_responsive_density()
        self._strip.updateGeometry()

    def _apply_responsive_density(self) -> None:
        apply_tool_options_responsive_density(self)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().resizeEvent(event)
        self._apply_responsive_density()


__all__ = [
    "MapToolOptionsBar",
    "texture_paint_labels_for_style",
]
