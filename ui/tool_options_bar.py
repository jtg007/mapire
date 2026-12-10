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
from core.scene import has_displacement_alpha_deltas
from source.prop_catalog import variant_slot_count

from .branding import BE_BLUE
from .artillery_range_tool import ArtilleryRangeOptionsWidget
from .base_starter_options import (
    BaseStarterOptionsWidget,
    VmfBaseOptionsWidget,
    resolve_base_starter_context,
)
from .building_visualizer_tool import BuildingVisualizerOptionsWidget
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
    route_track_options_changed = Signal()
    base_starter_options_changed = Signal()
    vmf_base_building_requested = Signal(str)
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

        for container in (
            self.sculpt_container,
            self.texture_paint_container,
            self.walkability_container,
            self.plot_container,
            self.prop_container,
            self.structure_container,
            self.route_container,
            self.base_starter_container,
            self.building_visualizer_widget,
            self.artillery_range_widget,
        ):
            self._strip_layout.addWidget(container, 0, Qt.AlignmentFlag.AlignVCenter)
        self._strip_layout.addStretch(1)

        self._scroll.setWidget(self._strip)
        self._outer.addWidget(self._scroll, 1, Qt.AlignmentFlag.AlignVCenter)

        self._outer.addWidget(self.selection_bar.actions_divider, 0, Qt.AlignmentFlag.AlignVCenter)
        self._outer.addWidget(self.selection_bar.actions_container, 0, Qt.AlignmentFlag.AlignVCenter)

        self._update_prop_mode_visibility()
        self._update_labels()
        self.setVisible(False)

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

    @property
    def delete_selection_button(self) -> QPushButton:
        return self.selection_bar.delete_selection_button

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
        self.sculpt_container = QWidget(self._strip)
        layout = QHBoxLayout(self.sculpt_container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._sculpt_kind = SculptKind.RAISE
        self._sculpt_falloff = SculptFalloff.SOFT
        self._vmf_mode = False
        self._vmf_alpha_mode: str | None = None
        self.sculpt_buttons: dict[SculptKind, QToolButton] = {}
        self.sculpt_falloff_buttons: dict[SculptFalloff, QToolButton] = {}

        seg, seg_l = segment_group_frame(self.sculpt_container)
        self._sculpt_seg = seg
        group = QButtonGroup(self)
        group.setExclusive(True)
        for kind, title, icon_name, tip in (
            (SculptKind.RAISE, "Raise", "sculpt_raise", "Raise terrain smoothly under the brush."),
            (SculptKind.LOWER, "Lower", "sculpt_lower", "Lower terrain smoothly under the brush."),
            (SculptKind.FLATTEN, "Flatten", "sculpt_flatten", "Level terrain smoothly toward the starting click height."),
            (SculptKind.SMOOTH, "Smooth", "sculpt_smooth", "Soften sharp ridges and bumps under the brush."),
            (SculptKind.PLATEAU, "Plateau", "sculpt_plateau", "Build a flat-topped plateau with a smooth outer ramp (works on land and lifts cleanly above water)."),
            (SculptKind.RAMP, "Ramp", "sculpt_ramp", "Click A and drag to B to grade a laterally level, tank-drivable ramp with C2 side embankments (green <= 20°, yellow 20-28°, red > 28°)."),
            (SculptKind.ROUGHEN, "Roughen", "sculpt_roughen", "Add deterministic symmetric fBm micro-relief bumps & hollows under the brush."),
            (SculptKind.CLIFF, "Cliff", "sculpt_cliff", "Draw a directed line to carve a sharp emp_flat-style cliff escarpment (left side elevated, right side floor)."),
        ):
            btn = self._make_segment_btn(seg, title, icon_name, tip)
            btn.clicked.connect(lambda _c=False, k=kind: self._set_sculpt_kind(k))
            group.addButton(btn)
            seg_l.addWidget(btn)
            self.sculpt_buttons[kind] = btn
        self.sculpt_buttons[SculptKind.RAISE].setChecked(True)

        self.alpha_raise_button = self._make_segment_btn(
            seg, "Blend +", "blend_plus", "Paint VMF displacement blend alpha toward layer 2 (e.g. sand/dirt/rock)."
        )
        self.alpha_raise_button.clicked.connect(lambda _c=False: self._set_vmf_alpha_mode("alpha_raise"))
        group.addButton(self.alpha_raise_button)
        seg_l.addWidget(self.alpha_raise_button)

        self.alpha_lower_button = self._make_segment_btn(
            seg, "Blend -", "blend_minus", "Paint VMF displacement blend alpha back toward layer 1."
        )
        self.alpha_lower_button.clicked.connect(lambda _c=False: self._set_vmf_alpha_mode("alpha_lower"))
        group.addButton(self.alpha_lower_button)
        seg_l.addWidget(self.alpha_lower_button)
        self.alpha_raise_button.setVisible(False)
        self.alpha_lower_button.setVisible(False)

        self.radius_slider = make_scrub_slider(
            self.sculpt_container, minimum=2, maximum=24, value=8, width=96,
            tooltip="Brush radius in Hammer units (drag, scroll, or [ / ]).", default_value=8,
        )
        self.radius_slider.valueChanged.connect(self._update_labels)

        self.strength_slider = make_scrub_slider(
            self.sculpt_container, minimum=1, maximum=20, value=8, width=104,
            tooltip="How strongly each brush stroke raises, lowers, flattens or smooths terrain (drag or scroll).",
            default_value=8,
        )
        self.strength_slider.valueChanged.connect(self._update_labels)

        self._falloff_divider = bar_divider(self.sculpt_container)
        self._falloff_seg, falloff_l = segment_group_frame(self.sculpt_container)
        falloff_group = QButtonGroup(self)
        falloff_group.setExclusive(True)
        for falloff, title, icon_name, tip in (
            (SculptFalloff.SOFT, "Soft", "falloff_soft", "Soft cosine-bell falloff for rolling hills and smooth edges."),
            (SculptFalloff.LINEAR, "Linear", "falloff_linear", "Linear cone falloff for straight, even slopes."),
            (SculptFalloff.SHARP, "Sharp", "falloff_sharp", "Sharp plateau-like falloff with crisp shoulders and edges."),
        ):
            fbtn = QToolButton(self._falloff_seg)
            fbtn.setObjectName("toolOptionSegment")
            fbtn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            fbtn.setIcon(selection_bar_icon(icon_name, 13))
            fbtn.setIconSize(QSize(13, 13))
            fbtn.setText(title)
            fbtn.setToolTip(tip)
            fbtn.setCheckable(True)
            fbtn.setFixedHeight(24)
            fbtn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            fbtn.clicked.connect(lambda _c=False, f=falloff: self.set_sculpt_falloff(f))
            falloff_group.addButton(fbtn)
            falloff_l.addWidget(fbtn)
            self.sculpt_falloff_buttons[falloff] = fbtn
        self.sculpt_falloff_buttons[SculptFalloff.SOFT].setChecked(True)

        self.reground_props_button = QToolButton(self.sculpt_container)
        self.reground_props_button.setObjectName("toolOptionChip")
        self.reground_props_button.setFixedHeight(26)
        self.reground_props_button.setText("Re-ground")
        self.reground_props_button.setCheckable(True)
        self.reground_props_button.setChecked(True)
        self.reground_props_button.setToolTip(
            "Automatically re-ground VMF props & entities inside sculpted terrain areas (preserves Z-offset, 1-Undo)."
        )
        self.reground_props_button.toggled.connect(self.auto_reground_toggled.emit)
        self.reground_props_button.setVisible(False)

        self.clear_sculpts_button = self._make_reset_btn(self.sculpt_container, "Remove all manual sculpt strokes.")
        self.clear_sculpts_button.clicked.connect(self.clear_sculpts_requested)

        for w in (
            seg, bar_divider(self.sculpt_container), self.radius_slider, self.strength_slider,
            self._falloff_divider, self._falloff_seg, self.reground_props_button,
            bar_divider(self.sculpt_container), self.clear_sculpts_button,
        ):
            layout.addWidget(w)

    def _build_texture_paint_section(self) -> None:
        self.texture_paint_container = QWidget(self._strip)
        layout = QHBoxLayout(self.texture_paint_container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(7)
        self._texture_paint_mode = TexturePaintMode.CLIFF_ROCK
        self.texture_paint_buttons: dict[TexturePaintMode, QToolButton] = {}

        seg, seg_l = segment_group_frame(self.texture_paint_container)
        group = QButtonGroup(self)
        group.setExclusive(True)
        for pmode, title, tip in (
            (TexturePaintMode.CLIFF_ROCK, "Cliff / Rock", "Paint cliff/rock blend texture onto terrain (no height rebuild)."),
            (TexturePaintMode.GRASS_FLOOR, "Grass / Floor", "Restore grass/floor layer over cliff rock or dirt."),
            (TexturePaintMode.DIRT_GRAVEL, "Dirt / Gravel", "Paint worn dirt/gravel/sand paths and aprons."),
            (TexturePaintMode.ERASE_PAINT, "Erase Paint", "Restore underlying procedural surface blend where painted."),
        ):
            is_erase = pmode is TexturePaintMode.ERASE_PAINT
            pbtn = self._make_segment_btn(
                seg, title, "erase" if is_erase else None, tip,
                swatch_hex=None if is_erase else PAINT_SWATCHES_BY_LABEL.get(title, "#7b8089"),
            )
            pbtn.clicked.connect(lambda _c=False, m=pmode: self._set_texture_paint_mode(m))
            group.addButton(pbtn)
            seg_l.addWidget(pbtn)
            self.texture_paint_buttons[pmode] = pbtn
        self.texture_paint_buttons[TexturePaintMode.CLIFF_ROCK].setChecked(True)

        self.paint_radius_slider = make_scrub_slider(
            self.texture_paint_container, minimum=2, maximum=24, value=6, width=112,
            tooltip="Texture paint brush radius in Hammer units (drag, scroll, or [ / ]).", default_value=6,
        )
        self.paint_radius_slider.valueChanged.connect(self._on_texture_paint_option_changed)

        self.paint_strength_slider = make_scrub_slider(
            self.texture_paint_container, minimum=2, maximum=20, value=17, width=124,
            tooltip="Opacity / blend strength of each paint stroke (drag or scroll).", default_value=17,
        )
        self.paint_strength_slider.valueChanged.connect(self._on_texture_paint_option_changed)

        self.auto_slope_blend_button = QPushButton("Auto-Slope", self.texture_paint_container)
        self.auto_slope_blend_button.setObjectName("toolOptionAction")
        self.auto_slope_blend_button.setFixedHeight(26)
        self.auto_slope_blend_button.setToolTip(
            "Automatically paint VMF displacement blend alpha from surface slope (1 Undo step)."
        )
        self.auto_slope_blend_button.clicked.connect(self.auto_slope_blend_requested)
        self.auto_slope_blend_button.setVisible(False)

        self.clear_paint_button = self._make_reset_btn(
            self.texture_paint_container,
            "Remove all manual texture paint strokes (1 Undo step).",
        )
        self.clear_paint_button.clicked.connect(self.clear_paint_requested)

        for w in (
            seg, bar_divider(self.texture_paint_container), self.paint_radius_slider, self.paint_strength_slider,
            self.auto_slope_blend_button, bar_divider(self.texture_paint_container), self.clear_paint_button,
        ):
            layout.addWidget(w)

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
            self.prop_kind_combo, self.prop_picker_button, self.prop_variant_button,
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
        self.route_track_options.track_options_changed.connect(self.route_track_options_changed)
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
        self.vmf_base_options.place_building_requested.connect(self.vmf_base_building_requested)
        self.vmf_base_options.setVisible(False)
        layout.addWidget(self._base_starter_divider, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.base_starter_options, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.vmf_base_options, 0, Qt.AlignmentFlag.AlignVCenter)

    _ZONE_TEAM_CYCLE: tuple[str, ...] = ("ALL", "BE", "NF")
    _ZONE_DAMAGE_CYCLE: tuple[int, ...] = (50, 100, 200, 500, 1000)

    def _build_walkability_section(self) -> None:
        self.walkability_container = QWidget(self._strip)
        layout = QHBoxLayout(self.walkability_container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._walkability_mode = "block"
        self._walkability_shape = "brush"
        self._walkability_zone_team = "ALL"
        self._walkability_zone_damage = DEFAULT_HURT_DAMAGE
        self.walkability_buttons: dict[str, QToolButton] = {}
        self.walkability_shape_buttons: dict[str, QToolButton] = {}

        # 1) Zone Type selector covering all 13 verified Empires & Bot zone kinds
        self.walkability_zone_kind_combo = QComboBox(self.walkability_container)
        self.walkability_zone_kind_combo.setObjectName("toolOptionCombo")
        self.walkability_zone_kind_combo.setFixedHeight(26)
        self.walkability_zone_kind_combo.setMinimumWidth(148)
        self.walkability_zone_kind_combo.setToolTip(
            "Select Zone Type: World Clips (Block All, Player Clip, Block Bullets), "
            "Empires Rules (Comm/Eng No-Build, No Mines, Infantry Restrict, Kill/Hazard, Vehicle Repair/Spawn), "
            "or Bot Navigation (Bot Avoid, Bot Prefer, Bot Block)."
        )
        for zkind in MAP_ZONE_KIND_ORDER:
            spec = MAP_ZONE_SPECS[zkind]
            self.walkability_zone_kind_combo.addItem(paint_swatch_icon(spec.color_hex, 11), spec.label, zkind)
            idx = self.walkability_zone_kind_combo.count() - 1
            self.walkability_zone_kind_combo.setItemData(idx, spec.description, Qt.ItemDataRole.ToolTipRole)
        self.walkability_zone_kind_combo.currentIndexChanged.connect(self._on_walkability_zone_kind_changed)

        # 2) Action segment (Block / Unblock / Toggle)
        seg, seg_l = segment_group_frame(self.walkability_container)
        group = QButtonGroup(self)
        group.setExclusive(True)
        for mode_key, title, icon_name, tip in (
            ("block", "Add", "block_add", "Paint or draw the selected Clip, Empires Gameplay, or Bot Nav zone."),
            ("unblock", "Erase", "erase", "Erase placed zones or painted block strokes (click a zone or drag to clear)."),
            ("toggle", "Toggle", "block_toggle", "Click any coloured plateau or basin to flip Blocked (red) ↔ Walkable (blue)."),
        ):
            w_btn = self._make_segment_btn(seg, title, icon_name, tip)
            w_btn.clicked.connect(lambda _c=False, m=mode_key: self._set_walkability_brush_mode(m))
            group.addButton(w_btn)
            seg_l.addWidget(w_btn)
            self.walkability_buttons[mode_key] = w_btn
        self.walkability_buttons["block"].setChecked(True)

        # 3) Shape segment (Brush / Box / Poly)
        self._walkability_shape_seg, shape_l = segment_group_frame(self.walkability_container)
        shape_group = QButtonGroup(self)
        shape_group.setExclusive(True)
        for skey, stitle, sicon, stip in (
            ("brush", "Brush", "prop_spray", "Freehand round brush (Block All clip or raised cliff on procedural terrain)."),
            ("box", "Box", "block_add", "Click and drag a clean axis-aligned rectangle zone."),
            ("polygon", "Poly", "prop_zone", "Click ≥3 vertices to draw an exact polygon zone (Double-click / Enter to close)."),
        ):
            s_btn = self._make_segment_btn(self._walkability_shape_seg, stitle, sicon, stip)
            s_btn.clicked.connect(lambda _c=False, s=skey: self._set_walkability_shape(s))
            shape_group.addButton(s_btn)
            shape_l.addWidget(s_btn)
            self.walkability_shape_buttons[skey] = s_btn
        self.walkability_shape_buttons["brush"].setChecked(True)

        self.walkability_radius_slider = make_scrub_slider(
            self.walkability_container, minimum=2, maximum=24, value=6, width=108,
            tooltip="Zone brush / erase radius in Hammer units (drag, scroll, or [ / ]).", default_value=6,
        )
        self.walkability_radius_slider.valueChanged.connect(self._on_walkability_radius_changed)

        # 4) Contextual Team, Damage, Cliff, and VMF Height chips
        self.walkability_team_button = QToolButton(self.walkability_container)
        self.walkability_team_button.setObjectName("toolOptionChip")
        self.walkability_team_button.setFixedHeight(26)
        self.walkability_team_button.setText("Team: All")
        self.walkability_team_button.setToolTip(
            "Cycle affected team (All → BE → NF). Automatically swaps BE ↔ NF under 2-way symmetry."
        )
        self.walkability_team_button.clicked.connect(self._cycle_walkability_zone_team)
        self.walkability_team_button.setVisible(False)

        self.walkability_damage_button = QToolButton(self.walkability_container)
        self.walkability_damage_button.setObjectName("toolOptionChip")
        self.walkability_damage_button.setFixedHeight(26)
        self.walkability_damage_button.setText(f"{DEFAULT_HURT_DAMAGE} DMG")
        self.walkability_damage_button.setToolTip("Cycle trigger_hurt damage per tick (50 / 100 / 200 / 500 / 1000).")
        self.walkability_damage_button.clicked.connect(self._cycle_walkability_zone_damage)
        self.walkability_damage_button.setVisible(False)

        self.walkability_nav_tags_edit = QLineEdit(self.walkability_container)
        self.walkability_nav_tags_edit.setObjectName("toolOptionInput")
        self.walkability_nav_tags_edit.setFixedHeight(24)
        self.walkability_nav_tags_edit.setFixedWidth(116)
        self.walkability_nav_tags_edit.setPlaceholderText("nav tags…")
        self.walkability_nav_tags_edit.setToolTip(
            "Optional space-separated Source 'tags' keyvalue for func_nav_avoid / func_nav_prefer (e.g. tank flank)."
        )
        self.walkability_nav_tags_edit.textChanged.connect(lambda _t="": self.walkability_options_changed.emit())
        self.walkability_nav_tags_edit.setVisible(False)

        self.walkability_cliff_button = QToolButton(self.walkability_container)
        self.walkability_cliff_button.setObjectName("toolOptionChip")
        self.walkability_cliff_button.setFixedHeight(26)
        self.walkability_cliff_button.setText("Raise Cliff")
        self.walkability_cliff_button.setCheckable(True)
        self.walkability_cliff_button.setChecked(False)
        self.walkability_cliff_button.setToolTip(
            "When checked, Block All brush strokes raise a steep physical cliff escarpment instead of an invisible tools/toolsclip barrier."
        )
        self.walkability_cliff_button.toggled.connect(lambda _c=False: self.walkability_options_changed.emit())

        self.finish_map_zone_button = QPushButton("Finish Zone", self.walkability_container)
        self.finish_map_zone_button.setObjectName("toolOptionPrimary")
        self.finish_map_zone_button.setIcon(option_bar_icon("check", 13, normal_color=INK_ACTIVE, active_color=INK_ACTIVE))
        self.finish_map_zone_button.setIconSize(QSize(13, 13))
        self.finish_map_zone_button.setFixedHeight(26)
        self.finish_map_zone_button.setToolTip("Close the active polygon zone (Enter / Double-click, requires ≥3 points).")
        self.finish_map_zone_button.clicked.connect(self.finish_map_zone_requested)
        self.finish_map_zone_button.setVisible(False)

        self.walkability_auto_button = QToolButton(self.walkability_container)
        self.walkability_auto_button.setObjectName("toolOptionChip")
        self.walkability_auto_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.walkability_auto_button.setIcon(option_bar_icon("auto_rim", 13, active_color="#e5e7eb"))
        self.walkability_auto_button.setIconSize(QSize(13, 13))
        self.walkability_auto_button.setFixedHeight(26)
        self.walkability_auto_button.setText("Auto rim")
        self.walkability_auto_button.setCheckable(True)
        self.walkability_auto_button.setChecked(True)
        self.walkability_auto_button.setToolTip(
            "Automatically block raised perimeter rims and plateaus. Turn off for 100% manual zones."
        )
        self.walkability_auto_button.clicked.connect(self.walkability_auto_toggled)

        self.walkability_full_height_button = QToolButton(self.walkability_container)
        self.walkability_full_height_button.setObjectName("toolOptionChip")
        self.walkability_full_height_button.setFixedHeight(26)
        self.walkability_full_height_button.setText("Roof → Sky")
        self.walkability_full_height_button.setCheckable(True)
        self.walkability_full_height_button.setChecked(False)
        self.walkability_full_height_button.setToolTip(
            "VMF zone vertical range: 'Roof → Sky' starts at the clicked roof/surface upward (rooms below stay open); "
            "'Full Height' spans from map floor to sky ceiling."
        )
        self.walkability_full_height_button.toggled.connect(self._on_walkability_full_height_toggled)
        self.walkability_full_height_button.setVisible(False)

        self.clear_walkability_button = self._make_reset_btn(
            self.walkability_container, "Remove all manual zone paints, overrides, and placed zones."
        )
        self.clear_walkability_button.clicked.connect(self.clear_walkability_requested)

        for w in (
            self.walkability_zone_kind_combo,
            bar_divider(self.walkability_container),
            seg,
            self._walkability_shape_seg,
            self.walkability_radius_slider,
            self.walkability_team_button,
            self.walkability_damage_button,
            self.walkability_nav_tags_edit,
            self.walkability_cliff_button,
            self.finish_map_zone_button,
            self.walkability_auto_button,
            self.walkability_full_height_button,
            bar_divider(self.walkability_container),
            self.clear_walkability_button,
        ):
            layout.addWidget(w)
        self._sync_walkability_subcontrols()

    def _build_structure_section(self) -> None:
        self.structure_container = QWidget(self._strip)
        layout = QHBoxLayout(self.structure_container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._structure_kind: StructureKind = StructureKind.BRIDGE
        self.structure_kind_buttons: dict[StructureKind, QToolButton] = {}

        seg, seg_l = segment_group_frame(self.structure_container)
        group = QButtonGroup(self)
        group.setExclusive(True)
        struct_icons = {
            StructureKind.BRIDGE: "struct_bridge",
            StructureKind.BUNKER: "struct_bunker",
            StructureKind.RETAINING_WALL: "struct_wall",
        }
        for skind in STRUCTURE_KIND_ORDER:
            spec = STRUCTURE_KIND_SPECS[skind]
            title = "Wall" if skind is StructureKind.RETAINING_WALL else spec.short_label
            sbtn = self._make_segment_btn(seg, title, struct_icons.get(skind, "struct_bridge"), spec.description)
            sbtn.clicked.connect(lambda _c=False, k=skind: self._set_structure_kind(k))
            group.addButton(sbtn)
            seg_l.addWidget(sbtn)
            self.structure_kind_buttons[skind] = sbtn
        self.structure_kind_buttons[StructureKind.BRIDGE].setChecked(True)

        self.structure_rot_m15 = QToolButton(self.structure_container)
        self.structure_rot_m15.setObjectName("toolOptionStepper")
        self.structure_rot_m15.setFixedHeight(26)
        self.structure_rot_m15.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.structure_rot_m15.setText("-15°")
        self.structure_rot_m15.setToolTip("Rotate structure 15° counter-clockwise (Q).")
        self.structure_rot_m15.clicked.connect(lambda: self.rotate_structure_yaw(-15.0))

        self.structure_yaw_slider = make_scrub_slider(
            self.structure_container, minimum=0, maximum=23, value=0, width=80,
            tooltip="Structure yaw rotation in degrees (drag, scroll, or Q / E).", default_value=0,
        )
        self.structure_yaw_slider.valueChanged.connect(self._on_structure_control_changed)

        self.structure_rot_p15 = QToolButton(self.structure_container)
        self.structure_rot_p15.setObjectName("toolOptionStepper")
        self.structure_rot_p15.setFixedHeight(26)
        self.structure_rot_p15.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.structure_rot_p15.setText("+15°")
        self.structure_rot_p15.setToolTip("Rotate structure 15° clockwise (E).")
        self.structure_rot_p15.clicked.connect(lambda: self.rotate_structure_yaw(15.0))

        self.structure_length_slider = make_scrub_slider(
            self.structure_container, minimum=2, maximum=32, value=12, width=92,
            tooltip="Structure length in Hammer units (drag or scroll).", default_value=12,
        )
        self.structure_length_slider.valueChanged.connect(self._on_structure_control_changed)

        self.structure_width_slider = make_scrub_slider(
            self.structure_container, minimum=2, maximum=32, value=14, width=92,
            tooltip="Structure width in Hammer units (drag or scroll).", default_value=14,
        )
        self.structure_width_slider.valueChanged.connect(self._on_structure_control_changed)

        self.structure_height_slider = make_scrub_slider(
            self.structure_container, minimum=4, maximum=32, value=10, width=92,
            tooltip="Structure height in Hammer units (drag or scroll).", default_value=10,
        )
        self.structure_height_slider.valueChanged.connect(self._on_structure_control_changed)

        for w in (
            seg, bar_divider(self.structure_container),
            self.structure_rot_m15, self.structure_yaw_slider, self.structure_rot_p15,
            bar_divider(self.structure_container),
            self.structure_length_slider, self.structure_width_slider, self.structure_height_slider,
        ):
            layout.addWidget(w)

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

    @property
    def reground_props_on_sculpt(self) -> bool:
        return bool(self.reground_props_button.isChecked())

    def set_reground_props_checked(self, enabled: bool) -> None:
        was = self.reground_props_button.blockSignals(True)
        self.reground_props_button.setChecked(bool(enabled))
        self.reground_props_button.blockSignals(was)

    @property
    def vmf_sculpt_mode(self) -> str:
        if self._vmf_alpha_mode is not None:
            return self._vmf_alpha_mode
        return {
            SculptKind.RAISE: "raise",
            SculptKind.LOWER: "lower",
            SculptKind.FLATTEN: "flatten",
            SculptKind.SMOOTH: "smooth",
            SculptKind.PLATEAU: "plateau",
            SculptKind.RAMP: "ramp",
            SculptKind.ROUGHEN: "roughen",
            SculptKind.CLIFF: "cliff",
        }.get(self._sculpt_kind, "raise")

    @property
    def vmf_sculpt_strength(self) -> float:
        mode = self.vmf_sculpt_mode
        if mode in ("flatten", "smooth", "ramp", "alpha_raise", "alpha_lower", "alpha_reset"):
            return float(self.strength_slider.value() * 5.0)
        return float(self.strength_slider.value() * 12.0)

    def set_vmf_mode(self, enabled: bool) -> None:
        self._vmf_mode = bool(enabled)
        self.alpha_raise_button.setVisible(self._vmf_mode)
        self.alpha_lower_button.setVisible(self._vmf_mode)
        self._falloff_divider.setVisible(True)
        self._falloff_seg.setVisible(True)
        self.reground_props_button.setVisible(self._vmf_mode)
        self.auto_slope_blend_button.setVisible(self._vmf_mode)
        self.plot_faction_combo.setVisible(not self._vmf_mode)
        self.propose_plots_button.setVisible(not self._vmf_mode)
        self._plot_divider.setVisible(not self._vmf_mode)
        for kind in (SculptKind.RAMP, SculptKind.ROUGHEN, SculptKind.CLIFF):
            btn = self.sculpt_buttons.get(kind)
            if btn is not None:
                btn.setVisible(True)
        if not self._vmf_mode and self._vmf_alpha_mode is not None:
            self._vmf_alpha_mode = None
            self.sculpt_buttons[self._sculpt_kind].setChecked(True)
        # Adapt Texture Paint buttons for VMF displacement blend alpha vs procedural splat painting
        dirt_btn = self.texture_paint_buttons.get(TexturePaintMode.DIRT_GRAVEL)
        if dirt_btn is not None:
            dirt_btn.setVisible(not self._vmf_mode)
        if self._vmf_mode:
            if self._texture_paint_mode is TexturePaintMode.DIRT_GRAVEL:
                self._texture_paint_mode = TexturePaintMode.CLIFF_ROCK
                self.texture_paint_buttons[TexturePaintMode.CLIFF_ROCK].setChecked(True)
            for pmode, title, tip in (
                (TexturePaintMode.CLIFF_ROCK, "Blend + (L2)", "Paint VMF displacement blend alpha toward layer 2."),
                (TexturePaintMode.GRASS_FLOOR, "Blend − (L1)", "Paint VMF displacement blend alpha back toward layer 1."),
                (TexturePaintMode.ERASE_PAINT, "Reset Alpha", "Restore original base VMF displacement blend alpha."),
            ):
                pbtn = self.texture_paint_buttons.get(pmode)
                if pbtn is not None:
                    pbtn.setText(title)
                    pbtn.setToolTip(tip)
        else:
            self._active_paint_label_key = None
            style = getattr(self, "_active_terrain_style", None)
            if style is not None:
                self.set_terrain_style(style, None)
            else:
                for pmode, title in (
                    (TexturePaintMode.CLIFF_ROCK, "Cliff / Rock"),
                    (TexturePaintMode.GRASS_FLOOR, "Grass / Floor"),
                    (TexturePaintMode.DIRT_GRAVEL, "Dirt / Gravel"),
                    (TexturePaintMode.ERASE_PAINT, "Erase Paint"),
                ):
                    pbtn = self.texture_paint_buttons.get(pmode)
                    if pbtn is not None:
                        pbtn.setText(title)
        self.walkability_buttons["toggle"].setVisible(not self._vmf_mode)
        self.walkability_auto_button.setVisible(not self._vmf_mode)
        self.walkability_full_height_button.setVisible(self._vmf_mode)
        if self._vmf_mode and self._walkability_mode == "toggle":
            self._walkability_mode = "block"
            self.walkability_buttons["block"].setChecked(True)
        self._sync_walkability_subcontrols()
        if self._vmf_mode:
            self._route_track_divider.setVisible(False)
            self.route_track_options.setVisible(False)
            self._base_starter_divider.setVisible(False)
            self.base_starter_container.setVisible(False)
        self._update_labels()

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
        allow_brush = (not self._vmf_mode) and (kind is MapZoneKind.CLIP_ALL)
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
        show_prop = (not self._vmf_mode) and (tool is EditorTool.PROP or (tool is EditorTool.SELECT and prop_selected))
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

        has_tool_controls = (
            show_sculpt
            or show_paint
            or show_walkability
            or show_plot
            or show_prop
            or show_structure
            or show_route
            or show_base_starter
            or show_vmf_base
            or show_building_visualizer
            or show_artillery_range
        )
        if controller is not None:
            self.route_track_options.bind_controller(controller)
            self.base_starter_options.bind_controller(controller)
            if self._vmf_mode and vmf_backend is not None:
                self.clear_paint_button.setEnabled(
                    has_displacement_alpha_deltas(getattr(vmf_backend, "overlay", None))
                )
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
        self.structure_container.setVisible(show_structure)
        self.route_container.setVisible(show_route)
        self.base_starter_container.setVisible(show_base_starter or show_vmf_base)
        self.building_visualizer_widget.setVisible(show_building_visualizer)
        self.artillery_range_widget.setVisible(show_artillery_range)

        self.setVisible(has_tool_controls or self.selection_bar.has_any_visible())
        self._apply_responsive_density()
        self._strip.updateGeometry()

    def _apply_responsive_density(self) -> None:
        """Switch dense segment labels to crisp icon-only pills on narrow viewports so bars stay scrollbar-free."""

        parent = self.parentWidget()
        w = parent.width() if (parent is not None and parent.width() > 0) else self.width()
        if w <= 0:
            return
        self.selection_bar.set_compact_actions(w < 1040)
        compact_sculpt = w < 900
        if compact_sculpt != self._compact_sculpt:
            self._compact_sculpt = compact_sculpt
            style = (
                Qt.ToolButtonStyle.ToolButtonIconOnly
                if compact_sculpt
                else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            )
            for btn in self.sculpt_buttons.values():
                btn.setToolButtonStyle(style)
                btn.setMinimumWidth(26 if compact_sculpt else 0)
                btn.setMaximumWidth(26 if compact_sculpt else 16777215)
                btn.updateGeometry()
            for fbtn in self.sculpt_falloff_buttons.values():
                fbtn.setToolButtonStyle(style)
                fbtn.setMinimumWidth(24 if compact_sculpt else 0)
                fbtn.setMaximumWidth(24 if compact_sculpt else 16777215)
                fbtn.updateGeometry()
            self.radius_slider.setFixedWidth(72 if compact_sculpt else 96)
            self.strength_slider.setFixedWidth(78 if compact_sculpt else 104)
            self.sculpt_container.layout().setSpacing(4 if compact_sculpt else 6)
            self.clear_sculpts_button.setText("" if compact_sculpt else "Reset")
            self.clear_sculpts_button.setMinimumWidth(28 if compact_sculpt else 0)
            self.clear_sculpts_button.setMaximumWidth(28 if compact_sculpt else 16777215)
            self.clear_sculpts_button.updateGeometry()
            self._sculpt_seg.layout().invalidate()
            self._sculpt_seg.adjustSize()
            self._falloff_seg.layout().invalidate()
            self._falloff_seg.adjustSize()
            self.sculpt_container.layout().invalidate()
            self.sculpt_container.adjustSize()
            self._strip_layout.invalidate()
            self._strip.adjustSize()

        compact_prop = w < 1040
        if compact_prop != self._compact_prop_modes:
            self._compact_prop_modes = compact_prop
            pstyle = (
                Qt.ToolButtonStyle.ToolButtonIconOnly
                if compact_prop
                else Qt.ToolButtonStyle.ToolButtonTextBesideIcon
            )
            for btn in self.prop_mode_buttons.values():
                btn.setToolButtonStyle(pstyle)
                btn.setMinimumWidth(28 if compact_prop else 0)
                btn.setMaximumWidth(28 if compact_prop else 16777215)
                btn.updateGeometry()
            self._prop_mode_seg.layout().invalidate()
            self._prop_mode_seg.adjustSize()
            self.prop_container.layout().invalidate()
            self.prop_container.adjustSize()
            self._strip_layout.invalidate()
            self._strip.adjustSize()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().resizeEvent(event)
        self._apply_responsive_density()


__all__ = [
    "MapToolOptionsBar",
    "texture_paint_labels_for_style",
]
