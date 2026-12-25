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
from core.stock_prop_scaling import (
    STOCK_PROP_SCALE_DEFAULT,
    STOCK_PROP_SCALE_STEP,
    quantize_stock_prop_scale,
)
from source.prop_catalog import variant_slot_count

from .branding import BE_BLUE
from .artillery_range_tool import ArtilleryRangeOptionsWidget
from .base_starter_options import (
    BaseStarterOptionsWidget,
    resolve_base_starter_context,
)
from .brush_tool_options import BrushToolOptionsStrip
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
    build_plot_section as build_tool_options_plot_section,
    build_prop_section as build_tool_options_prop_section,
    build_sculpt_section as build_tool_options_sculpt_section,
    build_structure_section as build_tool_options_structure_section,
    build_texture_paint_section as build_tool_options_texture_paint_section,
    build_walkability_section as build_tool_options_walkability_section,
    update_tool_options_idle_hint,
)
from .tool_options_state_sync import (
    build_base_starter_section as build_tool_options_base_starter_section,
    build_route_section as build_tool_options_route_section,
    show_tool_options_for_tool,
    sync_sculpt_options_from as sync_tool_options_sculpt_from,
    sync_walkability_options_from as sync_tool_options_walkability_from,
    update_tool_options_labels,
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
        self.brush_options_strip = BrushToolOptionsStrip(self._strip)
        self.brush_options_strip.setVisible(False)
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
            self.brush_options_strip,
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
        build_tool_options_plot_section(self)

    def _build_prop_section(self) -> None:
        build_tool_options_prop_section(self)

    def _build_route_section(self) -> None:
        build_tool_options_route_section(self)

    def _build_base_starter_section(self) -> None:
        build_tool_options_base_starter_section(self)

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
        self.prop_scale_slider.setVisible(is_place or is_spray)
        self.prop_scale_reset_button.setVisible(is_place or is_spray)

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

    @property
    def prop_scale(self) -> float:
        return float(getattr(self, "_prop_scale", STOCK_PROP_SCALE_DEFAULT))

    def set_prop_scale(self, scale: float, *, emit: bool = True) -> None:
        self._prop_scale = quantize_stock_prop_scale(scale)
        self._sync_prop_sliders()
        if emit:
            self.prop_options_changed.emit()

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
            (self.prop_scale_slider, round(self.prop_scale / STOCK_PROP_SCALE_STEP)),
        ):
            was_blocked = slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(was_blocked)
        self._update_labels()

    def _on_prop_scale_changed(self, value: int) -> None:
        self._prop_scale = quantize_stock_prop_scale(float(value) * STOCK_PROP_SCALE_STEP)
        self._update_labels()
        self.prop_options_changed.emit()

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
        sync_tool_options_sculpt_from(self, other)

    def sync_walkability_options_from(self, other: "MapToolOptionsBar") -> None:
        """Mirror Zones tool kind, action, shape, team, damage, size, and toggles without emitting signals."""
        sync_tool_options_walkability_from(self, other)

    def _update_labels(self) -> None:
        update_tool_options_labels(self, variant_slot_count_fn=variant_slot_count)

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
        show_tool_options_for_tool(
            self,
            tool,
            prop_selected=prop_selected,
            structure_selected=structure_selected,
            route_selected=route_selected,
            route_drawing=route_drawing,
            can_finish_route=can_finish_route,
            prop_zone_drawing=prop_zone_drawing,
            can_finish_prop_zone=can_finish_prop_zone,
            map_zone_drawing=map_zone_drawing,
            can_finish_map_zone=can_finish_map_zone,
            selection_label=selection_label,
            selection_accent=selection_accent,
            selection_count=selection_count,
            can_delete=can_delete,
            selection_synced=selection_synced,
            controller=controller,
            selections=selections,
            symmetry_mode=symmetry_mode,
            vmf_backend=vmf_backend,
            vmf_selected_object_id=vmf_selected_object_id,
            vmf_selected_object_ids=vmf_selected_object_ids,
            starter_building_boxes=starter_building_boxes,
        )

    def _apply_responsive_density(self) -> None:
        apply_tool_options_responsive_density(self)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().resizeEvent(event)
        self._apply_responsive_density()


__all__ = [
    "MapToolOptionsBar",
    "texture_paint_labels_for_style",
]
