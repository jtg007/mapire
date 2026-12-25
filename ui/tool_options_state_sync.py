"""Contextual state sync, label formatting, and section builders for ``MapToolOptionsBar``.

Behavior-neutral structural extraction from ``ui/tool_options_bar.py`` keeping
all tool-options modules cleanly under their line-count ratchets. Zero ``source.*`` imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

from core import SculptKind, SymmetryMode

from .base_starter_options import BaseStarterOptionsWidget, resolve_base_starter_context
from .project_controller import ProjectController
from .prop_brush_tool import PropToolMode
from .route_track_options import RouteTrackOptionsWidget
from .tool_option_icons import INK_ACTIVE, bar_divider, make_scrub_slider, option_bar_icon
from .tool_options_sections import update_tool_options_idle_hint
from .tools import EditorTool, SelectionKind
from .vmf_tool_options_strip import (
    VmfBaseOptionsWidget,
    sync_vmf_paint_clear_enabled,
    sync_vmf_tool_options_strip,
)

if TYPE_CHECKING:
    from .tool_options_bar import MapToolOptionsBar


def build_route_section(bar: MapToolOptionsBar) -> None:
    """Build the route drawing/curve/track-overlay section inside ``bar._strip``."""
    bar.route_container = QWidget(bar._strip)
    layout = QHBoxLayout(bar.route_container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(7)
    bar._route_width_hu = 2048.0

    bar.finish_route_button = QPushButton("Finish lane (Enter)", bar.route_container)
    bar.finish_route_button.setObjectName("toolOptionPrimary")
    bar.finish_route_button.setIcon(option_bar_icon("check", 13, normal_color=INK_ACTIVE, active_color=INK_ACTIVE))
    bar.finish_route_button.setIconSize(QSize(13, 13))
    bar.finish_route_button.setFixedHeight(26)
    bar.finish_route_button.setToolTip(
        "Finish the current free lane at its last point (automatic terrain ramps carve between elevation levels)."
    )
    bar.finish_route_button.clicked.connect(bar.finish_route_requested)

    bar._curve_route_width_slider = make_scrub_slider(
        bar.route_container, minimum=4, maximum=64, value=32, width=126,
        tooltip="Corridor width of the selected route in Hammer units (drag or scroll).", default_value=32,
    )
    bar._curve_route_width_slider.valueChanged.connect(bar._on_route_width_slider_changed)
    bar._curve_route_width_slider.sliderReleased.connect(bar._on_route_width_slider_released)

    bar.bend_radius_slider = make_scrub_slider(
        bar.route_container, minimum=2, maximum=16, value=6, width=118,
        tooltip="Bend influence radius in Hammer units (drag, scroll, or [ / ]).", default_value=6,
    )
    bar.bend_radius_slider.valueChanged.connect(bar._on_bend_radius_changed)

    bar.simplify_route_button = QPushButton("Smooth && simplify", bar.route_container)
    bar.simplify_route_button.setObjectName("toolOptionAction")
    bar.simplify_route_button.setIcon(option_bar_icon("simplify", 13))
    bar.simplify_route_button.setIconSize(QSize(13, 13))
    bar.simplify_route_button.setFixedHeight(26)
    bar.simplify_route_button.setToolTip("Reduce dense or jagged route points into a few clean smooth curve handles.")
    bar.simplify_route_button.clicked.connect(bar.simplify_route_requested)

    bar._route_track_divider = bar_divider(bar.route_container)
    parent_controller = getattr(bar.parentWidget(), "controller", None)
    initial_ctrl = parent_controller if isinstance(parent_controller, ProjectController) else None
    bar.route_track_options = RouteTrackOptionsWidget(bar.route_container, controller=initial_ctrl)
    bar.track_mode_combo = bar.route_track_options.track_mode_combo
    bar.track_width_slider = bar.route_track_options.track_width_slider
    bar.track_width_value = bar.route_track_options.track_width_value

    for w in (
        bar.finish_route_button,
        bar._curve_route_width_slider,
        bar.bend_radius_slider,
        bar.simplify_route_button,
        bar._route_track_divider,
        bar.route_track_options,
    ):
        layout.addWidget(w)


def build_base_starter_section(bar: MapToolOptionsBar) -> None:
    """Build the procedural/VMF base starter options section inside ``bar._strip``."""
    bar.base_starter_container = QWidget(bar._strip)
    layout = QHBoxLayout(bar.base_starter_container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)

    bar._base_starter_divider = bar_divider(bar.base_starter_container)
    parent_controller = getattr(bar.parentWidget(), "controller", None)
    initial_ctrl = parent_controller if isinstance(parent_controller, ProjectController) else None
    bar.base_starter_options = BaseStarterOptionsWidget(
        bar.base_starter_container,
        controller=initial_ctrl,
    )
    bar.base_starter_options.starter_options_changed.connect(bar.base_starter_options_changed)
    bar.vmf_base_options = VmfBaseOptionsWidget(bar.base_starter_container)
    bar.vmf_base_options.setVisible(False)
    layout.addWidget(bar._base_starter_divider, 0, Qt.AlignmentFlag.AlignVCenter)
    layout.addWidget(bar.base_starter_options, 0, Qt.AlignmentFlag.AlignVCenter)
    layout.addWidget(bar.vmf_base_options, 0, Qt.AlignmentFlag.AlignVCenter)


def sync_sculpt_options_from(bar: MapToolOptionsBar, other: MapToolOptionsBar) -> None:
    """Mirror sculpt, texture-paint, walkability, and prop tool options from another view without signals."""
    bar._sculpt_kind = other._sculpt_kind
    bar.set_sculpt_falloff(other._sculpt_falloff, emit=False)
    bar.set_reground_props_checked(other.reground_props_button.isChecked())
    bar._vmf_alpha_mode = other._vmf_alpha_mode
    if bar._vmf_alpha_mode == "alpha_raise":
        bar.alpha_raise_button.setChecked(True)
    elif bar._vmf_alpha_mode == "alpha_lower":
        bar.alpha_lower_button.setChecked(True)
    else:
        bar.sculpt_buttons[bar._sculpt_kind].setChecked(True)
    for dst, src in (
        (bar.radius_slider, other.radius_slider),
        (bar.strength_slider, other.strength_slider),
        (bar.paint_radius_slider, other.paint_radius_slider),
        (bar.paint_strength_slider, other.paint_strength_slider),
        (bar.prop_brush_radius_slider, other.prop_brush_radius_slider),
        (bar.prop_density_slider, other.prop_density_slider),
        (bar.structure_yaw_slider, other.structure_yaw_slider),
        (bar.structure_length_slider, other.structure_length_slider),
        (bar.structure_width_slider, other.structure_width_slider),
        (bar.structure_height_slider, other.structure_height_slider),
    ):
        blocked = dst.blockSignals(True)
        dst.setValue(src.value())
        dst.blockSignals(blocked)
    bar._structure_kind = other._structure_kind
    if bar._structure_kind in bar.structure_kind_buttons:
        bar.structure_kind_buttons[bar._structure_kind].setChecked(True)
    bar._texture_paint_mode = other._texture_paint_mode
    if bar._texture_paint_mode in bar.texture_paint_buttons:
        bar.texture_paint_buttons[bar._texture_paint_mode].setChecked(True)
    bar._prop_tool_mode = other._prop_tool_mode
    if bar._prop_tool_mode in bar.prop_mode_buttons:
        bar.prop_mode_buttons[bar._prop_tool_mode].setChecked(True)
    bar._prop_model_path = other._prop_model_path
    z_blocked = bar.prop_zone_kind_combo.blockSignals(True)
    bar.prop_zone_kind_combo.setCurrentIndex(other.prop_zone_kind_combo.currentIndex())
    bar.prop_zone_kind_combo.blockSignals(z_blocked)
    if other.route_track_options.controller is not None:
        bar.route_track_options.bind_controller(other.route_track_options.controller)
    if other.base_starter_options.controller is not None:
        bar.base_starter_options.bind_controller(other.base_starter_options.controller)
    bar.sync_walkability_options_from(other)
    bar._update_prop_mode_visibility()
    bar._update_labels()


def sync_walkability_options_from(bar: MapToolOptionsBar, other: MapToolOptionsBar) -> None:
    """Mirror Zones tool kind, action, shape, team, damage, size, and toggles without emitting signals."""
    bar._walkability_mode = other._walkability_mode
    bar._walkability_shape = other._walkability_shape
    bar._walkability_zone_team = other._walkability_zone_team
    bar._walkability_zone_damage = other._walkability_zone_damage
    zk_blocked = bar.walkability_zone_kind_combo.blockSignals(True)
    bar.walkability_zone_kind_combo.setCurrentIndex(other.walkability_zone_kind_combo.currentIndex())
    bar.walkability_zone_kind_combo.blockSignals(zk_blocked)
    if bar._walkability_mode in bar.walkability_buttons:
        bar.walkability_buttons[bar._walkability_mode].setChecked(True)
    cliff_blocked = bar.walkability_cliff_button.blockSignals(True)
    bar.walkability_cliff_button.setChecked(other.walkability_cliff_button.isChecked())
    bar.walkability_cliff_button.blockSignals(cliff_blocked)
    fh_blocked = bar.walkability_full_height_button.blockSignals(True)
    fh_checked = other.walkability_full_height_button.isChecked()
    bar.walkability_full_height_button.setChecked(fh_checked)
    bar.walkability_full_height_button.setText("Full Height" if fh_checked else "Roof → Sky")
    bar.walkability_full_height_button.blockSignals(fh_blocked)
    nt_blocked = bar.walkability_nav_tags_edit.blockSignals(True)
    bar.walkability_nav_tags_edit.setText(other.walkability_nav_tags_edit.text())
    bar.walkability_nav_tags_edit.blockSignals(nt_blocked)
    blocked = bar.walkability_radius_slider.blockSignals(True)
    bar.walkability_radius_slider.setValue(other.walkability_radius_slider.value())
    bar.walkability_radius_slider.blockSignals(blocked)
    bar.set_walkability_auto_checked(other.walkability_auto_button.isChecked())
    bar.clear_walkability_button.setEnabled(other.clear_walkability_button.isEnabled())
    bar._sync_walkability_subcontrols()
    bar._update_labels()


def update_tool_options_labels(
    bar: MapToolOptionsBar,
    *,
    variant_slot_count_fn: Callable[[str], int],
) -> None:
    """Refresh all scrub slider labels, picker captions, and variant slot text on ``bar``."""
    bar.radius_slider.set_display_text("Size", f"{bar.sculpt_radius_hu:.0f}")
    bar.walkability_radius_slider.set_display_text("Size", f"{bar.walkability_radius_hu:.0f}")
    if bar._vmf_alpha_mode == "alpha_raise":
        bar.strength_slider.set_display_text("Alpha", f"+{bar.strength_slider.value() * 5}%")
    elif bar._vmf_alpha_mode == "alpha_lower":
        bar.strength_slider.set_display_text("Alpha", f"-{bar.strength_slider.value() * 5}%")
    elif bar._sculpt_kind in (SculptKind.FLATTEN, SculptKind.SMOOTH, SculptKind.RAMP):
        bar.strength_slider.set_display_text("Blend", f"{bar.sculpt_strength:.0%}")
    elif bar._sculpt_kind is SculptKind.ROUGHEN:
        bar.strength_slider.set_display_text("Relief", f"±{bar.sculpt_strength:.0f}")
    elif bar._sculpt_kind is SculptKind.LOWER:
        bar.strength_slider.set_display_text("Depth", f"-{bar.sculpt_strength:.0f}")
    else:
        bar.strength_slider.set_display_text("Height", f"+{bar.sculpt_strength:.0f}")

    bar.paint_radius_slider.set_display_text("Size", f"{bar.texture_paint_radius_hu:.0f}")
    bar.paint_strength_slider.set_display_text("Strength", f"{bar.texture_paint_strength:.0%}")
    bar.prop_brush_radius_slider.set_display_text("Brush", f"{bar.prop_brush_radius_hu:.0f}")
    bar.prop_density_slider.set_display_text("Density", f"{bar.prop_density:.1f}×")

    if bar._prop_model_path:
        stem = bar._prop_model_path.rsplit("/", 1)[-1]
        if stem.endswith(".mdl"):
            stem = stem[:-4]
        bar.prop_picker_button.setText(f"3D: {stem[:14]}…" if len(stem) > 15 else f"3D: {stem}")
        bar.prop_picker_button.setToolTip(
            f"Pinned audited model: {bar._prop_model_path}\nClick to pick another or reset to Auto."
        )
    else:
        bar.prop_picker_button.setText("Pick 3D…")
        bar.prop_picker_button.setToolTip("Open searchable 3D VPK Prop Picker over all audited catalog models.")

    bar.plot_radius_slider.set_display_text("Size", f"{bar.plot_radius_hu:.0f}")
    bar.prop_yaw_slider.set_display_text("Yaw", f"{bar.prop_yaw_degrees:.0f}°")
    bar.prop_z_slider.set_display_text("Z", f"{bar.prop_z_offset_hu:+.0f}")
    bar.prop_scale_slider.set_display_text("Scale", f"{bar.prop_scale:.2f}×")
    bar.structure_yaw_slider.set_display_text("Yaw", f"{bar.structure_yaw_degrees:.0f}°")
    bar.structure_length_slider.set_display_text("Len", f"{bar.structure_length_hu:.0f}")
    bar.structure_width_slider.set_display_text("Wid", f"{bar.structure_width_hu:.0f}")
    bar.structure_height_slider.set_display_text("Hgt", f"{bar.structure_height_hu:.0f}")
    bar._curve_route_width_slider.set_display_text("Width", f"{bar._route_width_hu:g}")
    bar.bend_radius_slider.set_display_text("Bend", f"{bar.bend_radius_hu:.0f}")
    variant = bar._prop_variant % variant_slot_count_fn(bar.prop_kind_id)
    bar.prop_variant_button.setText(f"Style #{variant + 1}")


def show_tool_options_for_tool(
    bar: MapToolOptionsBar,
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
    """Toggle visible tool-option sections and synchronize selection bar for ``tool``."""
    show_sculpt = tool is EditorTool.SCULPT
    show_paint = tool is EditorTool.TEXTURE_PAINT
    show_walkability = tool is EditorTool.WALKABILITY_ZONE
    show_plot = tool is EditorTool.BUILD_PLOT
    show_mprefab_place = (tool is EditorTool.PROP) and bool(bar.mprefab_placement_chip.active_asset_id)
    show_prop = (not bar._vmf_mode) and (not show_mprefab_place) and (tool is EditorTool.PROP or (tool is EditorTool.SELECT and prop_selected))
    show_structure = (not bar._vmf_mode) and (
        tool is EditorTool.STRUCTURE or (tool is EditorTool.SELECT and structure_selected)
    )
    is_route_tool = tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE, EditorTool.CURVE_ROUTE)
    show_curve_controls = (not bar._vmf_mode) and (
        tool is EditorTool.CURVE_ROUTE or (tool is EditorTool.SELECT and route_selected)
    )
    show_finish = route_drawing and tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE)
    show_road_tracks = (not bar._vmf_mode) and is_route_tool
    show_route = show_curve_controls or show_finish or show_road_tracks
    show_building_visualizer = tool is EditorTool.BUILDING_VISUALIZER
    show_artillery_range = tool is EditorTool.ARTILLERY_RANGE
    brush_selected = any(getattr(s, "kind", None) is SelectionKind.CONVEX_BRUSH for s in (selections or ())) or (
        bar._vmf_mode
        and vmf_backend is not None
        and any(
            getattr(b, "brush_id", None) == vmf_selected_object_id
            for b in getattr(getattr(vmf_backend, "overlay", None), "convex_brushes", ())
        )
    )
    show_brush_blockout = tool is EditorTool.BRUSH_BLOCKOUT or (tool is EditorTool.SELECT and brush_selected)
    is_base_starter_ctx, base_starter_faction = resolve_base_starter_context(tool, selections)
    show_base_starter = (not bar._vmf_mode) and is_base_starter_ctx
    show_vmf_base = bar._vmf_mode and tool in (EditorTool.BE_BASE, EditorTool.NF_BASE)
    show_vmf_strip = sync_vmf_tool_options_strip(
        bar, tool, vmf_backend=vmf_backend,
        vmf_selected_object_id=vmf_selected_object_id,
        vmf_selected_object_ids=vmf_selected_object_ids, suppress=show_mprefab_place,
    )

    has_tool_controls = any((
        show_sculpt, show_paint, show_walkability, show_plot,
        show_prop, show_mprefab_place, show_structure, show_route,
        show_base_starter, show_vmf_base, show_vmf_strip,
        show_building_visualizer, show_artillery_range, show_brush_blockout,
    ))
    if controller is not None:
        bar.route_track_options.bind_controller(controller)
        bar.base_starter_options.bind_controller(controller)
        if bar._vmf_mode and vmf_backend is not None:
            bar.clear_paint_button.setEnabled(sync_vmf_paint_clear_enabled(vmf_backend))
        else:
            bar.clear_paint_button.setEnabled(
                bool(controller.state.textures is not None and controller.state.textures.paint_strokes)
            )
        bar.selection_bar.sync_selection(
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
        bar.selection_bar.sync_legacy_selection(
            tool,
            selection_label=selection_label,
            selection_accent=selection_accent,
            selection_count=selection_count,
            can_delete=can_delete,
            has_extra_tool_controls=has_tool_controls,
        )
    if show_base_starter:
        bar.base_starter_options.set_context(
            faction=base_starter_faction,
            symmetry_mode=symmetry_mode,
        )
    if show_vmf_base:
        bar.vmf_base_options.set_context(
            faction=base_starter_faction,
            backend=vmf_backend,
        )
    bar.base_starter_options.setVisible(show_base_starter)
    bar.vmf_base_options.setVisible(show_vmf_base)
    bar._base_starter_divider.setVisible(
        (show_base_starter or show_vmf_base) and (not bar.selection_bar.inline_container.isHidden())
    )

    bar.prop_kind_combo.setToolTip(
        "Replace the selected prop(s) with this model type."
        if tool is EditorTool.SELECT
        else "Choose the prop model type to place or spray."
    )
    if show_prop:
        bar._update_prop_mode_visibility(
            select_mode=(tool is EditorTool.SELECT),
            zone_drawing=prop_zone_drawing,
        )
        bar.finish_prop_zone_button.setEnabled(bool(can_finish_prop_zone))
    bar.finish_route_button.setVisible(show_finish)
    bar.finish_route_button.setEnabled(show_finish and bool(can_finish_route))
    inline_route_visible = not bar.selection_bar.route_inspector.isHidden()
    bar._curve_route_width_slider.setVisible(
        show_curve_controls and route_selected and not inline_route_visible
    )
    bar.bend_radius_slider.setVisible(show_curve_controls and (tool is EditorTool.CURVE_ROUTE))
    bar.simplify_route_button.setVisible(show_curve_controls)
    bar.simplify_route_button.setEnabled(route_selected)
    bar._route_track_divider.setVisible(show_road_tracks and (show_finish or show_curve_controls))
    bar.route_track_options.setVisible(show_road_tracks)

    if show_walkability:
        bar._sync_walkability_subcontrols(map_zone_drawing=map_zone_drawing)
        bar.finish_map_zone_button.setEnabled(bool(can_finish_map_zone))
    bar.sculpt_container.setVisible(show_sculpt)
    bar.texture_paint_container.setVisible(show_paint)
    bar.walkability_container.setVisible(show_walkability)
    bar.plot_container.setVisible(show_plot)
    bar.prop_container.setVisible(show_prop)
    bar.mprefab_placement_chip.setVisible(show_mprefab_place)
    bar.structure_container.setVisible(show_structure)
    bar.route_container.setVisible(show_route)
    bar.base_starter_container.setVisible(show_base_starter or show_vmf_base)
    bar.building_visualizer_widget.setVisible(show_building_visualizer)
    bar.artillery_range_widget.setVisible(show_artillery_range)
    bar.brush_options_strip.setVisible(show_brush_blockout)

    has_any_active = has_tool_controls or bar.selection_bar.has_any_visible()
    update_tool_options_idle_hint(bar, tool, has_any_active=has_any_active)
    bar.setVisible(True)
    bar._apply_responsive_density()
    bar._strip.updateGeometry()


__all__ = [
    "build_base_starter_section",
    "build_route_section",
    "show_tool_options_for_tool",
    "sync_sculpt_options_from",
    "sync_walkability_options_from",
    "update_tool_options_labels",
]
