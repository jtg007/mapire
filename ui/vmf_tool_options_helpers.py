"""VMF-mode base inventory chip and mode-switching helpers extracted from ``ui/vmf_tool_options_strip.py``.

Pure structural extraction keeping ``ui/vmf_tool_options_strip.py`` well under the 1,000-line
ratchet with zero behavioral change and strictly zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget

from core import Faction, MapZoneKind, SculptKind, TexturePaintMode
from core.scene import has_displacement_alpha_deltas

from .tools import EditorTool

if TYPE_CHECKING:
    from .tool_options_bar import MapToolOptionsBar


class VmfBaseOptionsWidget(QWidget):
    """Compact VMF-overlay Base bar showing live faction CV / Barracks / Spawn inventory."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._faction: Faction = Faction.BE
        self._backend: Any | None = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.faction_label = QLabel("BE Base:", self)
        self.faction_label.setObjectName("hintLabel")
        self.faction_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.inventory_label = QLabel("0 CV · 0 Rax", self)
        self.inventory_label.setObjectName("hintLabel")
        self.inventory_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        layout.addWidget(self.faction_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.inventory_label, 0, Qt.AlignmentFlag.AlignVCenter)
        self._sync_ui()

    def set_context(self, *, faction: Faction | None = None, backend: Any | None = None) -> None:
        if faction is not None:
            self._faction = faction
        self._backend = backend
        self._sync_ui()

    def refresh_backend(self, backend: Any | None) -> None:
        self._backend = backend
        self._sync_ui()

    def _sync_ui(self) -> None:
        fac_name = "BE" if self._faction is Faction.BE else "NF"
        prefix = "imp" if self._faction is Faction.BE else "nf"
        cv_cls = f"emp_{prefix}_commander"
        rax_cls = f"emp_building_{prefix}_barracks"
        spawn_cls = f"emp_info_player_{prefix}"

        self.faction_label.setText(f"{fac_name} Base:")

        cv_count = 0
        rax_count = 0
        spawn_count = 0
        be = self._backend
        if be is not None and hasattr(be, "objects"):
            for obj in be.objects.active_objects():
                cl = str(getattr(obj, "classname", "")).strip().lower()
                if cl == cv_cls:
                    cv_count += 1
                elif cl == rax_cls:
                    rax_count += 1
                elif cl == spawn_cls:
                    spawn_count += 1

        summary = f"{cv_count} CV · {rax_count} Rax"
        if rax_count == 0 and spawn_count > 0:
            summary += f" · {spawn_count} Spawns"
        self.inventory_label.setText(summary)

        has_spawn_source = rax_count > 0 or spawn_count > 0
        if cv_count > 0 and has_spawn_source:
            self.inventory_label.setStyleSheet("color: #5ec285; font-weight: 600;")
            self.inventory_label.setToolTip(
                f"{fac_name} has {cv_count} Command Vehicle(s) and {rax_count} Barracks in this VMF."
            )
        else:
            missing = []
            if cv_count == 0:
                missing.append(f"{fac_name} Command Vehicle ({cv_cls})")
            if not has_spawn_source:
                missing.append(f"{fac_name} Barracks ({rax_cls})")
            self.inventory_label.setStyleSheet("color: #d9a24c; font-weight: 600;")
            self.inventory_label.setToolTip(
                "Missing " + " and ".join(missing) + " — Empires may end the match immediately without them."
            )


def sync_vmf_tool_options_strip(
    bar: MapToolOptionsBar,
    tool: EditorTool,
    *,
    vmf_backend: Any | None,
    vmf_selected_object_id: str | None,
    vmf_selected_object_ids: Sequence[str] = (),
    suppress: bool = False,
) -> bool:
    """Update VMF bottom-bar strip visibility for *tool* and return True if any VMF strip section is active."""

    strip = bar.vmf_options_strip
    if not bar._vmf_mode or suppress:
        strip.props_container.setVisible(False)
        strip.structure_container.setVisible(False)
        strip.route_container.setVisible(False)
        strip.select_transform_container.setVisible(False)
        strip.setVisible(False)
        return False

    show_props = tool is EditorTool.PROP
    show_struct = tool is EditorTool.STRUCTURE
    show_route = tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE)
    show_sel_xform = False
    if tool is EditorTool.SELECT and vmf_backend is not None and vmf_selected_object_id:
        ids = tuple(vmf_selected_object_ids) if vmf_selected_object_ids else (vmf_selected_object_id,)
        if len(ids) == 1:
            obj = vmf_backend.objects.get(vmf_selected_object_id)
            show_sel_xform = strip.bind_selected_entity(obj)
        else:
            strip.bind_selected_entity(None)
    else:
        strip.bind_selected_entity(None)

    strip.props_container.setVisible(show_props)
    strip.structure_container.setVisible(show_struct)
    strip.route_container.setVisible(show_route)
    strip.select_transform_container.setVisible(show_sel_xform)
    any_vis = show_props or show_struct or show_route or show_sel_xform
    strip.setVisible(any_vis)
    return any_vis


def resolve_vmf_sculpt_mode(sculpt_kind: SculptKind, alpha_mode: str | None) -> str:
    """Map the active sculpt/alpha button state to the VMF displacement brush mode key."""
    if alpha_mode is not None:
        return alpha_mode
    return {
        SculptKind.RAISE: "raise",
        SculptKind.LOWER: "lower",
        SculptKind.FLATTEN: "flatten",
        SculptKind.SMOOTH: "smooth",
        SculptKind.PLATEAU: "plateau",
        SculptKind.RAMP: "ramp",
        SculptKind.ROUGHEN: "roughen",
        SculptKind.CLIFF: "cliff",
    }.get(sculpt_kind, "raise")


def resolve_vmf_sculpt_strength(mode: str, slider_value: int) -> float:
    """Compute Hammer-unit or alpha percentage strength for VMF displacement brushes."""
    if mode in ("flatten", "smooth", "ramp", "alpha_raise", "alpha_lower", "alpha_reset"):
        return float(slider_value * 5.0)
    return float(slider_value * 12.0)


def sync_vmf_paint_clear_enabled(vmf_backend: Any) -> bool:
    """Return True when the active VMF overlay holds displacement blend-alpha deltas."""
    return has_displacement_alpha_deltas(getattr(vmf_backend, "overlay", None))


def apply_vmf_mode_to_tool_options_bar(bar: MapToolOptionsBar, enabled: bool) -> None:
    """Toggle VMF-specific vs. procedural controls on ``MapToolOptionsBar``."""
    bar._vmf_mode = bool(enabled)
    bar.alpha_raise_button.setVisible(bar._vmf_mode)
    bar.alpha_lower_button.setVisible(bar._vmf_mode)
    bar._falloff_divider.setVisible(True)
    bar._falloff_seg.setVisible(True)
    bar.reground_props_button.setVisible(bar._vmf_mode)
    bar.auto_slope_blend_button.setVisible(bar._vmf_mode)
    bar.plot_faction_combo.setVisible(not bar._vmf_mode)
    bar.propose_plots_button.setVisible(not bar._vmf_mode)
    bar._plot_divider.setVisible(not bar._vmf_mode)
    for kind in (SculptKind.RAMP, SculptKind.ROUGHEN, SculptKind.CLIFF):
        btn = bar.sculpt_buttons.get(kind)
        if btn is not None:
            btn.setVisible(True)
    if not bar._vmf_mode and bar._vmf_alpha_mode is not None:
        bar._vmf_alpha_mode = None
        bar.sculpt_buttons[bar._sculpt_kind].setChecked(True)

    dirt_btn = bar.texture_paint_buttons.get(TexturePaintMode.DIRT_GRAVEL)
    if dirt_btn is not None:
        dirt_btn.setVisible(not bar._vmf_mode)
    if bar._vmf_mode:
        if bar._texture_paint_mode is TexturePaintMode.DIRT_GRAVEL:
            bar._texture_paint_mode = TexturePaintMode.CLIFF_ROCK
            bar.texture_paint_buttons[TexturePaintMode.CLIFF_ROCK].setChecked(True)
        for pmode, title, tip in (
            (TexturePaintMode.CLIFF_ROCK, "Blend + (L2)", "Paint VMF displacement blend alpha toward layer 2."),
            (TexturePaintMode.GRASS_FLOOR, "Blend − (L1)", "Paint VMF displacement blend alpha back toward layer 1."),
            (TexturePaintMode.ERASE_PAINT, "Reset Alpha", "Restore original base VMF displacement blend alpha."),
        ):
            pbtn = bar.texture_paint_buttons.get(pmode)
            if pbtn is not None:
                pbtn.setText(title)
                pbtn.setToolTip(tip)
    else:
        bar._active_paint_label_key = None
        style = getattr(bar, "_active_terrain_style", None)
        if style is not None:
            bar.set_terrain_style(style, None)
        else:
            for pmode, title in (
                (TexturePaintMode.CLIFF_ROCK, "Cliff / Rock"),
                (TexturePaintMode.GRASS_FLOOR, "Grass / Floor"),
                (TexturePaintMode.DIRT_GRAVEL, "Dirt / Gravel"),
                (TexturePaintMode.ERASE_PAINT, "Erase Paint"),
            ):
                pbtn = bar.texture_paint_buttons.get(pmode)
                if pbtn is not None:
                    pbtn.setText(title)

    bar.walkability_buttons["toggle"].setVisible(not bar._vmf_mode)
    bar.walkability_auto_button.setVisible(not bar._vmf_mode)
    bar.walkability_full_height_button.setVisible(bar._vmf_mode)
    if bar._vmf_mode and bar._walkability_mode == "toggle":
        bar._walkability_mode = "block"
        bar.walkability_buttons["block"].setChecked(True)
    bar._sync_walkability_subcontrols()
    if bar._vmf_mode:
        bar._route_track_divider.setVisible(False)
        bar.route_track_options.setVisible(False)
        bar._base_starter_divider.setVisible(False)
        bar.base_starter_container.setVisible(False)
    else:
        bar.vmf_options_strip.setVisible(False)
    bar._update_labels()


def can_use_walkability_brush_in_mode(vmf_mode: bool, kind: MapZoneKind) -> bool:
    """Return True when freehand round brush shape is available for *kind*."""
    return (not vmf_mode) and (kind is MapZoneKind.CLIP_ALL)


__all__ = [
    "VmfBaseOptionsWidget",
    "apply_vmf_mode_to_tool_options_bar",
    "can_use_walkability_brush_in_mode",
    "resolve_vmf_sculpt_mode",
    "resolve_vmf_sculpt_strength",
    "sync_vmf_paint_clear_enabled",
    "sync_vmf_tool_options_strip",
]
