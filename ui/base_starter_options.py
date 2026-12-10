"""Contextual base starter-building options widget for the studio tool-options bar.

Hosts 1-click starter-building preset toggles (``Full`` / ``CV only`` / ``Empty``)
and a ``Reset Buildings`` action backed exclusively by ``ProjectState.starter_building_overrides``
and Undo/Redo-safe ``ProjectController`` commands (AP 10d).

Contains zero ``source.*`` or ``tools.*`` imports and performs zero disk I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QSizePolicy, QToolButton, QWidget

from core import (
    CoreError,
    Faction,
    StarterBuildingPreset,
    SymmetryMode,
    parse_starter_building_id,
    starter_building_preset_for_faction,
)

from .project_controller import ProjectController
from .tool_option_icons import bar_divider, segment_group_frame
from .tools import EditorTool, Selection, SelectionKind


_PRESET_SPECS: tuple[tuple[StarterBuildingPreset, str, str], ...] = (
    (
        StarterBuildingPreset.FULL,
        "Full",
        "Command Vehicle + Barracks + Refinery (default Empires starter setup). Undoable with Ctrl+Z.",
    ),
    (
        StarterBuildingPreset.COMMANDER_ONLY,
        "CV only",
        "Command Vehicle only — omit pre-built Barracks and Refinery. Undoable with Ctrl+Z.",
    ),
    (
        StarterBuildingPreset.EMPTY,
        "Empty",
        "No starter buildings or Command Vehicle on this base pad. Undoable with Ctrl+Z.",
    ),
)


def resolve_base_starter_context(
    tool: EditorTool,
    selections: Sequence[Selection],
) -> tuple[bool, Faction | None]:
    """Return ``(visible_for_procedural_mode, target_faction)`` for the base starter bar.

    Visible when ``BE_BASE`` / ``NF_BASE`` is active OR when ``SELECT`` currently has
    a base or one of its starter buildings selected.
    """

    if tool is EditorTool.BE_BASE:
        return True, Faction.BE
    if tool is EditorTool.NF_BASE:
        return True, Faction.NF
    if tool is EditorTool.SELECT:
        for sel in selections:
            if sel.kind is SelectionKind.BASE:
                try:
                    return True, Faction(sel.object_id)
                except ValueError:
                    continue
            if sel.kind is SelectionKind.STARTER_BUILDING:
                try:
                    fac, _kind = parse_starter_building_id(sel.object_id)
                    return True, fac
                except ValueError:
                    continue
    return False, None


class BaseStarterOptionsWidget(QWidget):
    """Compact studio bar widget for base starter buildings and Reset Buildings."""

    starter_options_changed = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        controller: ProjectController | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller: ProjectController | None = None
        self._faction: Faction = Faction.BE
        self._symmetry_mode: SymmetryMode = SymmetryMode.OFF
        self._syncing: bool = False
        self._listener = self._on_controller_changed

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.starter_label = QLabel("BE Starter:", self)
        self.starter_label.setObjectName("hintLabel")
        self.starter_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self._preset_seg, seg_layout = segment_group_frame(self)
        self.preset_buttons: dict[StarterBuildingPreset, QToolButton] = {}
        for preset, title, tip in _PRESET_SPECS:
            btn = QToolButton(self._preset_seg)
            btn.setObjectName("toolOptionSeg")
            btn.setText(title)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.setAutoRaise(True)
            btn.setFixedHeight(26)
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            btn.clicked.connect(lambda _checked=False, p=preset: self._on_preset_clicked(p))
            seg_layout.addWidget(btn)
            self.preset_buttons[preset] = btn

        self._reset_divider = bar_divider(self)

        self.reset_buildings_button = QToolButton(self)
        self.reset_buildings_button.setObjectName("toolOptionChip")
        self.reset_buildings_button.setFixedHeight(26)
        self.reset_buildings_button.setText("Reset Buildings")
        self.reset_buildings_button.setToolTip(
            "Reset all moved, rotated, or deleted starter buildings (including Command Vehicle) "
            "for this base back to Auto-Layout. Undoable with Ctrl+Z."
        )
        self.reset_buildings_button.setEnabled(False)
        self.reset_buildings_button.clicked.connect(self.reset_buildings)

        layout.addWidget(self.starter_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._preset_seg, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._reset_divider, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.reset_buildings_button, 0, Qt.AlignmentFlag.AlignVCenter)

        def _on_destroyed(*_args: object, widget: BaseStarterOptionsWidget = self) -> None:
            widget.bind_controller(None)

        self.destroyed.connect(_on_destroyed, Qt.ConnectionType.DirectConnection)

        if controller is not None:
            self.bind_controller(controller)
        else:
            self.refresh()

    @property
    def controller(self) -> ProjectController | None:
        return self._controller

    @property
    def faction(self) -> Faction:
        return self._faction

    @property
    def symmetry_mode(self) -> SymmetryMode:
        return self._symmetry_mode

    @property
    def current_preset(self) -> StarterBuildingPreset | None:
        if self._controller is None:
            return StarterBuildingPreset.FULL
        return starter_building_preset_for_faction(
            self._controller.state.starter_building_overrides,
            self._faction,
        )

    def bind_controller(self, controller: ProjectController | None) -> None:
        """Attach or switch the active ``ProjectController`` and sync controls."""

        if controller is self._controller:
            if controller is not None:
                self.refresh()
            return
        if self._controller is not None:
            self._controller.unsubscribe(self._listener)
        self._controller = controller
        if self._controller is not None:
            self._controller.subscribe(self._listener)
            self.refresh()
        else:
            self.refresh()

    def set_context(
        self,
        *,
        faction: Faction | None = None,
        symmetry_mode: SymmetryMode | None = None,
    ) -> None:
        """Update the active team and symmetry context shown by this widget."""

        if faction is not None:
            self._faction = faction
        if symmetry_mode is not None:
            self._symmetry_mode = symmetry_mode
        self.refresh()

    def _on_controller_changed(self, _state, _analysis) -> None:
        self.refresh()

    def _has_relevant_overrides(self) -> bool:
        if self._controller is None:
            return False
        overrides = self._controller.state.starter_building_overrides
        if not overrides:
            return False
        if self._symmetry_mode is not SymmetryMode.OFF:
            return True
        return any(ov.faction is self._faction for ov in overrides)

    def refresh(self) -> None:
        """Synchronize preset toggle state, team label, and Reset Buildings enabled state."""

        preset = self.current_preset
        has_ov = self._has_relevant_overrides()
        sym_on = self._symmetry_mode is not SymmetryMode.OFF

        self._syncing = True
        try:
            self.starter_label.setText("Starter:" if sym_on else f"{self._faction.value} Starter:")
            scope_text = "both teams (symmetry active)" if sym_on else f"{self._faction.value} base"
            if preset is None:
                self.starter_label.setToolTip(
                    f"Custom starter building selection active for {scope_text}. "
                    "Choose a preset or click Reset Buildings to restore Auto-Layout."
                )
            else:
                self.starter_label.setToolTip(
                    f"Starter building setup for {scope_text}."
                )
            for candidate, btn in self.preset_buttons.items():
                btn.setChecked(candidate is preset)
            self.reset_buildings_button.setEnabled(has_ov)
        finally:
            self._syncing = False

    def _on_preset_clicked(self, preset: StarterBuildingPreset) -> None:
        if self._syncing:
            return
        self.set_preset(preset)

    def set_preset(self, preset: StarterBuildingPreset) -> None:
        """Apply ``preset`` via Undo/Redo-safe ``ProjectController`` commands."""

        if self._controller is None:
            self.refresh()
            return
        try:
            self._controller.set_starter_building_preset(
                self._faction,
                preset,
                symmetry_mode=self._symmetry_mode,
            )
        except CoreError as error:
            QMessageBox.warning(self, "Starter buildings error", str(error))
            self.refresh()
            return
        self.refresh()
        self.starter_options_changed.emit()

    def reset_buildings(self) -> None:
        """Reset all moved/rotated/deleted starter buildings for this base in 1 Undo step."""

        if self._controller is None or not self._has_relevant_overrides():
            self.refresh()
            return
        try:
            self._controller.reset_starter_buildings(
                faction=self._faction,
                symmetry_mode=self._symmetry_mode,
            )
        except CoreError as error:
            QMessageBox.warning(self, "Reset starter buildings error", str(error))
            self.refresh()
            return
        self.refresh()
        self.starter_options_changed.emit()


class VmfBaseOptionsWidget(QWidget):
    """Compact VMF-overlay Base bar: live CV/Barracks count + 1-click starter building placement."""

    place_building_requested = Signal(str)  # catalog entry_id (e.g. bldg:emp_building_nf_barracks)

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

        self._divider = bar_divider(self)

        self.barracks_button = self._make_chip("Place Barracks", "barracks")
        self.refinery_button = self._make_chip("Place Refinery", "refinery")
        self.vf_button = self._make_chip("Place VF", "vehiclefactory")

        layout.addWidget(self.faction_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.inventory_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self._divider, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.barracks_button, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.refinery_button, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.vf_button, 0, Qt.AlignmentFlag.AlignVCenter)
        self._sync_ui()

    def _make_chip(self, title: str, kind_slug: str) -> QToolButton:
        btn = QToolButton(self)
        btn.setObjectName("toolOptionChip")
        btn.setFixedHeight(26)
        btn.setText(title)
        btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        btn.clicked.connect(lambda _checked=False, slug=kind_slug: self._emit_building(slug))
        return btn

    def _entry_id_for(self, kind_slug: str) -> str:
        prefix = "imp" if self._faction is Faction.BE else "nf"
        return f"bldg:emp_building_{prefix}_{kind_slug}"

    def _emit_building(self, kind_slug: str) -> None:
        self.place_building_requested.emit(self._entry_id_for(kind_slug))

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
        self.barracks_button.setToolTip(
            f"Switch to Place tool with {fac_name} Barracks ({rax_cls}, startBuilt=1) ready to click-place."
        )
        self.refinery_button.setToolTip(
            f"Switch to Place tool with {fac_name} Refinery (emp_building_{prefix}_refinery, startBuilt=1)."
        )
        self.vf_button.setToolTip(
            f"Switch to Place tool with {fac_name} Vehicle Factory (emp_building_{prefix}_vehiclefactory, startBuilt=1)."
        )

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


__all__ = ["BaseStarterOptionsWidget", "VmfBaseOptionsWidget", "resolve_base_starter_context"]
