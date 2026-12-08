"""Contextual route road-track decal options widget for the studio tool-options bar.

Hosts the ``Road tracks`` mode selector (``all`` / ``main`` / ``none``) and
``Road overlay width`` slider moved out of ``TexturesPanel`` in AP 15a so all
route tools (``Main Route``, ``Side Route``, ``Curve Route`` — and the bundled
``Routes`` tool in AP 15b) share one controller-backed Undo/Redo strip.

Contains zero ``source.*`` or ``tools.*`` imports and performs zero disk I/O.
"""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QMessageBox, QSizePolicy, QWidget

from core import (
    CoreError,
    TextureBlendLook,
    TextureSettings,
    TextureSlots,
    implicit_biome_preset,
)

from .project_controller import ProjectController
from .tool_option_icons import make_scrub_slider


class RouteTrackOptionsWidget(QWidget):
    """Compact studio bar widget for ``Road tracks`` and ``Road overlay width``."""

    track_options_changed = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        controller: ProjectController | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller: ProjectController | None = None
        self._syncing: bool = False
        self._listener = self._on_controller_changed

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.track_mode_label = QLabel("Road tracks", self)
        self.track_mode_label.setObjectName("hintLabel")
        self.track_mode_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.track_mode_combo = QComboBox(self)
        self.track_mode_combo.setObjectName("toolOptionCombo")
        self.track_mode_combo.setFixedHeight(26)
        self.track_mode_combo.addItem("Main routes only", "main")
        self.track_mode_combo.addItem("All routes", "all")
        self.track_mode_combo.addItem("None", "none")
        self.track_mode_combo.setCurrentIndex(1)
        self.track_mode_combo.setToolTip(
            "Choose which routes receive visible road track decals "
            "(live preview & VMF export; no terrain rebuild)."
        )

        self.track_width_slider = make_scrub_slider(
            self,
            minimum=0,
            maximum=150,
            value=100,
            width=176,
            tooltip=(
                "Road overlay width: visual width of painted road track decals "
                "(0% disables decals; 55% = subtle wheel trail)."
            ),
            default_value=100,
        )
        self.track_width_value = QLabel(self)
        self.track_width_value.setVisible(False)

        layout.addWidget(self.track_mode_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.track_mode_combo, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.track_width_slider, 0, Qt.AlignmentFlag.AlignVCenter)

        self.track_mode_combo.currentIndexChanged.connect(self._on_track_mode_changed)
        self.track_width_slider.valueChanged.connect(self._on_track_width_moved)
        self.track_width_slider.sliderReleased.connect(self._commit_track_options)

        def _on_destroyed(*_args: object, widget: RouteTrackOptionsWidget = self) -> None:
            widget.bind_controller(None)

        self.destroyed.connect(_on_destroyed, Qt.ConnectionType.DirectConnection)

        if controller is not None:
            self.bind_controller(controller)
        else:
            self._update_labels()

    @property
    def controller(self) -> ProjectController | None:
        return self._controller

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
            self._update_labels()

    def _on_controller_changed(self, _state, _analysis) -> None:
        self.refresh()

    def _effective_look(self) -> TextureBlendLook:
        if self._controller is None:
            return TextureBlendLook()
        state = self._controller.state
        textures = state.textures
        implicit = implicit_biome_preset(state.terrain_settings.style, textures)
        has_overrides = textures is not None and textures.has_surface_overrides()
        if has_overrides:
            return textures.look
        return implicit.look if implicit is not None else TextureBlendLook()

    def _update_labels(self) -> None:
        mode = self.track_mode_combo.currentData()
        width_pct = self.track_width_slider.value()
        enabled = mode != "none"
        self.track_width_slider.setEnabled(enabled)
        if not enabled or width_pct == 0:
            self.track_width_value.setText("Off")
            self.track_width_slider.set_display_text(
                "Road width",
                "0%" if enabled else "Off",
            )
            return
        base_w = (
            float(self._controller.state.terrain_settings.route_track_width_hu)
            if self._controller is not None
            else 0.0
        )
        eff_hu = base_w * (width_pct / 100.0)
        hu_tag = f"{eff_hu:.0f} HU · {width_pct}%" if base_w > 0.0 else f"{width_pct}%"
        self.track_width_value.setText(hu_tag)
        self.track_width_slider.set_display_text("Road width", hu_tag)

    def refresh(self) -> None:
        """Synchronize ``Road tracks`` and ``Road overlay width`` from controller state."""

        look = self._effective_look()
        self._syncing = True
        try:
            mode_idx = self.track_mode_combo.findData(look.track_overlay_mode)
            if mode_idx >= 0:
                self.track_mode_combo.setCurrentIndex(mode_idx)
            self.track_width_slider.setValue(round(float(look.track_width_scale) * 100.0))
            self._update_labels()
        finally:
            self._syncing = False

    def _on_track_mode_changed(self, _index: int) -> None:
        self._update_labels()
        if not self._syncing:
            self._commit_track_options()

    def _on_track_width_moved(self, _value: int) -> None:
        self._update_labels()
        if not self._syncing and not self.track_width_slider.isSliderDown():
            self._commit_track_options()

    def _commit_track_options(self) -> None:
        if self._syncing or self._controller is None:
            return
        state = self._controller.state
        current = state.textures
        implicit = implicit_biome_preset(state.terrain_settings.style, current)
        has_overrides = current is not None and current.has_surface_overrides()
        cur_look = (
            current.look
            if has_overrides
            else (implicit.look if implicit is not None else TextureBlendLook())
        )
        mode_data = self.track_mode_combo.currentData()
        mode = str(mode_data) if mode_data in ("all", "main", "none") else "all"
        width_scale = float(self.track_width_slider.value()) / 100.0
        new_look = replace(cur_look, track_overlay_mode=mode, track_width_scale=width_scale)
        if new_look == cur_look and has_overrides:
            return

        eff_slots = (
            current.slots
            if has_overrides
            else (implicit.slots if implicit is not None else TextureSlots())
        )
        eff_atmos = (
            current.atmosphere
            if has_overrides
            else (implicit.atmosphere if implicit is not None else None)
        )
        next_textures = TextureSettings(
            slots=eff_slots,
            look=new_look,
            atmosphere=eff_atmos,
            preset_key=current.preset_key if has_overrides else None,
            paint_strokes=current.paint_strokes if current is not None else (),
        )
        try:
            self._controller.set_textures(None if next_textures.is_empty() else next_textures)
        except CoreError as error:
            QMessageBox.warning(self, "Invalid road track setting", str(error))
            self.refresh()
            return
        self.track_options_changed.emit()


__all__ = ["RouteTrackOptionsWidget"]
