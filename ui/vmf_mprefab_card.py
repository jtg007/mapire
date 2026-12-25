"""Precision Studio Inspector Card for selected VMF-overlay Blender ``.mprefab`` instance(s).

Mounted as a dedicated context page inside :class:`~ui.vmf_scene_tab.VmfSceneTab` whenever one
or more ``VmfSelectionRef("mprefab", ...)`` items are selected in VMF/BSP mode. Provides
live-preview ``0.05``-grid Scale scrubbing (1-Undo commit, ``Esc``/FocusOut cancel), ``1.00×``
Reset, scaled HU readout, RAM-only bake cache status badge (0 main-thread disk I/O), and quick
``Carve Cliff Pocket`` / ``Delete`` actions.

Zero ``source.*``, ``srctools``, or ``tools.*`` imports (< 1,000 lines).
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core import (
    MPREFAB_SCALE_DEFAULT,
    MPREFAB_SCALE_MAX,
    MPREFAB_SCALE_MIN,
    MPREFAB_SCALE_STEP,
    VmfMprefabInstance,
    is_identity_scale,
    quantize_mprefab_scale,
)

from .inspector_ui import inspector_field_label
from .mprefab_service import get_mprefab_bake_status
from .studio_controls import AxisScrubField

_BAKE_STATUS_LABELS: dict[str, tuple[str, str]] = {
    "identity": ("1.00× Fast-Path", "#4ade80"),
    "cached": ("Bake Cached", "#38bdf8"),
    "baking": ("Baking…", "#fbbf24"),
    "unbaked": ("Pending Bake", "#94a3b8"),
    "failed": ("Bake Error", "#f87171"),
}


class VmfMprefabInspectorCard(QFrame):
    """Right-sidebar Inspector Card for single or multi-selected VMF ``.mprefab`` instances."""

    scale_previewed = Signal(float)
    scale_committed = Signal(float)
    scale_cancelled = Signal()
    carve_pocket_requested = Signal()
    delete_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._instances: tuple[VmfMprefabInstance, ...] = ()
        self._updating = False

        self.setObjectName("entityIdentityCard")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setStyleSheet("QFrame#entityIdentityCard { border-left: 3px solid #34d399; }")

        root = QVBoxLayout(self)
        root.setContentsMargins(11, 9, 10, 10)
        root.setSpacing(7)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(6)
        self.title_label = QLabel("Blender .mprefab", self)
        self.title_label.setObjectName("entityTitleLabel")
        self.title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.status_badge = QLabel("1.00× Fast-Path", self)
        self.status_badge.setObjectName("entityMetaPill")
        hdr.addWidget(self.title_label, 1)
        hdr.addWidget(self.status_badge, 0)
        root.addLayout(hdr)

        self.dims_label = QLabel("", self)
        self.dims_label.setObjectName("hintLabel")
        self.dims_label.setWordWrap(True)
        root.addWidget(self.dims_label)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(5)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(1, 1)

        scale_lbl = inspector_field_label(self, "Scale", min_width=40)
        self.scale_field = AxisScrubField(
            "×",
            axis_key="neutral",
            minimum=MPREFAB_SCALE_MIN,
            maximum=MPREFAB_SCALE_MAX,
            step=MPREFAB_SCALE_STEP,
            decimals=2,
            suffix="×",
            default_value=MPREFAB_SCALE_DEFAULT,
            parent=self,
        )
        self.scale_field.setToolTip(
            "Discrete 0.05-grid true scale (0.25×–4.00×; drag previews live, release commits 1 Undo, Esc cancels)."
        )
        self.scale_field.valuePreviewed.connect(self._on_scale_previewed)
        self.scale_field.valueCommitted.connect(self._on_scale_committed)
        self.scale_field.valueCancelled.connect(self._on_scale_cancelled)

        self.scale_reset_btn = QPushButton("1.00×", self)
        self.scale_reset_btn.setObjectName("subtleButton")
        self.scale_reset_btn.setFixedHeight(28)
        self.scale_reset_btn.setToolTip("Reset VMF .mprefab scale to 1.00× (zero-overhead fast-path).")
        self.scale_reset_btn.clicked.connect(self._on_scale_reset)

        grid.addWidget(scale_lbl, 0, 0)
        grid.addWidget(self.scale_field, 0, 1)
        grid.addWidget(self.scale_reset_btn, 0, 2)
        root.addLayout(grid)

        acts = QHBoxLayout()
        acts.setContentsMargins(0, 2, 0, 0)
        acts.setSpacing(5)
        self.carve_pocket_btn = QPushButton("Carve Cliff Pocket", self)
        self.carve_pocket_btn.setObjectName("subtleButton")
        self.carve_pocket_btn.setToolTip("Carve proportional cliff pocket into VMF displacements (1 Undo).")
        self.carve_pocket_btn.clicked.connect(self.carve_pocket_requested.emit)
        self.delete_btn = QPushButton("Delete", self)
        self.delete_btn.setObjectName("subtleDangerButton")
        self.delete_btn.setToolTip("Delete selected VMF .mprefab instance(s) (Del · Ctrl+Z to undo).")
        self.delete_btn.clicked.connect(self.delete_requested.emit)
        acts.addWidget(self.carve_pocket_btn, 1)
        acts.addWidget(self.delete_btn, 0)
        root.addLayout(acts)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, 0) if self.isHidden() else QSize(0, max(0, super().minimumSizeHint().height()))

    @property
    def active_instances(self) -> tuple[VmfMprefabInstance, ...]:
        return self._instances

    def set_mprefabs(self, instances: Sequence[VmfMprefabInstance]) -> None:
        items = tuple(instances)
        self._instances = items
        if not items:
            return
        self._updating = True
        try:
            primary = items[0]
            sc = quantize_mprefab_scale(getattr(primary, "scale", 1.0))
            self.scale_field.setValue(sc)
            if len(items) == 1:
                self.title_label.setText(primary.asset_id)
                sx, sy, sz = primary.scaled_size_hu
                self.dims_label.setText(
                    f"{sx:.0f} × {sy:.0f} × {sz:.0f} HU · Yaw {primary.angles[1]:.0f}° · {primary.instance_id}"
                )
                self.carve_pocket_btn.setEnabled(True)
                self.delete_btn.setText("Delete")
            else:
                self.title_label.setText(f"{len(items)} Blender .mprefabs")
                self.dims_label.setText("Multi-selection active — batch Scale commits 1 atomic Undo.")
                self.carve_pocket_btn.setEnabled(False)
                self.delete_btn.setText(f"Delete ({len(items)})")
            self._update_bake_badge(primary.bundle_path or primary.asset_id, sc)
        finally:
            self._updating = False

    def _update_bake_badge(self, bundle_or_asset: str, scale: float) -> None:
        status = "identity" if is_identity_scale(scale) else get_mprefab_bake_status(bundle_or_asset, scale)
        text, color = _BAKE_STATUS_LABELS.get(status, ("Pending Bake", "#94a3b8"))
        self.status_badge.setText(text)
        self.status_badge.setStyleSheet(f"color: {color};")

    def _on_scale_previewed(self, val: float) -> None:
        if self._updating or not self._instances:
            return
        q_val = quantize_mprefab_scale(val)
        primary = self._instances[0]
        if len(self._instances) == 1:
            bmin, bmax = primary.bounds_min_hu, primary.bounds_max_hu
            sx = (bmax[0] - bmin[0]) * q_val
            sy = (bmax[1] - bmin[1]) * q_val
            sz = (bmax[2] - bmin[2]) * q_val
            self.dims_label.setText(
                f"{sx:.0f} × {sy:.0f} × {sz:.0f} HU · Yaw {primary.angles[1]:.0f}° · {primary.instance_id}"
            )
        self._update_bake_badge(primary.bundle_path or primary.asset_id, q_val)
        self.scale_previewed.emit(q_val)

    def _on_scale_committed(self, val: float) -> None:
        if self._updating or not self._instances:
            return
        q_val = quantize_mprefab_scale(val)
        self._updating = True
        try:
            self.scale_field.setValue(q_val)
        finally:
            self._updating = False
        self.scale_committed.emit(q_val)

    def _on_scale_cancelled(self, _restored: float) -> None:
        if self._updating:
            return
        self.scale_cancelled.emit()

    def _on_scale_reset(self) -> None:
        if not self._instances:
            return
        self._updating = True
        try:
            self.scale_field.setValue(MPREFAB_SCALE_DEFAULT)
        finally:
            self._updating = False
        self.scale_committed.emit(MPREFAB_SCALE_DEFAULT)


__all__ = ["VmfMprefabInspectorCard"]
