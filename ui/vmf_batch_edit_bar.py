"""Multi-select & atomic 1-Undo batch editing widget for VMF overlay scenes (VMF 1c).

Strictly free of ``source.*`` and ``tools.*`` imports.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.scene.interfaces import SceneObject
from core.stock_prop_scaling import (
    STOCK_PROP_SCALE_DEFAULT,
    STOCK_PROP_SCALE_MAX,
    STOCK_PROP_SCALE_MIN,
    STOCK_PROP_SCALE_STEP,
    quantize_stock_prop_scale,
)

from .studio_controls import AxisScrubField

_BATCH_KV_KEYS: tuple[str, ...] = (
    "fademindist",
    "fademaxdist",
    "disableshadows",
    "disableselfshadowing",
    "ignorenormals",
    "solid",
    "skin",
    "targetname",
)


class VmfBatchEditBar(QWidget):
    """Compact batch operations widget for 1..N selected VMF entities (all 1-Undo atomic)."""

    duplicate_requested = Signal()
    delete_requested = Signal()
    select_same_model_requested = Signal()
    select_same_class_requested = Signal()
    randomize_yaw_requested = Signal()
    snap_ground_requested = Signal()
    align_normal_requested = Signal()
    swap_model_requested = Signal(str)          # new_model_path
    browse_swap_model_requested = Signal()
    batch_kv_requested = Signal(object)         # dict[str, str]
    prop_scale_previewed = Signal(float)
    prop_scale_committed = Signal(float)
    prop_scale_cancelled = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._selected: tuple[SceneObject, ...] = ()
        self._updating_scale: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.summary_label = QLabel("Select 1+ entities (Shift-click / 2D box / Outliner) for batch ops.", self)
        self.summary_label.setObjectName("hintLabel")
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        # Row 1: Duplicate & Delete + Same Model / Same Class (2 compact balanced rows — never clips on narrow sidebars)
        act_row = QHBoxLayout()
        act_row.setContentsMargins(0, 0, 0, 0)
        act_row.setSpacing(5)
        self.dup_btn = QPushButton("Duplicate", self)
        self.dup_btn.setToolTip("Duplicate all selected entities in 1 Undo step (Ctrl+D).")
        self.dup_btn.clicked.connect(self.duplicate_requested.emit)
        self.delete_btn = QPushButton("Delete", self)
        self.delete_btn.setObjectName("subtleDangerButton")
        self.delete_btn.clicked.connect(self.delete_requested.emit)
        act_row.addWidget(self.dup_btn, 1)
        act_row.addWidget(self.delete_btn, 1)
        root.addLayout(act_row)

        sel_row = QHBoxLayout()
        sel_row.setContentsMargins(0, 0, 0, 0)
        sel_row.setSpacing(5)
        self.same_model_btn = QPushButton("Same Model", self)
        self.same_model_btn.setObjectName("subtleButton")
        self.same_model_btn.setToolTip("Select all active entities sharing the same StudioMDL model.")
        self.same_model_btn.clicked.connect(self.select_same_model_requested.emit)
        self.same_class_btn = QPushButton("Same Class", self)
        self.same_class_btn.setObjectName("subtleButton")
        self.same_class_btn.setToolTip("Select all active entities sharing the same VMF classname.")
        self.same_class_btn.clicked.connect(self.select_same_class_requested.emit)
        sel_row.addWidget(self.same_model_btn, 1)
        sel_row.addWidget(self.same_class_btn, 1)
        root.addLayout(sel_row)

        # Row 2: Transform batch ops (Random Yaw, Snap Ground, Align Normal)
        tf_row = QHBoxLayout()
        tf_row.setContentsMargins(0, 0, 0, 0)
        tf_row.setSpacing(5)
        self.random_yaw_btn = QPushButton("Random Yaw", self)
        self.random_yaw_btn.setToolTip("Assign deterministic random Yaw to all selected entities (1 Undo step).")
        self.random_yaw_btn.clicked.connect(self.randomize_yaw_requested.emit)
        self.snap_ground_btn = QPushButton("Snap Ground", self)
        self.snap_ground_btn.setToolTip("Snap all selected entities onto the 3D terrain/brush surface (1 Undo step).")
        self.snap_ground_btn.clicked.connect(self.snap_ground_requested.emit)
        self.align_normal_btn = QPushButton("Align Normal", self)
        self.align_normal_btn.setToolTip("Tilt Pitch/Yaw/Roll of all selected entities to match the 3D surface normal.")
        self.align_normal_btn.clicked.connect(self.align_normal_requested.emit)
        tf_row.addWidget(self.random_yaw_btn, 1)
        tf_row.addWidget(self.snap_ground_btn, 1)
        tf_row.addWidget(self.align_normal_btn, 1)
        root.addLayout(tf_row)

        # Row 3: Swap Model
        mdl_row = QHBoxLayout()
        mdl_row.setContentsMargins(0, 0, 0, 0)
        mdl_row.setSpacing(5)
        self.swap_model_edit = QLineEdit(self)
        self.swap_model_edit.setPlaceholderText("models/.../replacement.mdl")
        self.swap_model_edit.setMinimumWidth(0)
        self.swap_model_edit.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.swap_model_edit.returnPressed.connect(self._emit_swap_model)
        self.browse_model_btn = QPushButton("3D…", self)
        self.browse_model_btn.setToolTip("Pick a replacement StudioMDL model in the 3D Prop Picker (1 Undo).")
        self.browse_model_btn.clicked.connect(self.browse_swap_model_requested.emit)
        self.swap_model_btn = QPushButton("Swap Model", self)
        self.swap_model_btn.clicked.connect(self._emit_swap_model)
        mdl_row.addWidget(self.swap_model_edit, 2)
        mdl_row.addWidget(self.browse_model_btn)
        mdl_row.addWidget(self.swap_model_btn)
        root.addLayout(mdl_row)

        # Row 4: Batch KV Edit
        kv_row = QHBoxLayout()
        kv_row.setContentsMargins(0, 0, 0, 0)
        kv_row.setSpacing(5)
        self.batch_kv_key = QComboBox(self)
        self.batch_kv_key.setEditable(True)
        self.batch_kv_key.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.batch_kv_key.setMinimumContentsLength(6)
        self.batch_kv_key.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.batch_kv_key.addItems(list(_BATCH_KV_KEYS))
        self.batch_kv_val = QLineEdit(self)
        self.batch_kv_val.setPlaceholderText("value")
        self.batch_kv_val.setMinimumWidth(0)
        self.batch_kv_val.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.batch_kv_val.returnPressed.connect(self._emit_batch_kv)
        self.batch_kv_apply_btn = QPushButton("Apply KV", self)
        self.batch_kv_apply_btn.clicked.connect(self._emit_batch_kv)
        kv_row.addWidget(self.batch_kv_key, 1)
        kv_row.addWidget(self.batch_kv_val, 1)
        kv_row.addWidget(self.batch_kv_apply_btn)
        root.addLayout(kv_row)

        # Row 5: Batch prop_static Uniform Scale (0.05 grid, 1-Undo atomic)
        self.batch_scale_row = QWidget(self)
        sc_row = QHBoxLayout(self.batch_scale_row)
        sc_row.setContentsMargins(0, 0, 0, 0)
        sc_row.setSpacing(5)
        self.batch_scale_field = AxisScrubField(
            "Scale",
            axis_key="z",
            minimum=STOCK_PROP_SCALE_MIN,
            maximum=STOCK_PROP_SCALE_MAX,
            step=STOCK_PROP_SCALE_STEP,
            decimals=2,
            suffix="×",
            parent=self.batch_scale_row,
        )
        self.batch_scale_field.setToolTip(
            "Batch uniform scale for selected prop_static entities (0.05 grid; live preview, 1-Undo commit, Esc cancels)."
        )
        self.batch_scale_field.valuePreviewed.connect(self._on_batch_scale_previewed)
        self.batch_scale_field.valueCommitted.connect(self._on_batch_scale_committed)
        self.batch_scale_field.valueCancelled.connect(self._on_batch_scale_cancelled)
        self.batch_scale_reset_btn = QPushButton("1.00×", self.batch_scale_row)
        self.batch_scale_reset_btn.setObjectName("subtleButton")
        self.batch_scale_reset_btn.setToolTip("Reset all selected prop_static scales to 1.00× (1 Undo).")
        self.batch_scale_reset_btn.clicked.connect(self._on_batch_scale_reset)
        sc_row.addWidget(self.batch_scale_field, 1)
        sc_row.addWidget(self.batch_scale_reset_btn, 0)
        self.batch_scale_row.setVisible(False)
        root.addWidget(self.batch_scale_row)

        self._set_enabled_state(False)

    def set_selected_objects(self, objects: Sequence[SceneObject]) -> None:
        self._selected = tuple(objects)
        editable = [o for o in self._selected if not o.locked and o.origin_layer != "procedural_zone"]
        n = len(editable)
        if n == 0:
            self.summary_label.setText("Select 1+ entities (Shift-click / 2D box / Outliner) for batch ops.")
            self.delete_btn.setText("Delete")
            self.batch_kv_apply_btn.setText("Apply KV")
            self._set_enabled_state(False)
            return

        classes = sorted({o.classname for o in editable})
        cls_txt = classes[0] if len(classes) == 1 else f"{len(classes)} classes"
        self.summary_label.setText(f"<b>{n} selected</b> ({cls_txt}) — all actions are 1-Undo atomic.")
        self.delete_btn.setText(f"Delete ({n})" if n > 1 else "Delete")
        self.batch_kv_apply_btn.setText(f"Apply ({n})" if n > 1 else "Apply KV")

        models = {o.model for o in editable if o.model}
        if len(models) == 1 and not self.swap_model_edit.hasFocus():
            self.swap_model_edit.setText(next(iter(models)))
        self._set_enabled_state(True)
        self.same_model_btn.setEnabled(bool(models))
        scalable_props = [o for o in editable if o.classname.strip().lower() == "prop_static"]
        has_scalable = bool(scalable_props)
        self.batch_scale_row.setVisible(has_scalable)
        self.batch_scale_field.setEnabled(has_scalable)
        self.batch_scale_reset_btn.setEnabled(has_scalable)
        if has_scalable:
            self._updating_scale = True
            try:
                self.batch_scale_field.setValue(float(getattr(scalable_props[0], "scale", 1.0)))
            finally:
                self._updating_scale = False

    def _set_enabled_state(self, enabled: bool) -> None:
        for w in (
            self.dup_btn,
            self.same_model_btn,
            self.same_class_btn,
            self.delete_btn,
            self.random_yaw_btn,
            self.snap_ground_btn,
            self.align_normal_btn,
            self.swap_model_edit,
            self.browse_model_btn,
            self.swap_model_btn,
            self.batch_kv_key,
            self.batch_kv_val,
            self.batch_kv_apply_btn,
        ):
            w.setEnabled(enabled)

    def _emit_swap_model(self) -> None:
        mdl = self.swap_model_edit.text().strip()
        if mdl:
            self.swap_model_requested.emit(mdl)

    def _emit_batch_kv(self) -> None:
        key = self.batch_kv_key.currentText().strip()
        val = self.batch_kv_val.text().strip()
        if key:
            self.batch_kv_requested.emit({key: val})

    def _on_batch_scale_previewed(self, val: float) -> None:
        if not self._updating_scale:
            self.prop_scale_previewed.emit(quantize_stock_prop_scale(val))

    def _on_batch_scale_committed(self, val: float) -> None:
        if self._updating_scale:
            return
        q_val = quantize_stock_prop_scale(val)
        self._updating_scale = True
        try:
            self.batch_scale_field.setValue(q_val)
        finally:
            self._updating_scale = False
        self.prop_scale_committed.emit(q_val)

    def _on_batch_scale_cancelled(self, _restored: float) -> None:
        if not self._updating_scale:
            self.prop_scale_cancelled.emit()

    def _on_batch_scale_reset(self) -> None:
        self._updating_scale = True
        try:
            self.batch_scale_field.setValue(STOCK_PROP_SCALE_DEFAULT)
        finally:
            self._updating_scale = False
        self.prop_scale_committed.emit(STOCK_PROP_SCALE_DEFAULT)


class VmfSingleModelBar(QWidget):
    """Contextual model-swap & same-model batch selector shown for a single selected prop."""

    browse_swap_model_requested = Signal()
    select_same_model_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(5)

        self.swap_model_btn = QPushButton("Swap Model (3D)…", self)
        self.swap_model_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.swap_model_btn.setToolTip(
            "Pick a replacement 3D StudioMDL model for this prop (1 Undo, auto-sets foliage flags)."
        )
        self.swap_model_btn.clicked.connect(self.browse_swap_model_requested.emit)

        self.select_same_model_btn = QPushButton("Select Same", self)
        self.select_same_model_btn.setObjectName("subtleButton")
        self.select_same_model_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.select_same_model_btn.setToolTip(
            "Select all props in this VMF using the same model to batch-swap or edit them together."
        )
        self.select_same_model_btn.clicked.connect(self.select_same_model_requested.emit)

        row.addWidget(self.swap_model_btn, 3)
        row.addWidget(self.select_same_model_btn, 2)
        self.setVisible(False)

    def set_entity(self, obj: SceneObject | None, *, same_model_count: int = 0) -> None:
        if obj is None:
            self.setVisible(False)
            return
        mdl = str(obj.model or "").strip()
        is_mdl = mdl.lower().endswith(".mdl")
        has_model_role = is_mdl or str(obj.classname).lower().startswith("prop_")
        self.setVisible(has_model_role)
        if not has_model_role:
            return
        editable = not obj.locked and obj.origin_layer != "procedural_zone"
        self.swap_model_btn.setEnabled(editable)
        if is_mdl and same_model_count >= 2:
            self.select_same_model_btn.setText(f"Select All Same ({same_model_count})")
            self.select_same_model_btn.setEnabled(True)
            self.select_same_model_btn.setToolTip(
                f"Select all {same_model_count} props using this model to batch-swap all of them at once (1 Undo)."
            )
        elif is_mdl and same_model_count == 1:
            self.select_same_model_btn.setText("Only 1 in Map")
            self.select_same_model_btn.setEnabled(False)
            self.select_same_model_btn.setToolTip("No other editable entity uses this model in the VMF.")
        else:
            self.select_same_model_btn.setText("Select Same")
            self.select_same_model_btn.setEnabled(is_mdl)
            self.select_same_model_btn.setToolTip("Select all entities using the same model.")


__all__ = ["VmfBatchEditBar", "VmfSingleModelBar"]
