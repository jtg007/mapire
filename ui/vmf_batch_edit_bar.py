"""Multi-select & atomic 1-Undo batch editing widget for VMF overlay scenes (VMF 1c).

Strictly free of ``source.*`` and ``tools.*`` imports.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.scene.interfaces import SceneObject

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

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._selected: tuple[SceneObject, ...] = ()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self.summary_label = QLabel("Select 1+ entities (Shift-click / 2D box / Outliner) for batch ops.", self)
        self.summary_label.setObjectName("hintLabel")
        self.summary_label.setWordWrap(True)
        root.addWidget(self.summary_label)

        # Row 1: Duplicate, Same Model, Same Class, Delete
        sel_row = QHBoxLayout()
        sel_row.setContentsMargins(0, 0, 0, 0)
        sel_row.setSpacing(5)
        self.dup_btn = QPushButton("Duplicate (Ctrl+D)", self)
        self.dup_btn.clicked.connect(self.duplicate_requested.emit)
        self.same_model_btn = QPushButton("Same Model", self)
        self.same_model_btn.clicked.connect(self.select_same_model_requested.emit)
        self.same_class_btn = QPushButton("Same Class", self)
        self.same_class_btn.clicked.connect(self.select_same_class_requested.emit)
        self.delete_btn = QPushButton("Delete", self)
        self.delete_btn.clicked.connect(self.delete_requested.emit)
        sel_row.addWidget(self.dup_btn, 2)
        sel_row.addWidget(self.same_model_btn, 1)
        sel_row.addWidget(self.same_class_btn, 1)
        sel_row.addWidget(self.delete_btn, 1)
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
        self.swap_model_edit.returnPressed.connect(self._emit_swap_model)
        self.browse_model_btn = QPushButton("3D…", self)
        self.browse_model_btn.setToolTip("Pick a replacement StudioMDL model in the 3D Prop Picker.")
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
        self.batch_kv_key.addItems(list(_BATCH_KV_KEYS))
        self.batch_kv_val = QLineEdit(self)
        self.batch_kv_val.setPlaceholderText("value")
        self.batch_kv_val.returnPressed.connect(self._emit_batch_kv)
        self.batch_kv_apply_btn = QPushButton("Apply KV", self)
        self.batch_kv_apply_btn.clicked.connect(self._emit_batch_kv)
        kv_row.addWidget(self.batch_kv_key, 1)
        kv_row.addWidget(self.batch_kv_val, 1)
        kv_row.addWidget(self.batch_kv_apply_btn)
        root.addLayout(kv_row)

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


__all__ = ["VmfBatchEditBar"]
