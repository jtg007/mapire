"""Full FGD-backed VMF entity inspector: X/Y/Z, Pitch/Yaw/Roll, Spawnflags & KV table (VMF 1a).

Strictly free of ``source.*`` and ``tools.*`` imports. Consumes immutable
:class:`core.scene.EntityMetadataCatalog` DTOs and emits clean editing signals.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.scene.entity_catalog import (
    EntityClassMetadata,
    EntityKvRow,
    EntityKvSpec,
    EntityMetadataCatalog,
    build_entity_kv_rows,
    default_entity_metadata_catalog,
    parse_spawnflags_int,
    toggle_spawnflag_bit,
)
from core.scene.interfaces import SceneObject

from .inspector_ui import inspector_field_label

_COMMON_KV_KEYS: tuple[str, ...] = (
    "fademindist",
    "fademaxdist",
    "disableshadows",
    "disableselfshadowing",
    "ignorenormals",
    "solid",
    "skin",
    "model",
    "targetname",
    "rendercolor",
)

_COLOR_OVERRIDE_FG = QColor("#67e8f9")
_COLOR_ADDED_FG = QColor("#86efac")
_COLOR_DEFAULT_FG = QColor("#94a3b8")
_COLOR_BASE_FG = QColor("#d6dce6")


class VmfFgdKvEditor(QWidget):
    """Full selected-entity transform (X/Y/Z, Pitch/Yaw/Roll), spawnflags & FGD keyvalue editor."""

    transform_applied = Signal(str, object, object, bool)  # (object_id, origin, angles, ground_snap)
    kv_applied = Signal(str, object)                       # (object_id, dict[str, str])
    kv_reset_requested = Signal(str, str)                  # (object_id, key)
    duplicate_requested = Signal(str)                      # object_id
    delete_requested = Signal(str)                         # object_id
    restore_requested = Signal(int)                        # hammer_id

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._catalog: EntityMetadataCatalog = default_entity_metadata_catalog()
        self._obj: SceneObject | None = None
        self._base_obj: SceneObject | None = None
        self._meta: EntityClassMetadata | None = None
        self._rows: tuple[EntityKvRow, ...] = ()
        self._updating = False
        self._spawnflag_checks: list[tuple[int, QCheckBox]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Header summary
        self.sel_info_label = QLabel("Click a prop or entity in 2D/3D or the Outliner to inspect.", self)
        self.sel_info_label.setObjectName("hintLabel")
        self.sel_info_label.setWordWrap(True)
        root.addWidget(self.sel_info_label)

        # Position (X, Y, Z) + Rotation (Pitch, Yaw, Roll)
        tf_grid = QGridLayout()
        tf_grid.setContentsMargins(0, 0, 0, 0)
        tf_grid.setHorizontalSpacing(6)
        tf_grid.setVerticalSpacing(5)
        self.spin_x = self._make_coord_spin()
        self.spin_y = self._make_coord_spin()
        self.spin_z = self._make_coord_spin()
        self.spin_pitch = self._make_angle_spin()
        self.spin_yaw = self._make_angle_spin()
        self.spin_roll = self._make_angle_spin()

        tf_grid.addWidget(inspector_field_label(self, "X", min_width=24), 0, 0)
        tf_grid.addWidget(self.spin_x, 0, 1)
        tf_grid.addWidget(inspector_field_label(self, "Y", min_width=24), 0, 2)
        tf_grid.addWidget(self.spin_y, 0, 3)
        tf_grid.addWidget(inspector_field_label(self, "Z", min_width=24), 1, 0)
        tf_grid.addWidget(self.spin_z, 1, 1)
        tf_grid.addWidget(inspector_field_label(self, "Pitch", min_width=32), 1, 2)
        tf_grid.addWidget(self.spin_pitch, 1, 3)
        tf_grid.addWidget(inspector_field_label(self, "Yaw", min_width=24), 2, 0)
        tf_grid.addWidget(self.spin_yaw, 2, 1)
        tf_grid.addWidget(inspector_field_label(self, "Roll", min_width=32), 2, 2)
        tf_grid.addWidget(self.spin_roll, 2, 3)
        root.addLayout(tf_grid)

        tf_btns = QHBoxLayout()
        tf_btns.setContentsMargins(0, 0, 0, 0)
        tf_btns.setSpacing(5)
        self.apply_tf_btn = QPushButton("Apply", self)
        self.apply_tf_btn.clicked.connect(lambda: self._emit_transform(ground_snap=False))
        self.snap_z_btn = QPushButton("Snap Z", self)
        self.snap_z_btn.clicked.connect(lambda: self._emit_transform(ground_snap=True))
        self.dup_ent_btn = QPushButton("Dup", self)
        self.dup_ent_btn.setToolTip("Duplicate selected entity (Ctrl+D)")
        self.dup_ent_btn.clicked.connect(self._emit_duplicate)
        self.delete_ent_btn = QPushButton("Delete", self)
        self.delete_ent_btn.clicked.connect(self._emit_delete)
        self.restore_ent_btn = QPushButton("Revert", self)
        self.restore_ent_btn.setToolTip("Revert all overlay overrides on this base entity back to the original VMF.")
        self.restore_ent_btn.clicked.connect(self._emit_restore)
        for btn in (self.apply_tf_btn, self.snap_z_btn, self.dup_ent_btn, self.delete_ent_btn, self.restore_ent_btn):
            tf_btns.addWidget(btn)
        root.addLayout(tf_btns)

        # Spawnflags group (shown dynamically when FGD defines flags or entity carries spawnflags)
        self.spawnflags_box = QFrame(self)
        self.spawnflags_box.setFrameShape(QFrame.Shape.NoFrame)
        sf_layout = QVBoxLayout(self.spawnflags_box)
        sf_layout.setContentsMargins(0, 2, 0, 2)
        sf_layout.setSpacing(3)
        sf_hdr = QHBoxLayout()
        sf_hdr.setContentsMargins(0, 0, 0, 0)
        sf_hdr.setSpacing(6)
        self.spawnflags_label = QLabel("Spawnflags (0)", self.spawnflags_box)
        self.spawnflags_label.setObjectName("hintLabel")
        self.spawnflags_reset_btn = QPushButton("↺", self.spawnflags_box)
        self.spawnflags_reset_btn.setFixedWidth(26)
        self.spawnflags_reset_btn.setToolTip("Reset spawnflags back to base VMF value")
        self.spawnflags_reset_btn.clicked.connect(self._emit_reset_spawnflags)
        sf_hdr.addWidget(self.spawnflags_label, 1)
        sf_hdr.addWidget(self.spawnflags_reset_btn)
        sf_layout.addLayout(sf_hdr)
        self._sf_checks_layout = QVBoxLayout()
        self._sf_checks_layout.setContentsMargins(4, 0, 0, 0)
        self._sf_checks_layout.setSpacing(2)
        sf_layout.addLayout(self._sf_checks_layout)
        self.spawnflags_box.setVisible(False)
        root.addWidget(self.spawnflags_box)

        # Keyvalues header + FGD defaults toggle
        kv_hdr = QHBoxLayout()
        kv_hdr.setContentsMargins(0, 2, 0, 0)
        kv_hdr.setSpacing(6)
        kv_title = QLabel("Keyvalues", self)
        kv_title.setObjectName("hintLabel")
        self.show_fgd_defaults_cb = QCheckBox("Show FGD defaults", self)
        self.show_fgd_defaults_cb.setChecked(False)
        self.show_fgd_defaults_cb.toggled.connect(self._rebuild_kv_table)
        kv_hdr.addWidget(kv_title, 1)
        kv_hdr.addWidget(self.show_fgd_defaults_cb)
        root.addLayout(kv_hdr)

        # Full KV Table (Key | Value | Status/Reset)
        self.kv_table = QTableWidget(0, 3, self)
        self.kv_table.setHorizontalHeaderLabels(["Key", "Value", "State"])
        self.kv_table.verticalHeader().setVisible(False)
        self.kv_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.kv_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.kv_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.kv_table.setMinimumHeight(130)
        self.kv_table.setMaximumHeight(210)
        hdr = self.kv_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.kv_table.setColumnWidth(0, 118)
        self.kv_table.itemSelectionChanged.connect(self._on_kv_row_selected)
        root.addWidget(self.kv_table)

        # Smart FGD KV editor row
        self.kv_hint_label = QLabel("", self)
        self.kv_hint_label.setObjectName("hintLabel")
        self.kv_hint_label.setWordWrap(True)
        self.kv_hint_label.setVisible(False)
        root.addWidget(self.kv_hint_label)

        kv_edit_row = QHBoxLayout()
        kv_edit_row.setContentsMargins(0, 0, 0, 0)
        kv_edit_row.setSpacing(5)
        self.kv_key_combo = QComboBox(self)
        self.kv_key_combo.setEditable(True)
        self.kv_key_combo.addItems(list(_COMMON_KV_KEYS))
        self.kv_key_combo.currentTextChanged.connect(self._on_kv_key_changed)

        self.kv_val_stack = QStackedWidget(self)
        self.kv_val_edit = QLineEdit(self)
        self.kv_val_edit.setPlaceholderText("value")
        self.kv_val_edit.returnPressed.connect(self._emit_kv)
        self.kv_choices_combo = QComboBox(self)
        self.kv_choices_combo.setEditable(True)
        self.kv_val_stack.addWidget(self.kv_val_edit)      # index 0: free text / typed
        self.kv_val_stack.addWidget(self.kv_choices_combo)  # index 1: FGD choices

        self.kv_apply_btn = QPushButton("Set KV", self)
        self.kv_apply_btn.clicked.connect(self._emit_kv)
        self.kv_reset_btn = QPushButton("↺", self)
        self.kv_reset_btn.setFixedWidth(28)
        self.kv_reset_btn.setToolTip("Reset selected keyvalue back to base VMF value (or remove added KV).")
        self.kv_reset_btn.clicked.connect(self._emit_reset_current_kv)

        kv_edit_row.addWidget(self.kv_key_combo, 1)
        kv_edit_row.addWidget(self.kv_val_stack, 1)
        kv_edit_row.addWidget(self.kv_apply_btn)
        kv_edit_row.addWidget(self.kv_reset_btn)
        root.addLayout(kv_edit_row)

        self._set_controls_enabled(False)

    def _make_coord_spin(self) -> QDoubleSpinBox:
        sp = QDoubleSpinBox(self)
        sp.setRange(-32768.0, 32768.0)
        sp.setDecimals(1)
        sp.setSingleStep(16.0)
        return sp

    def _make_angle_spin(self) -> QDoubleSpinBox:
        sp = QDoubleSpinBox(self)
        sp.setRange(-360.0, 360.0)
        sp.setDecimals(1)
        sp.setSingleStep(15.0)
        sp.setSuffix("°")
        return sp

    # ------------------------------------------------------------------ Public API

    def set_metadata_catalog(self, catalog: EntityMetadataCatalog | None) -> None:
        self._catalog = catalog if catalog is not None else default_entity_metadata_catalog()
        if self._obj is not None:
            self._meta = self._catalog.describe(self._obj.classname)
            self._rebuild_key_combo()
            self._rebuild_spawnflags()
            self._rebuild_kv_table()
            self._sync_value_editor_for_key(self.kv_key_combo.currentText().strip())

    def set_entity(
        self,
        obj: SceneObject | None,
        *,
        base_obj: SceneObject | None = None,
        multi_count: int = 0,
    ) -> None:
        self._obj = obj
        self._base_obj = base_obj
        if obj is None:
            self._meta = None
            self._rows = ()
            if multi_count > 1:
                self.sel_info_label.setText(f"<b>{multi_count} entities selected</b> — use Batch Edit below.")
            else:
                self.sel_info_label.setText("Click a prop or entity in 2D/3D or the Outliner to inspect.")
            self.kv_table.setRowCount(0)
            self.spawnflags_box.setVisible(False)
            self.kv_hint_label.setVisible(False)
            self._set_controls_enabled(False)
            return

        self._meta = self._catalog.describe(obj.classname)
        hid_txt = f"Hammer #{obj.hammer_id}" if obj.hammer_id is not None else f"Overlay {obj.object_id}"
        mdl_txt = f"<br>Model: <code>{obj.model}</code>" if obj.model else ""
        multi_suffix = f" · <b>+{multi_count - 1} more selected</b>" if multi_count > 1 else ""
        self.sel_info_label.setText(
            f"<b>{obj.classname}</b> ({hid_txt} · layer: <b>{obj.origin_layer}</b>{multi_suffix}){mdl_txt}"
        )
        self.sel_info_label.setToolTip(self._meta.description if self._meta is not None else "")

        self._updating = True
        try:
            self.spin_x.setValue(float(obj.origin[0]))
            self.spin_y.setValue(float(obj.origin[1]))
            self.spin_z.setValue(float(obj.origin[2]))
            self.spin_pitch.setValue(float(obj.angles[0]))
            self.spin_yaw.setValue(float(obj.angles[1]))
            self.spin_roll.setValue(float(obj.angles[2]))
            self._rebuild_key_combo()
            self._rebuild_spawnflags()
            self._rebuild_kv_table()
            self._sync_value_editor_for_key(self.kv_key_combo.currentText().strip())
        finally:
            self._updating = False

        editable = not obj.locked and obj.origin_layer != "procedural_zone"
        self._set_controls_enabled(editable)

    def current_kv_rows(self) -> tuple[EntityKvRow, ...]:
        return self._rows

    # ------------------------------------------------------------------ Internal helpers

    def _set_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self.spin_x,
            self.spin_y,
            self.spin_z,
            self.spin_pitch,
            self.spin_yaw,
            self.spin_roll,
            self.apply_tf_btn,
            self.snap_z_btn,
            self.dup_ent_btn,
            self.delete_ent_btn,
            self.kv_key_combo,
            self.kv_val_edit,
            self.kv_choices_combo,
            self.kv_apply_btn,
            self.show_fgd_defaults_cb,
        ):
            w.setEnabled(enabled)
        for _bit, cb in self._spawnflag_checks:
            cb.setEnabled(enabled)
        can_revert_all = (
            enabled
            and self._obj is not None
            and self._obj.hammer_id is not None
            and self._obj.origin_layer == "override"
        )
        self.restore_ent_btn.setEnabled(can_revert_all)
        self._update_reset_kv_button_state(enabled)

    def _update_reset_kv_button_state(self, editable: bool | None = None) -> None:
        if editable is None:
            editable = self._obj is not None and not self._obj.locked and self._obj.origin_layer != "procedural_zone"
        key_l = self.kv_key_combo.currentText().strip().lower()
        can_reset = False
        if editable and self._obj is not None and key_l:
            for row in self._rows:
                if row.key.lower() == key_l and (row.is_overridden or row.is_added):
                    can_reset = True
                    break
        self.kv_reset_btn.setEnabled(can_reset)

    def _rebuild_key_combo(self) -> None:
        prev = self.kv_key_combo.currentText().strip()
        keys: list[str] = []
        seen: set[str] = set()
        if self._meta is not None:
            for spec in self._meta.keyvalues:
                kl = spec.name.lower()
                if kl in ("classname", "origin", "angles", "spawnflags", "id", "hammerid") or kl in seen:
                    continue
                keys.append(spec.name)
                seen.add(kl)
        if self._obj is not None:
            for k, _ in self._obj.kv:
                ks = str(k)
                kl = ks.lower()
                if kl.startswith("_mapire_") or kl in ("classname", "origin", "angles", "spawnflags") or kl in seen:
                    continue
                keys.append(ks)
                seen.add(kl)
        for k in _COMMON_KV_KEYS:
            if k.lower() not in seen:
                keys.append(k)
                seen.add(k.lower())

        self.kv_key_combo.blockSignals(True)
        try:
            self.kv_key_combo.clear()
            self.kv_key_combo.addItems(keys)
            if prev:
                idx = self.kv_key_combo.findText(prev, Qt.MatchFlag.MatchFixedString)
                if idx >= 0:
                    self.kv_key_combo.setCurrentIndex(idx)
                else:
                    self.kv_key_combo.setEditText(prev)
        finally:
            self.kv_key_combo.blockSignals(False)

    def _rebuild_spawnflags(self) -> None:
        # Clear previous checkboxes
        while self._sf_checks_layout.count():
            item = self._sf_checks_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._spawnflag_checks.clear()

        if self._obj is None:
            self.spawnflags_box.setVisible(False)
            return

        kv_map = dict(self._obj.kv)
        cur_flags = parse_spawnflags_int(kv_map)
        base_flags = parse_spawnflags_int(dict(self._base_obj.kv)) if self._base_obj is not None else cur_flags
        has_base_sf = (
            self._base_obj is not None
            and any(str(k).lower() == "spawnflags" for k, _ in self._base_obj.kv)
        )
        has_cur_sf = any(str(k).lower() == "spawnflags" for k, _ in self._obj.kv)
        sf_overridden = (
            self._obj.hammer_id is not None
            and (cur_flags != base_flags or (has_cur_sf and not has_base_sf))
        )

        defs = self._meta.spawnflags if self._meta is not None else ()
        if not defs and not has_cur_sf:
            self.spawnflags_box.setVisible(False)
            return

        status_suffix = " · Override" if sf_overridden else ""
        self.spawnflags_label.setText(f"Spawnflags ({cur_flags}){status_suffix}")
        self.spawnflags_reset_btn.setVisible(sf_overridden)
        self.spawnflags_reset_btn.setEnabled(sf_overridden and not self._obj.locked)

        editable = not self._obj.locked and self._obj.origin_layer != "procedural_zone"
        for sf in defs:
            cb = QCheckBox(f"[{sf.bit}] {sf.label}", self.spawnflags_box)
            cb.setChecked(bool(cur_flags & sf.bit))
            cb.setEnabled(editable)
            cb.toggled.connect(lambda checked, bit=sf.bit: self._on_spawnflag_toggled(bit, checked))
            self._sf_checks_layout.addWidget(cb)
            self._spawnflag_checks.append((sf.bit, cb))

        self.spawnflags_box.setVisible(True)

    def _rebuild_kv_table(self) -> None:
        if self._obj is None:
            self._rows = ()
            self.kv_table.setRowCount(0)
            return
        self._rows = build_entity_kv_rows(
            self._obj,
            base_obj=self._base_obj,
            meta=self._meta,
            include_fgd_unset=bool(self.show_fgd_defaults_cb.isChecked()),
        )
        editable = not self._obj.locked and self._obj.origin_layer != "procedural_zone"
        bold_font = QFont(self.font())
        bold_font.setBold(True)

        self.kv_table.blockSignals(True)
        try:
            self.kv_table.setRowCount(len(self._rows))
            for idx, row in enumerate(self._rows):
                key_item = QTableWidgetItem(row.key)
                val_text = row.effective_value
                if row.spec is not None and row.spec.choices:
                    ch_lbl = row.spec.choice_label(row.effective_value)
                    if ch_lbl:
                        val_text = f"{row.effective_value} ({ch_lbl})"
                val_item = QTableWidgetItem(val_text)

                if row.is_overridden:
                    fg = _COLOR_OVERRIDE_FG
                    key_item.setFont(bold_font)
                    val_item.setFont(bold_font)
                elif row.is_added:
                    fg = _COLOR_ADDED_FG
                elif row.is_from_fgd_only:
                    fg = _COLOR_DEFAULT_FG
                else:
                    fg = _COLOR_BASE_FG

                brush = QBrush(fg)
                key_item.setForeground(brush)
                val_item.setForeground(brush)

                tip_parts: list[str] = []
                if row.spec is not None:
                    tip_parts.append(f"{row.spec.label} ({row.spec.value_type})")
                    if row.spec.default:
                        tip_parts.append(f"FGD default: {row.spec.default}")
                    if row.spec.description:
                        tip_parts.append(row.spec.description)
                if row.is_overridden:
                    tip_parts.append(
                        f"Base VMF: {row.base_value!r}" if row.base_value is not None else "Added in overlay"
                    )
                tip = "\n".join(tip_parts)
                key_item.setToolTip(tip)
                val_item.setToolTip(tip)
                key_item.setData(Qt.ItemDataRole.UserRole, row.key)

                self.kv_table.setItem(idx, 0, key_item)
                self.kv_table.setItem(idx, 1, val_item)

                if row.is_overridden and editable:
                    reset_btn = QPushButton("Ovr ↺", self.kv_table)
                    reset_btn.setToolTip(
                        f"Reset '{row.key}' to base VMF value ({row.base_value!r})"
                        if row.base_value is not None
                        else f"Remove overlay key '{row.key}'"
                    )
                    reset_btn.setMaximumHeight(22)
                    reset_btn.clicked.connect(lambda _checked=False, k=row.key: self._emit_reset_key(k))
                    self.kv_table.setCellWidget(idx, 2, reset_btn)
                else:
                    state_item = QTableWidgetItem(row.status_label)
                    state_item.setForeground(brush)
                    state_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.kv_table.setItem(idx, 2, state_item)
        finally:
            self.kv_table.blockSignals(False)
        self._update_reset_kv_button_state(editable)

    def _on_kv_row_selected(self) -> None:
        if self._updating:
            return
        row_idx = self.kv_table.currentRow()
        if 0 <= row_idx < len(self._rows):
            row = self._rows[row_idx]
            self.kv_key_combo.blockSignals(True)
            try:
                idx = self.kv_key_combo.findText(row.key, Qt.MatchFlag.MatchFixedString)
                if idx >= 0:
                    self.kv_key_combo.setCurrentIndex(idx)
                else:
                    self.kv_key_combo.setEditText(row.key)
            finally:
                self.kv_key_combo.blockSignals(False)
            self._sync_value_editor_for_key(row.key)

    def _on_kv_key_changed(self, text: str) -> None:
        if self._updating:
            return
        self._sync_value_editor_for_key(text.strip())

    def _current_kv_value_for(self, key: str) -> str:
        if self._obj is None or not key:
            return ""
        kl = key.lower()
        for k, v in self._obj.kv:
            if str(k).lower() == kl:
                return str(v)
        if kl == "model" and self._obj.model:
            return str(self._obj.model)
        spec = self._meta.kv_by_name(key) if self._meta is not None else None
        return spec.default if spec is not None else ""

    def _sync_value_editor_for_key(self, key: str) -> None:
        spec: EntityKvSpec | None = self._meta.kv_by_name(key) if (self._meta is not None and key) else None
        val = self._current_kv_value_for(key)

        if spec is not None and (spec.choices or spec.value_type == "boolean"):
            choices = spec.choices or ()
            self.kv_choices_combo.blockSignals(True)
            try:
                self.kv_choices_combo.clear()
                matched_idx = -1
                for i, ch in enumerate(choices):
                    self.kv_choices_combo.addItem(ch.display_text, ch.value)
                    if ch.value == val:
                        matched_idx = i
                if matched_idx >= 0:
                    self.kv_choices_combo.setCurrentIndex(matched_idx)
                else:
                    self.kv_choices_combo.setEditText(val)
            finally:
                self.kv_choices_combo.blockSignals(False)
            self.kv_val_stack.setCurrentIndex(1)
        else:
            self.kv_val_edit.setText(val)
            if spec is not None:
                ph = f"{spec.value_type}" + (f" · default: {spec.default}" if spec.default else "")
                self.kv_val_edit.setPlaceholderText(ph)
            else:
                self.kv_val_edit.setPlaceholderText("value")
            self.kv_val_stack.setCurrentIndex(0)

        if spec is not None and (spec.display_name or spec.description):
            parts = [f"<b>{spec.label}</b> (<code>{spec.value_type}</code>)"]
            if spec.default:
                parts.append(f"default: <code>{spec.default}</code>")
            if spec.description:
                parts.append(spec.description)
            self.kv_hint_label.setText(" · ".join(parts))
            self.kv_hint_label.setVisible(True)
        else:
            self.kv_hint_label.setVisible(False)
        self._update_reset_kv_button_state()

    def active_kv_value_text(self) -> str:
        """Resolve the raw string value currently entered in either the text box or choices combo."""

        if self.kv_val_stack.currentIndex() == 1:
            idx = self.kv_choices_combo.currentIndex()
            cur_text = self.kv_choices_combo.currentText().strip()
            if idx >= 0 and self.kv_choices_combo.itemText(idx) == cur_text:
                data = self.kv_choices_combo.itemData(idx)
                if data is not None:
                    return str(data)
            if " — " in cur_text:
                return cur_text.split(" — ", 1)[0].strip()
            return cur_text
        return self.kv_val_edit.text().strip()

    # ------------------------------------------------------------------ Emitters

    def _emit_transform(self, *, ground_snap: bool) -> None:
        if self._obj is None:
            return
        origin = (float(self.spin_x.value()), float(self.spin_y.value()), float(self.spin_z.value()))
        angles = (float(self.spin_pitch.value()), float(self.spin_yaw.value()), float(self.spin_roll.value()))
        self.transform_applied.emit(self._obj.object_id, origin, angles, ground_snap)

    def _emit_kv(self) -> None:
        if self._obj is None:
            return
        key = self.kv_key_combo.currentText().strip()
        if not key:
            return
        val = self.active_kv_value_text()
        self.kv_applied.emit(self._obj.object_id, {key: val})

    def _emit_reset_key(self, key: str) -> None:
        if self._obj is not None and key:
            self.kv_reset_requested.emit(self._obj.object_id, key)

    def _emit_reset_current_kv(self) -> None:
        key = self.kv_key_combo.currentText().strip()
        if self._obj is not None and key:
            self.kv_reset_requested.emit(self._obj.object_id, key)

    def _emit_reset_spawnflags(self) -> None:
        if self._obj is not None:
            self.kv_reset_requested.emit(self._obj.object_id, "spawnflags")

    def _on_spawnflag_toggled(self, bit: int, checked: bool) -> None:
        if self._updating or self._obj is None:
            return
        cur_flags = parse_spawnflags_int(dict(self._obj.kv))
        nxt_flags = toggle_spawnflag_bit(cur_flags, bit, checked)
        if nxt_flags != cur_flags or not any(str(k).lower() == "spawnflags" for k, _ in self._obj.kv):
            self.kv_applied.emit(self._obj.object_id, {"spawnflags": str(nxt_flags)})

    def _emit_duplicate(self) -> None:
        if self._obj is not None:
            self.duplicate_requested.emit(self._obj.object_id)

    def _emit_delete(self) -> None:
        if self._obj is not None:
            self.delete_requested.emit(self._obj.object_id)

    def _emit_restore(self) -> None:
        if self._obj is not None and self._obj.hammer_id is not None:
            self.restore_requested.emit(int(self._obj.hammer_id))


__all__ = ["VmfFgdKvEditor"]
