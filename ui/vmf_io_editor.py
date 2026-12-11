"""Qt Entity I/O (Connections / Outputs) Inspector & Broken-Target Warning Widget (VMF 4c).

Zero ``source.*`` or ``tools.*`` imports. Displays existing base-VMF outputs and non-destructive
``entity_io_overrides`` / ``AddedEntity.connections`` for the selected entity, allows adding,
editing, removing, and restoring base outputs, controls 2D/3D I/O arrow visibility, and surfaces
broken ``targetname`` references across the scene.
"""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core.scene import (
    EntityOutputEntry,
    IoPickedTargetResult,
    ResolvedEntityOutput,
    SceneObject,
    VmfIoGraph,
    suggest_fgd_outputs_for_classname,
)
from core.scene.vmf_io_graph import find_io_entry_validation_error

from .inspector_ui import inspector_field_label

_COMMON_OUTPUTS: tuple[str, ...] = (
    "OnNFCap",
    "OnImpCap",
    "OnNeutral",
    "OnTrigger",
    "OnStartTouch",
    "OnEndTouch",
    "OnEnable",
    "OnDisable",
    "OnMapSpawn",
    "OnBuilt",
    "OnKill",
    "OnPressed",
    "OnGameEnd",
)

_COMMON_INPUTS: tuple[str, ...] = (
    "InputNFOwnership",
    "InputIMPOwnership",
    "InputNeutral",
    "InputEnable",
    "InputDisable",
    "Enable",
    "Disable",
    "Toggle",
    "Trigger",
    "Kill",
    "SetNFTickets",
    "SetBETickets",
    "SetNFResources",
    "SetBEResources",
)

_SPECIAL_TARGETS: tuple[str, ...] = ("!activator", "!caller", "!self", "!player")

_IO_SCOPE_CHOICES: tuple[tuple[str, str], ...] = (
    ("selected", "Selected Entity"),
    ("all", "All Scene Links"),
    ("broken", "Broken Targets Only"),
    ("off", "Off"),
)


class VmfIoEditorWidget(QWidget):
    """Non-destructive Entity I/O (`Connections` / Outputs) editor and broken-target viewer."""

    scope_changed = Signal(str)                                 # "selected" | "all" | "broken" | "off"
    output_added = Signal(str, object)                          # (object_id, EntityOutputEntry)
    output_updated = Signal(str, object, object, str, object)   # (oid, entry, base_idx, ov_eid, added_idx)
    output_removed = Signal(str, object, str, object)           # (oid, base_idx, ov_eid, added_idx)
    output_restored = Signal(str, int)                          # (object_id, base_index)
    focus_object_requested = Signal(str)                        # object_id
    target_pick_toggled = Signal(bool)                          # True = start 2D/3D I/O pipette pick mode
    io_summary_changed = Signal(int, int, int)                  # (outgoing_count, incoming_count, broken_count)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._selected_obj: SceneObject | None = None
        self._rows: tuple[ResolvedEntityOutput, ...] = ()
        self._updating = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # 1) 2D/3D I/O Link Overlay scope selector
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)
        top_row.addWidget(inspector_field_label(self, "2D/3D Links", min_width=0))
        self.scope_combo = QComboBox(self)
        for val, lbl in _IO_SCOPE_CHOICES:
            self.scope_combo.addItem(lbl, val)
        self.scope_combo.currentIndexChanged.connect(self._on_scope_changed)
        top_row.addWidget(self.scope_combo, 1)
        self.broken_badge = QLabel("0 broken", self)
        self.broken_badge.setObjectName("hintLabel")
        top_row.addWidget(self.broken_badge)
        root.addLayout(top_row)

        self.entity_header_label = QLabel("Select an entity to inspect or edit Outputs.", self)
        self.entity_header_label.setObjectName("hintLabel")
        self.entity_header_label.setWordWrap(True)
        root.addWidget(self.entity_header_label)

        # 2) Outgoing Outputs table
        self.outputs_table = QTableWidget(0, 5, self)
        self.outputs_table.setHorizontalHeaderLabels(["Output", "Target", "Input", "Delay", "State"])
        self.outputs_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.outputs_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.outputs_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.outputs_table.verticalHeader().setVisible(False)
        self.outputs_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.outputs_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.outputs_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.outputs_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.outputs_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.outputs_table.setMaximumHeight(130)
        self.outputs_table.itemSelectionChanged.connect(self._on_row_selected)
        self.outputs_table.itemDoubleClicked.connect(self._on_output_double_clicked)
        root.addWidget(self.outputs_table)

        # 3) Inline Output Editor form (generous full-width Output & Target+Pipette rows)
        egrid = QGridLayout()
        egrid.setContentsMargins(0, 0, 0, 0)
        egrid.setHorizontalSpacing(6)
        egrid.setVerticalSpacing(5)
        egrid.setColumnStretch(1, 1)
        egrid.setColumnStretch(3, 1)

        def _configure_combo(cb: QComboBox) -> None:
            cb.setEditable(True)
            cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            cb.setMinimumContentsLength(6)
            cb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        self.output_combo = QComboBox(self)
        _configure_combo(self.output_combo)
        self.output_combo.addItems(_COMMON_OUTPUTS)

        self.target_combo = QComboBox(self)
        _configure_combo(self.target_combo)
        self.target_combo.addItems(_SPECIAL_TARGETS)

        self.target_pick_btn = QToolButton(self)
        self.target_pick_btn.setObjectName("toolOptionChip")
        self.target_pick_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.target_pick_btn.setText("⊕ Pick")
        self.target_pick_btn.setCheckable(True)
        self.target_pick_btn.setMinimumHeight(24)
        self.target_pick_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.target_pick_btn.setToolTip(
            "I/O Pipette: click a target entity directly in the 2D or 3D viewport to fill targetname & suggest FGD inputs."
        )
        self.target_pick_btn.toggled.connect(self._on_target_pick_toggled)

        self.auto_name_cb = QCheckBox("Auto-name", self)
        self.auto_name_cb.setChecked(True)
        self.auto_name_cb.setToolTip(
            "Automatically assign a unique targetname (1 Undo step) when picking an unnamed target entity."
        )

        target_row = QHBoxLayout()
        target_row.setContentsMargins(0, 0, 0, 0)
        target_row.setSpacing(5)
        target_row.addWidget(self.target_combo, 1)
        target_row.addWidget(self.target_pick_btn, 0)
        target_row.addWidget(self.auto_name_cb, 0)

        self.input_combo = QComboBox(self)
        _configure_combo(self.input_combo)
        self.input_combo.addItems(_COMMON_INPUTS)

        self.params_edit = QLineEdit(self)
        self.params_edit.setPlaceholderText("optional parameter")

        self.delay_spin = QDoubleSpinBox(self)
        self.delay_spin.setRange(0.0, 3600.0)
        self.delay_spin.setDecimals(2)
        self.delay_spin.setSingleStep(0.5)
        self.delay_spin.setSuffix(" s")

        self.times_spin = QSpinBox(self)
        self.times_spin.setRange(-1, 999)
        self.times_spin.setValue(-1)
        self.times_spin.setSpecialValueText("∞ (-1)")

        egrid.addWidget(inspector_field_label(self, "Output", min_width=0), 0, 0)
        egrid.addWidget(self.output_combo, 0, 1, 1, 3)

        egrid.addWidget(inspector_field_label(self, "Target", min_width=0), 1, 0)
        egrid.addLayout(target_row, 1, 1, 1, 3)

        egrid.addWidget(inspector_field_label(self, "Input", min_width=0), 2, 0)
        egrid.addWidget(self.input_combo, 2, 1)
        egrid.addWidget(inspector_field_label(self, "Param", min_width=0), 2, 2)
        egrid.addWidget(self.params_edit, 2, 3)

        egrid.addWidget(inspector_field_label(self, "Delay", min_width=0), 3, 0)
        egrid.addWidget(self.delay_spin, 3, 1)
        egrid.addWidget(inspector_field_label(self, "Refire", min_width=0), 3, 2)
        egrid.addWidget(self.times_spin, 3, 3)
        root.addLayout(egrid)

        self.validation_label = QLabel("", self)
        self.validation_label.setObjectName("ioValidationHint")
        self.validation_label.setStyleSheet("color: #ff6b81; font-size: 11px;")
        self.validation_label.setWordWrap(True)
        self.validation_label.setVisible(False)
        root.addWidget(self.validation_label)

        self.output_combo.currentTextChanged.connect(self._sync_button_states)
        self.target_combo.currentTextChanged.connect(self._sync_button_states)
        self.input_combo.currentTextChanged.connect(self._sync_button_states)
        self.params_edit.textChanged.connect(self._sync_button_states)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(4)
        self.add_btn = QPushButton("+ Add", self)
        self.add_btn.clicked.connect(self._emit_add)
        self.update_btn = QPushButton("Update", self)
        self.update_btn.clicked.connect(self._emit_update)
        self.remove_btn = QPushButton("Remove", self)
        self.remove_btn.clicked.connect(self._emit_remove)
        self.restore_btn = QPushButton("Restore", self)
        self.restore_btn.clicked.connect(self._emit_restore)
        for b in (self.add_btn, self.update_btn, self.remove_btn, self.restore_btn):
            btn_row.addWidget(b, 1)
        root.addLayout(btn_row)

        # 4) Incoming references summary + Global Broken Targetnames warning list
        self.incoming_label = QLabel("Incoming: —", self)
        self.incoming_label.setObjectName("hintLabel")
        self.incoming_label.setWordWrap(True)
        root.addWidget(self.incoming_label)

        self.broken_header = QLabel("<b>Broken targetname references (0)</b>", self)
        self.broken_header.setVisible(False)
        root.addWidget(self.broken_header)
        self.broken_list = QListWidget(self)
        self.broken_list.setMaximumHeight(88)
        self.broken_list.itemDoubleClicked.connect(self._on_broken_double_clicked)
        self.broken_list.setVisible(False)
        root.addWidget(self.broken_list)

        self._sync_button_states()

    # ------------------------------------------------------------------ Public Sync API

    def set_scope(self, scope: str) -> None:
        self._updating = True
        try:
            idx = self.scope_combo.findData(scope)
            if idx >= 0:
                self.scope_combo.setCurrentIndex(idx)
        finally:
            self._updating = False

    @property
    def auto_name_unnamed_target(self) -> bool:
        return bool(self.auto_name_cb.isChecked())

    def set_target_pick_active(self, active: bool) -> None:
        self.target_pick_btn.blockSignals(True)
        self.target_pick_btn.setChecked(bool(active))
        self.target_pick_btn.setText("Picking…" if active else "⊕ Pick")
        self.target_pick_btn.blockSignals(False)

    def apply_picked_target(self, result: IoPickedTargetResult) -> None:
        """Populate Target and prioritize matching FGD Inputs from a 2D/3D I/O Pipette pick."""
        self.set_target_pick_active(False)
        self._updating = True
        try:
            if result.targetname:
                if self.target_combo.findText(result.targetname) < 0:
                    self.target_combo.insertItem(0, result.targetname)
                self.target_combo.setCurrentText(result.targetname)
            if result.suggested_inputs:
                merged: list[str] = list(result.suggested_inputs)
                for inp in _COMMON_INPUTS:
                    if inp not in merged:
                        merged.append(inp)
                self.input_combo.clear()
                self.input_combo.addItems(merged)
                self.input_combo.setCurrentText(result.suggested_inputs[0])
        finally:
            self._updating = False

    def _on_target_pick_toggled(self, checked: bool) -> None:
        self.target_pick_btn.setText("Picking…" if checked else "⊕ Pick")
        if not self._updating:
            self.target_pick_toggled.emit(bool(checked))

    def set_io_state(
        self,
        selected_obj: SceneObject | None,
        outgoing_rows: Sequence[ResolvedEntityOutput],
        incoming_rows: Sequence[ResolvedEntityOutput],
        graph: VmfIoGraph,
    ) -> None:
        self._selected_obj = selected_obj
        self._rows = tuple(outgoing_rows)
        self._updating = True
        try:
            # Refresh targetname autocomplete dropdown while preserving current text
            cur_target = self.target_combo.currentText()
            self.target_combo.clear()
            for tn in graph.all_targetnames:
                self.target_combo.addItem(tn)
            for sp in _SPECIAL_TARGETS:
                self.target_combo.addItem(sp)
            self.target_combo.setCurrentText(cur_target)

            if selected_obj is None:
                self.entity_header_label.setText("Select an entity to inspect or edit Outputs.")
                self.target_pick_btn.setEnabled(False)
            else:
                self.target_pick_btn.setEnabled(True)
                tname = dict(selected_obj.kv).get("targetname", "")
                tn_txt = f" ('{tname}')" if tname else ""
                self.entity_header_label.setText(
                    f"<b>{selected_obj.classname}</b>{tn_txt} · {len(self._rows)} output(s)"
                )
                cur_out = self.output_combo.currentText()
                fgd_outs = suggest_fgd_outputs_for_classname(selected_obj.classname)
                merged_outs: list[str] = list(fgd_outs)
                for o in _COMMON_OUTPUTS:
                    if o not in merged_outs:
                        merged_outs.append(o)
                self.output_combo.clear()
                self.output_combo.addItems(merged_outs)
                if cur_out and cur_out in merged_outs:
                    self.output_combo.setCurrentText(cur_out)
                elif fgd_outs:
                    self.output_combo.setCurrentText(fgd_outs[0])

            self.outputs_table.setRowCount(len(self._rows))
            for r_idx, row in enumerate(self._rows):
                state_txt = row.origin_state
                if row.is_broken and row.origin_state != "removed":
                    state_txt = "BROKEN!"
                vals = (
                    row.output,
                    row.target or "(empty)",
                    f"{row.input_name}({row.params})" if row.params else row.input_name,
                    f"{row.delay:g}s",
                    state_txt,
                )
                for c_idx, txt in enumerate(vals):
                    item = QTableWidgetItem(txt)
                    if row.origin_state == "removed":
                        font = item.font()
                        font.setStrikeOut(True)
                        item.setFont(font)
                        item.setForeground(QBrush(QColor("#8c96a4")))
                    elif row.is_broken:
                        item.setForeground(QBrush(QColor("#ff526f")))
                    elif row.origin_state in ("added", "replaced"):
                        item.setForeground(QBrush(QColor("#52e08e")))
                    self.outputs_table.setItem(r_idx, c_idx, item)

            if incoming_rows:
                sample = ", ".join(
                    f"{r.source_targetname or r.source_classname}.{r.output}" for r in incoming_rows[:4]
                )
                more = f" (+{len(incoming_rows) - 4})" if len(incoming_rows) > 4 else ""
                self.incoming_label.setText(f"Incoming ({len(incoming_rows)}): {sample}{more}")
            else:
                self.incoming_label.setText("Incoming: none")

            # Broken targetnames list
            brk_cnt = graph.broken_count
            if brk_cnt > 0:
                self.broken_badge.setText(f"<b style='color:#ff526f;'>{brk_cnt} broken</b>")
                self.broken_header.setText(f"<b style='color:#ff526f;'>Broken targetname references ({brk_cnt})</b>")
            else:
                self.broken_badge.setText("0 broken")
                self.broken_header.setText("<b>Broken targetname references (0)</b>")

            self.broken_list.clear()
            has_broken = bool(graph.broken_outputs)
            self.broken_header.setVisible(has_broken)
            self.broken_list.setVisible(has_broken)
            if not has_broken:
                self.broken_list.addItem(QListWidgetItem("[OK] No broken entity I/O targetnames."))
            else:
                for brk in graph.broken_outputs:
                    why = " [deleted]" if brk.deleted_target_match else " [missing]"
                    src_lbl = brk.source_targetname or brk.source_classname
                    li = QListWidgetItem(
                        f"! {src_lbl}.{brk.output} → '{brk.target or '(empty)'}'.{brk.input_name}{why}"
                    )
                    li.setForeground(QBrush(QColor("#ff6b81")))
                    li.setData(Qt.ItemDataRole.UserRole, brk.source_object_id)
                    self.broken_list.addItem(li)
        finally:
            self._updating = False
        self._sync_button_states()
        self.io_summary_changed.emit(len(self._rows), len(incoming_rows), int(graph.broken_count))

    # ------------------------------------------------------------------ Internal Helpers

    def _selected_row(self) -> ResolvedEntityOutput | None:
        r = self.outputs_table.currentRow()
        if 0 <= r < len(self._rows):
            return self._rows[r]
        return None

    def form_validation_error(self) -> str | None:
        return find_io_entry_validation_error(
            output=self.output_combo.currentText(),
            target=self.target_combo.currentText(),
            input_name=self.input_combo.currentText(),
            params=self.params_edit.text(),
        )

    def _sync_button_states(self) -> None:
        editable = (
            self._selected_obj is not None
            and not self._selected_obj.locked
            and self._selected_obj.origin_layer != "procedural_zone"
        )
        err = self.form_validation_error()
        self.validation_label.setText(err or "")
        self.validation_label.setVisible(bool(err))
        valid = err is None
        row = self._selected_row()
        self.add_btn.setEnabled(editable and valid)
        self.update_btn.setEnabled(editable and valid and row is not None and row.origin_state != "removed")
        self.remove_btn.setEnabled(editable and row is not None and row.origin_state != "removed")
        self.restore_btn.setEnabled(
            editable
            and row is not None
            and row.base_index is not None
            and row.origin_state in ("removed", "replaced")
        )

    def _build_entry_from_form(self) -> EntityOutputEntry | None:
        err = self.form_validation_error()
        if err is not None:
            self.validation_label.setText(err)
            self.validation_label.setVisible(True)
            return None
        out_name = self.output_combo.currentText().strip()
        inp_name = self.input_combo.currentText().strip()
        if not out_name or not inp_name:
            return None
        try:
            return EntityOutputEntry(
                output=out_name,
                target=self.target_combo.currentText().strip(),
                input_name=inp_name,
                params=self.params_edit.text(),
                delay=float(self.delay_spin.value()),
                times=int(self.times_spin.value()),
            )
        except ValueError as exc:
            self.validation_label.setText(str(exc))
            self.validation_label.setVisible(True)
            return None

    def _on_scope_changed(self) -> None:
        if not self._updating:
            self.scope_changed.emit(str(self.scope_combo.currentData() or "selected"))

    def _on_row_selected(self) -> None:
        row = self._selected_row()
        if row is not None:
            self.output_combo.setCurrentText(row.output)
            self.target_combo.setCurrentText(row.target)
            self.input_combo.setCurrentText(row.input_name)
            self.params_edit.setText(row.params)
            self.delay_spin.setValue(float(row.delay))
            self.times_spin.setValue(int(row.times))
        self._sync_button_states()

    def _on_output_double_clicked(self, item: QTableWidgetItem) -> None:
        row = self._selected_row()
        if row is not None and row.target_object_ids:
            self.focus_object_requested.emit(row.target_object_ids[0])

    def _on_broken_double_clicked(self, item: QListWidgetItem) -> None:
        oid = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(oid, str) and oid:
            self.focus_object_requested.emit(oid)

    def _emit_add(self) -> None:
        if self._selected_obj is None:
            return
        entry = self._build_entry_from_form()
        if entry is not None:
            self.output_added.emit(self._selected_obj.object_id, entry)

    def _emit_update(self) -> None:
        row = self._selected_row()
        if self._selected_obj is None or row is None:
            return
        entry = self._build_entry_from_form()
        if entry is not None:
            self.output_updated.emit(
                self._selected_obj.object_id,
                entry,
                row.base_index,
                row.override_entry_id,
                row.added_index,
            )

    def _emit_remove(self) -> None:
        row = self._selected_row()
        if self._selected_obj is None or row is None:
            return
        self.output_removed.emit(
            self._selected_obj.object_id,
            row.base_index,
            row.override_entry_id,
            row.added_index,
        )

    def _emit_restore(self) -> None:
        row = self._selected_row()
        if self._selected_obj is None or row is None or row.base_index is None:
            return
        self.output_restored.emit(self._selected_obj.object_id, int(row.base_index))


__all__ = ["VmfIoEditorWidget"]
