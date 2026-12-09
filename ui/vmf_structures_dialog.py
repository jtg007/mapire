"""Studio dialog for VMF Structures (``func_detail``) & ``func_instance`` placement/editing (VMF 6b).

Zero ``source.*`` or ``tools.*`` imports. Manages non-destructive ``brush_group_ops``
(:class:`core.scene.VmfBrushStructure`) and ``prefab_instances`` (:class:`core.scene.VmfPrefabInstance`)
with full 1-Undo atomicity and off-main-thread sub-VMF bounds/``$param`` inspection.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.scene import (
    FIXUP_STYLE_LABELS,
    VMF_STRUCTURE_DEFAULTS,
    VMF_STRUCTURE_KINDS,
    VmfBrushStructure,
    VmfPrefabInstance,
)


def _spin(parent: QWidget, lo: float, hi: float, val: float = 0.0, *, step: float = 16.0, suffix: str = " HU") -> QDoubleSpinBox:
    sb = QDoubleSpinBox(parent)
    sb.setRange(lo, hi)
    sb.setSingleStep(step)
    sb.setDecimals(1)
    sb.setValue(val)
    if suffix:
        sb.setSuffix(suffix)
    return sb


class VmfStructuresDialog(QDialog):
    """Two-tab dialog for VMF ``func_detail`` Structures (``U``) & ``func_instance`` references."""

    # Structures tab signals
    structure_tool_mode_requested = Signal(str, float)          # (kind, yaw_deg)
    place_structure_center_requested = Signal(str, float)       # (kind, yaw_deg)
    structure_selected = Signal(object)                         # str | None
    structure_updated = Signal(object)                          # VmfBrushStructure
    structure_delete_requested = Signal(str)                    # structure_id

    # func_instance tab signals
    browse_instance_vmf_requested = Signal()
    place_instance_center_requested = Signal(str)               # file_path
    instance_selected = Signal(object)                          # str | None
    instance_updated = Signal(object)                           # VmfPrefabInstance
    instance_delete_requested = Signal(str)                     # instance_id
    inspect_instance_file_requested = Signal(str, object)       # (file_path, instance_id | None)

    focus_position_requested = Signal(float, float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("VMF Structures (func_detail) & func_instance")
        self.resize(780, 620)
        self._structures: tuple[VmfBrushStructure, ...] = ()
        self._instances: tuple[VmfPrefabInstance, ...] = ()
        self._updating = False

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.tabs = QTabWidget(self)
        self.tabs.addTab(self._build_structures_tab(), "Structures (func_detail · U)")
        self.tabs.addTab(self._build_instances_tab(), "Instances (func_instance)")
        root.addWidget(self.tabs, 1)

        self.status_label = QLabel("Non-destructive sidecar slots: brush_group_ops & prefab_instances", self)
        self.status_label.setObjectName("hintLabel")
        root.addWidget(self.status_label)

        footer = QHBoxLayout()
        footer.addStretch(1)
        close_btn = QPushButton("Close", self)
        close_btn.clicked.connect(self.close)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    # ------------------------------------------------------------------ Tab 1: Structures

    def _build_structures_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QVBoxLayout(w)
        lay.setSpacing(8)

        top = QHBoxLayout()
        top.addWidget(QLabel("Kind:", w))
        self.new_kind_combo = QComboBox(w)
        for k in VMF_STRUCTURE_KINDS:
            self.new_kind_combo.addItem(VMF_STRUCTURE_DEFAULTS[k][3], k)
        top.addWidget(self.new_kind_combo, 1)
        top.addWidget(QLabel("Yaw:", w))
        self.new_yaw_spin = _spin(w, 0.0, 359.9, 0.0, step=15.0, suffix="°")
        self.new_yaw_spin.setWrapping(True)
        top.addWidget(self.new_yaw_spin)
        self.place_u_btn = QPushButton("Place with U Tool (2D/3D)", w)
        self.place_u_btn.setObjectName("primaryButton")
        self.place_u_btn.clicked.connect(
            lambda: self.structure_tool_mode_requested.emit(
                str(self.new_kind_combo.currentData()), float(self.new_yaw_spin.value())
            )
        )
        self.place_center_btn = QPushButton("Place at Center", w)
        self.place_center_btn.clicked.connect(
            lambda: self.place_structure_center_requested.emit(
                str(self.new_kind_combo.currentData()), float(self.new_yaw_spin.value())
            )
        )
        top.addWidget(self.place_u_btn)
        top.addWidget(self.place_center_btn)
        lay.addLayout(top)

        self.struct_list = QListWidget(w)
        self.struct_list.setMaximumHeight(140)
        self.struct_list.currentRowChanged.connect(self._on_struct_row_changed)
        self.struct_list.itemDoubleClicked.connect(lambda _it: self._focus_selected_structure())
        lay.addWidget(self.struct_list)

        form = QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)
        self.st_kind_combo = QComboBox(w)
        for k in VMF_STRUCTURE_KINDS:
            self.st_kind_combo.addItem(VMF_STRUCTURE_DEFAULTS[k][3], k)
        self.st_x = _spin(w, -16384.0, 16384.0)
        self.st_y = _spin(w, -16384.0, 16384.0)
        self.st_z = _spin(w, -16384.0, 16384.0)
        self.st_yaw = _spin(w, 0.0, 359.9, 0.0, step=15.0, suffix="°")
        self.st_yaw.setWrapping(True)
        self.st_len = _spin(w, 48.0, 4096.0, 384.0, step=32.0)
        self.st_wid = _spin(w, 48.0, 4096.0, 320.0, step=32.0)
        self.st_hei = _spin(w, 48.0, 4096.0, 176.0, step=16.0)
        self.st_zoff = _spin(w, -1024.0, 1024.0, 0.0, step=8.0)
        self.st_mat_edit = QLineEdit(w)
        self.st_mat_edit.setPlaceholderText("Optional material override (empty = verified Empires concrete)")
        self.st_accents_cb = QCheckBox("Export verified cover accent props (barriers / hedgehogs)", w)
        self.st_accents_cb.setChecked(True)

        form.addWidget(QLabel("Kind", w), 0, 0)
        form.addWidget(self.st_kind_combo, 0, 1, 1, 3)
        form.addWidget(QLabel("Yaw", w), 0, 4)
        form.addWidget(self.st_yaw, 0, 5)
        form.addWidget(QLabel("X", w), 1, 0)
        form.addWidget(self.st_x, 1, 1)
        form.addWidget(QLabel("Y", w), 1, 2)
        form.addWidget(self.st_y, 1, 3)
        form.addWidget(QLabel("Z", w), 1, 4)
        form.addWidget(self.st_z, 1, 5)
        form.addWidget(QLabel("Length", w), 2, 0)
        form.addWidget(self.st_len, 2, 1)
        form.addWidget(QLabel("Width", w), 2, 2)
        form.addWidget(self.st_wid, 2, 3)
        form.addWidget(QLabel("Height", w), 2, 4)
        form.addWidget(self.st_hei, 2, 5)
        form.addWidget(QLabel("Z-Offset", w), 3, 0)
        form.addWidget(self.st_zoff, 3, 1)
        form.addWidget(QLabel("Material", w), 3, 2)
        form.addWidget(self.st_mat_edit, 3, 3, 1, 3)
        form.addWidget(self.st_accents_cb, 4, 0, 1, 6)
        lay.addLayout(form)

        sbtns = QHBoxLayout()
        self.st_apply_btn = QPushButton("Apply Changes (1-Undo)", w)
        self.st_apply_btn.clicked.connect(self._apply_structure_edit)
        self.st_rot_ccw_btn = QPushButton("−15°", w)
        self.st_rot_ccw_btn.clicked.connect(lambda: self._nudge_structure_yaw(-15.0))
        self.st_rot_cw_btn = QPushButton("+15°", w)
        self.st_rot_cw_btn.clicked.connect(lambda: self._nudge_structure_yaw(15.0))
        self.st_focus_btn = QPushButton("Focus", w)
        self.st_focus_btn.clicked.connect(self._focus_selected_structure)
        self.st_delete_btn = QPushButton("Delete", w)
        self.st_delete_btn.clicked.connect(self._delete_selected_structure)
        for b in (self.st_apply_btn, self.st_rot_ccw_btn, self.st_rot_cw_btn, self.st_focus_btn, self.st_delete_btn):
            sbtns.addWidget(b)
        sbtns.addStretch(1)
        lay.addLayout(sbtns)
        return w

    # ------------------------------------------------------------------ Tab 2: func_instance

    def _build_instances_tab(self) -> QWidget:
        w = QWidget(self)
        lay = QVBoxLayout(w)
        lay.setSpacing(8)

        add_row = QHBoxLayout()
        self.new_inst_file = QLineEdit(w)
        self.new_inst_file.setPlaceholderText("instances/bunker_cover.vmf")
        self.browse_inst_btn = QPushButton("Browse .vmf…", w)
        self.browse_inst_btn.clicked.connect(self.browse_instance_vmf_requested.emit)
        self.add_inst_btn = QPushButton("Add func_instance at Center", w)
        self.add_inst_btn.setObjectName("primaryButton")
        self.add_inst_btn.clicked.connect(
            lambda: self.place_instance_center_requested.emit(self.new_inst_file.text().strip())
        )
        add_row.addWidget(self.new_inst_file, 1)
        add_row.addWidget(self.browse_inst_btn)
        add_row.addWidget(self.add_inst_btn)
        lay.addLayout(add_row)

        self.inst_list = QListWidget(w)
        self.inst_list.setMaximumHeight(120)
        self.inst_list.currentRowChanged.connect(self._on_inst_row_changed)
        self.inst_list.itemDoubleClicked.connect(lambda _it: self._focus_selected_instance())
        lay.addWidget(self.inst_list)

        form = QGridLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)
        self.in_file = QLineEdit(w)
        self.in_targetname = QLineEdit(w)
        self.in_targetname.setPlaceholderText("Optional fixup prefix / targetname")
        self.in_fixup = QComboBox(w)
        for code, lbl in FIXUP_STYLE_LABELS:
            self.in_fixup.addItem(lbl, code)
        self.in_x = _spin(w, -16384.0, 16384.0)
        self.in_y = _spin(w, -16384.0, 16384.0)
        self.in_z = _spin(w, -16384.0, 16384.0)
        self.in_pitch = _spin(w, -180.0, 180.0, 0.0, step=15.0, suffix="°")
        self.in_yaw = _spin(w, 0.0, 359.9, 0.0, step=15.0, suffix="°")
        self.in_yaw.setWrapping(True)
        self.in_roll = _spin(w, -180.0, 180.0, 0.0, step=15.0, suffix="°")

        form.addWidget(QLabel("VMF File", w), 0, 0)
        form.addWidget(self.in_file, 0, 1, 1, 5)
        form.addWidget(QLabel("Targetname", w), 1, 0)
        form.addWidget(self.in_targetname, 1, 1, 1, 2)
        form.addWidget(QLabel("Fixup", w), 1, 3)
        form.addWidget(self.in_fixup, 1, 4, 1, 2)
        form.addWidget(QLabel("X", w), 2, 0)
        form.addWidget(self.in_x, 2, 1)
        form.addWidget(QLabel("Y", w), 2, 2)
        form.addWidget(self.in_y, 2, 3)
        form.addWidget(QLabel("Z", w), 2, 4)
        form.addWidget(self.in_z, 2, 5)
        form.addWidget(QLabel("Pitch", w), 3, 0)
        form.addWidget(self.in_pitch, 3, 1)
        form.addWidget(QLabel("Yaw", w), 3, 2)
        form.addWidget(self.in_yaw, 3, 3)
        form.addWidget(QLabel("Roll", w), 3, 4)
        form.addWidget(self.in_roll, 3, 5)
        lay.addLayout(form)

        # replace01.. fixup table
        rep_hdr = QHBoxLayout()
        rep_hdr.addWidget(QLabel("Parameter Fixups (replace01..):", w))
        rep_hdr.addStretch(1)
        self.add_param_btn = QPushButton("+ Add $param", w)
        self.add_param_btn.clicked.connect(self._add_fixup_row)
        self.del_param_btn = QPushButton("− Remove Row", w)
        self.del_param_btn.clicked.connect(self._remove_fixup_row)
        rep_hdr.addWidget(self.add_param_btn)
        rep_hdr.addWidget(self.del_param_btn)
        lay.addLayout(rep_hdr)

        self.replace_table = QTableWidget(0, 2, w)
        self.replace_table.setHorizontalHeaderLabels(["$Parameter", "Replacement Value"])
        self.replace_table.verticalHeader().setVisible(False)
        self.replace_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.replace_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.replace_table.setMaximumHeight(120)
        lay.addWidget(self.replace_table)

        ibtns = QHBoxLayout()
        self.in_apply_btn = QPushButton("Apply Instance (1-Undo)", w)
        self.in_apply_btn.clicked.connect(self._apply_instance_edit)
        self.in_inspect_btn = QPushButton("Scan Sub-VMF Bounds/$params", w)
        self.in_inspect_btn.clicked.connect(self._inspect_selected_instance)
        self.in_focus_btn = QPushButton("Focus", w)
        self.in_focus_btn.clicked.connect(self._focus_selected_instance)
        self.in_delete_btn = QPushButton("Delete", w)
        self.in_delete_btn.clicked.connect(self._delete_selected_instance)
        for b in (self.in_apply_btn, self.in_inspect_btn, self.in_focus_btn, self.in_delete_btn):
            ibtns.addWidget(b)
        ibtns.addStretch(1)
        lay.addLayout(ibtns)
        return w

    # ------------------------------------------------------------------ Public Sync

    def open_tab(self, index: int = 0) -> None:
        self.tabs.setCurrentIndex(max(0, min(index, self.tabs.count() - 1)))

    def set_items(
        self,
        structures: Sequence[VmfBrushStructure],
        instances: Sequence[VmfPrefabInstance],
        *,
        selected_structure_id: str | None = None,
        selected_instance_id: str | None = None,
    ) -> None:
        self._structures = tuple(structures)
        self._instances = tuple(instances)
        self._updating = True
        try:
            self.struct_list.clear()
            sel_s_row = -1
            for idx, st in enumerate(self._structures):
                txt = (
                    f"{st.structure_id} · {st.kind} ({st.length_hu:.0f}×{st.width_hu:.0f}×{st.height_hu:.0f}) "
                    f"@ ({st.origin[0]:.0f}, {st.origin[1]:.0f}, {st.origin[2]:.0f}) yaw {st.yaw_degrees:.0f}°"
                )
                self.struct_list.addItem(QListWidgetItem(txt))
                if st.structure_id == selected_structure_id:
                    sel_s_row = idx
            if self._structures:
                self.struct_list.setCurrentRow(sel_s_row if sel_s_row >= 0 else 0)

            self.inst_list.clear()
            sel_i_row = -1
            for idx, inst in enumerate(self._instances):
                txt = (
                    f"{inst.instance_id} · {inst.file or '(no file)'} "
                    f"@ ({inst.origin[0]:.0f}, {inst.origin[1]:.0f}, {inst.origin[2]:.0f}) "
                    f"[{len(inst.replace_params)} fixup(s)]"
                )
                self.inst_list.addItem(QListWidgetItem(txt))
                if inst.instance_id == selected_instance_id:
                    sel_i_row = idx
            if self._instances:
                self.inst_list.setCurrentRow(sel_i_row if sel_i_row >= 0 else 0)
        finally:
            self._updating = False
        self._populate_structure_form(self._selected_structure())
        self._populate_instance_form(self._selected_instance())
        self.status_label.setText(
            f"{len(self._structures)} func_detail structure(s) · {len(self._instances)} func_instance reference(s)"
        )

    def set_browsed_instance_file(self, normalized_path: str) -> None:
        self.new_inst_file.setText(normalized_path)
        if self._selected_instance() is not None and not self.in_file.text().strip():
            self.in_file.setText(normalized_path)

    def merge_discovered_fixup_params(self, params: Sequence[str]) -> None:
        existing = set()
        for r in range(self.replace_table.rowCount()):
            it = self.replace_table.item(r, 0)
            if it is not None and it.text().strip():
                existing.add(it.text().strip().lower())
        for p in params:
            if p.lower() not in existing:
                row = self.replace_table.rowCount()
                self.replace_table.insertRow(row)
                self.replace_table.setItem(row, 0, QTableWidgetItem(p))
                self.replace_table.setItem(row, 1, QTableWidgetItem(""))

    # ------------------------------------------------------------------ Internal Helpers

    def _selected_structure(self) -> VmfBrushStructure | None:
        row = self.struct_list.currentRow()
        return self._structures[row] if 0 <= row < len(self._structures) else None

    def _selected_instance(self) -> VmfPrefabInstance | None:
        row = self.inst_list.currentRow()
        return self._instances[row] if 0 <= row < len(self._instances) else None

    def _populate_structure_form(self, st: VmfBrushStructure | None) -> None:
        enabled = st is not None
        for w in (
            self.st_kind_combo, self.st_x, self.st_y, self.st_z, self.st_yaw,
            self.st_len, self.st_wid, self.st_hei, self.st_zoff, self.st_mat_edit,
            self.st_accents_cb, self.st_apply_btn, self.st_rot_ccw_btn,
            self.st_rot_cw_btn, self.st_focus_btn, self.st_delete_btn,
        ):
            w.setEnabled(enabled)
        if st is None:
            return
        idx = self.st_kind_combo.findData(st.kind)
        if idx >= 0:
            self.st_kind_combo.setCurrentIndex(idx)
        self.st_x.setValue(st.origin[0])
        self.st_y.setValue(st.origin[1])
        self.st_z.setValue(st.origin[2])
        self.st_yaw.setValue(st.yaw_degrees)
        self.st_len.setValue(st.length_hu)
        self.st_wid.setValue(st.width_hu)
        self.st_hei.setValue(st.height_hu)
        self.st_zoff.setValue(st.z_offset_hu)
        self.st_mat_edit.setText(st.material_override)
        self.st_accents_cb.setChecked(st.include_accent_props)

    def _populate_instance_form(self, inst: VmfPrefabInstance | None) -> None:
        enabled = inst is not None
        for w in (
            self.in_file, self.in_targetname, self.in_fixup, self.in_x, self.in_y, self.in_z,
            self.in_pitch, self.in_yaw, self.in_roll, self.replace_table,
            self.add_param_btn, self.del_param_btn, self.in_apply_btn,
            self.in_inspect_btn, self.in_focus_btn, self.in_delete_btn,
        ):
            w.setEnabled(enabled)
        self.replace_table.setRowCount(0)
        if inst is None:
            return
        self.in_file.setText(inst.file)
        self.in_targetname.setText(inst.targetname)
        idx = self.in_fixup.findData(int(inst.fixup_style))
        if idx >= 0:
            self.in_fixup.setCurrentIndex(idx)
        self.in_x.setValue(inst.origin[0])
        self.in_y.setValue(inst.origin[1])
        self.in_z.setValue(inst.origin[2])
        self.in_pitch.setValue(inst.angles[0])
        self.in_yaw.setValue(inst.angles[1])
        self.in_roll.setValue(inst.angles[2])
        self.replace_table.setRowCount(len(inst.replace_params))
        for r, (k, v) in enumerate(inst.replace_params):
            self.replace_table.setItem(r, 0, QTableWidgetItem(k))
            self.replace_table.setItem(r, 1, QTableWidgetItem(v))

    def _on_struct_row_changed(self, _row: int) -> None:
        st = self._selected_structure()
        self._populate_structure_form(st)
        if not self._updating:
            self.structure_selected.emit(st.structure_id if st is not None else None)

    def _on_inst_row_changed(self, _row: int) -> None:
        inst = self._selected_instance()
        self._populate_instance_form(inst)
        if not self._updating:
            self.instance_selected.emit(inst.instance_id if inst is not None else None)

    def _apply_structure_edit(self) -> None:
        st = self._selected_structure()
        if st is None:
            return
        updated = replace(
            st,
            kind=str(self.st_kind_combo.currentData()),  # type: ignore[arg-type]
            origin=(float(self.st_x.value()), float(self.st_y.value()), float(self.st_z.value())),
            yaw_degrees=float(self.st_yaw.value()) % 360.0,
            length_hu=float(self.st_len.value()),
            width_hu=float(self.st_wid.value()),
            height_hu=float(self.st_hei.value()),
            z_offset_hu=float(self.st_zoff.value()),
            material_override=self.st_mat_edit.text().strip(),
            include_accent_props=bool(self.st_accents_cb.isChecked()),
        )
        self.structure_updated.emit(updated)

    def _nudge_structure_yaw(self, delta: float) -> None:
        st = self._selected_structure()
        if st is None:
            return
        self.structure_updated.emit(replace(st, yaw_degrees=(st.yaw_degrees + float(delta)) % 360.0))

    def _focus_selected_structure(self) -> None:
        st = self._selected_structure()
        if st is not None:
            self.focus_position_requested.emit(*st.origin)

    def _delete_selected_structure(self) -> None:
        st = self._selected_structure()
        if st is not None:
            self.structure_delete_requested.emit(st.structure_id)

    def _add_fixup_row(self) -> None:
        row = self.replace_table.rowCount()
        self.replace_table.insertRow(row)
        self.replace_table.setItem(row, 0, QTableWidgetItem(f"$param{row + 1}"))
        self.replace_table.setItem(row, 1, QTableWidgetItem(""))

    def _remove_fixup_row(self) -> None:
        row = self.replace_table.currentRow()
        if row >= 0:
            self.replace_table.removeRow(row)

    def _collect_fixups(self) -> tuple[tuple[str, str], ...]:
        out: list[tuple[str, str]] = []
        for r in range(self.replace_table.rowCount()):
            k_it = self.replace_table.item(r, 0)
            v_it = self.replace_table.item(r, 1)
            k = k_it.text().strip() if k_it is not None else ""
            v = v_it.text().strip() if v_it is not None else ""
            if k:
                out.append((k, v))
        return tuple(out)

    def _apply_instance_edit(self) -> None:
        inst = self._selected_instance()
        if inst is None:
            return
        updated = replace(
            inst,
            file=self.in_file.text().strip(),
            origin=(float(self.in_x.value()), float(self.in_y.value()), float(self.in_z.value())),
            angles=(float(self.in_pitch.value()), float(self.in_yaw.value()) % 360.0, float(self.in_roll.value())),
            fixup_style=int(self.in_fixup.currentData() or 0),
            targetname=self.in_targetname.text().strip(),
            replace_params=self._collect_fixups(),
        )
        self.instance_updated.emit(updated)

    def _inspect_selected_instance(self) -> None:
        inst = self._selected_instance()
        if inst is not None and self.in_file.text().strip():
            self.inspect_instance_file_requested.emit(self.in_file.text().strip(), inst.instance_id)

    def _focus_selected_instance(self) -> None:
        inst = self._selected_instance()
        if inst is not None:
            self.focus_position_requested.emit(*inst.origin)

    def _delete_selected_instance(self) -> None:
        inst = self._selected_instance()
        if inst is not None:
            self.instance_delete_requested.emit(inst.instance_id)


__all__ = ["VmfStructuresDialog"]
