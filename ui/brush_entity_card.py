"""Studio Inspector Card for ConvexBrush & Multi-Solid FGD Brush Entities (Etappe 3C.3).

Mounted in ``VmfSceneTabWidget`` (context mode ``"brush"``) and available in procedural
mode whenever one or more :class:`ConvexBrush` solids are selected:
- Displays solid count & membership header (*"3 Solids in `trigger_multiple`"* or *"Worldspawn Brush"*).
- 1-click **Tie to Entity (`Ctrl+T`)**, **Move to World (`Ctrl+Shift+W`)**, and
  **↺ Reset to Base VMF** (for thawed base-VMF brushes).
- Searchable FGD SolidClass selector (``EntityMetadataCatalog.solid_classnames()``) +
  1-click recommended tool-texture helper for volume classes.
- Optional Pivot ``Origin (X / Y / Z)`` spinboxes + *Center Pivot* button (with 3D pivot marker).
- Reuses :class:`VmfFgdPropertyList` for full inline FGD keyvalues & spawnflags checkboxes,
  plus direct access to Entity I/O + 3D I/O Pipette.

Zero ``source.*`` or ``tools.*`` imports. Zero main-thread disk I/O.
"""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import QStringListModel, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QCompleter,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.brush_entities import (
    BrushEntityRecord,
    DEFAULT_TIE_BRUSH_CLASSNAME,
    brush_entity_to_virtual_scene_object,
    class_uses_pivot_origin,
    compound_brushes_center,
    recommended_tool_material_for_brush_class,
)
from core.convex_brush import ConvexBrush
from core.scene.entity_catalog import (
    EntityMetadataCatalog,
    default_entity_metadata_catalog,
    parse_spawnflags_int,
    toggle_spawnflag_bit,
)

from .inspector_ui import inspector_field_label, inspector_section
from .vmf_fgd_property_list import VmfFgdPropertyList


class BrushEntityInspectorCard(QWidget):
    """Right-sidebar Inspector card for selected ``ConvexBrush`` & ``BrushEntityRecord`` objects."""

    tie_to_entity_requested = Signal(str)                        # classname
    move_to_world_requested = Signal()
    reset_thawed_solid_requested = Signal(int)                   # source_base_solid_id
    entity_classname_changed = Signal(str, str)                  # (brush_entity_id, new_classname)
    entity_kv_changed = Signal(str, object, bool)                # (brush_entity_id, dict[str, str], record_history)
    entity_kv_reset_requested = Signal(str, str)                 # (brush_entity_id, key)
    entity_origin_changed = Signal(str, object)                  # (brush_entity_id, (x, y, z) | None)
    entity_apply_tool_material_requested = Signal(str)           # brush_entity_id
    open_io_editor_requested = Signal(str)                       # brush_entity_id

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._catalog: EntityMetadataCatalog = default_entity_metadata_catalog()
        self._brushes: tuple[ConvexBrush, ...] = ()
        self._all_brushes: tuple[ConvexBrush, ...] = ()
        self._record: BrushEntityRecord | None = None
        self._thawed_solid_id: int | None = None
        self._updating: bool = False
        self._flag_checks: list[tuple[int, QCheckBox]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        # ---- Section 1: Brush / Entity Membership Header + Quick Actions
        self.count_badge = QLabel("", self)
        self.count_badge.setObjectName("hintLabel")
        box, lay = inspector_section(self, "BRUSH ENTITY", self.count_badge)

        self.title_label = QLabel("No brush selected", box)
        self.title_label.setWordWrap(True)
        self.title_label.setStyleSheet("font-weight: 600; font-size: 12px;")
        lay.addWidget(self.title_label)

        self.subtitle_label = QLabel("", box)
        self.subtitle_label.setObjectName("hintLabel")
        self.subtitle_label.setWordWrap(True)
        lay.addWidget(self.subtitle_label)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        self.tie_btn = QPushButton("Tie to Entity (Ctrl+T)", box)
        self.tie_btn.setToolTip("Group selected brushes into one FGD brush entity (default: func_detail).")
        self.tie_btn.clicked.connect(self._on_tie_clicked)
        self.to_world_btn = QPushButton("To World (Ctrl+Shift+W)", box)
        self.to_world_btn.setObjectName("subtleButton")
        self.to_world_btn.setToolTip("Move selected brushes back to worldspawn and remove empty brush-entity shells.")
        self.to_world_btn.clicked.connect(lambda _chk=False: self.move_to_world_requested.emit())
        btn_row.addWidget(self.tie_btn, 1)
        btn_row.addWidget(self.to_world_btn, 1)
        lay.addLayout(btn_row)

        self.reset_base_btn = QPushButton("↺ Reset Thawed Brush to Original VMF", box)
        self.reset_base_btn.setObjectName("subtleButton")
        self.reset_base_btn.setToolTip(
            "Remove all overlay brushes derived from this thawed base-VMF solid and restore the original solid."
        )
        self.reset_base_btn.setVisible(False)
        self.reset_base_btn.clicked.connect(self._on_reset_base_clicked)
        lay.addWidget(self.reset_base_btn)

        # ---- Searchable FGD SolidClass dropdown + optional Tool Texture assistant
        cls_row = QHBoxLayout()
        cls_row.setContentsMargins(0, 0, 0, 0)
        cls_row.setSpacing(6)
        cls_row.addWidget(inspector_field_label(box, "SolidClass", min_width=64))
        self.class_combo = QComboBox(box)
        self.class_combo.setEditable(True)
        self.class_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.class_combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.class_combo.setFixedHeight(26)
        self.class_combo.setToolTip("Searchable FGD SolidClass (func_detail, func_door, trigger_multiple, emp_cap_point…).")
        self._populate_solid_classes()
        self.class_combo.activated.connect(self._on_class_committed)
        if self.class_combo.lineEdit() is not None:
            self.class_combo.lineEdit().editingFinished.connect(self._on_class_committed)
        cls_row.addWidget(self.class_combo, 1)
        lay.addLayout(cls_row)

        self.tool_mat_btn = QPushButton("Apply Recommended Tool Texture", box)
        self.tool_mat_btn.setObjectName("subtleButton")
        self.tool_mat_btn.setVisible(False)
        self.tool_mat_btn.clicked.connect(self._on_apply_tool_mat_clicked)
        lay.addWidget(self.tool_mat_btn)

        # ---- Optional Hinge / Pivot Origin (X / Y / Z)
        self._origin_host = QWidget(box)
        orig_lay = QVBoxLayout(self._origin_host)
        orig_lay.setContentsMargins(0, 2, 0, 0)
        orig_lay.setSpacing(4)
        orig_hdr = QHBoxLayout()
        orig_hdr.setContentsMargins(0, 0, 0, 0)
        orig_hdr.setSpacing(6)
        orig_hdr.addWidget(inspector_field_label(self._origin_host, "Pivot Origin", min_width=64), 1)
        self.center_origin_btn = QPushButton("Center", self._origin_host)
        self.center_origin_btn.setObjectName("subtleButton")
        self.center_origin_btn.setFixedHeight(22)
        self.center_origin_btn.setToolTip("Set pivot origin_hu to the compound AABB center of member solids.")
        self.center_origin_btn.clicked.connect(self._on_center_origin_clicked)
        self.clear_origin_btn = QPushButton("Clear", self._origin_host)
        self.clear_origin_btn.setObjectName("subtleButton")
        self.clear_origin_btn.setFixedHeight(22)
        self.clear_origin_btn.setToolTip("Remove explicit origin keyvalue from this brush entity.")
        self.clear_origin_btn.clicked.connect(self._on_clear_origin_clicked)
        orig_hdr.addWidget(self.center_origin_btn)
        orig_hdr.addWidget(self.clear_origin_btn)
        orig_lay.addLayout(orig_hdr)

        spin_grid = QGridLayout()
        spin_grid.setContentsMargins(0, 0, 0, 0)
        spin_grid.setHorizontalSpacing(4)
        self.origin_spins: list[QDoubleSpinBox] = []
        for idx, axis_lbl in enumerate(("X", "Y", "Z")):
            sp = QDoubleSpinBox(self._origin_host)
            sp.setRange(-16384.0, 16384.0)
            sp.setDecimals(1)
            sp.setSingleStep(8.0)
            sp.setPrefix(f"{axis_lbl}: ")
            sp.setFixedHeight(24)
            sp.editingFinished.connect(self._on_origin_edited)
            spin_grid.addWidget(sp, 0, idx)
            self.origin_spins.append(sp)
        orig_lay.addLayout(spin_grid)
        lay.addWidget(self._origin_host)

        # ---- Direct Entity I/O + 3D Pipette shortcut
        io_row = QHBoxLayout()
        io_row.setContentsMargins(0, 2, 0, 0)
        io_row.setSpacing(6)
        self.io_status_label = QLabel("I/O: 0 outputs", box)
        self.io_status_label.setObjectName("hintLabel")
        self.io_open_btn = QPushButton("Entity I/O & Pipette…", box)
        self.io_open_btn.setObjectName("subtleButton")
        self.io_open_btn.setFixedHeight(24)
        self.io_open_btn.setToolTip("Open Entity I/O Outputs & 3D Target Pipette for this Brush Entity.")
        self.io_open_btn.clicked.connect(self._on_open_io_clicked)
        io_row.addWidget(self.io_status_label, 1)
        io_row.addWidget(self.io_open_btn, 0)
        lay.addLayout(io_row)
        root.addWidget(box)

        # ---- Section 2: FGD Spawnflags + Inline Keyvalues (reuses VmfFgdPropertyList!)
        self._kv_box, kv_lay = inspector_section(self, "FGD KEYVALUES & FLAGS")
        self._flags_host = QWidget(self._kv_box)
        self._flags_lay = QGridLayout(self._flags_host)
        self._flags_lay.setContentsMargins(0, 0, 0, 4)
        self._flags_lay.setHorizontalSpacing(6)
        self._flags_lay.setVerticalSpacing(2)
        self._flags_host.setVisible(False)
        kv_lay.addWidget(self._flags_host)

        self.kv_list = VmfFgdPropertyList(self._kv_box)
        self.kv_list.kv_changed.connect(self.entity_kv_changed.emit)
        self.kv_list.kv_reset_requested.connect(self.entity_kv_reset_requested.emit)
        kv_lay.addWidget(self.kv_list)
        self._kv_box.setVisible(False)
        root.addWidget(self._kv_box)

    def set_metadata_catalog(self, catalog: EntityMetadataCatalog | None) -> None:
        if catalog is None:
            return
        self._catalog = catalog
        self._populate_solid_classes()

    def _populate_solid_classes(self) -> None:
        names = list(self._catalog.solid_classnames())
        if DEFAULT_TIE_BRUSH_CLASSNAME not in names:
            names.insert(0, DEFAULT_TIE_BRUSH_CLASSNAME)
        was = self.class_combo.blockSignals(True)
        try:
            cur = self.class_combo.currentText().strip()
            self.class_combo.clear()
            self.class_combo.addItems(names)
            comp = QCompleter(QStringListModel(names, self.class_combo), self.class_combo)
            comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
            comp.setFilterMode(Qt.MatchFlag.MatchContains)
            self.class_combo.setCompleter(comp)
            if cur:
                idx = self.class_combo.findText(cur, Qt.MatchFlag.MatchFixedString)
                if idx >= 0:
                    self.class_combo.setCurrentIndex(idx)
                else:
                    self.class_combo.setEditText(cur)
        finally:
            self.class_combo.blockSignals(was)

    def _clear_flag_checks(self) -> None:
        for _bit, cb in self._flag_checks:
            self._flags_lay.removeWidget(cb)
            cb.setParent(None)
            cb.deleteLater()
        self._flag_checks.clear()

    def _rebuild_spawnflags(self, record: BrushEntityRecord | None) -> None:
        self._clear_flag_checks()
        if record is None:
            self._flags_host.setVisible(False)
            return
        meta = self._catalog.get(record.classname)
        if meta is None or not meta.spawnflags:
            self._flags_host.setVisible(False)
            return
        cur_val = parse_spawnflags_int(record.properties_dict())
        for idx, sf in enumerate(meta.spawnflags):
            cb = QCheckBox(sf.label, self._flags_host)
            cb.setChecked(bool(cur_val & sf.bit))
            cb.toggled.connect(lambda checked, b=sf.bit: self._on_spawnflag_toggled(b, checked))
            self._flags_lay.addWidget(cb, idx // 2, idx % 2)
            self._flag_checks.append((sf.bit, cb))
        self._flags_host.setVisible(True)

    def set_brush_selection(
        self,
        selected_brushes: Sequence[ConvexBrush],
        *,
        all_brushes: Sequence[ConvexBrush] = (),
        brush_entities: Sequence[BrushEntityRecord] = (),
        is_vmf_mode: bool = True,
    ) -> None:
        """Update the card for the currently selected ``ConvexBrush`` solid(s)."""
        self._brushes = tuple(selected_brushes)
        self._all_brushes = tuple(all_brushes) if all_brushes else self._brushes
        ent_by_id = {e.brush_entity_id: e for e in brush_entities}

        entity_ids = sorted({b.brush_entity_id for b in self._brushes if b.brush_entity_id and b.brush_entity_id in ent_by_id})
        record: BrushEntityRecord | None = ent_by_id[entity_ids[0]] if len(entity_ids) == 1 else None
        self._record = record

        thawed_ids = sorted({int(b.source_base_solid_id) for b in self._brushes if b.source_base_solid_id is not None})
        self._thawed_solid_id = thawed_ids[0] if (is_vmf_mode and len(thawed_ids) == 1) else None

        self._updating = True
        try:
            n_sel = len(self._brushes)
            self.tie_btn.setEnabled(n_sel > 0)
            self.to_world_btn.setEnabled(n_sel > 0 and any(bool(b.brush_entity_id) or b.target_class != "worldspawn" for b in self._brushes))
            self.reset_base_btn.setVisible(self._thawed_solid_id is not None)
            if self._thawed_solid_id is not None:
                self.reset_base_btn.setText(f"↺ Reset Solid #{self._thawed_solid_id} to Base VMF")

            if n_sel == 0:
                self.title_label.setText("No brush selected")
                self.subtitle_label.setText("")
                self.count_badge.setText("")
                self._origin_host.setVisible(False)
                self.tool_mat_btn.setVisible(False)
                self._kv_box.setVisible(False)
                self.io_open_btn.setEnabled(False)
                self.io_status_label.setText("I/O: —")
                return

            if record is not None:
                members = [b for b in self._all_brushes if b.brush_entity_id == record.brush_entity_id]
                solid_cnt = len(members)
                tn = record.targetname
                tn_suffix = f" ({tn})" if tn else ""
                self.title_label.setText(
                    f"{solid_cnt} Solid{'s' if solid_cnt != 1 else ''} in {record.classname}{tn_suffix}"
                )
                self.count_badge.setText(record.brush_entity_id)
                sub_parts = [f"Selected {n_sel}/{solid_cnt} solid(s)"]
                if self._thawed_solid_id is not None:
                    sub_parts.append(f"Thawed from base solid #{self._thawed_solid_id}")
                self.subtitle_label.setText(" · ".join(sub_parts))

                idx = self.class_combo.findText(record.classname, Qt.MatchFlag.MatchFixedString)
                if idx >= 0:
                    self.class_combo.setCurrentIndex(idx)
                else:
                    self.class_combo.setEditText(record.classname)
                self.class_combo.setEnabled(True)

                rec_mat = recommended_tool_material_for_brush_class(record.classname)
                self.tool_mat_btn.setVisible(rec_mat is not None)
                if rec_mat is not None:
                    self.tool_mat_btn.setText(f"Apply {rec_mat}")

                eff_origin = record.origin_hu or compound_brushes_center(members or self._brushes)
                self._origin_host.setVisible(True)
                self.clear_origin_btn.setEnabled(record.origin_hu is not None)
                for axis_i, sp in enumerate(self.origin_spins):
                    sp.setValue(float(eff_origin[axis_i]))
                pivot_hint = "Pivot (active)" if record.origin_hu is not None else (
                    "Pivot (auto-center on edit)" if class_uses_pivot_origin(record.classname) else "Origin (optional)"
                )
                self._origin_host.setToolTip(pivot_hint)

                io_cnt = len(record.connections)
                self.io_status_label.setText(f"I/O: {io_cnt} output{'s' if io_cnt != 1 else ''}")
                self.io_open_btn.setEnabled(is_vmf_mode)

                vobj = brush_entity_to_virtual_scene_object(record, members or self._brushes)
                meta = self._catalog.get(record.classname)
                self._rebuild_spawnflags(record)
                self.kv_list.set_entity(vobj, base_obj=None, meta=meta, editable=True)
                self._kv_box.setVisible(True)
            else:
                if len(entity_ids) > 1:
                    self.title_label.setText(f"{n_sel} Brushes across {len(entity_ids)} Brush Entities")
                    self.subtitle_label.setText("Press Ctrl+T to merge into one Brush Entity or Ctrl+Shift+W -> worldspawn.")
                else:
                    first = self._brushes[0]
                    role = first.target_class if n_sel == 1 else "mixed"
                    self.title_label.setText(
                        f"{n_sel} Standalone Brush{'es' if n_sel != 1 else ''} ({role})"
                    )
                    sub = f"Primary material: {first.primary_material}"
                    if self._thawed_solid_id is not None:
                        sub += f" · Thawed solid #{self._thawed_solid_id}"
                    self.subtitle_label.setText(sub)
                self.count_badge.setText(f"{n_sel} sel")
                self.class_combo.setEnabled(True)
                if not self.class_combo.currentText().strip():
                    self.class_combo.setCurrentText(DEFAULT_TIE_BRUSH_CLASSNAME)
                self.tool_mat_btn.setVisible(False)
                self._origin_host.setVisible(False)
                self.io_status_label.setText("Tie to an entity to edit Keyvalues & I/O")
                self.io_open_btn.setEnabled(False)
                self._rebuild_spawnflags(None)
                self._kv_box.setVisible(False)
        finally:
            self._updating = False

    def _on_tie_clicked(self) -> None:
        cls_name = self.class_combo.currentText().strip() or DEFAULT_TIE_BRUSH_CLASSNAME
        self.tie_to_entity_requested.emit(cls_name)

    def _on_reset_base_clicked(self) -> None:
        if self._thawed_solid_id is not None:
            self.reset_thawed_solid_requested.emit(int(self._thawed_solid_id))

    def _on_class_committed(self, *_args) -> None:
        if self._updating or self._record is None:
            return
        new_cls = self.class_combo.currentText().strip().lower()
        if new_cls and new_cls != self._record.classname:
            self.entity_classname_changed.emit(self._record.brush_entity_id, new_cls)

    def _on_apply_tool_mat_clicked(self) -> None:
        if self._record is not None:
            self.entity_apply_tool_material_requested.emit(self._record.brush_entity_id)

    def _on_origin_edited(self) -> None:
        if self._updating or self._record is None:
            return
        vals = tuple(round(float(sp.value()), 2) for sp in self.origin_spins)
        self.entity_origin_changed.emit(self._record.brush_entity_id, vals)

    def _on_center_origin_clicked(self) -> None:
        if self._record is None:
            return
        members = [b for b in self._all_brushes if b.brush_entity_id == self._record.brush_entity_id]
        center = compound_brushes_center(members or self._brushes)
        self.entity_origin_changed.emit(self._record.brush_entity_id, center)

    def _on_clear_origin_clicked(self) -> None:
        if self._record is not None:
            self.entity_origin_changed.emit(self._record.brush_entity_id, None)

    def _on_spawnflag_toggled(self, bit: int, checked: bool) -> None:
        if self._updating or self._record is None:
            return
        cur_val = parse_spawnflags_int(self._record.properties_dict())
        nxt_val = toggle_spawnflag_bit(cur_val, int(bit), bool(checked))
        self.entity_kv_changed.emit(self._record.brush_entity_id, {"spawnflags": str(nxt_val)}, True)

    def _on_open_io_clicked(self) -> None:
        if self._record is not None:
            self.open_io_editor_requested.emit(self._record.brush_entity_id)


__all__ = ["BrushEntityInspectorCard"]
