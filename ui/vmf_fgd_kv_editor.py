"""Precision Studio VMF entity inspector: Hero Card, Drag-Scrub Transform, Smart Essentials & Inline FGD.

Strictly free of ``source.*`` and ``tools.*`` imports. Consumes immutable
:class:`core.scene.EntityMetadataCatalog` DTOs and delegates specialized sections to
:class:`ui.vmf_entity_essential_card.VmfEntityEssentialCard` and
:class:`ui.vmf_fgd_property_list.VmfFgdPropertyList`.
"""

from __future__ import annotations

from PySide6.QtCore import QSettings, QSize, Qt, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.scene.entity_catalog import (
    EntityClassMetadata,
    EntityKvRow,
    EntityMetadataCatalog,
    default_entity_metadata_catalog,
    parse_spawnflags_int,
    toggle_spawnflag_bit,
)
from core.scene.interfaces import SceneObject

from .collapsible_drawer import CollapsibleAdvancedSection
from .inspector_ui import inspector_field_label
from .studio_controls import AxisScrubField
from .vmf_entity_essential_card import VmfEntityEssentialCard
from .vmf_fgd_property_list import VmfFgdPropertyList

_LAYER_BADGE_TEXT: dict[str, str] = {
    "base": "BASE",
    "override": "MODIFIED",
    "added": "ADDED",
    "procedural_zone": "PROC",
}


def _friendly_entity_title(obj: SceneObject) -> str:
    kv = {str(k).lower(): str(v).strip() for k, v in obj.kv}
    tname = kv.get("targetname", "")
    if tname:
        return tname
    if obj.model:
        stem = str(obj.model).replace("\\", "/").rsplit("/", 1)[-1]
        if stem.lower().endswith(".mdl"):
            stem = stem[:-4]
        if stem:
            return stem
    return obj.classname


class VmfFgdKvEditor(QWidget):
    """Selection-First Entity Hero Card, Drag-to-Scrub Transform, Smart Essentials & Inline FGD editor."""

    transform_changed = Signal(str, object, object, bool, bool)  # (object_id, origin, angles, ground_snap, record_history)
    kv_changed = Signal(str, object, bool)                       # (object_id, dict[str, str], record_history)
    prop_scale_previewed = Signal(float)
    prop_scale_committed = Signal(float)
    prop_scale_cancelled = Signal()
    kv_reset_requested = Signal(str, str)                        # (object_id, key)
    focus_requested = Signal(str)                                # object_id
    duplicate_requested = Signal(str)                            # object_id
    delete_requested = Signal(str)                               # object_id
    restore_requested = Signal(int)                              # hammer_id

    def __init__(self, parent: QWidget | None = None, *, settings: QSettings | None = None) -> None:
        super().__init__(parent)
        self._catalog: EntityMetadataCatalog = default_entity_metadata_catalog()
        self._obj: SceneObject | None = None
        self._base_obj: SceneObject | None = None
        self._meta: EntityClassMetadata | None = None
        self._updating = False
        self._transform_dirty = False
        self._sf_expanded = False
        self._spawnflag_checks: list[tuple[int, QCheckBox]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        # ---- 1) Prominent Selection-Hero-Card
        self.identity_card = QFrame(self)
        self.identity_card.setObjectName("entityIdentityCard")
        self.identity_card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.identity_card.setProperty("layer", "base")
        self.identity_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        id_lay = QVBoxLayout(self.identity_card)
        id_lay.setContentsMargins(11, 9, 10, 9)
        id_lay.setSpacing(5)

        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(6)
        self.entity_title_label = QLabel("No selection", self.identity_card)
        self.entity_title_label.setObjectName("entityTitleLabel")
        self.entity_title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.entity_layer_pill = QLabel("BASE", self.identity_card)
        self.entity_layer_pill.setObjectName("entityLayerPill")
        self.entity_layer_pill.setProperty("layer", "base")
        self.entity_layer_pill.setVisible(False)
        self._header_toggle_host = QHBoxLayout()
        self._header_toggle_host.setContentsMargins(0, 0, 0, 0)
        self._header_toggle_host.setSpacing(4)
        title_row.addWidget(self.entity_title_label, 1)
        title_row.addWidget(self.entity_layer_pill, 0)
        title_row.addLayout(self._header_toggle_host, 0)
        id_lay.addLayout(title_row)

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(0, 0, 0, 0)
        meta_row.setSpacing(5)
        self.entity_class_pill = QLabel("", self.identity_card)
        self.entity_class_pill.setObjectName("entityMetaPill")
        self.entity_class_pill.setVisible(False)
        self.entity_id_pill = QLabel("", self.identity_card)
        self.entity_id_pill.setObjectName("entityMetaPill")
        self.entity_id_pill.setVisible(False)
        meta_row.addWidget(self.entity_class_pill, 0)
        meta_row.addWidget(self.entity_id_pill, 0)
        meta_row.addStretch(1)
        id_lay.addLayout(meta_row)

        self.sel_info_label = QLabel("Click a prop or entity in 2D/3D or the Outliner to inspect.", self.identity_card)
        self.sel_info_label.setObjectName("entityModelPath")
        self.sel_info_label.setWordWrap(True)
        self.sel_info_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        id_lay.addWidget(self.sel_info_label)
        root.addWidget(self.identity_card)

        # ---- 2) Drag-to-Scrub Transform Card (AxisScrubField X/Y/Z & P/Y/R + Actions)
        self.transform_card = QFrame(self)
        self.transform_card.setObjectName("inspectorSection")
        self.transform_card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        tf_lay = QVBoxLayout(self.transform_card)
        tf_lay.setContentsMargins(10, 9, 10, 10)
        tf_lay.setSpacing(7)

        tf_hdr = QHBoxLayout()
        tf_hdr.setContentsMargins(0, 0, 0, 0)
        tf_title = QLabel("TRANSFORM", self.transform_card)
        tf_title.setObjectName("inspectorSectionTitle")
        tf_hint = QLabel("Drag scrub · Click type", self.transform_card)
        tf_hint.setObjectName("hintLabel")
        tf_hdr.addWidget(tf_title, 1)
        tf_hdr.addWidget(tf_hint, 0)
        tf_lay.addLayout(tf_hdr)

        tf_grid = QGridLayout()
        tf_grid.setContentsMargins(0, 0, 0, 0)
        tf_grid.setHorizontalSpacing(5)
        tf_grid.setVerticalSpacing(5)
        tf_grid.setColumnStretch(1, 1)
        tf_grid.setColumnStretch(2, 1)
        tf_grid.setColumnStretch(3, 1)

        self.spin_x = AxisScrubField("X", axis_key="x", minimum=-32768.0, maximum=32768.0, step=4.0, decimals=1, parent=self.transform_card)
        self.spin_y = AxisScrubField("Y", axis_key="y", minimum=-32768.0, maximum=32768.0, step=4.0, decimals=1, parent=self.transform_card)
        self.spin_z = AxisScrubField("Z", axis_key="z", minimum=-32768.0, maximum=32768.0, step=4.0, decimals=1, parent=self.transform_card)
        self.spin_pitch = AxisScrubField("P", axis_key="x", minimum=-360.0, maximum=360.0, step=1.0, decimals=1, suffix="°", default_value=0.0, parent=self.transform_card)
        self.spin_yaw = AxisScrubField("Y", axis_key="y", minimum=-360.0, maximum=360.0, step=1.0, decimals=1, suffix="°", default_value=0.0, parent=self.transform_card)
        self.spin_roll = AxisScrubField("R", axis_key="z", minimum=-360.0, maximum=360.0, step=1.0, decimals=1, suffix="°", default_value=0.0, parent=self.transform_card)

        tf_grid.addWidget(inspector_field_label(self.transform_card, "Pos", min_width=32), 0, 0)
        tf_grid.addWidget(self.spin_x, 0, 1)
        tf_grid.addWidget(self.spin_y, 0, 2)
        tf_grid.addWidget(self.spin_z, 0, 3)
        tf_grid.addWidget(inspector_field_label(self.transform_card, "Rot", min_width=32), 1, 0)
        tf_grid.addWidget(self.spin_pitch, 1, 1)
        tf_grid.addWidget(self.spin_yaw, 1, 2)
        tf_grid.addWidget(self.spin_roll, 1, 3)
        tf_lay.addLayout(tf_grid)

        act_row1 = QHBoxLayout()
        act_row1.setContentsMargins(0, 2, 0, 0)
        act_row1.setSpacing(5)
        self.snap_z_btn = QPushButton("Snap Ground", self.transform_card)
        self.snap_z_btn.setToolTip("Snap entity Z cleanly onto the 3D terrain or brush floor below.")
        self.snap_z_btn.clicked.connect(lambda: self._emit_transform(ground_snap=True, record_history=True))
        self.focus_ent_btn = QPushButton("Focus", self.transform_card)
        self.focus_ent_btn.setObjectName("subtleButton")
        self.focus_ent_btn.setToolTip("Frame this entity in the 2D and 3D viewports.")
        self.focus_ent_btn.clicked.connect(self._emit_focus)
        self.dup_ent_btn = QPushButton("Duplicate", self.transform_card)
        self.dup_ent_btn.setToolTip("Duplicate selected entity (Ctrl+D)")
        self.dup_ent_btn.clicked.connect(self._emit_duplicate)
        act_row1.addWidget(self.snap_z_btn, 1)
        act_row1.addWidget(self.focus_ent_btn, 0)
        act_row1.addWidget(self.dup_ent_btn, 1)
        tf_lay.addLayout(act_row1)

        act_row2 = QHBoxLayout()
        act_row2.setContentsMargins(0, 0, 0, 0)
        act_row2.setSpacing(5)
        self.restore_ent_btn = QPushButton("↺ Revert Overrides", self.transform_card)
        self.restore_ent_btn.setObjectName("subtleButton")
        self.restore_ent_btn.setToolTip("Revert all overlay overrides on this base entity back to the original VMF.")
        self.restore_ent_btn.clicked.connect(self._emit_restore)
        self.delete_ent_btn = QPushButton("Delete", self.transform_card)
        self.delete_ent_btn.setObjectName("subtleDangerButton")
        self.delete_ent_btn.clicked.connect(self._emit_delete)
        act_row2.addWidget(self.restore_ent_btn, 1)
        act_row2.addWidget(self.delete_ent_btn, 0)
        tf_lay.addLayout(act_row2)
        root.addWidget(self.transform_card)

        for spin in (self.spin_x, self.spin_y, self.spin_z, self.spin_pitch, self.spin_yaw, self.spin_roll):
            spin.valueChanged.connect(self._on_transform_live_changed)
            spin.editingFinished.connect(self._on_transform_editing_finished)

        # ---- 3) Context-Aware Smart Essential Controls Card
        self.essential_card = VmfEntityEssentialCard(self)
        self.essential_card.kv_changed.connect(self.kv_changed.emit)
        self.essential_card.prop_scale_previewed.connect(self.prop_scale_previewed.emit)
        self.essential_card.prop_scale_committed.connect(self.prop_scale_committed.emit)
        self.essential_card.prop_scale_cancelled.connect(self.prop_scale_cancelled.emit)
        root.addWidget(self.essential_card)

        # ---- 4) Collapsible Spawnflags Card
        self.spawnflags_box = QFrame(self)
        self.spawnflags_box.setObjectName("collapsibleAdvancedSection")
        self.spawnflags_box.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        sf_layout = QVBoxLayout(self.spawnflags_box)
        sf_layout.setContentsMargins(10, 6, 8, 6)
        sf_layout.setSpacing(4)
        sf_hdr = QHBoxLayout()
        sf_hdr.setContentsMargins(0, 0, 0, 0)
        sf_hdr.setSpacing(6)
        self.spawnflags_toggle_btn = QPushButton(self.spawnflags_box)
        self.spawnflags_toggle_btn.setObjectName("collapsibleAdvancedToggle")
        self.spawnflags_toggle_btn.setFlat(True)
        self.spawnflags_toggle_btn.setCheckable(True)
        self.spawnflags_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.spawnflags_toggle_btn.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.spawnflags_toggle_btn.toggled.connect(self._on_spawnflags_toggled)
        self.spawnflags_label = QLabel("Spawnflags (0)", self.spawnflags_box)
        self.spawnflags_label.setObjectName("drawerStatusBadge")
        self.spawnflags_reset_btn = QPushButton("↺", self.spawnflags_box)
        self.spawnflags_reset_btn.setObjectName("subtleButton")
        self.spawnflags_reset_btn.setFixedSize(24, 22)
        self.spawnflags_reset_btn.setToolTip("Reset spawnflags back to base VMF value")
        self.spawnflags_reset_btn.clicked.connect(self._emit_reset_spawnflags)
        sf_hdr.addWidget(self.spawnflags_toggle_btn, 1)
        sf_hdr.addWidget(self.spawnflags_label, 0)
        sf_hdr.addWidget(self.spawnflags_reset_btn, 0)
        sf_layout.addLayout(sf_hdr)

        self._sf_checks_host = QWidget(self.spawnflags_box)
        self._sf_checks_layout = QVBoxLayout(self._sf_checks_host)
        self._sf_checks_layout.setContentsMargins(4, 2, 0, 2)
        self._sf_checks_layout.setSpacing(3)
        sf_layout.addWidget(self._sf_checks_host)
        self.spawnflags_box.setVisible(False)
        root.addWidget(self.spawnflags_box)

        # ---- 5) Collapsible Inline-Editable "All Properties (FGD)" Elevated Drawer
        self.all_properties_drawer = CollapsibleAdvancedSection(
            "All Properties (FGD)",
            self,
            settings=settings,
            settings_key="studio/adv_vmf_all_fgd_properties",
            default_expanded=False,
            subtitle="Search & edit all Source keyvalues inline",
            badge="0 keys",
        )
        self.property_list = VmfFgdPropertyList(self.all_properties_drawer.body_widget)
        self.property_list.kv_changed.connect(self.kv_changed.emit)
        self.property_list.kv_reset_requested.connect(self.kv_reset_requested.emit)
        self.property_list.rows_updated.connect(self._on_property_rows_updated)
        self.all_properties_drawer.add_widget(self.property_list)
        root.addWidget(self.all_properties_drawer)

        # Direct attribute accessors for full backwards compatibility with callers & tests
        self.kv_key_combo = self.property_list.kv_key_combo
        self.kv_val_stack = self.property_list.kv_val_stack
        self.kv_val_edit = self.property_list.kv_val_edit
        self.kv_choices_combo = self.property_list.kv_choices_combo
        self.kv_reset_btn = self.property_list.kv_reset_btn
        self.show_fgd_defaults_cb = self.property_list.show_fgd_defaults_cb

        self._set_controls_enabled(False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))

    def set_model_actions_widget(self, widget: QWidget) -> None:
        """Mount ``VmfSingleModelBar`` inside the Prop essential settings card."""
        self.essential_card.mount_model_actions_widget(widget)

    def set_preview_toggle_widget(self, widget: QWidget) -> None:
        """Mount the compact 3D preview toggle directly in the Entity Hero Card header."""
        widget.setParent(self.identity_card)
        self._header_toggle_host.addWidget(widget)

    def set_expert_mode(self, expert: bool) -> None:
        self.all_properties_drawer.set_expanded(bool(expert), persist=False, emit=False)

    def set_metadata_catalog(self, catalog: EntityMetadataCatalog | None) -> None:
        self._catalog = catalog if catalog is not None else default_entity_metadata_catalog()
        if self._obj is not None:
            self._meta = self._catalog.describe(self._obj.classname)
            editable = not self._obj.locked and self._obj.origin_layer != "procedural_zone"
            self.essential_card.set_entity(self._obj, meta=self._meta, editable=editable)
            self._rebuild_spawnflags()
            self.property_list.set_entity(self._obj, base_obj=self._base_obj, meta=self._meta, editable=editable)

    def set_entity(
        self,
        obj: SceneObject | None,
        *,
        base_obj: SceneObject | None = None,
        multi_count: int = 0,
    ) -> None:
        self._obj = obj
        self._base_obj = base_obj
        self._transform_dirty = False
        if obj is None:
            self._meta = None
            self._apply_layer_style("base")
            self.entity_class_pill.setVisible(False)
            self.entity_id_pill.setVisible(False)
            self.entity_layer_pill.setVisible(False)
            if multi_count > 1:
                self.entity_title_label.setText(f"{multi_count} entities selected")
                self.sel_info_label.setText("Use Batch Edit controls for multi-selection actions.")
            else:
                self.entity_title_label.setText("No selection")
                self.sel_info_label.setText("Click a prop or entity in 2D/3D or the Outliner to inspect.")
            self.essential_card.set_entity(None)
            self.spawnflags_box.setVisible(False)
            self.property_list.set_entity(None)
            self._set_controls_enabled(False)
            return

        self._meta = self._catalog.describe(obj.classname)
        title = _friendly_entity_title(obj)
        if multi_count > 1:
            title = f"{title} (+{multi_count - 1})"
        self.entity_title_label.setText(title)
        self.entity_title_label.setToolTip(self._meta.description if self._meta is not None else obj.classname)

        layer = str(obj.origin_layer or "base")
        self._apply_layer_style(layer)
        self.entity_layer_pill.setText(_LAYER_BADGE_TEXT.get(layer, layer.upper()))
        self.entity_layer_pill.setVisible(True)
        self.entity_class_pill.setText(obj.classname)
        self.entity_class_pill.setVisible(True)
        hid_txt = f"#{obj.hammer_id}" if obj.hammer_id is not None else obj.object_id
        self.entity_id_pill.setText(hid_txt)
        self.entity_id_pill.setVisible(True)

        if obj.model:
            elided_mdl = QFontMetrics(self.sel_info_label.font()).elidedText(
                str(obj.model), Qt.TextElideMode.ElideMiddle, 340
            )
            self.sel_info_label.setText(elided_mdl)
            self.sel_info_label.setToolTip(str(obj.model))
            self.sel_info_label.setVisible(True)
        elif self._meta is not None and self._meta.description:
            self.sel_info_label.setText(self._meta.description)
            self.sel_info_label.setToolTip(self._meta.description)
            self.sel_info_label.setVisible(True)
        else:
            self.sel_info_label.setText(f"{obj.classname} · {hid_txt}")
            self.sel_info_label.setVisible(False)

        editable = not obj.locked and obj.origin_layer != "procedural_zone"
        self._updating = True
        try:
            self.spin_x.setValue(float(obj.origin[0]))
            self.spin_y.setValue(float(obj.origin[1]))
            self.spin_z.setValue(float(obj.origin[2]))
            self.spin_pitch.setValue(float(obj.angles[0]))
            self.spin_yaw.setValue(float(obj.angles[1]))
            self.spin_roll.setValue(float(obj.angles[2]))
            self.essential_card.set_entity(obj, meta=self._meta, editable=editable)
            self._rebuild_spawnflags()
            self.property_list.set_entity(obj, base_obj=base_obj, meta=self._meta, editable=editable)
        finally:
            self._updating = False
        self._set_controls_enabled(editable)

    def current_kv_rows(self) -> tuple[EntityKvRow, ...]:
        return self.property_list.current_kv_rows()

    def active_kv_value_text(self) -> str:
        return self.property_list.active_kv_value_text()

    # ------------------------------------------------------------------ Internals

    def _apply_layer_style(self, layer: str) -> None:
        for w in (self.identity_card, self.entity_layer_pill):
            w.setProperty("layer", layer)
            w.style().unpolish(w)
            w.style().polish(w)

    def _on_property_rows_updated(self, total: int, modified: int) -> None:
        badge, tone = self.property_list.summary_badge()
        self.all_properties_drawer.set_badge(badge, tone=tone)
        self.all_properties_drawer.set_modified(
            modified > 0,
            tooltip=f"{modified} modified / {total} total properties",
        )

    def _set_controls_enabled(self, enabled: bool) -> None:
        for w in (
            self.spin_x,
            self.spin_y,
            self.spin_z,
            self.spin_pitch,
            self.spin_yaw,
            self.spin_roll,
            self.snap_z_btn,
            self.dup_ent_btn,
            self.delete_ent_btn,
        ):
            w.setEnabled(enabled)
        self.focus_ent_btn.setEnabled(self._obj is not None)
        for _bit, cb in self._spawnflag_checks:
            cb.setEnabled(enabled)
        can_revert_all = (
            enabled
            and self._obj is not None
            and self._obj.hammer_id is not None
            and self._obj.origin_layer == "override"
        )
        self.restore_ent_btn.setEnabled(can_revert_all)

    def _on_spawnflags_toggled(self, checked: bool) -> None:
        self._sf_expanded = bool(checked)
        self._sf_checks_host.setVisible(self._sf_expanded)
        self._update_spawnflags_header_text()

    def _update_spawnflags_header_text(self) -> None:
        self.spawnflags_toggle_btn.setText(f"{'▾' if self._sf_expanded else '▸'}  Spawnflags")

    def _rebuild_spawnflags(self) -> None:
        while self._sf_checks_layout.count():
            item = self._sf_checks_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._spawnflag_checks.clear()
        if self._obj is None:
            self.spawnflags_box.setVisible(False)
            return

        kv_map = dict(self._obj.kv)
        cur_flags = parse_spawnflags_int(kv_map)
        base_flags = parse_spawnflags_int(dict(self._base_obj.kv)) if self._base_obj is not None else cur_flags
        has_base_sf = self._base_obj is not None and any(str(k).lower() == "spawnflags" for k, _ in self._base_obj.kv)
        has_cur_sf = any(str(k).lower() == "spawnflags" for k, _ in self._obj.kv)
        sf_overridden = self._obj.hammer_id is not None and (cur_flags != base_flags or (has_cur_sf and not has_base_sf))
        defs = self._meta.spawnflags if self._meta is not None else ()
        if not defs and not has_cur_sf:
            self.spawnflags_box.setVisible(False)
            return

        active_bits = sum(1 for sf in defs if cur_flags & sf.bit)
        tone = "accent" if (active_bits > 0 or sf_overridden) else "neutral"
        badge_txt = f"{active_bits} active" + (" · Ovr" if sf_overridden else "") if defs else f"mask {cur_flags}"
        self.spawnflags_label.setText(badge_txt)
        self.spawnflags_label.setProperty("tone", tone)
        self.spawnflags_label.style().unpolish(self.spawnflags_label)
        self.spawnflags_label.style().polish(self.spawnflags_label)
        self.spawnflags_reset_btn.setVisible(sf_overridden)
        self.spawnflags_reset_btn.setEnabled(sf_overridden and not self._obj.locked)

        editable = not self._obj.locked and self._obj.origin_layer != "procedural_zone"
        for sf in defs:
            cb = QCheckBox(f"[{sf.bit}] {sf.label}", self._sf_checks_host)
            cb.setChecked(bool(cur_flags & sf.bit))
            cb.setEnabled(editable)
            cb.toggled.connect(lambda checked, bit=sf.bit: self._on_spawnflag_toggled(bit, checked))
            self._sf_checks_layout.addWidget(cb)
            self._spawnflag_checks.append((sf.bit, cb))

        auto_open = bool(active_bits > 0 or sf_overridden)
        self._sf_expanded = auto_open
        was_t = self.spawnflags_toggle_btn.blockSignals(True)
        self.spawnflags_toggle_btn.setChecked(auto_open)
        self.spawnflags_toggle_btn.blockSignals(was_t)
        self._sf_checks_host.setVisible(auto_open and bool(defs))
        self._update_spawnflags_header_text()
        self.spawnflags_box.setVisible(True)

    # ------------------------------------------------------------------ Emitters

    def _on_transform_live_changed(self, _value: float) -> None:
        if self._updating or self._obj is None:
            return
        self._transform_dirty = True
        self._emit_transform(ground_snap=False, record_history=False)

    def _on_transform_editing_finished(self) -> None:
        if self._updating or self._obj is None or not self._transform_dirty:
            return
        self._transform_dirty = False
        self._emit_transform(ground_snap=False, record_history=True)

    def _emit_transform(self, *, ground_snap: bool, record_history: bool) -> None:
        if self._obj is None:
            return
        origin = (float(self.spin_x.value()), float(self.spin_y.value()), float(self.spin_z.value()))
        angles = (float(self.spin_pitch.value()), float(self.spin_yaw.value()), float(self.spin_roll.value()))
        if record_history:
            self._transform_dirty = False
        self.transform_changed.emit(self._obj.object_id, origin, angles, ground_snap, record_history)

    def _on_spawnflag_toggled(self, bit: int, checked: bool) -> None:
        if self._updating or self._obj is None:
            return
        cur_flags = parse_spawnflags_int(dict(self._obj.kv))
        nxt_flags = toggle_spawnflag_bit(cur_flags, bit, checked)
        if nxt_flags != cur_flags or not any(str(k).lower() == "spawnflags" for k, _ in self._obj.kv):
            self.kv_changed.emit(self._obj.object_id, {"spawnflags": str(nxt_flags)}, True)

    def _emit_reset_spawnflags(self) -> None:
        if self._obj is not None:
            self.kv_reset_requested.emit(self._obj.object_id, "spawnflags")

    def _emit_focus(self) -> None:
        if self._obj is not None:
            self.focus_requested.emit(self._obj.object_id)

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
