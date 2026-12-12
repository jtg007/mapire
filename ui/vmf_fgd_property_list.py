"""Directly inline-editable, searchable FGD property list for VMF entities (Precision Studio).

Replaces the legacy two-step ``QTableWidget`` + bottom editor with clean per-row inline controls
(FGD choices dropdown, ``StudioColorSwatch``, ``StudioToggleSwitch``, ``QLineEdit`` + per-row
``↺`` reset button), live search filter, ``FGD defaults`` toggle, and a compact ``+ Add Property``
row at the bottom — zero overlapping hint labels and zero clipped frames.

Strictly free of ``source.*`` and ``tools.*`` imports.
"""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.scene.entity_catalog import (
    EntityClassMetadata,
    EntityKvRow,
    EntityKvSpec,
    build_entity_kv_rows,
)
from core.scene.interfaces import SceneObject

from .studio_controls import StudioColorSwatch, StudioToggleSwitch

_COMMON_KV_KEYS: tuple[str, ...] = (
    "targetname",
    "model",
    "skin",
    "solid",
    "modelscale",
    "fademindist",
    "fademaxdist",
    "disableshadows",
    "disableselfshadowing",
    "ignorenormals",
    "rendercolor",
)

_HIGH_PRIORITY_KV_ORDER: dict[str, int] = {
    k: i
    for i, k in enumerate(
        (
            "targetname",
            "model",
            "skin",
            "solid",
            "modelscale",
            "fademindist",
            "fademaxdist",
            "disableshadows",
            "disableselfshadowing",
            "ignorenormals",
            "rendercolor",
            "renderamt",
            "rendermode",
            "_light",
            "_lighthdr",
            "_ambient",
            "pitch",
            "team",
            "startdisabled",
            "defaultanim",
            "body",
            "lightingorigin",
            "skyname",
            "fogcolor",
            "fogstart",
            "fogend",
            "farz",
        )
    )
}

_LOW_PRIORITY_KV_KEYS: frozenset[str] = frozenset(
    {
        "maxdxlevel",
        "mindxlevel",
        "minanimtime",
        "maxanimtime",
        "mincpulevel",
        "maxcpulevel",
        "mingpulevel",
        "maxgpulevel",
        "screenspacefade",
        "fadescale",
        "pressuredelay",
        "performancemode",
        "physdamagescale",
        "inertiascale",
        "damagetoenablemotion",
        "forcetoenablemotion",
        "shadowcastdist",
    }
)

_COLOR_KEYS: frozenset[str] = frozenset(
    {"_light", "_ambient", "rendercolor", "fogcolor", "fogcolor2", "color", "lightcolor"}
)


def prioritize_kv_rows(rows: tuple[EntityKvRow, ...]) -> tuple[EntityKvRow, ...]:
    """Surface modified and mapper-essential keys first; demote low-level engine boilerplate."""

    def _sort_key(row: EntityKvRow) -> tuple[int, int, str]:
        kl = row.key.lower()
        if row.is_overridden or row.is_added:
            return (0, _HIGH_PRIORITY_KV_ORDER.get(kl, 99), kl)
        if kl in _HIGH_PRIORITY_KV_ORDER:
            return (1, _HIGH_PRIORITY_KV_ORDER[kl], kl)
        if kl in _LOW_PRIORITY_KV_KEYS:
            return (3, 0, kl)
        return (2, 0, kl)

    return tuple(sorted(rows, key=_sort_key))


def _configure_compact_combo(cb: QComboBox) -> None:
    cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    cb.setMinimumContentsLength(6)
    cb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)


def _format_row_tooltip(row: EntityKvRow) -> str:
    parts: list[str] = [row.key]
    if row.spec is not None:
        parts[0] = f"{row.spec.label} ({row.key} · {row.spec.value_type})"
        if row.spec.default:
            parts.append(f"FGD default: {row.spec.default}")
        if row.spec.description:
            parts.append(row.spec.description)
    if row.is_overridden:
        parts.append(f"Base VMF: {row.base_value!r}" if row.base_value is not None else "Added in overlay")
    return "\n".join(parts)


class FgdPropertyRowWidget(QFrame):
    """Single directly inline-editable FGD property row with status tint & optional ↺ reset button."""

    value_committed = Signal(str, str, bool)  # (key, value, record_history)
    reset_requested = Signal(str)             # key

    def __init__(self, row: EntityKvRow, *, editable: bool, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.kv_row = row
        self.key = row.key
        self._updating = False

        status = "override" if row.is_overridden else ("added" if row.is_added else "base")
        self.setObjectName("fgdPropertyRow")
        self.setProperty("status", status)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        tip = _format_row_tooltip(row)
        self.setToolTip(tip)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(7, 4, 5, 4)
        lay.setSpacing(6)

        self.key_label = QLabel(row.key, self)
        self.key_label.setObjectName("fgdPropKeyLabel")
        self.key_label.setProperty("status", status)
        self.key_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.key_label.setToolTip(tip)
        lay.addWidget(self.key_label, 4)

        self.editor_widget: QWidget = self._create_inline_editor(row, editable=editable)
        self.editor_widget.setToolTip(tip)
        lay.addWidget(self.editor_widget, 6)

        self.reset_button: QPushButton | None = None
        if (row.is_overridden or row.is_added) and editable:
            btn = QPushButton("↺", self)
            btn.setObjectName("kvResetCellButton")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedSize(24, 24)
            btn.setToolTip(
                f"Reset '{row.key}' to base VMF value ({row.base_value!r})"
                if row.base_value is not None
                else f"Remove added key '{row.key}'"
            )
            btn.clicked.connect(lambda _c=False, k=row.key: self.reset_requested.emit(k))
            lay.addWidget(btn, 0)
            self.reset_button = btn

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(34, super().minimumSizeHint().height()))

    def _create_inline_editor(self, row: EntityKvRow, *, editable: bool) -> QWidget:
        spec = row.spec
        kl = row.key.lower()
        val = row.effective_value

        if spec is not None and spec.choices:
            cb = QComboBox(self)
            cb.setEditable(True)
            cb.setFixedHeight(26)
            _configure_compact_combo(cb)
            matched = -1
            for idx, ch in enumerate(spec.choices):
                cb.addItem(ch.display_text, ch.value)
                if ch.value == val:
                    matched = idx
            if matched >= 0:
                cb.setCurrentIndex(matched)
            else:
                cb.setEditText(val)
            cb.setEnabled(editable)
            cb.currentIndexChanged.connect(lambda _i, box=cb: self._emit_combo_value(box))
            if cb.lineEdit() is not None:
                cb.lineEdit().editingFinished.connect(lambda box=cb: self._emit_combo_value(box))
            return cb

        if spec is not None and spec.value_type == "boolean":
            sw = StudioToggleSwitch("", self)
            sw.setChecked(val.strip() == "1")
            sw.setEnabled(editable)
            sw.toggled.connect(lambda checked: self.value_committed.emit(self.key, "1" if checked else "0", True))
            return sw

        is_color = (spec is not None and spec.value_type in ("color255", "color1")) or kl in _COLOR_KEYS
        if is_color:
            include_inten = kl in ("_light", "_ambient") or len(val.split()) >= 4
            sw = StudioColorSwatch(include_intensity=include_inten, show_text=True, parent=self)
            sw.set_color_string(val or ("255 245 220 400" if include_inten else "255 255 255"))
            sw.setEnabled(editable)
            sw.colorPreviewed.connect(lambda txt: self.value_committed.emit(self.key, txt, False))
            sw.colorCommitted.connect(lambda txt: self.value_committed.emit(self.key, txt, True))
            return sw

        ed = QLineEdit(self)
        ed.setFixedHeight(26)
        ed.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        ed.setText(val)
        if spec is not None and spec.default:
            ed.setPlaceholderText(f"default: {spec.default}")
        ed.setEnabled(editable)
        ed.editingFinished.connect(lambda le=ed: self._emit_line_value(le))
        return ed

    def _emit_combo_value(self, box: QComboBox) -> None:
        if self._updating:
            return
        idx = box.currentIndex()
        cur_txt = box.currentText().strip()
        if idx >= 0 and box.itemText(idx) == cur_txt and box.itemData(idx) is not None:
            resolved = str(box.itemData(idx))
        elif " — " in cur_txt:
            resolved = cur_txt.split(" — ", 1)[0].strip()
        else:
            resolved = cur_txt
        if resolved != self.kv_row.effective_value:
            self.value_committed.emit(self.key, resolved, True)

    def _emit_line_value(self, ed: QLineEdit) -> None:
        if self._updating:
            return
        resolved = ed.text().strip()
        if resolved != self.kv_row.effective_value:
            self.value_committed.emit(self.key, resolved, True)


class VmfFgdPropertyList(QWidget):
    """Searchable inline-editable FGD property list with ``+ Add Property`` bar."""

    kv_changed = Signal(str, object, bool)     # (object_id, dict[str, str], record_history)
    kv_reset_requested = Signal(str, str)      # (object_id, key)
    rows_updated = Signal(int, int)            # (total_count, modified_count)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._obj: SceneObject | None = None
        self._base_obj: SceneObject | None = None
        self._meta: EntityClassMetadata | None = None
        self._rows: tuple[EntityKvRow, ...] = ()
        self._row_widgets: dict[str, FgdPropertyRowWidget] = {}
        self._updating: bool = False
        self._editable: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        # Top filter bar: live search + FGD defaults toggle
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(6)
        self.search_edit = QLineEdit(self)
        self.search_edit.setPlaceholderText("Filter properties…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setFixedHeight(26)
        self.search_edit.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.search_edit.textChanged.connect(self._apply_search_filter)
        self.show_fgd_defaults_cb = QCheckBox("Defaults", self)
        self.show_fgd_defaults_cb.setChecked(False)
        self.show_fgd_defaults_cb.setToolTip("Show unset FGD default properties for direct inline editing.")
        self.show_fgd_defaults_cb.toggled.connect(self._rebuild_rows)
        top_row.addWidget(self.search_edit, 1)
        top_row.addWidget(self.show_fgd_defaults_cb, 0)
        root.addLayout(top_row)

        # Inline rows container
        self._rows_host = QWidget(self)
        self._rows_host.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._rows_layout = QVBoxLayout(self._rows_host)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(4)
        self.empty_label = QLabel("No matching properties.", self._rows_host)
        self.empty_label.setObjectName("hintLabel")
        self.empty_label.setVisible(False)
        self._rows_layout.addWidget(self.empty_label)
        root.addWidget(self._rows_host)

        # Compact "+ Add Property" row at bottom (preserves kv_key_combo/kv_val_stack/kv_reset_btn API)
        add_hdr = QLabel("ADD / SET PROPERTY", self)
        add_hdr.setObjectName("inspectorSectionTitle")
        root.addWidget(add_hdr)

        add_row = QHBoxLayout()
        add_row.setContentsMargins(0, 0, 0, 0)
        add_row.setSpacing(5)
        self.kv_key_combo = QComboBox(self)
        self.kv_key_combo.setEditable(True)
        self.kv_key_combo.setFixedHeight(26)
        _configure_compact_combo(self.kv_key_combo)
        self.kv_key_combo.addItems(list(_COMMON_KV_KEYS))
        self.kv_key_combo.currentTextChanged.connect(self._on_add_key_changed)

        self.kv_val_stack = QStackedWidget(self)
        self.kv_val_stack.setMinimumWidth(0)
        self.kv_val_stack.setFixedHeight(26)
        self.kv_val_stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.kv_val_edit = QLineEdit(self)
        self.kv_val_edit.setPlaceholderText("value")
        self.kv_val_edit.setFixedHeight(26)
        self.kv_val_edit.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.kv_val_edit.editingFinished.connect(self._on_add_val_committed)

        self.kv_choices_combo = QComboBox(self)
        self.kv_choices_combo.setEditable(True)
        self.kv_choices_combo.setFixedHeight(26)
        _configure_compact_combo(self.kv_choices_combo)
        self.kv_choices_combo.currentIndexChanged.connect(self._on_add_choice_changed)
        if self.kv_choices_combo.lineEdit() is not None:
            self.kv_choices_combo.lineEdit().editingFinished.connect(self._on_add_val_committed)
        self.kv_val_stack.addWidget(self.kv_val_edit)
        self.kv_val_stack.addWidget(self.kv_choices_combo)

        self.kv_reset_btn = QPushButton("↺", self)
        self.kv_reset_btn.setObjectName("subtleButton")
        self.kv_reset_btn.setFixedSize(26, 26)
        self.kv_reset_btn.setToolTip("Reset selected property back to base VMF value (or remove added key).")
        self.kv_reset_btn.clicked.connect(self._emit_reset_add_key)

        add_row.addWidget(self.kv_key_combo, 1)
        add_row.addWidget(self.kv_val_stack, 1)
        add_row.addWidget(self.kv_reset_btn, 0)
        root.addLayout(add_row)

        self.set_controls_enabled(False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))

    @property
    def row_widgets(self) -> dict[str, FgdPropertyRowWidget]:
        return dict(self._row_widgets)

    def current_kv_rows(self) -> tuple[EntityKvRow, ...]:
        return self._rows

    def summary_badge(self) -> tuple[str, str]:
        total = len(self._rows)
        mod = sum(1 for r in self._rows if r.is_overridden or r.is_added)
        if mod > 0:
            return (f"{total} keys · {mod} mod", "accent")
        return (f"{total} keys", "neutral")

    def set_controls_enabled(self, enabled: bool) -> None:
        self._editable = bool(enabled)
        for w in (
            self.kv_key_combo,
            self.kv_val_edit,
            self.kv_choices_combo,
            self.show_fgd_defaults_cb,
        ):
            w.setEnabled(self._editable)
        self._update_reset_button_state()

    def set_entity(
        self,
        obj: SceneObject | None,
        *,
        base_obj: SceneObject | None = None,
        meta: EntityClassMetadata | None = None,
        editable: bool = True,
    ) -> None:
        self._obj = obj
        self._base_obj = base_obj
        self._meta = meta
        self._editable = bool(editable)
        self._updating = True
        try:
            self._rebuild_key_combo()
            self._rebuild_rows()
            self._sync_add_value_editor(self.kv_key_combo.currentText().strip())
            self.set_controls_enabled(self._editable if obj is not None else False)
        finally:
            self._updating = False

    def _rebuild_key_combo(self) -> None:
        prev = self.kv_key_combo.currentText().strip()
        keys: list[str] = []
        seen: set[str] = set()
        for k in _COMMON_KV_KEYS:
            if k.lower() not in seen:
                keys.append(k)
                seen.add(k.lower())
        if self._obj is not None:
            for k, _ in self._obj.kv:
                ks, kl = str(k), str(k).lower()
                if kl.startswith("_mapire_") or kl in ("classname", "origin", "angles", "spawnflags") or kl in seen:
                    continue
                keys.append(ks)
                seen.add(kl)
        if self._meta is not None:
            for spec in self._meta.keyvalues:
                kl = spec.name.lower()
                if kl in ("classname", "origin", "angles", "spawnflags", "id", "hammerid") or kl in seen:
                    continue
                keys.append(spec.name)
                seen.add(kl)
        was = self.kv_key_combo.blockSignals(True)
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
            self.kv_key_combo.blockSignals(was)

    def _clear_row_widgets(self) -> None:
        for rw in self._row_widgets.values():
            self._rows_layout.removeWidget(rw)
            rw.setParent(None)
            rw.deleteLater()
        self._row_widgets.clear()

    def _rebuild_rows(self) -> None:
        self._clear_row_widgets()
        if self._obj is None:
            self._rows = ()
            self.empty_label.setVisible(False)
            self.rows_updated.emit(0, 0)
            return

        raw_rows = build_entity_kv_rows(
            self._obj,
            base_obj=self._base_obj,
            meta=self._meta,
            include_fgd_unset=bool(self.show_fgd_defaults_cb.isChecked()),
        )
        self._rows = prioritize_kv_rows(raw_rows)
        for row in self._rows:
            rw = FgdPropertyRowWidget(row, editable=self._editable, parent=self._rows_host)
            rw.value_committed.connect(self._on_inline_row_committed)
            rw.reset_requested.connect(self._on_inline_row_reset)
            self._rows_layout.addWidget(rw)
            self._row_widgets[row.key.lower()] = rw
        self._apply_search_filter(self.search_edit.text())
        self._update_reset_button_state()
        mod = sum(1 for r in self._rows if r.is_overridden or r.is_added)
        self.rows_updated.emit(len(self._rows), mod)

    def _apply_search_filter(self, query: str) -> None:
        q = str(query or "").strip().lower()
        visible_count = 0
        for rw in self._row_widgets.values():
            row = rw.kv_row
            hay = f"{row.key} {row.effective_value} {row.spec.label if row.spec else ''}".lower()
            show = (not q) or (q in hay)
            rw.setVisible(show)
            if show:
                visible_count += 1
        self.empty_label.setVisible(self._obj is not None and visible_count == 0)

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

    def _on_add_key_changed(self, text: str) -> None:
        if self._updating:
            return
        self._sync_add_value_editor(text.strip())

    def _sync_add_value_editor(self, key: str) -> None:
        spec: EntityKvSpec | None = self._meta.kv_by_name(key) if (self._meta is not None and key) else None
        val = self._current_kv_value_for(key)
        was = self._updating
        self._updating = True
        try:
            if spec is not None and (spec.choices or spec.value_type == "boolean"):
                choices = spec.choices or ()
                self.kv_choices_combo.blockSignals(True)
                try:
                    self.kv_choices_combo.clear()
                    matched = -1
                    for i, ch in enumerate(choices):
                        self.kv_choices_combo.addItem(ch.display_text, ch.value)
                        if ch.value == val:
                            matched = i
                    if matched >= 0:
                        self.kv_choices_combo.setCurrentIndex(matched)
                    else:
                        self.kv_choices_combo.setEditText(val)
                finally:
                    self.kv_choices_combo.blockSignals(False)
                self.kv_val_stack.setCurrentIndex(1)
            else:
                self.kv_val_edit.blockSignals(True)
                try:
                    self.kv_val_edit.setText(val)
                finally:
                    self.kv_val_edit.blockSignals(False)
                ph = f"{spec.value_type}" + (f" · default: {spec.default}" if spec.default else "") if spec else "value"
                self.kv_val_edit.setPlaceholderText(ph)
                self.kv_val_stack.setCurrentIndex(0)
        finally:
            self._updating = was
        self._update_reset_button_state()

    def _update_reset_button_state(self) -> None:
        key_l = self.kv_key_combo.currentText().strip().lower()
        can_reset = bool(
            self._editable
            and self._obj is not None
            and key_l
            and any(r.key.lower() == key_l and (r.is_overridden or r.is_added) for r in self._rows)
        )
        self.kv_reset_btn.setEnabled(can_reset)

    def active_kv_value_text(self) -> str:
        if self.kv_val_stack.currentIndex() == 1:
            idx = self.kv_choices_combo.currentIndex()
            cur_text = self.kv_choices_combo.currentText().strip()
            if idx >= 0 and self.kv_choices_combo.itemText(idx) == cur_text and self.kv_choices_combo.itemData(idx) is not None:
                return str(self.kv_choices_combo.itemData(idx))
            return cur_text.split(" — ", 1)[0].strip() if " — " in cur_text else cur_text
        return self.kv_val_edit.text().strip()

    def _on_inline_row_committed(self, key: str, value: str, record_history: bool) -> None:
        if self._updating or self._obj is None or not key:
            return
        self.kv_changed.emit(self._obj.object_id, {key: value}, bool(record_history))

    def _on_inline_row_reset(self, key: str) -> None:
        if self._obj is not None and key:
            self.kv_reset_requested.emit(self._obj.object_id, key)

    def _on_add_choice_changed(self, _idx: int) -> None:
        if self._updating or self._obj is None or self.kv_val_stack.currentIndex() != 1:
            return
        self._emit_add_kv()

    def _on_add_val_committed(self) -> None:
        if self._updating or self._obj is None:
            return
        self._emit_add_kv()

    def _emit_add_kv(self) -> None:
        if self._obj is None:
            return
        key = self.kv_key_combo.currentText().strip()
        if not key:
            return
        val = self.active_kv_value_text()
        has_explicit = any(str(k).lower() == key.lower() for k, _ in self._obj.kv) or (
            key.lower() == "model" and bool(self._obj.model)
        )
        cur = self._current_kv_value_for(key)
        if has_explicit and val == cur:
            return
        if not has_explicit and not val and val == cur:
            return
        self.kv_changed.emit(self._obj.object_id, {key: val}, True)

    def _emit_reset_add_key(self) -> None:
        key = self.kv_key_combo.currentText().strip()
        if self._obj is not None and key:
            self.kv_reset_requested.emit(self._obj.object_id, key)


__all__ = [
    "FgdPropertyRowWidget",
    "VmfFgdPropertyList",
    "prioritize_kv_rows",
]
