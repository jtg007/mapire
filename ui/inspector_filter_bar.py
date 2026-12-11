"""Compact Expert-mode parameter search bar & 'Modified Only' filter for Studio inspectors.

Pure Qt presentation widget with zero domain state and zero ``source.*`` / ``tools.*`` imports.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QToolButton,
    QWidget,
)

from .branding import ui_icon
from .scrub_slider import ScrubSlider


class InspectorFilterBar(QFrame):
    """Slim search & 'Modified Only' filter strip shown at the top of the inspector in Expert mode."""

    filter_changed = Signal(str, bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("inspectorFilterBar")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet(
            "QFrame#inspectorFilterBar {"
            " background: #14161b; border-bottom: 1px solid #242833;"
            "}"
            "QLineEdit#inspectorFilterEdit {"
            " background: #1a1d24; border: 1px solid #2b303c; border-radius: 4px;"
            " padding: 3px 22px 3px 24px; color: #e5e7eb; font-size: 8.4pt;"
            "}"
            "QLineEdit#inspectorFilterEdit:focus { border-color: #5c9ce6; }"
            "QToolButton#inspectorFilterChip {"
            " background: #1a1d24; border: 1px solid #2b303c; border-radius: 4px;"
            " padding: 3px 7px; color: #8c95a6; font-size: 8.1pt; font-weight: 500;"
            "}"
            "QToolButton#inspectorFilterChip:hover { border-color: #414858; color: #e5e7eb; }"
            "QToolButton#inspectorFilterChip:checked {"
            " background: rgba(92, 156, 230, 38); border-color: #5c9ce6; color: #d8ebff; font-weight: 600;"
            "}"
            "QLabel#inspectorFilterCount { color: #7a8394; font-size: 7.9pt; font-family: monospace; }"
        )

        row = QHBoxLayout(self)
        row.setContentsMargins(10, 6, 10, 6)
        row.setSpacing(6)

        self.search_edit = QLineEdit(self)
        self.search_edit.setObjectName("inspectorFilterEdit")
        self.search_edit.setPlaceholderText("Filter parameters… (erosion, ramp, water, vis)")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.addAction(ui_icon("search", 13, "#7f889a"), QLineEdit.ActionPosition.LeadingPosition)
        self.search_edit.textChanged.connect(self._emit_filter)
        row.addWidget(self.search_edit, 1)

        self.modified_chip = QToolButton(self)
        self.modified_chip.setObjectName("inspectorFilterChip")
        self.modified_chip.setText("• Modified")
        self.modified_chip.setCheckable(True)
        self.modified_chip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.modified_chip.setToolTip("Show only sliders modified away from the active archetype preset.")
        self.modified_chip.toggled.connect(self._emit_filter)
        row.addWidget(self.modified_chip, 0)

        self.count_label = QLabel("", self)
        self.count_label.setObjectName("inspectorFilterCount")
        self.count_label.setVisible(False)
        row.addWidget(self.count_label, 0)

    @property
    def query(self) -> str:
        return self.search_edit.text().strip()

    @property
    def modified_only(self) -> bool:
        return self.modified_chip.isChecked()

    @property
    def is_filtering(self) -> bool:
        return bool(self.query) or self.modified_only

    def clear_filter(self) -> None:
        self.search_edit.blockSignals(True)
        self.modified_chip.blockSignals(True)
        self.search_edit.clear()
        self.modified_chip.setChecked(False)
        self.search_edit.blockSignals(False)
        self.modified_chip.blockSignals(False)
        self.count_label.setVisible(False)
        self._emit_filter()

    def set_match_count(self, matches: int | None) -> None:
        if matches is None or not self.is_filtering:
            self.count_label.setVisible(False)
            return
        self.count_label.setText(f"{matches}")
        self.count_label.setVisible(True)

    def _emit_filter(self, *_args: object) -> None:
        self.filter_changed.emit(self.query, self.modified_only)


def _iter_form_layouts(widget: QWidget) -> list[QFormLayout]:
    found: list[QFormLayout] = []
    seen: set[int] = set()
    for child in widget.findChildren(QFormLayout):
        key = id(child)
        if key not in seen:
            seen.add(key)
            found.append(child)
    return found


def _widget_has_modified_slider(widget: QWidget | None) -> bool:
    if widget is None:
        return False
    if isinstance(widget, ScrubSlider):
        return widget.is_modified_from_default
    for child in widget.findChildren(ScrubSlider):
        if child.is_modified_from_default:
            return True
    return False


def _row_search_text(label_w: QWidget | None, field_w: QWidget | None) -> str:
    parts: list[str] = []
    for w in (label_w, field_w):
        if w is None:
            continue
        txt = getattr(w, "text", None)
        if callable(txt):
            val = txt()
            if isinstance(val, str) and val:
                parts.append(val)
        tip = w.toolTip()
        if tip:
            parts.append(tip)
    return " ".join(parts).casefold()


def apply_inspector_filter(
    containers: Sequence[QWidget],
    query: str,
    *,
    modified_only: bool = False,
    baseline_store: dict[int, bool] | None = None,
) -> int | None:
    """Filter ``QFormLayout`` rows across *containers* without losing prior hidden-row states."""

    q = query.strip().casefold()
    active = bool(q) or bool(modified_only)
    store = baseline_store if baseline_store is not None else {}

    matches = 0
    for container in containers:
        for form in _iter_form_layouts(container):
            for row_idx in range(form.rowCount()):
                lbl_item = form.itemAt(row_idx, QFormLayout.ItemRole.LabelRole)
                fld_item = form.itemAt(row_idx, QFormLayout.ItemRole.FieldRole)
                span_item = form.itemAt(row_idx, QFormLayout.ItemRole.SpanningRole)
                lbl_w = lbl_item.widget() if lbl_item is not None else None
                fld_w = fld_item.widget() if fld_item is not None else (span_item.widget() if span_item is not None else None)
                if fld_w is None and lbl_w is None:
                    continue
                row_key = id(form) * 1009 + row_idx
                if not active:
                    if row_key in store:
                        was_vis = store.pop(row_key)
                        form.setRowVisible(row_idx, was_vis)
                    continue
                if row_key not in store:
                    store[row_key] = form.isRowVisible(row_idx)
                base_vis = store[row_key]
                if not base_vis:
                    form.setRowVisible(row_idx, False)
                    continue
                text_ok = (not q) or (q in _row_search_text(lbl_w, fld_w))
                mod_ok = (not modified_only) or _widget_has_modified_slider(fld_w)
                show = text_ok and mod_ok
                form.setRowVisible(row_idx, show)
                if show:
                    matches += 1
    return matches if active else None


__all__ = ["InspectorFilterBar", "apply_inspector_filter"]
