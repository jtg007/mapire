"""Jump-free progressive-disclosure drawer and height-fitting page stack widgets.

Strictly pure Qt presentation helpers with zero domain state and zero ``source.*``
or ``tools.*`` imports.  Horizontal ``minimumSizeHint`` and ``sizeHint`` are
structurally decoupled from expanded drawer content so opening or closing
Advanced / Fine-Tune drawers can never widen the sidebar, splitter, or main window.
"""

from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QSettings, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


def _propagate_layout_geometry(widget: QWidget, *, invalidate_self: bool = False, max_depth: int = 8) -> None:
    """Propagate height-for-width geometry updates up through parent layouts (clearing QWidgetItemV2 hfw cache)."""
    widget.updateGeometry()
    if invalidate_self:
        lay = widget.layout()
        if lay is not None:
            lay.invalidate()
    anc = widget.parentWidget()
    depth = 0
    while anc is not None and depth < max_depth:
        alay = anc.layout()
        if alay is not None:
            alay.invalidate()
        anc.updateGeometry()
        anc = anc.parentWidget()
        depth += 1


class _DecoupledDrawerBody(QWidget):
    """Drawer body container whose horizontal size hints stay decoupled from parent layouts."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API name
        lay = self.layout()
        return not self.isHidden() and lay is not None and lay.hasHeightForWidth()

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API name
        if self.isHidden():
            return 0
        lay = self.layout()
        if lay is not None and lay.hasHeightForWidth():
            return max(0, lay.heightForWidth(width))
        return max(0, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, 0) if self.isHidden() else QSize(0, max(0, super().minimumSizeHint().height()))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, 0) if self.isHidden() else QSize(0, max(0, super().sizeHint().height()))


class CollapsibleAdvancedSection(QFrame):
    """Elevated-card progressive-disclosure drawer with subtitle, badge, modified dot, reset & QSettings state."""

    toggled = Signal(bool)
    reset_requested = Signal()

    def __init__(
        self,
        title: str,
        parent: QWidget | None = None,
        *,
        settings: QSettings | None = None,
        settings_key: str | None = None,
        default_expanded: bool = False,
        show_reset: bool = False,
        subtitle: str = "",
        badge: str = "",
        badge_tone: str = "neutral",
    ) -> None:
        super().__init__(parent)
        self._title = str(title)
        self._settings = settings
        self._settings_key = settings_key
        self._show_reset = bool(show_reset)
        self._modified = False
        self._last_layout_hfw: tuple[int, int] = (-1, -1)

        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setObjectName("collapsibleAdvancedSection")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        header = QFrame(self)
        header.setObjectName("collapsibleAdvancedHeader")
        header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        header.setFrameShape(QFrame.Shape.NoFrame)
        header_col = QVBoxLayout(header)
        header_col.setContentsMargins(10, 6, 8, 6)
        header_col.setSpacing(2)

        h_row = QHBoxLayout()
        h_row.setContentsMargins(0, 0, 0, 0)
        h_row.setSpacing(6)

        self.toggle_button = QPushButton(header)
        self.toggle_button.setObjectName("collapsibleAdvancedToggle")
        self.toggle_button.setFlat(True)
        self.toggle_button.setCheckable(True)
        self.toggle_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.toggle_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.toggle_button.setMinimumHeight(24)
        self.toggle_button.toggled.connect(self._on_toggle_button_toggled)
        h_row.addWidget(self.toggle_button, 1)

        self.badge_label = QLabel("", header)
        self.badge_label.setObjectName("drawerStatusBadge")
        self.badge_label.setVisible(False)
        h_row.addWidget(self.badge_label, 0)

        self.modified_dot = QLabel("●", header)
        self.modified_dot.setObjectName("drawerModifiedDot")
        self.modified_dot.setStyleSheet("color: #5c9ce6; font-size: 10px; background: transparent;")
        self.modified_dot.setToolTip("Contains values modified from defaults.")
        self.modified_dot.setVisible(False)
        h_row.addWidget(self.modified_dot, 0)

        self.reset_button = QToolButton(header)
        self.reset_button.setObjectName("drawerResetButton")
        self.reset_button.setText("↺")
        self.reset_button.setAutoRaise(True)
        self.reset_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_button.setFixedSize(22, 22)
        self.reset_button.setToolTip("Reset values in this section back to defaults.")
        self.reset_button.setVisible(False)
        self.reset_button.clicked.connect(self.reset_requested.emit)
        h_row.addWidget(self.reset_button, 0)
        header_col.addLayout(h_row, 0)

        self.subtitle_label = QLabel("", header)
        self.subtitle_label.setObjectName("drawerSubtitleLabel")
        self.subtitle_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.subtitle_label.setVisible(False)
        header_col.addWidget(self.subtitle_label, 0)
        outer.addWidget(header, 0)

        self._body = _DecoupledDrawerBody(self)
        self._body.setObjectName("collapsibleAdvancedBody")
        self._body.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._body.installEventFilter(self)
        self.content_layout = QVBoxLayout(self._body)
        self.content_layout.setContentsMargins(11, 8, 11, 10)
        self.content_layout.setSpacing(7)
        outer.addWidget(self._body, 0)

        if subtitle:
            self.set_subtitle(subtitle)
        if badge:
            self.set_badge(badge, tone=badge_tone)

        initial = bool(default_expanded)
        if settings is not None and settings_key:
            raw = settings.value(settings_key, default_expanded)
            if isinstance(raw, str):
                initial = raw.strip().lower() in ("1", "true", "yes", "on")
            elif raw is not None:
                initial = bool(raw)
        self._expanded = not initial  # ensure initial apply runs
        self.set_expanded(initial, persist=False, emit=False)

    def _sync_hfw_if_changed(self) -> None:
        w = self.width()
        h = self.heightForWidth(w) if (w > 0 and self.hasHeightForWidth()) else self.sizeHint().height()
        if (w, h) != self._last_layout_hfw:
            self._last_layout_hfw = (w, h)
            _propagate_layout_geometry(self, invalidate_self=False)

    def eventFilter(self, watched, ev) -> bool:  # noqa: N802 - Qt API name
        if watched is self._body and ev.type() == QEvent.Type.LayoutRequest and self._expanded:
            self._sync_hfw_if_changed()
        return super().eventFilter(watched, ev)

    def event(self, ev) -> bool:  # noqa: N802 - Qt API name
        res = super().event(ev)
        if ev.type() == QEvent.Type.LayoutRequest and self._expanded:
            self._sync_hfw_if_changed()
        return res

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API name
        lay = self.layout()
        return self._expanded and lay is not None and lay.hasHeightForWidth()

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API name
        lay = self.layout()
        if self._expanded and lay is not None and lay.hasHeightForWidth():
            return max(28, lay.heightForWidth(width))
        return max(28, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(28, super().minimumSizeHint().height()))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(28, super().sizeHint().height()))

    @property
    def title(self) -> str:
        return self._title

    @property
    def is_expanded(self) -> bool:
        return self._expanded

    @property
    def is_modified(self) -> bool:
        return self._modified

    @property
    def body_widget(self) -> QWidget:
        return self._body

    def add_widget(self, widget: QWidget, stretch: int = 0) -> None:
        self.content_layout.addWidget(widget, stretch)

    def add_layout(self, layout: QLayout) -> None:
        self.content_layout.addLayout(layout)

    def set_subtitle(self, text: str) -> None:
        """Display an optional calm secondary hint line under the drawer title."""
        cleaned = str(text or "").strip()
        self.subtitle_label.setText(cleaned)
        self.subtitle_label.setToolTip(cleaned)
        self.subtitle_label.setVisible(bool(cleaned))
        self._last_layout_hfw = (-1, -1)
        _propagate_layout_geometry(self, invalidate_self=False)

    def set_badge(self, text: str, *, tone: str = "neutral") -> None:
        """Display an optional compact status pill on the right side of the drawer header."""
        cleaned = str(text or "").strip()
        self.badge_label.setText(cleaned)
        self.badge_label.setProperty("tone", tone)
        self.badge_label.style().unpolish(self.badge_label)
        self.badge_label.style().polish(self.badge_label)
        self.badge_label.setVisible(bool(cleaned))

    def set_modified(self, modified: bool, *, tooltip: str = "") -> None:
        flag = bool(modified)
        self._modified = flag
        self.modified_dot.setVisible(flag)
        if tooltip:
            self.modified_dot.setToolTip(tooltip)
        self.reset_button.setVisible(flag and self._show_reset)

    def set_expanded(self, expanded: bool, *, persist: bool = True, emit: bool = True) -> None:
        flag = bool(expanded)
        changed = flag != self._expanded
        self._expanded = flag
        self._last_layout_hfw = (-1, -1)
        chevron = "▾" if flag else "▸"
        display_title = re.sub(r"(?<!&)&(?!&)", "&&", self._title)
        was = self.toggle_button.blockSignals(True)
        self.toggle_button.setChecked(flag)
        self.toggle_button.setText(f"{chevron}  {display_title}")
        self.toggle_button.blockSignals(was)
        self._body.setVisible(flag)
        self.setProperty("expanded", "true" if flag else "false")
        self.style().unpolish(self)
        self.style().polish(self)
        self._body.updateGeometry()
        _propagate_layout_geometry(self, invalidate_self=False)
        if persist and self._settings is not None and self._settings_key:
            self._settings.setValue(self._settings_key, flag)
        if emit and changed:
            self.toggled.emit(flag)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def _on_toggle_button_toggled(self, checked: bool) -> None:
        self.set_expanded(bool(checked), persist=True, emit=True)


class ActivePageStack(QStackedWidget):
    """``QStackedWidget`` whose size & height-for-width track ONLY the active page and isolate hidden pages."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._last_layout_hfw: tuple[int, int] = (-1, -1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.currentChanged.connect(self._on_current_changed)

    def _sync_page_policies(self) -> None:
        cur_idx = self.currentIndex()
        for idx in range(self.count()):
            w = self.widget(idx)
            if w is None:
                continue
            if idx == cur_idx:
                w.setMaximumHeight(16777215)
                w.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
            else:
                w.setMaximumHeight(0)
                w.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            w.updateGeometry()

    def _effective_width(self) -> int:
        w = self.width()
        if w > 0:
            return w
        p = self.parentWidget()
        if p is not None and p.width() > 0:
            return p.width()
        return 0

    def _active_page_height(self, width: int | None = None) -> int:
        cur = self.currentWidget()
        if cur is None:
            return 0
        w = self._effective_width() if width is None else max(0, int(width))
        if w > 0 and cur.hasHeightForWidth():
            return max(0, cur.heightForWidth(w))
        return max(0, cur.sizeHint().height())

    def _notify_active_layout_changed(self) -> None:
        w = self._effective_width()
        h = self._active_page_height(w)
        if (w, h) != self._last_layout_hfw:
            self._last_layout_hfw = (w, h)
            _propagate_layout_geometry(self, invalidate_self=False)

    def addWidget(self, widget: QWidget) -> int:  # noqa: N802 - Qt API name
        widget.installEventFilter(self)
        idx = super().addWidget(widget)
        self._sync_page_policies()
        return idx

    def insertWidget(self, index: int, widget: QWidget) -> int:  # noqa: N802 - Qt API name
        widget.installEventFilter(self)
        idx = super().insertWidget(index, widget)
        self._sync_page_policies()
        return idx

    def _on_current_changed(self, _index: int) -> None:
        self._last_layout_hfw = (-1, -1)
        self._sync_page_policies()
        _propagate_layout_geometry(self, invalidate_self=True)

    def eventFilter(self, watched, ev) -> bool:  # noqa: N802 - Qt API name
        if watched is self.currentWidget() and ev.type() == QEvent.Type.LayoutRequest:
            self._notify_active_layout_changed()
        return super().eventFilter(watched, ev)

    def event(self, ev) -> bool:  # noqa: N802 - Qt API name
        res = super().event(ev)
        if ev.type() == QEvent.Type.LayoutRequest:
            self._notify_active_layout_changed()
        return res

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API name
        # Keep False so Qt's C++ QWidgetItem never bypasses Python heightForWidth() to call
        # QStackedLayout::totalHeightForWidth() (which takes max across all hidden pages).
        # Active-page heightForWidth is computed cleanly in minimumSizeHint()/sizeHint()
        # and refreshed immediately on LayoutRequest & resizeEvent.
        return False

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt API name
        return self._active_page_height(width)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        old_w = event.oldSize().width()
        super().resizeEvent(event)
        cur = self.currentWidget()
        if cur is not None and cur.hasHeightForWidth() and event.size().width() != old_w:
            self._last_layout_hfw = (-1, -1)
            _propagate_layout_geometry(self, invalidate_self=False)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        cur = self.currentWidget()
        if cur is None:
            return QSize(0, 0)
        w = self._effective_width()
        if w > 0 and cur.hasHeightForWidth():
            h = max(cur.minimumSizeHint().height(), cur.heightForWidth(w))
        else:
            h = cur.minimumSizeHint().height()
        return QSize(0, max(0, h))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, self._active_page_height())


__all__ = [
    "ActivePageStack",
    "CollapsibleAdvancedSection",
]
