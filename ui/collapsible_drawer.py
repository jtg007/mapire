"""Jump-free progressive-disclosure drawer and height-fitting page stack widgets.

Strictly pure Qt presentation helpers with zero domain state and zero ``source.*``
or ``tools.*`` imports.  Horizontal ``minimumSizeHint`` and ``sizeHint`` are
structurally decoupled from expanded drawer content so opening or closing
Advanced / Fine-Tune drawers can never widen the sidebar, splitter, or main window.
"""

from __future__ import annotations

import re

from PySide6.QtCore import QSettings, QSize, Qt, Signal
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
        if self.isHidden():
            return QSize(0, 0)
        return QSize(0, max(0, super().minimumSizeHint().height()))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        if self.isHidden():
            return QSize(0, 0)
        return QSize(0, max(0, super().sizeHint().height()))


class CollapsibleAdvancedSection(QFrame):
    """Reusable progressive-disclosure drawer with blue modified dot, reset button & QSettings persistence."""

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
    ) -> None:
        super().__init__(parent)
        self._title = str(title)
        self._settings = settings
        self._settings_key = settings_key
        self._show_reset = bool(show_reset)
        self._modified = False

        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setObjectName("collapsibleAdvancedSection")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        header = QFrame(self)
        header.setObjectName("collapsibleAdvancedHeader")
        header.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        header.setFrameShape(QFrame.Shape.NoFrame)
        h_row = QHBoxLayout(header)
        h_row.setContentsMargins(10, 4, 8, 4)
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

        outer.addWidget(header, 0)

        self._body = _DecoupledDrawerBody(self)
        self._body.setObjectName("collapsibleAdvancedBody")
        self._body.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.content_layout = QVBoxLayout(self._body)
        self.content_layout.setContentsMargins(10, 6, 10, 8)
        self.content_layout.setSpacing(6)
        outer.addWidget(self._body, 0)

        initial = bool(default_expanded)
        if settings is not None and settings_key:
            raw = settings.value(settings_key, default_expanded)
            if isinstance(raw, str):
                initial = raw.strip().lower() in ("1", "true", "yes", "on")
            elif raw is not None:
                initial = bool(raw)
        self._expanded = not initial  # ensure initial apply runs
        self.set_expanded(initial, persist=False, emit=False)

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
        self.updateGeometry()
        if persist and self._settings is not None and self._settings_key:
            self._settings.setValue(self._settings_key, flag)
        if emit and changed:
            self.toggled.emit(flag)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)

    def _on_toggle_button_toggled(self, checked: bool) -> None:
        self.set_expanded(bool(checked), persist=True, emit=True)


class ActivePageStack(QStackedWidget):
    """``QStackedWidget`` whose size hints track ONLY the active page and isolate hidden pages.

    Assigns ``Ignored`` size policies to inactive pages so tall hidden pages (e.g. an expanded
    Procedural Expert tab while VMF mode is active) can never inflate ``QStackedLayout`` minimum
    height or push widgets on the active page into empty vertical voids.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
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

    def addWidget(self, widget: QWidget) -> int:  # noqa: N802 - Qt API name
        idx = super().addWidget(widget)
        self._sync_page_policies()
        return idx

    def insertWidget(self, index: int, widget: QWidget) -> int:  # noqa: N802 - Qt API name
        idx = super().insertWidget(index, widget)
        self._sync_page_policies()
        return idx

    def _on_current_changed(self, _index: int) -> None:
        self._sync_page_policies()
        self.updateGeometry()
        lay = self.layout()
        if lay is not None:
            lay.invalidate()
        anc = self.parentWidget()
        depth = 0
        while anc is not None and depth < 6:
            anc.updateGeometry()
            alay = anc.layout()
            if alay is not None:
                alay.invalidate()
            anc = anc.parentWidget()
            depth += 1

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API name
        # Return False so Qt's QWidgetItem never delegates to C++ QStackedLayout::totalHeightForWidth(),
        # which takes the max across ALL hidden pages and inflates compact pages (e.g. Batch Edit).
        # Active-page height-for-width is computed cleanly in sizeHint() / resizeEvent() below.
        return False

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        old_w = event.oldSize().width()
        super().resizeEvent(event)
        cur = self.currentWidget()
        if cur is not None and cur.hasHeightForWidth() and event.size().width() != old_w:
            self.updateGeometry()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        cur = self.currentWidget()
        if cur is None:
            return QSize(0, 0)
        return QSize(0, max(0, cur.minimumSizeHint().height()))

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        cur = self.currentWidget()
        if cur is None:
            return QSize(0, 0)
        w = self.width()
        if w > 0 and cur.hasHeightForWidth():
            h = cur.heightForWidth(w)
        else:
            h = cur.sizeHint().height()
        return QSize(0, max(0, h))


__all__ = [
    "ActivePageStack",
    "CollapsibleAdvancedSection",
]
