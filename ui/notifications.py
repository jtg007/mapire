"""Cross-platform desktop notifications (Windows toast/balloon + Linux tray) via PySide6."""

from __future__ import annotations

from typing import Callable

from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QSystemTrayIcon, QWidget

_ICON_BY_LEVEL: dict[str, QSystemTrayIcon.MessageIcon] = {
    "info": QSystemTrayIcon.MessageIcon.Information,
    "warning": QSystemTrayIcon.MessageIcon.Warning,
    "error": QSystemTrayIcon.MessageIcon.Critical,
}


class DesktopNotifier(QObject):
    """Send native desktop notifications and taskbar alerts when long builds finish."""

    def __init__(
        self,
        window: QWidget,
        *,
        icon: QIcon | None = None,
        enabled: bool = True,
        backend: Callable[[str, str, QSystemTrayIcon.MessageIcon], None] | None = None,
    ):
        super().__init__(window)
        self._window = window
        self._icon = icon
        self._enabled = bool(enabled)
        self._backend = backend
        self._tray: QSystemTrayIcon | None = None

    def _ensure_tray(self) -> QSystemTrayIcon | None:
        if not self._enabled or self._backend is not None:
            return None
        if self._tray is not None:
            return self._tray
        if not QSystemTrayIcon.isSystemTrayAvailable() or not QSystemTrayIcon.supportsMessages():
            return None
        tray_icon = self._icon if self._icon is not None and not self._icon.isNull() else self._window.windowIcon()
        tray = QSystemTrayIcon(tray_icon, self)
        tray.setToolTip("Mapire")
        tray.messageClicked.connect(self._activate_window)
        tray.show()
        self._tray = tray
        return tray

    def _activate_window(self) -> None:
        if self._window.windowState() & Qt.WindowState.WindowMinimized:
            self._window.showNormal()
        self._window.raise_()
        self._window.activateWindow()

    def notify(
        self,
        title: str,
        message: str,
        *,
        level: str = "info",
        duration_ms: int = 6000,
        flash_taskbar: bool = True,
    ) -> bool:
        """Show a desktop notification; returns ``True`` if dispatched."""

        if not self._enabled:
            return False
        icon_enum = _ICON_BY_LEVEL.get(level, QSystemTrayIcon.MessageIcon.Information)
        if flash_taskbar and not self._window.isActiveWindow():
            QApplication.alert(self._window, 0)
        if self._backend is not None:
            self._backend(title, message, icon_enum)
            return True
        tray = self._ensure_tray()
        if tray is None:
            return False
        tray_icon = self._icon if self._icon is not None and not self._icon.isNull() else self._window.windowIcon()
        if not tray_icon.isNull():
            tray.showMessage(title, message, tray_icon, int(duration_ms))
        else:
            tray.showMessage(title, message, icon_enum, int(duration_ms))
        return True

    def shutdown(self) -> None:
        """Hide and release the tray icon so no stale icon remains after exit."""

        if self._tray is not None:
            self._tray.hide()
            self._tray.deleteLater()
            self._tray = None


__all__ = ["DesktopNotifier"]
