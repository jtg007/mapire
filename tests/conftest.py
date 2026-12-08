"""Shared pytest hooks and deterministic Qt widget lifecycle teardown."""

from __future__ import annotations

import gc
import sys

import pytest


def _snapshot_top_level_ids() -> frozenset[int]:
    if "PySide6.QtWidgets" not in sys.modules:
        return frozenset()
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return frozenset()
    return frozenset(id(widget) for widget in app.topLevelWidgets())


def cleanup_qt_top_level_widgets(*, exclude_ids: frozenset[int] = frozenset()) -> None:
    """Close, ``deleteLater()``, and flush ``DeferredDelete`` for top-level Qt widgets.

    Prevents closed ``MainWindow`` trees (~1,300 widgets each) from accumulating
    in ``QApplication.allWidgets()`` across long ``pytest-xdist`` worker lifetimes
    without setting ``WA_DeleteOnClose`` on the production ``MainWindow``.
    """

    if "PySide6.QtWidgets" not in sys.modules:
        return
    import shiboken6
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    for widget in list(app.topLevelWidgets()):
        if id(widget) in exclude_ids or not shiboken6.isValid(widget):
            continue
        if hasattr(widget, "_confirm_discard_if_dirty"):
            try:
                widget._confirm_discard_if_dirty = lambda: True
            except (AttributeError, TypeError):
                pass
        try:
            widget.close()
        except RuntimeError:
            pass
        if shiboken6.isValid(widget):
            widget.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    gc.collect()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture(autouse=True)
def _cleanup_qt_widgets_after_test():
    before_ids = _snapshot_top_level_ids()
    yield
    cleanup_qt_top_level_widgets(exclude_ids=before_ids)


@pytest.fixture(scope="module", autouse=True)
def _cleanup_qt_widgets_after_module():
    before_ids = _snapshot_top_level_ids()
    yield
    cleanup_qt_top_level_widgets(exclude_ids=before_ids)
