"""Guard C-level float parsing in ``srctools`` against Qt's ``LC_NUMERIC`` locale override (D-160).

On Linux/macOS desktops with comma-decimal locales (e.g. ``de_DE.UTF-8``),
``QApplication`` sets ``LC_NUMERIC`` to the user's locale, which causes C
``strtod``/``printf`` inside ``srctools``' Cython extensions to truncate
dot-decimal VMF coordinates and normals.  Always wrap ``srctools`` parse/export
calls in :func:`c_numeric_locale`.
"""

from __future__ import annotations

from contextlib import contextmanager
import locale
from typing import Iterator


@contextmanager
def c_numeric_locale() -> Iterator[None]:
    """Temporarily force ``LC_NUMERIC`` to ``C`` and restore the previous setting afterwards."""
    previous = locale.setlocale(locale.LC_NUMERIC)
    changed = False
    if previous != "C":
        try:
            locale.setlocale(locale.LC_NUMERIC, "C")
            changed = True
        except locale.Error:
            changed = False
    try:
        yield
    finally:
        if changed:
            try:
                locale.setlocale(locale.LC_NUMERIC, previous)
            except locale.Error:
                pass


__all__ = ["c_numeric_locale"]
