"""Top-level PyInstaller entry point for Mapire desktop builds."""

from __future__ import annotations

import multiprocessing
import sys


def _main() -> int:
    multiprocessing.freeze_support()
    from ui.app import main

    return main()


if __name__ == "__main__":
    sys.exit(_main())
