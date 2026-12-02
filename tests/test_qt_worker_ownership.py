"""Worker QObjects are owned by Python only; Qt must not also deleteLater them.

Python keeps a reference to each background worker and drops it in the
finished handler (main thread, thread already stopped).  Connecting
``thread.finished`` to ``worker.deleteLater`` as well deleted the same C++
object twice: 10 of 10 stress runs of 200 imported-geometry analyses crashed in
``_release_analysis_references`` before the fix, 0 of 10 after.
"""

import re
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "ui"


def test_no_background_worker_is_deleted_by_qt_and_python():
    offenders = [
        f"{path.name}:{number}"
        for path in sorted(UI.glob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if re.search(r"\.connect\((?!thread\b)\w+\.deleteLater\)", line)
    ]
    assert offenders == []
