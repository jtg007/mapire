"""Read-only V2 runtime health probe.

This module intentionally uses only the Python standard library.  The shell
launcher can therefore run it from an incomplete project environment and
report the import that failed instead of presenting a Python traceback.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import sys
from typing import Dict, Iterable, List, Optional, Tuple


MIN_PYTHON: Tuple[int, int] = (3, 11)

# These are the actual imports checked by the V2 health contract.  The
# dependency declaration remains the source of truth for the complete package
# set; only the one non-identical import/package name is mapped here.
RUNTIME_IMPORTS: Tuple[str, ...] = ("PySide6", "PIL", "numpy", "srctools", "ui")
IMPORT_PACKAGE_OVERRIDES = {"PIL": "Pillow"}


def _clean_error(error: BaseException) -> str:
    """Return one-line diagnostic text safe for launcher output."""

    message = " ".join(str(error).split())
    if not message:
        message = error.__class__.__name__
    return message[:300]


def _import_status(import_name: str, package_name: Optional[str]) -> Dict[str, Optional[str]]:
    try:
        importlib.import_module(import_name)
    except ModuleNotFoundError as error:
        # A package can be present while one of its nested dependencies is
        # absent.  Only classify the direct target as MISSING.
        missing_name = error.name or ""
        if missing_name == import_name or missing_name.startswith(import_name + "."):
            return {
                "status": "missing",
                "version": None,
                "detail": _clean_error(error),
            }
        return {
            "status": "broken",
            "version": None,
            "detail": _clean_error(error),
        }
    except BaseException as error:  # import failures include shared-library errors
        return {
            "status": "broken",
            "version": None,
            "detail": _clean_error(error),
        }

    version: Optional[str]
    if package_name is None:
        return {"status": "ok", "version": None, "detail": None}
    try:
        version = importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        version = None
    except Exception as error:
        version = "unavailable: " + _clean_error(error)
    return {"status": "ok", "version": version, "detail": None}


def _native_status() -> Dict[str, Optional[str]]:
    """Collect read-only status of the optional native Rust acceleration module."""

    try:
        from core.native_backend import native_backend_diagnostics
    except Exception:
        return {
            "status": "unknown",
            "active_backend": "python",
            "version": None,
            "abi_version": None,
            "capabilities": "",
            "detail": None,
        }
    diag = native_backend_diagnostics()
    caps = diag.get("capabilities", ())
    caps_str = ",".join(str(item) for item in caps) if isinstance(caps, (tuple, list)) else ""
    abi_val = diag.get("abi_version")
    return {
        "status": str(diag.get("status", "missing")),
        "active_backend": str(diag.get("active_backend", "python")),
        "version": str(diag["version"]) if diag.get("version") is not None else None,
        "abi_version": str(abi_val) if abi_val is not None else None,
        "capabilities": caps_str,
        "detail": _clean_error(RuntimeError(str(diag["error"]))) if diag.get("error") else None,
    }


def collect_report() -> Dict[str, object]:
    """Collect a deterministic, read-only report for the running interpreter."""

    version_info = sys.version_info
    python_version = ".".join(
        str(part) for part in (version_info.major, version_info.minor, version_info.micro)
    )
    python_compatible = (version_info.major, version_info.minor) >= MIN_PYTHON
    imports: List[Dict[str, Optional[str]]] = []
    for import_name in RUNTIME_IMPORTS:
        package_name = IMPORT_PACKAGE_OVERRIDES.get(import_name)
        if package_name is None and import_name != "ui":
            package_name = import_name
        result = _import_status(import_name, package_name)
        imports.append(
            {
                "name": import_name,
                "import": import_name,
                "package": package_name,
                "status": result["status"],
                "version": result["version"],
                "detail": result["detail"],
            }
        )
    healthy = python_compatible and all(item["status"] == "ok" for item in imports)
    native = _native_status()
    return {
        "interpreter": sys.executable,
        "python_version": python_version,
        "python_compatible": python_compatible,
        "minimum_python": ".".join(str(part) for part in MIN_PYTHON),
        "imports": imports,
        "native": native,
        "healthy": healthy,
    }


def _json_report(report: Dict[str, object]) -> str:
    return json.dumps(report, sort_keys=True, separators=(",", ":"))


def _tab_report(report: Dict[str, object]) -> Iterable[str]:
    yield "interpreter\t{}".format(report["interpreter"])
    yield "python_version\t{}".format(report["python_version"])
    yield "python_compatible\t{}".format("yes" if report["python_compatible"] else "no")
    yield "minimum_python\t{}".format(report["minimum_python"])
    for item in report["imports"]:  # type: ignore[union-attr]
        detail = item["detail"] or ""
        version = item["version"] or ""
        safe_detail = " ".join(str(detail).split()).replace("\t", " ")
        safe_version = " ".join(str(version).split()).replace("\t", " ") or "-"
        yield "import\t{}\t{}\t{}\t{}\t{}".format(
            item["name"],
            item["import"],
            item["package"] or "-",
            item["status"],
            safe_version,
        )
        if safe_detail:
            yield "detail\t{}\t{}".format(item["name"], safe_detail)
    native = report.get("native")
    if isinstance(native, dict):
        safe_ver = " ".join(str(native.get("version") or "").split()).replace("\t", " ") or "-"
        safe_abi = " ".join(str(native.get("abi_version") or "").split()).replace("\t", " ") or "-"
        safe_caps = " ".join(str(native.get("capabilities") or "").split()).replace("\t", " ") or "-"
        safe_detail = " ".join(str(native.get("detail") or "").split()).replace("\t", " ")
        yield "native\t{}\t{}\t{}\t{}\t{}".format(
            native.get("status") or "missing",
            native.get("active_backend") or "python",
            safe_ver,
            safe_abi,
            safe_caps,
        )
        if safe_detail:
            yield "native_detail\t{}".format(safe_detail)
    yield "healthy\t{}".format("yes" if report["healthy"] else "no")


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args not in ([], ["--probe"], ["--json"]):
        print("usage: python -m tools.v2_environment [--probe|--json]", file=sys.stderr)
        return 2
    report = collect_report()
    if "--json" in args:
        print(_json_report(report))
    else:
        print("\n".join(_tab_report(report)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
