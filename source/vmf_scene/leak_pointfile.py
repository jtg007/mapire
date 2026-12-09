"""VBSP ``.lin`` leak pointfile parser, auto-discovery, and entity matcher (VMF 2c).

Parses Source Engine ``vbsp.exe`` pointfiles (one ``x y z`` floating-point coordinate per line),
extracts optional leaking entity hints from VBSP logs (``Entity <cls> (x y z) leaked!``),
and produces immutable :class:`core.scene.VmfLeakPointfile` DTOs for 3D overlay rendering.
"""

from __future__ import annotations

import math
from pathlib import Path
import re

from core.scene.vmf_audit import VmfLeakPointfile, match_leak_pointfile_entity
from core.scene.vmf_backend import VmfOverlaySceneBackend

from .exporter import default_mapire_export_path

_LEAK_ENTITY_LOG_RE = re.compile(
    r"Entity\s+(?P<classname>[A-Za-z0-9_]+)\s*\(\s*"
    r"(?P<x>[+-]?(?:\d+(?:\.\d*)?|\.\d+))\s+"
    r"(?P<y>[+-]?(?:\d+(?:\.\d*)?|\.\d+))\s+"
    r"(?P<z>[+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*\)\s+leaked!",
    re.IGNORECASE,
)


def extract_vbsp_leak_entity_hint(
    log_text: str,
) -> tuple[str, tuple[float, float, float] | None]:
    """Extract ``(classname, (x, y, z))`` from VBSP stdout/stderr leak diagnostics, if present."""

    if not log_text:
        return "", None
    match = _LEAK_ENTITY_LOG_RE.search(log_text)
    if match is None:
        return "", None
    try:
        origin = (float(match.group("x")), float(match.group("y")), float(match.group("z")))
    except ValueError:
        origin = None
    return match.group("classname").strip(), origin


def parse_lin_pointfile_text(
    text: str,
    *,
    source_path: str = "",
) -> VmfLeakPointfile:
    """Parse VBSP ``.lin`` pointfile text into a :class:`VmfLeakPointfile`.

    Standard Valve ``vbsp`` ``WriteLeakFile()`` writes vertices from the outside void
    inward to the leaking entity origin (``points[-1]``).
    """

    points: list[tuple[float, float, float]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        parts = line.split()
        if len(parts) < 3:
            raise ValueError(f"Malformed .lin pointfile line (expected 'x y z'): {raw_line!r}")
        try:
            x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
        except ValueError as exc:
            raise ValueError(f"Invalid coordinates in .lin pointfile line: {raw_line!r}") from exc
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError(f"Non-finite coordinates in .lin pointfile line: {raw_line!r}")
        pt = (x, y, z)
        if not points or points[-1] != pt:
            points.append(pt)

    if len(points) < 2:
        raise ValueError("Leak pointfile (.lin) must contain at least 2 distinct 3D points")

    total_len = 0.0
    for i in range(len(points) - 1):
        a, b = points[i], points[i + 1]
        total_len += math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (b[2] - a[2]) ** 2)

    return VmfLeakPointfile(
        source_path=str(source_path),
        points=tuple(points),
        entity_point=points[-1],
        void_breach_point=points[0],
        total_length_hu=round(total_len, 2),
    )


def load_lin_pointfile(
    path: str | Path,
    *,
    backend: VmfOverlaySceneBackend | None = None,
    vbsp_log: str = "",
) -> VmfLeakPointfile:
    """Read a VBSP ``.lin`` pointfile from disk and optionally match its leaking entity."""

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Leak pointfile does not exist: {p}")
    text = p.read_text(encoding="utf-8", errors="replace")
    parsed = parse_lin_pointfile_text(text, source_path=str(p))
    hint_cls, hint_origin = extract_vbsp_leak_entity_hint(vbsp_log)
    if backend is not None:
        return match_leak_pointfile_entity(
            parsed,
            backend.objects.active_objects(),
            hint_classname=hint_cls,
            hint_origin=hint_origin,
        )
    if hint_cls:
        return match_leak_pointfile_entity(
            parsed,
            (),
            hint_classname=hint_cls,
            hint_origin=hint_origin,
        )
    return parsed


def discover_leak_pointfile(
    vmf_path: str | Path | None = None,
    *,
    compile_input_vmf_path: str | Path | None = None,
    explicit_path: str | Path | None = None,
) -> Path | None:
    """Return the most recently modified existing non-empty ``.lin`` pointfile for a VMF."""

    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    if compile_input_vmf_path is not None:
        candidates.append(Path(compile_input_vmf_path).with_suffix(".lin"))
    if vmf_path is not None:
        vp = Path(vmf_path)
        candidates.append(vp.with_suffix(".lin"))
        candidates.append(default_mapire_export_path(vp).with_suffix(".lin"))

    found: list[tuple[int, Path]] = []
    seen: set[Path] = set()
    for cand in candidates:
        try:
            resolved = cand.resolve()
        except OSError:
            resolved = cand
        if resolved in seen:
            continue
        seen.add(resolved)
        if cand.is_file():
            try:
                st = cand.stat()
                if st.st_size > 0:
                    found.append((int(st.st_mtime_ns), cand))
            except OSError:
                continue
    if not found:
        return None
    found.sort(key=lambda item: item[0], reverse=True)
    return found[0][1]


__all__ = [
    "discover_leak_pointfile",
    "extract_vbsp_leak_entity_hint",
    "load_lin_pointfile",
    "parse_lin_pointfile_text",
]
