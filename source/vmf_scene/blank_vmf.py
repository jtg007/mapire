"""Deterministic minimal Hammer-compatible blank VMF writer (Blank VMF Stage 1C).

Creates a real, persistent empty ``.vmf`` on disk (0 solids, 0 entities, clean
``worldspawn`` header) plus an optional initial ``*.mapire.json`` sidecar carrying the
active ``structural_grid_hu`` setting so Save, Close, Reload, Export, and Compile work
identically to normal VMF projects from second 1 on both Windows and Linux.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from core.atomic_io import atomic_write_text, safe_unlink
from core.scene.overlay import VmfOverlayDocument, default_sidecar_path, save_overlay_sidecar
from core.scene.vmf_atmosphere import validate_skyname
from core.structural_grid_guard import DEFAULT_BLANK_VMF_GRID_HU, normalize_structural_grid_hu

DEFAULT_BLANK_VMF_SKYNAME: str = "empsky_day1"
DEFAULT_BLANK_VMF_DETAIL_MATERIAL: str = "detail/detailsprites"
DEFAULT_BLANK_VMF_DETAIL_VBSP: str = "detail.vbsp"

_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"|?*\x00-\x1f]')
_WINDOWS_RESERVED_STEMS: frozenset[str] = frozenset(
    {
        "con", "prn", "aux", "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)


@dataclass(frozen=True)
class BlankVmfWriteResult:
    """Result returned by :func:`write_blank_vmf_file`."""

    vmf_path: Path
    sidecar_path: Path | None
    sha256: str
    skyname: str
    structural_grid_hu: int | None


def validate_blank_vmf_target_path(target_path: str | Path) -> Path:
    """Validate and normalize *target_path* as a cross-platform Windows/Linux ``.vmf`` path."""
    raw = Path(target_path).expanduser()
    if raw.suffix.lower() != ".vmf":
        raw = raw.with_suffix(".vmf")
    name = raw.name
    stem = raw.stem.strip()
    if not stem:
        raise ValueError(f"Blank VMF filename stem must be non-empty: {target_path!r}")
    if _INVALID_FILENAME_CHARS_RE.search(name):
        raise ValueError(f"Blank VMF filename contains invalid cross-platform characters: {name!r}")
    if stem.lower() in _WINDOWS_RESERVED_STEMS:
        raise ValueError(f"Blank VMF filename uses Windows-reserved device name: {stem!r}")
    return raw.resolve()


def build_blank_vmf_text(
    *,
    skyname: str | None = None,
    detail_material: str = DEFAULT_BLANK_VMF_DETAIL_MATERIAL,
    detail_vbsp: str = DEFAULT_BLANK_VMF_DETAIL_VBSP,
) -> tuple[str, str]:
    """Build deterministic minimal Valve Hammer VMF text (0 solids, 0 entities)."""
    eff_sky = validate_skyname(skyname) if (skyname and str(skyname).strip()) else DEFAULT_BLANK_VMF_SKYNAME
    dmat = str(detail_material or DEFAULT_BLANK_VMF_DETAIL_MATERIAL).strip()
    dvbsp = str(detail_vbsp or DEFAULT_BLANK_VMF_DETAIL_VBSP).strip()
    lines = [
        "versioninfo",
        "{",
        '\t"editorversion" "400"',
        '\t"editorbuild" "8419"',
        '\t"mapversion" "1"',
        '\t"formatversion" "100"',
        '\t"prefab" "0"',
        "}",
        "visgroups",
        "{",
        "}",
        "viewsettings",
        "{",
        '\t"bSnapToGrid" "1"',
        '\t"bShowGrid" "1"',
        '\t"bShowLogicalGrid" "0"',
        '\t"nGridSpacing" "16"',
        '\t"bShow3DGrid" "0"',
        "}",
        "world",
        "{",
        '\t"id" "1"',
        '\t"mapversion" "1"',
        '\t"classname" "worldspawn"',
        f'\t"detailmaterial" "{dmat}"',
        f'\t"detailvbsp" "{dvbsp}"',
        '\t"maxpropscreenwidth" "-1"',
        f'\t"skyname" "{eff_sky}"',
        "}",
        "cameras",
        "{",
        '\t"activecamera" "-1"',
        "}",
        "cordons",
        "{",
        '\t"active" "0"',
        "}",
        "",
    ]
    return "\n".join(lines), eff_sky


def write_blank_vmf_file(
    target_path: str | Path,
    *,
    skyname: str | None = None,
    structural_grid_hu: int | None = DEFAULT_BLANK_VMF_GRID_HU,
    overwrite: bool = False,
    write_initial_sidecar: bool = True,
) -> BlankVmfWriteResult:
    """Atomically write a persistent minimal blank ``.vmf`` (and optional initial sidecar)."""
    target = validate_blank_vmf_target_path(target_path)
    if target.exists() and not overwrite:
        raise FileExistsError(
            f"Target VMF already exists: {target}. Pass overwrite=True to replace it."
        )
    eff_grid = normalize_structural_grid_hu(structural_grid_hu)
    vmf_text, eff_sky = build_blank_vmf_text(skyname=skyname)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, vmf_text, encoding="utf-8", newline="\n")
    sha256 = hashlib.sha256(target.read_bytes()).hexdigest()

    sc_path = default_sidecar_path(target)
    written_sidecar: Path | None = None
    if write_initial_sidecar:
        init_doc = VmfOverlayDocument(
            source_vmf=target.name,
            source_vmf_sha256=sha256,
            structural_grid_hu=eff_grid,
        )
        save_overlay_sidecar(init_doc, sc_path)
        written_sidecar = sc_path
    elif sc_path.is_file():
        safe_unlink(sc_path, ignore_errors=True)

    return BlankVmfWriteResult(
        vmf_path=target,
        sidecar_path=written_sidecar,
        sha256=sha256,
        skyname=eff_sky,
        structural_grid_hu=eff_grid,
    )


__all__ = [
    "BlankVmfWriteResult",
    "DEFAULT_BLANK_VMF_DETAIL_MATERIAL",
    "DEFAULT_BLANK_VMF_DETAIL_VBSP",
    "DEFAULT_BLANK_VMF_SKYNAME",
    "build_blank_vmf_text",
    "validate_blank_vmf_target_path",
    "write_blank_vmf_file",
]
