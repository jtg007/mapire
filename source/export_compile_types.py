"""Immutable request and result DTOs for :mod:`source.export_and_compile_service`.

Behavior-neutral structural extraction keeping ``source/export_and_compile_service.py``
well below its 1,000-line ratchet with zero ``ui/``, Qt, OpenGL, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core import ProjectState, TerrainResult

from .compiler import CompileProfile, DEFAULT_COMPILE_PROFILE
from .empires_starter import EmpiresStarterBuildResult
from .vis_optimization import VisOptimizationSummary
from .vmf.document import VMFDocument


@dataclass(frozen=True)
class InstalledVmfAssetsResult:
    """Immutable summary of custom terrain VMT/VTF and ``detail.vbsp`` staging next to an exported VMF."""

    overview_root: Path
    installed_materials: tuple[Path, ...] = ()
    detail_vbsp_path: Path | None = None


@dataclass(frozen=True)
class TerrainVmfExportRequest:
    """Immutable request to build, write, and stage assets for a styled terrain-only VMF."""

    state: ProjectState
    terrain: TerrainResult
    output_path: Path
    game_dir: Path | None = None
    catalog: object | None = None
    overwrite: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_path", Path(self.output_path))
        if self.game_dir is not None:
            object.__setattr__(self, "game_dir", Path(self.game_dir))


@dataclass(frozen=True)
class TerrainVmfExportResult:
    """Immutable outcome of exporting a styled terrain VMF."""

    output_path: Path
    document: VMFDocument
    overview_root: Path
    installed_materials: tuple[Path, ...]
    vis_summary: VisOptimizationSummary
    vis_status_text: str
    status_message: str


@dataclass(frozen=True)
class StarterVmfExportRequest:
    """Immutable request to export an Empires starter candidate VMF with skybox, overview, and config."""

    state: ProjectState
    terrain: TerrainResult
    output_path: Path
    game_dir: Path | None = None
    compile_profile: CompileProfile = DEFAULT_COMPILE_PROFILE
    catalog: object | None = None
    appearance_rgb: np.ndarray | None = None
    overwrite: bool = True
    populate_structures: bool = True
    stage_game_assets: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_path", Path(self.output_path))
        if self.game_dir is not None:
            object.__setattr__(self, "game_dir", Path(self.game_dir))


@dataclass(frozen=True)
class StarterVmfExportResult:
    """Immutable outcome of exporting a playable Empires starter candidate VMF."""

    output_path: Path
    clean_map_name: str
    overview_root: Path
    document: VMFDocument
    build_result: EmpiresStarterBuildResult
    overview_vtf_path: Path | None
    overview_vmt_path: Path | None
    overview_txt_path: Path | None
    res_file_path: Path | None
    deployed_map_cfg_path: Path | None
    deployed_skybox_files: tuple[Path, ...]
    vis_status_text: str
    cubemap_count: int
    cubemap_status_text: str
    status_message: str


@dataclass(frozen=True)
class MinimapExportRequest:
    """Immutable request to export a PNG/TGA minimap overview image."""

    state: ProjectState
    terrain: TerrainResult | None
    output_path: Path
    game_dir: Path | None = None
    appearance_rgb: np.ndarray | None = None
    rendered_rgb_override: np.ndarray | None = None
    include_overlays: bool = True
    size_px: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_path", Path(self.output_path))
        if self.game_dir is not None:
            object.__setattr__(self, "game_dir", Path(self.game_dir))


@dataclass(frozen=True)
class MinimapExportResult:
    """Immutable outcome of exporting a PNG/TGA minimap image."""

    output_path: Path
    status_message: str


__all__ = [
    "InstalledVmfAssetsResult",
    "MinimapExportRequest",
    "MinimapExportResult",
    "StarterVmfExportRequest",
    "StarterVmfExportResult",
    "TerrainVmfExportRequest",
    "TerrainVmfExportResult",
]
