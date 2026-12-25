"""Immutable request/result DTOs & status formatters for :mod:`source.vmf_scene_io_service`.

Pure structural extraction relieving ``source/vmf_scene_io_service.py`` line-count headroom
with zero behavioral changes and zero Qt/UI/tools imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

from core.analysis import SceneAnalysisReport
from core.scene import (
    EntityMetadataCatalog,
    OverlayReconciliation,
    SceneObject,
    VmfOverlayDocument,
    VmfOverlaySceneBackend,
    VmfSanitizerConfig,
)
from core.skybox_settings import SkyboxSettings

from .vmf_skybox_patch import VMFSkyboxPatchResult

if TYPE_CHECKING:
    from .vmf_scene import VmfMergeExportReport, VmfPreviewPackage


@dataclass(frozen=True)
class VmfPreviewBuildRequest:
    """Immutable request to decode a VTF/VMT/StudioMDL preview package for a loaded VMF scene."""

    backend: VmfOverlaySceneBackend
    game_dir: Path | None = None
    max_texture_px: int = 512

    def __post_init__(self) -> None:
        if self.game_dir is not None:
            object.__setattr__(self, "game_dir", Path(self.game_dir))
        object.__setattr__(self, "max_texture_px", max(32, int(self.max_texture_px)))


@dataclass(frozen=True)
class VmfPreviewBuildResult:
    """Immutable outcome of building a VMF preview package (never silently swallows errors)."""

    preview_package: VmfPreviewPackage | None
    error_message: str | None = None

    @property
    def available(self) -> bool:
        return self.preview_package is not None and self.error_message is None


@dataclass(frozen=True)
class VmfSceneLoadRequest:
    """Immutable request to load, analyze, and optionally build preview assets for a Source VMF."""

    vmf_path: Path
    game_dir: Path | None = None
    fgd_path: Path | None = None
    bsp_path: Path | None = None
    use_disk_cache: bool = True
    load_sidecar: bool = True
    build_preview_package: bool = True
    max_preview_texture_px: int = 512

    def __post_init__(self) -> None:
        object.__setattr__(self, "vmf_path", Path(self.vmf_path))
        if self.game_dir is not None:
            object.__setattr__(self, "game_dir", Path(self.game_dir))
        if self.fgd_path is not None:
            object.__setattr__(self, "fgd_path", Path(self.fgd_path))
        if self.bsp_path is not None:
            object.__setattr__(self, "bsp_path", Path(self.bsp_path))
        object.__setattr__(self, "max_preview_texture_px", max(32, int(self.max_preview_texture_px)))


@dataclass(frozen=True)
class BspSceneImportRequest:
    """Immutable request to decompile a Source ``.bsp`` into a ``.vmf`` and open it non-destructively."""

    bsp_path: Path
    output_vmf_path: Path | None = None
    game_dir: Path | None = None
    fgd_path: Path | None = None
    use_disk_cache: bool = True
    load_sidecar: bool = True
    build_preview_package: bool = True
    max_preview_texture_px: int = 512
    fix_cubemap_textures: bool = True
    restore_tool_materials: bool = True
    separate_func_detail: bool = True
    merge_touching_func_detail: bool = True
    include_displacements: bool = True
    include_static_props: bool = True
    include_overlays: bool = True
    include_cubemaps: bool = True
    include_areaportals_and_occluders: bool = True
    extract_pakfile_assets: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "bsp_path", Path(self.bsp_path))
        if self.output_vmf_path is not None:
            object.__setattr__(self, "output_vmf_path", Path(self.output_vmf_path))
        if self.game_dir is not None:
            object.__setattr__(self, "game_dir", Path(self.game_dir))
        if self.fgd_path is not None:
            object.__setattr__(self, "fgd_path", Path(self.fgd_path))
        object.__setattr__(self, "max_preview_texture_px", max(32, int(self.max_preview_texture_px)))


@dataclass(frozen=True)
class VmfSceneLoadResult:
    """Complete immutable snapshot produced when opening a non-destructive VMF scene."""

    backend: VmfOverlaySceneBackend
    analysis_report: SceneAnalysisReport
    sidecar_path: Path
    preview_package: VmfPreviewPackage | None = None
    preview_error: str | None = None
    status_message: str = ""
    entity_catalog: EntityMetadataCatalog | None = None


@dataclass(frozen=True)
class VmfSidecarSaveRequest:
    """Immutable request to write a non-destructive ``*.mapire.json`` overlay sidecar."""

    overlay: VmfOverlayDocument
    source_vmf_path: Path
    target_path: Path | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_vmf_path", Path(self.source_vmf_path))
        if self.target_path is not None:
            object.__setattr__(self, "target_path", Path(self.target_path))


@dataclass(frozen=True)
class VmfSidecarSaveResult:
    """Immutable result of saving an overlay sidecar."""

    saved_path: Path
    status_message: str


@dataclass(frozen=True)
class VmfSidecarLoadRequest:
    """Immutable request to read a ``*.mapire.json`` overlay sidecar from disk."""

    sidecar_path: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "sidecar_path", Path(self.sidecar_path))


@dataclass(frozen=True)
class VmfSidecarLoadResult:
    """Immutable parsed overlay document loaded from a sidecar file."""

    sidecar_path: Path
    overlay: VmfOverlayDocument


@dataclass(frozen=True)
class VmfSidecarApplyResult:
    """Immutable result of loading and reconciling a sidecar onto an open VMF backend."""

    sidecar_path: Path
    overlay: VmfOverlayDocument
    reconciliation: OverlayReconciliation
    status_message: str


@dataclass(frozen=True)
class VmfSceneExportRequest:
    """Immutable request to merge an overlay non-destructively into a new ``*_mapire.vmf``."""

    source_vmf_path: Path
    overlay: VmfOverlayDocument
    procedural_objects: tuple[SceneObject, ...] = ()
    output_vmf_path: Path | None = None
    apply_cordon: bool = False
    scaled_mprefab_models: Mapping[tuple[str, float], str] | None = None
    scaled_stock_props: Mapping[tuple[str, float], str] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_vmf_path", Path(self.source_vmf_path))
        object.__setattr__(self, "procedural_objects", tuple(self.procedural_objects))
        if self.output_vmf_path is not None:
            object.__setattr__(self, "output_vmf_path", Path(self.output_vmf_path))


@dataclass(frozen=True)
class VmfSceneExportResult:
    """Immutable outcome of a non-destructive VMF overlay merge export."""

    output_path: Path
    report: VmfMergeExportReport
    status_message: str


@dataclass(frozen=True)
class VmfSkyboxPatchRequest:
    """Immutable request to patch 2D skybox & synced atmosphere into an existing VMF."""

    vmf_path: Path
    skybox: SkyboxSettings
    output_path: Path | None = None
    game_dir: Path | None = None
    deploy_skybox_files: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "vmf_path", Path(self.vmf_path))
        if self.output_path is not None:
            object.__setattr__(self, "output_path", Path(self.output_path))
        if self.game_dir is not None:
            object.__setattr__(self, "game_dir", Path(self.game_dir))


@dataclass(frozen=True)
class VmfSkyboxPatchServiceResult:
    """Immutable result of patching an existing VMF with custom skybox & lighting."""

    patch_result: VMFSkyboxPatchResult
    deployed_skybox_files: tuple[Path, ...] = ()


@dataclass(frozen=True)
class VmfSceneAuditRequest:
    """Immutable request to audit an open VMF scene + active overlay off the Qt main thread."""

    backend: VmfOverlaySceneBackend
    game_dir: Path | None = None
    bsp_path: Path | None = None
    use_disk_cache: bool = True

    def __post_init__(self) -> None:
        if self.game_dir is not None:
            object.__setattr__(self, "game_dir", Path(self.game_dir))
        if self.bsp_path is not None:
            object.__setattr__(self, "bsp_path", Path(self.bsp_path))


@dataclass(frozen=True)
class VmfLeakLoadRequest:
    """Immutable request to parse a VBSP ``.lin`` leak pointfile and match its leaking entity."""

    lin_path: Path
    backend: VmfOverlaySceneBackend | None = None
    vbsp_log: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "lin_path", Path(self.lin_path))


@dataclass(frozen=True)
class VmfSkyboxReloadRequest:
    """Immutable request to decode only the 6 faces of a new VMF skybox off the Qt main thread."""

    backend: VmfOverlaySceneBackend
    skyname: str
    game_dir: Path | None = None
    max_face_px: int = 512

    def __post_init__(self) -> None:
        if self.game_dir is not None:
            object.__setattr__(self, "game_dir", Path(self.game_dir))
        object.__setattr__(self, "max_face_px", max(32, int(self.max_face_px)))


@dataclass(frozen=True)
class VmfMaterialInventoryRequest:
    """Immutable request to collect VMF material inventory & ``MaterialCatalog`` status off-main-thread."""

    backend: VmfOverlaySceneBackend
    game_dir: Path | None = None
    bsp_path: Path | None = None
    include_catalog_candidates: bool = True

    def __post_init__(self) -> None:
        if self.game_dir is not None:
            object.__setattr__(self, "game_dir", Path(self.game_dir))
        if self.bsp_path is not None:
            object.__setattr__(self, "bsp_path", Path(self.bsp_path))


@dataclass(frozen=True)
class VmfPreviewMaterialRefreshRequest:
    """Immutable request to rebuild VMF preview material batches after ``face_material_overrides``."""

    backend: VmfOverlaySceneBackend
    existing_package: VmfPreviewPackage | None = None
    game_dir: Path | None = None
    max_texture_px: int = 512

    def __post_init__(self) -> None:
        if self.game_dir is not None:
            object.__setattr__(self, "game_dir", Path(self.game_dir))
        object.__setattr__(self, "max_texture_px", max(32, int(self.max_texture_px)))


@dataclass(frozen=True)
class VmfAutoCubemapPlanRequest:
    """Immutable request to plan VMF Auto-``env_cubemap`` placements via ``source.cubemaps`` + BVH."""

    backend: VmfOverlaySceneBackend
    height_offset_hu: float = 96.0
    cubemap_size: int = 0
    min_spacing_hu: float | None = None
    max_cubemaps: int | None = None
    avoid_existing_cubemaps: bool = True


@dataclass(frozen=True)
class VmfSanitizerDryRunRequest:
    """Immutable request to run the BSPSource-Decompile-Sanitizer dry-run off the Qt main thread."""

    backend: VmfOverlaySceneBackend
    config: VmfSanitizerConfig


@dataclass(frozen=True)
class VmfInstanceInspectRequest:
    """Immutable request to inspect an external ``func_instance`` sub-VMF off the Qt main thread."""

    instance_vmf_path: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "instance_vmf_path", Path(self.instance_vmf_path))


def format_sidecar_reconciliation_status(
    sidecar_path: Path,
    reconciliation: OverlayReconciliation,
) -> str:
    """Format a user-visible summary string for sidecar load reconciliation."""

    msg = f"Loaded overlay {Path(sidecar_path).name} ({reconciliation.applied_override_count} overrides"
    if reconciliation.conflicts:
        msg += f", {len(reconciliation.conflicts)} orphaned Hammer-ID conflicts"
    if not reconciliation.sha256_matches:
        msg += ", SHA-256 mismatch!"
    msg += ")"
    return msg


def format_vmf_export_status(report: VmfMergeExportReport) -> str:
    """Format a user-visible summary string for a non-destructive VMF export."""

    extras: list[str] = []
    if getattr(report, "faces_material_edited_count", 0):
        extras.append(f"mat faces {report.faces_material_edited_count}")
    if getattr(report, "faces_lightmap_edited_count", 0):
        extras.append(f"lm disps {report.faces_lightmap_edited_count}")
    if getattr(report, "vis_helpers_added_count", 0):
        extras.append(f"vis helpers {report.vis_helpers_added_count}")
    if getattr(report, "structures_added_count", 0):
        extras.append(f"structures {report.structures_added_count}")
    if getattr(report, "instances_added_count", 0):
        extras.append(f"instances {report.instances_added_count}")
    if getattr(report, "sanitizer_changes_count", 0):
        extras.append(f"sanitized {report.sanitizer_changes_count}")
    tail = f", {', '.join(extras)}" if extras else ""
    return (
        f"Exported VMF to {report.output_path} "
        f"(moved {report.moved_count}, kv {report.kv_edited_count}, deleted {report.deleted_count}, "
        f"added {report.added_count}, procedural {report.procedural_count}, "
        f"sculpted disps {report.displacements_edited_count}, "
        f"block clips {report.block_volumes_added_count}{tail})"
    )


__all__ = [
    "BspSceneImportRequest",
    "VmfAutoCubemapPlanRequest",
    "VmfInstanceInspectRequest",
    "VmfLeakLoadRequest",
    "VmfMaterialInventoryRequest",
    "VmfPreviewBuildRequest",
    "VmfPreviewBuildResult",
    "VmfPreviewMaterialRefreshRequest",
    "VmfSanitizerDryRunRequest",
    "VmfSceneAuditRequest",
    "VmfSceneExportRequest",
    "VmfSceneExportResult",
    "VmfSceneLoadRequest",
    "VmfSceneLoadResult",
    "VmfSidecarApplyResult",
    "VmfSidecarLoadRequest",
    "VmfSidecarLoadResult",
    "VmfSidecarSaveRequest",
    "VmfSidecarSaveResult",
    "VmfSkyboxPatchRequest",
    "VmfSkyboxPatchServiceResult",
    "VmfSkyboxReloadRequest",
    "format_sidecar_reconciliation_status",
    "format_vmf_export_status",
]
