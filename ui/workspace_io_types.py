"""Qt-free revision keys and immutable Phase-1 asynchronous worker snapshot DTOs.

Extracted from ``ui/workspace_io_snapshots.py`` in Etappe 0 to give
``WorkspaceAsyncIoGateway`` >300 lines of structural headroom with zero Qt/widget
coupling and zero behavioral changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import Any, Literal, Sequence

from core import ProjectState, TerrainResult
from source.compiler import VBSPLaunchResolution
from source.export_and_compile_service import (
    ArtifactCompileTarget,
    CompilePreparationResult,
    CompileTargetKind,
    ExportAndCompileService,
    MinimapExportRequest,
    MinimapExportResult,
    StarterCompilePrepRequest,
    StarterVmfExportRequest,
    StarterVmfExportResult,
    TerrainCompilePrepRequest,
    TerrainVmfExportRequest,
    TerrainVmfExportResult,
    VmfSceneCompilePrepRequest,
)
from source.vmf_scene_io_service import (
    VmfLeakLoadRequest,
    VmfSceneAuditRequest,
    VmfSceneExportRequest,
    VmfSceneExportResult,
    VmfSceneIoService,
    VmfSceneLoadRequest,
    VmfSceneLoadResult,
    VmfSkyboxReloadRequest,
)


class ObjectIdentity:
    """Retains *target* alive and compares strictly by object identity inside cache keys."""

    __slots__ = ("target",)

    def __init__(self, target: object) -> None:
        self.target = target

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ObjectIdentity) and other.target is self.target

    __hash__ = None


def terrain_export_key(
    doc_rev: int,
    gen_rev: int,
    state: ProjectState,
    terrain: TerrainResult | None,
) -> tuple[object, ...] | None:
    if terrain is None:
        return None
    return (
        doc_rev,
        gen_rev,
        id(terrain),
        state.export_disp_power,
        float(state.export_tile_width_hu),
        float(state.export_brush_depth_hu),
        float(state.export_z_offset_hu),
        bool(state.enable_terrain_vis_blockers),
        state.textures,
    )


def starter_export_key(
    doc_rev: int,
    gen_rev: int,
    state: ProjectState,
    terrain: TerrainResult | None,
    *,
    enable_vis_optimization: bool = True,
) -> tuple[object, ...] | None:
    t_key = terrain_export_key(doc_rev, gen_rev, state, terrain)
    if t_key is None:
        return None
    return (
        t_key,
        bool(enable_vis_optimization),
        state.border_style,
        state.skybox,
        bool(state.skybox_3d_enabled),
        float(state.skybox_3d_ridge_scale),
        int(state.skybox_3d_inner_power),
        state.bases,
        state.resources,
        state.build_plots,
        state.routes,
        state.junctions,
        state.manual_props,
        state.generated_prop_overrides,
        state.starter_building_overrides,
        state.prop_category_models,
        state.allowed_spawn_models,
        state.prop_zones,
        state.foliage_erase_strokes,
        state.structures,
        state.map_zones,
        state.mprefab_definitions,
        state.mprefab_instances,
        int(state.starting_tickets),
        int(state.starting_resources),
        state.map_name,
        bool(state.auto_cubemaps_enabled),
        state.map_config_text,
    )


def minimap_export_key(
    doc_rev: int,
    gen_rev: int,
    state: ProjectState,
    terrain: TerrainResult | None,
) -> tuple[object, ...] | None:
    t_key = terrain_export_key(doc_rev, gen_rev, state, terrain)
    if t_key is None:
        return None
    return (
        t_key,
        int(state.minimap_width_px),
        int(state.minimap_height_px),
        state.border_style,
        state.bases,
        state.resources,
        state.build_plots,
        state.routes,
        state.junctions,
        state.manual_props,
        state.generated_prop_overrides,
        state.starter_building_overrides,
        state.allowed_spawn_models,
        state.prop_zones,
        state.foliage_erase_strokes,
        state.structures,
        state.mprefab_definitions,
        state.mprefab_instances,
    )


def appearance_base_key(
    state: ProjectState,
    terrain: TerrainResult | None,
    game_dir: Path | None,
) -> tuple[object, ...] | None:
    if terrain is None:
        return None
    gd = str(game_dir) if game_dir is not None else None
    return (id(terrain), gd, state.skybox, state.textures, state.border_style)


def rush_timing_key(
    doc_rev: int,
    state: ProjectState,
    terrain: TerrainResult | None,
) -> tuple[object, ...]:
    return (
        doc_rev,
        id(terrain) if terrain is not None else 0,
        float(state.map_width_hu),
        float(state.map_height_hu),
        state.bases,
        state.resources,
        state.junctions,
        state.routes,
        state.structures,
        state.allowed_spawn_models,
        state.prop_zones,
        state.terrain_settings.walkability_brush_strokes,
    )


ExportJobKind = Literal["minimap", "terrain_vmf", "starter_vmf"]


@dataclass(frozen=True)
class VmfSceneLoadSnapshot:
    """Immutable snapshot for loading and analyzing a VMF scene on a worker thread."""

    job_id: int
    request: VmfSceneLoadRequest
    service: VmfSceneIoService
    expected_revision_token: tuple[object, ...]
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> VmfSceneLoadResult:
        return self.service.load_scene(self.request)


@dataclass(frozen=True)
class VmfSceneExportSnapshot:
    """Immutable snapshot for non-destructive VMF overlay merge export on a worker thread."""

    job_id: int
    request: VmfSceneExportRequest
    service: VmfSceneIoService
    expected_revision_token: tuple[object, ...]
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> VmfSceneExportResult:
        return self.service.export_scene(self.request)


@dataclass(frozen=True)
class VmfSceneAuditSnapshot:
    """Immutable snapshot for running the VMF Pre-Compile Limit Auditor on a worker thread."""

    job_id: int
    request: VmfSceneAuditRequest
    service: VmfSceneIoService
    expected_backend_id: int
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> Any:
        return self.service.audit_scene(self.request)


@dataclass(frozen=True)
class VmfLeakLoadSnapshot:
    """Immutable snapshot for parsing a VBSP ``.lin`` leak pointfile on a worker thread."""

    job_id: int
    request: VmfLeakLoadRequest
    service: VmfSceneIoService
    expected_backend_id: int
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> Any:
        return self.service.load_leak_pointfile(self.request)


@dataclass(frozen=True)
class VmfSkyboxReloadSnapshot:
    """Immutable snapshot for decoding a live-switched VMF skybox cubemap on a worker thread."""

    job_id: int
    request: VmfSkyboxReloadRequest
    service: VmfSceneIoService
    expected_backend_id: int
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> Any:
        return self.service.load_skybox_cubemap(self.request)


@dataclass(frozen=True)
class ExportJobSnapshot:
    """Immutable snapshot for minimap, terrain-VMF, or starter-VMF export on a worker thread."""

    job_id: int
    kind: ExportJobKind
    output_path: Path
    request: MinimapExportRequest | TerrainVmfExportRequest | StarterVmfExportRequest
    service: ExportAndCompileService
    expected_export_key: tuple[object, ...]
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def execute(self) -> MinimapExportResult | TerrainVmfExportResult | StarterVmfExportResult:
        if self.kind == "minimap":
            assert isinstance(self.request, MinimapExportRequest)
            return self.service.export_minimap(self.request)
        if self.kind == "terrain_vmf":
            assert isinstance(self.request, TerrainVmfExportRequest)
            return self.service.export_terrain_vmf(self.request)
        assert isinstance(self.request, StarterVmfExportRequest)
        return self.service.export_starter_vmf(self.request)


@dataclass(frozen=True)
class CompileJobStagingSnapshot:
    """Immutable snapshot for background VMF/asset/skybox/minimap staging prior to VBSP."""

    run_id: int
    target_kind: CompileTargetKind
    artifact_target: ArtifactCompileTarget
    source_label: str
    prep_request: TerrainCompilePrepRequest | StarterCompilePrepRequest | VmfSceneCompilePrepRequest
    service: ExportAndCompileService
    launch_resolution: VBSPLaunchResolution
    expected_mode_value: str
    expected_doc_revision: int
    expected_vmf_backend_id: int | None
    compile_profile_label: str | None = None
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)

    def prepare(self) -> CompilePreparationResult:
        if isinstance(self.prep_request, TerrainCompilePrepRequest):
            return self.service.prepare_terrain_compile(self.prep_request)
        if isinstance(self.prep_request, StarterCompilePrepRequest):
            return self.service.prepare_starter_compile(self.prep_request)
        return self.service.prepare_vmf_scene_compile(self.prep_request)


@dataclass(frozen=True)
class CompileStagingPreflight:
    """Synchronous preflight result returning either a ready staging snapshot or an actionable error."""

    ok: bool
    snapshot: CompileJobStagingSnapshot | None = None
    error_code: str | None = None
    error_message: str | None = None


WorkspaceFileKind = Literal["project_json", "vmf_scene", "bsp_scene", "sidecar_json", "unsupported"]

UNIFIED_OPEN_FILE_FILTER = (
    "Mapire & Source Maps (*.json *.vmf *.bsp);;"
    "Mapire Project (*.json);;"
    "Valve Map Files (*.vmf);;"
    "Compiled BSP Maps (*.bsp);;"
    "All files (*)"
)


@dataclass(frozen=True)
class WorkspaceOpenPlan:
    """Qt-free routing plan for opening or dropping a ``.json`` / ``.vmf`` / ``.bsp`` file."""

    path: Path
    kind: WorkspaceFileKind
    supported: bool
    requires_dirty_confirmation: bool = False
    dirty_mode_value: str | None = None
    requires_mode_switch: bool = False
    error_message: str = ""


@dataclass(frozen=True)
class WorkspaceCloseVmfPlan:
    """Qt-free lifecycle plan for closing the active non-destructive VMF overlay scene."""

    allowed: bool
    requires_dirty_confirmation: bool = False
    dirty_mode_value: str | None = None
    error_message: str = ""


def classify_workspace_file(path: str | Path) -> WorkspaceFileKind:
    """Classify a workspace file path strictly by extension (cross-platform, case-insensitive)."""

    target = Path(path)
    name_cf = target.name.casefold()
    if name_cf.endswith(".mapire.json"):
        return "sidecar_json"
    suffix = target.suffix.casefold()
    if suffix == ".json":
        return "project_json"
    if suffix == ".vmf":
        return "vmf_scene"
    if suffix == ".bsp":
        return "bsp_scene"
    return "unsupported"


def select_first_supported_workspace_file(
    paths: Sequence[str | Path],
    *,
    require_existing_file: bool = False,
) -> Path | None:
    """Return the first supported workspace file path from a drag-and-drop or CLI path sequence."""

    for raw in paths:
        if not raw:
            continue
        candidate = Path(raw)
        if classify_workspace_file(candidate) == "unsupported":
            continue
        if require_existing_file and not candidate.is_file():
            continue
        return candidate
    return None


__all__ = [
    "CompileJobStagingSnapshot",
    "CompileStagingPreflight",
    "ExportJobKind",
    "ExportJobSnapshot",
    "ObjectIdentity",
    "UNIFIED_OPEN_FILE_FILTER",
    "VmfLeakLoadSnapshot",
    "VmfSceneAuditSnapshot",
    "VmfSceneExportSnapshot",
    "VmfSceneLoadSnapshot",
    "VmfSkyboxReloadSnapshot",
    "WorkspaceCloseVmfPlan",
    "WorkspaceFileKind",
    "WorkspaceOpenPlan",
    "appearance_base_key",
    "classify_workspace_file",
    "minimap_export_key",
    "rush_timing_key",
    "select_first_supported_workspace_file",
    "starter_export_key",
    "terrain_export_key",
]
