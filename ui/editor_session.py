"""Qt-free active document session and revision-bound artifact store (Stage 6b).

``EditorSession`` owns the single active editing context—either a procedural
``.json`` project (``ProjectController`` + ``ProceduralSceneBackend``) or a
non-destructive Source VMF overlay (``SceneController`` + ``VmfOverlaySceneBackend``)—
and binds all derived export, VMF, compile, preview, and diagnostic caches to
explicit document/state/overlay revisions so stale artifacts are atomically
invalidated on every command execution, undo, redo, mode switch, or reload.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np

from core import (
    CoreError, LayoutAnalysisResult, ProjectState, RushTimingResult,
    SymmetryMode, TerrainResult, analyze_rush_timing,
)
from core.analysis import SceneAnalysisReport, analyze_scene
from core.scene import SceneBackend, SceneCapabilities, VmfOverlaySceneBackend
from source.compiler import (
    CompileProfile, CompileResult, DEFAULT_COMPILE_PROFILE, GameLaunchOptions,
    VBSPLaunchResolution, get_compile_profile_spec,
)
from source.export_and_compile_service import ArtifactCompileTarget, CompileTargetKind
from source.vmf_scene_io_service import VmfSceneExportResult

from .project_controller import ProjectController
from .scene_controller import SceneController
from .session_probe_cache import SessionSpatialProbeSync
from .tools import EditorTool
from .workspace_io_snapshots import (
    ObjectIdentity as _ObjectIdentity,
    appearance_base_key as _appearance_base_key,
    minimap_export_key as _minimap_export_key,
    rush_timing_key as _rush_timing_key,
    starter_export_key as _starter_export_key,
    terrain_export_key as _terrain_export_key,
)

if TYPE_CHECKING:
    from source.vmf.document import VMFDocument
    from source.vmf_scene import VmfPreviewPackage


class EditorMode(Enum):
    """Exclusive active editing mode inside :class:`EditorSession`."""

    PROCEDURAL = "procedural"
    VMF_OVERLAY = "vmf_overlay"


@dataclass(frozen=True)
class ArtifactState:
    """Immutable exported/compiled file paths and compile outcomes for the active session."""

    project_path: Path | None = None
    minimap_path: Path | None = None
    terrain_vmf_path: Path | None = None
    compile_input_vmf_path: Path | None = None
    bsp_path: Path | None = None
    compile_result: CompileResult | None = None
    launch_resolution: VBSPLaunchResolution | None = None
    starter_vmf_path: Path | None = None
    starter_compile_input_vmf_path: Path | None = None
    starter_bsp_path: Path | None = None
    deployed_bsp_path: Path | None = None
    deployed_minimap_path: Path | None = None
    starter_compile_result: CompileResult | None = None
    compile_target: str | None = None
    compile_profile_label: str | None = None
    deployed_map_cfg_path: Path | None = None
    vis_summary_text: str | None = None
    cubemap_status_text: str | None = None

    def with_project_path(self, path: Path | None) -> "ArtifactState":
        return replace(self, project_path=path)


@dataclass(frozen=True)
class SessionAppearanceCache:
    """Qt-free 2D/3D terrain appearance RGB buffers bound to a specific ``TerrainResult``."""

    rgb_2d: np.ndarray | None = None
    rgb_3d: np.ndarray | None = None
    terrain_ref: TerrainResult | None = None
    prop_key: tuple[object, ...] | None = None
    longest_side_px: int = 0
    props_shown: bool | None = None


@dataclass(frozen=True)
class ActiveCompileState:
    """Immutable tracking state for an active or last-completed BSP compile."""

    running: bool = False
    run_id: int = 0
    target_kind: CompileTargetKind = "terrain"
    artifact_target: ArtifactCompileTarget = "terrain"
    staged_in_temp: bool = False
    last_error_details: str = ""


SessionListener = Callable[["EditorSession"], None]


class EditorSession:
    """Single source of truth for active editor mode, controllers, and revision-bound session caches."""

    def __init__(
        self,
        project_controller: ProjectController,
        scene_controller: SceneController | None = None,
        *,
        game_dir: Path | None = None,
        project_dir: Path | None = None,
        compile_profile: CompileProfile = DEFAULT_COMPILE_PROFILE,
        launch_options: GameLaunchOptions | None = None,
        host_platform: str | None = None,
        configured_launcher: tuple[str, ...] | None = None,
        wine_executable: Path | str | None = None,
    ) -> None:
        self._project_controller = project_controller
        self._scene_controller = (
            scene_controller if scene_controller is not None else SceneController(project_controller)
        )
        self._game_dir: Path | None = Path(game_dir) if game_dir is not None else None
        self._project_dir: Path | None = Path(project_dir) if project_dir is not None else None
        self._compile_profile: CompileProfile = compile_profile
        self._launch_options: GameLaunchOptions = launch_options if launch_options is not None else GameLaunchOptions()
        self._host_platform = host_platform
        self._configured_launcher = configured_launcher
        self._wine_executable = wine_executable

        self._session_revision: int = 0
        self._artifacts = ArtifactState(project_path=self._project_controller.project_path)
        self._terrain_vmf_cache: tuple[tuple[object, ...], VMFDocument] | None = None
        self._starter_vmf_cache: tuple[tuple[object, ...], VMFDocument] | None = None
        self._minimap_artifact_key: tuple[object, ...] | None = None
        self._terrain_artifact_key: tuple[object, ...] | None = None
        self._starter_artifact_key: tuple[object, ...] | None = None
        self._vmf_preview_cache: tuple[tuple[int, str | None], VmfPreviewPackage | None, str | None, int] | None = None
        self._vmf_export_cache: tuple[tuple[int, int, int], VmfSceneExportResult] | None = None

        self._appearance_cache = SessionAppearanceCache()
        self._appearance_key: tuple[object, ...] | None = None
        self._rush_cache: tuple[tuple[object, ...], tuple[object, object], RushTimingResult | None] | None = None
        self._vis_status_cache: tuple[tuple[object, ...], str] | None = None
        self._scene_analysis_cache: tuple[tuple[object, ...], SceneAnalysisReport | None] | None = None

        self._pending_map_config_text: str | None = None
        self._compile_state = ActiveCompileState()
        self._last_synced_symmetry_key: tuple[int, SymmetryMode] = (
            self._project_controller.document_revision,
            self._project_controller.state.symmetry_mode,
        )
        self._last_synced_viewport_3d_key: tuple[object, ...] | None = None

        self._last_doc_rev = self._project_controller.document_revision
        self._last_gen_rev = self._project_controller.generation_revision
        self._last_terrain_id = id(self._project_controller.terrain_result) if self._project_controller.terrain_result is not None else None
        self._last_terrain_export_key = self._current_terrain_export_key()
        self._last_starter_export_key = self._current_starter_export_key()
        self._last_minimap_export_key = self._current_minimap_export_key()
        self._last_appearance_base_key = self._current_appearance_base_key()
        self._last_vmf_token = self._current_vmf_revision_token()

        self._listeners: list[SessionListener] = []
        self._probe_cache_sync = SessionSpatialProbeSync(self)
        self._project_controller.subscribe(self._on_project_changed)
        self._scene_controller.subscribe(self._on_scene_changed)

    def dispose(self) -> None:
        """Detach listeners from underlying controllers."""
        self._probe_cache_sync.invalidate_all("session_disposed")
        self._project_controller.unsubscribe(self._on_project_changed)
        self._scene_controller.unsubscribe(self._on_scene_changed)
        self._listeners.clear()

    def subscribe(self, listener: SessionListener) -> None:
        if listener not in self._listeners:
            self._listeners.append(listener)

    def unsubscribe(self, listener: SessionListener) -> None:
        if listener in self._listeners:
            self._listeners.remove(listener)

    def _notify(self) -> None:
        for listener in tuple(self._listeners):
            listener(self)

    def _bump_revision(self) -> None:
        self._session_revision += 1

    # ------------------------------------------------------------------ Mode, Backend & Unified Properties

    @property
    def project_controller(self) -> ProjectController:
        return self._project_controller

    @property
    def scene_controller(self) -> SceneController:
        return self._scene_controller

    @property
    def mode(self) -> EditorMode:
        return EditorMode.VMF_OVERLAY if self._scene_controller.is_external_scene_active else EditorMode.PROCEDURAL

    @property
    def is_procedural_mode(self) -> bool:
        return self.mode is EditorMode.PROCEDURAL

    @property
    def is_vmf_overlay_mode(self) -> bool:
        return self.mode is EditorMode.VMF_OVERLAY

    @property
    def capabilities(self) -> SceneCapabilities:
        return self._scene_controller.capabilities

    def active_backend(self) -> SceneBackend | None:
        """Return the active ``SceneBackend`` (``VmfOverlaySceneBackend`` or ``ProceduralSceneBackend``)."""
        return self._scene_controller.active_backend()

    @property
    def session_revision(self) -> int:
        return self._session_revision

    @property
    def scene_revision(self) -> int:
        """Monotonic integer scene revision for the active VMF overlay or procedural project."""
        return self._scene_controller.scene_revision

    @property
    def last_saved_revision(self) -> int | None:
        """Scene revision of the latest persisted overlay/project save, or ``None``."""
        if self.is_vmf_overlay_mode:
            return self._scene_controller.last_saved_revision
        return self._project_controller.last_saved_revision

    @property
    def overlay_path(self) -> Path | None:
        """Active ``.mapire.json`` sidecar path (VMF mode) or ``.json`` project path (procedural)."""
        return self.active_save_target_path

    @property
    def spatial_probe_cache(self):
        """3D Dirty-Box spatial probe cache synchronized with session mutations and Undo/Redo."""
        return self._probe_cache_sync.prepare()

    @property
    def active_revision_token(self) -> tuple[object, ...]:
        """Exact revision tuple identifying the active mode and document/timeline snapshot."""
        vmf_be = self._scene_controller.vmf_backend
        if vmf_be is not None:
            return (
                EditorMode.VMF_OVERLAY,
                id(vmf_be),
                vmf_be.objects.overlay_revision,
                vmf_be.surface.terrain_revision,
            )
        terrain = self._project_controller.terrain_result
        return (
            EditorMode.PROCEDURAL,
            self._project_controller.document_revision,
            self._project_controller.state_revision,
            self._project_controller.generation_revision,
            id(terrain) if terrain is not None else None,
        )

    @property
    def project_path(self) -> Path | None:
        return self._project_controller.project_path

    @property
    def vmf_source_path(self) -> Path | None:
        be = self._scene_controller.vmf_backend
        return Path(be.base_data.source_vmf_path) if be is not None else None

    @property
    def vmf_sidecar_path(self) -> Path | None:
        return self._scene_controller.sidecar_path

    @property
    def active_document_path(self) -> Path | None:
        return self.vmf_source_path if self.is_vmf_overlay_mode else self.project_path

    @property
    def active_save_target_path(self) -> Path | None:
        return self.vmf_sidecar_path if self.is_vmf_overlay_mode else self.project_path

    @property
    def is_procedural_dirty(self) -> bool:
        if self._project_controller.dirty:
            return True
        if self._pending_map_config_text is None:
            return False
        normalized = self._pending_map_config_text.replace("\r\n", "\n").replace("\r", "\n")
        return normalized != self._project_controller.state.map_config_text

    @property
    def is_vmf_overlay_dirty(self) -> bool:
        return self._scene_controller.is_overlay_dirty

    @property
    def is_dirty(self) -> bool:
        """Dirty flag for the currently active mode."""
        return self.is_vmf_overlay_dirty if self.is_vmf_overlay_mode else self.is_procedural_dirty

    @property
    def has_any_unsaved_changes(self) -> bool:
        """Whether either the procedural project or an active VMF overlay has unsaved edits."""
        return self.is_procedural_dirty or self.is_vmf_overlay_dirty

    @property
    def can_undo(self) -> bool:
        return self._scene_controller.can_undo_overlay if self.is_vmf_overlay_mode else self._project_controller.can_undo

    @property
    def can_redo(self) -> bool:
        return self._scene_controller.can_redo_overlay if self.is_vmf_overlay_mode else self._project_controller.can_redo

    # ------------------------------------------------------------------ Environment & Preferences

    @property
    def game_dir(self) -> Path | None:
        return self._game_dir

    def set_game_dir(self, path: Path | None) -> None:
        normalized = Path(path) if path is not None else None
        if normalized == self._game_dir:
            return
        self._game_dir = normalized
        self._vmf_preview_cache = None
        self._last_synced_viewport_3d_key = None
        self.clear_appearance_cache()
        self._bump_revision()
        self._notify()

    @property
    def project_dir(self) -> Path | None:
        if self._project_controller.project_path is not None:
            parent = self._project_controller.project_path.parent
            if parent.is_dir():
                return parent
        return self._project_dir

    def remember_project_dir(self, file_or_dir: Path) -> Path:
        p = Path(file_or_dir)
        folder = p if p.is_dir() else p.parent
        self._project_dir = folder
        return folder

    @property
    def compile_profile(self) -> CompileProfile:
        return self._compile_profile

    def set_compile_profile(self, profile: CompileProfile) -> None:
        if profile == self._compile_profile:
            return
        prev_vis = bool(get_compile_profile_spec(self._compile_profile).enable_vis_optimization)
        next_vis = bool(get_compile_profile_spec(profile).enable_vis_optimization)
        self._compile_profile = profile
        if prev_vis != next_vis:
            self._invalidate_starter_artifacts()
            self._last_starter_export_key = self._current_starter_export_key()
        self._bump_revision()
        self._notify()

    @property
    def launch_options(self) -> GameLaunchOptions:
        return self._launch_options

    def set_launch_options(self, options: GameLaunchOptions) -> None:
        if options == self._launch_options:
            return
        self._launch_options = options
        self._bump_revision()
        self._notify()

    @property
    def host_platform(self) -> str | None:
        return self._host_platform

    @property
    def configured_launcher(self) -> tuple[str, ...] | None:
        return self._configured_launcher

    @property
    def wine_executable(self) -> Path | str | None:
        return self._wine_executable

    @property
    def pending_map_config_text(self) -> str | None:
        return self._pending_map_config_text

    def set_pending_map_config_text(self, text: str | None) -> None:
        was_dirty = self.is_procedural_dirty
        self._pending_map_config_text = text
        if self.is_procedural_dirty != was_dirty:
            self._bump_revision()
            self._notify()

    @property
    def compile_state(self) -> ActiveCompileState:
        return self._compile_state

    def set_compile_state(self, state: ActiveCompileState) -> None:
        self._compile_state = state

    @property
    def last_synced_symmetry_key(self) -> tuple[int, SymmetryMode]:
        return self._last_synced_symmetry_key

    def mark_symmetry_synced(self) -> tuple[int, SymmetryMode]:
        self._last_synced_symmetry_key = (
            self._project_controller.document_revision,
            self._project_controller.state.symmetry_mode,
        )
        return self._last_synced_symmetry_key

    def current_viewport_3d_scene_key(self) -> tuple[object, ...]:
        """Return an identity-safe revision key describing the active 3D scene inputs."""
        vmf_be = self._scene_controller.vmf_backend
        game_key = str(self._game_dir) if self._game_dir is not None else None
        if vmf_be is not None:
            return ("vmf", _ObjectIdentity(vmf_be), game_key)
        st = self._project_controller.state
        ts = st.terrain_settings
        terrain = self._project_controller.terrain_result
        return (
            "procedural", game_key, None if terrain is None else _ObjectIdentity(terrain),
            st.border_style, st.skybox, st.skybox_3d_enabled, st.skybox_3d_ridge_scale,
            st.skybox_3d_inner_power, st.export_disp_power, st.export_tile_width_hu,
            st.export_brush_depth_hu, st.textures, st.be_base, st.nf_base, st.resources,
            st.build_plots, st.manual_props, st.generated_prop_overrides,
            st.starter_building_overrides,
            st.prop_category_models, st.allowed_spawn_models, st.prop_catalog_version, st.prop_zones, st.foliage_erase_strokes,
            st.map_zones, st.structures, st.mprefab_definitions, st.mprefab_instances,
            st.junctions, st.routes, ts.cover_density, ts.tree_amount,
            ts.bush_amount, ts.rock_amount, ts.field_tree_amount, ts.sculpt_strokes,
            ts.walkability_mode, ts.walkability_overrides, ts.walkability_brush_strokes,
        )

    @property
    def last_synced_viewport_3d_key(self) -> tuple[object, ...] | None:
        return self._last_synced_viewport_3d_key

    @property
    def is_viewport_3d_synced(self) -> bool:
        return (
            self._last_synced_viewport_3d_key is not None
            and self._last_synced_viewport_3d_key == self.current_viewport_3d_scene_key()
        )

    def mark_viewport_3d_synced(self) -> tuple[object, ...]:
        key = self.current_viewport_3d_scene_key()
        self._last_synced_viewport_3d_key = key
        return key

    def invalidate_viewport_3d_sync(self) -> None:
        self._last_synced_viewport_3d_key = None

    # ------------------------------------------------------------------ Revision Keys & Guards

    def current_terrain_export_key(self) -> tuple[object, ...] | None:
        return self._current_terrain_export_key()

    def current_starter_export_key(self) -> tuple[object, ...] | None:
        return self._current_starter_export_key()

    def current_minimap_export_key(self) -> tuple[object, ...] | None:
        return self._current_minimap_export_key()

    def current_rush_timing_key(self) -> tuple[object, ...]:
        state = self._project_controller.state
        return _rush_timing_key(self._project_controller.document_revision, state, state.terrain_result)

    def _current_terrain_export_key(self) -> tuple[object, ...] | None:
        if self._project_controller.terrain_generation_pending:
            return None
        return _terrain_export_key(
            self._project_controller.document_revision,
            self._project_controller.generation_revision,
            self._project_controller.state,
            self._project_controller.terrain_result,
        )

    def _current_starter_export_key(self) -> tuple[object, ...] | None:
        if self._project_controller.terrain_generation_pending:
            return None
        return _starter_export_key(
            self._project_controller.document_revision,
            self._project_controller.generation_revision,
            self._project_controller.state,
            self._project_controller.terrain_result,
            enable_vis_optimization=bool(
                get_compile_profile_spec(self._compile_profile).enable_vis_optimization
            ),
        )

    def _current_minimap_export_key(self) -> tuple[object, ...] | None:
        if self._project_controller.terrain_generation_pending:
            return None
        return _minimap_export_key(
            self._project_controller.document_revision,
            self._project_controller.generation_revision,
            self._project_controller.state,
            self._project_controller.terrain_result,
        )

    def _current_appearance_base_key(self) -> tuple[object, ...] | None:
        if self._project_controller.terrain_generation_pending:
            return None
        return _appearance_base_key(
            self._project_controller.state,
            self._project_controller.terrain_result,
            self._game_dir,
        )

    def _current_vmf_revision_token(self) -> tuple[int, int, int] | None:
        be = self._scene_controller.vmf_backend
        if be is None:
            return None
        return (id(be), be.objects.overlay_revision, be.surface.terrain_revision)

    # ------------------------------------------------------------------ Revision-Bound Artifacts & Caches

    @property
    def artifacts(self) -> ArtifactState:
        if self._project_controller.terrain_generation_pending and not self._compile_state.running:
            return ArtifactState(project_path=self._project_controller.project_path)
        return self._artifacts.with_project_path(self._project_controller.project_path)

    @property
    def display_artifacts(self) -> ArtifactState:
        """Return retained artifact paths for UI presentation (paired with ``terrain_stale`` badges)."""
        return self._artifacts.with_project_path(self._project_controller.project_path)

    def update_artifacts(self, artifacts: ArtifactState) -> ArtifactState:
        self._artifacts = artifacts.with_project_path(self._project_controller.project_path)
        return self._artifacts

    @property
    def terrain_vmf_document(self) -> VMFDocument | None:
        if self._terrain_vmf_cache is None:
            return None
        cur_key = self._current_terrain_export_key()
        if cur_key is None:
            return None
        if self._terrain_vmf_cache[0] != cur_key:
            self._terrain_vmf_cache = None
            return None
        return self._terrain_vmf_cache[1]

    def bind_terrain_vmf_export(
        self, document: VMFDocument, output_path: Path, *, vis_status_text: str | None = None
    ) -> ArtifactState:
        key = self._current_terrain_export_key()
        if key is None:
            raise ValueError("Cannot bind terrain VMF export without fresh generated terrain.")
        self._terrain_vmf_cache = (key, document)
        self._terrain_artifact_key = key
        self._artifacts = replace(
            self._artifacts, project_path=self._project_controller.project_path,
            terrain_vmf_path=Path(output_path), compile_input_vmf_path=None,
            bsp_path=None, compile_result=None, launch_resolution=None, vis_summary_text=vis_status_text,
            compile_target=None if self._artifacts.compile_target == "terrain" else self._artifacts.compile_target,
        )
        self._bump_revision()
        return self._artifacts

    @property
    def starter_vmf_document(self) -> VMFDocument | None:
        if self._starter_vmf_cache is None:
            return None
        cur_key = self._current_starter_export_key()
        if cur_key is None:
            return None
        if self._starter_vmf_cache[0] != cur_key:
            self._starter_vmf_cache = None
            return None
        return self._starter_vmf_cache[1]

    def bind_starter_vmf_export(
        self,
        document: VMFDocument,
        output_path: Path,
        *,
        deployed_minimap_path: Path | None = None,
        deployed_map_cfg_path: Path | None = None,
        vis_status_text: str | None = None,
        cubemap_status_text: str | None = None,
    ) -> ArtifactState:
        key = self._current_starter_export_key()
        if key is None:
            raise ValueError("Cannot bind starter VMF export without fresh generated terrain.")
        self._starter_vmf_cache = (key, document)
        self._starter_artifact_key = key
        self._artifacts = replace(
            self._artifacts, project_path=self._project_controller.project_path,
            starter_vmf_path=Path(output_path), starter_compile_input_vmf_path=None,
            starter_bsp_path=None, deployed_bsp_path=None,
            deployed_minimap_path=deployed_minimap_path, deployed_map_cfg_path=deployed_map_cfg_path,
            vis_summary_text=vis_status_text, cubemap_status_text=cubemap_status_text,
            starter_compile_result=None, compile_target=None,
        )
        self._bump_revision()
        return self._artifacts

    def bind_minimap_export(self, output_path: Path) -> ArtifactState:
        key = self._current_minimap_export_key()
        if key is None:
            raise ValueError("Cannot bind minimap export without fresh generated terrain.")
        self._minimap_artifact_key = key
        self._artifacts = replace(
            self._artifacts,
            project_path=self._project_controller.project_path,
            minimap_path=Path(output_path),
        )
        self._bump_revision()
        return self._artifacts

    def _valid_vmf_preview_entry(self):
        be = self._scene_controller.vmf_backend
        if be is None or self._vmf_preview_cache is None:
            return None
        expected_key = (id(be), str(self._game_dir) if self._game_dir is not None else None)
        if self._vmf_preview_cache[0] != expected_key:
            self._vmf_preview_cache = None
            return None
        return self._vmf_preview_cache

    @property
    def vmf_preview_package(self) -> VmfPreviewPackage | None:
        entry = self._valid_vmf_preview_entry()
        return entry[1] if entry is not None else None

    @property
    def vmf_preview_error(self) -> str | None:
        entry = self._valid_vmf_preview_entry()
        return entry[2] if entry is not None else None

    @property
    def is_vmf_preview_overlay_current(self) -> bool:
        """Return True when the cached preview package reflects the current VMF ``overlay_revision``."""
        be = self._scene_controller.vmf_backend
        entry = self._valid_vmf_preview_entry()
        return bool(be is not None and entry is not None and entry[1] is not None and entry[3] == be.objects.overlay_revision)

    def bind_vmf_preview(
        self, backend: VmfOverlaySceneBackend, preview_package: VmfPreviewPackage | None, preview_error: str | None = None
    ) -> None:
        key = (id(backend), str(self._game_dir) if self._game_dir is not None else None)
        self._vmf_preview_cache = (key, preview_package, preview_error, backend.objects.overlay_revision)
        self._bump_revision()

    @property
    def vmf_export_result(self) -> VmfSceneExportResult | None:
        token = self._current_vmf_revision_token()
        if token is None or self._vmf_export_cache is None:
            return None
        if self._vmf_export_cache[0] != token:
            self._vmf_export_cache = None
            return None
        return self._vmf_export_cache[1]

    def bind_vmf_export_result(self, result: VmfSceneExportResult) -> None:
        token = self._current_vmf_revision_token()
        if token is None:
            raise ValueError("Cannot bind VMF export result when no VMF scene is open.")
        self._vmf_export_cache = (token, result)
        self._bump_revision()

    @property
    def appearance_cache(self) -> SessionAppearanceCache:
        cur_key = self._current_appearance_base_key()
        if cur_key is None or self._appearance_key != cur_key:
            return SessionAppearanceCache()
        return self._appearance_cache

    def bind_appearance_cache(
        self, *, rgb_2d: np.ndarray | None, rgb_3d: np.ndarray | None, terrain: TerrainResult,
        prop_key: tuple[object, ...] | None = None, longest_side_px: int = 0, props_shown: bool | None = None,
    ) -> SessionAppearanceCache:
        self._appearance_key = _appearance_base_key(self._project_controller.state, terrain, self._game_dir)
        self._appearance_cache = SessionAppearanceCache(
            rgb_2d, rgb_3d, terrain, prop_key, int(longest_side_px), props_shown
        )
        return self._appearance_cache

    def clear_appearance_cache(self) -> None:
        self._appearance_key = None
        self._appearance_cache = SessionAppearanceCache()

    def cached_appearance_rgb_for(self, terrain: TerrainResult | None) -> np.ndarray | None:
        cache = self.appearance_cache
        if terrain is not None and cache.terrain_ref is terrain and cache.rgb_2d is not None:
            return cache.rgb_2d
        return None

    def cached_rush_timing(self) -> tuple[bool, RushTimingResult | None]:
        """Return ``(hit, report)`` without computing when the current rush-timing key is cached."""
        if self.is_vmf_overlay_mode:
            return True, None
        key = self.current_rush_timing_key()
        if self._rush_cache is not None and self._rush_cache[0] == key:
            return True, self._rush_cache[2]
        return False, None

    def bind_rush_timing(
        self,
        key: tuple[object, ...],
        state: ProjectState,
        terrain: TerrainResult | None,
        report: RushTimingResult | None,
    ) -> None:
        self._rush_cache = (key, (state, terrain), report)

    def rush_timing(self) -> RushTimingResult | None:
        """Return revision-cached rush-timing analysis for the procedural project."""
        hit, cached = self.cached_rush_timing()
        if hit:
            return cached
        state = self._project_controller.state
        terrain = state.terrain_result
        key = self.current_rush_timing_key()
        try:
            report = analyze_rush_timing(state, terrain=terrain)
        except (CoreError, ValueError):
            report = None
        self._rush_cache = (key, (state, terrain), report)
        return report

    def vis_status_text(
        self,
        summarize_fn: Callable[[ProjectState, TerrainResult | None], str],
    ) -> str:
        """Return revision-cached VIS blocker coverage summary for the procedural project."""
        terrain = self._project_controller.terrain_result
        if terrain is None:
            self._vis_status_cache = None
            return summarize_fn(self._project_controller.state, None)
        state = self._project_controller.state
        key = (
            id(terrain),
            state.export_disp_power,
            float(state.export_tile_width_hu),
            float(state.export_brush_depth_hu),
            float(state.export_z_offset_hu),
            bool(state.enable_terrain_vis_blockers),
        )
        if self._vis_status_cache is not None and self._vis_status_cache[0] == key:
            return self._vis_status_cache[1]
        text = summarize_fn(state, terrain)
        self._vis_status_cache = (key, text)
        return text

    def scene_analysis(self) -> SceneAnalysisReport | None:
        """Compute or return revision-cached unified ``SceneAnalysisReport`` across active ``SceneBackend``."""
        backend = self.active_backend()
        if backend is None:
            self._scene_analysis_cache = None
            return None
        token = self.active_revision_token
        if self._scene_analysis_cache is not None and self._scene_analysis_cache[0] == token:
            return self._scene_analysis_cache[1]
        report = analyze_scene(backend)
        self._scene_analysis_cache = (token, report)
        return report

    # ------------------------------------------------------------------ UI-Agnostic Presentation Queries

    def window_title(self, product_name: str = "Mapire") -> str:
        if self.is_vmf_overlay_mode and self._scene_controller.vmf_backend is not None:
            vmf_name = self._scene_controller.vmf_backend.scene_name
            dirty_mark = " *" if self.is_vmf_overlay_dirty else ""
            return f"{product_name} — [VMF Overlay] {vmf_name}.vmf{dirty_mark}"
        path_name = self.project_path.name if self.project_path is not None else "untitled"
        dirty_mark = " *" if self.is_procedural_dirty else ""
        return f"{product_name} — {path_name}{dirty_mark}"

    def allowed_editor_tools(self) -> frozenset[EditorTool] | None:
        """Declarative capability-driven set of enabled editor tools (`None` = all procedural tools)."""
        caps = self.capabilities
        if caps.supports_procedural_generation:
            return None
        base_tools = {EditorTool.SELECT, EditorTool.MEASURE, EditorTool.BUILDING_VISUALIZER, EditorTool.ARTILLERY_RANGE}
        entity_tools = base_tools | {
            EditorTool.BE_BASE, EditorTool.NF_BASE, EditorTool.RESOURCE,
            EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE, EditorTool.PROP, EditorTool.WALKABILITY_ZONE,
        }
        if caps.supports_displacement_deltas:
            vmf_be = self._scene_controller.vmf_backend
            has_disps = vmf_be is None or vmf_be.displacement_engine.has_displacements
            disp_tools = {EditorTool.BUILD_PLOT, EditorTool.SCULPT}
            if has_disps:
                disp_tools.add(EditorTool.TEXTURE_PAINT)
            if caps.supports_brush_groups:
                disp_tools.add(EditorTool.STRUCTURE)
                disp_tools.add(EditorTool.BRUSH_BLOCKOUT)
            return frozenset(entity_tools | disp_tools)
        if caps.supports_entity_kv_edit:
            if caps.supports_brush_groups:
                entity_tools.add(EditorTool.STRUCTURE)
                entity_tools.add(EditorTool.BRUSH_BLOCKOUT)
            return frozenset(entity_tools)
        return frozenset(base_tools)

    # ------------------------------------------------------------------ Atomic Invalidation

    def invalidate_all_artifacts(self, *, keep_launch_resolution: bool = False) -> None:
        """Atomically clear all procedural and VMF export/compile/preview caches."""
        resolution = self._artifacts.launch_resolution if keep_launch_resolution else None
        self._terrain_vmf_cache = None
        self._starter_vmf_cache = None
        self._terrain_artifact_key = None
        self._starter_artifact_key = None
        self._minimap_artifact_key = None
        self._vmf_preview_cache = None
        self._vmf_export_cache = None
        self.clear_appearance_cache()
        self._rush_cache = None
        self._vis_status_cache = None
        self._scene_analysis_cache = None
        self._last_synced_viewport_3d_key = None
        self._scene_controller.invalidate_procedural_backend()
        self._artifacts = ArtifactState(
            project_path=self._project_controller.project_path,
            launch_resolution=resolution,
        )
        self._bump_revision()

    def _invalidate_terrain_artifacts(self) -> None:
        self._terrain_vmf_cache = None
        self._terrain_artifact_key = None
        self._vis_status_cache = None
        if not self._compile_state.running:
            self._artifacts = replace(
                self._artifacts, terrain_vmf_path=None, compile_input_vmf_path=None,
                bsp_path=None, compile_result=None, vis_summary_text=None,
                compile_target=None if self._artifacts.compile_target == "terrain" else self._artifacts.compile_target,
            )

    def _invalidate_starter_artifacts(self) -> None:
        self._starter_vmf_cache = None
        self._starter_artifact_key = None
        if not self._compile_state.running:
            self._artifacts = replace(
                self._artifacts, starter_vmf_path=None, starter_compile_input_vmf_path=None,
                starter_bsp_path=None, deployed_bsp_path=None, deployed_minimap_path=None,
                deployed_map_cfg_path=None, cubemap_status_text=None, starter_compile_result=None,
                compile_target=None if self._artifacts.compile_target == "starter" else self._artifacts.compile_target,
            )

    def _invalidate_minimap_artifact(self) -> None:
        self._minimap_artifact_key = None
        if not self._compile_state.running:
            self._artifacts = replace(self._artifacts, minimap_path=None)

    def _on_project_changed(self, state: ProjectState, analysis: LayoutAnalysisResult) -> None:
        del state, analysis
        doc_rev = self._project_controller.document_revision
        gen_rev = self._project_controller.generation_revision
        terrain = self._project_controller.terrain_result
        terrain_id = id(terrain) if terrain is not None else None
        pending = self._project_controller.terrain_generation_pending

        cur_terrain_key = self._current_terrain_export_key()
        cur_starter_key = self._current_starter_export_key()
        cur_minimap_key = self._current_minimap_export_key()
        cur_appearance_key = self._current_appearance_base_key()

        self._scene_controller.invalidate_procedural_backend()
        if self._rush_cache is not None and self._rush_cache[0] != self.current_rush_timing_key():
            self._rush_cache = None
        self._scene_analysis_cache = None

        if (
            doc_rev != self._last_doc_rev
            or terrain_id != self._last_terrain_id
            or terrain is None
        ):
            self._terrain_vmf_cache = None
            self._starter_vmf_cache = None
            self._terrain_artifact_key = None
            self._starter_artifact_key = None
            self._minimap_artifact_key = None
            self.clear_appearance_cache()
            self._vis_status_cache = None
            if doc_rev != self._last_doc_rev:
                self._pending_map_config_text = None
            if not self._compile_state.running:
                self._artifacts = ArtifactState(project_path=self._project_controller.project_path)
        elif pending:
            self.clear_appearance_cache()
            self._vis_status_cache = None
            self._artifacts = self._artifacts.with_project_path(self._project_controller.project_path)
        else:
            if cur_appearance_key != self._last_appearance_base_key:
                self.clear_appearance_cache()
            terrain_stale_key = (
                cur_terrain_key != self._terrain_artifact_key
                if self._terrain_artifact_key is not None
                else cur_terrain_key != self._last_terrain_export_key
            )
            if terrain_stale_key:
                self._invalidate_terrain_artifacts()
            starter_stale_key = (
                cur_starter_key != self._starter_artifact_key
                if self._starter_artifact_key is not None
                else cur_starter_key != self._last_starter_export_key
            )
            if starter_stale_key:
                self._invalidate_starter_artifacts()
            minimap_stale_key = (
                cur_minimap_key != self._minimap_artifact_key
                if self._minimap_artifact_key is not None
                else cur_minimap_key != self._last_minimap_export_key
            )
            if minimap_stale_key:
                self._invalidate_minimap_artifact()
            self._artifacts = self._artifacts.with_project_path(self._project_controller.project_path)

        self._last_doc_rev = doc_rev
        self._last_gen_rev = gen_rev
        self._last_terrain_id = terrain_id
        self._last_terrain_export_key = cur_terrain_key
        self._last_starter_export_key = cur_starter_key
        self._last_minimap_export_key = cur_minimap_key
        self._last_appearance_base_key = cur_appearance_key
        self._bump_revision()
        self._notify()

    def _on_scene_changed(self, vmf_backend: VmfOverlaySceneBackend | None) -> None:
        cur_vmf_token = self._current_vmf_revision_token()
        prev_vmf_token = self._last_vmf_token
        self._scene_analysis_cache = None

        if vmf_backend is None:
            # Exited VMF overlay mode back to procedural mode
            self._vmf_preview_cache = None
            self._vmf_export_cache = None
            self._last_synced_viewport_3d_key = None
            if not self._compile_state.running and self._artifacts.compile_target == "starter" and self._starter_artifact_key is None:
                self._artifacts = ArtifactState(project_path=self._project_controller.project_path)
        else:
            if prev_vmf_token is None or prev_vmf_token[0] != cur_vmf_token[0]:  # type: ignore[index]
                # Entered VMF mode or loaded a different VMF scene: clear procedural & prior VMF artifacts
                self._terrain_vmf_cache = None
                self._starter_vmf_cache = None
                self._terrain_artifact_key = None
                self._starter_artifact_key = None
                self._minimap_artifact_key = None
                self._vmf_preview_cache = None
                self._vmf_export_cache = None
                self._last_synced_viewport_3d_key = None
                self.clear_appearance_cache()
                self._rush_cache = None
                if not self._compile_state.running:
                    self._artifacts = ArtifactState(project_path=self._project_controller.project_path)
            elif cur_vmf_token != prev_vmf_token:
                # Overlay edit, Undo, Redo, Reset, or Sidecar load inside the active VMF scene
                self._vmf_export_cache = None
                if not self._compile_state.running:
                    self._artifacts = replace(
                        self._artifacts,
                        starter_compile_input_vmf_path=None,
                        starter_bsp_path=None,
                        deployed_bsp_path=None,
                        starter_compile_result=None,
                        compile_target=None,
                    )

        self._last_vmf_token = cur_vmf_token
        self._bump_revision()
        self._notify()


__all__ = [
    "ActiveCompileState",
    "ArtifactState",
    "EditorMode",
    "EditorSession",
    "SessionAppearanceCache",
    "SessionListener",
]
