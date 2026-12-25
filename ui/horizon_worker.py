"""Background worker for 3D skybox horizon ring & skybox tree mesh preparation.

Keeps heavy 3D-skybox surface sampling off the Qt GUI thread on interactive
desktop runs (Windows & Linux) while preserving exact ``Preview = Export`` parity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, Signal, Slot

from core import BorderStyle, ProjectState, TerrainResult, TerrainStyle
from core.terrain.skybox_ring import (
    DEFAULT_RIDGE_HEIGHT_HU,
    SkyboxRingSettings,
    build_skybox_ring_preview_patches,
)
from source.empires_starter import EmpiresStarterProfile, starter_surface
from source.preview_assets import PropInstance, resolve_ecology_key, resolve_skybox_tree_instances

from .mesh_3d import (
    ColoredMesh,
    HorizonTerrainMesh,
    _vista_openings_for_state,
    build_horizon_mesh,
    build_textured_horizon_mesh,
)


@dataclass(frozen=True)
class HorizonBuildRequest:
    """Immutable inputs required to build the 3D horizon & skybox tree meshes."""

    generation_id: int
    horizon_key: tuple[object, ...]
    state: ProjectState
    terrain: TerrainResult
    profile: EmpiresStarterProfile
    game_dir: Path | None
    include_water: bool
    cancel_event: Event | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class HorizonBuildResult:
    """Completed horizon meshes and grouped skybox tree instances."""

    request: HorizonBuildRequest
    tex_horizon: HorizonTerrainMesh
    colored_horizon: ColoredMesh
    sky_tree_instances: dict[str, list[PropInstance]]


def compute_horizon_build(request: HorizonBuildRequest) -> HorizonBuildResult | None:
    """Run the pure-Python/NumPy 3D horizon & skybox tree build (thread-safe)."""

    ev = request.cancel_event
    if ev is not None and ev.is_set():
        return None
    state = request.state
    terrain = request.terrain
    field_hf = terrain.heightfield
    profile = request.profile
    border_surface = starter_surface(state, field_hf, profile)
    if ev is not None and ev.is_set():
        return None
    is_cloud_abyss = state.terrain_settings.style is TerrainStyle.MOUNTAIN_FORTRESS
    want_skybox_trees = (
        request.game_dir is not None
        and float(profile.prop_density) > 0.0
        and resolve_ecology_key(state, profile) != "arid_mesa"
    )
    want_skybox_props = want_skybox_trees or (
        is_cloud_abyss and bool(getattr(state, "skybox_3d_enabled", True))
    )
    ring_patches = None
    if state.border_style is not BorderStyle.FORTIFIED_WALL and bool(getattr(state, "skybox_3d_enabled", True)):
        ring_cfg = SkyboxRingSettings(
            ridge_height_hu=DEFAULT_RIDGE_HEIGHT_HU * float(getattr(state, "skybox_3d_ridge_scale", 1.0)),
            inner_ring_power=int(getattr(state, "skybox_3d_inner_power", 3)),
            horizon_mode="cloud_abyss" if is_cloud_abyss else "mountain_ring",
        )
        ring_patches = build_skybox_ring_preview_patches(
            field_hf,
            seed=state.seed,
            settings=ring_cfg,
            openings=_vista_openings_for_state(state, field_hf),
            water_level_hu=terrain.water_level_hu,
            open_water_edges=terrain.open_water_edges,
            border_alpha_field=border_surface.alpha_mask,
            include_props=want_skybox_trees and not is_cloud_abyss,
        )
    if ev is not None and ev.is_set():
        return None
    tex_horizon = build_textured_horizon_mesh(
        state,
        field_hf,
        border_alpha_field=border_surface.alpha_mask,
        precomputed_ring_patches=ring_patches,
    )
    colored_horizon = build_horizon_mesh(
        state,
        field_hf,
        include_water=request.include_water,
        precomputed_ring_patches=ring_patches,
    )
    grouped_sky: dict[str, list[PropInstance]] = {}
    if want_skybox_props and tex_horizon.vertex_count > 0:
        pre_ring = ring_patches[0] if ring_patches is not None else None
        for inst in resolve_skybox_tree_instances(state, field_hf, profile=profile, precomputed_ring=pre_ring):
            grouped_sky.setdefault(inst.model_path, []).append(inst)
    if ev is not None and ev.is_set():
        return None
    return HorizonBuildResult(
        request=request,
        tex_horizon=tex_horizon,
        colored_horizon=colored_horizon,
        sky_tree_instances=grouped_sky,
    )


class HorizonBuildWorker(QObject):
    """Qt background worker computing 3D horizon meshes without blocking the GUI."""

    ready = Signal(object)
    finished = Signal()

    def __init__(self, request: HorizonBuildRequest):
        super().__init__()
        self.request = request

    @Slot()
    def run(self) -> None:
        try:
            result = compute_horizon_build(self.request)
            if result is not None:
                self.ready.emit(result)
        except Exception:
            # Non-fatal visual enhancement; keep existing horizon on unexpected errors.
            pass
        finally:
            self.finished.emit()


__all__ = [
    "HorizonBuildRequest",
    "HorizonBuildResult",
    "HorizonBuildWorker",
    "compute_horizon_build",
]
