"""Background worker for the one-snapshot terrain workflow."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event

from PySide6.QtCore import QObject, Signal, Slot

from core import (
    CoreError,
    GridSampling,
    MinimapResult,
    MinimapSettings,
    ProjectState,
    RushTimingResult,
    TerrainAnalysisResult,
    TerrainResult,
    analyze_rush_timing,
    analyze_terrain,
    generate_terrain,
    render_minimap,
)
from core.analysis.sightlines import SightlineResult, analyze_sightlines
from core.props import PropPlacement, PropSettings, propose_props
from source.skybox_assets import gui_starter_profile


@dataclass(frozen=True)
class TerrainWorkflowRequest:
    """Immutable project/configuration snapshot accepted by one request."""

    state: ProjectState
    # ``None``: route-resolving raster from the state (D-101), the same
    # default the headless generator and the export use.
    sampling: GridSampling | None = None
    generation_id: int = 0
    generation_revision: int | None = None
    cancel_event: Event | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class TerrainStageAResult:
    """Stage A result: generated terrain ready to commit and display immediately."""

    request: TerrainWorkflowRequest
    terrain: TerrainResult


@dataclass(frozen=True)
class TerrainPropsReadyResult:
    """Early Stage B milestone: procedural props ready before slow sightlines."""

    request: TerrainWorkflowRequest
    terrain: TerrainResult
    base_props: tuple[PropPlacement, ...]


@dataclass(frozen=True)
class TerrainWorkflowResult:
    """Exact result set produced from one request and one HeightField."""

    request: TerrainWorkflowRequest
    terrain: TerrainResult
    analysis: TerrainAnalysisResult
    minimap: MinimapResult
    sightlines: SightlineResult | None = None
    base_props: tuple[PropPlacement, ...] | None = None
    rush_timing: RushTimingResult | None = None


@dataclass(frozen=True)
class TerrainWorkflowFailure:
    request: TerrainWorkflowRequest
    message: str


class TerrainWorkflowWorker(QObject):
    """Staged terrain worker: Stage A emits terrain; Stage B emits props early, then full views."""

    progress = Signal(int, str)
    terrain_ready = Signal(object)
    props_ready = Signal(object)
    succeeded = Signal(object)
    failed = Signal(object)
    finished = Signal()

    def __init__(self, request: TerrainWorkflowRequest):
        super().__init__()
        self._request = request

    @property
    def request(self) -> TerrainWorkflowRequest:
        return self._request

    def _is_cancelled(self) -> bool:
        event = self._request.cancel_event
        return event is not None and event.is_set()

    @staticmethod
    def _message(error: BaseException) -> str:
        return str(error).strip() or error.__class__.__name__

    @Slot()
    def run(self) -> None:
        try:
            try:
                if self._is_cancelled():
                    return
                # Stage A: generate heightfield & walkability and publish immediately.
                self.progress.emit(10, "Shaping terrain…")
                terrain = generate_terrain(self._request.state, sampling=self._request.sampling)
                if self._is_cancelled():
                    return
                self.terrain_ready.emit(TerrainStageAResult(self._request, terrain))

                # Stage B1: fast terrain analysis (~12 ms) then procedural props (~78 ms) so
                # appearance renders once with all props before slow sightlines (~250 ms).
                if self._is_cancelled():
                    return
                self.progress.emit(58, "Analyzing terrain…")
                analysis = analyze_terrain(
                    self._request.state,
                    terrain,
                    settings=self._request.state.terrain_analysis_settings,
                )
                if self._is_cancelled():
                    return
                self.progress.emit(72, "Placing props…")
                profile = gui_starter_profile(self._request.state)
                density = float(profile.prop_density)
                base_props = (
                    propose_props(
                        self._request.state,
                        terrain.heightfield,
                        PropSettings(density=density, seed_offset=int(profile.prop_seed_offset)),
                    )
                    if density > 0.0
                    else ()
                )
                if self._is_cancelled():
                    return
                self.props_ready.emit(TerrainPropsReadyResult(self._request, terrain, base_props))

                # Stage B2: minimap (~9 ms), then sightlines last.
                if self._is_cancelled():
                    return
                self.progress.emit(84, "Rendering minimap…")
                minimap = render_minimap(
                    self._request.state,
                    terrain,
                    MinimapSettings(
                        self._request.state.minimap_width_px,
                        self._request.state.minimap_height_px,
                    ),
                )
                if self._is_cancelled():
                    return
                self.progress.emit(92, "Computing sightlines…")
                sightlines = analyze_sightlines(self._request.state, terrain)
                if self._is_cancelled():
                    return
                self.progress.emit(97, "Evaluating rush timings…")
                try:
                    rush_timing = analyze_rush_timing(self._request.state, terrain=terrain)
                except (CoreError, ValueError):
                    rush_timing = None
                if self._is_cancelled():
                    return
                self.progress.emit(100, "Terrain ready")
            except Exception as error:
                if not self._is_cancelled():
                    self.failed.emit(TerrainWorkflowFailure(self._request, self._message(error)))
                return
            self.succeeded.emit(
                TerrainWorkflowResult(
                    self._request, terrain, analysis, minimap, sightlines, base_props, rush_timing
                )
            )
        finally:
            self.finished.emit()


__all__ = [
    "TerrainPropsReadyResult",
    "TerrainStageAResult",
    "TerrainWorkflowFailure",
    "TerrainWorkflowRequest",
    "TerrainWorkflowResult",
    "TerrainWorkflowWorker",
]
