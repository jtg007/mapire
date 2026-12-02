"""Headless layout and terrain analysis for Terrain Generator V2."""

from .layout_analyzer import LayoutAnalyzer, analyze_layout
from .build_areas import BuildArea, BuildAreaReport, measure_build_areas
from .terrain_analyzer import TerrainAnalyzer, analyze_terrain
from .sightlines import Sightline, SightlineObserver, SightlineResult, SightlineSettings, analyze_sightlines
from .seed_sweep import SeedMeasurement, SeedSweepResult, sweep_seeds
from .track_profile import TrackProfile, measure_track_profile
from .slope_band import SlopeBandResult, measure_slope_band
from .footprints import FootprintFit, FootprintReport, measure_footprints
from .scene_analysis import (
    SceneAnalysisReport,
    SceneCorridorSummary,
    analyze_corridors_scene,
    analyze_scene,
    analyze_sightlines_scene,
    measure_build_areas_scene,
)
from .results import (
    AnalysisWarning,
    ConnectivityResult,
    GraphComponentResult,
    LayoutAnalysisResult,
    ResourceAnalysis,
    RouteDistance,
    RouteRedundancyResult,
    WarningCode,
)
from .terrain_results import (
    AnalysisSettings,
    TerrainAnalysisSettings,
    SlopeField,
    SlopeStatistics,
    ReliefStatistics,
    TerrainRelief,
    RouteTerrainAnalysis,
    TerrainComponent,
    TraversabilityResult,
    FlatAreaResult,
    CorridorWidthSample,
    CorridorWidthResult,
    TerrainConnectivityResult,
    TerrainAnalysisResult,
)

__all__ = [
    "FootprintFit",
    "FootprintReport",
    "measure_footprints",
    "SlopeBandResult",
    "measure_slope_band",
    "TrackProfile",
    "measure_track_profile",
    "AnalysisWarning",
    "ConnectivityResult",
    "GraphComponentResult",
    "LayoutAnalysisResult",
    "LayoutAnalyzer",
    "ResourceAnalysis",
    "RouteDistance",
    "RouteRedundancyResult",
    "WarningCode",
    "analyze_layout",
    "AnalysisSettings",
    "TerrainAnalysisSettings",
    "SlopeField",
    "SlopeStatistics",
    "ReliefStatistics",
    "TerrainRelief",
    "RouteTerrainAnalysis",
    "TerrainComponent",
    "TraversabilityResult",
    "FlatAreaResult",
    "CorridorWidthSample",
    "CorridorWidthResult",
    "TerrainConnectivityResult",
    "TerrainAnalysisResult",
    "TerrainAnalyzer",
    "analyze_terrain",
    "BuildArea",
    "BuildAreaReport",
    "measure_build_areas",
    "Sightline",
    "SightlineObserver",
    "SightlineResult",
    "SightlineSettings",
    "analyze_sightlines",
    "SeedMeasurement",
    "SeedSweepResult",
    "sweep_seeds",
    "SceneAnalysisReport",
    "SceneCorridorSummary",
    "analyze_corridors_scene",
    "analyze_scene",
    "analyze_sightlines_scene",
    "measure_build_areas_scene",
]
