"""Mapire desktop UI package.

The UI package is an adapter around the immutable, Qt-free :mod:`core`.
Widgets render the controller's current state and submit core commands; they
do not own an authoritative copy of layout data.
"""

from .derived_view_cache import DerivedViewCache
from .editor_session import (
    ActiveCompileState,
    ArtifactState,
    EditorMode,
    EditorSession,
    SessionAppearanceCache,
)
from .project_controller import ProjectController, new_project_state
from .scene_controller import SceneController
from .tools import EditorTool, Selection, SelectionKind
from .transforms import ScreenPoint, WorldScreenTransform
from .vmf_editing_service import VmfEditingService
from .workspace_coordinator import (
    CompileOutcomeSummary,
    WorkspaceActionState,
    WorkspaceCoordinator,
    WorkspaceSaveResult,
)
from .minimap_dock import (
    MinimapDockController,
    MinimapPanel,
    MinimapPreviewWidget,
)
from .terrain_panel import (
    TerrainAnalysisPanel,
    TerrainPreviewWidget,
    TerrainSettingsPanel,
    TerrainWorkflowPanel,
)
from .terrain_worker import (
    TerrainWorkflowFailure,
    TerrainWorkflowRequest,
    TerrainWorkflowResult,
    TerrainWorkflowWorker,
)

__all__ = [
    "ActiveCompileState",
    "ArtifactState",
    "CompileOutcomeSummary",
    "DerivedViewCache",
    "EditorMode",
    "EditorSession",
    "EditorTool",
    "ProjectController",
    "SceneController",
    "ScreenPoint",
    "Selection",
    "SelectionKind",
    "SessionAppearanceCache",
    "VmfEditingService",
    "WorkspaceActionState",
    "WorkspaceCoordinator",
    "WorkspaceSaveResult",
    "WorldScreenTransform",
    "new_project_state",
    "MinimapDockController",
    "MinimapPanel",
    "MinimapPreviewWidget",
    "TerrainAnalysisPanel",
    "TerrainPreviewWidget",
    "TerrainSettingsPanel",
    "TerrainWorkflowFailure",
    "TerrainWorkflowPanel",
    "TerrainWorkflowRequest",
    "TerrainWorkflowResult",
    "TerrainWorkflowWorker",
]
