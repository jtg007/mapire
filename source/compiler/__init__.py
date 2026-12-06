"""Headless Phase-8 VMF-to-BSP compile service."""

from .errors import CompileRequestError
from .foliage_rad import FOLIAGE_RAD_NAME, install_foliage_rad
from .fs_utils import atomic_replace, cleanup_compile_artifacts, safe_unlink
from .game_launch import (
    BSP_HEADER_MAGIC,
    EMPIRES_STEAM_APP_ID,
    GameLaunchMode,
    GameLaunchPlan,
    GameLaunchResult,
    launch_map_in_empires,
    resolve_empires_launch_plan,
    validate_bsp_file,
)
from .launcher import VBSPLaunchMode, VBSPLaunchResolution, current_host_platform, resolve_vbsp_launcher
from .lighting import DEFAULT_SAFE_FARZ_HU, LightingCompileRequest, LightingCompileService, compute_safe_farz_hu
from .pakfile import PakRequest, PakResult, pack_custom_assets
from .profiles import (
    COMPILE_PROFILE_ORDER,
    COMPILE_PROFILE_SPECS,
    CompileProfile,
    CompileProfileSpec,
    DEFAULT_COMPILE_PROFILE,
    get_compile_profile_spec,
    parse_compile_profile,
)
from .results import CompileDiagnostic, CompileResult, CompileStage, DiagnosticSeverity, LightingCompileResult
from .service import VBSPCompileRequest, VBSPCompileService

__all__ = [
    "BSP_HEADER_MAGIC",
    "COMPILE_PROFILE_ORDER",
    "COMPILE_PROFILE_SPECS",
    "CompileDiagnostic",
    "CompileProfile",
    "CompileProfileSpec",
    "CompileRequestError",
    "CompileResult",
    "CompileStage",
    "DEFAULT_COMPILE_PROFILE",
    "DEFAULT_SAFE_FARZ_HU",
    "DiagnosticSeverity",
    "EMPIRES_STEAM_APP_ID",
    "FOLIAGE_RAD_NAME",
    "GameLaunchMode",
    "GameLaunchPlan",
    "GameLaunchResult",
    "LightingCompileRequest",
    "LightingCompileResult",
    "LightingCompileService",
    "PakRequest",
    "PakResult",
    "VBSPLaunchMode",
    "VBSPLaunchResolution",
    "VBSPCompileRequest",
    "VBSPCompileService",
    "atomic_replace",
    "cleanup_compile_artifacts",
    "compute_safe_farz_hu",
    "current_host_platform",
    "get_compile_profile_spec",
    "install_foliage_rad",
    "launch_map_in_empires",
    "pack_custom_assets",
    "parse_compile_profile",
    "resolve_empires_launch_plan",
    "resolve_vbsp_launcher",
    "safe_unlink",
    "validate_bsp_file",
]
