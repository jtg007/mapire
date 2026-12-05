"""Headless Phase-8 VMF-to-BSP compile service."""

from .errors import CompileRequestError
from .fs_utils import atomic_replace, cleanup_compile_artifacts, safe_unlink
from .launcher import VBSPLaunchMode, VBSPLaunchResolution, current_host_platform, resolve_vbsp_launcher
from .lighting import DEFAULT_SAFE_FARZ_HU, LightingCompileRequest, LightingCompileService, compute_safe_farz_hu
from .pakfile import PakRequest, PakResult, pack_custom_assets
from .results import CompileDiagnostic, CompileResult, CompileStage, DiagnosticSeverity, LightingCompileResult
from .service import VBSPCompileRequest, VBSPCompileService

__all__ = [
    "CompileDiagnostic",
    "CompileRequestError",
    "CompileResult",
    "CompileStage",
    "DEFAULT_SAFE_FARZ_HU",
    "DiagnosticSeverity",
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
    "pack_custom_assets",
    "resolve_vbsp_launcher",
    "safe_unlink",
]
