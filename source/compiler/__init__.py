"""Headless Phase-8 VMF-to-BSP compile service."""

from .errors import CompileRequestError
from .launcher import VBSPLaunchMode, VBSPLaunchResolution, current_host_platform, resolve_vbsp_launcher
from .lighting import LightingCompileRequest, LightingCompileService
from .pakfile import PakRequest, PakResult, pack_custom_assets
from .results import CompileDiagnostic, CompileResult, CompileStage, DiagnosticSeverity, LightingCompileResult
from .service import VBSPCompileRequest, VBSPCompileService

__all__ = [
    "CompileDiagnostic",
    "CompileRequestError",
    "CompileResult",
    "CompileStage",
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
    "current_host_platform",
    "pack_custom_assets",
    "resolve_vbsp_launcher",
]
