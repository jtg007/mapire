"""Read-only VMF syntax parsing and minimal scene reading for Terrain Generator V2.

The parser produces a generic KeyValues-style syntax tree.  The optional
reader translates only selected structure into ``core.imported_map``; it does
not interpret entities or solid geometry, calculate bounds, or write VMF files.
"""

from .model import (
    RawVMFBlock,
    RawVMFDocument,
    RawVMFEntry,
    RawVMFProperty,
    SourcePosition,
    SourceSpan,
    VMFParseDiagnostic,
    VMFParseError,
)
from .parser import parse_vmf_text
from .geometry_reader import (
    GeometryDiagnostic,
    PlaneParseResult,
    VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES,
    VMF_GEOMETRY_PLANE_DEGENERATE,
    VMF_GEOMETRY_PLANE_MISSING,
    VMF_GEOMETRY_PLANE_NONFINITE,
    VMF_GEOMETRY_PLANE_NUMBER_INVALID,
    VMF_GEOMETRY_PLANE_SYNTAX_INVALID,
    parse_imported_side_plane,
    parse_plane_value,
    parse_side_plane,
)
from .reader import (
    VMF_IMPORT_MULTIPLE_WORLDS,
    VMF_IMPORT_UNSUPPORTED_NESTED_SECTION,
    VMF_IMPORT_UNSUPPORTED_SECTION,
    VMF_IMPORT_WORLD_MISSING,
    read_imported_map_file,
    read_imported_map_file_document,
    read_imported_map,
    read_imported_map_text,
)
from .source_document import (
    ImportedMapFileDocument,
    ImportedVMFSourceContext,
    ImportedVMFSourceContextLine,
    ImportedVMFSourceDocument,
    build_imported_vmf_source_context,
)
from .solid_geometry_reader import (
    SolidPlaneParseResult,
    VMF_GEOMETRY_SOLID_HAS_NO_SIDES,
    parse_imported_solid_planes,
)
from .solid_analysis import (
    ImportedSolidGeometryAnalysisConfig,
    ImportedSolidGeometryAnalysisResult,
    analyze_imported_solid_geometry,
)
from .map_analysis import analyze_imported_map_geometry
from .tokenizer import VMFToken, VMFTokenType, tokenize_vmf

__all__ = [
    "RawVMFBlock",
    "RawVMFDocument",
    "RawVMFEntry",
    "RawVMFProperty",
    "SourcePosition",
    "SourceSpan",
    "VMFParseDiagnostic",
    "VMFParseError",
    "VMFToken",
    "VMFTokenType",
    "VMF_IMPORT_MULTIPLE_WORLDS",
    "VMF_IMPORT_UNSUPPORTED_NESTED_SECTION",
    "VMF_IMPORT_UNSUPPORTED_SECTION",
    "VMF_IMPORT_WORLD_MISSING",
    "GeometryDiagnostic",
    "PlaneParseResult",
    "VMF_GEOMETRY_MULTIPLE_PLANE_PROPERTIES",
    "VMF_GEOMETRY_PLANE_DEGENERATE",
    "VMF_GEOMETRY_PLANE_MISSING",
    "VMF_GEOMETRY_PLANE_NONFINITE",
    "VMF_GEOMETRY_PLANE_NUMBER_INVALID",
    "VMF_GEOMETRY_PLANE_SYNTAX_INVALID",
    "VMF_GEOMETRY_SOLID_HAS_NO_SIDES",
    "parse_imported_side_plane",
    "parse_vmf_text",
    "parse_plane_value",
    "parse_side_plane",
    "SolidPlaneParseResult",
    "parse_imported_solid_planes",
    "ImportedSolidGeometryAnalysisConfig",
    "ImportedSolidGeometryAnalysisResult",
    "analyze_imported_solid_geometry",
    "analyze_imported_map_geometry",
    "read_imported_map_file",
    "read_imported_map_file_document",
    "read_imported_map",
    "read_imported_map_text",
    "ImportedMapFileDocument",
    "ImportedVMFSourceContext",
    "ImportedVMFSourceContextLine",
    "ImportedVMFSourceDocument",
    "build_imported_vmf_source_context",
    "tokenize_vmf",
]
