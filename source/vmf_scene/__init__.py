"""srctools-backed non-destructive VMF scene loader, FGD mapping, MDL bounds & exporter (D-160, D-161)."""

from .asset_bounds import ModelBoundsResolver, ModelBoundsResult, read_mdl_header_bounds
from .compile_delta import (
    CompileDeltaReport,
    compare_vbsp_results,
    run_vbsp_delta_against_baseline,
    run_vbsp_delta_check,
)
from .exporter import (
    VISGROUP_MAPIRE_BLOCK_ZONES,
    VISGROUP_MAPIRE_EDITS,
    VISGROUP_MAPIRE_PROCEDURAL,
    VmfMergeExportReport,
    VmfRoundtripDiff,
    VmfStructureSummary,
    compare_vmf_structure,
    default_mapire_export_path,
    export_vmf_readonly_roundtrip,
    export_vmf_with_overlay,
    parse_vmf_file,
    summarize_vmf_structure,
)
from .fgd_mapping import EmpiresEntityMapping, EntityClassSpec, find_empires_fgd
from .loader import load_vmf_scene
from .vmf_preview_assets import (
    VmfAtmosphere,
    VmfMaterialBatch,
    VmfPreviewPackage,
    VmfWaterGeometry,
    build_vmf_preview_package,
    build_vmf_prop_overlay,
)
from .zone_catalog import (
    PlaceableCatalogEntry,
    build_empires_placeable_catalog,
    resolve_empires_zone_models,
)

__all__ = [
    "CompileDeltaReport",
    "EmpiresEntityMapping",
    "EntityClassSpec",
    "ModelBoundsResolver",
    "ModelBoundsResult",
    "PlaceableCatalogEntry",
    "VISGROUP_MAPIRE_BLOCK_ZONES",
    "VISGROUP_MAPIRE_EDITS",
    "VISGROUP_MAPIRE_PROCEDURAL",
    "VmfAtmosphere",
    "VmfMaterialBatch",
    "VmfMergeExportReport",
    "VmfPreviewPackage",
    "VmfRoundtripDiff",
    "VmfStructureSummary",
    "VmfWaterGeometry",
    "build_empires_placeable_catalog",
    "build_vmf_preview_package",
    "build_vmf_prop_overlay",
    "compare_vbsp_results",
    "compare_vmf_structure",
    "default_mapire_export_path",
    "export_vmf_readonly_roundtrip",
    "export_vmf_with_overlay",
    "find_empires_fgd",
    "load_vmf_scene",
    "parse_vmf_file",
    "read_mdl_header_bounds",
    "resolve_empires_zone_models",
    "run_vbsp_delta_against_baseline",
    "run_vbsp_delta_check",
    "summarize_vmf_structure",
]
