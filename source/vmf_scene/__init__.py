"""srctools-backed non-destructive VMF scene loader, FGD mapping, MDL bounds & exporter (D-160, D-161)."""

from .asset_bounds import ModelBoundsResolver, ModelBoundsResult, read_mdl_header_bounds
from .atmosphere_export import VmfAtmosphereExportSummary, apply_world_overrides_to_vmf
from .cordon_export import (
    CORDON_PRESERVED_GLOBAL_CLASSES,
    VISGROUP_MAPIRE_CORDON,
    VmfCordonExportSummary,
    apply_cordon_region_to_vmf,
)
from .audit import audit_vmf_scene
from .bsp_decompiler import (
    BspDecompileOptions,
    BspDecompileResult,
    BspDecompileStats,
    decompile_bsp_to_vmf,
    default_decompiled_vmf_path,
    extract_custom_bsp_pakfile_assets,
)
from .empires_export import (
    apply_entity_io_overrides_to_vmf,
    attach_added_entity_brush_if_needed,
    ensure_added_overlay_sides,
)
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
from .instance_export import (
    VISGROUP_MAPIRE_INSTANCES,
    VISGROUP_MAPIRE_STRUCTURES,
    InstanceVmfInspection,
    VmfInstanceExportSummary,
    VmfStructureExportSummary,
    export_vmf_instances_to_vmf,
    export_vmf_structures_to_vmf,
    inspect_instance_vmf_file,
)
from .leak_pointfile import (
    discover_leak_pointfile,
    extract_vbsp_leak_entity_hint,
    load_lin_pointfile,
    parse_lin_pointfile_text,
)
from .loader import load_vmf_scene
from .material_export import (
    FaceLightmapExportSummary,
    FaceMaterialExportSummary,
    apply_face_lightmap_overrides_to_vmf,
    apply_face_material_overrides_to_vmf,
    collect_vmf_material_inventory,
)
from .minimap_bridge import (
    VmfMinimapConfigExportRequest,
    VmfMinimapConfigExportResult,
    detect_vmf_biome_key,
    export_vmf_minimap_and_config,
    format_vmf_overview_txt,
    render_vmf_minimap_image,
)
from .sanitizer_export import (
    VmfSanitizerExportSummary,
    analyze_vmf_sanitizer_dry_run,
    apply_sanitizer_to_vmf,
)
from .vis_helpers_export import (
    VISGROUP_MAPIRE_VIS_HELPERS,
    VmfVisHelpersExportSummary,
    export_vis_helper_volumes_to_vmf,
    plan_vmf_auto_cubemaps,
)
from .visgroups import collect_base_world_solid_visgroups, extract_vmf_visgroup_index
from .vmf_preview_assets import (
    VmfAtmosphere,
    VmfMaterialBatch,
    VmfPreviewPackage,
    VmfWaterGeometry,
    build_vmf_preview_package,
    build_vmf_prop_overlay,
    load_vmf_skybox_cubemap,
    refresh_vmf_preview_materials,
)
from .zone_catalog import (
    PlaceableCatalogEntry,
    build_empires_placeable_catalog,
    resolve_empires_zone_models,
)

__all__ = [
    "BspDecompileOptions",
    "BspDecompileResult",
    "BspDecompileStats",
    "CompileDeltaReport",
    "EmpiresEntityMapping",
    "EntityClassSpec",
    "ModelBoundsResolver",
    "ModelBoundsResult",
    "PlaceableCatalogEntry",
    "CORDON_PRESERVED_GLOBAL_CLASSES",
    "VISGROUP_MAPIRE_BLOCK_ZONES",
    "VISGROUP_MAPIRE_CORDON",
    "VISGROUP_MAPIRE_EDITS",
    "VISGROUP_MAPIRE_INSTANCES",
    "VISGROUP_MAPIRE_PROCEDURAL",
    "VISGROUP_MAPIRE_STRUCTURES",
    "VISGROUP_MAPIRE_VIS_HELPERS",
    "FaceLightmapExportSummary",
    "FaceMaterialExportSummary",
    "InstanceVmfInspection",
    "VmfAtmosphere",
    "VmfAtmosphereExportSummary",
    "VmfCordonExportSummary",
    "VmfInstanceExportSummary",
    "apply_cordon_region_to_vmf",
    "VmfMaterialBatch",
    "VmfMergeExportReport",
    "VmfMinimapConfigExportRequest",
    "VmfMinimapConfigExportResult",
    "VmfPreviewPackage",
    "VmfRoundtripDiff",
    "VmfSanitizerExportSummary",
    "VmfStructureExportSummary",
    "VmfStructureSummary",
    "VmfVisHelpersExportSummary",
    "VmfWaterGeometry",
    "analyze_vmf_sanitizer_dry_run",
    "apply_entity_io_overrides_to_vmf",
    "apply_face_lightmap_overrides_to_vmf",
    "apply_face_material_overrides_to_vmf",
    "apply_sanitizer_to_vmf",
    "apply_world_overrides_to_vmf",
    "attach_added_entity_brush_if_needed",
    "audit_vmf_scene",
    "build_empires_placeable_catalog",
    "build_vmf_preview_package",
    "build_vmf_prop_overlay",
    "collect_base_world_solid_visgroups",
    "collect_vmf_material_inventory",
    "compare_vbsp_results",
    "compare_vmf_structure",
    "default_decompiled_vmf_path",
    "default_mapire_export_path",
    "decompile_bsp_to_vmf",
    "detect_vmf_biome_key",
    "discover_leak_pointfile",
    "ensure_added_overlay_sides",
    "export_vis_helper_volumes_to_vmf",
    "export_vmf_instances_to_vmf",
    "export_vmf_minimap_and_config",
    "export_vmf_readonly_roundtrip",
    "export_vmf_structures_to_vmf",
    "export_vmf_with_overlay",
    "extract_custom_bsp_pakfile_assets",
    "extract_vbsp_leak_entity_hint",
    "extract_vmf_visgroup_index",
    "find_empires_fgd",
    "format_vmf_overview_txt",
    "inspect_instance_vmf_file",
    "load_lin_pointfile",
    "load_vmf_scene",
    "load_vmf_skybox_cubemap",
    "parse_lin_pointfile_text",
    "parse_vmf_file",
    "plan_vmf_auto_cubemaps",
    "read_mdl_header_bounds",
    "refresh_vmf_preview_materials",
    "render_vmf_minimap_image",
    "resolve_empires_zone_models",
    "run_vbsp_delta_against_baseline",
    "run_vbsp_delta_check",
    "summarize_vmf_structure",
]
