"""Extracted procedural VMF, minimap & asset-staging helpers for :mod:`source.export_and_compile_service`.

Pure structural extraction relieving ``source/export_and_compile_service.py`` line-count
headroom with zero behavioral changes and zero Qt/UI/tools imports.
"""

from __future__ import annotations

from dataclasses import replace
import io
from pathlib import Path
import shutil
from typing import Any, Callable

import numpy as np
from PIL import Image

from core import ProjectState
from core.atomic_io import atomic_write_bytes

from .compiler import get_compile_profile_spec
from .compiler.detail_vbsp import install_detail_vbsp
from .cubemaps import stage_fallback_cubemaps
from .empires_starter import (
    build_empires_starter_document,
    build_styled_terrain_vmf_document,
)
from .export import summarize_terrain_vis_blockers, write_vmf_file
from .export_compile_types import (
    InstalledVmfAssetsResult,
    MinimapExportRequest,
    MinimapExportResult,
    StarterVmfExportRequest,
    StarterVmfExportResult,
    TerrainVmfExportRequest,
    TerrainVmfExportResult,
)
from .game_paths import find_empires_game_dir, is_empires_game_dir
from .map_config import sanitize_map_name, write_map_config
from .material_catalog import MaterialCatalog, MaterialCatalogError
from .minimap_overview import (
    export_minimap_image,
    overview_root_for_vmf,
    write_map_res_file,
    write_overview_assets,
)
from .mprefab_scale_bake import resolve_scaled_mprefab_variants_for_procedural
from .stock_prop_scale_bake import resolve_scaled_stock_props_for_procedural
from .skybox_assets import (
    SKYBOX_GAME_SUBDIR,
    copy_skybox_files,
    ensure_skybox_files,
    gui_starter_profile,
)
from .terrain_materials import install_custom_terrain_materials
from .vmf.document import VMFDocument
from .vmf.writer import VMFWriter


def default_starter_export_path(
    state: ProjectState,
    *,
    game_dir: Path | None = None,
    previous_starter_vmf_path: Path | None = None,
    auto_detect_game_dir: bool = False,
) -> tuple[Path, Path | None]:
    export_dir: Path | None = None
    detected_game_dir: Path | None = None
    if is_empires_game_dir(game_dir):
        export_dir = Path(game_dir)  # type: ignore[arg-type]
    elif auto_detect_game_dir:
        detected = find_empires_game_dir()
        if detected is not None:
            detected_game_dir = detected
            export_dir = detected
    if export_dir is None and previous_starter_vmf_path is not None:
        export_dir = Path(previous_starter_vmf_path).parent
    raw_name = (state.map_name or "untitled").strip()
    stem = Path(raw_name).name.removesuffix(".vmf") or "untitled"
    filename = f"{stem}.vmf"
    suggested = (export_dir / filename) if export_dir is not None else Path(filename)
    return suggested, detected_game_dir


def resolve_material_catalog(catalog: object | None, game_dir: Path | None) -> object | None:
    if catalog is not None or not is_empires_game_dir(game_dir):
        return catalog
    try:
        return MaterialCatalog(Path(game_dir))  # type: ignore[arg-type]
    except (MaterialCatalogError, OSError):
        return None


def install_exported_vmf_assets(
    vmf_path: str | Path,
    document: VMFDocument,
    *,
    game_dir: str | Path | None = None,
    include_detail_vbsp: bool = False,
) -> InstalledVmfAssetsResult:
    target_vmf = Path(vmf_path)
    resolved_game_dir = Path(game_dir) if game_dir is not None else None
    overview_root = overview_root_for_vmf(target_vmf, resolved_game_dir)
    vmf_text = VMFWriter().to_text(document)
    source_game_dir = resolved_game_dir if is_empires_game_dir(resolved_game_dir) else None
    installed = install_custom_terrain_materials(
        overview_root, vmf_text, source_game_dir=source_game_dir
    )
    detail_path: Path | None = None
    if include_detail_vbsp:
        if (overview_root / "detail.vbsp").is_file():
            detail_path = install_detail_vbsp(overview_root, vmf_text=vmf_text)
        elif source_game_dir is not None and (source_game_dir / "detail.vbsp").is_file():
            detail_file = install_detail_vbsp(source_game_dir, vmf_text=vmf_text)
            detail_path = detail_file
            if detail_file is not None and overview_root.resolve() != source_game_dir.resolve():
                target_detail = overview_root / detail_file.name
                target_detail.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(detail_file, target_detail)
                detail_path = target_detail
    return InstalledVmfAssetsResult(
        overview_root=overview_root,
        installed_materials=installed,
        detail_vbsp_path=detail_path,
    )


def export_terrain_vmf(
    request: TerrainVmfExportRequest,
    *,
    write_vmf_file_fn: Callable[..., Any] = write_vmf_file,
) -> TerrainVmfExportResult:
    starter_profile = gui_starter_profile(request.state)
    catalog = resolve_material_catalog(request.catalog, request.game_dir)
    document = build_styled_terrain_vmf_document(
        request.state, request.terrain, starter_profile, catalog=catalog
    )
    write_vmf_file_fn(document, request.output_path, overwrite=request.overwrite)
    assets = install_exported_vmf_assets(
        request.output_path, document, game_dir=request.game_dir, include_detail_vbsp=False
    )
    vis_summary = summarize_terrain_vis_blockers(request.state, request.terrain)
    return TerrainVmfExportResult(
        output_path=request.output_path,
        document=document,
        overview_root=assets.overview_root,
        installed_materials=assets.installed_materials,
        vis_summary=vis_summary,
        vis_status_text=vis_summary.status_text,
        status_message=f"Terrain VMF exported to {request.output_path} ({vis_summary.status_text}).",
    )


def export_starter_vmf(
    request: StarterVmfExportRequest,
    *,
    write_vmf_file_fn: Callable[..., Any] = write_vmf_file,
) -> StarterVmfExportResult:
    profile_spec = get_compile_profile_spec(request.compile_profile)
    starter_profile = replace(
        gui_starter_profile(request.state),
        enable_vis_optimization=bool(profile_spec.enable_vis_optimization),
        populate_structures=bool(request.populate_structures),
    )
    scaled_models: dict[tuple[str, float], str] | None = None
    if request.populate_structures and any(abs(float(m.scale) - 1.0) >= 1e-6 for m in request.state.mprefab_instances):
        scaled_batch = resolve_scaled_mprefab_variants_for_procedural(
            request.state.mprefab_definitions,
            request.state.mprefab_instances,
            game_dir=request.game_dir,
        )
        scaled_models = scaled_batch.model_path_overrides
    scaled_stock_models: dict[tuple[str, float], str] | None = None
    if request.populate_structures and (
        any(abs(float(p.scale) - 1.0) >= 1e-6 for p in request.state.manual_props)
        or any(
            ov.replacement is not None and abs(float(ov.replacement.scale) - 1.0) >= 1e-6
            for ov in request.state.generated_prop_overrides
        )
    ):
        stock_batch = resolve_scaled_stock_props_for_procedural(
            request.state,
            request.terrain.heightfield,
            starter_profile,
            game_dir=request.game_dir,
        )
        scaled_stock_models = stock_batch.model_path_overrides or None
    build_res = build_empires_starter_document(
        request.state,
        request.terrain,
        starter_profile,
        catalog=resolve_material_catalog(request.catalog, request.game_dir),
        scaled_mprefab_models=scaled_models,
        scaled_prop_models=scaled_stock_models,
        populate_structures=bool(request.populate_structures),
    )
    document = build_res.require_document()
    request.output_path.parent.mkdir(parents=True, exist_ok=True)
    write_vmf_file_fn(document, request.output_path, overwrite=request.overwrite)
    clean_map_name = sanitize_map_name(request.output_path.stem)
    overview_root = overview_root_for_vmf(request.output_path, request.game_dir)
    deployed_cfg: Path | None = None
    deployed_skybox: tuple[Path, ...] = ()
    vtf_path: Path | None = None
    vmt_path: Path | None = None
    overview_txt: Path | None = None
    res_path: Path | None = None
    if request.stage_game_assets:
        install_exported_vmf_assets(
            request.output_path, document, game_dir=request.game_dir, include_detail_vbsp=True
        )
        if build_res.cubemap_fallback is not None:
            stage_fallback_cubemaps(overview_root, build_res.cubemap_fallback)
        deployed_cfg = write_map_config(
            clean_map_name,
            request.state.map_config_text,
            overview_root,
            remove_if_blank=False,
            overwrite=True,
        )
        if request.state.skybox is not None:
            deployed_skybox = copy_skybox_files(
                ensure_skybox_files(request.state.skybox),
                overview_root / SKYBOX_GAME_SUBDIR,
            )
        eff_appearance = None if is_empires_game_dir(request.game_dir) else request.appearance_rgb
        vtf_path, vmt_path, overview_txt = write_overview_assets(
            request.state,
            request.terrain.heightfield,
            clean_map_name,
            overview_root,
            terrain=request.terrain,
            appearance_rgb=eff_appearance,
            texture_game_dir=request.game_dir,
            profile=starter_profile,
        )
        res_path = write_map_res_file(clean_map_name, overview_root)
    cubemap_count = build_res.cubemap_plan.count if build_res.cubemap_plan is not None else 0
    cubemap_status = (
        f"Cubemaps: {cubemap_count} env_cubemaps placed (offline HDR/LDR fallback staged)."
        if cubemap_count > 0
        else "Cubemaps: automatic placement disabled."
    )
    return StarterVmfExportResult(
        output_path=request.output_path,
        clean_map_name=clean_map_name,
        overview_root=overview_root,
        document=document,
        build_result=build_res,
        overview_vtf_path=vtf_path,
        overview_vmt_path=vmt_path,
        overview_txt_path=overview_txt,
        res_file_path=res_path,
        deployed_map_cfg_path=deployed_cfg,
        deployed_skybox_files=deployed_skybox,
        vis_status_text=build_res.vis_optimization_summary.status_text,
        cubemap_count=cubemap_count,
        cubemap_status_text=cubemap_status,
        status_message=(
            f"Empires starter candidate exported to {request.output_path}. "
            "Not verified in a running Empires match."
        ),
    )


def export_minimap(request: MinimapExportRequest) -> MinimapExportResult:
    target = request.output_path
    if target.suffix.lower() not in (".png", ".tga"):
        target = target.with_suffix(".png")
    if request.rendered_rgb_override is None:
        if request.terrain is None:
            raise ValueError("No terrain generated.")
        starter_profile = gui_starter_profile(request.state)
        eff_appearance = None if is_empires_game_dir(request.game_dir) else request.appearance_rgb
        size_px = (
            int(request.size_px)
            if request.size_px is not None
            else max(1024, int(request.state.minimap_width_px), int(request.state.minimap_height_px))
        )
        written = export_minimap_image(
            request.state,
            request.terrain.heightfield,
            target,
            terrain=request.terrain,
            appearance_rgb=eff_appearance,
            texture_game_dir=request.game_dir,
            profile=starter_profile,
            size_px=size_px,
            include_overlays=request.include_overlays,
        )
    else:
        arr = np.ascontiguousarray(request.rendered_rgb_override, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError("rendered_rgb_override must have shape (H, W, 3)")
        buf = io.BytesIO()
        fmt = "TGA" if target.suffix.lower() == ".tga" else "PNG"
        Image.fromarray(arr, mode="RGB").save(buf, format=fmt)
        written = atomic_write_bytes(target, buf.getvalue())
    return MinimapExportResult(output_path=written, status_message=f"Minimap exported to {written}")


__all__ = [
    "default_starter_export_path",
    "export_minimap",
    "export_starter_vmf",
    "export_terrain_vmf",
    "install_exported_vmf_assets",
    "resolve_material_catalog",
]
