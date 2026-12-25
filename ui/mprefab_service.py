"""Headless application service for Blender ``.mprefab`` bundles (Qt-free).

Mediates all ``source.mprefab_bundle`` access for ``ui/`` widgets and background workers
so Qt widgets stay 100% free of direct ``source.*`` or ``tools.*`` imports:

- Scanning & validating ``.mprefab`` archives and unpacked bundle directories.
- Resolving sibling ``../mapire-asset-forge`` availability and invoking ``forge build``
  for optional ``.blend -> .mprefab`` compilation and hot-reload.
- Off-main-thread StudioMDL + VTF/VMT decoding for GPU staging in ``GLPropCache``.
- Pure-math 2D/3D placement, symmetry partner previewing (including BE <-> NF counterpart
  swaps), OBB footprint corners, and terrain grounding helpers.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import math
from pathlib import Path
import re
from typing import Any

from core import (
    HeightField,
    MprefabDefinition,
    MprefabInstance,
    Point2D,
    ProjectState,
    SymmetryMode,
    is_identity_scale,
    mprefab_symmetric_yaw,
    quantize_mprefab_scale,
    resolve_mprefab_counterpart_asset_id,
    scale_bounds_hu,
    validate_mprefab_asset_id,
)
from core.collision_validation import (
    DEFAULT_GLB_SCALE_PRESET,
    GLB_SCALE_PRESETS,
    GlbCollisionValidationError,
    derive_glb_asset_id,
)
from core.symmetry import mprefab_symmetric_transforms
from source.glb_compile import (
    GlbCompileError,
    GlbCompileResult,
    GlbInspectionReport,
    compile_glb_to_mprefab as _compile_glb_to_mprefab_source,
    inspect_glb_for_import as _inspect_glb_for_import_source,
)
from source.glb_read import GlbParseError
from source.mprefab_bundle import (
    LoadedMprefabBundle,
    MprefabBundleError,
    discover_mprefab_bundles,
    find_asset_forge_dist_dir,
    find_asset_forge_root,
    load_mprefab_bundle,
    load_mprefab_parsed_model,
    run_forge_build_subprocess,
)
from source.mprefab_scale_bake import (
    ScaledMprefabBakeResult,
    bake_scaled_mprefab,
    get_mprefab_bake_status_registry,
    is_scaled_mprefab_cached,
)
from source.stock_prop_scale_bake import (
    ScaledStockPropBakeResult,
    bake_scaled_stock_prop,
    get_stock_prop_bake_status_registry,
)
from source.preview_assets import PropInstance

MPREFAB_GL_SCOPE: str = "mprefab"
_ASSET_ID_SANITIZE_RE = re.compile(r"[^a-z0-9_]+")


@dataclass(frozen=True)
class MprefabForgeStatus:
    """Availability status of the optional sibling ``../mapire-asset-forge`` CLI."""

    available: bool
    forge_root: Path | None = None
    dist_dir: Path | None = None
    message: str = ""


@dataclass(frozen=True)
class MprefabCatalogItem:
    """UI-ready metadata & transparent preview payload for one ``.mprefab`` bundle."""

    definition: MprefabDefinition
    bundle_path: Path | None
    preview_png_bytes: bytes | None = None
    is_archive: bool = True
    is_imported: bool = False
    is_missing_on_disk: bool = False
    missing_pak_files: tuple[str, ...] = ()

    @property
    def asset_id(self) -> str:
        return self.definition.asset_id

    @property
    def model_path(self) -> str:
        return self.definition.model_path

    @property
    def size_xyz_hu(self) -> tuple[float, float, float]:
        return self.definition.size_hu

    @property
    def convex_solid_count(self) -> int:
        return int(self.definition.collision_solid_count)

    @property
    def vis_blocker_count(self) -> int:
        return len(self.definition.vis_blockers)

    @property
    def zone_count(self) -> int:
        return len(self.definition.zones)

    @property
    def source_blend_path(self) -> str:
        return self.definition.source_blend_path

    @property
    def source_glb_path(self) -> str:
        return self.definition.source_glb_path

    @property
    def source_format(self) -> str:
        return self.definition.effective_source_format

    @property
    def collision_mode(self) -> str:
        return self.definition.collision_mode

    @property
    def counterpart_asset_id(self) -> str:
        return self.definition.counterpart_asset_id

    def dimensions_summary(self) -> str:
        sx, sy, sz = self.definition.size_hu
        return (
            f"{sx:.0f} × {sy:.0f} × {sz:.0f} HU · "
            f"{self.definition.height_in_soldiers:.1f}× Soldier H · "
            f"{self.definition.width_vs_tank:.1f}× Tank W"
        )

    def breakdown_summary(self) -> str:
        return (
            f"Solids: {self.convex_solid_count} · "
            f"VIS: {self.vis_blocker_count} · "
            f"Zones: {self.zone_count}"
        )


@dataclass(frozen=True)
class MprefabBuildOutcome:
    """Outcome of an asynchronous ``forge build`` (``.blend -> .mprefab``) compile or hot-reload."""

    ok: bool
    bundle_path: Path | None = None
    item: MprefabCatalogItem | None = None
    error: str = ""
    stdout: str = ""
    stderr: str = ""


@dataclass(frozen=True)
class GlbImportOutcome:
    """Structured outcome of a Direct ``.glb`` -> ``.mprefab`` compile or hot-reload."""

    ok: bool
    bundle_path: Path | None = None
    item: MprefabCatalogItem | None = None
    error: str = ""
    error_code: str = ""
    issues: tuple[dict[str, Any], ...] = ()
    warnings: tuple[dict[str, Any], ...] = ()
    cache_hit: bool = False
    compile_seconds: float = 0.0
    collision_summary: dict[str, Any] | None = None
    invalidated_scale_entries: int = 0


@dataclass(frozen=True)
class MprefabGhostPose:
    """Resolved world pose for one primary or symmetric ``.mprefab`` preview ghost."""

    asset_id: str
    model_path: str
    skin: int
    x: float
    y: float
    z: float
    yaw_degrees: float
    bounds_min_hu: tuple[float, float, float]
    bounds_max_hu: tuple[float, float, float]
    scale: float = 1.0
    is_mirror: bool = False
    is_counterpart_swap: bool = False


def derive_asset_id_from_blend(blend_path: str | Path) -> str:
    """Derive a valid lowercase ``^[a-z0-9_]+$`` asset_id from a ``.blend`` filename."""

    stem = Path(blend_path).stem.lower().replace("-", "_").replace(" ", "_")
    cleaned = _ASSET_ID_SANITIZE_RE.sub("_", stem).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    if not cleaned:
        cleaned = "blender_prefab"
    if cleaned[0].isdigit():
        cleaned = f"p_{cleaned}"
    return validate_mprefab_asset_id(cleaned[:48])


def resolve_mprefab_ground_z(
    field: HeightField | None,
    x: float,
    y: float,
    z_offset_hu: float = 0.0,
) -> float:
    """Sample terrain elevation at ``(x, y)`` plus ``z_offset_hu`` (pure heightfield math)."""

    if field is None:
        return float(z_offset_hu)
    hw = float(field.world_width_hu) * 0.5
    hh = float(field.world_height_hu) * 0.5
    cx = max(-hw, min(hw, float(x)))
    cy = max(-hh, min(hh, float(y)))
    return float(field.sample_world(cx, cy)) + float(z_offset_hu)


def mprefab_footprint_corners_2d(
    x: float,
    y: float,
    yaw_degrees: float,
    bounds_min_hu: tuple[float, float, float],
    bounds_max_hu: tuple[float, float, float],
) -> tuple[tuple[tuple[float, float], ...], tuple[float, float]]:
    """Return 4 rotated CCW footprint world corners and forward ``(+X)`` arrow tip."""

    rad = math.radians(float(yaw_degrees))
    c, s = math.cos(rad), math.sin(rad)
    x0, y0 = float(bounds_min_hu[0]), float(bounds_min_hu[1])
    x1, y1 = float(bounds_max_hu[0]), float(bounds_max_hu[1])
    if x1 - x0 < 16.0:
        cx = 0.5 * (x0 + x1)
        x0, x1 = cx - 8.0, cx + 8.0
    if y1 - y0 < 16.0:
        cy = 0.5 * (y0 + y1)
        y0, y1 = cy - 8.0, cy + 8.0
    local = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    ox, oy = float(x), float(y)
    corners = tuple((ox + lx * c - ly * s, oy + lx * s + ly * c) for lx, ly in local)
    mid_y = 0.5 * (y0 + y1)
    arrow_x = max(x1 + 32.0, x1 + (x1 - x0) * 0.25)
    tip = (ox + arrow_x * c - mid_y * s, oy + arrow_x * s + mid_y * c)
    return corners, tip


def mprefab_placement_poses(
    state: ProjectState,
    field: HeightField | None,
    asset_id: str,
    x: float,
    y: float,
    yaw_degrees: float,
    z_offset_hu: float,
    symmetry_mode: SymmetryMode,
    *,
    counterpart_asset_id: str = "",
    skin: int = 0,
    scale: float = 1.0,
) -> tuple[MprefabGhostPose, ...]:
    """Build primary + symmetric partner ghost poses (including BE <-> NF counterpart swap)."""

    def_map = {d.asset_id: d for d in state.mprefab_definitions}
    defn = def_map.get(asset_id)
    if defn is None:
        return ()
    q_scale = quantize_mprefab_scale(scale)
    bmin_s, bmax_s = scale_bounds_hu(defn.bounds_min_hu, defn.bounds_max_hu, q_scale)
    z0 = resolve_mprefab_ground_z(field, x, y, z_offset_hu)
    poses: list[MprefabGhostPose] = [
        MprefabGhostPose(
            asset_id=defn.asset_id,
            model_path=defn.model_path,
            skin=max(0, int(skin)),
            x=float(x),
            y=float(y),
            z=z0,
            yaw_degrees=float(yaw_degrees) % 360.0,
            bounds_min_hu=bmin_s,
            bounds_max_hu=bmax_s,
            scale=q_scale,
            is_mirror=False,
            is_counterpart_swap=False,
        )
    ]
    if symmetry_mode is SymmetryMode.OFF:
        return tuple(poses)
    for pt, pyaw, _sub in mprefab_symmetric_transforms(Point2D(x, y), yaw_degrees, symmetry_mode):
        partner_id = resolve_mprefab_counterpart_asset_id(
            defn.asset_id,
            def_map,
            explicit_counterpart=counterpart_asset_id or defn.counterpart_asset_id,
        )
        pdef = def_map.get(partner_id, defn)
        pbmin_s, pbmax_s = scale_bounds_hu(pdef.bounds_min_hu, pdef.bounds_max_hu, q_scale)
        pz = resolve_mprefab_ground_z(field, pt.x, pt.y, z_offset_hu)
        poses.append(
            MprefabGhostPose(
                asset_id=pdef.asset_id,
                model_path=pdef.model_path,
                skin=max(0, int(skin)),
                x=float(pt.x),
                y=float(pt.y),
                z=pz,
                yaw_degrees=float(pyaw) % 360.0,
                bounds_min_hu=pbmin_s,
                bounds_max_hu=pbmax_s,
                scale=q_scale,
                is_mirror=True,
                is_counterpart_swap=(pdef.asset_id != defn.asset_id),
            )
        )
    return tuple(poses)


def get_mprefab_bake_status(bundle_or_asset: str | Path, scale: float) -> str:
    """Return RAM-only bake cache status (``identity|cached|baking|unbaked|failed``) with 0 disk I/O."""

    q_scale = quantize_mprefab_scale(scale)
    if is_identity_scale(q_scale):
        return "identity"
    return str(get_mprefab_bake_status_registry().get(bundle_or_asset, q_scale).status)


def invalidate_mprefab_scale_status(bundle_or_asset: str | Path) -> int:
    """Drop stale RAM Stage-A bake-status entries after a ``.glb`` / ``.mprefab`` hot-reload."""

    return get_mprefab_bake_status_registry().invalidate_bundle(bundle_or_asset)


def bake_scaled_mprefab_variant(
    bundle_path: str | Path,
    scale: float,
    *,
    cache_root: str | Path | None = None,
    game_dir: str | Path | None = None,
    compiler_executable: str | Path | None = None,
    studiomdl_executable: str | Path | None = None,
    wine_executable: str | Path | None = None,
    configured_launcher: tuple[str, ...] | None = None,
    force_rebake: bool = False,
) -> ScaledMprefabBakeResult:
    """Qt-free UI service facade delegating scaled ``.mprefab`` baking to :mod:`source.mprefab_scale_bake`."""

    return bake_scaled_mprefab(
        bundle_path,
        scale,
        cache_root=cache_root,
        game_dir=game_dir,
        compiler_executable=compiler_executable,
        studiomdl_executable=studiomdl_executable,
        wine_executable=wine_executable,
        configured_launcher=configured_launcher,
        force_rebake=force_rebake,
    )


def get_stock_prop_bake_status(model_path: str, scale: float) -> str:
    """Return RAM-only stock-prop bake status (``identity|cached|baking|unbaked|failed``) with 0 disk I/O."""

    if not model_path:
        return "identity" if is_identity_scale(quantize_mprefab_scale(scale)) else "unbaked"
    return str(get_stock_prop_bake_status_registry().get(model_path, scale).status)


def bake_scaled_stock_prop_variant(
    model_path: str,
    scale: float,
    *,
    skin: int = 0,
    kind_id: str | None = None,
    source_vmf_path: str | Path | None = None,
    cache_root: str | Path | None = None,
    game_dir: str | Path | None = None,
    compiler_executable: str | Path | None = None,
    studiomdl_executable: str | Path | None = None,
    wine_executable: str | Path | None = None,
    configured_launcher: tuple[str, ...] | None = None,
    force_rebake: bool = False,
) -> ScaledStockPropBakeResult:
    """Qt-free UI service facade delegating stock-prop rebaking to :mod:`source.stock_prop_scale_bake`."""

    return bake_scaled_stock_prop(
        model_path,
        scale,
        skin=skin,
        kind_id=kind_id,
        source_vmf_path=source_vmf_path,
        cache_root=cache_root,
        game_dir=game_dir,
        compiler_executable=compiler_executable,
        studiomdl_executable=studiomdl_executable,
        wine_executable=wine_executable,
        configured_launcher=configured_launcher,
        force_rebake=force_rebake,
    )


def make_mprefab_prop_instance(
    model_path: str,
    x: float,
    y: float,
    z: float,
    *,
    yaw_degrees: float = 0.0,
    pitch_degrees: float = 0.0,
    roll_degrees: float = 0.0,
    scale: float = 1.0,
    skin: int = 0,
    footprint_radius_hu: float = 128.0,
) -> PropInstance:
    """Create a ``PropInstance`` without requiring UI widgets to import ``source.*``."""

    return PropInstance(
        kind_id="mprefab",
        model_path=str(model_path),
        x=float(x),
        y=float(y),
        z=float(z),
        yaw_degrees=float(yaw_degrees),
        pitch_degrees=float(pitch_degrees),
        roll_degrees=float(roll_degrees),
        scale=float(scale),
        footprint_radius_hu=max(16.0, float(footprint_radius_hu)),
        skin=max(0, int(skin)),
    )


class MprefabLibraryService:
    """Headless Qt-free application service for ``.mprefab`` discovery, loading, and hot-reload."""

    def __init__(self, *, repo_root: Path | None = None) -> None:
        self._repo_root = Path(repo_root).resolve() if repo_root is not None else None

    def forge_status(self) -> MprefabForgeStatus:
        """Detect optional sibling ``../mapire-asset-forge`` installation (read-only)."""

        root = find_asset_forge_root(self._repo_root)
        dist_dir = find_asset_forge_dist_dir(self._repo_root)
        if root is not None:
            return MprefabForgeStatus(
                available=True,
                forge_root=root,
                dist_dir=dist_dir,
                message=f"mapire-asset-forge detected ({root.name})",
            )
        return MprefabForgeStatus(
            available=False,
            forge_root=None,
            dist_dir=dist_dir,
            message="mapire-asset-forge not found — import pre-built .mprefab bundles directly.",
        )

    def default_scan_dirs(self, project_dir: Path | None = None) -> tuple[Path, ...]:
        """Return existing default directories to scan for ``.mprefab`` bundles."""

        candidates: list[Path] = []
        if project_dir is not None:
            pdir = Path(project_dir)
            for cand in (pdir / "prefabs", pdir / "mprefabs", pdir):
                if cand.is_dir():
                    candidates.append(cand.resolve())
        dist_dir = find_asset_forge_dist_dir(self._repo_root)
        if dist_dir is not None and dist_dir.is_dir():
            candidates.append(dist_dir.resolve())
        deduped: list[Path] = []
        seen: set[str] = set()
        for path in candidates:
            key = str(path).lower()
            if key not in seen:
                seen.add(key)
                deduped.append(path)
        return tuple(deduped)

    @staticmethod
    def _item_from_loaded(
        loaded: LoadedMprefabBundle,
        *,
        is_imported: bool = False,
        existing_def: MprefabDefinition | None = None,
    ) -> MprefabCatalogItem:
        defn = loaded.definition
        if existing_def is not None:
            # Preserve user-selected BE <-> NF counterpart and source blend/glb linkage across reloads.
            cp = existing_def.counterpart_asset_id or defn.counterpart_asset_id
            sblend = defn.source_blend_path or existing_def.source_blend_path
            sglb = defn.source_glb_path or existing_def.source_glb_path
            sfmt = defn.source_format or existing_def.source_format
            if (
                cp != defn.counterpart_asset_id
                or sblend != defn.source_blend_path
                or sglb != defn.source_glb_path
                or sfmt != defn.source_format
            ):
                defn = replace(
                    defn,
                    counterpart_asset_id=cp,
                    source_blend_path=sblend,
                    source_glb_path=sglb,
                    source_format=sfmt,
                )
        return MprefabCatalogItem(
            definition=defn,
            bundle_path=loaded.bundle_path,
            preview_png_bytes=loaded.preview_png_bytes,
            is_archive=loaded.is_archive,
            is_imported=is_imported,
            is_missing_on_disk=False,
            missing_pak_files=loaded.missing_pak_files,
        )

    def load_bundle_item(
        self,
        bundle_path: str | Path,
        *,
        imported_defs: Sequence[MprefabDefinition] = (),
        source_blend_path: str | Path | None = None,
    ) -> MprefabCatalogItem:
        """Load and validate one ``.mprefab`` archive or unpacked directory (call off main thread)."""

        loaded = load_mprefab_bundle(bundle_path, source_blend_path=source_blend_path)
        by_id = {d.asset_id: d for d in imported_defs}
        existing = by_id.get(loaded.asset_id)
        return self._item_from_loaded(
            loaded,
            is_imported=existing is not None,
            existing_def=existing,
        )

    def scan_catalog(
        self,
        search_dirs: Sequence[str | Path],
        *,
        imported_defs: Sequence[MprefabDefinition] = (),
    ) -> tuple[MprefabCatalogItem, ...]:
        """Merge imported project definitions with discovered ``.mprefab`` bundles (call off main thread)."""

        by_id_imported = {d.asset_id: d for d in imported_defs}
        items: dict[str, MprefabCatalogItem] = {}

        # 1) Load every already-imported project definition first (so its exact bundle_path wins).
        for defn in imported_defs:
            bpath = Path(defn.bundle_path) if defn.bundle_path else None
            if bpath is not None and bpath.exists():
                try:
                    loaded = load_mprefab_bundle(
                        bpath,
                        source_blend_path=defn.source_blend_path or None,
                    )
                    items[defn.asset_id] = self._item_from_loaded(
                        loaded,
                        is_imported=True,
                        existing_def=defn,
                    )
                    continue
                except (MprefabBundleError, OSError):
                    pass
            items[defn.asset_id] = MprefabCatalogItem(
                definition=defn,
                bundle_path=bpath,
                preview_png_bytes=None,
                is_archive=True,
                is_imported=True,
                is_missing_on_disk=True,
            )

        # 2) Discover additional bundles in search_dirs.
        for loaded in discover_mprefab_bundles(search_dirs):
            aid = loaded.asset_id
            if aid in items and not items[aid].is_missing_on_disk:
                continue
            existing = by_id_imported.get(aid)
            items[aid] = self._item_from_loaded(
                loaded,
                is_imported=existing is not None,
                existing_def=existing,
            )

        return tuple(
            sorted(
                items.values(),
                key=lambda item: (not item.is_imported, item.asset_id),
            )
        )

    @staticmethod
    def load_parsed_model(
        bundle_path: str | Path,
        *,
        model_path: str | None = None,
        skin: int = 0,
        max_texture_px: int = 512,
    ) -> Any:
        """Decode ``.mdl`` + ``.vmt``/``.vtf`` textures from an ``.mprefab`` bundle (off main thread)."""

        return load_mprefab_parsed_model(
            bundle_path,
            model_path=model_path,
            skin=skin,
            max_texture_px=max_texture_px,
        )

    def compile_blend_to_mprefab(
        self,
        blend_path: str | Path,
        *,
        output_path: str | Path | None = None,
        asset_id: str | None = None,
        imported_defs: Sequence[MprefabDefinition] = (),
        runner: Callable[..., Any] | None = None,
    ) -> MprefabBuildOutcome:
        """Compile a ``.blend`` file via ``forge build`` (read-only on sibling forge repo)."""

        bp = Path(blend_path).resolve()
        if not bp.is_file():
            return MprefabBuildOutcome(ok=False, error=f"Blend file not found: {bp}")
        status = self.forge_status()
        if not status.available or status.forge_root is None:
            return MprefabBuildOutcome(ok=False, error=status.message)
        resolved_id = validate_mprefab_asset_id(asset_id) if asset_id else derive_asset_id_from_blend(bp)
        out_p = Path(output_path).resolve() if output_path is not None else (bp.parent / f"{resolved_id}.mprefab")
        try:
            res = run_forge_build_subprocess(
                bp,
                asset_id=resolved_id,
                output_path=out_p,
                forge_root=status.forge_root,
                runner=runner,
            )
        except (MprefabBundleError, OSError, ValueError) as exc:
            return MprefabBuildOutcome(ok=False, error=str(exc))
        if not res.success or res.bundle is None:
            detail = (res.stderr or res.stdout or f"forge build exited with code {res.returncode}").strip()
            return MprefabBuildOutcome(
                ok=False,
                bundle_path=res.output_path,
                error=detail,
                stdout=res.stdout,
                stderr=res.stderr,
            )
        by_id = {d.asset_id: d for d in imported_defs}
        existing = by_id.get(res.bundle.asset_id)
        item = self._item_from_loaded(
            res.bundle,
            is_imported=existing is not None,
            existing_def=existing,
        )
        return MprefabBuildOutcome(
            ok=True,
            bundle_path=res.output_path,
            item=item,
            stdout=res.stdout,
            stderr=res.stderr,
        )

    @staticmethod
    def inspect_glb(
        glb_path: str | Path,
        *,
        asset_id: str | None = None,
        scale_preset: str | float | int = DEFAULT_GLB_SCALE_PRESET,
        collision_mode: str = "auto",
    ) -> GlbInspectionReport:
        """Parse and run the 3-way collision audit on a ``.glb`` off the main thread (0 StudioMDL)."""

        return _inspect_glb_for_import_source(
            glb_path,
            asset_id=asset_id,
            scale_preset=scale_preset,
            collision_mode=collision_mode,
        )

    def compile_glb_to_mprefab(
        self,
        glb_path: str | Path,
        *,
        asset_id: str | None = None,
        output_path: str | Path | None = None,
        cache_root: str | Path | None = None,
        scale_preset: str | float | int = DEFAULT_GLB_SCALE_PRESET,
        collision_mode: str = "auto",
        kind: str = "auto",
        surfaceprop: str = "concrete",
        max_texture_px: int = 1024,
        force_rebuild: bool = False,
        game_dir: str | Path | None = None,
        compiler_executable: str | Path | None = None,
        studiomdl_executable: str | Path | None = None,
        wine_executable: str | Path | None = None,
        imported_defs: Sequence[MprefabDefinition] = (),
        compile_runner: Callable[..., Any] | None = None,
    ) -> GlbImportOutcome:
        """Compile or hot-reload a ``.glb`` directly into a canonical ``.mprefab`` (call off main thread)."""

        gp = Path(glb_path).expanduser().resolve()
        if not gp.is_file():
            return GlbImportOutcome(
                ok=False,
                error=f".glb file not found: {gp}",
                error_code="GLB_FILE_NOT_FOUND",
            )
        try:
            res: GlbCompileResult = _compile_glb_to_mprefab_source(
                gp,
                asset_id=asset_id,
                output_path=output_path,
                cache_root=cache_root,
                scale_preset=scale_preset,
                collision_mode=collision_mode,
                kind=kind,
                surfaceprop=surfaceprop,
                max_texture_px=int(max_texture_px),
                force_rebuild=bool(force_rebuild),
                game_dir=game_dir,
                compiler_executable=compiler_executable,
                studiomdl_executable=studiomdl_executable,
                wine_executable=wine_executable,
                compile_runner=compile_runner,
            )
        except GlbCollisionValidationError as exc:
            return GlbImportOutcome(
                ok=False,
                error=str(exc),
                error_code=exc.code,
                issues=tuple(iss.to_dict() for iss in exc.issues),
            )
        except (GlbParseError, GlbCompileError) as exc:
            return GlbImportOutcome(
                ok=False,
                error=str(exc),
                error_code=exc.code,
            )
        except (MprefabBundleError, OSError, ValueError) as exc:
            return GlbImportOutcome(
                ok=False,
                error=str(exc),
                error_code="GLB_IMPORT_ERROR",
            )

        by_id = {d.asset_id: d for d in imported_defs}
        existing = by_id.get(res.asset_id)
        item = self._item_from_loaded(
            res.bundle,
            is_imported=existing is not None,
            existing_def=existing,
        )
        return GlbImportOutcome(
            ok=True,
            bundle_path=res.bundle_path,
            item=item,
            warnings=tuple(w.to_dict() for w in res.collision.warnings),
            cache_hit=res.cache_hit,
            compile_seconds=res.compile_duration_seconds,
            collision_summary=res.collision.to_summary_dict(),
            invalidated_scale_entries=res.invalidated_scale_entries,
        )


__all__ = [
    "DEFAULT_GLB_SCALE_PRESET",
    "GLB_SCALE_PRESETS",
    "GlbImportOutcome",
    "GlbInspectionReport",
    "MPREFAB_GL_SCOPE",
    "MprefabBuildOutcome",
    "MprefabCatalogItem",
    "MprefabForgeStatus",
    "MprefabGhostPose",
    "MprefabLibraryService",
    "ScaledMprefabBakeResult",
    "ScaledStockPropBakeResult",
    "bake_scaled_mprefab_variant",
    "bake_scaled_stock_prop_variant",
    "derive_asset_id_from_blend",
    "derive_glb_asset_id",
    "get_mprefab_bake_status",
    "get_stock_prop_bake_status",
    "invalidate_mprefab_scale_status",
    "is_scaled_mprefab_cached",
    "make_mprefab_prop_instance",
    "mprefab_footprint_corners_2d",
    "mprefab_placement_poses",
    "resolve_mprefab_ground_z",
]
