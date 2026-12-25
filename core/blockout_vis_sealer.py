"""Pure-core Blockout-to-Model Replacement & Opening-Preserving 16-HU Auto-VIS-Sealer (Etappe 4a.3).

Closes the roundtrip between 3D ``ConvexBrush`` blockouts and Blender ``.glb``/``.mprefab``
assets in **1 atomic Undo step**:
- Computes the exact deterministic floor-center anchor ``anchor_hu`` matching
  :mod:`source.blockout_glb_export` (``mapire_blockout_v1``).
- Places the target ``.mprefab`` instance precisely at ``anchor_hu`` (honoring optional
  ``yaw_degrees`` and ``scale``).
- Converts each selected blockout ``ConvexBrush`` **individually** per ``sealer_mode``:
  - ``"worldspawn_vis_nodraw"`` (Default): insets each brush inward by ``inset_hu``
    (default ``16 HU``), snaps axis-aligned faces conservatively inward onto the
    **16-HU Hammer VIS Grid**, strips any owning ``func_detail`` / brush-entity
    binding so ``vbsp.exe`` cuts genuine visibility leaves, assigns
    ``tools/toolsnodraw`` to all faces, and cleanly prunes thin decorative trims
    ``< 16 HU``. Because multi-brush door/gate frames (e.g. from
    ``punch_brush_opening``) are inset per solid rather than merged into a solid
    bounding block, **hangar gates and doorways stay 100 % open & drivable**!
  - ``"playerclip_core"``: insets each brush into a ``tools/toolsplayerclip`` core
    (``func_detail``, detached from entities, thin trims pruned).
  - ``"remove_blockout"``: removes all selected blockout solids and prunes orphaned
    brush entities.

Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import TYPE_CHECKING, Literal, Sequence

from .brush_entities import BrushEntityRecord, prune_orphaned_brush_entities
from .convex_brush import ConvexBrush, next_convex_brush_id
from .convex_brush_uv import (
    BrushFaceSpec,
    DEFAULT_LIGHTMAP_SCALE,
    TOOL_NODRAW,
    TOOL_PLAYERCLIP,
    default_valve220_axes,
)
from .mprefab import (
    MprefabDefinition,
    MprefabInstance,
    VmfMprefabInstance,
    next_vmf_mprefab_id,
    upsert_vmf_mprefab,
)

if TYPE_CHECKING:
    from .project_state import ProjectState
    from .scene.overlay import VmfOverlayDocument

BlockoutSealerMode = Literal["worldspawn_vis_nodraw", "playerclip_core", "remove_blockout"]
VALID_BLOCKOUT_SEALER_MODES: frozenset[str] = frozenset(
    ("worldspawn_vis_nodraw", "playerclip_core", "remove_blockout")
)

VIS_SEALER_GRID_HU: float = 16.0
DEFAULT_VIS_SEALER_INSET_HU: float = 16.0
PLAYERCLIP_SEALER_GRID_HU: float = 8.0
_AXIS_ALIGN_DOT: float = 0.9995
_GRID_SNAP_EPS: float = 1e-4


class BlockoutSealerError(ValueError):
    """Structured domain validation error for blockout replacement / VIS-sealer ops."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)


@dataclass(frozen=True)
class BlockoutReplaceResult:
    """Complete deterministic report of one blockout-to-model + Auto-VIS-Sealer replacement."""

    mprefab_instance_id: str
    asset_id: str
    anchor_hu: tuple[float, float, float]
    sealer_mode: BlockoutSealerMode
    inset_hu: float
    scale: float
    yaw_degrees: float
    source_brush_ids: tuple[str, ...]
    sealer_brush_ids: tuple[str, ...]
    pruned_thin_brush_ids: tuple[str, ...]
    removed_brush_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mprefab_instance_id": self.mprefab_instance_id,
            "asset_id": self.asset_id,
            "anchor_hu": [round(float(v), 4) for v in self.anchor_hu],
            "sealer_mode": self.sealer_mode,
            "inset_hu": round(float(self.inset_hu), 2),
            "scale": round(float(self.scale), 4),
            "yaw_degrees": round(float(self.yaw_degrees), 2),
            "source_brush_ids": list(self.source_brush_ids),
            "sealer_brush_ids": list(self.sealer_brush_ids),
            "pruned_thin_brush_ids": list(self.pruned_thin_brush_ids),
            "removed_brush_count": int(self.removed_brush_count),
        }


def normalize_sealer_mode(raw: str | None) -> BlockoutSealerMode:
    """Validate and normalize *raw* blockout sealer mode."""
    token = str(raw or "worldspawn_vis_nodraw").strip().lower().replace("-", "_")
    if token not in VALID_BLOCKOUT_SEALER_MODES:
        raise BlockoutSealerError(
            "INVALID_SEALER_MODE",
            f"Unsupported sealer_mode {raw!r}; expected one of {sorted(VALID_BLOCKOUT_SEALER_MODES)}",
        )
    return token  # type: ignore[return-value]


def compute_blockout_bounds_and_anchor_hu(
    brushes: Sequence[ConvexBrush],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Compute deterministic ``(bounds_min, bounds_max, floor_center_anchor_hu)`` for *brushes*."""
    if not brushes:
        raise BlockoutSealerError("EMPTY_BLOCKOUT", "At least one ConvexBrush is required.")
    min_x = min(float(b.bounds_min[0]) for b in brushes)
    min_y = min(float(b.bounds_min[1]) for b in brushes)
    min_z = min(float(b.bounds_min[2]) for b in brushes)
    max_x = max(float(b.bounds_max[0]) for b in brushes)
    max_y = max(float(b.bounds_max[1]) for b in brushes)
    max_z = max(float(b.bounds_max[2]) for b in brushes)
    bmin = (round(min_x, 4), round(min_y, 4), round(min_z, 4))
    bmax = (round(max_x, 4), round(max_y, 4), round(max_z, 4))
    anchor = (round(0.5 * (min_x + max_x), 4), round(0.5 * (min_y + max_y), 4), round(min_z, 4))
    return bmin, bmax, anchor


def compute_blockout_anchor_hu(brushes: Sequence[ConvexBrush]) -> tuple[float, float, float]:
    """Return deterministic floor-center anchor ``((min_x+max_x)/2, (min_y+max_y)/2, min_z)``."""
    return compute_blockout_bounds_and_anchor_hu(brushes)[2]


def _inset_and_snap_face_inward(
    face: BrushFaceSpec,
    *,
    inset_hu: float,
    grid_hu: float,
    material: str,
) -> BrushFaceSpec:
    """Shift half-space ``dot(n, x) <= dist`` inward by *inset_hu* and conservatively onto *grid_hu*.

    For any axis-aligned face (``|nx|``, ``|ny|``, or ``|nz| >= 0.9995``), ``floor``
    on ``dist`` moves the plane strictly **inward** for both positive and negative
    normal directions (since ``-x <= d <=> x >= -d``, decreasing ``d`` always shrinks
    the solid conservatively inward).
    """
    nx, ny, nz = face.normal
    dist_in = float(face.dist) - float(inset_hu)
    is_axis = max(abs(nx), abs(ny), abs(nz)) >= _AXIS_ALIGN_DOT
    if is_axis and grid_hu > 0.0:
        dist_in = math.floor((dist_in + _GRID_SNAP_EPS) / grid_hu) * grid_hu
    ua, va = default_valve220_axes(face.normal, mode="world")
    return BrushFaceSpec(
        normal=face.normal,
        dist=round(dist_in, 4),
        material=material,
        uaxis=ua,
        vaxis=va,
        u_scale=0.25,
        v_scale=0.25,
        lightmap_scale=DEFAULT_LIGHTMAP_SCALE,
    )


def convert_brush_to_sealer(
    brush: ConvexBrush,
    *,
    sealer_mode: BlockoutSealerMode = "worldspawn_vis_nodraw",
    inset_hu: float = DEFAULT_VIS_SEALER_INSET_HU,
    new_brush_id: str | None = None,
) -> ConvexBrush | None:
    """Convert one blockout :class:`ConvexBrush` into a VIS sealer / playerclip core, or ``None`` if pruned.

    Preserves multi-brush openings because each solid is inset individually rather than
    collapsed into a union bounding box. Thin trims whose inset solid collapses below the
    minimum grid thickness (``16 HU`` for VIS sealers, ``8 HU`` for playerclip cores)
    return ``None`` so zero slivers or degenerate solids are emitted.
    """
    mode = normalize_sealer_mode(sealer_mode)
    if mode == "remove_blockout":
        return None

    inset = max(0.0, min(256.0, float(inset_hu)))
    if mode == "worldspawn_vis_nodraw":
        grid_hu = VIS_SEALER_GRID_HU
        min_thick = VIS_SEALER_GRID_HU
        material = TOOL_NODRAW
        target_class = "worldspawn"
        label = "VIS Sealer"
    else:
        grid_hu = PLAYERCLIP_SEALER_GRID_HU
        min_thick = PLAYERCLIP_SEALER_GRID_HU
        material = TOOL_PLAYERCLIP
        target_class = "func_detail"
        label = "Playerclip Core"

    # Quick reject: original brush thinner than min_thick + 2*inset cannot possibly fit a valid core.
    bmin, bmax = brush.bounds_min, brush.bounds_max
    orig_spans = (bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2])
    if min(orig_spans) + 1e-3 < min_thick:
        return None

    new_faces = tuple(
        _inset_and_snap_face_inward(f, inset_hu=inset, grid_hu=grid_hu, material=material)
        for f in brush.faces
    )
    bid = str(new_brush_id or brush.brush_id)
    try:
        candidate = ConvexBrush(
            brush_id=bid,
            faces=new_faces,
            target_class=target_class,  # type: ignore[arg-type]
            label=label,
            group_id="",
            auto_nodraw_hidden=False,
            brush_entity_id="",
        )
        geom = candidate.geometry()
    except ValueError:
        return None

    spans = (
        geom.bounds_max[0] - geom.bounds_min[0],
        geom.bounds_max[1] - geom.bounds_min[1],
        geom.bounds_max[2] - geom.bounds_min[2],
    )
    if min(spans) < min_thick - 1e-2 or geom.min_thickness_hu < min_thick - 1e-2:
        return None
    if geom.volume_hu3 < (min_thick ** 3) - 1.0:
        return None
    return candidate


def _replace_blockout_brush_collection(
    brushes: Sequence[ConvexBrush],
    brush_entities: Sequence[BrushEntityRecord],
    source_ids: Sequence[str],
    *,
    sealer_mode: BlockoutSealerMode,
    inset_hu: float,
) -> tuple[tuple[ConvexBrush, ...], tuple[BrushEntityRecord, ...], tuple[str, ...], tuple[str, ...]]:
    """Replace *source_ids* inside *(brushes, brush_entities)* with individual sealers or removals."""
    mode = normalize_sealer_mode(sealer_mode)
    target_set = set(source_ids)
    kept: list[ConvexBrush] = [b for b in brushes if b.brush_id not in target_set]
    by_id = {b.brush_id: b for b in brushes}

    sealer_ids: list[str] = []
    pruned_ids: list[str] = []
    for bid in source_ids:
        src = by_id.get(bid)
        if src is None:
            continue
        sealer = convert_brush_to_sealer(
            src,
            sealer_mode=mode,
            inset_hu=inset_hu,
            new_brush_id=next_convex_brush_id(kept) if mode != "remove_blockout" else None,
        )
        if sealer is not None:
            kept.append(sealer)
            sealer_ids.append(sealer.brush_id)
        elif mode != "remove_blockout":
            pruned_ids.append(bid)

    next_brushes = tuple(kept)
    next_entities = prune_orphaned_brush_entities(next_brushes, brush_entities)
    return next_brushes, next_entities, tuple(sealer_ids), tuple(pruned_ids)


def _next_procedural_mprefab_instance_id(instances: Sequence[MprefabInstance]) -> str:
    used = {inst.instance_id for inst in instances}
    idx = 1
    while f"mp_{idx:03d}" in used:
        idx += 1
    return f"mp_{idx:03d}"


def build_replace_blockout_with_model_vmf(
    doc: VmfOverlayDocument,
    brush_ids: Sequence[str],
    definition: MprefabDefinition,
    *,
    sealer_mode: BlockoutSealerMode = "worldspawn_vis_nodraw",
    inset_hu: float = DEFAULT_VIS_SEALER_INSET_HU,
    scale: float = 1.0,
    yaw_degrees: float = 0.0,
    anchor_override_hu: tuple[float, float, float] | None = None,
    label: str = "",
) -> tuple[VmfOverlayDocument, BlockoutReplaceResult]:
    """Non-mutating VMF-Overlay builder: place ``.mprefab`` at anchor + convert blockout brushes (1 Undo)."""
    mode = normalize_sealer_mode(sealer_mode)
    by_id = {b.brush_id: b for b in doc.convex_brushes}
    ordered_ids = tuple(k for k in dict.fromkeys(str(x) for x in brush_ids) if k in by_id)
    if not ordered_ids:
        raise BlockoutSealerError("BRUSHES_NOT_FOUND", "No matching ConvexBrush IDs found in VMF overlay.")
    selected = tuple(by_id[k] for k in ordered_ids)

    anchor = (
        (round(float(anchor_override_hu[0]), 4), round(float(anchor_override_hu[1]), 4), round(float(anchor_override_hu[2]), 4))
        if anchor_override_hu is not None
        else compute_blockout_anchor_hu(selected)
    )
    inst_id = next_vmf_mprefab_id(doc)
    # Disable duplicate generic vis_blockers when we explicitly generate opening-preserving VIS sealers.
    emit_vis = mode != "worldspawn_vis_nodraw"
    inst = VmfMprefabInstance.from_definition(
        inst_id,
        definition,
        anchor,
        yaw_degrees=float(yaw_degrees),
        scale=float(scale),
        emit_vis_blockers=emit_vis,
        label=label or definition.asset_id,
    )
    nxt_brushes, nxt_ents, sealer_ids, pruned_ids = _replace_blockout_brush_collection(
        doc.convex_brushes, doc.brush_entities, ordered_ids, sealer_mode=mode, inset_hu=float(inset_hu)
    )
    nxt_doc = doc.with_brushes_and_entities(nxt_brushes, nxt_ents)
    nxt_doc = upsert_vmf_mprefab(nxt_doc, inst)
    return nxt_doc, BlockoutReplaceResult(
        mprefab_instance_id=inst_id,
        asset_id=definition.asset_id,
        anchor_hu=anchor,
        sealer_mode=mode,
        inset_hu=float(inset_hu),
        scale=float(scale),
        yaw_degrees=float(yaw_degrees) % 360.0,
        source_brush_ids=ordered_ids,
        sealer_brush_ids=sealer_ids,
        pruned_thin_brush_ids=pruned_ids,
        removed_brush_count=len(ordered_ids),
    )


def apply_replace_blockout_with_model_procedural(
    state: ProjectState,
    brush_ids: Sequence[str],
    definition: MprefabDefinition,
    *,
    sealer_mode: BlockoutSealerMode = "worldspawn_vis_nodraw",
    inset_hu: float = DEFAULT_VIS_SEALER_INSET_HU,
    scale: float = 1.0,
    yaw_degrees: float = 0.0,
    anchor_override_hu: tuple[float, float, float] | None = None,
    label: str = "",
    terrain_result: Any | None = None,
) -> tuple[ProjectState, BlockoutReplaceResult]:
    """Pure-core Procedural builder: place ``.mprefab`` at anchor + convert blockout brushes (1 Undo)."""
    mode = normalize_sealer_mode(sealer_mode)
    by_id = {b.brush_id: b for b in state.convex_brushes}
    ordered_ids = tuple(k for k in dict.fromkeys(str(x) for x in brush_ids) if k in by_id)
    if not ordered_ids:
        raise BlockoutSealerError("BRUSHES_NOT_FOUND", "No matching ConvexBrush IDs found in project.")
    selected = tuple(by_id[k] for k in ordered_ids)

    anchor = (
        (round(float(anchor_override_hu[0]), 4), round(float(anchor_override_hu[1]), 4), round(float(anchor_override_hu[2]), 4))
        if anchor_override_hu is not None
        else compute_blockout_anchor_hu(selected)
    )
    ax, ay, az = anchor
    ground_z = 0.0
    eff_tr = terrain_result if terrain_result is not None else state.terrain_result
    if eff_tr is not None:
        hf = eff_tr.heightfield
        if hf.min_x_hu <= ax <= hf.max_x_hu and hf.min_y_hu <= ay <= hf.max_y_hu:
            ground_z = float(hf.sample_world(ax, ay))
    z_offset = round(az - ground_z, 4)

    # Upsert MprefabDefinition cleanly if not yet present or updated.
    defs_by_id = {d.asset_id: d for d in state.mprefab_definitions}
    defs_by_id[definition.asset_id] = definition
    next_defs = tuple(sorted(defs_by_id.values(), key=lambda d: d.asset_id))

    inst_id = _next_procedural_mprefab_instance_id(state.mprefab_instances)
    inst = MprefabInstance(
        instance_id=inst_id,
        asset_id=definition.asset_id,
        x=ax,
        y=ay,
        yaw_degrees=float(yaw_degrees) % 360.0,
        z_offset_hu=z_offset,
        scale=float(scale),
        emit_vis_blockers=(mode != "worldspawn_vis_nodraw"),
        label=label or definition.asset_id,
    )
    next_insts = (*state.mprefab_instances, inst)

    nxt_brushes, nxt_ents, sealer_ids, pruned_ids = _replace_blockout_brush_collection(
        state.convex_brushes, state.brush_entities, ordered_ids, sealer_mode=mode, inset_hu=float(inset_hu)
    )
    next_state = replace(
        state,
        mprefab_definitions=next_defs,
        mprefab_instances=next_insts,
        convex_brushes=nxt_brushes,
        brush_entities=nxt_ents,
    )
    return next_state, BlockoutReplaceResult(
        mprefab_instance_id=inst_id,
        asset_id=definition.asset_id,
        anchor_hu=anchor,
        sealer_mode=mode,
        inset_hu=float(inset_hu),
        scale=float(scale),
        yaw_degrees=float(yaw_degrees) % 360.0,
        source_brush_ids=ordered_ids,
        sealer_brush_ids=sealer_ids,
        pruned_thin_brush_ids=pruned_ids,
        removed_brush_count=len(ordered_ids),
    )


__all__ = [
    "BlockoutReplaceResult",
    "BlockoutSealerError",
    "BlockoutSealerMode",
    "DEFAULT_VIS_SEALER_INSET_HU",
    "PLAYERCLIP_SEALER_GRID_HU",
    "VALID_BLOCKOUT_SEALER_MODES",
    "VIS_SEALER_GRID_HU",
    "apply_replace_blockout_with_model_procedural",
    "build_replace_blockout_with_model_vmf",
    "compute_blockout_anchor_hu",
    "compute_blockout_bounds_and_anchor_hu",
    "convert_brush_to_sealer",
    "normalize_sealer_mode",
]
