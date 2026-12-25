"""Pure-core Live VIS-Splitter & Pre-Compile Areaportal Seal Guardian (Etappe 4b.1).

100% Qt-free, deterministic Source-2013 geometry & topology analyzer supporting both
Procedural (``ProjectState``) and VMF-Overlay (``VmfOverlaySceneBackend``) scenes with
identical results under ``MAPIRE_BACKEND=native`` and ``MAPIRE_BACKEND=python``.

Features:
1. **Zero-False-Positive VIS-Splitter Detection**: flags interior ``worldspawn`` brushes
   with non-axial/beveled faces, off-grid planes, or fine-detail dimensions while
   strictly shielding outer ``toolsskybox`` / ``world_hull`` walls, ``toolshint``/``toolsskip``,
   pure ``toolsnodraw`` VIS blockers / 16-HU ``blockout_vis_sealer`` slabs, outer void
   perimeter walls, and ``func_areaportal`` frame sealers (``<= 2.0 HU``).
2. **1-Click Atomic Healing (``1× Ctrl+Z``)**: converts flagged overlay ``ConvexBrush``es
   to ``func_detail`` and thaws+ties flagged base-VMF ``worldspawn`` solids via
   :func:`thaw_base_vmf_solid` with ``allow_sealer_override=False`` (keeping the
   Areaportal/Skybox Sealer Shield 100% active).
3. **Pre-Compile ``func_areaportal`` Seal Guardian**: re-exported from
   :mod:`core.areaportal_guardian`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Any, Literal, Sequence

from .areaportal_guardian import (
    AreaportalSealFinding,
    AreaportalSealReport,
    AreaportalSealStatus,
    scan_areaportal_seals,
    scan_areaportal_seals_for_procedural,
    scan_areaportal_seals_for_vmf,
)
from .brush_entities import BrushEntityRecord, brush_entities_map
from .convex_brush import ConvexBrush
from .convex_brush_commands import ReplaceConvexBrushes
from .convex_brush_uv import material_basename
from .project_state import ProjectState
from .scene.interfaces import InspectionVolume
from .scene.overlay import VmfOverlayDocument
from .scene.vmf_math import aabb_overlaps
from .scene.vmf_world_brush_thaw import (
    AREAPORTAL_SEALER_TOLERANCE_HU,
    BaseVmfSolidSnapshot,
    SKYBOX_TOOL_BASENAMES,
    WorldBrushThawError,
    thaw_base_vmf_solid,
)
from .voxel_seal_grid import (
    NON_SEALING_TOOL_BASENAMES,
    is_areaportal_base_solid,
    is_areaportal_brush,
)

_AXIAL_NORMAL_MIN_DOT: float = 0.9985  # ~3.1 deg off cardinal ±X/±Y/±Z
_OFF_GRID_4_TOL_HU: float = 0.25
_OFF_GRID_8_TOL_HU: float = 0.25


@dataclass(frozen=True)
class VisSplitterFinding:
    """One interior ``worldspawn`` brush flagged as a VVIS leaf-splitter candidate."""

    target_id: str
    source_kind: Literal["convex_brush", "base_vmf_solid"]
    brush_id: str | None
    base_solid_id: int | None
    severity: Literal["warning", "error"]
    estimated_portal_splits: int
    reasons: tuple[str, ...]
    reason_summary: str
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    center_hu: tuple[float, float, float]
    volume_hu3: float
    non_axial_face_count: int
    off_grid_face_count: int
    min_dim_hu: float
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": self.target_id,
            "source_kind": self.source_kind,
            "brush_id": self.brush_id,
            "base_solid_id": self.base_solid_id,
            "severity": self.severity,
            "estimated_portal_splits": int(self.estimated_portal_splits),
            "reasons": list(self.reasons),
            "reason_summary": self.reason_summary,
            "bounds_min": [round(v, 2) for v in self.bounds_min],
            "bounds_max": [round(v, 2) for v in self.bounds_max],
            "center_hu": [round(v, 2) for v in self.center_hu],
            "volume_hu3": round(float(self.volume_hu3), 1),
            "non_axial_face_count": int(self.non_axial_face_count),
            "off_grid_face_count": int(self.off_grid_face_count),
            "min_dim_hu": round(float(self.min_dim_hu), 2),
            "label": self.label,
        }


@dataclass(frozen=True)
class VisSplitterScanReport:
    """Aggregate report returned by :func:`scan_vis_splitters`."""

    findings: tuple[VisSplitterFinding, ...] = ()
    scanned_worldspawn_count: int = 0
    protected_sealer_count: int = 0
    elapsed_ms: float = 0.0

    @property
    def splitter_count(self) -> int:
        return len(self.findings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "splitter_count": len(self.findings),
            "scanned_worldspawn_count": int(self.scanned_worldspawn_count),
            "protected_sealer_count": int(self.protected_sealer_count),
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class VisSplitterFixResult:
    """Result of 1-click atomic VIS-splitter -> ``func_detail`` healing."""

    converted_brush_ids: tuple[str, ...] = ()
    thawed_base_solid_ids: tuple[int, ...] = ()
    created_brush_ids: tuple[str, ...] = ()
    skipped_protected_ids: tuple[str, ...] = ()
    not_found_ids: tuple[str, ...] = ()
    next_doc: VmfOverlayDocument | None = None
    command: ReplaceConvexBrushes | None = None

    @property
    def healed_count(self) -> int:
        return len(self.converted_brush_ids) + len(self.thawed_base_solid_ids)

    @property
    def changed(self) -> bool:
        return self.healed_count > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "changed": self.changed,
            "healed_count": self.healed_count,
            "converted_brush_ids": list(self.converted_brush_ids),
            "thawed_base_solid_ids": list(self.thawed_base_solid_ids),
            "created_brush_ids": list(self.created_brush_ids),
            "skipped_protected_ids": list(self.skipped_protected_ids),
            "not_found_ids": list(self.not_found_ids),
        }


@dataclass(frozen=True)
class _WorldSolidCandidate:
    target_id: str
    source_kind: Literal["convex_brush", "base_vmf_solid"]
    brush_id: str | None
    base_solid_id: int | None
    faces: tuple[Any, ...]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    volume_hu3: float
    is_skybox_hull: bool
    is_areaportal_sealer: bool
    label: str


def _collect_areaportal_aabbs(
    *,
    convex_brushes: Sequence[ConvexBrush],
    ent_map: dict[str, BrushEntityRecord],
    base_solids: Sequence[BaseVmfSolidSnapshot],
    replaced_ids: frozenset[int],
    inspection_volumes: Sequence[InspectionVolume],
) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float]]]:
    boxes: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = []
    seen_base: set[int] = set()
    for snap in base_solids:
        if snap.solid_id in replaced_ids:
            continue
        if is_areaportal_base_solid(snap):
            seen_base.add(snap.solid_id)
            boxes.append((f"base:{snap.solid_id}", snap.bounds_min, snap.bounds_max))
    for vol in inspection_volumes:
        if vol.category != "areaportal":
            continue
        if vol.volume_id.startswith("areaportal:"):
            try:
                sid = int(vol.volume_id.split(":", 1)[1])
                if sid in replaced_ids or sid in seen_base:
                    continue
            except ValueError:
                pass
        boxes.append((vol.volume_id, vol.bounds_min, vol.bounds_max))
    for br in convex_brushes:
        if is_areaportal_brush(br, ent_map):
            boxes.append((f"brush:{br.brush_id}", br.bounds_min, br.bounds_max))
    return boxes


def _collect_worldspawn_candidates(
    *,
    convex_brushes: Sequence[ConvexBrush],
    ent_map: dict[str, BrushEntityRecord],
    base_solids: Sequence[BaseVmfSolidSnapshot],
    replaced_ids: frozenset[int],
) -> list[_WorldSolidCandidate]:
    out: list[_WorldSolidCandidate] = []
    for snap in base_solids:
        if snap.solid_id in replaced_ids or snap.has_displacement or snap.owner_classname != "worldspawn":
            continue
        if is_areaportal_base_solid(snap):
            continue
        out.append(
            _WorldSolidCandidate(
                target_id=f"base_solid:{snap.solid_id}",
                source_kind="base_vmf_solid",
                brush_id=None,
                base_solid_id=snap.solid_id,
                faces=snap.faces,
                bounds_min=snap.bounds_min,
                bounds_max=snap.bounds_max,
                volume_hu3=float(snap.volume_hu3),
                is_skybox_hull=bool(snap.is_skybox_hull),
                is_areaportal_sealer=bool(snap.is_areaportal_sealer),
                label=f"Base Solid #{snap.solid_id}",
            )
        )
    for br in convex_brushes:
        if br.brush_entity_id or br.target_class != "worldspawn":
            continue
        if is_areaportal_brush(br, ent_map):
            continue
        geom = br.geometry()
        out.append(
            _WorldSolidCandidate(
                target_id=br.brush_id,
                source_kind="convex_brush",
                brush_id=br.brush_id,
                base_solid_id=br.source_base_solid_id,
                faces=br.faces,
                bounds_min=br.bounds_min,
                bounds_max=br.bounds_max,
                volume_hu3=float(geom.volume_hu3),
                is_skybox_hull=any(material_basename(f.material) in SKYBOX_TOOL_BASENAMES for f in br.faces),
                is_areaportal_sealer=False,
                label=br.label or br.brush_id,
            )
        )
    return out


def _worldspawn_envelope(
    candidates: Sequence[_WorldSolidCandidate],
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    mins_x: list[float] = []
    mins_y: list[float] = []
    mins_z: list[float] = []
    maxs_x: list[float] = []
    maxs_y: list[float] = []
    maxs_z: list[float] = []
    for c in candidates:
        mats = [material_basename(f.material) for f in c.faces]
        if all(m in NON_SEALING_TOOL_BASENAMES for m in mats):
            continue
        mins_x.append(c.bounds_min[0])
        mins_y.append(c.bounds_min[1])
        mins_z.append(c.bounds_min[2])
        maxs_x.append(c.bounds_max[0])
        maxs_y.append(c.bounds_max[1])
        maxs_z.append(c.bounds_max[2])
    if not mins_x:
        return None
    return ((min(mins_x), min(mins_y), min(mins_z)), (max(maxs_x), max(maxs_y), max(maxs_z)))


def _count_non_axial_faces(faces: Sequence[Any]) -> int:
    return sum(
        1
        for f in faces
        if max(abs(float(f.normal[0])), abs(float(f.normal[1])), abs(float(f.normal[2]))) < _AXIAL_NORMAL_MIN_DOT
    )


def _classify_sealer_protection(
    cand: _WorldSolidCandidate,
    *,
    areaportal_boxes: Sequence[tuple[str, tuple[float, float, float], tuple[float, float, float]]],
    envelope: tuple[tuple[float, float, float], tuple[float, float, float]] | None,
    tolerance_hu: float = AREAPORTAL_SEALER_TOLERANCE_HU,
) -> str | None:
    """Return protection code if *cand* is a protected sealer/control brush, else ``None``."""
    mat_bases = [material_basename(f.material) for f in cand.faces]
    bid_low = (cand.brush_id or "").lower()
    lbl_low = (cand.label or "").lower()

    # 1) Outer tools/toolsskybox capsule or world_hull walls/floor/ceiling
    if (
        cand.is_skybox_hull
        or any(m in SKYBOX_TOOL_BASENAMES for m in mat_bases)
        or bid_low.startswith(("world_hull", "cordon_skybox", "skybox_"))
        or "world_hull" in lbl_low
    ):
        return "SKYBOX_OR_WORLD_HULL"

    # 2) tools/toolshint, tools/toolsskip, or purely non-sealing control brushes
    if any(m in ("toolshint", "toolsskip") for m in mat_bases) or all(
        m in NON_SEALING_TOOL_BASENAMES for m in mat_bases
    ):
        return "HINT_SKIP_OR_CONTROL"

    # 3) Pure tools/toolsnodraw VIS blockers, buried mountain cores & 16-HU blockout_vis_sealer
    if mat_bases and all(m == "toolsnodraw" for m in mat_bases):
        return "NODRAW_VIS_SEALER"

    # 4) Worldspawn solids bordering func_areaportal / func_areaportalwindow (<= 2.0 HU)
    if cand.is_areaportal_sealer:
        return "AREAPORTAL_FRAME"
    tol = max(0.0, float(tolerance_hu))
    for _ap_key, ap_min, ap_max in areaportal_boxes:
        if aabb_overlaps(cand.bounds_min, cand.bounds_max, ap_min, ap_max, pad=tol, inclusive=True):
            return "AREAPORTAL_FRAME"

    # 5) Outer void-sealing perimeter walls / floor / ceiling (strictly axis-aligned!)
    if envelope is not None and _count_non_axial_faces(cand.faces) == 0:
        env_min, env_max = envelope
        env_span = (
            max(1.0, env_max[0] - env_min[0]),
            max(1.0, env_max[1] - env_min[1]),
            max(1.0, env_max[2] - env_min[2]),
        )
        size = (
            max(0.0, cand.bounds_max[0] - cand.bounds_min[0]),
            max(0.0, cand.bounds_max[1] - cand.bounds_min[1]),
            max(0.0, cand.bounds_max[2] - cand.bounds_min[2]),
        )
        for ax in range(3):
            touches_outer = (
                abs(cand.bounds_min[ax] - env_min[ax]) <= 32.0
                or abs(cand.bounds_max[ax] - env_max[ax]) <= 32.0
            )
            if not touches_outer:
                continue
            other = [k for k in range(3) if k != ax]
            if all(size[k] >= min(512.0, max(192.0, 0.45 * env_span[k])) for k in other):
                return "OUTER_VOID_WALL"

    return None


def _evaluate_vis_splitter(cand: _WorldSolidCandidate) -> VisSplitterFinding | None:
    """Evaluate one unprotected interior ``worldspawn`` solid for VIS-splitting defects."""
    sx = max(0.0, cand.bounds_max[0] - cand.bounds_min[0])
    sy = max(0.0, cand.bounds_max[1] - cand.bounds_min[1])
    sz = max(0.0, cand.bounds_max[2] - cand.bounds_min[2])
    d0, d1, d2 = sorted((sx, sy, sz))

    non_axial = _count_non_axial_faces(cand.faces)
    off_grid_4 = 0
    off_grid_8 = 0
    for f in cand.faces:
        nx, ny, nz = float(f.normal[0]), float(f.normal[1]), float(f.normal[2])
        if max(abs(nx), abs(ny), abs(nz)) >= _AXIAL_NORMAL_MIN_DOT:
            dist = float(f.dist)
            if abs(dist - round(dist / 4.0) * 4.0) > _OFF_GRID_4_TOL_HU:
                off_grid_4 += 1
            if abs(dist - round(dist / 8.0) * 8.0) > _OFF_GRID_8_TOL_HU:
                off_grid_8 += 1

    reasons: list[str] = []
    score = 0
    is_error = False

    if non_axial > 0:
        reasons.append(f"non_axial_faces({non_axial})")
        score += non_axial * 6 + len(cand.faces) * 2
        if non_axial >= 2:
            is_error = True

    off_grid_triggered = off_grid_4 > 0 or (off_grid_8 >= 2 and d2 <= 384.0)
    if off_grid_triggered:
        off_cnt = off_grid_4 if off_grid_4 > 0 else off_grid_8
        reasons.append(f"off_grid_planes({off_cnt})")
        score += off_cnt * 4
        if off_grid_4 >= 2:
            is_error = True
    else:
        off_cnt = 0

    is_thin_pillar = d0 <= 48.0 and d1 <= 48.0 and d2 <= 320.0
    is_trim_or_step = (d0 <= 20.0 and d1 <= 64.0 and d2 <= 256.0) or (d0 <= 12.0 and d2 <= 384.0)
    is_small_detail_vol = cand.volume_hu3 <= 262_144.0 and d2 <= 128.0
    if is_thin_pillar or is_trim_or_step or is_small_detail_vol:
        reasons.append(f"fine_detail({sx:.0f}x{sy:.0f}x{sz:.0f} HU)")
        score += 8 if (is_thin_pillar or is_trim_or_step) else 5

    if not reasons:
        return None

    cx = 0.5 * (cand.bounds_min[0] + cand.bounds_max[0])
    cy = 0.5 * (cand.bounds_min[1] + cand.bounds_max[1])
    cz = 0.5 * (cand.bounds_min[2] + cand.bounds_max[2])
    return VisSplitterFinding(
        target_id=cand.target_id,
        source_kind=cand.source_kind,
        brush_id=cand.brush_id,
        base_solid_id=cand.base_solid_id,
        severity="error" if is_error else "warning",
        estimated_portal_splits=max(2, int(score)),
        reasons=tuple(reasons),
        reason_summary=f"{cand.label}: worldspawn VIS splitter ({', '.join(reasons)}) — convert to func_detail.",
        bounds_min=cand.bounds_min,
        bounds_max=cand.bounds_max,
        center_hu=(round(cx, 2), round(cy, 2), round(cz, 2)),
        volume_hu3=float(cand.volume_hu3),
        non_axial_face_count=int(non_axial),
        off_grid_face_count=int(off_cnt),
        min_dim_hu=float(d0),
        label=cand.label,
    )


def scan_vis_splitters(
    *,
    convex_brushes: Sequence[ConvexBrush] = (),
    brush_entities: Sequence[BrushEntityRecord] = (),
    base_solids: Sequence[BaseVmfSolidSnapshot] = (),
    replaced_world_solid_ids: Sequence[int] | frozenset[int] = (),
    inspection_volumes: Sequence[InspectionVolume] = (),
    tolerance_hu: float = AREAPORTAL_SEALER_TOLERANCE_HU,
) -> VisSplitterScanReport:
    """Detect interior ``worldspawn`` VIS-splitters with 0 false positives on real sealers."""
    t0 = time.perf_counter()
    replaced = frozenset(int(s) for s in replaced_world_solid_ids)
    ent_map = brush_entities_map(brush_entities)
    ap_boxes = _collect_areaportal_aabbs(
        convex_brushes=convex_brushes,
        ent_map=ent_map,
        base_solids=base_solids,
        replaced_ids=replaced,
        inspection_volumes=inspection_volumes,
    )
    candidates = _collect_worldspawn_candidates(
        convex_brushes=convex_brushes,
        ent_map=ent_map,
        base_solids=base_solids,
        replaced_ids=replaced,
    )
    envelope = _worldspawn_envelope(candidates)

    findings: list[VisSplitterFinding] = []
    protected_cnt = 0
    for cand in candidates:
        if _classify_sealer_protection(cand, areaportal_boxes=ap_boxes, envelope=envelope, tolerance_hu=tolerance_hu) is not None:
            protected_cnt += 1
            continue
        hit = _evaluate_vis_splitter(cand)
        if hit is not None:
            findings.append(hit)

    findings.sort(key=lambda f: (-f.estimated_portal_splits, f.target_id))
    return VisSplitterScanReport(
        findings=tuple(findings),
        scanned_worldspawn_count=len(candidates),
        protected_sealer_count=protected_cnt,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def scan_vis_splitters_for_procedural(state: ProjectState) -> VisSplitterScanReport:
    """Run VIS-splitter detection on a procedural :class:`ProjectState`."""
    return scan_vis_splitters(
        convex_brushes=state.convex_brushes,
        brush_entities=getattr(state, "brush_entities", ()),
    )


def scan_vis_splitters_for_vmf(
    backend: Any,
    *,
    doc_override: VmfOverlayDocument | None = None,
) -> VisSplitterScanReport:
    """Run VIS-splitter detection on an active :class:`VmfOverlaySceneBackend`."""
    doc = doc_override if doc_override is not None else backend.overlay
    base = backend.base_data
    return scan_vis_splitters(
        convex_brushes=doc.convex_brushes,
        brush_entities=doc.brush_entities,
        base_solids=getattr(base, "base_solids", ()),
        replaced_world_solid_ids=doc.replaced_world_solid_ids,
        inspection_volumes=getattr(base, "inspection_volumes", ()),
    )


def _parse_base_solid_target_id(token: str) -> int | None:
    s = str(token or "").strip()
    if s.startswith("base_solid:"):
        s = s.split(":", 1)[1].strip()
    elif s.startswith("base:"):
        s = s.split(":", 1)[1].strip()
    elif s.startswith("#"):
        s = s[1:].strip()
    try:
        return int(s)
    except ValueError:
        return None


def build_fix_vis_splitters_procedural(
    state: ProjectState,
    *,
    target_ids: Sequence[str] | Literal["all_flagged"] = "all_flagged",
) -> VisSplitterFixResult:
    """Convert selected or all flagged procedural VIS-splitters to ``func_detail`` in 1 Undo command."""
    ent_map = brush_entities_map(getattr(state, "brush_entities", ()))
    ap_boxes = _collect_areaportal_aabbs(
        convex_brushes=state.convex_brushes,
        ent_map=ent_map,
        base_solids=(),
        replaced_ids=frozenset(),
        inspection_volumes=(),
    )
    candidates = _collect_worldspawn_candidates(
        convex_brushes=state.convex_brushes,
        ent_map=ent_map,
        base_solids=(),
        replaced_ids=frozenset(),
    )
    envelope = _worldspawn_envelope(candidates)
    cand_by_id = {c.target_id: c for c in candidates}

    if isinstance(target_ids, str) and target_ids.strip().lower() == "all_flagged":
        requested = [f.target_id for f in scan_vis_splitters_for_procedural(state).findings]
    else:
        requested = [str(t).strip() for t in target_ids if str(t).strip()]

    to_convert: set[str] = set()
    skipped: list[str] = []
    not_found: list[str] = []
    for tid in requested:
        cand = cand_by_id.get(tid)
        if cand is None:
            not_found.append(tid)
            continue
        if _classify_sealer_protection(cand, areaportal_boxes=ap_boxes, envelope=envelope) is not None:
            skipped.append(tid)
            continue
        to_convert.add(tid)

    if not to_convert:
        return VisSplitterFixResult(skipped_protected_ids=tuple(skipped), not_found_ids=tuple(not_found))

    next_brushes: list[ConvexBrush] = []
    converted: list[str] = []
    for br in state.convex_brushes:
        if br.brush_id in to_convert:
            next_brushes.append(replace(br, target_class="func_detail"))
            converted.append(br.brush_id)
        else:
            next_brushes.append(br)

    cmd = ReplaceConvexBrushes(
        brushes=tuple(next_brushes),
        brush_entities=getattr(state, "brush_entities", ()),
        summary=f"Fix {len(converted)} VIS splitter(s) -> func_detail",
    )
    return VisSplitterFixResult(
        converted_brush_ids=tuple(converted),
        skipped_protected_ids=tuple(skipped),
        not_found_ids=tuple(not_found),
        command=cmd,
    )


def build_fix_vis_splitters_vmf(
    backend: Any,
    *,
    target_ids: Sequence[str] | Literal["all_flagged"] = "all_flagged",
    doc_override: VmfOverlayDocument | None = None,
) -> VisSplitterFixResult:
    """Heal overlay & base-VMF VIS-splitters to ``func_detail`` in 1 atomic overlay step (1× Ctrl+Z)."""
    cand_doc = doc_override if doc_override is not None else backend.overlay
    base = backend.base_data
    replaced = frozenset(int(s) for s in cand_doc.replaced_world_solid_ids)
    ent_map = brush_entities_map(cand_doc.brush_entities)
    ap_boxes = _collect_areaportal_aabbs(
        convex_brushes=cand_doc.convex_brushes,
        ent_map=ent_map,
        base_solids=getattr(base, "base_solids", ()),
        replaced_ids=replaced,
        inspection_volumes=getattr(base, "inspection_volumes", ()),
    )
    candidates = _collect_worldspawn_candidates(
        convex_brushes=cand_doc.convex_brushes,
        ent_map=ent_map,
        base_solids=getattr(base, "base_solids", ()),
        replaced_ids=replaced,
    )
    envelope = _worldspawn_envelope(candidates)
    cand_by_id = {c.target_id: c for c in candidates}

    if isinstance(target_ids, str) and target_ids.strip().lower() == "all_flagged":
        requested = [f.target_id for f in scan_vis_splitters_for_vmf(backend, doc_override=cand_doc).findings]
    else:
        requested = [str(t).strip() for t in target_ids if str(t).strip()]

    overlay_to_convert: set[str] = set()
    base_to_thaw: list[int] = []
    skipped: list[str] = []
    not_found: list[str] = []

    for tid in requested:
        cand = cand_by_id.get(tid)
        if cand is None:
            sid_parsed = _parse_base_solid_target_id(tid)
            if sid_parsed is not None:
                cand = cand_by_id.get(f"base_solid:{sid_parsed}")
        if cand is None:
            not_found.append(tid)
            continue
        if _classify_sealer_protection(cand, areaportal_boxes=ap_boxes, envelope=envelope) is not None:
            skipped.append(cand.target_id)
            continue
        if cand.source_kind == "convex_brush" and cand.brush_id is not None:
            overlay_to_convert.add(cand.brush_id)
        elif cand.source_kind == "base_vmf_solid" and cand.base_solid_id is not None:
            if cand.base_solid_id not in base_to_thaw:
                base_to_thaw.append(cand.base_solid_id)

    converted_overlay: list[str] = []
    if overlay_to_convert:
        next_brushes: list[ConvexBrush] = []
        for br in cand_doc.convex_brushes:
            if br.brush_id in overlay_to_convert:
                next_brushes.append(replace(br, target_class="func_detail"))
                converted_overlay.append(br.brush_id)
            else:
                next_brushes.append(br)
        cand_doc = replace(cand_doc, convex_brushes=tuple(next_brushes))

    thawed_ids: list[int] = []
    created_ids: list[str] = []
    for sid in base_to_thaw:
        try:
            res = thaw_base_vmf_solid(
                backend,
                sid,
                allow_sealer_override=False,
                tie_to_classname="func_detail",
                doc_override=cand_doc,
            )
        except WorldBrushThawError as exc:
            if exc.code in ("AREAPORTAL_SEALER_PROTECTED", "SKYBOX_HULL_PROTECTED"):
                skipped.append(f"base_solid:{sid}")
            else:
                not_found.append(f"base_solid:{sid}")
            continue
        cand_doc = res.doc
        thawed_ids.append(sid)
        created_ids.append(res.brush.brush_id)

    changed = bool(converted_overlay or thawed_ids)
    return VisSplitterFixResult(
        converted_brush_ids=tuple(converted_overlay),
        thawed_base_solid_ids=tuple(thawed_ids),
        created_brush_ids=tuple(created_ids),
        skipped_protected_ids=tuple(skipped),
        not_found_ids=tuple(not_found),
        next_doc=cand_doc if changed else None,
    )


__all__ = [
    "AreaportalSealFinding",
    "AreaportalSealReport",
    "AreaportalSealStatus",
    "VisSplitterFinding",
    "VisSplitterFixResult",
    "VisSplitterScanReport",
    "build_fix_vis_splitters_procedural",
    "build_fix_vis_splitters_vmf",
    "scan_areaportal_seals",
    "scan_areaportal_seals_for_procedural",
    "scan_areaportal_seals_for_vmf",
    "scan_vis_splitters",
    "scan_vis_splitters_for_procedural",
    "scan_vis_splitters_for_vmf",
]
