"""Pure-core pre-compile ``func_areaportal`` / ``func_areaportalwindow`` seal guardian (Etappe 4b.1).

Strictly enforces Source Engine ``vbsp.exe`` sealing rules without invoking ``vbsp.exe``:
ONLY non-displacement ``worldspawn`` solids and other closed ``func_areaportal`` brushes
seal; ``func_detail``, displacements, ``.mprefab``s, and ``prop_static``s count as air.

Pure Python + NumPy — identical under ``MAPIRE_BACKEND=native`` and ``python``.
Zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Literal, Sequence

import numpy as np

from .brush_entities import BrushEntityRecord, brush_entities_map
from .convex_brush import ConvexBrush
from .project_state import ProjectState
from .scene.overlay import VmfOverlayDocument
from .scene.vmf_math import aabb_overlaps
from .scene.vmf_world_brush_thaw import (
    AREAPORTAL_CLASSNAMES,
    BaseVmfSolidSnapshot,
)
from .voxel_seal_grid import (
    SealingSolid,
    VoxelSealGrid,
    choose_adaptive_cell_hu,
    collect_vbsp_sealing_solids,
    is_areaportal_base_solid,
    is_areaportal_brush,
    simplify_polyline_3d,
)

AreaportalSealStatus = Literal[
    "SEALED_OK",
    "AREAPORTAL_BYPASS_LEAK",
    "AREAPORTAL_DEGENERATE_ONE_SIDED",
]


@dataclass(frozen=True)
class AreaportalSealFinding:
    """Pre-compile seal diagnostic for one ``func_areaportal`` / ``func_areaportalwindow``."""

    portal_id: str
    classname: str
    source_kind: Literal["convex_brush", "base_vmf_solid"]
    status: AreaportalSealStatus
    severity: Literal["ok", "error"]
    center_hu: tuple[float, float, float]
    portal_normal: tuple[float, float, float]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]
    message: str
    bypass_path_hu: tuple[tuple[float, float, float], ...] = ()
    gap_hint_hu: tuple[float, float, float] | None = None
    offending_detail_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "portal_id": self.portal_id,
            "classname": self.classname,
            "source_kind": self.source_kind,
            "status": self.status,
            "severity": self.severity,
            "center_hu": [round(v, 2) for v in self.center_hu],
            "portal_normal": [round(v, 4) for v in self.portal_normal],
            "bounds_min": [round(v, 2) for v in self.bounds_min],
            "bounds_max": [round(v, 2) for v in self.bounds_max],
            "message": self.message,
            "bypass_path_hu": [[round(c, 2) for c in pt] for pt in self.bypass_path_hu],
            "gap_hint_hu": [round(v, 2) for v in self.gap_hint_hu] if self.gap_hint_hu is not None else None,
            "offending_detail_ids": list(self.offending_detail_ids),
        }


@dataclass(frozen=True)
class AreaportalSealReport:
    """Aggregate pre-compile areaportal seal report."""

    findings: tuple[AreaportalSealFinding, ...] = ()
    elapsed_ms: float = 0.0

    @property
    def portal_count(self) -> int:
        return len(self.findings)

    @property
    def leak_count(self) -> int:
        return sum(1 for f in self.findings if f.status != "SEALED_OK")

    @property
    def all_sealed(self) -> bool:
        return self.leak_count == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "portal_count": self.portal_count,
            "leak_count": self.leak_count,
            "all_sealed": self.all_sealed,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "findings": [f.to_dict() for f in self.findings],
        }


@dataclass(frozen=True)
class _AreaportalTarget:
    portal_id: str
    solid_key: str
    classname: str
    source_kind: Literal["convex_brush", "base_vmf_solid"]
    solid: SealingSolid
    faces: tuple[Any, ...]


def _portal_plane_frame(
    portal: _AreaportalTarget,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Return ``(normal, u_axis, v_axis, half_thick, half_u, half_v)`` for an areaportal brush."""
    bmin = np.array(portal.solid.bounds_min, dtype=np.float64)
    bmax = np.array(portal.solid.bounds_max, dtype=np.float64)
    span = np.maximum(1.0, bmax - bmin)

    if portal.solid.is_axis_aligned_box:
        thin_axis = int(np.argmin(span))
        n = np.zeros(3, dtype=np.float64)
        n[thin_axis] = 1.0
        other = [i for i in range(3) if i != thin_axis]
        u = np.zeros(3, dtype=np.float64)
        v = np.zeros(3, dtype=np.float64)
        u[other[0]] = 1.0
        v[other[1]] = 1.0
        return n, u, v, 0.5 * float(span[thin_axis]), 0.5 * float(span[other[0]]), 0.5 * float(span[other[1]])

    best_n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    best_thick = float("inf")
    nrm_arr = portal.solid.normals
    d_arr = portal.solid.dists
    for i in range(nrm_arr.shape[0]):
        ni = nrm_arr[i]
        dots = nrm_arr @ ni
        j = int(np.argmin(dots))
        if float(dots[j]) < -0.95:
            thick = float(d_arr[i] + d_arr[j])
            if 0.0 < thick < best_thick:
                best_thick = thick
                best_n = ni
    if not math.isfinite(best_thick):
        best_thick = float(np.min(span))
    ref = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(best_n[2]) < 0.9
        else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    u = np.cross(ref, best_n)
    u /= max(1e-6, float(np.linalg.norm(u)))
    v = np.cross(best_n, u)
    v /= max(1e-6, float(np.linalg.norm(v)))
    half_u = 0.5 * float(np.sum(np.abs(u) * span))
    half_v = 0.5 * float(np.sum(np.abs(v) * span))
    return best_n, u, v, 0.5 * best_thick, half_u, half_v


def _sample_portal_side_cells(
    grid: VoxelSealGrid,
    center: np.ndarray,
    normal: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    *,
    side_sign: float,
    half_thick: float,
    half_u: float,
    half_v: float,
) -> list[tuple[int, int, int]]:
    """Find open air voxels directly adjacent to one face (``+n`` or ``-n``) of an areaportal."""
    step = grid.cell_hu
    offsets_n = (
        half_thick + 0.65 * step,
        half_thick + 1.25 * step,
        half_thick + 1.85 * step,
    )
    uv_fracs = (
        (0.0, 0.0),
        (0.35, 0.0),
        (-0.35, 0.0),
        (0.0, 0.35),
        (0.0, -0.35),
        (0.30, 0.30),
        (-0.30, -0.30),
    )
    found: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for dn in offsets_n:
        for fu, fv in uv_fracs:
            pt = center + normal * (side_sign * dn) + u_axis * (fu * half_u) + v_axis * (fv * half_v)
            cell = grid.world_to_cell((float(pt[0]), float(pt[1]), float(pt[2])))
            if cell is not None and cell not in seen and not grid.solid[cell[0], cell[1], cell[2]]:
                seen.add(cell)
                found.append(cell)
        if found:
            break
    return found


def _find_offending_detail_ids(
    path_hu: Sequence[tuple[float, float, float]],
    *,
    convex_brushes: Sequence[ConvexBrush],
    ent_map: dict[str, BrushEntityRecord],
    base_solids: Sequence[BaseVmfSolidSnapshot],
    replaced_ids: frozenset[int],
) -> tuple[str, ...]:
    """Identify non-sealing ``func_detail``/entity/displacement brushes that the bypass passes through."""
    if not path_hu:
        return ()
    offenders: list[str] = []
    seen: set[str] = set()
    for br in convex_brushes:
        if not br.brush_entity_id and br.target_class == "worldspawn":
            continue
        if is_areaportal_brush(br, ent_map):
            continue
        for pt in path_hu:
            if (
                br.bounds_min[0] - 12.0 <= pt[0] <= br.bounds_max[0] + 12.0
                and br.bounds_min[1] - 12.0 <= pt[1] <= br.bounds_max[1] + 12.0
                and br.bounds_min[2] - 12.0 <= pt[2] <= br.bounds_max[2] + 12.0
            ):
                if br.brush_id not in seen:
                    seen.add(br.brush_id)
                    offenders.append(br.brush_id)
                break
    for snap in base_solids:
        if snap.solid_id in replaced_ids:
            continue
        if snap.owner_classname == "worldspawn" and not snap.has_displacement:
            continue
        if is_areaportal_base_solid(snap):
            continue
        for pt in path_hu:
            if (
                snap.bounds_min[0] - 12.0 <= pt[0] <= snap.bounds_max[0] + 12.0
                and snap.bounds_min[1] - 12.0 <= pt[1] <= snap.bounds_max[1] + 12.0
                and snap.bounds_min[2] - 12.0 <= pt[2] <= snap.bounds_max[2] + 12.0
            ):
                tok = f"base_solid:{snap.solid_id}"
                if tok not in seen:
                    seen.add(tok)
                    offenders.append(tok)
                break
    return tuple(offenders[:8])


def _run_areaportal_grid_test(
    portal: _AreaportalTarget,
    sealing_solids: Sequence[SealingSolid],
    *,
    domain_min: tuple[float, float, float],
    domain_max: tuple[float, float, float],
    cell_hu: float,
    pad_cells: int,
    normal: np.ndarray,
    u_axis: np.ndarray,
    v_axis: np.ndarray,
    half_thick: float,
    half_u: float,
    half_v: float,
) -> tuple[str, list[tuple[float, float, float]]]:
    grid = VoxelSealGrid(domain_min, domain_max, cell_hu=cell_hu, pad_cells=pad_cells)
    for ss in sealing_solids:
        if aabb_overlaps(ss.bounds_min, ss.bounds_max, domain_min, domain_max, pad=cell_hu * 2.0, inclusive=True):
            grid.rasterize_solid(ss)
    grid.rasterize_solid(portal.solid)

    center = 0.5 * (
        np.array(portal.solid.bounds_min, dtype=np.float64)
        + np.array(portal.solid.bounds_max, dtype=np.float64)
    )
    front_cells = _sample_portal_side_cells(
        grid, center, normal, u_axis, v_axis, side_sign=1.0, half_thick=half_thick, half_u=half_u, half_v=half_v
    )
    back_cells = _sample_portal_side_cells(
        grid, center, normal, u_axis, v_axis, side_sign=-1.0, half_thick=half_thick, half_u=half_u, half_v=half_v
    )
    if not front_cells or not back_cells:
        return "AREAPORTAL_DEGENERATE_ONE_SIDED", []

    goal_mask = np.zeros((grid.nx, grid.ny, grid.nz), dtype=np.bool_)
    for bx, by, bz in back_cells:
        goal_mask[bx, by, bz] = True

    path_cells, _visited = grid.find_shortest_path(front_cells, goal_mask, max_steps=1024)
    if path_cells is None:
        return "SEALED_OK", []

    return "AREAPORTAL_BYPASS_LEAK", [grid.cell_center(ix, iy, iz) for ix, iy, iz in path_cells]


def scan_areaportal_seals(
    *,
    convex_brushes: Sequence[ConvexBrush] = (),
    brush_entities: Sequence[BrushEntityRecord] = (),
    base_solids: Sequence[BaseVmfSolidSnapshot] = (),
    replaced_world_solid_ids: Sequence[int] | frozenset[int] = (),
    extra_sealing_solids: Sequence[SealingSolid] = (),
) -> AreaportalSealReport:
    """Validate every ``func_areaportal`` / ``func_areaportalwindow`` strictly by VBSP sealing rules."""
    t0 = time.perf_counter()
    replaced = frozenset(int(s) for s in replaced_world_solid_ids)
    ent_map = brush_entities_map(brush_entities)

    all_sealing = collect_vbsp_sealing_solids(
        convex_brushes=convex_brushes,
        brush_entities=brush_entities,
        base_solids=base_solids,
        replaced_world_solid_ids=replaced,
        include_areaportals=True,
        extra_solids=extra_sealing_solids,
    )
    sealing_by_key = {s.solid_key: s for s in all_sealing}

    portals: list[_AreaportalTarget] = []
    for snap in base_solids:
        if snap.solid_id in replaced or not is_areaportal_base_solid(snap):
            continue
        key = f"base:{snap.solid_id}"
        ss = sealing_by_key.get(key)
        if ss is not None:
            portals.append(
                _AreaportalTarget(
                    portal_id=f"base_solid:{snap.solid_id}",
                    solid_key=key,
                    classname=snap.owner_classname if snap.owner_classname in AREAPORTAL_CLASSNAMES else "func_areaportal",
                    source_kind="base_vmf_solid",
                    solid=ss,
                    faces=snap.faces,
                )
            )
    for br in convex_brushes:
        if not is_areaportal_brush(br, ent_map):
            continue
        key = f"brush:{br.brush_id}"
        ss = sealing_by_key.get(key)
        if ss is not None:
            rec = ent_map.get(br.brush_entity_id) if br.brush_entity_id else None
            cname = rec.classname if rec is not None else "func_areaportal"
            portals.append(
                _AreaportalTarget(
                    portal_id=br.brush_id,
                    solid_key=key,
                    classname=cname,
                    source_kind="convex_brush",
                    solid=ss,
                    faces=br.faces,
                )
            )

    if not portals:
        return AreaportalSealReport(findings=(), elapsed_ms=(time.perf_counter() - t0) * 1000.0)

    w_min = (
        min(s.bounds_min[0] for s in all_sealing),
        min(s.bounds_min[1] for s in all_sealing),
        min(s.bounds_min[2] for s in all_sealing),
    )
    w_max = (
        max(s.bounds_max[0] for s in all_sealing),
        max(s.bounds_max[1] for s in all_sealing),
        max(s.bounds_max[2] for s in all_sealing),
    )
    w_span_max = max(w_max[0] - w_min[0], w_max[1] - w_min[1], w_max[2] - w_min[2])

    findings: list[AreaportalSealFinding] = []
    for portal in sorted(portals, key=lambda p: p.portal_id):
        n, u_ax, v_ax, half_t, half_u, half_v = _portal_plane_frame(portal)
        pmin, pmax = portal.solid.bounds_min, portal.solid.bounds_max
        center = (0.5 * (pmin[0] + pmax[0]), 0.5 * (pmin[1] + pmax[1]), 0.5 * (pmin[2] + pmax[2]))
        other_sealing = [s for s in all_sealing if s.solid_key != portal.solid_key]

        local_pad = max(320.0, min(640.0, max(half_u, half_v) * 2.5))
        loc_min = (pmin[0] - local_pad, pmin[1] - local_pad, pmin[2] - local_pad)
        loc_max = (pmax[0] + local_pad, pmax[1] + local_pad, pmax[2] + local_pad)
        covers_world = w_span_max <= 2048.0
        if covers_world:
            loc_min = (w_min[0] - 64.0, w_min[1] - 64.0, w_min[2] - 64.0)
            loc_max = (w_max[0] + 64.0, w_max[1] + 64.0, w_max[2] + 64.0)
        local_cell = choose_adaptive_cell_hu(loc_min, loc_max, min_cell_hu=16.0, max_voxels=120_000, pad_cells=1)

        status, raw_path = _run_areaportal_grid_test(
            portal,
            other_sealing,
            domain_min=loc_min,
            domain_max=loc_max,
            cell_hu=local_cell,
            pad_cells=1,
            normal=n,
            u_axis=u_ax,
            v_axis=v_ax,
            half_thick=half_t,
            half_u=half_u,
            half_v=half_v,
        )

        if status == "SEALED_OK" and not covers_world:
            macro_cell = choose_adaptive_cell_hu(w_min, w_max, min_cell_hu=32.0, max_voxels=160_000, pad_cells=2)
            m_status, m_path = _run_areaportal_grid_test(
                portal,
                other_sealing,
                domain_min=w_min,
                domain_max=w_max,
                cell_hu=macro_cell,
                pad_cells=2,
                normal=n,
                u_axis=u_ax,
                v_axis=v_ax,
                half_thick=half_t,
                half_u=half_u,
                half_v=half_v,
            )
            if m_status == "AREAPORTAL_BYPASS_LEAK":
                status, raw_path = m_status, m_path

        if status == "AREAPORTAL_DEGENERATE_ONE_SIDED":
            findings.append(
                AreaportalSealFinding(
                    portal_id=portal.portal_id,
                    classname=portal.classname,
                    source_kind=portal.source_kind,
                    status="AREAPORTAL_DEGENERATE_ONE_SIDED",
                    severity="error",
                    center_hu=center,
                    portal_normal=(float(n[0]), float(n[1]), float(n[2])),
                    bounds_min=pmin,
                    bounds_max=pmax,
                    message=f"{portal.classname} ({portal.portal_id}) has one or both faces embedded inside solid worldspawn.",
                )
            )
        elif status == "AREAPORTAL_BYPASS_LEAK":
            simp = simplify_polyline_3d(raw_path, collinear_tol_hu=1.0)
            mid_pt = simp[len(simp) // 2] if simp else center
            offenders = _find_offending_detail_ids(
                raw_path,
                convex_brushes=convex_brushes,
                ent_map=ent_map,
                base_solids=base_solids,
                replaced_ids=replaced,
            )
            off_txt = f" (passes through non-worldspawn: {', '.join(offenders)})" if offenders else ""
            findings.append(
                AreaportalSealFinding(
                    portal_id=portal.portal_id,
                    classname=portal.classname,
                    source_kind=portal.source_kind,
                    status="AREAPORTAL_BYPASS_LEAK",
                    severity="error",
                    center_hu=center,
                    portal_normal=(float(n[0]), float(n[1]), float(n[2])),
                    bounds_min=pmin,
                    bounds_max=pmax,
                    message=(
                        f"{portal.classname} ({portal.portal_id}) leaks around portal to its opposite side "
                        f"through non-worldspawn air{off_txt}."
                    ),
                    bypass_path_hu=simp,
                    gap_hint_hu=mid_pt,
                    offending_detail_ids=offenders,
                )
            )
        else:
            findings.append(
                AreaportalSealFinding(
                    portal_id=portal.portal_id,
                    classname=portal.classname,
                    source_kind=portal.source_kind,
                    status="SEALED_OK",
                    severity="ok",
                    center_hu=center,
                    portal_normal=(float(n[0]), float(n[1]), float(n[2])),
                    bounds_min=pmin,
                    bounds_max=pmax,
                    message=f"{portal.classname} ({portal.portal_id}) cleanly separates two worldspawn areas.",
                )
            )

    return AreaportalSealReport(
        findings=tuple(findings),
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def scan_areaportal_seals_for_procedural(state: ProjectState) -> AreaportalSealReport:
    """Run pre-compile areaportal seal checks on a procedural :class:`ProjectState`."""
    return scan_areaportal_seals(
        convex_brushes=state.convex_brushes,
        brush_entities=getattr(state, "brush_entities", ()),
    )


def scan_areaportal_seals_for_vmf(
    backend: Any,
    *,
    doc_override: VmfOverlayDocument | None = None,
) -> AreaportalSealReport:
    """Run pre-compile areaportal seal checks on an active :class:`VmfOverlaySceneBackend`."""
    doc = doc_override if doc_override is not None else backend.overlay
    base = backend.base_data
    return scan_areaportal_seals(
        convex_brushes=doc.convex_brushes,
        brush_entities=doc.brush_entities,
        base_solids=getattr(base, "base_solids", ()),
        replaced_world_solid_ids=doc.replaced_world_solid_ids,
    )


__all__ = [
    "AreaportalSealFinding",
    "AreaportalSealReport",
    "AreaportalSealStatus",
    "scan_areaportal_seals",
    "scan_areaportal_seals_for_procedural",
    "scan_areaportal_seals_for_vmf",
]
