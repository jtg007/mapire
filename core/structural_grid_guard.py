"""Pure-core structural grid discipline for ``worldspawn`` brushes (Blank VMF Stage 1B).

Prevents off-grid floating-point drift and non-90-degree rotation micro-leaks in
``vbsp.exe`` when building structural ``worldspawn`` geometry from scratch:
- Supported structural grid steps: ``16``, ``32``, ``64`` HU (default ``16 HU`` in
  Blank VMF mode so standard 16-HU interior walls snap cleanly without off-grid drift).
- ``func_detail`` brushes and brushes bound to brush entities remain freely positionable
  and rotatable.
- Callers may explicitly opt out per step via ``allow_off_grid_worldspawn=True`` or
  override the step grid via ``grid_snap_hu=16|32|64``.

Pure Python — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from .convex_brush import ConvexBrush

VALID_STRUCTURAL_GRID_HU: tuple[int, ...] = (16, 32, 64)
DEFAULT_BLANK_VMF_GRID_HU: int = 16


class StructuralGridError(ValueError):
    """Structured validation error raised when a structural brush violates grid rules."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)


def normalize_structural_grid_hu(raw: Any) -> int | None:
    """Validate and normalize *raw* to ``16``, ``32``, ``64``, or ``None`` (disabled)."""
    if raw is None or raw is False or str(raw).strip() == "":
        return None
    if isinstance(raw, bool):
        return DEFAULT_BLANK_VMF_GRID_HU
    try:
        val = int(round(float(raw)))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid structural_grid_hu {raw!r}; expected one of {VALID_STRUCTURAL_GRID_HU} or null."
        ) from exc
    if val == 0:
        return None
    if val not in VALID_STRUCTURAL_GRID_HU:
        raise ValueError(
            f"Unsupported structural_grid_hu={val}; expected one of {VALID_STRUCTURAL_GRID_HU} HU."
        )
    return val


def snap_value_to_grid(val: float, grid_hu: int) -> float:
    """Snap a scalar coordinate in HU onto the nearest multiple of *grid_hu*."""
    step = float(grid_hu)
    snapped = round(float(val) / step) * step
    return 0.0 if abs(snapped) < 1e-9 else float(snapped)


def snap_positive_span_to_grid(val: float, grid_hu: int) -> float:
    """Snap a positive dimension/thickness onto a multiple of *grid_hu* (minimum ``grid_hu``)."""
    step = float(grid_hu)
    snapped = round(float(val) / step) * step
    return float(max(step, snapped))


def snap_nonzero_delta_to_grid(val: float, grid_hu: int) -> float:
    """Snap a signed displacement delta onto *grid_hu*, preserving non-zero direction."""
    f = float(val)
    if abs(f) <= 1e-9:
        return 0.0
    step = float(grid_hu)
    mag = max(step, round(abs(f) / step) * step)
    return float(math.copysign(mag, f))


def snap_vec3_to_grid(vec: Sequence[float], grid_hu: int) -> list[float]:
    """Snap a 3D vector ``[x, y, z]`` onto *grid_hu*."""
    return [
        snap_value_to_grid(float(vec[0]), grid_hu),
        snap_value_to_grid(float(vec[1]), grid_hu),
        snap_value_to_grid(float(vec[2]), grid_hu),
    ]


def snap_bounds_to_grid(
    bmin: Sequence[float],
    bmax: Sequence[float],
    grid_hu: int,
) -> tuple[list[float], list[float]]:
    """Snap an axis-aligned bounding box onto *grid_hu*, guaranteeing thickness >= *grid_hu*."""
    smin: list[float] = []
    smax: list[float] = []
    step = float(grid_hu)
    for i in range(3):
        lo = min(float(bmin[i]), float(bmax[i]))
        hi = max(float(bmin[i]), float(bmax[i]))
        slo = snap_value_to_grid(lo, grid_hu)
        shi = snap_value_to_grid(hi, grid_hu)
        if shi <= slo:
            shi = slo + step
        smin.append(slo)
        smax.append(shi)
    return smin, smax


def is_right_angle_deg(angle_deg: float, *, tol_deg: float = 1e-3) -> bool:
    """Return ``True`` iff *angle_deg* is a multiple of 90 degrees within *tol_deg*."""
    rem = abs(float(angle_deg)) % 90.0
    return rem <= tol_deg or abs(90.0 - rem) <= tol_deg


def is_cardinal_axis(vec: Sequence[float], *, tol: float = 1e-4) -> bool:
    """Return ``True`` iff 3D vector *vec* aligns with ``±X``, ``±Y``, or ``±Z``."""
    if len(vec) != 3:
        return False
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    norm = math.sqrt(x * x + y * y + z * z)
    if norm <= 1e-9:
        return False
    comps = sorted((abs(x) / norm, abs(y) / norm, abs(z) / norm))
    return comps[0] <= tol and comps[1] <= tol and abs(comps[2] - 1.0) <= tol


def _as_vec3_list(raw: Any) -> list[float] | None:
    if isinstance(raw, Mapping):
        if "x" in raw and "y" in raw:
            return [float(raw["x"]), float(raw["y"]), float(raw.get("z", 0.0))]
        return None
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        return [float(raw[0]), float(raw[1]), float(raw[2])]
    return None


def _is_worldspawn_structural(
    op: str,
    step: Mapping[str, Any],
    target_brush: ConvexBrush | None,
) -> bool:
    if op == "create_convex_brush":
        tc = str(step.get("target_class") or step.get("structural_role") or "func_detail").strip().lower()
        return tc == "worldspawn"
    if op == "update_convex_brush":
        if target_brush is not None and target_brush.brush_entity_id:
            return False
        raw_tc = step.get("target_class")
        if raw_tc is not None:
            return str(raw_tc).strip().lower() == "worldspawn"
        return target_brush is not None and target_brush.target_class == "worldspawn"
    return (
        target_brush is not None
        and target_brush.target_class == "worldspawn"
        and not target_brush.brush_entity_id
    )


def _check_worldspawn_rotation(angles_deg: Sequence[float], *, field_name: str, grid_hu: int) -> None:
    for ang in angles_deg:
        if not is_right_angle_deg(ang):
            raise StructuralGridError(
                "OFF_GRID_WORLDSPAWN_ROTATION",
                f"Structural worldspawn brush rejected non-90° {field_name}={ang:g}° "
                f"(active structural_grid_hu={grid_hu}). Snap worldspawn sealers to 90° angles, "
                "use grid-snapped 'points' for integer 45° walls, set target_class='func_detail' "
                "for angled detail geometry, or pass allow_off_grid_worldspawn=True to override.",
            )


def enforce_structural_grid_on_brush_step(
    op: str,
    step: Mapping[str, Any],
    *,
    grid_hu: int | None,
    target_brush: ConvexBrush | None = None,
) -> dict[str, Any]:
    """Enforce structural ``worldspawn`` grid snapping & rotation guard on one brush batch step.

    Returns a normalized shallow copy of *step* ready for standard brush builders.
    """
    if bool(step.get("allow_off_grid_worldspawn", False)):
        return dict(step)

    if "grid_snap_hu" in step and step["grid_snap_hu"] is not None:
        try:
            eff_grid = normalize_structural_grid_hu(step["grid_snap_hu"])
        except ValueError as exc:
            raise StructuralGridError("INVALID_STRUCTURAL_GRID", str(exc)) from exc
    else:
        eff_grid = grid_hu

    if eff_grid is None or not _is_worldspawn_structural(op, step, target_brush):
        return dict(step)

    out = dict(step)

    if op == "create_convex_brush":
        if "yaw" in out or "yaw_degrees" in out:
            yaw_val = float(out.get("yaw", out.get("yaw_degrees", 0.0)))
            _check_worldspawn_rotation((yaw_val,), field_name="yaw_degrees", grid_hu=eff_grid)
        for ax_key in ("u_axis", "v_axis", "w_axis"):
            if out.get(ax_key) is not None:
                ax_vec = _as_vec3_list(out[ax_key])
                if ax_vec is None or not is_cardinal_axis(ax_vec):
                    raise StructuralGridError(
                        "OFF_GRID_WORLDSPAWN_ROTATION",
                        f"Structural worldspawn brush rejected non-cardinal {ax_key}={out[ax_key]!r} "
                        f"(active structural_grid_hu={eff_grid}). Use axis-aligned worldspawn sealers "
                        "or target_class='func_detail' for angled geometry.",
                    )

        min_key = "bounds_min" if "bounds_min" in out else ("min_xyz" if "min_xyz" in out else None)
        max_key = "bounds_max" if "bounds_max" in out else ("max_xyz" if "max_xyz" in out else None)
        if min_key is not None and max_key is not None and out[min_key] is not None and out[max_key] is not None:
            v_min = _as_vec3_list(out[min_key])
            v_max = _as_vec3_list(out[max_key])
            if v_min is not None and v_max is not None:
                smin, smax = snap_bounds_to_grid(v_min, v_max, eff_grid)
                out[min_key] = smin
                out[max_key] = smax

        if out.get("points") is not None and isinstance(out["points"], (list, tuple)):
            snapped_pts: list[list[float]] = []
            for pt in out["points"]:
                pv = _as_vec3_list(pt)
                if pv is not None:
                    snapped_pts.append(snap_vec3_to_grid(pv, eff_grid))
                else:
                    snapped_pts.append(pt)  # type: ignore[arg-type]
            out["points"] = snapped_pts

        if out.get("origin") is not None:
            ov = _as_vec3_list(out["origin"])
            if ov is not None:
                out["origin"] = snap_vec3_to_grid(ov, eff_grid)
        if out.get("center") is not None:
            cv = _as_vec3_list(out["center"])
            if cv is not None:
                out["center"] = snap_vec3_to_grid(cv, eff_grid)
        if out.get("size_hu") is not None:
            sv = _as_vec3_list(out["size_hu"])
            if sv is not None:
                out["size_hu"] = [snap_positive_span_to_grid(c, eff_grid) for c in sv]
        for dim_key in ("length_hu", "length_u", "width_hu", "width_v", "height_hu", "height_w"):
            if out.get(dim_key) is not None:
                out[dim_key] = snap_positive_span_to_grid(float(out[dim_key]), eff_grid)
        return out

    if op == "update_convex_brush":
        if out.get("rotate") is not None:
            rv = _as_vec3_list(out["rotate"])
            if rv is not None:
                _check_worldspawn_rotation(rv, field_name="rotate", grid_hu=eff_grid)
        for tr_key in ("translate", "delta_xyz"):
            if out.get(tr_key) is not None:
                tv = _as_vec3_list(out[tr_key])
                if tv is not None:
                    out[tr_key] = snap_vec3_to_grid(tv, eff_grid)
        if out.get("pivot") is not None:
            pv = _as_vec3_list(out["pivot"])
            if pv is not None:
                out["pivot"] = snap_vec3_to_grid(pv, eff_grid)
        return out

    if op == "push_pull_brush_face":
        if out.get("delta_hu") is not None:
            out["delta_hu"] = snap_nonzero_delta_to_grid(float(out["delta_hu"]), eff_grid)
        return out

    if op == "deform_brush_edge_or_vertices":
        if out.get("delta_xyz") is not None:
            dv = _as_vec3_list(out["delta_xyz"])
            if dv is not None:
                out["delta_xyz"] = snap_vec3_to_grid(dv, eff_grid)
        if isinstance(out.get("moved_vertices"), Mapping):
            snapped_mv: dict[Any, Any] = {}
            for k, v in out["moved_vertices"].items():
                vv = _as_vec3_list(v)
                snapped_mv[k] = snap_vec3_to_grid(vv, eff_grid) if vv is not None else v
            out["moved_vertices"] = snapped_mv
        return out

    if op == "clip_convex_brush":
        if out.get("plane_point") is not None:
            pp = _as_vec3_list(out["plane_point"])
            if pp is not None:
                out["plane_point"] = snap_vec3_to_grid(pp, eff_grid)
        return out

    if op == "hollow_convex_brush":
        if out.get("wall_thickness_hu") is not None:
            out["wall_thickness_hu"] = snap_positive_span_to_grid(float(out["wall_thickness_hu"]), eff_grid)
        return out

    if op == "punch_brush_opening":
        for k in ("width_hu", "height_hu"):
            if out.get(k) is not None:
                out[k] = snap_positive_span_to_grid(float(out[k]), eff_grid)
        if out.get("sill_offset_hu") is not None:
            out["sill_offset_hu"] = snap_value_to_grid(float(out["sill_offset_hu"]), eff_grid)
        return out

    return out


__all__ = [
    "DEFAULT_BLANK_VMF_GRID_HU",
    "StructuralGridError",
    "VALID_STRUCTURAL_GRID_HU",
    "enforce_structural_grid_on_brush_step",
    "is_cardinal_axis",
    "is_right_angle_deg",
    "normalize_structural_grid_hu",
    "snap_bounds_to_grid",
    "snap_nonzero_delta_to_grid",
    "snap_positive_span_to_grid",
    "snap_value_to_grid",
    "snap_vec3_to_grid",
]
