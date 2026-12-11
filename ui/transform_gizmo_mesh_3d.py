"""OpenGL 3.3 vertex-buffer geometry and shaders for the 3D Transform Gizmo.

Pure structural extraction from ``ui/transform_gizmo_3d.py`` so both modules
stay comfortably below the 1,000-line ratchet with zero ``source.*`` or
``tools.*`` imports.
"""

from __future__ import annotations

import math

import numpy as np

from core.scene.transform_gizmo import (
    AXIS_LENGTH_FRAC,
    CENTER_RADIUS_FRAC,
    PLANE_MAX_FRAC,
    PLANE_MIN_FRAC,
    RING_RADIUS_FRAC,
    GizmoHandle,
    GizmoMode,
)

GIZMO_VERT_SRC = """#version 330 core
layout(location = 0) in vec3 aLocalPos;
layout(location = 1) in vec3 aLocalNormal;
layout(location = 2) in vec4 aColorAlpha;

uniform mat4 uMVP;
uniform vec3 uPivot;
uniform float uScale;
uniform float uOutlineExpand;

out vec3 vNormal;
out vec4 vColorAlpha;
out vec3 vWorldPos;

void main() {
    vec3 nLocal = normalize(aLocalNormal);
    vec3 wp = uPivot + (aLocalPos + nLocal * uOutlineExpand) * uScale;
    vWorldPos = wp;
    vNormal = nLocal;
    vColorAlpha = aColorAlpha;
    gl_Position = uMVP * vec4(wp, 1.0);
}
"""

GIZMO_FRAG_SRC = """#version 330 core
in vec3 vNormal;
in vec4 vColorAlpha;
in vec3 vWorldPos;

uniform vec3 uEyePos;
uniform float uOutlineExpand;
uniform vec4 uOutlineColor;

out vec4 FragColor;

void main() {
    if (uOutlineExpand > 0.0001) {
        FragColor = uOutlineColor;
        return;
    }
    vec3 n = normalize(vNormal);
    vec3 v = normalize(uEyePos - vWorldPos);
    // Satin anodized-aluminum UE5/Blender-4 studio shading (solid tactile form + subtle specular band)
    vec3 keyDir = normalize(vec3(0.42, 0.48, 0.77));
    vec3 halfDir = normalize(keyDir + v);
    float ndl = abs(dot(n, keyDir));
    float viewLit = clamp(abs(dot(n, v)), 0.0, 1.0);
    float spec = pow(max(abs(dot(n, halfDir)), 0.0), 22.0) * 0.24;
    float edgeWeight = mix(0.84, 1.0, pow(viewLit, 0.45));
    float shade = (0.72 + 0.24 * ndl + 0.08 * viewLit) * edgeWeight;
    vec3 col = clamp(vColorAlpha.rgb * shade + vec3(spec), 0.0, 1.0);
    FragColor = vec4(col, vColorAlpha.a);
}
"""

# Satin anodized-metal Triple-A studio palette (pops cleanly inside its obsidian studio outline)
_BASE_COLORS: dict[str, tuple[float, float, float]] = {
    "x": (0.90, 0.32, 0.34),
    "y": (0.30, 0.78, 0.48),
    "z": (0.36, 0.64, 0.94),
    "xy": (0.46, 0.70, 0.94),
    "xz": (0.36, 0.78, 0.52),
    "yz": (0.90, 0.38, 0.40),
    "rot_x": (0.88, 0.34, 0.36),
    "rot_y": (0.32, 0.76, 0.48),
    "rot_z": (0.38, 0.68, 0.96),
    "center_normal": (0.78, 0.82, 0.88),
}
_HOVER_COLORS: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.52, 0.52),
    "y": (0.52, 0.94, 0.66),
    "z": (0.58, 0.82, 1.0),
    "xy": (0.64, 0.85, 1.0),
    "xz": (0.56, 0.94, 0.70),
    "yz": (1.0, 0.54, 0.54),
    "rot_x": (1.0, 0.54, 0.54),
    "rot_y": (0.56, 0.94, 0.70),
    "rot_z": (0.64, 0.85, 1.0),
    "center_normal": (0.50, 0.92, 0.98),
}
_ACTIVE_GOLD: tuple[float, float, float] = (0.98, 0.80, 0.30)
_NORMAL_SNAP_CYAN: tuple[float, float, float] = (0.36, 0.86, 0.94)
_PIVOT_GRAPHITE: tuple[float, float, float] = (0.68, 0.73, 0.80)


def _append_cylinder(
    rows: list[tuple[float, ...]],
    p0: np.ndarray,
    p1: np.ndarray,
    r0: float,
    r1: float,
    rgba: tuple[float, float, float, float],
    *,
    segs: int = 14,
) -> None:
    d = p1 - p0
    length = float(np.linalg.norm(d))
    if length <= 1e-6:
        return
    ax = d / length
    ref = np.array((0.0, 0.0, 1.0), dtype=np.float64) if abs(ax[2]) < 0.9 else np.array((1.0, 0.0, 0.0), dtype=np.float64)
    u = np.cross(ax, ref)
    u = u / max(float(np.linalg.norm(u)), 1e-8)
    v = np.cross(ax, u)
    cr, cg, cb, ca = rgba
    for i in range(segs):
        a0 = (2.0 * math.pi * i) / segs
        a1 = (2.0 * math.pi * (i + 1)) / segs
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        n0 = u * c0 + v * s0
        n1 = u * c1 + v * s1
        q00 = p0 + n0 * r0
        q01 = p0 + n1 * r0
        q10 = p1 + n0 * r1
        q11 = p1 + n1 * r1
        if r0 > 1e-5:
            rows.append((q00[0], q00[1], q00[2], n0[0], n0[1], n0[2], cr, cg, cb, ca))
            rows.append((q01[0], q01[1], q01[2], n1[0], n1[1], n1[2], cr, cg, cb, ca))
            rows.append((q11[0], q11[1], q11[2], n1[0], n1[1], n1[2], cr, cg, cb, ca))
        if r1 > 1e-5 or r0 > 1e-5:
            rows.append((q00[0], q00[1], q00[2], n0[0], n0[1], n0[2], cr, cg, cb, ca))
            rows.append((q11[0], q11[1], q11[2], n1[0], n1[1], n1[2], cr, cg, cb, ca))
            rows.append((q10[0], q10[1], q10[2], n0[0], n0[1], n0[2], cr, cg, cb, ca))


def _append_torus_ring(
    rows: list[tuple[float, ...]],
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    n_ax: np.ndarray,
    radius: float,
    tube_r: float,
    rgba: tuple[float, float, float, float],
    *,
    major_segs: int = 72,
    minor_segs: int = 12,
    normal_flatten: float = 0.68,
) -> None:
    """Append a smooth architectural bezel-ring torus (slightly flatter along normal like a machined dial)."""
    cr, cg, cb, ca = rgba
    r_rad = float(tube_r)
    r_nrm = float(tube_r) * float(normal_flatten)
    for i in range(major_segs):
        t0 = (2.0 * math.pi * i) / major_segs
        t1 = (2.0 * math.pi * (i + 1)) / major_segs
        rad0 = u_ax * math.cos(t0) + v_ax * math.sin(t0)
        rad1 = u_ax * math.cos(t1) + v_ax * math.sin(t1)
        c0 = rad0 * radius
        c1 = rad1 * radius
        for j in range(minor_segs):
            p0 = (2.0 * math.pi * j) / minor_segs
            p1 = (2.0 * math.pi * (j + 1)) / minor_segs
            cp0, sp0 = math.cos(p0), math.sin(p0)
            cp1, sp1 = math.cos(p1), math.sin(p1)
            n00 = rad0 * cp0 + n_ax * sp0
            n01 = rad0 * cp1 + n_ax * sp1
            n10 = rad1 * cp0 + n_ax * sp0
            n11 = rad1 * cp1 + n_ax * sp1
            v00 = c0 + rad0 * (cp0 * r_rad) + n_ax * (sp0 * r_nrm)
            v01 = c0 + rad0 * (cp1 * r_rad) + n_ax * (sp1 * r_nrm)
            v10 = c1 + rad1 * (cp0 * r_rad) + n_ax * (sp0 * r_nrm)
            v11 = c1 + rad1 * (cp1 * r_rad) + n_ax * (sp1 * r_nrm)
            rows.append((v00[0], v00[1], v00[2], n00[0], n00[1], n00[2], cr, cg, cb, ca))
            rows.append((v10[0], v10[1], v10[2], n10[0], n10[1], n10[2], cr, cg, cb, ca))
            rows.append((v11[0], v11[1], v11[2], n11[0], n11[1], n11[2], cr, cg, cb, ca))
            rows.append((v00[0], v00[1], v00[2], n00[0], n00[1], n00[2], cr, cg, cb, ca))
            rows.append((v11[0], v11[1], v11[2], n11[0], n11[1], n11[2], cr, cg, cb, ca))
            rows.append((v01[0], v01[1], v01[2], n01[0], n01[1], n01[2], cr, cg, cb, ca))


def _append_ring_ticks(
    rows: list[tuple[float, ...]],
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    radius: float,
    rgb: tuple[float, float, float],
    alpha: float,
    *,
    minor_ticks: bool = False,
) -> None:
    """Append machined inward cardinal (90°), 45°, and optional 15° compass ticks on a rotation ring."""
    cr, cg, cb = rgb
    step = 15 if minor_ticks else 90
    for deg in range(0, 360, step):
        is_cardinal = (deg % 90) == 0
        is_diag = (deg % 45) == 0
        rad = math.radians(float(deg))
        rdir = u_ax * math.cos(rad) + v_ax * math.sin(rad)
        inner = radius - (0.072 if is_cardinal else (0.048 if is_diag else 0.026))
        outer = radius - 0.008
        thick = 0.0068 if is_cardinal else (0.0048 if is_diag else 0.0032)
        tick_a = alpha if is_cardinal else (alpha * 0.88 if is_diag else alpha * 0.68)
        _append_cylinder(rows, rdir * inner, rdir * outer, thick, thick, (cr, cg, cb, tick_a), segs=6)


def _append_rotation_arc_wedge(
    rows_opaque: list[tuple[float, ...]],
    rows_trans: list[tuple[float, ...]],
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    n_ax: np.ndarray,
    radius: float,
    start_deg: float,
    delta_deg: float,
) -> None:
    """Render translucent gold angle-sweep sector + start/current reference needles during rotation."""
    r0 = math.radians(float(start_deg))
    r1 = math.radians(float(start_deg + delta_deg))
    d0 = u_ax * math.cos(r0) + v_ax * math.sin(r0)
    d1 = u_ax * math.cos(r1) + v_ax * math.sin(r1)
    origin = np.zeros(3, dtype=np.float64)
    _append_cylinder(rows_trans, origin, d0 * (radius * 0.96), 0.0045, 0.0045, (0.85, 0.88, 0.94, 0.55), segs=6)
    _append_cylinder(rows_opaque, origin, d1 * (radius * 0.98), 0.0068, 0.0068, (*_ACTIVE_GOLD, 1.0), segs=8)
    if abs(delta_deg) < 0.25:
        return
    segs = max(6, min(48, int(abs(delta_deg) / 4.0) + 1))
    cr, cg, cb = _ACTIVE_GOLD
    inner_r = radius * 0.95
    for i in range(segs):
        a0 = r0 + (r1 - r0) * (i / segs)
        a1 = r0 + (r1 - r0) * ((i + 1) / segs)
        p0 = (u_ax * math.cos(a0) + v_ax * math.sin(a0)) * inner_r
        p1 = (u_ax * math.cos(a1) + v_ax * math.sin(a1)) * inner_r
        for pt in (origin, p0, p1):
            rows_trans.append((pt[0], pt[1], pt[2], n_ax[0], n_ax[1], n_ax[2], cr, cg, cb, 0.28))


def _append_sphere(
    rows: list[tuple[float, ...]],
    radius: float,
    rgba: tuple[float, float, float, float],
    *,
    rings: int = 10,
    sectors: int = 18,
) -> None:
    cr, cg, cb, ca = rgba
    for i in range(rings):
        phi0 = -0.5 * math.pi + (math.pi * i) / rings
        phi1 = -0.5 * math.pi + (math.pi * (i + 1)) / rings
        cp0, sp0 = math.cos(phi0), math.sin(phi0)
        cp1, sp1 = math.cos(phi1), math.sin(phi1)
        for j in range(sectors):
            th0 = (2.0 * math.pi * j) / sectors
            th1 = (2.0 * math.pi * (j + 1)) / sectors
            ct0, st0 = math.cos(th0), math.sin(th0)
            ct1, st1 = math.cos(th1), math.sin(th1)
            n00 = (cp0 * ct0, cp0 * st0, sp0)
            n10 = (cp0 * ct1, cp0 * st1, sp0)
            n11 = (cp1 * ct1, cp1 * st1, sp1)
            n01 = (cp1 * ct0, cp1 * st0, sp1)
            for a, b, c in ((n00, n10, n11), (n00, n11, n01)):
                for n in (a, b, c):
                    rows.append((n[0] * radius, n[1] * radius, n[2] * radius, n[0], n[1], n[2], cr, cg, cb, ca))


def _append_plane_handle(
    rows_opaque: list[tuple[float, ...]],
    rows_trans: list[tuple[float, ...]],
    u_ax: np.ndarray,
    v_ax: np.ndarray,
    n_ax: np.ndarray,
    rgb: tuple[float, float, float],
    *,
    highlighted: bool,
    dimmed: bool,
) -> None:
    lo, hi = PLANE_MIN_FRAC, PLANE_MAX_FRAC
    p00 = u_ax * lo + v_ax * lo
    p10 = u_ax * hi + v_ax * lo
    p11 = u_ax * hi + v_ax * hi
    p01 = u_ax * lo + v_ax * hi
    fill_a = 0.03 if dimmed else (0.30 if highlighted else 0.09)
    cr, cg, cb = rgb
    for a, b, c in ((p00, p10, p11), (p00, p11, p01)):
        for pt in (a, b, c):
            rows_trans.append((pt[0], pt[1], pt[2], n_ax[0], n_ax[1], n_ax[2], cr, cg, cb, fill_a))
    rib_r = 0.0095 if highlighted else 0.0052
    rib_a = 0.22 if dimmed else (0.98 if highlighted else 0.56)
    rib_rows = rows_opaque if highlighted else rows_trans
    boost = 1.12 if highlighted else 0.90
    rib_rgba = (min(1.0, cr * boost), min(1.0, cg * boost), min(1.0, cb * boost), rib_a)
    _append_cylinder(rib_rows, p10, p11, rib_r, rib_r, rib_rgba, segs=6)
    _append_cylinder(rib_rows, p01, p11, rib_r, rib_r, rib_rgba, segs=6)


def build_transform_gizmo_vertices(
    *,
    mode: GizmoMode = "universal",
    hover_handle: GizmoHandle | None = None,
    active_handle: GizmoHandle | None = None,
    normal_snap_enabled: bool = False,
    allowed_handles: frozenset[GizmoHandle] | None = None,
    rotation_arc: tuple[GizmoHandle, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build unit-scale ``(opaque_verts, translucent_verts)`` ``(N, 10)`` float32 arrays for the 3D gizmo."""
    opaque: list[tuple[float, ...]] = []
    trans: list[tuple[float, ...]] = []

    def _ok(h: GizmoHandle) -> bool:
        return allowed_handles is None or h in allowed_handles

    def _dimmed(h: GizmoHandle) -> bool:
        return active_handle is not None and active_handle != h

    def _color_for(h: GizmoHandle) -> tuple[float, float, float]:
        if active_handle == h:
            return _ACTIVE_GOLD
        if _dimmed(h):
            r, g, b = _BASE_COLORS[h]
            return (r * 0.45, g * 0.45, b * 0.45)
        if hover_handle == h:
            return _HOVER_COLORS[h]
        if h == "center_normal" and normal_snap_enabled:
            return _NORMAL_SNAP_CYAN
        return _BASE_COLORS[h]

    show_move = mode in ("universal", "move")
    show_rotate = mode in ("universal", "rotate")

    if _ok("center_normal"):
        c_rgb = _color_for("center_normal")
        c_hi = active_handle == "center_normal" or hover_handle == "center_normal"
        c_rad = CENTER_RADIUS_FRAC * (0.58 if c_hi else 0.44)
        c_rows = trans if _dimmed("center_normal") else opaque
        _append_sphere(c_rows, c_rad, (*c_rgb, 0.34 if _dimmed("center_normal") else 1.0))
    else:
        _append_sphere(opaque, 0.044, (*_PIVOT_GRAPHITE, 1.0), rings=10, sectors=16)

    if show_move:
        axes: tuple[tuple[GizmoHandle, np.ndarray], ...] = (
            ("x", np.array((1.0, 0.0, 0.0), dtype=np.float64)),
            ("y", np.array((0.0, 1.0, 0.0), dtype=np.float64)),
            ("z", np.array((0.0, 0.0, 1.0), dtype=np.float64)),
        )
        for ah, ax in axes:
            if not _ok(ah):
                continue
            hi = active_handle == ah or hover_handle == ah
            dim = _dimmed(ah)
            rgb = _color_for(ah)
            rows = trans if dim else opaque
            alpha = 0.30 if dim else 1.0
            shaft_r = 0.020 if hi else 0.0145
            cone_r = 0.058 if hi else 0.046
            shaft_end = AXIS_LENGTH_FRAC - 0.215
            _append_cylinder(rows, ax * 0.13, ax * shaft_end, shaft_r, shaft_r, (*rgb, alpha), segs=14)
            _append_cylinder(rows, ax * shaft_end, ax * AXIS_LENGTH_FRAC, cone_r, 0.001, (*rgb, alpha), segs=22)
            _append_cylinder(rows, ax * (shaft_end - 0.008), ax * shaft_end, shaft_r, cone_r, (*rgb, alpha), segs=22)
            if active_handle == ah:
                _append_cylinder(trans, -ax * 6.0, ax * 6.0, 0.006, 0.006, (*_ACTIVE_GOLD, 0.42), segs=6)

        planes: tuple[tuple[GizmoHandle, np.ndarray, np.ndarray, np.ndarray], ...] = (
            ("xy", np.array((1.0, 0.0, 0.0)), np.array((0.0, 1.0, 0.0)), np.array((0.0, 0.0, 1.0))),
            ("xz", np.array((1.0, 0.0, 0.0)), np.array((0.0, 0.0, 1.0)), np.array((0.0, 1.0, 0.0))),
            ("yz", np.array((0.0, 1.0, 0.0)), np.array((0.0, 0.0, 1.0)), np.array((1.0, 0.0, 0.0))),
        )
        for ph, u_ax, v_ax, n_ax in planes:
            if not _ok(ph):
                continue
            _append_plane_handle(
                opaque,
                trans,
                u_ax,
                v_ax,
                n_ax,
                _color_for(ph),
                highlighted=(active_handle == ph or hover_handle == ph),
                dimmed=_dimmed(ph),
            )

    if show_rotate:
        rings: tuple[tuple[GizmoHandle, np.ndarray, np.ndarray, np.ndarray], ...] = (
            ("rot_x", np.array((0.0, 1.0, 0.0)), np.array((0.0, 0.0, 1.0)), np.array((1.0, 0.0, 0.0))),
            ("rot_y", np.array((0.0, 0.0, 1.0)), np.array((1.0, 0.0, 0.0)), np.array((0.0, 1.0, 0.0))),
            ("rot_z", np.array((1.0, 0.0, 0.0)), np.array((0.0, 1.0, 0.0)), np.array((0.0, 0.0, 1.0))),
        )
        single_ring = sum(1 for rh, *_ in rings if _ok(rh)) == 1
        for rh, u_ax, v_ax, n_ax in rings:
            if not _ok(rh):
                continue
            hi = active_handle == rh or hover_handle == rh
            dim = _dimmed(rh)
            rgb = _color_for(rh)
            tube_r = 0.022 if hi else (0.0175 if (mode == "rotate" or single_ring) else 0.0145)
            rows = trans if dim else opaque
            alpha = 0.28 if dim else (0.98 if hi or mode == "rotate" or single_ring else 0.92)
            _append_torus_ring(rows, u_ax, v_ax, n_ax, RING_RADIUS_FRAC, tube_r, (*rgb, alpha), major_segs=72, minor_segs=12)
            _append_ring_ticks(
                rows,
                u_ax,
                v_ax,
                RING_RADIUS_FRAC,
                rgb,
                alpha,
                minor_ticks=(hi or single_ring),
            )
            if rotation_arc is not None and rotation_arc[0] == rh:
                _append_rotation_arc_wedge(opaque, trans, u_ax, v_ax, n_ax, RING_RADIUS_FRAC, rotation_arc[1], rotation_arc[2])

    op_arr = np.asarray(opaque, dtype=np.float32) if opaque else np.zeros((0, 10), dtype=np.float32)
    tr_arr = np.asarray(trans, dtype=np.float32) if trans else np.zeros((0, 10), dtype=np.float32)
    return op_arr, tr_arr


__all__ = [
    "GIZMO_FRAG_SRC",
    "GIZMO_VERT_SRC",
    "build_transform_gizmo_vertices",
]
