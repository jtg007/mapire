"""Pure-core Valve-220 UV projection, Texture-Lock transforms, and tool-texture physics classification.

Provides mathematically watertight half-space face specifications (:class:`BrushFaceSpec`),
canonical Valve-220 ``uaxis``/``vaxis`` defaults (world-aligned & face-aligned), strict
non-collinearity validation, exact Texture-Lock transforms under translation, rotation, and
mirror reflection, VBSP 126-luxel lightmap protection, and Source collision/tool classification.

Pure Python + NumPy only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any, Literal, Mapping, Sequence

import numpy as np

MIN_LIGHTMAP_SCALE: int = 4
MAX_LIGHTMAP_SCALE: int = 256
VBSP_MAX_DISP_LIGHTMAP_DIM: int = 124

BrushPhysicsClass = Literal["solid", "player_only", "nonsolid"]
UvAlignMode = Literal["world", "face"]
BrushUvMode = Literal["world_wrap", "fit_1d_bottom", "fit_1d_top", "fit_1d_full"]
VALID_BRUSH_UV_MODES: frozenset[str] = frozenset(("world_wrap", "fit_1d_bottom", "fit_1d_top", "fit_1d_full"))
DEFAULT_TEX_HEIGHT_PX: int = 1024
DEFAULT_TEX_WIDTH_PX: int = 1024

DEFAULT_BRUSH_MATERIAL: str = "common/stene/concretewall002"
TOOL_NODRAW: str = "tools/toolsnodraw"
TOOL_PLAYERCLIP: str = "tools/toolsplayerclip"
TOOL_CLIP: str = "tools/toolsclip"
TOOL_SKYBOX: str = "tools/toolsskybox"
TOOL_TRIGGER: str = "tools/toolstrigger"
TOOL_AREAPORTAL: str = "tools/toolsareaportal"
TOOL_OCCLUDER: str = "tools/toolsoccluder"
TOOL_HINT: str = "tools/toolshint"
TOOL_SKIP: str = "tools/toolsskip"
TOOL_INVISIBLE: str = "tools/toolsinvisible"

QUICK_TOOL_MATERIALS: tuple[tuple[str, str], ...] = (
    ("Nodraw", TOOL_NODRAW),
    ("Playerclip", TOOL_PLAYERCLIP),
    ("Clip", TOOL_CLIP),
    ("Skybox", TOOL_SKYBOX),
    ("Trigger", TOOL_TRIGGER),
    ("Areaportal", TOOL_AREAPORTAL),
    ("Hint", TOOL_HINT),
    ("Skip", TOOL_SKIP),
)

_NONSOLID_TOOL_BASENAMES: frozenset[str] = frozenset(
    ("toolstrigger", "toolshint", "toolsskip", "toolsareaportal", "toolsoccluder")
)
_PLAYERCLIP_BASENAME: str = "toolsplayerclip"
_NODRAW_OR_SKIP_BASENAMES: frozenset[str] = frozenset(("toolsnodraw", "toolsskip"))
_ALL_TOOL_BASENAMES: frozenset[str] = frozenset(
    (
        "toolsnodraw",
        "toolsplayerclip",
        "toolsclip",
        "toolsskybox",
        "tools2dskybox",
        "toolstrigger",
        "toolshint",
        "toolsskip",
        "toolsinvisible",
        "toolsinvisibleladder",
        "toolsnpcclip",
        "toolsareaportal",
        "toolsoccluder",
        "toolsblocklight",
        "toolsblockbullets",
        "toolsblocklos",
        "toolsblack",
        "toolswhite",
    )
)

# Color-coded translucent RGBA tints for clear 3D/2D rendering of tool textures.
TOOL_MATERIAL_RGBA: dict[str, tuple[float, float, float, float]] = {
    "toolsnodraw": (0.94, 0.80, 0.16, 0.72),
    "toolsplayerclip": (0.92, 0.24, 0.76, 0.44),
    "toolsclip": (0.95, 0.20, 0.24, 0.44),
    "toolsskybox": (0.36, 0.78, 0.98, 0.56),
    "tools2dskybox": (0.36, 0.78, 0.98, 0.56),
    "toolstrigger": (0.96, 0.56, 0.14, 0.42),
    "toolsareaportal": (0.18, 0.88, 0.94, 0.44),
    "toolsoccluder": (0.68, 0.43, 0.94, 0.40),
    "toolshint": (0.16, 0.88, 0.36, 0.40),
    "toolsskip": (0.58, 0.62, 0.70, 0.22),
    "toolsinvisible": (0.82, 0.82, 0.88, 0.34),
}

DEFAULT_UV_SCALE: float = 0.25
DEFAULT_LIGHTMAP_SCALE: int = 16
_AXIS_MIN_LEN: float = 1e-6
_COLLINEAR_MIN_SIN: float = 1e-4
_SCALE_MIN_ABS: float = 1e-5
_SAFE_PLANE_EXTENT_HU: float = 256.0


def normalize_brush_material(material: str) -> str:
    """Normalize a Source VMT material path to clean lowercase forward-slash notation."""
    cleaned = str(material or "").strip().replace("\\", "/")
    while cleaned.startswith("/"):
        cleaned = cleaned[1:]
    if cleaned.lower().startswith("materials/"):
        cleaned = cleaned[10:]
    if cleaned.lower().endswith(".vmt"):
        cleaned = cleaned[:-4]
    cleaned = cleaned.strip().lower()
    if not cleaned:
        raise ValueError("Brush face material must be a non-empty Source material path.")
    if any(ch in cleaned for ch in ('"', "\n", "\r", "{", "}")):
        raise ValueError(f"Brush face material contains forbidden VMF characters: {material!r}")
    return cleaned


def material_basename(material: str) -> str:
    norm = str(material or "").strip().replace("\\", "/").lower()
    if norm.endswith(".vmt"):
        norm = norm[:-4]
    return norm.rsplit("/", 1)[-1]


def is_tool_material(material: str) -> bool:
    """Return True if *material* is a Source ``tools/*`` editor/compiler texture."""
    norm = str(material or "").strip().replace("\\", "/").lower()
    base = material_basename(norm)
    return norm.startswith("tools/") or base in _ALL_TOOL_BASENAMES


def is_clip_tool_material(material: str) -> bool:
    """Return True for clip/trigger/hint/skip helper volumes that users may toggle off in 3D."""
    base = material_basename(material)
    return base in (
        "toolsplayerclip",
        "toolsclip",
        "toolsnpcclip",
        "toolstrigger",
        "toolsareaportal",
        "toolsoccluder",
        "toolshint",
        "toolsskip",
        "toolsinvisible",
    )


def tool_material_rgba(material: str) -> tuple[float, float, float, float] | None:
    """Return translucent RGBA tint for a Source tool texture, or ``None`` for world materials."""
    base = material_basename(material)
    rgba = TOOL_MATERIAL_RGBA.get(base)
    if rgba is not None:
        return rgba
    if is_tool_material(material):
        return (0.78, 0.72, 0.24, 0.48)
    return None


def classify_brush_physics(materials: Sequence[str]) -> BrushPhysicsClass:
    """Classify Source collision behavior from the brush's face materials.

    - ``nonsolid``: ``toolstrigger``, ``toolshint``, ``toolsskip`` (blocks neither infantry nor vehicles)
    - ``player_only``: ``toolsplayerclip`` (blocks infantry only; vehicles, LOS & buildings pass)
    - ``solid``: normal world materials, ``toolsnodraw`` sealers, ``toolsclip``, ``toolsskybox``
      (blocks infantry, all 14 Empires vehicles, and ``EMPIRES_INGAME`` building placements)
    """
    if not materials:
        return "solid"
    bases = {material_basename(m) for m in materials if str(m or "").strip()}
    if not bases:
        return "solid"
    if bases <= _NONSOLID_TOOL_BASENAMES:
        return "nonsolid"
    if "toolstrigger" in bases and bases <= (_NONSOLID_TOOL_BASENAMES | _NODRAW_OR_SKIP_BASENAMES):
        return "nonsolid"
    if _PLAYERCLIP_BASENAME in bases and bases <= ({_PLAYERCLIP_BASENAME} | _NODRAW_OR_SKIP_BASENAMES):
        return "player_only"
    return "solid"


def _normalize_vec3(vec: Sequence[float], label: str) -> tuple[float, float, float]:
    if len(vec) != 3:
        raise ValueError(f"{label} must be a 3-element vector.")
    x, y, z = float(vec[0]), float(vec[1]), float(vec[2])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError(f"{label} contains non-finite component: {vec!r}")
    length = math.sqrt(x * x + y * y + z * z)
    if length < _AXIS_MIN_LEN:
        raise ValueError(f"{label} has near-zero length ({length:g}).")
    inv = 1.0 / length
    return (x * inv, y * inv, z * inv)


def _cross3(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _norm3(v: tuple[float, float, float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def default_valve220_axes(
    normal_out: Sequence[float],
    *,
    mode: UvAlignMode = "world",
    u_offset: float = 0.0,
    v_offset: float = 0.0,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Compute canonical non-collinear Valve-220 ``(uaxis, vaxis)`` for outward *normal_out*.

    - ``mode='world'`` uses Valve Hammer's standard nearest-cardinal box projection.
    - ``mode='face'`` builds a strictly face-tangent orthonormal basis ``(u, v)`` perpendicular
      to ``normal_out`` (ideal for rotated brushes and sloped ramps).
    """
    nx, ny, nz = _normalize_vec3(normal_out, "normal")
    uo = float(u_offset)
    vo = float(v_offset)
    if not (math.isfinite(uo) and math.isfinite(vo)):
        raise ValueError("UV offsets must be finite numbers.")

    if mode == "face":
        ref = (0.0, 1.0, 0.0) if abs(nz) > 0.999 else (0.0, 0.0, 1.0)
        u_raw = _cross3(ref, (nx, ny, nz))
        u_vec = _normalize_vec3(u_raw, "face_u")
        v_raw = _cross3((nx, ny, nz), u_vec)
        v_vec = _normalize_vec3(v_raw, "face_v")
        # Prefer V pointing downward (-Z) on vertical/sloped walls to match Source conventions
        if abs(nz) <= 0.999 and v_vec[2] > 0.0:
            v_vec = (-v_vec[0], -v_vec[1], -v_vec[2])
            u_vec = (-u_vec[0], -u_vec[1], -u_vec[2])
        return (
            (u_vec[0], u_vec[1], u_vec[2], uo),
            (v_vec[0], v_vec[1], v_vec[2], vo),
        )

    ax, ay, az = abs(nx), abs(ny), abs(nz)
    if az >= ax and az >= ay:
        return ((1.0, 0.0, 0.0, uo), (0.0, -1.0, 0.0, vo))
    if ax >= ay:
        return ((0.0, 1.0, 0.0, uo), (0.0, 0.0, -1.0, vo))
    return ((1.0, 0.0, 0.0, uo), (0.0, 0.0, -1.0, vo))


def validate_valve220_axes(
    normal_out: tuple[float, float, float],
    uaxis: tuple[float, float, float, float],
    vaxis: tuple[float, float, float, float],
    u_scale: float,
    v_scale: float,
) -> None:
    """Strictly enforce Valve-220 UV axis invariants (zero scale / normal collinearity rejected)."""
    for label, sc in (("u_scale", u_scale), ("v_scale", v_scale)):
        if not math.isfinite(sc) or abs(sc) < _SCALE_MIN_ABS:
            raise ValueError(f"Invalid Valve-220 {label}={sc!r} (must be finite and non-zero).")
    if not (math.isfinite(uaxis[3]) and math.isfinite(vaxis[3])):
        raise ValueError("Valve-220 UV offsets must be finite.")
    u_vec = _normalize_vec3(uaxis[:3], "uaxis")
    v_vec = _normalize_vec3(vaxis[:3], "vaxis")
    if _norm3(_cross3(u_vec, normal_out)) < _COLLINEAR_MIN_SIN:
        raise ValueError("Valve-220 uaxis is collinear with face normal.")
    if _norm3(_cross3(v_vec, normal_out)) < _COLLINEAR_MIN_SIN:
        raise ValueError("Valve-220 vaxis is collinear with face normal.")
    uv_cross = _cross3(u_vec, v_vec)
    if abs(_dot3(uv_cross, normal_out)) < _COLLINEAR_MIN_SIN:
        raise ValueError("Valve-220 uaxis and vaxis are degenerate (collinear) when projected onto face.")


def plane_to_cw_3pt(
    normal_out: tuple[float, float, float],
    dist: float,
    *,
    extent_hu: float = _SAFE_PLANE_EXTENT_HU,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Convert outward half-space ``(normal_out, dist)`` into a CW-from-outside 3-point VMF plane.

    Matches ``source/vmf/brush.py``, ``srctools.vmf.Side``, ``vbsp.exe``, and
    ``mapire_native.geometry.reconstruct_solids_batch`` where ``(p1 - p0) x (p2 - p1)`` points INWARD.
    """
    n = normal_out
    ref = (0.0, 1.0, 0.0) if abs(n[2]) > 0.9 else (0.0, 0.0, 1.0)
    t1 = _normalize_vec3(_cross3(ref, n), "plane_t1")
    t2 = _normalize_vec3(_cross3(n, t1), "plane_t2")
    # t1 x t2 == +n_out, so (p0, p0 + t2*R, p0 + t1*R) has (p1-p0) x (p2-p1) = (t2 x t1)*R^2 = -n_out*R^2 = +n_in*R^2.
    cx, cy, cz = n[0] * dist, n[1] * dist, n[2] * dist
    r = float(extent_hu)
    p0 = (cx, cy, cz)
    p1 = (cx + t2[0] * r, cy + t2[1] * r, cz + t2[2] * r)
    p2 = (cx + t1[0] * r, cy + t1[1] * r, cz + t1[2] * r)
    return (p0, p1, p2)


def cw_3pt_to_outward_plane(
    p0: Sequence[float],
    p1: Sequence[float],
    p2: Sequence[float],
) -> tuple[tuple[float, float, float], float]:
    """Convert a VMF CW-from-outside 3-point plane into outward ``(normal_out, dist)``."""
    e1 = (float(p1[0]) - float(p0[0]), float(p1[1]) - float(p0[1]), float(p1[2]) - float(p0[2]))
    e2 = (float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1]), float(p2[2]) - float(p1[2]))
    n_in = _normalize_vec3(_cross3(e1, e2), "plane_3pt")
    n_out = (-n_in[0], -n_in[1], -n_in[2])
    dist = _dot3(n_out, (float(p0[0]), float(p0[1]), float(p0[2])))
    return n_out, dist


def polygon_ccw_to_cw_3pt(
    verts_f64: np.ndarray,
    normal_out: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Select 3 polygon vertices maximizing triangle area and return them in CW-from-outside order."""
    n = int(verts_f64.shape[0])
    if n < 3:
        raise ValueError("Face polygon must have at least 3 vertices.")
    best_area_sq = -1.0
    best_triple = (0, 1, 2)
    # Anchor on vertex 0 and sweep pairs; O(K^2) with K typically 3..12 is instantaneous and optimal.
    for i in range(n - 2):
        vi = verts_f64[i]
        for j in range(i + 1, n - 1):
            e1 = verts_f64[j] - vi
            for k in range(j + 1, n):
                e2 = verts_f64[k] - vi
                cr = np.cross(e1, e2)
                area_sq = float(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2])
                if area_sq > best_area_sq:
                    best_area_sq = area_sq
                    best_triple = (i, j, k)
    i, j, k = best_triple
    va = verts_f64[i]
    vb = verts_f64[j]
    vc = verts_f64[k]
    # Verify (p1 - p0) x (p2 - p1) aligns with n_in = -n_out; swap vb/vc if needed.
    cr = np.cross(vb - va, vc - vb)
    dot_out = float(cr[0] * normal_out[0] + cr[1] * normal_out[1] + cr[2] * normal_out[2])
    if dot_out > 0.0:
        vb, vc = vc, vb
    return (
        (float(va[0]), float(va[1]), float(va[2])),
        (float(vb[0]), float(vb[1]), float(vb[2])),
        (float(vc[0]), float(vc[1]), float(vc[2])),
    )


@dataclass(frozen=True)
class BrushFaceSpec:
    """One immutable half-space plane + Valve-220 UV projection on a :class:`ConvexBrush`.

    Interior points satisfy ``dot(normal, x) <= dist`` where ``normal`` is a unit outward vector.
    """

    normal: tuple[float, float, float]
    dist: float
    material: str = DEFAULT_BRUSH_MATERIAL
    uaxis: tuple[float, float, float, float] | None = None
    vaxis: tuple[float, float, float, float] | None = None
    u_scale: float = DEFAULT_UV_SCALE
    v_scale: float = DEFAULT_UV_SCALE
    rotation: float = 0.0
    lightmap_scale: int = DEFAULT_LIGHTMAP_SCALE

    def __post_init__(self) -> None:
        n_out = _normalize_vec3(self.normal, "face.normal")
        d = float(self.dist)
        if not math.isfinite(d):
            raise ValueError(f"Face plane distance must be finite, got {self.dist!r}")
        mat = normalize_brush_material(self.material)
        us = float(self.u_scale)
        vs = float(self.v_scale)
        rot = float(self.rotation)
        if not math.isfinite(rot):
            raise ValueError(f"Face rotation must be finite, got {self.rotation!r}")
        lm = max(MIN_LIGHTMAP_SCALE, min(MAX_LIGHTMAP_SCALE, int(self.lightmap_scale)))

        if self.uaxis is None or self.vaxis is None:
            def_u, def_v = default_valve220_axes(n_out, mode="world")
            ua = def_u if self.uaxis is None else tuple(float(v) for v in self.uaxis)
            va = def_v if self.vaxis is None else tuple(float(v) for v in self.vaxis)
        else:
            ua = tuple(float(v) for v in self.uaxis)
            va = tuple(float(v) for v in self.vaxis)

        if len(ua) != 4 or len(va) != 4:
            raise ValueError("uaxis and vaxis must be 4-tuples (x, y, z, offset).")
        u_unit = _normalize_vec3(ua[:3], "uaxis")
        v_unit = _normalize_vec3(va[:3], "vaxis")
        ua_norm = (u_unit[0], u_unit[1], u_unit[2], float(ua[3]))
        va_norm = (v_unit[0], v_unit[1], v_unit[2], float(va[3]))
        validate_valve220_axes(n_out, ua_norm, va_norm, us, vs)

        object.__setattr__(self, "normal", n_out)
        object.__setattr__(self, "dist", d)
        object.__setattr__(self, "material", mat)
        object.__setattr__(self, "uaxis", ua_norm)
        object.__setattr__(self, "vaxis", va_norm)
        object.__setattr__(self, "u_scale", us)
        object.__setattr__(self, "v_scale", vs)
        object.__setattr__(self, "rotation", rot)
        object.__setattr__(self, "lightmap_scale", lm)

    def uv_row_f64(self) -> tuple[float, ...]:
        """Return 10-float row expected by ``mapire_native.geometry.reconstruct_solids_batch``."""
        assert self.uaxis is not None and self.vaxis is not None
        return (
            self.uaxis[0], self.uaxis[1], self.uaxis[2], self.uaxis[3], self.u_scale,
            self.vaxis[0], self.vaxis[1], self.vaxis[2], self.vaxis[3], self.v_scale,
        )

    def project_uv(self, pt: Sequence[float]) -> tuple[float, float]:
        """Evaluate raw Source Valve-220 ``(u, v)`` texel coordinates at 3D point *pt*."""
        assert self.uaxis is not None and self.vaxis is not None
        px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
        u = (px * self.uaxis[0] + py * self.uaxis[1] + pz * self.uaxis[2]) / self.u_scale + self.uaxis[3]
        v = (px * self.vaxis[0] + py * self.vaxis[1] + pz * self.vaxis[2]) / self.v_scale + self.vaxis[3]
        return (u, v)

    def to_dict(self) -> dict[str, Any]:
        assert self.uaxis is not None and self.vaxis is not None
        out: dict[str, Any] = {
            "normal": [round(self.normal[0], 10), round(self.normal[1], 10), round(self.normal[2], 10)],
            "dist": round(self.dist, 6),
            "material": self.material,
            "uaxis": [
                round(self.uaxis[0], 10),
                round(self.uaxis[1], 10),
                round(self.uaxis[2], 10),
                round(self.uaxis[3], 6),
            ],
            "vaxis": [
                round(self.vaxis[0], 10),
                round(self.vaxis[1], 10),
                round(self.vaxis[2], 10),
                round(self.vaxis[3], 6),
            ],
            "u_scale": round(self.u_scale, 6),
            "v_scale": round(self.v_scale, 6),
        }
        if abs(self.rotation) > 1e-6:
            out["rotation"] = round(self.rotation, 4)
        if self.lightmap_scale != DEFAULT_LIGHTMAP_SCALE:
            out["lightmap_scale"] = int(self.lightmap_scale)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BrushFaceSpec":
        if not isinstance(data, Mapping):
            raise ValueError("BrushFaceSpec entry must be a JSON object.")
        if "plane" in data and "normal" not in data:
            pts = data["plane"]
            if not isinstance(pts, (list, tuple)) or len(pts) != 3:
                raise ValueError("BrushFaceSpec 'plane' must be 3 3D points.")
            normal, dist = cw_3pt_to_outward_plane(pts[0], pts[1], pts[2])
        else:
            raw_n = data["normal"]
            normal = (float(raw_n[0]), float(raw_n[1]), float(raw_n[2]))
            dist = float(data["dist"])
        raw_u = data.get("uaxis")
        raw_v = data.get("vaxis")
        uaxis = (
            (float(raw_u[0]), float(raw_u[1]), float(raw_u[2]), float(raw_u[3]))
            if raw_u is not None
            else None
        )
        vaxis = (
            (float(raw_v[0]), float(raw_v[1]), float(raw_v[2]), float(raw_v[3]))
            if raw_v is not None
            else None
        )
        return cls(
            normal=normal,
            dist=dist,
            material=str(data.get("material") or DEFAULT_BRUSH_MATERIAL),
            uaxis=uaxis,
            vaxis=vaxis,
            u_scale=float(data.get("u_scale", DEFAULT_UV_SCALE)),
            v_scale=float(data.get("v_scale", DEFAULT_UV_SCALE)),
            rotation=float(data.get("rotation", 0.0)),
            lightmap_scale=int(data.get("lightmap_scale", DEFAULT_LIGHTMAP_SCALE)),
        )


def transform_face_spec(
    face: BrushFaceSpec,
    rot_3x3: np.ndarray,
    translation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pivot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    texture_lock: bool = True,
) -> BrushFaceSpec:
    """Apply an orthogonal transform ``x' = R @ (x - pivot) + pivot + t`` to *face*.

    Works identically for pure translation (``R = I``), 3D rotation (``det(R) = +1``),
    and mirror reflection (``det(R) = -1``). When ``texture_lock=True``, every vertex
    retains its exact original Valve-220 ``(u, v)`` coordinates.
    """
    assert face.uaxis is not None and face.vaxis is not None
    r = np.asarray(rot_3x3, dtype=np.float64).reshape(3, 3)
    piv = np.array(pivot, dtype=np.float64)
    trans = np.array(translation, dtype=np.float64)
    c = piv - (r @ piv) + trans

    n_old = np.array(face.normal, dtype=np.float64)
    n_new_arr = r @ n_old
    n_new = _normalize_vec3(n_new_arr.tolist(), "transformed_normal")
    d_new = float(face.dist) + float(n_new[0] * c[0] + n_new[1] * c[1] + n_new[2] * c[2])

    if texture_lock:
        u_new_arr = r @ np.array(face.uaxis[:3], dtype=np.float64)
        v_new_arr = r @ np.array(face.vaxis[:3], dtype=np.float64)
        u_unit = _normalize_vec3(u_new_arr.tolist(), "transformed_uaxis")
        v_unit = _normalize_vec3(v_new_arr.tolist(), "transformed_vaxis")
        u_off = float(face.uaxis[3]) - (
            (c[0] * u_unit[0] + c[1] * u_unit[1] + c[2] * u_unit[2]) / float(face.u_scale)
        )
        v_off = float(face.vaxis[3]) - (
            (c[0] * v_unit[0] + c[1] * v_unit[1] + c[2] * v_unit[2]) / float(face.v_scale)
        )
        uaxis_new = (u_unit[0], u_unit[1], u_unit[2], u_off)
        vaxis_new = (v_unit[0], v_unit[1], v_unit[2], v_off)
    else:
        uaxis_new, vaxis_new = default_valve220_axes(n_new, mode="world")

    return replace(
        face,
        normal=n_new,
        dist=d_new,
        uaxis=uaxis_new,
        vaxis=vaxis_new,
    )


def normalize_brush_uv_mode(raw: Any) -> BrushUvMode:
    """Validate and normalize a declarative brush UV projection mode."""
    key = str(raw or "").strip().lower()
    if key not in VALID_BRUSH_UV_MODES:
        raise ValueError(
            f"Unsupported uv_mode {raw!r}; expected one of {sorted(VALID_BRUSH_UV_MODES)}."
        )
    return key  # type: ignore[return-value]


def compute_1d_band_uv_axes(
    normal_out: Sequence[float],
    face_vertices_f64: np.ndarray,
    *,
    mode: Literal["fit_1d_bottom", "fit_1d_top", "fit_1d_full"] = "fit_1d_bottom",
    tex_height_px: int = DEFAULT_TEX_HEIGHT_PX,
    tex_width_px: int = DEFAULT_TEX_WIDTH_PX,
    band_height_hu: float | None = None,
    u_scale: float = DEFAULT_UV_SCALE,
    fit_u: bool = False,
) -> tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    float,
    float,
]:
    """Compute exact Valve-220 ``(uaxis, vaxis, u_scale, v_scale)`` for 1D vertical band fitting.

    Matches both OpenGL 3.3 preview (``vUv * uTex0InvSize``) and Source ``vbsp.exe`` identically:
    - ``V = 0.0`` (``v_texel = 0``) is the TOP edge of the VTF texture.
    - ``V = 1.0`` (``v_texel = tex_height_px``) is the BOTTOM edge of the VTF texture.
    - ``fit_1d_bottom`` locks ``V = 1.0`` to ``face_z_min`` and (when ``band_height_hu`` is None)
      ``V = 0.0`` to ``face_z_max`` with zero vertical mid-repetition.
    - ``fit_1d_top`` locks ``V = 0.0`` to ``face_z_max`` (and ``V = 1.0`` to ``face_z_min`` when
      ``band_height_hu`` is None).
    - ``fit_1d_full`` always spans ``V in [0.0, 1.0]`` across the full face height ``[z_min, z_max]``.
    """
    if mode not in ("fit_1d_bottom", "fit_1d_top", "fit_1d_full"):
        raise ValueError(f"Expected 1D UV fit mode, got {mode!r}.")
    tex_h = float(tex_height_px)
    tex_w = float(tex_width_px)
    if not (math.isfinite(tex_h) and tex_h >= 16.0 and math.isfinite(tex_w) and tex_w >= 16.0):
        raise ValueError(f"tex_height_px/tex_width_px must be >= 16, got {tex_height_px!r}x{tex_width_px!r}.")
    req_u_scale = float(u_scale)
    if not math.isfinite(req_u_scale) or abs(req_u_scale) < _SCALE_MIN_ABS:
        raise ValueError(f"Invalid u_scale={u_scale!r}.")

    verts = np.asarray(face_vertices_f64, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[0] < 3 or verts.shape[1] != 3:
        raise ValueError("face_vertices_f64 must be an (N>=3, 3) array.")

    n_out = _normalize_vec3(normal_out, "normal")
    nx, ny, nz = n_out
    z_min = float(verts[:, 2].min())
    z_max = float(verts[:, 2].max())
    dz = z_max - z_min

    if abs(nz) < 0.999 and dz > 1e-3:
        horiz = math.hypot(nx, ny)
        # Left-to-right horizontal tangent when viewing face from outside; world -Z vertical V axis.
        u_vec = (-ny / horiz, nx / horiz, 0.0)
        v_vec = (0.0, 0.0, -1.0)
        eff_h = (
            float(band_height_hu)
            if (mode != "fit_1d_full" and band_height_hu is not None and float(band_height_hu) > 1e-3)
            else dz
        )
        v_scale = eff_h / tex_h
        if mode == "fit_1d_bottom":
            # v_texel(z) = -z / v_scale + v_off => v_texel(z_min) = tex_h (V=1.0), and v_texel(z_max) = 0.0 when eff_h == dz
            v_off = tex_h + z_min / v_scale
        else:
            # fit_1d_top / fit_1d_full: v_texel(z_max) = 0.0 (V=0.0), and v_texel(z_min) = tex_h when eff_h == dz
            v_off = z_max / v_scale
    else:
        u_def, v_def = default_valve220_axes(n_out, mode="face")
        u_vec = (u_def[0], u_def[1], u_def[2])
        v_vec = (v_def[0], v_def[1], v_def[2])
        v_projs = verts @ np.array(v_vec, dtype=np.float64)
        vp_min, vp_max = float(v_projs.min()), float(v_projs.max())
        dv = max(1e-3, vp_max - vp_min)
        eff_h = (
            float(band_height_hu)
            if (mode != "fit_1d_full" and band_height_hu is not None and float(band_height_hu) > 1e-3)
            else dv
        )
        v_scale = eff_h / tex_h
        v_off = (tex_h - vp_max / v_scale) if mode == "fit_1d_bottom" else (-vp_min / v_scale)

    u_projs = verts @ np.array(u_vec, dtype=np.float64)
    u_min, u_max = float(u_projs.min()), float(u_projs.max())
    du = u_max - u_min
    if fit_u and du > 1e-3:
        eff_u_scale = du / tex_w
    else:
        eff_u_scale = req_u_scale
    u_off = -u_min / eff_u_scale

    uaxis = (u_vec[0], u_vec[1], u_vec[2], float(u_off))
    vaxis = (v_vec[0], v_vec[1], v_vec[2], float(v_off))
    validate_valve220_axes(n_out, uaxis, vaxis, eff_u_scale, v_scale)
    return uaxis, vaxis, float(eff_u_scale), float(v_scale)


def apply_face_uv_mode(
    face: BrushFaceSpec,
    face_vertices_f64: np.ndarray,
    uv_mode: BrushUvMode,
    *,
    tex_height_px: int = DEFAULT_TEX_HEIGHT_PX,
    tex_width_px: int = DEFAULT_TEX_WIDTH_PX,
    band_height_hu: float | None = None,
    u_scale: float | None = None,
    fit_u: bool = False,
) -> BrushFaceSpec:
    """Apply a declarative ``uv_mode`` onto a single :class:`BrushFaceSpec`."""
    mode = normalize_brush_uv_mode(uv_mode)
    eff_u = float(face.u_scale if u_scale is None else u_scale)
    if mode == "world_wrap":
        ua, va = default_valve220_axes(face.normal, mode="face")
        return replace(face, uaxis=ua, vaxis=va, u_scale=eff_u, v_scale=float(face.v_scale if u_scale is None else eff_u), rotation=0.0)
    ua, va, us, vs = compute_1d_band_uv_axes(
        face.normal,
        face_vertices_f64,
        mode=mode,
        tex_height_px=tex_height_px,
        tex_width_px=tex_width_px,
        band_height_hu=band_height_hu,
        u_scale=eff_u,
        fit_u=fit_u,
    )
    return replace(face, uaxis=ua, vaxis=va, u_scale=us, v_scale=vs, rotation=0.0)


def apply_brush_uv_mode(
    brush: Any,
    uv_mode: BrushUvMode,
    *,
    face_indices: Sequence[int] | None = None,
    tex_height_px: int = DEFAULT_TEX_HEIGHT_PX,
    tex_width_px: int = DEFAULT_TEX_WIDTH_PX,
    band_height_hu: float | None = None,
    u_scale: float | None = None,
    fit_u: bool = False,
) -> Any:
    """Apply ``world_wrap`` or ``fit_1d_bottom``/``fit_1d_top``/``fit_1d_full`` across a ``ConvexBrush``."""
    mode = normalize_brush_uv_mode(uv_mode)
    geom = brush.geometry()
    verts_by_idx = {int(rec.face_index): rec.vertices for rec in geom.faces}
    faces = list(brush.faces)

    if face_indices is not None:
        targets = [int(i) for i in dict.fromkeys(face_indices) if 0 <= int(i) < len(faces) and int(i) in verts_by_idx]
    else:
        targets = [
            i for i, f in enumerate(faces)
            if i in verts_by_idx and not is_tool_material(f.material) and abs(float(f.normal[2])) < 0.999
        ]
        if not targets:
            targets = [i for i, f in enumerate(faces) if i in verts_by_idx and not is_tool_material(f.material)]

    if not targets:
        return brush

    if mode == "world_wrap":
        from .convex_brush_edit import wrap_brush_face_uv

        seed = targets[0]
        faces[seed] = apply_face_uv_mode(
            faces[seed], verts_by_idx[seed], "world_wrap", u_scale=u_scale,
        )
        visited = {seed}
        queue = [seed]
        target_set = set(targets)
        while queue:
            cur = queue.pop(0)
            cv = verts_by_idx[cur]
            for nxt in targets:
                if nxt in visited or nxt not in target_set:
                    continue
                nv = verts_by_idx[nxt]
                shared = [sv for sv in cv if float(np.min(np.sum((nv - sv) ** 2, axis=1))) <= 1e-2]
                if len(shared) >= 2:
                    wrapped = wrap_brush_face_uv(faces[cur], faces[nxt], mode="edge_wrap", shared_edge_points=shared)
                    faces[nxt] = replace(wrapped, material=faces[nxt].material)
                    visited.add(nxt)
                    queue.append(nxt)
        for rem in targets:
            if rem not in visited:
                faces[rem] = apply_face_uv_mode(faces[rem], verts_by_idx[rem], "world_wrap", u_scale=u_scale)
        return replace(brush, faces=tuple(faces))

    for fi in targets:
        faces[fi] = apply_face_uv_mode(
            faces[fi],
            verts_by_idx[fi],
            mode,
            tex_height_px=tex_height_px,
            tex_width_px=tex_width_px,
            band_height_hu=band_height_hu,
            u_scale=u_scale,
            fit_u=fit_u,
        )
    return replace(brush, faces=tuple(faces))


def compute_safe_face_lightmap_scale(
    face_vertices_f64: np.ndarray,
    face: BrushFaceSpec,
    *,
    max_lightmap_dim: int = VBSP_MAX_DISP_LIGHTMAP_DIM,
) -> int:
    """Enforce VBSP's 126-luxel limit on a single convex brush face via power-of-two step-up."""
    from .scene.vmf_lightmap_opt import ensure_vbsp_safe_lightmap_scale_3d

    assert face.uaxis is not None and face.vaxis is not None
    safe_lm, _clamped = ensure_vbsp_safe_lightmap_scale_3d(
        face_vertices_f64,
        face.uaxis[:3],
        face.vaxis[:3],
        int(face.lightmap_scale),
        max_lightmap_dim=max_lightmap_dim,
    )
    return int(safe_lm)


__all__ = [
    "BrushFaceSpec",
    "BrushPhysicsClass",
    "BrushUvMode",
    "DEFAULT_BRUSH_MATERIAL",
    "DEFAULT_LIGHTMAP_SCALE",
    "DEFAULT_TEX_HEIGHT_PX",
    "DEFAULT_TEX_WIDTH_PX",
    "DEFAULT_UV_SCALE",
    "QUICK_TOOL_MATERIALS",
    "TOOL_AREAPORTAL",
    "TOOL_CLIP",
    "TOOL_HINT",
    "TOOL_INVISIBLE",
    "TOOL_MATERIAL_RGBA",
    "TOOL_NODRAW",
    "TOOL_OCCLUDER",
    "TOOL_PLAYERCLIP",
    "TOOL_SKIP",
    "TOOL_SKYBOX",
    "TOOL_TRIGGER",
    "UvAlignMode",
    "VALID_BRUSH_UV_MODES",
    "apply_brush_uv_mode",
    "apply_face_uv_mode",
    "classify_brush_physics",
    "compute_1d_band_uv_axes",
    "compute_safe_face_lightmap_scale",
    "cw_3pt_to_outward_plane",
    "default_valve220_axes",
    "is_clip_tool_material",
    "is_tool_material",
    "material_basename",
    "normalize_brush_material",
    "normalize_brush_uv_mode",
    "plane_to_cw_3pt",
    "polygon_ccw_to_cw_3pt",
    "tool_material_rgba",
    "transform_face_spec",
    "validate_valve220_axes",
]
