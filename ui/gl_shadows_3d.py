"""OpenGL 3.3 Core directional sun shadow mapping & near-camera grass preview (Paket 1).

Uses pure ``PySide6.QtOpenGL`` (zero ``PyOpenGL`` dependency) so shadow rendering
and grass tufts work identically on Windows and Linux and degrade cleanly when
running under Qt's ``offscreen`` test platform or limited drivers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from PySide6.QtCore import QSize
from PySide6.QtOpenGL import (
    QOpenGLFramebufferObject,
    QOpenGLFramebufferObjectFormat,
    QOpenGLShader,
    QOpenGLShaderProgram,
)

from core import HeightField, TerrainStyle
from .camera_3d import look_at_matrix


# Standard OpenGL 3.3 Core numeric constants used for shadow FBO texture sampling.
GL_R32F = 0x822E
GL_TEXTURE_2D = 0x0DE1
GL_TEXTURE0 = 0x84C0
GL_TEXTURE_MIN_FILTER = 0x2801
GL_TEXTURE_MAG_FILTER = 0x2800
GL_TEXTURE_WRAP_S = 0x2802
GL_TEXTURE_WRAP_T = 0x2803
GL_NEAREST = 0x2600
GL_CLAMP_TO_EDGE = 0x812F
GL_POLYGON_OFFSET_FILL = 0x8037

DEFAULT_SHADOW_MAP_SIZE = 2048


# ------------------------------------------------------------------ Shadow caster shaders

SHADOW_TERRAIN_VERT = """
#version 330 core
in vec3 aPos;
uniform mat4 uLightMVP;
uniform float uZScale;
void main() {
    vec3 p = vec3(aPos.x, aPos.y, aPos.z * uZScale);
    gl_Position = uLightMVP * vec4(p, 1.0);
}
"""

SHADOW_PROP_VERT = """
#version 330 core
in vec3 aPos;
in vec2 aUv;
in vec4 aInstPosScale;
in vec3 aInstRot0;
in vec3 aInstRot1;
in vec3 aInstRot2;
out vec2 vUv;
uniform mat4 uLightMVP;
uniform vec3 uPos;
uniform mat3 uRotMat;
uniform float uScale;
uniform float uZScale;
uniform int uUseInstancing;
void main() {
    vec3 instPos = (uUseInstancing == 1) ? aInstPosScale.xyz : uPos;
    float instScale = (uUseInstancing == 1) ? aInstPosScale.w : uScale;
    mat3 rotMat = (uUseInstancing == 1) ? mat3(aInstRot0, aInstRot1, aInstRot2) : uRotMat;
    vec3 rp = rotMat * (aPos * instScale);
    vec3 wp = vec3(instPos.x + rp.x, instPos.y + rp.y, (instPos.z + rp.z) * uZScale);
    vUv = aUv;
    gl_Position = uLightMVP * vec4(wp, 1.0);
}
"""

SHADOW_TERRAIN_FRAG = """
#version 330 core
out vec4 fragDepth;
void main() {
    fragDepth = vec4(gl_FragCoord.z, 0.0, 0.0, 1.0);
}
"""

SHADOW_PROP_FRAG = """
#version 330 core
in vec2 vUv;
out vec4 fragDepth;
uniform sampler2D uPropTex;
uniform int uHasPropTex;
uniform int uAlphaTest;
void main() {
    if (uAlphaTest == 1 && uHasPropTex == 1) {
        if (texture(uPropTex, vUv).a < 0.42) {
            discard;
        }
    }
    fragDepth = vec4(gl_FragCoord.z, 0.0, 0.0, 1.0);
}
"""


# ------------------------------------------------------------------ Shared GLSL 3x3 PCF shadow sampler

GLSL_SHADOW_SAMPLER = """
uniform int uShadowFastPcf;
float sampleSunShadowPCF(
    sampler2D shadowMap,
    mat4 lightMVP,
    vec3 worldPos,
    vec3 n,
    vec3 sunDir,
    float texelSize
) {
    vec4 lp = lightMVP * vec4(worldPos, 1.0);
    vec3 proj = lp.xyz / max(lp.w, 1e-5);
    vec3 uvz = proj * 0.5 + 0.5;
    if (uvz.x <= 0.002 || uvz.x >= 0.998 || uvz.y <= 0.002 || uvz.y >= 0.998 || uvz.z <= 0.0 || uvz.z >= 1.0) {
        return 1.0;
    }
    float ndl = max(dot(n, sunDir), 0.0);
    float bias = clamp(0.00028 + 0.00095 * (1.0 - ndl), 0.00028, 0.0016);
    float refDepth = uvz.z - bias;
    if (uShadowFastPcf == 1) {
        // Laptop / iGPU 4-tap PCF (56% fewer shadow texture fetches, smooth soft edges).
        vec2 o = vec2(0.5 * texelSize);
        float vis4 = 0.0;
        vis4 += (refDepth <= texture(shadowMap, uvz.xy + vec2(-o.x, -o.y)).r) ? 1.0 : 0.0;
        vis4 += (refDepth <= texture(shadowMap, uvz.xy + vec2( o.x, -o.y)).r) ? 1.0 : 0.0;
        vis4 += (refDepth <= texture(shadowMap, uvz.xy + vec2(-o.x,  o.y)).r) ? 1.0 : 0.0;
        vis4 += (refDepth <= texture(shadowMap, uvz.xy + vec2( o.x,  o.y)).r) ? 1.0 : 0.0;
        return vis4 * 0.25;
    }
    float vis = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float d = texture(shadowMap, uvz.xy + vec2(float(dx), float(dy)) * texelSize).r;
            vis += (refDepth <= d) ? 1.0 : 0.0;
        }
    }
    return vis / 9.0;
}
"""


# ------------------------------------------------------------------ Near-camera detail grass shader

GRASS_VERT = """
#version 330 core
in vec3 aPos;
in vec3 aNormal;
in vec2 aMeta;   // x = blade tip factor (0 root .. 1 tip), y = color variation (0..1)
out vec3 vWorldPos;
out vec3 vNormal;
out float vTip;
out float vVar;
out float vFade;
uniform mat4 uMVP;
uniform float uZScale;
uniform vec3 uEyePos;
uniform float uTime;
void main() {
    vec3 basePos = vec3(aPos.x, aPos.y, aPos.z * uZScale);
    float dist = length(basePos - uEyePos);
    float fade = 1.0 - smoothstep(1050.0, 2250.0, dist);
    float sway = (
        sin(uTime * 1.85 + aPos.x * 0.017 + aPos.y * 0.011) * 0.65
        + cos(uTime * 1.15 - aPos.x * 0.009 + aPos.y * 0.019) * 0.35
    ) * 4.5 * aMeta.x * fade;
    vec3 wp = basePos + vec3(sway, sway * 0.55, 0.0);
    if (fade <= 0.002) {
        // Collapse distant blades below clip so fragment cost drops to zero
        wp.z -= 128.0;
    }
    vWorldPos = wp;
    vNormal = normalize(aNormal);
    vTip = aMeta.x;
    vVar = aMeta.y;
    vFade = fade;
    gl_Position = uMVP * vec4(wp, 1.0);
}
"""

GRASS_FRAG = """
#version 330 core
in vec3 vWorldPos;
in vec3 vNormal;
in float vTip;
in float vVar;
in float vFade;
out vec4 fragColor;

uniform vec3 uRootRgb;
uniform vec3 uTipRgb;
uniform vec3 uSunDir;
uniform vec3 uSunRgb;
uniform float uSunGain;
uniform vec3 uAmbientRgb;
uniform float uAmbientGain;
uniform vec3 uEyePos;
uniform vec3 uFogColor;
uniform vec3 uFogColor2;
uniform vec3 uFogDir;
uniform float uFogMaxDensity;
uniform int uUseFog;
uniform float uFogStart;
uniform float uFogEnd;
uniform sampler2D uShadowMap;
uniform mat4 uLightMVP;
uniform int uShadowsEnabled;
uniform float uShadowTexelSize;

""" + GLSL_SHADOW_SAMPLER + """

void main() {
    if (vFade <= 0.02) {
        discard;
    }
    vec3 n = normalize(vNormal);
    vec3 l = normalize(uSunDir);
    float ndl = clamp(dot(n, l) * 0.45 + 0.55, 0.0, 1.0);
    float rtShadow = 1.0;
    if (uShadowsEnabled == 1) {
        rtShadow = sampleSunShadowPCF(uShadowMap, uLightMVP, vWorldPos, n, l, uShadowTexelSize);
        rtShadow = mix(0.45, 1.0, rtShadow);
    }
    vec3 baseCol = mix(uRootRgb, uTipRgb, clamp(vTip * 0.88 + vVar * 0.22, 0.0, 1.0));
    baseCol *= (0.86 + 0.26 * vVar);
    vec3 lit = baseCol * (uSunRgb * (uSunGain * ndl * rtShadow) + uAmbientRgb * (uAmbientGain * mix(0.75, 1.08, vTip)));
    vec3 col = lit;
    if (uUseFog == 1) {
        vec3 delta = vWorldPos - uEyePos;
        float dist = length(delta);
        vec3 viewRay = delta / max(dist, 1e-4);
        float dirT = clamp(dot(viewRay, normalize(uFogDir)) * 0.5 + 0.5, 0.0, 1.0);
        vec3 fogRgb = mix(uFogColor, uFogColor2, dirT);
        float f = min(clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 1.0), 0.0, 1.0), clamp(uFogMaxDensity, 0.0, 0.95));
        col = mix(col, fogRgb, f);
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), vFade);
}
"""


# ------------------------------------------------------------------ Orthographic sun matrix math

def ortho_matrix(
    left: float,
    right: float,
    bottom: float,
    top: float,
    near: float,
    far: float,
) -> np.ndarray:
    """Standard right-handed OpenGL orthographic projection matrix (row-major)."""

    rl = max(right - left, 1e-3)
    tb = max(top - bottom, 1e-3)
    fn = max(far - near, 1e-3)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = 2.0 / rl
    m[0, 3] = -(right + left) / rl
    m[1, 1] = 2.0 / tb
    m[1, 3] = -(top + bottom) / tb
    m[2, 2] = -2.0 / fn
    m[2, 3] = -(far + near) / fn
    m[3, 3] = 1.0
    return m


def compute_sun_light_mvp(
    sun_dir: np.ndarray | tuple[float, float, float],
    bounds_min: tuple[float, float, float],
    bounds_max: tuple[float, float, float],
    *,
    z_scale: float = 1.0,
    shadow_map_size: int = DEFAULT_SHADOW_MAP_SIZE,
    focus_center_xy: tuple[float, float] | None = None,
    focus_radius_hu: float | None = None,
) -> np.ndarray:
    """Compute a texel-snapped orthographic light-space MVP covering ``[bounds_min, bounds_max]``.

    When ``focus_center_xy`` and ``focus_radius_hu`` are provided (e.g. during Walk/Drive playtest
    or close editor zoom), the XY shadow frustum focuses tightly on the camera region intersected
    with map bounds, boosting shadow texel resolution 4x–6x while keeping world-space texel snapping.
    """

    sdir = np.asarray(sun_dir, dtype=np.float64)
    norm = float(np.linalg.norm(sdir))
    if norm < 1e-6:
        sdir = np.array([0.5, -0.5, 0.7], dtype=np.float64)
        norm = float(np.linalg.norm(sdir))
    sdir = sdir / norm

    zs = max(0.1, float(z_scale))
    bx0, by0 = float(bounds_min[0]), float(bounds_min[1])
    bx1, by1 = float(bounds_max[0]), float(bounds_max[1])
    if focus_center_xy is not None and focus_radius_hu is not None and float(focus_radius_hu) > 256.0:
        fcx, fcy = float(focus_center_xy[0]), float(focus_center_xy[1])
        fr = float(focus_radius_hu)
        fx0 = max(bx0, fcx - fr)
        fx1 = min(bx1, fcx + fr)
        fy0 = max(by0, fcy - fr)
        fy1 = min(by1, fcy + fr)
        if fx1 - fx0 >= 512.0 and fy1 - fy0 >= 512.0:
            bx0, bx1, by0, by1 = fx0, fx1, fy0, fy1
    bmin = np.array([bx0, by0, float(bounds_min[2]) * zs], dtype=np.float64)
    bmax = np.array([bx1, by1, float(bounds_max[2]) * zs], dtype=np.float64)
    # Pad Z upwards so tall trees / buildings on the highest ridge stay inside the shadow frustum
    bmax[2] += 1100.0 * zs
    bmin[2] -= 128.0 * zs

    center = 0.5 * (bmin + bmax)
    diag = float(np.linalg.norm(bmax - bmin))
    dist = max(4096.0, diag * 0.85)
    light_eye = center + sdir * dist
    up_hint = (
        np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(float(sdir[2])) > 0.96
        else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    )
    view = look_at_matrix(light_eye, center, up_hint).astype(np.float64)

    corners = np.array(
        [
            [x, y, z, 1.0]
            for x in (bmin[0], bmax[0])
            for y in (bmin[1], bmax[1])
            for z in (bmin[2], bmax[2])
        ],
        dtype=np.float64,
    )
    ls = (view @ corners.T).T
    left = float(ls[:, 0].min())
    right = float(ls[:, 0].max())
    bottom = float(ls[:, 1].min())
    top = float(ls[:, 1].max())
    # Right-handed view space looks along -Z, so depth distances are positive -z
    near = max(16.0, float(-ls[:, 2].max()) - 512.0)
    far = max(near + 256.0, float(-ls[:, 2].min()) + 512.0)

    # Keep frustum square and texel-snapped to avoid shadow edge crawling
    span = max(right - left, top - bottom, 256.0)
    cx = 0.5 * (left + right)
    cy = 0.5 * (bottom + top)
    texel = span / max(1.0, float(shadow_map_size))
    cx = math.floor(cx / texel) * texel
    cy = math.floor(cy / texel) * texel
    half_span = 0.5 * span
    proj = ortho_matrix(cx - half_span, cx + half_span, cy - half_span, cy + half_span, near, far)
    return (proj.astype(np.float64) @ view).astype(np.float32)


# ------------------------------------------------------------------ Near-camera grass mesh builder

@dataclass(frozen=True)
class GrassTuftMesh:
    """Interleaved float32 vertices ``(x, y, z, nx, ny, nz, tip_t, color_var)`` for crossed grass blades."""

    vertices: np.ndarray  # (N, 8) float32
    vertex_count: int
    root_rgb: tuple[float, float, float]
    tip_rgb: tuple[float, float, float]


def grass_palette_for_style(style: TerrainStyle | None) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return biome-matched natural ``(root_rgb, tip_rgb)`` for near-camera detail grass preview."""

    if style is TerrainStyle.MESA:
        return ((0.24, 0.21, 0.12), (0.42, 0.37, 0.21))
    if style in (TerrainStyle.HIGHLANDS, TerrainStyle.MOUNTAIN_FORTRESS):
        return ((0.14, 0.21, 0.11), (0.29, 0.36, 0.20))
    if style is TerrainStyle.ISLANDS:
        return ((0.11, 0.23, 0.10), (0.25, 0.40, 0.16))
    if style is TerrainStyle.COAST:
        return ((0.13, 0.22, 0.10), (0.28, 0.38, 0.17))
    return ((0.13, 0.21, 0.10), (0.28, 0.37, 0.16))


def _effective_grass_style(
    style: TerrainStyle | None,
    textures: object | None,
) -> tuple[TerrainStyle | None, bool]:
    """Return ``(effective_style, suppressed)`` so desert-sand & frozen alpine-fortress snow never sprout green grass tufts."""

    if textures is None or not getattr(textures, "has_surface_overrides", lambda: False)():
        return style, (style is TerrainStyle.MOUNTAIN_FORTRESS)
    preset_key = getattr(textures, "preset_key", None)
    if preset_key == "arid_sand_rock":
        return TerrainStyle.MESA, True
    if preset_key == "colorado_cliff":
        return TerrainStyle.MESA, False
    if preset_key == "alpine_snow":
        return TerrainStyle.HIGHLANDS, (style is TerrainStyle.MOUNTAIN_FORTRESS)
    if preset_key in ("coastal_sand_grass", "tropical_archipelago"):
        return TerrainStyle.COAST, False
    if preset_key == "canyon_grass":
        return TerrainStyle.CANYON, False
    slots = getattr(textures, "slots", None)
    main_mat = (getattr(slots, "main_material", None) or "").lower()
    if main_mat:
        if "blend_mesa" in main_mat:
            return TerrainStyle.MESA, False
        if ("sand" in main_mat or "desert" in main_mat) and "grass" not in main_mat:
            return TerrainStyle.MESA, True
        if "snow" in main_mat or "ice" in main_mat:
            return TerrainStyle.HIGHLANDS, (style is TerrainStyle.MOUNTAIN_FORTRESS)
        if "coast" in main_mat:
            return TerrainStyle.COAST, False
        if "grass" in main_mat or "meadow" in main_mat:
            return TerrainStyle.CANYON, False
    return style, (style is TerrainStyle.MOUNTAIN_FORTRESS)


def build_grass_tuft_mesh(
    field: HeightField,
    *,
    style: TerrainStyle | None = None,
    water_level_hu: float | None = None,
    seed: int = 0,
    max_tufts: int = 3600,
    max_slope_deg: float = 24.0,
    splat_rgba: np.ndarray | None = None,
    structures: tuple = (),
    exclusion_zones: tuple = (),
    erase_strokes: tuple = (),
    focus_center_xy: tuple[float, float] | None = None,
    focus_radius_hu: float | None = None,
    textures: object | None = None,
) -> GrassTuftMesh:
    """Deterministically scatter crossed-quad grass tufts over flat, dry grassy terrain.

    Honors ``splat_rgba`` (matching ``detail.vbsp`` and Paket 2 ``TexturePaintStroke``s),
    ``structures`` footprints, ``EXCLUSION`` zones, ``FoliageEraseStroke``s, active
    ``textures`` preset/material overrides, and optional camera-focused dense local
    patches for Walk/Drive & close ground-level inspection.
    """

    style, suppressed = _effective_grass_style(style, textures)
    root_rgb, tip_rgb = grass_palette_for_style(style)
    if suppressed:
        return GrassTuftMesh(np.zeros((0, 8), dtype=np.float32), 0, root_rgb, tip_rgb)
    values = np.asarray(field.values, dtype=np.float64)
    rows, cols = values.shape
    if rows < 3 or cols < 3 or max_tufts <= 0:
        return GrassTuftMesh(np.zeros((0, 8), dtype=np.float32), 0, root_rgb, tip_rgb)

    dx = float(field.world_width_hu) / max(1, cols - 1)
    dy = float(field.world_height_hu) / max(1, rows - 1)
    gy, gx = np.gradient(values, dy, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    # Keep grass off steep cliffs, underwater beds, and wet beaches (matching detail.vbsp)
    eligible = slope_deg <= float(max_slope_deg)
    if water_level_hu is not None:
        eligible &= values >= (float(water_level_hu) + 32.0)
    # Keep slightly inset from map perimeter
    eligible[0, :] = False
    eligible[-1, :] = False
    eligible[:, 0] = False
    eligible[:, -1] = False

    half_w = float(field.world_width_hu) * 0.5
    half_h = float(field.world_height_hu) * 0.5

    focused = (
        focus_center_xy is not None
        and focus_radius_hu is not None
        and float(focus_radius_hu) > 128.0
    )
    if focused:
        fcx, fcy = float(focus_center_xy[0]), float(focus_center_xy[1])
        fr = float(focus_radius_hu)
        grid_x_1d = -half_w + np.arange(cols, dtype=np.float64) * dx
        grid_y_1d = -half_h + np.arange(rows, dtype=np.float64) * dy
        in_x = np.abs(grid_x_1d - fcx) <= fr
        in_y = np.abs(grid_y_1d - fcy) <= fr
        eligible &= in_y[:, None] & in_x[None, :]

    cand_r, cand_c = np.nonzero(eligible)
    if cand_r.size == 0:
        return GrassTuftMesh(np.zeros((0, 8), dtype=np.float32), 0, root_rgb, tip_rgb)

    rng_seed = (int(seed) ^ 0x5A17D3) & 0xFFFFFFFF
    if focused:
        # Snap seed to 512-HU anchor cell so local patch is deterministic & stable.
        ax = int(math.floor(float(focus_center_xy[0]) / 512.0)) & 0xFFFF
        ay = int(math.floor(float(focus_center_xy[1]) / 512.0)) & 0xFFFF
        rng_seed = (rng_seed ^ (ax * 0x9E37) ^ (ay * 0x85EB)) & 0xFFFFFFFF
    rng = np.random.default_rng(rng_seed)
    target = min(int(max_tufts), int(cand_r.size * (6 if focused else 2)))
    if style is TerrainStyle.MESA:
        target = min(target, 1200 if focused else 900)
    chosen = rng.integers(0, cand_r.size, size=target)

    jitter_x = rng.uniform(-0.48 * dx, 0.48 * dx, size=target)
    jitter_y = rng.uniform(-0.48 * dy, 0.48 * dy, size=target)
    xs = np.clip(-half_w + cand_c[chosen] * dx + jitter_x, -half_w + 64.0, half_w - 64.0)
    ys = np.clip(-half_h + cand_r[chosen] * dy + jitter_y, -half_h + 64.0, half_h - 64.0)

    # Bilinear height sampling on the exact grid
    fx_idx = np.clip((xs + half_w) / max(field.world_width_hu, 1.0) * (cols - 1), 0.0, cols - 1.0)
    fy_idx = np.clip((ys + half_h) / max(field.world_height_hu, 1.0) * (rows - 1), 0.0, rows - 1.0)
    x0 = np.minimum(np.floor(fx_idx).astype(np.int32), cols - 2)
    y0 = np.minimum(np.floor(fy_idx).astype(np.int32), rows - 2)
    tx = fx_idx - x0
    ty = fy_idx - y0
    zs = (
        values[y0, x0] * (1.0 - tx) * (1.0 - ty)
        + values[y0, x0 + 1] * tx * (1.0 - ty)
        + values[y0 + 1, x0] * (1.0 - tx) * ty
        + values[y0 + 1, x0 + 1] * tx * ty
    )

    keep = np.ones(xs.size, dtype=bool)
    # 1) Filter out any jittered sample that ended up underwater
    if water_level_hu is not None:
        keep &= zs >= (float(water_level_hu) + 28.0)

    # 2) Filter via splat_rgba (north-up uint8: R=alpha_main rock, G=path_mask dirt/road/sand)
    if splat_rgba is not None and splat_rgba.ndim == 3 and splat_rgba.shape[2] >= 2 and np.any(keep):
        sh, sw = splat_rgba.shape[0], splat_rgba.shape[1]
        sc = np.clip(((xs + half_w) / max(field.world_width_hu, 1.0) * sw).astype(np.int32), 0, sw - 1)
        sr = np.clip(((half_h - ys) / max(field.world_height_hu, 1.0) * sh).astype(np.int32), 0, sh - 1)
        alpha_main = splat_rgba[sr, sc, 0]
        path_mask = splat_rgba[sr, sc, 1]
        # Match detail.vbsp thresholds: grass only grows on grassy floor (not rock/cliff/dirt/sand)
        rock_thresh = 46 if style is TerrainStyle.MESA else 102  # ~0.18 / ~0.40 of 255
        keep &= (alpha_main <= rock_thresh) & (path_mask <= 84)

    # 3) Exclude Paket 3 structure footprints (bunker slabs, bridge ramps, retaining walls)
    if structures and np.any(keep):
        from core.structures import point_inside_structure_footprint

        active_idx = np.flatnonzero(keep)
        for s in structures:
            for idx in active_idx:
                if keep[idx] and point_inside_structure_footprint(s, float(xs[idx]), float(ys[idx]), margin_hu=16.0):
                    keep[idx] = False

    # 4) Exclude Paket 2 EXCLUSION polygon zones & FoliageEraseStrokes
    if exclusion_zones and np.any(keep):
        from core.prop_zones import points_in_polygon

        for zone in exclusion_zones:
            pts = getattr(zone, "points", ())
            if len(pts) >= 3:
                keep &= ~points_in_polygon(xs, ys, pts)
    if erase_strokes and np.any(keep):
        from core.prop_zones import point_in_erase_strokes

        active_idx = np.flatnonzero(keep)
        for idx in active_idx:
            if keep[idx] and point_in_erase_strokes(float(xs[idx]), float(ys[idx]), "bush", erase_strokes):
                keep[idx] = False

    xs, ys, zs = xs[keep], ys[keep], zs[keep]
    n = int(xs.size)
    if n == 0:
        return GrassTuftMesh(np.zeros((0, 8), dtype=np.float32), 0, root_rgb, tip_rgb)

    angles = rng.uniform(0.0, math.pi * 2.0, size=n)
    half_widths = rng.uniform(8.5, 15.0, size=n) if focused else rng.uniform(4.5, 8.5, size=n)
    heights = rng.uniform(16.0, 29.0, size=n) if focused else rng.uniform(14.0, 26.0, size=n)
    if style is TerrainStyle.MESA:
        heights *= 0.72
    color_var = rng.uniform(0.0, 1.0, size=n)

    # 4 fanned tapered triangular blades per tuft -> 4 triangles -> 12 vertices per tuft
    verts = np.empty((n, 12, 8), dtype=np.float32)
    blade_specs = (
        (0.0, 1.0, 0.38),
        (math.pi * 0.5, 0.88, 0.44),
        (math.pi * 1.05, 0.78, 0.50),
        (math.pi * 1.55, 0.94, 0.34),
    )
    for b_idx, (angle_off, h_scale, lean) in enumerate(blade_specs):
        ang = angles + angle_off
        ca = np.cos(ang)
        sa = np.sin(ang)
        # Base width perpendicular to blade lean direction
        dx_w = -sa * half_widths
        dy_w = ca * half_widths
        # Tip fans outward along (ca, sa) so tufts look organic instead of vertical rectangles
        tip_lean = heights * h_scale * lean
        nx = (ca * 0.30).astype(np.float32)
        ny = (sa * 0.30).astype(np.float32)
        nz = np.full(n, 0.954, dtype=np.float32)

        x_l = (xs - dx_w).astype(np.float32)
        y_l = (ys - dy_w).astype(np.float32)
        x_r = (xs + dx_w).astype(np.float32)
        y_r = (ys + dy_w).astype(np.float32)
        x_t = (xs + ca * tip_lean).astype(np.float32)
        y_t = (ys + sa * tip_lean).astype(np.float32)
        z_b = (zs - 2.0).astype(np.float32)
        z_t = (zs + heights * h_scale).astype(np.float32)
        cv = color_var.astype(np.float32)

        base = b_idx * 3
        verts[:, base + 0, :] = np.stack([x_l, y_l, z_b, nx, ny, nz, np.zeros(n, np.float32), cv], axis=1)
        verts[:, base + 1, :] = np.stack([x_r, y_r, z_b, nx, ny, nz, np.zeros(n, np.float32), cv], axis=1)
        verts[:, base + 2, :] = np.stack([x_t, y_t, z_t, nx, ny, nz, np.ones(n, np.float32), cv], axis=1)

    flat = np.ascontiguousarray(verts.reshape(-1, 8), dtype=np.float32)
    return GrassTuftMesh(flat, int(flat.shape[0]), root_rgb, tip_rgb)


# ------------------------------------------------------------------ GPU Shadow Map FBO controller

class GLShadowMap:
    """Manages an OpenGL 3.3 Core R32F depth-shadow FBO and caster shaders."""

    def __init__(self, size: int = DEFAULT_SHADOW_MAP_SIZE) -> None:
        self.size: int = max(256, int(size))
        self.fbo: QOpenGLFramebufferObject | None = None
        self.terrain_prog: QOpenGLShaderProgram | None = None
        self.prop_prog: QOpenGLShaderProgram | None = None
        self.available: bool = False
        self.dirty: bool = True
        self.light_mvp: np.ndarray = np.eye(4, dtype=np.float32)

    @property
    def texel_size(self) -> float:
        return 1.0 / float(self.size)

    def mark_dirty(self) -> None:
        self.dirty = True

    def _allocate_fbo(self, size: int, gl) -> QOpenGLFramebufferObject | None:
        fmt = QOpenGLFramebufferObjectFormat()
        fmt.setAttachment(QOpenGLFramebufferObject.Attachment.Depth)
        fmt.setInternalTextureFormat(GL_R32F)
        fbo = QOpenGLFramebufferObject(QSize(size, size), fmt)
        if not fbo.isValid():
            return None
        tex_id = int(fbo.texture())
        gl.glActiveTexture(GL_TEXTURE0)
        gl.glBindTexture(GL_TEXTURE_2D, tex_id)
        gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
        gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
        gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
        gl.glBindTexture(GL_TEXTURE_2D, 0)
        return fbo

    def initialize(self, parent_qobj, gl) -> bool:
        """Create shadow shader programs and the R32F depth FBO inside an active GL context."""

        self.terrain_prog = self._compile(parent_qobj, SHADOW_TERRAIN_VERT, SHADOW_TERRAIN_FRAG)
        self.prop_prog = self._compile(parent_qobj, SHADOW_PROP_VERT, SHADOW_PROP_FRAG)
        if self.terrain_prog is None or self.prop_prog is None:
            self.available = False
            return False
        fbo = self._allocate_fbo(self.size, gl)
        if fbo is None:
            self.available = False
            return False
        self.fbo = fbo
        self.available = True
        self.dirty = True
        return True

    def resize(self, new_size: int, gl) -> bool:
        """Recreate the R32F shadow FBO at *new_size* inside an active GL context."""

        target = max(256, int(new_size))
        if target == self.size and self.fbo is not None and self.available:
            return True
        self.size = target
        if not self.available or gl is None:
            self.dirty = True
            return False
        new_fbo = self._allocate_fbo(target, gl)
        if new_fbo is None:
            return False
        if self.fbo is not None:
            del self.fbo
        self.fbo = new_fbo
        self.dirty = True
        return True

    def bind_texture(self, gl, unit: int) -> bool:
        if not self.available or self.fbo is None:
            return False
        gl.glActiveTexture(GL_TEXTURE0 + int(unit))
        gl.glBindTexture(GL_TEXTURE_2D, int(self.fbo.texture()))
        return True

    def release_texture(self, gl, unit: int) -> None:
        gl.glActiveTexture(GL_TEXTURE0 + int(unit))
        gl.glBindTexture(GL_TEXTURE_2D, 0)
        gl.glActiveTexture(GL_TEXTURE0)

    def destroy(self) -> None:
        if self.fbo is not None:
            del self.fbo
            self.fbo = None
        self.terrain_prog = None
        self.prop_prog = None
        self.available = False
        self.dirty = True

    @staticmethod
    def _compile(parent_qobj, vert_src: str, frag_src: str) -> QOpenGLShaderProgram | None:
        prog = QOpenGLShaderProgram(parent_qobj)
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Vertex, vert_src):
            return None
        if not prog.addShaderFromSourceCode(QOpenGLShader.ShaderTypeBit.Fragment, frag_src):
            return None
        if not prog.link():
            return None
        return prog


__all__ = [
    "DEFAULT_SHADOW_MAP_SIZE",
    "GLSL_SHADOW_SAMPLER",
    "GLShadowMap",
    "GL_CLAMP_TO_EDGE",
    "GL_NEAREST",
    "GL_POLYGON_OFFSET_FILL",
    "GL_R32F",
    "GL_TEXTURE0",
    "GL_TEXTURE_2D",
    "GRASS_FRAG",
    "GRASS_VERT",
    "GrassTuftMesh",
    "SHADOW_PROP_FRAG",
    "SHADOW_PROP_VERT",
    "SHADOW_TERRAIN_FRAG",
    "SHADOW_TERRAIN_VERT",
    "build_grass_tuft_mesh",
    "compute_sun_light_mvp",
    "grass_palette_for_style",
    "ortho_matrix",
]
