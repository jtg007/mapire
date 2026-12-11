"""OpenGL 3.3 Core shaders and GPU asset upload helpers for true-to-game 3D preview (D-158).

Uses pure ``PySide6.QtOpenGL`` (zero PyOpenGL dependency).  All shaders and GPU
resources degrade gracefully when no Empires game directory is present.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import math

import numpy as np
from shiboken6 import VoidPtr
from PySide6.QtGui import QImage, QMatrix3x3, QOpenGLContext
from PySide6.QtOpenGL import QOpenGLBuffer, QOpenGLTexture

from source.mdl_read import GameModelLibrary, ParsedModel, ScopedModelLibrary
from source.preview_assets import SkyboxCubemap

from .accent_lights_3d import GLSL_ACCENT_LIGHTS_EVAL
from .gl_shadows_3d import GLSL_SHADOW_SAMPLER

# Standard OpenGL 3.3 Core numeric constants.
GL_TRIANGLES = 0x0004
GL_UNSIGNED_INT = 0x1405
GL_FLOAT = 0x1406
GL_DEPTH_TEST = 0x0B71
GL_LEQUAL = 0x0203
GL_BLEND = 0x0BE2
GL_SRC_ALPHA = 0x0302
GL_ONE_MINUS_SRC_ALPHA = 0x0303
GL_CULL_FACE = 0x0B44
GL_TEXTURE_CUBE_MAP_SEAMLESS = 0x884F
GL_RGBA8 = 0x8058
GL_COLOR_BUFFER_BIT = 0x00004000
GL_DEPTH_BUFFER_BIT = 0x00000100

# ------------------------------------------------------------------ Skybox shader

SKY_VERT = """
#version 330 core
in vec2 aPos;
out vec2 vNdc;
void main() {
    vNdc = aPos;
    gl_Position = vec4(aPos, 0.9999, 1.0);
}
"""

SKY_FRAG = """
#version 330 core
in vec2 vNdc;
out vec4 fragColor;
uniform mat4 uInvVP;
uniform vec3 uSunDir;
uniform vec3 uFogColor;
uniform vec3 uZenithColor;
uniform vec3 uSunColor;
uniform samplerCube uSkyCube;
uniform int uHasSkyCube;
uniform int uShowSunDisc;
void main() {
    vec4 nearP = uInvVP * vec4(vNdc, -1.0, 1.0);
    vec4 farP  = uInvVP * vec4(vNdc,  1.0, 1.0);
    vec3 dir = normalize(farP.xyz / farP.w - nearP.xyz / nearP.w);
    vec3 sky;
    if (uHasSkyCube == 1) {
        // Source Z-up (wx, wy, wz) -> OpenGL cubemap (wx, wz, wy)
        sky = texture(uSkyCube, vec3(dir.x, dir.z, dir.y)).rgb;
        // Blend subtle sun bloom only when env_sun is active (avoid overwriting Cycles moon!)
        if (uShowSunDisc == 1) {
            float sunDot = max(dot(dir, normalize(uSunDir)), 0.0);
            sky += uSunColor * (pow(sunDot, 48.0) * 0.14 + smoothstep(0.9982, 0.9995, sunDot) * 0.65);
        }
    } else {
        float h = clamp(dir.z, 0.0, 1.0);
        sky = mix(uFogColor, uZenithColor, pow(h, 0.52));
        if (dir.z < 0.0) {
            sky = mix(uFogColor, uFogColor * 0.55, clamp(-dir.z * 3.0, 0.0, 1.0));
        }
        if (uShowSunDisc == 1) {
            float sunDot = max(dot(dir, normalize(uSunDir)), 0.0);
            sky += uSunColor * (pow(sunDot, 16.0) * 0.28 + smoothstep(0.9975, 0.9993, sunDot) * 1.4);
        }
    }
    fragColor = vec4(clamp(sky, 0.0, 1.0), 1.0);
}
"""

# ------------------------------------------------------------------ High-res GPU terrain shader

TERRAIN_VERT = """
#version 330 core
in vec3 aPos;
in vec3 aNormal;
in vec2 aUv;
out vec3 vWorldPos;
out vec3 vRawPos;
out vec3 vNormal;
out vec2 vUv;
uniform mat4 uMVP;
uniform float uZScale;
void main() {
    vec3 p = vec3(aPos.x, aPos.y, aPos.z * uZScale);
    vec3 n = normalize(vec3(aNormal.x * uZScale, aNormal.y * uZScale, aNormal.z));
    vWorldPos = p;
    vRawPos = aPos;
    vNormal = n;
    vUv = aUv;
    gl_Position = uMVP * vec4(p, 1.0);
}
"""

TERRAIN_FRAG = """
#version 330 core
in vec3 vWorldPos;
in vec3 vRawPos;
in vec3 vNormal;
in vec2 vUv;
out vec4 fragColor;

uniform sampler2D uBaseTex;
uniform sampler2D uOverlayTex;
uniform int uUseOverlay;
uniform int uPreLit;
uniform int uUseGpuTerrain;

// High-res world-space terrain slots
uniform sampler2D uMainTex0;
uniform sampler2D uMainTex1;
uniform sampler2D uPathTex0;
uniform sampler2D uPathTex1;
uniform sampler2D uSplatTex;
uniform sampler2D uLightTex;
uniform sampler2D uTrackTex;
uniform float uMainScale0;
uniform float uMainScale1;
uniform int uMainSeamless0;
uniform int uMainSeamless1;
uniform float uPathScale0;
uniform float uPathScale1;
uniform int uPathSeamless0;
uniform int uPathSeamless1;
uniform int uHasPath;

// Calibrated light_environment parameters
uniform vec3 uSunDir;
uniform vec3 uSunRgb;
uniform float uSunGain;
uniform vec3 uAmbientRgb;
uniform float uAmbientGain;

// Water shoreline darkening
uniform int uHasWater;
uniform float uWaterLevel;

// Atmosphere & directional two-color fog (matches Source env_fog_controller + sky_camera)
uniform vec3 uEyePos;
uniform vec3 uFogColor;
uniform vec3 uFogColor2;
uniform vec3 uFogDir;
uniform float uFogMaxDensity;
uniform int uUseFog;
uniform float uFogStart;
uniform float uFogEnd;

// Real-time directional sun shadow map (2048x2048 R32F + 3x3 PCF)
uniform sampler2D uShadowMap;
uniform mat4 uLightMVP;
uniform int uShadowsEnabled;
uniform float uShadowTexelSize;

// Optional screen-space wireframe & displacement tile grid overlay
uniform int uShowWireframe;
uniform vec2 uGridCells;
uniform vec2 uTileCells;

// Optional view-only Z-Cutaway plane (raw Hammer Units, independent of uZScale)
uniform int uCutawayEnabled;
uniform float uCutawayZ;

""" + GLSL_SHADOW_SAMPLER + GLSL_ACCENT_LIGHTS_EVAL + """

vec4 sampleWorldTex(sampler2D tex, vec3 pos, vec3 n, float scale, int seamless, float dist) {
    vec4 nearCol;
    if (seamless == 1) {
        // Source $seamless_scale triplanar projection (prevents vertical stretching on cliffs)
        vec3 w = pow(abs(n), vec3(4.0));
        w /= max(w.x + w.y + w.z, 1e-4);
        vec4 cXY = texture(tex, vec2(pos.x * scale, -pos.y * scale));
        vec4 cXZ = texture(tex, vec2(pos.x * scale, -pos.z * scale));
        vec4 cYZ = texture(tex, vec2(pos.y * scale, -pos.z * scale));
        nearCol = cXY * w.z + cXZ * w.y + cYZ * w.x;
    } else if (abs(n.z) < 0.72) {
        // Slope-compensated wall UVs on steep cliffs (>44 deg, matching VMF compensate_slope_texture)
        vec3 w = pow(abs(n), vec3(4.0));
        w /= max(w.x + w.y + w.z, 1e-4);
        vec4 cXY = texture(tex, vec2(pos.x * scale, -pos.y * scale));
        vec4 cXZ = texture(tex, vec2(pos.x * scale, -pos.z * scale));
        vec4 cYZ = texture(tex, vec2(pos.y * scale, -pos.z * scale));
        float wallT = smoothstep(0.72, 0.50, abs(n.z));
        nearCol = mix(cXY, cXY * w.z + cXZ * w.y + cYZ * w.x, wallT);
    } else {
        nearCol = texture(tex, vec2(pos.x * scale, -pos.y * scale));
    }
    // 37-deg rotated low-frequency macro blend eliminates distant grid tiling on large meadows & cliffs
    vec3 rpos = vec3(
        pos.x * 0.7986 - pos.y * 0.6018,
        pos.x * 0.6018 + pos.y * 0.7986,
        pos.z
    );
    float macroScale = scale * 0.27;
    vec4 macroCol;
    if (seamless == 1 || abs(n.z) < 0.72) {
        vec3 w = pow(abs(n), vec3(4.0));
        w /= max(w.x + w.y + w.z, 1e-4);
        vec4 cXY = texture(tex, vec2(rpos.x * macroScale, -rpos.y * macroScale));
        vec4 cXZ = texture(tex, vec2(rpos.x * macroScale, -rpos.z * macroScale));
        vec4 cYZ = texture(tex, vec2(rpos.y * macroScale, -rpos.z * macroScale));
        macroCol = (seamless == 1)
            ? (cXY * w.z + cXZ * w.y + cYZ * w.x)
            : mix(cXY, cXY * w.z + cXZ * w.y + cYZ * w.x, smoothstep(0.72, 0.50, abs(n.z)));
    } else {
        macroCol = texture(tex, vec2(rpos.x * macroScale, -rpos.y * macroScale));
    }
    float distBlend = clamp((dist - 1600.0) / 8500.0, 0.12, 0.44);
    // Keep packed $blendmodulatetexture channel (.a) razor-crisp at near scale for alpine snow crusts.
    return vec4(mix(nearCol.rgb, macroCol.rgb, distBlend), nearCol.a);
}

float applyBlendModulate(float alpha, float modG, float modR) {
    if (modR >= 0.97) {
        return alpha;
    }
    float minb = clamp(modG - modR, 0.01, 0.98);
    float maxb = clamp(modG + modR, minb + 0.01, 0.99);
    return smoothstep(minb, maxb, alpha);
}

vec3 softHighlight(vec3 c) {
    // Gentle Source-HDR-style highlight shoulder above 0.72 so bright sand & snow keep texture detail
    vec3 lo = min(c, vec3(0.72));
    vec3 hi = max(c - vec3(0.72), vec3(0.0));
    return lo + (hi * 0.28) / (hi + vec3(0.28));
}

void main() {
    if (uCutawayEnabled == 1 && vRawPos.z > uCutawayZ) {
        discard;
    }
    vec3 n = normalize(vNormal);
    vec3 l = normalize(uSunDir);
    float ndl = max(dot(n, l), 0.0);
    vec3 col;

    float camDist = length(vWorldPos - uEyePos);
    if (uUseGpuTerrain == 1) {
        vec4 splat = texture(uSplatTex, vUv);
        vec4 lm = texture(uLightTex, vUv);
        float alphaMain = splat.r;
        float pathMask = splat.g;
        float alphaPath = splat.b;

        vec4 m0 = sampleWorldTex(uMainTex0, vRawPos, n, uMainScale0, uMainSeamless0, camDist);
        vec4 m1 = sampleWorldTex(uMainTex1, vRawPos, n, uMainScale1, uMainSeamless1, camDist);
        float modAlphaMain = applyBlendModulate(alphaMain, m0.a, m1.a);
        vec3 albedo = mix(m0.rgb, m1.rgb, modAlphaMain);

        if (uHasPath == 1 && pathMask > 0.005) {
            vec4 p0 = sampleWorldTex(uPathTex0, vRawPos, n, uPathScale0, uPathSeamless0, camDist);
            vec4 p1 = sampleWorldTex(uPathTex1, vRawPos, n, uPathScale1, uPathSeamless1, camDist);
            float modAlphaPath = applyBlendModulate(alphaPath, p0.a, p1.a);
            vec3 pathCol = mix(p0.rgb, p1.rgb, modAlphaPath);
            float pathBlend = smoothstep(0.02, 0.28, pathMask) * (1.0 - smoothstep(0.42, 0.72, modAlphaMain));
            albedo = mix(albedo, pathCol, pathBlend);
        }

        // Subtle high-frequency detail modulation from world position so flat grass/snow feels crisp up close
        float micro = sin(vRawPos.x * 0.055) * cos(vRawPos.y * 0.055) * 0.025
                    + sin((vRawPos.x + vRawPos.y) * 0.019) * 0.02;
        albedo = clamp(albedo * (1.0 + micro), 0.0, 1.0);

        // Road track decals (100% matching export track_overlay_mode & width)
        vec4 track = texture(uTrackTex, vUv);
        if (track.a > 0.005) {
            albedo = mix(albedo, track.rgb, track.a);
        }

        // Subtle wet-shoreline darkening just above & below water level
        if (uHasWater == 1) {
            float above = vRawPos.z - uWaterLevel;
            float wet = smoothstep(26.0, -6.0, above);
            albedo *= mix(1.0, 0.78, wet * 0.85);
        }

        float sunVis = lm.r;
        float ao = lm.g + 0.5;
        float propShadow = lm.b;
        float rtShadow = 1.0;
        if (uShadowsEnabled == 1) {
            rtShadow = sampleSunShadowPCF(uShadowMap, uLightMVP, vWorldPos, n, l, uShadowTexelSize);
        }
        float effectiveSunVis = (uShadowsEnabled == 1) ? min(sunVis, rtShadow) : (sunVis * propShadow);
        float contactShadow = (uShadowsEnabled == 1) ? mix(0.88, 1.0, propShadow) : 1.0;
        float hemi = mix(0.84, 1.08, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
        vec3 direct = uSunRgb * (uSunGain * ndl * effectiveSunVis * contactShadow);
        vec3 amb = uAmbientRgb * (uAmbientGain * ao * hemi * mix(0.84, 1.0, min(propShadow, mix(0.75, 1.0, rtShadow))));
        vec3 accent = evalAccentLights(vWorldPos, n);
        col = softHighlight(albedo * (direct + amb + accent));
    } else {
        vec3 base = texture(uBaseTex, vUv).rgb;
        float rtShadow = (uShadowsEnabled == 1)
            ? sampleSunShadowPCF(uShadowMap, uLightMVP, vWorldPos, n, l, uShadowTexelSize)
            : 1.0;
        if (uPreLit == 1) {
            float boost = (0.94 + 0.12 * ndl) * mix(0.76, 1.0, rtShadow);
            col = base * boost;
        } else {
            col = base * (0.48 + 0.65 * ndl * rtShadow);
        }
    }

    if (uUseOverlay == 1) {
        vec4 ov = texture(uOverlayTex, vUv);
        col = mix(col, ov.rgb, ov.a);
    }

    if (uShowWireframe == 1) {
        vec2 g = vUv * max(uGridCells, vec2(1.0));
        vec2 f = fract(g);
        vec2 fw = max(fwidth(g), vec2(1e-4));
        vec2 edge = min(f, 1.0 - f) / fw;
        float diag = abs(f.x - f.y) / max(fwidth(f.x - f.y), 1e-4);
        float cellLine = 1.0 - clamp(min(min(edge.x, edge.y), diag), 0.0, 1.0);

        vec2 tg = vUv * max(uTileCells, vec2(1.0));
        vec2 tf = fract(tg);
        vec2 tfw = max(fwidth(tg), vec2(1e-4));
        vec2 tedge = min(tf, 1.0 - tf) / (tfw * 1.6);
        float tileLine = 1.0 - clamp(min(tedge.x, tedge.y), 0.0, 1.0);

        col = mix(col, vec3(0.08, 0.14, 0.18), cellLine * 0.42);
        col = mix(col, vec3(0.16, 0.92, 0.98), tileLine * 0.72);
    }

    if (uUseFog == 1) {
        vec3 delta = vWorldPos - uEyePos;
        float dist = length(delta);
        vec3 viewRay = delta / max(dist, 1e-4);
        float dirT = clamp(dot(viewRay, normalize(uFogDir)) * 0.5 + 0.5, 0.0, 1.0);
        vec3 fogRgb = mix(uFogColor, uFogColor2, dirT);
        float f = min(clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 1.0), 0.0, 1.0), clamp(uFogMaxDensity, 0.0, 0.95));
        col = mix(col, fogRgb, f);
    }

    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

# ------------------------------------------------------------------ Textured 3D-skybox horizon shader

HORIZON_VERT = """
#version 330 core
in vec3 aPos;
in vec3 aNormal;
in float aAlpha;
out vec3 vWorldPos;
out vec3 vRawPos;
out vec3 vNormal;
out float vAlpha;
uniform mat4 uMVP;
uniform float uZScale;
void main() {
    vec3 p = vec3(aPos.x, aPos.y, aPos.z * uZScale);
    vec3 n = normalize(vec3(aNormal.x * uZScale, aNormal.y * uZScale, aNormal.z));
    vWorldPos = p;
    vRawPos = aPos;
    vNormal = n;
    vAlpha = aAlpha;
    gl_Position = uMVP * vec4(p, 1.0);
}
"""

HORIZON_FRAG = """
#version 330 core
in vec3 vWorldPos;
in vec3 vRawPos;
in vec3 vNormal;
in float vAlpha;
out vec4 fragColor;

uniform sampler2D uSkyTex0;
uniform sampler2D uSkyTex1;
uniform sampler2D uSkySandTex;
uniform sampler2D uLightTex;
uniform sampler2D uSplatTex;
uniform int uHasBorderMaps;
uniform float uSkyScale0;
uniform float uSkyScale1;
uniform float uSkySandScale;
uniform int uHasSand;
uniform int uHasWater;
uniform float uWaterLevel;
uniform vec2 uMapHalfSize;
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

vec4 sampleTriplanar(sampler2D tex, vec3 pos, vec3 n, float scale) {
    vec3 w = pow(abs(n), vec3(4.0));
    w /= max(w.x + w.y + w.z, 1e-4);
    vec4 cXY = texture(tex, vec2(pos.x * scale, -pos.y * scale));
    vec4 cXZ = texture(tex, vec2(pos.x * scale, -pos.z * scale));
    vec4 cYZ = texture(tex, vec2(pos.y * scale, -pos.z * scale));
    return cXY * w.z + cXZ * w.y + cYZ * w.x;
}

float applyBlendModulateHorizon(float alpha, float modG, float modR) {
    if (modR >= 0.97) {
        return alpha;
    }
    float minb = clamp(modG - modR, 0.01, 0.98);
    float maxb = clamp(modG + modR, minb + 0.01, 0.99);
    return smoothstep(minb, maxb, alpha);
}

void main() {
    vec3 n = normalize(vNormal);
    vec3 l = normalize(uSunDir);
    float ndl = max(dot(n, l), 0.0);

    // Distance strictly outside the main map border (0 at the seam): match main-map UV scale
    // 1:1 across the boundary and blend gently to rotated macro detail far out on distant massifs.
    vec2 outXY = max(abs(vRawPos.xy) - uMapHalfSize, vec2(0.0));
    float distOut = length(outXY);
    float farScaleT = smoothstep(1400.0, 9600.0, distOut);
    vec3 rpos = vec3(
        vRawPos.x * 0.7986 - vRawPos.y * 0.6018,
        vRawPos.x * 0.6018 + vRawPos.y * 0.7986,
        vRawPos.z
    );
    vec4 t0Near = sampleTriplanar(uSkyTex0, vRawPos, n, uSkyScale0);
    vec4 t0Far  = sampleTriplanar(uSkyTex0, rpos, n, uSkyScale0 * 0.28);
    vec4 t1Near = sampleTriplanar(uSkyTex1, vRawPos, n, uSkyScale1);
    vec4 t1Far  = sampleTriplanar(uSkyTex1, rpos, n, uSkyScale1 * 0.28);
    vec3 t0 = mix(t0Near.rgb, t0Far.rgb, clamp(0.18 + 0.44 * farScaleT, 0.0, 0.62));
    vec3 t1 = mix(t1Near.rgb, t1Far.rgb, clamp(0.18 + 0.44 * farScaleT, 0.0, 0.62));
    float borderBlend = smoothstep(0.0, 768.0, distOut);
    float effAlpha = clamp(vAlpha, 0.0, 1.0);
    float sunVis = 1.0;
    float ao = 1.0;
    if (uHasBorderMaps == 1) {
        vec2 mapUv = clamp(
            vec2(
                (vRawPos.x + uMapHalfSize.x) / max(2.0 * uMapHalfSize.x, 1.0),
                1.0 - (vRawPos.y + uMapHalfSize.y) / max(2.0 * uMapHalfSize.y, 1.0)
            ),
            vec2(0.001),
            vec2(0.999)
        );
        float borderAlpha = texture(uSplatTex, mapUv).r;
        effAlpha = mix(borderAlpha, effAlpha, borderBlend);
        vec4 lm = texture(uLightTex, mapUv);
        float lightFade = smoothstep(0.0, 1800.0, distOut);
        sunVis = mix(lm.r, 1.0, lightFade);
        ao = mix(lm.g + 0.5, 1.0, lightFade);
    }
    float modEffAlpha = applyBlendModulateHorizon(effAlpha, t0Near.a, t1Near.a);
    vec3 albedo = mix(t0, t1, modEffAlpha);
    float micro = (sin(vRawPos.x * 0.055) * cos(vRawPos.y * 0.055) * 0.025
                + sin((vRawPos.x + vRawPos.y) * 0.019) * 0.02) * (1.0 - farScaleT);
    albedo = clamp(albedo * (1.0 + micro), 0.0, 1.0);

    // Coastal beach sand & wet-shoreline continuation matching TERRAIN_FRAG seamlessly across borders
    if (uHasWater == 1) {
        float above = vRawPos.z - uWaterLevel;
        if (uHasSand == 1) {
            float sandElev = 1.0 - smoothstep(40.0, 102.0, above);
            float gentleSlope = smoothstep(0.86, 0.96, n.z);
            float sandMask = (above <= 12.0) ? 1.0 : (sandElev * gentleSlope);
            if (sandMask > 0.005) {
                vec3 sandCol = sampleTriplanar(uSkySandTex, vRawPos, n, uSkySandScale).rgb;
                albedo = mix(albedo, sandCol, sandMask);
            }
        }
        float wet = smoothstep(26.0, -6.0, above);
        albedo *= mix(1.0, 0.78, wet * 0.85);
    }

    float hemi = mix(0.84, 1.08, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
    vec3 lit = albedo * (uSunRgb * (uSunGain * ndl * sunVis) + uAmbientRgb * (uAmbientGain * ao * hemi));
    vec3 lo = min(lit, vec3(0.72));
    vec3 hi = max(lit - vec3(0.72), vec3(0.0));
    vec3 col = lo + (hi * 0.28) / (hi + vec3(0.28));
    if (uUseFog == 1) {
        vec3 delta = vWorldPos - uEyePos;
        float dist = length(delta);
        vec3 viewRay = delta / max(dist, 1e-4);
        float dirT = clamp(dot(viewRay, normalize(uFogDir)) * 0.5 + 0.5, 0.0, 1.0);
        vec3 fogRgb = mix(uFogColor, uFogColor2, dirT);
        float f = min(clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 1.0), 0.0, 1.0), clamp(uFogMaxDensity, 0.0, 0.95));
        float abyssMist = smoothstep(-1050.0, -2100.0, vRawPos.z) * smoothstep(2200.0, 7200.0, distOut);
        col = mix(col, fogRgb, max(f, abyssMist * 0.94));
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

# ------------------------------------------------------------------ Reflective translucent 3D water shader

WATER_VERT = """
#version 330 core
in vec3 aPos;
in float aDepth;
out vec3 vWorldPos;
out vec3 vRawPos;
out float vDepth;
uniform mat4 uMVP;
uniform float uZScale;
void main() {
    vec3 p = vec3(aPos.x, aPos.y, aPos.z * uZScale);
    vWorldPos = p;
    vRawPos = aPos;
    vDepth = aDepth;
    gl_Position = uMVP * vec4(p, 1.0);
}
"""

WATER_FRAG = """
#version 330 core
in vec3 vWorldPos;
in vec3 vRawPos;
in float vDepth;
out vec4 fragColor;

uniform samplerCube uSkyCube;
uniform int uHasSkyCube;
uniform vec3 uSunDir;
uniform vec3 uSunColor;
uniform vec3 uFogColor;
uniform vec3 uFogColor2;
uniform vec3 uFogDir;
uniform float uFogMaxDensity;
uniform vec3 uZenithColor;
uniform vec3 uEyePos;
uniform int uUseFog;
uniform float uFogStart;
uniform float uFogEnd;
uniform int uTropical;
uniform float uTime;
uniform sampler2D uShadowMap;
uniform mat4 uLightMVP;
uniform int uShadowsEnabled;
uniform float uShadowTexelSize;
uniform int uCutawayEnabled;
uniform float uCutawayZ;

""" + GLSL_SHADOW_SAMPLER + GLSL_ACCENT_LIGHTS_EVAL + """

vec3 sampleSky(vec3 dir) {
    if (uHasSkyCube == 1) {
        return texture(uSkyCube, vec3(dir.x, dir.z, dir.y)).rgb;
    }
    float h = clamp(dir.z, 0.0, 1.0);
    return mix(uFogColor, uZenithColor, pow(max(h, 1e-4), 0.52));
}

void main() {
    if (uCutawayEnabled == 1 && vRawPos.z > uCutawayZ) {
        discard;
    }
    if (vDepth < -1.5) {
        discard;
    }
    float d = max(vDepth, 0.0);

    // Distance-attenuated multi-octave procedural surface ripples (zero mid-distance moiré)
    float dist = length(vWorldPos - uEyePos);
    float nearFade = 1.0 / (1.0 + dist * 0.00045);
    float fineFade = 1.0 / (1.0 + dist * 0.0014);
    vec2 p = vRawPos.xy;
    float t = uTime;
    float w1 = sin(p.x * 0.009 + p.y * 0.006 + t * 0.7);
    float w2 = cos(p.x * 0.017 - p.y * 0.023 - t * 0.95);
    float w3 = sin(p.x * 0.043 + p.y * 0.031 + t * 1.3);
    float w4 = cos(-p.x * 0.029 + p.y * 0.053 + t * 1.1);
    vec3 n = normalize(vec3(
        (w1 * 0.018 + w2 * 0.014) * nearFade + (w3 * 0.012 + w4 * 0.008) * fineFade,
        (w2 * 0.016 - w1 * 0.013) * nearFade + (w4 * 0.012 - w3 * 0.009) * fineFade,
        1.0
    ));

    vec3 viewDir = normalize(uEyePos - vWorldPos);
    vec3 sunDir = normalize(uSunDir);
    vec3 reflDir = reflect(-viewDir, n);
    reflDir.z = max(reflDir.z, 0.03);
    vec3 skyRefl = sampleSky(reflDir);

    // Schlick Fresnel (grazing angles reflect the skybox strongly like Source DX9 reflective water)
    float ndv = clamp(dot(n, viewDir), 0.0, 1.0);
    float fresnel = clamp(0.06 + 0.82 * pow(max(1.0 - ndv, 1e-4), 4.2), 0.06, 0.88);

    // Depth-dependent absorption tint
    vec3 shallowCol = (uTropical == 1) ? vec3(0.16, 0.58, 0.62) : vec3(0.12, 0.40, 0.50);
    vec3 deepCol    = (uTropical == 1) ? vec3(0.04, 0.22, 0.36) : vec3(0.04, 0.15, 0.26);
    float depthT = clamp(1.0 - exp(-d / 115.0), 0.0, 1.0);
    vec3 waterBody = mix(shallowCol, deepCol, depthT);

    // Combine refracted body + skybox reflection + crisp sun specular sparkle
    float rtShadow = (uShadowsEnabled == 1)
        ? sampleSunShadowPCF(uShadowMap, uLightMVP, vWorldPos, vec3(0.0, 0.0, 1.0), sunDir, uShadowTexelSize)
        : 1.0;
    vec3 col = mix(waterBody * mix(0.74, 1.0, rtShadow), skyRefl, fresnel);
    vec3 halfVec = normalize(sunDir + viewDir);
    float ndh = max(dot(n, halfVec), 0.0);
    float spec = (ndh > 1e-4) ? (pow(ndh, 160.0) * 1.15 + pow(ndh, 28.0) * 0.18) : 0.0;
    col += uSunColor * spec * rtShadow;

    // Soft foamy surf along the beach edge (0..18 HU depth)
    float foamNoise = 0.72 + 0.28 * (w2 * 0.6 + w3 * 0.4);
    float foam = clamp((16.0 - d) / 16.0, 0.0, 1.0);
    foam = foam * foam * foamNoise * 0.62;
    col = mix(col, vec3(0.95, 0.97, 0.98), foam);

    // Smooth shoreline alpha: transparent right at the wet beach edge, opaque in deep water
    float alpha = clamp(0.28 + 0.68 * pow(max(depthT, 1e-4), 0.65) + fresnel * 0.24 + foam * 0.35, 0.0, 0.96);
    alpha *= smoothstep(0.0, 4.5, d);

    if (uUseFog == 1) {
        vec3 delta = vWorldPos - uEyePos;
        vec3 viewRay = delta / max(dist, 1e-4);
        float dirT = clamp(dot(viewRay, normalize(uFogDir)) * 0.5 + 0.5, 0.0, 1.0);
        vec3 fogRgb = mix(uFogColor, uFogColor2, dirT);
        float f = min(clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 1.0), 0.0, 1.0), clamp(uFogMaxDensity, 0.0, 0.95));
        col = mix(col, fogRgb, f);
    }

    fragColor = vec4(clamp(col, 0.0, 1.0), alpha);
}
"""

# ------------------------------------------------------------------ StudioMDL 3D Prop shader

PROP_VERT = """
#version 330 core
in vec3 aPos;
in vec3 aNormal;
in vec2 aUv;
in vec4 aInstPosScale;
in vec3 aInstRot0;
in vec3 aInstRot1;
in vec3 aInstRot2;
out vec3 vWorldPos;
out float vRawZ;
out vec3 vNormal;
out vec2 vUv;
out vec2 vMapUv;
uniform mat4 uMVP;
uniform vec3 uPos;      // world origin (Source HU)
uniform mat3 uRotMat;   // Source AngleMatrix(pitch, yaw, roll)
uniform float uScale;
uniform float uZScale;
uniform vec2 uWorldSize;
uniform int uUseInstancing;
void main() {
    vec3 instPos = (uUseInstancing == 1) ? aInstPosScale.xyz : uPos;
    float instScale = (uUseInstancing == 1) ? aInstPosScale.w : uScale;
    mat3 rotMat = (uUseInstancing == 1) ? mat3(aInstRot0, aInstRot1, aInstRot2) : uRotMat;
    vec3 lp = aPos * instScale;
    vec3 rp = rotMat * lp;
    float rawZ = instPos.z + rp.z;
    vec3 wp = vec3(
        instPos.x + rp.x,
        instPos.y + rp.y,
        rawZ * uZScale
    );
    vec3 wn = normalize(rotMat * aNormal);
    vWorldPos = wp;
    vRawZ = rawZ;
    vNormal = wn;
    vUv = aUv;
    vMapUv = vec2(
        (wp.x + uWorldSize.x * 0.5) / max(uWorldSize.x, 1.0),
        1.0 - (wp.y + uWorldSize.y * 0.5) / max(uWorldSize.y, 1.0)
    );
    gl_Position = uMVP * vec4(wp, 1.0);
}
"""

PROP_FRAG = """
#version 330 core
in vec3 vWorldPos;
in float vRawZ;
in vec3 vNormal;
in vec2 vUv;
in vec2 vMapUv;
out vec4 fragColor;

uniform sampler2D uPropTex;
uniform sampler2D uLightTex;
uniform int uHasPropTex;
uniform int uHasLightTex;
uniform int uAlphaTest;
uniform vec3 uTintRgb;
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
uniform int uShowWireframe;
uniform float uGhostAlpha;
uniform vec3 uGhostTint;
uniform float uGhostMix;
uniform int uTranslucent;
uniform int uUnlit;
uniform int uCutawayEnabled;
uniform float uCutawayZ;

""" + GLSL_SHADOW_SAMPLER + GLSL_ACCENT_LIGHTS_EVAL + """

vec3 propSoftShoulder(vec3 c) {
    vec3 lo = min(c, vec3(0.78));
    vec3 hi = max(c - vec3(0.78), vec3(0.0));
    return lo + (hi * 0.22) / (hi + vec3(0.22));
}

void main() {
    if (uCutawayEnabled == 1 && vRawZ > uCutawayZ) {
        discard;
    }
    vec4 tex = (uHasPropTex == 1) ? texture(uPropTex, vUv) : vec4(0.32, 0.40, 0.28, 1.0);
    if (uTranslucent == 1) {
        if (tex.a < 0.008) {
            discard;
        }
    } else if (uAlphaTest == 1 && tex.a < 0.42) {
        discard;
    }
    vec3 albedo = tex.rgb * uTintRgb;
    vec3 col;
    if (uUnlit == 1) {
        // Source UnlitGeneric (e.g. Cycles-baked translucent volumetric cloud banks with HDR moon glow)
        col = (uTranslucent == 1) ? min(albedo * 1.34, vec3(1.0)) : albedo;
    } else {
        vec3 n = normalize(vNormal);
        if (!gl_FrontFacing) {
            n = -n;
        }
        vec3 l = normalize(uSunDir);
        // Source VertexLitGeneric Half-Lambert + soft wrap prevents dark-albedo rocks/foliage/buildings
        // from crushing to black on their shadow side (matches DX9 ambient cube + radiosity bounce).
        float halfLambert = clamp(dot(n, l) * 0.5 + 0.5, 0.0, 1.0);
        float lambert = max(dot(n, l), 0.0);
        float ndl = (uAlphaTest == 1)
            ? (halfLambert * halfLambert * 0.90 + 0.14)
            : mix(lambert, halfLambert * halfLambert, 0.50);

        float terrainVis = 1.0;
        if (uHasLightTex == 1 && vMapUv.x >= 0.0 && vMapUv.x <= 1.0 && vMapUv.y >= 0.0 && vMapUv.y <= 1.0) {
            terrainVis = mix(0.55, 1.0, texture(uLightTex, vMapUv).r);
        }
        if (uShadowsEnabled == 1) {
            float rtShadow = sampleSunShadowPCF(uShadowMap, uLightMVP, vWorldPos, n, l, uShadowTexelSize);
            // Foliage keeps soft sunlit bounce (matching VRAD disableselfshadowing 1 + ignorenormals 1)
            float propShadow = (uAlphaTest == 1) ? mix(0.68, 1.0, rtShadow) : mix(0.32, 1.0, rtShadow);
            terrainVis = min(terrainVis, propShadow);
        }
        float hemi = mix(0.78, 1.12, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
        // Gentle Source DX9 overbright lift (especially for dark foliage VTFs like palm fronds)
        float overbright = (uAlphaTest == 1) ? 1.38 : 1.16;
        vec3 accent = evalAccentLights(vWorldPos, n);
        vec3 lit = (uSunRgb * (uSunGain * ndl * terrainVis) + uAmbientRgb * (uAmbientGain * hemi) + accent) * overbright;
        col = propSoftShoulder(albedo * lit);
    }

    if (uUseFog == 1) {
        vec3 delta = vWorldPos - uEyePos;
        float dist = length(delta);
        vec3 viewRay = delta / max(dist, 1e-4);
        float dirT = clamp(dot(viewRay, normalize(uFogDir)) * 0.5 + 0.5, 0.0, 1.0);
        vec3 fogRgb = mix(uFogColor, uFogColor2, dirT);
        float f = min(clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 1.0), 0.0, 1.0), clamp(uFogMaxDensity, 0.0, 0.95));
        float effFog = (uUnlit == 1 && uTranslucent == 1) ? (f * 0.44) : f;
        col = mix(col, fogRgb, effFog);
    }
    if (uGhostMix > 0.001) {
        col = mix(col, uGhostTint, clamp(uGhostMix, 0.0, 1.0));
    }
    float baseAlpha = (uTranslucent == 1) ? tex.a : 1.0;
    float outAlpha = (uGhostAlpha > 0.001 && uGhostAlpha < 0.999) ? (baseAlpha * uGhostAlpha) : baseAlpha;
    fragColor = vec4(clamp(col, 0.0, 1.0), outAlpha);
}
"""

# ------------------------------------------------------------------ Colored editor overlay shader

COLOR_VERT = """
#version 330 core
in vec3 aPos;
in vec3 aNormal;
in vec3 aColor;
out vec3 vWorldPos;
out float vRawZ;
out vec3 vNormal;
out vec3 vColor;
uniform mat4 uMVP;
uniform float uZScale;
void main() {
    vec3 p = vec3(aPos.x, aPos.y, aPos.z * uZScale);
    vWorldPos = p;
    vRawZ = aPos.z;
    vNormal = aNormal;
    vColor = aColor;
    gl_Position = uMVP * vec4(p, 1.0);
}
"""

COLOR_FRAG = """
#version 330 core
in vec3 vWorldPos;
in float vRawZ;
in vec3 vNormal;
in vec3 vColor;
out vec4 fragColor;
uniform vec3 uSunDir;
uniform vec3 uEyePos;
uniform vec3 uFogColor;
uniform int uUseFog;
uniform float uFogStart;
uniform float uFogEnd;
uniform sampler2D uShadowMap;
uniform mat4 uLightMVP;
uniform int uShadowsEnabled;
uniform int uReceiveShadows;
uniform float uShadowTexelSize;
uniform int uCutawayEnabled;
uniform float uCutawayZ, uLayerAlpha;

""" + GLSL_SHADOW_SAMPLER + GLSL_ACCENT_LIGHTS_EVAL + """

void main() {
    if (uCutawayEnabled == 1 && vRawZ > uCutawayZ) {
        discard;
    }
    vec3 n = normalize(vNormal);
    vec3 l = normalize(uSunDir);
    float ndl = max(dot(n, l), 0.0);
    float hemi = 0.5 + 0.5 * n.z;
    float rtShadow = 1.0;
    if (uReceiveShadows == 1 && uShadowsEnabled == 1) {
        rtShadow = sampleSunShadowPCF(uShadowMap, uLightMVP, vWorldPos, n, l, uShadowTexelSize);
        rtShadow = mix(0.28, 1.0, rtShadow);
    }
    vec3 col = vColor * (0.34 + 0.24 * hemi + 0.62 * ndl * rtShadow + evalAccentLights(vWorldPos, n));
    if (uUseFog == 1) {
        float dist = length(vWorldPos - uEyePos);
        float f = clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 1.0), 0.0, 0.92);
        col = mix(col, uFogColor, f * f);
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), (uLayerAlpha > 0.001) ? uLayerAlpha : 1.0);
}
"""


# ------------------------------------------------------------------ Texture & Cubemap upload helpers


def upload_2d_texture(
    old_tex: QOpenGLTexture | None,
    img: np.ndarray,
    *,
    has_alpha: bool,
    repeat: bool = False,
    mipmaps: bool = True,
    max_anisotropy: float = 8.0,
) -> QOpenGLTexture:
    """Upload a contiguous uint8 RGB or RGBA array to a ``QOpenGLTexture``."""

    if old_tex is not None:
        old_tex.destroy()
    arr = np.ascontiguousarray(img)
    h, w = arr.shape[0], arr.shape[1]
    qfmt = QImage.Format.Format_RGBA8888 if has_alpha else QImage.Format.Format_RGB888
    qimg = QImage(arr.data, w, h, arr.strides[0], qfmt).copy()
    mip_mode = (
        QOpenGLTexture.MipMapGeneration.GenerateMipMaps
        if mipmaps
        else QOpenGLTexture.MipMapGeneration.DontGenerateMipMaps
    )
    tex = QOpenGLTexture(qimg, mip_mode)
    tex.setMinificationFilter(
        QOpenGLTexture.Filter.LinearMipMapLinear if mipmaps else QOpenGLTexture.Filter.Linear
    )
    tex.setMagnificationFilter(QOpenGLTexture.Filter.Linear)
    tex.setWrapMode(QOpenGLTexture.WrapMode.Repeat if repeat else QOpenGLTexture.WrapMode.ClampToEdge)
    if mipmaps and max_anisotropy > 1.0:
        tex.setMaximumAnisotropy(float(max_anisotropy))
    return tex


def _rgb_to_rgba_u8(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., :3] = rgb
    out[..., 3] = 255
    return np.ascontiguousarray(out)


def upload_skybox_cubemap(
    old_tex: QOpenGLTexture | None,
    cubemap: SkyboxCubemap,
) -> QOpenGLTexture:
    """Upload 6 oriented RGB faces into an OpenGL ``GL_TEXTURE_CUBE_MAP``."""

    if old_tex is not None:
        old_tex.destroy()
    size = int(cubemap.pos_x.shape[0])
    tex = QOpenGLTexture(QOpenGLTexture.Target.TargetCubeMap)
    tex.setFormat(QOpenGLTexture.TextureFormat.RGBA8_UNorm)
    tex.setSize(size, size)
    tex.setMipLevels(1)
    tex.allocateStorage()

    faces = (
        (QOpenGLTexture.CubeMapFace.CubeMapPositiveX, cubemap.pos_x),
        (QOpenGLTexture.CubeMapFace.CubeMapNegativeX, cubemap.neg_x),
        (QOpenGLTexture.CubeMapFace.CubeMapPositiveY, cubemap.pos_y),
        (QOpenGLTexture.CubeMapFace.CubeMapNegativeY, cubemap.neg_y),
        (QOpenGLTexture.CubeMapFace.CubeMapPositiveZ, cubemap.pos_z),
        (QOpenGLTexture.CubeMapFace.CubeMapNegativeZ, cubemap.neg_z),
    )
    for face_enum, rgb in faces:
        rgba = _rgb_to_rgba_u8(rgb)
        tex.setData(
            0,
            0,
            face_enum,
            QOpenGLTexture.PixelFormat.RGBA,
            QOpenGLTexture.PixelType.UInt8,
            VoidPtr(rgba.ctypes.data),
        )
    tex.setMinificationFilter(QOpenGLTexture.Filter.Linear)
    tex.setMagnificationFilter(QOpenGLTexture.Filter.Linear)
    tex.setWrapMode(QOpenGLTexture.WrapMode.ClampToEdge)
    return tex


# ------------------------------------------------------------------ GPU StudioMDL model cache


@dataclass
class GLPropSubmesh:
    vbo: QOpenGLBuffer
    ibo: QOpenGLBuffer
    index_count: int
    texture: QOpenGLTexture | None
    alpha_test: bool
    no_cull: bool
    tint_rgb: tuple[float, float, float]
    translucent: bool = False
    unlit: bool = False


@dataclass
class GLPropModel:
    model_path: str
    submeshes: tuple[GLPropSubmesh, ...]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]


def source_angle_matrix_rows(
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Return row-major 3x3 rotation matrix matching Valve SDK ``AngleMatrix(pitch, yaw, roll)``."""
    p = math.radians(float(pitch_deg))
    y = math.radians(float(yaw_deg))
    r = math.radians(float(roll_deg))
    sp, cp = math.sin(p), math.cos(p)
    sy, cy = math.sin(y), math.cos(y)
    sr, cr = math.sin(r), math.cos(r)
    return (
        cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy,
        cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy,
        -sp,     sr * cp,                cr * cp,
    )


def source_angle_matrix_qmat3(pitch_deg: float, yaw_deg: float, roll_deg: float) -> QMatrix3x3:
    """Return a ``QMatrix3x3`` matching Valve SDK ``AngleMatrix(pitch, yaw, roll)``."""
    return QMatrix3x3(list(source_angle_matrix_rows(pitch_deg, yaw_deg, roll_deg)))


PROP_INSTANCE_FLOATS = 13
PROP_INSTANCE_STRIDE = PROP_INSTANCE_FLOATS * 4


def pack_prop_instance_buffer(instances: Sequence[object]) -> np.ndarray:
    """Pack prop transforms into a contiguous ``(N, 13)`` float32 buffer for GL instancing.

    Layout per instance (52 bytes):
      ``[x, y, z, scale, rot_col0(3), rot_col1(3), rot_col2(3)]``
    matching ``mat3(aInstRot0, aInstRot1, aInstRot2) == uRotMat`` identically.
    """

    n = len(instances)
    if n == 0:
        return np.empty((0, PROP_INSTANCE_FLOATS), dtype=np.float32)
    xs = np.fromiter((float(inst.x) for inst in instances), dtype=np.float64, count=n)
    ys = np.fromiter((float(inst.y) for inst in instances), dtype=np.float64, count=n)
    zs = np.fromiter((float(inst.z) for inst in instances), dtype=np.float64, count=n)
    scales = np.fromiter((float(inst.scale) for inst in instances), dtype=np.float64, count=n)
    pitch = np.radians(np.fromiter((float(inst.pitch_degrees) for inst in instances), dtype=np.float64, count=n))
    yaw = np.radians(np.fromiter((float(inst.yaw_degrees) for inst in instances), dtype=np.float64, count=n))
    roll = np.radians(np.fromiter((float(inst.roll_degrees) for inst in instances), dtype=np.float64, count=n))

    sp, cp = np.sin(pitch), np.cos(pitch)
    sy, cy = np.sin(yaw), np.cos(yaw)
    sr, cr = np.sin(roll), np.cos(roll)

    out = np.empty((n, PROP_INSTANCE_FLOATS), dtype=np.float32)
    out[:, 0] = xs
    out[:, 1] = ys
    out[:, 2] = zs
    out[:, 3] = scales
    # Column 0 of Valve AngleMatrix(pitch, yaw, roll)
    out[:, 4] = cp * cy
    out[:, 5] = cp * sy
    out[:, 6] = -sp
    # Column 1
    out[:, 7] = sr * sp * cy - cr * sy
    out[:, 8] = sr * sp * sy + cr * cy
    out[:, 9] = sr * cp
    # Column 2
    out[:, 10] = cr * sp * cy + sr * sy
    out[:, 11] = cr * sp * sy - sr * cy
    out[:, 12] = cr * cp
    return np.ascontiguousarray(out)


class GLPropInstanceCache:
    """Caches GPU instance VBOs for ``(groups_dict, model_path, skin)`` across frames."""

    def __init__(self, max_entries: int = 256) -> None:
        self._max_entries = max(32, int(max_entries))
        # key -> (groups_ref, signature, vbo, instance_count)
        self._entries: dict[tuple[int, str, int], tuple[object, tuple[int, object, object], QOpenGLBuffer, int]] = {}
        self._deferred_destroy: list[QOpenGLBuffer] = []

    def _drain_deferred_destroy(self) -> None:
        if not self._deferred_destroy or QOpenGLContext.currentContext() is None:
            return
        for vbo in self._deferred_destroy:
            vbo.destroy()
        self._deferred_destroy.clear()

    def drain_deferred_destroy(self) -> None:
        """Destroy any VBOs retired off-context once an OpenGL context is current."""

        self._drain_deferred_destroy()

    def get_or_upload(
        self,
        groups_ref: object,
        model_path: str,
        skin_idx: int,
        instances: Sequence[object],
    ) -> tuple[QOpenGLBuffer, int] | None:
        self._drain_deferred_destroy()
        n = len(instances)
        if n == 0:
            return None
        key = (id(groups_ref), model_path, int(skin_idx))
        sig = (n, instances[0], instances[-1])
        cached = self._entries.get(key)
        if cached is not None and cached[0] is groups_ref and cached[1] == sig:
            return cached[2], cached[3]

        buf = pack_prop_instance_buffer(instances)
        if cached is not None:
            vbo = cached[2]
        else:
            if len(self._entries) >= self._max_entries:
                oldest_key = next(iter(self._entries))
                _, _, old_vbo, _ = self._entries.pop(oldest_key)
                old_vbo.destroy()
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            if not vbo.create():
                return None
        vbo.bind()
        vbo.allocate(buf.tobytes(), buf.nbytes)
        vbo.release()
        self._entries[key] = (groups_ref, sig, vbo, n)
        return vbo, n

    def invalidate_models(self, model_paths: Iterable[str]) -> None:
        """Destroy and remove cached VBOs only for keys whose ``model_path`` is in ``model_paths``."""

        targets = set(model_paths)
        if not targets:
            return
        has_ctx = QOpenGLContext.currentContext() is not None
        for key in [k for k in self._entries if k[1] in targets]:
            _gref, _sig, vbo, _n = self._entries.pop(key)
            if has_ctx or not isinstance(vbo, QOpenGLBuffer) or not vbo.isCreated():
                vbo.destroy()
            else:
                self._deferred_destroy.append(vbo)

    def clear(self) -> None:
        self._drain_deferred_destroy()
        has_ctx = QOpenGLContext.currentContext() is not None
        for _gref, _sig, vbo, _n in self._entries.values():
            if has_ctx or not isinstance(vbo, QOpenGLBuffer) or not vbo.isCreated():
                vbo.destroy()
            else:
                self._deferred_destroy.append(vbo)
        self._entries.clear()


class GLPropCache:
    """Caches uploaded OpenGL VBO/IBO/textures for unique Empires/HL2/custom StudioMDL props."""

    def __init__(self) -> None:
        self._models: dict[tuple[str, str, int], GLPropModel | None] = {}
        self._staged: dict[tuple[str, str, int], ParsedModel | None] = {}
        self._deferred_destroy: list[GLPropModel] = []

    @staticmethod
    def _destroy_model(model: GLPropModel) -> None:
        for sub in model.submeshes:
            sub.vbo.destroy()
            sub.ibo.destroy()
            if sub.texture is not None:
                sub.texture.destroy()

    def drain_deferred_destroy(self) -> None:
        """Destroy models retired off-context once an OpenGL context is current."""

        if not self._deferred_destroy or QOpenGLContext.currentContext() is None:
            return
        for model in self._deferred_destroy:
            self._destroy_model(model)
        self._deferred_destroy.clear()

    @staticmethod
    def _norm_key(model_path: str, scope: str, skin: int) -> tuple[str, str, int]:
        key = model_path.replace("\\", "/").lstrip("/").lower()
        return (scope or "", key, max(0, int(skin)))

    def stage_parsed_model(
        self,
        model_path: str,
        parsed: ParsedModel | None,
        *,
        scope: str = "",
        skin: int = 0,
        force_replace: bool = False,
    ) -> None:
        """Stage an asynchronously decoded ``ParsedModel`` for zero-I/O GPU upload in ``paintGL``."""

        cache_key = self._norm_key(model_path, scope, skin)
        if force_replace and cache_key in self._models:
            old = self._models.pop(cache_key, None)
            if old is not None:
                if QOpenGLContext.currentContext() is not None:
                    self._destroy_model(old)
                else:
                    self._deferred_destroy.append(old)
        if parsed is None:
            self._staged.pop(cache_key, None)
            if cache_key not in self._models:
                self._models[cache_key] = None
            return
        self._staged[cache_key] = parsed
        if self._models.get(cache_key) is None:
            self._models.pop(cache_key, None)

    def clear_staged(self, *, preserve_scopes: tuple[str, ...] = ()) -> None:
        if not preserve_scopes:
            self._staged.clear()
            return
        keep = set(preserve_scopes)
        for key in [k for k in self._staged if k[0] not in keep]:
            self._staged.pop(key, None)

    def has_model(self, model_path: str, *, scope: str = "", skin: int = 0) -> bool:
        """True when the model is already uploaded to GPU or staged in RAM (0 disk I/O)."""

        cache_key = self._norm_key(model_path, scope, skin)
        if self._models.get(cache_key) is not None:
            return True
        return self._staged.get(cache_key) is not None

    def get_cached_bounds(
        self,
        model_path: str,
        *,
        scope: str = "",
        skin: int = 0,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        """Return cached ``(bounds_min, bounds_max)`` from GPU or staged RAM without touching disk."""

        cache_key = self._norm_key(model_path, scope, skin)
        gl_model = self._models.get(cache_key)
        if gl_model is not None:
            return gl_model.bounds_min, gl_model.bounds_max
        staged = self._staged.get(cache_key)
        if staged is not None:
            return staged.bounds_min, staged.bounds_max
        return None

    def _upload_parsed(self, key: str, parsed: ParsedModel | None) -> GLPropModel | None:
        if parsed is None:
            return None
        gl_subs: list[GLPropSubmesh] = []
        for sub in parsed.submeshes:
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            if not vbo.create():
                continue
            vbo.bind()
            vbo.allocate(sub.vertices.tobytes(), sub.vertices.nbytes)
            vbo.release()

            ibo = QOpenGLBuffer(QOpenGLBuffer.Type.IndexBuffer)
            ibo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            if not ibo.create():
                vbo.destroy()
                continue
            ibo.bind()
            ibo.allocate(sub.indices.tobytes(), sub.indices.nbytes)
            ibo.release()

            tex: QOpenGLTexture | None = None
            if sub.material.rgba is not None:
                tex = upload_2d_texture(
                    None,
                    sub.material.rgba,
                    has_alpha=True,
                    repeat=True,
                    mipmaps=True,
                    max_anisotropy=4.0,
                )
            is_unlit = bool(getattr(sub.material, "unlit", False))
            is_soft_translucent = bool(sub.material.translucent) and not bool(sub.material.alpha_test) and (
                is_unlit or "cloud" in sub.material_name.lower()
            )
            gl_subs.append(
                GLPropSubmesh(
                    vbo=vbo,
                    ibo=ibo,
                    index_count=int(sub.indices.size),
                    texture=tex,
                    alpha_test=bool(sub.material.alpha_test or (sub.material.translucent and not is_soft_translucent)),
                    no_cull=bool(sub.material.no_cull or is_soft_translucent),
                    tint_rgb=sub.material.tint_rgb,
                    translucent=is_soft_translucent,
                    unlit=is_unlit,
                )
            )
        if not gl_subs:
            return None
        return GLPropModel(
            model_path=key,
            submeshes=tuple(gl_subs),
            bounds_min=parsed.bounds_min,
            bounds_max=parsed.bounds_max,
        )

    def get_cached_by_scope(
        self,
        model_path: str,
        *,
        scope: str = "",
        skin: int = 0,
    ) -> GLPropModel | None:
        """Return an uploaded GPU model or upload a staged RAM model with 0 disk/VPK I/O."""

        self.drain_deferred_destroy()
        cache_key = self._norm_key(model_path, scope, skin)
        if cache_key in self._models:
            return self._models[cache_key]
        if cache_key in self._staged:
            parsed = self._staged.pop(cache_key)
            gl_model = self._upload_parsed(cache_key[1], parsed)
            self._models[cache_key] = gl_model
            return gl_model
        return None

    def get_or_upload(
        self,
        model_path: str,
        library: GameModelLibrary | ScopedModelLibrary,
        *,
        skin: int = 0,
    ) -> GLPropModel | None:
        self.drain_deferred_destroy()
        scope = getattr(library, "scope_id", "") or ""
        cache_key = self._norm_key(model_path, scope, skin)
        if cache_key in self._models:
            return self._models[cache_key]
        if cache_key in self._staged:
            parsed = self._staged.pop(cache_key)
        else:
            parsed = library.load_model(cache_key[1], skin=cache_key[2])
        gl_model = self._upload_parsed(cache_key[1], parsed)
        self._models[cache_key] = gl_model
        return gl_model

    def clear(self) -> None:
        self.drain_deferred_destroy()
        has_ctx = QOpenGLContext.currentContext() is not None
        for model in self._models.values():
            if model is None:
                continue
            if has_ctx:
                self._destroy_model(model)
            else:
                self._deferred_destroy.append(model)
        self._models.clear()
        self._staged.clear()


# ------------------------------------------------------------------ VMF Textured Material Shader (D-160b)

VMF_MAT_VERT = """
#version 330 core
in vec3 aPos;
in vec3 aNormal;
in vec2 aUv;
in float aAlpha;
out vec3 vWorldPos;
out vec3 vRawPos;
out vec3 vNormal;
out vec2 vUv;
out float vAlpha;
out vec3 vBary;
uniform mat4 uMVP;
uniform float uZScale;
void main() {
    vec3 p = vec3(aPos.x, aPos.y, aPos.z * uZScale);
    vec3 n = normalize(vec3(aNormal.x * uZScale, aNormal.y * uZScale, aNormal.z));
    vWorldPos = p;
    vRawPos = aPos;
    vNormal = n;
    vUv = aUv;
    vAlpha = aAlpha;
    int vid = gl_VertexID % 3;
    vBary = vec3(float(vid == 0), float(vid == 1), float(vid == 2));
    gl_Position = uMVP * vec4(p, 1.0);
}
"""

VMF_MAT_FRAG = """
#version 330 core
in vec3 vWorldPos;
in vec3 vRawPos;
in vec3 vNormal;
in vec2 vUv;
in float vAlpha;
in vec3 vBary;
out vec4 fragColor;

uniform sampler2D uTex0;
uniform sampler2D uTex1;
uniform int uHasTex0;
uniform int uHasTex1;
uniform vec2 uTex0InvSize;
uniform vec2 uTex1InvSize;
uniform float uScale0;
uniform float uScale1;
uniform float uSeamlessScale;
uniform vec3 uTintRgb;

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
uniform int uUseDirFog;
uniform int uUseFog;
uniform float uFogStart;
uniform float uFogEnd;
uniform sampler2D uShadowMap;
uniform mat4 uLightMVP;
uniform int uShadowsEnabled;
uniform float uShadowTexelSize;
uniform int uShowWireframe;
uniform int uCutawayEnabled;
uniform float uCutawayZ;

""" + GLSL_SHADOW_SAMPLER + GLSL_ACCENT_LIGHTS_EVAL + """

vec3 sampleTriplanar(sampler2D tex, vec3 pos, vec3 n, float scale) {
    vec3 w = pow(abs(n), vec3(4.0));
    w /= max(w.x + w.y + w.z, 1e-4);
    vec3 cXY = texture(tex, vec2(pos.x * scale, -pos.y * scale)).rgb;
    vec3 cXZ = texture(tex, vec2(pos.x * scale, -pos.z * scale)).rgb;
    vec3 cYZ = texture(tex, vec2(pos.y * scale, -pos.z * scale)).rgb;
    return cXY * w.z + cXZ * w.y + cYZ * w.x;
}

vec3 sampleTriplanarAntiTile(sampler2D tex, vec3 pos, vec3 n, float scale, float dist) {
    // Blend near detail with a rotated low-frequency macro sample to prevent regular waffle tiling
    // across large 16k-32k HU community maps while keeping crisp ground-level detail.
    vec3 nearCol = sampleTriplanar(tex, pos, n, scale);
    // 37-degree rotated coordinates at 0.24x frequency break axis-aligned repetition cleanly
    vec3 rpos = vec3(
        pos.x * 0.7986 - pos.y * 0.6018,
        pos.x * 0.6018 + pos.y * 0.7986,
        pos.z
    );
    vec3 macroCol = sampleTriplanar(tex, rpos, n, scale * 0.24);
    float distBlend = clamp((dist - 1400.0) / 7200.0, 0.14, 0.56);
    float macroWave = 0.93 + 0.14 * (
        0.5
        + 0.30 * sin(pos.x * 0.00055 + pos.y * 0.00041)
        + 0.20 * cos(pos.x * 0.00029 - pos.y * 0.00063)
    );
    return mix(nearCol, macroCol, distBlend) * macroWave;
}

vec3 softShoulder(vec3 c) {
    vec3 lo = min(c, vec3(0.76));
    vec3 hi = max(c - vec3(0.76), vec3(0.0));
    return lo + (hi * 0.24) / (hi + vec3(0.24));
}

void main() {
    if (uCutawayEnabled == 1 && vRawPos.z > uCutawayZ) {
        discard;
    }
    vec3 n = normalize(vNormal);
    if (!gl_FrontFacing) {
        n = -n;
    }
    vec3 l = normalize(uSunDir);
    float ndl = max(dot(n, l), 0.0);
    float dist = length(vWorldPos - uEyePos);

    vec3 albedo = uTintRgb;
    if (uHasTex0 == 1) {
        vec3 c0;
        if (uSeamlessScale > 0.0) {
            c0 = sampleTriplanarAntiTile(uTex0, vRawPos, n, uSeamlessScale * uScale0, dist);
        } else {
            c0 = texture(uTex0, vUv * uTex0InvSize * uScale0).rgb;
        }
        if (uHasTex1 == 1) {
            vec3 c1;
            if (uSeamlessScale > 0.0) {
                c1 = sampleTriplanarAntiTile(uTex1, vRawPos, n, uSeamlessScale * uScale1, dist);
            } else {
                c1 = texture(uTex1, vUv * uTex1InvSize * uScale1).rgb;
            }
            albedo = mix(c0, c1, clamp(vAlpha, 0.0, 1.0)) * uTintRgb;
        } else {
            albedo = c0 * uTintRgb;
        }
    }

    // Hemisphere ambient bounce + directional sun calibrated to Empires light_environment
    float rtShadow = (uShadowsEnabled == 1)
        ? sampleSunShadowPCF(uShadowMap, uLightMVP, vWorldPos, n, l, uShadowTexelSize)
        : 1.0;
    float hemi = mix(0.72, 1.06, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
    vec3 light = uAmbientRgb * uAmbientGain * hemi + uSunRgb * uSunGain * ndl * rtShadow + evalAccentLights(vWorldPos, n);
    vec3 col = softShoulder(albedo * light);

    if (uShowWireframe == 1) {
        vec3 d = max(fwidth(vBary), vec3(1e-4));
        vec3 a3 = smoothstep(vec3(0.0), d * 1.25, vBary);
        float edgeFactor = 1.0 - min(min(a3.x, a3.y), a3.z);
        col = mix(col, vec3(0.16, 0.92, 0.98), edgeFactor * 0.58);
    }

    if (uUseFog == 1) {
        if (uUseDirFog == 1) {
            vec3 delta = vWorldPos - uEyePos;
            vec3 viewRay = delta / max(dist, 1e-4);
            float dirT = clamp(dot(viewRay, normalize(uFogDir)) * 0.5 + 0.5, 0.0, 1.0);
            vec3 fogRgb = mix(uFogColor, uFogColor2, dirT);
            float f = min(clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 1.0), 0.0, 1.0), clamp(uFogMaxDensity, 0.0, 0.95));
            col = mix(col, fogRgb, f);
        } else {
            float f = clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 1.0), 0.0, 0.85);
            col = mix(col, uFogColor, f);
        }
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
}
"""

# ------------------------------------------------------------------ Sleek translucent Skybox Bounds shader

SKYBOX_BOUNDS_VERT = """
#version 330 core
in vec3 aPos;
in vec3 aNormal;
in vec2 aUv;
out vec3 vWorldPos;
out vec3 vRawPos;
out vec3 vNormal;
out vec2 vUv;
uniform mat4 uMVP;
uniform float uZScale;
void main() {
    vec3 p = vec3(aPos.x, aPos.y, aPos.z * uZScale);
    vec3 n = normalize(vec3(aNormal.x * uZScale, aNormal.y * uZScale, aNormal.z));
    vWorldPos = p;
    vRawPos = aPos;
    vNormal = n;
    vUv = aUv;
    gl_Position = uMVP * vec4(p, 1.0);
}
"""

SKYBOX_BOUNDS_FRAG = """
#version 330 core
in vec3 vWorldPos;
in vec3 vRawPos;
in vec3 vNormal;
in vec2 vUv;
out vec4 fragColor;

uniform vec3 uEyePos;

float aaGrid(vec2 coord, float stepHu) {
    vec2 cell = coord / stepHu;
    vec2 d = max(fwidth(cell), vec2(1e-4));
    vec2 g = abs(fract(cell - 0.5) - 0.5) / d;
    return 1.0 - clamp(min(g.x, g.y), 0.0, 1.0);
}

void main() {
    vec3 n = normalize(vNormal);
    vec3 viewVec = uEyePos - vWorldPos;
    float dist = length(viewVec);
    vec3 v = viewVec / max(dist, 1e-4);

    // Fresnel grazing glow: crystal-clear head-on, softly luminous at oblique angles
    float ndv = abs(dot(n, v));
    float fresnel = pow(1.0 - clamp(ndv, 0.0, 1.0), 2.1);

    // World-space architectural grid aligned to each face's tangent plane
    vec3 an = abs(n);
    vec2 planar = (an.z > 0.5) ? vRawPos.xy : ((an.x > 0.5) ? vRawPos.yz : vRawPos.xz);
    float minorGrid = aaGrid(planar, 512.0) * smoothstep(26000.0, 6500.0, dist);
    float majorGrid = aaGrid(planar, 2048.0) * smoothstep(64000.0, 16000.0, dist);

    // Crisp face-perimeter border framing + subtle soft inner halo
    vec2 edgeDist = min(vUv, 1.0 - vUv);
    vec2 edgeWidth = max(fwidth(vUv), vec2(1e-4));
    float edgePx = min(edgeDist.x / edgeWidth.x, edgeDist.y / edgeWidth.y);
    float borderLine = 1.0 - smoothstep(0.8, 2.3, edgePx);
    float innerHalo = exp(-min(edgeDist.x, edgeDist.y) * 26.0) * 0.14;

    // Subtle cool cerulean-to-ice palette
    vec3 baseCol = vec3(0.30, 0.72, 1.00);
    vec3 gridCol = vec3(0.56, 0.88, 1.00);
    vec3 edgeCol = vec3(0.76, 0.96, 1.00);

    float glassAlpha = 0.035 + 0.135 * fresnel + innerHalo;
    float gridAlpha = minorGrid * 0.14 + majorGrid * 0.30;
    float edgeAlpha = borderLine * 0.78;

    float alpha = clamp(glassAlpha + gridAlpha + edgeAlpha, 0.0, 0.86);
    vec3 col = mix(baseCol, gridCol, clamp(majorGrid * 0.7 + minorGrid * 0.35 + fresnel * 0.35, 0.0, 1.0));
    col = mix(col, edgeCol, clamp(borderLine * 0.9 + innerHalo * 1.6, 0.0, 1.0));

    // Gentle far-distance fade so huge skyboxes stay airy
    float farFade = smoothstep(95000.0, 32000.0, dist);
    alpha *= mix(0.35, 1.0, farFade);

    if (alpha < 0.008) {
        discard;
    }
    fragColor = vec4(col, alpha);
}
"""


@dataclass
class GLVmfMaterialBatch:
    """Uploaded static/dynamic GPU VBO + textures for one VMF material group."""

    vbo: QOpenGLBuffer
    vertex_count: int
    tex0: QOpenGLTexture | None
    tex1: QOpenGLTexture | None
    tex0_inv_size: tuple[float, float]
    tex1_inv_size: tuple[float, float]
    scale0: float
    scale1: float
    seamless_scale: float
    tint_rgb: tuple[float, float, float]
    source_vertex_indices: np.ndarray | None = None
    vertices_buf: np.ndarray | None = None
    source_side_ids: np.ndarray | None = None
    base_vertices: np.ndarray | None = None


__all__ = [
    "COLOR_FRAG",
    "COLOR_VERT",
    "GLPropCache",
    "GLPropInstanceCache",
    "GLPropModel",
    "GLPropSubmesh",
    "GLVmfMaterialBatch",
    "GL_BLEND",
    "GL_COLOR_BUFFER_BIT",
    "GL_CULL_FACE",
    "GL_DEPTH_BUFFER_BIT",
    "GL_DEPTH_TEST",
    "GL_FLOAT",
    "GL_LEQUAL",
    "GL_ONE_MINUS_SRC_ALPHA",
    "GL_RGBA8",
    "GL_SRC_ALPHA",
    "GL_TEXTURE_CUBE_MAP_SEAMLESS",
    "GL_TRIANGLES",
    "GL_UNSIGNED_INT",
    "HORIZON_FRAG",
    "HORIZON_VERT",
    "PROP_FRAG",
    "PROP_INSTANCE_FLOATS",
    "PROP_INSTANCE_STRIDE",
    "PROP_VERT",
    "SKYBOX_BOUNDS_FRAG",
    "SKYBOX_BOUNDS_VERT",
    "SKY_FRAG",
    "SKY_VERT",
    "TERRAIN_FRAG",
    "TERRAIN_VERT",
    "VMF_MAT_FRAG",
    "VMF_MAT_VERT",
    "WATER_FRAG",
    "WATER_VERT",
    "pack_prop_instance_buffer",
    "upload_2d_texture",
    "upload_skybox_cubemap",
]
