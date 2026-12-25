"""OpenGL 3.3 Core GLSL shaders for skybox, terrain, horizon, water, and skybox bounds.

Behavior-neutral structural extraction from ``ui/gl_scene_3d.py`` keeping all
GL shader modules well below their line-count ratchets. Zero ``source.*`` imports.
"""

from __future__ import annotations

from .accent_lights_3d import GLSL_ACCENT_LIGHTS_EVAL
from .gl_shadows_3d import GLSL_SHADOW_SAMPLER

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
uniform int uFastTriplanar;

""" + GLSL_SHADOW_SAMPLER + GLSL_ACCENT_LIGHTS_EVAL + """

vec4 sampleWorldTex(sampler2D tex, vec3 pos, vec3 n, float scale, int seamless, float dist) {
    vec4 nearCol;
    if (uFastTriplanar == 1 && abs(n.z) > 0.86) {
        return texture(tex, vec2(pos.x * scale, -pos.y * scale));
    }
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
    if (uFastTriplanar == 1) {
        return nearCol;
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
uniform int uFastTriplanar;

vec4 sampleTriplanar(sampler2D tex, vec3 pos, vec3 n, float scale) {
    if (uFastTriplanar == 1 && abs(n.z) > 0.86) {
        return texture(tex, vec2(pos.x * scale, -pos.y * scale));
    }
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
    vec4 t1Near = sampleTriplanar(uSkyTex1, vRawPos, n, uSkyScale1);
    vec3 t0 = t0Near.rgb;
    vec3 t1 = t1Near.rgb;
    if (uFastTriplanar == 0) {
        vec4 t0Far = sampleTriplanar(uSkyTex0, rpos, n, uSkyScale0 * 0.28);
        vec4 t1Far = sampleTriplanar(uSkyTex1, rpos, n, uSkyScale1 * 0.28);
        float farMix = clamp(0.18 + 0.44 * farScaleT, 0.0, 0.62);
        t0 = mix(t0, t0Far.rgb, farMix);
        t1 = mix(t1, t1Far.rgb, farMix);
    }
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

__all__ = [
    "HORIZON_FRAG",
    "HORIZON_VERT",
    "SKYBOX_BOUNDS_FRAG",
    "SKYBOX_BOUNDS_VERT",
    "SKY_FRAG",
    "SKY_VERT",
    "TERRAIN_FRAG",
    "TERRAIN_VERT",
    "WATER_FRAG",
    "WATER_VERT",
]
