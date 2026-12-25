"""OpenGL 3.3 Core GLSL shaders for StudioMDL props, colored overlays, and VMF brushes.

Behavior-neutral structural extraction from ``ui/gl_scene_3d.py`` keeping all
GL shader modules well below their line-count ratchets. Zero ``source.*`` imports.
"""

from __future__ import annotations

from .accent_lights_3d import GLSL_ACCENT_LIGHTS_EVAL
from .gl_shadows_3d import GLSL_SHADOW_SAMPLER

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
uniform int uAdditive;
uniform float uAlphaScale;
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
        col = (uAdditive == 1) ? (col * (1.0 - effFog)) : mix(col, fogRgb, effFog);
    }
    if (uGhostMix > 0.001) {
        col = mix(col, uGhostTint, clamp(uGhostMix, 0.0, 1.0));
    }
    float alphaMult = (uAlphaScale > 0.001) ? uAlphaScale : 1.0;
    float baseAlpha = (uTranslucent == 1) ? clamp(tex.a * alphaMult, 0.0, 1.0) : 1.0;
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
uniform int uFastTriplanar;
uniform int uTranslucent;
uniform int uAdditive;
uniform int uUnlit;
uniform float uAlphaScale;

""" + GLSL_SHADOW_SAMPLER + GLSL_ACCENT_LIGHTS_EVAL + """

vec3 sampleTriplanar(sampler2D tex, vec3 pos, vec3 n, float scale) {
    if (uFastTriplanar == 1 && abs(n.z) > 0.86) {
        return texture(tex, vec2(pos.x * scale, -pos.y * scale)).rgb;
    }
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
    if (uFastTriplanar == 1) {
        return nearCol;
    }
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
    float texAlpha = 1.0;
    if (uHasTex0 == 1) {
        vec3 c0;
        if (uSeamlessScale > 0.0) {
            c0 = sampleTriplanarAntiTile(uTex0, vRawPos, n, uSeamlessScale * uScale0, dist);
        } else {
            vec4 t0 = texture(uTex0, vUv * uTex0InvSize * uScale0);
            c0 = t0.rgb;
            texAlpha = t0.a;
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
    float aMult = (uAlphaScale > 0.001) ? uAlphaScale : 1.0;
    float outAlpha = (uTranslucent == 1 || uAdditive == 1) ? clamp(texAlpha * aMult, 0.0, 1.0) : 1.0;
    if ((uTranslucent == 1 || uAdditive == 1) && outAlpha < 0.004) {
        discard;
    }

    vec3 col;
    if (uUnlit == 1) {
        col = albedo;
    } else {
        // Hemisphere ambient bounce + directional sun calibrated to Empires light_environment
        float rtShadow = (uShadowsEnabled == 1)
            ? sampleSunShadowPCF(uShadowMap, uLightMVP, vWorldPos, n, l, uShadowTexelSize)
            : 1.0;
        float hemi = mix(0.72, 1.06, clamp(n.z * 0.5 + 0.5, 0.0, 1.0));
        vec3 light = uAmbientRgb * uAmbientGain * hemi + uSunRgb * uSunGain * ndl * rtShadow + evalAccentLights(vWorldPos, n);
        col = softShoulder(albedo * light);
    }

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
            col = (uAdditive == 1) ? (col * (1.0 - f * 0.55)) : mix(col, fogRgb, (uTranslucent == 1) ? (f * 0.44) : f);
        } else {
            float f = clamp((dist - uFogStart) / max(uFogEnd - uFogStart, 1.0), 0.0, 0.85);
            col = (uAdditive == 1) ? (col * (1.0 - f * 0.55)) : mix(col, uFogColor, f);
        }
    }
    fragColor = vec4(clamp(col, 0.0, 1.0), outAlpha);
}
"""

__all__ = [
    "COLOR_FRAG",
    "COLOR_VERT",
    "PROP_FRAG",
    "PROP_VERT",
    "VMF_MAT_FRAG",
    "VMF_MAT_VERT",
]
