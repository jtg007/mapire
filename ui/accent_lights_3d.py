"""OpenGL 3.3 live accent-light renderer & GPU terrain uniform helper.

Uploads up to 64 camera-nearest live ``light_spot`` / ``light`` entities per frame
within OpenGL 3.3 Core's guaranteed uniform budget (used by Live VMF Lights).

Boundary rules: zero ``source.*`` imports, zero ``tools.*`` imports, strictly ``< 1,000`` lines.
"""

from __future__ import annotations

import math
from typing import Any

from core.accent_lights import StaticAccentLight

MAX_GL_ACCENT_LIGHTS: int = 64

GLSL_ACCENT_LIGHTS_EVAL: str = """
const int MAX_ACCENT_LIGHTS = 64;
uniform int uAccentLightCount;
uniform vec4 uAccentPosRad[MAX_ACCENT_LIGHTS];
uniform vec4 uAccentDirCos[MAX_ACCENT_LIGHTS];
uniform vec4 uAccentColCone[MAX_ACCENT_LIGHTS];

vec3 evalAccentLights(vec3 wp, vec3 n) {
    if (uAccentLightCount <= 0) {
        return vec3(0.0);
    }
    vec3 acc = vec3(0.0);
    int nLights = min(uAccentLightCount, MAX_ACCENT_LIGHTS);
    for (int i = 0; i < nLights; ++i) {
        vec4 pr = uAccentPosRad[i];
        vec3 toFrag = wp - pr.xyz;
        float dist = length(toFrag);
        float normD = dist * pr.w;
        if (normD >= 1.0) {
            continue;
        }
        vec3 fragDir = toFrag / max(dist, 1e-4);
        vec4 dc = uAccentDirCos[i];
        vec4 cc = uAccentColCone[i];
        float cosAng = dot(fragDir, dc.xyz);
        float spot = smoothstep(dc.w, cc.w, cosAng);
        if (spot <= 0.001) {
            continue;
        }
        float edge = 1.0 - normD * normD;
        float atten = (edge * edge) / (1.0 + 3.2 * normD * normD);
        float ndl = 0.24 + 0.76 * max(dot(n, -fragDir), 0.0);
        acc += cc.rgb * (atten * spot * ndl);
    }
    return acc;
}
"""


class AccentLights3DState:
    """Packs & uploads up to 64 camera-nearest live accent lights to GLSL 330 programs."""

    def __init__(self) -> None:
        self._lights: tuple[StaticAccentLight, ...] = ()
        self._priority_ids: frozenset[str] = frozenset()
        self._loc_cache: dict[int, tuple[int, list[tuple[int, int, int]]]] = {}

    @property
    def light_count(self) -> int:
        return len(self._lights)

    @property
    def lights(self) -> tuple[StaticAccentLight, ...]:
        return self._lights

    @property
    def priority_ids(self) -> frozenset[str]:
        return self._priority_ids

    def clear(self) -> None:
        self._lights = ()
        self._priority_ids = frozenset()

    def set_live_lights(
        self,
        lights: tuple[StaticAccentLight, ...] | list[StaticAccentLight],
        *,
        priority_ids: frozenset[str] | set[str] | tuple[str, ...] = (),
    ) -> int:
        """Replace active lights (e.g. VMF live ``light``/``light_spot`` entities) with priority IDs."""
        self._lights = tuple(lights)
        self._priority_ids = frozenset(str(x) for x in priority_ids if x)
        return len(self._lights)

    def select_budgeted_lights(
        self,
        *,
        z_scale: float = 1.0,
        focus_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
        max_lights: int = MAX_GL_ACCENT_LIGHTS,
    ) -> tuple[StaticAccentLight, ...]:
        """Deterministic Top-K selection where priority (selected) lights ALWAYS come first."""
        cap = max(0, int(max_lights))
        if cap <= 0 or not self._lights:
            return ()
        if len(self._lights) <= cap and not self._priority_ids:
            return self._lights
        fx, fy, fz = float(focus_xyz[0]), float(focus_xyz[1]), float(focus_xyz[2])
        zs = float(z_scale)
        prio = self._priority_ids
        ordered = sorted(
            self._lights,
            key=lambda lt: (
                0 if lt.light_id in prio else 1,
                round((lt.x - fx) ** 2 + (lt.y - fy) ** 2 + (lt.z * zs - fz) ** 2, 3),
                lt.light_id,
            ),
        )
        return tuple(ordered[:cap])

    def clear_uniforms(self, gl: Any, prog: Any) -> None:
        """Disable accent lighting on *prog* (used for unlit editor helper/overlay passes)."""
        loc_cnt, _locs = self._get_locs(prog)
        if loc_cnt >= 0:
            gl.glUniform1i(loc_cnt, 0)

    def sync_scene(self, state: Any, field: Any) -> int:
        """Reset procedural accent lights when switching back from a live-light VMF scene."""

        del state, field
        self._lights = ()
        self._priority_ids = frozenset()
        return 0

    def _get_locs(self, prog: Any) -> tuple[int, list[tuple[int, int, int]]]:
        pid = int(prog.programId()) if hasattr(prog, "programId") else 0
        if pid > 0:
            cached = self._loc_cache.get(pid)
            if cached is not None:
                return cached
        loc_cnt = int(prog.uniformLocation("uAccentLightCount"))
        arr: list[tuple[int, int, int]] = []
        if loc_cnt >= 0:
            for i in range(MAX_GL_ACCENT_LIGHTS):
                arr.append(
                    (
                        int(prog.uniformLocation(f"uAccentPosRad[{i}]")),
                        int(prog.uniformLocation(f"uAccentDirCos[{i}]")),
                        int(prog.uniformLocation(f"uAccentColCone[{i}]")),
                    )
                )
        entry = (loc_cnt, arr)
        if pid > 0:
            self._loc_cache[pid] = entry
        return entry

    def clear_location_cache(self) -> None:
        self._loc_cache.clear()

    def upload_uniforms(
        self,
        gl: Any,
        prog: Any,
        *,
        z_scale: float = 1.0,
        focus_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        """Upload up to 64 camera-nearest live accent lights into ``prog``."""

        loc_cnt, locs = self._get_locs(prog)
        if loc_cnt < 0:
            return
        if not self._lights:
            gl.glUniform1i(loc_cnt, 0)
            return

        selected = self.select_budgeted_lights(z_scale=z_scale, focus_xyz=focus_xyz, max_lights=MAX_GL_ACCENT_LIGHTS)

        count = len(selected)
        gl.glUniform1i(loc_cnt, count)
        zs = float(z_scale)
        for i, lt in enumerate(selected):
            l_pr, l_dc, l_cc = locs[i]
            inv_zero = 1.0 / max(float(lt.zero_percent_distance), 64.0)
            dx, dy, dz = float(lt.dir_xyz[0]), float(lt.dir_xyz[1]), float(lt.dir_xyz[2]) * zs
            dmag = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dmag > 1e-6:
                dx, dy, dz = dx / dmag, dy / dmag, dz / dmag
            if str(lt.light_kind).lower() == "light":
                # Omnidirectional point light: smoothstep(-2.0, -1.5, dot) == 1.0 in all 360 deg.
                cos_outer = -2.0
                cos_inner = -1.5
            else:
                cos_outer = math.cos(math.radians(float(lt.outer_cone)))
                cos_inner = math.cos(math.radians(float(lt.inner_cone)))
                if cos_inner <= cos_outer + 1e-4:
                    cos_inner = min(0.9999, cos_outer + 0.02)
            # Calibrated gain for live Source point/spot lights.
            gain = max(0.25, min(2.8, (float(lt.intensity) / 300.0) * 1.88))
            cr = (float(lt.color_rgb[0]) / 255.0) * gain
            cg = (float(lt.color_rgb[1]) / 255.0) * gain
            cb = (float(lt.color_rgb[2]) / 255.0) * gain
            if l_pr >= 0:
                gl.glUniform4f(l_pr, float(lt.x), float(lt.y), float(lt.z) * zs, inv_zero)
            if l_dc >= 0:
                gl.glUniform4f(l_dc, dx, dy, dz, cos_outer)
            if l_cc >= 0:
                gl.glUniform4f(l_cc, cr, cg, cb, cos_inner)


def bind_gpu_terrain_uniforms(gl: Any, tprog: Any, canvas: Any, qvec3_cls: Any, *, locs: Any = None) -> tuple[Any, Any]:
    """Bind GPU terrain textures & lighting uniforms on ``tprog`` using cached uniform locations."""

    canvas._gpu_main_tex0.bind(2)
    canvas._gpu_main_tex1.bind(3)
    p0 = canvas._gpu_path_tex0 if (canvas._gpu_has_path and canvas._gpu_path_tex0 is not None) else canvas._gpu_main_tex0
    p1 = canvas._gpu_path_tex1 if (canvas._gpu_has_path and canvas._gpu_path_tex1 is not None) else canvas._gpu_main_tex1
    p0.bind(4)
    p1.bind(5)
    canvas._gpu_splat_tex.bind(6)
    canvas._gpu_light_tex.bind(7)
    canvas._gpu_track_tex.bind(8)
    if locs is None:
        pcache = getattr(canvas, "_prog_cache", None)
        locs = pcache.for_program(tprog) if pcache is not None else None
    if locs is not None:
        for name, unit in (
            ("uMainTex0", 2), ("uMainTex1", 3), ("uPathTex0", 4), ("uPathTex1", 5),
            ("uSplatTex", 6), ("uLightTex", 7), ("uTrackTex", 8),
        ):
            locs.set_int(gl, name, unit)
        locs.set_float(gl, "uMainScale0", float(canvas._gpu_main_scale0))
        locs.set_float(gl, "uMainScale1", float(canvas._gpu_main_scale1))
        locs.set_int(gl, "uMainSeamless0", int(canvas._gpu_main_seamless0))
        locs.set_int(gl, "uMainSeamless1", int(canvas._gpu_main_seamless1))
        locs.set_float(gl, "uPathScale0", float(canvas._gpu_path_scale0))
        locs.set_float(gl, "uPathScale1", float(canvas._gpu_path_scale1))
        locs.set_int(gl, "uPathSeamless0", int(canvas._gpu_path_seamless0))
        locs.set_int(gl, "uPathSeamless1", int(canvas._gpu_path_seamless1))
        locs.set_int(gl, "uHasPath", 1 if canvas._gpu_has_path else 0)
        locs.set_3f(gl, "uSunRgb", *canvas._gpu_sun_rgb)
        locs.set_float(gl, "uSunGain", float(canvas._gpu_sun_gain))
        locs.set_3f(gl, "uAmbientRgb", *canvas._gpu_ambient_rgb)
        locs.set_float(gl, "uAmbientGain", float(canvas._gpu_ambient_gain))
        locs.set_int(gl, "uHasWater", 1 if canvas._gpu_water_level is not None else 0)
        locs.set_float(gl, "uWaterLevel", float(canvas._gpu_water_level or 0.0))
        return p0, p1
    for name, unit in (
        ("uMainTex0", 2), ("uMainTex1", 3), ("uPathTex0", 4), ("uPathTex1", 5),
        ("uSplatTex", 6), ("uLightTex", 7), ("uTrackTex", 8),
    ):
        gl.glUniform1i(tprog.uniformLocation(name), unit)
    gl.glUniform1f(tprog.uniformLocation("uMainScale0"), float(canvas._gpu_main_scale0))
    gl.glUniform1f(tprog.uniformLocation("uMainScale1"), float(canvas._gpu_main_scale1))
    gl.glUniform1i(tprog.uniformLocation("uMainSeamless0"), int(canvas._gpu_main_seamless0))
    gl.glUniform1i(tprog.uniformLocation("uMainSeamless1"), int(canvas._gpu_main_seamless1))
    gl.glUniform1f(tprog.uniformLocation("uPathScale0"), float(canvas._gpu_path_scale0))
    gl.glUniform1f(tprog.uniformLocation("uPathScale1"), float(canvas._gpu_path_scale1))
    gl.glUniform1i(tprog.uniformLocation("uPathSeamless0"), int(canvas._gpu_path_seamless0))
    gl.glUniform1i(tprog.uniformLocation("uPathSeamless1"), int(canvas._gpu_path_seamless1))
    gl.glUniform1i(tprog.uniformLocation("uHasPath"), 1 if canvas._gpu_has_path else 0)
    tprog.setUniformValue("uSunRgb", qvec3_cls(*canvas._gpu_sun_rgb))
    gl.glUniform1f(tprog.uniformLocation("uSunGain"), float(canvas._gpu_sun_gain))
    tprog.setUniformValue("uAmbientRgb", qvec3_cls(*canvas._gpu_ambient_rgb))
    gl.glUniform1f(tprog.uniformLocation("uAmbientGain"), float(canvas._gpu_ambient_gain))
    gl.glUniform1i(tprog.uniformLocation("uHasWater"), 1 if canvas._gpu_water_level is not None else 0)
    gl.glUniform1f(tprog.uniformLocation("uWaterLevel"), float(canvas._gpu_water_level or 0.0))
    return p0, p1


__all__ = [
    "AccentLights3DState",
    "GLSL_ACCENT_LIGHTS_EVAL",
    "MAX_GL_ACCENT_LIGHTS",
    "bind_gpu_terrain_uniforms",
]
