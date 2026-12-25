struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    sun_dir_mode: vec4<f32>,
    camera_pos_view: vec4<f32>,
    grid_params: vec4<f32>,
    cam_forward_aspect: vec4<f32>,
    cutaway_params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

@group(1) @binding(0)
var t_diffuse: texture_2d<f32>;

@group(1) @binding(1)
var s_diffuse: sampler;

struct GpuLight {
    pos_radius: vec4<f32>,
    color_intensity: vec4<f32>,
    dir_inner_cos: vec4<f32>,
    outer_cos_kind: vec4<f32>,
};

struct LightingUniform {
    sun_view_proj: mat4x4<f32>,
    sun_dir_enabled: vec4<f32>,
    sun_color_intensity: vec4<f32>,
    ambient_color_strength: vec4<f32>,
    shadow_params: vec4<f32>,
    light_count: vec4<u32>,
    lights: array<GpuLight, 32>,
};

@group(2) @binding(0)
var<uniform> u_lighting: LightingUniform;

@group(2) @binding(1)
var t_shadow: texture_depth_2d;

@group(2) @binding(2)
var s_shadow: sampler_comparison;

fn sample_sun_shadow(
    world_pos: vec3<f32>,
    n: vec3<f32>,
    ndl_sun: f32,
    is_ortho: bool,
    mode: f32,
) -> f32 {
    if is_ortho || mode >= 1.5 || u_lighting.shadow_params.x < 0.5 || ndl_sun <= 0.001 {
        return 1.0;
    }
    let sin_t = sqrt(max(1.0 - ndl_sun * ndl_sun, 0.0));
    let tan_t = min(sin_t / max(ndl_sun, 0.12), 4.0);
    let normal_offset = 1.2 + 2.8 * sin_t;
    let clip = u_lighting.sun_view_proj * vec4<f32>(world_pos + n * normal_offset, 1.0);
    if clip.w <= 1e-5 {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if ndc.z <= 0.0 || ndc.z >= 1.0 || uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 {
        return 1.0;
    }
    let texel = u_lighting.shadow_params.y;
    let bias = u_lighting.shadow_params.z * (0.50 + 0.55 * tan_t);
    let depth_ref = clamp(ndc.z - bias, 0.0, 1.0);
    var acc = 0.0;
    for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
            let off = vec2<f32>(f32(dx), f32(dy)) * texel;
            acc += textureSampleCompareLevel(t_shadow, s_shadow, uv + off, depth_ref);
        }
    }
    let pcf = acc / 9.0;
    let edge = max(abs(uv.x - 0.5), abs(uv.y - 0.5));
    let fade = 1.0 - smoothstep(0.45, 0.50, edge);
    return mix(1.0, pcf, fade);
}

fn eval_live_lights(world_pos: vec3<f32>, n: vec3<f32>, two_sided: bool) -> vec3<f32> {
    if u_lighting.light_count.y == 0u || u_lighting.light_count.x == 0u {
        return vec3<f32>(0.0);
    }
    let count = min(u_lighting.light_count.x, 32u);
    var total = vec3<f32>(0.0);
    for (var i = 0u; i < count; i = i + 1u) {
        let l = u_lighting.lights[i];
        let to_light = l.pos_radius.xyz - world_pos;
        let dist_sq = dot(to_light, to_light);
        let radius = max(l.pos_radius.w, 1.0);
        if dist_sq >= radius * radius || dist_sq < 1e-4 {
            continue;
        }
        let dist = sqrt(dist_sq);
        let l_dir = to_light / dist;
        let raw_ndl = dot(n, l_dir);
        let ndl = select(max(raw_ndl, 0.0), max(max(raw_ndl, 0.0), abs(raw_ndl) * 0.72), two_sided);
        if ndl <= 0.001 {
            continue;
        }
        let half_d = max(l.outer_cos_kind.z, 40.0);
        let h2 = half_d * half_d;
        let inv_sq = h2 / (h2 + dist_sq);
        let ratio = clamp(dist / radius, 0.0, 1.0);
        let win = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
        var atten = inv_sq * win * win;
        if l.outer_cos_kind.y > 0.5 {
            let cos_theta = dot(-l_dir, normalize(l.dir_inner_cos.xyz));
            let spot = smoothstep(l.outer_cos_kind.x, max(l.dir_inner_cos.w, l.outer_cos_kind.x + 1e-4), cos_theta);
            atten *= spot;
        }
        total += l.color_intensity.xyz * (l.color_intensity.w * ndl * atten);
    }
    return total;
}

struct SolidVertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) mat_kind: u32,
};

struct SolidVertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) world_pos: vec3<f32>,
    @location(4) @interpolate(flat) mat_kind: u32,
};

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
}

fn filmic_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn eval_studio_sky(
    world_pos: vec3<f32>,
    sun_dir: vec3<f32>,
    is_ortho: bool,
    sky_z_fw: f32,
) -> vec3<f32> {
    let view_vec = world_pos - cam.camera_pos_view.xyz;
    let view_len = max(length(view_vec), 1.0);
    let view_dir = view_vec / view_len;

    let elev_world = clamp((world_pos.z + 64.0) / 1152.0, 0.0, 1.0);
    let elev_ray = smoothstep(-0.06, 0.68, view_dir.z);
    let sky_t = select(mix(elev_world, elev_ray, 0.72), elev_world, is_ortho);

    // Smooth atmospheric studio sky dome for `tools/toolsskybox` brushes.
    let horizon = vec3<f32>(0.424, 0.541, 0.659);
    let mid_sky = vec3<f32>(0.224, 0.329, 0.459);
    let zenith = vec3<f32>(0.118, 0.176, 0.275);

    var sky = mix(horizon, mid_sky, smoothstep(0.0, 0.42, sky_t));
    sky = mix(sky, zenith, smoothstep(0.35, 1.0, sky_t));

    if !is_ortho {
        let sun_dot = max(dot(view_dir, sun_dir), 0.0);
        let sun_halo = pow(sun_dot, 12.0) * 0.22 + pow(sun_dot, 64.0) * 0.20;
        sky += vec3<f32>(1.0, 0.90, 0.72) * sun_halo;
    }

    let z_scaled = world_pos.z / 256.0;
    let z_line = 1.0 - smoothstep(0.0, sky_z_fw * 1.6, abs(fract(z_scaled + 0.5) - 0.5));
    let grid_fade = 1.0 - smoothstep(600.0, 2600.0, view_len);
    sky = mix(sky, vec3<f32>(0.72, 0.82, 0.92), z_line * 0.07 * grid_fade);

    return clamp(sky, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn eval_horizon_mist(ray_dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let base_mist = vec3<f32>(0.185, 0.232, 0.304);
    let sun_dot = max(dot(ray_dir, sun_dir), 0.0);
    let warm = vec3<f32>(1.0, 0.88, 0.70) * (pow(sun_dot, 8.0) * 0.08);
    return clamp(base_mist + warm, vec3<f32>(0.0), vec3<f32>(1.0));
}

@vertex
fn vs_solid(in: SolidVertexIn) -> SolidVertexOut {
    var out: SolidVertexOut;
    var draw_pos = in.position;
    // Decals and overlays (`mat_kind == 6u`) slide along the view ray towards the camera, so they
    // win the depth test against their own surface without shifting on screen.
    if in.mat_kind == 6u {
        if cam.camera_pos_view.w >= 0.5 {
            draw_pos -= normalize(cam.cam_forward_aspect.xyz);
        } else {
            draw_pos += (cam.camera_pos_view.xyz - in.position) * 0.0015;
        }
    }
    out.clip_position = cam.view_proj * vec4<f32>(draw_pos, 1.0);
    out.normal = in.normal;
    out.uv = in.uv;
    out.color = in.color;
    out.world_pos = in.position;
    out.mat_kind = in.mat_kind;
    return out;
}

struct InstancedVertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) model_col0: vec4<f32>,
    @location(4) model_col1: vec4<f32>,
    @location(5) model_col2: vec4<f32>,
    @location(6) model_col3: vec4<f32>,
    @location(7) tint_flags: vec4<f32>,
};

@vertex
fn vs_instanced(in: InstancedVertexIn) -> SolidVertexOut {
    let model = mat4x4<f32>(in.model_col0, in.model_col1, in.model_col2, in.model_col3);
    let world_p = (model * vec4<f32>(in.position, 1.0)).xyz;
    let raw_n = (model * vec4<f32>(in.normal, 0.0)).xyz;
    let n_len = length(raw_n);
    let world_n = select(vec3<f32>(0.0, 0.0, 1.0), raw_n / max(n_len, 1e-5), n_len > 1e-5);
    let flags = u32(max(in.tint_flags.w, 0.0) + 0.5);
    var mat_kind = 0u;
    if (flags & 2u) != 0u {
        mat_kind = 3u;
    } else if (flags & 4u) != 0u {
        mat_kind = 2u;
    } else if (flags & 8u) != 0u {
        mat_kind = 4u;
    }
    var out: SolidVertexOut;
    out.clip_position = cam.view_proj * vec4<f32>(world_p, 1.0);
    out.normal = world_n;
    out.uv = in.uv;
    out.color = vec4<f32>(in.tint_flags.xyz, 1.0);
    out.world_pos = world_p;
    out.mat_kind = mat_kind;
    return out;
}

@fragment
fn fs_solid(in: SolidVertexOut) -> @location(0) vec4<f32> {
    // Hoist implicit-derivative ops before any non-uniform branches for strict WGSL uniformity.
    let tex_color = textureSample(t_diffuse, s_diffuse, in.uv);
    let sky_z_fw = max(fwidth(in.world_pos.z / 256.0), 0.0005);

    // True GPU per-pixel Z-cutaway (`Alt+Wheel`): discard geometry above `cutaway_params.x` while
    // keeping unlit gizmo handles (`mat_kind == 2u`) and unlit ribbons (`color.a > 1.5`) intact.
    let cutaway_active = cam.cutaway_params.y > 0.5;
    let cutaway_z = cam.cutaway_params.x;
    if cutaway_active && in.mat_kind != 2u && in.color.a <= 1.5 && in.world_pos.z > cutaway_z {
        discard;
    }
    let cutaway_rim = cutaway_active && abs(in.world_pos.z - cutaway_z) < 2.0;

    // Alpha-cutout foliage/fences (`$alphatest`, `mat_kind == 3u`): crisp binary alpha discard.
    if in.mat_kind == 3u && tex_color.a < 0.35 {
        discard;
    }

    // Unlit overlay / gizmo / `UnlitGeneric` StudioMDL path (`mat_kind == 2u`):
    // multiplies by `tex_color` (gizmos/overlays bind white texture 0 so vertex colors stay exact).
    if in.mat_kind == 2u {
        let out_a = clamp(tex_color.a * in.color.a, 0.0, 1.0);
        return vec4<f32>(tex_color.rgb * in.color.rgb, out_a);
    }
    if in.color.a > 1.5 {
        return vec4<f32>(in.color.rgb, 1.0);
    }

    let sun_dir = normalize(cam.sun_dir_mode.xyz);
    let mode = cam.sun_dir_mode.w;
    let is_ortho = cam.camera_pos_view.w >= 0.5;

    // Smooth atmospheric sky dome for `tools/toolsskybox` faces.
    if in.mat_kind == 1u {
        if mode >= 1.5 {
            return vec4<f32>(0.085, 0.105, 0.135, 1.0);
        }
        let sky_rgb = eval_studio_sky(in.world_pos, sun_dir, is_ortho, sky_z_fw) * in.color.rgb;
        return vec4<f32>(sky_rgb, clamp(in.color.a, 0.0, 1.0));
    }

    var base_srgb: vec3<f32>;
    if mode < 0.5 {
        // Textured mode: faithful VPK/procedural albedo tinted by selection highlight.
        base_srgb = tex_color.rgb * in.color.rgb;
    } else if mode < 1.5 {
        // Sculptural architectural studio clay mode (Unreal/Blender Workbench feel).
        base_srgb = mix(vec3<f32>(0.76, 0.79, 0.83), tex_color.rgb, 0.16) * in.color.rgb;
    } else {
        // Wireframe solid underlay silhouette.
        base_srgb = in.color.rgb * 0.22;
    }

    let base_lin = srgb_to_linear(base_srgb);
    let n_len = length(in.normal);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), in.normal / max(n_len, 1e-5), n_len > 1e-5);
    let view_vec = cam.camera_pos_view.xyz - in.world_pos;
    let dist = length(view_vec);
    let view_dir = select(view_vec / max(dist, 0.001), -normalize(cam.cam_forward_aspect.xyz), is_ortho);

    // Source water shader (`mat_kind == 5u`): animated world-space ripple octaves, sun shadow
    // modulation, Schlick Fresnel sky reflection, crisp sun glint, and riverbed translucency.
    if in.mat_kind == 5u && mode < 1.5 {
        let p = in.world_pos.xy;
        let t = u_lighting.shadow_params.w;
        let wx = sin(p.x * 0.032 + p.y * 0.017 + t * 1.35) * 0.65
            + cos(p.y * 0.051 - p.x * 0.023 - t * 1.05) * 0.35;
        let wy = cos(p.y * 0.032 - p.x * 0.019 - t * 1.25) * 0.65
            + sin(p.x * 0.051 + p.y * 0.027 + t * 0.95) * 0.35;
        let wn = normalize(n + vec3<f32>(wx, wy, 0.0) * 0.075);
        let ndv_w = clamp(dot(wn, view_dir), 0.0, 1.0);
        let ndl_w = max(dot(wn, sun_dir), 0.0);
        let water_shadow = sample_sun_shadow(in.world_pos, wn, ndl_w, is_ortho, mode);
        let sun_col_w = u_lighting.sun_color_intensity.xyz * u_lighting.sun_color_intensity.w;
        let fresnel_w = pow(max(1.0 - ndv_w, 0.0), 3.0);
        let live_w = eval_live_lights(in.world_pos, wn, false);
        let lake_lin = vec3<f32>(0.07, 0.24, 0.35)
            * (vec3<f32>(0.48) + sun_col_w * (0.62 * ndl_w * water_shadow) + live_w * 0.35);
        let refl_lin = srgb_to_linear(eval_horizon_mist(reflect(-view_dir, wn), sun_dir)) * 3.0;
        var water_lin = mix(lake_lin, refl_lin, fresnel_w * 0.78);
        if !is_ortho {
            let hw_raw = sun_dir + view_dir;
            let hw_len = length(hw_raw);
            let hw = select(sun_dir, hw_raw / max(hw_len, 1e-4), hw_len > 1e-4);
            let ndh_w = clamp(dot(wn, hw), 0.0, 1.0);
            water_lin += sun_col_w * (pow(ndh_w, 96.0) * 0.55 * ndl_w * water_shadow);
        }
        var water_srgb = linear_to_srgb(filmic_tonemap(water_lin));
        if !is_ortho {
            let fog_t = smoothstep(4096.0, 36000.0, dist) * 0.28;
            water_srgb = mix(water_srgb, eval_horizon_mist(-view_dir, sun_dir), fog_t);
        }
        if cutaway_rim {
            water_srgb = mix(water_srgb, vec3<f32>(1.0, 0.65, 0.18), 0.55);
        }
        let water_alpha = clamp(mix(0.56, 0.84, fresnel_w), 0.0, 1.0);
        return vec4<f32>(clamp(water_srgb, vec3<f32>(0.0), vec3<f32>(1.0)), water_alpha);
    }

    // 3-point architectural studio lighting + directional sun shadows + live point/spot lights:
    let fill_dir = normalize(vec3<f32>(-0.68, 0.48, 0.55));
    let raw_sun = dot(n, sun_dir);
    let ndl_sun = select(
        max(raw_sun, 0.0),
        max(max(raw_sun, 0.0), abs(raw_sun) * 0.78),
        in.mat_kind == 3u,
    );
    let shadow_factor = sample_sun_shadow(in.world_pos, n, ndl_sun, is_ortho, mode);
    let ndl_fill = max(dot(n, fill_dir), 0.0);
    let hemi_t = n.z * 0.5 + 0.5;
    let studio_hemi = mix(vec3<f32>(0.095, 0.092, 0.102), vec3<f32>(0.210, 0.265, 0.355), hemi_t);
    let has_custom_env = u_lighting.light_count.z > 0u;
    let custom_hemi = mix(
        u_lighting.ambient_color_strength.xyz * 0.48,
        u_lighting.ambient_color_strength.xyz,
        hemi_t,
    );
    let hemi = select(studio_hemi, custom_hemi, has_custom_env);

    // Subtle ground-plane contact Ambient Occlusion near `grid_plane_z` for grounded architectural weight.
    let h_above_ground = abs(in.world_pos.z - cam.grid_params.y);
    let verticalness = 1.0 - smoothstep(0.65, 0.96, abs(n.z));
    let ground_ao = mix(1.0, mix(0.76, 1.0, smoothstep(0.0, 28.0, h_above_ground)), verticalness);

    // Crisp face-orientation contrast so adjacent perpendicular walls & slopes always separate cleanly.
    let orient_bias = 0.92 + 0.06 * abs(n.x) + 0.04 * max(n.z, 0.0);
    let sun_col = u_lighting.sun_color_intensity.xyz * u_lighting.sun_color_intensity.w;
    let key_light = sun_col * (ndl_sun * shadow_factor);
    let fill_light = vec3<f32>(0.15, 0.21, 0.30) * ndl_fill * select(1.0, 0.45, has_custom_env);
    let live_lights = eval_live_lights(in.world_pos, n, in.mat_kind == 3u);
    var lit_lin = base_lin * (hemi + key_light + fill_light + live_lights) * orient_bias * ground_ao;

    if !is_ortho && mode < 1.5 {
        let h_raw = sun_dir + view_dir;
        let h_len = length(h_raw);
        let half_vec = select(sun_dir, h_raw / max(h_len, 1e-4), h_len > 1e-4);
        let ndh = clamp(dot(n, half_vec), 0.0, 1.0);
        let ndv = clamp(dot(n, view_dir), 0.0, 1.0);
        let spec = pow(ndh, 36.0) * 0.048 * ndl_sun * shadow_factor;
        let fresnel = pow(max(1.0 - ndv, 0.0), 3.4);
        let rim = fresnel * 0.052 * (0.35 + 0.65 * hemi_t);
        lit_lin += sun_col * spec + vec3<f32>(0.42, 0.58, 0.82) * rim;
    }

    var out_srgb = linear_to_srgb(filmic_tonemap(lit_lin));

    // Seamless aerial perspective mist tuned for full-scale Empires maps (4096..36000 HU).
    if !is_ortho && mode < 1.5 {
        let ray_dir = -view_dir;
        let fog_t = smoothstep(4096.0, 36000.0, dist) * 0.28;
        let fog_col = eval_horizon_mist(ray_dir, sun_dir);
        out_srgb = mix(out_srgb, fog_col, fog_t);
    }

    if cutaway_rim {
        out_srgb = mix(out_srgb, vec3<f32>(1.0, 0.65, 0.18), 0.55);
    }

    // Translucent lit materials (`$translucent`, `mat_kind == 4u`) honor texture alpha cleanly.
    let out_alpha = select(
        clamp(in.color.a, 0.0, 1.0),
        clamp(tex_color.a * in.color.a, 0.0, 1.0),
        in.mat_kind == 4u || in.mat_kind == 6u,
    );
    if (in.mat_kind == 4u || in.mat_kind == 6u) && out_alpha < 0.02 {
        discard;
    }

    return vec4<f32>(clamp(out_srgb, vec3<f32>(0.0), vec3<f32>(1.0)), out_alpha);
}

struct LineVertexIn {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineVertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) world_pos: vec3<f32>,
};

@vertex
fn vs_line(in: LineVertexIn) -> LineVertexOut {
    var out: LineVertexOut;
    out.clip_position = cam.view_proj * vec4<f32>(in.position, 1.0);
    out.color = in.color;
    out.world_pos = in.position;
    return out;
}

@fragment
fn fs_line(in: LineVertexOut) -> @location(0) vec4<f32> {
    let is_ortho = cam.camera_pos_view.w >= 0.5;
    var alpha = in.color.a;
    if !is_ortho && alpha < 0.72 {
        let dist = length(in.world_pos - cam.camera_pos_view.xyz);
        let fade = 1.0 - smoothstep(4096.0, 32000.0, dist);
        alpha *= fade;
    }
    return vec4<f32>(in.color.rgb, alpha);
}

struct ParticleVertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct ParticleVertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_particle(in: ParticleVertexIn) -> ParticleVertexOut {
    var out: ParticleVertexOut;
    out.clip_position = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_particle(in: ParticleVertexOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_diffuse, s_diffuse, in.uv);
    let out_a = clamp(tex.a * in.color.a, 0.0, 1.0);
    if out_a < 0.004 {
        discard;
    }
    return vec4<f32>(tex.rgb * in.color.rgb, out_a);
}
