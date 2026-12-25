struct CameraUniform {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    sun_dir_mode: vec4<f32>,
    camera_pos_view: vec4<f32>,
    grid_params: vec4<f32>,
    cam_forward_aspect: vec4<f32>,
    cutaway_params: vec4<f32>,
};

struct DispBlendUniform {
    base_transform: vec4<f32>,
    base2_transform: vec4<f32>,
    mask_transform: vec4<f32>,
    // [has_base2, has_modulate, is_fallback_tint, seamless_scale]
    flags: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

@group(1) @binding(0) var t_base1: texture_2d<f32>;
@group(1) @binding(1) var t_base2: texture_2d<f32>;
@group(1) @binding(2) var t_modulate: texture_2d<f32>;
@group(1) @binding(3) var s_disp: sampler;
@group(1) @binding(4) var<uniform> u_blend: DispBlendUniform;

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

@group(2) @binding(0) var<uniform> u_lighting: LightingUniform;
@group(2) @binding(1) var t_shadow: texture_depth_2d;
@group(2) @binding(2) var s_shadow: sampler_comparison;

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

fn eval_live_lights(world_pos: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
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
        let ndl = max(dot(n, l_dir), 0.0);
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

fn eval_horizon_mist(ray_dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let base_mist = vec3<f32>(0.185, 0.232, 0.304);
    let sun_dot = max(dot(ray_dir, sun_dir), 0.0);
    let warm = vec3<f32>(1.0, 0.88, 0.70) * (pow(sun_dot, 8.0) * 0.08);
    return clamp(base_mist + warm, vec3<f32>(0.0), vec3<f32>(1.0));
}

@vertex
fn vs_disp_blend(in: SolidVertexIn) -> SolidVertexOut {
    var out: SolidVertexOut;
    out.clip_position = cam.view_proj * vec4<f32>(in.position, 1.0);
    out.normal = in.normal;
    out.uv = in.uv;
    out.color = in.color;
    out.world_pos = in.position;
    out.mat_kind = in.mat_kind;
    return out;
}

// `$seamless_scale`: like Source, the texture is projected from three sides and weighted by the
// squared normal, so steep cliffs do not stretch it.
fn sample_seamless(tex: texture_2d<f32>, pos: vec3<f32>, weight: vec3<f32>) -> vec4<f32> {
    return textureSample(tex, s_disp, pos.yz) * weight.x
        + textureSample(tex, s_disp, pos.xz) * weight.y
        + textureSample(tex, s_disp, pos.xy) * weight.z;
}

@fragment
fn fs_disp_blend(in: SolidVertexOut) -> @location(0) vec4<f32> {
    let uv1 = in.uv * u_blend.base_transform.xy + u_blend.base_transform.zw;
    let uv2 = in.uv * u_blend.base2_transform.xy + u_blend.base2_transform.zw;
    let uvm = in.uv * u_blend.mask_transform.xy + u_blend.mask_transform.zw;

    // Hoist ALL texture samples before any non-uniform branches for strict WGSL uniformity.
    var c1: vec4<f32>;
    var c2: vec4<f32>;
    var mod_tex: vec4<f32>;
    let seamless = u_blend.flags.w;
    if seamless > 0.0 {
        let sq = in.normal * in.normal + vec3<f32>(1e-6);
        let weight = sq / (sq.x + sq.y + sq.z);
        let pos = in.world_pos * seamless;
        c1 = sample_seamless(t_base1, pos, weight);
        c2 = sample_seamless(t_base2, pos, weight);
        mod_tex = sample_seamless(t_modulate, pos, weight);
    } else {
        c1 = textureSample(t_base1, s_disp, uv1);
        c2 = textureSample(t_base2, s_disp, uv2);
        mod_tex = textureSample(t_modulate, s_disp, uvm);
    }

    let cutaway_active = cam.cutaway_params.y > 0.5;
    let cutaway_z = cam.cutaway_params.x;
    if cutaway_active && in.world_pos.z > cutaway_z {
        discard;
    }
    let cutaway_rim = cutaway_active && abs(in.world_pos.z - cutaway_z) < 2.0;

    // Exact Source Engine WorldVertexTransition blend math (color.a carries vertex blend alpha).
    let v_alpha = clamp(in.color.a, 0.0, 1.0);
    let has_base2 = u_blend.flags.x > 0.5;
    let has_modulate = u_blend.flags.y > 0.5;
    let is_fallback_tint = u_blend.flags.z > 0.5;

    let span = max(mod_tex.r, 0.015);
    let minb = clamp(mod_tex.g - span, 0.0, 1.0);
    let maxb = clamp(mod_tex.g + span, 0.0, 1.0);
    let safe_maxb = max(maxb, minb + 1e-4);
    let raw_b = select(
        step(minb, v_alpha),
        smoothstep(minb, safe_maxb, v_alpha),
        maxb > minb + 1e-4,
    );
    let mod_w = select(select(raw_b, 1.0, v_alpha >= 0.999), 0.0, v_alpha <= 0.001);
    let blend_w = select(v_alpha, mod_w, has_modulate);

    var albedo = c1.rgb;
    if has_base2 {
        albedo = mix(c1.rgb, c2.rgb, blend_w);
    } else if is_fallback_tint && v_alpha > 0.01 {
        let earth = vec3<f32>(0.46, 0.36, 0.25);
        albedo = mix(
            albedo,
            mix(albedo * vec3<f32>(0.86, 0.80, 0.72), earth, 0.28),
            v_alpha * 0.65,
        );
    }

    let sun_dir = normalize(cam.sun_dir_mode.xyz);
    let mode = cam.sun_dir_mode.w;
    let is_ortho = cam.camera_pos_view.w >= 0.5;

    var base_srgb: vec3<f32>;
    if mode < 0.5 {
        base_srgb = albedo * in.color.rgb;
    } else if mode < 1.5 {
        base_srgb = mix(vec3<f32>(0.76, 0.79, 0.83), albedo, 0.16) * in.color.rgb;
    } else {
        base_srgb = in.color.rgb * 0.22;
    }

    let base_lin = srgb_to_linear(base_srgb);
    let n_len = length(in.normal);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), in.normal / max(n_len, 1e-5), n_len > 1e-5);
    let view_vec = cam.camera_pos_view.xyz - in.world_pos;
    let dist = length(view_vec);
    let view_dir = select(view_vec / max(dist, 0.001), -normalize(cam.cam_forward_aspect.xyz), is_ortho);

    // Identical 3-point lighting + directional sun shadows + live point/spot lights as shaders.wgsl.
    let fill_dir = normalize(vec3<f32>(-0.68, 0.48, 0.55));
    let ndl_sun = max(dot(n, sun_dir), 0.0);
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

    let h_above_ground = abs(in.world_pos.z - cam.grid_params.y);
    let verticalness = 1.0 - smoothstep(0.65, 0.96, abs(n.z));
    let ground_ao = mix(1.0, mix(0.76, 1.0, smoothstep(0.0, 28.0, h_above_ground)), verticalness);

    let orient_bias = 0.92 + 0.06 * abs(n.x) + 0.04 * max(n.z, 0.0);
    let sun_col = u_lighting.sun_color_intensity.xyz * u_lighting.sun_color_intensity.w;
    let key_light = sun_col * (ndl_sun * shadow_factor);
    let fill_light = vec3<f32>(0.15, 0.21, 0.30) * ndl_fill * select(1.0, 0.45, has_custom_env);
    let live_lights = eval_live_lights(in.world_pos, n);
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

    if !is_ortho && mode < 1.5 {
        let ray_dir = -view_dir;
        let fog_t = smoothstep(4096.0, 36000.0, dist) * 0.28;
        let fog_col = eval_horizon_mist(ray_dir, sun_dir);
        out_srgb = mix(out_srgb, fog_col, fog_t);
    }

    if cutaway_rim {
        out_srgb = mix(out_srgb, vec3<f32>(1.0, 0.65, 0.18), 0.55);
    }

    return vec4<f32>(clamp(out_srgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
