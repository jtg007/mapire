// Fullscreen Procedural Studio Sky Dome & Infinite Analytical Multi-Scale GPU Grid (`omni-view`).
// All `fwidth()` derivatives execute unconditionally before any `discard` for strict WGSL uniformity.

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
var skybox_tex: texture_cube<f32>;

@group(1) @binding(1)
var skybox_samp: sampler;

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    let p = pos[vid];
    var out: FullscreenOut;
    out.clip_pos = vec4<f32>(p, 0.99999, 1.0);
    out.ndc = p;
    return out;
}

fn unproject_world(ndc: vec2<f32>, depth: f32) -> vec3<f32> {
    let h = cam.inv_view_proj * vec4<f32>(ndc, depth, 1.0);
    let inv_w = select(1.0 / h.w, 1.0, abs(h.w) < 1e-6);
    return h.xyz * inv_w;
}

fn ign_dither(pixel_xy: vec2<f32>) -> f32 {
    let v = fract(52.9829189 * fract(dot(pixel_xy, vec2<f32>(0.06711056, 0.00583715))));
    return (v - 0.5) / 255.0;
}

fn eval_studio_backdrop(ray_dir: vec3<f32>, sun_dir: vec3<f32>, mode: f32) -> vec3<f32> {
    if mode >= 1.5 {
        // Calm architectural blueprint slate for Wireframe mode.
        let t = smoothstep(-0.35, 0.55, ray_dir.z);
        return mix(vec3<f32>(0.068, 0.078, 0.098), vec3<f32>(0.105, 0.125, 0.160), t);
    }

    // Refined Unreal 5 x Blender 4.3 dark architectural studio dome:
    // grounded deep nadir -> silky cool-mist horizon -> indigo-slate zenith + soft warm sun scatter.
    let nadir = vec3<f32>(0.088, 0.104, 0.132);
    let below_hor = vec3<f32>(0.185, 0.232, 0.304);
    let horizon = vec3<f32>(0.218, 0.272, 0.352);
    let mid_sky = vec3<f32>(0.135, 0.182, 0.256);
    let zenith = vec3<f32>(0.080, 0.112, 0.170);

    let z = ray_dir.z;
    let upper = mix(
        mix(horizon, mid_sky, smoothstep(0.0, 0.32, max(z, 0.0))),
        zenith,
        smoothstep(0.24, 0.88, max(z, 0.0)),
    );
    let lower = mix(below_hor, nadir, smoothstep(0.0, 0.42, max(-z, 0.0)));
    var col = mix(lower, upper, smoothstep(-0.03, 0.03, z));

    // Delicate misty horizon band for seamless grid-to-sky transition.
    let horizon_band = exp(-abs(z) * 16.0);
    col += vec3<f32>(0.038, 0.052, 0.074) * horizon_band;

    // Soft warm directional solar scatter along key light direction.
    let sun_dot = max(dot(ray_dir, sun_dir), 0.0);
    let sun_scatter = pow(sun_dot, 8.0) * 0.085 + pow(sun_dot, 56.0) * 0.13;
    let above_hor = smoothstep(-0.08, 0.12, z);
    col += vec3<f32>(1.0, 0.88, 0.70) * sun_scatter * above_hor;

    return clamp(col, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn compute_ray_dir(ndc: vec2<f32>) -> vec3<f32> {
    let p_near = unproject_world(ndc, 0.0);
    let p_mid = unproject_world(ndc, 0.5);
    let raw_dir = p_mid - p_near;
    let raw_len_sq = dot(raw_dir, raw_dir);
    if raw_len_sq > 1e-6 {
        return raw_dir * inverseSqrt(raw_len_sq);
    }
    let fwd_raw = cam.cam_forward_aspect.xyz;
    let fwd = select(vec3<f32>(0.65, 0.65, -0.38), normalize(fwd_raw), dot(fwd_raw, fwd_raw) > 1e-6);
    let r_raw = cross(fwd, vec3<f32>(0.0, 0.0, 1.0));
    let right = select(vec3<f32>(1.0, 0.0, 0.0), normalize(r_raw), dot(r_raw, r_raw) > 1e-6);
    let up = cross(right, fwd);
    let aspect = max(cam.cam_forward_aspect.w, 0.1);
    let tan_half = 0.7002075;
    return normalize(fwd + right * (ndc.x * aspect * tan_half) + up * (ndc.y * tan_half));
}

@fragment
fn fs_backdrop(in: FullscreenOut) -> @location(0) vec4<f32> {
    let view_code = cam.camera_pos_view.w;
    let mode = cam.sun_dir_mode.w;
    let flags = u32(round(max(cam.grid_params.z, 0.0)));
    let has_skybox = (flags & 2u) != 0u;
    let dither = ign_dither(in.clip_pos.xy);

    let ray_dir = compute_ray_dir(in.ndc);
    // Source world `(dx, dy, dz)` maps zero-rotation to WebGPU cube layers `[ft, bk, up, dn, rt, lf]`
    // via `vec3(dx, dz, dy)`. Sample unconditionally before any branch for strict WGSL uniformity.
    let cube_dir = vec3<f32>(ray_dir.x, ray_dir.z, ray_dir.y);
    let sky_sample = textureSample(skybox_tex, skybox_samp, cube_dir).rgb;

    if view_code >= 0.5 {
        // Orthographic architectural drafting board (`TopXY`, `FrontXZ`, `SideYZ`).
        let r2 = dot(in.ndc, in.ndc);
        let vig = clamp(1.0 - r2 * 0.14, 0.82, 1.0);
        let base = select(
            vec3<f32>(0.095, 0.110, 0.136),
            vec3<f32>(0.078, 0.090, 0.112),
            mode >= 1.5,
        );
        return vec4<f32>(clamp(base * vig + vec3<f32>(dither), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    let sun_dir = normalize(cam.sun_dir_mode.xyz);
    let col = select(
        eval_studio_backdrop(ray_dir, sun_dir, mode),
        sky_sample,
        has_skybox && mode < 1.5,
    ) + vec3<f32>(dither);
    return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

struct GridFragOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

fn grid_layer_alpha(coord: vec2<f32>, step_hu: f32, width_px: f32) -> f32 {
    let p = coord / step_hu;
    let fw = max(fwidth(p), vec2<f32>(1e-4));
    let d = abs(fract(p - 0.5) - 0.5) / fw;
    let line = 1.0 - clamp(min(d.x, d.y) / width_px, 0.0, 1.0);
    let nyquist = 1.0 - smoothstep(0.10, 0.38, max(fw.x, fw.y));
    return line * nyquist;
}

@fragment
fn fs_grid(in: FullscreenOut) -> GridFragOut {
    let view_code = cam.camera_pos_view.w;
    let is_ortho = view_code >= 0.5;
    let step0 = max(cam.grid_params.x, 1.0);
    let grid_z = cam.grid_params.y;
    let show_grid = (u32(round(max(cam.grid_params.z, 0.0))) & 1u) != 0u;

    // Perspective ray-plane intersection (`z = grid_z`).
    let ray_origin = cam.camera_pos_view.xyz;
    let ray_dir = compute_ray_dir(in.ndc);
    let denom = select(ray_dir.z, 1e-5, abs(ray_dir.z) < 1e-5);
    let t_raw = (grid_z - ray_origin.z) / denom;
    let persp_valid = !is_ortho && abs(ray_dir.z) >= 1e-5 && t_raw > 0.0;
    let persp_pos = ray_origin + ray_dir * clamp(t_raw, 0.0, 200000.0);

    // Orthographic plane world coordinate (TopXY -> xy, FrontXZ -> xz, SideYZ -> yz).
    let ortho_pos = unproject_world(in.ndc, 0.5);
    var ortho_coord = ortho_pos.xy;
    if view_code > 1.5 && view_code < 2.5 {
        ortho_coord = ortho_pos.xz;
    } else if view_code >= 2.5 {
        ortho_coord = ortho_pos.yz;
    }
    let coord = select(persp_pos.xy, ortho_coord, is_ortho);

    // Unconditional analytical `fwidth()` evaluation across 4 adaptive LOD scales + world axes.
    let g0 = grid_layer_alpha(coord, step0, 1.05);
    let g1 = grid_layer_alpha(coord, step0 * 4.0, 1.15);
    let g2 = grid_layer_alpha(coord, step0 * 16.0, 1.25);
    let g3 = grid_layer_alpha(coord, step0 * 64.0, 1.35);

    let fw_c = max(fwidth(coord), vec2<f32>(1e-3));
    let axis_h = 1.0 - clamp(abs(coord.y) / (fw_c.y * 1.55), 0.0, 1.0); // horizontal world axis
    let axis_v = 1.0 - clamp(abs(coord.x) / (fw_c.x * 1.55), 0.0, 1.0); // vertical world axis

    // Origin focus ring at `(0, 0)`.
    let r_origin = length(coord);
    let fw_r = max(fwidth(r_origin), 1e-3);
    let ring = (1.0 - clamp(abs(r_origin - 8.0) / (fw_r * 1.4), 0.0, 1.0))
        * (1.0 - smoothstep(0.6, 4.0, fw_r));

    // Exact perspective depth (or far background plane `0.9998` in Ortho so solids stay on top).
    // Compute `fwidth(persp_depth)` unconditionally BEFORE any `discard` for strict WGSL uniformity.
    let clip_p = cam.view_proj * vec4<f32>(persp_pos, 1.0);
    let persp_depth = clip_p.z / max(clip_p.w, 1e-5);
    let depth_fw = clamp(fwidth(persp_depth), 0.0, 0.005);
    let depth_ulp = max(persp_depth, 1e-4) * 1.1920929e-7;
    // Push perspective grid depth behind coplanar `z = 0` solid faces (which carry positive
    // `DepthBiasState { constant: 2, slope_scale: 1.0 }` and 4× MSAA subsample depth spread)
    // so floors cleanly occlude the grid with zero `z = 0` depth-bias shimmering at every angle.
    let biased_persp_depth = min(persp_depth + depth_fw * 3.5 + depth_ulp * 64.0, 0.999995);

    let depth_ok = is_ortho || (persp_valid && persp_depth > 0.0 && persp_depth < 1.0);
    if !show_grid || !depth_ok {
        discard;
    }

    // Calmer height-adaptive radial & grazing-angle fade in Perspective3D; full clarity in Ortho.
    let horiz_dist = length(persp_pos.xy - ray_origin.xy);
    let cam_h = max(abs(ray_origin.z - grid_z), 128.0);
    let fade_start = clamp(cam_h * 2.0, 512.0, 16384.0);
    let fade_end = clamp(cam_h * 8.5, 2400.0, 65536.0);
    let dist_raw = 1.0 - smoothstep(fade_start, fade_end, horiz_dist);
    let dist_fade = select(dist_raw * dist_raw, 1.0, is_ortho);
    let grazing_fade = select(smoothstep(0.035, 0.22, abs(ray_dir.z)), 1.0, is_ortho);
    let master_fade = dist_fade * grazing_fade;

    // Subtle grounded studio stage floor tint near work area (zero black void feel).
    let stage_fade = select(1.0 - smoothstep(512.0, 4096.0, length(coord)), 0.0, is_ortho);
    var rgb = vec3<f32>(0.145, 0.180, 0.242);
    var alpha = stage_fade * 0.10 * grazing_fade;

    // Blend 4-tier multi-scale architectural grid lines smoothly over stage tint.
    // Perspective3D uses calmer opacities so brushwork & lighting stay the hero; Ortho stays crisp.
    let c0 = vec3<f32>(0.34, 0.41, 0.52);
    let a0 = g0 * select(0.18, 0.30, is_ortho) * master_fade;
    rgb = mix(rgb, c0, clamp(a0 * 1.15, 0.0, 1.0));
    alpha = max(alpha, a0);

    let c1 = vec3<f32>(0.42, 0.51, 0.64);
    let a1 = g1 * select(0.30, 0.50, is_ortho) * master_fade;
    rgb = mix(rgb, c1, clamp(a1 * 1.25, 0.0, 1.0));
    alpha = max(alpha, a1);

    let c2 = vec3<f32>(0.48, 0.60, 0.77);
    let a2 = g2 * select(0.40, 0.64, is_ortho) * master_fade;
    rgb = mix(rgb, c2, clamp(a2 * 1.3, 0.0, 1.0));
    alpha = max(alpha, a2);

    let c3 = vec3<f32>(0.52, 0.66, 0.85);
    let a3 = g3 * select(0.46, 0.70, is_ortho) * master_fade;
    rgb = mix(rgb, c3, clamp(a3 * 1.35, 0.0, 1.0));
    alpha = max(alpha, a3);

    // Axis color mapping: Top/Persp = X crimson (horiz) & Y emerald (vert);
    // FrontXZ = X crimson (horiz) & Z blue (vert); SideYZ = Y emerald (horiz) & Z blue (vert).
    var col_h = vec3<f32>(0.88, 0.36, 0.40); // X crimson
    var col_v = vec3<f32>(0.34, 0.78, 0.52); // Y emerald
    if view_code > 1.5 && view_code < 2.5 {
        col_h = vec3<f32>(0.88, 0.36, 0.40); // X
        col_v = vec3<f32>(0.36, 0.62, 0.92); // Z
    } else if view_code >= 2.5 {
        col_h = vec3<f32>(0.34, 0.78, 0.52); // Y
        col_v = vec3<f32>(0.36, 0.62, 0.92); // Z
    }

    // Positive axis half slightly brighter than negative half for instant spatial compass feel.
    let axis_calm = select(0.82, 1.0, is_ortho);
    let ah = axis_h * select(0.44, 0.78, coord.x >= 0.0) * axis_calm * master_fade;
    let av = axis_v * select(0.44, 0.78, coord.y >= 0.0) * axis_calm * master_fade;
    rgb = mix(rgb, col_h, clamp(ah, 0.0, 1.0));
    alpha = max(alpha, ah);
    rgb = mix(rgb, col_v, clamp(av, 0.0, 1.0));
    alpha = max(alpha, av);

    // Crisp Brenodi steel origin ring at `(0, 0)`.
    let ar = ring * 0.72 * master_fade;
    rgb = mix(rgb, vec3<f32>(0.55, 0.78, 1.0), ar);
    alpha = max(alpha, ar);

    if alpha < 0.003 {
        discard;
    }

    var out: GridFragOut;
    out.color = vec4<f32>(rgb, clamp(alpha, 0.0, 1.0));
    out.depth = select(biased_persp_depth, 0.9998, is_ortho);
    return out;
}
