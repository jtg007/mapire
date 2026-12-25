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

@group(0) @binding(0)
var<uniform> u_lighting: LightingUniform;

struct SolidShadowIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) color: vec4<f32>,
    @location(4) mat_kind: u32,
};

@vertex
fn vs_shadow_solid(in: SolidShadowIn) -> @builtin(position) vec4<f32> {
    // Skip skybox shells (`1`), unlit gizmos/overlays (`2`), and water (`5`) in shadow depth.
    if in.mat_kind == 1u || in.mat_kind == 2u || in.mat_kind == 5u || in.color.a > 1.5 {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    return u_lighting.sun_view_proj * vec4<f32>(in.position, 1.0);
}

@vertex
fn vs_shadow_disp(in: SolidShadowIn) -> @builtin(position) vec4<f32> {
    return u_lighting.sun_view_proj * vec4<f32>(in.position, 1.0);
}

struct InstancedShadowIn {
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
fn vs_shadow_instanced(in: InstancedShadowIn) -> @builtin(position) vec4<f32> {
    let flags = u32(max(in.tint_flags.w, 0.0) + 0.5);
    if (flags & 4u) != 0u || (flags & 8u) != 0u {
        return vec4<f32>(2.0, 2.0, 2.0, 1.0);
    }
    let model = mat4x4<f32>(in.model_col0, in.model_col1, in.model_col2, in.model_col3);
    let world_p = (model * vec4<f32>(in.position, 1.0)).xyz;
    return u_lighting.sun_view_proj * vec4<f32>(world_p, 1.0);
}
