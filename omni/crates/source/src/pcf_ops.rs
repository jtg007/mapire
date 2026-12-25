//! Mapping of DMX `DmeParticleOperator` emitters, initializers, operators, and renderers.

use std::collections::BTreeMap;

use crate::pcf_def::{
    AttrVal, MAX_PARTICLES_CLAMP, PcfSystemDef, RawElem, get_color, get_f32, get_i32, get_str,
    get_vec3,
};

pub(crate) fn is_relevant_attr(elem_type: &str, name: &str) -> bool {
    let k = name.to_ascii_lowercase();
    match elem_type {
        "DmeParticleSystemDefinition" => matches!(
            k.as_str(),
            "material"
                | "color"
                | "radius"
                | "max_particles"
                | "initial_particles"
                | "emitters"
                | "initializers"
                | "operators"
                | "renderers"
                | "children"
        ),
        "DmeParticleChild" => matches!(k.as_str(), "child" | "delay"),
        _ => matches!(
            k.as_str(),
            "functionname"
                | "emission_rate"
                | "emission_duration"
                | "emission_start_time"
                | "num_to_emit"
                | "lifetime_min"
                | "lifetime_max"
                | "radius_min"
                | "radius_max"
                | "color1"
                | "color2"
                | "alpha_min"
                | "alpha_max"
                | "rotation_initial"
                | "rotation_offset_min"
                | "rotation_offset_max"
                | "sequence_min"
                | "sequence_max"
                | "distance_min"
                | "distance_max"
                | "distance_bias"
                | "min"
                | "max"
                | "speed_min"
                | "speed_max"
                | "random_speed_min"
                | "random_speed_max"
                | "speed_in_local_coordinate_system_min"
                | "speed_in_local_coordinate_system_max"
                | "gravity"
                | "drag"
                | "start_alpha"
                | "end_alpha"
                | "end_fade_in_time"
                | "start_fade_out_time"
                | "fade in time min"
                | "fade in time max"
                | "fade out time min"
                | "fade out time max"
                | "radius_start_scale"
                | "radius_end_scale"
                | "spin_rate_degrees"
                | "animation rate"
                | "animation_fit_lifetime"
                | "length fade in time"
                | "length_fade_in_time"
                | "min length"
                | "min_length"
                | "max length"
                | "max_length"
        ),
    }
}

pub(crate) fn apply_emitter(op: &RawElem, def: &mut PcfSystemDef) {
    let fn_name = op_fn(op);
    if let Some(st) = get_f32(&op.attrs, "emission_start_time") {
        def.emission_start_time = st.max(0.0);
    }
    if fn_name == "emit_continuously" {
        if let Some(rate) = get_f32(&op.attrs, "emission_rate") {
            def.emission_rate = rate.max(0.0);
        }
        if let Some(dur) = get_f32(&op.attrs, "emission_duration") {
            def.emission_duration = dur.max(0.0);
        }
    } else if fn_name == "emit_instantaneously"
        && let Some(n) = get_i32(&op.attrs, "num_to_emit")
    {
        def.instant_count = (n.max(0) as u32).min(MAX_PARTICLES_CLAMP);
    }
}

pub(crate) fn apply_initializer(op: &RawElem, def: &mut PcfSystemDef) {
    let a = &op.attrs;
    match op_fn(op).as_str() {
        "lifetime random" => {
            if let Some(v) = get_f32(a, "lifetime_min") {
                def.lifetime_min = v.max(0.0);
            }
            if let Some(v) = get_f32(a, "lifetime_max") {
                def.lifetime_max = v.max(0.0);
            }
        }
        "radius random" => {
            if let Some(v) = get_f32(a, "radius_min") {
                def.radius_min = v.max(0.0);
            }
            if let Some(v) = get_f32(a, "radius_max") {
                def.radius_max = v.max(0.0);
            }
        }
        "color random" => {
            if let Some(c) = get_color(a, "color1") {
                def.color1 = c;
            }
            if let Some(c) = get_color(a, "color2") {
                def.color2 = c;
            }
        }
        "alpha random" => {
            if let Some(v) = get_f32(a, "alpha_min") {
                def.alpha_min = (v / 255.0).clamp(0.0, 1.0);
            }
            if let Some(v) = get_f32(a, "alpha_max") {
                def.alpha_max = (v / 255.0).clamp(0.0, 1.0);
            }
        }
        "rotation random" => {
            if let Some(v) = get_f32(a, "rotation_initial") {
                def.rotation_initial = v;
            }
            if let Some(v) = get_f32(a, "rotation_offset_min") {
                def.rotation_offset_min = v;
            }
            if let Some(v) = get_f32(a, "rotation_offset_max") {
                def.rotation_offset_max = v;
            }
        }
        "sequence random" => {
            if let Some(v) = get_i32(a, "sequence_min") {
                def.sequence_min = v.max(0) as u32;
            }
            if let Some(v) = get_i32(a, "sequence_max") {
                def.sequence_max = v.max(0) as u32;
            }
        }
        "position within sphere random" => {
            if let Some(v) = get_f32(a, "distance_min") {
                def.spawn_distance_min = v.max(0.0);
            }
            if let Some(v) = get_f32(a, "distance_max") {
                def.spawn_distance_max = v.max(0.0);
            }
            if let Some(b) = get_vec3(a, "distance_bias") {
                def.spawn_distance_bias = b;
            }
            apply_speed_attrs(a, def);
        }
        "position within box random" => {
            if let Some(v) = get_vec3(a, "min") {
                def.spawn_box_min = v;
            }
            if let Some(v) = get_vec3(a, "max") {
                def.spawn_box_max = v;
            }
        }
        "velocity random" => apply_speed_attrs(a, def),
        _ => {}
    }
}

pub(crate) fn apply_operator(op: &RawElem, def: &mut PcfSystemDef) {
    let a = &op.attrs;
    match op_fn(op).as_str() {
        "movement basic" => {
            if let Some(g) = get_vec3(a, "gravity") {
                def.gravity = g;
            }
            if let Some(d) = get_f32(a, "drag") {
                def.drag = d.max(0.0);
            }
        }
        "alpha fade and decay" => {
            if let Some(v) = get_f32(a, "start_alpha") {
                def.start_alpha = v.clamp(0.0, 1.0);
            }
            if let Some(v) = get_f32(a, "end_alpha") {
                def.end_alpha = v.clamp(0.0, 1.0);
            }
            if let Some(v) = get_f32(a, "end_fade_in_time") {
                def.end_fade_in_time = v.clamp(0.0, 1.0);
            }
            if let Some(v) = get_f32(a, "start_fade_out_time") {
                def.start_fade_out_time = v.clamp(0.0, 1.0);
            }
        }
        "alpha fade in random" => {
            let t = get_f32(a, "end_fade_in_time")
                .or_else(|| avg_pair(a, "fade in time min", "fade in time max"));
            if let Some(v) = t {
                def.end_fade_in_time = v.clamp(0.0, 1.0);
            }
            if let Some(v) = get_f32(a, "start_alpha") {
                def.start_alpha = v.clamp(0.0, 1.0);
            }
        }
        "alpha fade out random" => {
            let t = get_f32(a, "start_fade_out_time")
                .or_else(|| avg_pair(a, "fade out time min", "fade out time max").map(|x| 1.0 - x));
            if let Some(v) = t {
                def.start_fade_out_time = v.clamp(0.0, 1.0);
            }
            if let Some(v) = get_f32(a, "end_alpha") {
                def.end_alpha = v.clamp(0.0, 1.0);
            }
        }
        "radius scale" => {
            if let Some(v) = get_f32(a, "radius_start_scale") {
                def.radius_start_scale = v.max(0.0);
            }
            if let Some(v) = get_f32(a, "radius_end_scale") {
                def.radius_end_scale = v.max(0.0);
            }
        }
        "rotation spin roll" => {
            if let Some(v) = get_f32(a, "spin_rate_degrees") {
                def.spin_rate_degrees = v;
            }
        }
        _ => {}
    }
}

pub(crate) fn apply_renderer(op: &RawElem, def: &mut PcfSystemDef) {
    let a = &op.attrs;
    if let Some(v) = get_f32(a, "animation rate") {
        def.animation_rate = v.max(0.0);
    }
    if let Some(AttrVal::Bool(b)) = a.get("animation_fit_lifetime") {
        def.animation_fit_lifetime = *b;
    }
    if matches!(op_fn(op).as_str(), "render_trails" | "render_sprite_trail") {
        def.is_trail = true;
        if let Some(v) =
            get_f32(a, "length fade in time").or_else(|| get_f32(a, "length_fade_in_time"))
        {
            def.trail_length_fade_in = v.max(0.0);
        }
        if let Some(v) = get_f32(a, "min length").or_else(|| get_f32(a, "min_length")) {
            def.trail_min_length = v.max(0.0);
        }
        if let Some(v) = get_f32(a, "max length").or_else(|| get_f32(a, "max_length")) {
            def.trail_max_length = v.max(0.0);
        }
    }
}

fn apply_speed_attrs(a: &BTreeMap<String, AttrVal>, def: &mut PcfSystemDef) {
    if let Some(v) = get_f32(a, "speed_min").or_else(|| get_f32(a, "random_speed_min")) {
        def.speed_min = v;
    }
    if let Some(v) = get_f32(a, "speed_max").or_else(|| get_f32(a, "random_speed_max")) {
        def.speed_max = v;
    }
    if let Some(v) = get_vec3(a, "speed_in_local_coordinate_system_min") {
        def.velocity_min = v;
    }
    if let Some(v) = get_vec3(a, "speed_in_local_coordinate_system_max") {
        def.velocity_max = v;
    }
}

fn avg_pair(a: &BTreeMap<String, AttrVal>, k1: &str, k2: &str) -> Option<f32> {
    match (get_f32(a, k1), get_f32(a, k2)) {
        (Some(lo), Some(hi)) => Some(0.5 * (lo + hi)),
        (Some(x), None) | (None, Some(x)) => Some(x),
        _ => None,
    }
}

fn op_fn(op: &RawElem) -> String {
    get_str(&op.attrs, "functionname")
        .unwrap_or(&op.name)
        .to_ascii_lowercase()
}
