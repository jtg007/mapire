//! Pure-Rust, fuzz-safe binary DMX v2–v5 `.pcf` particle system attribute decoder.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::audio_vfx_parse::{parse_pcf_header, read_cstr, read_u16, read_u32};
pub use crate::pcf_builtin::builtin_particle_bundle;
use crate::pcf_ops::{
    apply_emitter, apply_initializer, apply_operator, apply_renderer, is_relevant_attr,
};

const MAX_STRINGS: usize = 16_384;
const MAX_ELEMENTS: usize = 65_536;
const MAX_ATTRS: usize = 256;
const MAX_ARRAY: usize = 4_096;
pub(crate) const MAX_PARTICLES_CLAMP: u32 = 512;

/// Reference to a child `DmeParticleSystemDefinition` with optional launch delay (seconds).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcfChildRef {
    pub name: String,
    pub delay: f32,
}

/// Root particle system plus recursively resolved child systems for real-time preview.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcfSystemBundle {
    pub root: String,
    pub systems: Vec<PcfSystemDef>,
}

/// Decoded emitters, initializers, operators, renderer settings, and child refs for one PCF system.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PcfSystemDef {
    pub name: String,
    pub material: String,
    pub color: [u8; 4],
    pub radius: f32,
    pub max_particles: u32,
    pub initial_particles: u32,
    pub emission_rate: f32,
    pub emission_duration: f32,
    pub emission_start_time: f32,
    pub instant_count: u32,
    pub lifetime_min: f32,
    pub lifetime_max: f32,
    pub radius_min: f32,
    pub radius_max: f32,
    pub color1: [u8; 4],
    pub color2: [u8; 4],
    pub alpha_min: f32,
    pub alpha_max: f32,
    pub rotation_initial: f32,
    pub rotation_offset_min: f32,
    pub rotation_offset_max: f32,
    pub sequence_min: u32,
    pub sequence_max: u32,
    pub spawn_distance_min: f32,
    pub spawn_distance_max: f32,
    pub spawn_distance_bias: [f32; 3],
    pub spawn_box_min: [f32; 3],
    pub spawn_box_max: [f32; 3],
    pub speed_min: f32,
    pub speed_max: f32,
    pub velocity_min: [f32; 3],
    pub velocity_max: [f32; 3],
    pub gravity: [f32; 3],
    pub drag: f32,
    pub start_alpha: f32,
    pub end_alpha: f32,
    pub end_fade_in_time: f32,
    pub start_fade_out_time: f32,
    pub radius_start_scale: f32,
    pub radius_end_scale: f32,
    pub spin_rate_degrees: f32,
    pub animation_rate: f32,
    pub animation_fit_lifetime: bool,
    pub is_trail: bool,
    pub trail_length_fade_in: f32,
    pub trail_min_length: f32,
    pub trail_max_length: f32,
    pub children: Vec<PcfChildRef>,
}

impl Default for PcfSystemDef {
    fn default() -> Self {
        Self {
            name: String::new(),
            material: String::new(),
            color: [255, 255, 255, 255],
            radius: 5.0,
            max_particles: 64,
            initial_particles: 0,
            emission_rate: 0.0,
            emission_duration: 0.0,
            emission_start_time: 0.0,
            instant_count: 0,
            lifetime_min: 1.0,
            lifetime_max: 1.0,
            radius_min: 5.0,
            radius_max: 5.0,
            color1: [255, 255, 255, 255],
            color2: [255, 255, 255, 255],
            alpha_min: 1.0,
            alpha_max: 1.0,
            rotation_initial: 0.0,
            rotation_offset_min: 0.0,
            rotation_offset_max: 0.0,
            sequence_min: 0,
            sequence_max: 0,
            spawn_distance_min: 0.0,
            spawn_distance_max: 0.0,
            spawn_distance_bias: [1.0, 1.0, 1.0],
            spawn_box_min: [0.0; 3],
            spawn_box_max: [0.0; 3],
            speed_min: 0.0,
            speed_max: 0.0,
            velocity_min: [0.0; 3],
            velocity_max: [0.0; 3],
            gravity: [0.0; 3],
            drag: 0.0,
            start_alpha: 1.0,
            end_alpha: 1.0,
            end_fade_in_time: 0.0,
            start_fade_out_time: 1.0,
            radius_start_scale: 1.0,
            radius_end_scale: 1.0,
            spin_rate_degrees: 0.0,
            animation_rate: 1.0,
            animation_fit_lifetime: false,
            is_trail: false,
            trail_length_fade_in: 0.0,
            trail_min_length: 0.0,
            trail_max_length: 0.0,
            children: Vec::new(),
        }
    }
}

#[derive(Clone)]
pub(crate) enum AttrVal {
    Elem(i32),
    ElemArray(Vec<i32>),
    Int(i32),
    Float(f32),
    Bool(bool),
    Str(String),
    Color([u8; 4]),
    Vec3([f32; 3]),
    Ignored,
}

#[derive(Clone)]
pub(crate) struct RawElem {
    pub type_name: String,
    pub name: String,
    pub attrs: BTreeMap<String, AttrVal>,
}

/// Decode all `DmeParticleSystemDefinition` elements and their operator/child graphs from a
/// Valve binary DMX `.pcf` buffer (v2–v5). Never panics on malformed or truncated inputs.
pub fn parse_pcf_systems(bytes: &[u8]) -> Vec<PcfSystemDef> {
    let Some((ver, mut pos)) = parse_pcf_header(bytes) else {
        return Vec::new();
    };
    let Some(str_count) = read_idx(bytes, &mut pos, ver) else {
        return Vec::new();
    };
    if str_count > MAX_STRINGS || str_count > bytes.len().saturating_sub(pos) {
        return Vec::new();
    }
    let mut strings = Vec::with_capacity(str_count.min(4096));
    for _ in 0..str_count {
        let Some(s) = read_cstr(bytes, &mut pos) else {
            return Vec::new();
        };
        strings.push(s);
    }
    let Some(mut elems) = read_element_dir(bytes, &mut pos, ver, &strings) else {
        return Vec::new();
    };
    read_element_attrs(bytes, &mut pos, ver, &strings, &mut elems);
    elems
        .iter()
        .filter(|e| e.type_name == "DmeParticleSystemDefinition" && !e.name.is_empty())
        .map(|e| build_system_def(e, &elems))
        .collect()
}

fn read_element_dir(
    bytes: &[u8],
    pos: &mut usize,
    ver: u32,
    strings: &[String],
) -> Option<Vec<RawElem>> {
    let elem_count = read_u32(bytes, pos)? as usize;
    if elem_count > MAX_ELEMENTS || elem_count.saturating_mul(18) > bytes.len().saturating_sub(*pos)
    {
        return None;
    }
    let mut elems = Vec::with_capacity(elem_count.min(1024));
    for _ in 0..elem_count {
        let type_idx = read_idx(bytes, pos, ver)?;
        let name = if ver <= 3 {
            read_cstr(bytes, pos)?
        } else {
            let ni = read_u32(bytes, pos)? as usize;
            strings.get(ni).cloned().unwrap_or_default()
        };
        if pos.checked_add(16).is_none_or(|e| e > bytes.len()) {
            return None;
        }
        *pos += 16;
        let type_name = strings.get(type_idx).cloned().unwrap_or_default();
        elems.push(RawElem {
            type_name,
            name,
            attrs: BTreeMap::new(),
        });
    }
    Some(elems)
}

fn read_element_attrs(
    bytes: &[u8],
    pos: &mut usize,
    ver: u32,
    strings: &[String],
    elems: &mut [RawElem],
) {
    'attrs: for elem in elems {
        let Some(attr_count) = read_u32(bytes, pos).map(|c| c as usize) else {
            break;
        };
        if attr_count > MAX_ATTRS {
            break;
        }
        let keep_elem = matches!(
            elem.type_name.as_str(),
            "DmeParticleSystemDefinition" | "DmeParticleOperator" | "DmeParticleChild"
        );
        for _ in 0..attr_count {
            let Some(name_idx) = read_idx(bytes, pos, ver) else {
                break 'attrs;
            };
            let Some(&type_byte) = bytes.get(*pos) else {
                break 'attrs;
            };
            *pos += 1;
            let Some(attr_name) = strings.get(name_idx) else {
                break 'attrs;
            };
            let keep_attr = keep_elem && is_relevant_attr(&elem.type_name, attr_name);
            let Some(val) = read_attr_value(bytes, pos, ver, strings, type_byte, keep_attr) else {
                break 'attrs;
            };
            if keep_attr && !matches!(val, AttrVal::Ignored) {
                elem.attrs.insert(attr_name.to_ascii_lowercase(), val);
            }
        }
    }
}

fn build_system_def(elem: &RawElem, all: &[RawElem]) -> PcfSystemDef {
    let mut def = PcfSystemDef {
        name: elem.name.clone(),
        ..PcfSystemDef::default()
    };
    if let Some(m) = get_str(&elem.attrs, "material") {
        def.material = normalize_particle_material(m);
    }
    if let Some(c) = get_color(&elem.attrs, "color") {
        def.color = c;
        def.color1 = c;
        def.color2 = c;
        def.alpha_min = c[3] as f32 / 255.0;
        def.alpha_max = c[3] as f32 / 255.0;
    }
    if let Some(r) = get_f32(&elem.attrs, "radius") {
        def.radius = r.max(0.0);
        def.radius_min = def.radius;
        def.radius_max = def.radius;
    }
    if let Some(mp) = get_i32(&elem.attrs, "max_particles") {
        def.max_particles = (mp.max(1) as u32).min(MAX_PARTICLES_CLAMP);
    }
    if let Some(ip) = get_i32(&elem.attrs, "initial_particles") {
        def.initial_particles = (ip.max(0) as u32).min(MAX_PARTICLES_CLAMP);
    }
    for op in child_elems(&elem.attrs, "emitters", all) {
        apply_emitter(op, &mut def);
    }
    for op in child_elems(&elem.attrs, "initializers", all) {
        apply_initializer(op, &mut def);
    }
    for op in child_elems(&elem.attrs, "operators", all) {
        apply_operator(op, &mut def);
    }
    for op in child_elems(&elem.attrs, "renderers", all) {
        apply_renderer(op, &mut def);
    }
    for ch in child_elems(&elem.attrs, "children", all) {
        if let Some(AttrVal::Elem(idx)) = ch.attrs.get("child")
            && let Ok(i) = usize::try_from(*idx)
            && let Some(target) = all.get(i)
            && target.type_name == "DmeParticleSystemDefinition"
            && !target.name.is_empty()
        {
            def.children.push(PcfChildRef {
                name: target.name.clone(),
                delay: get_f32(&ch.attrs, "delay").unwrap_or(0.0).max(0.0),
            });
        }
    }
    def
}

fn read_idx(bytes: &[u8], pos: &mut usize, ver: u32) -> Option<usize> {
    if ver <= 3 {
        read_u16(bytes, pos).map(|v| v as usize)
    } else {
        read_u32(bytes, pos).map(|v| v as usize)
    }
}

fn read_attr_value(
    bytes: &[u8],
    pos: &mut usize,
    ver: u32,
    strings: &[String],
    tb: u8,
    keep: bool,
) -> Option<AttrVal> {
    if tb == 0 || tb > 28 {
        return None;
    }
    if tb >= 15 {
        let base = tb - 14;
        let count = read_u32(bytes, pos)? as usize;
        if count > MAX_ARRAY {
            return None;
        }
        let mut elems = (keep && base == 1).then(|| Vec::with_capacity(count.min(64)));
        for _ in 0..count {
            let v = read_scalar(bytes, pos, ver, strings, base, elems.is_some())?;
            if let (Some(list), AttrVal::Elem(idx)) = (&mut elems, v) {
                list.push(idx);
            }
        }
        return Some(elems.map_or(AttrVal::Ignored, AttrVal::ElemArray));
    }
    read_scalar(bytes, pos, ver, strings, tb, keep)
}

fn read_scalar(
    bytes: &[u8],
    pos: &mut usize,
    ver: u32,
    strings: &[String],
    bt: u8,
    keep: bool,
) -> Option<AttrVal> {
    match bt {
        1 => read_u32(bytes, pos).map(|v| {
            if keep {
                AttrVal::Elem(v as i32)
            } else {
                AttrVal::Ignored
            }
        }),
        2 => read_u32(bytes, pos).map(|v| {
            if keep {
                AttrVal::Int(v as i32)
            } else {
                AttrVal::Ignored
            }
        }),
        3 => read_u32(bytes, pos).map(|v| {
            if keep {
                AttrVal::Float(f32::from_bits(v))
            } else {
                AttrVal::Ignored
            }
        }),
        4 => {
            let b = *bytes.get(*pos)?;
            *pos += 1;
            Some(if keep {
                AttrVal::Bool(b != 0)
            } else {
                AttrVal::Ignored
            })
        }
        5 if ver <= 3 => {
            let slice = bytes.get(*pos..)?;
            let nul = slice.iter().position(|&b| b == 0)?;
            let val = if keep {
                AttrVal::Str(String::from_utf8_lossy(&slice[..nul]).into_owned())
            } else {
                AttrVal::Ignored
            };
            *pos += nul + 1;
            Some(val)
        }
        5 => {
            let si = read_u32(bytes, pos)? as usize;
            Some(if keep {
                strings
                    .get(si)
                    .cloned()
                    .map_or(AttrVal::Ignored, AttrVal::Str)
            } else {
                AttrVal::Ignored
            })
        }
        6 => {
            let len = read_u32(bytes, pos)? as usize;
            skip_bytes(bytes, pos, len)
        }
        7 => skip_bytes(bytes, pos, 4),
        8 => {
            let end = pos.checked_add(4)?;
            let s = bytes.get(*pos..end)?;
            *pos = end;
            Some(if keep {
                AttrVal::Color([s[0], s[1], s[2], s[3]])
            } else {
                AttrVal::Ignored
            })
        }
        9 => skip_bytes(bytes, pos, 8),
        10 | 12 => {
            let (x, y, z) = (
                read_u32(bytes, pos)?,
                read_u32(bytes, pos)?,
                read_u32(bytes, pos)?,
            );
            Some(if keep {
                AttrVal::Vec3([f32::from_bits(x), f32::from_bits(y), f32::from_bits(z)])
            } else {
                AttrVal::Ignored
            })
        }
        11 | 13 => skip_bytes(bytes, pos, 16),
        14 => skip_bytes(bytes, pos, 64),
        _ => None,
    }
}

fn skip_bytes(bytes: &[u8], pos: &mut usize, n: usize) -> Option<AttrVal> {
    let end = pos.checked_add(n)?;
    (end <= bytes.len()).then(|| {
        *pos = end;
        AttrVal::Ignored
    })
}

fn child_elems<'a>(
    attrs: &'a BTreeMap<String, AttrVal>,
    key: &str,
    all: &'a [RawElem],
) -> Vec<&'a RawElem> {
    let Some(AttrVal::ElemArray(indices)) = attrs.get(key) else {
        return Vec::new();
    };
    indices
        .iter()
        .filter_map(|&idx| usize::try_from(idx).ok().and_then(|i| all.get(i)))
        .collect()
}

fn normalize_particle_material(raw: &str) -> String {
    let mut s = raw
        .trim()
        .replace('\\', "/")
        .trim_matches('/')
        .to_ascii_lowercase();
    if let Some(rest) = s.strip_prefix("materials/") {
        s = rest.to_owned();
    }
    if let Some(rest) = s.strip_suffix(".vmt") {
        s = rest.to_owned();
    }
    s
}

pub(crate) fn get_str<'a>(a: &'a BTreeMap<String, AttrVal>, k: &str) -> Option<&'a str> {
    match a.get(k) {
        Some(AttrVal::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

pub(crate) fn get_i32(a: &BTreeMap<String, AttrVal>, k: &str) -> Option<i32> {
    match a.get(k) {
        Some(AttrVal::Int(v)) => Some(*v),
        Some(AttrVal::Float(v)) if v.is_finite() => Some(*v as i32),
        _ => None,
    }
}

pub(crate) fn get_f32(a: &BTreeMap<String, AttrVal>, k: &str) -> Option<f32> {
    match a.get(k) {
        Some(AttrVal::Float(v)) if v.is_finite() => Some(*v),
        Some(AttrVal::Int(v)) => Some(*v as f32),
        _ => None,
    }
}

pub(crate) fn get_color(a: &BTreeMap<String, AttrVal>, k: &str) -> Option<[u8; 4]> {
    match a.get(k) {
        Some(AttrVal::Color(c)) => Some(*c),
        _ => None,
    }
}

pub(crate) fn get_vec3(a: &BTreeMap<String, AttrVal>, k: &str) -> Option<[f32; 3]> {
    match a.get(k) {
        Some(AttrVal::Vec3(v)) if v.iter().all(|c| c.is_finite()) => Some(*v),
        _ => None,
    }
}
