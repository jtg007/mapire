//! `WorldVertexTransition` blend-mask & UV transform helpers extracted from `vmt_parse.rs`.

use crate::vmt_parse::VmtRenderHints;

pub(crate) const IDENTITY_TEX_TRANSFORM: [f32; 4] = [1.0, 1.0, 0.0, 0.0];
const MAX_TRANSFORM_MAG: f32 = 1024.0;
const MIN_SCALE_EPS: f32 = 1e-4;

pub(crate) fn default_tex_transform() -> [f32; 4] {
    IDENTITY_TEX_TRANSFORM
}

#[derive(Default)]
pub(crate) struct VmtBlendOverrides {
    pub is_world_vertex_transition: Option<bool>,
    pub blendmodulatetexture: Option<String>,
    pub basetexture_transform: Option<[f32; 4]>,
    pub basetexture2_transform: Option<[f32; 4]>,
    pub blend_mask_transform: Option<[f32; 4]>,
    pub seamless_scale: Option<f32>,
}

impl VmtBlendOverrides {
    pub(crate) fn apply_kv(&mut self, key: &str, val: &str) -> bool {
        if key.eq_ignore_ascii_case("$blendmodulatetexture") {
            let norm = normalize_texture_ref(val);
            if !norm.is_empty() {
                self.blendmodulatetexture = Some(norm);
            }
            true
        } else if key.eq_ignore_ascii_case("$basetexturetransform") {
            if !val.trim().is_empty() {
                self.basetexture_transform = Some(parse_vmt_texture_transform(val));
            }
            true
        } else if key.eq_ignore_ascii_case("$basetexturetransform2")
            || key.eq_ignore_ascii_case("$basetexture2transform")
        {
            if !val.trim().is_empty() {
                self.basetexture2_transform = Some(parse_vmt_texture_transform(val));
            }
            true
        } else if key.eq_ignore_ascii_case("$blendmasktransform")
            || key.eq_ignore_ascii_case("$blendmodulatetexturetransform")
        {
            if !val.trim().is_empty() {
                self.blend_mask_transform = Some(parse_vmt_texture_transform(val));
            }
            true
        } else if key.eq_ignore_ascii_case("$seamless_scale") {
            self.seamless_scale = val
                .trim()
                .parse::<f32>()
                .ok()
                .filter(|s| s.is_finite() && *s > 0.0 && *s <= 1.0);
            true
        } else {
            false
        }
    }

    pub(crate) fn merge_into(self, base: &mut VmtRenderHints) {
        if let Some(mask) = self.blendmodulatetexture {
            base.blendmodulatetexture = Some(mask);
        }
        if let Some(t) = self.basetexture_transform {
            base.basetexture_transform = t;
        }
        if let Some(t2) = self.basetexture2_transform {
            base.basetexture2_transform = t2;
        }
        if let Some(tm) = self.blend_mask_transform {
            base.blend_mask_transform = tm;
        }
        if self.seamless_scale.is_some() {
            base.seamless_scale = self.seamless_scale;
        }
        base.is_world_vertex_transition = base.is_world_vertex_transition
            || self.is_world_vertex_transition.unwrap_or(false)
            || (base.basetexture.is_some() && base.basetexture2.is_some());
    }
}

pub(crate) fn normalize_texture_ref(raw: &str) -> String {
    let mut s = raw
        .trim()
        .replace('\\', "/")
        .trim_matches('/')
        .to_ascii_lowercase();
    if let Some(stripped) = s.strip_prefix("materials/") {
        s = stripped.to_owned();
    }
    if let Some(stripped) = s.strip_suffix(".vtf") {
        s = stripped.to_owned();
    }
    s
}

/// Parse a Valve VMT transform string (`"center .5 .5 scale 2 2 rotate 0 translate 0.25 0"`)
/// into `[scale_u, scale_v, offset_u, offset_v]` with finite clamping and identity fallback.
pub(crate) fn parse_vmt_texture_transform(raw: &str) -> [f32; 4] {
    let tokens: Vec<&str> = raw.trim().trim_matches('"').split_whitespace().collect();
    let mut out = IDENTITY_TEX_TRANSFORM;
    let mut i = 0usize;
    while i < tokens.len() {
        let tok = tokens[i];
        if tok.eq_ignore_ascii_case("scale") && i + 2 < tokens.len() {
            if let Some(su) = parse_scale(tokens[i + 1]) {
                out[0] = su;
            }
            if let Some(sv) = parse_scale(tokens[i + 2]) {
                out[1] = sv;
            }
            i += 3;
        } else if tok.eq_ignore_ascii_case("translate") && i + 2 < tokens.len() {
            if let Some(tu) = parse_offset(tokens[i + 1]) {
                out[2] = tu;
            }
            if let Some(tv) = parse_offset(tokens[i + 2]) {
                out[3] = tv;
            }
            i += 3;
        } else if tok.eq_ignore_ascii_case("center") && i + 2 < tokens.len() {
            i += 3;
        } else if tok.eq_ignore_ascii_case("rotate") && i + 1 < tokens.len() {
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

fn parse_scale(tok: &str) -> Option<f32> {
    tok.parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && v.abs() >= MIN_SCALE_EPS)
        .map(|v| v.clamp(-MAX_TRANSFORM_MAG, MAX_TRANSFORM_MAG))
}

fn parse_offset(tok: &str) -> Option<f32> {
    tok.parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
        .map(|v| v.clamp(-MAX_TRANSFORM_MAG, MAX_TRANSFORM_MAG))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_vmt_transforms_with_clamping_and_safe_fallback() {
        assert_eq!(
            parse_vmt_texture_transform("center .5 .5 scale 2 2 rotate 0 translate 0.25 0"),
            [2.0, 2.0, 0.25, 0.0]
        );
        assert_eq!(
            parse_vmt_texture_transform("scale -1.5 0.5 translate -.25 3.0"),
            [-1.5, 0.5, -0.25, 3.0]
        );
        assert_eq!(
            parse_vmt_texture_transform("scale 0 NaN translate inf -9999"),
            [1.0, 1.0, 0.0, -MAX_TRANSFORM_MAG]
        );
        assert_eq!(parse_vmt_texture_transform(""), IDENTITY_TEX_TRANSFORM);
    }
}
