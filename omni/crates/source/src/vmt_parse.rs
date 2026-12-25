//! Pure-Rust Valve VMT KeyValues parser (brace-depth aware, skipping `Proxies` & DX sub-blocks,
//! supporting unquoted `[r g b]`/`{r g b}` colors, trailing backslashes, and `Patch` overrides).

use serde::{Deserialize, Serialize};

use crate::vmt_blend::{
    IDENTITY_TEX_TRANSFORM, VmtBlendOverrides, default_tex_transform, normalize_texture_ref,
    parse_vmt_texture_transform,
};

fn default_overbright() -> f32 {
    1.0
}

/// Parsed render flags & tint hints extracted from a Source `.vmt` shader file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VmtRenderHints {
    pub basetexture: Option<String>,
    pub basetexture2: Option<String>,
    #[serde(default)]
    pub is_world_vertex_transition: bool,
    #[serde(default)]
    pub blendmodulatetexture: Option<String>,
    #[serde(default = "default_tex_transform")]
    pub basetexture_transform: [f32; 4],
    #[serde(default = "default_tex_transform")]
    pub basetexture2_transform: [f32; 4],
    #[serde(default = "default_tex_transform")]
    pub blend_mask_transform: [f32; 4],
    /// `$seamless_scale`: the texture is projected from three sides, repeats per HU.
    #[serde(default)]
    pub seamless_scale: Option<f32>,
    pub alpha_test: bool,
    pub translucent: bool,
    #[serde(default)]
    pub additive: bool,
    #[serde(default = "default_overbright")]
    pub overbright: f32,
    pub no_cull: bool,
    pub unlit: bool,
    pub tint_rgb: [f32; 3],
}

impl Default for VmtRenderHints {
    fn default() -> Self {
        Self {
            basetexture: None,
            basetexture2: None,
            is_world_vertex_transition: false,
            blendmodulatetexture: None,
            basetexture_transform: IDENTITY_TEX_TRANSFORM,
            basetexture2_transform: IDENTITY_TEX_TRANSFORM,
            blend_mask_transform: IDENTITY_TEX_TRANSFORM,
            seamless_scale: None,
            alpha_test: false,
            translucent: false,
            additive: false,
            overbright: 1.0,
            no_cull: false,
            unlit: false,
            tint_rgb: [1.0, 1.0, 1.0],
        }
    }
}

#[derive(Default)]
pub(crate) struct VmtPatchOverrides {
    pub basetexture: Option<String>,
    pub basetexture2: Option<String>,
    pub blend: VmtBlendOverrides,
    pub include: Option<String>,
    pub alpha_test: Option<bool>,
    pub translucent: Option<bool>,
    pub additive: Option<bool>,
    pub addself: Option<f32>,
    pub overbright: Option<f32>,
    pub vertex_alpha: Option<bool>,
    pub no_cull: Option<bool>,
    pub unlit: Option<bool>,
    pub tint_rgb: Option<[f32; 3]>,
}

impl VmtPatchOverrides {
    pub(crate) fn into_hints(self) -> VmtRenderHints {
        let alpha_test = self.alpha_test.unwrap_or(false);
        let additive = self.additive.unwrap_or(false) || self.addself.is_some_and(|v| v > 0.0);
        let translucent =
            self.translucent.unwrap_or(false) || additive || self.vertex_alpha.unwrap_or(false);
        let mut hints = VmtRenderHints {
            basetexture: self.basetexture,
            basetexture2: self.basetexture2,
            is_world_vertex_transition: false,
            blendmodulatetexture: None,
            basetexture_transform: IDENTITY_TEX_TRANSFORM,
            basetexture2_transform: IDENTITY_TEX_TRANSFORM,
            blend_mask_transform: IDENTITY_TEX_TRANSFORM,
            seamless_scale: None,
            alpha_test,
            translucent,
            additive,
            overbright: self.overbright.unwrap_or(1.0).clamp(1.0, 4.0),
            no_cull: self.no_cull.unwrap_or(false) || alpha_test || translucent,
            unlit: self.unlit.unwrap_or(false),
            tint_rgb: self.tint_rgb.unwrap_or([1.0, 1.0, 1.0]),
        };
        self.blend.merge_into(&mut hints);
        hints
    }

    pub(crate) fn apply_over(self, mut base: VmtRenderHints) -> VmtRenderHints {
        if let Some(t) = self.basetexture {
            base.basetexture = Some(t);
        }
        if let Some(t2) = self.basetexture2 {
            base.basetexture2 = Some(t2);
        }
        if let Some(a) = self.alpha_test {
            base.alpha_test = a;
        }
        if let Some(tr) = self.translucent {
            base.translucent = tr;
        }
        if let Some(add) = self.additive {
            base.additive = add;
        }
        if let Some(addself) = self.addself
            && addself > 0.0
        {
            base.additive = true;
        }
        if base.additive || self.vertex_alpha == Some(true) {
            base.translucent = true;
        }
        if let Some(ob) = self.overbright {
            base.overbright = ob.clamp(1.0, 4.0);
        }
        if let Some(nc) = self.no_cull {
            base.no_cull = nc;
        }
        if let Some(u) = self.unlit {
            base.unlit = u;
        }
        if let Some(rgb) = self.tint_rgb {
            base.tint_rgb = rgb;
        }
        if base.alpha_test || base.translucent {
            base.no_cull = true;
        }
        self.blend.merge_into(&mut base);
        base
    }
}

/// Extract `$basetexture` (or `$basetexture2` fallback) from VMT KeyValues text,
/// normalized to lowercase forward-slash texture path without `materials/` or `.vtf`.
pub fn parse_vmt_basetexture(vmt_text: &str) -> Option<String> {
    let ov = parse_vmt_overrides(vmt_text);
    ov.basetexture.or(ov.basetexture2)
}

/// Extract optional `"include"` path from a Valve `Patch` VMT material.
pub fn parse_vmt_include(vmt_text: &str) -> Option<String> {
    parse_vmt_overrides(vmt_text).include
}

/// Parse render flags (`$alphatest`, `$translucent`, `$nocull`, `$color`/`$color2`, `UnlitGeneric`)
/// and base texture refs from VMT KeyValues text (skipping `Proxies` / DX fallback sub-blocks).
pub fn parse_vmt_render_hints(vmt_text: &str) -> VmtRenderHints {
    parse_vmt_overrides(vmt_text).into_hints()
}

/// Returns `true` when a Source skybox VMT carries `$basetexturetransform` with vertical `scale >= 1.75`
/// (standard Source Engine `512×256` half-height horizon-clamped skybox side face).
pub fn parse_vmt_sky_half_height(vmt_text: &str) -> bool {
    let expanded = expand_inline_vmt_braces(vmt_text);
    for raw_line in expanded.lines() {
        let line = strip_vmt_comment(raw_line).trim();
        let Some((key, val)) = split_vmt_kv(line) else {
            continue;
        };
        if key.eq_ignore_ascii_case("$basetexturetransform")
            && parse_vmt_texture_transform(&val)[1] >= 1.75
        {
            return true;
        }
    }
    false
}

/// Extract `$hdrbasetexture` from a Source `"Sky"` VMT, normalized without `materials/` or `.vtf`.
pub(crate) fn parse_vmt_hdrbasetexture(vmt_text: &str) -> Option<String> {
    let expanded = expand_inline_vmt_braces(vmt_text);
    for raw_line in expanded.lines() {
        let line = strip_vmt_comment(raw_line).trim();
        let Some((key, val)) = split_vmt_kv(line) else {
            continue;
        };
        if key.eq_ignore_ascii_case("$hdrbasetexture") {
            let norm = normalize_texture_ref(&val);
            if !norm.is_empty() {
                return Some(norm);
            }
        }
    }
    None
}

pub(crate) fn parse_vmt_overrides(vmt_text: &str) -> VmtPatchOverrides {
    let mut ov = VmtPatchOverrides::default();
    let mut shader: Option<String> = None;
    let mut depth = 0usize;
    let mut pending_subblock: Option<String> = None;
    let mut active_subblock: Option<String> = None;

    let expanded = expand_inline_vmt_braces(vmt_text);
    for raw_line in expanded.lines() {
        let line = strip_vmt_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line == "{" {
            depth += 1;
            if depth == 2 {
                active_subblock = pending_subblock.take();
            }
            continue;
        }
        if line == "}" {
            if depth == 2 {
                active_subblock = None;
            }
            depth = depth.saturating_sub(1);
            continue;
        }

        let mut body = line;
        let open_after = body.ends_with('{');
        if open_after {
            body = body.trim_end_matches('{').trim();
        }
        if body.is_empty() {
            if open_after {
                depth += 1;
                if depth == 2 {
                    active_subblock = pending_subblock.take();
                }
            }
            continue;
        }

        if depth == 0 && shader.is_none() {
            let s = unquote_vmt(body).to_ascii_lowercase();
            if s == "unlitgeneric" {
                ov.unlit = Some(true);
            } else if s == "worldvertextransition" {
                ov.blend.is_world_vertex_transition = Some(true);
            } else if s == "spritecard" {
                ov.unlit = Some(true);
                ov.translucent = Some(true);
                ov.no_cull = Some(true);
            }
            shader = Some(s);
            if open_after {
                depth += 1;
            }
            continue;
        }

        if let Some((key, val)) = split_vmt_kv(body) {
            let allow_here = depth == 1
                || (depth == 2
                    && shader.as_deref() == Some("patch")
                    && matches!(active_subblock.as_deref(), Some("insert" | "replace")));
            if allow_here {
                apply_vmt_kv(&key, &val, &mut ov);
            }
        } else if depth == 1 {
            pending_subblock = Some(unquote_vmt(body).to_ascii_lowercase());
            if open_after {
                depth += 1;
                active_subblock = pending_subblock.take();
            }
        } else if open_after {
            depth += 1;
        }
    }
    ov
}

pub(crate) fn normalize_material_ref(raw: &str) -> String {
    let mut s = raw
        .trim()
        .replace('\\', "/")
        .trim_matches('/')
        .to_ascii_lowercase();
    if let Some(stripped) = s.strip_prefix("materials/") {
        s = stripped.to_owned();
    }
    if let Some(stripped) = s.strip_suffix(".vmt") {
        s = stripped.to_owned();
    }
    s
}

fn apply_vmt_kv(key: &str, val: &str, ov: &mut VmtPatchOverrides) {
    if ov.blend.apply_kv(key, val) {
        return;
    }
    if key.eq_ignore_ascii_case("$basetexture") {
        let norm = normalize_texture_ref(val);
        if !norm.is_empty() {
            ov.basetexture = Some(norm);
        }
    } else if key.eq_ignore_ascii_case("$basetexture2") {
        let norm = normalize_texture_ref(val);
        if !norm.is_empty() {
            ov.basetexture2 = Some(norm);
        }
    } else if key.eq_ignore_ascii_case("include") {
        let norm = normalize_material_ref(val);
        if !norm.is_empty() {
            ov.include = Some(norm);
        }
    } else if key.eq_ignore_ascii_case("$alphatest") {
        if let Some(b) = parse_vmt_bool(val) {
            ov.alpha_test = Some(b);
        }
    } else if key.eq_ignore_ascii_case("$translucent") {
        if let Some(b) = parse_vmt_bool(val) {
            ov.translucent = Some(b);
        }
    } else if key.eq_ignore_ascii_case("$additive") {
        if let Some(b) = parse_vmt_bool(val) {
            ov.additive = Some(b);
        }
    } else if key.eq_ignore_ascii_case("$addself") {
        if let Some(v) = parse_vmt_float(val) {
            ov.addself = Some(v);
        }
    } else if key.eq_ignore_ascii_case("$overbrightfactor") {
        if let Some(v) = parse_vmt_float(val) {
            ov.overbright = Some(v.clamp(1.0, 4.0));
        }
    } else if key.eq_ignore_ascii_case("$vertexalpha") {
        if let Some(b) = parse_vmt_bool(val) {
            ov.vertex_alpha = Some(b);
        }
    } else if key.eq_ignore_ascii_case("$nocull") {
        if let Some(b) = parse_vmt_bool(val) {
            ov.no_cull = Some(b);
        }
    } else if (key.eq_ignore_ascii_case("$color") || key.eq_ignore_ascii_case("$color2"))
        && let Some(rgb) = parse_vmt_color(val)
    {
        ov.tint_rgb = Some(rgb);
    }
}

fn expand_inline_vmt_braces(vmt_text: &str) -> String {
    let mut out = String::with_capacity(vmt_text.len() + 32);
    for raw_line in vmt_text.lines() {
        let stripped = strip_vmt_comment(raw_line);
        let bytes = stripped.as_bytes();
        let mut in_quotes = false;
        let mut color_brace = false;
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            if b == b'"' {
                in_quotes = !in_quotes;
                out.push('"');
            } else if !in_quotes && b == b'{' {
                let tail = stripped[i + 1..].trim_start();
                let is_numeric_rgb = tail.as_bytes().first().is_some_and(u8::is_ascii_digit)
                    && tail.find('}').is_some_and(|end| !tail[..end].contains('"'));
                if is_numeric_rgb {
                    color_brace = true;
                    out.push('{');
                } else {
                    out.push_str("\n{\n");
                }
            } else if !in_quotes && b == b'}' {
                if color_brace {
                    color_brace = false;
                    out.push('}');
                } else {
                    out.push_str("\n}\n");
                }
            } else {
                out.push(stripped[i..].chars().next().unwrap_or(' '));
                i += stripped[i..].chars().next().map_or(1, char::len_utf8);
                continue;
            }
            i += 1;
        }
        out.push('\n');
    }
    out
}

pub(crate) fn strip_vmt_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_quotes = false;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            in_quotes = !in_quotes;
        } else if !in_quotes && i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn unquote_vmt(s: &str) -> &str {
    s.trim().trim_matches('"').trim()
}

pub(crate) fn split_vmt_kv(line: &str) -> Option<(String, String)> {
    let s = line.trim();
    let (key, rest) = if let Some(after_q) = s.strip_prefix('"') {
        let end = after_q.find('"')?;
        (&after_q[..end], after_q[end + 1..].trim())
    } else {
        let sep = s.find(|c: char| c.is_whitespace())?;
        (&s[..sep], s[sep..].trim())
    };
    if key.is_empty() || rest.is_empty() || rest == "{" {
        return None;
    }
    let val = if let Some(after_q) = rest.strip_prefix('"') {
        match after_q.find('"') {
            Some(end) => &after_q[..end],
            None => after_q,
        }
    } else if rest.starts_with('[') || rest.starts_with('{') {
        let closer = if rest.starts_with('[') { ']' } else { '}' };
        match rest.find(closer) {
            Some(end) => &rest[..=end],
            None => rest,
        }
    } else {
        rest.split_whitespace().next().unwrap_or("")
    };
    Some((key.trim().to_owned(), val.trim().to_owned()))
}

fn parse_vmt_bool(raw: &str) -> Option<bool> {
    let s = raw.trim().trim_matches('"');
    if s == "1" || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("yes") {
        Some(true)
    } else if s == "0" || s.eq_ignore_ascii_case("false") || s.eq_ignore_ascii_case("no") {
        Some(false)
    } else {
        None
    }
}

fn parse_vmt_float(raw: &str) -> Option<f32> {
    raw.trim()
        .trim_matches('"')
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite())
}

fn parse_vmt_color(raw: &str) -> Option<[f32; 3]> {
    let cleaned = raw
        .trim()
        .trim_matches(|c| matches!(c, '[' | ']' | '{' | '}' | '"'));
    let mut nums = [0.0f32; 3];
    let mut count = 0usize;
    for tok in cleaned.split_whitespace() {
        if let Ok(v) = tok.parse::<f32>()
            && v.is_finite()
        {
            nums[count] = v;
            count += 1;
            if count == 3 {
                break;
            }
        }
    }
    if count < 3 {
        return None;
    }
    let scale = if nums[0].max(nums[1]).max(nums[2]) > 1.5 {
        1.0 / 255.0
    } else {
        1.0
    };
    Some([
        (nums[0] * scale).clamp(0.0, 1.0),
        (nums[1] * scale).clamp(0.0, 1.0),
        (nums[2] * scale).clamp(0.0, 1.0),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_basetexture_patch_include_unquoted_colors_and_ignores_proxies() {
        let vmt = r#"
// sample VMT with unquoted color tuple & proxy block
"LightmappedGeneric"
{
    "$basetexture" "Brick\BrickWall001a.vtf"
    $color { 255 128 64 }
    $alphatest 1
    "Proxies"
    {
        "AnimatedTexture"
        {
            "resultVar" "$basetexture"
            "animatedTextureFrameRate" "15"
        }
    }
}
"#;
        let h = parse_vmt_render_hints(vmt);
        assert_eq!(h.basetexture.as_deref(), Some("brick/brickwall001a"));
        assert!(h.alpha_test && h.no_cull);
        assert!((h.tint_rgb[0] - 1.0).abs() < 1e-3 && (h.tint_rgb[1] - 0.502).abs() < 0.01);

        let patch = r#"
"Patch"
{
    include "materials/dev/dev_measurewall01a.vmt"
    "replace"
    {
        "$alphatest" "0"
    }
}
"#;
        assert_eq!(parse_vmt_basetexture(patch), None);
        assert_eq!(
            parse_vmt_include(patch).as_deref(),
            Some("dev/dev_measurewall01a")
        );
        let merged = parse_vmt_overrides(patch).apply_over(h);
        assert!(!merged.alpha_test, "Patch replace must clear $alphatest");
    }
}
