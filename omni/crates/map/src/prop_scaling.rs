//! Pure-domain True-Scale `0.05`-grid quantization, SHA-256 cache keys, and `studiohdr_t.name[64]`
//! safe naming for custom `.mprefab`, stock VPK props, and Propper++ brush-to-prop conversions.
//!
//! Zero filesystem access, zero `unsafe`, zero raw stdlib float trig.

use serde::{Deserialize, Serialize};

use crate::model::Entity;
use crate::mprefab::{MAX_STUDIOHDR_MODELNAME_LEN, validate_mprefab_asset_id};
use crate::sha256::sha256_hex;

pub const PROP_SCALE_MIN: f64 = 0.25;
pub const PROP_SCALE_MAX: f64 = 4.00;
pub const PROP_SCALE_STEP: f64 = 0.05;
pub const PROP_SCALE_DEFAULT: f64 = 1.0;
pub const PROP_SCALE_EPS: f64 = 1e-6;
pub const PROP_BAKE_RECIPE_VERSION: u32 = 1;

pub const SCALED_MODEL_NAMESPACE: &str = "mapire_scaled";
pub const SCALED_MODEL_ROOT_POSIX: &str = "models/mapire_scaled";
pub const PROPPER_MODEL_NAMESPACE: &str = "omni_propper";
pub const PROPPER_MODEL_ROOT_POSIX: &str = "models/omni_propper";

/// Maximum derived Propper++ `asset_id` length guaranteeing `models/omni_propper/<id>/<id>.mdl`
/// stays well within `studiohdr_t.name[64]` (`19 + 1 + 18 + 1 + 18 + 4 = 61 <= 63` ASCII bytes).
pub const MAX_PROPPER_ASSET_ID_LEN: usize = 18;

pub const PROPPER_ID_KEY: &str = "_omni_propper_id";
pub const PROPPER_BRUSH_COUNT_KEY: &str = "_omni_propper_brushes";
pub const PROPPER_SHA256_KEY: &str = "_omni_propper_sha256";
pub const SCALE_SOURCE_MODEL_KEY: &str = "_omni_scale_source_model";
pub const SCALE_FACTOR_KEY: &str = "_omni_scale_factor";
pub const SCALE_CACHE_KEY_PROP: &str = "_omni_scale_cache_key";

const STOCK_PREFIX: &str = "sp_";
const SHORT_HASH_LEN: usize = 10;
const PROPPER_HASH_LEN: usize = 6;
const MIN_HEX_LEN: usize = 16;
const MAX_HEX_LEN: usize = 128;

/// Origin category for a baked uniform-scale `prop_static` variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleBakeOriginKind {
    CustomMprefab,
    StockVpkProp,
}

/// Returns `true` when `scale` is finite and equals `1.0` within [`PROP_SCALE_EPS`]
/// (zero-overhead identity fast-path requiring no `.mdl`/`.phy` rebake).
pub fn is_identity_prop_scale(scale: f64) -> bool {
    scale.is_finite() && (scale - PROP_SCALE_DEFAULT).abs() < PROP_SCALE_EPS
}

/// Clamps `scale` to `[0.25, 4.00]` and snaps deterministically to the `0.05` grid.
pub fn quantize_prop_scale(scale: f64) -> Result<f64, String> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!(
            "Prop scale must be finite and positive, got {scale}"
        ));
    }
    let clamped = scale.clamp(PROP_SCALE_MIN, PROP_SCALE_MAX);
    let snapped_raw =
        ((clamped / PROP_SCALE_STEP).round() * PROP_SCALE_STEP * 10_000.0).round() / 10_000.0;
    let snapped = snapped_raw.clamp(PROP_SCALE_MIN, PROP_SCALE_MAX);
    if (snapped - PROP_SCALE_DEFAULT).abs() < PROP_SCALE_EPS {
        Ok(PROP_SCALE_DEFAULT)
    } else {
        Ok((snapped * 100.0).round() / 100.0)
    }
}

/// Validates that `scale` is finite, inside `[0.25, 4.00]`, and optionally strictly on the
/// `0.05` quantization grid.
pub fn validate_prop_scale(scale: f64, strict_grid: bool) -> Result<f64, String> {
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!(
            "Prop scale must be finite and positive, got {scale}"
        ));
    }
    if !(PROP_SCALE_MIN - PROP_SCALE_EPS..=PROP_SCALE_MAX + PROP_SCALE_EPS).contains(&scale) {
        return Err(format!(
            "Prop scale {scale} out of allowed range [{PROP_SCALE_MIN:.2}, {PROP_SCALE_MAX:.2}]"
        ));
    }
    let quantized = quantize_prop_scale(scale)?;
    if strict_grid && (scale - quantized).abs() > 1e-4 {
        return Err(format!(
            "Prop scale {scale} is off the {PROP_SCALE_STEP:.2} quantization grid (nearest: {quantized:.2})"
        ));
    }
    Ok(quantized)
}

/// Returns a compact lowercase model tag for a quantized scale (e.g. `1.35 -> "s135"`).
pub fn scale_tag_for_model(scale: f64) -> Result<String, String> {
    let q = quantize_prop_scale(scale)?;
    let hundredths = (q * 100.0).round() as u32;
    Ok(format!("s{hundredths:03}"))
}

/// Computes the deterministic lowercase SHA-256 cache key for a baked scaled prop variant.
///
/// Uses the exact payload contract matching legacy `core/mprefab_scaling.py` and
/// `core/stock_prop_scaling.py`.
pub fn compute_scaled_prop_cache_key(
    kind: ScaleBakeOriginKind,
    source_sha256: &str,
    scale: f64,
    recipe_version: u32,
) -> Result<String, String> {
    let digest_in = validate_hex_digest(source_sha256, "source_sha256")?;
    let q = validate_prop_scale(scale, false)?;
    if recipe_version < 1 {
        return Err(format!("recipe_version must be >= 1, got {recipe_version}"));
    }
    let ns = match kind {
        ScaleBakeOriginKind::CustomMprefab => "mprefab_scale",
        ScaleBakeOriginKind::StockVpkProp => "stock_prop_scale",
    };
    let payload = format!("mapire:{ns}:v{recipe_version}|{digest_in}|{q:.2}");
    Ok(sha256_hex(payload.as_bytes()))
}

/// Returns a collision-resistant lowercase variant ID such that
/// `models/mapire_scaled/<vid>.mdl` fits strictly inside `studiohdr_t.name[64]` (`<= 63` bytes).
pub fn scaled_prop_variant_id(
    kind: ScaleBakeOriginKind,
    stem_or_asset_id: &str,
    scale: f64,
    cache_key: &str,
) -> Result<String, String> {
    let key_hex = validate_hex_digest(cache_key, "cache_key")?;
    let q = validate_prop_scale(scale, false)?;
    let tag = scale_tag_for_model(q)?;
    let short_hash = &key_hex[..SHORT_HASH_LEN];

    let (prefix, fallback_stem, short_fallback) = match kind {
        ScaleBakeOriginKind::CustomMprefab => ("", "mprefab", "mp"),
        ScaleBakeOriginKind::StockVpkProp => (STOCK_PREFIX, "prop", "p"),
    };
    let raw_stem = if kind == ScaleBakeOriginKind::StockVpkProp {
        extract_stem(stem_or_asset_id, &[".mdl"])
    } else {
        stem_or_asset_id.trim()
    };
    let clean_stem = sanitize_ascii_token(raw_stem, fallback_stem);

    // Full path: "models/mapire_scaled/" + prefix + short_stem + "_" + tag + "_" + short_hash + ".mdl" <= 63
    let fixed_len =
        SCALED_MODEL_ROOT_POSIX.len() + 1 + prefix.len() + 1 + tag.len() + 1 + short_hash.len() + 4;
    if fixed_len >= MAX_STUDIOHDR_MODELNAME_LEN {
        return Err(format!(
            "Scaled model path fixed overhead ({fixed_len} bytes) exceeds studiohdr_t.name[64] limit"
        ));
    }
    let max_stem = (MAX_STUDIOHDR_MODELNAME_LEN - fixed_len).min(match kind {
        ScaleBakeOriginKind::CustomMprefab => 22,
        ScaleBakeOriginKind::StockVpkProp => 19,
    });
    let cap = max_stem.min(clean_stem.len());
    let short_stem = clean_stem[..cap].trim_end_matches('_');
    let head = if short_stem.is_empty() {
        short_fallback
    } else {
        short_stem
    };

    let vid = format!("{prefix}{head}_{tag}_{short_hash}");
    let full = format!("{SCALED_MODEL_ROOT_POSIX}/{vid}.mdl");
    if !full.is_ascii() || full.len() > MAX_STUDIOHDR_MODELNAME_LEN {
        return Err(format!(
            "Scaled model path '{full}' is {} bytes, exceeding studiohdr_t.name[64] limit ({MAX_STUDIOHDR_MODELNAME_LEN} bytes)",
            full.len()
        ));
    }
    Ok(vid)
}

/// Returns the Source `$modelname` relative to `models/` (`mapire_scaled/<vid>.mdl`, `<= 63` bytes).
pub fn scaled_prop_qc_modelname(
    kind: ScaleBakeOriginKind,
    stem_or_asset_id: &str,
    scale: f64,
    cache_key: &str,
) -> Result<String, String> {
    let vid = scaled_prop_variant_id(kind, stem_or_asset_id, scale, cache_key)?;
    let qc = format!("{SCALED_MODEL_NAMESPACE}/{vid}.mdl");
    if !qc.is_ascii() || qc.len() > MAX_STUDIOHDR_MODELNAME_LEN {
        return Err(format!(
            "Scaled $modelname '{qc}' exceeds {MAX_STUDIOHDR_MODELNAME_LEN}-byte limit"
        ));
    }
    Ok(qc)
}

/// Returns the full lowercase POSIX model path `models/mapire_scaled/<vid>.mdl` (`<= 63` bytes).
pub fn scaled_prop_model_path(
    kind: ScaleBakeOriginKind,
    stem_or_asset_id: &str,
    scale: f64,
    cache_key: &str,
) -> Result<String, String> {
    let qc = scaled_prop_qc_modelname(kind, stem_or_asset_id, scale, cache_key)?;
    let full = format!("models/{qc}");
    if !full.is_ascii() || full.len() > MAX_STUDIOHDR_MODELNAME_LEN {
        return Err(format!(
            "Scaled model path '{full}' exceeds {MAX_STUDIOHDR_MODELNAME_LEN}-byte limit"
        ));
    }
    Ok(full)
}

/// Derives a deterministic, collision-resistant Propper++ `asset_id` matching `^[a-z0-9_]+$`
/// and capped to `<= 18` chars so `models/omni_propper/<id>/<id>.mdl` fits in `<= 61 <= 63` bytes.
pub fn derive_propper_asset_id(raw_name: &str, blocks_fingerprint: &str) -> String {
    let stem = extract_stem(raw_name, &[".mdl", ".vmf"]);
    let mut normalized = sanitize_ascii_token(stem, "prop");
    if normalized.as_bytes()[0].is_ascii_digit() {
        normalized.insert_str(0, "p_");
    }
    let digest = &sha256_hex(format!("{normalized}|{}", blocks_fingerprint.trim()).as_bytes())
        [..PROPPER_HASH_LEN];
    let prefix_cap = MAX_PROPPER_ASSET_ID_LEN - 1 - PROPPER_HASH_LEN;
    let take = prefix_cap.min(normalized.len());
    let head = normalized[..take].trim_end_matches('_');
    let safe_head = if head.is_empty() { "prop" } else { head };
    format!("{safe_head}_{digest}")
}

/// Returns the Propper++ `$modelname` relative to `models/` (`omni_propper/<id>/<id>.mdl`),
/// validating `prop_id` and guaranteeing the full `models/...` path is `<= 63` ASCII bytes.
pub fn propper_qc_modelname(prop_id: &str) -> Result<String, String> {
    let clean_id = validate_mprefab_asset_id(prop_id)?;
    let full = format!("{PROPPER_MODEL_ROOT_POSIX}/{clean_id}/{clean_id}.mdl");
    if !full.is_ascii() || full.len() > MAX_STUDIOHDR_MODELNAME_LEN {
        return Err(format!(
            "Propper model path '{full}' is {} bytes, exceeding studiohdr_t.name[64] limit ({MAX_STUDIOHDR_MODELNAME_LEN} bytes)",
            full.len()
        ));
    }
    Ok(format!(
        "{PROPPER_MODEL_NAMESPACE}/{clean_id}/{clean_id}.mdl"
    ))
}

/// Returns the full lowercase POSIX Propper++ model path `models/omni_propper/<id>/<id>.mdl`
/// (`<= 63` ASCII bytes).
pub fn propper_model_path(prop_id: &str) -> Result<String, String> {
    let qc = propper_qc_modelname(prop_id)?;
    Ok(format!("models/{qc}"))
}

/// Reads `modelscale` or `uniformscale` from a `prop_static` entity and returns `Some(scale)`
/// when finite and not equal to `1.0` within [`PROP_SCALE_EPS`].
pub fn parse_entity_pending_scale(ent: &Entity) -> Option<f64> {
    if !ent.classname.trim().eq_ignore_ascii_case("prop_static") {
        return None;
    }
    for key in ["modelscale", "uniformscale"] {
        let Some(raw) = prop_ci(ent, key) else {
            continue;
        };
        let Ok(val) = raw.parse::<f64>() else {
            continue;
        };
        if val.is_finite() && !is_identity_prop_scale(val) {
            return Some(val);
        }
    }
    None
}

fn validate_hex_digest(raw: &str, label: &str) -> Result<String, String> {
    let low = raw.trim().to_ascii_lowercase();
    if low.len() < MIN_HEX_LEN
        || low.len() > MAX_HEX_LEN
        || !low.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(format!(
            "Invalid {label} '{raw}': expected {MIN_HEX_LEN}..={MAX_HEX_LEN} hex characters"
        ));
    }
    Ok(low)
}

fn extract_stem<'a>(raw: &'a str, exts: &[&str]) -> &'a str {
    let trimmed = raw.trim();
    let base = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    for ext in exts {
        if base.len() > ext.len() && base[base.len() - ext.len()..].eq_ignore_ascii_case(ext) {
            return &base[..base.len() - ext.len()];
        }
    }
    base
}

fn sanitize_ascii_token(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_underscore = false;
    for ch in raw.chars() {
        let low = ch.to_ascii_lowercase();
        if low.is_ascii_lowercase() || low.is_ascii_digit() {
            out.push(low);
            prev_underscore = false;
        } else if !prev_underscore && !out.is_empty() {
            out.push('_');
            prev_underscore = true;
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn prop_ci<'a>(ent: &'a Entity, key: &str) -> Option<&'a str> {
    ent.properties
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(key))
        .map(|(_, v)| v.trim())
        .filter(|v| !v.is_empty())
}
