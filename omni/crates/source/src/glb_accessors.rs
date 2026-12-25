//! Accessor readers, PBR material parser, and data-URI decoder for `glb_parse`.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::glb_parse::GlbMaterialData;
use crate::image_decode::decode_image_rgba8;
use crate::vpk::AssetError;

const MAX_IMAGE_PIXELS: usize = 16 * 1024 * 1024;

pub(crate) fn parse_glb_materials(
    gltf: &Value,
    buffers: &[Vec<u8>],
) -> Result<Vec<GlbMaterialData>, AssetError> {
    let Some(raw_mats) = gltf.get("materials").and_then(Value::as_array) else {
        return Ok(vec![GlbMaterialData::default_material()]);
    };
    if raw_mats.is_empty() {
        return Ok(vec![GlbMaterialData::default_material()]);
    }
    let mut img_cache: BTreeMap<usize, (u32, u32, Vec<u8>)> = BTreeMap::new();
    let mut used_slugs = BTreeSet::new();
    let mut out = Vec::with_capacity(raw_mats.len());

    for (idx, m) in raw_mats.iter().enumerate() {
        let name = m
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| format!("material_{idx:02}"));
        let slug = unique_slug(&name, idx, &mut used_slugs);
        let pbr = m.get("pbrMetallicRoughness");
        let bcf = pbr
            .and_then(|p| p.get("baseColorFactor"))
            .map(|v| read_f32_arr4(v, [1.0, 1.0, 1.0, 1.0]))
            .unwrap_or([1.0, 1.0, 1.0, 1.0]);
        let base_rgba = pbr
            .and_then(|p| {
                resolve_tex(gltf, buffers, p.get("baseColorTexture"), &mut img_cache).transpose()
            })
            .transpose()?;
        let mr_rgba = pbr
            .and_then(|p| {
                resolve_tex(
                    gltf,
                    buffers,
                    p.get("metallicRoughnessTexture"),
                    &mut img_cache,
                )
                .transpose()
            })
            .transpose()?;
        let metallic = pbr
            .and_then(|p| p.get("metallicFactor"))
            .and_then(Value::as_f64)
            .unwrap_or(1.0)
            .clamp(0.0, 1.0) as f32;
        let roughness = pbr
            .and_then(|p| p.get("roughnessFactor"))
            .and_then(Value::as_f64)
            .unwrap_or(1.0)
            .clamp(0.0, 1.0) as f32;
        let norm_info = m.get("normalTexture");
        let normal_rgba = resolve_tex(gltf, buffers, norm_info, &mut img_cache)?;
        let normal_scale = norm_info
            .and_then(|n| n.get("scale"))
            .and_then(Value::as_f64)
            .unwrap_or(1.0) as f32;
        let occ_info = m.get("occlusionTexture");
        let occ_rgba = resolve_tex(gltf, buffers, occ_info, &mut img_cache)?;
        let occ_strength = occ_info
            .and_then(|o| o.get("strength"))
            .and_then(Value::as_f64)
            .unwrap_or(1.0)
            .clamp(0.0, 1.0) as f32;
        let alpha_raw = m
            .get("alphaMode")
            .and_then(Value::as_str)
            .unwrap_or("OPAQUE")
            .trim()
            .to_ascii_uppercase();
        let alpha_mode = match alpha_raw.as_str() {
            "MASK" | "BLEND" => alpha_raw,
            _ => "OPAQUE".to_owned(),
        };
        let alpha_cutoff = m
            .get("alphaCutoff")
            .and_then(Value::as_f64)
            .unwrap_or(0.5)
            .clamp(0.0, 1.0) as f32;
        let double_sided = m
            .get("doubleSided")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        out.push(GlbMaterialData {
            index: idx,
            name,
            slug,
            base_color_factor: bcf,
            base_color_rgba: base_rgba,
            metallic_factor: metallic,
            roughness_factor: roughness,
            metallic_roughness_rgba: mr_rgba,
            normal_rgba,
            normal_scale,
            occlusion_rgba: occ_rgba,
            occlusion_strength: occ_strength,
            alpha_mode,
            alpha_cutoff,
            double_sided,
        });
    }
    Ok(out)
}

pub(crate) fn slice_buffer_view<'a>(
    gltf: &Value,
    buffers: &'a [Vec<u8>],
    bv_idx: usize,
) -> Result<(&'a [u8], usize), AssetError> {
    let bv = gltf
        .get("bufferViews")
        .and_then(Value::as_array)
        .and_then(|a| a.get(bv_idx))
        .ok_or_else(|| AssetError::InvalidFormat(format!("invalid bufferView {bv_idx}")))?;
    let bi = bv
        .get("buffer")
        .and_then(Value::as_u64)
        .ok_or_else(|| AssetError::InvalidFormat("missing buffer idx".to_owned()))?
        as usize;
    let buf = buffers
        .get(bi)
        .ok_or_else(|| AssetError::InvalidFormat(format!("invalid buffer {bi}")))?;
    let off = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let len = bv
        .get("byteLength")
        .and_then(Value::as_u64)
        .ok_or_else(|| AssetError::InvalidFormat("missing byteLength".to_owned()))?
        as usize;
    let stride = bv.get("byteStride").and_then(Value::as_u64).unwrap_or(0) as usize;
    let end = off
        .checked_add(len)
        .filter(|&e| e <= buf.len())
        .ok_or_else(|| AssetError::InvalidFormat(format!("bufferView[{bv_idx}] out of bounds")))?;
    Ok((&buf[off..end], stride))
}

fn accessor_meta(gltf: &Value, idx: usize) -> Result<(usize, usize, u64, usize, bool), AssetError> {
    let acc = gltf
        .get("accessors")
        .and_then(Value::as_array)
        .and_then(|a| a.get(idx))
        .ok_or_else(|| AssetError::InvalidFormat(format!("invalid accessor {idx}")))?;
    let bv = acc
        .get("bufferView")
        .and_then(Value::as_u64)
        .ok_or_else(|| AssetError::InvalidFormat("accessor missing bufferView".to_owned()))?
        as usize;
    let off = acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let ct = acc
        .get("componentType")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let count = acc.get("count").and_then(Value::as_u64).unwrap_or(0) as usize;
    let norm = acc
        .get("normalized")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok((bv, off, ct, count, norm))
}

pub(crate) fn read_vec3_accessor(
    gltf: &Value,
    buffers: &[Vec<u8>],
    idx: usize,
) -> Result<Vec<[f64; 3]>, AssetError> {
    let (bv, off, ct, count, _) = accessor_meta(gltf, idx)?;
    if ct != 5126 {
        return Err(AssetError::InvalidFormat(format!(
            "expected FLOAT VEC3 accessor, got {ct}"
        )));
    }
    let (view, bv_stride) = slice_buffer_view(gltf, buffers, bv)?;
    let stride = if bv_stride > 0 { bv_stride } else { 12 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = off + i * stride;
        if p + 12 > view.len() {
            return Err(AssetError::InvalidFormat(
                "truncated VEC3 accessor".to_owned(),
            ));
        }
        out.push([
            read_f32(view, p) as f64,
            read_f32(view, p + 4) as f64,
            read_f32(view, p + 8) as f64,
        ]);
    }
    Ok(out)
}

pub(crate) fn read_vec2_accessor(
    gltf: &Value,
    buffers: &[Vec<u8>],
    idx: usize,
) -> Result<Vec<[f32; 2]>, AssetError> {
    let (bv, off, ct, count, norm) = accessor_meta(gltf, idx)?;
    let (view, bv_stride) = slice_buffer_view(gltf, buffers, bv)?;
    let elem = match ct {
        5126 => 4,
        5123 => 2,
        5121 => 1,
        _ => {
            return Err(AssetError::InvalidFormat(format!(
                "unsupported VEC2 componentType {ct}"
            )));
        }
    };
    let stride = if bv_stride > 0 { bv_stride } else { elem * 2 };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = off + i * stride;
        if p + elem * 2 > view.len() {
            return Err(AssetError::InvalidFormat(
                "truncated VEC2 accessor".to_owned(),
            ));
        }
        let uv = match (ct, norm) {
            (5126, _) => [read_f32(view, p), read_f32(view, p + 4)],
            (5123, true) => [
                f32::from(read_u16(view, p)) / 65535.0,
                f32::from(read_u16(view, p + 2)) / 65535.0,
            ],
            (5121, true) => [f32::from(view[p]) / 255.0, f32::from(view[p + 1]) / 255.0],
            _ => [read_u16(view, p) as f32, read_u16(view, p + 2) as f32],
        };
        out.push(uv);
    }
    Ok(out)
}

pub(crate) fn read_index_accessor(
    gltf: &Value,
    buffers: &[Vec<u8>],
    idx: usize,
) -> Result<Vec<u32>, AssetError> {
    let (bv, off, ct, count, _) = accessor_meta(gltf, idx)?;
    let (view, bv_stride) = slice_buffer_view(gltf, buffers, bv)?;
    let elem = match ct {
        5121 => 1,
        5123 => 2,
        5125 => 4,
        _ => {
            return Err(AssetError::InvalidFormat(format!(
                "unsupported index componentType {ct}"
            )));
        }
    };
    let stride = if bv_stride > 0 { bv_stride } else { elem };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let p = off + i * stride;
        if p + elem > view.len() {
            return Err(AssetError::InvalidFormat(
                "truncated index accessor".to_owned(),
            ));
        }
        let v = match ct {
            5121 => u32::from(view[p]),
            5123 => u32::from(read_u16(view, p)),
            _ => read_u32(view, p),
        };
        out.push(v);
    }
    Ok(out)
}

fn resolve_tex(
    gltf: &Value,
    buffers: &[Vec<u8>],
    info: Option<&Value>,
    cache: &mut BTreeMap<usize, (u32, u32, Vec<u8>)>,
) -> Result<Option<(u32, u32, Vec<u8>)>, AssetError> {
    let Some(ti) = info
        .and_then(|v| v.get("index"))
        .and_then(Value::as_u64)
        .map(|v| v as usize)
    else {
        return Ok(None);
    };
    let tex = gltf
        .get("textures")
        .and_then(Value::as_array)
        .and_then(|a| a.get(ti))
        .ok_or_else(|| AssetError::InvalidFormat(format!("out-of-bounds texture index {ti}")))?;
    let Some(si) = tex
        .get("source")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
    else {
        return Ok(None);
    };
    if let Some(hit) = cache.get(&si) {
        return Ok(Some(hit.clone()));
    }
    let img = gltf
        .get("images")
        .and_then(Value::as_array)
        .and_then(|a| a.get(si))
        .ok_or_else(|| AssetError::InvalidFormat(format!("out-of-bounds image index {si}")))?;
    let mime = img.get("mimeType").and_then(Value::as_str).unwrap_or("png");
    let raw = if let Some(uri) = img
        .get("uri")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        decode_data_uri(uri.trim())?
    } else if let Some(bv_i) = img.get("bufferView").and_then(Value::as_u64) {
        slice_buffer_view(gltf, buffers, bv_i as usize)?.0.to_vec()
    } else {
        return Ok(None);
    };
    let dec = decode_image_rgba8(&raw, mime).map_err(AssetError::InvalidFormat)?;
    if (dec.width as usize).saturating_mul(dec.height as usize) > MAX_IMAGE_PIXELS {
        return Err(AssetError::InvalidFormat(
            "embedded .glb image exceeds 16MP cap".to_owned(),
        ));
    }
    let entry = (dec.width, dec.height, dec.rgba8);
    cache.insert(si, entry.clone());
    Ok(Some(entry))
}

pub(crate) fn decode_data_uri(uri: &str) -> Result<Vec<u8>, AssetError> {
    if !uri.starts_with("data:") {
        return Err(AssetError::InvalidFormat(format!(
            "external URI forbidden: `{uri}`"
        )));
    }
    let comma = uri
        .find(',')
        .ok_or_else(|| AssetError::InvalidFormat("malformed data URI".to_owned()))?;
    if !uri[5..comma].to_ascii_lowercase().contains(";base64") {
        return Err(AssetError::InvalidFormat(
            "only base64 data URIs supported".to_owned(),
        ));
    }
    decode_base64(&uri[comma + 1..]).map_err(AssetError::InvalidFormat)
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if !clean.len().is_multiple_of(4) {
        return Err("invalid base64 length".to_owned());
    }
    let val = |b: u8| -> Result<u8, String> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("invalid base64 byte {b}")),
        }
    };
    let mut out = Vec::with_capacity(clean.len() * 3 / 4);
    for c in clean.chunks_exact(4) {
        let (a, b) = (val(c[0])?, val(c[1])?);
        out.push((a << 2) | (b >> 4));
        if c[2] != b'=' {
            let d = val(c[2])?;
            out.push((b << 4) | (d >> 2));
            if c[3] != b'=' {
                out.push((d << 6) | val(c[3])?);
            }
        }
    }
    Ok(out)
}

fn unique_slug(raw: &str, idx: usize, used: &mut BTreeSet<String>) -> String {
    let (mut s, mut prev_us) = (String::new(), false);
    for ch in raw.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            s.push(ch);
            prev_us = false;
        } else if !prev_us && !s.is_empty() {
            s.push('_');
            prev_us = true;
        }
    }
    let mut stem = s.trim_matches('_').chars().take(32).collect::<String>();
    if stem.is_empty() {
        stem = format!("mat_{idx:02}");
    }
    if stem.as_bytes()[0].is_ascii_digit() {
        stem = format!("m_{stem}");
    }
    let (mut cand, mut n) = (stem.clone(), 2u32);
    while !used.insert(cand.clone()) {
        cand = format!("{}_{n}", stem.chars().take(28).collect::<String>());
        n += 1;
    }
    cand
}

fn read_f32_arr4(v: &Value, default: [f32; 4]) -> [f32; 4] {
    let Some(a) = v.as_array() else {
        return default;
    };
    [
        a.first()
            .and_then(Value::as_f64)
            .unwrap_or(f64::from(default[0])) as f32,
        a.get(1)
            .and_then(Value::as_f64)
            .unwrap_or(f64::from(default[1])) as f32,
        a.get(2)
            .and_then(Value::as_f64)
            .unwrap_or(f64::from(default[2])) as f32,
        a.get(3)
            .and_then(Value::as_f64)
            .unwrap_or(f64::from(default[3])) as f32,
    ]
}

#[inline]
fn read_u16(d: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([d[off], d[off + 1]])
}
#[inline]
fn read_u32(d: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}
#[inline]
fn read_f32(d: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}
