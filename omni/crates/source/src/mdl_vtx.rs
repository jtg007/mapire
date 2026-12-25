//! Source StudioMDL VTX v7 (`.dx90.vtx` / `.dx80.vtx` / `.sw.vtx`) LOD0 index extractor.

use crate::vpk::AssetError;

const VTX_VERSION: i32 = 7;
pub(crate) const VTX_STRIP_IS_TRILIST: u8 = 0x01;
const VTX_STRIP_IS_TRISTRIP: u8 = 0x02;
/// Hard safety cap on total triangle indices extracted from a single StudioMDL file (prevents
/// adversarial aliasing DoS / OOM bombs on malformed `.vtx` files).
pub(crate) const MAX_VTX_MODEL_INDICES: usize = 2_000_000;

/// Extract `(material_index, global_vvd_triangle_indices)` for every LOD0 mesh across all bodyparts.
pub(crate) fn parse_vtx_lod0_indices(
    vtx: &[u8],
    mdl_version: i32,
    bodyparts_meta: &[Vec<(i64, usize, i64)>],
    vvd_vert_count: usize,
) -> Result<Vec<(usize, Vec<u32>)>, AssetError> {
    if vtx.len() < 36 {
        return Err(AssetError::InvalidFormat("truncated VTX header".to_owned()));
    }
    let version = read_i32(vtx, 0);
    if version != VTX_VERSION {
        return Err(AssetError::InvalidFormat(format!(
            "unsupported VTX version {version}"
        )));
    }
    let Ok(num_bodyparts) = usize::try_from(read_i32(vtx, 28)) else {
        return Err(AssetError::InvalidFormat(
            "negative VTX bodypart count".to_owned(),
        ));
    };
    let Ok(bp_table_off) = usize::try_from(read_i32(vtx, 32)) else {
        return Err(AssetError::InvalidFormat(
            "negative VTX bodypart table offset".to_owned(),
        ));
    };
    // MDL v49 added 8-byte topology header fields to VTX StripGroupHeader_t & StripHeader_t.
    let (sg_stride, strip_stride): (usize, usize) = if mdl_version >= 49 {
        (33, 35)
    } else {
        (25, 27)
    };
    let max_v = vvd_vert_count as i64;
    let mut total_indices = 0usize;
    let mut result = Vec::new();

    for (bp_i, meshes_meta) in bodyparts_meta.iter().enumerate().take(num_bodyparts) {
        let Some(bp_off) = checked_stride_off(bp_table_off, bp_i, 8, vtx.len()) else {
            break;
        };
        if meshes_meta.is_empty() {
            continue;
        }
        let num_models = read_i32(vtx, bp_off);
        let model_rel = read_i32(vtx, bp_off + 4);
        if num_models <= 0 {
            continue;
        }
        let Some(m_off) = checked_rel_range(bp_off, model_rel, 8, vtx.len()) else {
            continue;
        };
        let num_lods = read_i32(vtx, m_off);
        let lod_rel = read_i32(vtx, m_off + 4);
        if num_lods <= 0 {
            continue;
        }
        let Some(lod0_off) = checked_rel_range(m_off, lod_rel, 12, vtx.len()) else {
            continue;
        };
        let Ok(num_meshes) = usize::try_from(read_i32(vtx, lod0_off)) else {
            continue;
        };
        let mesh_rel = read_i32(vtx, lod0_off + 4);
        let Some(mesh_table_base) = lod0_off.checked_add_signed(mesh_rel as isize) else {
            continue;
        };

        for (mesh_i, &(model_vert_base, mat_idx, mesh_vert_off)) in
            meshes_meta.iter().enumerate().take(num_meshes)
        {
            let Some(mesh_off) = checked_stride_off(mesh_table_base, mesh_i, 9, vtx.len()) else {
                break;
            };
            let Ok(num_sg) = usize::try_from(read_i32(vtx, mesh_off)) else {
                continue;
            };
            let sg_rel = read_i32(vtx, mesh_off + 4);
            let Some(sg_table_base) = mesh_off.checked_add_signed(sg_rel as isize) else {
                continue;
            };

            let mut mesh_tris = Vec::new();
            for sg_i in 0..num_sg {
                let Some(sg_off) = checked_stride_off(sg_table_base, sg_i, sg_stride, vtx.len())
                else {
                    break;
                };
                let (Ok(n_verts), Ok(n_indices), Ok(n_strips)) = (
                    usize::try_from(read_i32(vtx, sg_off)),
                    usize::try_from(read_i32(vtx, sg_off + 8)),
                    usize::try_from(read_i32(vtx, sg_off + 16)),
                ) else {
                    continue;
                };
                if n_verts == 0 || n_indices == 0 {
                    continue;
                }
                let v_rel = read_i32(vtx, sg_off + 4);
                let i_rel = read_i32(vtx, sg_off + 12);
                let s_rel = read_i32(vtx, sg_off + 20);
                let (Some(v_bytes), Some(i_bytes)) =
                    (n_verts.checked_mul(9), n_indices.checked_mul(2))
                else {
                    continue;
                };
                let (Some(v_base), Some(i_base)) = (
                    checked_rel_range(sg_off, v_rel, v_bytes, vtx.len()),
                    checked_rel_range(sg_off, i_rel, i_bytes, vtx.len()),
                ) else {
                    continue;
                };
                let vert_offset = model_vert_base.saturating_add(mesh_vert_off);
                let global_ids: Vec<i64> = (0..n_verts)
                    .map(|vi| i64::from(read_u16(vtx, v_base + vi * 9 + 4)) + vert_offset)
                    .collect();
                let sg_indices: Vec<usize> = (0..n_indices)
                    .map(|ii| usize::from(read_u16(vtx, i_base + ii * 2)))
                    .collect();

                if n_strips > 0
                    && s_rel != 0
                    && let Some(s_base) = sg_off.checked_add_signed(s_rel as isize)
                {
                    for st_i in 0..n_strips {
                        let Some(st_off) =
                            checked_stride_off(s_base, st_i, strip_stride, vtx.len())
                        else {
                            break;
                        };
                        let (Ok(st_nidx), Ok(st_ioff)) = (
                            usize::try_from(read_i32(vtx, st_off)),
                            usize::try_from(read_i32(vtx, st_off + 4)),
                        ) else {
                            continue;
                        };
                        let st_flags = vtx[st_off + 18];
                        let Some(st_end) = st_ioff.checked_add(st_nidx) else {
                            continue;
                        };
                        if st_nidx < 3 || st_end > n_indices {
                            continue;
                        }
                        let slice = &sg_indices[st_ioff..st_end];
                        let is_strip = (st_flags & VTX_STRIP_IS_TRISTRIP) != 0
                            && (st_flags & VTX_STRIP_IS_TRILIST) == 0;
                        if is_strip {
                            for t in 0..(slice.len() - 2) {
                                let (a, b, c) = if (t & 1) == 1 {
                                    (slice[t], slice[t + 2], slice[t + 1])
                                } else {
                                    (slice[t], slice[t + 1], slice[t + 2])
                                };
                                push_checked_tri(
                                    a,
                                    b,
                                    c,
                                    &global_ids,
                                    max_v,
                                    &mut mesh_tris,
                                    &mut total_indices,
                                )?;
                            }
                        } else {
                            for tri in slice.chunks_exact(3) {
                                push_checked_tri(
                                    tri[0],
                                    tri[1],
                                    tri[2],
                                    &global_ids,
                                    max_v,
                                    &mut mesh_tris,
                                    &mut total_indices,
                                )?;
                            }
                        }
                    }
                } else {
                    for tri in sg_indices.chunks_exact(3) {
                        push_checked_tri(
                            tri[0],
                            tri[1],
                            tri[2],
                            &global_ids,
                            max_v,
                            &mut mesh_tris,
                            &mut total_indices,
                        )?;
                    }
                }
            }

            if !mesh_tris.is_empty() {
                result.push((mat_idx, mesh_tris));
            }
        }
    }
    Ok(result)
}

#[inline]
fn checked_stride_off(base: usize, index: usize, stride: usize, len: usize) -> Option<usize> {
    let off = index
        .checked_mul(stride)
        .and_then(|d| base.checked_add(d))?;
    let end = off.checked_add(stride)?;
    (end <= len).then_some(off)
}

#[inline]
fn checked_rel_range(base: usize, rel: i32, size: usize, len: usize) -> Option<usize> {
    let off = base.checked_add_signed(rel as isize)?;
    let end = off.checked_add(size)?;
    (end <= len).then_some(off)
}

#[inline]
fn push_checked_tri(
    a: usize,
    b: usize,
    c: usize,
    global_ids: &[i64],
    max_v: i64,
    out: &mut Vec<u32>,
    total_indices: &mut usize,
) -> Result<(), AssetError> {
    let (Some(&ga), Some(&gb), Some(&gc)) =
        (global_ids.get(a), global_ids.get(b), global_ids.get(c))
    else {
        return Ok(());
    };
    if ga < 0 || gb < 0 || gc < 0 || ga >= max_v || gb >= max_v || gc >= max_v {
        return Ok(());
    }
    if ga == gb || gb == gc || ga == gc {
        return Ok(());
    }
    if *total_indices + 3 > MAX_VTX_MODEL_INDICES {
        return Err(AssetError::InvalidFormat(format!(
            "VTX index count exceeds safety cap ({MAX_VTX_MODEL_INDICES})"
        )));
    }
    *total_indices += 3;
    out.push(ga as u32);
    out.push(gb as u32);
    out.push(gc as u32);
    Ok(())
}

#[inline]
fn read_u16(d: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([d[off], d[off + 1]])
}

#[inline]
fn read_i32(d: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([d[off], d[off + 1], d[off + 2], d[off + 3]])
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;
    use crate::mdl::MDL_MAGIC;
    use crate::mdl_mesh::parse_mdl_mesh;

    #[test]
    fn parses_synthetic_v48_mdl_vvd_vtx_and_rejects_fixup_oom_bomb() {
        let mut vvd = vec![0u8; 64 + 3 * 48];
        vvd[0..4].copy_from_slice(b"IDSV");
        vvd[4..8].copy_from_slice(&4i32.to_le_bytes());
        vvd[12..16].copy_from_slice(&1i32.to_le_bytes());
        vvd[16..20].copy_from_slice(&3i32.to_le_bytes());
        vvd[56..60].copy_from_slice(&64i32.to_le_bytes());
        let pts = [
            ([0.0f32, 0.0, 10.0], [0.0f32, 0.0, 1.0], [0.0f32, 0.0]),
            ([0.0, 32.0, 10.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
            ([32.0, 0.0, 10.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
        ];
        for (i, (p, n, uv)) in pts.iter().enumerate() {
            let o = 64 + i * 48 + 16;
            for (k, v) in [p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1]]
                .iter()
                .enumerate()
            {
                vvd[o + k * 4..o + k * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        let mut mdl = vec![0u8; 1024];
        mdl[0..4].copy_from_slice(MDL_MAGIC);
        mdl[4..8].copy_from_slice(&48i32.to_le_bytes());
        let (tex_off, cd_off, skin_off, bp_off, model_off, mesh_off) =
            (256usize, 400, 416, 432, 448, 600);
        let (str_tex0, str_tex1, str_cd0) = (760usize, 780, 800);
        mdl[str_tex0..str_tex0 + 6].copy_from_slice(b"skin0\0");
        mdl[str_tex1..str_tex1 + 6].copy_from_slice(b"skin1\0");
        mdl[str_cd0..str_cd0 + 13].copy_from_slice(b"models/props\0");
        for (i, val) in [
            2i32,
            tex_off as i32,
            1,
            cd_off as i32,
            1,
            2,
            skin_off as i32,
            1,
            bp_off as i32,
        ]
        .iter()
        .enumerate()
        {
            mdl[204 + i * 4..208 + i * 4].copy_from_slice(&val.to_le_bytes());
        }
        mdl[tex_off..tex_off + 4].copy_from_slice(&((str_tex0 - tex_off) as i32).to_le_bytes());
        mdl[tex_off + 64..tex_off + 68]
            .copy_from_slice(&((str_tex1 - (tex_off + 64)) as i32).to_le_bytes());
        mdl[cd_off..cd_off + 4].copy_from_slice(&(str_cd0 as i32).to_le_bytes());
        mdl[skin_off..skin_off + 2].copy_from_slice(&0i16.to_le_bytes());
        mdl[skin_off + 2..skin_off + 4].copy_from_slice(&1i16.to_le_bytes());
        mdl[bp_off + 4..bp_off + 8].copy_from_slice(&1i32.to_le_bytes());
        mdl[bp_off + 12..bp_off + 16].copy_from_slice(&((model_off - bp_off) as i32).to_le_bytes());
        mdl[model_off + 72..model_off + 76].copy_from_slice(&1i32.to_le_bytes());
        mdl[model_off + 76..model_off + 80]
            .copy_from_slice(&((mesh_off - model_off) as i32).to_le_bytes());

        let mut vtx = vec![0u8; 256];
        vtx[0..4].copy_from_slice(&7i32.to_le_bytes());
        vtx[28..32].copy_from_slice(&1i32.to_le_bytes());
        vtx[32..36].copy_from_slice(&36i32.to_le_bytes());
        let (bp, md, lod, mh, sg, vb, ib, sb) = (36usize, 44, 52, 64, 73, 98, 125, 131);
        for (at, a, b) in [
            (bp, 1i32, (md - bp) as i32),
            (md, 1, (lod - md) as i32),
            (lod, 1, (mh - lod) as i32),
            (mh, 1, (sg - mh) as i32),
        ] {
            vtx[at..at + 4].copy_from_slice(&a.to_le_bytes());
            vtx[at + 4..at + 8].copy_from_slice(&b.to_le_bytes());
        }
        for (off, val) in [
            (0, 3i32),
            (4, (vb - sg) as i32),
            (8, 3),
            (12, (ib - sg) as i32),
            (16, 1),
            (20, (sb - sg) as i32),
        ] {
            vtx[sg + off..sg + off + 4].copy_from_slice(&val.to_le_bytes());
        }
        for i in 0..3u16 {
            vtx[vb + (i as usize) * 9 + 4..vb + (i as usize) * 9 + 6]
                .copy_from_slice(&i.to_le_bytes());
            vtx[ib + (i as usize) * 2..ib + (i as usize) * 2 + 2].copy_from_slice(&i.to_le_bytes());
        }
        vtx[sb..sb + 4].copy_from_slice(&3i32.to_le_bytes());
        vtx[sb + 18] = VTX_STRIP_IS_TRILIST;

        let mesh =
            parse_mdl_mesh("models/props/test.mdl", &mdl, &vvd, &vtx, 1).expect("parse mesh");
        assert_eq!(mesh.total_triangles(), 1);
        assert_eq!(mesh.submeshes[0].texture_name, "skin1");
        let s = &mesh.submeshes[0];
        let a = Vec3::from_array(s.vertices[s.indices[0] as usize].position);
        let b = Vec3::from_array(s.vertices[s.indices[1] as usize].position);
        let c = Vec3::from_array(s.vertices[s.indices[2] as usize].position);
        assert!((b - a).cross(c - a).z > 0.0, "must be CCW +Z outward");

        // Adversarial VVD fixup bomb exceeding LOD0 cap must fail cleanly without OOM.
        let mut bomb = vec![0u8; 64 + 24 + 3 * 48];
        bomb[0..4].copy_from_slice(b"IDSV");
        bomb[4..8].copy_from_slice(&4i32.to_le_bytes());
        bomb[12..16].copy_from_slice(&1i32.to_le_bytes());
        bomb[16..20].copy_from_slice(&3i32.to_le_bytes());
        bomb[48..52].copy_from_slice(&2i32.to_le_bytes());
        bomb[52..56].copy_from_slice(&64i32.to_le_bytes());
        bomb[56..60].copy_from_slice(&88i32.to_le_bytes());
        for fi in 0..2 {
            let f = 64 + fi * 12;
            bomb[f + 8..f + 12].copy_from_slice(&3i32.to_le_bytes());
        }
        assert!(parse_mdl_mesh("models/props/bomb.mdl", &mdl, &bomb, &vtx, 0).is_err());
    }
}
