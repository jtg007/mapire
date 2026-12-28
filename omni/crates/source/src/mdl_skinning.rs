//! Valve Source StudioMDL frame-0 idle-pose bone skinning for rigged / non-`$staticprop` models
//! (e.g. Empires `flagpole01_neutral/nf/imp.mdl`, `imp_radar.mdl`, turrets, palms, vehicles).
//!
//! Many Source `.vvd` bind-pose meshes are authored in Y-up or rotated bone space while the
//! default `@idle` animation places the root bone upright in Z-up space. Computing
//! `M_skin[b] = M_world_anim0[b] * poseToBone[b]` makes `omni-view` match in-game orientation 1:1.

use glam::Vec3;

use crate::mdl::MDL_MAGIC;
use crate::mdl_mesh::MdlVertex;

const STUDIOHDR_FLAGS_STATIC_PROP: i32 = 0x10;
const STUDIO_DELTA: i32 = 0x04;
const STUDIO_ALLZEROS: i32 = 0x20;

const STUDIO_ANIM_RAWPOS: u8 = 0x01;
const STUDIO_ANIM_RAWROT: u8 = 0x02;
const STUDIO_ANIM_ANIMPOS: u8 = 0x04;
const STUDIO_ANIM_ANIMROT: u8 = 0x08;
const STUDIO_ANIM_DELTA: u8 = 0x10;
const STUDIO_ANIM_RAWROT2: u8 = 0x20;

const MAX_MDL_BONES: usize = 256;
const BONE_STRIDE: usize = 216;
const ANIMDESC_STRIDE: usize = 100;

/// 3×4 row-major affine matrix matching Valve's `matrix3x4_t`.
pub(crate) type Mat34 = [[f32; 4]; 3];

struct MdlBone {
    parent: i32,
    pos: [f32; 3],
    quat: [f32; 4],
    rot: [f32; 3],
    pos_scale: [f32; 3],
    rot_scale: [f32; 3],
    pose_to_bone: Mat34,
}

/// Computes per-bone frame-0 idle-pose skinning matrices `M_world_anim0[b] * poseToBone[b]` for a
/// StudioMDL v44–49 binary. Returns `None` for `$staticprop` models, identity rest poses, or when
/// animation data lives in an external `.ani` block (leaving VVD vertices untouched).
pub(crate) fn compute_idle_skin_matrices(mdl: &[u8]) -> Option<Vec<Mat34>> {
    if mdl.len() < 200 || &mdl[0..4] != MDL_MAGIC {
        return None;
    }
    let version = read_i32(mdl, 4);
    if !(44..=49).contains(&version) {
        return None;
    }
    let flags = read_i32(mdl, 152);
    if (flags & STUDIOHDR_FLAGS_STATIC_PROP) != 0 {
        return None;
    }
    let num_bones = usize::try_from(read_i32(mdl, 156)).ok()?;
    let bone_index = usize::try_from(read_i32(mdl, 160)).ok()?;
    let num_local_anim = usize::try_from(read_i32(mdl, 180)).ok()?;
    let local_anim_index = usize::try_from(read_i32(mdl, 184)).ok()?;
    let num_local_seq = usize::try_from(read_i32(mdl, 188)).unwrap_or(0);
    let local_seq_index = usize::try_from(read_i32(mdl, 192)).ok();

    if num_bones == 0 || num_bones > MAX_MDL_BONES || num_local_anim == 0 {
        return None;
    }
    let bones_end = bone_index.checked_add(num_bones.checked_mul(BONE_STRIDE)?)?;
    if bones_end > mdl.len() {
        return None;
    }

    let mut bones = Vec::with_capacity(num_bones);
    for bi in 0..num_bones {
        let off = bone_index + bi * BONE_STRIDE;
        let parent = read_i32(mdl, off + 4);
        let pos = read_vec3(mdl, off + 32);
        let quat = read_quat(mdl, off + 44);
        let rot = read_vec3(mdl, off + 60);
        let pos_scale = read_vec3(mdl, off + 72);
        let rot_scale = read_vec3(mdl, off + 84);
        let pose_to_bone = read_mat34(mdl, off + 96);
        if !mat34_is_finite(&pose_to_bone) {
            return None;
        }
        bones.push(MdlBone {
            parent,
            pos,
            quat,
            rot,
            pos_scale,
            rot_scale,
            pose_to_bone,
        });
    }

    // Prefer sequence 0's primary local animation index when valid, otherwise anim 0.
    let mut anim_idx = 0usize;
    if num_local_seq > 0
        && let Some(seq_off) = local_seq_index
        && seq_off.checked_add(172).is_some_and(|e| e <= mdl.len())
    {
        let anim_idx_rel = read_i32(mdl, seq_off + 168);
        if let Some(table_off) = seq_off.checked_add_signed(anim_idx_rel as isize)
            && table_off.checked_add(2).is_some_and(|e| e <= mdl.len())
        {
            let first = read_i16(mdl, table_off);
            if first >= 0 && (first as usize) < num_local_anim {
                anim_idx = first as usize;
            }
        }
    }

    let anim_off = local_anim_index.checked_add(anim_idx.checked_mul(ANIMDESC_STRIDE)?)?;
    if anim_off.checked_add(ANIMDESC_STRIDE)? > mdl.len() {
        return None;
    }
    let anim_flags = read_i32(mdl, anim_off + 12);
    if (anim_flags & (STUDIO_DELTA | STUDIO_ALLZEROS)) != 0 {
        return None;
    }

    let mut anim_block = read_i32(mdl, anim_off + 52);
    let mut anim_rel = read_i32(mdl, anim_off + 56);
    let section_rel = read_i32(mdl, anim_off + 80);
    let section_frames = read_i32(mdl, anim_off + 84);
    if section_frames > 0
        && section_rel > 0
        && let Some(sec_off) = anim_off.checked_add(section_rel as usize)
        && sec_off.checked_add(8).is_some_and(|e| e <= mdl.len())
    {
        anim_block = read_i32(mdl, sec_off);
        anim_rel = read_i32(mdl, sec_off + 4);
    }
    if anim_block != 0 || anim_rel <= 0 {
        return None;
    }

    let mut anim_pos: Vec<[f32; 3]> = bones.iter().map(|b| b.pos).collect();
    let mut anim_quat: Vec<[f32; 4]> = bones.iter().map(|b| b.quat).collect();

    let mut cur_node = anim_off.checked_add(anim_rel as usize)?;
    for _ in 0..=MAX_MDL_BONES {
        if cur_node.checked_add(4).is_none_or(|e| e > mdl.len()) {
            break;
        }
        let bone_i = mdl[cur_node] as usize;
        let aflags = mdl[cur_node + 1];
        let next_off = read_i16(mdl, cur_node + 2);
        let mut ptr = cur_node + 4;

        if bone_i < num_bones {
            let is_delta = (aflags & STUDIO_ANIM_DELTA) != 0;
            // Valve SDK studio.h layout: rotation channel first, then position channel.
            if (aflags & STUDIO_ANIM_RAWROT2) != 0 {
                if ptr + 8 <= mdl.len() {
                    let q64 = u64::from_le_bytes(mdl[ptr..ptr + 8].try_into().ok()?);
                    anim_quat[bone_i] = decode_quat64(q64);
                }
                ptr += 8;
            } else if (aflags & STUDIO_ANIM_RAWROT) != 0 {
                if ptr + 6 <= mdl.len() {
                    let u0 = read_u16(mdl, ptr);
                    let u1 = read_u16(mdl, ptr + 2);
                    let u2 = read_u16(mdl, ptr + 4);
                    anim_quat[bone_i] = decode_quat48(u0, u1, u2);
                }
                ptr += 6;
            } else if (aflags & STUDIO_ANIM_ANIMROT) != 0 {
                if ptr + 6 <= mdl.len() {
                    let mut r = if is_delta {
                        [0.0; 3]
                    } else {
                        bones[bone_i].rot
                    };
                    for (ax, dst) in r.iter_mut().enumerate() {
                        let rel = read_i16(mdl, ptr + ax * 2);
                        if rel > 0
                            && let Some(sample) = read_anim_frame0_value(mdl, ptr + rel as usize)
                        {
                            *dst += f32::from(sample) * bones[bone_i].rot_scale[ax];
                        }
                    }
                    anim_quat[bone_i] = euler_to_quat(r[0], r[1], r[2]);
                }
                ptr += 6;
            }

            if (aflags & STUDIO_ANIM_RAWPOS) != 0 {
                if ptr + 6 <= mdl.len() {
                    anim_pos[bone_i] = [
                        decode_valve_f16(read_u16(mdl, ptr)),
                        decode_valve_f16(read_u16(mdl, ptr + 2)),
                        decode_valve_f16(read_u16(mdl, ptr + 4)),
                    ];
                }
            } else if (aflags & STUDIO_ANIM_ANIMPOS) != 0 && ptr + 6 <= mdl.len() {
                let mut p = if is_delta {
                    [0.0; 3]
                } else {
                    bones[bone_i].pos
                };
                for (ax, dst) in p.iter_mut().enumerate() {
                    let rel = read_i16(mdl, ptr + ax * 2);
                    if rel > 0
                        && let Some(sample) = read_anim_frame0_value(mdl, ptr + rel as usize)
                    {
                        *dst += f32::from(sample) * bones[bone_i].pos_scale[ax];
                    }
                }
                anim_pos[bone_i] = p;
            }
        }

        if next_off <= 0 {
            break;
        }
        cur_node = cur_node.checked_add(next_off as usize)?;
    }

    let mut world = Vec::with_capacity(num_bones);
    let mut skin = Vec::with_capacity(num_bones);
    let mut any_non_identity = false;
    for (bi, b) in bones.iter().enumerate() {
        let local = quat_pos_to_mat34(anim_quat[bi], anim_pos[bi]);
        let w = if b.parent >= 0 && (b.parent as usize) < bi {
            mat34_mul(&world[b.parent as usize], &local)
        } else {
            local
        };
        let s = mat34_mul(&w, &b.pose_to_bone);
        if !mat34_is_finite(&s) {
            return None;
        }
        if !mat34_is_near_identity(&s) {
            any_non_identity = true;
        }
        world.push(w);
        skin.push(s);
    }

    any_non_identity.then_some(skin)
}

/// Applies per-vertex linear-blend skinning (`mstudioboneweight_t` at `vvd[base..base+16]`) to
/// `vert.position` and `vert.normal`.
pub(crate) fn skin_vvd_vertex(vvd: &[u8], base: usize, vert: &mut MdlVertex, skin_mats: &[Mat34]) {
    if base + 16 > vvd.len() {
        return;
    }
    let nb = (vvd[base + 15] as usize).min(3);
    if nb == 0 {
        return;
    }
    let weights = [
        read_f32(vvd, base),
        read_f32(vvd, base + 4),
        read_f32(vvd, base + 8),
    ];
    let bone_ids = [vvd[base + 12], vvd[base + 13], vvd[base + 14]];

    let p = vert.position;
    let n = vert.normal;
    let mut out_p = [0.0f32; 3];
    let mut out_n = [0.0f32; 3];
    let mut w_sum = 0.0f32;

    for k in 0..nb {
        let w = weights[k];
        let bi = bone_ids[k] as usize;
        if !w.is_finite() || w <= 0.0 || bi >= skin_mats.len() {
            continue;
        }
        let m = &skin_mats[bi];
        for ax in 0..3 {
            out_p[ax] += (m[ax][0] * p[0] + m[ax][1] * p[1] + m[ax][2] * p[2] + m[ax][3]) * w;
            out_n[ax] += (m[ax][0] * n[0] + m[ax][1] * n[1] + m[ax][2] * n[2]) * w;
        }
        w_sum += w;
    }

    if w_sum > 1e-4 {
        let inv = 1.0 / w_sum;
        let sp = [out_p[0] * inv, out_p[1] * inv, out_p[2] * inv];
        if sp[0].is_finite() && sp[1].is_finite() && sp[2].is_finite() {
            vert.position = sp;
        }
        let sn = Vec3::from_array(out_n);
        if sn.is_finite() && sn.length_squared() > 1e-8 {
            vert.normal = sn.normalize().to_array();
        }
    }
}

fn read_anim_frame0_value(mdl: &[u8], off: usize) -> Option<i16> {
    if off + 4 > mdl.len() {
        return None;
    }
    let valid = mdl[off];
    if valid == 0 {
        return Some(0);
    }
    Some(read_i16(mdl, off + 2))
}

fn decode_quat64(q64: u64) -> [f32; 4] {
    let x = (((q64 & 0x1F_FFFF) as i32) - 1_048_576) as f32 / 1_048_576.5;
    let y = ((((q64 >> 21) & 0x1F_FFFF) as i32) - 1_048_576) as f32 / 1_048_576.5;
    let z = ((((q64 >> 42) & 0x1F_FFFF) as i32) - 1_048_576) as f32 / 1_048_576.5;
    let w_neg = (q64 >> 63) != 0;
    let mut w = (1.0 - x * x - y * y - z * z).max(0.0).sqrt();
    if w_neg {
        w = -w;
    }
    normalize_quat([x, y, z, w])
}

fn decode_quat48(u0: u16, u1: u16, u2: u16) -> [f32; 4] {
    let x = (i32::from(u0) - 32_768) as f32 / 32_768.0;
    let y = (i32::from(u1) - 32_768) as f32 / 32_768.0;
    let z = (i32::from(u2 & 0x7FFF) - 16_384) as f32 / 16_384.0;
    let mut w = (1.0 - x * x - y * y - z * z).max(0.0).sqrt();
    if (u2 & 0x8000) != 0 {
        w = -w;
    }
    normalize_quat([x, y, z, w])
}

fn decode_valve_f16(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x3FF);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * (1.0 / 16_777_216.0);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        return 0.0;
    }
    let f32_exp = (exp + 112) << 23;
    let f32_mant = mant << 13;
    f32::from_bits(sign | f32_exp | f32_mant)
}

fn euler_to_quat(rx: f32, ry: f32, rz: f32) -> [f32; 4] {
    let dx = glam::DVec2::from_angle(f64::from(rx) * 0.5);
    let dy = glam::DVec2::from_angle(f64::from(ry) * 0.5);
    let dz = glam::DVec2::from_angle(f64::from(rz) * 0.5);
    let (sx, cx) = (dx.y as f32, dx.x as f32);
    let (sy, cy) = (dy.y as f32, dy.x as f32);
    let (sz, cz) = (dz.y as f32, dz.x as f32);
    normalize_quat([
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
        cx * cy * cz + sx * sy * sz,
    ])
}

fn normalize_quat(q: [f32; 4]) -> [f32; 4] {
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len.is_finite() && len > 1e-6 {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}

fn quat_pos_to_mat34(q: [f32; 4], pos: [f32; 3]) -> Mat34 {
    let [x, y, z, w] = normalize_quat(q);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            pos[0],
        ],
        [
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            pos[1],
        ],
        [
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
            pos[2],
        ],
    ]
}

fn mat34_mul(a: &Mat34, b: &Mat34) -> Mat34 {
    let mut out = [[0.0f32; 4]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
        out[i][3] = a[i][0] * b[0][3] + a[i][1] * b[1][3] + a[i][2] * b[2][3] + a[i][3];
    }
    out
}

fn mat34_is_finite(m: &Mat34) -> bool {
    m.iter().all(|r| r.iter().all(|v| v.is_finite()))
}

fn mat34_is_near_identity(m: &Mat34) -> bool {
    const ID: Mat34 = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ];
    for i in 0..3 {
        for j in 0..4 {
            if (m[i][j] - ID[i][j]).abs() > 1e-4 {
                return false;
            }
        }
    }
    true
}

fn read_i32(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(buf[off..off + 4].try_into().unwrap_or([0; 4]))
}

fn read_i16(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes(buf[off..off + 2].try_into().unwrap_or([0; 2]))
}

fn read_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes(buf[off..off + 2].try_into().unwrap_or([0; 2]))
}

fn read_f32(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes(buf[off..off + 4].try_into().unwrap_or([0; 4]))
}

fn read_vec3(buf: &[u8], off: usize) -> [f32; 3] {
    [
        read_f32(buf, off),
        read_f32(buf, off + 4),
        read_f32(buf, off + 8),
    ]
}

fn read_quat(buf: &[u8], off: usize) -> [f32; 4] {
    [
        read_f32(buf, off),
        read_f32(buf, off + 4),
        read_f32(buf, off + 8),
        read_f32(buf, off + 12),
    ]
}

fn read_mat34(buf: &[u8], off: usize) -> Mat34 {
    [
        [
            read_f32(buf, off),
            read_f32(buf, off + 4),
            read_f32(buf, off + 8),
            read_f32(buf, off + 12),
        ],
        [
            read_f32(buf, off + 16),
            read_f32(buf, off + 20),
            read_f32(buf, off + 24),
            read_f32(buf, off + 28),
        ],
        [
            read_f32(buf, off + 32),
            read_f32(buf, off + 36),
            read_f32(buf, off + 40),
            read_f32(buf, off + 44),
        ],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_valve_quat64_f16_and_skins_yup_flagpole_upright() {
        // +90° Z quaternion packed as Valve Quaternion64: (0, 0, sin(45°), cos(45°)).
        let z_enc = (0.707_106_77_f32 * 1_048_576.5).round() as i64 + 1_048_576;
        let q64 = (1_048_576u64) | (1_048_576u64 << 21) | ((z_enc as u64) << 42);
        let q = decode_quat64(q64);
        assert!(q[0].abs() < 1e-4 && q[1].abs() < 1e-4);
        assert!((q[2] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);
        assert!((q[3] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-3);

        // Valve float16 check: 1.0 = 0x3C00, -2.5 = 0xC100.
        assert!((decode_valve_f16(0x3C00) - 1.0).abs() < 1e-5);
        assert!((decode_valve_f16(0xC100) - (-2.5)).abs() < 1e-5);

        // Pose matrix mapping Y-up pole (0, -384, 0) -> Z-up upright (0, 0, +384).
        let ptb: Mat34 = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
        ];
        let world = quat_pos_to_mat34(q, [0.0, 0.0, 0.0]);
        let skin = vec![mat34_mul(&world, &ptb)];

        let mut vvd = vec![0u8; 48];
        vvd[0..4].copy_from_slice(&1.0f32.to_le_bytes()); // weight 0 = 1.0
        vvd[12] = 0; // bone 0
        vvd[15] = 1; // numbones = 1
        let mut vert = MdlVertex {
            position: [1.5, -384.0, 1.5],
            normal: [0.0, -1.0, 0.0],
            uv: [0.0, 0.0],
        };
        skin_vvd_vertex(&vvd, 0, &mut vert, &skin);
        assert!(
            (vert.position[2] - 384.0).abs() < 0.1,
            "flagpole tip must stand upright at Z=+384, got {:?}",
            vert.position
        );
        assert!(
            (vert.normal[2] - 1.0).abs() < 1e-3,
            "normal must rotate upright to +Z, got {:?}",
            vert.normal
        );
    }

    #[test]
    fn real_empires_flagpole_and_radar_skin_upright_when_installed() {
        let Some(game_dir) = crate::discover_empires_game_dir() else {
            return;
        };
        let lib = crate::mdl::ModelLibrary::open_empires(&game_dir).expect("open ModelLibrary");
        let flag = crate::mdl_mesh::load_mdl_mesh_from_library(
            &lib,
            "models/common/props_system/flagpole01_neutral.mdl",
            0,
        )
        .expect("load flagpole01_neutral.mdl");
        assert!(
            flag.bounds_max[2] > 350.0 && flag.bounds_min[2] > -20.0,
            "flagpole must stand upright (~386 HU tall), got {:?}..{:?}",
            flag.bounds_min,
            flag.bounds_max
        );
        assert!(
            flag.bounds_min[1] > -80.0,
            "flagpole must not lie flat along -Y (-384), got {:?}..{:?}",
            flag.bounds_min,
            flag.bounds_max
        );
        let radar = crate::mdl_mesh::load_mdl_mesh_from_library(
            &lib,
            "models/imperial/buildings/radar/imp_radar.mdl",
            0,
        )
        .expect("load imp_radar.mdl");
        assert!(
            radar.bounds_max[1] > 440.0 && radar.bounds_max[0] < 410.0,
            "imp_radar must match rotated hull (+Y=458, +X=391), got {:?}..{:?}",
            radar.bounds_min,
            radar.bounds_max
        );
    }
}
