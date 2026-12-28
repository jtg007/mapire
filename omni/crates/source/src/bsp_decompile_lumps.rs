//! Binary Source BSP (v19/20/21) lump parsers (Paket 7.3).

use std::collections::BTreeMap;

use glam::DVec3;

use crate::bsp_damaged::readable_bsp;
use crate::bsp_decompile::BspMaterialLook;
use crate::bsp_decompile_pak::{
    BspStaticProp, parse_dispinfos, parse_pakfile_zip, parse_static_props, parse_texdata_strings,
};
use crate::bsp_decompile_sight::{BspSightPolygon, parse_occluders, parse_portals};
use crate::bsp_pak::{BspLumpDirEntry, parse_bsp_header};
use crate::bsp_telemetry::parse_bsp_entities_from_bytes;
use crate::vpk::AssetError;

pub(crate) const LUMP_PLANES: usize = 1;
pub(crate) const LUMP_TEXDATA: usize = 2;
pub(crate) const LUMP_VERTEXES: usize = 3;
pub(crate) const LUMP_NODES: usize = 5;
pub(crate) const LUMP_TEXINFO: usize = 6;
pub(crate) const LUMP_FACES: usize = 7;
pub(crate) const LUMP_LEAFS: usize = 10;
pub(crate) const LUMP_OCCLUSION: usize = 9;
pub(crate) const LUMP_EDGES: usize = 12;
pub(crate) const LUMP_SURFEDGES: usize = 13;
pub(crate) const LUMP_MODELS: usize = 14;
pub(crate) const LUMP_LEAFBRUSHES: usize = 17;
pub(crate) const LUMP_BRUSHES: usize = 18;
pub(crate) const LUMP_BRUSHSIDES: usize = 19;
pub(crate) const LUMP_AREAPORTALS: usize = 21;
pub(crate) const LUMP_DISPINFO: usize = 26;
pub(crate) const LUMP_ORIGINALFACES: usize = 27;
pub(crate) const LUMP_DISP_VERTS: usize = 33;
pub(crate) const LUMP_GAME_LUMP: usize = 35;
pub(crate) const LUMP_PAKFILE: usize = 40;
pub(crate) const LUMP_PORTAL_CORNERS: usize = 41;
pub(crate) const LUMP_CUBEMAPS: usize = 42;
pub(crate) const LUMP_TEXDATA_STRING_DATA: usize = 43;
pub(crate) const LUMP_TEXDATA_STRING_TABLE: usize = 44;
pub(crate) const LUMP_OVERLAYS: usize = 45;
pub(crate) const LUMP_DISP_TRIS: usize = 48;

pub(crate) const CONTENTS_SOLID: u32 = 0x1;
pub(crate) const CONTENTS_SLIME: u32 = 0x10;
pub(crate) const CONTENTS_WATER: u32 = 0x20;
pub(crate) const CONTENTS_AREAPORTAL: u32 = 0x8000;
pub(crate) const CONTENTS_PLAYERCLIP: u32 = 0x10000;
pub(crate) const CONTENTS_MONSTERCLIP: u32 = 0x20000;
pub(crate) const CONTENTS_DETAIL: u32 = 0x8000000;
pub(crate) const CONTENTS_LADDER: u32 = 0x20000000;

pub(crate) const SURF_SKY2D: u32 = 0x0002;
pub(crate) const SURF_SKY: u32 = 0x0004;
pub(crate) const SURF_TRIGGER: u32 = 0x0040;
pub(crate) const SURF_HINT: u32 = 0x0100;
pub(crate) const SURF_SKIP: u32 = 0x0200;

pub(crate) const DISPTRI_TAG_WALKABLE: u16 = 0x02;
pub(crate) const DISPTRI_TAG_BUILDABLE: u16 = 0x04;

#[derive(Debug, Clone, Copy)]
pub(crate) struct BspPlane {
    pub normal: DVec3,
    pub dist: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BspTexData {
    pub string_table_id: i32,
    pub look: BspMaterialLook,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BspTexInfo {
    pub s_vec: DVec3,
    pub s_shift: f64,
    pub t_vec: DVec3,
    pub t_shift: f64,
    pub lightmap_s_vec: DVec3,
    pub lightmap_t_vec: DVec3,
    pub flags: u32,
    pub texdata: i32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BspFace {
    pub planenum: u16,
    pub first_edge: i32,
    pub num_edges: i16,
    pub texinfo: i16,
    pub dispinfo: i16,
    pub orig_face: i32,
    pub smoothing_groups: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BspNode {
    pub children: [i32; 2],
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BspLeaf {
    pub first_leaf_brush: u16,
    pub num_leaf_brushes: u16,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BspModel {
    pub origin: DVec3,
    pub headnode: i32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BspBrush {
    pub first_side: i32,
    pub num_sides: i32,
    pub contents: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BspBrushSide {
    pub planenum: u16,
    pub texinfo: i16,
    pub bevel: i16,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BspDispInfo {
    pub start_pos: DVec3,
    pub disp_vert_start: i32,
    pub disp_tri_start: i32,
    pub power: u8,
    pub min_tess: i32,
    pub map_face: usize,
    pub allowed_verts: [i32; 10],
}

impl BspDispInfo {
    pub(crate) fn side(self) -> usize {
        (1usize << self.power) + 1
    }

    pub(crate) fn vmf_collision_flags(self) -> u32 {
        if self.min_tess < 0 {
            (self.min_tess as u32) & 0x0E
        } else {
            0
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BspDispVert {
    pub normal: [f64; 3],
    pub dist: f64,
    pub alpha: f32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct BspCubemap {
    pub origin: [i32; 3],
    pub size: u8,
}

#[derive(Debug, Clone)]
pub(crate) struct BspOverlay {
    pub texinfo: i16,
    pub render_order: u8,
    pub faces: Vec<i32>,
    pub u_min: f32,
    pub u_max: f32,
    pub v_min: f32,
    pub v_max: f32,
    pub uv_points: [[f32; 3]; 4],
    pub origin: [f32; 3],
    pub basis_normal: [f32; 3],
}

pub(crate) struct ParsedBspLumps {
    pub version: i32,
    pub map_revision: i32,
    pub entities: Vec<Vec<(String, String)>>,
    pub planes: Vec<BspPlane>,
    pub texdata: Vec<BspTexData>,
    pub texdata_strings: Vec<String>,
    pub vertexes: Vec<DVec3>,
    pub nodes: Vec<BspNode>,
    pub leafs: Vec<BspLeaf>,
    pub leaf_brushes: Vec<u16>,
    pub texinfo: Vec<BspTexInfo>,
    pub faces: Vec<BspFace>,
    pub original_faces: Vec<BspFace>,
    pub edges: Vec<[u16; 2]>,
    pub surfedges: Vec<i32>,
    pub models: Vec<BspModel>,
    pub brushes: Vec<BspBrush>,
    pub brushsides: Vec<BspBrushSide>,
    pub dispinfos: Vec<BspDispInfo>,
    pub disp_verts: Vec<BspDispVert>,
    pub disp_tris: Vec<u16>,
    pub static_props: Vec<BspStaticProp>,
    pub cubemaps: Vec<BspCubemap>,
    pub overlays: Vec<BspOverlay>,
    pub portals: Vec<BspSightPolygon>,
    pub occluders: Vec<BspSightPolygon>,
    pub pakfile: BTreeMap<String, Vec<u8>>,
    pub warnings: Vec<String>,
}

impl ParsedBspLumps {
    pub(crate) fn texinfo_material(&self, ti_idx: i16) -> Option<&str> {
        let ti = self.texinfo.get(usize::try_from(ti_idx).ok()?)?;
        let td = self.texdata.get(usize::try_from(ti.texdata).ok()?)?;
        self.texdata_strings
            .get(usize::try_from(td.string_table_id).ok()?)
            .map(String::as_str)
    }

    pub(crate) fn face_loop_vertices(&self, face: &BspFace) -> Option<Vec<DVec3>> {
        if face.num_edges < 3 || face.first_edge < 0 {
            return None;
        }
        let start = face.first_edge as usize;
        let end = start.checked_add(face.num_edges as usize)?;
        let surf = self.surfedges.get(start..end)?;
        let mut pts = Vec::with_capacity(surf.len());
        for &se in surf {
            let edge = *self.edges.get(usize::try_from(se.unsigned_abs()).ok()?)?;
            let v_idx = if se >= 0 { edge[0] } else { edge[1] };
            pts.push(*self.vertexes.get(usize::from(v_idx))?);
        }
        Some(pts)
    }
}

pub(crate) fn parse_bsp_lumps(data: &[u8]) -> Result<ParsedBspLumps, AssetError> {
    let (readable, mut warnings) = readable_bsp(data)?;
    let data = readable.as_ref();
    let (version, lumps) = parse_bsp_header(data)?;
    let map_revision = read_i32(data, 8 + 64 * 16);
    let entities = parse_bsp_entities_from_bytes(data)?;
    let planes = parse_records(data, lumps[LUMP_PLANES], 20, "planes", |b| BspPlane {
        normal: DVec3::new(
            f64::from(r_f32(b, 0)),
            f64::from(r_f32(b, 4)),
            f64::from(r_f32(b, 8)),
        ),
        dist: f64::from(r_f32(b, 12)),
    })?;
    let texdata = parse_records(data, lumps[LUMP_TEXDATA], 32, "texdata", |b| BspTexData {
        string_table_id: read_i32(b, 12),
        look: BspMaterialLook {
            color: [r_f32(b, 0), r_f32(b, 4), r_f32(b, 8)],
            size: [read_i32(b, 16).max(0) as u32, read_i32(b, 20).max(0) as u32],
        },
    })?;
    let texdata_strings = parse_texdata_strings(
        data,
        lumps[LUMP_TEXDATA_STRING_DATA],
        lumps[LUMP_TEXDATA_STRING_TABLE],
    )?;
    let vertexes = parse_records(data, lumps[LUMP_VERTEXES], 12, "vertexes", |b| {
        DVec3::new(
            f64::from(r_f32(b, 0)),
            f64::from(r_f32(b, 4)),
            f64::from(r_f32(b, 8)),
        )
    })?;
    let nodes = parse_records(data, lumps[LUMP_NODES], 32, "nodes", |b| BspNode {
        children: [read_i32(b, 4), read_i32(b, 8)],
    })?;
    let leaf_brushes = parse_records(data, lumps[LUMP_LEAFBRUSHES], 2, "leafbrushes", |b| {
        read_u16(b, 0)
    })?;
    let leafs = parse_leafs(data, lumps[LUMP_LEAFS], leaf_brushes.len())?;
    let texinfo = parse_records(data, lumps[LUMP_TEXINFO], 72, "texinfo", |b| BspTexInfo {
        s_vec: DVec3::new(
            f64::from(r_f32(b, 0)),
            f64::from(r_f32(b, 4)),
            f64::from(r_f32(b, 8)),
        ),
        s_shift: f64::from(r_f32(b, 12)),
        t_vec: DVec3::new(
            f64::from(r_f32(b, 16)),
            f64::from(r_f32(b, 20)),
            f64::from(r_f32(b, 24)),
        ),
        t_shift: f64::from(r_f32(b, 28)),
        lightmap_s_vec: DVec3::new(
            f64::from(r_f32(b, 32)),
            f64::from(r_f32(b, 36)),
            f64::from(r_f32(b, 40)),
        ),
        lightmap_t_vec: DVec3::new(
            f64::from(r_f32(b, 48)),
            f64::from(r_f32(b, 52)),
            f64::from(r_f32(b, 56)),
        ),
        flags: read_u32(b, 64),
        texdata: read_i32(b, 68),
    })?;
    let parse_face = |b: &[u8]| BspFace {
        planenum: read_u16(b, 0),
        first_edge: read_i32(b, 4),
        num_edges: read_i16(b, 8),
        texinfo: read_i16(b, 10),
        dispinfo: read_i16(b, 12),
        orig_face: read_i32(b, 44),
        smoothing_groups: read_u32(b, 52),
    };
    let faces = parse_records(data, lumps[LUMP_FACES], 56, "faces", parse_face)?;
    let original_faces =
        parse_records(data, lumps[LUMP_ORIGINALFACES], 56, "origfaces", parse_face)?;
    let edges = parse_records(data, lumps[LUMP_EDGES], 4, "edges", |b| {
        [read_u16(b, 0), read_u16(b, 2)]
    })?;
    let surfedges = parse_records(data, lumps[LUMP_SURFEDGES], 4, "surfedges", |b| {
        read_i32(b, 0)
    })?;
    let models = parse_records(data, lumps[LUMP_MODELS], 48, "models", |b| BspModel {
        origin: DVec3::new(
            f64::from(r_f32(b, 24)),
            f64::from(r_f32(b, 28)),
            f64::from(r_f32(b, 32)),
        ),
        headnode: read_i32(b, 36),
    })?;
    let brushes = parse_records(data, lumps[LUMP_BRUSHES], 12, "brushes", |b| BspBrush {
        first_side: read_i32(b, 0),
        num_sides: read_i32(b, 4),
        contents: read_u32(b, 8),
    })?;
    let brushsides = parse_records(data, lumps[LUMP_BRUSHSIDES], 8, "brushsides", |b| {
        BspBrushSide {
            planenum: read_u16(b, 0),
            texinfo: read_i16(b, 2),
            bevel: read_i16(b, 6),
        }
    })?;
    let dispinfos = parse_dispinfos(data, lumps[LUMP_DISPINFO])?;
    let disp_verts = parse_records(data, lumps[LUMP_DISP_VERTS], 20, "disp_verts", |b| {
        BspDispVert {
            normal: [
                f64::from(r_f32(b, 0)),
                f64::from(r_f32(b, 4)),
                f64::from(r_f32(b, 8)),
            ],
            dist: f64::from(r_f32(b, 12)),
            alpha: r_f32(b, 16),
        }
    })?;
    let disp_tris = parse_records(data, lumps[LUMP_DISP_TRIS], 2, "disp_tris", |b| {
        read_u16(b, 0)
    })?;
    let static_props = parse_static_props(data, lumps[LUMP_GAME_LUMP], &mut warnings);
    let cubemaps = parse_records(data, lumps[LUMP_CUBEMAPS], 16, "cubemaps", |b| BspCubemap {
        origin: [read_i32(b, 0), read_i32(b, 4), read_i32(b, 8)],
        size: b[12],
    })?;
    let overlays = parse_records(data, lumps[LUMP_OVERLAYS], 352, "overlays", |b| {
        let fc_ro = read_u16(b, 6);
        let fc = usize::from(fc_ro & 0x3FFF).min(64);
        let ofaces = (0..fc).map(|i| read_i32(b, 8 + i * 4)).collect();
        BspOverlay {
            texinfo: read_i16(b, 4),
            render_order: (fc_ro >> 14) as u8,
            faces: ofaces,
            u_min: r_f32(b, 264),
            u_max: r_f32(b, 268),
            v_min: r_f32(b, 272),
            v_max: r_f32(b, 276),
            uv_points: [
                [r_f32(b, 280), r_f32(b, 284), r_f32(b, 288)],
                [r_f32(b, 292), r_f32(b, 296), r_f32(b, 300)],
                [r_f32(b, 304), r_f32(b, 308), r_f32(b, 312)],
                [r_f32(b, 316), r_f32(b, 320), r_f32(b, 324)],
            ],
            origin: [r_f32(b, 328), r_f32(b, 332), r_f32(b, 336)],
            basis_normal: [r_f32(b, 340), r_f32(b, 344), r_f32(b, 348)],
        }
    })?;
    let portals = parse_portals(data, &lumps, &planes);
    let occluders = parse_occluders(data, &lumps, &planes, &vertexes);
    let pakfile = parse_pakfile_zip(data, lumps[LUMP_PAKFILE], &mut warnings);
    Ok(ParsedBspLumps {
        version,
        map_revision,
        entities,
        planes,
        texdata,
        texdata_strings,
        vertexes,
        nodes,
        leafs,
        leaf_brushes,
        texinfo,
        faces,
        original_faces,
        edges,
        surfedges,
        models,
        brushes,
        brushsides,
        dispinfos,
        disp_verts,
        disp_tris,
        static_props,
        cubemaps,
        overlays,
        portals,
        occluders,
        pakfile,
        warnings,
    })
}

/// Reads the areas of the map. Old maps store light with every area and have longer records; the
/// version number is not reliable, so the length whose block numbers fit better is taken.
fn parse_leafs(
    data: &[u8],
    lump: BspLumpDirEntry,
    leaf_brush_count: usize,
) -> Result<Vec<BspLeaf>, AssetError> {
    let raw = raw_lump_slice(data, lump, "leafs")?;
    let read = |record: usize| -> Vec<BspLeaf> {
        raw.chunks_exact(record)
            .map(|b| BspLeaf {
                first_leaf_brush: read_u16(b, 24),
                num_leaf_brushes: read_u16(b, 26),
            })
            .collect()
    };
    let share_that_fits = |leafs: &[BspLeaf]| {
        let end = |l: &BspLeaf| usize::from(l.first_leaf_brush) + usize::from(l.num_leaf_brushes);
        let fits = leafs.iter().filter(|l| end(l) <= leaf_brush_count);
        fits.count() as f64 / leafs.len().max(1) as f64
    };
    let (short, long) = (read(32), read(56));
    let whole = |record: usize| f64::from(u8::from(raw.len().is_multiple_of(record)));
    let long_is_better = share_that_fits(&long) + whole(56) > share_that_fits(&short) + whole(32);
    Ok(if long_is_better { long } else { short })
}

pub(crate) fn collect_bmodel_brush_indices(lumps: &ParsedBspLumps, headnode: i32) -> Vec<usize> {
    let mut seen = vec![false; lumps.brushes.len()];
    let mut visited_nodes = vec![false; lumps.nodes.len()];
    let mut out = Vec::new();
    let mut stack = vec![headnode];
    while let Some(idx) = stack.pop() {
        if idx < 0 {
            let Some(leaf) = lumps.leafs.get((-(idx + 1)) as usize) else {
                continue;
            };
            let start = usize::from(leaf.first_leaf_brush);
            let end = start.saturating_add(usize::from(leaf.num_leaf_brushes));
            for &lb in lumps.leaf_brushes.get(start..end).unwrap_or(&[]) {
                if let Some(flag) = seen.get_mut(usize::from(lb))
                    && !*flag
                {
                    *flag = true;
                    out.push(usize::from(lb));
                }
            }
        } else if let Some(v) = visited_nodes.get_mut(idx as usize)
            && !*v
        {
            *v = true;
            stack.push(lumps.nodes[idx as usize].children[0]);
            stack.push(lumps.nodes[idx as usize].children[1]);
        }
    }
    out
}

pub(crate) fn raw_lump_slice<'a>(
    data: &'a [u8],
    lump: BspLumpDirEntry,
    name: &str,
) -> Result<&'a [u8], AssetError> {
    let start = lump.offset as usize;
    let end = start
        .checked_add(lump.length as usize)
        .ok_or_else(|| AssetError::InvalidFormat(format!("BSP lump `{name}` offset overflow")))?;
    data.get(start..end).ok_or_else(|| {
        AssetError::InvalidFormat(format!(
            "BSP lump `{name}` range {start}..{end} out of bounds"
        ))
    })
}

pub(crate) fn lump_slice<'a>(
    data: &'a [u8],
    lump: BspLumpDirEntry,
    rec: usize,
    name: &str,
) -> Result<&'a [u8], AssetError> {
    let slice = raw_lump_slice(data, lump, name)?;
    if !slice.len().is_multiple_of(rec) {
        return Err(AssetError::InvalidFormat(format!(
            "BSP lump `{name}` len {} not multiple of {rec}",
            slice.len()
        )));
    }
    Ok(slice)
}

pub(crate) fn parse_records<T>(
    data: &[u8],
    lump: BspLumpDirEntry,
    rec: usize,
    name: &str,
    f: impl Fn(&[u8]) -> T,
) -> Result<Vec<T>, AssetError> {
    Ok(lump_slice(data, lump, rec, name)?
        .chunks_exact(rec)
        .map(f)
        .collect())
}

#[inline]
pub(crate) fn read_u16(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}
#[inline]
pub(crate) fn read_i16(d: &[u8], o: usize) -> i16 {
    i16::from_le_bytes([d[o], d[o + 1]])
}
#[inline]
pub(crate) fn read_u32(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
#[inline]
pub(crate) fn read_i32(d: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
#[inline]
pub(crate) fn r_f32(d: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
