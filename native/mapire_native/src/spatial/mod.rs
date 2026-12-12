//! PyO3 bindings for `mapire_native.spatial`.
//!
//! Exposes:
//! - `#[pyclass(frozen)] NativeTriangleBVH`: immutable, thread-safe flat-array BVH stored
//!   directly in Rust memory (32 B/node, zero Python node objects).
//! - Low-latency single queries (`raycast_single`, `any_hit_single`, `query_aabb_obstructions_single`,
//!   `query_slanted_obb_obstructions_single`, `sample_layers_at_single`, `sample_ground_single`).
//! - GIL-detached PyBuffer batch queries (`raycast_batch`, `any_hit_batch`,
//!   `query_aabb_obstructions_batch`, `query_slanted_obb_obstructions_batch`,
//!   `sample_ground_batch`) with deterministic Rayon parallelism.
//! - Immutable Z-refit (`refit_vertex_z`) and native heightfield rasterization
//!   (`rasterize_heightfield`).
//! - OBB picking (`pick_obbs_ray`, `pick_obbs_ray_batch`).

mod bvh_core;
mod obb_pick;
mod queries;

use std::sync::Arc;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

use bvh_core::BvhData;
use obb_pick::{pick_obbs_ray_batch_core, pick_obbs_ray_single_core};
use queries::{
    any_hit_batch_core, any_hit_single_core, query_aabb_obstructions_batch_core,
    query_aabb_obstructions_single_core, query_slanted_obb_obstructions_batch_core,
    query_slanted_obb_obstructions_single_core, raycast_batch_core, raycast_single_core,
    sample_ground_batch_core, sample_ground_single_core, sample_layers_at_core, HitRecord,
};

struct SendSlicePtr<T>(*const T, usize);
unsafe impl<T: Send + Sync> Send for SendSlicePtr<T> {}
unsafe impl<T: Send + Sync> Sync for SendSlicePtr<T> {}

impl<T> SendSlicePtr<T> {
    #[inline]
    unsafe fn as_slice(&self) -> &[T] {
        if self.1 == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.0, self.1) }
        }
    }
}

struct SendMutSlicePtr<T>(*mut T, usize);
unsafe impl<T: Send + Sync> Send for SendMutSlicePtr<T> {}
unsafe impl<T: Send + Sync> Sync for SendMutSlicePtr<T> {}

impl<T> SendMutSlicePtr<T> {
    #[inline]
    unsafe fn as_mut_slice(&mut self) -> &mut [T] {
        if self.1 == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.0, self.1) }
        }
    }
}

fn validate_c_buf_2d<T: pyo3::buffer::Element>(
    obj: &Bound<'_, PyAny>,
    expected_cols: usize,
    name: &str,
    type_label: &str,
) -> PyResult<(PyBuffer<T>, usize)> {
    let buf = PyBuffer::<T>::get(obj).map_err(|_| {
        PyValueError::new_err(format!("{name} must expose a C-contiguous {type_label} buffer"))
    })?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{name} must be C-contiguous {type_label}")));
    }
    if buf.dimensions() != 2 || buf.shape()[1] != expected_cols {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (N, {expected_cols}), got {:?}",
            buf.shape()
        )));
    }
    let rows = buf.shape()[0];
    Ok((buf, rows))
}

fn validate_c_buf_1d<T: pyo3::buffer::Element>(
    obj: &Bound<'_, PyAny>,
    name: &str,
    type_label: &str,
) -> PyResult<(PyBuffer<T>, usize)> {
    let buf = PyBuffer::<T>::get(obj).map_err(|_| {
        PyValueError::new_err(format!("{name} must expose a C-contiguous {type_label} buffer"))
    })?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{name} must be C-contiguous {type_label}")));
    }
    if buf.dimensions() != 1 {
        return Err(PyValueError::new_err(format!(
            "{name} must be 1D, got {}D",
            buf.dimensions()
        )));
    }
    let len = buf.shape()[0];
    Ok((buf, len))
}

fn vec_to_numpy_1d<'py, T: pyo3::buffer::Element + Copy>(
    py: Python<'py>,
    data: &[T],
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let dtype = np.getattr(dtype_name)?;
    let arr = np.call_method1("empty", ((data.len(),), dtype))?;
    if !data.is_empty() {
        let buf = PyBuffer::<T>::get(&arr)?;
        unsafe {
            let dst = std::slice::from_raw_parts_mut(buf.buf_ptr() as *mut T, data.len());
            dst.copy_from_slice(data);
        }
    }
    Ok(arr)
}

fn vec_to_numpy_2d<'py, T: pyo3::buffer::Element + Copy>(
    py: Python<'py>,
    data: &[T],
    rows: usize,
    cols: usize,
    dtype_name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let np = py.import("numpy")?;
    let dtype = np.getattr(dtype_name)?;
    let arr = np.call_method1("empty", ((rows, cols), dtype))?;
    if !data.is_empty() {
        let buf = PyBuffer::<T>::get(&arr)?;
        unsafe {
            let dst = std::slice::from_raw_parts_mut(buf.buf_ptr() as *mut T, data.len());
            dst.copy_from_slice(data);
        }
    }
    Ok(arr)
}

type HitTuple = (f64, f64, f64, f32, f32, f32, f32, u8, i32, f64);

#[inline]
fn hit_to_tuple(h: HitRecord) -> HitTuple {
    (
        h.x,
        h.y,
        h.z,
        h.nx,
        h.ny,
        h.nz,
        h.slope_deg,
        h.kind,
        h.source_id,
        h.distance_hu,
    )
}

fn prepare_sorted_ids(ids: Option<Vec<i32>>) -> Option<Vec<i32>> {
    ids.map(|mut v| {
        if v.len() > 16 {
            v.sort_unstable();
            v.dedup();
        }
        v
    })
}

/// Immutable, thread-safe flat-array 3D triangle BVH + 2D XY ground grid in Rust memory.
#[pyclass(frozen)]
pub struct NativeTriangleBVH {
    data: Arc<BvhData>,
}

#[pymethods]
impl NativeTriangleBVH {
    #[new]
    #[pyo3(signature = (vertices, indices, surface_kinds, source_ids, leaf_size = 16))]
    fn new(
        py: Python<'_>,
        vertices: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        surface_kinds: &Bound<'_, PyAny>,
        source_ids: &Bound<'_, PyAny>,
        leaf_size: usize,
    ) -> PyResult<Self> {
        let (v_buf, n_verts) = validate_c_buf_2d::<f32>(vertices, 3, "vertices", "float32")?;
        let (i_buf, n_tris) = validate_c_buf_2d::<i32>(indices, 3, "indices", "int32")?;
        let (k_buf, n_kinds) = validate_c_buf_1d::<u8>(surface_kinds, "surface_kinds", "uint8")?;
        let (s_buf, n_sids) = validate_c_buf_1d::<i32>(source_ids, "source_ids", "int32")?;
        if n_kinds != n_tris || n_sids != n_tris {
            return Err(PyValueError::new_err(format!(
                "surface_kinds ({n_kinds}) and source_ids ({n_sids}) must match triangle count ({n_tris})"
            )));
        }

        let v_ptr = SendSlicePtr(v_buf.buf_ptr() as *const f32, n_verts * 3);
        let i_ptr = SendSlicePtr(i_buf.buf_ptr() as *const i32, n_tris * 3);
        let k_ptr = SendSlicePtr(k_buf.buf_ptr() as *const u8, n_tris);
        let s_ptr = SendSlicePtr(s_buf.buf_ptr() as *const i32, n_tris);

        let built = py.detach(move || {
            let v = unsafe { v_ptr.as_slice() };
            let i = unsafe { i_ptr.as_slice() };
            let k = unsafe { k_ptr.as_slice() };
            let s = unsafe { s_ptr.as_slice() };
            BvhData::build(v, i, k, s, leaf_size)
        });

        drop(s_buf);
        drop(k_buf);
        drop(i_buf);
        drop(v_buf);

        Ok(Self {
            data: Arc::new(built),
        })
    }

    #[getter]
    fn triangle_count(&self) -> usize {
        self.data.v0.len()
    }

    #[getter]
    fn raw_triangle_count(&self) -> usize {
        self.data.n_raw_tris
    }

    #[getter]
    fn node_count(&self) -> usize {
        self.data.nodes.len()
    }

    #[getter]
    fn bounds_tuple(&self) -> (f64, f64, f64, f64, f64, f64) {
        let b = self.data.bounds;
        (b.min_x, b.max_x, b.min_y, b.max_y, b.min_z, b.max_z)
    }

    /// Low-latency single 3D raycast (zero NumPy array allocation).
    #[pyo3(signature = (ox, oy, oz, dx, dy, dz, max_dist, min_dist = 1e-3, ignore_water = true, max_z = None, skip_source_ids = None, allow_source_ids = None))]
    #[allow(clippy::too_many_arguments)]
    fn raycast_single(
        &self,
        ox: f64,
        oy: f64,
        oz: f64,
        dx: f64,
        dy: f64,
        dz: f64,
        max_dist: f64,
        min_dist: f64,
        ignore_water: bool,
        max_z: Option<f64>,
        skip_source_ids: Option<Vec<i32>>,
        allow_source_ids: Option<Vec<i32>>,
    ) -> Option<HitTuple> {
        let skip = prepare_sorted_ids(skip_source_ids);
        let allow = prepare_sorted_ids(allow_source_ids);
        raycast_single_core(
            &self.data,
            ox,
            oy,
            oz,
            dx,
            dy,
            dz,
            max_dist,
            min_dist,
            ignore_water,
            max_z,
            skip.as_deref(),
            allow.as_deref(),
        )
        .map(hit_to_tuple)
    }

    /// Low-latency early-exit single occlusion ray test (`any_hit`).
    #[pyo3(signature = (ox, oy, oz, dx, dy, dz, max_dist, min_dist = 1e-3, ignore_water = true, max_z = None, skip_source_ids = None, allow_source_ids = None))]
    #[allow(clippy::too_many_arguments)]
    fn any_hit_single(
        &self,
        ox: f64,
        oy: f64,
        oz: f64,
        dx: f64,
        dy: f64,
        dz: f64,
        max_dist: f64,
        min_dist: f64,
        ignore_water: bool,
        max_z: Option<f64>,
        skip_source_ids: Option<Vec<i32>>,
        allow_source_ids: Option<Vec<i32>>,
    ) -> bool {
        let skip = prepare_sorted_ids(skip_source_ids);
        let allow = prepare_sorted_ids(allow_source_ids);
        any_hit_single_core(
            &self.data,
            ox,
            oy,
            oz,
            dx,
            dy,
            dz,
            max_dist,
            min_dist,
            ignore_water,
            max_z,
            skip.as_deref(),
            allow.as_deref(),
        )
    }

    /// Low-latency single AABB obstruction check returning `(solid_blocked, water_blocked)`.
    #[pyo3(signature = (min_x, min_y, min_z, max_x, max_y, max_z, ground_z = 0.0, ground_gx = 0.0, ground_gy = 0.0, origin_x = 0.0, origin_y = 0.0, ground_lift_hu = 10.0, min_floor_normal_z = 0.70, water_z_floor_margin_hu = 50.0))]
    #[allow(clippy::too_many_arguments)]
    fn query_aabb_obstructions_single(
        &self,
        min_x: f64,
        min_y: f64,
        min_z: f64,
        max_x: f64,
        max_y: f64,
        max_z: f64,
        ground_z: f64,
        ground_gx: f64,
        ground_gy: f64,
        origin_x: f64,
        origin_y: f64,
        ground_lift_hu: f64,
        min_floor_normal_z: f64,
        water_z_floor_margin_hu: f64,
    ) -> (bool, bool) {
        query_aabb_obstructions_single_core(
            &self.data,
            min_x,
            min_y,
            min_z,
            max_x,
            max_y,
            max_z,
            ground_z,
            ground_gx,
            ground_gy,
            origin_x,
            origin_y,
            ground_lift_hu,
            min_floor_normal_z,
            water_z_floor_margin_hu,
        )
    }

    /// Low-latency rotated & slope-aligned slanted OBB obstruction check.
    #[pyo3(signature = (ox, oy, oz, hx, hy, height_hu, yaw_degrees, ground_z, ground_gx, ground_gy, ground_epsilon_hu, ground_lift_hu, min_floor_normal_z, water_max_ford_depth_hu = None))]
    #[allow(clippy::too_many_arguments)]
    fn query_slanted_obb_obstructions_single(
        &self,
        ox: f64,
        oy: f64,
        oz: f64,
        hx: f64,
        hy: f64,
        height_hu: f64,
        yaw_degrees: f64,
        ground_z: f64,
        ground_gx: f64,
        ground_gy: f64,
        ground_epsilon_hu: f64,
        ground_lift_hu: f64,
        min_floor_normal_z: f64,
        water_max_ford_depth_hu: Option<f64>,
    ) -> (bool, bool) {
        query_slanted_obb_obstructions_single_core(
            &self.data,
            ox,
            oy,
            oz,
            hx,
            hy,
            height_hu,
            yaw_degrees,
            ground_z,
            ground_gx,
            ground_gy,
            ground_epsilon_hu,
            ground_lift_hu,
            min_floor_normal_z,
            water_max_ford_depth_hu,
        )
    }

    /// Low-latency multi-level vertical surface layer query at `(x, y)`.
    #[pyo3(signature = (x, y, include_water = false, min_upward_nz = 0.05))]
    fn sample_layers_at_single<'py>(
        &self,
        py: Python<'py>,
        x: f64,
        y: f64,
        include_water: bool,
        min_upward_nz: f64,
    ) -> PyResult<Bound<'py, PyList>> {
        let hits = sample_layers_at_core(&self.data, x, y, include_water, min_upward_nz);
        let list = PyList::empty(py);
        for h in hits {
            list.append(hit_to_tuple(h))?;
        }
        Ok(list)
    }

    /// Low-latency single ground / Z-drop query at `(x, y)` with optional `ref_z`.
    #[pyo3(signature = (x, y, ref_z = None, include_water = false, min_upward_nz = 0.05))]
    fn sample_ground_single(
        &self,
        x: f64,
        y: f64,
        ref_z: Option<f64>,
        include_water: bool,
        min_upward_nz: f64,
    ) -> Option<HitTuple> {
        sample_ground_single_core(&self.data, x, y, ref_z, include_water, min_upward_nz)
            .map(hit_to_tuple)
    }

    /// GIL-detached batch raycast over `origins: f32[N,3]`, `dirs: f32[N,3]`.
    ///
    /// Returns `(hit_t_f32[N], hit_pos_f32[N,3], hit_normals_f32[N,3], hit_slopes_f32[N],
    ///           hit_kinds_u8[N], hit_source_ids_i32[N], hit_tri_indices_i32[N])`.
    /// Misses carry `hit_tri_indices[i] == -1` and `hit_t[i] == inf`.
    #[pyo3(signature = (origins, dirs, max_dist, min_dist = 1e-3, ignore_water = true, max_z = None, skip_source_ids = None, allow_source_ids = None))]
    #[allow(clippy::too_many_arguments)]
    fn raycast_batch<'py>(
        &self,
        py: Python<'py>,
        origins: &Bound<'py, PyAny>,
        dirs: &Bound<'py, PyAny>,
        max_dist: f64,
        min_dist: f64,
        ignore_water: bool,
        max_z: Option<f64>,
        skip_source_ids: Option<Vec<i32>>,
        allow_source_ids: Option<Vec<i32>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let (o_buf, n_rays) = validate_c_buf_2d::<f32>(origins, 3, "origins", "float32")?;
        let (d_buf, n_dirs) = validate_c_buf_2d::<f32>(dirs, 3, "dirs", "float32")?;
        if n_dirs != n_rays {
            return Err(PyValueError::new_err(format!(
                "dirs rows ({n_dirs}) must match origins rows ({n_rays})"
            )));
        }
        let skip = prepare_sorted_ids(skip_source_ids);
        let allow = prepare_sorted_ids(allow_source_ids);

        let o_ptr = SendSlicePtr(o_buf.buf_ptr() as *const f32, n_rays * 3);
        let d_ptr = SendSlicePtr(d_buf.buf_ptr() as *const f32, n_rays * 3);
        let data = Arc::clone(&self.data);

        let hits = py.detach(move || {
            let o = unsafe { o_ptr.as_slice() };
            let d = unsafe { d_ptr.as_slice() };
            raycast_batch_core(
                &data,
                o,
                d,
                max_dist,
                min_dist,
                ignore_water,
                max_z,
                skip.as_deref(),
                allow.as_deref(),
            )
        });

        drop(d_buf);
        drop(o_buf);

        let mut hit_t = vec![f32::INFINITY; n_rays];
        let mut hit_pos = vec![0.0f32; n_rays * 3];
        let mut hit_norm = vec![0.0f32; n_rays * 3];
        let mut hit_slope = vec![0.0f32; n_rays];
        let mut hit_kind = vec![0u8; n_rays];
        let mut hit_sid = vec![-1i32; n_rays];
        let mut hit_tri = vec![-1i32; n_rays];

        for (i, rec) in hits.into_iter().enumerate() {
            if let Some(h) = rec {
                hit_t[i] = h.distance_hu as f32;
                hit_pos[i * 3] = h.x as f32;
                hit_pos[i * 3 + 1] = h.y as f32;
                hit_pos[i * 3 + 2] = h.z as f32;
                hit_norm[i * 3] = h.nx;
                hit_norm[i * 3 + 1] = h.ny;
                hit_norm[i * 3 + 2] = h.nz;
                hit_slope[i] = h.slope_deg;
                hit_kind[i] = h.kind;
                hit_sid[i] = h.source_id;
                hit_tri[i] = h.orig_tri_idx as i32;
            }
        }

        PyTuple::new(
            py,
            [
                vec_to_numpy_1d(py, &hit_t, "float32")?,
                vec_to_numpy_2d(py, &hit_pos, n_rays, 3, "float32")?,
                vec_to_numpy_2d(py, &hit_norm, n_rays, 3, "float32")?,
                vec_to_numpy_1d(py, &hit_slope, "float32")?,
                vec_to_numpy_1d(py, &hit_kind, "uint8")?,
                vec_to_numpy_1d(py, &hit_sid, "int32")?,
                vec_to_numpy_1d(py, &hit_tri, "int32")?,
            ],
        )
    }

    /// GIL-detached batch early-exit occlusion test (`any_hit`) returning `uint8[N]`.
    #[pyo3(signature = (origins, dirs, max_dists, min_dist = 1e-3, ignore_water = true, max_z = None, skip_source_ids = None, allow_source_ids = None))]
    #[allow(clippy::too_many_arguments)]
    fn any_hit_batch<'py>(
        &self,
        py: Python<'py>,
        origins: &Bound<'py, PyAny>,
        dirs: &Bound<'py, PyAny>,
        max_dists: &Bound<'py, PyAny>,
        min_dist: f64,
        ignore_water: bool,
        max_z: Option<f64>,
        skip_source_ids: Option<Vec<i32>>,
        allow_source_ids: Option<Vec<i32>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (o_buf, n_rays) = validate_c_buf_2d::<f32>(origins, 3, "origins", "float32")?;
        let (d_buf, n_dirs) = validate_c_buf_2d::<f32>(dirs, 3, "dirs", "float32")?;
        let (m_buf, n_md) = validate_c_buf_1d::<f32>(max_dists, "max_dists", "float32")?;
        if n_dirs != n_rays || n_md != n_rays {
            return Err(PyValueError::new_err("origins, dirs, and max_dists must have matching lengths"));
        }
        let skip = prepare_sorted_ids(skip_source_ids);
        let allow = prepare_sorted_ids(allow_source_ids);

        let o_ptr = SendSlicePtr(o_buf.buf_ptr() as *const f32, n_rays * 3);
        let d_ptr = SendSlicePtr(d_buf.buf_ptr() as *const f32, n_rays * 3);
        let m_ptr = SendSlicePtr(m_buf.buf_ptr() as *const f32, n_rays);
        let data = Arc::clone(&self.data);

        let out = py.detach(move || {
            let o = unsafe { o_ptr.as_slice() };
            let d = unsafe { d_ptr.as_slice() };
            let m = unsafe { m_ptr.as_slice() };
            any_hit_batch_core(
                &data,
                o,
                d,
                m,
                min_dist,
                ignore_water,
                max_z,
                skip.as_deref(),
                allow.as_deref(),
            )
        });

        drop(m_buf);
        drop(d_buf);
        drop(o_buf);

        vec_to_numpy_1d(py, &out, "uint8")
    }

    /// GIL-detached batch AABB obstruction query returning `uint8[N]` (bit 0=solid, bit 1=water).
    #[pyo3(signature = (boxes, ground_planes, ground_lift_hu = 10.0, min_floor_normal_z = 0.70, water_z_floor_margin_hu = 50.0))]
    fn query_aabb_obstructions_batch<'py>(
        &self,
        py: Python<'py>,
        boxes: &Bound<'py, PyAny>,
        ground_planes: &Bound<'py, PyAny>,
        ground_lift_hu: f64,
        min_floor_normal_z: f64,
        water_z_floor_margin_hu: f64,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (b_buf, n_q) = validate_c_buf_2d::<f32>(boxes, 6, "boxes", "float32")?;
        let (g_buf, n_g) = validate_c_buf_2d::<f32>(ground_planes, 5, "ground_planes", "float32")?;
        if n_g != n_q {
            return Err(PyValueError::new_err(format!(
                "ground_planes rows ({n_g}) must match boxes rows ({n_q})"
            )));
        }
        let b_ptr = SendSlicePtr(b_buf.buf_ptr() as *const f32, n_q * 6);
        let g_ptr = SendSlicePtr(g_buf.buf_ptr() as *const f32, n_q * 5);
        let data = Arc::clone(&self.data);

        let out = py.detach(move || {
            let b = unsafe { b_ptr.as_slice() };
            let g = unsafe { g_ptr.as_slice() };
            query_aabb_obstructions_batch_core(
                &data,
                b,
                g,
                ground_lift_hu,
                min_floor_normal_z,
                water_z_floor_margin_hu,
            )
        });

        drop(g_buf);
        drop(b_buf);

        vec_to_numpy_1d(py, &out, "uint8")
    }

    /// GIL-detached batch slanted OBB obstruction query over `obbs: f32[N, 10]`
    /// (`[ox, oy, oz, hx, hy, height_hu, yaw_deg, ground_z, ground_gx, ground_gy]`).
    /// Returns `uint8[N]` (bit 0=solid, bit 1=water).
    #[pyo3(signature = (obbs, ground_epsilon_hu = 2.0, ground_lift_hu = 10.0, min_floor_normal_z = 0.70, water_max_ford_depth_hu = None))]
    fn query_slanted_obb_obstructions_batch<'py>(
        &self,
        py: Python<'py>,
        obbs: &Bound<'py, PyAny>,
        ground_epsilon_hu: f64,
        ground_lift_hu: f64,
        min_floor_normal_z: f64,
        water_max_ford_depth_hu: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (o_buf, n_q) = validate_c_buf_2d::<f32>(obbs, 10, "obbs", "float32")?;
        let o_ptr = SendSlicePtr(o_buf.buf_ptr() as *const f32, n_q * 10);
        let data = Arc::clone(&self.data);

        let out = py.detach(move || {
            let o = unsafe { o_ptr.as_slice() };
            query_slanted_obb_obstructions_batch_core(
                &data,
                o,
                ground_epsilon_hu,
                ground_lift_hu,
                min_floor_normal_z,
                water_max_ford_depth_hu,
            )
        });

        drop(o_buf);
        vec_to_numpy_1d(py, &out, "uint8")
    }

    /// GIL-detached batch ground / Z-drop query over `xy: f32[N, 2]` and optional `ref_z: f32[N]`.
    ///
    /// Returns `(hit_mask_u8[N], hit_z_f32[N], hit_normals_f32[N,3], hit_slopes_f32[N],
    ///           hit_kinds_u8[N], hit_source_ids_i32[N])`.
    #[pyo3(signature = (xy, ref_z = None, include_water = false, min_upward_nz = 0.05))]
    fn sample_ground_batch<'py>(
        &self,
        py: Python<'py>,
        xy: &Bound<'py, PyAny>,
        ref_z: Option<&Bound<'py, PyAny>>,
        include_water: bool,
        min_upward_nz: f64,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let (xy_buf, n_pts) = validate_c_buf_2d::<f32>(xy, 2, "xy", "float32")?;
        let rz_buf = match ref_z {
            Some(obj) => {
                let (rb, rn) = validate_c_buf_1d::<f32>(obj, "ref_z", "float32")?;
                if rn != n_pts {
                    return Err(PyValueError::new_err(format!(
                        "ref_z length ({rn}) must match xy rows ({n_pts})"
                    )));
                }
                Some(rb)
            }
            None => None,
        };

        let xy_ptr = SendSlicePtr(xy_buf.buf_ptr() as *const f32, n_pts * 2);
        let rz_ptr = rz_buf
            .as_ref()
            .map(|b| SendSlicePtr(b.buf_ptr() as *const f32, n_pts));
        let data = Arc::clone(&self.data);

        let hits = py.detach(move || {
            let p = unsafe { xy_ptr.as_slice() };
            let rz = rz_ptr.as_ref().map(|r| unsafe { r.as_slice() });
            sample_ground_batch_core(&data, p, rz, include_water, min_upward_nz)
        });

        drop(rz_buf);
        drop(xy_buf);

        let mut mask = vec![0u8; n_pts];
        let mut hz = vec![f32::NAN; n_pts];
        let mut norms = vec![0.0f32; n_pts * 3];
        let mut slopes = vec![0.0f32; n_pts];
        let mut kinds = vec![0u8; n_pts];
        let mut sids = vec![-1i32; n_pts];

        for (i, rec) in hits.into_iter().enumerate() {
            if let Some(h) = rec {
                mask[i] = 1;
                hz[i] = h.z as f32;
                norms[i * 3] = h.nx;
                norms[i * 3 + 1] = h.ny;
                norms[i * 3 + 2] = h.nz;
                slopes[i] = h.slope_deg;
                kinds[i] = h.kind;
                sids[i] = h.source_id;
            }
        }

        PyTuple::new(
            py,
            [
                vec_to_numpy_1d(py, &mask, "uint8")?,
                vec_to_numpy_1d(py, &hz, "float32")?,
                vec_to_numpy_2d(py, &norms, n_pts, 3, "float32")?,
                vec_to_numpy_1d(py, &slopes, "float32")?,
                vec_to_numpy_1d(py, &kinds, "uint8")?,
                vec_to_numpy_1d(py, &sids, "int32")?,
            ],
        )
    }

    /// Immutable Z-only refit returning `(new_bvh_or_none, changed_xy_aabb_or_none, unchanged)`.
    fn refit_vertex_z<'py>(
        &self,
        py: Python<'py>,
        new_z: &Bound<'py, PyAny>,
    ) -> PyResult<(
        Option<Py<NativeTriangleBVH>>,
        Option<(f64, f64, f64, f64)>,
        bool,
    )> {
        let (z_buf, n_z) = validate_c_buf_1d::<f32>(new_z, "new_z", "float32")?;
        let z_ptr = SendSlicePtr(z_buf.buf_ptr() as *const f32, n_z);
        let data = Arc::clone(&self.data);

        let (new_data, aabb, unchanged) = py.detach(move || {
            let z = unsafe { z_ptr.as_slice() };
            data.refit_vertex_z(z)
        });
        drop(z_buf);

        let py_bvh = match new_data {
            Some(d) => Some(Py::new(py, NativeTriangleBVH { data: Arc::new(d) })?),
            None => None,
        };
        let py_aabb = aabb.map(|a| (a[0], a[1], a[2], a[3]));
        Ok((py_bvh, py_aabb, unchanged))
    }

    /// GIL-detached max-Z heightfield rasterizer updating `z_grid_f64[gh, gw]` in-place.
    #[pyo3(signature = (z_grid, min_x, max_x, min_y, max_y, allow_vertical_fallback = true, cell_clip = None, xy_filter = None))]
    #[allow(clippy::too_many_arguments)]
    fn rasterize_heightfield_into(
        &self,
        py: Python<'_>,
        z_grid: &Bound<'_, PyAny>,
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
        allow_vertical_fallback: bool,
        cell_clip: Option<(usize, usize, usize, usize)>,
        xy_filter: Option<(f64, f64, f64, f64)>,
    ) -> PyResult<()> {
        let buf = PyBuffer::<f64>::get(z_grid).map_err(|_| {
            PyValueError::new_err("z_grid must expose a writable C-contiguous float64 buffer")
        })?;
        if !buf.is_c_contiguous() || buf.readonly() || buf.dimensions() != 2 {
            return Err(PyValueError::new_err(
                "z_grid must be writable 2D C-contiguous float64",
            ));
        }
        let gh = buf.shape()[0];
        let gw = buf.shape()[1];
        let mut ptr = SendMutSlicePtr(buf.buf_ptr() as *mut f64, gh * gw);
        let data = Arc::clone(&self.data);

        py.detach(move || {
            let dst = unsafe { ptr.as_mut_slice() };
            data.rasterize_heightfield_into(
                dst,
                min_x,
                max_x,
                min_y,
                max_y,
                gw,
                gh,
                allow_vertical_fallback,
                cell_clip,
                xy_filter,
            );
        });
        drop(buf);
        Ok(())
    }
}

/// Low-latency single ray-OBB pick against flat `obbs: f64[M, 17]`.
#[pyfunction]
#[pyo3(signature = (rox, roy, roz, rdx, rdy, rdz, obbs, max_z = None, hidden_mask = None))]
#[allow(clippy::too_many_arguments)]
fn pick_obbs_ray(
    rox: f64,
    roy: f64,
    roz: f64,
    rdx: f64,
    rdy: f64,
    rdz: f64,
    obbs: &Bound<'_, PyAny>,
    max_z: Option<f64>,
    hidden_mask: Option<&Bound<'_, PyAny>>,
) -> PyResult<(i32, f64)> {
    let (o_buf, n_obbs) = validate_c_buf_2d::<f64>(obbs, 17, "obbs", "float64")?;
    let h_buf = match hidden_mask {
        Some(obj) => {
            let (hb, hn) = validate_c_buf_1d::<u8>(obj, "hidden_mask", "uint8")?;
            if hn != n_obbs {
                return Err(PyValueError::new_err(
                    "hidden_mask length must match obbs rows",
                ));
            }
            Some(hb)
        }
        None => None,
    };
    let o_slice = unsafe { std::slice::from_raw_parts(o_buf.buf_ptr() as *const f64, n_obbs * 17) };
    let h_slice = h_buf
        .as_ref()
        .map(|b| unsafe { std::slice::from_raw_parts(b.buf_ptr() as *const u8, n_obbs) });
    let res = pick_obbs_ray_single_core(rox, roy, roz, rdx, rdy, rdz, o_slice, max_z, h_slice);
    drop(h_buf);
    drop(o_buf);
    Ok(res)
}

/// GIL-detached batch ray-OBB pick over `origins: f32[N, 3]`, `dirs: f32[N, 3]` vs `obbs: f64[M, 17]`.
#[pyfunction]
#[pyo3(signature = (origins, dirs, obbs, max_z = None, hidden_mask = None))]
fn pick_obbs_ray_batch<'py>(
    py: Python<'py>,
    origins: &Bound<'py, PyAny>,
    dirs: &Bound<'py, PyAny>,
    obbs: &Bound<'py, PyAny>,
    max_z: Option<f64>,
    hidden_mask: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let (ro_buf, n_rays) = validate_c_buf_2d::<f32>(origins, 3, "origins", "float32")?;
    let (rd_buf, n_dirs) = validate_c_buf_2d::<f32>(dirs, 3, "dirs", "float32")?;
    if n_dirs != n_rays {
        return Err(PyValueError::new_err("dirs rows must match origins rows"));
    }
    let (o_buf, n_obbs) = validate_c_buf_2d::<f64>(obbs, 17, "obbs", "float64")?;
    let h_buf = match hidden_mask {
        Some(obj) => {
            let (hb, hn) = validate_c_buf_1d::<u8>(obj, "hidden_mask", "uint8")?;
            if hn != n_obbs {
                return Err(PyValueError::new_err(
                    "hidden_mask length must match obbs rows",
                ));
            }
            Some(hb)
        }
        None => None,
    };

    let ro_ptr = SendSlicePtr(ro_buf.buf_ptr() as *const f32, n_rays * 3);
    let rd_ptr = SendSlicePtr(rd_buf.buf_ptr() as *const f32, n_rays * 3);
    let o_ptr = SendSlicePtr(o_buf.buf_ptr() as *const f64, n_obbs * 17);
    let h_ptr = h_buf
        .as_ref()
        .map(|b| SendSlicePtr(b.buf_ptr() as *const u8, n_obbs));

    let (idxs, ts) = py.detach(move || {
        let ro = unsafe { ro_ptr.as_slice() };
        let rd = unsafe { rd_ptr.as_slice() };
        let ob = unsafe { o_ptr.as_slice() };
        let hm = h_ptr.as_ref().map(|p| unsafe { p.as_slice() });
        pick_obbs_ray_batch_core(ro, rd, ob, max_z, hm)
    });

    drop(h_buf);
    drop(o_buf);
    drop(rd_buf);
    drop(ro_buf);

    PyTuple::new(
        py,
        [
            vec_to_numpy_1d(py, &idxs, "int32")?,
            vec_to_numpy_1d(py, &ts, "float64")?,
        ],
    )
}

pub fn register_submodule(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "spatial")?;
    sub.add_class::<NativeTriangleBVH>()?;
    sub.add_function(wrap_pyfunction!(pick_obbs_ray, &sub)?)?;
    sub.add_function(wrap_pyfunction!(pick_obbs_ray_batch, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("mapire_native.spatial", &sub)?;
    Ok(())
}
