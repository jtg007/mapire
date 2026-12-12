//! PyO3 coarse-grained buffer bindings for `mapire_native.geometry`.
//!
//! Uses Python's Limited API buffer protocol (`PyBuffer<T>`, zero NumPy C-API ABI coupling)
//! and releases the Python GIL (`py.detach`) for all batch geometry computations.

mod convexity;
mod scale_normals;
mod solid_reconstruct;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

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
        if !buf.is_c_contiguous() || buf.readonly() {
            return Err(PyValueError::new_err("allocated numpy buffer is not writable C-contiguous"));
        }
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
        if !buf.is_c_contiguous() || buf.readonly() {
            return Err(PyValueError::new_err("allocated numpy buffer is not writable C-contiguous"));
        }
        unsafe {
            let dst = std::slice::from_raw_parts_mut(buf.buf_ptr() as *mut T, data.len());
            dst.copy_from_slice(data);
        }
    }
    Ok(arr)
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

/// Reconstruct all convex brush solids of a VMF in a single GIL-detached `f64` batch.
///
/// Arguments:
/// - `planes_3pt`: C-contiguous `float64[total_sides, 9]` (`p0.xyz, p1.xyz, p2.xyz`)
/// - `solid_side_offsets`: C-contiguous `uint32[n_solids + 1]`
/// - `uv_axes`: optional C-contiguous `float64[total_sides, 10]`
///   (`ux, uy, uz, u_off, u_scale, vx, vy, vz, v_off, v_scale`)
///
/// Returns a 10-tuple of C-contiguous NumPy arrays:
/// `(poly_verts_f64[V,3], poly_uvs_f32[V,2]|None, poly_vert_offsets_u32[F+1],
///   poly_side_indices_u32[F], solid_poly_offsets_u32[S+1], solid_bmin_f64[S,3],
///   solid_bmax_f64[S,3], solid_degenerate_u32[S], solid_flags_u8[S],
///   side_normals_out_f64[total_sides,3])`.
#[pyfunction]
#[pyo3(signature = (planes_3pt, solid_side_offsets, uv_axes = None))]
fn reconstruct_solids_batch<'py>(
    py: Python<'py>,
    planes_3pt: &Bound<'py, PyAny>,
    solid_side_offsets: &Bound<'py, PyAny>,
    uv_axes: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let (planes_buf, total_sides) = validate_c_buf_2d::<f64>(planes_3pt, 9, "planes_3pt", "float64")?;
    let (offsets_buf, offsets_len) =
        validate_c_buf_1d::<u32>(solid_side_offsets, "solid_side_offsets", "uint32")?;
    if offsets_len == 0 {
        return Err(PyValueError::new_err(
            "solid_side_offsets must contain at least 1 element (n_solids + 1)",
        ));
    }

    let uv_validated = match uv_axes {
        Some(obj) => {
            let (ubuf, urows) = validate_c_buf_2d::<f64>(obj, 10, "uv_axes", "float64")?;
            if urows != total_sides {
                return Err(PyValueError::new_err(format!(
                    "uv_axes rows ({urows}) must match planes_3pt rows ({total_sides})"
                )));
            }
            Some(ubuf)
        }
        None => None,
    };

    // Validate monotonic offsets before detaching GIL.
    let offsets_slice = unsafe { std::slice::from_raw_parts(offsets_buf.buf_ptr() as *const u32, offsets_len) };
    if offsets_slice[0] != 0 || offsets_slice[offsets_len - 1] as usize != total_sides {
        return Err(PyValueError::new_err(format!(
            "solid_side_offsets must start at 0 and end at total_sides ({total_sides}), got {}..{}",
            offsets_slice[0],
            offsets_slice[offsets_len - 1]
        )));
    }
    for w in offsets_slice.windows(2) {
        if w[1] < w[0] {
            return Err(PyValueError::new_err("solid_side_offsets must be non-decreasing"));
        }
    }

    let planes_ptr = SendSlicePtr(planes_buf.buf_ptr() as *const f64, total_sides * 9);
    let offsets_ptr = SendSlicePtr(offsets_buf.buf_ptr() as *const u32, offsets_len);
    let uv_ptr = uv_validated
        .as_ref()
        .map(|b| SendSlicePtr(b.buf_ptr() as *const f64, total_sides * 10));

    let res = py.detach(move || {
        let p = unsafe { planes_ptr.as_slice() };
        let o = unsafe { offsets_ptr.as_slice() };
        let u = uv_ptr.as_ref().map(|up| unsafe { up.as_slice() });
        solid_reconstruct::reconstruct_solids_batch_core(p, o, u)
    });

    drop(uv_validated);
    drop(offsets_buf);
    drop(planes_buf);

    let n_solids = offsets_len - 1;
    let n_verts = res.poly_verts.len() / 3;
    let poly_verts_arr = vec_to_numpy_2d(py, &res.poly_verts, n_verts, 3, "float64")?;
    let poly_uvs_obj: Bound<'py, PyAny> = if uv_axes.is_some() {
        vec_to_numpy_2d(py, &res.poly_uvs, n_verts, 2, "float32")?
    } else {
        py.None().into_bound(py)
    };
    let poly_vert_offsets_arr = vec_to_numpy_1d(py, &res.poly_vert_offsets, "uint32")?;
    let poly_side_indices_arr = vec_to_numpy_1d(py, &res.poly_side_indices, "uint32")?;
    let solid_poly_offsets_arr = vec_to_numpy_1d(py, &res.solid_poly_offsets, "uint32")?;
    let solid_bmin_arr = vec_to_numpy_2d(py, &res.solid_bmin, n_solids, 3, "float64")?;
    let solid_bmax_arr = vec_to_numpy_2d(py, &res.solid_bmax, n_solids, 3, "float64")?;
    let solid_degen_arr = vec_to_numpy_1d(py, &res.solid_degenerate_counts, "uint32")?;
    let solid_flags_arr = vec_to_numpy_1d(py, &res.solid_flags, "uint8")?;
    let side_normals_arr = vec_to_numpy_2d(py, &res.side_normals_out, total_sides, 3, "float64")?;

    PyTuple::new(
        py,
        [
            poly_verts_arr,
            poly_uvs_obj,
            poly_vert_offsets_arr,
            poly_side_indices_arr,
            solid_poly_offsets_arr,
            solid_bmin_arr,
            solid_bmax_arr,
            solid_degen_arr,
            solid_flags_arr,
            side_normals_arr,
        ],
    )
}

/// Deterministic non-uniform mesh scaling + Inverse-Transpose normal recomputation.
///
/// Returns `(vertices_f32[V,3], normals_f32[V,3]|None, indices_i32[T,3]|None,
///           winding_flipped: bool, degenerate_normals_repaired: int)`.
#[pyfunction]
#[pyo3(signature = (vertices, scale_xyz, normals = None, indices = None, gltf_to_source_hu = 0.0))]
fn transform_mesh_scale_normals<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    scale_xyz: (f64, f64, f64),
    normals: Option<&Bound<'py, PyAny>>,
    indices: Option<&Bound<'py, PyAny>>,
    gltf_to_source_hu: f64,
) -> PyResult<Bound<'py, PyTuple>> {
    let (sx, sy, sz) = scale_xyz;
    for (label, val) in [("sx", sx), ("sy", sy), ("sz", sz)] {
        if !val.is_finite() || val.abs() < 1e-9 {
            return Err(PyValueError::new_err(format!(
                "scale_xyz.{label} must be finite and non-zero (|s| >= 1e-9), got {val}"
            )));
        }
    }
    if !gltf_to_source_hu.is_finite() || gltf_to_source_hu < 0.0 {
        return Err(PyValueError::new_err(format!(
            "gltf_to_source_hu must be finite and >= 0.0, got {gltf_to_source_hu}"
        )));
    }

    let (verts_buf, n_verts) = validate_c_buf_2d::<f32>(vertices, 3, "vertices", "float32")?;
    let norms_buf = match normals {
        Some(obj) => {
            let (nbuf, nrows) = validate_c_buf_2d::<f32>(obj, 3, "normals", "float32")?;
            if nrows != n_verts {
                return Err(PyValueError::new_err(format!(
                    "normals rows ({nrows}) must match vertices rows ({n_verts})"
                )));
            }
            Some(nbuf)
        }
        None => None,
    };
    let idx_buf = match indices {
        Some(obj) => {
            let (ibuf, ntris) = validate_c_buf_2d::<i32>(obj, 3, "indices", "int32")?;
            Some((ibuf, ntris))
        }
        None => None,
    };

    let v_ptr = SendSlicePtr(verts_buf.buf_ptr() as *const f32, n_verts * 3);
    let n_ptr = norms_buf
        .as_ref()
        .map(|b| SendSlicePtr(b.buf_ptr() as *const f32, n_verts * 3));
    let i_ptr = idx_buf
        .as_ref()
        .map(|(b, nt)| SendSlicePtr(b.buf_ptr() as *const i32, (*nt) * 3));

    let out = py.detach(move || {
        let v = unsafe { v_ptr.as_slice() };
        let n = n_ptr.as_ref().map(|p| unsafe { p.as_slice() });
        let idx = i_ptr.as_ref().map(|p| unsafe { p.as_slice() });
        scale_normals::transform_mesh_scale_normals_core(
            v,
            n,
            idx,
            [sx, sy, sz],
            gltf_to_source_hu,
        )
    });

    let n_tris = idx_buf.as_ref().map_or(0, |(_, nt)| *nt);
    drop(idx_buf);
    drop(norms_buf);
    drop(verts_buf);

    let out_v = vec_to_numpy_2d(py, &out.vertices, n_verts, 3, "float32")?;
    let out_n: Bound<'py, PyAny> = match out.normals {
        Some(ref data) => vec_to_numpy_2d(py, data, n_verts, 3, "float32")?,
        None => py.None().into_bound(py),
    };
    let out_i: Bound<'py, PyAny> = match out.indices {
        Some(ref data) => vec_to_numpy_2d(py, data, n_tris, 3, "int32")?,
        None => py.None().into_bound(py),
    };

    (
        out_v,
        out_n,
        out_i,
        out.winding_flipped,
        out.degenerate_normals_repaired,
    )
        .into_pyobject(py)
}

/// Fast, exact `f64` 3D convexity & VPhysics hull audit for `COL_*` / `UCX_*` collision submeshes.
///
/// Arguments:
/// - `vertices`: C-contiguous `float64[V, 3]` (also accepts `float32[V, 3]`, promoted to `f64`)
/// - `indices`: C-contiguous `int32[T, 3]`
/// - `hull_tri_offsets`: C-contiguous `uint32[H + 1]`
/// - `max_hulls`: maximum allowed convex parts (default 32)
/// - `coplanar_tol`: coplanarity/convexity tolerance in HU (default 1e-3)
/// - `min_tri_area`: degenerate triangle area cutoff (default 1e-6)
/// - `min_volume`: zero-volume hull cutoff in HU^3 (default 1e-3)
#[pyfunction]
#[pyo3(signature = (vertices, indices, hull_tri_offsets, max_hulls = 32, coplanar_tol = 1e-3, min_tri_area = 1e-6, min_volume = 1e-3))]
#[allow(clippy::too_many_arguments)]
fn audit_convex_collision_hulls<'py>(
    py: Python<'py>,
    vertices: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
    hull_tri_offsets: &Bound<'py, PyAny>,
    max_hulls: usize,
    coplanar_tol: f64,
    min_tri_area: f64,
    min_volume: f64,
) -> PyResult<Bound<'py, PyDict>> {
    if !coplanar_tol.is_finite() || coplanar_tol < 0.0 {
        return Err(PyValueError::new_err("coplanar_tol must be finite and >= 0"));
    }
    if !min_tri_area.is_finite() || min_tri_area < 0.0 {
        return Err(PyValueError::new_err("min_tri_area must be finite and >= 0"));
    }
    if !min_volume.is_finite() || min_volume < 0.0 {
        return Err(PyValueError::new_err("min_volume must be finite and >= 0"));
    }

    // Accept both float64 and float32 vertex buffers; promote float32 -> f64 cleanly.
    let verts_f64_owned: Option<Vec<f64>>;
    let verts_f64_buf: Option<PyBuffer<f64>>;
    let n_verts: usize;
    if let Ok((b64, nv)) = validate_c_buf_2d::<f64>(vertices, 3, "vertices", "float64") {
        verts_f64_buf = Some(b64);
        verts_f64_owned = None;
        n_verts = nv;
    } else if let Ok((b32, nv)) = validate_c_buf_2d::<f32>(vertices, 3, "vertices", "float32") {
        let slice32 = unsafe { std::slice::from_raw_parts(b32.buf_ptr() as *const f32, nv * 3) };
        verts_f64_owned = Some(slice32.iter().map(|&v| v as f64).collect());
        verts_f64_buf = None;
        n_verts = nv;
        drop(b32);
    } else {
        return Err(PyValueError::new_err(
            "vertices must be C-contiguous float64 or float32 with shape (V, 3)",
        ));
    }

    let (idx_buf, n_tris) = validate_c_buf_2d::<i32>(indices, 3, "indices", "int32")?;
    let (off_buf, off_len) =
        validate_c_buf_1d::<u32>(hull_tri_offsets, "hull_tri_offsets", "uint32")?;
    if off_len == 0 {
        return Err(PyValueError::new_err(
            "hull_tri_offsets must contain at least 1 element (H + 1)",
        ));
    }
    let off_slice = unsafe { std::slice::from_raw_parts(off_buf.buf_ptr() as *const u32, off_len) };
    if off_slice[0] != 0 || off_slice[off_len - 1] as usize != n_tris {
        return Err(PyValueError::new_err(format!(
            "hull_tri_offsets must span 0..{n_tris}, got {}..{}",
            off_slice[0],
            off_slice[off_len - 1]
        )));
    }
    for w in off_slice.windows(2) {
        if w[1] < w[0] {
            return Err(PyValueError::new_err("hull_tri_offsets must be non-decreasing"));
        }
    }

    let v_ptr = match (&verts_f64_buf, &verts_f64_owned) {
        (Some(b), _) => SendSlicePtr(b.buf_ptr() as *const f64, n_verts * 3),
        (_, Some(v)) => SendSlicePtr(v.as_ptr(), n_verts * 3),
        _ => unreachable!(),
    };
    let i_ptr = SendSlicePtr(idx_buf.buf_ptr() as *const i32, n_tris * 3);
    let o_ptr = SendSlicePtr(off_buf.buf_ptr() as *const u32, off_len);

    let batch = py.detach(move || {
        let v = unsafe { v_ptr.as_slice() };
        let i = unsafe { i_ptr.as_slice() };
        let o = unsafe { o_ptr.as_slice() };
        convexity::audit_convex_collision_hulls_core(v, i, o, coplanar_tol, min_tri_area, min_volume)
    });

    drop(off_buf);
    drop(idx_buf);
    drop(verts_f64_buf);
    drop(verts_f64_owned);

    let hull_count = batch.hulls.len();
    let exceeds_hull_limit = hull_count > max_hulls;
    let all_convex = hull_count > 0 && batch.hulls.iter().all(|h| h.is_convex);
    let valid_for_vphysics = all_convex && !exceeds_hull_limit;

    let hulls_list = PyList::empty(py);
    let mut non_convex_indices: Vec<u32> = Vec::new();
    let mut zero_volume_indices: Vec<u32> = Vec::new();
    let mut inverted_winding_indices: Vec<u32> = Vec::new();

    for h in &batch.hulls {
        if !h.is_convex {
            non_convex_indices.push(h.hull_index);
        }
        if h.is_zero_volume {
            zero_volume_indices.push(h.hull_index);
        }
        if h.winding_inverted {
            inverted_winding_indices.push(h.hull_index);
        }
        let d = PyDict::new(py);
        d.set_item("hull_index", h.hull_index)?;
        d.set_item("vertex_count", h.vertex_count)?;
        d.set_item("triangle_count", h.triangle_count)?;
        d.set_item("valid_triangle_count", h.valid_triangle_count)?;
        d.set_item("degenerate_triangle_count", h.degenerate_triangle_count)?;
        d.set_item("signed_volume", h.signed_volume)?;
        d.set_item("abs_volume", h.abs_volume)?;
        d.set_item("is_zero_volume", h.is_zero_volume)?;
        d.set_item("winding_inverted", h.winding_inverted)?;
        d.set_item("has_mixed_winding", h.has_mixed_winding)?;
        d.set_item("open_boundary_edges", h.open_boundary_edges)?;
        d.set_item("is_closed", h.is_closed)?;
        d.set_item("max_concavity_hu", h.max_concavity_hu)?;
        d.set_item("is_convex", h.is_convex)?;
        d.set_item("bounds_min", (h.bounds_min[0], h.bounds_min[1], h.bounds_min[2]))?;
        d.set_item("bounds_max", (h.bounds_max[0], h.bounds_max[1], h.bounds_max[2]))?;
        hulls_list.append(d)?;
    }

    let repaired_arr = vec_to_numpy_2d(py, &batch.repaired_indices, n_tris, 3, "int32")?;

    let out = PyDict::new(py);
    out.set_item("hulls", hulls_list)?;
    out.set_item("hull_count", hull_count)?;
    out.set_item("max_hulls", max_hulls)?;
    out.set_item("exceeds_hull_limit", exceeds_hull_limit)?;
    out.set_item("all_convex", all_convex)?;
    out.set_item("valid_for_vphysics", valid_for_vphysics)?;
    out.set_item("non_convex_indices", PyTuple::new(py, non_convex_indices)?)?;
    out.set_item("zero_volume_indices", PyTuple::new(py, zero_volume_indices)?)?;
    out.set_item(
        "inverted_winding_indices",
        PyTuple::new(py, inverted_winding_indices)?,
    )?;
    out.set_item("repaired_indices", repaired_arr)?;
    Ok(out)
}

pub fn register_submodule(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "geometry")?;
    sub.add_function(wrap_pyfunction!(reconstruct_solids_batch, &sub)?)?;
    sub.add_function(wrap_pyfunction!(transform_mesh_scale_normals, &sub)?)?;
    sub.add_function(wrap_pyfunction!(audit_convex_collision_hulls, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("mapire_native.geometry", &sub)?;
    Ok(())
}
