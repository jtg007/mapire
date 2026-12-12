//! PyO3 coarse-grained buffer bindings for `mapire_native.textures`.
//!
//! All entrypoints validate flat C-contiguous `uint8` buffers via Python's Limited API
//! buffer protocol (`PyBuffer<u8>`, available since Python 3.11 / `abi3-py311`) with zero
//! NumPy C-API ABI coupling, and unconditionally detach the Python GIL (`py.detach`)
//! during encoding, resampling, and SSBump synthesis.

mod dxt;
mod pbr;
mod ssbump;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Send wrapper for a validated read-only slice backed by a pinned `PyBuffer<u8>`.
struct SendBytesPtr(*const u8, usize);
unsafe impl Send for SendBytesPtr {}
unsafe impl Sync for SendBytesPtr {}

impl SendBytesPtr {
    #[inline]
    unsafe fn as_slice(&self) -> &[u8] {
        if self.1 == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.0, self.1) }
        }
    }
}

/// Send wrapper for a uniquely-owned writable output `ndarray` buffer allocated inside this call.
struct SendMutBytesPtr(*mut u8, usize);
unsafe impl Send for SendMutBytesPtr {}
unsafe impl Sync for SendMutBytesPtr {}

impl SendMutBytesPtr {
    #[inline]
    unsafe fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.1 == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.0, self.1) }
        }
    }
}

fn validate_u8_image_3d(
    obj: &Bound<'_, PyAny>,
    expected_channels: Option<usize>,
    name: &str,
) -> PyResult<(PyBuffer<u8>, usize, usize, usize)> {
    let buf = PyBuffer::<u8>::get(obj).map_err(|_| {
        PyValueError::new_err(format!("{name} must expose a uint8 buffer (C-contiguous ndarray)"))
    })?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err(format!("{name} must be C-contiguous uint8")));
    }
    if buf.dimensions() != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must be 3D (H, W, C), got {}D",
            buf.dimensions()
        )));
    }
    let shape = buf.shape();
    let h = shape[0];
    let w = shape[1];
    let c = shape[2];
    if h == 0 || w == 0 {
        return Err(PyValueError::new_err(format!(
            "{name} must have positive width and height, got ({h}, {w}, {c})"
        )));
    }
    if let Some(exp_c) = expected_channels {
        if c != exp_c {
            return Err(PyValueError::new_err(format!(
                "{name} must have {exp_c} channels, got shape ({h}, {w}, {c})"
            )));
        }
    } else if c != 3 && c != 4 {
        return Err(PyValueError::new_err(format!(
            "{name} must have 3 (RGB) or 4 (RGBA) channels, got shape ({h}, {w}, {c})"
        )));
    }
    Ok((buf, h, w, c))
}

fn validate_u8_alpha_source(obj: &Bound<'_, PyAny>) -> PyResult<(PyBuffer<u8>, usize, usize, usize)> {
    let buf = PyBuffer::<u8>::get(obj).map_err(|_| {
        PyValueError::new_err("alpha_source must expose a uint8 buffer (C-contiguous ndarray)")
    })?;
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("alpha_source must be C-contiguous uint8"));
    }
    let dims = buf.dimensions();
    let shape = buf.shape();
    let (h, w, c) = match dims {
        2 => (shape[0], shape[1], 1usize),
        3 => (shape[0], shape[1], shape[2]),
        _ => {
            return Err(PyValueError::new_err(format!(
                "alpha_source must be 2D (H, W) or 3D (H, W, C), got {dims}D"
            )));
        }
    };
    if h == 0 || w == 0 || c == 0 {
        return Err(PyValueError::new_err(format!(
            "alpha_source must have non-empty dimensions, got ({h}, {w}, {c})"
        )));
    }
    Ok((buf, h, w, c))
}

/// Allocate a fresh, uniquely-owned C-contiguous `(h, w, c)` `numpy.uint8` array.
fn alloc_numpy_u8_3d<'py>(
    py: Python<'py>,
    h: usize,
    w: usize,
    c: usize,
) -> PyResult<(Bound<'py, PyAny>, PyBuffer<u8>)> {
    let np = py.import("numpy")?;
    let dtype = np.getattr("uint8")?;
    let arr = np.call_method1("empty", ((h, w, c), dtype))?;
    let buf = PyBuffer::<u8>::get(&arr)?;
    if !buf.is_c_contiguous() || buf.readonly() {
        return Err(PyValueError::new_err("allocated numpy output buffer is not writable C-contiguous"));
    }
    Ok((arr, buf))
}

#[pyfunction]
fn encode_dxt1<'py>(py: Python<'py>, rgb: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    let (buf, h, w, _c) = validate_u8_image_3d(rgb, Some(3), "rgb")?;
    let total_len = dxt::dxt_mip_bytes(w, h, 8);
    let src_ptr = SendBytesPtr(buf.buf_ptr() as *const u8, buf.len_bytes());

    let out = PyBytes::new_with(py, total_len, |dst| {
        py.detach(|| {
            let src = unsafe { src_ptr.as_slice() };
            dxt::encode_dxt1_u8_into(src, w, h, dst);
        });
        Ok(())
    })?;
    drop(buf);
    Ok(out)
}

#[pyfunction]
fn encode_dxt5<'py>(py: Python<'py>, rgba: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyBytes>> {
    let (buf, h, w, _c) = validate_u8_image_3d(rgba, Some(4), "rgba")?;
    let total_len = dxt::dxt_mip_bytes(w, h, 16);
    let src_ptr = SendBytesPtr(buf.buf_ptr() as *const u8, buf.len_bytes());

    let out = PyBytes::new_with(py, total_len, |dst| {
        py.detach(|| {
            let src = unsafe { src_ptr.as_slice() };
            dxt::encode_dxt5_u8_into(src, w, h, dst);
        });
        Ok(())
    })?;
    drop(buf);
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (rgb, flags = dxt::DEFAULT_DXT1_FLAGS, lowres_max = 16, normal_map = false))]
fn encode_vtf_dxt1_mipmapped<'py>(
    py: Python<'py>,
    rgb: &Bound<'py, PyAny>,
    flags: u32,
    lowres_max: usize,
    normal_map: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let (buf, h, w, _c) = validate_u8_image_3d(rgb, Some(3), "rgb")?;
    if !dxt::is_power_of_two_nonzero(w) || !dxt::is_power_of_two_nonzero(h) {
        return Err(PyValueError::new_err(format!(
            "VTF DXT1 requires power-of-two RGB dimensions, got ({h}, {w}, 3)"
        )));
    }
    let (total_len, _, _) = dxt::compute_vtf_layout(w, h, dxt::VTF_FMT_DXT1, lowres_max);
    let src_ptr = SendBytesPtr(buf.buf_ptr() as *const u8, buf.len_bytes());

    let out = PyBytes::new_with(py, total_len, |dst| {
        py.detach(|| {
            let src = unsafe { src_ptr.as_slice() };
            dxt::encode_vtf_dxt1_mipmapped_into(src, w, h, flags, lowres_max, normal_map, dst);
        });
        Ok(())
    })?;
    drop(buf);
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (rgba, flags = dxt::DEFAULT_DXT5_FLAGS, premul_alpha = true, lowres_max = 16, normal_map = false))]
fn encode_vtf_dxt5_mipmapped<'py>(
    py: Python<'py>,
    rgba: &Bound<'py, PyAny>,
    flags: u32,
    premul_alpha: bool,
    lowres_max: usize,
    normal_map: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let (buf, h, w, _c) = validate_u8_image_3d(rgba, Some(4), "rgba")?;
    if !dxt::is_power_of_two_nonzero(w) || !dxt::is_power_of_two_nonzero(h) {
        return Err(PyValueError::new_err(format!(
            "VTF DXT5 requires power-of-two RGBA dimensions, got ({h}, {w}, 4)"
        )));
    }
    let (total_len, _, _) = dxt::compute_vtf_layout(w, h, dxt::VTF_FMT_DXT5, lowres_max);
    let src_ptr = SendBytesPtr(buf.buf_ptr() as *const u8, buf.len_bytes());

    let out = PyBytes::new_with(py, total_len, |dst| {
        py.detach(|| {
            let src = unsafe { src_ptr.as_slice() };
            dxt::encode_vtf_dxt5_mipmapped_into(
                src,
                w,
                h,
                flags,
                premul_alpha,
                lowres_max,
                normal_map,
                dst,
            );
        });
        Ok(())
    })?;
    drop(buf);
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (rgba, flags = dxt::DEFAULT_BGRA8888_FLAGS))]
fn encode_vtf_bgra8888_mipmapped<'py>(
    py: Python<'py>,
    rgba: &Bound<'py, PyAny>,
    flags: u32,
) -> PyResult<Bound<'py, PyBytes>> {
    let (buf, h, w, _c) = validate_u8_image_3d(rgba, Some(4), "rgba")?;
    if !dxt::is_power_of_two_nonzero(w) || !dxt::is_power_of_two_nonzero(h) {
        return Err(PyValueError::new_err(format!(
            "VTF BGRA8888 requires power-of-two RGBA dimensions, got ({h}, {w}, 4)"
        )));
    }
    let (total_len, _, _) = dxt::compute_vtf_layout(w, h, dxt::VTF_FMT_BGRA8888, 0);
    let src_ptr = SendBytesPtr(buf.buf_ptr() as *const u8, buf.len_bytes());

    let out = PyBytes::new_with(py, total_len, |dst| {
        py.detach(|| {
            let src = unsafe { src_ptr.as_slice() };
            dxt::encode_vtf_bgra8888_mipmapped_into(src, w, h, flags, dst);
        });
        Ok(())
    })?;
    drop(buf);
    Ok(out)
}

#[pyfunction]
#[pyo3(signature = (
    image,
    max_dim = 1024,
    invert_green = false,
    renormalize_normal = false,
    alpha_source = None,
    alpha_channel_index = 0,
    invert_alpha = false,
    metallic_lift = 0.0
))]
#[allow(clippy::too_many_arguments)]
fn prepare_pbr_texture<'py>(
    py: Python<'py>,
    image: &Bound<'py, PyAny>,
    max_dim: usize,
    invert_green: bool,
    renormalize_normal: bool,
    alpha_source: Option<&Bound<'py, PyAny>>,
    alpha_channel_index: usize,
    invert_alpha: bool,
    metallic_lift: f32,
) -> PyResult<Bound<'py, PyAny>> {
    let (in_buf, in_h, in_w, in_c) = validate_u8_image_3d(image, None, "image")?;
    let out_h = pbr::nearest_pot_capped(in_h, max_dim);
    let out_w = pbr::nearest_pot_capped(in_w, max_dim);

    let alpha_validated = match alpha_source {
        Some(obj) => {
            let (abuf, ah, aw, ac) = validate_u8_alpha_source(obj)?;
            if alpha_channel_index >= ac {
                return Err(PyValueError::new_err(format!(
                    "alpha_channel_index {alpha_channel_index} out of bounds for alpha_source with {ac} channels"
                )));
            }
            Some((abuf, ah, aw, ac))
        }
        None => None,
    };

    let (out_arr, out_buf) = alloc_numpy_u8_3d(py, out_h, out_w, 4)?;
    let src_ptr = SendBytesPtr(in_buf.buf_ptr() as *const u8, in_buf.len_bytes());
    let alpha_ptr = alpha_validated
        .as_ref()
        .map(|(abuf, ah, aw, ac)| (SendBytesPtr(abuf.buf_ptr() as *const u8, abuf.len_bytes()), *aw, *ah, *ac));
    let mut dst_ptr = SendMutBytesPtr(out_buf.buf_ptr() as *mut u8, out_buf.len_bytes());

    py.detach(|| {
        let src_slice = unsafe { src_ptr.as_slice() };
        let dst_slice = unsafe { dst_ptr.as_mut_slice() };
        let alpha_arg = alpha_ptr
            .as_ref()
            .map(|(p, aw, ah, ac)| (unsafe { p.as_slice() }, *aw, *ah, *ac, alpha_channel_index));
        pbr::prepare_pbr_texture_into(
            src_slice,
            in_w,
            in_h,
            in_c,
            out_w,
            out_h,
            invert_green,
            renormalize_normal,
            alpha_arg,
            invert_alpha,
            metallic_lift,
            dst_slice,
        );
    });

    drop(out_buf);
    drop(alpha_validated);
    drop(in_buf);
    Ok(out_arr)
}

#[pyfunction]
#[pyo3(signature = (rgb, strength = 2.4, ao_strength = 0.22, out_size = 1024))]
fn compute_ssbump_from_albedo<'py>(
    py: Python<'py>,
    rgb: &Bound<'py, PyAny>,
    strength: f32,
    ao_strength: f32,
    out_size: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let (in_buf, in_h, in_w, _in_c) = validate_u8_image_3d(rgb, Some(3), "rgb")?;
    if in_h != in_w || !dxt::is_power_of_two_nonzero(in_h) {
        return Err(PyValueError::new_err(format!(
            "compute_ssbump_from_albedo requires a square power-of-two RGB image, got ({in_h}, {in_w}, 3)"
        )));
    }
    let size = ssbump::ssbump_output_size(in_h, out_size);
    let (out_arr, out_buf) = alloc_numpy_u8_3d(py, size, size, 3)?;
    let src_ptr = SendBytesPtr(in_buf.buf_ptr() as *const u8, in_buf.len_bytes());
    let mut dst_ptr = SendMutBytesPtr(out_buf.buf_ptr() as *mut u8, out_buf.len_bytes());

    py.detach(|| {
        let src_slice = unsafe { src_ptr.as_slice() };
        let dst_slice = unsafe { dst_ptr.as_mut_slice() };
        ssbump::compute_ssbump_from_albedo_into(src_slice, in_h, strength, ao_strength, out_size, dst_slice);
    });

    drop(out_buf);
    drop(in_buf);
    Ok(out_arr)
}

pub fn register_submodule(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "textures")?;
    sub.add_function(wrap_pyfunction!(encode_dxt1, &sub)?)?;
    sub.add_function(wrap_pyfunction!(encode_dxt5, &sub)?)?;
    sub.add_function(wrap_pyfunction!(encode_vtf_dxt1_mipmapped, &sub)?)?;
    sub.add_function(wrap_pyfunction!(encode_vtf_dxt5_mipmapped, &sub)?)?;
    sub.add_function(wrap_pyfunction!(encode_vtf_bgra8888_mipmapped, &sub)?)?;
    sub.add_function(wrap_pyfunction!(prepare_pbr_texture, &sub)?)?;
    sub.add_function(wrap_pyfunction!(compute_ssbump_from_albedo, &sub)?)?;
    parent.add_submodule(&sub)?;
    // Allow both `mapire_native.textures` attribute access and `import mapire_native.textures`.
    py.import("sys")?
        .getattr("modules")?
        .set_item("mapire_native.textures", &sub)?;
    Ok(())
}
