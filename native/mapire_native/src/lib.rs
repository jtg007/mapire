//! Native Rust extension module (`mapire_native`) for Mapire.
//!
//! Built with PyO3 `abi3-py311` so a single compiled wheel supports Python 3.11+
//! across Windows (MSVC x64) and Linux (glibc 2.35+ x86_64).

mod geometry;
mod spatial;
mod textures;
mod vmf_scan;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

/// Monotonic binary ABI contract checked by `core.native_backend`.
pub const ABI_VERSION: u32 = 1;

/// Submodule capabilities compiled into this build of `mapire_native`.
pub const CAPABILITIES: &[&str] = &["textures", "vmf_scan", "geometry", "spatial"];

#[cfg(debug_assertions)]
const BUILD_PROFILE: &str = "debug";
#[cfg(not(debug_assertions))]
const BUILD_PROFILE: &str = "release";

/// Return structured runtime & ABI metadata for diagnostics (`--doctor`, smoke checks).
#[pyfunction]
fn backend_info<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let info = PyDict::new(py);
    info.set_item("name", "mapire_native")?;
    info.set_item("version", env!("CARGO_PKG_VERSION"))?;
    info.set_item("abi_version", ABI_VERSION)?;
    info.set_item("abi3", "py311")?;
    info.set_item("profile", BUILD_PROFILE)?;
    info.set_item("target_os", std::env::consts::OS)?;
    info.set_item("target_arch", std::env::consts::ARCH)?;
    info.set_item("capabilities", PyTuple::new(py, CAPABILITIES)?)?;
    Ok(info)
}

/// Lightweight native ABI and GIL-release health check.
#[pyfunction]
fn self_test(py: Python<'_>) -> bool {
    // Exercise GIL detach/re-attach cleanly across Python 3.11+ limited API.
    let probe: u32 = py.detach(|| ABI_VERSION.wrapping_mul(17) ^ 0x5A5A);
    probe == (ABI_VERSION.wrapping_mul(17) ^ 0x5A5A)
}

#[pymodule]
fn mapire_native(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("ABI_VERSION", ABI_VERSION)?;
    m.add("BUILD_PROFILE", BUILD_PROFILE)?;
    m.add("CAPABILITIES", PyTuple::new(py, CAPABILITIES)?)?;
    m.add_function(wrap_pyfunction!(backend_info, m)?)?;
    m.add_function(wrap_pyfunction!(self_test, m)?)?;
    textures::register_submodule(py, m)?;
    vmf_scan::register_submodule(py, m)?;
    geometry::register_submodule(py, m)?;
    spatial::register_submodule(py, m)?;
    Ok(())
}
