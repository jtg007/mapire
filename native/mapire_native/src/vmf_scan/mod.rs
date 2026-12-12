//! PyO3 bindings for `mapire_native.vmf_scan`.
//!
//! Exposes:
//! - `NativeVmfTree` (`#[pyclass(frozen)]`): flat, arena-backed parsed VMF syntax tree
//!   for zero-overhead lazy traversal and exact 1-based line/column span queries.
//! - `parse_vmf_tree(text)`: GIL-detached streaming VMF parser returning `(tree, error_diag)`.
//! - `tokenize_vmf_raw(text)`: GIL-detached fast tokenizer returning flat token spans or error.
//! - `patch_world_solid_visgroups(text, targets)`: GIL-detached single-pass streaming
//!   visgroup patcher delivering 100% byte-identical output to the Python reference.

mod parser;
mod visgroup_patch;

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};

use parser::{
    decode_token_value, parse_raw_tree, token_type_name, tokenize_raw, ParseErrorDiag,
    VmfTreeData, ENTRY_BLOCK_BIT, ENTRY_INDEX_MASK,
};
use visgroup_patch::patch_world_solid_visgroups_str;

/// Send wrapper for a pinned UTF-8 `&str` backed by an immutable Python `str` kept alive
/// on the caller stack while the GIL is detached.
struct SendStrPtr(*const u8, usize);
unsafe impl Send for SendStrPtr {}
unsafe impl Sync for SendStrPtr {}

impl SendStrPtr {
    #[inline]
    unsafe fn as_str(&self) -> &str {
        if self.1 == 0 {
            ""
        } else {
            let slice = unsafe { std::slice::from_raw_parts(self.0, self.1) };
            unsafe { std::str::from_utf8_unchecked(slice) }
        }
    }
}

fn diag_to_py<'py>(py: Python<'py>, diag: ParseErrorDiag) -> PyResult<Bound<'py, PyTuple>> {
    let section = PyTuple::new(py, diag.section)?;
    (
        diag.code,
        diag.message,
        diag.line,
        diag.column,
        diag.token_type,
        diag.token_value,
        section,
    )
        .into_pyobject(py)
}

/// Immutable, thread-safe flat-arena VMF raw syntax tree stored in Rust memory.
#[pyclass(frozen)]
pub struct NativeVmfTree {
    data: Arc<VmfTreeData>,
}

#[pymethods]
impl NativeVmfTree {
    #[inline]
    fn root_span(&self) -> (u32, u32, u32, u32) {
        (
            self.data.root_start.line,
            self.data.root_start.col,
            self.data.root_end.line,
            self.data.root_end.col,
        )
    }

    fn root_entry_refs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let start = self.data.root_entries_start as usize;
        let end = start + self.data.root_entries_len as usize;
        let slice = &self.data.flat_entries[start..end];
        let list = PyList::empty(py);
        for &e in slice {
            let is_blk = (e & ENTRY_BLOCK_BIT) != 0;
            let idx = (e & ENTRY_INDEX_MASK) as usize;
            list.append((is_blk, idx))?;
        }
        Ok(list)
    }

    fn root_block_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let start = self.data.root_entries_start as usize;
        let end = start + self.data.root_entries_len as usize;
        let list = PyList::empty(py);
        for &e in &self.data.flat_entries[start..end] {
            if (e & ENTRY_BLOCK_BIT) != 0 {
                list.append((e & ENTRY_INDEX_MASK) as usize)?;
            }
        }
        Ok(list)
    }

    fn root_prop_indices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let start = self.data.root_entries_start as usize;
        let end = start + self.data.root_entries_len as usize;
        let list = PyList::empty(py);
        for &e in &self.data.flat_entries[start..end] {
            if (e & ENTRY_BLOCK_BIT) == 0 {
                list.append(e as usize)?;
            }
        }
        Ok(list)
    }

    fn block_name<'py>(&self, py: Python<'py>, idx: usize) -> PyResult<Bound<'py, PyString>> {
        let blk = self
            .data
            .blocks
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("block index out of range"))?;
        let decoded = decode_token_value(
            &self.data.source,
            blk.name_byte_start,
            blk.name_byte_end,
            blk.name_flags,
        );
        Ok(PyString::new(py, &decoded))
    }

    fn block_raw_name<'py>(&self, py: Python<'py>, idx: usize) -> PyResult<Bound<'py, PyString>> {
        let blk = self
            .data
            .blocks
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("block index out of range"))?;
        Ok(PyString::new(
            py,
            &self.data.source[blk.name_byte_start as usize..blk.name_byte_end as usize],
        ))
    }

    fn block_spans(&self, idx: usize) -> PyResult<(u32, u32, u32, u32, u32, u32, u32)> {
        let blk = self
            .data
            .blocks
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("block index out of range"))?;
        Ok((
            blk.name_line,
            blk.name_start_col,
            blk.name_end_col,
            blk.open_line,
            blk.open_col,
            blk.close_line,
            blk.close_col,
        ))
    }

    fn block_entry_refs<'py>(&self, py: Python<'py>, idx: usize) -> PyResult<Bound<'py, PyList>> {
        let blk = self
            .data
            .blocks
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("block index out of range"))?;
        let start = blk.entries_start as usize;
        let end = start + blk.entries_len as usize;
        let list = PyList::empty(py);
        for &e in &self.data.flat_entries[start..end] {
            let is_blk = (e & ENTRY_BLOCK_BIT) != 0;
            let child_idx = (e & ENTRY_INDEX_MASK) as usize;
            list.append((is_blk, child_idx))?;
        }
        Ok(list)
    }

    fn block_block_indices<'py>(
        &self,
        py: Python<'py>,
        idx: usize,
    ) -> PyResult<Bound<'py, PyList>> {
        let blk = self
            .data
            .blocks
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("block index out of range"))?;
        let start = blk.entries_start as usize;
        let end = start + blk.entries_len as usize;
        let list = PyList::empty(py);
        for &e in &self.data.flat_entries[start..end] {
            if (e & ENTRY_BLOCK_BIT) != 0 {
                list.append((e & ENTRY_INDEX_MASK) as usize)?;
            }
        }
        Ok(list)
    }

    fn block_prop_indices<'py>(
        &self,
        py: Python<'py>,
        idx: usize,
    ) -> PyResult<Bound<'py, PyList>> {
        let blk = self
            .data
            .blocks
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("block index out of range"))?;
        let start = blk.entries_start as usize;
        let end = start + blk.entries_len as usize;
        let list = PyList::empty(py);
        for &e in &self.data.flat_entries[start..end] {
            if (e & ENTRY_BLOCK_BIT) == 0 {
                list.append(e as usize)?;
            }
        }
        Ok(list)
    }

    fn prop_key<'py>(&self, py: Python<'py>, idx: usize) -> PyResult<Bound<'py, PyString>> {
        let p = self
            .data
            .props
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("property index out of range"))?;
        let decoded = decode_token_value(
            &self.data.source,
            p.key_byte_start,
            p.key_byte_end,
            p.key_flags,
        );
        Ok(PyString::new(py, &decoded))
    }

    fn prop_value<'py>(&self, py: Python<'py>, idx: usize) -> PyResult<Bound<'py, PyString>> {
        let p = self
            .data
            .props
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("property index out of range"))?;
        let decoded = decode_token_value(
            &self.data.source,
            p.val_byte_start,
            p.val_byte_end,
            p.val_flags,
        );
        Ok(PyString::new(py, &decoded))
    }

    fn prop_raw_key<'py>(&self, py: Python<'py>, idx: usize) -> PyResult<Bound<'py, PyString>> {
        let p = self
            .data
            .props
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("property index out of range"))?;
        Ok(PyString::new(
            py,
            &self.data.source[p.key_byte_start as usize..p.key_byte_end as usize],
        ))
    }

    fn prop_raw_value<'py>(&self, py: Python<'py>, idx: usize) -> PyResult<Bound<'py, PyString>> {
        let p = self
            .data
            .props
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("property index out of range"))?;
        Ok(PyString::new(
            py,
            &self.data.source[p.val_byte_start as usize..p.val_byte_end as usize],
        ))
    }

    fn prop_spans(&self, idx: usize) -> PyResult<(u32, u32, u32, u32, u32, u32)> {
        let p = self
            .data
            .props
            .get(idx)
            .ok_or_else(|| PyIndexError::new_err("property index out of range"))?;
        Ok((
            p.key_line,
            p.key_start_col,
            p.key_end_col,
            p.val_line,
            p.val_start_col,
            p.val_end_col,
        ))
    }

    #[inline]
    fn block_count(&self) -> usize {
        self.data.blocks.len()
    }

    #[inline]
    fn prop_count(&self) -> usize {
        self.data.props.len()
    }

    fn doc_eq(&self, py: Python<'_>, other: &NativeVmfTree) -> bool {
        if Arc::ptr_eq(&self.data, &other.data) {
            return true;
        }
        let a = Arc::clone(&self.data);
        let b = Arc::clone(&other.data);
        py.detach(move || a.doc_eq(&b))
    }

    fn block_eq(&self, py: Python<'_>, a_idx: usize, other: &NativeVmfTree, b_idx: usize) -> bool {
        if Arc::ptr_eq(&self.data, &other.data) && a_idx == b_idx {
            return true;
        }
        if a_idx >= self.data.blocks.len() || b_idx >= other.data.blocks.len() {
            return false;
        }
        let a = Arc::clone(&self.data);
        let b = Arc::clone(&other.data);
        py.detach(move || a.block_eq(a_idx, &b, b_idx))
    }

    fn prop_eq(&self, a_idx: usize, other: &NativeVmfTree, b_idx: usize) -> bool {
        if Arc::ptr_eq(&self.data, &other.data) && a_idx == b_idx {
            return true;
        }
        if a_idx >= self.data.props.len() || b_idx >= other.data.props.len() {
            return false;
        }
        self.data.prop_eq(a_idx, &other.data, b_idx)
    }
}

/// Parse VMF text into a GIL-detached flat-arena `NativeVmfTree`.
///
/// Returns `(tree, None)` on success or `(None, diagnostic_tuple)` on syntax error.
#[pyfunction]
fn parse_vmf_tree<'py>(
    py: Python<'py>,
    text: &Bound<'py, PyString>,
) -> PyResult<(Option<Py<NativeVmfTree>>, Option<Bound<'py, PyTuple>>)> {
    let s = text.to_str()?;
    let ptr = SendStrPtr(s.as_ptr(), s.len());
    let result = py.detach(move || {
        let src = unsafe { ptr.as_str() };
        parse_raw_tree(src)
    });
    match result {
        Ok(tree) => {
            let obj = Py::new(
                py,
                NativeVmfTree {
                    data: Arc::new(tree),
                },
            )?;
            Ok((Some(obj), None))
        }
        Err(diag) => Ok((None, Some(diag_to_py(py, diag)?))),
    }
}

/// Tokenize VMF text in a GIL-detached pass, returning `(tokens_list, None)` or `(None, diag)`.
///
/// Each token item is `(token_type_str, decoded_value, raw_text, line, start_col, end_col)`.
#[pyfunction]
fn tokenize_vmf_raw<'py>(
    py: Python<'py>,
    text: &Bound<'py, PyString>,
) -> PyResult<(Option<Bound<'py, PyList>>, Option<Bound<'py, PyTuple>>)> {
    let s = text.to_str()?;
    let ptr = SendStrPtr(s.as_ptr(), s.len());
    let result = py.detach(move || {
        let src = unsafe { ptr.as_str() };
        tokenize_raw(src)
    });
    match result {
        Ok(tokens) => {
            let list = PyList::empty(py);
            for tok in tokens {
                let kind_name = token_type_name(tok.kind);
                let raw = &s[tok.byte_start as usize..tok.byte_end as usize];
                let val = decode_token_value(s, tok.byte_start, tok.byte_end, tok.flags);
                list.append((
                    kind_name,
                    val.as_ref(),
                    raw,
                    tok.line,
                    tok.start_col,
                    tok.end_col,
                ))?;
            }
            Ok((Some(list), None))
        }
        Err(diag) => Ok((None, Some(diag_to_py(py, diag)?))),
    }
}

/// Streaming, GIL-detached worldspawn-solid visgroup patcher.
///
/// `targets` is a sequence of `(solid_id, [visgroup_id_str, ...])` pairs.
/// Returns `None` if no edits were needed, or the patched UTF-8 string (100% byte-identical
/// to `source/vmf_scene/srctools_adapter.py::ensure_world_solid_visgroups`).
#[pyfunction]
fn patch_world_solid_visgroups<'py>(
    py: Python<'py>,
    vmf_text: &Bound<'py, PyString>,
    targets: Vec<(i64, Vec<String>)>,
) -> PyResult<Option<Bound<'py, PyString>>> {
    if targets.is_empty() {
        return Ok(None);
    }
    let s = vmf_text.to_str()?;
    let ptr = SendStrPtr(s.as_ptr(), s.len());
    let patched = py.detach(move || {
        let mut map: BTreeMap<i64, Vec<String>> = BTreeMap::new();
        for (sid, vgs) in targets {
            if !vgs.is_empty() {
                map.insert(sid, vgs);
            }
        }
        let src = unsafe { ptr.as_str() };
        patch_world_solid_visgroups_str(src, &map)
    });
    Ok(patched.map(|out| PyString::new(py, &out)))
}

pub fn register_submodule(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let sub = PyModule::new(py, "vmf_scan")?;
    sub.add_class::<NativeVmfTree>()?;
    sub.add_function(wrap_pyfunction!(parse_vmf_tree, &sub)?)?;
    sub.add_function(wrap_pyfunction!(tokenize_vmf_raw, &sub)?)?;
    sub.add_function(wrap_pyfunction!(patch_world_solid_visgroups, &sub)?)?;
    parent.add_submodule(&sub)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item("mapire_native.vmf_scan", &sub)?;
    Ok(())
}
