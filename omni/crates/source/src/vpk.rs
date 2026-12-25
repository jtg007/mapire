//! Pure-Rust Valve VPK (v1 and v2) archive reader (Paket 2.5).

use std::collections::BTreeMap;
use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub const VPK_SIGNATURE: u32 = 0x55AA_1234;
const EMBEDDED_ARCHIVE: u16 = 0x7FFF;
const ENTRY_TERMINATOR: u16 = 0xFFFF;

/// Error returned while reading VPK, VMT, VTF, or FGD game assets.
#[derive(Debug)]
pub enum AssetError {
    Io(std::io::Error),
    InvalidFormat(String),
    NotFound(String),
}

impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "asset I/O error: {err}"),
            Self::InvalidFormat(msg) => write!(f, "invalid Source asset format: {msg}"),
            Self::NotFound(msg) => write!(f, "Source asset not found: {msg}"),
        }
    }
}

impl std::error::Error for AssetError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for AssetError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

#[derive(Debug, Clone)]
struct VpkEntry {
    archive_index: u16,
    offset: u32,
    length: u32,
    preload: Vec<u8>,
}

/// Read-only index of one Valve VPK directory (`*_dir.vpk` or single-file `.vpk`).
#[derive(Debug, Clone)]
pub struct VpkDirectory {
    path: PathBuf,
    tree_end: u64,
    entries: BTreeMap<String, VpkEntry>,
}

impl VpkDirectory {
    /// Open and parse a VPK v1 or v2 directory file.
    pub fn open(path: &Path) -> Result<Self, AssetError> {
        let data = fs::read(path)?;
        Self::parse_from_bytes(path.to_path_buf(), &data)
    }

    pub(crate) fn parse_from_bytes(path: PathBuf, data: &[u8]) -> Result<Self, AssetError> {
        if data.len() < 12 {
            return Err(AssetError::InvalidFormat(format!(
                "file too small to be a VPK: {}",
                path.display()
            )));
        }
        let signature = read_u32(data, 0);
        let version = read_u32(data, 4);
        let tree_size = read_u32(data, 8) as usize;
        if signature != VPK_SIGNATURE || (version != 1 && version != 2) {
            return Err(AssetError::InvalidFormat(format!(
                "unsupported VPK header (sig={signature:#x}, version={version}) in {}",
                path.display()
            )));
        }
        let header_size = if version == 1 { 12usize } else { 28usize };
        if data.len() < header_size + tree_size {
            return Err(AssetError::InvalidFormat(format!(
                "truncated VPK directory tree in {}",
                path.display()
            )));
        }

        let mut pos = header_size;
        let tree_end = header_size + tree_size;
        let mut entries = BTreeMap::new();

        while let Some(ext) = read_cstr(data, &mut pos, tree_end)? {
            if ext.is_empty() {
                break;
            }
            while let Some(dir) = read_cstr(data, &mut pos, tree_end)? {
                if dir.is_empty() {
                    break;
                }
                while let Some(name) = read_cstr(data, &mut pos, tree_end)? {
                    if name.is_empty() {
                        break;
                    }
                    if pos + 18 > tree_end {
                        return Err(AssetError::InvalidFormat(format!(
                            "truncated VPK entry in {}",
                            path.display()
                        )));
                    }
                    let _crc = read_u32(data, pos);
                    let preload_bytes = read_u16(data, pos + 4) as usize;
                    let archive_index = read_u16(data, pos + 6);
                    let offset = read_u32(data, pos + 8);
                    let length = read_u32(data, pos + 12);
                    let terminator = read_u16(data, pos + 16);
                    pos += 18;
                    if terminator != ENTRY_TERMINATOR {
                        return Err(AssetError::InvalidFormat(format!(
                            "invalid VPK entry terminator {terminator:#x} in {}",
                            path.display()
                        )));
                    }
                    if pos + preload_bytes > tree_end {
                        return Err(AssetError::InvalidFormat(format!(
                            "truncated VPK preload bytes in {}",
                            path.display()
                        )));
                    }
                    let preload = data[pos..pos + preload_bytes].to_vec();
                    pos += preload_bytes;

                    let key = format_vpk_key(&dir, &name, &ext);
                    entries.insert(
                        key,
                        VpkEntry {
                            archive_index,
                            offset,
                            length,
                            preload,
                        },
                    );
                }
            }
        }

        Ok(Self {
            path,
            tree_end: tree_end as u64,
            entries,
        })
    }

    /// Number of indexed files inside this VPK.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Iterate all lowercase normalized relative paths (`dir/name.ext`) in this VPK.
    pub fn entry_names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Check whether `rel_path` exists in this VPK (case-insensitive, `\` normalized to `/`).
    pub fn contains(&self, rel_path: &str) -> bool {
        self.entries.contains_key(&normalize_vpk_path(rel_path))
    }

    /// Read full bytes of `rel_path` from inline preload + embedded or numbered archive file.
    pub fn read_entry(&self, rel_path: &str) -> Result<Vec<u8>, AssetError> {
        let key = normalize_vpk_path(rel_path);
        let entry = self
            .entries
            .get(&key)
            .ok_or_else(|| AssetError::NotFound(format!("VPK entry `{key}` not found")))?;

        if entry.length == 0 {
            return Ok(entry.preload.clone());
        }

        let (archive_path, file_offset) = if entry.archive_index == EMBEDDED_ARCHIVE {
            (self.path.clone(), self.tree_end + entry.offset as u64)
        } else {
            let archive_name = archive_filename(&self.path, entry.archive_index)?;
            (self.path.with_file_name(archive_name), entry.offset as u64)
        };

        let mut file = File::open(&archive_path)?;
        file.seek(SeekFrom::Start(file_offset))?;
        let mut buf = Vec::with_capacity(entry.preload.len() + entry.length as usize);
        buf.extend_from_slice(&entry.preload);
        let start_len = buf.len();
        buf.resize(start_len + entry.length as usize, 0);
        file.read_exact(&mut buf[start_len..])?;
        Ok(buf)
    }
}

pub(crate) fn normalize_vpk_path(raw: &str) -> String {
    raw.trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase()
}

/// Rejects path traversal (`..`), drive prefixes (`C:`), absolute roots, and NUL bytes before
/// joining an untrusted VMF/VMT/MDL asset path onto loose filesystem directories.
pub(crate) fn is_safe_rel_asset_path(norm: &str) -> bool {
    if norm.is_empty() || norm.contains('\0') || norm.contains(':') {
        return false;
    }
    let mut has_normal = false;
    for comp in Path::new(norm).components() {
        match comp {
            std::path::Component::Normal(_) => has_normal = true,
            _ => return false,
        }
    }
    has_normal
}

fn format_vpk_key(dir: &str, name: &str, ext: &str) -> String {
    let ext_l = ext.to_ascii_lowercase();
    let name_l = name.to_ascii_lowercase();
    if dir == " " || dir.is_empty() {
        format!("{name_l}.{ext_l}")
    } else {
        let dir_l = dir.replace('\\', "/").to_ascii_lowercase();
        format!("{dir_l}/{name_l}.{ext_l}")
    }
}

fn archive_filename(dir_vpk: &Path, archive_index: u16) -> Result<String, AssetError> {
    let fname = dir_vpk
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| AssetError::InvalidFormat("non-UTF-8 VPK filename".to_owned()))?;
    let prefix = fname
        .strip_suffix("_dir.vpk")
        .or_else(|| fname.strip_suffix(".vpk"))
        .unwrap_or(fname);
    Ok(format!("{prefix}_{archive_index:03}.vpk"))
}

fn read_cstr(data: &[u8], pos: &mut usize, limit: usize) -> Result<Option<String>, AssetError> {
    if *pos >= limit {
        return Ok(None);
    }
    let slice = &data[*pos..limit];
    let Some(nul) = slice.iter().position(|&b| b == 0) else {
        return Err(AssetError::InvalidFormat(
            "unterminated VPK directory string".to_owned(),
        ));
    };
    let s = String::from_utf8_lossy(&slice[..nul]).into_owned();
    *pos += nul + 1;
    Ok(Some(s))
}

#[inline]
fn read_u16(data: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([data[off], data[off + 1]])
}

#[inline]
fn read_u32(data: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_reads_synthetic_embedded_vpk_v1() {
        let payload = b"\"LightmappedGeneric\" { \"$basetexture\" \"dev/test\" }";
        let mut tree = Vec::new();
        tree.extend_from_slice(b"vmt\0materials/dev\0test\0");
        tree.extend_from_slice(&0u32.to_le_bytes()); // crc
        tree.extend_from_slice(&0u16.to_le_bytes()); // preload
        tree.extend_from_slice(&EMBEDDED_ARCHIVE.to_le_bytes());
        tree.extend_from_slice(&0u32.to_le_bytes()); // offset from tree_end
        tree.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        tree.extend_from_slice(&ENTRY_TERMINATOR.to_le_bytes());
        tree.extend_from_slice(&[0u8, 0u8, 0u8]); // end name, dir, ext

        let mut vpk_bytes = Vec::new();
        vpk_bytes.extend_from_slice(&VPK_SIGNATURE.to_le_bytes());
        vpk_bytes.extend_from_slice(&1u32.to_le_bytes());
        vpk_bytes.extend_from_slice(&(tree.len() as u32).to_le_bytes());
        vpk_bytes.extend_from_slice(&tree);
        vpk_bytes.extend_from_slice(payload);

        let path = std::env::temp_dir().join(format!("omni_synth_{}.vpk", std::process::id()));
        fs::write(&path, &vpk_bytes).expect("write vpk");
        let dir = VpkDirectory::open(&path).expect("open vpk");
        assert_eq!(dir.len(), 1);
        assert!(dir.contains("MATERIALS\\DEV\\TEST.VMT"));
        let read_back = dir.read_entry("materials/dev/test.vmt").expect("read");
        assert_eq!(read_back, payload);
        let _ = fs::remove_file(&path);
    }
}
