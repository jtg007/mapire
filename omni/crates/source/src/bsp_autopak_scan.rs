//! Official VPK/engine content index, custom-root discovery, VMT reference extractor,
//! and filesystem helpers for [`crate::bsp_autopak`] (Paket 3.3).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::vpk::{AssetError, VpkDirectory, normalize_vpk_path};

static ATOMIC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const VMT_TEXTURE_KEYS: &[&str] = &[
    "$basetexture",
    "$basetexture2",
    "$bumpmap",
    "$bumpmap2",
    "$normalmap",
    "$normalmap2",
    "$detail",
    "$detail2",
    "$detailtexture",
    "$envmap",
    "$envmapmask",
    "$blendmodulatetexture",
    "$dudvmap",
    "$selfillummask",
    "$phongexponenttexture",
    "$lightwarptexture",
    "$ambientoccltexture",
    "$hdrbasetexture",
    "$hdrcompressedtexture",
    "$iris",
    "$corneatexture",
    "$texture2",
    "$refracttinttexture",
    "$flowmap",
    "$flow_noise_texture",
];

const VMT_MATERIAL_KEYS: &[&str] = &[
    "include",
    "$fallbackmaterial",
    "$bottommaterial",
    "$underwateroverlay",
    "$crackmaterial",
    "$material",
    "$modelmaterial",
];

pub(crate) struct OfficialContent {
    vpks: Vec<VpkDirectory>,
    loose_roots: Vec<PathBuf>,
}

impl OfficialContent {
    pub(crate) fn load(game_dir: &Path) -> Result<Self, AssetError> {
        let engine_root = game_dir.parent().unwrap_or(game_dir);
        let mut vpk_paths: Vec<PathBuf> = Vec::new();
        let mut loose_roots: Vec<PathBuf> = Vec::new();

        if let Ok(entries) = fs::read_dir(game_dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().ends_with("_dir.vpk"))
                {
                    vpk_paths.push(p);
                }
            }
        }
        vpk_paths.sort();

        if let Ok(raw) = fs::read(game_dir.join("gameinfo.txt")) {
            let text = String::from_utf8_lossy(&raw);
            for raw_line in text.lines() {
                let code = raw_line.split("//").next().unwrap_or("");
                let (base, rest) = if let Some(idx) = code.find("|gameinfo_path|") {
                    (game_dir, &code[idx + "|gameinfo_path|".len()..])
                } else if let Some(idx) = code.find("|all_source_engine_paths|") {
                    (
                        engine_root,
                        &code[idx + "|all_source_engine_paths|".len()..],
                    )
                } else {
                    continue;
                };
                let token = rest
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_matches('"')
                    .replace('\\', "/");
                if token.is_empty() || token.contains('*') {
                    continue;
                }
                let mut target = base.join(&token);
                if target
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("vpk"))
                {
                    if !target
                        .file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| n.to_ascii_lowercase().ends_with("_dir.vpk"))
                        && let Some(stem) = target.file_stem().and_then(|s| s.to_str())
                    {
                        let dir_vpk = target.with_file_name(format!("{stem}_dir.vpk"));
                        if dir_vpk.is_file() {
                            target = dir_vpk;
                        }
                    }
                    if target.is_file() && !vpk_paths.contains(&target) {
                        vpk_paths.push(target);
                    }
                } else if base == engine_root && target.is_dir() && !loose_roots.contains(&target) {
                    loose_roots.push(target);
                }
            }
        }

        let vpks = vpk_paths
            .into_iter()
            .filter_map(|p| VpkDirectory::open(&p).ok())
            .collect();
        Ok(Self { vpks, loose_roots })
    }

    pub(crate) fn contains(&self, rel: &str) -> bool {
        if self.vpks.iter().any(|v| v.contains(rel)) {
            return true;
        }
        self.loose_roots
            .iter()
            .any(|root| resolve_existing_file(root, rel).is_some())
    }
}

pub(crate) enum CustomAssetSource {
    Dir(PathBuf),
    Vpk(VpkDirectory),
}

impl CustomAssetSource {
    pub(crate) fn read_if_present(&self, rel: &str) -> Result<Option<Vec<u8>>, String> {
        match self {
            Self::Dir(root) => match resolve_existing_file(root, rel) {
                Some(path) => fs::read(&path)
                    .map(Some)
                    .map_err(|err| format!("cannot read custom asset `{}`: {err}", path.display())),
                None => Ok(None),
            },
            Self::Vpk(vpk) => {
                if !vpk.contains(rel) {
                    return Ok(None);
                }
                vpk.read_entry(rel)
                    .map(Some)
                    .map_err(|err| format!("cannot read custom VPK entry `{rel}`: {err}"))
            }
        }
    }

    pub(crate) fn contains(&self, rel: &str) -> bool {
        match self {
            Self::Dir(root) => resolve_existing_file(root, rel).is_some(),
            Self::Vpk(vpk) => vpk.contains(rel),
        }
    }
}

/// Discovers custom asset sources in exact Empires `gameinfo.txt` precedence:
/// `custom/*` (folders & `.vpk`) -> loose `game_dir` -> `mappacks/*` (folders & `.vpk`) -> `download`.
pub(crate) fn discover_game_custom_sources(game_dir: &Path) -> Vec<CustomAssetSource> {
    let mut sources = Vec::new();
    let mut seen_dirs: Vec<PathBuf> = Vec::new();
    let mut seen_vpks: Vec<PathBuf> = Vec::new();

    let push_sub = |sub: &str,
                    sources: &mut Vec<CustomAssetSource>,
                    seen_dirs: &mut Vec<PathBuf>,
                    seen_vpks: &mut Vec<PathBuf>| {
        let dir = game_dir.join(sub);
        if let Ok(entries) = fs::read_dir(&dir) {
            let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            children.sort();
            for child in children {
                if child.is_dir() && !seen_dirs.contains(&child) {
                    seen_dirs.push(child.clone());
                    sources.push(CustomAssetSource::Dir(child));
                } else if child.is_file()
                    && child
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("vpk"))
                    && !seen_vpks.contains(&child)
                    && let Ok(vpk) = VpkDirectory::open(&child)
                {
                    seen_vpks.push(child);
                    sources.push(CustomAssetSource::Vpk(vpk));
                }
            }
        }
    };

    push_sub("custom", &mut sources, &mut seen_dirs, &mut seen_vpks);
    if game_dir.is_dir() {
        seen_dirs.push(game_dir.to_path_buf());
        sources.push(CustomAssetSource::Dir(game_dir.to_path_buf()));
    }
    push_sub("mappacks", &mut sources, &mut seen_dirs, &mut seen_vpks);
    let download = game_dir.join("download");
    if download.is_dir() && !seen_dirs.contains(&download) {
        sources.push(CustomAssetSource::Dir(download));
    }
    sources
}

enum VmtTok {
    Word(String),
    LBrace,
    RBrace,
}

/// Extracts all referenced `(textures, materials)` from VMT KeyValues text (for Auto-Pakfile).
pub fn extract_vmt_asset_refs(vmt_text: &str) -> (Vec<String>, Vec<String>) {
    let mut textures = Vec::new();
    let mut materials = Vec::new();
    let mut tokens: Vec<VmtTok> = Vec::new();

    for raw_line in vmt_text.lines() {
        let line = raw_line.split("//").next().unwrap_or("");
        tokenize_vmt_line(line, &mut tokens);
    }

    let mut i = 0;
    while i < tokens.len() {
        match (&tokens[i], tokens.get(i + 1)) {
            (VmtTok::Word(key), Some(VmtTok::LBrace)) if key.eq_ignore_ascii_case("proxies") => {
                i += 2;
                let mut depth = 1usize;
                while i < tokens.len() && depth > 0 {
                    match tokens[i] {
                        VmtTok::LBrace => depth += 1,
                        VmtTok::RBrace => depth -= 1,
                        VmtTok::Word(_) => {}
                    }
                    i += 1;
                }
            }
            (VmtTok::Word(key), Some(VmtTok::Word(val))) => {
                let low_k = key.to_ascii_lowercase();
                if VMT_MATERIAL_KEYS.contains(&low_k.as_str()) {
                    let m = normalize_material_name(val);
                    if !m.is_empty() {
                        materials.push(m);
                    }
                } else if VMT_TEXTURE_KEYS.contains(&low_k.as_str()) {
                    let t = normalize_texture_name(val);
                    if !t.is_empty()
                        && !t.starts_with("_rt_")
                        && !t.starts_with('$')
                        && t != "env_cubemap"
                    {
                        textures.push(t);
                    }
                }
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }
    (textures, materials)
}

fn tokenize_vmt_line(line: &str, out: &mut Vec<VmtTok>) {
    let chars: Vec<char> = line.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '{' {
            out.push(VmtTok::LBrace);
            i += 1;
        } else if c == '}' {
            out.push(VmtTok::RBrace);
            i += 1;
        } else if c == '"' {
            i += 1;
            let mut buf = String::new();
            while i < chars.len() && chars[i] != '"' {
                buf.push(chars[i]);
                i += 1;
            }
            if i < chars.len() && chars[i] == '"' {
                i += 1;
            }
            out.push(VmtTok::Word(buf));
        } else {
            let mut buf = String::new();
            while i < chars.len()
                && !chars[i].is_whitespace()
                && !matches!(chars[i], '{' | '}' | '"')
            {
                buf.push(chars[i]);
                i += 1;
            }
            out.push(VmtTok::Word(buf));
        }
    }
}

pub(crate) fn normalize_material_name(raw: &str) -> String {
    let mut s = normalize_vpk_path(raw);
    if let Some(rest) = s.strip_prefix("materials/") {
        s = rest.to_owned();
    }
    for ext in [".vmt", ".spr"] {
        if let Some(rest) = s.strip_suffix(ext) {
            s = rest.to_owned();
        }
    }
    s
}

pub(crate) fn normalize_texture_name(raw: &str) -> String {
    let mut s = normalize_vpk_path(raw);
    if let Some(rest) = s.strip_prefix("materials/") {
        s = rest.to_owned();
    }
    if let Some(rest) = s.strip_suffix(".vtf") {
        s = rest.to_owned();
    }
    s
}

pub(crate) fn is_bsp_cubemap_vtf(rel: &str) -> bool {
    let Some(rest) = rel.strip_prefix("materials/maps/") else {
        return false;
    };
    let Some((_, file)) = rest.split_once('/') else {
        return false;
    };
    let stem = file
        .strip_suffix(".hdr.vtf")
        .or_else(|| file.strip_suffix(".vtf"))
        .unwrap_or("");
    let Some(coords) = stem.strip_prefix('c') else {
        return false;
    };
    let parts: Vec<&str> = coords.split('_').collect();
    parts.len() == 3 && parts.iter().all(|p| p.parse::<i32>().is_ok())
}

pub(crate) fn resolve_existing_file(root: &Path, relative: &str) -> Option<PathBuf> {
    let direct = root.join(relative);
    if direct.is_file() {
        return Some(direct);
    }
    if cfg!(windows) || !root.is_dir() {
        return None;
    }
    let mut cur = root.to_path_buf();
    for part in relative.split('/').filter(|p| !p.is_empty()) {
        let next = cur.join(part);
        if next.exists() {
            cur = next;
            continue;
        }
        let entries = fs::read_dir(&cur).ok()?;
        let found = entries
            .flatten()
            .find(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case(part))?;
        cur = found.path();
    }
    cur.is_file().then_some(cur)
}

/// Atomically replaces `target` with `tmp` (never pre-deleting `target` on Windows; retries on
/// transient Windows AV/Indexer lock errors `5 | 32 | 33`).
pub(crate) fn rename_replace_atomic(tmp: &Path, target: &Path) -> std::io::Result<()> {
    const MAX_ATTEMPTS: u32 = 10;
    let mut delay_ms = 10u64;
    for attempt in 0..MAX_ATTEMPTS {
        match fs::rename(tmp, target) {
            Ok(()) => return Ok(()),
            Err(err)
                if cfg!(windows) && is_transient_win_lock(&err) && attempt + 1 < MAX_ATTEMPTS =>
            {
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                delay_ms = (delay_ms * 2).min(200);
            }
            Err(err) => return Err(err),
        }
    }
    fs::rename(tmp, target)
}

#[cfg(windows)]
fn is_transient_win_lock(err: &std::io::Error) -> bool {
    matches!(err.raw_os_error(), Some(5 | 32 | 33))
}

#[cfg(not(windows))]
fn is_transient_win_lock(_err: &std::io::Error) -> bool {
    false
}

pub(crate) fn unique_temp_path(parent: &Path, stem: &str, suffix: &str) -> PathBuf {
    let seq = ATOMIC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    parent.join(format!(".{stem}.{}.{seq}.{suffix}", std::process::id()))
}

pub(crate) fn atomic_write_bytes(target: &Path, data: &[u8]) -> Result<(), AssetError> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    let stem = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("map.bsp");
    let tmp = unique_temp_path(parent, stem, "pak.tmp");
    fs::write(&tmp, data)?;
    if let Err(err) = rename_replace_atomic(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(AssetError::Io(err));
    }
    Ok(())
}
