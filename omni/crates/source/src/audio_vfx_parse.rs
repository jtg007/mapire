//! Valve KeyValues soundscape parser and binary DMX `.pcf` particle parser helpers.

use std::collections::BTreeSet;

use crate::audio_vfx::SoundscapeEntry;

const MAX_PCF_STRINGS: usize = 262_144;
const MAX_PCF_ELEMENTS: usize = 65_536;
const PCF_TYPE_NAME: &str = "DmeParticleSystemDefinition";

/// Parse top-level Valve KeyValues blocks from a `soundscapes*.txt` file.
///
/// Ignores `//` line comments and extracts optional `"dsp"` integer and first `"wave"` path
/// found inside `"playlooping"` or `"playrandom"` sub-blocks.
pub fn parse_soundscape_str(src: &str, source_file: &str) -> Vec<SoundscapeEntry> {
    let tokens = tokenize_kv(src);
    let mut out = Vec::new();
    let mut i = 0usize;

    while i < tokens.len() {
        let Some(name) = tokens[i].as_word() else {
            i += 1;
            continue;
        };
        if i + 1 >= tokens.len() || tokens[i + 1] != KvTok::LBrace {
            i += 1;
            continue;
        }
        let block_name = name.trim().to_owned();
        i += 2;

        let mut depth = 1usize;
        let mut stack: Vec<String> = Vec::new();
        let mut pending_key: Option<String> = None;
        let mut dsp: Option<i32> = None;
        let mut sample_wave: Option<String> = None;

        while i < tokens.len() && depth > 0 {
            match &tokens[i] {
                KvTok::LBrace => {
                    stack.push(pending_key.take().unwrap_or_default().to_ascii_lowercase());
                    depth += 1;
                }
                KvTok::RBrace => {
                    pending_key = None;
                    depth -= 1;
                    if depth > 0 {
                        let _ = stack.pop();
                    }
                }
                KvTok::Word(word) => {
                    if let Some(key) = pending_key.take() {
                        if depth == 1 && key.eq_ignore_ascii_case("dsp") && dsp.is_none() {
                            dsp = word.trim().parse::<i32>().ok();
                        } else if key.eq_ignore_ascii_case("wave")
                            && sample_wave.is_none()
                            && stack
                                .iter()
                                .any(|s| s == "playlooping" || s == "playrandom")
                        {
                            let cleaned = clean_wave_path(word);
                            if !cleaned.is_empty() {
                                sample_wave = Some(cleaned);
                            }
                        }
                    } else {
                        pending_key = Some(word.clone());
                    }
                }
            }
            i += 1;
        }

        if !block_name.is_empty() && !block_name.eq_ignore_ascii_case("soundscapes_manifest") {
            out.push(SoundscapeEntry {
                name: block_name,
                source_file: source_file.replace('\\', "/"),
                dsp,
                sample_wave,
            });
        }
    }

    out
}

/// Extract sorted, deduplicated `DmeParticleSystemDefinition` names from a Valve binary DMX
/// `.pcf` buffer (versions 2, 3, 4, and 5). Returns an empty `Vec` on malformed/truncated data.
pub fn parse_pcf_system_names(bytes: &[u8]) -> Vec<String> {
    let Some((ver, mut pos)) = parse_pcf_header(bytes) else {
        return Vec::new();
    };
    let string_count = if ver <= 3 {
        let Some(c) = read_u16(bytes, &mut pos) else {
            return Vec::new();
        };
        c as usize
    } else {
        let Some(c) = read_u32(bytes, &mut pos) else {
            return Vec::new();
        };
        c as usize
    };
    if string_count > MAX_PCF_STRINGS || string_count > bytes.len().saturating_sub(pos) {
        return Vec::new();
    }

    let mut string_table = Vec::with_capacity(string_count.min(4096));
    for _ in 0..string_count {
        let Some(s) = read_cstr(bytes, &mut pos) else {
            return Vec::new();
        };
        string_table.push(s);
    }

    let Some(elem_count) = read_u32(bytes, &mut pos) else {
        return Vec::new();
    };
    if (elem_count as usize) > MAX_PCF_ELEMENTS {
        return Vec::new();
    }

    let mut names = BTreeSet::new();
    for _ in 0..elem_count {
        let type_idx = if ver <= 3 {
            let Some(idx) = read_u16(bytes, &mut pos) else {
                return Vec::new();
            };
            idx as usize
        } else {
            let Some(idx) = read_u32(bytes, &mut pos) else {
                return Vec::new();
            };
            idx as usize
        };
        let is_particle_def = string_table.get(type_idx).map(String::as_str) == Some(PCF_TYPE_NAME);
        if ver <= 3 {
            let Some(s) = read_cstr(bytes, &mut pos) else {
                return Vec::new();
            };
            if pos.checked_add(16).is_none_or(|end| end > bytes.len()) {
                return Vec::new();
            }
            pos += 16;
            if is_particle_def && !s.is_empty() && !names.contains(&s) {
                names.insert(s);
            }
        } else {
            let Some(name_idx) = read_u32(bytes, &mut pos) else {
                return Vec::new();
            };
            if pos.checked_add(16).is_none_or(|end| end > bytes.len()) {
                return Vec::new();
            }
            pos += 16;
            if is_particle_def
                && let Some(name_ref) = string_table.get(name_idx as usize)
                && !name_ref.is_empty()
                && !names.contains(name_ref.as_str())
            {
                names.insert(name_ref.clone());
            }
        }
    }

    names.into_iter().collect()
}

fn clean_wave_path(raw: &str) -> String {
    let norm = raw
        .trim()
        .trim_start_matches(['*', '#', '@', '^', ')', '!'])
        .replace('\\', "/");
    let mut out = String::with_capacity(norm.len());
    let mut prev_slash = false;
    for ch in norm.chars() {
        if ch == '/' && prev_slash {
            continue;
        }
        prev_slash = ch == '/';
        out.push(ch);
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum KvTok {
    LBrace,
    RBrace,
    Word(String),
}

impl KvTok {
    fn as_word(&self) -> Option<&str> {
        match self {
            Self::Word(s) => Some(s),
            _ => None,
        }
    }
}

fn tokenize_kv(src: &str) -> Vec<KvTok> {
    let b = src.as_bytes();
    let mut i = if b.starts_with(&[0xEF, 0xBB, 0xBF]) {
        3
    } else {
        0
    };
    let mut out = Vec::new();
    while i < b.len() {
        let ch = b[i];
        if ch.is_ascii_whitespace() {
            i += 1;
        } else if ch == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            i += 2;
            while i < b.len() && b[i] != b'\n' && b[i] != b'\r' {
                i += 1;
            }
        } else if ch == b'{' {
            out.push(KvTok::LBrace);
            i += 1;
        } else if ch == b'}' {
            out.push(KvTok::RBrace);
            i += 1;
        } else if ch == b'"' {
            i += 1;
            let start = i;
            while i < b.len() && b[i] != b'"' {
                i += 1;
            }
            out.push(KvTok::Word(
                String::from_utf8_lossy(&b[start..i]).into_owned(),
            ));
            if i < b.len() {
                i += 1;
            }
        } else {
            let start = i;
            while i < b.len()
                && !b[i].is_ascii_whitespace()
                && !matches!(b[i], b'{' | b'}' | b'"')
                && !(b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/')
            {
                i += 1;
            }
            out.push(KvTok::Word(
                String::from_utf8_lossy(&b[start..i]).into_owned(),
            ));
        }
    }
    out
}

pub(crate) fn parse_pcf_header(bytes: &[u8]) -> Option<(u32, usize)> {
    const PREFIX: &[u8] = b"<!-- dmx encoding binary ";
    const FORMAT: &[u8] = b" format pcf ";
    let rest = bytes.strip_prefix(PREFIX)?;
    let close_rel = rest.windows(3).position(|w| w == b"-->")?;
    let header_mid = &rest[..close_rel];
    let fmt_pos = header_mid.windows(FORMAT.len()).position(|w| w == FORMAT)?;
    let ver = std::str::from_utf8(&header_mid[..fmt_pos])
        .ok()?
        .trim()
        .parse::<u32>()
        .ok()?;
    if !(2..=5).contains(&ver) {
        return None;
    }
    let mut pos = PREFIX.len() + close_rel + 3;
    while pos < bytes.len() && (bytes[pos] == b'\r' || bytes[pos] == b'\n') {
        pos += 1;
    }
    (pos < bytes.len() && bytes[pos] == 0).then_some((ver, pos + 1))
}

pub(crate) fn read_u16(bytes: &[u8], pos: &mut usize) -> Option<u16> {
    let end = pos.checked_add(2)?;
    let s = bytes.get(*pos..end)?;
    *pos = end;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

pub(crate) fn read_u32(bytes: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    let s = bytes.get(*pos..end)?;
    *pos = end;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub(crate) fn read_cstr(bytes: &[u8], pos: &mut usize) -> Option<String> {
    let slice = bytes.get(*pos..)?;
    let nul = slice.iter().position(|&b| b == 0)?;
    let s = String::from_utf8_lossy(&slice[..nul]).into_owned();
    *pos += nul + 1;
    Some(s)
}
