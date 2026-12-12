//! Streaming, zero-AST-allocation byte-span patcher for `ensure_world_solid_visgroups`.
//!
//! Produces 100% byte-identical output to `source/vmf_scene/srctools_adapter.py::ensure_world_solid_visgroups`,
//! preserving exact line endings (`\r\n` vs `\n`), indentation, comments, UTF-8 BOM, non-ASCII text,
//! and untouched byte ranges while skipping `side`/`dispinfo`/`entity` subtrees in a tight byte loop.

use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TokKind {
    LBrace,
    RBrace,
    Quoted,
    Word,
    Eof,
}

#[derive(Clone, Copy, Debug)]
struct SpanTok {
    kind: TokKind,
    start: usize,
    end: usize,
    has_escape: bool,
}

struct SpanLexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    idx: usize,
    peeked: Option<SpanTok>,
}

impl<'a> SpanLexer<'a> {
    #[inline]
    fn new(src: &'a str) -> Self {
        let bytes = src.as_bytes();
        let idx = if bytes.len() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF {
            3
        } else {
            0
        };
        Self {
            src,
            bytes,
            idx,
            peeked: None,
        }
    }

    #[inline]
    fn scan_next(&mut self) -> SpanTok {
        let bytes = self.bytes;
        let limit = bytes.len();
        let mut idx = self.idx;

        while idx < limit {
            let b = bytes[idx];
            if b == b' ' || b == b'\t' || b == b'\r' || b == b'\n' {
                idx += 1;
                continue;
            }
            if b == b'/' && idx + 1 < limit && bytes[idx + 1] == b'/' {
                idx += 2;
                while idx < limit && bytes[idx] != b'\n' {
                    idx += 1;
                }
                if idx < limit {
                    idx += 1;
                }
                continue;
            }
            if b == b'{' {
                self.idx = idx + 1;
                return SpanTok {
                    kind: TokKind::LBrace,
                    start: idx,
                    end: idx + 1,
                    has_escape: false,
                };
            }
            if b == b'}' {
                self.idx = idx + 1;
                return SpanTok {
                    kind: TokKind::RBrace,
                    start: idx,
                    end: idx + 1,
                    has_escape: false,
                };
            }
            if b == b'"' {
                let start = idx;
                idx += 1;
                let mut has_escape = false;
                while idx < limit {
                    let cur = bytes[idx];
                    if cur == b'\\' && idx + 1 < limit {
                        has_escape = true;
                        // Advance past '\\' and one full UTF-8 scalar value.
                        let next_start = idx + 1;
                        let ch_len = self.src[next_start..]
                            .chars()
                            .next()
                            .map_or(1, char::len_utf8);
                        idx = next_start + ch_len;
                        continue;
                    }
                    if cur == b'"' {
                        idx += 1;
                        break;
                    }
                    idx += 1;
                }
                self.idx = idx;
                return SpanTok {
                    kind: TokKind::Quoted,
                    start,
                    end: idx,
                    has_escape,
                };
            }

            let start = idx;
            while idx < limit {
                let c = bytes[idx];
                if c == b' ' || c == b'\t' || c == b'\r' || c == b'\n' || c == b'{' || c == b'}' || c == b'"' {
                    break;
                }
                if c == b'/' && idx + 1 < limit && bytes[idx + 1] == b'/' {
                    break;
                }
                idx += 1;
            }
            self.idx = idx;
            return SpanTok {
                kind: TokKind::Word,
                start,
                end: idx,
                has_escape: false,
            };
        }

        self.idx = limit;
        SpanTok {
            kind: TokKind::Eof,
            start: limit,
            end: limit,
            has_escape: false,
        }
    }

    #[inline]
    fn next_tok(&mut self) -> SpanTok {
        if let Some(tok) = self.peeked.take() {
            tok
        } else {
            self.scan_next()
        }
    }

    #[inline]
    fn peek_tok(&mut self) -> SpanTok {
        if let Some(tok) = self.peeked {
            tok
        } else {
            let tok = self.scan_next();
            self.peeked = Some(tok);
            tok
        }
    }

    #[inline]
    fn tok_value(&self, tok: SpanTok) -> Cow<'a, str> {
        let raw = &self.src[tok.start..tok.end];
        if tok.kind != TokKind::Quoted {
            return Cow::Borrowed(raw);
        }
        // Quoted token starts with '"' and usually ends with '"' (unless unterminated at EOF).
        let after_open = &raw[1..];
        let inner = if raw.len() >= 2 && after_open.ends_with('"') && !tok.has_escape {
            &after_open[..after_open.len() - 1]
        } else if !tok.has_escape {
            after_open
        } else {
            // Decode srctools_adapter style: any `\X` -> `X` until closing `"`.
            let mut out = String::with_capacity(after_open.len());
            let mut chars = after_open.chars();
            while let Some(c) = chars.next() {
                if c == '\\' {
                    if let Some(escaped) = chars.next() {
                        out.push(escaped);
                    } else {
                        out.push('\\');
                    }
                } else if c == '"' {
                    break;
                } else {
                    out.push(c);
                }
            }
            return Cow::Owned(out);
        };
        Cow::Borrowed(inner)
    }

    /// Skip the body of an already-opened `{ ... }` block (opening `{` already consumed)
    /// without allocating any tokens or strings.
    fn skip_block_body(&mut self) {
        let mut depth: usize = 1;
        while depth > 0 {
            let tok = self.next_tok();
            match tok.kind {
                TokKind::Eof => return,
                TokKind::RBrace => {
                    depth -= 1;
                }
                TokKind::Word | TokKind::Quoted => {
                    let nxt = self.peek_tok();
                    if nxt.kind == TokKind::LBrace {
                        let _ = self.next_tok();
                        depth += 1;
                    } else if tok.kind == TokKind::Quoted && nxt.kind == TokKind::Quoted {
                        let _ = self.next_tok();
                    }
                }
                TokKind::LBrace => {
                    // Matches `_parse_vmf_ast`: stray `{` not preceded by WORD/QUOTED is ignored.
                }
            }
        }
    }
}

#[inline]
fn line_start(bytes: &[u8], offset: usize) -> usize {
    let clamped = offset.min(bytes.len());
    let mut i = clamped;
    while i > 0 {
        i -= 1;
        if bytes[i] == b'\n' {
            return i + 1;
        }
    }
    0
}

#[inline]
fn line_indent<'a>(src: &'a str, bytes: &[u8], offset: usize) -> &'a str {
    let ls = line_start(bytes, offset);
    let mut cur = ls;
    while cur < bytes.len() && (bytes[cur] == b' ' || bytes[cur] == b'\t') {
        cur += 1;
    }
    &src[ls..cur]
}

#[inline]
fn line_end_after_newline(bytes: &[u8], offset: usize) -> usize {
    let mut i = offset.min(bytes.len());
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            return i + 1;
        }
        i += 1;
    }
    bytes.len()
}

struct EditorScan {
    close_brace: usize,
    first_prop_start: Option<usize>,
    last_anchor_end: Option<usize>,
    existing_visgroups: BTreeSet<String>,
}

fn scan_editor_block(lexer: &mut SpanLexer<'_>) -> EditorScan {
    let mut first_prop_start: Option<usize> = None;
    let mut last_anchor_end: Option<usize> = None;
    let mut existing_visgroups: BTreeSet<String> = BTreeSet::new();
    let mut close_brace = lexer.bytes.len();

    loop {
        let tok = lexer.next_tok();
        match tok.kind {
            TokKind::Eof => break,
            TokKind::RBrace => {
                close_brace = tok.start;
                break;
            }
            TokKind::Word | TokKind::Quoted => {
                let nxt = lexer.peek_tok();
                if nxt.kind == TokKind::LBrace {
                    let _ = lexer.next_tok();
                    lexer.skip_block_body();
                } else if tok.kind == TokKind::Quoted && nxt.kind == TokKind::Quoted {
                    let val_tok = lexer.next_tok();
                    if first_prop_start.is_none() {
                        first_prop_start = Some(tok.start);
                    }
                    let key = lexer.tok_value(tok);
                    if key.eq_ignore_ascii_case("visgroupid") {
                        let val = lexer.tok_value(val_tok);
                        existing_visgroups.insert(val.trim().to_owned());
                    } else if key.eq_ignore_ascii_case("groupid")
                        || key.eq_ignore_ascii_case("color")
                    {
                        last_anchor_end = Some(val_tok.end);
                    }
                }
            }
            TokKind::LBrace => {}
        }
    }

    EditorScan {
        close_brace,
        first_prop_start,
        last_anchor_end,
        existing_visgroups,
    }
}

fn scan_solid_block(
    lexer: &mut SpanLexer<'_>,
    targets: &BTreeMap<i64, Vec<String>>,
    newline: &str,
    insertions: &mut Vec<(usize, usize, String)>,
) {
    let mut first_id_str: Option<String> = None;
    let mut first_editor: Option<EditorScan> = None;
    let mut solid_close_brace = lexer.bytes.len();

    loop {
        let tok = lexer.next_tok();
        match tok.kind {
            TokKind::Eof => break,
            TokKind::RBrace => {
                solid_close_brace = tok.start;
                break;
            }
            TokKind::Word | TokKind::Quoted => {
                let nxt = lexer.peek_tok();
                if nxt.kind == TokKind::LBrace {
                    let _ = lexer.next_tok();
                    let child_name = lexer.tok_value(tok);
                    if first_editor.is_none() && child_name.eq_ignore_ascii_case("editor") {
                        first_editor = Some(scan_editor_block(lexer));
                    } else {
                        lexer.skip_block_body();
                    }
                } else if tok.kind == TokKind::Quoted && nxt.kind == TokKind::Quoted {
                    let val_tok = lexer.next_tok();
                    if first_id_str.is_none() {
                        let key = lexer.tok_value(tok);
                        if key.eq_ignore_ascii_case("id") {
                            first_id_str = Some(lexer.tok_value(val_tok).into_owned());
                        }
                    }
                }
            }
            TokKind::LBrace => {}
        }
    }

    let Some(sid_str) = first_id_str else {
        return;
    };
    let Ok(sid) = sid_str.trim().parse::<i64>() else {
        return;
    };
    let Some(desired) = targets.get(&sid) else {
        return;
    };
    if desired.is_empty() {
        return;
    }

    let src = lexer.src;
    let bytes = lexer.bytes;
    let orig_order = insertions.len();

    if let Some(ed) = first_editor {
        let missing: Vec<&str> = desired
            .iter()
            .map(String::as_str)
            .filter(|vg| !ed.existing_visgroups.contains(*vg))
            .collect();
        if missing.is_empty() {
            return;
        }
        let prop_indent: Cow<'_, str> = if let Some(p0) = ed.first_prop_start {
            Cow::Borrowed(line_indent(src, bytes, p0))
        } else {
            Cow::Owned(format!("{}\t", line_indent(src, bytes, ed.close_brace)))
        };
        let mut snippet = String::with_capacity(missing.len() * (prop_indent.len() + 24));
        for vg in missing {
            snippet.push_str(&prop_indent);
            snippet.push_str("\"visgroupid\" \"");
            snippet.push_str(vg);
            snippet.push('"');
            snippet.push_str(newline);
        }
        let insert_pos = if let Some(anchor_end) = ed.last_anchor_end {
            line_end_after_newline(bytes, anchor_end)
        } else {
            line_start(bytes, ed.close_brace)
        };
        insertions.push((insert_pos, orig_order, snippet));
    } else {
        let solid_indent = line_indent(src, bytes, solid_close_brace);
        let mut snippet = String::with_capacity(desired.len() * (solid_indent.len() + 26) + 48);
        snippet.push_str(solid_indent);
        snippet.push_str("\teditor");
        snippet.push_str(newline);
        snippet.push_str(solid_indent);
        snippet.push_str("\t{");
        snippet.push_str(newline);
        for vg in desired {
            snippet.push_str(solid_indent);
            snippet.push_str("\t\t\"visgroupid\" \"");
            snippet.push_str(vg);
            snippet.push('"');
            snippet.push_str(newline);
        }
        snippet.push_str(solid_indent);
        snippet.push_str("\t}");
        snippet.push_str(newline);
        insertions.push((line_start(bytes, solid_close_brace), orig_order, snippet));
    }
}

fn scan_world_or_hidden_container(
    lexer: &mut SpanLexer<'_>,
    targets: &BTreeMap<i64, Vec<String>>,
    newline: &str,
    insertions: &mut Vec<(usize, usize, String)>,
) {
    // Explicit depth counter for nested `hidden` blocks inside `world` (zero recursion limit issues).
    let mut container_depth: usize = 1;
    while container_depth > 0 {
        let tok = lexer.next_tok();
        match tok.kind {
            TokKind::Eof => return,
            TokKind::RBrace => {
                container_depth -= 1;
            }
            TokKind::Word | TokKind::Quoted => {
                let nxt = lexer.peek_tok();
                if nxt.kind == TokKind::LBrace {
                    let _ = lexer.next_tok();
                    let child_name = lexer.tok_value(tok);
                    if child_name.eq_ignore_ascii_case("solid") {
                        scan_solid_block(lexer, targets, newline, insertions);
                    } else if child_name.eq_ignore_ascii_case("hidden") {
                        container_depth += 1;
                    } else {
                        lexer.skip_block_body();
                    }
                } else if tok.kind == TokKind::Quoted && nxt.kind == TokKind::Quoted {
                    let _ = lexer.next_tok();
                }
            }
            TokKind::LBrace => {}
        }
    }
}

/// Structurally patch worldspawn solid `visgroupid` entries in a single streaming pass.
///
/// Returns `None` if no bytes need modification (caller retains original string with zero copy),
/// or `Some(patched)` containing the exact byte-identical patched VMF text.
pub fn patch_world_solid_visgroups_str(
    vmf_text: &str,
    targets: &BTreeMap<i64, Vec<String>>,
) -> Option<String> {
    if targets.is_empty() {
        return None;
    }

    let bytes = vmf_text.as_bytes();
    let newline = if bytes.windows(2).any(|w| w == b"\r\n") {
        "\r\n"
    } else {
        "\n"
    };

    let mut lexer = SpanLexer::new(vmf_text);
    let mut insertions: Vec<(usize, usize, String)> = Vec::new();

    loop {
        let tok = lexer.next_tok();
        match tok.kind {
            TokKind::Eof => break,
            TokKind::RBrace | TokKind::LBrace => continue,
            TokKind::Word | TokKind::Quoted => {
                let nxt = lexer.peek_tok();
                if nxt.kind == TokKind::LBrace {
                    let _ = lexer.next_tok();
                    let top_name = lexer.tok_value(tok);
                    if top_name.eq_ignore_ascii_case("world") {
                        scan_world_or_hidden_container(&mut lexer, targets, newline, &mut insertions);
                    } else {
                        lexer.skip_block_body();
                    }
                } else if tok.kind == TokKind::Quoted && nxt.kind == TokKind::Quoted {
                    let _ = lexer.next_tok();
                }
            }
        }
    }

    if insertions.is_empty() {
        return None;
    }

    // Match Python's reverse-sorted stable insertion order in one O(N) forward copy.
    insertions.sort_by_key(|(pos, orig_idx, _)| (*pos, Reverse(*orig_idx)));

    let added_len: usize = insertions.iter().map(|(_, _, s)| s.len()).sum();
    let mut out = String::with_capacity(vmf_text.len() + added_len);
    let mut cursor = 0usize;
    for (pos, _, snippet) in insertions {
        let clamped = pos.min(vmf_text.len());
        if clamped > cursor {
            out.push_str(&vmf_text[cursor..clamped]);
            cursor = clamped;
        }
        out.push_str(&snippet);
    }
    if cursor < vmf_text.len() {
        out.push_str(&vmf_text[cursor..]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patches_crlf_hidden_missing_editor_and_is_idempotent() {
        let raw = "\u{FEFF}// BSPSource header\r\nworld\r\n{\r\n\t\"id\" \"1\"\r\n\tsolid\r\n\t{\r\n\t\t\"id\" \"10\"\r\n\t\teditor\r\n\t\t{\r\n\t\t\t\"color\" \"0 100 200\"\r\n\t\t\t\"visgroupshown\" \"1\"\r\n\t\t}\r\n\t}\r\n\thidden\r\n\t{\r\n\t\tsolid\r\n\t\t{\r\n\t\t\t\"id\" \"11\"\r\n\t\t}\r\n\t}\r\n}\r\n";
        let mut targets = BTreeMap::new();
        targets.insert(10, vec!["9".to_string(), "12".to_string()]);
        targets.insert(11, vec!["9".to_string()]);

        let patched = patch_world_solid_visgroups_str(raw, &targets).expect("should patch");
        assert!(patched.starts_with('\u{FEFF}'));
        assert!(patched.contains("\t\t\t\"color\" \"0 100 200\"\r\n\t\t\t\"visgroupid\" \"9\"\r\n\t\t\t\"visgroupid\" \"12\"\r\n"));
        assert!(patched.contains("\t\t\teditor\r\n\t\t\t{\r\n\t\t\t\t\"visgroupid\" \"9\"\r\n\t\t\t}\r\n"));

        // Second pass must be a no-op.
        assert!(patch_world_solid_visgroups_str(&patched, &targets).is_none());
    }
}
