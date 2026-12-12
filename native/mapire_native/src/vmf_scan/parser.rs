//! Fast, GIL-free, zero-recursion Valve KeyValues (`.vmf`) tokenizer and flat-arena parser.
//!
//! Preserves 100% exact parity with `source/vmf/raw_parser.py`:
//! - One-based line and Unicode-codepoint column spans (including non-ASCII UTF-8 bytes)
//! - `LF`, `CRLF`, and bare `CR` line breaks
//! - Optional leading UTF-8 BOM (`\u{FEFF}`)
//! - `//` line comments strictly outside quoted strings
//! - Quoted string escape semantics (`\"` -> `"`, `\\` -> `\`, unknown `\x` preserved verbatim)
//! - Exact diagnostic codes, messages, positions, token types/values, and block sections

use std::borrow::Cow;

pub const TOKEN_STRING: u8 = 0;
pub const TOKEN_IDENTIFIER: u8 = 1;
pub const TOKEN_OPEN_BRACE: u8 = 2;
pub const TOKEN_CLOSE_BRACE: u8 = 3;
pub const TOKEN_EOF: u8 = 4;

pub const FLAG_QUOTED: u8 = 1 << 0;
pub const FLAG_HAS_BACKSLASH: u8 = 1 << 1;

pub const ENTRY_BLOCK_BIT: u32 = 0x8000_0000;
pub const ENTRY_INDEX_MASK: u32 = 0x7FFF_FFFF;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpanPos {
    pub line: u32,
    pub col: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawTokenRecord {
    pub kind: u8,
    pub flags: u8,
    pub byte_start: u32,
    pub byte_end: u32,
    pub line: u32,
    pub start_col: u32,
    pub end_col: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseErrorDiag {
    pub code: &'static str,
    pub message: &'static str,
    pub line: u32,
    pub column: u32,
    pub token_type: Option<&'static str>,
    pub token_value: Option<String>,
    pub section: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropRecord {
    pub key_byte_start: u32,
    pub key_byte_end: u32,
    pub val_byte_start: u32,
    pub val_byte_end: u32,
    pub key_line: u32,
    pub key_start_col: u32,
    pub key_end_col: u32,
    pub val_line: u32,
    pub val_start_col: u32,
    pub val_end_col: u32,
    pub key_flags: u8,
    pub val_flags: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockRecord {
    pub name_byte_start: u32,
    pub name_byte_end: u32,
    pub name_line: u32,
    pub name_start_col: u32,
    pub name_end_col: u32,
    pub open_line: u32,
    pub open_col: u32,
    pub close_line: u32,
    pub close_col: u32,
    pub entries_start: u32,
    pub entries_len: u32,
    pub name_flags: u8,
}

#[derive(Debug)]
pub struct VmfTreeData {
    pub source: String,
    pub props: Vec<PropRecord>,
    pub blocks: Vec<BlockRecord>,
    pub flat_entries: Vec<u32>,
    pub root_entries_start: u32,
    pub root_entries_len: u32,
    pub root_start: SpanPos,
    pub root_end: SpanPos,
}

#[inline]
pub fn token_type_name(kind: u8) -> &'static str {
    match kind {
        TOKEN_STRING => "string",
        TOKEN_IDENTIFIER => "identifier",
        TOKEN_OPEN_BRACE => "open_brace",
        TOKEN_CLOSE_BRACE => "close_brace",
        _ => "eof",
    }
}

/// Decode a token slice according to `raw_parser.py` string escape semantics.
///
/// For non-quoted identifiers or quoted strings without backslashes, returns a
/// zero-copy borrowed `&str` slice directly into `source`.
#[inline]
pub fn decode_token_value(source: &str, byte_start: u32, byte_end: u32, flags: u8) -> Cow<'_, str> {
    let raw = &source[byte_start as usize..byte_end as usize];
    if (flags & FLAG_QUOTED) == 0 {
        return Cow::Borrowed(raw);
    }
    let inner = &raw[1..raw.len() - 1];
    if (flags & FLAG_HAS_BACKSLASH) == 0 {
        return Cow::Borrowed(inner);
    }
    let mut out = String::with_capacity(inner.len());
    let bytes = inner.as_bytes();
    let mut i = 0usize;
    let n = bytes.len();
    while i < n {
        if bytes[i] == b'\\' && i + 1 < n {
            let nxt = bytes[i + 1];
            if nxt == b'\\' || nxt == b'"' {
                out.push(nxt as char);
                i += 2;
                continue;
            }
            out.push('\\');
            i += 1;
            continue;
        }
        // Copy a full run up to the next backslash (valid UTF-8 slice).
        let run_start = i;
        i += 1;
        while i < n && bytes[i] != b'\\' {
            i += 1;
        }
        out.push_str(&inner[run_start..i]);
    }
    Cow::Owned(out)
}

#[inline]
fn is_ident_stop(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t' | 0x0B | 0x0C | b'\r' | b'\n' | b'{' | b'}' | b'"'
    )
}

/// Count Unicode scalar values in a valid UTF-8 byte slice.
/// Fast path for ASCII slices (`b < 0x80`), exact for arbitrary UTF-8.
#[inline]
fn count_utf8_chars(slice: &[u8]) -> u32 {
    let mut count = 0u32;
    for &b in slice {
        if (b & 0xC0) != 0x80 {
            count += 1;
        }
    }
    count
}

struct Lexer<'a> {
    bytes: &'a [u8],
    idx: usize,
    line: u32,
    col: u32,
}

impl<'a> Lexer<'a> {
    #[inline]
    fn new(src: &'a str) -> Self {
        let bytes = src.as_bytes();
        let mut idx = 0usize;
        let mut col = 1u32;
        // Skip optional leading UTF-8 BOM (\u{FEFF} = 0xEF 0xBB 0xBF) as a single leading column.
        if bytes.len() >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF {
            idx = 3;
            col = 2;
        }
        Self {
            bytes,
            idx,
            line: 1,
            col,
        }
    }

    #[inline]
    fn next_token(&mut self) -> Result<RawTokenRecord, ParseErrorDiag> {
        let bytes = self.bytes;
        let n = bytes.len();

        loop {
            if self.idx >= n {
                return Ok(RawTokenRecord {
                    kind: TOKEN_EOF,
                    flags: 0,
                    byte_start: n as u32,
                    byte_end: n as u32,
                    line: self.line,
                    start_col: self.col,
                    end_col: self.col,
                });
            }

            let b = bytes[self.idx];

            // Fast horizontal whitespace skip.
            if b == b' ' || b == b'\t' || b == 0x0B || b == 0x0C {
                let start = self.idx;
                self.idx += 1;
                while self.idx < n {
                    let c = bytes[self.idx];
                    if c == b' ' || c == b'\t' || c == 0x0B || c == 0x0C {
                        self.idx += 1;
                    } else {
                        break;
                    }
                }
                self.col += (self.idx - start) as u32;
                continue;
            }

            // Newlines: \r\n, \r, or \n.
            if b == b'\n' {
                self.idx += 1;
                self.line += 1;
                self.col = 1;
                continue;
            }
            if b == b'\r' {
                if self.idx + 1 < n && bytes[self.idx + 1] == b'\n' {
                    self.idx += 2;
                } else {
                    self.idx += 1;
                }
                self.line += 1;
                self.col = 1;
                continue;
            }

            // Line comments: // ... until \r, \n, or EOF.
            if b == b'/' && self.idx + 1 < n && bytes[self.idx + 1] == b'/' {
                let start = self.idx;
                self.idx += 2;
                let mut ascii_only = true;
                while self.idx < n {
                    let c = bytes[self.idx];
                    if c == b'\r' || c == b'\n' {
                        break;
                    }
                    if c >= 0x80 {
                        ascii_only = false;
                    }
                    self.idx += 1;
                }
                if ascii_only {
                    self.col += (self.idx - start) as u32;
                } else {
                    self.col += count_utf8_chars(&bytes[start..self.idx]);
                }
                continue;
            }

            // Braces.
            if b == b'{' || b == b'}' {
                let byte_start = self.idx as u32;
                let start_col = self.col;
                self.idx += 1;
                self.col += 1;
                return Ok(RawTokenRecord {
                    kind: if b == b'{' {
                        TOKEN_OPEN_BRACE
                    } else {
                        TOKEN_CLOSE_BRACE
                    },
                    flags: 0,
                    byte_start,
                    byte_end: self.idx as u32,
                    line: self.line,
                    start_col,
                    end_col: self.col,
                });
            }

            // Quoted string.
            if b == b'"' {
                let byte_start = self.idx as u32;
                let start_line = self.line;
                let start_col = self.col;
                self.idx += 1;
                let mut flags = FLAG_QUOTED;
                let mut ascii_only = true;

                while self.idx < n {
                    let cur = bytes[self.idx];
                    if cur == b'"' {
                        self.idx += 1;
                        let char_len = if ascii_only {
                            (self.idx - byte_start as usize) as u32
                        } else {
                            count_utf8_chars(&bytes[byte_start as usize..self.idx])
                        };
                        self.col = start_col + char_len;
                        return Ok(RawTokenRecord {
                            kind: TOKEN_STRING,
                            flags,
                            byte_start,
                            byte_end: self.idx as u32,
                            line: start_line,
                            start_col,
                            end_col: self.col,
                        });
                    }
                    if cur == b'\r' || cur == b'\n' {
                        return Err(ParseErrorDiag {
                            code: "unterminated_string",
                            message: "quoted string reaches a line break before its closing quote",
                            line: start_line,
                            column: start_col,
                            token_type: Some("string"),
                            token_value: None,
                            section: Vec::new(),
                        });
                    }
                    if cur == b'\\' {
                        flags |= FLAG_HAS_BACKSLASH;
                        if self.idx + 1 >= n
                            || bytes[self.idx + 1] == b'\r'
                            || bytes[self.idx + 1] == b'\n'
                        {
                            return Err(ParseErrorDiag {
                                code: "unterminated_string",
                                message: "quoted string ends before its closing quote",
                                line: start_line,
                                column: start_col,
                                token_type: Some("string"),
                                token_value: None,
                                section: Vec::new(),
                            });
                        }
                        let nxt = bytes[self.idx + 1];
                        if nxt == b'\\' || nxt == b'"' {
                            self.idx += 2;
                        } else {
                            self.idx += 1;
                        }
                        continue;
                    }
                    if cur >= 0x80 {
                        ascii_only = false;
                    }
                    self.idx += 1;
                }

                return Err(ParseErrorDiag {
                    code: "unterminated_string",
                    message: "quoted string ends before its closing quote",
                    line: start_line,
                    column: start_col,
                    token_type: Some("string"),
                    token_value: None,
                    section: Vec::new(),
                });
            }

            // Unquoted identifier.
            let byte_start = self.idx as u32;
            let start_col = self.col;
            let mut ascii_only = b < 0x80;
            self.idx += 1;
            while self.idx < n {
                let c = bytes[self.idx];
                if is_ident_stop(c) {
                    break;
                }
                if c >= 0x80 {
                    ascii_only = false;
                }
                self.idx += 1;
            }
            let char_len = if ascii_only {
                (self.idx - byte_start as usize) as u32
            } else {
                count_utf8_chars(&bytes[byte_start as usize..self.idx])
            };
            self.col = start_col + char_len;
            return Ok(RawTokenRecord {
                kind: TOKEN_IDENTIFIER,
                flags: 0,
                byte_start,
                byte_end: self.idx as u32,
                line: self.line,
                start_col,
                end_col: self.col,
            });
        }
    }

    /// Drain remaining tokens solely to surface any tokenizer error (matching pure-Python
    /// `tokenize_vmf` running before `_RawVMFParser` on malformed inputs with multiple errors).
    fn check_remaining_for_lex_error(&mut self) -> Option<ParseErrorDiag> {
        loop {
            match self.next_token() {
                Ok(tok) if tok.kind == TOKEN_EOF => return None,
                Ok(_) => continue,
                Err(err) => return Some(err),
            }
        }
    }
}

/// Tokenize VMF text into flat token records, matching `source/vmf/raw_parser.py::tokenize_vmf`.
pub fn tokenize_raw(src: &str) -> Result<Vec<RawTokenRecord>, ParseErrorDiag> {
    if src.len() > u32::MAX as usize {
        return Err(ParseErrorDiag {
            code: "invalid_input",
            message: "VMF input exceeds 4 GiB span addressing limit",
            line: 1,
            column: 1,
            token_type: None,
            token_value: None,
            section: Vec::new(),
        });
    }
    let mut lexer = Lexer::new(src);
    let mut out = Vec::with_capacity((src.len() / 16).max(16));
    loop {
        let tok = lexer.next_token()?;
        let is_eof = tok.kind == TOKEN_EOF;
        out.push(tok);
        if is_eof {
            break;
        }
    }
    Ok(out)
}

struct OpenBlockFrame {
    block_idx: u32,
    child_stack_start: usize,
}

/// Parse VMF text in a single streaming, zero-recursion pass into a compact flat arena.
pub fn parse_raw_tree(src: &str) -> Result<VmfTreeData, ParseErrorDiag> {
    if src.len() > u32::MAX as usize {
        return Err(ParseErrorDiag {
            code: "invalid_input",
            message: "VMF input exceeds 4 GiB span addressing limit",
            line: 1,
            column: 1,
            token_type: None,
            token_value: None,
            section: Vec::new(),
        });
    }

    let est_props = (src.len() / 64).max(16);
    let est_blocks = (src.len() / 512).max(8);

    let mut props: Vec<PropRecord> = Vec::with_capacity(est_props);
    let mut blocks: Vec<BlockRecord> = Vec::with_capacity(est_blocks);
    let mut flat_entries: Vec<u32> = Vec::with_capacity(est_props + est_blocks);
    let mut child_stack: Vec<u32> = Vec::with_capacity(1024);
    let mut open_frames: Vec<OpenBlockFrame> = Vec::with_capacity(16);

    let mut lexer = Lexer::new(src);
    let mut cur = lexer.next_token()?;

    let build_section = |frames: &[OpenBlockFrame], blocks: &[BlockRecord], src: &str| -> Vec<String> {
        frames
            .iter()
            .map(|f| {
                let blk = &blocks[f.block_idx as usize];
                decode_token_value(src, blk.name_byte_start, blk.name_byte_end, blk.name_flags)
                    .into_owned()
            })
            .collect()
    };

    let finish_syntax_error = |lexer: &mut Lexer<'_>, diag: ParseErrorDiag| -> ParseErrorDiag {
        if let Some(lex_err) = lexer.check_remaining_for_lex_error() {
            lex_err
        } else {
            diag
        }
    };

    loop {
        if cur.kind == TOKEN_EOF {
            if !open_frames.is_empty() {
                let diag = ParseErrorDiag {
                    code: "missing_closing_brace",
                    message: "block reaches end of input before its closing brace",
                    line: cur.line,
                    column: cur.start_col,
                    token_type: Some("eof"),
                    token_value: Some(String::new()),
                    section: build_section(&open_frames, &blocks, src),
                };
                return Err(diag);
            }
            break;
        }

        if cur.kind == TOKEN_CLOSE_BRACE {
            if let Some(frame) = open_frames.pop() {
                let entries_start = flat_entries.len() as u32;
                let entries_len = (child_stack.len() - frame.child_stack_start) as u32;
                flat_entries.extend_from_slice(&child_stack[frame.child_stack_start..]);
                child_stack.truncate(frame.child_stack_start);

                let blk = &mut blocks[frame.block_idx as usize];
                blk.close_line = cur.line;
                blk.close_col = cur.start_col;
                blk.entries_start = entries_start;
                blk.entries_len = entries_len;

                child_stack.push(ENTRY_BLOCK_BIT | frame.block_idx);
                cur = lexer.next_token()?;
                continue;
            } else {
                let diag = ParseErrorDiag {
                    code: "unexpected_closing_brace",
                    message: "closing brace has no matching opening brace",
                    line: cur.line,
                    column: cur.start_col,
                    token_type: Some("close_brace"),
                    token_value: Some("}".to_string()),
                    section: Vec::new(),
                };
                return Err(finish_syntax_error(&mut lexer, diag));
            }
        }

        // Expect a block name or property key (STRING or IDENTIFIER).
        if cur.kind != TOKEN_STRING && cur.kind != TOKEN_IDENTIFIER {
            let val = decode_token_value(src, cur.byte_start, cur.byte_end, cur.flags).into_owned();
            let diag = ParseErrorDiag {
                code: "unexpected_token",
                message: "expected a block name or property key",
                line: cur.line,
                column: cur.start_col,
                token_type: Some(token_type_name(cur.kind)),
                token_value: Some(val),
                section: build_section(&open_frames, &blocks, src),
            };
            return Err(finish_syntax_error(&mut lexer, diag));
        }

        let name_tok = cur;
        let next_tok = lexer.next_token()?;

        if next_tok.kind == TOKEN_OPEN_BRACE {
            let block_idx = blocks.len() as u32;
            blocks.push(BlockRecord {
                name_byte_start: name_tok.byte_start,
                name_byte_end: name_tok.byte_end,
                name_line: name_tok.line,
                name_start_col: name_tok.start_col,
                name_end_col: name_tok.end_col,
                open_line: next_tok.line,
                open_col: next_tok.start_col,
                close_line: 0,
                close_col: 0,
                entries_start: 0,
                entries_len: 0,
                name_flags: name_tok.flags,
            });
            open_frames.push(OpenBlockFrame {
                block_idx,
                child_stack_start: child_stack.len(),
            });
            cur = lexer.next_token()?;
            continue;
        }

        // Property value must be STRING or IDENTIFIER.
        if next_tok.kind != TOKEN_STRING && next_tok.kind != TOKEN_IDENTIFIER {
            let val = if next_tok.kind == TOKEN_EOF {
                String::new()
            } else {
                decode_token_value(src, next_tok.byte_start, next_tok.byte_end, next_tok.flags)
                    .into_owned()
            };
            let diag = ParseErrorDiag {
                code: "incomplete_key_value",
                message: "property key is not followed by a value",
                line: next_tok.line,
                column: next_tok.start_col,
                token_type: Some(token_type_name(next_tok.kind)),
                token_value: Some(val),
                section: build_section(&open_frames, &blocks, src),
            };
            return Err(finish_syntax_error(&mut lexer, diag));
        }

        let prop_idx = props.len() as u32;
        props.push(PropRecord {
            key_byte_start: name_tok.byte_start,
            key_byte_end: name_tok.byte_end,
            val_byte_start: next_tok.byte_start,
            val_byte_end: next_tok.byte_end,
            key_line: name_tok.line,
            key_start_col: name_tok.start_col,
            key_end_col: name_tok.end_col,
            val_line: next_tok.line,
            val_start_col: next_tok.start_col,
            val_end_col: next_tok.end_col,
            key_flags: name_tok.flags,
            val_flags: next_tok.flags,
        });
        child_stack.push(prop_idx);
        cur = lexer.next_token()?;
    }

    let root_entries_start = flat_entries.len() as u32;
    let root_entries_len = child_stack.len() as u32;
    flat_entries.extend_from_slice(&child_stack);

    let eof_pos = SpanPos {
        line: cur.line,
        col: cur.end_col,
    };
    let root_start = if root_entries_len > 0 {
        let first_ref = flat_entries[root_entries_start as usize];
        if (first_ref & ENTRY_BLOCK_BIT) != 0 {
            let b = &blocks[(first_ref & ENTRY_INDEX_MASK) as usize];
            SpanPos {
                line: b.name_line,
                col: b.name_start_col,
            }
        } else {
            let p = &props[first_ref as usize];
            SpanPos {
                line: p.key_line,
                col: p.key_start_col,
            }
        }
    } else {
        SpanPos {
            line: cur.line,
            col: cur.start_col,
        }
    };

    Ok(VmfTreeData {
        source: src.to_owned(),
        props,
        blocks,
        flat_entries,
        root_entries_start,
        root_entries_len,
        root_start,
        root_end: eof_pos,
    })
}

impl VmfTreeData {
    #[inline]
    pub fn prop_eq(&self, a_idx: usize, other: &VmfTreeData, b_idx: usize) -> bool {
        let a = &self.props[a_idx];
        let b = &other.props[b_idx];
        a.key_line == b.key_line
            && a.key_start_col == b.key_start_col
            && a.key_end_col == b.key_end_col
            && a.val_line == b.val_line
            && a.val_start_col == b.val_start_col
            && a.val_end_col == b.val_end_col
            && &self.source[a.key_byte_start as usize..a.key_byte_end as usize]
                == &other.source[b.key_byte_start as usize..b.key_byte_end as usize]
            && &self.source[a.val_byte_start as usize..a.val_byte_end as usize]
                == &other.source[b.val_byte_start as usize..b.val_byte_end as usize]
    }

    pub fn block_eq(&self, a_idx: usize, other: &VmfTreeData, b_idx: usize) -> bool {
        let mut stack = vec![(a_idx, b_idx)];
        while let Some((ai, bi)) = stack.pop() {
            let a = &self.blocks[ai];
            let b = &other.blocks[bi];
            if a.name_line != b.name_line
                || a.name_start_col != b.name_start_col
                || a.name_end_col != b.name_end_col
                || a.open_line != b.open_line
                || a.open_col != b.open_col
                || a.close_line != b.close_line
                || a.close_col != b.close_col
                || a.entries_len != b.entries_len
                || &self.source[a.name_byte_start as usize..a.name_byte_end as usize]
                    != &other.source[b.name_byte_start as usize..b.name_byte_end as usize]
            {
                return false;
            }
            let a_slice = &self.flat_entries
                [a.entries_start as usize..(a.entries_start + a.entries_len) as usize];
            let b_slice = &other.flat_entries
                [b.entries_start as usize..(b.entries_start + b.entries_len) as usize];
            for (&ea, &eb) in a_slice.iter().zip(b_slice.iter()) {
                let a_is_blk = (ea & ENTRY_BLOCK_BIT) != 0;
                let b_is_blk = (eb & ENTRY_BLOCK_BIT) != 0;
                if a_is_blk != b_is_blk {
                    return false;
                }
                if a_is_blk {
                    stack.push((
                        (ea & ENTRY_INDEX_MASK) as usize,
                        (eb & ENTRY_INDEX_MASK) as usize,
                    ));
                } else if !self.prop_eq(ea as usize, other, eb as usize) {
                    return false;
                }
            }
        }
        true
    }

    pub fn doc_eq(&self, other: &VmfTreeData) -> bool {
        if self.root_start != other.root_start
            || self.root_end != other.root_end
            || self.root_entries_len != other.root_entries_len
        {
            return false;
        }
        let a_slice = &self.flat_entries
            [self.root_entries_start as usize..(self.root_entries_start + self.root_entries_len) as usize];
        let b_slice = &other.flat_entries[other.root_entries_start as usize
            ..(other.root_entries_start + other.root_entries_len) as usize];
        for (&ea, &eb) in a_slice.iter().zip(b_slice.iter()) {
            let a_is_blk = (ea & ENTRY_BLOCK_BIT) != 0;
            let b_is_blk = (eb & ENTRY_BLOCK_BIT) != 0;
            if a_is_blk != b_is_blk {
                return false;
            }
            if a_is_blk {
                if !self.block_eq(
                    (ea & ENTRY_INDEX_MASK) as usize,
                    other,
                    (eb & ENTRY_INDEX_MASK) as usize,
                ) {
                    return false;
                }
            } else if !self.prop_eq(ea as usize, other, eb as usize) {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_bom_comments_crlf_utf8_and_escapes() {
        let vmf = "\u{FEFF}// BSPSource comment äöü\r\nworld\r\n{\r\n\t\"id\" \"1\"\r\n\t\"msg\" \"say \\\"hi\\\" // äöü C:\\\\tmp\\n\"\r\n}\r\n";
        let tree = parse_raw_tree(vmf).expect("valid VMF");
        assert_eq!(tree.root_entries_len, 1);
        assert_eq!(tree.blocks.len(), 1);
        let blk = &tree.blocks[0];
        assert_eq!(
            decode_token_value(&tree.source, blk.name_byte_start, blk.name_byte_end, blk.name_flags),
            "world"
        );
        assert_eq!(blk.name_line, 2);
        assert_eq!(blk.name_start_col, 1);
        assert_eq!(tree.props.len(), 2);
        let p1 = &tree.props[1];
        assert_eq!(
            decode_token_value(&tree.source, p1.val_byte_start, p1.val_byte_end, p1.val_flags),
            "say \"hi\" // äöü C:\\tmp\\n"
        );
    }

    #[test]
    fn reports_exact_diagnostics() {
        let err = parse_raw_tree("}").unwrap_err();
        assert_eq!(err.code, "unexpected_closing_brace");
        assert_eq!((err.line, err.column), (1, 1));

        let err2 = parse_raw_tree("world {\n  \"k\" \"unterminated\n}").unwrap_err();
        assert_eq!(err2.code, "unterminated_string");
        assert_eq!((err2.line, err2.column), (2, 7));

        let err3 = parse_raw_tree("world\n{\n\t\"id\" \"1\"\n").unwrap_err();
        assert_eq!(err3.code, "missing_closing_brace");
        assert_eq!((err3.line, err3.column), (4, 1));
        assert_eq!(err3.section, vec!["world"]);
    }
}
