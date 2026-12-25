//! Zero-recursion streaming Valve KeyValues (`.vmf`) lexer.
//!
//! Handles optional leading UTF-8 BOM, `LF`/`CRLF`/`CR` line endings, `//` line
//! comments outside quoted strings, escaped `\"` and `\\` in quoted strings, and
//! 1-based line and Unicode-scalar column spans.

use std::borrow::Cow;
use std::fmt;

pub const TOKEN_STRING: u8 = 0;
pub const TOKEN_IDENTIFIER: u8 = 1;
pub const TOKEN_OPEN_BRACE: u8 = 2;
pub const TOKEN_CLOSE_BRACE: u8 = 3;
pub const TOKEN_EOF: u8 = 4;

pub const FLAG_QUOTED: u8 = 1 << 0;
pub const FLAG_HAS_BACKSLASH: u8 = 1 << 1;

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

impl fmt::Display for ParseErrorDiag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "VMF parse error [{}] at {}:{}: {}",
            self.code, self.line, self.column, self.message
        )?;
        if !self.section.is_empty() {
            write!(f, " (in {})", self.section.join("/"))?;
        }
        Ok(())
    }
}

impl std::error::Error for ParseErrorDiag {}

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

/// Decode a token slice according to Valve KeyValues quoted string escape semantics.
///
/// Returns a zero-copy borrowed `&str` for unquoted identifiers and quoted strings
/// without backslashes.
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

pub(crate) struct Lexer<'a> {
    bytes: &'a [u8],
    idx: usize,
    line: u32,
    col: u32,
}

impl<'a> Lexer<'a> {
    #[inline]
    pub(crate) fn new(src: &'a str) -> Self {
        let bytes = src.as_bytes();
        let mut idx = 0usize;
        let mut col = 1u32;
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
    pub(crate) fn next_token(&mut self) -> Result<RawTokenRecord, ParseErrorDiag> {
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

            if b == b'"' {
                return self.scan_quoted_string();
            }

            return Ok(self.scan_identifier(b));
        }
    }

    fn scan_quoted_string(&mut self) -> Result<RawTokenRecord, ParseErrorDiag> {
        let bytes = self.bytes;
        let n = bytes.len();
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
                if self.idx + 1 >= n || bytes[self.idx + 1] == b'\r' || bytes[self.idx + 1] == b'\n'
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

        Err(ParseErrorDiag {
            code: "unterminated_string",
            message: "quoted string ends before its closing quote",
            line: start_line,
            column: start_col,
            token_type: Some("string"),
            token_value: None,
            section: Vec::new(),
        })
    }

    fn scan_identifier(&mut self, first_byte: u8) -> RawTokenRecord {
        let bytes = self.bytes;
        let n = bytes.len();
        let byte_start = self.idx as u32;
        let start_col = self.col;
        let mut ascii_only = first_byte < 0x80;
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
        RawTokenRecord {
            kind: TOKEN_IDENTIFIER,
            flags: 0,
            byte_start,
            byte_end: self.idx as u32,
            line: self.line,
            start_col,
            end_col: self.col,
        }
    }

    /// Drain remaining tokens to surface any tokenizer error on malformed input.
    pub(crate) fn check_remaining_for_lex_error(&mut self) -> Option<ParseErrorDiag> {
        loop {
            match self.next_token() {
                Ok(tok) if tok.kind == TOKEN_EOF => return None,
                Ok(_) => continue,
                Err(err) => return Some(err),
            }
        }
    }
}

/// Tokenize VMF text into flat token records.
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenizes_bom_comments_line_endings_and_escapes() {
        let src = "\u{FEFF}// comment äöü\r\nworld\r{\n\t\"k\" \"a \\\"b\\\" \\\\c\\n\"\n}";
        let tokens = tokenize_raw(src).expect("tokens");
        assert_eq!(tokens.len(), 6);
        assert_eq!(tokens[0].kind, TOKEN_IDENTIFIER);
        assert_eq!(tokens[0].line, 2);
        assert_eq!(tokens[0].start_col, 1);
        assert_eq!(tokens[1].kind, TOKEN_OPEN_BRACE);
        assert_eq!(tokens[1].line, 3);
        let val = decode_token_value(
            src,
            tokens[3].byte_start,
            tokens[3].byte_end,
            tokens[3].flags,
        );
        assert_eq!(val, "a \"b\" \\c\\n");
        assert_eq!(tokens[5].kind, TOKEN_EOF);
    }

    #[test]
    fn reports_unterminated_string_with_line_and_col() {
        let err = tokenize_raw("world {\n  \"k\" \"oops\n}").unwrap_err();
        assert_eq!(err.code, "unterminated_string");
        assert_eq!((err.line, err.column), (2, 7));
    }
}
