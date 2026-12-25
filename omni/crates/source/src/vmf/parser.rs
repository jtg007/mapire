//! Zero-recursion flat-arena Valve KeyValues (`.vmf`) parser.

use std::borrow::Cow;

use super::lexer::{
    Lexer, ParseErrorDiag, SpanPos, TOKEN_CLOSE_BRACE, TOKEN_EOF, TOKEN_IDENTIFIER,
    TOKEN_OPEN_BRACE, TOKEN_STRING, decode_token_value, token_type_name,
};

pub const ENTRY_BLOCK_BIT: u32 = 0x8000_0000;
pub const ENTRY_INDEX_MASK: u32 = 0x7FFF_FFFF;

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

    loop {
        if cur.kind == TOKEN_EOF {
            if !open_frames.is_empty() {
                return Err(ParseErrorDiag {
                    code: "missing_closing_brace",
                    message: "block reaches end of input before its closing brace",
                    line: cur.line,
                    column: cur.start_col,
                    token_type: Some("eof"),
                    token_value: Some(String::new()),
                    section: build_section(&open_frames, &blocks, src),
                });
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
            }
            let diag = ParseErrorDiag {
                code: "unexpected_closing_brace",
                message: "closing brace has no matching opening brace",
                line: cur.line,
                column: cur.start_col,
                token_type: Some("close_brace"),
                token_value: Some("}".to_owned()),
                section: Vec::new(),
            };
            return Err(finish_syntax_error(&mut lexer, diag));
        }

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
    let root_start = compute_root_start(
        &flat_entries,
        root_entries_start,
        root_entries_len,
        &blocks,
        &props,
        SpanPos {
            line: cur.line,
            col: cur.start_col,
        },
    );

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

fn build_section(frames: &[OpenBlockFrame], blocks: &[BlockRecord], src: &str) -> Vec<String> {
    frames
        .iter()
        .map(|f| {
            let blk = &blocks[f.block_idx as usize];
            decode_token_value(src, blk.name_byte_start, blk.name_byte_end, blk.name_flags)
                .into_owned()
        })
        .collect()
}

fn finish_syntax_error(lexer: &mut Lexer<'_>, diag: ParseErrorDiag) -> ParseErrorDiag {
    lexer.check_remaining_for_lex_error().unwrap_or(diag)
}

fn compute_root_start(
    flat_entries: &[u32],
    root_entries_start: u32,
    root_entries_len: u32,
    blocks: &[BlockRecord],
    props: &[PropRecord],
    fallback: SpanPos,
) -> SpanPos {
    if root_entries_len == 0 {
        return fallback;
    }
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
}

impl VmfTreeData {
    #[inline]
    pub fn root_entries(&self) -> &[u32] {
        let start = self.root_entries_start as usize;
        &self.flat_entries[start..start + self.root_entries_len as usize]
    }

    #[inline]
    pub fn block_entries(&self, block_idx: usize) -> &[u32] {
        let blk = &self.blocks[block_idx];
        let start = blk.entries_start as usize;
        &self.flat_entries[start..start + blk.entries_len as usize]
    }

    #[inline]
    pub fn block_name(&self, block_idx: usize) -> Cow<'_, str> {
        let blk = &self.blocks[block_idx];
        decode_token_value(
            &self.source,
            blk.name_byte_start,
            blk.name_byte_end,
            blk.name_flags,
        )
    }

    #[inline]
    pub fn prop_key_val(&self, prop_idx: usize) -> (Cow<'_, str>, Cow<'_, str>) {
        let p = &self.props[prop_idx];
        (
            decode_token_value(&self.source, p.key_byte_start, p.key_byte_end, p.key_flags),
            decode_token_value(&self.source, p.val_byte_start, p.val_byte_end, p.val_flags),
        )
    }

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
            && self.source[a.key_byte_start as usize..a.key_byte_end as usize]
                == other.source[b.key_byte_start as usize..b.key_byte_end as usize]
            && self.source[a.val_byte_start as usize..a.val_byte_end as usize]
                == other.source[b.val_byte_start as usize..b.val_byte_end as usize]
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
                || self.source[a.name_byte_start as usize..a.name_byte_end as usize]
                    != other.source[b.name_byte_start as usize..b.name_byte_end as usize]
            {
                return false;
            }
            let a_slice = self.block_entries(ai);
            let b_slice = other.block_entries(bi);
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
        for (&ea, &eb) in self.root_entries().iter().zip(other.root_entries().iter()) {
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
        assert_eq!(tree.block_name(0), "world");
        assert_eq!(tree.blocks[0].name_line, 2);
        assert_eq!(tree.blocks[0].name_start_col, 1);
        assert_eq!(tree.props.len(), 2);
        let (k1, v1) = tree.prop_key_val(1);
        assert_eq!(k1, "msg");
        assert_eq!(v1, "say \"hi\" // äöü C:\\tmp\\n");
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
