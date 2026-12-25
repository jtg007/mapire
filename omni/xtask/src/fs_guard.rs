use std::fs;
use std::path::Path;

use crate::fs_guard_lexer::{Token, TokenKind, tokenize};
use crate::lines::{collect_rust_files, display_relative_path};

pub fn check_no_std_fs(workspace_root: &Path, crate_dir: &Path, crate_name: &str) -> Vec<String> {
    let src_dir = crate_dir.join("src");
    if !src_dir.exists() {
        return Vec::new();
    }

    let mut files = Vec::new();
    if let Err(err) = collect_rust_files(&src_dir, &mut files) {
        return vec![err];
    }
    files.sort();

    let mut errors = Vec::new();
    for path in files {
        let rel = display_relative_path(workspace_root, &path);
        match fs::read_to_string(&path) {
            Ok(source) => {
                for line in find_std_fs_lines(&source) {
                    errors.push(format!(
                        "{rel}:{line}: forbidden `std::fs` usage in `{crate_name}` \
                         (BAUPLAN.md section 3: no filesystem access)"
                    ));
                }
            }
            Err(err) => {
                errors.push(format!("failed to read `{rel}`: {err}"));
            }
        }
    }

    errors
}

pub fn find_std_fs_lines(source: &str) -> Vec<usize> {
    let tokens = tokenize(source);
    let mut violations = Vec::new();
    let mut i = 0;

    while i < tokens.len() {
        if let Some(is_inner) = detect_cfg_test_attr(&tokens, i) {
            if is_inner {
                break;
            }
            i = skip_cfg_test_item(&tokens, i);
            continue;
        }

        if is_ident(&tokens[i], "std")
            && i + 2 < tokens.len()
            && tokens[i + 1].kind == TokenKind::ColonColon
        {
            if is_ident(&tokens[i + 2], "fs") {
                violations.push(tokens[i].line);
            } else if tokens[i + 2].kind == TokenKind::LBrace {
                collect_grouped_idents(&tokens, i + 2, &["fs"], &mut |line, _| {
                    violations.push(line);
                });
            }
        }

        i += 1;
    }

    violations
}

pub(crate) fn is_ident(token: &Token, expected: &str) -> bool {
    matches!(&token.kind, TokenKind::Ident(name) if name == expected)
}

pub(crate) fn detect_cfg_test_attr(tokens: &[Token], start: usize) -> Option<bool> {
    if tokens.get(start)?.kind != TokenKind::Hash {
        return None;
    }

    let (is_inner, bracket_start) = match tokens.get(start + 1)?.kind {
        TokenKind::Bang => (true, start + 2),
        TokenKind::LBracket => (false, start + 1),
        _ => return None,
    };

    if tokens.get(bracket_start)?.kind != TokenKind::LBracket {
        return None;
    }

    let bracket_end = find_matching(
        tokens,
        bracket_start,
        TokenKind::LBracket,
        TokenKind::RBracket,
    )?;
    let inner = &tokens[bracket_start + 1..bracket_end];
    if inner.len() == 4
        && is_ident(&inner[0], "cfg")
        && inner[1].kind == TokenKind::LParen
        && is_ident(&inner[2], "test")
        && inner[3].kind == TokenKind::RParen
    {
        Some(is_inner)
    } else {
        None
    }
}

pub(crate) fn skip_cfg_test_item(tokens: &[Token], start: usize) -> usize {
    let mut i = start;

    while i < tokens.len() && tokens[i].kind == TokenKind::Hash {
        if tokens
            .get(i + 1)
            .is_some_and(|t| t.kind == TokenKind::LBracket)
            && let Some(end) =
                find_matching(tokens, i + 1, TokenKind::LBracket, TokenKind::RBracket)
        {
            i = end + 1;
            continue;
        }
        break;
    }

    while i < tokens.len() {
        match tokens[i].kind {
            TokenKind::Semi => return i + 1,
            TokenKind::LBrace => {
                return find_matching(tokens, i, TokenKind::LBrace, TokenKind::RBrace)
                    .map_or(tokens.len(), |end| end + 1);
            }
            _ => i += 1,
        }
    }

    tokens.len()
}

pub(crate) fn collect_grouped_idents<'a>(
    tokens: &'a [Token],
    lbrace_idx: usize,
    targets: &[&str],
    on_match: &mut dyn FnMut(usize, &'a str),
) {
    let Some(end) = find_matching(tokens, lbrace_idx, TokenKind::LBrace, TokenKind::RBrace) else {
        return;
    };

    let mut depth = 0usize;
    let mut at_item_start = true;
    for token in &tokens[lbrace_idx + 1..end] {
        match token.kind {
            TokenKind::LBrace => {
                depth += 1;
                at_item_start = false;
            }
            TokenKind::RBrace => {
                depth = depth.saturating_sub(1);
                at_item_start = false;
            }
            TokenKind::Comma if depth == 0 => {
                at_item_start = true;
            }
            TokenKind::Ident(ref name) if depth == 0 && at_item_start => {
                if targets.contains(&name.as_str()) {
                    on_match(token.line, name.as_str());
                }
                at_item_start = false;
            }
            _ if depth == 0 => {
                at_item_start = false;
            }
            _ => {}
        }
    }
}

fn find_matching(
    tokens: &[Token],
    open_idx: usize,
    open: TokenKind,
    close: TokenKind,
) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, token) in tokens.iter().enumerate().skip(open_idx) {
        if token.kind == open {
            depth += 1;
        } else if token.kind == close {
            depth -= 1;
            if depth == 0 {
                return Some(idx);
            }
        }
    }
    None
}
