use std::fs;
use std::path::Path;

use crate::fs_guard::{collect_grouped_idents, detect_cfg_test_attr, is_ident, skip_cfg_test_item};
use crate::fs_guard_lexer::{Token, TokenKind, tokenize};
use crate::lines::{collect_rust_files, display_relative_path};

const FORBIDDEN_TRIG_FNS: &[&str] = &[
    "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "sin_cos",
];

const FORBIDDEN_EGUI_POPUPS: &[&str] = &["Window", "Modal"];
const FORBIDDEN_RFD_POPUPS: &[&str] = &["MessageDialog", "AsyncMessageDialog"];

pub fn check_crate_hygiene(
    workspace_root: &Path,
    crate_dir: &Path,
    crate_name: &str,
) -> Vec<String> {
    let src_dir = crate_dir.join("src");
    if !src_dir.exists() {
        return Vec::new();
    }

    let mut files = Vec::new();
    if let Err(err) = collect_rust_files(&src_dir, &mut files) {
        return vec![err];
    }
    files.sort();

    let forbid_modal_popups = crate_name == "omni-app";
    let mut errors = Vec::new();

    for path in files {
        let rel = display_relative_path(workspace_root, &path);
        match fs::read_to_string(&path) {
            Ok(source) => {
                for violation in scan_production_hygiene(&source, forbid_modal_popups) {
                    errors.push(format!(
                        "{rel}:{}: {} in `{crate_name}`",
                        violation.line, violation.message
                    ));
                }
            }
            Err(err) => errors.push(format!("failed to read `{rel}`: {err}")),
        }
    }

    errors
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HygieneViolation {
    pub line: usize,
    pub message: String,
}

pub fn scan_production_hygiene(source: &str, forbid_modal_popups: bool) -> Vec<HygieneViolation> {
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

        check_stdlib_trig(&tokens, i, &mut violations);
        check_unfinished_stubs(&tokens, i, &mut violations);
        if forbid_modal_popups {
            check_modal_popups(&tokens, i, &mut violations);
        }

        i += 1;
    }

    violations
}

fn check_stdlib_trig(tokens: &[Token], i: usize, out: &mut Vec<HygieneViolation>) {
    if tokens[i].kind == TokenKind::Dot
        && let Some(Token {
            kind: TokenKind::Ident(name),
            line,
        }) = tokens.get(i + 1)
        && FORBIDDEN_TRIG_FNS.contains(&name.as_str())
        && tokens
            .get(i + 2)
            .is_some_and(|tok| tok.kind == TokenKind::LParen)
    {
        out.push(HygieneViolation {
            line: *line,
            message: trig_error_message(&format!(".{name}()")),
        });
        return;
    }

    if (is_ident(&tokens[i], "f32") || is_ident(&tokens[i], "f64"))
        && tokens
            .get(i + 1)
            .is_some_and(|tok| tok.kind == TokenKind::ColonColon)
        && let TokenKind::Ident(ty) = &tokens[i].kind
    {
        if let Some(Token {
            kind: TokenKind::Ident(name),
            line,
        }) = tokens.get(i + 2)
        {
            if FORBIDDEN_TRIG_FNS.contains(&name.as_str()) {
                out.push(HygieneViolation {
                    line: *line,
                    message: trig_error_message(&format!("{ty}::{name}")),
                });
            }
        } else if tokens
            .get(i + 2)
            .is_some_and(|tok| tok.kind == TokenKind::LBrace)
        {
            collect_grouped_idents(tokens, i + 2, FORBIDDEN_TRIG_FNS, &mut |line, name| {
                out.push(HygieneViolation {
                    line,
                    message: trig_error_message(&format!("{ty}::{name}")),
                });
            });
        }
    }
}

fn check_unfinished_stubs(tokens: &[Token], i: usize, out: &mut Vec<HygieneViolation>) {
    if let TokenKind::Ident(name) = &tokens[i].kind
        && matches!(name.as_str(), "todo" | "unimplemented")
        && tokens
            .get(i + 1)
            .is_some_and(|tok| tok.kind == TokenKind::Bang)
    {
        out.push(HygieneViolation {
            line: tokens[i].line,
            message: format!(
                "forbidden `{name}!` stub in production code (complete the vertical slice before finishing)"
            ),
        });
    }
}

fn check_modal_popups(tokens: &[Token], i: usize, out: &mut Vec<HygieneViolation>) {
    check_namespaced_ban(
        tokens,
        i,
        "egui",
        FORBIDDEN_EGUI_POPUPS,
        "BAUPLAN.md section 8: use inline cards/popovers, never modal popup windows",
        out,
    );
    check_namespaced_ban(
        tokens,
        i,
        "rfd",
        FORBIDDEN_RFD_POPUPS,
        "BAUPLAN.md section 8: use inline banners/popovers instead of OS modal message dialogs",
        out,
    );
}

fn check_namespaced_ban(
    tokens: &[Token],
    i: usize,
    namespace: &str,
    banned: &[&str],
    rule_hint: &str,
    out: &mut Vec<HygieneViolation>,
) {
    if !is_ident(&tokens[i], namespace)
        || !tokens
            .get(i + 1)
            .is_some_and(|tok| tok.kind == TokenKind::ColonColon)
    {
        return;
    }

    if let Some(Token {
        kind: TokenKind::Ident(item),
        line,
    }) = tokens.get(i + 2)
    {
        if banned.contains(&item.as_str()) {
            out.push(HygieneViolation {
                line: *line,
                message: format!("forbidden `{namespace}::{item}` ({rule_hint})"),
            });
        }
    } else if tokens
        .get(i + 2)
        .is_some_and(|tok| tok.kind == TokenKind::LBrace)
    {
        collect_grouped_idents(tokens, i + 2, banned, &mut |line, item| {
            out.push(HygieneViolation {
                line,
                message: format!("forbidden `{namespace}::{item}` ({rule_hint})"),
            });
        });
    }
}

fn trig_error_message(symbol: &str) -> String {
    format!(
        "forbidden stdlib float trig `{symbol}` (BAUPLAN.md section 6: use `glam` with `libm`, \
         e.g. `DVec2::from_angle` / `to_angle` / `DQuat::from_axis_angle`)"
    )
}
