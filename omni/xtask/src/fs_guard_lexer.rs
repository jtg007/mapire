#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    Ident(String),
    ColonColon,
    Dot,
    Hash,
    Bang,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    LParen,
    RParen,
    Semi,
    Comma,
    Other,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub kind: TokenKind,
    pub line: usize,
}

pub fn tokenize(source: &str) -> Vec<Token> {
    let chars: Vec<char> = source.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    let mut line = 1usize;

    while i < chars.len() {
        let ch = chars[i];

        if ch == '\n' {
            line += 1;
            i += 1;
            continue;
        }
        if ch.is_whitespace() {
            i += 1;
            continue;
        }

        if ch == '/' && chars.get(i + 1) == Some(&'/') {
            i += 2;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if ch == '/' && chars.get(i + 1) == Some(&'*') {
            i = skip_block_comment(&chars, i + 2, &mut line);
            continue;
        }

        if let Some(next_i) = try_skip_raw_string(&chars, i, &mut line) {
            tokens.push(Token {
                kind: TokenKind::Other,
                line,
            });
            i = next_i;
            continue;
        }
        if let Some(next_i) = try_skip_quoted_string(&chars, i, &mut line) {
            tokens.push(Token {
                kind: TokenKind::Other,
                line,
            });
            i = next_i;
            continue;
        }
        if let Some(next_i) = try_skip_char_literal(&chars, i) {
            tokens.push(Token {
                kind: TokenKind::Other,
                line,
            });
            i = next_i;
            continue;
        }

        if ch == ':' && chars.get(i + 1) == Some(&':') {
            tokens.push(Token {
                kind: TokenKind::ColonColon,
                line,
            });
            i += 2;
            continue;
        }

        if ch.is_ascii_alphabetic() || ch == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let ident: String = chars[start..i].iter().collect();
            tokens.push(Token {
                kind: TokenKind::Ident(ident),
                line,
            });
            continue;
        }

        let kind = match ch {
            '.' => TokenKind::Dot,
            '#' => TokenKind::Hash,
            '!' => TokenKind::Bang,
            '[' => TokenKind::LBracket,
            ']' => TokenKind::RBracket,
            '{' => TokenKind::LBrace,
            '}' => TokenKind::RBrace,
            '(' => TokenKind::LParen,
            ')' => TokenKind::RParen,
            ';' => TokenKind::Semi,
            ',' => TokenKind::Comma,
            _ => TokenKind::Other,
        };
        tokens.push(Token { kind, line });
        i += 1;
    }

    tokens
}

fn skip_block_comment(chars: &[char], mut i: usize, line: &mut usize) -> usize {
    let mut depth = 1usize;
    while i < chars.len() && depth > 0 {
        if chars[i] == '\n' {
            *line += 1;
            i += 1;
        } else if chars[i] == '/' && chars.get(i + 1) == Some(&'*') {
            depth += 1;
            i += 2;
        } else if chars[i] == '*' && chars.get(i + 1) == Some(&'/') {
            depth -= 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    i
}

fn try_skip_raw_string(chars: &[char], start: usize, line: &mut usize) -> Option<usize> {
    let mut idx = start;
    if matches!(chars[idx], 'b' | 'c') && chars.get(idx + 1) == Some(&'r') {
        idx += 2;
    } else if chars[idx] == 'r' {
        idx += 1;
    } else {
        return None;
    }

    let mut hashes = 0usize;
    while chars.get(idx) == Some(&'#') {
        hashes += 1;
        idx += 1;
    }
    if chars.get(idx) != Some(&'"') {
        return None;
    }
    idx += 1;

    while idx < chars.len() {
        if chars[idx] == '\n' {
            *line += 1;
            idx += 1;
            continue;
        }
        if chars[idx] == '"' {
            let mut matched = 0usize;
            while matched < hashes && chars.get(idx + 1 + matched) == Some(&'#') {
                matched += 1;
            }
            if matched == hashes {
                return Some(idx + 1 + hashes);
            }
        }
        idx += 1;
    }

    Some(chars.len())
}

fn try_skip_quoted_string(chars: &[char], start: usize, line: &mut usize) -> Option<usize> {
    let mut idx = start;
    if matches!(chars[idx], 'b' | 'c') && chars.get(idx + 1) == Some(&'"') {
        idx += 2;
    } else if chars[idx] == '"' {
        idx += 1;
    } else {
        return None;
    }

    while idx < chars.len() {
        match chars[idx] {
            '\\' => {
                if chars.get(idx + 1) == Some(&'\n') {
                    *line += 1;
                }
                idx += 2;
            }
            '\n' => {
                *line += 1;
                idx += 1;
            }
            '"' => return Some(idx + 1),
            _ => idx += 1,
        }
    }

    Some(chars.len())
}

fn try_skip_char_literal(chars: &[char], start: usize) -> Option<usize> {
    let mut idx = start;
    if chars[idx] == 'b' && chars.get(idx + 1) == Some(&'\'') {
        idx += 2;
    } else if chars[idx] == '\'' {
        idx += 1;
    } else {
        return None;
    }

    if chars.get(idx) == Some(&'\\') {
        idx += 2;
        while idx < chars.len() && chars[idx] != '\'' && chars[idx] != '\n' {
            idx += 1;
        }
        if chars.get(idx) == Some(&'\'') {
            return Some(idx + 1);
        }
        return None;
    }

    if idx + 1 < chars.len() && chars[idx] != '\n' && chars[idx] != '\'' && chars[idx + 1] == '\'' {
        return Some(idx + 2);
    }

    None
}
