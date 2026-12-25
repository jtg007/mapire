//! Tokenizer and primitive argument helpers for Valve Forge Game Data (`.fgd`) files.

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Tok {
    At,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Eq,
    Colon,
    Comma,
    Plus,
    Str(String),
    Atom(String),
}

/// Tokenize one `.fgd` source string, stripping UTF-8 BOM, whitespace, and `//` line comments.
pub(crate) fn tokenize_fgd(src: &str) -> Vec<Tok> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = if n >= 3 && bytes[0] == 0xEF && bytes[1] == 0xBB && bytes[2] == 0xBF {
        3
    } else {
        0
    };
    let mut out = Vec::with_capacity(n / 8);

    while i < n {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        match b {
            b'@' => {
                out.push(Tok::At);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b'[' => {
                out.push(Tok::LBracket);
                i += 1;
            }
            b']' => {
                out.push(Tok::RBracket);
                i += 1;
            }
            b'=' => {
                out.push(Tok::Eq);
                i += 1;
            }
            b':' => {
                out.push(Tok::Colon);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'"' => {
                out.push(Tok::Str(read_quoted_string(bytes, &mut i)));
            }
            _ => {
                let start = i;
                i += 1;
                while i < n && !is_fgd_sep(bytes[i]) {
                    i += 1;
                }
                let atom = String::from_utf8_lossy(&bytes[start..i]).into_owned();
                out.push(Tok::Atom(atom));
            }
        }
    }
    out
}

fn read_quoted_string(bytes: &[u8], i: &mut usize) -> String {
    let n = bytes.len();
    *i += 1; // consume opening '"'
    let mut s = String::new();
    while *i < n && bytes[*i] != b'"' {
        if bytes[*i] == b'\\' && *i + 1 < n {
            let next = bytes[*i + 1];
            if next == b'"' || next == b'\\' {
                s.push(next as char);
                *i += 2;
                continue;
            }
        }
        let start = *i;
        *i += 1;
        while *i < n && bytes[*i] != b'"' && bytes[*i] != b'\\' {
            *i += 1;
        }
        s.push_str(&String::from_utf8_lossy(&bytes[start..*i]));
    }
    if *i < n && bytes[*i] == b'"' {
        *i += 1;
    }
    s
}

#[inline]
fn is_fgd_sep(b: u8) -> bool {
    b.is_ascii_whitespace()
        || matches!(
            b,
            b'@' | b'(' | b')' | b'[' | b']' | b'=' | b':' | b',' | b'+' | b'"'
        )
}

pub(crate) fn parse_color_args(args: &[Tok]) -> Option<[u8; 3]> {
    let nums: Vec<u8> = args
        .iter()
        .filter_map(|t| match t {
            Tok::Atom(s) => s.parse::<u8>().ok(),
            _ => None,
        })
        .collect();
    (nums.len() >= 3).then(|| [nums[0], nums[1], nums[2]])
}

pub(crate) fn parse_size_args(args: &[Tok]) -> Option<([f64; 3], [f64; 3])> {
    let nums: Vec<f64> = args
        .iter()
        .filter_map(|t| match t {
            Tok::Atom(s) => s.parse::<f64>().ok(),
            _ => None,
        })
        .collect();
    (nums.len() >= 6).then(|| ([nums[0], nums[1], nums[2]], [nums[3], nums[4], nums[5]]))
}
