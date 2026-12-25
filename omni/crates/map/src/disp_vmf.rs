//! Lossless Valve Source VMF `dispinfo { ... }` parser and canonical formatter.

use std::fmt::Write as _;

use crate::disp_grid::{DisplacementGrid, clean_alpha, clean_f64, clean_vec3, side_for_power};
use crate::error::GeometryError;

enum Tok<'a> {
    LBrace,
    RBrace(usize),
    Word(&'a str, usize),
}

/// Parses a full `"dispinfo { ... }"` block or its inner key-value body into [`DisplacementGrid`].
pub fn parse_dispinfo_vmf(raw: &str) -> Result<DisplacementGrid, GeometryError> {
    let tokens = tokenize_vmf(raw);
    let (mut pos, has_outer) = match (tokens.first(), tokens.get(1)) {
        (Some(Tok::Word(w, _)), Some(Tok::LBrace)) if w.eq_ignore_ascii_case("dispinfo") => {
            (2, true)
        }
        _ => (0, false),
    };
    let (mut power, mut start_pos, mut elev, mut subdiv, mut flags) =
        (None::<u8>, [0.0; 3], 0.0, false, 0u32);
    let mut rows: [Vec<(usize, &str)>; 6] = Default::default();
    let (mut has_tags, mut allowed, mut extras) = (false, None, Vec::new());

    while pos < tokens.len() {
        match tokens[pos] {
            Tok::RBrace(_) if has_outer => break,
            Tok::RBrace(_) | Tok::LBrace => pos += 1,
            Tok::Word(key, start) => {
                if matches!(tokens.get(pos + 1), Some(Tok::LBrace)) {
                    let (bs, be, next) = capture_subblock(&tokens, pos + 1);
                    let body = &tokens[bs..be];
                    match key.to_ascii_lowercase().as_str() {
                        "normals" => collect_rows(body, &mut rows[0]),
                        "distances" => collect_rows(body, &mut rows[1]),
                        "offsets" => collect_rows(body, &mut rows[2]),
                        "offset_normals" => collect_rows(body, &mut rows[3]),
                        "alphas" => collect_rows(body, &mut rows[4]),
                        "triangle_tags" => {
                            has_tags = true;
                            collect_rows(body, &mut rows[5]);
                        }
                        "allowed_verts" => allowed = Some(parse_allowed_verts(body)),
                        _ => {
                            let end = match tokens.get(next.saturating_sub(1)) {
                                Some(Tok::RBrace(e)) => *e,
                                Some(Tok::Word(t, s)) => s + t.len(),
                                _ => raw.len(),
                            };
                            let snippet = raw[start..end.min(raw.len())].trim();
                            if !snippet.is_empty() {
                                extras.push(snippet.to_owned());
                            }
                        }
                    }
                    pos = next;
                } else if let Some(Tok::Word(val, _)) = tokens.get(pos + 1) {
                    match key.to_ascii_lowercase().as_str() {
                        "power" => {
                            power = val
                                .trim()
                                .parse::<u8>()
                                .ok()
                                .filter(|p| (2..=4).contains(p));
                        }
                        "startposition" => {
                            if let Some(sp) = parse_bracket_vec3(val) {
                                start_pos = clean_vec3(sp);
                            }
                        }
                        "elevation" => {
                            if let Ok(e) = val.trim().parse::<f64>()
                                && e.is_finite()
                            {
                                elev = clean_f64(e);
                            }
                        }
                        "subdiv" => {
                            let v = val.trim();
                            subdiv = !v.is_empty() && v != "0" && !v.eq_ignore_ascii_case("false");
                        }
                        "flags" => flags = val.trim().parse::<u32>().unwrap_or(flags),
                        _ => {}
                    }
                    pos += 2;
                } else {
                    pos += 1;
                }
            }
        }
    }

    let power = power.ok_or(GeometryError::DegenerateBounds)?;
    let mut grid = DisplacementGrid::flat(power, start_pos)?;
    grid.elevation = elev;
    grid.subdiv = subdiv;
    grid.flags = flags;
    grid.allowed_verts = allowed;
    grid.extra_vmf_blocks = extras;

    let s = side_for_power(power);
    apply_vec3_rows(&mut grid.normals, s, &rows[0]);
    apply_scalar_rows(&mut grid.distances, s, &rows[1], |t| {
        t.parse::<f64>()
            .ok()
            .filter(|v| v.is_finite())
            .map(clean_f64)
    });
    apply_vec3_rows(&mut grid.offsets, s, &rows[2]);
    apply_vec3_rows(&mut grid.offset_normals, s, &rows[3]);
    apply_scalar_rows(&mut grid.alphas, s, &rows[4], |t| {
        t.parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .map(clean_alpha)
    });
    if has_tags {
        let cols = (s - 1) * 2;
        let mut tags = vec![0u16; (s - 1) * cols];
        apply_scalar_rows(&mut tags, cols, &rows[5], |t| t.parse::<u16>().ok());
        grid.triangle_tags = tags;
    }
    Ok(grid)
}

/// Formats a [`DisplacementGrid`] as canonical Valve Hammer/VBSP `dispinfo { ... }` VMF text.
pub fn format_dispinfo_vmf(grid: &DisplacementGrid) -> String {
    let g = grid.normalized();
    let s = g.side();
    let mut out = String::with_capacity(2048);
    out.push_str("dispinfo\n{\n");
    let _ = writeln!(out, "\t\"power\" \"{}\"", g.power);
    let _ = writeln!(
        out,
        "\t\"startposition\" \"[{} {} {}]\"",
        fmt_num(g.start_pos[0]),
        fmt_num(g.start_pos[1]),
        fmt_num(g.start_pos[2])
    );
    if g.flags != 0 {
        let _ = writeln!(out, "\t\"flags\" \"{}\"", g.flags);
    }
    let _ = writeln!(out, "\t\"elevation\" \"{}\"", fmt_num(g.elevation));
    let _ = writeln!(out, "\t\"subdiv\" \"{}\"", u8::from(g.subdiv));
    write_rows(&mut out, "normals", s, s, |i| {
        let v = g.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
        format!("{} {} {}", fmt_num(v[0]), fmt_num(v[1]), fmt_num(v[2]))
    });
    write_rows(&mut out, "distances", s, s, |i| {
        fmt_num(g.distances.get(i).copied().unwrap_or(0.0))
    });
    write_rows(&mut out, "offsets", s, s, |i| {
        let v = g.offsets.get(i).copied().unwrap_or([0.0; 3]);
        format!("{} {} {}", fmt_num(v[0]), fmt_num(v[1]), fmt_num(v[2]))
    });
    write_rows(&mut out, "offset_normals", s, s, |i| {
        let v = g.offset_normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
        format!("{} {} {}", fmt_num(v[0]), fmt_num(v[1]), fmt_num(v[2]))
    });
    write_rows(&mut out, "alphas", s, s, |i| {
        fmt_num(f64::from(g.alphas.get(i).copied().unwrap_or(0.0)))
    });
    let cells = s.saturating_sub(1);
    if cells > 0 && g.triangle_tags.len() == 2 * cells * cells {
        write_rows(&mut out, "triangle_tags", cells, cells * 2, |i| {
            g.triangle_tags[i].to_string()
        });
    }
    if let Some(av) = g.allowed_verts {
        out.push_str("\tallowed_verts\n\t{\n\t\t\"10\" \"");
        for (i, v) in av.iter().enumerate() {
            if i > 0 {
                out.push(' ');
            }
            let _ = write!(out, "{v}");
        }
        out.push_str("\"\n\t}\n");
    }
    for extra in &g.extra_vmf_blocks {
        for line in extra.trim().lines() {
            let _ = writeln!(out, "\t{}", line.trim_end());
        }
    }
    out.push_str("}\n");
    out
}

fn tokenize_vmf(raw: &str) -> Vec<Tok<'_>> {
    let b = raw.as_bytes();
    let (mut out, mut i) = (Vec::new(), 0usize);
    while i < b.len() {
        match b[i] {
            c if c.is_ascii_whitespace() => i += 1,
            b'/' if b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'{' => {
                out.push(Tok::LBrace);
                i += 1;
            }
            b'}' => {
                out.push(Tok::RBrace(i + 1));
                i += 1;
            }
            b'"' => {
                let start = i;
                i += 1;
                let s = i;
                while i < b.len() && b[i] != b'"' {
                    i += 1;
                }
                out.push(Tok::Word(&raw[s..i], start));
                i = (i + 1).min(b.len());
            }
            _ => {
                let start = i;
                while i < b.len()
                    && !b[i].is_ascii_whitespace()
                    && !matches!(b[i], b'{' | b'}' | b'"')
                {
                    i += 1;
                }
                out.push(Tok::Word(&raw[start..i], start));
            }
        }
    }
    out
}

fn capture_subblock(tokens: &[Tok<'_>], lbrace: usize) -> (usize, usize, usize) {
    let mut depth = 1usize;
    for (i, tok) in tokens.iter().enumerate().skip(lbrace + 1) {
        match tok {
            Tok::LBrace => depth += 1,
            Tok::RBrace(_) => {
                depth -= 1;
                if depth == 0 {
                    return (lbrace + 1, i, i + 1);
                }
            }
            Tok::Word(..) => {}
        }
    }
    (lbrace + 1, tokens.len(), tokens.len())
}

fn collect_rows<'a>(body: &[Tok<'a>], out: &mut Vec<(usize, &'a str)>) {
    let mut i = 0;
    while i + 1 < body.len() {
        if let (Tok::Word(k, _), Tok::Word(v, _)) = (&body[i], &body[i + 1])
            && k.len() > 3
            && k[..3].eq_ignore_ascii_case("row")
            && let Ok(r) = k[3..].parse::<usize>()
        {
            out.push((r, v));
            i += 2;
        } else {
            i += 1;
        }
    }
}

fn parse_allowed_verts(body: &[Tok<'_>]) -> [i32; 10] {
    let mut out = [-1; 10];
    if let (Some(Tok::Word(..)), Some(Tok::Word(val, _))) = (body.first(), body.get(1)) {
        for (i, tok) in val.split_whitespace().take(10).enumerate() {
            if let Ok(v) = tok.parse::<i32>() {
                out[i] = v;
            }
        }
    }
    out
}

fn parse_bracket_vec3(val: &str) -> Option<[f64; 3]> {
    let inner = val
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(val);
    let mut it = inner.split_whitespace();
    let (x, y, z) = (
        it.next()?.parse::<f64>().ok()?,
        it.next()?.parse::<f64>().ok()?,
        it.next()?.parse::<f64>().ok()?,
    );
    (it.next().is_none() && x.is_finite() && y.is_finite() && z.is_finite()).then_some([x, y, z])
}

fn apply_vec3_rows(target: &mut [[f64; 3]], side: usize, rows: &[(usize, &str)]) {
    for &(r, val) in rows {
        if r >= side {
            continue;
        }
        let mut it = val.split_whitespace();
        for c in 0..side {
            let (Some(sx), Some(sy), Some(sz)) = (it.next(), it.next(), it.next()) else {
                break;
            };
            if let (Ok(x), Ok(y), Ok(z)) = (sx.parse::<f64>(), sy.parse::<f64>(), sz.parse::<f64>())
                && x.is_finite()
                && y.is_finite()
                && z.is_finite()
            {
                target[r * side + c] = clean_vec3([x, y, z]);
            }
        }
    }
}

fn apply_scalar_rows<T>(
    target: &mut [T],
    cols: usize,
    rows: &[(usize, &str)],
    parse: impl Fn(&str) -> Option<T>,
) {
    let max_rows = target.len() / cols.max(1);
    for &(r, val) in rows {
        if r >= max_rows {
            continue;
        }
        for (c, tok) in val.split_whitespace().take(cols).enumerate() {
            if let Some(v) = parse(tok) {
                target[r * cols + c] = v;
            }
        }
    }
}

fn write_rows(
    out: &mut String,
    name: &str,
    rows: usize,
    cols: usize,
    mut cell: impl FnMut(usize) -> String,
) {
    let _ = writeln!(out, "\t{name}\n\t{{");
    for r in 0..rows {
        let _ = write!(out, "\t\t\"row{r}\" \"");
        for c in 0..cols {
            if c > 0 {
                out.push(' ');
            }
            out.push_str(&cell(r * cols + c));
        }
        out.push_str("\"\n");
    }
    out.push_str("\t}\n");
}

fn fmt_num(value: f64) -> String {
    let cleaned = if value.abs() < 1e-9 || !value.is_finite() {
        0.0
    } else {
        value
    };
    let s = format!("{cleaned:.6}");
    let t = s.trim_end_matches('0').trim_end_matches('.');
    if t == "-0" || t.is_empty() {
        "0".to_owned()
    } else {
        t.to_owned()
    }
}
