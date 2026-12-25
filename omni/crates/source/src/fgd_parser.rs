//! Resilient pure-Rust Valve Forge Game Data (`.fgd`) parser (Paket 2.6 & 4.2a).

use serde::{Deserialize, Serialize};

use crate::fgd_lexer::{Tok, parse_color_args, parse_size_args, tokenize_fgd};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FgdClassKind {
    Base,
    Point,
    Solid,
    Extend,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FgdChoice {
    pub value: String,
    pub label: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FgdSpawnflag {
    pub bit: u32,
    pub label: String,
    pub default_on: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FgdIoPort {
    pub name: String,
    pub param_type: String,
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FgdProperty {
    pub name: String,
    pub value_type: String,
    pub display_name: String,
    pub default_value: Option<String>,
    pub description: String,
    pub choices: Vec<FgdChoice>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FgdHelper {
    Sphere { property: String },
    LightCone,
    SideList { property: String },
    Origin { property: String },
    Axis { property: String },
    Cylinder { radius_property: String },
}

impl FgdHelper {
    /// Case-insensitive equivalence check used to deduplicate inherited/extended helpers.
    pub(crate) fn eq_ci(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Sphere { property: a }, Self::Sphere { property: b })
            | (Self::SideList { property: a }, Self::SideList { property: b })
            | (Self::Origin { property: a }, Self::Origin { property: b })
            | (Self::Axis { property: a }, Self::Axis { property: b })
            | (Self::Cylinder { radius_property: a }, Self::Cylinder { radius_property: b }) => {
                a.eq_ignore_ascii_case(b)
            }
            (Self::LightCone, Self::LightCone) => true,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawFgdClass {
    pub kind: FgdClassKind,
    pub name: String,
    pub bases: Vec<String>,
    pub description: String,
    pub studio_model: Option<String>,
    pub color: Option<[u8; 3]>,
    pub size: Option<([f64; 3], [f64; 3])>,
    pub helpers: Vec<FgdHelper>,
    pub properties: Vec<FgdProperty>,
    pub spawnflags: Vec<FgdSpawnflag>,
    pub inputs: Vec<FgdIoPort>,
    pub outputs: Vec<FgdIoPort>,
}

#[derive(Debug, Clone, Default)]
pub struct ParsedFgdFile {
    pub includes: Vec<String>,
    pub classes: Vec<RawFgdClass>,
}

/// Parse one `.fgd` source string into `@include` paths and raw class definitions.
pub fn parse_fgd_source(src: &str) -> ParsedFgdFile {
    let tokens = tokenize_fgd(src);
    let mut parser = Parser { tokens, pos: 0 };
    parser.parse_file()
}

struct Parser {
    tokens: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        let tok = self.tokens.get(self.pos).cloned()?;
        self.pos += 1;
        Some(tok)
    }

    fn parse_file(&mut self) -> ParsedFgdFile {
        let mut out = ParsedFgdFile::default();
        while let Some(tok) = self.peek() {
            if *tok != Tok::At {
                self.pos += 1;
                continue;
            }
            self.pos += 1;
            let Some(Tok::Atom(directive)) = self.next() else {
                continue;
            };
            let dir_l = directive.to_ascii_lowercase();
            if dir_l == "include" {
                if let Some(inc) = self.parse_string_concat() {
                    out.includes.push(inc);
                }
                continue;
            }
            let kind = match dir_l.as_str() {
                "baseclass" => Some(FgdClassKind::Base),
                "pointclass" | "npcclass" | "keyframeclass" | "moveclass" | "filterclass" => {
                    Some(FgdClassKind::Point)
                }
                "solidclass" => Some(FgdClassKind::Solid),
                "extendclass" => Some(FgdClassKind::Extend),
                _ => None,
            };
            if let Some(kind) = kind {
                if let Some(cls) = self.parse_class(kind) {
                    out.classes.push(cls);
                }
            } else {
                self.skip_directive();
            }
        }
        out
    }

    fn skip_directive(&mut self) {
        while let Some(tok) = self.peek() {
            match tok {
                Tok::At => break,
                Tok::LBracket => {
                    self.skip_balanced(Tok::LBracket, Tok::RBracket);
                    break;
                }
                Tok::LParen => {
                    self.skip_balanced(Tok::LParen, Tok::RParen);
                }
                _ => {
                    self.pos += 1;
                }
            }
        }
    }

    fn skip_balanced(&mut self, open: Tok, close: Tok) {
        if self.peek() != Some(&open) {
            return;
        }
        self.pos += 1;
        let mut depth = 1usize;
        while let Some(tok) = self.next() {
            if tok == open {
                depth += 1;
            } else if tok == close {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
        }
    }

    fn parse_class(&mut self, kind: FgdClassKind) -> Option<RawFgdClass> {
        let mut bases = Vec::new();
        let mut studio_model = None;
        let mut color = None;
        let mut size = None;
        let mut helpers = Vec::new();

        while let Some(tok) = self.peek() {
            match tok {
                Tok::Eq => {
                    self.pos += 1;
                    break;
                }
                Tok::At => return None,
                Tok::Atom(mod_name) => {
                    let m = mod_name.to_ascii_lowercase();
                    self.pos += 1;
                    if self.peek() == Some(&Tok::LParen) {
                        let args = self.collect_paren_tokens();
                        match m.as_str() {
                            "base" => {
                                for a in args {
                                    if let Tok::Atom(s) | Tok::Str(s) = a {
                                        bases.push(s);
                                    }
                                }
                            }
                            "studio" | "studioprop" => {
                                for a in args {
                                    if let Tok::Str(s) = a
                                        && !s.trim().is_empty()
                                    {
                                        studio_model = Some(s);
                                        break;
                                    }
                                }
                            }
                            "color" => color = parse_color_args(&args),
                            "size" => size = parse_size_args(&args),
                            "sphere" => push_unique_helper(
                                &mut helpers,
                                FgdHelper::Sphere {
                                    property: first_ident_arg(&args, "radius"),
                                },
                            ),
                            "lightcone" => push_unique_helper(&mut helpers, FgdHelper::LightCone),
                            "sidelist" => push_unique_helper(
                                &mut helpers,
                                FgdHelper::SideList {
                                    property: first_ident_arg(&args, "sides"),
                                },
                            ),
                            "origin" => push_unique_helper(
                                &mut helpers,
                                FgdHelper::Origin {
                                    property: first_ident_arg(&args, "origin"),
                                },
                            ),
                            "axis" => push_unique_helper(
                                &mut helpers,
                                FgdHelper::Axis {
                                    property: first_ident_arg(&args, "axis"),
                                },
                            ),
                            "cylinder" => push_unique_helper(
                                &mut helpers,
                                FgdHelper::Cylinder {
                                    radius_property: parse_cylinder_radius_arg(&args),
                                },
                            ),
                            _ => {}
                        }
                    }
                }
                _ => {
                    self.pos += 1;
                }
            }
        }

        let name = match self.next()? {
            Tok::Atom(s) | Tok::Str(s) => s,
            _ => return None,
        };

        let mut description = String::new();
        if self.peek() == Some(&Tok::Colon) {
            self.pos += 1;
            if let Some(desc) = self.parse_string_concat() {
                description = desc;
            }
        }

        let mut properties = Vec::new();
        let mut spawnflags = Vec::new();
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        if self.peek() == Some(&Tok::LBracket) {
            self.parse_class_body(&mut properties, &mut spawnflags, &mut inputs, &mut outputs);
        }

        Some(RawFgdClass {
            kind,
            name,
            bases,
            description,
            studio_model,
            color,
            size,
            helpers,
            properties,
            spawnflags,
            inputs,
            outputs,
        })
    }

    fn parse_class_body(
        &mut self,
        properties: &mut Vec<FgdProperty>,
        spawnflags: &mut Vec<FgdSpawnflag>,
        inputs: &mut Vec<FgdIoPort>,
        outputs: &mut Vec<FgdIoPort>,
    ) {
        self.pos += 1; // consume '['
        while let Some(tok) = self.peek() {
            if *tok == Tok::RBracket {
                self.pos += 1;
                break;
            }
            if *tok == Tok::At {
                break;
            }
            let Tok::Atom(first) = tok.clone() else {
                self.pos += 1;
                continue;
            };
            let is_io_kw =
                first.eq_ignore_ascii_case("input") || first.eq_ignore_ascii_case("output");
            if is_io_kw
                && matches!(
                    self.tokens.get(self.pos + 1),
                    Some(Tok::Atom(_) | Tok::Str(_))
                )
            {
                self.pos += 1;
                if let Some(port) = self.parse_io_decl() {
                    if first.eq_ignore_ascii_case("input") {
                        inputs.push(port);
                    } else {
                        outputs.push(port);
                    }
                }
                continue;
            }
            self.pos += 1;
            if self.peek() != Some(&Tok::LParen) {
                continue;
            }
            let value_type = self.parse_paren_word("string");

            // Optional modifiers like `readonly` or `report`.
            while let Some(Tok::Atom(flag)) = self.peek() {
                if flag.eq_ignore_ascii_case("readonly") || flag.eq_ignore_ascii_case("report") {
                    self.pos += 1;
                } else {
                    break;
                }
            }

            let display_name = self.eat_colon_value().unwrap_or_default();
            let default_value = self.eat_colon_value();
            let description = self.eat_colon_value().unwrap_or_default();

            let mut choices = Vec::new();
            if self.peek() == Some(&Tok::Eq) {
                self.pos += 1;
                if self.peek() == Some(&Tok::LBracket) {
                    if value_type == "flags" {
                        self.parse_spawnflags_list(spawnflags);
                    } else {
                        self.parse_choices_list(&mut choices);
                    }
                }
            }

            if value_type != "flags" {
                properties.push(FgdProperty {
                    name: first,
                    value_type,
                    display_name,
                    default_value,
                    description,
                    choices,
                });
            }
        }
    }

    fn parse_io_decl(&mut self) -> Option<FgdIoPort> {
        let name = match self.next()? {
            Tok::Atom(s) | Tok::Str(s) => s,
            _ => return None,
        };
        let param_type = self.parse_paren_word("void");
        let description = self.eat_colon_value().unwrap_or_default();
        Some(FgdIoPort {
            name,
            param_type,
            description,
        })
    }

    fn parse_paren_word(&mut self, default: &str) -> String {
        if self.peek() != Some(&Tok::LParen) {
            return default.to_owned();
        }
        self.collect_paren_tokens()
            .into_iter()
            .find_map(|t| match t {
                Tok::Atom(s) | Tok::Str(s) => Some(s.to_ascii_lowercase()),
                _ => None,
            })
            .unwrap_or_else(|| default.to_owned())
    }

    fn eat_colon_value(&mut self) -> Option<String> {
        if self.peek() == Some(&Tok::Colon) {
            self.pos += 1;
            self.parse_optional_field_value()
        } else {
            None
        }
    }

    fn parse_spawnflags_list(&mut self, out: &mut Vec<FgdSpawnflag>) {
        self.pos += 1; // '['
        while let Some(tok) = self.peek() {
            if *tok == Tok::RBracket {
                self.pos += 1;
                break;
            }
            let Some(val) = self.parse_optional_field_value() else {
                self.pos += 1;
                continue;
            };
            let bit = val.parse::<u32>().ok();
            let label = self.eat_colon_value().unwrap_or_default();
            let default_on = self
                .eat_colon_value()
                .is_some_and(|d| d.trim() != "0" && !d.eq_ignore_ascii_case("false"));
            let _ = self.eat_colon_value(); // Optional 4th `: "desc"` field in some Source FGDs.
            if let Some(bit) = bit {
                out.push(FgdSpawnflag {
                    bit,
                    label,
                    default_on,
                });
            }
        }
    }

    fn parse_choices_list(&mut self, out: &mut Vec<FgdChoice>) {
        self.pos += 1; // '['
        while let Some(tok) = self.peek() {
            if *tok == Tok::RBracket {
                self.pos += 1;
                break;
            }
            let Some(value) = self.parse_optional_field_value() else {
                self.pos += 1;
                continue;
            };
            let label = self.eat_colon_value().unwrap_or_else(|| value.clone());
            out.push(FgdChoice { value, label });
        }
    }

    fn collect_paren_tokens(&mut self) -> Vec<Tok> {
        let mut args = Vec::new();
        if self.peek() != Some(&Tok::LParen) {
            return args;
        }
        self.pos += 1;
        let mut depth = 1usize;
        while let Some(tok) = self.next() {
            match tok {
                Tok::LParen => depth += 1,
                Tok::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                other => args.push(other),
            }
        }
        args
    }

    fn parse_string_concat(&mut self) -> Option<String> {
        let Tok::Str(mut acc) = self.peek()?.clone() else {
            return None;
        };
        self.pos += 1;
        while self.peek() == Some(&Tok::Plus) {
            self.pos += 1;
            if let Some(Tok::Str(more)) = self.peek().cloned() {
                acc.push_str(&more);
                self.pos += 1;
            } else {
                break;
            }
        }
        Some(acc)
    }

    fn parse_optional_field_value(&mut self) -> Option<String> {
        match self.peek()? {
            Tok::Colon | Tok::Eq | Tok::RBracket | Tok::LBracket | Tok::At => None,
            Tok::Str(_) => self.parse_string_concat(),
            Tok::Atom(a) => {
                let s = a.clone();
                self.pos += 1;
                Some(s)
            }
            _ => None,
        }
    }
}

pub(crate) fn push_unique_helper(out: &mut Vec<FgdHelper>, helper: FgdHelper) {
    if !out.iter().any(|existing| existing.eq_ci(&helper)) {
        out.push(helper);
    }
}

fn first_ident_arg(args: &[Tok], default: &str) -> String {
    args.iter()
        .find_map(|tok| match tok {
            Tok::Atom(s) | Tok::Str(s) if !s.trim().is_empty() => Some(s.trim().to_owned()),
            _ => None,
        })
        .unwrap_or_else(|| default.to_owned())
}

fn parse_cylinder_radius_arg(args: &[Tok]) -> String {
    let is_prop_name = |tok: &Tok| match tok {
        Tok::Atom(s) | Tok::Str(s) => {
            let trimmed = s.trim();
            !trimmed.is_empty() && !trimmed.chars().all(|c| c.is_ascii_digit() || c == '-')
        }
        _ => false,
    };
    let take_name = |seg: &[Tok]| {
        seg.iter().find_map(|tok| match tok {
            Tok::Atom(s) | Tok::Str(s) if is_prop_name(tok) => Some(s.trim().to_owned()),
            _ => None,
        })
    };
    let segments: Vec<&[Tok]> = args.split(|t| *t == Tok::Comma).collect();
    if segments.len() >= 4
        && let Some(prop) = take_name(segments[3])
    {
        return prop;
    }
    if segments.len() == 1
        && let Some(prop) = take_name(segments[0])
    {
        return prop;
    }
    segments
        .iter()
        .skip(1)
        .rev()
        .find_map(|seg| take_name(seg))
        .unwrap_or_else(|| "radius".to_owned())
}
