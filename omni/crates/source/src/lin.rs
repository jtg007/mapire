//! Source `.lin` leak pointfile parser and plain-language DE/EN explanations (Paket 2.4).

use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// Parsed leak path plus user-friendly German and English explanations (zero compiler jargon).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeakExplanation {
    pub points: Vec<[f64; 3]>,
    pub message_de: String,
    pub message_en: String,
}

/// Parse a Source `.lin` pointfile into an ordered polyline of `[x, y, z]` world coordinates.
///
/// Blank or malformed lines are skipped safely; non-finite values are rejected.
pub fn parse_lin(text: &str) -> Vec<[f64; 3]> {
    let mut points = Vec::new();
    for line in text.lines() {
        let mut iter = line.split_whitespace();
        let (Some(xs), Some(ys), Some(zs)) = (iter.next(), iter.next(), iter.next()) else {
            continue;
        };
        if iter.next().is_some() {
            continue;
        }
        let (Ok(x), Ok(y), Ok(z)) = (xs.parse::<f64>(), ys.parse::<f64>(), zs.parse::<f64>())
        else {
            continue;
        };
        if x.is_finite() && y.is_finite() && z.is_finite() {
            points.push([x, y, z]);
        }
    }
    points
}

/// Read the sibling `<map>.lin` leak pointfile produced next to `vmf_path`, if present and non-empty.
pub fn read_lin_for_vmf(vmf_path: &Path) -> Option<Vec<[f64; 3]>> {
    let lin_path = vmf_path.with_extension("lin");
    let text = fs::read_to_string(&lin_path).ok()?;
    let points = parse_lin(&text);
    (!points.is_empty()).then_some(points)
}

/// Build plain-language German and English explanations for a Source leak pointfile.
pub fn explain_leak(points: &[[f64; 3]], entity_hint: Option<&str>) -> LeakExplanation {
    let subject_de = entity_hint
        .filter(|s| !s.trim().is_empty())
        .map(|s| format!("bei `{s}`"))
        .unwrap_or_else(|| "im Innenraum".to_owned());
    let subject_en = entity_hint
        .filter(|s| !s.trim().is_empty())
        .map(|s| format!("near `{s}`"))
        .unwrap_or_else(|| "inside the map".to_owned());

    let (message_de, message_en) = match (points.first(), points.last()) {
        (Some(start), Some(end)) if points.len() >= 2 => (
            format!(
                "Die Karte ist nicht dicht: Die rote Linie startet {subject_de} bei ({:.0}, {:.0}, {:.0}) \
                 und führt durch eine Lücke nach außen bis ({:.0}, {:.0}, {:.0}). \
                 Schließe die Öffnung mit festen Wänden, Boden, Decke oder Himmel.",
                start[0], start[1], start[2], end[0], end[1], end[2]
            ),
            format!(
                "The map is not sealed: the red line starts {subject_en} at ({:.0}, {:.0}, {:.0}) \
                 and escapes through a gap to ({:.0}, {:.0}, {:.0}). \
                 Close the opening with solid walls, floor, ceiling, or skybox brushes.",
                start[0], start[1], start[2], end[0], end[1], end[2]
            ),
        ),
        (Some(only), _) => (
            format!(
                "Die Karte ist nicht dicht ({subject_de} bei ({:.0}, {:.0}, {:.0})). \
                 Prüfe, ob alle Wände, Boden, Decke oder Himmel lückenlos schließen \
                 und alle Objekte innen liegen.",
                only[0], only[1], only[2]
            ),
            format!(
                "The map is not sealed ({subject_en} at ({:.0}, {:.0}, {:.0})). \
                 Check that all walls, floor, ceiling, or skybox brushes meet without gaps \
                 and every object is inside.",
                only[0], only[1], only[2]
            ),
        ),
        _ => (
            "Die Karte ist nicht dicht: Entweder fehlt eine Wand/Himmelshülle \
             oder es befindet sich noch kein Objekt (z. B. ein Licht) im geschlossenen Raum."
                .to_owned(),
            "The map is not sealed: either a wall/skybox brush has a gap \
             or there is no object (such as a light) inside the enclosed room."
                .to_owned(),
        ),
    };

    LeakExplanation {
        points: points.to_vec(),
        message_de,
        message_en,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_lin_and_formats_plain_language_explanations() {
        let sample = "192.0 128.0 128.0\n384.0 128.0 128.0\n  512 -64 200 \n\nbad line\n";
        let pts = parse_lin(sample);
        assert_eq!(pts.len(), 3);
        assert_eq!(pts[0], [192.0, 128.0, 128.0]);
        assert_eq!(pts[2], [512.0, -64.0, 200.0]);

        let exp = explain_leak(&pts, Some("light"));
        assert!(exp.message_de.contains("rote Linie"));
        assert!(exp.message_de.contains("light"));
        assert!(exp.message_en.contains("red line"));
        assert!(exp.message_en.contains("light"));
    }

    #[test]
    fn empty_points_still_produce_helpful_guidance() {
        let exp = explain_leak(&[], None);
        assert!(exp.points.is_empty());
        assert!(exp.message_de.contains("nicht dicht"));
        assert!(exp.message_en.contains("not sealed"));
    }
}
