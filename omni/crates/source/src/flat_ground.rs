//! Cheaper ground materials for terrain that is not steep.
//!
//! `$seamless_scale` projects a material from three sides, which keeps cliffs from stretching and
//! makes the graphics card read every texture three times. For flat ground this module writes the
//! same material without it, together with the texture position that continues the pattern.

use glam::DVec3;
use omni_map::UvAxis;

use crate::hash_util::sha256_hex;
use crate::vmt::MaterialLibrary;

/// Folder of the generated materials below `materials/`.
pub const FLAT_GROUND_FOLDER: &str = "omni/flat/";

/// Settings that follow the texture position of the face; without the projection they would move.
const FOLLOWS_FACE: &[&str] = &[
    "include",
    "proxies",
    "$detail",
    "$envmapmask",
    "$bumpmask",
    "$basetexturetransform",
    "$basetexturetransform2",
    "$bumptransform",
    "$blendmasktransform",
];

/// Relief of the second texture. The game loses its texture position while the material is projected
/// and shows a level surface, so the cheaper version must not bring the relief back: otherwise a hard
/// edge appears wherever a steep and a level tile meet.
const LOST_WHILE_PROJECTED: &[&str] = &["$bumpmap2", "$bumpframe2", "$bumptransform2"];

/// A ground material that is projected from three sides.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectedGround {
    name: String,
    text: String,
    repeats_per_hu: f64,
    /// Width and height of `$basetexture` in pixels.
    size: (f64, f64),
    has_blend_mask: bool,
    obstacle: Option<String>,
}

/// The same material for flat ground.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatGround {
    pub material: String,
    pub vmt_text: String,
    pub u_axis: UvAxis,
    pub v_axis: UvAxis,
}

impl MaterialLibrary {
    /// Reads `material` if it is projected from three sides, otherwise `None`.
    pub fn projected_ground(&self, material: &str) -> Option<ProjectedGround> {
        let text = self.read_vmt(material).ok()?;
        let hints = self.read_vmt_hints(material).ok()?;
        let repeats_per_hu = f64::from(hints.seamless_scale.filter(|s| *s > 0.0)?);
        let texture = self
            .read_asset_bytes(&format!("materials/{}.vtf", hints.basetexture?))
            .ok()?;
        let side = |at: usize| -> Option<f64> {
            let bytes = texture.get(at..at + 2)?;
            Some(f64::from(u16::from_le_bytes([bytes[0], bytes[1]]))).filter(|s| *s > 0.0)
        };
        Some(ProjectedGround::new(
            material,
            text,
            repeats_per_hu,
            (side(16)?, side(18)?),
        ))
    }
}

impl ProjectedGround {
    fn new(name: &str, text: String, repeats_per_hu: f64, size: (f64, f64)) -> Self {
        let value = |key: &str| settings(&text).find_map(|(k, v)| (k == key).then_some(v));
        let obstacle = if value("$seamless_scale").is_none() {
            Some("$seamless_scale".to_owned())
        } else if value("$bumpmap").is_some() && value("$ssbump").is_none_or(|v| v != "1") {
            // The game lights such a bump map wrongly as long as it is projected.
            Some("$bumpmap".to_owned())
        } else {
            settings(&text).find_map(|(k, _)| FOLLOWS_FACE.contains(&k.as_str()).then_some(k))
        };
        let has_blend_mask = value("$blendmodulatetexture").is_some();
        Self {
            name: name.replace('\\', "/").to_ascii_lowercase(),
            repeats_per_hu,
            size,
            has_blend_mask,
            obstacle,
            text,
        }
    }

    /// The setting that rules out a cheaper version, if any.
    pub fn obstacle(&self) -> Option<&str> {
        self.obstacle.as_deref()
    }

    /// The cheaper material for a level face that has the texture position `u`, `v` so far.
    pub fn flat(&self, u: &UvAxis, v: &UvAxis) -> Option<FlatGround> {
        if self.obstacle.is_some() {
            return None;
        }
        let mut text = String::with_capacity(self.text.len() + 96);
        for line in self.text.lines() {
            match setting(line) {
                Some((key, _)) if key == "$seamless_scale" => {
                    // The blend mask was never projected, so it has to stay where it is.
                    if self.has_blend_mask {
                        let (sx, tx) = self.mask_part(u, DVec3::X, self.size.0)?;
                        let (sy, ty) = self.mask_part(v, DVec3::Y, self.size.1)?;
                        text.push_str(&format!(
                            "\t\"$blendmasktransform\" \"center 0 0 scale {sx:.6} {sy:.6} rotate 0 translate {tx:.6} {ty:.6}\"\n"
                        ));
                    }
                }
                Some((key, _)) if LOST_WHILE_PROJECTED.contains(&key.as_str()) => {}
                _ => {
                    text.push_str(line);
                    text.push('\n');
                }
            }
        }
        // The name follows the content, so an old file with other content is never used.
        let hash = sha256_hex(format!("{}\n{text}", self.name).as_bytes());
        let stem = self.name.rsplit('/').next().unwrap_or("ground");
        let stem: String = stem.chars().take(24).collect();
        let hu_per_pixel = |pixels: f64| 1.0 / (self.repeats_per_hu * pixels);
        Some(FlatGround {
            material: format!("{FLAT_GROUND_FOLDER}{stem}_{}", &hash[..8]),
            vmt_text: text,
            u_axis: UvAxis::new(DVec3::X, 0.0, hu_per_pixel(self.size.0)),
            v_axis: UvAxis::new(DVec3::NEG_Y, 0.0, -hu_per_pixel(self.size.1)),
        })
    }

    /// Scale and shift that turn the new texture position into the old one along `world`.
    fn mask_part(&self, old: &UvAxis, world: DVec3, pixels: f64) -> Option<(f64, f64)> {
        let along = old.axis.dot(world);
        if (along.abs() - 1.0).abs() > 1e-6 || old.scale.abs() < 1e-9 {
            return None;
        }
        let repeats = along / (old.scale * pixels);
        Some((repeats / self.repeats_per_hu, old.offset / pixels))
    }
}

/// Settings of a material file, one per line.
fn settings(text: &str) -> impl Iterator<Item = (String, String)> + '_ {
    text.lines().filter_map(setting)
}

/// Key in lower case and value of a line. A line with several settings yields only the first key
/// with everything after it, so its value never matches.
fn setting(line: &str) -> Option<(String, String)> {
    let line = line.split("//").next().unwrap_or(line).trim();
    let (key, rest) = match line.strip_prefix('"') {
        Some(quoted) => quoted.split_once('"')?,
        None => line.split_once(char::is_whitespace).unwrap_or((line, "")),
    };
    let value = rest.trim().trim_matches('"');
    (!key.is_empty()).then(|| (key.to_ascii_lowercase(), value.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const VMT: &str = "\"WorldVertexTransition\"\n{\n\t\"$basetexture\" \"a/snow\"\n\t\"$BaseTexture2\" \"a/rock\"\n\t$seamless_scale 0.001 // cliffs\n\t\"$surfaceprop\" \"snow\"\n}\n";

    fn ground(text: &str) -> ProjectedGround {
        ProjectedGround::new("A\\Blend_Snow", text.to_owned(), 0.001, (2048.0, 1024.0))
    }

    fn old_axes() -> (UvAxis, UvAxis) {
        (
            UvAxis::new(DVec3::X, 64.0, 0.25),
            UvAxis::new(DVec3::NEG_Y, 0.0, 0.25),
        )
    }

    /// Texture position of a world point, in repeats.
    fn repeats(axis: &UvAxis, point: DVec3, pixels: f64) -> f64 {
        (axis.axis.dot(point) / axis.scale + axis.offset) / pixels
    }

    #[test]
    fn the_pattern_continues_where_the_projected_material_ends() {
        let (u, v) = old_axes();
        let flat = ground(VMT).flat(&u, &v).expect("flat version");
        assert!(!flat.vmt_text.contains("$seamless_scale"));
        assert!(flat.vmt_text.contains("a/rock") && flat.vmt_text.contains("$surfaceprop"));
        assert!(flat.material.starts_with("omni/flat/blend_snow_"));
        let point = DVec3::new(640.0, -384.0, 12.0);
        assert!((repeats(&flat.u_axis, point, 2048.0) - 0.64).abs() < 1e-9);
        assert!((repeats(&flat.v_axis, point, 1024.0) + 0.384).abs() < 1e-9);
    }

    #[test]
    fn the_second_relief_is_left_out_like_in_the_projected_material() {
        let (u, v) = old_axes();
        let with_relief = VMT.replace(
            "\t\"$surfaceprop\"",
            "\t\"$bumpmap\" \"a/snow_s\"\n\t\"$BumpMap2\" \"a/rock_s\"\n\t\"$ssbump\" \"1\"\n\t\"$surfaceprop\"",
        );
        let flat = ground(&with_relief).flat(&u, &v).expect("flat version");
        assert!(flat.vmt_text.contains("a/snow_s"));
        assert!(!flat.vmt_text.contains("a/rock_s"));
    }

    #[test]
    fn the_blend_mask_stays_in_place() {
        let (u, v) = old_axes();
        let text = VMT.replace("}", "\t\"$blendmodulatetexture\" \"a/mask\"\n}");
        let flat = ground(&text).flat(&u, &v).expect("flat version");
        // 1 / (0.25 * 2048 * 0.001) and -1 / (0.25 * 1024 * 0.001), shifted by 64 / 2048.
        let expected = "center 0 0 scale 1.953125 -3.906250 rotate 0 translate 0.031250 0.000000";
        assert!(flat.vmt_text.contains(expected), "{}", flat.vmt_text);
        let turned = UvAxis::new(DVec3::Y, 0.0, 0.25);
        assert!(ground(&text).flat(&turned, &v).is_none());
        assert!(ground(VMT).flat(&turned, &v).is_some(), "without a mask");
    }

    #[test]
    fn settings_that_would_move_rule_it_out() {
        let with = |line: &str| ground(&VMT.replace("}", &format!("{line}\n}}")));
        assert_eq!(ground(VMT).obstacle(), None);
        assert_eq!(with("$detail a/grain").obstacle(), Some("$detail"));
        assert_eq!(with("\"$bumpmap\" \"a/b\"").obstacle(), Some("$bumpmap"));
        let lit = with("\"$bumpmap\" \"a/b\"\n\"$ssbump\" \"1\"");
        assert_eq!(lit.obstacle(), None);
    }
}
