//! Flake pictures for `func_precipitation` type 2, the only weather that keeps up with a running
//! player. The game draws it with the pictures below, but Empires does not ship any of them, so
//! every flake would be a pink square. Maps with weather therefore carry their own.

use crate::vtf_hdr_write::encode_vtf_72_bgra8888_mipmapped;

const SIZE: u32 = 32;
/// Clamp S and T, 8-bit alpha.
const VTF_FLAGS: u32 = 0x4 | 0x8 | 0x2000;

/// Fixed picture names of the game and the shape drawn for each.
pub(crate) const FLAKES: [(&str, usize); 4] = [
    ("effects/fleck_ash1", 0),
    ("effects/fleck_ash2", 1),
    ("effects/fleck_ash3", 2),
    ("effects/ember_swirling001", 2),
];

/// Soft balls `[x, y, radius]` in `-1..=1` that melt into one flake.
const SHAPES: [&[[f64; 3]]; 3] = [
    &[
        [0.0, 0.0, 0.62],
        [-0.32, 0.26, 0.42],
        [0.24, 0.34, 0.38],
        [0.18, -0.34, 0.4],
    ],
    &[
        [0.0, 0.0, 0.5],
        [0.4, 0.06, 0.34],
        [-0.36, -0.22, 0.4],
        [-0.08, 0.44, 0.32],
    ],
    &[[0.0, 0.0, 0.56], [0.22, 0.2, 0.3]],
];

/// Content of a built-in flake file, or `None` when `rel` is not one.
pub(crate) fn weather_flake_file(rel: &str) -> Option<Vec<u8>> {
    let name = rel.strip_prefix("materials/")?;
    let (stem, ext) = name.rsplit_once('.')?;
    let (_, index) = *FLAKES.iter().find(|(name, _)| *name == stem)?;
    match ext {
        "vmt" => Some(
            format!(
                "\"UnlitGeneric\"\n{{\n\t\"$basetexture\" \"{stem}\"\n\t\"$translucent\" \"1\"\n\
                 \t\"$vertexcolor\" \"1\"\n\t\"$vertexalpha\" \"1\"\n}}\n"
            )
            .into_bytes(),
        ),
        "vtf" => {
            encode_vtf_72_bgra8888_mipmapped(SIZE, SIZE, &flake_rgba(SHAPES[index]), VTF_FLAGS).ok()
        }
        _ => None,
    }
}

fn flake_rgba(balls: &[[f64; 3]]) -> Vec<u8> {
    let at = |i: u32| (f64::from(i) + 0.5) / f64::from(SIZE) * 2.0 - 1.0;
    let mut out = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let clear = balls.iter().fold(1.0, |clear, [bx, by, radius]| {
                let (dx, dy) = (at(x) - bx, at(y) - by);
                let fall = (1.0 - (dx * dx + dy * dy) / (radius * radius)).max(0.0);
                clear * (1.0 - fall * fall)
            });
            out.extend([255, 255, 255, ((1.0 - clear) * 255.0).round() as u8]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flakes_are_soft_small_and_never_touch_their_edge() {
        for (name, i) in FLAKES {
            let balls = SHAPES[i];
            let vtf = weather_flake_file(&format!("materials/{name}.vtf"));
            assert!(vtf.is_some_and(|data| data.len() < 8 * 1024));
            let rgba = flake_rgba(balls);
            let alpha = |x: u32, y: u32| rgba[((y * SIZE + x) * 4 + 3) as usize];
            assert!(alpha(SIZE / 2, SIZE / 2) > 200);
            for k in 0..SIZE {
                let edge = [
                    alpha(k, 0),
                    alpha(k, SIZE - 1),
                    alpha(0, k),
                    alpha(SIZE - 1, k),
                ];
                assert_eq!(edge, [0; 4], "{name} is cut off");
            }
        }
        assert!(weather_flake_file("materials/effects/fleck_ash1.vmt").is_some());
        assert!(weather_flake_file("materials/particle/snow.vmt").is_none());
    }
}
