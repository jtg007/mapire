//! Map colours of ground materials, guessed from their names.

pub(crate) fn material_blend_pair(mat: &str) -> ([u8; 3], [u8; 3]) {
    let m = mat.to_ascii_lowercase();
    const PAIRS: &[(&str, [u8; 3], [u8; 3])] = &[
        ("alpine_grass_rock", [84, 114, 62], [118, 120, 122]),
        ("canyon_sandstone", [166, 126, 86], [136, 82, 58]),
        ("coast_sand_grass", [184, 170, 132], [88, 114, 66]),
        ("island_tropical", [196, 182, 138], [74, 112, 58]),
        ("mesa_terracotta", [168, 114, 78], [126, 68, 52]),
        ("fortress_alpine_granite", [96, 108, 82], [118, 122, 130]),
        ("blendrocksand008d", [196, 178, 128], [84, 78, 62]),
        ("blendsandgrass008a", [200, 182, 130], [92, 112, 52]),
        ("blend_grass_mud_003", [94, 122, 74], [112, 92, 72]),
        (
            "blend_colorado_cliff_dirt_pebbles",
            [190, 146, 108],
            [156, 106, 82],
        ),
        ("blendrockgrass004a", [84, 78, 62], [92, 112, 52]),
        ("blend_grass1_rock1", [86, 78, 72], [96, 104, 56]),
    ];
    if let Some(&(_, a, b)) = PAIRS.iter().find(|&&(p, _, _)| m.contains(p)) {
        return (a, b);
    }
    let stem = m.rsplit(['/', '\\']).next().unwrap_or(&m);
    if let Some(pos) = stem.find("blend") {
        const TOKENS: &[(&[u8], [u8; 3])] = &[
            (b"redrock", [144, 84, 58]),
            (b"concrete", [156, 158, 152]),
            (b"asphalt", [82, 86, 90]),
            (b"gravel", [128, 126, 120]),
            (b"grass", [90, 120, 68]),
            (b"cliff", [118, 114, 110]),
            (b"dirt", [150, 116, 82]),
            (b"sand", [184, 170, 132]),
            (b"snow", [206, 214, 222]),
            (b"rock", [118, 122, 128]),
            (b"road", [82, 86, 90]),
            (b"mud", [112, 92, 72]),
        ];
        let bytes = &stem.as_bytes()[pos + 5..];
        let (mut i, mut found) = (0usize, Vec::with_capacity(2));
        while i < bytes.len() && found.len() < 2 {
            match TOKENS.iter().find(|(t, _)| bytes[i..].starts_with(t)) {
                Some(&(tok, rgb)) => {
                    found.push(rgb);
                    i += tok.len();
                }
                None => i += 1,
            }
        }
        if !found.is_empty() {
            return (found[0], *found.get(1).unwrap_or(&found[0]));
        }
    }
    let c = material_base_rgb(&m);
    (c, c)
}

pub(crate) fn material_base_rgb(mat: &str) -> [u8; 3] {
    let m = mat.to_ascii_lowercase();
    let has = |ks: &[&str]| ks.iter().any(|k| m.contains(k));
    if has(&["redrock"]) {
        [144, 84, 58]
    } else if has(&["rock", "cliff", "gravel", "granite", "stone"]) {
        [118, 120, 122]
    } else if has(&["grass", "moss", "forest", "nature"]) {
        [98, 128, 86]
    } else if has(&["snow", "ice"]) {
        [206, 214, 222]
    } else if has(&["sand", "desert", "dust"]) {
        [176, 156, 120]
    } else if has(&["dirt", "mud", "soil"]) {
        [128, 106, 82]
    } else if has(&["asphalt", "road"]) {
        [82, 86, 90]
    } else if has(&["wood", "plank", "log"]) {
        [126, 96, 68]
    } else if has(&["concrete", "plaster", "brick", "roof", "metal", "steel"]) {
        [156, 158, 152]
    } else {
        [124, 122, 116]
    }
}
