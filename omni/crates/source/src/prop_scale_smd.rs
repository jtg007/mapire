//! ASCII `.smd`/`.qc` writers for uniformly scaled StudioMDL `$staticprop` rebakes
//! (zero duplicate textures — reuses original `$cdmaterials` and `$texturegroup`, Paket 7.1b).

use std::collections::BTreeSet;

use crate::glb_vmt::build_collision_smd;
use crate::prop_scale_extract::ScaledPropGeometry;

/// Write ASCII reference `.smd` with SMD bottom-up V-flipped UVs (`1.0 - v`).
pub fn write_scaled_visual_smd(geom: &ScaledPropGeometry) -> String {
    let mut out = String::from(
        "version 1\nnodes\n0 \"root\" -1\nend\nskeleton\ntime 0\n0 0 0 0 0 0 0\nend\ntriangles\n",
    );
    for sub in &geom.visual_submeshes {
        let mat = if sub.material_name.is_empty() {
            "default"
        } else {
            &sub.material_name
        };
        for tri in sub.indices.chunks_exact(3) {
            out.push_str(mat);
            out.push('\n');
            for &vi in tri {
                let (p, n, uv) = (
                    sub.positions[vi as usize],
                    sub.normals[vi as usize],
                    sub.uvs[vi as usize],
                );
                out.push_str(&format!(
                    "0 {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {:.6}\n",
                    p[0],
                    p[1],
                    p[2],
                    n[0],
                    n[1],
                    n[2],
                    uv[0],
                    1.0 - uv[1]
                ));
            }
        }
    }
    out.push_str("end\n");
    out
}

/// Write smooth-normal collision `.smd` when `geom.collision` is present (`None` for nonsolid props).
pub fn write_scaled_collision_smd(geom: &ScaledPropGeometry) -> Option<String> {
    let col = geom.collision.as_ref()?;
    let mat = geom
        .visual_submeshes
        .first()
        .map(|s| s.material_name.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("phys");
    Some(build_collision_smd(col, mat))
}

/// Write StudioMDL `.qc` reusing the original model's `$cdmaterials` and full `$texturegroup`.
pub fn write_scaled_qc(
    qc_modelname: &str,
    ref_smd: &str,
    phys_smd: Option<&str>,
    geom: &ScaledPropGeometry,
) -> String {
    let mut lines = vec![
        format!("$modelname \"{qc_modelname}\""),
        "$origin 0 0 0 -90".to_owned(),
        "$staticprop".to_owned(),
        format!("$surfaceprop \"{}\"", geom.surfaceprop),
    ];
    if geom.is_mostly_opaque {
        lines.push("$mostlyopaque".to_owned());
    } else if geom.is_opaque {
        lines.push("$opaque".to_owned());
    }
    if geom.cdmaterials.is_empty() {
        lines.push("$cdmaterials \"\"".to_owned());
    } else {
        for cd in &geom.cdmaterials {
            lines.push(format!("$cdmaterials \"{cd}/\""));
        }
    }
    lines.push(format!("$body \"studio\" \"{ref_smd}\""));
    lines.push(format!("$sequence \"idle\" \"{ref_smd}\" fps 1"));

    if geom.skin_families.len() > 1 {
        let used: BTreeSet<String> = geom
            .visual_submeshes
            .iter()
            .map(|s| s.material_name.to_ascii_lowercase())
            .collect();
        let (mut active_cols, mut seen_base) = (Vec::new(), BTreeSet::new());
        for (ci, bm) in geom.skin_families[0].iter().enumerate() {
            let low = bm.to_ascii_lowercase();
            if !used.contains(&low) || !seen_base.insert(low) {
                continue;
            }
            let distinct: BTreeSet<String> = geom
                .skin_families
                .iter()
                .filter_map(|row| row.get(ci).map(|s| s.to_ascii_lowercase()))
                .collect();
            if distinct.len() > 1 {
                active_cols.push(ci);
            }
        }
        if !active_cols.is_empty() {
            lines.push("$texturegroup \"skinfamilies\"".to_owned());
            lines.push("{".to_owned());
            for fam in &geom.skin_families {
                let row: Vec<String> = active_cols
                    .iter()
                    .filter_map(|&ci| fam.get(ci).map(|m| format!("\"{m}\"")))
                    .collect();
                lines.push(format!("    {{ {} }}", row.join(" ")));
            }
            lines.push("}".to_owned());
        }
    }
    if let (Some(pn), Some(col)) = (phys_smd, geom.collision.as_ref()) {
        lines.push(format!("$collisionmodel \"{pn}\""));
        lines.push("{".to_owned());
        lines.push("    $automass".to_owned());
        if col.concave || col.solid_count > 1 {
            lines.push("    $concave".to_owned());
            lines.push(format!("    $maxconvexpieces {}", col.solid_count.max(1)));
        }
        lines.push("}".to_owned());
    }
    lines.push(String::new());
    lines.join("\n")
}
