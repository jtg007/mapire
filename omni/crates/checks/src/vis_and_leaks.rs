//! VIS-splitter detection and instant live leak pre-checks (no external VBSP needed).

use glam::DVec3;
use omni_map::{
    Aabb, Block, Map, block_has_displacement, has_backside_nodraw_seal,
    is_block_on_structural_grid, is_water_material, validate_disp_qhull_safety,
};

use crate::edicts::SOURCE_MAX_COORD_HU;
use crate::model::{CheckCategory, CheckConfig, CheckFinding, Severity, SuggestedFix};

const HOUSE_MIN_SIZE_HU: f64 = 128.0;
const AXIAL_NORMAL_MIN_DOT: f64 = 0.9985; // ~3.1 deg off cardinal axis
const OFF_GRID_TOL_HU: f64 = 0.25;
const GRID_STEP_HU: f64 = 4.0;
const PERIMETER_TOL_HU: f64 = 4.0;
const MAX_SAFE_DISP_SPIKE_HU: f64 = 2048.0;
const CAVE_WALL_MAX_ABS_NZ: f64 = 0.707;
const CAVE_SEAL_PUNCTURE_TOL_HU: f64 = 16.0;

/// Run VIS-splitter guardian, instant leak pre-check, and Structural-Grid-Guard against `map`.
pub fn check_vis_and_leaks(map: &Map, config: &CheckConfig, findings: &mut Vec<CheckFinding>) {
    let world_bounds = compute_world_bounds(&map.blocks);
    let structural_bounds = compute_structural_bounds(&map.blocks);
    check_instant_leak_radar(map, world_bounds, findings);
    check_vis_splitters(map, world_bounds, findings);
    check_structural_grid_guard(map, config.normalized_structural_grid_hu(), findings);
    check_displacement_power_risk(map, findings);
    check_unsealed_cave_displacements(map, structural_bounds, findings);
}

fn compute_world_bounds(blocks: &[Block]) -> Option<Aabb> {
    compute_bounds_filtered(blocks, |_| true)
}

fn compute_structural_bounds(blocks: &[Block]) -> Option<Aabb> {
    compute_bounds_filtered(blocks, |blk| !block_has_displacement(blk))
}

fn compute_bounds_filtered(blocks: &[Block], include: impl Fn(&Block) -> bool) -> Option<Aabb> {
    let mut min = DVec3::splat(f64::INFINITY);
    let mut max = DVec3::splat(f64::NEG_INFINITY);
    let mut any = false;
    for blk in blocks {
        if !include(blk) {
            continue;
        }
        if let Ok(b) = blk.bounds() {
            min = min.min(b.min);
            max = max.max(b.max);
            any = true;
        }
    }
    any.then_some(Aabb { min, max })
}

fn check_instant_leak_radar(
    map: &Map,
    world_bounds: Option<Aabb>,
    findings: &mut Vec<CheckFinding>,
) {
    if map.blocks.is_empty() {
        findings.push(CheckFinding {
            code: "no_sealing_geometry".to_owned(),
            category: CheckCategory::LeakRadar,
            severity: Severity::Error,
            message_en: "Map has zero worldspawn brushes — nothing seals the playable space against the void.".to_owned(),
            message_de: "Die Karte hat keine Welt-Blöcke — nichts dichtet den Spielbereich nach außen ab.".to_owned(),
            target_ids: Vec::new(),
            fix: None,
        });
        return;
    }

    let point_entities: Vec<_> = map
        .entities
        .iter()
        .filter(|e| !e.is_brush_entity())
        .collect();
    if point_entities.is_empty() {
        findings.push(CheckFinding {
            code: "no_interior_entities".to_owned(),
            category: CheckCategory::LeakRadar,
            severity: Severity::Warning,
            message_en: "Map contains no point entities — VBSP treats an entity-free hull as leaked (add at least one light or spawn).".to_owned(),
            message_de: "Die Karte enthält keine Punkt-Objekte — VBSP wertet einen Raum ohne Objekt als undicht (mindestens ein Licht setzen).".to_owned(),
            target_ids: Vec::new(),
            fix: None,
        });
    }

    let Some(wb) = world_bounds else {
        return;
    };

    let mut outside_ids = Vec::new();
    for ent in &point_entities {
        let Some(origin) = ent.origin() else {
            continue;
        };
        let out_of_world = origin.x < wb.min.x
            || origin.x > wb.max.x
            || origin.y < wb.min.y
            || origin.y > wb.max.y
            || origin.z < wb.min.z
            || origin.z > wb.max.z
            || origin.abs().max_element() > SOURCE_MAX_COORD_HU;
        if out_of_world {
            outside_ids.push(ent.id.clone());
        }
    }
    if !outside_ids.is_empty() {
        findings.push(CheckFinding {
            code: "entity_outside_world".to_owned(),
            category: CheckCategory::LeakRadar,
            severity: Severity::Error,
            message_en: format!(
                "{} point entity/entities lie outside the worldspawn bounds (guaranteed VBSP leak!).",
                outside_ids.len()
            ),
            message_de: format!(
                "{} Punkt-Objekt(e) liegen außerhalb der Weltgrenzen (sicheres VBSP-Leck!).",
                outside_ids.len()
            ),
            target_ids: outside_ids,
            fix: None,
        });
    }

    let mut perimeter_non_sealing = Vec::new();
    for ent in &map.entities {
        if !ent.is_brush_entity() {
            continue;
        }
        let cls = ent.classname.trim().to_ascii_lowercase();
        if matches!(cls.as_str(), "func_detail" | "func_door" | "func_brush") {
            for blk in &ent.blocks {
                if let Ok(b) = blk.bounds()
                    && touches_outer_perimeter(&b, &wb)
                {
                    perimeter_non_sealing.push(ent.id.clone());
                    break;
                }
            }
        }
    }
    if !perimeter_non_sealing.is_empty() {
        findings.push(CheckFinding {
            code: "non_sealing_perimeter_brush_entity".to_owned(),
            category: CheckCategory::LeakRadar,
            severity: Severity::Warning,
            message_en: format!(
                "{} brush entity/entities (func_detail/func_door/func_brush) sit on the outer map perimeter — brush entities NEVER seal against the void.",
                perimeter_non_sealing.len()
            ),
            message_de: format!(
                "{} Block-Objekt(e) (func_detail/func_door/func_brush) liegen am Außenrand — Block-Objekte dichten nie gegen das Nichts ab.",
                perimeter_non_sealing.len()
            ),
            target_ids: perimeter_non_sealing,
            fix: None,
        });
    }
}

fn is_water_block(blk: &Block) -> bool {
    blk.faces.iter().any(|f| is_water_material(&f.material))
}

/// An angled block as bulky as a house. It hides whole streets behind it, which is worth far more
/// than the portals it splits, and snapping its corners to a grid would tear gaps between houses.
///
/// The sky above such a house has the same corners, however narrow it gets: it seals the map, so it
/// can become no detail either.
fn is_angled_house(blk: &Block) -> bool {
    let is_angled = |n: DVec3| n.abs().max_element() < AXIAL_NORMAL_MIN_DOT;
    let is_sky = |m: &str| m.to_ascii_lowercase().contains("toolsskybox");
    blk.faces.iter().any(|f| is_angled(f.plane.normal))
        && (blk.faces.iter().all(|f| is_sky(&f.material))
            || blk
                .bounds()
                .is_ok_and(|b| b.size().min_element() >= HOUSE_MIN_SIZE_HU))
}

fn check_vis_splitters(map: &Map, world_bounds: Option<Aabb>, findings: &mut Vec<CheckFinding>) {
    let Some(wb) = world_bounds else {
        return;
    };
    let mut splitters = Vec::new();

    for blk in &map.blocks {
        if is_water_block(blk) || is_shielded_vis_block(blk, &wb) || is_angled_house(blk) {
            continue;
        }
        let Ok(bounds) = blk.bounds() else {
            continue;
        };
        let size = bounds.size();
        let mut dims = [size.x, size.y, size.z];
        dims.sort_by(f64::total_cmp);
        let (min_dim, mid_dim) = (dims[0], dims[1]);

        let non_axial_faces = blk
            .faces
            .iter()
            .filter(|f| f.plane.normal.abs().max_element() < AXIAL_NORMAL_MIN_DOT)
            .count();
        let off_grid_faces = blk
            .faces
            .iter()
            .filter(|f| {
                if f.plane.normal.abs().max_element() < AXIAL_NORMAL_MIN_DOT {
                    return false;
                }
                let rem = (f.plane.distance / GRID_STEP_HU).fract().abs();
                let dist_to_grid = rem.min(1.0 - rem) * GRID_STEP_HU;
                dist_to_grid > OFF_GRID_TOL_HU
            })
            .count();

        // Standard 16-HU-thick, on-grid axial structural walls, doorway/window jambs, and lintels
        // (`min_dim >= 16` and `mid_dim >= 32`) MUST remain worldspawn so VBSP CSG-splits
        // touching ceilings & floors (preventing in-game VRAD corner lightmap bleed) and seals
        // areaportals. Flag genuinely thin trim (`< 16 HU`) or slender beams/posts/parapet coping
        // (`min_dim <= 24 && mid_dim <= 24`) so Auto-Fix converts them to `func_detail` instead of
        // distorting clean 8-HU coping onto the 16-HU grid.
        let fine_detail = min_dim < 16.0 - OFF_GRID_TOL_HU
            || (min_dim <= 24.0 + OFF_GRID_TOL_HU && mid_dim <= 24.0 + OFF_GRID_TOL_HU);
        if non_axial_faces > 0 || off_grid_faces > 0 || fine_detail {
            splitters.push(blk.id.clone());
        }
    }

    if !splitters.is_empty() {
        findings.push(CheckFinding {
            code: "vis_splitter_brushes".to_owned(),
            category: CheckCategory::VisAndPortals,
            severity: Severity::Warning,
            message_en: format!(
                "{} interior worldspawn brush(es) have angled, off-grid, or fine-detail geometry that splits VVIS portals — convert to func_detail.",
                splitters.len()
            ),
            message_de: format!(
                "{} Innen-Weltblock/Blöcke sind schräg, neben dem Raster oder sehr kleinteilig und zerschneiden VVIS — in func_detail umwandeln.",
                splitters.len()
            ),
            target_ids: splitters.clone(),
            fix: Some(SuggestedFix::ConvertBrushToFuncDetail {
                block_ids: splitters,
            }),
        });
    }
}

fn check_structural_grid_guard(map: &Map, grid_hu: u32, findings: &mut Vec<CheckFinding>) {
    if grid_hu == 0 {
        return;
    }
    let mut off_grid_ids = Vec::new();
    for blk in &map.blocks {
        if block_has_displacement(blk) || is_water_block(blk) || is_non_vis_tool_block(blk) {
            continue;
        }
        if !is_block_on_structural_grid(blk, grid_hu) && !is_angled_house(blk) {
            off_grid_ids.push(blk.id.clone());
        }
    }
    if !off_grid_ids.is_empty() {
        let count = off_grid_ids.len();
        findings.push(CheckFinding {
            code: "structural_off_grid".to_owned(),
            category: CheckCategory::VisAndPortals,
            severity: Severity::Warning,
            message_en: format!(
                "{count} structural worldspawn brush(es) sit off the {grid_hu} HU grid — snap to grid or tie fine detail to func_detail."
            ),
            message_de: format!(
                "{count} strukturelle(r) Welt-Block/Blöcke liegen neben dem {grid_hu}-HU-Raster — am Raster einrasten oder Kleinteile in func_detail umwandeln."
            ),
            target_ids: off_grid_ids.clone(),
            fix: Some(SuggestedFix::SnapBlocksToGrid {
                block_ids: off_grid_ids,
                grid_hu,
            }),
        });
    }
}

fn check_displacement_power_risk(map: &Map, findings: &mut Vec<CheckFinding>) {
    let mut power4_ids = Vec::new();
    let mut world_power4_ids = Vec::new();
    let mut geom_risk_ids = Vec::new();
    let mut max_finite_spike = 0.0_f64;
    let mut total_inverted_tris = 0usize;
    let mut has_non_finite_grid = false;

    let mut record_issues = |blocks: &[Block], is_worldspawn: bool| {
        for issue in validate_disp_qhull_safety(blocks) {
            if issue.is_power4 {
                push_unique(&mut power4_ids, &issue.block_id);
                if is_worldspawn {
                    push_unique(&mut world_power4_ids, &issue.block_id);
                }
            }
            let spike_risk =
                !issue.max_spike_hu.is_finite() || issue.max_spike_hu > MAX_SAFE_DISP_SPIKE_HU;
            if spike_risk || issue.inverted_tris > 0 {
                push_unique(&mut geom_risk_ids, &issue.block_id);
                if issue.max_spike_hu.is_finite() {
                    max_finite_spike = max_finite_spike.max(issue.max_spike_hu);
                } else {
                    has_non_finite_grid = true;
                }
                total_inverted_tris = total_inverted_tris.saturating_add(issue.inverted_tris);
            }
        }
    };

    record_issues(&map.blocks, true);
    for ent in &map.entities {
        record_issues(&ent.blocks, false);
    }

    if !power4_ids.is_empty() {
        let count = power4_ids.len();
        let fix =
            (!world_power4_ids.is_empty()).then_some(SuggestedFix::DowngradeDisplacementPower {
                block_ids: world_power4_ids,
            });
        findings.push(CheckFinding {
            code: "disp_power4_risk".to_owned(),
            category: CheckCategory::SourceBudgets,
            severity: Severity::Warning,
            message_en: format!(
                "{count} block(s) contain Power-4+ displacement face(s) — Empires/Source qhull physics can crash on Power 4; use 1-click downgrade to Power 3 instead."
            ),
            message_de: format!(
                "{count} Block/Blöcke enthalten Power-4+-Displacement-Fläche(n) — Empires/Source-qhull-Physik kann bei Power 4 abstürzen; 1-Klick-Herabstufung auf Power 3 verwenden."
            ),
            target_ids: power4_ids,
            fix,
        });
    }

    if !geom_risk_ids.is_empty() {
        let count = geom_risk_ids.len();
        let (detail_en, detail_de) =
            format_qhull_geom_details(max_finite_spike, total_inverted_tris, has_non_finite_grid);
        findings.push(CheckFinding {
            code: "disp_qhull_geometry_risk".to_owned(),
            category: CheckCategory::SourceBudgets,
            severity: Severity::Warning,
            message_en: format!(
                "{count} displacement block(s) have unsafe geometry ({detail_en}) — folded overhangs or extreme spikes risk VBSP/VPhysics qhull failure."
            ),
            message_de: format!(
                "{count} Displacement-Block/Blöcke haben unsichere Geometrie ({detail_de}) — umgefaltete Überhänge oder extreme Spitzen gefährden VBSP/VPhysics-qhull."
            ),
            target_ids: geom_risk_ids,
            fix: None,
        });
    }
}

fn check_unsealed_cave_displacements(
    map: &Map,
    structural_bounds: Option<Aabb>,
    findings: &mut Vec<CheckFinding>,
) {
    let mut unsealed_ids = Vec::new();
    for blk in &map.blocks {
        if !block_has_displacement(blk) {
            continue;
        }
        let has_non_horizontal_disp = blk.faces.iter().any(|f| {
            f.displacement.is_some()
                && f.plane.normal.normalize_or_zero().z.abs() < CAVE_WALL_MAX_ABS_NZ
        });
        let punctures_structural_bounds = !has_non_horizontal_disp
            && structural_bounds.is_some_and(|sb| {
                displacement_punctures_bounds(blk, &sb, CAVE_SEAL_PUNCTURE_TOL_HU)
            });
        if (has_non_horizontal_disp || punctures_structural_bounds)
            && !has_backside_nodraw_seal(&map.blocks, blk)
        {
            unsealed_ids.push(blk.id.clone());
        }
    }

    if !unsealed_ids.is_empty() {
        let count = unsealed_ids.len();
        findings.push(CheckFinding {
            code: "unsealed_cave_displacement".to_owned(),
            category: CheckCategory::LeakRadar,
            severity: Severity::Warning,
            message_en: format!(
                "{count} worldspawn cave/overhang displacement block(s) lack a backside TOOLS/TOOLSNODRAW seal (risk of void leaks) — apply 1-click backside sealing."
            ),
            message_de: format!(
                "{count} Höhlen-/Überhang-Displacement-Block/Blöcke besitzen keine rückseitige TOOLS/TOOLSNODRAW-Abdichtung (Leck-Risiko ins Nichts) — 1-Klick-Abdichtung anwenden."
            ),
            target_ids: unsealed_ids.clone(),
            fix: Some(SuggestedFix::SealDisplacementBacksides {
                block_ids: unsealed_ids,
            }),
        });
    }
}

fn displacement_punctures_bounds(blk: &Block, bounds: &Aabb, tol_hu: f64) -> bool {
    let Ok(rec) = blk.reconstruct() else {
        return false;
    };
    for rf in &rec.faces {
        let Some(grid) = blk
            .faces
            .get(rf.face_index)
            .and_then(|f| f.displacement.as_ref())
        else {
            continue;
        };
        let normal = rf.normal_out.normalize_or_zero();
        let fn_out = if normal.length_squared() > 0.25 {
            normal
        } else {
            DVec3::Z
        };
        let Some((pos, base)) = grid.eval_world_positions(&rf.vertices, fn_out) else {
            continue;
        };
        // Only treat `bounds` as an enclosing structural shell if the undisplaced base quad
        // actually lies inside it — a small building sitting on open-sky terrain must NOT cause
        // false-positive cave-puncture warnings.
        let base_enclosed = base.iter().all(|b| {
            b.x >= bounds.min.x - tol_hu
                && b.x <= bounds.max.x + tol_hu
                && b.y >= bounds.min.y - tol_hu
                && b.y <= bounds.max.y + tol_hu
                && b.z >= bounds.min.z - tol_hu
                && b.z <= bounds.max.z + tol_hu
        });
        if !base_enclosed {
            continue;
        }
        if pos.iter().any(|p| {
            p.x < bounds.min.x - tol_hu
                || p.x > bounds.max.x + tol_hu
                || p.y < bounds.min.y - tol_hu
                || p.y > bounds.max.y + tol_hu
                || p.z < bounds.min.z - tol_hu
                || p.z > bounds.max.z + tol_hu
        }) {
            return true;
        }
    }
    false
}

fn format_qhull_geom_details(
    max_spike: f64,
    inverted_tris: usize,
    has_non_finite_grid: bool,
) -> (String, String) {
    let mut en = Vec::new();
    let mut de = Vec::new();
    if max_spike > MAX_SAFE_DISP_SPIKE_HU {
        en.push(format!(
            "max spike {max_spike:.0} HU > {MAX_SAFE_DISP_SPIKE_HU:.0} HU"
        ));
        de.push(format!(
            "Spitze {max_spike:.0} HU > {MAX_SAFE_DISP_SPIKE_HU:.0} HU"
        ));
    }
    if inverted_tris > 0 {
        en.push(format!("{inverted_tris} inverted/degenerate triangle(s)"));
        de.push(format!(
            "{inverted_tris} umgefaltete/degenerierte Dreieck(e)"
        ));
    }
    if has_non_finite_grid {
        en.push("invalid or non-finite grid data".to_owned());
        de.push("ungültige oder nicht-finite Gitterdaten".to_owned());
    }
    (en.join(", "), de.join(", "))
}

fn push_unique(ids: &mut Vec<String>, id: &str) {
    if !ids.iter().any(|existing| existing == id) {
        ids.push(id.to_owned());
    }
}

fn is_non_vis_tool_block(blk: &Block) -> bool {
    !blk.faces.is_empty()
        && blk.faces.iter().all(|f| {
            let m = f.material.to_ascii_lowercase();
            m.contains("toolsnodraw")
                || m.contains("toolshint")
                || m.contains("toolsskip")
                || m.contains("toolsclip")
                || m.contains("toolsplayerclip")
                || m.contains("toolsnpcclip")
                || m.contains("toolsblockbullets")
                || m.contains("toolsinvisible")
                || m.contains("toolsblocklight")
                || m.contains("toolsblocklos")
                || m.contains("toolsareaportal")
                || m.contains("toolsoccluder")
        })
}

fn is_shielded_vis_block(blk: &Block, world_bounds: &Aabb) -> bool {
    // Displacements never split VVIS and CANNOT legally be tied to `func_detail` in Source.
    if blk.faces.iter().any(|f| f.displacement.is_some()) {
        return true;
    }
    let has_sky_or_hint = blk.faces.iter().any(|f| {
        let m = f.material.to_ascii_lowercase();
        m.contains("toolsskybox") || m.contains("toolshint") || m.contains("toolsskip")
    });
    if has_sky_or_hint || is_non_vis_tool_block(blk) {
        return true;
    }
    if let Ok(b) = blk.bounds()
        && touches_outer_perimeter(&b, world_bounds)
    {
        return true;
    }
    false
}

fn touches_outer_perimeter(b: &Aabb, wb: &Aabb) -> bool {
    (b.min.x - wb.min.x).abs() <= PERIMETER_TOL_HU
        || (b.max.x - wb.max.x).abs() <= PERIMETER_TOL_HU
        || (b.min.y - wb.min.y).abs() <= PERIMETER_TOL_HU
        || (b.max.y - wb.max.y).abs() <= PERIMETER_TOL_HU
        || (b.min.z - wb.min.z).abs() <= PERIMETER_TOL_HU
        || (b.max.z - wb.max.z).abs() <= PERIMETER_TOL_HU
}
