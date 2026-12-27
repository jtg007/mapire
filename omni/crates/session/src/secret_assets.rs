//! Session workflows for procedural Secret-Weapon assets:
//! - 32x32x32 `.raw` `color_correction` LUTs + optional atomic entity placement
//! - `_v1`-versioned zero-edict animated VMT+VTF shader packs
//! - 0-edict `WaterLOD` multi-frame animated tactical minimap overviews

use std::collections::BTreeMap;
use std::path::PathBuf;

use omni_commands::{Command, PositionSpec};
use omni_source::{
    ColorLutParams, OVERVIEW_SIZE_PX, SecretShaderSpec, SecretShaderWriteResult,
    WaterLodMinimapResult, blank_overlay_rgba8, compute_minimap_overview_for_config,
    draw_overlay_arrow, draw_overlay_bar, draw_overlay_circle, draw_overlay_ring,
    draw_overlay_sector, render_minimap_for_config, sanitize_map_name, write_color_lut,
    write_secret_shader, write_waterlod_minimap,
};
use serde::{Deserialize, Serialize};

use crate::asset_global::global_asset_catalog;
use crate::error::SessionError;
use crate::session::Session;

fn default_cc_origin() -> [f64; 3] {
    [0.0, 0.0, 128.0]
}

fn default_cc_falloff() -> f64 {
    -1.0
}

/// Optional point `color_correction` entity placement paired with [`ColorLutSessionSpec`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorCorrectionPlacement {
    #[serde(default = "default_cc_origin")]
    pub origin: [f64; 3],
    #[serde(default = "default_cc_falloff")]
    pub minfalloff: f64,
    #[serde(default = "default_cc_falloff")]
    pub maxfalloff: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub targetname: Option<String>,
}

impl Default for ColorCorrectionPlacement {
    fn default() -> Self {
        Self {
            origin: default_cc_origin(),
            minfalloff: default_cc_falloff(),
            maxfalloff: default_cc_falloff(),
            targetname: None,
        }
    }
}

/// Session-level request to generate a `.raw` color-correction LUT and optionally place a
/// `color_correction` point entity in 1 atomic undo step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColorLutSessionSpec {
    pub name: String,
    #[serde(default)]
    pub params: ColorLutParams,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub place_entity: Option<ColorCorrectionPlacement>,
}

/// Result returned by [`Session::generate_color_lut`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColorLutSessionResult {
    pub file_path: PathBuf,
    pub game_rel_path: String,
    pub byte_len: usize,
    pub asset_root: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placed_entity_id: Option<String>,
}

/// Procedural RGBA8 overlay primitive drawn onto a `WaterLOD` animated minimap frame (`1024x1024`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum WaterLodOverlayShape {
    Circle {
        cx: f64,
        cy: f64,
        radius: f64,
        color: [u8; 4],
    },
    Ring {
        cx: f64,
        cy: f64,
        radius: f64,
        thickness: f64,
        color: [u8; 4],
    },
    Bar {
        x0: i32,
        y0: i32,
        width: i32,
        height: i32,
        fill_frac: f64,
        bg_color: [u8; 4],
        fill_color: [u8; 4],
    },
    Arrow {
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        thickness: f64,
        color: [u8; 4],
    },
    Sector {
        cx: f64,
        cy: f64,
        inner_radius: f64,
        outer_radius: f64,
        start_deg: f64,
        end_deg: f64,
        color: [u8; 4],
    },
}

/// Session-level request to render the map's real base overview and write a 0-edict `WaterLOD`
/// animated minimap pack into `.omni_assets/game/`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WaterLodMinimapSessionSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub map_name: Option<String>,
    pub layer1_overlays: Vec<Vec<WaterLodOverlayShape>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer2_overlays: Option<Vec<Vec<WaterLodOverlayShape>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ensure_water_lod_control: Option<bool>,
}

impl Session {
    /// Generates a `32x32x32` `.raw` color-correction LUT into `<project>/.omni_assets/game`
    /// (or fallback root when unsaved), refreshes the live asset catalog, and optionally places a
    /// `color_correction` point entity in 1 atomic undo step.
    pub fn generate_color_lut(
        &mut self,
        spec: &ColorLutSessionSpec,
    ) -> Result<ColorLutSessionResult, SessionError> {
        if let Some(place) = &spec.place_entity
            && (!place.origin.iter().all(|v| v.is_finite())
                || !place.minfalloff.is_finite()
                || !place.maxfalloff.is_finite())
        {
            return Err(SessionError::InvalidConfig(
                "color_correction placement coordinates and falloffs must be finite".to_owned(),
            ));
        }
        let asset_root = self.asset_staging_root();
        let written = write_color_lut(&asset_root, &spec.name, &spec.params).map_err(|e| {
            SessionError::InvalidConfig(format!("color LUT generation failed: {e}"))
        })?;
        global_asset_catalog().register_custom_asset_root(asset_root.clone());

        let placed_entity_id = if let Some(place) = &spec.place_entity {
            let mut props = BTreeMap::new();
            props.insert("filename".to_owned(), written.game_rel_path.clone());
            props.insert("minfalloff".to_owned(), format_num(place.minfalloff));
            props.insert("maxfalloff".to_owned(), format_num(place.maxfalloff));
            props.insert("maxweight".to_owned(), "1.0".to_owned());
            props.insert("fadeInDuration".to_owned(), "0.0".to_owned());
            props.insert("fadeOutDuration".to_owned(), "0.0".to_owned());
            props.insert("StartDisabled".to_owned(), "0".to_owned());
            let ent_name = place
                .targetname
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            if let Some(ref tn) = ent_name {
                props.insert("targetname".to_owned(), tn.clone());
            }
            let cmd = Command::Object {
                name: ent_name,
                classname: "color_correction".to_owned(),
                origin: Some(PositionSpec::Absolute(place.origin)),
                properties: props,
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            };
            let outcome = self.apply(&[cmd])?;
            outcome.created_ids.into_iter().next()
        } else {
            None
        };

        Ok(ColorLutSessionResult {
            file_path: written.file_path,
            game_rel_path: written.game_rel_path,
            byte_len: written.byte_len,
            asset_root,
            placed_entity_id,
        })
    }

    /// Generates a `_v1`-versioned animated shader pack (VMT + VTF) into
    /// `<project>/.omni_assets/game` and registers the root immediately for viewport & Auto-Pak.
    pub fn generate_secret_shader(
        &mut self,
        spec: &SecretShaderSpec,
    ) -> Result<SecretShaderWriteResult, SessionError> {
        let asset_root = self.asset_staging_root();
        let written = write_secret_shader(&asset_root, spec).map_err(|e| {
            SessionError::InvalidConfig(format!("secret shader generation failed: {e}"))
        })?;
        global_asset_catalog().register_custom_asset_root(asset_root);
        Ok(written)
    }

    /// Renders the map's real `1024x1024` overview, composites `layer1_overlays` (and optional
    /// `layer2_overlays`), writes the `WaterLOD` proxy VMT + multi-frame VTF + VGUI +
    /// `resource/maps/<name>.txt` into `<project>/.omni_assets/game`, registers the custom asset
    /// root, and optionally ensures a `water_lod_control` entity exists.
    pub fn generate_waterlod_minimap(
        &mut self,
        spec: &WaterLodMinimapSessionSpec,
    ) -> Result<WaterLodMinimapResult, SessionError> {
        if spec.layer1_overlays.is_empty() {
            return Err(SessionError::InvalidConfig(
                "layer1_overlays must contain at least 1 frame".to_owned(),
            ));
        }

        let mut cfg = self.resolved_release_config();
        if let Some(custom_name) = spec
            .map_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.map_name = sanitize_map_name(custom_name);
        }
        let overview = compute_minimap_overview_for_config(self.map(), &cfg);
        let size = OVERVIEW_SIZE_PX;
        let base = render_minimap_for_config(self.map(), &overview, size, &cfg.briefing);
        let resource_txt = overview.to_resource_txt_with_briefing(&cfg.briefing);

        let layer1_frames: Vec<Vec<u8>> = spec
            .layer1_overlays
            .iter()
            .map(|shapes| rasterize_overlay_frame(size, shapes))
            .collect();
        let layer2_frames: Option<Vec<Vec<u8>>> = spec.layer2_overlays.as_ref().map(|frames| {
            frames
                .iter()
                .map(|shapes| rasterize_overlay_frame(size, shapes))
                .collect()
        });

        let asset_root = self.asset_staging_root();
        let result = write_waterlod_minimap(
            &asset_root,
            &cfg.map_name,
            &base.rgb8,
            size,
            &layer1_frames,
            layer2_frames.as_deref(),
            &resource_txt,
        )
        .map_err(|e| SessionError::InvalidConfig(format!("WaterLOD minimap failed: {e}")))?;
        global_asset_catalog().register_custom_asset_root(asset_root);

        if spec.ensure_water_lod_control.unwrap_or(false)
            && !self
                .map()
                .entities
                .iter()
                .any(|e| e.classname.eq_ignore_ascii_case("water_lod_control"))
        {
            let mut props = BTreeMap::new();
            props.insert("targetname".to_owned(), "water_lod_minimap".to_owned());
            props.insert("cheapwaterstartdistance".to_owned(), "0".to_owned());
            props.insert("cheapwaterenddistance".to_owned(), "0".to_owned());
            let cmd = Command::Object {
                name: Some("water_lod_minimap".to_owned()),
                classname: "water_lod_control".to_owned(),
                origin: Some(PositionSpec::Absolute([0.0, 0.0, 64.0])),
                properties: props,
                blocks: Vec::new(),
                block_ids: Vec::new(),
                connections: Vec::new(),
            };
            let _ = self.apply(&[cmd])?;
        }

        Ok(result)
    }
}

fn rasterize_overlay_frame(size: u32, shapes: &[WaterLodOverlayShape]) -> Vec<u8> {
    let mut canvas = blank_overlay_rgba8(size);
    for shape in shapes {
        match *shape {
            WaterLodOverlayShape::Circle {
                cx,
                cy,
                radius,
                color,
            } => draw_overlay_circle(&mut canvas, size, cx, cy, radius, color),
            WaterLodOverlayShape::Ring {
                cx,
                cy,
                radius,
                thickness,
                color,
            } => draw_overlay_ring(&mut canvas, size, cx, cy, radius, thickness, color),
            WaterLodOverlayShape::Bar {
                x0,
                y0,
                width,
                height,
                fill_frac,
                bg_color,
                fill_color,
            } => draw_overlay_bar(
                &mut canvas,
                size,
                x0,
                y0,
                width,
                height,
                fill_frac,
                bg_color,
                fill_color,
            ),
            WaterLodOverlayShape::Arrow {
                x0,
                y0,
                x1,
                y1,
                thickness,
                color,
            } => draw_overlay_arrow(&mut canvas, size, x0, y0, x1, y1, thickness, color),
            WaterLodOverlayShape::Sector {
                cx,
                cy,
                inner_radius,
                outer_radius,
                start_deg,
                end_deg,
                color,
            } => draw_overlay_sector(
                &mut canvas,
                size,
                cx,
                cy,
                inner_radius,
                outer_radius,
                start_deg,
                end_deg,
                color,
            ),
        }
    }
    canvas
}

fn format_num(val: f64) -> String {
    if (val - val.round()).abs() <= 1e-6 {
        format!("{:.0}", val.round())
    } else {
        format!("{val:.3}")
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    use omni_source::{COLOR_LUT_BYTES, ColorLutPreset, SecretShaderKind};

    use super::*;
    use crate::{StarterOptions, canonical_map_hash};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_proj(label: &str) -> PathBuf {
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "omni_secret_assets_{label}_{}_{id}.mapire",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn color_lut_shader_and_waterlod_session_workflows_roundtrip_and_undo() {
        let proj = temp_proj("all");
        let mut sess =
            Session::new_from_starter(&StarterOptions::parse("canyon:small").expect("spec"))
                .expect("starter");
        sess.save_as(&proj).expect("save_as");
        let base_hash = canonical_map_hash(sess.map());

        // 1. Color LUT + atomic entity placement + Undo
        let lut_res = sess
            .generate_color_lut(&ColorLutSessionSpec {
                name: "sol_phase".to_owned(),
                params: ColorLutParams::from_preset(ColorLutPreset::SolDesert),
                place_entity: Some(ColorCorrectionPlacement {
                    origin: [0.0, 0.0, 256.0],
                    minfalloff: -1.0,
                    maxfalloff: -1.0,
                    targetname: Some("cc_sol".to_owned()),
                }),
            })
            .expect("generate_color_lut");
        assert_eq!(lut_res.byte_len, COLOR_LUT_BYTES);
        assert!(lut_res.file_path.is_file());
        assert!(lut_res.placed_entity_id.is_some());
        assert_eq!(lut_res.game_rel_path, "materials/correction/sol_phase.raw");
        sess.undo().expect("undo color_correction");
        assert_eq!(canonical_map_hash(sess.map()), base_hash);

        // 2. Secret shader pack
        let sh_res = sess
            .generate_secret_shader(&SecretShaderSpec {
                namespace: "emp_test".to_owned(),
                name: "conduit".to_owned(),
                kind: SecretShaderKind::EnergyConduitScroll,
                primary_rgb: [255, 190, 40],
                secondary_rgb: [30, 120, 255],
                scroll_rate: 0.4,
                scroll_angle: 45.0,
                frame_count: 8,
            })
            .expect("generate_secret_shader");
        assert_eq!(sh_res.material_name, "custom/emp_test/conduit_v1");
        assert!(sh_res.vmt_path.is_file());
        assert!(!sh_res.vtf_paths.is_empty());

        // 3. WaterLOD live minimap + ensure_water_lod_control
        let wl_res = sess
            .generate_waterlod_minimap(&WaterLodMinimapSessionSpec {
                map_name: Some("emp_secret_demo".to_owned()),
                layer1_overlays: vec![
                    vec![WaterLodOverlayShape::Circle {
                        cx: 512.0,
                        cy: 512.0,
                        radius: 40.0,
                        color: [255, 64, 32, 220],
                    }],
                    vec![
                        WaterLodOverlayShape::Ring {
                            cx: 512.0,
                            cy: 512.0,
                            radius: 72.0,
                            thickness: 6.0,
                            color: [64, 220, 255, 220],
                        },
                        WaterLodOverlayShape::Bar {
                            x0: 64,
                            y0: 64,
                            width: 128,
                            height: 16,
                            fill_frac: 0.75,
                            bg_color: [20, 20, 20, 200],
                            fill_color: [60, 220, 90, 240],
                        },
                        WaterLodOverlayShape::Arrow {
                            x0: 256.0,
                            y0: 256.0,
                            x1: 384.0,
                            y1: 320.0,
                            thickness: 8.0,
                            color: [255, 220, 40, 230],
                        },
                        WaterLodOverlayShape::Sector {
                            cx: 512.0,
                            cy: 512.0,
                            inner_radius: 80.0,
                            outer_radius: 120.0,
                            start_deg: 0.0,
                            end_deg: 90.0,
                            color: [255, 120, 40, 180],
                        },
                    ],
                ],
                layer2_overlays: Some(vec![vec![WaterLodOverlayShape::Circle {
                    cx: 256.0,
                    cy: 256.0,
                    radius: 24.0,
                    color: [255, 255, 255, 200],
                }]]),
                ensure_water_lod_control: Some(true),
            })
            .expect("generate_waterlod_minimap");
        assert_eq!(wl_res.layer1_frames, 2);
        assert_eq!(wl_res.layer2_frames, 1);
        assert!(wl_res.maps_vmt.is_file());
        assert!(wl_res.maps_vtf.is_file());
        assert!(wl_res.layer2_vtf.as_ref().is_some_and(|p| p.is_file()));
        assert!(wl_res.resource_txt.is_file());
        assert!(
            sess.map()
                .entities
                .iter()
                .any(|e| e.classname.eq_ignore_ascii_case("water_lod_control"))
        );

        let _ = fs::remove_dir_all(&proj);
    }
}
