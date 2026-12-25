//! Offline fallback particle definitions for core Empires effects.

use crate::pcf_def::{PcfChildRef, PcfSystemBundle, PcfSystemDef};

/// Curated offline fallback definitions for core Empires particle effects.
pub fn builtin_particle_bundle(effect_name: &str) -> Option<PcfSystemBundle> {
    let key = effect_name.trim().to_ascii_lowercase();
    let (root, systems) = match key.as_str() {
        "building_flame" => ("building_flame", vec![building_flame()]),
        "building_bloom" => ("building_bloom", vec![building_bloom()]),
        "building_damage" => ("building_damage", building_damage_bundle()),
        "explosion_nuke" => ("explosion_nuke", explosion_nuke_bundle()),
        "canyon_rain" => (
            "canyon_rain",
            vec![simple(
                "canyon_rain",
                "particle/rain",
                [190, 210, 235, 160],
                [220, 230, 245, 120],
                2.5,
                240.0,
                1.4,
                [0.0, 0.0, -800.0],
                true,
            )],
        ),
        "glycen_snow" => (
            "glycen_snow",
            vec![simple(
                "glycen_snow",
                "particle/particle_smokegrenade",
                [240, 245, 255, 210],
                [220, 235, 255, 160],
                4.5,
                65.0,
                4.0,
                [25.0, -15.0, -90.0],
                false,
            )],
        ),
        "duststorm" => (
            "duststorm",
            vec![simple(
                "duststorm",
                "particle/particle_smokegrenade",
                [195, 165, 120, 110],
                [170, 140, 100, 80],
                42.0,
                14.0,
                5.0,
                [140.0, -30.0, -10.0],
                false,
            )],
        ),
        "emp_smoke_plume" => (
            "emp_smoke_plume",
            vec![simple(
                "emp_smoke_plume",
                "particle/smokesprites_0003",
                [70, 70, 70, 180],
                [120, 120, 120, 130],
                28.0,
                6.0,
                6.5,
                [40.0, 0.0, 180.0],
                false,
            )],
        ),
        "nf_armory_explosion" => (
            "nf_armory_explosion",
            vec![simple(
                "nf_armory_explosion",
                "particle/fire_burning_character/fire_burning_character_depthblend",
                [255, 180, 90, 230],
                [255, 90, 20, 180],
                56.0,
                0.0,
                1.8,
                [0.0, 0.0, 180.0],
                false,
            )],
        ),
        _ => return None,
    };
    Some(PcfSystemBundle {
        root: root.to_owned(),
        systems,
    })
}

fn child(name: &str) -> PcfChildRef {
    PcfChildRef {
        name: name.to_owned(),
        delay: 0.0,
    }
}

fn building_flame() -> PcfSystemDef {
    PcfSystemDef {
        name: "building_flame".into(),
        material: "particle/fire_burning_character/fire_burning_character_depthblend".into(),
        color: [255, 255, 255, 160],
        radius: 10.0,
        max_particles: 100,
        emission_rate: 20.0,
        lifetime_min: 0.7,
        lifetime_max: 1.4,
        radius_min: 10.0,
        radius_max: 18.0,
        alpha_min: 0.45,
        alpha_max: 0.85,
        gravity: [0.0, 125.0, 700.0],
        drag: 0.1,
        start_alpha: 0.0,
        end_alpha: 0.0,
        end_fade_in_time: 0.2,
        start_fade_out_time: 0.65,
        radius_start_scale: 0.8,
        radius_end_scale: 1.6,
        ..PcfSystemDef::default()
    }
}

fn building_bloom() -> PcfSystemDef {
    PcfSystemDef {
        name: "building_bloom".into(),
        material: "particle/particle_glow_04".into(),
        color: [255, 170, 80, 120],
        radius: 28.0,
        max_particles: 16,
        emission_rate: 4.0,
        lifetime_min: 0.5,
        lifetime_max: 0.9,
        radius_min: 24.0,
        radius_max: 36.0,
        alpha_min: 0.3,
        alpha_max: 0.55,
        start_alpha: 0.0,
        end_alpha: 0.0,
        end_fade_in_time: 0.3,
        start_fade_out_time: 0.5,
        ..PcfSystemDef::default()
    }
}

fn building_damage_bundle() -> Vec<PcfSystemDef> {
    vec![
        PcfSystemDef {
            name: "building_damage".into(),
            material: "particle/smokesprites_0003".into(),
            color: [255, 255, 255, 255],
            color1: [0, 0, 0, 255],
            color2: [40, 40, 40, 255],
            radius: 40.0,
            radius_min: 40.0,
            radius_max: 40.0,
            max_particles: 35,
            emission_rate: 2.0,
            lifetime_min: 6.0,
            lifetime_max: 10.0,
            alpha_min: 0.31,
            alpha_max: 0.47,
            gravity: [0.0, 105.0, 300.0],
            drag: 0.2,
            start_alpha: 0.0,
            end_alpha: 0.0,
            end_fade_in_time: 0.5,
            start_fade_out_time: 0.5,
            radius_start_scale: 0.0,
            radius_end_scale: 12.0,
            animation_rate: 0.1,
            children: vec![child("building_flame"), child("building_bloom")],
            ..PcfSystemDef::default()
        },
        building_flame(),
        building_bloom(),
    ]
}

fn explosion_nuke_bundle() -> Vec<PcfSystemDef> {
    vec![
        PcfSystemDef {
            name: "explosion_nuke".into(),
            material: "particle/particle_smokegrenade1".into(),
            radius: 24.0,
            max_particles: 256,
            instant_count: 1,
            lifetime_min: 4.0,
            lifetime_max: 6.0,
            children: vec![
                child("nuke_neck_smoke"),
                child("nuke_neck_flame"),
                child("nuke_flash"),
                child("nuke_base_shockwave"),
            ],
            ..PcfSystemDef::default()
        },
        simple(
            "nuke_neck_smoke",
            "particle/particle_smokegrenade1",
            [90, 80, 70, 220],
            [50, 45, 40, 200],
            64.0,
            18.0,
            6.0,
            [0.0, 0.0, 220.0],
            false,
        ),
        simple(
            "nuke_neck_flame",
            "particle/fire_burning_character/fire_burning_character_depthblend",
            [255, 190, 80, 220],
            [255, 100, 30, 180],
            48.0,
            24.0,
            2.5,
            [0.0, 0.0, 300.0],
            false,
        ),
        simple(
            "nuke_flash",
            "particle/particle_glow_04",
            [255, 245, 210, 255],
            [255, 200, 120, 220],
            180.0,
            0.0,
            0.6,
            [0.0; 3],
            false,
        ),
        simple(
            "nuke_base_shockwave",
            "particle/particle_smokegrenade1",
            [200, 190, 175, 180],
            [160, 150, 140, 120],
            96.0,
            30.0,
            2.8,
            [0.0, 0.0, 40.0],
            false,
        ),
    ]
}

#[allow(clippy::too_many_arguments)]
fn simple(
    name: &str,
    mat: &str,
    c1: [u8; 4],
    c2: [u8; 4],
    rad: f32,
    rate: f32,
    life: f32,
    grav: [f32; 3],
    trail: bool,
) -> PcfSystemDef {
    PcfSystemDef {
        name: name.into(),
        material: mat.into(),
        color: c1,
        color1: c1,
        color2: c2,
        radius: rad,
        radius_min: rad * 0.8,
        radius_max: rad * 1.2,
        max_particles: 128,
        emission_rate: rate,
        lifetime_min: life * 0.8,
        lifetime_max: life,
        alpha_min: 0.35,
        alpha_max: 0.75,
        gravity: grav,
        is_trail: trail,
        trail_max_length: if trail { 20.0 } else { 0.0 },
        start_alpha: 0.0,
        end_alpha: 0.0,
        end_fade_in_time: 0.2,
        start_fade_out_time: 0.6,
        radius_start_scale: 0.5,
        radius_end_scale: 2.0,
        ..PcfSystemDef::default()
    }
}
