//! Built-in offline fallback FGD definitions for Source SDK 2013 & Empires secret-weapon entities.
//!
//! Verified verbatim against local `empires.fgd`, `base.fgd`, and `halflife2.fgd`.
//! Combined into `FgdCatalog::builtin_fallback()` alongside `fgd_builtin.rs`,
//! `fgd_builtin_extra.rs`, and `fgd_builtin_emp55.rs`.

pub(crate) const BUILTIN_FGD_SECRET_WEAPONS: &str = r#"
@BaseClass = Origin
[
    origin(origin) : "Origin (X Y Z)" : ""
]
@BaseClass base(Targetname) = BaseFilter
[
    Negated(choices) : "Filter mode" : 0 : "If set to Allow, only entities who match the criteria will pass the filter. If set to Disallow, only entities who do NOT match the criteria will pass the filter." =
    [
        0 : "Allow entities that match criteria"
        1 : "Disallow entities that match criteria"
    ]
    input TestActivator(void) : "Test the activator against the filter and fires OnPass or OnFail output."
    output OnPass(void) : "Fired in response to TestActivator input if the activator passes the filter."
    output OnFail(void) : "Fired in response to TestActivator input if the activator fails to pass the filter."
]
@SolidClass base(Trigger) = trigger_vphysics_motion : "A volumetric trigger that affects the motion of vphysics objects that touch it."
[
    spawnflags(flags) =
    [
        4096 : "Can move (through hierarchical attachment)" : 0
    ]
    StartDisabled(choices) : "Start Disabled" : 0 = [ 0 : "No" 1 : "Yes" ]
    filtername(filterclass) : "Filter Name" : "" : "Filter to use to see if activator triggers me."
    SetGravityScale(float) : "Scale gravity of objects in the field." : "1.0"
    SetAdditionalAirDensity(float) : "Additional air density for drag" : "0"
    SetVelocityLimit(float) : "Max velocity in field (0 disables)" : "0.0"
    SetVelocityLimitDelta(float) : "Max amount to reduce velocity per second when it exceeds the velocity limit (0 disables)" : "0.0"
    SetVelocityScale(float) : "Velocity scale/drag" : "1.0"
    SetAngVelocityLimit(float) : "Max angular velocity in field (degrees/s, 0 disables)" : "0.0"
    SetAngVelocityScale(float) : "Angular Velocity scale/drag" : "1.0"
    SetLinearForce(float) : "Linear force (0 disables)" : "0.0"
    SetLinearForceAngles(angle) : "Direction of linear force (Pitch Yaw Roll (Y Z X))" : "0 0 0"
    ParticleTrailMaterial(string) : "Particle Trail Material" : "" : "Name of a material to use for the particle trail, no name means no particle trail."
    ParticleTrailLifetime(float) : "Particle Trail Lifetime" : 4 : "Lifetime of the particles to emit."
    ParticleTrailStartSize(float) : "Particle Trail Starting Sprite Size" : 2 : "Starting size of the sprite to emit."
    ParticleTrailEndSize(float) : "Particle Trail Ending Sprite Size" : 3 : "Ending size of the sprite to emit."
    input Enable(void) : "Enable the trigger."
    input Disable(void) : "Disable the trigger."
    input Toggle(void) : "Toggle enable/disable."
    input SetGravityScale(float) : "Scale gravity of objects in the field."
    input SetAdditionalAirDensity(float) : "Additional air density for drag."
    input SetVelocityLimit(float) : "Max velocity in field."
    input SetVelocityLimitDelta(float) : "Max amount to reduce velocity per second."
    input SetVelocityLimitTime(string) : "Accepts two arguments: the new velocity limit and ramp duration."
    input SetVelocityScale(float) : "Velocity scale/drag."
    input SetAngVelocityLimit(float) : "Max angular velocity in field."
    input SetAngVelocityScale(float) : "Angular Velocity scale/drag."
    input SetLinearForce(float) : "Linear force (0 disables)."
]
@FilterClass base(BaseFilter) size(-8 -8 -8, 8 8 8) = emp_filter_activator_chassisname : "A filter that filters by the chassis name of a vehicle."
[
    filterchassisname(choices) : "Filter Chassis Name" : "!any" : "Vehicle name as found in script file. Input '!any' to check for any vehicle." =
    [
        "!Any" : "!Any"
        "NF Jeep" : "NF Jeep"
        "NF APC" : "NF APC"
        "NF Light Tank" : "NF Light Tank"
        "NF Med Tank" : "NF Med Tank"
        "NF Aty Tank" : "NF Arty Tank"
        "NF Heavy Tank" : "NF Heavy Tank"
        "NF Fighter" : "NF Fighter"
        "NF Falcon" : "NF Falcon"
        "Imperial Jeep" : "Imperial Jeep"
        "Imperial APC" : "Imperial APC"
        "Imperial AFV" : "Imperial AFV"
        "Imperial Med Tank" : "Imperial Med Tank"
        "Imperial Arty Tank" : "Imperial Arty Tank"
        "Imperial Heavy Tank" : "Imperial Heavy Tank"
        "Imperial Fighter" : "Imperial Fighter"
        "Imperial Commander" : "Imperial Commander"
        "NF Commander" : "NF Commander"
    ]
]
@PointClass base(Targetname) = water_lod_control : "An entity used to control the LOD behavior of any water in the map."
[
    cheapwaterstartdistance(float) : "Start Transition to Cheap Water" : 1000 : "Distance from camera that water starts transitioning to cheap water, in inches."
    cheapwaterenddistance(float) : "End Transition to Cheap Water" : 2000 : "Distance from camera that water finishes transitioning to cheap water, in inches."
    input SetCheapWaterStartDistance(float) : "Set the distance that water starts transitioning to cheap water."
    input SetCheapWaterEndDistance(float) : "Set the distance that water finishes transitioning to cheap water."
]
@PointClass base(Targetname) = logic_measure_movement : "Measures the movement of an entity relative to another entity and applies it to a third entity."
[
    MeasureTarget(target_destination) : "Entity to Measure" : "" : "Entity whose movement you want to measure."
    MeasureReference(target_destination) : "Measure Reference" : "" : "The movement of Entity to Measure will be measured relative to this entity."
    Target(target_destination) : "Entity to Move" : "" : "This entity will be moved to mimic the motions of Entity to Measure."
    TargetReference(target_destination) : "Movement Reference" : "" : "The Entity to Move will move relative to this entity."
    TargetScale(float) : "Movement scale" : "1" : "Scale to divide measured movements by before applying to Target."
    MeasureType(choices) : "Measurement Type" : 0 =
    [
        0 : "Position"
        1 : "Eye position"
    ]
    input SetMeasureTarget(string) : "Set the Entity to Measure."
    input SetMeasureReference(string) : "Set the Measure Reference entity."
    input Target(string) : "Set the Entity to Move."
    input SetTargetReference(string) : "Set the Movement Reference entity."
    input SetTargetScale(float) : "Set the scale to divide the measured movements by."
    input Enable(void) : "Enable the logic_measure_movement."
    input Disable(void) : "Disable the logic_measure_movement."
]
@PointClass base(Targetname, EnableDisable) sphere(minfalloff) sphere(maxfalloff) = color_correction : "An entity to control the color correction in the map."
[
    minfalloff(float) : "Lookup Falloff Start Distance" : "0.0" : "Distance to the start of the falloff region (-1 = everywhere)."
    maxfalloff(float) : "Lookup Falloff End Distance" : "200.0" : "Distance to the end of the falloff region (-1 = everywhere)."
    maxweight(float) : "Maximum Weight" : "1.0" : "Maximum weight for this lookup."
    filename(string) : "Lookup Table Filename" : "" : "Lookup table filename (.raw)."
    fadeInDuration(float) : "Lookup Fade In Duration" : "0.0" : "Duration of fade in when enabled."
    fadeOutDuration(float) : "Lookup Fade out Duration" : "0.0" : "Duration of fade out when disabled."
    input SetFadeInDuration(float) : "Sets the fadeInDuration variable."
    input SetFadeOutDuration(float) : "Sets the fadeOutDuration variable."
]
@SolidClass base(Targetname, Parentname, Origin) = func_water_analog : "A water brush entity that moves linearly along a given distance, in a given direction."
[
    movedir(angle) : "Move Direction (Pitch Yaw Roll)" : "0 0 0" : "Direction the water moves when told to Open."
    startposition(float) : "Start Position" : 0 : "Initial position between 0.0 and 1.0."
    speed(integer) : "Speed" : 100 : "Speed that the water brush moves, in inches per second."
    movedistance(float) : "Move Distance" : 100 : "Distance from starting point to end position, in inches."
    startsound(sound) : "Start Sound" : "" : "Sound played when the water brush starts moving."
    stopsound(sound) : "Stop Sound" : "" : "Sound played when the water brush stops moving."
    WaveHeight(string) : "Wave Height" : "3.0"
    input Open(void) : "Move the water brush to the end position."
    input Close(void) : "Move the water brush to the starting position."
    input SetPosition(string) : "Move the water brush to a specific position between 0.0 and 1.0."
    output OnFullyOpen(void) : "Fired when the water brush reaches the end position."
    output OnFullyClosed(void) : "Fired when the water brush reaches the starting position."
]
@SolidClass base(Targetname, Parentname, Origin, Angles, RenderFields) = momentary_rot_button : "A rotating brush wheel that players can turn to arbitrary positions."
[
    speed(integer) : "Speed (deg/sec)" : 50 : "Degrees per second the wheel turns."
    master(string) : "Master (Obsolete)" : "" : "Legacy master entity name."
    sounds(choices) : "Sounds" : 0 =
    [
        0 : "None"
        1 : "Big zap & Warmup"
        2 : "Access Denied"
        3 : "Access Granted"
        4 : "Quick Combolock"
        5 : "Power Deadbolt 1"
        6 : "Power Deadbolt 2"
        7 : "Plunger"
        8 : "Small zap"
        9 : "Keycard Sound"
        21 : "Squeaky"
        22 : "Squeaky Pneumatic"
        23 : "Ratchet Groan"
        24 : "Clean Ratchet"
        25 : "Gas Clunk"
    ]
    distance(integer) : "Distance" : 90 : "Maximum degrees the wheel is allowed to rotate."
    returnspeed(integer) : "Auto-return speed" : 0 : "Degrees per second to auto-return when Toggle flag is unset."
    spawnflags(flags) =
    [
        1 : "Not Solid" : 1
        32 : "Toggle (Disable Auto Return)" : 1
        64 : "X Axis" : 0
        128 : "Y Axis" : 0
        1024 : "Use Activates" : 1
        2048 : "Starts locked" : 0
        8192 : "Jiggle when used while locked" : 0
    ]
    _minlight(string) : "Minimum Light Level" : ""
    startposition(float) : "Start Position" : 0 : "Initial position between 0.0 and 1.0."
    startdirection(choices) : "Start Direction" : -1 =
    [
        -1 : "Forward"
        1 : "Backward"
    ]
    solidbsp(choices) : "Solid BSP" : 0 = [ 0 : "No" 1 : "Yes" ]
    input Lock(void) : "Lock the button, preventing it from functioning."
    input Unlock(void) : "Unlock the button, allowing it to function."
    input SetPosition(string) : "Move to a position between 0 and 1."
    input SetPositionImmediately(string) : "Immediately teleport to a position between 0 and 1."
    output Position(integer) : "Fired whenever the button moves (0 to 1)."
    output OnPressed(integer) : "Fired when the button is first pressed."
    output OnUnpressed(integer) : "Fired when the button is first released."
    output OnFullyClosed(void) : "Fired when the button reaches position 1."
    output OnFullyOpen(void) : "Fired when the button reaches position 0."
    output OnReachedPosition(void) : "Fired whenever the button reaches a goal position."
]
@PointClass base(Parentname, Targetname) size(-8 -8 -8, 8 8 8) = material_modify_control : "Directly controls material variables on its parent brush model entity."
[
    materialName(string) : "Material to modify." : ""
    materialVar(string) : "Material variable to modify." : ""
    input SetMaterialVar(string) : "Modify a material variable to the argument value."
    input SetMaterialVarToCurrentTime(void) : "Sets the material variable to the current server time."
    input StartAnimSequence(string) : "Force a MaterialModifyAnimated proxy to play <Frame Start> <Frame End> <Frame Rate> <Loop>."
    input StartFloatLerp(string) : "Force a MaterialModifyAnimated proxy to lerp <Start Value> <End Value> <Transition Time> <Loop>."
]
"#;

#[cfg(test)]
mod tests {
    use crate::fgd::{FgdCatalog, MAX_ESSENTIAL_FIELDS};

    #[test]
    fn builtin_fallback_exposes_all_ten_secret_weapons_and_essential_cards() {
        let cat = FgdCatalog::builtin_fallback();
        let expected = [
            ("trigger_vphysics_motion", true),
            ("emp_filter_activator_chassisname", false),
            ("water_lod_control", false),
            ("logic_measure_movement", false),
            ("color_correction", false),
            ("func_water_analog", true),
            ("momentary_rot_button", true),
            ("material_modify_control", false),
            ("emp_team_sound_pointentity", false),
            ("emp_eng_map_model", false),
        ];

        for (cls, expect_solid) in expected {
            let entry = cat
                .get(cls)
                .unwrap_or_else(|| panic!("missing secret-weapon class `{cls}`"));
            assert_eq!(entry.is_solid, expect_solid, "solid mismatch on `{cls}`");
            let ess = cat.essential_fields(cls);
            assert!(
                !ess.is_empty() && ess.len() <= MAX_ESSENTIAL_FIELDS,
                "`{cls}` essential fields count {} out of 1..={MAX_ESSENTIAL_FIELDS}",
                ess.len()
            );
        }

        // Verify trigger_vphysics_motion omits commented-out SetLinearForceAngles input.
        let vphys = cat.get("trigger_vphysics_motion").unwrap();
        assert!(vphys.property("SetGravityScale").is_some());
        assert!(vphys.property("SetLinearForceAngles").is_some());
        assert!(vphys.property("ParticleTrailMaterial").is_some());
        assert!(vphys.input("SetGravityScale").is_some());
        assert!(vphys.input("SetLinearForce").is_some());
        assert!(
            vphys.input("SetLinearForceAngles").is_none(),
            "commented-out SetLinearForceAngles input must be omitted"
        );
        assert!(vphys.spawnflags.iter().any(|sf| sf.bit == 4096));

        // Verify authentic empires.fgd chassis filter choices including the `NF Aty Tank` typo.
        let chassis = cat.get("emp_filter_activator_chassisname").unwrap();
        assert!(chassis.property("Negated").is_some());
        let prop = chassis
            .property("filterchassisname")
            .expect("filterchassisname");
        let vals: Vec<&str> = prop.choices.iter().map(|c| c.value.as_str()).collect();
        for required in [
            "NF Aty Tank",
            "Imperial Arty Tank",
            "NF Jeep",
            "Imperial Jeep",
            "NF APC",
            "Imperial APC",
            "NF Light Tank",
            "Imperial AFV",
            "NF Med Tank",
            "Imperial Med Tank",
            "NF Heavy Tank",
            "Imperial Heavy Tank",
            "NF Commander",
            "Imperial Commander",
        ] {
            assert!(
                vals.contains(&required),
                "missing chassis choice `{required}`"
            );
        }

        // Verify key I/O ports on the remaining classes.
        let wlod = cat.get("water_lod_control").unwrap();
        assert!(wlod.input("SetCheapWaterStartDistance").is_some());
        assert!(wlod.input("SetCheapWaterEndDistance").is_some());

        let lmm = cat.get("logic_measure_movement").unwrap();
        assert!(lmm.input("SetMeasureTarget").is_some());
        assert!(lmm.input("SetTargetScale").is_some());

        let cc = cat.get("color_correction").unwrap();
        assert!(cc.property("filename").is_some());
        assert!(cc.input("Enable").is_some());
        assert!(cc.input("SetFadeInDuration").is_some());

        let water = cat.get("func_water_analog").unwrap();
        assert!(water.input("Open").is_some());
        assert!(water.input("SetPosition").is_some());

        let rot = cat.get("momentary_rot_button").unwrap();
        assert!(rot.input("SetPositionImmediately").is_some());
        assert!(rot.output("Position").is_some());

        let mmc = cat.get("material_modify_control").unwrap();
        assert!(mmc.input("SetMaterialVar").is_some());
        assert!(mmc.input("StartFloatLerp").is_some());

        let tsnd = cat.get("emp_team_sound_pointentity").unwrap();
        assert!(tsnd.property("sound").is_some());
        assert!(tsnd.input("PlaySound").is_some());

        let emod = cat.get("emp_eng_map_model").unwrap();
        assert!(emod.input("InputNFEnable").is_some());
        assert!(emod.output("OnSabotageStart").is_some());
        assert!(emod.output("OnNFBuilt").is_some());
    }
}
