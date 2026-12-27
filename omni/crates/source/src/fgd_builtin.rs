//! Built-in offline fallback FGD definitions for core Source base classes and brush entities.
//!
//! Companion point/world/Empires definitions live in `fgd_builtin_extra.rs`.
//! Used by `FgdCatalog::builtin_fallback()` when no local `empires.fgd` install is present.

pub(crate) const BUILTIN_FGD: &str = r#"
@BaseClass = Targetname
[
    targetname(target_source) : "Name" : ""
    input Kill(void) : "Removes this entity from the world."
    input KillHierarchy(void) : "Removes this entity and all its children from the world."
    input AddOutput(string) : "Adds an entity I/O connection to this entity."
    input FireUser1(void) : "Causes this entity's OnUser1 output to be fired."
    input FireUser2(void) : "Causes this entity's OnUser2 output to be fired."
    input FireUser3(void) : "Causes this entity's OnUser3 output to be fired."
    input FireUser4(void) : "Causes this entity's OnUser4 output to be fired."
    output OnUser1(void) : "Fired in response to FireUser1 input."
    output OnUser2(void) : "Fired in response to FireUser2 input."
    output OnUser3(void) : "Fired in response to FireUser3 input."
    output OnUser4(void) : "Fired in response to FireUser4 input."
]
@BaseClass = Parentname
[
    parentname(target_destination) : "Parent" : ""
    input SetParent(string) : "Changes the entity's parent in the movement hierarchy."
    input SetParentAttachment(string) : "Attach to a specific attachment point on its parent."
    input SetParentAttachmentMaintainOffset(string) : "Attach to parent attachment maintaining offset."
    input ClearParent(void) : "Removes this entity from the movement hierarchy."
]
@BaseClass = EnableDisable
[
    StartDisabled(choices) : "Start Disabled" : 0 = [ 0 : "No" 1 : "Yes" ]
    input Enable(void) : "Enable this entity."
    input Disable(void) : "Disable this entity."
]
@BaseClass = RenderFields
[
    rendermode(choices) : "Render Mode" : 0 = [ 0 : "Normal" 1 : "Color" 2 : "Texture" 3 : "Glow" 4 : "Solid" 5 : "Additive" 9 : "World Space Glow" ]
    renderamt(integer) : "FX Amount (1 - 255)" : 255
    rendercolor(color255) : "FX Color (R G B)" : "255 255 255"
    input Alpha(integer) : "Set the entity's alpha (0 - 255)."
    input Color(color255) : "Set the entity's color (R G B)."
]
@BaseClass base(Targetname, Parentname, EnableDisable) = Trigger
[
    filtername(filterclass) : "Filter Name" : ""
    spawnflags(flags) =
    [
        1 : "Clients" : 1
        2 : "NPCs" : 0
        4 : "Pushables" : 0
        8 : "Physics Objects" : 0
        32 : "Only clients in vehicles" : 0
        64 : "Everything" : 0
        512 : "Only clients not in vehicles" : 0
        4096 : "Disallow Bots" : 0
        8192 : "Only Northern Faction" : 0
        16384 : "Only Brenodi Empire" : 0
    ]
    input Toggle(void) : "Toggles this trigger between enabled and disabled states."
    input DisableAndEndTouch(void) : "Disables this trigger and calls EndTouch on touching entities."
    output OnStartTouch(void) : "Fired when an entity starts touching this trigger."
    output OnStartTouchAll(void) : "Fired when the first entity starts touching this trigger."
    output OnEndTouch(void) : "Fired when an entity stops touching this trigger."
    output OnEndTouchAll(void) : "Fired when the last entity stops touching this trigger."
]
@BaseClass = worldbase
[
    message(string) : "Map Description / Title" : ""
    skyname(string) : "SkyBox Texture Name" : "sky_day01_01"
    chaptertitle(string) : "Chapter Title Message" : ""
    startdark(choices) : "Level Fade In" : 0 = [ 0 : "No" 1 : "Yes" ]
    gametitle(choices) : "Display Game Title" : 0 : "Game Title that appears onscreen when this level starts." = [ 0 : "No" 1 : "Yes" ]
    detailmaterial(string) : "Detail material file" : "detail/detailsprites"
    detailvbsp(string) : "Detail.vbsp file" : "detail.vbsp"
    maxpropscreenwidth(float) : "Start Fade Pixels" : -1
    minpropscreenwidth(float) : "End Fade Pixels" : 0
    coldworld(choices) : "World is cold" : 0 = [ 0 : "No" 1 : "Yes" ]
]
@SolidClass base(Targetname, worldbase) = worldspawn : "The world entity."
[
]
@SolidClass color(0 180 0) = func_detail : "Detail brush (excluded from VVIS)"
[
]
@SolidClass base(Targetname, Parentname, EnableDisable, RenderFields) = func_brush : "Toggleable solid brush entity"
[
    origin(origin) : "Origin" : ""
    _minlight(string) : "Minimum Light Level" : ""
    Solidity(choices) : "Solidity" : 0 = [ 0 : "Toggle" 1 : "Never Solid" 2 : "Always Solid" ]
    excludednpc(string) : "Excluded NPC Class" : ""
    invert_exclusion(choices) : "Invert NPC Exclusion" : 0 = [ 0 : "No" 1 : "Yes" ]
    InputFilter(choices) : "Input Filter" : 0 = [ 0 : "Allow all inputs" 8 : "Ignore Touch/Untouch" 16 : "Ignore Use" 32 : "Ignore All" ]
    solidbsp(choices) : "Solid BSP" : 0 = [ 0 : "No" 1 : "Yes" ]
    vrad_brush_cast_shadows(choices) : "Cast Lightmap Shadows" : 0 = [ 0 : "No" 1 : "Yes" ]
    spawnflags(flags) = [ 2 : "Ignore player +USE" : 1 ]
    input Alpha(integer) : "Sets the brush's alpha value."
    input SetExcluded(string) : "Change the NPC class excluded from collisions."
    input SetInvert(integer) : "Set the state of inversion for NPC class exclusion (0 or 1)."
]
@SolidClass base(Targetname) color(0 255 255) = func_areaportal : "Area portal VIS occlusion brush"
[
    target(target_destination) : "Name of Linked Door" : ""
    StartOpen(choices) : "Initial State" : 1 = [ 0 : "Closed" 1 : "Open" ]
    PortalVersion(integer) : "Portal Version" : 1
    input Open(void) : "Open the portal."
    input Close(void) : "Close the portal."
]
@SolidClass base(Targetname, Parentname, RenderFields) = func_door : "Brush door entity"
[
    movedir(angle) : "Move Direction" : "0 90 0"
    speed(float) : "Speed" : "100"
    wait(float) : "Delay before close" : "4"
    lip(integer) : "Lip" : "0"
    spawnflags(flags) =
    [
        1 : "Starts Open" : 0
        256 : "Use Opens" : 1
    ]
    input Open(void) : "Open the door, if it is not fully open."
    input Close(void) : "Close the door, if it is not fully closed."
    input Toggle(void) : "Toggle the door between open and closed."
    input Lock(void) : "Lock the door."
    input Unlock(void) : "Unlock the door."
    input SetSpeed(float) : "Set the door speed."
    output OnClose(void) : "Fired when the door starts closing."
    output OnOpen(void) : "Fired when the door starts opening."
    output OnFullyOpen(void) : "Fired when the door reaches the fully open position."
    output OnFullyClosed(void) : "Fired when the door reaches the fully closed position."
    output OnBlockedClosing(void) : "Fired when the door is blocked while closing."
    output OnBlockedOpening(void) : "Fired when the door is blocked while opening."
    output OnUnblockedClosing(void) : "Fired when the door is unblocked while closing."
    output OnUnblockedOpening(void) : "Fired when the door is unblocked while opening."
    output OnLockedUse(void) : "Fired when the player uses the door, but it is locked."
]
@SolidClass base(Targetname, Parentname, RenderFields) origin(origin) axis(axis) = func_door_rotating : "Rotating brush door entity"
[
    origin(origin) : "Origin (X Y Z)" : ""
    axis(axis) : "Hinge Axis" : ""
    distance(float) : "Distance (deg)" : "90"
    speed(float) : "Speed" : "100"
    wait(float) : "Delay before close" : "4"
    spawnflags(flags) =
    [
        1 : "Starts Open" : 0
        256 : "Use Opens" : 1
    ]
    input Open(void) : "Open the door, if it is not fully open."
    input Close(void) : "Close the door, if it is not fully closed."
    input Toggle(void) : "Toggle the door between open and closed."
]
@SolidClass base(Trigger) = trigger_once : "Single-shot trigger volume"
[
    output OnTrigger(void) : "Fired whenever the trigger is activated."
]
@SolidClass base(Trigger) = trigger_multiple : "Repeatable trigger volume"
[
    wait(integer) : "Delay Before Reset" : 1
    input TouchTest(void) : "Tests if the trigger is being touched."
    output OnTrigger(void) : "Fired whenever the trigger is activated."
    output OnTouching(void) : "Fired when TouchTest is true."
    output OnNotTouching(void) : "Fired when TouchTest is false."
]
@SolidClass base(Trigger) = trigger_hurt : "Volume that damages touching entities"
[
    master(string) : "Master (Obsolete)" : ""
    damage(integer) : "Damage" : 10
    damagecap(integer) : "Damage Cap" : 20
    damagetype(choices) : "Damage Type" : 0 =
    [
        0 : "GENERIC"
        1 : "CRUSH"
        2 : "BULLET"
        4 : "SLASH"
        8 : "BURN"
        16 : "FREEZE"
        32 : "FALL"
        64 : "BLAST"
        128 : "CLUB"
        256 : "SHOCK"
        512 : "SONIC"
        1024 : "ENERGYBEAM"
        16384 : "DROWN"
        65536 : "NERVEGAS"
        131072 : "POISON"
        262144 : "RADIATION"
        1048576 : "CHEMICAL"
    ]
    damagemodel(choices) : "Damage Model" : 0 = [ 0 : "Normal" 1 : "Doubling w/forgiveness" ]
    nodmgforce(choices) : "Zero Damage Force" : 0 = [ 0 : "No" 1 : "Yes" ]
]
@SolidClass base(Trigger) = trigger_portal : "Teleport and reorient portal trigger"
[
    angles(angle) : "Angles" : "0 0 0"
    RemotePortal(target_destination) : "Remote Portal" : ""
]
@SolidClass base(Targetname, Parentname) = emp_comm_restrict : "Restricts commanders from building inside this brush"
[
]
@SolidClass base(Targetname, Parentname) = emp_eng_restrict : "Restricts engineers from building inside this brush"
[
    restrictNF(choices) : "Prevent NF Engineer Building" : 1 = [ 0 : "No Restriction" 1 : "Walls" 2 : "Everything" ]
    restrictImp(choices) : "Prevent Brenodi Engineer Building" : 1 = [ 0 : "No Restriction" 1 : "Walls" 2 : "Everything" ]
    turretRestrict(choices) : "Prevent turret building" : 3 = [ 0 : "Allow level 1, 2 and 3 turrets" 1 : "Allow level 1 and 2 turrets" 2 : "Allow level 1 turrets" 3 : "Restrict turrets" ]
]
@SolidClass base(Targetname, Parentname) = emp_infantry_restrict : "Restricts infantry access by class and faction"
[
    allowScout(choices) : "Allow scouts?" : 1 = [ 0 : "No" 1 : "Yes" ]
    allowRifleman(choices) : "Allow riflemen?" : 1 = [ 0 : "No" 1 : "Yes" ]
    allowGrenadier(choices) : "Allow grenadiers?" : 1 = [ 0 : "No" 1 : "Yes" ]
    allowEngineer(choices) : "Allow engineers?" : 1 = [ 0 : "No" 1 : "Yes" ]
    allowNF(choices) : "Allow NF?" : 1 = [ 0 : "No" 1 : "Yes" ]
    allowBE(choices) : "Allow BE?" : 1 = [ 0 : "No" 1 : "Yes" ]
]
@SolidClass base(Targetname, Parentname) = emp_mine_restrict : "Restricts grenadiers from dropping mines"
[
]
@SolidClass base(Targetname, Parentname) = emp_eng_map_brush : "Buildable engineer defensive brush structure"
[
    pointNumber(integer) : "Number of the parent Capture Point" : 0
    fademindist(float) : "Start Fade Dist" : -1
    fademaxdist(float) : "End Fade Dist" : 0
    initialOwner(choices) : "Initial Owner" : 0 = [ 0 : "No Owner (Disabled)" 1 : "No Owner (Enabled)" 2 : "Northern Faction" 3 : "Brenodi Empire" ]
    changeOwner(choices) : "Changes Ownership" : 0 = [ 0 : "No" 1 : "Yes" ]
    raiseOnBuild(choices) : "Raise Object On Build" : 0 = [ 0 : "No" 1 : "Yes" ]
    STFU(choices) : "Solid On Spawn" : 0 = [ 0 : "No" 1 : "Yes" ]
    visibleToEnemy(choices) : "Visible To Enemy When Not Solid" : 0 = [ 0 : "No" 1 : "Yes" ]
    timeToRespawn(float) : "Time To Respawn" : 120
    Health(integer) : "Structure Initial Health" : 25
    MaximumHealth(integer) : "Structure Max Health" : 100
    repairMultiplier(integer) : "Repair multiplier" : 1
    damageMultiplier(integer) : "Damage multiplier" : 1
    GrenadierOnly(choices) : "Only Grenadier Can Harm" : 0 = [ 0 : "No" 1 : "Yes" ]
    SolidOnRespawn(choices) : "Solid On Respawn" : 0 = [ 0 : "No" 1 : "Yes" ]
    input InputDisable(void) : "Disable and destroy the structure until enabled again."
    input InputNeutralEnable(void) : "Enable with neutral ownership (unbuilt blueprint only when STFU=0; if STFU=1 it spawns solid)."
    input InputNFEnable(void) : "Enable with NF ownership (unbuilt blueprint only when STFU=0; if STFU=1 it spawns solid)."
    input InputImpEnable(void) : "Enable with Brenodi Empire ownership (unbuilt blueprint only when STFU=0; if STFU=1 it spawns solid)."
    input InputNFOwnership(void) : "Switch ownership to Northern Faction."
    input InputImpOwnership(void) : "Switch ownership to Brenodi Empire."
    output OnNFBuilt(void) : "Output for Northern Faction fully building the object."
    output OnImpBuilt(void) : "Output for Brenodi Empire fully building the object."
    output OnKill(void) : "Output for object being killed."
    output OnSabotageStart(void) : "Fired when this object has become sabotaged."
    output OnSabotageEnd(void) : "Fired when this object comes out of sabotage by being repaired."
]
@SolidClass base(Targetname, Parentname) = emp_vehicle_repair_brush : "Repairs and re-arms vehicles inside this brush"
[
    Enabled(choices) : "Enable this brush" : 1 = [ 0 : "Disabled" 1 : "Enabled" ]
    BEEnabled(choices) : "Enable BE Vehicles" : 1 = [ 0 : "Disabled for BE" 1 : "Enabled for BE" ]
    NFEnabled(choices) : "Enable NF Vehicles" : 1 = [ 0 : "Disabled for NF" 1 : "Enabled for NF" ]
    AmountToRepair(integer) : "Repair interval in seconds" : 1
    AmmoToGive(integer) : "Ammo restock interval" : 1
    ThinkTime(float) : "Think interval" : 0
    input Enable(void) : "Enable this brush"
    input Disable(void) : "Disable this brush"
    input BEEnable(void) : "Enable BE vehicles here"
    input BEDisable(void) : "Disable BE vehicles here"
    input NFEnable(void) : "Enable NF vehicles here"
    input NFDisable(void) : "Disable NF vehicles here"
    output OnVehicleCustomized(ehandle) : "Fired when player has finished customizing"
]
@SolidClass base(Targetname, Parentname) = emp_vehicle_spawn_brush : "Allows building vehicles inside this brush"
[
    Enabled(choices) : "Enable this brush" : 1 = [ 0 : "Disabled" 1 : "Enabled" ]
    BEEnabled(choices) : "Enable BE Vehicles" : 1 = [ 0 : "Disabled for BE" 1 : "Enabled for BE" ]
    NFEnabled(choices) : "Enable NF Vehicles" : 1 = [ 0 : "Disabled for NF" 1 : "Enabled for NF" ]
    input Enable(void) : "Enable this brush"
    input Disable(void) : "Disable this brush"
    input BEEnable(void) : "Enable BE infantry to build vehicles here"
    input BEDisable(void) : "Disable BE infantry to build vehicles here"
    input NFEnable(void) : "Enable NF infantry to build vehicles here"
    input NFDisable(void) : "Disable NF infantry to build vehicles here"
    output OnVehicleCustomized(ehandle) : "Fired when player has finished customizing"
]
@SolidClass base(Targetname) = func_nav_blocker : "Blocks nav areas touching this brush AABB"
[
    teamToBlock(choices) : "Team(s) to block" : -1 = [ -1 : "Everyone" 2 : "NF" 3 : "IMP" ]
    affectsFlow(choices) : "Affects Flow?" : 0 = [ 0 : "No" 1 : "Yes" ]
]
@SolidClass base(Targetname) = func_nav_avoid : "Increases bot pathfinding cost inside this brush"
[
    tags(string) : "Tags" : ""
    team(choices) : "Team" : -2 = [ -2 : "Everyone" 2 : "NF" 3 : "IMP" ]
    start_disabled(choices) : "Start Disabled" : 0 = [ 0 : "No" 1 : "Yes" ]
]
@SolidClass base(Targetname) = func_nav_prefer : "Decreases bot pathfinding cost inside this brush"
[
    tags(string) : "Tags" : ""
    team(choices) : "Team" : -2 = [ -2 : "Everyone" 2 : "NF" 3 : "IMP" ]
    start_disabled(choices) : "Start Disabled" : 0 = [ 0 : "No" 1 : "Yes" ]
]
"#;

#[cfg(test)]
mod tests {
    use crate::fgd::{FgdCatalog, MAX_ESSENTIAL_FIELDS};

    #[test]
    fn builtin_fallback_includes_all_empires_brush_entities_within_essential_cap() {
        let cat = FgdCatalog::builtin_fallback();
        let brush_classes = [
            "worldspawn",
            "func_detail",
            "func_brush",
            "func_areaportal",
            "func_door",
            "trigger_once",
            "trigger_multiple",
            "trigger_hurt",
            "trigger_portal",
            "emp_cap_point",
            "emp_comm_restrict",
            "emp_eng_restrict",
            "emp_infantry_restrict",
            "emp_mine_restrict",
            "emp_eng_map_brush",
            "emp_vehicle_repair_brush",
            "emp_vehicle_spawn_brush",
            "func_nav_blocker",
            "func_nav_avoid",
            "func_nav_prefer",
        ];
        for cls in brush_classes {
            let entry = cat
                .get(cls)
                .unwrap_or_else(|| panic!("missing built-in brush entity `{cls}`"));
            assert!(entry.is_solid, "`{cls}` must be @SolidClass");
            let ess = cat.essential_fields(cls);
            assert!(
                ess.len() <= MAX_ESSENTIAL_FIELDS,
                "`{cls}` essential fields {} exceed {MAX_ESSENTIAL_FIELDS}",
                ess.len()
            );
        }

        // Verify authentic Empires 2.39 key names match empires.fgd.
        let eng_restrict = cat.get("emp_eng_restrict").unwrap();
        for key in ["restrictNF", "restrictImp", "turretRestrict"] {
            assert!(eng_restrict.property(key).is_some(), "missing `{key}`");
        }
        let inf_restrict = cat.get("emp_infantry_restrict").unwrap();
        for key in [
            "allowScout",
            "allowRifleman",
            "allowGrenadier",
            "allowEngineer",
            "allowNF",
            "allowBE",
        ] {
            assert!(inf_restrict.property(key).is_some(), "missing `{key}`");
        }
        let eng_brush = cat.get("emp_eng_map_brush").unwrap();
        for key in [
            "pointNumber",
            "initialOwner",
            "changeOwner",
            "raiseOnBuild",
            "STFU",
            "Health",
            "MaximumHealth",
            "timeToRespawn",
        ] {
            assert!(eng_brush.property(key).is_some(), "missing `{key}`");
        }
        let repair = cat.get("emp_vehicle_repair_brush").unwrap();
        for key in [
            "Enabled",
            "BEEnabled",
            "NFEnabled",
            "AmountToRepair",
            "AmmoToGive",
        ] {
            assert!(repair.property(key).is_some(), "missing `{key}`");
        }
        let vspawn = cat.get("emp_vehicle_spawn_brush").unwrap();
        for key in ["Enabled", "BEEnabled", "NFEnabled"] {
            assert!(vspawn.property(key).is_some(), "missing `{key}`");
        }
        assert!(cat.get("trigger_multiple").unwrap().spawnflags.len() >= 8);
    }
}
