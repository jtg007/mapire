//! Built-in offline fallback FGD definitions for the remaining 29 Empires 2.39 `emp_*` classes
//! not defined in `fgd_builtin.rs` or `fgd_builtin_extra.rs` (Paket 6.1b).
//!
//! Together with `fgd_builtin.rs` (7 SolidClass) and `fgd_builtin_extra.rs` (20 PointClass +
//! 1 SolidClass), `FgdCatalog::builtin_fallback()` covers all 57 `emp_*` entity classes
//! (`48` PointClass + `9` SolidClass, including the two commented-out airfactories).

pub(crate) const BUILTIN_FGD_EMP55: &str = r#"
@BaseClass base(EmpBuilding) = EmpTurret
[
    level(choices) : "Level" : 1 : "Determines what level the turret is." =
    [
        1 : "Level 1"
        2 : "Level 2"
        3 : "Level 3"
    ]
]
@BaseClass base(EmpBuilding) = EmpRadar
[
    output OnVehicleSpotted(void) : "Fired once for each vehicle spotted by this radar."
    output OnVehicleFirstSpotted(void) : "Fired once for each newly spotted vehicle."
    output OnBuildingSpotted(void) : "Fired once for each building spotted by this radar."
    output OnBuildingFirstSpotted(void) : "Fired once for each newly spotted building."
]
@BaseClass base(EmpBuilding) = EmpCamera
[
    output OnPlayerSpotted(void) : "Fired once for each player spotted by this camera."
    output OnPlayerFirstSpotted(void) : "Fired once for each newly spotted player."
]
@BaseClass base(Targetname, Parentname, Angles) sphere(fademindist) sphere(fademaxdist) = EmpSupplyCrate
[
    fademindist(float) : "Start Fade Dist" : -1
    fademaxdist(float) : "End Fade Dist" : 0
    disableshadows(choices) : "Disable Shadows" : 0 = [ 0 : "No" 1 : "Yes" ]
    pointNumber(integer) : "Number of the parent Capture Point" : 0
    startDisabled(choices) : "Start Disabled?" : 0 = [ 0 : "No" 1 : "Yes" ]
    input InputDisable(void) : "Input for disabling the crate."
    input InputEnable(void) : "Input for enabling the crate."
]
@PointClass base(EmpBuilding) studio("models/Imperial/Buildings/AirFactory/imp_airfactory.mdl") = emp_building_imp_airfactory : "The air factory allows players to build aircraft." [ ]
@PointClass base(EmpBuilding) studio("models/NF/Buildings/AirFactory/nf_airfactory.mdl") = emp_building_nf_airfactory : "The air factory allows players to build aircraft." [ ]
@PointClass base(EmpBuilding) studio("models/Imperial/Buildings/Armory/imp_armory.mdl") = emp_building_imp_armory : "The armory supplies ammo and health to players." [ ]
@PointClass base(EmpBuilding) studio("models/NF/Buildings/Armory/nf_armory.mdl") = emp_building_nf_armory : "The armory supplies ammo and health to players." [ ]
@PointClass base(EmpRadar) studio("models/Imperial/Buildings/Radar/imp_radar.mdl") = emp_building_imp_radar : "The radar provides access to research and detects enemy vehicles." [ ]
@PointClass base(EmpRadar) studio("models/NF/Buildings/Radar/nf_radar.mdl") = emp_building_nf_radar : "The radar provides access to research and detects enemy vehicles." [ ]
@PointClass base(EmpBuilding) studio("models/Imperial/Buildings/RepairPad/imp_repairpad.mdl") = emp_building_imp_repairstation : "The repair station repairs vehicles." [ ]
@PointClass base(EmpBuilding) studio("models/NF/Buildings/RepairPad/nf_repairpad.mdl") = emp_building_nf_repairstation : "The repair station repairs vehicles." [ ]
@PointClass base(EmpRadar) studio("models/imperial/turrets/radar/imp_radar.mdl") = emp_building_imp_eng_radar : "The engineer's radar. Detects vehicles within the radius." [ ]
@PointClass base(EmpRadar) studio("models/nf/turrets/radar/nf_radar.mdl") = emp_building_nf_eng_radar : "The engineer's radar. Detects vehicles within the radius." [ ]
@PointClass base(EmpCamera) studio("models/imperial/turrets/camera/imp_camera.mdl") = emp_building_imp_eng_camera : "The engineer's camera. Detects players within the radius." [ ]
@PointClass base(EmpCamera) studio("models/nf/turrets/camera/nf_camera.mdl") = emp_building_nf_eng_camera : "The engineer's camera. Detects players within the radius." [ ]
@PointClass base(EmpTurret) studio("models/Imperial/turrets/mg_lvl1/imp_turret_mg_lvl1.mdl") = emp_building_imp_mgturret : "The MG turret fires on enemy infantry." [ ]
@PointClass base(EmpTurret) studio("models/NF/turrets/mg_lvl1/nf_turret_mg_lvl1.mdl") = emp_building_nf_mgturret : "The MG turret fires on enemy infantry." [ ]
@PointClass base(EmpTurret) studio("models/Imperial/turrets/ml_lvl1/imp_turret_ml_lvl1.mdl") = emp_building_imp_mlturret : "The ML turret fires on enemy buildings and vehicles." [ ]
@PointClass base(EmpTurret) studio("models/NF/turrets/ml_lvl1/nf_turret_ml_lvl1.mdl") = emp_building_nf_mlturret : "The ML turret fires on enemy buildings and vehicles." [ ]
@PointClass base(EmpSupplyCrate) = emp_nf_ammo_crate : "Northern Faction Ammo Crate."
[
    model(studio) : "Model" : "models/NF/Props/nf_crateammo.mdl"
]
@PointClass base(EmpSupplyCrate) = emp_nf_health_crate : "Northern Faction Health Crate."
[
    model(studio) : "Model" : "models/NF/Props/nf_cratehealth.mdl"
]
@PointClass base(EmpSupplyCrate) = emp_imp_ammo_crate : "Brenodi Empire Ammo Crate."
[
    model(studio) : "Model" : "models/Imperial/Props/imp_crateammo.mdl"
]
@PointClass base(EmpSupplyCrate) = emp_imp_health_crate : "Brenodi Empire Health Crate."
[
    model(studio) : "Model" : "models/Imperial/Props/imp_cratehealth.mdl"
]
@PointClass base(Targetname, Parentname, Angles) sphere(fademindist) sphere(fademaxdist) studioprop() = emp_eng_map_model : "Buildable engineer defensive model structure."
[
    model(studio) : "Model" : "models/Imperial/Buildings/Walls/imp_wall1.mdl"
    fademindist(float) : "Start Fade Dist" : -1
    fademaxdist(float) : "End Fade Dist" : 0
    skin(integer) : "Skin" : 0
    pointNumber(integer) : "Number of the parent Capture Point" : 0
    disableshadows(choices) : "Disable Shadows" : 0 = [ 0 : "No" 1 : "Yes" ]
    initialOwner(choices) : "Initial Owner" : 0 = [ 0 : "No Owner (Disabled)" 1 : "No Owner (Enabled)" 2 : "Northern Faction" 3 : "Brenodi Empire" ]
    changeOwner(choices) : "Changes Ownership" : 0 = [ 0 : "No" 1 : "Yes" ]
    raiseOnBuild(choices) : "Raise Object On Build" : 0 = [ 0 : "No" 1 : "Yes" ]
    solidOnSpawn(choices) : "Solid On Spawn" : 0 = [ 0 : "No" 1 : "Yes" ]
    visibleToEnemy(choices) : "Visible To Enemy When Not Solid" : 0 = [ 0 : "No" 1 : "Yes" ]
    timeToRespawn(float) : "Time To Respawn" : 120
    Health(integer) : "Structure's Initial Health" : 25
    MaximumHealth(integer) : "Structure's Max Health" : 100
    repairMultiplier(integer) : "Repair multiplier" : 1
    damageMultiplier(integer) : "Damage multiplier" : 1
    GrenadierOnly(choices) : "Only Grenadier Can Harm" : 0 = [ 0 : "No" 1 : "Yes" ]
    SolidOnRespawn(choices) : "Solid On Respawn" : 0 = [ 0 : "No" 1 : "Yes" ]
    input InputDisable(void) : "Disable and destroy the structure until enabled again."
    input InputNeutralEnable(void) : "Enable unbuilt with neutral ownership."
    input InputNFEnable(void) : "Enable unbuilt with NF ownership."
    input InputImpEnable(void) : "Enable unbuilt with Brenodi Empire ownership."
    input InputNFOwnership(void) : "Switch ownership to Northern Faction."
    input InputImpOwnership(void) : "Switch ownership to Brenodi Empire."
    output OnNFBuilt(void) : "Output for Northern Faction fully building the object."
    output OnImpBuilt(void) : "Output for Brenodi Empire fully building the object."
    output OnKill(void) : "Output for object being killed."
    output OnSabotageStart(void) : "Fired when this object has become sabotaged."
    output OnSabotageEnd(void) : "Fired when this object comes out of sabotage by being repaired."
]
@SolidClass base(Targetname, Parentname, Angles) = emp_env_embers : "Volume spawning fire embers."
[
    particletype(choices) : "Ember type" : 0 = [ 0 : "Normal" 1 : "Smooth Fade" 2 : "Pulled" ]
    density(integer) : "Density (particles per second)" : 50
    lifetime(integer) : "Particle Lifetime (seconds)" : 4
    speed(integer) : "Particle Speed (units per second)" : 32
    start_size(integer) : "Particle Size On Start" : 1
    end_size(integer) : "Particle Size On End" : 0
    rendercolor(color255) : "Ember Color (R G B)" : "255 255 255"
    spawnflags(flags) =
    [
        1 : "Start On" : 0
        2 : "Toggle" : 0
    ]
]
@PointClass base(Targetname, Parentname, Angles) = emp_vehicle_spawner : "Spawns Empires vehicles from an emp_vehicle_preset."
[
    enabled(choices) : "Start Enabled" : 1 = [ 0 : "No" 1 : "Yes" ]
    autorespawn(choices) : "Automatically Respawn?" : 0 = [ 0 : "No" 1 : "Yes" ]
    autorespawndelay(float) : "Automatic respawn delay" : 0
    CostsResources(choices) : "Costs resources?" : 1 = [ 0 : "No" 1 : "Yes" ]
    input InputEnable(void) : "Enables this entity."
    input InputDisable(void) : "Disables this entity."
    input SpawnVehicle(string) : "Spawn a vehicle from the specified emp_vehicle_preset."
]
@PointClass base(Targetname) sphere(soundradius) = emp_team_sound_pointentity : "Plays a sound only to a particular team."
[
    sound(sound) : "Sound" : ""
    team(choices) : "Team" : 2 = [ 1 : "Spectator" 2 : "Northern Faction" 3 : "Brenodi Empire" ]
    soundvolume(float) : "Volume" : 1
    soundduration(float) : "Duration" : 0
    soundradius(integer) : "Max Audible Distance" : 500
    radiotext(string) : "Radio Text" : ""
    spawnflags(flags) =
    [
        1 : "Play Everywhere" : 1
        16 : "Play Over Radio" : 1
    ]
    input PlaySound(void) : "Plays the specified sound."
]
@PointClass base(Targetname) = emp_teamtext_pointentity : "Displays a message to a particular team."
[
    text(string) : "Text" : ""
    team(choices) : "Team" : 2 = [ 2 : "Northern Faction" 3 : "Brenodi Empire" ]
    input DisplayMessage(void) : "Displays the specified message to the specified team."
]
@PointClass base(Targetname) = emp_tutorial_bot_spawner : "Spawns tutorial bots for a particular team."
[
    team(choices) : "Team" : 2 = [ 2 : "Northern Faction" 3 : "Brenodi Empire" ]
    class(choices) : "Class" : 1 = [ 0 : "Scout" 1 : "Rifleman" 2 : "Grenadier" 3 : "Engineer" ]
    weaponPrimary(string) : "Primary Weapon" : "PRIMARY_NF_RIFLE"
    weaponSecondary(string) : "Secondary Weapon" : "SIDEARM_NF_9MM"
    grenade(string) : "Grenade" : "GRENADE_NF_EXPLOSIVE"
    equipment(string) : "Equipment" : "EQUIP_NF_ARMOR"
    desiredBotCount(integer) : "Desired Bot Count" : 10
    respawnTime(float) : "Respawn Time" : 10
    spawnPoint(target_name_or_class) : "Spawn Point" : ""
    input SetEnabled(bool) : "Enables or disables bot spawning."
]
@PointClass base(Targetname) = emp_commander_auto_target : "Sets commander orders on target entities."
[
    targetEntityName(target_name_or_class) : "Target Entity Name" : ""
    input SetTargetEntity(void) : "Set the target to the activator entity."
    input SetTargetPosition(vector) : "Set the target to the given position."
    input SetPlayerTarget(integer) : "Set the activator's commander order."
    input SetTeamIMPTarget(integer) : "Set the commander order for Brenodi Empire."
    input SetTeamNFTarget(integer) : "Set the commander order for Northern Faction."
]
@PointClass base(Targetname) = emp_tutorial_entity : "Tutorial event relay entity."
[
    output OnBarracksBuild(void) : "BE Barracks was spawned."
    output OnRefineryBuild(void) : "BE Refinery was spawned."
    output OnRadarBuild(void) : "BE Radar was spawned."
    output OnBEResearchStarted(void) : "BE research started."
]
@PointClass base(Targetname) = emp_vehicle_preset : "Defines a spawnable Empires vehicle loadout."
[
    teamNumber(choices) : "Faction" : 2 = [ 2 : "Northern Faction" 3 : "Brenodi Empire" ]
    spawnPoint(choices) : "Spawn Point" : 0 = [ 0 : "False" 1 : "True" ]
    cost(integer) : "Cost" : 0
    chassisType(choices) : "Chassis" : 0 =
    [
        0 : "NF Jeep" 1 : "NF APC" 2 : "NF Light Tank" 3 : "NF Medium Tank"
        4 : "NF Artillery Tank" 5 : "NF Heavy Tank" 6 : "NF Fighter Aircraft" 7 : "NF Falcon Aircraft"
        8 : "BE Jeep" 9 : "BE APC" 10 : "BE AFV" 11 : "BE Medium Tank"
        12 : "BE Artillery Tank" 13 : "BE Heavy Tank" 14 : "BE Fighter Aircraft"
    ]
    engineType(choices) : "Engine" : 0 =
    [
        0 : "Jeep IMP Standard Engine" 1 : "Jeep NF Standard Engine" 2 : "Jeep Gas Turbine" 3 : "Jeep 3-Phase Electric"
        4 : "Jeep Fission Reactor" 5 : "Jeep Bio Diesel" 6 : "Jeep Advanced Coolant"
        7 : "APC Standard Engine" 8 : "APC Gas Turbine" 9 : "APC 3-Phase Electric" 10 : "APC Fission Reactor"
        11 : "APC Bio Diesel" 12 : "APC Advanced Coolant"
        13 : "LT/AFV Standard Engine" 14 : "LT/AFV Gas Turbine" 15 : "LT/AFV 3-Phase Electric" 16 : "LT/AFV Fission Reactor"
        17 : "LT/AFV Bio Diesel" 18 : "LT/AFV Advanced Coolant"
        19 : "Medium Tank Standard Engine" 20 : "Medium Tank Gas Turbine" 21 : "Medium Tank 3-Phase Electric" 22 : "Medium Tank Fission Reactor"
        23 : "Medium Tank Bio Diesel" 24 : "Medium Tank Advanced Coolant"
        25 : "Heavy Tank Standard Engine" 26 : "Heavy Tank Gas Turbine" 27 : "Heavy Tank 3-Phase Electric" 28 : "Heavy Tank Fission Reactor"
        29 : "Heavy Tank Bio Diesel" 30 : "Heavy Tank Advanced Coolant"
        31 : "Artillery Standard Engine" 32 : "Artillery Gas Turbine" 33 : "Artillery 3-Phase Electric" 34 : "Artillery Fission Reactor"
        35 : "Artillery Bio Diesel" 36 : "Artillery Advanced Coolant" 37 : "Aircraft Engine Standard"
    ]
    armorType(choices) : "Armor" : 0 =
    [
        0 : "Plain Armor" 1 : "Composite" 2 : "Reactive" 3 : "Reflective"
        4 : "Regenerative" 5 : "Absorbant" 6 : "Commander Armor (Use on commander ONLY)" 7 : "Aircraft Plain Armor"
    ]
    armorFront(choices) : "Front Armor Plates" : 0 = [ 0 : "0" 1 : "1" 2 : "2" 3 : "3" 4 : "4" 5 : "5" 6 : "6" ]
    armorRear(choices) : "Rear Armor Plates" : 0 = [ 0 : "0" 1 : "1" 2 : "2" 3 : "3" 4 : "4" 5 : "5" 6 : "6" ]
    armorLeft(choices) : "Left Armor Plates" : 0 = [ 0 : "0" 1 : "1" 2 : "2" 3 : "3" 4 : "4" 5 : "5" 6 : "6" ]
    armorRight(choices) : "Right Armor Plates" : 0 = [ 0 : "0" 1 : "1" 2 : "2" 3 : "3" 4 : "4" 5 : "5" 6 : "6" ]
    weaponType1(choices) : "Weapon 1: Type" : -1 = [
        -1 : "No Weapon" 0 : "Standard Machine Gun" 1 : "Biological Machine Gun" 2 : ".50 Cal Machine Gun" 3 : ".50 Cal Heavy Machine Gun"
        4 : "Depleted Uranium Machine Gun" 5 : "Depleted Uranium Heavy Machine Gun (disabled)" 6 : "Chain Gun" 7 : "Medium Chain Gun"
        8 : "Plasma Machine Gun (disabled)" 9 : "Plasma Heavy Machine Gun" 10 : "High-Explosive Machine Gun" 11 : "High-Explosive Heavy Machine Gun (disabled)"
        12 : "Standard Cannon" 13 : "Ranged Cannon" 14 : "Heavy-duty Ranged Cannon (disabled)" 15 : "High-Explosive Cannon"
        16 : "Thermobaric Cannon (disabled)" 17 : "Plasma Cannon Prototype (disabled)" 18 : "Plasma Cannon" 19 : "Experimental Railgun (disabled)"
        20 : "Railgun" 21 : "Biological Cannon (2 slot) (disabled)" 22 : "Biological Cannon" 23 : "Small Artillery Cannon"
        24 : "Medium Artillery Cannon" 25 : "High-Explosive Artillery Cannon" 26 : "Ranged Artillery Cannon" 27 : "Standard Missile Launcher"
        28 : "Upgraded Missile Launcher" 29 : "Heavy-duty Missile Launcher (disabled)" 30 : "Biological Missile Launcher" 31 : "Virulent Missile Launcher (disabled)"
        32 : "Nuclear Missile Launcher" 33 : "Salvo Missile Launcher" 34 : "Advanced Salvo Missile Launcher (disabled)" 35 : "Guided Missile Launcher"
        36 : "TOW Guided Missile Launcher (disabled)" 37 : "Homing Missile Launcher (2 slot) (disabled)" 38 : "Homing Missile Launcher" 39 : "Salvo Homing Missile Launcher (disabled)"
        40 : "Grenade Launcher" 41 : "High-Explosive Grenade Launcher" 42 : "Biological Grenade Launcher"
    ]
    weaponMode1(choices) : "Weapon 1: Mode" : 0 = [ 0 : "Primary" 1 : "Secondary" ]
    weaponGroup1(integer) : "Weapon 1: Groups" : 0
    weaponType2(choices) : "Weapon 2: Type" : -1 = [
        -1 : "No Weapon" 0 : "Standard Machine Gun" 1 : "Biological Machine Gun" 2 : ".50 Cal Machine Gun" 3 : ".50 Cal Heavy Machine Gun"
        4 : "Depleted Uranium Machine Gun" 5 : "Depleted Uranium Heavy Machine Gun (disabled)" 6 : "Chain Gun" 7 : "Medium Chain Gun"
        8 : "Plasma Machine Gun (disabled)" 9 : "Plasma Heavy Machine Gun" 10 : "High-Explosive Machine Gun" 11 : "High-Explosive Heavy Machine Gun (disabled)"
        12 : "Standard Cannon" 13 : "Ranged Cannon" 14 : "Heavy-duty Ranged Cannon (disabled)" 15 : "High-Explosive Cannon"
        16 : "Thermobaric Cannon (disabled)" 17 : "Plasma Cannon Prototype (disabled)" 18 : "Plasma Cannon" 19 : "Experimental Railgun (disabled)"
        20 : "Railgun" 21 : "Biological Cannon (2 slot) (disabled)" 22 : "Biological Cannon" 23 : "Small Artillery Cannon"
        24 : "Medium Artillery Cannon" 25 : "High-Explosive Artillery Cannon" 26 : "Ranged Artillery Cannon" 27 : "Standard Missile Launcher"
        28 : "Upgraded Missile Launcher" 29 : "Heavy-duty Missile Launcher (disabled)" 30 : "Biological Missile Launcher" 31 : "Virulent Missile Launcher (disabled)"
        32 : "Nuclear Missile Launcher" 33 : "Salvo Missile Launcher" 34 : "Advanced Salvo Missile Launcher (disabled)" 35 : "Guided Missile Launcher"
        36 : "TOW Guided Missile Launcher (disabled)" 37 : "Homing Missile Launcher (2 slot) (disabled)" 38 : "Homing Missile Launcher" 39 : "Salvo Homing Missile Launcher (disabled)"
        40 : "Grenade Launcher" 41 : "High-Explosive Grenade Launcher" 42 : "Biological Grenade Launcher"
    ]
    weaponMode2(choices) : "Weapon 2: Mode" : 0 = [ 0 : "Primary" 1 : "Secondary" ]
    weaponGroup2(integer) : "Weapon 2: Groups" : 0
    weaponType3(choices) : "Weapon 3: Type" : -1 = [
        -1 : "No Weapon" 0 : "Standard Machine Gun" 1 : "Biological Machine Gun" 2 : ".50 Cal Machine Gun" 3 : ".50 Cal Heavy Machine Gun"
        4 : "Depleted Uranium Machine Gun" 5 : "Depleted Uranium Heavy Machine Gun (disabled)" 6 : "Chain Gun" 7 : "Medium Chain Gun"
        8 : "Plasma Machine Gun (disabled)" 9 : "Plasma Heavy Machine Gun" 10 : "High-Explosive Machine Gun" 11 : "High-Explosive Heavy Machine Gun (disabled)"
        12 : "Standard Cannon" 13 : "Ranged Cannon" 14 : "Heavy-duty Ranged Cannon (disabled)" 15 : "High-Explosive Cannon"
        16 : "Thermobaric Cannon (disabled)" 17 : "Plasma Cannon Prototype (disabled)" 18 : "Plasma Cannon" 19 : "Experimental Railgun (disabled)"
        20 : "Railgun" 21 : "Biological Cannon (2 slot) (disabled)" 22 : "Biological Cannon" 23 : "Small Artillery Cannon"
        24 : "Medium Artillery Cannon" 25 : "High-Explosive Artillery Cannon" 26 : "Ranged Artillery Cannon" 27 : "Standard Missile Launcher"
        28 : "Upgraded Missile Launcher" 29 : "Heavy-duty Missile Launcher (disabled)" 30 : "Biological Missile Launcher" 31 : "Virulent Missile Launcher (disabled)"
        32 : "Nuclear Missile Launcher" 33 : "Salvo Missile Launcher" 34 : "Advanced Salvo Missile Launcher (disabled)" 35 : "Guided Missile Launcher"
        36 : "TOW Guided Missile Launcher (disabled)" 37 : "Homing Missile Launcher (2 slot) (disabled)" 38 : "Homing Missile Launcher" 39 : "Salvo Homing Missile Launcher (disabled)"
        40 : "Grenade Launcher" 41 : "High-Explosive Grenade Launcher" 42 : "Biological Grenade Launcher"
    ]
    weaponMode3(choices) : "Weapon 3: Mode" : 0 = [ 0 : "Primary" 1 : "Secondary" ]
    weaponGroup3(integer) : "Weapon 3: Groups" : 0
    weaponType4(choices) : "Weapon 4: Type" : -1 = [
        -1 : "No Weapon" 0 : "Standard Machine Gun" 1 : "Biological Machine Gun" 2 : ".50 Cal Machine Gun" 3 : ".50 Cal Heavy Machine Gun"
        4 : "Depleted Uranium Machine Gun" 5 : "Depleted Uranium Heavy Machine Gun (disabled)" 6 : "Chain Gun" 7 : "Medium Chain Gun"
        8 : "Plasma Machine Gun (disabled)" 9 : "Plasma Heavy Machine Gun" 10 : "High-Explosive Machine Gun" 11 : "High-Explosive Heavy Machine Gun (disabled)"
        12 : "Standard Cannon" 13 : "Ranged Cannon" 14 : "Heavy-duty Ranged Cannon (disabled)" 15 : "High-Explosive Cannon"
        16 : "Thermobaric Cannon (disabled)" 17 : "Plasma Cannon Prototype (disabled)" 18 : "Plasma Cannon" 19 : "Experimental Railgun (disabled)"
        20 : "Railgun" 21 : "Biological Cannon (2 slot) (disabled)" 22 : "Biological Cannon" 23 : "Small Artillery Cannon"
        24 : "Medium Artillery Cannon" 25 : "High-Explosive Artillery Cannon" 26 : "Ranged Artillery Cannon" 27 : "Standard Missile Launcher"
        28 : "Upgraded Missile Launcher" 29 : "Heavy-duty Missile Launcher (disabled)" 30 : "Biological Missile Launcher" 31 : "Virulent Missile Launcher (disabled)"
        32 : "Nuclear Missile Launcher" 33 : "Salvo Missile Launcher" 34 : "Advanced Salvo Missile Launcher (disabled)" 35 : "Guided Missile Launcher"
        36 : "TOW Guided Missile Launcher (disabled)" 37 : "Homing Missile Launcher (2 slot) (disabled)" 38 : "Homing Missile Launcher" 39 : "Salvo Homing Missile Launcher (disabled)"
        40 : "Grenade Launcher" 41 : "High-Explosive Grenade Launcher" 42 : "Biological Grenade Launcher"
    ]
    weaponMode4(choices) : "Weapon 4: Mode" : 0 = [ 0 : "Primary" 1 : "Secondary" ]
    weaponGroup4(integer) : "Weapon 4: Groups" : 0
    weaponType5(choices) : "Weapon 5: Type" : -1 = [
        -1 : "No Weapon" 0 : "Standard Machine Gun" 1 : "Biological Machine Gun" 2 : ".50 Cal Machine Gun" 3 : ".50 Cal Heavy Machine Gun"
        4 : "Depleted Uranium Machine Gun" 5 : "Depleted Uranium Heavy Machine Gun (disabled)" 6 : "Chain Gun" 7 : "Medium Chain Gun"
        8 : "Plasma Machine Gun (disabled)" 9 : "Plasma Heavy Machine Gun" 10 : "High-Explosive Machine Gun" 11 : "High-Explosive Heavy Machine Gun (disabled)"
        12 : "Standard Cannon" 13 : "Ranged Cannon" 14 : "Heavy-duty Ranged Cannon (disabled)" 15 : "High-Explosive Cannon"
        16 : "Thermobaric Cannon (disabled)" 17 : "Plasma Cannon Prototype (disabled)" 18 : "Plasma Cannon" 19 : "Experimental Railgun (disabled)"
        20 : "Railgun" 21 : "Biological Cannon (2 slot) (disabled)" 22 : "Biological Cannon" 23 : "Small Artillery Cannon"
        24 : "Medium Artillery Cannon" 25 : "High-Explosive Artillery Cannon" 26 : "Ranged Artillery Cannon" 27 : "Standard Missile Launcher"
        28 : "Upgraded Missile Launcher" 29 : "Heavy-duty Missile Launcher (disabled)" 30 : "Biological Missile Launcher" 31 : "Virulent Missile Launcher (disabled)"
        32 : "Nuclear Missile Launcher" 33 : "Salvo Missile Launcher" 34 : "Advanced Salvo Missile Launcher (disabled)" 35 : "Guided Missile Launcher"
        36 : "TOW Guided Missile Launcher (disabled)" 37 : "Homing Missile Launcher (2 slot) (disabled)" 38 : "Homing Missile Launcher" 39 : "Salvo Homing Missile Launcher (disabled)"
        40 : "Grenade Launcher" 41 : "High-Explosive Grenade Launcher" 42 : "Biological Grenade Launcher"
    ]
    weaponMode5(choices) : "Weapon 5: Mode" : 0 = [ 0 : "Primary" 1 : "Secondary" ]
    weaponGroup5(integer) : "Weapon 5: Groups" : 0
    weaponType6(choices) : "Weapon 6: Type" : -1 = [
        -1 : "No Weapon" 0 : "Standard Machine Gun" 1 : "Biological Machine Gun" 2 : ".50 Cal Machine Gun" 3 : ".50 Cal Heavy Machine Gun"
        4 : "Depleted Uranium Machine Gun" 5 : "Depleted Uranium Heavy Machine Gun (disabled)" 6 : "Chain Gun" 7 : "Medium Chain Gun"
        8 : "Plasma Machine Gun (disabled)" 9 : "Plasma Heavy Machine Gun" 10 : "High-Explosive Machine Gun" 11 : "High-Explosive Heavy Machine Gun (disabled)"
        12 : "Standard Cannon" 13 : "Ranged Cannon" 14 : "Heavy-duty Ranged Cannon (disabled)" 15 : "High-Explosive Cannon"
        16 : "Thermobaric Cannon (disabled)" 17 : "Plasma Cannon Prototype (disabled)" 18 : "Plasma Cannon" 19 : "Experimental Railgun (disabled)"
        20 : "Railgun" 21 : "Biological Cannon (2 slot) (disabled)" 22 : "Biological Cannon" 23 : "Small Artillery Cannon"
        24 : "Medium Artillery Cannon" 25 : "High-Explosive Artillery Cannon" 26 : "Ranged Artillery Cannon" 27 : "Standard Missile Launcher"
        28 : "Upgraded Missile Launcher" 29 : "Heavy-duty Missile Launcher (disabled)" 30 : "Biological Missile Launcher" 31 : "Virulent Missile Launcher (disabled)"
        32 : "Nuclear Missile Launcher" 33 : "Salvo Missile Launcher" 34 : "Advanced Salvo Missile Launcher (disabled)" 35 : "Guided Missile Launcher"
        36 : "TOW Guided Missile Launcher (disabled)" 37 : "Homing Missile Launcher (2 slot) (disabled)" 38 : "Homing Missile Launcher" 39 : "Salvo Homing Missile Launcher (disabled)"
        40 : "Grenade Launcher" 41 : "High-Explosive Grenade Launcher" 42 : "Biological Grenade Launcher"
    ]
    weaponMode6(choices) : "Weapon 6: Mode" : 0 = [ 0 : "Primary" 1 : "Secondary" ]
    weaponGroup6(integer) : "Weapon 6: Groups" : 0
    weaponType7(choices) : "Weapon 7: Type" : -1 = [
        -1 : "No Weapon" 0 : "Standard Machine Gun" 1 : "Biological Machine Gun" 2 : ".50 Cal Machine Gun" 3 : ".50 Cal Heavy Machine Gun"
        4 : "Depleted Uranium Machine Gun" 5 : "Depleted Uranium Heavy Machine Gun (disabled)" 6 : "Chain Gun" 7 : "Medium Chain Gun"
        8 : "Plasma Machine Gun (disabled)" 9 : "Plasma Heavy Machine Gun" 10 : "High-Explosive Machine Gun" 11 : "High-Explosive Heavy Machine Gun (disabled)"
        12 : "Standard Cannon" 13 : "Ranged Cannon" 14 : "Heavy-duty Ranged Cannon (disabled)" 15 : "High-Explosive Cannon"
        16 : "Thermobaric Cannon (disabled)" 17 : "Plasma Cannon Prototype (disabled)" 18 : "Plasma Cannon" 19 : "Experimental Railgun (disabled)"
        20 : "Railgun" 21 : "Biological Cannon (2 slot) (disabled)" 22 : "Biological Cannon" 23 : "Small Artillery Cannon"
        24 : "Medium Artillery Cannon" 25 : "High-Explosive Artillery Cannon" 26 : "Ranged Artillery Cannon" 27 : "Standard Missile Launcher"
        28 : "Upgraded Missile Launcher" 29 : "Heavy-duty Missile Launcher (disabled)" 30 : "Biological Missile Launcher" 31 : "Virulent Missile Launcher (disabled)"
        32 : "Nuclear Missile Launcher" 33 : "Salvo Missile Launcher" 34 : "Advanced Salvo Missile Launcher (disabled)" 35 : "Guided Missile Launcher"
        36 : "TOW Guided Missile Launcher (disabled)" 37 : "Homing Missile Launcher (2 slot) (disabled)" 38 : "Homing Missile Launcher" 39 : "Salvo Homing Missile Launcher (disabled)"
        40 : "Grenade Launcher" 41 : "High-Explosive Grenade Launcher" 42 : "Biological Grenade Launcher"
    ]
    weaponMode7(choices) : "Weapon 7: Mode" : 0 = [ 0 : "Primary" 1 : "Secondary" ]
    weaponGroup7(integer) : "Weapon 7: Groups" : 0
    weaponType8(choices) : "Weapon 8: Type" : -1 = [
        -1 : "No Weapon" 0 : "Standard Machine Gun" 1 : "Biological Machine Gun" 2 : ".50 Cal Machine Gun" 3 : ".50 Cal Heavy Machine Gun"
        4 : "Depleted Uranium Machine Gun" 5 : "Depleted Uranium Heavy Machine Gun (disabled)" 6 : "Chain Gun" 7 : "Medium Chain Gun"
        8 : "Plasma Machine Gun (disabled)" 9 : "Plasma Heavy Machine Gun" 10 : "High-Explosive Machine Gun" 11 : "High-Explosive Heavy Machine Gun (disabled)"
        12 : "Standard Cannon" 13 : "Ranged Cannon" 14 : "Heavy-duty Ranged Cannon (disabled)" 15 : "High-Explosive Cannon"
        16 : "Thermobaric Cannon (disabled)" 17 : "Plasma Cannon Prototype (disabled)" 18 : "Plasma Cannon" 19 : "Experimental Railgun (disabled)"
        20 : "Railgun" 21 : "Biological Cannon (2 slot) (disabled)" 22 : "Biological Cannon" 23 : "Small Artillery Cannon"
        24 : "Medium Artillery Cannon" 25 : "High-Explosive Artillery Cannon" 26 : "Ranged Artillery Cannon" 27 : "Standard Missile Launcher"
        28 : "Upgraded Missile Launcher" 29 : "Heavy-duty Missile Launcher (disabled)" 30 : "Biological Missile Launcher" 31 : "Virulent Missile Launcher (disabled)"
        32 : "Nuclear Missile Launcher" 33 : "Salvo Missile Launcher" 34 : "Advanced Salvo Missile Launcher (disabled)" 35 : "Guided Missile Launcher"
        36 : "TOW Guided Missile Launcher (disabled)" 37 : "Homing Missile Launcher (2 slot) (disabled)" 38 : "Homing Missile Launcher" 39 : "Salvo Homing Missile Launcher (disabled)"
        40 : "Grenade Launcher" 41 : "High-Explosive Grenade Launcher" 42 : "Biological Grenade Launcher"
    ]
    weaponMode8(choices) : "Weapon 8: Mode" : 0 = [ 0 : "Primary" 1 : "Secondary" ]
    weaponGroup8(integer) : "Weapon 8: Groups" : 0
]
// Paket 6.2: extend func_nav_blocker with Empires 2.39 NavBlocker I/O inputs.
@ExtendClass = func_nav_blocker
[
    input BlockNav(string) : "Starts blocking nav areas."
    input UnblockNav(void) : "Stops blocking nav areas."
]
"#;
