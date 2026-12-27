//! Built-in offline fallback FGD definitions for lights, sprites, logic, and Empires point/cap entities.
//!
//! Companion to `fgd_builtin.rs`, combined by `FgdCatalog::builtin_fallback()`.

pub(crate) const BUILTIN_FGD_EXTRA: &str = r#"
@BaseClass = Light
[
    _light(color255) : "Brightness" : "255 255 255 200"
    _quadratic_attn(integer) : "Quadratic Attenuation" : 1
    _linear_attn(integer) : "Linear Attenuation" : 0
    _fifty_percent_distance(float) : "50 percent falloff distance" : "0"
    _zero_percent_distance(float) : "0 percent falloff distance" : "0"
    _light_radius(float) : "Soft Shadow Radius (VRAD++)" : "0"
    input TurnOn(void) : "Turn the light on."
    input TurnOff(void) : "Turn the light off."
    input Toggle(void) : "Toggle the light's current state."
    input SetPattern(string) : "Set a custom pattern of light brightness for this light."
    input FadeToPattern(string) : "Fade from the old pattern to the new pattern."
]
@PointClass base(Light, Targetname) color(255 255 0) size(-8 -8 -8, 8 8 8) sphere(_fifty_percent_distance) sphere(_zero_percent_distance) = light : "Omnidirectional point light"
[
]
@PointClass base(Targetname, Parentname) size(-4 -4 -4, 4 4 4) sphere(distance) lightcone() = light_dynamic : "Dynamic light source"
[
    angles(angle) : "Angles" : "0 0 0"
    target(target_destination) : "Entity to point at" : ""
    _light(color255) : "Light color" : "255 255 255 200"
    brightness(integer) : "Light brightness" : 0
    _inner_cone(integer) : "Inner (bright) angle" : 30
    _cone(integer) : "Outer (fading) angle" : 45
    pitch(integer) : "Pitch" : -90
    distance(float) : "Maximum distance" : 120
    spotlight_radius(float) : "Spotlight end radius" : 80
    style(choices) : "Appearance" : 0 = [ 0 : "Normal" 1 : "Flicker A" 2 : "Slow, strong pulse" 10 : "Fluorescent flicker" ]
    spawnflags(flags) =
    [
        1 : "Do not light world (better perf)" : 0
        2 : "Do not light models" : 0
        4 : "Add Displacement Alpha" : 0
        8 : "Subtract Displacement Alpha" : 0
    ]
    input Color(color255) : "Set the light's render color (R G B)."
    input brightness(integer) : "Set the light brightness."
    input distance(float) : "Set the maximum light distance."
    input _inner_cone(integer) : "Set the inner (bright) angle."
    input _cone(integer) : "Set the outer (fading) angle."
    input spotlight_radius(float) : "Set the radius of the spotlight at the end point."
    input style(integer) : "Change the lightstyle."
    input TurnOn(void) : "Turn the light on."
    input TurnOff(void) : "Turn the light off."
    input Toggle(void) : "Toggle the light on/off."
]
@PointClass base(Light, Targetname) lightcone() sphere(_fifty_percent_distance) sphere(_zero_percent_distance) = light_spot : "Focused directional spotlight"
[
    angles(angle) : "Angles" : "0 0 0"
    target(target_destination) : "Entity to point at" : ""
    _inner_cone(integer) : "Inner (bright) angle" : 30
    _cone(integer) : "Outer (fading) angle" : 45
    _exponent(integer) : "Focus" : 1
    _distance(integer) : "Maximum distance" : 0
    pitch(angle_negative_pitch) : "Pitch" : -90
    spawnflags(Flags) = [ 1 : "Initially dark" : 0 ]
]
@PointClass base(Light, Targetname) lightcone() sphere(_fifty_percent_distance) sphere(_zero_percent_distance) = light_projected : "Baked texture-projecting spotlight (VRAD++, 0 FPS cost)"
[
    angles(angle) : "Angles" : "0 0 0"
    target(target_destination) : "Entity to point at" : ""
    texturename(string) : "Projected Texture (VTF)" : "effects/flashlight001"
    _inner_cone(integer) : "Inner (bright) angle" : 30
    _cone(integer) : "Outer (fading) angle" : 45
    _exponent(integer) : "Focus" : 1
    _distance(integer) : "Maximum distance" : 0
    pitch(angle_negative_pitch) : "Pitch" : -90
    spawnflags(flags) = [ 1 : "Initially dark" : 0 ]
]
@PointClass base(Targetname) color(255 255 128) = light_directional : "Extra baked directional light without falloff (VRAD++, 0 FPS cost)"
[
    angles(angle) : "Angles" : "0 315 0"
    pitch(integer) : "Pitch" : -45
    _light(color255) : "Brightness" : "255 245 225 200"
    _lightHDR(color255) : "Brightness HDR" : "-1 -1 -1 1"
    _lightscaleHDR(float) : "Brightness Scale HDR" : "0.7"
    SunSpreadAngle(float) : "Spread Angle" : 5
]
@PointClass base(Targetname, Parentname, RenderFields) color(20 140 20) size(-2 -2 -2, 2 2 2) = env_sprite : "World-space sprite glow"
[
    framerate(string) : "Framerate" : "10.0"
    model(sprite) : "Sprite Name" : "sprites/glow01.spr"
    scale(string) : "Scale" : ""
    GlowProxySize(float) : "Size of Glow Proxy Geometry" : "2.0"
    HDRColorScale(float) : "HDR color scale" : "1.0"
    spawnflags(flags) = [ 1 : "Start on" : 0 2 : "Play Once" : 0 ]
    input ColorRedValue(float) : "Sets the red color channel's value (0 - 255)."
    input ColorGreenValue(float) : "Sets the green color channel's value (0 - 255)."
    input ColorBlueValue(float) : "Sets the blue color channel's value (0 - 255)."
    input SetScale(float) : "Set the sprite's scale (0 - 8.0)."
    input HideSprite(void) : "Hide the sprite."
    input ShowSprite(void) : "Show the sprite."
    input ToggleSprite(void) : "Toggle the sprite between hidden and shown."
]
@PointClass base(Targetname, EnableDisable) = logic_relay : "Message relay entity"
[
    spawnflags(flags) = [ 1 : "Only trigger once" : 0 2 : "Allow fast retrigger" : 0 ]
    input Trigger(void) : "Trigger the relay, causing its OnTrigger output to fire."
    input Toggle(void) : "Toggle the relay between enabled and disabled."
    input CancelPending(void) : "Cancel any pending events fired by this relay."
    output OnSpawn(void) : "Fired when the relay is spawned."
    output OnTrigger(void) : "Fired when the relay is triggered."
]
@PointClass = logic_auto : "Fires outputs on map spawn"
[
    globalstate(string) : "Global State to Read" : ""
    spawnflags(flags) = [ 1 : "Remove on fire" : 1 ]
    output OnMapSpawn(void) : "Fired when the map is loaded for any reason."
    output OnNewGame(void) : "Fired when the map is loaded to start a new game."
    output OnLoadGame(void) : "Fired when the map is loaded from a saved game."
    output OnMapTransition(void) : "Fired when the map is loaded due to a level transition."
    output OnBackgroundMap(void) : "Fired when the map is loaded as a background map."
    output OnMultiNewMap(void) : "Fired in multiplayer when a new map is loaded."
    output OnMultiNewRound(void) : "Fired in multiplayer when a new round is started."
]
@PointClass base(Targetname, EnableDisable) = math_counter : "Stores and manipulates a numeric value"
[
    startvalue(integer) : "Initial Value" : 0
    min(integer) : "Minimum Legal Value" : 0
    max(integer) : "Maximum Legal Value" : 0
    input Add(integer) : "Add an amount to the counter."
    input Divide(integer) : "Divide the counter by an amount."
    input Multiply(integer) : "Multiply the counter by an amount."
    input SetValue(integer) : "Set the counter to a new value and fire OutValue."
    input SetValueNoFire(integer) : "Set the counter to a new value without firing outputs."
    input Subtract(integer) : "Subtract an amount from the counter."
    input SetHitMax(integer) : "Set the upper bound of the counter."
    input SetHitMin(integer) : "Set the lower bound of the counter."
    input GetValue(void) : "Fire OnGetValue with the current counter value."
    output OutValue(integer) : "Fired when the counter value changes."
    output OnHitMin(void) : "Fired when the counter meets or goes below min."
    output OnHitMax(void) : "Fired when the counter meets or exceeds max."
    output OnGetValue(integer) : "Fired in response to the GetValue input."
]
@PointClass base(Targetname) = logic_compare : "Compares an input value to another value."
[
    InitialValue(integer) : "Initial value" : : "Initial value for the input value."
    CompareValue(integer) : "Compare value" : : "The value to compare against."
    input SetValue(float) : "Set the value that will be compared against the compare value."
    input SetValueCompare(float) : "Set the value that will be compared against the compare value and performs the comparison."
    input SetCompareValue(float) : "Set the compare value."
    input Compare(void) : "Force a compare of the input value with the compare value."
    output OnLessThan(float) : "Fired when the input value is less than the compare value."
    output OnEqualTo(float) : "Fired when the input value is equal to the compare value."
    output OnNotEqualTo(float) : "Fired when the input value is different from the compare value."
    output OnGreaterThan(float) : "Fired when the input value is greater than the compare value."
]
@PointClass base(Targetname) = logic_case : "Compares an input to up to 16 preset values."
[
    Case01(string) : "Case 01"
    Case02(string) : "Case 02"
    Case03(string) : "Case 03"
    Case04(string) : "Case 04"
    Case05(string) : "Case 05"
    Case06(string) : "Case 06"
    Case07(string) : "Case 07"
    Case08(string) : "Case 08"
    Case09(string) : "Case 09"
    Case10(string) : "Case 10"
    Case11(string) : "Case 11"
    Case12(string) : "Case 12"
    Case13(string) : "Case 13"
    Case14(string) : "Case 14"
    Case15(string) : "Case 15"
    Case16(string) : "Case 16"
    input InValue(string) : "Compares the Input value to the case values, and fires the appropriate output, if any."
    input PickRandom(void) : "Fires a random OnCase output with at least one connection."
    input PickRandomShuffle(void) : "Fires a random OnCase output with at least one connection, without repeats until exhausted."
    output OnCase01(void) : "Fired when the input value equals the Case01 value."
    output OnCase02(void) : "Fired when the input value equals the Case02 value."
    output OnCase03(void) : "Fired when the input value equals the Case03 value."
    output OnCase04(void) : "Fired when the input value equals the Case04 value."
    output OnCase05(void) : "Fired when the input value equals the Case05 value."
    output OnCase06(void) : "Fired when the input value equals the Case06 value."
    output OnCase07(void) : "Fired when the input value equals the Case07 value."
    output OnCase08(void) : "Fired when the input value equals the Case08 value."
    output OnCase09(void) : "Fired when the input value equals the Case09 value."
    output OnCase10(void) : "Fired when the input value equals the Case10 value."
    output OnCase11(void) : "Fired when the input value equals the Case11 value."
    output OnCase12(void) : "Fired when the input value equals the Case12 value."
    output OnCase13(void) : "Fired when the input value equals the Case13 value."
    output OnCase14(void) : "Fired when the input value equals the Case14 value."
    output OnCase15(void) : "Fired when the input value equals the Case15 value."
    output OnCase16(void) : "Fired when the input value equals the Case16 value."
    output OnDefault(void) : "Fired when the input value does not equal any of the Case values."
]
@BaseClass base(Targetname, EnableDisable) = EmpListener
[
    TeamNum(choices) : "Team To Listen To" : 0 : "Optionally set this entity to only listen for counts from a certain team." =
    [
        0 : "Both"
        2 : "Northern Faction only"
        3 : "Brenodi Empire only"
    ]
    input Enable(void) : "Enable updates via the OutValue output."
    input Disable(void) : "Disable updates via the OutValue output."
    input Toggle(void) : "Toggle updates via the OutValue output."
    input GetValue(void) : "Causes the listener to fire its OnGetValue output with the current count."
    output OutValue(integer) : "Fired when the count changes."
    output OnGetValue(integer) : "Fired in response to the GetValue input."
]
@PointClass base(EmpListener) = emp_logic_playercount_listener : "Listens for changes in the player count, and fires outputs accordingly."
[
    AliveOnly(choices) : "Subgroup" : 0 : "Of the team(s) selected, which players should we count?" =
    [
        0 : "All Players"
        1 : "Alive Players Only"
    ]
]
@PointClass base(EmpListener) = emp_logic_resource_listener : "Listens for changes in the resource totals, and fires outputs accordingly."
[
]
@PointClass base(EmpListener) = emp_logic_ticket_listener : "Listens for changes in the ticket totals, and fires outputs accordingly."
[
]
@PointClass base(Targetname, EnableDisable) = emp_logic_research_listener : "Listens for research events, and fires outputs accordingly."
[
    TeamNum(choices) : "Team To Listen To" : 0 : "Optionally set this entity to only listen to events from a certain team." =
    [
        0 : "Both"
        2 : "Northern Faction only"
        3 : "Brenodi Empire only"
    ]
    ResearchName(string) : "Research Name" : "All" : "The name of a research item to listen for, or 'All' to listen for events for any research item."
    ListenForCompleted(choices) : "Listen For Research Completed" : 1 = [ 0 : "No" 1 : "Yes" ]
    ListenForCancelled(choices) : "Listen For Research Cancelled" : 0 = [ 0 : "No" 1 : "Yes" ]
    ListenForBegun(choices) : "Listen For Research Begun" : 0 = [ 0 : "No" 1 : "Yes" ]
    ListenForPaused(choices) : "Listen For Research Paused" : 0 = [ 0 : "No" 1 : "Yes" ]
    ListenForResumed(choices) : "Listen For Research Resumed" : 0 = [ 0 : "No" 1 : "Yes" ]
    ListenForStarved(choices) : "Listen For Research Starved" : 0 = [ 0 : "No" 1 : "Yes" ]
    ListenForReverted(choices) : "Listen For Research Reverted" : 0 = [ 0 : "No" 1 : "Yes" ]
    input Enable(void) : "Enable updates via the OnResearchEvent output."
    input Disable(void) : "Disable updates via the OnResearchEvent output."
    input Toggle(void) : "Toggle updates via the OnResearchEvent output."
    output OnResearchEvent(void) : "Fired when the research event occurs."
]
@PointClass base(Targetname, EnableDisable) = emp_logic_resource_drain : "Drains resources from a team when enabled."
[
    TeamNum(choices) : "Team To Drain From" : 2 : "Which team should this entity drain resources from?" =
    [
        2 : "Northern Faction"
        3 : "Brenodi Empire"
    ]
    DrainAmount(float) : "Drain Amount" : 1 : "Number of resources per second this entity should drain while enabled."
    DrainPriority(integer) : "Drain Priority" : 1 : "The priority of this drain. Drains with a lower priority are starved before drains with a higher priority."
    ResourceLimit(integer) : "Resource Limit" : -1 : "If greater than zero, the maximum number of resources that this drain is allowed to take."
    input Enable(void) : "Begin draining resources."
    input Disable(void) : "Stop draining resources."
    input Toggle(void) : "Toggle whether resources are being drained."
    input GetIsStarved(void) : "Causes the drain to fire OnGetValueStarved if it is starved, and OnGetValueHealthy otherwise."
    input GetTotalCollected(void) : "Causes the drain to fire its OnGetValueTotal output with the total amount of resources that this drain has taken."
    input ResetTotalCollected(void) : "Causes the drain to reset back to 0 resources collected."
    output OnStartStarve(void) : "Fired when this drain starts being starved."
    output OnEndStarve(void) : "Fired when this drain stops being starved."
    output OnGetValueStarved(void) : "Fired in response to the GetIsStarved input when this drain is starved."
    output OnGetValueHealthy(void) : "Fired in response to the GetIsStarved input when this drain is not starved."
    output OnGetValueTotal(float) : "Fired in response to the GetTotalCollected input."
    output OnReachLimit(void) : "Fired when this drain reaches its resource limit and shuts itself off."
]
@PointClass color(255 255 128) = light_environment : "Directional sunlight"
[
    angles(angle) : "Sun Angles" : "0 315 0"
    pitch(integer) : "Pitch" : -45
    _light(color255) : "Brightness" : "255 245 225 450"
    _ambient(color255) : "Ambient" : "140 165 200 180"
    _lightHDR(color255) : "BrightnessHDR" : "-1 -1 -1 1"
    _lightscaleHDR(float) : "BrightnessScaleHDR" : "1"
    _ambientHDR(color255) : "AmbientHDR" : "-1 -1 -1 1"
    _AmbientScaleHDR(float) : "AmbientScaleHDR" : "1"
    SunSpreadAngle(float) : "SunSpreadAngle" : 0
]
@PointClass base(Targetname) = env_fog_controller : "Global atmospheric fog controller"
[
    angles(angle) : "Fog Direction Angles" : "0 0 0"
    fogenable(choices) : "Fog Enable" : 1 = [ 0 : "No" 1 : "Yes" ]
    fogblend(choices) : "Fog Blend" : 0 = [ 0 : "No" 1 : "Yes" ]
    use_angles(choices) : "Use Angles for Fog Dir" : 0 = [ 0 : "No" 1 : "Yes" ]
    fogstart(float) : "Fog Start" : "4096"
    fogend(float) : "Fog End" : "24576"
    fogmaxdensity(float) : "Fog Max Density [0..1]" : "1"
    foglerptime(float) : "Interpolate time" : "0"
    fogdir(string) : "Primary Fog Direction" : "1 0 0"
    farz(float) : "Far Z Clip Plane" : "65536"
    fogcolor(color255) : "Primary Fog Color" : "180 198 220"
    fogcolor2(color255) : "Secondary Fog Color" : "255 255 255"
    zoomfogscale(float) : "Zoom Fog Scale" : "1"
    HDRColorScale(float) : "HDR Color Scale" : "1.0"
    spawnflags(flags) = [ 1 : "Master" : 1 ]
]
@PointClass = emp_info_params : "Empires Parameters."
[
    AllowedTeams(choices) : "Allowed Teams" : 0 = [ 0 : "Both Teams" 2 : "Northern Faction Only" 3 : "Brenodi Empire Only" ]
    Skin(choices) : "Map Theme" : 0 = [ 0 : "Default" 1 : "Woodland" 2 : "Snow" 3 : "Desert" 4 : "Urban" 5 : "Custom" 6 : "Custom 2" ]
    AutoResearch(choices) : "Research Starts Complete" : 0 = [ 0 : "No" 1 : "Yes" ]
    NFRes(integer) : "Northern Faction Starting Resources (in-game; exported /5 for Empires default 5x multiplier)" : 400
    ImpRes(integer) : "Brenodi Empire Starting Resources (in-game; exported /5 for Empires default 5x multiplier)" : 400
    NFReinf(integer) : "Northern Faction Reinforcements" : 100
    ImpReinf(integer) : "Brenodi Empire Reinforcements" : 100
    eng_restrict_NF(choices) : "Prevent NF Engineer Building" : 0 = [ 0 : "No Restriction" 1 : "Walls" 2 : "Everything" ]
    eng_restrict_Imp(choices) : "Prevent Brenodi Engineer Building" : 0 = [ 0 : "No Restriction" 1 : "Walls" 2 : "Everything" ]
    turretRestrict(choices) : "Prevent turret building" : 0 = [ 0 : "Allow level 1, 2 and 3 turrets" 1 : "Allow level 1 and 2 turrets" 2 : "Allow level 1 turrets" 3 : "Restrict turrets" ]
]
@PointClass base(Targetname) = emp_info_map_overview : "Player join/spectator overview camera."
[
    angles(angle) : "Angles" : "90 0 0"
]
@PointClass base(Targetname) = emp_imp_commander : "Brenodi Empire Command Vehicle"
[
    angles(angle) : "Angles" : "0 0 0"
]
@PointClass base(Targetname) = emp_nf_commander : "Northern Faction Command Vehicle"
[
    angles(angle) : "Angles" : "0 180 0"
]
@PointClass base(Targetname) = emp_info_player_imp : "Brenodi Empire Spawn"
[
    angles(angle) : "Angles" : "0 0 0"
    spawnEnabled(choices) : "Enabled?" : 0 = [ 0 : "No" 1 : "Yes" ]
    pointNumber(integer) : "Number of the parent Capture Point" : 0
]
@PointClass base(Targetname) = emp_info_player_nf : "Northern Faction Spawn"
[
    angles(angle) : "Angles" : "0 180 0"
    spawnEnabled(choices) : "Enabled?" : 0 = [ 0 : "No" 1 : "Yes" ]
    pointNumber(integer) : "Number of the parent Capture Point" : 0
]
@BaseClass base(Targetname, Parentname) = EmpBuilding
[
    angles(angle) : "Angles" : "0 0 0"
    startBuilt(choices) : "Fully Built?" : 1 = [ 0 : "No" 1 : "Yes" ]
    recycleGivesRefund(choices) : "Give Refund on Recycle?" : 1 = [ 0 : "No" 1 : "Yes" ]
    input SetHealth(integer) : "Sets the health of the building."
    input Destroy(void) : "Set the health of the building to 0."
    input RecycleStart(void) : "Begin the recycle process."
    input RecycleStartDuration(integer) : "Begin recycle with given duration in seconds."
    input RecycleCancel(void) : "Cancel the recycling process."
    input SabotageStart(void) : "Mark this building as sabotaged."
    input SabotageEnd(void) : "Mark this building as no longer sabotaged."
    output OnBuilt(void) : "Fired when this building is fully built."
    output OnNFBuilt(void) : "Fired when fully built by the Northern Faction."
    output OnImpBuilt(void) : "Fired when fully built by the Brenodi Empire."
    output OnKill(void) : "Fired when this building is destroyed."
    output OnSpotted(void) : "Fired when spotted by an enemy."
    output OnSpottedBinoculars(void) : "Fired when spotted by enemy binoculars."
    output OnSabotageStart(void) : "Fired when this building becomes sabotaged."
    output OnSabotageEnd(void) : "Fired when sabotage ends by repair."
    output OnRecycleStart(void) : "Fired when recycling starts."
    output OnRecycleCancel(void) : "Fired when recycling is canceled."
    output OnRecycleComplete(void) : "Fired when recycling completes."
]
@PointClass base(EmpBuilding) = emp_building_imp_barracks : "Brenodi Empire Barracks" [ ]
@PointClass base(EmpBuilding) = emp_building_nf_barracks : "Northern Faction Barracks" [ ]
@PointClass base(EmpBuilding) = emp_building_imp_vehiclefactory : "Brenodi Empire Vehicle Factory" [ ]
@PointClass base(EmpBuilding) = emp_building_nf_vehiclefactory : "Northern Faction Vehicle Factory" [ ]
@PointClass base(EmpBuilding) = emp_building_imp_refinery : "Brenodi Empire Refinery"
[
    target(target_destination) : "Resource Node" : ""
]
@PointClass base(EmpBuilding) = emp_building_nf_refinery : "Northern Faction Refinery"
[
    target(target_destination) : "Resource Node" : ""
]
@PointClass base(Targetname) = emp_resource_point : "Empires Resource Point"
[
    Enabled(choices) : "Enabled?" : 1 = [ 0 : "No" 1 : "Yes" ]
    ResourcesSecond(float) : "Resources per Second" : "1"
    input InputDisable(void) : "Input for disabling the resource point."
    input InputEnable(void) : "Input for enabling the resource point."
    output OnDisable(void) : "Fired when the resource point is disabled."
    output OnEnable(void) : "Fired when the resource point is enabled."
    output OnNFBuilt(void) : "Output for Northern Faction building a refinery on this point."
    output OnImpBuilt(void) : "Output for Brenodi Empire building a refinery on this point."
]
@PointClass base(Targetname) = emp_resource_point_prop : "Empires Resource Point Visual Prop"
[
    model(studio) : "Model" : "models/props_wasteland/rockgranite02b.mdl"
    Enabled(choices) : "Enabled?" : 1 = [ 0 : "No" 1 : "Yes" ]
    skin(integer) : "Skin" : 0
    input InputDisable(void) : "Input for hiding/disabling the resource prop."
    input InputEnable(void) : "Input for showing/enabling the resource prop."
]
@SolidClass base(Targetname, Parentname) = emp_cap_point : "Empires capture point."
[
    pointNumber(integer) : "Number of this Capture Point" : 0
    locationName(string) : "Location Name" : "Capture Point 1"
    teamOwner(choices) : "Owned By" : 0 = [ 0 : "Neutral" 1 : "Northern Faction" 2 : "Brenodi Empire" ]
    timeToCap(integer) : "Time To Capture" : 5
    timeToNeutral(integer) : "Time To Neutral" : 5
    playersRequiredNF(integer) : "Players Required (NF)" : 1
    playersRequiredImp(integer) : "Players Required (Imp)" : 1
    canNFCap(choices) : "NF Cappable" : 0 = [ 0 : "No" 1 : "Yes" ]
    canImpCap(choices) : "Imp Cappable" : 0 = [ 0 : "No" 1 : "Yes" ]
    linearMap(choices) : "Linear Capture" : 0 = [ 0 : "No" 1 : "Yes" ]
    output OnNFCap(void) : "Fired when the Northern Faction captures this point."
    output OnImpCap(void) : "Fired when the Brenodi Empire captures this point."
    output OnNeutral(void) : "Fired when the capture point turns neutral."
    input InputNFDisable(void) : "Disable NF from capturing/neutralizing this point."
    input InputNFEnable(void) : "Enable NF to capture/neutralize this point."
    input InputImpDisable(void) : "Disable BE from capturing/neutralizing this point."
    input InputImpEnable(void) : "Enable BE to capture/neutralize this point."
]
@PointClass base(Targetname) = emp_cap_model : "Empires capture point flag model."
[
    pointNumber(integer) : "Number of the parent Capture Point" : 0
    model(studio) : "Neutral Model" : "models/Common/props_system/flagpole01_neutral.mdl"
    model2(studio) : "Northern Faction Model" : ""
    model3(studio) : "Brenodi Empire Model" : ""
    VisibleOnMap(choices) : "Visible On Minimap" : 1 = [ 0 : "No" 1 : "Yes" ]
]
@PointClass base(Targetname) sphere(radius) = ambient_generic : "Universal ambient sound"
[
    message(sound) : "Sound Name" : ""
    radius(string) : "Max Audible Distance" : "1250"
    health(integer) : "Volume" : 10
    pitch(integer) : "Pitch" : 100
    spawnflags(flags) =
    [
        1 : "Play everywhere" : 0
        16 : "Start Silent" : 0
        32 : "Is NOT Looped" : 0
    ]
    input PlaySound(void) : "Start playing the sound."
    input StopSound(void) : "Stop playing the sound."
    input ToggleSound(void) : "Toggle the sound on/off."
    input Volume(integer) : "Set the sound volume (0 - 10)."
]
@PointClass base(Targetname, Parentname, EnableDisable) sphere(radius) = env_soundscape : "Controls ambient soundscape in an area"
[
    soundscape(string) : "Soundscape" : "Nothing"
    radius(integer) : "Radius" : 128
    input Enable(void) : "Enable the soundscape."
    input Disable(void) : "Disable the soundscape."
    input ToggleEnabled(void) : "Toggle the soundscape enabled state."
]
@PointClass color(0 0 255) sidelist(sides) = env_cubemap : "Environment cubemap sample point"
[
    sides(sidelist) : "Brush faces" : ""
    cubemapsize(choices) : "Cubemap Size" : 0 =
    [
        0 : "Default"
        1 : "1x1"
        2 : "2x2"
        3 : "4x4"
        4 : "8x8"
        5 : "16x16"
        6 : "32x32"
        7 : "64x64"
        8 : "128x128"
        9 : "256x256"
    ]
]
@PointClass base(Targetname, Parentname) = info_particle_system : "Particle system emitter"
[
    effect_name(string) : "Particle System Name" : ""
    start_active(choices) : "Start Active?" : 0 = [ 0 : "No" 1 : "Yes" ]
    angles(angle) : "Pitch Yaw Roll (Y Z X)" : "0 0 0"
    cpoint1(target_destination) : "Control Point 1" : ""
    input Start(void) : "Start emitting particles."
    input Stop(void) : "Stop emitting particles."
    input StopPlayEndCap(void) : "Stop emitting and play endcap effect."
]
@PointClass sphere(fademindist) sphere(fademaxdist) = prop_static : "Static world prop"
[
    model(studio) : "World Model" : ""
    angles(angle) : "Angles" : "0 0 0"
    skin(integer) : "Skin" : 0
    fademindist(float) : "Start Fade Dist" : "-1"
    fademaxdist(float) : "End Fade Dist" : "0"
]
@BaseClass = Angles
[
    angles(angle) : "Pitch Yaw Roll (Y Z X)" : "0 0 0"
]
@PointClass base(Targetname, Angles) = func_instance : "Inserts a reusable sub-VMF instance into the map"
[
    file(string) : "VMF Filename" : ""
    fixup_style(choices) : "Entity Name Fix Up" : 0 =
    [
        0 : "Prefix"
        1 : "Suffix"
        2 : "None"
    ]
    replace01(string) : "Replace 01" : ""
    replace02(string) : "Replace 02" : ""
    replace03(string) : "Replace 03" : ""
    replace04(string) : "Replace 04" : ""
    replace05(string) : "Replace 05" : ""
    replace06(string) : "Replace 06" : ""
    replace07(string) : "Replace 07" : ""
    replace08(string) : "Replace 08" : ""
    replace09(string) : "Replace 09" : ""
    replace10(string) : "Replace 10" : ""
    replace11(string) : "Replace 11" : ""
    replace12(string) : "Replace 12" : ""
    replace13(string) : "Replace 13" : ""
    replace14(string) : "Replace 14" : ""
    replace15(string) : "Replace 15" : ""
    replace16(string) : "Replace 16" : ""
]
"#;
