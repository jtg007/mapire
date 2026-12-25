"""Verified Source 2013 & Empires 2.39 FGD SolidClass metadata definitions (Etappe 3C.1).

Separated from ``core/brush_entities.py`` so both modules stay strictly below 1,000 lines.
Pure Python only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from typing import Any


def builtin_solid_entity_specs() -> tuple[Any, ...]:
    """Verified Source 2013 + Empires 2.39 FGD SolidClass metadata for offline & FGD-merged use."""
    from .scene.entity_catalog import (
        EntityClassMetadata,
        EntityKvChoice,
        EntityKvSpec,
        EntitySpawnflagBit,
    )

    def _c(*pairs: tuple[str, str]) -> tuple[EntityKvChoice, ...]:
        return tuple(EntityKvChoice(v, lbl) for v, lbl in pairs)

    def _bool_c() -> tuple[EntityKvChoice, ...]:
        return _c(("0", "No"), ("1", "Yes"))

    trig_flags = (
        EntitySpawnflagBit(1, "Clients", True),
        EntitySpawnflagBit(2, "NPCs", False),
        EntitySpawnflagBit(4, "Pushables", False),
        EntitySpawnflagBit(8, "Physics Objects", False),
        EntitySpawnflagBit(32, "Only clients in vehicles", False),
        EntitySpawnflagBit(64, "Everything (not physics debris)", False),
        EntitySpawnflagBit(512, "Only clients not in vehicles", False),
    )
    door_flags = (
        EntitySpawnflagBit(1, "Starts Open", False),
        EntitySpawnflagBit(4, "Non-solid to Player", False),
        EntitySpawnflagBit(8, "Passable", False),
        EntitySpawnflagBit(32, "Toggle", False),
        EntitySpawnflagBit(256, "Use Opens", True),
        EntitySpawnflagBit(1024, "Touch Opens", False),
        EntitySpawnflagBit(2048, "Starts Locked", False),
    )
    team_kv = EntityKvSpec(
        "team", "choices", "Restricted Team", "0",
        choices=_c(("0", "Both Teams"), ("2", "Northern Faction (NF)"), ("3", "Brenodi Empire (BE)")),
    )
    tname_kv = EntityKvSpec("targetname", "target_source", "Name", "", "Entity targetname for I/O.")
    start_dis_kv = EntityKvSpec("StartDisabled", "choices", "Start Disabled", "0", choices=_bool_c())
    return (
        EntityClassMetadata(
            classname="func_detail", role="brush_entity", is_solid=True,
            description="Non-VIS-splitting architectural detail brush geometry (keeps VVIS fast).",
            keyvalues=(),
        ),
        EntityClassMetadata(
            classname="func_brush", role="brush_entity", is_solid=True,
            description="Dynamic brush entity that can be enabled/disabled or set Never Solid.",
            keyvalues=(
                tname_kv, start_dis_kv,
                EntityKvSpec(
                    "Solidity", "choices", "Solidity", "0",
                    "Collision state (1 = Never Solid for decorative/passable brushes).",
                    choices=_c(("0", "Toggle"), ("1", "Never Solid"), ("2", "Always Solid")),
                ),
                EntityKvSpec("disableshadows", "choices", "Disable Shadows", "0", choices=_bool_c()),
                EntityKvSpec("rendercolor", "color255", "FX Color (R G B)", "255 255 255"),
                EntityKvSpec("renderamt", "integer", "FX Amount (0-255)", "255"),
            ),
        ),
        EntityClassMetadata(
            classname="func_door", role="brush_entity", is_solid=True,
            description="Linear sliding brush door (gates, bunker hatches, blast doors).",
            keyvalues=(
                tname_kv,
                EntityKvSpec("movedir", "angle", "Move Direction (Pitch Yaw Roll)", "0 0 0"),
                EntityKvSpec("speed", "float", "Speed (HU/s)", "100"),
                EntityKvSpec("wait", "float", "Delay Before Reset (-1 stay)", "4"),
                EntityKvSpec("lip", "float", "Lip (HU)", "0"),
                EntityKvSpec("dmg", "float", "Blocking Damage", "0"),
                EntityKvSpec("noise1", "sound", "Start Sound", ""),
                EntityKvSpec("noise2", "sound", "Stop Sound", ""),
            ),
            spawnflags=door_flags,
        ),
        EntityClassMetadata(
            classname="func_door_rotating", role="brush_entity", is_solid=True,
            description="Hinged rotating brush door pivoting around its origin_hu.",
            keyvalues=(
                tname_kv,
                EntityKvSpec("distance", "float", "Distance (deg)", "90"),
                EntityKvSpec("speed", "float", "Speed (deg/s)", "100"),
                EntityKvSpec("wait", "float", "Delay Before Reset (-1 stay)", "4"),
                EntityKvSpec("dmg", "float", "Blocking Damage", "0"),
                EntityKvSpec("noise1", "sound", "Start Sound", ""),
                EntityKvSpec("noise2", "sound", "Stop Sound", ""),
            ),
            spawnflags=(
                *door_flags,
                EntitySpawnflagBit(64, "X Axis", False),
                EntitySpawnflagBit(128, "Y Axis", False),
            ),
        ),
        EntityClassMetadata(
            classname="func_rotating", role="brush_entity", is_solid=True,
            description="Continuously rotating brush entity around origin_hu (fans, radar dishes).",
            keyvalues=(
                tname_kv,
                EntityKvSpec("maxspeed", "float", "Max Rotation Speed (deg/s)", "100"),
                EntityKvSpec("fanfriction", "float", "Friction (0-100)", "20"),
                EntityKvSpec("dmg", "float", "Blocking Damage", "0"),
            ),
            spawnflags=(
                EntitySpawnflagBit(1, "Start ON", True),
                EntitySpawnflagBit(2, "Reverse Direction", False),
                EntitySpawnflagBit(4, "X Axis", False),
                EntitySpawnflagBit(8, "Y Axis", False),
                EntitySpawnflagBit(64, "Not Solid", False),
            ),
        ),
        EntityClassMetadata(
            classname="func_movelinear", role="brush_entity", is_solid=True,
            description="Linearly moving brush platform / elevator / bridge.",
            keyvalues=(
                tname_kv,
                EntityKvSpec("movedir", "angle", "Move Direction (Pitch Yaw Roll)", "0 0 0"),
                EntityKvSpec("movedistance", "float", "Move Distance (HU)", "128"),
                EntityKvSpec("speed", "float", "Speed (HU/s)", "100"),
                EntityKvSpec("startposition", "float", "Start Position (0..1)", "0"),
                EntityKvSpec("blockdamage", "float", "Block Damage", "0"),
            ),
        ),
        EntityClassMetadata(
            classname="func_tracktrain", role="brush_entity", is_solid=True,
            description="Path-following train or gondola moving along linked path_track nodes (built along +X unless Fixed Orientation).",
            keyvalues=(
                tname_kv,
                EntityKvSpec("target", "target_destination", "First Stop Target (path_track)", ""),
                EntityKvSpec("startspeed", "float", "Initial Speed (HU/s)", "180"),
                EntityKvSpec("speed", "float", "Max Speed (HU/s)", "180"),
                EntityKvSpec("wheels", "float", "Distance Between Wheels (HU)", "64"),
                EntityKvSpec("height", "float", "Height Above Track (HU)", "0"),
                EntityKvSpec("bank", "float", "Bank Angle on Turns (deg)", "0"),
                EntityKvSpec(
                    "orientationtype", "choices", "Change Angles", "1",
                    choices=_c(("0", "Never (Fixed)"), ("1", "Near path_tracks (Linear)"), ("2", "Linear blend"), ("3", "Ease in/out")),
                ),
                EntityKvSpec("dmg", "float", "Crush Damage", "0"),
                EntityKvSpec("StartSound", "sound", "Start Sound", ""),
                EntityKvSpec("MoveSound", "sound", "Move Sound", ""),
                EntityKvSpec("StopSound", "sound", "Stop Sound", ""),
            ),
            spawnflags=(
                EntitySpawnflagBit(1, "No Pitch (X-rot)", False),
                EntitySpawnflagBit(2, "No User Control / Fixed Orientation", False),
                EntitySpawnflagBit(8, "Passable", False),
                EntitySpawnflagBit(16, "Fixed Orientation (Source 2013)", False),
                EntitySpawnflagBit(128, "HL1 Train", False),
                EntitySpawnflagBit(512, "Is unblockable by player", False),
            ),
        ),
        EntityClassMetadata(
            classname="func_button", role="brush_entity", is_solid=True,
            description="Interactive brush button firing OnPressed / OnIn / OnOut.",
            keyvalues=(
                tname_kv,
                EntityKvSpec("movedir", "angle", "Move Direction", "0 0 0"),
                EntityKvSpec("speed", "float", "Speed", "5"),
                EntityKvSpec("wait", "float", "Delay Before Reset", "3"),
                EntityKvSpec("lip", "float", "Lip", "0"),
            ),
            spawnflags=(
                EntitySpawnflagBit(1, "Don't Move", True),
                EntitySpawnflagBit(256, "Touch Activates", False),
                EntitySpawnflagBit(512, "Damage Activates", False),
                EntitySpawnflagBit(1024, "Use Activates", True),
                EntitySpawnflagBit(2048, "Starts Locked", False),
            ),
        ),
        EntityClassMetadata(
            classname="func_breakable", role="brush_entity", is_solid=True,
            description="Destructible brush barrier / window / wall.",
            keyvalues=(
                tname_kv,
                EntityKvSpec("health", "integer", "Strength (HP)", "100"),
                EntityKvSpec(
                    "material", "choices", "Material Type", "0",
                    choices=_c(("0", "Glass"), ("1", "Wood"), ("2", "Metal"), ("4", "Cinder Block"), ("8", "Rocks")),
                ),
                EntityKvSpec("minhealthdmg", "integer", "Min Damage to Hurt", "0"),
            ),
        ),
        EntityClassMetadata(
            classname="func_physbox", role="brush_entity", is_solid=True,
            description="Physics-simulated solid brush object.",
            keyvalues=(
                tname_kv,
                EntityKvSpec("health", "integer", "Strength", "0"),
                EntityKvSpec("massScale", "float", "Mass Scale", "1"),
            ),
        ),
        EntityClassMetadata(
            classname="func_areaportal", role="technical_brush", is_solid=True,
            description="VIS occlusion portal sealing doorways/windows between sealed areas.",
            keyvalues=(
                tname_kv,
                EntityKvSpec("target", "target_destination", "Linked Door", ""),
                EntityKvSpec("StartOpen", "choices", "Initial State", "1", choices=_c(("0", "Closed"), ("1", "Open"))),
            ),
        ),
        EntityClassMetadata(
            classname="func_areaportalwindow", role="technical_brush", is_solid=True,
            description="Distance-fading areaportal window closing beyond FadeDist.",
            keyvalues=(
                tname_kv,
                EntityKvSpec("target", "target_destination", "Rendered Window", ""),
                EntityKvSpec("FadeStartDist", "float", "Fade Start Distance", "128"),
                EntityKvSpec("FadeDist", "float", "Fade End Distance", "512"),
                EntityKvSpec("TranslucencyLimit", "float", "Translucency Limit", "0.2"),
            ),
        ),
        EntityClassMetadata(
            classname="func_viscluster", role="technical_brush", is_solid=True,
            description="Merges open-air VIS leaves inside the volume to slash VVIS compile time.",
            keyvalues=(),
        ),
        EntityClassMetadata(
            classname="func_precipitation", role="technical_brush", is_solid=True,
            description="Weather particle volume (rain, snow, ash).",
            keyvalues=(
                tname_kv,
                EntityKvSpec(
                    "preciptype", "choices", "Precipitation Type", "0",
                    choices=_c(("0", "Rain"), ("1", "Snow"), ("2", "Ash"), ("3", "Snowfall"), ("4", "Particle Rain"), ("5", "Particle Snow")),
                ),
                EntityKvSpec("renderamt", "integer", "Density (0-100)", "60"),
            ),
        ),
        EntityClassMetadata(
            classname="func_illusionary", role="brush_entity", is_solid=True,
            description="Non-solid visible brush geometry (deprecated legacy alias of Never-Solid func_brush).",
            keyvalues=(tname_kv, EntityKvSpec("disableshadows", "choices", "Disable Shadows", "0", choices=_bool_c())),
        ),
        EntityClassMetadata(
            classname="func_useableladder", role="technical_brush", is_solid=True,
            description="Climbable Source ladder volume.",
            keyvalues=(tname_kv,),
        ),
        EntityClassMetadata(
            classname="func_wall_toggle", role="brush_entity", is_solid=True,
            description="Toggleable solid brush wall.",
            keyvalues=(tname_kv,),
        ),
        EntityClassMetadata(
            classname="trigger_multiple", role="trigger", is_solid=True,
            description="Repeatable trigger volume firing OnStartTouch / OnTrigger / OnEndTouch.",
            keyvalues=(
                tname_kv, start_dis_kv,
                EntityKvSpec("wait", "float", "Delay Before Reset", "1"),
                EntityKvSpec("filtername", "filterclass", "Filter Name", ""),
            ),
            spawnflags=trig_flags,
        ),
        EntityClassMetadata(
            classname="trigger_once", role="trigger", is_solid=True,
            description="One-shot trigger volume firing once then removing itself.",
            keyvalues=(tname_kv, start_dis_kv, EntityKvSpec("filtername", "filterclass", "Filter Name", "")),
            spawnflags=trig_flags,
        ),
        EntityClassMetadata(
            classname="trigger_push", role="trigger", is_solid=True,
            description="Trigger volume pushing touching entities along pushdir.",
            keyvalues=(
                tname_kv, start_dis_kv,
                EntityKvSpec("pushdir", "angle", "Push Direction (Pitch Yaw Roll)", "0 0 0"),
                EntityKvSpec("speed", "float", "Speed of Push", "400"),
            ),
            spawnflags=trig_flags,
        ),
        EntityClassMetadata(
            classname="trigger_teleport", role="trigger", is_solid=True,
            description="Trigger volume teleporting touching entities to a destination targetname.",
            keyvalues=(
                tname_kv, start_dis_kv,
                EntityKvSpec("target", "target_destination", "Remote Destination", ""),
                EntityKvSpec("filtername", "filterclass", "Filter Name", ""),
            ),
            spawnflags=trig_flags,
        ),
        EntityClassMetadata(
            classname="trigger_hurt", role="trigger", is_solid=True,
            description="Trigger volume dealing continuous or lethal crush/hazard damage to touching entities.",
            keyvalues=(
                tname_kv, start_dis_kv,
                EntityKvSpec("damage", "float", "Damage", "100"),
                EntityKvSpec("damagecap", "float", "Damage Cap", "200"),
                EntityKvSpec("damagetype", "integer", "Damage Type Bitmask (1=CRUSH)", "1"),
                EntityKvSpec("parentname", "target_destination", "Parent Entity", ""),
            ),
            spawnflags=trig_flags,
        ),
        EntityClassMetadata(
            classname="emp_comm_restrict", role="restrict", is_solid=True,
            description="Empires Commander building placement restriction volume.",
            keyvalues=(tname_kv, team_kv),
        ),
        EntityClassMetadata(
            classname="emp_eng_restrict", role="restrict", is_solid=True,
            description="Empires Engineer turret/wall/camera restriction volume.",
            keyvalues=(tname_kv, team_kv),
        ),
        EntityClassMetadata(
            classname="emp_mine_restrict", role="restrict", is_solid=True,
            description="Empires landmine placement restriction volume.",
            keyvalues=(tname_kv, team_kv),
        ),
        EntityClassMetadata(
            classname="emp_infantry_restrict", role="restrict", is_solid=True,
            description="Empires infantry/spawn restriction volume.",
            keyvalues=(tname_kv, team_kv),
        ),
        EntityClassMetadata(
            classname="emp_no_build", role="restrict", is_solid=True,
            description="Empires universal no-build restriction volume.",
            keyvalues=(tname_kv, team_kv),
        ),
    )


__all__ = ["builtin_solid_entity_specs"]
