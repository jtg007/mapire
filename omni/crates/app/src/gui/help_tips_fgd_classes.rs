//! Plain-language German & English descriptions for Source & Empires entity classes,
//! `spawnflags` checkboxes, and Entity I/O (`input`/`output`) ports.

use crate::gui::i18n::Lang;

/// Returns a simple, beginner-friendly localized summary of an entity `classname`.
pub fn fgd_class_description(classname: &str, raw_desc: &str, lang: Lang) -> String {
    let de = lang == Lang::De;
    if let Some(plain) = curated_class_desc(classname, de) {
        return plain.to_owned();
    }
    let trimmed = raw_desc.trim();
    if !trimmed.is_empty() {
        return trimmed.to_owned();
    }
    if de {
        "Spiel-Objekt dieser Karte.".to_owned()
    } else {
        "Map gameplay or scenery object.".to_owned()
    }
}

fn curated_class_desc(classname: &str, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    let low = classname.to_ascii_lowercase();
    match low.as_str() {
        "worldspawn" => pick(
            "Grundeinstellungen der gesamten Karte (Himmel, Titel und Gras-Details).",
            "Global settings of the entire map (sky backdrop, title, and detail sprites).",
        ),
        "func_detail" => pick(
            "Feines Detail-Bauteil (z. B. Säule, Stufe, Rahmen, Schrägdach): Sieht aus und blockiert genau wie eine normale Wand, beschleunigt aber die Sicht-Berechnung enorm!",
            "Detail structure (pillars, stairs, trim, roofs): Looks and collides just like a normal wall, but skips visibility splitting for much faster compiles!",
        ),
        "func_door" => pick(
            "Gleit- oder Hubtür aus Blöcken, die sich bei Annäherung, Taste E oder per Auslöser öffnet und schließt.",
            "Sliding or lifting brush door that opens on touch, Use key (E), or trigger signal.",
        ),
        "func_door_rotating" => pick(
            "Drehtür oder Schranke aus Blöcken, die um ihr Scharnier (Origin) aufschwingt.",
            "Swinging hinged door or barrier gate that rotates around its pivot point.",
        ),
        "func_brush" => pick(
            "Schaltbarer Wand-Block, der im Spiel per Auslöser ein-/ausgeblendet oder durchlässig gemacht werden kann.",
            "Toggleable brush wall that can be hidden, shown, or made passable via triggers.",
        ),
        "func_areaportal" => pick(
            "Sicht-Portal in einer Türöffnung: Wenn die verknüpfte Tür zu ist, blendet das Spiel alles dahinter komplett aus (hoher FPS-Gewinn!).",
            "Doorway visibility seal: Whenever its linked door closes, the engine stops rendering everything behind it for higher FPS.",
        ),
        "func_areaportalwindow" => pick(
            "Entfernungs-Fensterportal: Blendet den Innenraum hinter einem Fenster oder Tor ab einer einstellbaren Distanz weich aus.",
            "Distance-fading window portal: Smoothly fades and culls an interior room once the player walks far enough away.",
        ),
        "func_occluder" => pick(
            "Unsichtbare Echtzeit-Sichtwand im Inneren einer Mauer: Versteckt Panzer und Modelle dahinter live während des Spiels.",
            "Real-time sight-blocking plane embedded inside a wall: dynamically hides vehicles and props behind it.",
        ),
        "func_viscluster" => pick(
            "Luft-Sammelzone für die Sichtberechnung: Fasst großen freien Himmel zusammen, damit VVIS in Sekunden fertig wird.",
            "Open-air visibility cluster: Groups large empty sky space together so VVIS compiles in seconds.",
        ),
        "func_water_analog" => pick(
            "Beweglicher Wasserspiegel (z. B. für Schleusen oder steigende Flut).",
            "Moving water volume whose level can rise or lower (e.g. locks or flooding).",
        ),
        "func_precipitation" => pick(
            "Wetter-Bereich für Regen, Schnee oder Asche.",
            "Weather volume that spawns rain, snow, or falling ash inside its bounds.",
        ),
        "func_instance" => pick(
            "Verknüpfte Unter-Karte (.vmf): Änderungen an der Vorlage aktualisieren automatisch alle platzierten Kopien.",
            "Linked sub-map (.vmf): Edits to the shared file automatically update every placed instance.",
        ),
        "trigger_once" => pick(
            "Einmal-Auslöser: Löst eine Aktion genau beim ersten Betreten/Durchfahren aus.",
            "Single-shot trigger zone: Fires its connected event once the first time a player enters.",
        ),
        "trigger_multiple" => pick(
            "Wiederholbarer Auslöser-Bereich: Reagiert immer wieder, sobald Spieler oder Fahrzeuge ihn betreten oder verlassen.",
            "Repeatable trigger zone: Fires events whenever players or vehicles enter or leave its area.",
        ),
        "trigger_hurt" => pick(
            "Schadens-Bereich für tiefe Abgründe, Feuer, Säure oder tödliches Wasser.",
            "Hazard zone that deals damage to players or vehicles inside (abysses, fire, deep water).",
        ),
        "trigger_portal" => pick(
            "Teleporter-Bereich, der Spieler zum angegebenen Ziel-Objekt versetzt.",
            "Teleport volume that transports players to the chosen destination object.",
        ),
        "prop_static" => pick(
            "Festes 3D-Dekomodell (kostet 0 Server-Plätze) — beste Wahl für Bäume, Felsen, Zäune, Rohre und Gebäudeteile.",
            "Static 3D scenery model (costs 0 server slots) — best for trees, rocks, fences, pipes, and architectural details.",
        ),
        "prop_dynamic" | "prop_dynamic_override" => pick(
            "Bewegliches oder animiertes 3D-Modell (belegt 1 Server-Platz).",
            "Animated or toggleable 3D model (uses 1 server Edict slot).",
        ),
        "prop_physics" | "prop_physics_multiplayer" => pick(
            "Bewegliches Physik-Objekt (z. B. Fass oder Kiste zum Wegstoßen; sparsam einsetzen, da es Server-Plätze belegt).",
            "Pushable physics prop (barrels, crates; use sparingly on 64-player servers since each uses a networked slot).",
        ),
        "light" => pick(
            "Feste Punkt-Lampe (strahlt in alle Richtungen, wird beim Kompilieren eingebacken und kostet im Spiel 0 Leistung).",
            "Baked omnidirectional point lamp (costs 0 runtime performance once compiled).",
        ),
        "light_spot" => pick(
            "Gerichteter Scheinwerfer mit einstellbarem Lichtkegel (kostet im Spiel 0 Leistung).",
            "Baked directional spotlight cone (costs 0 runtime performance once compiled).",
        ),
        "light_environment" => pick(
            "Sonne & Himmelslicht der gesamten Karte: Bestimmt Sonnenrichtung, Lichtfarbe und Helligkeit der Außenschatten.",
            "Global sun and sky light for the entire outdoor map.",
        ),
        "light_dynamic" => pick(
            "Echtzeit-Licht (Achtung: drückt bei 64 Spielern stark auf die Bildrate — lieber in Scheinwerfer light_spot umwandeln!).",
            "Real-time dynamic light (Warning: heavy FPS cost in 64-player matches — prefer baked light_spot!).",
        ),
        "env_fog_controller" => pick(
            "Steuert Entfernungs-Nebel und maximale Sichtweite (farz >= 49152) der Karte.",
            "Controls horizon distance fog and maximum camera view distance (farz >= 49152).",
        ),
        "env_cubemap" => pick(
            "Spiegelungs-Punkt für realistischen Glanz auf Wasser, Glas, Waffen und Metall in seiner Umgebung.",
            "Reflection sample point for realistic shine on nearby water, glass, vehicle armor, and metal.",
        ),
        "env_sprite" => pick(
            "Leucht-Schein (Glow) direkt vor einer Lampe oder Warnleuchte.",
            "Glowing light halo sprite placed in front of lamps or beacons.",
        ),
        "env_soundscape" => pick(
            "Klangwelt-Punkt für automatische Hintergrund-Geräusche und Raum-Hall (z. B. Wind draußen, Echo im Bunker).",
            "Ambient soundscape point that switches background atmosphere and room reverb when players walk nearby.",
        ),
        "ambient_generic" => pick(
            "Punkt-Geräuschquelle für Maschinenbrummen, Alarme, Durchsagen oder Tür-Effekte.",
            "Point sound emitter for machinery hum, alarms, announcements, or effects.",
        ),
        "info_particle_system" => pick(
            "Partikel-Effekt (Rauch, Feuer, Funken, Dampf) mit Live-Vorschau im 3D-Editor.",
            "Visual particle effect emitter (smoke, fire, sparks, steam) with live 3D editor preview.",
        ),
        "info_overlay" => pick(
            "Frei skalier- und drehbares Bild auf Wand-, Boden- oder Geländeflächen (Straßenlinien, Schilder, Flecken).",
            "Freely scalable and rotatable surface sticker on walls, floors, or terrain (road stripes, signs, grime).",
        ),
        "infodecal" => pick(
            "Sparsamer Aufkleber in fester Größe auf einer Wand oder einem Boden.",
            "Lightweight fixed-size decal stamped onto a wall or floor.",
        ),
        "emp_info_params" => pick(
            "Empires-Spielregeln der Karte: Start-Tickets, Start-Rohstoffe und Tarnmuster für Brenodi (BE) und Northern Faction (NF).",
            "Core Empires match rules: starting tickets, starting resources, and camo theme for BE and NF.",
        ),
        "emp_info_map_overview" => pick(
            "Rahmen-Objekt für die Empires-Minimap, Sektor-Koordinaten (A1-E5) und Zuschauer-Übersicht.",
            "Defines the Empires minimap framing, sector grid (A1-E5), and join/spectator overview camera.",
        ),
        "emp_imp_commander" => pick(
            "Kommando-Fahrzeug (CV) des Brenodi Empire (BE, blau). Stirbt es im Klassik-Modus, verliert BE die Hauptbasis!",
            "Brenodi Empire (BE, blue) Command Vehicle spawn — core objective in classic Commander matches.",
        ),
        "emp_nf_commander" => pick(
            "Kommando-Fahrzeug (CV) der Northern Faction (NF, rot). Stirbt es im Klassik-Modus, verliert NF die Hauptbasis!",
            "Northern Faction (NF, red) Command Vehicle spawn — core objective in classic Commander matches.",
        ),
        "emp_info_player_imp" => pick(
            "Soldaten-Startpunkt (Spawn) für das Brenodi Empire (BE, blau).",
            "Infantry player spawn point for Brenodi Empire (BE, blue).",
        ),
        "emp_info_player_nf" => pick(
            "Soldaten-Startpunkt (Spawn) für die Northern Faction (NF, rot).",
            "Infantry player spawn point for Northern Faction (NF, red).",
        ),
        "emp_resource_point" => pick(
            "Empires-Rohstoffpunkt: Hier können Teams eine Raffinerie draufsetzen, um laufend Ressourcen pro Sekunde zu gewinnen.",
            "Empires resource node where teams construct a Refinery to earn resources per second.",
        ),
        "emp_resource_point_prop" => pick(
            "Sichtbares Boden-/Dampf-Modell eines Rohstoffpunkts (blendet sich automatisch aus, sobald eine Raffinerie darauf gebaut wird).",
            "Visual ground/geyser model paired with a resource node (hides while a Refinery is built on top).",
        ),
        "emp_cap_point" => pick(
            "Unsichtbarer Eroberungs-Bereich einer Flagge: Soldaten darin nehmen den Punkt für NF oder BE ein.",
            "Capture zone volume: Infantry standing inside capture the flag for NF or BE.",
        ),
        "emp_cap_model" => pick(
            "Sichtbarer Flaggenmast / Anzeige-Modell passend zu einer Eroberungs-Zone (gleiche Flaggen-Nr. einstellen!).",
            "Visual flagpole/indicator model paired with a capture zone via matching Flag Number.",
        ),
        "emp_comm_restrict" => pick(
            "Unsichtbare Sperrzone, in der Commander keine Gebäude oder Türme setzen dürfen (Schutz für Dächer & Engpässe).",
            "Invisible volume where Commanders are blocked from placing buildings or turrets (roof exploit protection).",
        ),
        "emp_eng_restrict" => pick(
            "Unsichtbare Sperrzone, in der Pioniere keine Mauern oder Türme aufbauen dürfen.",
            "Invisible volume preventing Engineers from building walls or turrets.",
        ),
        "emp_mine_restrict" => pick(
            "Unsichtbare Sperrzone gegen Minen (wichtig direkt vor Fahrzeugfabrik-Ausfahrten).",
            "Invisible volume preventing Grenadiers from dropping mines (essential at Vehicle Factory exits).",
        ),
        "emp_infantry_restrict" => pick(
            "Unsichtbare Sperrzone für bestimmte Teams oder Soldaten-Klassen.",
            "Invisible access barrier filtering by faction (NF/BE) or infantry class.",
        ),
        "emp_eng_map_brush" => pick(
            "Von Pionieren aufbaubare (oder zerstörbare) Karten-Mauer, Brücke oder Barrikade aus Blöcken.",
            "Engineer-buildable (and destructible) map wall, bridge, or barricade made of blocks.",
        ),
        "emp_vehicle_repair_brush" => pick(
            "Reparatur- und Munitions-Zone für befreundete Fahrzeuge.",
            "Pad volume that repairs and rearms friendly vehicles parked inside.",
        ),
        "emp_vehicle_spawn_brush" => pick(
            "Zone, in der Spieler direkt Fahrzeuge per Menü spawnen können.",
            "Volume allowing players to build/customize vehicles directly without a Vehicle Factory.",
        ),
        "sky_camera" => pick(
            "Kamera-Mittelpunkt der 3D-Skybox (projiziert die 1:16-Miniatur-Außenwelt nahtlos als fernen Horizont um die Karte).",
            "3D Skybox reference camera (projects the 1:16 miniature outer world seamlessly around the map horizon).",
        ),
        "water_lod_control" => pick(
            "Steuert ab welcher Entfernung teure Echtzeit-Wasserspiegelungen weich auf schnelles Wasser umschalten.",
            "Controls the distance at which expensive water reflections transition smoothly to fast distant water.",
        ),
        "env_tonemap_controller" => pick(
            "Steuert die automatische HDR-Augenanpassung zwischen dunklen Innenräumen und hellem Sonnenlicht.",
            "Controls HDR auto-exposure adaptation between dark interiors and bright outdoor sunlight.",
        ),
        "shadow_control" => pick(
            "Steuert Richtung, Farbe und Länge der Echtzeit-Schatten von Spielern und Fahrzeugen.",
            "Controls direction, tint, and max distance of dynamic shadows cast by players and vehicles.",
        ),
        "color_correction" => pick(
            "Passt Farbstimmung und Kontrast der Kamera in einem Bereich oder auf der ganzen Karte dezent an.",
            "Subtly grades color tone and contrast across a zone or the entire map.",
        ),
        _ if low.starts_with("emp_building_imp_") => pick(
            "Vorplatziertes Basis-Gebäude des Brenodi Empire (BE, blau).",
            "Pre-placed Brenodi Empire (BE, blue) base structure.",
        ),
        _ if low.starts_with("emp_building_nf_") => pick(
            "Vorplatziertes Basis-Gebäude der Northern Faction (NF, rot).",
            "Pre-placed Northern Faction (NF, red) base structure.",
        ),
        _ if low.starts_with("emp_logic_") => pick(
            "Empires-Logik-Wächter: Reagiert automatisch auf Spielerzahl, Tickets, Ressourcen oder Forschung.",
            "Empires match-state listener: Fires events based on live player count, tickets, resources, or research.",
        ),
        _ => None,
    }
}

/// Returns `(localized_checkbox_label, plain_language_tooltip)` for an FGD `spawnflags` bit.
pub fn fgd_spawnflag_label_and_tip(
    classname: &str,
    bit: u32,
    raw_label: &str,
    lang: Lang,
) -> (String, String) {
    let de = lang == Lang::De;
    let raw = raw_label.trim();
    let low = raw.to_ascii_lowercase();
    let _ = (classname, bit);

    let mapped: Option<(&str, &str, &str, &str)> = match low.as_str() {
        "starts open" => Some((
            "Startet offen",
            "Starts Open",
            "Die Tür ist zu Rundenbeginn bereits geöffnet statt geschlossen.",
            "The door starts the round already in its open position.",
        )),
        "use opens" => Some((
            "Mit Taste E öffnen (+USE)",
            "Use Key Opens (+USE)",
            "Spieler können die Tür per Benutzen-Taste (E) direkt öffnen.",
            "Players can press their Use key (E) to open the door directly.",
        )),
        "touch opens" => Some((
            "Berühren öffnet",
            "Touch Opens",
            "Die Tür geht automatisch auf, sobald ein Spieler dagegenläuft.",
            "The door opens automatically as soon as a player walks up against it.",
        )),
        "toggle" => Some((
            "Umschalten statt Auto-Schließen",
            "Toggle Open/Close",
            "Die Tür bleibt offen, bis sie erneut betätigt oder angesteuert wird.",
            "The door stays open until triggered or used a second time.",
        )),
        "non-solid to player" | "passable" | "non-solid" => Some((
            "Durchgehbar (keine Kollision)",
            "Passable (Non-Solid)",
            "Spieler können frei durch das Objekt hindurchlaufen.",
            "Players can walk straight through this object without colliding.",
        )),
        "ignore player +use" => Some((
            "Taste E ignorieren",
            "Ignore Player Use Key (E)",
            "Verhindert Reaktionen, wenn ein Spieler davor die Taste E drückt.",
            "Prevents players from triggering anything by pressing Use (E) on this brush.",
        )),
        "clients" => Some((
            "Spieler zu Fuß auslösen",
            "Players Trigger",
            "Normale Soldaten lösen diesen Bereich beim Betreten aus (Standard).",
            "Players on foot activate this trigger volume when entering (default).",
        )),
        "npcs" => Some((
            "NPCs / Kreaturen",
            "NPCs",
            "Reagiert auf computergesteuerte HL2-Figuren (in Empires meist nicht nötig).",
            "Reacts to Half-Life 2 NPC entities (rarely needed in Empires).",
        )),
        "pushables" | "physics objects" => Some((
            "Physik-Gegenstände (Kisten/Fässer)",
            "Physics Props (Crates/Barrels)",
            "Lose Physik-Objekte wie rollende Fässer lösen diesen Bereich ebenfalls aus.",
            "Loose physics objects like rolling barrels also activate this trigger.",
        )),
        "only clients in vehicles" => Some((
            "Nur Spieler in Fahrzeugen",
            "Only Players in Vehicles",
            "Reagiert nur auf Panzer/Fahrzeuge mit Fahrer (ideal für große Panzer-Tore!).",
            "Activates only when a player drives a vehicle inside (ideal for automatic tank gates!).",
        )),
        "only clients not in vehicles" => Some((
            "Nur Soldaten zu Fuß (keine Fahrzeuge)",
            "Only Infantry on Foot",
            "Ignoriert Fahrzeuge und reagiert ausschließlich auf Soldaten zu Fuß.",
            "Ignores vehicles and activates only for infantry on foot.",
        )),
        "everything" => Some((
            "Alles auslösen",
            "Everything Triggers",
            "Reagiert auf Spieler, Fahrzeuge und alle beweglichen Objekte.",
            "Activates for players, vehicles, and any moving object.",
        )),
        "disallow bots" => Some((
            "KI-Bots ignorieren",
            "Ignore AI Bots",
            "Nur echte menschliche Spieler lösen diesen Bereich aus, keine Bots.",
            "Only human players activate this trigger; AI bots are ignored.",
        )),
        "only northern faction" => Some((
            "Nur Northern Faction (NF, rot)",
            "Only Northern Faction (NF)",
            "Reagiert ausschließlich auf Spieler/Fahrzeuge der Northern Faction (NF).",
            "Activates exclusively for Northern Faction (NF) players and vehicles.",
        )),
        "only brenodi empire" => Some((
            "Nur Brenodi Empire (BE, blau)",
            "Only Brenodi Empire (BE)",
            "Reagiert ausschließlich auf Spieler/Fahrzeuge des Brenodi Empire (BE).",
            "Activates exclusively for Brenodi Empire (BE) players and vehicles.",
        )),
        "master" | "master (has priority if multiple env_fog_controllers exist)" => Some((
            "Haupt-Nebel (Master — Pflicht in Empires!)",
            "Master Fog Controller (Required!)",
            "Markiert diesen Nebel als aktiven Hauptnebel der Karte (sollte immer eingeschaltet bleiben).",
            "Marks this fog controller as the active primary fog for the map (keep checked!).",
        )),
        "initially dark" => Some((
            "Startet ausgeschaltet (dunkel)",
            "Initially Off (Dark)",
            "Die Lampe ist zu Rundenbeginn aus und leuchtet erst, wenn sie eingeschaltet wird.",
            "The light starts turned off and only illuminates after receiving a TurnOn input.",
        )),
        "play everywhere" => Some((
            "Überall auf der Karte hörbar",
            "Play Everywhere on Map",
            "Spielt den Ton auf der ganzen Karte gleich laut ab (z. B. für Runden-Durchsagen oder Sirenen).",
            "Plays the sound at full volume across the entire map (for global alarms or announcements).",
        )),
        "start silent" => Some((
            "Startet stumm (wartet auf Auslöser)",
            "Start Silent (Wait for Trigger)",
            "Spielt zu Rundenbeginn noch nicht von selbst, sondern erst auf ein PlaySound-Signal.",
            "Stays silent at map start until triggered via PlaySound.",
        )),
        "is not looped" => Some((
            "Nur einmal abspielen (keine Endlosschleife)",
            "Play Once (Not Looped)",
            "Wichtig für Einzel-Geräusche (Explosion, Gong, Türklacken), damit das Spiel sie sauber erneut abspielen kann!",
            "Check this for one-shot sound effects (chimes, impacts) rather than looping hums so they can re-trigger cleanly!",
        )),
        _ => None,
    };

    if let Some((lbl_de, lbl_en, tip_de, tip_en)) = mapped {
        let lbl = if de { lbl_de } else { lbl_en }.to_owned();
        let tip = if de {
            format!("{lbl_de}  [{raw}]\n{tip_de}")
        } else if lbl_en.eq_ignore_ascii_case(raw) {
            format!("{lbl_en}\n{tip_en}")
        } else {
            format!("{lbl_en}  [{raw}]\n{tip_en}")
        };
        (lbl, tip)
    } else {
        let fallback_tip = if de {
            format!("{raw}\nSchalter-Option (Spawnflag) dieses Objekts.")
        } else {
            format!("{raw}\nBehavior toggle flag for this object.")
        };
        (raw.to_owned(), fallback_tip)
    }
}

/// Returns a plain-language hover tooltip for an Entity I/O port (`Output` event or `Input` action).
pub fn io_port_tooltip(
    port_name: &str,
    fgd_desc: Option<&str>,
    is_output: bool,
    de: bool,
) -> String {
    let pick = |d: &'static str, e: &'static str| if de { d } else { e };
    let plain = match port_name.to_ascii_lowercase().as_str() {
        "ontrigger" => Some(pick(
            "Wird ausgelöst, sobald der Bereich betreten/aktiviert wird.",
            "Fires whenever this trigger activates.",
        )),
        "onstarttouch" => Some(pick(
            "Feuert in dem Moment, in dem jemand den Bereich betritt.",
            "Fires the moment an entity enters this trigger.",
        )),
        "onendtouch" => Some(pick(
            "Feuert, sobald jemand den Bereich wieder verlässt.",
            "Fires when an entity leaves this trigger.",
        )),
        "onopen" => Some(pick(
            "Feuert, sobald die Tür anfängt aufzugehen.",
            "Fires as the door begins opening.",
        )),
        "onclose" => Some(pick(
            "Feuert, sobald die Tür anfängt zuzugehen.",
            "Fires as the door begins closing.",
        )),
        "onfullyopen" => Some(pick(
            "Feuert, wenn die Tür komplett offen angekommen ist.",
            "Fires once the door reaches its fully open stop.",
        )),
        "onfullyclosed" => Some(pick(
            "Feuert, wenn die Tür komplett geschlossen ist.",
            "Fires once the door finishes closing.",
        )),
        "onnfcap" => Some(pick(
            "Feuert, sobald die Northern Faction (NF, rot) diese Flagge erobert!",
            "Fires when Northern Faction (NF, red) captures this flag!",
        )),
        "onimpcap" => Some(pick(
            "Feuert, sobald das Brenodi Empire (BE, blau) diese Flagge erobert!",
            "Fires when Brenodi Empire (BE, blue) captures this flag!",
        )),
        "onneutral" => Some(pick(
            "Feuert, wenn die Flagge neutralisiert (grau) wird.",
            "Fires when the capture flag becomes neutral.",
        )),
        "onmapspawn" => Some(pick(
            "Feuert automatisch einmal direkt beim Rundenstart.",
            "Fires automatically right when the round starts.",
        )),
        "onpressed" => Some(pick(
            "Feuert, wenn ein Spieler den Knopf drückt.",
            "Fires when a player presses the button.",
        )),
        "ontimer" => Some(pick(
            "Feuert im eingestellten Sekunden-Takt des Timers.",
            "Fires each time the timer interval elapses.",
        )),
        "open" => Some(pick(
            "Öffnet das Ziel-Tor bzw. Sicht-Portal.",
            "Opens the target door or portal.",
        )),
        "close" => Some(pick(
            "Schließt das Ziel-Tor bzw. Sicht-Portal.",
            "Closes the target door or portal.",
        )),
        "toggle" => Some(pick(
            "Schaltet das Ziel um (offen <-> zu bzw. an <-> aus).",
            "Toggles the target between open/closed or on/off.",
        )),
        "lock" => Some(pick(
            "Verriegelt die Tür, sodass Spieler sie nicht öffnen können.",
            "Locks the door so players cannot open it.",
        )),
        "unlock" => Some(pick(
            "Entriegelt eine gesperrte Tür wieder.",
            "Unlocks a locked door.",
        )),
        "enable" | "inputenable" => Some(pick(
            "Schaltet das Ziel-Objekt (z. B. Spawnpunkt, Auslöser, Rohstoffpunkt) aktiv.",
            "Enables the target object (spawn point, trigger, or node).",
        )),
        "disable" | "inputdisable" => Some(pick(
            "Schaltet das Ziel-Objekt aus.",
            "Disables the target object.",
        )),
        "inputnfenable" | "nfenabled" | "nfenable" => Some(pick(
            "Schaltet das Ziel für die Northern Faction (NF, rot) frei.",
            "Enables the target specifically for Northern Faction (NF).",
        )),
        "inputimpenable" | "beenable" => Some(pick(
            "Schaltet das Ziel für das Brenodi Empire (BE, blau) frei.",
            "Enables the target specifically for Brenodi Empire (BE).",
        )),
        "inputnfdisable" | "nfdisable" => Some(pick(
            "Sperrt bzw. deaktiviert das Ziel für die Northern Faction (NF, rot).",
            "Disables the target specifically for Northern Faction (NF).",
        )),
        "inputimpdisable" | "bedisable" => Some(pick(
            "Sperrt bzw. deaktiviert das Ziel für das Brenodi Empire (BE, blau).",
            "Disables the target specifically for Brenodi Empire (BE).",
        )),
        "playsound" => Some(pick("Spielt das Geräusch ab.", "Starts playing the sound.")),
        "stopsound" => Some(pick("Stoppt das Geräusch.", "Stops the playing sound.")),
        "start" => Some(pick(
            "Startet den Effekt oder die Bewegung.",
            "Starts the effect or motion.",
        )),
        "stop" => Some(pick(
            "Stoppt den Effekt oder die Bewegung.",
            "Stops the effect or motion.",
        )),
        "trigger" => Some(pick(
            "Löst eine Relais-Schaltung (logic_relay) aus.",
            "Fires a logic_relay sequence.",
        )),
        "kill" => Some(pick(
            "Entfernt das Ziel-Objekt für den Rest der Runde komplett aus der Welt.",
            "Permanently deletes the target object for the rest of the round.",
        )),
        _ => None,
    };

    if let Some(p) = plain {
        format!("{port_name}\n{p}")
    } else if let Some(d) = fgd_desc.map(str::trim).filter(|s| !s.is_empty()) {
        format!("{port_name}\n{d}")
    } else if is_output {
        format!(
            "{port_name}\n{}",
            pick(
                "Ereignis (WENN das passiert ...)",
                "Output event (WHEN this happens ...)"
            )
        )
    } else {
        format!(
            "{port_name}\n{}",
            pick(
                "Aktion (... DANN tue das am Ziel)",
                "Input action (... THEN do this on target)"
            )
        )
    }
}
