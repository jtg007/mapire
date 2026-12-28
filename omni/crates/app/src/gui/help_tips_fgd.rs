//! Plain-language German & English explanations for Source 2013 & Empires 2.39 FGD properties.
//!
//! Eliminates cryptic Hammer keyvalue names (`lip`, `movedir`, `farz`, `STFU`, `_quadratic_attn`,
//! `pointNumber`, `fademindist`, `worldspawn` keys, etc.) in the Context Inspector, Batch Inspector,
//! and Map Properties sheet.

use crate::gui::i18n::{Lang, concise_fgd_label};

/// Builds a beginner-friendly, localized hover tooltip for an FGD property `key`.
pub fn fgd_property_tooltip(
    classname: Option<&str>,
    key: &str,
    raw_display: &str,
    raw_desc: &str,
    lang: Lang,
) -> String {
    let de = lang == Lang::De;
    let clean = concise_fgd_label(key, raw_display, lang);
    let head = if clean.eq_ignore_ascii_case(key) {
        key.to_owned()
    } else {
        format!("{clean}  [{key}]")
    };

    if let Some(plain) = curated_prop_help(classname, key, de) {
        return format!("{head}\n{plain}");
    }
    let desc = raw_desc.trim();
    if !desc.is_empty() {
        return format!("{head}\n{desc}");
    }
    if de {
        format!("{head}\nEigenschaft dieses Objekts im Spiel.")
    } else {
        format!("{head}\nGameplay or rendering property of this object.")
    }
}

fn curated_prop_help(classname: Option<&str>, key: &str, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    let cls = classname.unwrap_or("").to_ascii_lowercase();

    // Class-specific disambiguations first (e.g. `health` on `ambient_generic` = Volume 0..10!).
    if cls == "ambient_generic" && key.eq_ignore_ascii_case("health") {
        return pick(
            "Lautstärke des Geräuschs von 0 (stumm) bis 10 (volle Lautstärke). Heißt in Source aus historischen Gründen 'health'.",
            "Sound volume from 0 (mute) to 10 (loudest). Named 'health' in Source for legacy reasons.",
        );
    }
    if (cls.starts_with("emp_eng_") || cls.starts_with("emp_building_"))
        && key.eq_ignore_ascii_case("health")
    {
        return pick(
            "Start-Lebenspunkte der baubaren Struktur (kleiner als Maximum = Pionier muss sie noch fertigschweißen).",
            "Starting hit points of the buildable structure (lower than Maximum = Engineers must finish welding it up).",
        );
    }
    if cls == "emp_info_params" && key == "Skin" {
        return pick(
            "Tarnmuster-Stil für Soldaten und Fahrzeuge auf dieser Karte (z. B. Wald/Woodland, Wüste/Desert oder Schnee/Winter).",
            "Camouflage theme applied to player uniforms and vehicles on this map (e.g. Woodland, Desert, or Winter/Snow).",
        );
    }

    let low = key.to_ascii_lowercase();
    match low.as_str() {
        // Identity, Transform & Linking
        "targetname" => pick(
            "Rufname dieses Objekts: Gib ihm einen eindeutigen Namen (z. B. tor_nord), damit Knöpfe, Auslöser oder Flaggen es ansteuern können.",
            "Unique name of this object (e.g. gate_north) so buttons, triggers, or capture flags can target and control it.",
        ),
        "parentname" => pick(
            "Mitbewegen mit Elternobjekt: Trägst du hier den Namen z. B. einer Tür oder Plattform ein, klebt dieses Objekt fest daran und fährt mit.",
            "Parent attachment: Enter the name of a moving door or platform so this object rides along with it automatically.",
        ),
        "origin" => pick(
            "Exakte Position (X Y Z) in der Welt in Einheiten (16 HU ~ 40 cm; ein stehender Soldat ist 72 HU hoch).",
            "Exact 3D world position (X Y Z) in units (16 HU ~ 40 cm; a standing soldier is 72 HU tall).",
        ),
        "angles" => pick(
            "Blick- bzw. Drehrichtung als drei Winkel: Neigung (Pitch) · Kompass-Drehung (Yaw) · Seitneigung (Roll). Ziehe einfach an der Kompass-Nadel!",
            "Orientation as three angles: Pitch (up/down) · Yaw (compass direction) · Roll (tilt). Drag the compass needle to aim!",
        ),
        "target" => pick(
            "Name des verknüpften Ziel-Objekts (bei Raffinerien z. B. der Name des Rohstoffpunkts, bei Portalen der Name der Tür).",
            "Name of the linked target object (e.g. the resource node name for a Refinery, or the linked door name for an Areaportal).",
        ),
        "filtername" => pick(
            "Optionaler Name eines Filter-Objekts, damit dieser Auslöser z. B. nur auf bestimmte Fahrzeuge oder ein Team reagiert.",
            "Optional name of a filter object so this trigger only reacts to specific vehicles or a single team.",
        ),
        "startdisabled" | "start_disabled" => pick(
            "Wenn 'Ja', ist das Objekt zu Rundenbeginn abgeschaltet und wird erst aktiv, wenn ein anderer Auslöser es einschaltet (Enable).",
            "When 'Yes', this object starts inactive at round start until enabled by a trigger or capture event.",
        ),

        // Doors, Brushes & Movement
        "movedir" => pick(
            "Richtung, in die die Tür oder Plattform beim Öffnen gleitet (Kompass-Nadel für links/rechts/vor/zurück, oder 'Hoch' / 'Runter' für Hubtore).",
            "Linear direction the door or platform slides when opening (use the compass for horizontal directions, or 'Up' / 'Down' for vertical blast doors).",
        ),
        "speed" => pick(
            "Bewegungsgeschwindigkeit in Einheiten pro Sekunde (100 = normale Tür, 200+ = schnelles Schott-Tor).",
            "Movement speed in units per second (100 = normal door, 200+ = fast blast gate).",
        ),
        "wait" => pick(
            "Sekunden, bis die Tür sich von selbst wieder schließt (bzw. bis ein Auslöser erneut feuern darf). Tipp: -1 = bleibt dauerhaft offen!",
            "Seconds before the door closes automatically (or before a trigger can fire again). Tip: -1 = stays open permanently!",
        ),
        "lip" => pick(
            "Überstand im offenen Zustand in Einheiten: 0 = Tür fährt komplett bündig in die Wand, 8 = 8 HU Kante schauen noch heraus, negativ = fährt noch tiefer hinein.",
            "How many units of the door remain sticking out when open: 0 = slides flush with the frame, 8 = leaves an 8-HU rim visible, negative = recesses deeper.",
        ),
        "distance" => pick(
            "Öffnungswinkel einer Drehtür in Grad (z. B. 90 für eine normale 90°-Schwenktür).",
            "Opening sweep angle of a rotating door in degrees (e.g. 90 for a standard 90° swing).",
        ),
        "movedistance" => pick(
            "Strecke in Einheiten, um die sich der Wasserspiegel oder das Bauteil hebt bzw. verschiebt.",
            "Total distance in units that the water level or moving brush travels.",
        ),
        "startposition" => pick(
            "Startstellung zwischen 0 (geschlossen / unten) und 1 (vollständig geöffnet / oben).",
            "Starting position fraction from 0 (closed / lowered) to 1 (fully open / raised).",
        ),
        "solidity" => pick(
            "Bestimmt, ob Spieler durch diesen Block hindurchlaufen können (Immer fest, Nie fest oder per Auslöser umschaltbar).",
            "Controls whether players collide with this brush (Always Solid, Never Solid, or Toggleable).",
        ),
        "solidbsp" => pick(
            "Präzisere Block-Kollision für begehbare bewegliche Brücken oder Plattformen (sonst auf 'Nein' lassen).",
            "Enables exact brush collision for walkable moving platforms or bridges (keep 'No' for simple walls).",
        ),
        "vrad_brush_cast_shadows" => pick(
            "Wenn 'Ja', wirft dieses Funktions-Blockobjekt beim Licht-Backen feste Schatten auf den Boden.",
            "When 'Yes', this brush entity casts baked shadows onto surrounding floors and walls.",
        ),
        "startopen" => pick(
            "Ob das Sicht-Portal zu Rundenbeginn offen ist (sollte zum Startzustand der verknüpften Tür passen: geschlossene Tür = Geschlossen).",
            "Whether the visibility portal starts open at round start (match your linked door: closed door = Closed).",
        ),
        "portalversion" => pick(
            "Interne Versionsnummer von Source für Sicht-Portale — immer auf 1 stehen lassen.",
            "Internal Source visibility portal version — always leave at 1.",
        ),

        // Lighting, Sky, Fog & Atmosphere
        "_light" => pick(
            "Lichtfarbe und Helligkeit (Rot Grün Blau Stärke, z. B. 255 244 224 400). Klicke aufs Farbfeld für Hex-Codes oder nutze die R/G/B/I-Regler darunter.",
            "Light color and brightness (Red Green Blue Intensity, e.g. 255 244 224 400). Click the color swatch for Hex input or drag R/G/B/I below.",
        ),
        "_ambient" => pick(
            "Himmels-Schattenlicht: Erhellt alle im Schatten liegenden Bereiche sanft in Himmelsfarbe, damit Schatten draußen nicht pechschwarz sind.",
            "Sky ambient bounce light: Gently illuminates outdoor shadowed areas so shadows aren't pitch black.",
        ),
        "pitch" => pick(
            "Steilheit des Sonnen- oder Scheinwerferstrahls nach unten (-90 = senkrecht von oben wie Mittagssonne, -30 = tiefstehende Abendsonne mit langen Schatten).",
            "Downward tilt angle of sun or spotlight rays (-90 = straight down overhead noon sun, -30 = low evening sun with long shadows).",
        ),
        "_quadratic_attn" => pick(
            "Natürlich weicher Lichtabfall mit der Entfernung (Standard = 1 für realistische Lampen).",
            "Natural realistic light falloff over distance (default = 1 for realistic lamps).",
        ),
        "_linear_attn" => pick(
            "Gleichmäßigerer, weiter reichender Lichtabfall (auf 1 setzen, wenn eine Lampe große Hallen weicher ausleuchten soll; Standard = 0).",
            "Broader linear light falloff (set to 1 to light up wide halls more evenly; default = 0).",
        ),
        "_inner_cone" => pick(
            "Innerer Winkel (in Grad) des voll ausgeleuchteten, hellen Kerns eines Scheinwerfers (z. B. 30).",
            "Inner angle (degrees) of the spotlight's fully bright core beam (e.g. 30).",
        ),
        "_cone" => pick(
            "Äußerer Gesamtwinkel (in Grad) des Scheinwerfer-Kegels, bis zu dem das Licht weich ausläuft (sollte größer als der Innenkegel sein, z. B. 45-60).",
            "Outer angle (degrees) where the spotlight cone fades to zero (must be larger than inner cone, e.g. 45-60).",
        ),
        "_fifty_percent_distance" | "_zero_percent_distance" => pick(
            "Reichweite der Lampe in Einheiten (0 = automatisch). Du kannst den gelben Leuchtkreis auch direkt mit der Maus im 3D-Fenster größer/kleiner ziehen!",
            "Custom light falloff radius in units (0 = automatic). You can also drag the radius ring directly in the 3D viewport!",
        ),
        "_light_radius" => pick(
            "Weiche Schattenkanten (nur mit VRAD++): Größere Werte (z. B. 8-24) machen Schattenränder angenehm weich statt rasiermesserscharf.",
            "Soft shadow source radius (VRAD++): Higher values (e.g. 8-24) create realistic soft shadow edges instead of razor-sharp lines.",
        ),
        "fogenable" => pick(
            "Schaltet den Entfernungs-Nebel der Karte ein (1 = aktiv; sollte für korrekte Sichtweite in Empires immer aktiviert sein).",
            "Enables distance fog on the map (1 = active; keep enabled in Empires so far-clip distance works reliably).",
        ),
        "fogcolor" | "fogcolor2" => pick(
            "Farbe des Entfernungs-Nebels am Horizont — am besten passend zur unteren Horizontfarbe deines Himmels wählen.",
            "Horizon distance fog color — match this to the lower horizon tint of your chosen skybox.",
        ),
        "fogstart" => pick(
            "Abstand in Einheiten, ab dem der Nebel langsam einsetzt (z. B. 2000-4000 HU).",
            "Distance in units from the player where distance fog begins to appear (e.g. 2000-4000 HU).",
        ),
        "fogend" => pick(
            "Abstand in Einheiten, bei dem der Nebel seine volle Stärke erreicht (z. B. 14000-24000 HU).",
            "Distance in units where fog reaches its maximum thickness (e.g. 14000-24000 HU).",
        ),
        "farz" => pick(
            "Maximale Sichtgrenze in Einheiten: MUSS in Empires mindestens 49152 sein (niemals -1!), sonst schneidet das Spiel ferne Berge schwarz ab.",
            "Maximum camera far-clip distance in units: MUST be >= 49152 in Empires (never -1!), otherwise large maps clip to black in the distance.",
        ),

        // Props, Worldspawn & Empires Gameplay
        _ => curated_empires_and_world_prop_help(&low, de),
    }
}

fn curated_empires_and_world_prop_help(low: &str, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    match low {
        "model" | "model2" | "model3" => pick(
            "Pfad des 3D-Modells (.mdl), das im Spiel angezeigt wird.",
            "Path to the 3D model (.mdl) displayed in-game.",
        ),
        "skin" => pick(
            "Nummer der Farb- oder Tarn-Variante dieses 3D-Modells (0 = Standard, 1, 2, ... = weitere Varianten, falls im Modell vorhanden).",
            "Texture variant index of this 3D model (0 = default, 1, 2, ... = alternate skins when available).",
        ),
        "solid" => pick(
            "Kollisions-Art: 6 = exakte 3D-Form (Standard), 2 = einfacher Kasten, 0 = keine Kollision (Spieler laufen frei durch Büsche/Kabel).",
            "Collision mode: 6 = exact VPhysics shape (default), 2 = bounding box, 0 = non-solid (walk-through for bushes/cables).",
        ),
        "fademindist" => pick(
            "Entfernung in Einheiten, ab der dieses Modell langsam beginnt auszublenden (-1 = blendet nie aus).",
            "Distance in units where this prop begins fading out for better FPS (-1 = never fades).",
        ),
        "fademaxdist" => pick(
            "Entfernung in Einheiten, ab der dieses Modell komplett ausgeblendet ist (0 = immer sichtbar).",
            "Distance in units where this prop is completely hidden (0 = always visible).",
        ),
        "disableshadows" => pick(
            "Schaltet den Schattenwurf ab (spart Rechenzeit bei kleinen Steinen, Büschen oder Innenraum-Kleinteilen).",
            "Disables shadow casting (saves compile time and performance on small clutter or bushes).",
        ),
        "disableselfshadowing" | "ignorenormals" => pick(
            "Wichtiger Pflanzen-Schalter fürs Licht-Backen: Auf 1 setzen, damit Baumkronen und Büsche weich beleuchtet werden statt schwarze Flecken zu bekommen.",
            "Essential foliage lighting flag: Set to 1 on trees and bushes so leaves light softly without black shadow artifacts.",
        ),
        "rendercolor" => pick(
            "Farb-Tönung (Rot Grün Blau, 255 255 255 = unveränderte Originalfarbe).",
            "Color tint multiplier (Red Green Blue; 255 255 255 = original untinted color).",
        ),
        "renderamt" => pick(
            "Deckkraft / Sichtbarkeit von 0 (komplett durchsichtig) bis 255 (voll sichtbar).",
            "Opacity / brightness amount from 0 (invisible) to 255 (fully opaque).",
        ),

        // Map Properties (`worldspawn`)
        "message" => pick(
            "Titel oder Kurzbeschreibung der Karte (bitte auf Englisch, falls für Spieler sichtbar).",
            "Map title or short description text.",
        ),
        "skyname" => pick(
            "Name des Hintergrund-Himmels (Skybox, z. B. sky_day01_01). Bequemer mit Vorschaubildern wählbar links unter 'Welt -> Himmel'!",
            "Background sky texture name (e.g. sky_day01_01). Easier to pick visually with thumbnails under 'World -> Sky'!",
        ),
        "detailvbsp" | "detailmaterial" => pick(
            "Steuert automatische Grashalme und Boden-Details (detail.vbsp). Kann unter 'Welt -> Himmel, Wetter & Stimmung' mit 1 Klick erzeugt werden.",
            "Controls automatic grass blades and ground detail sprites. Can be generated in 1 click under 'World -> Sky, Weather & Mood'.",
        ),
        "maxpropscreenwidth" | "minpropscreenwidth" => pick(
            "Kartenweite Ausblend-Größe für kleine Deko-Modelle in Bildschirm-Pixeln (-1 / 0 = jedes Modell nutzt seine eigene Ausblend-Weite).",
            "Map-wide screen-size fade thresholds for props (-1 / 0 = each prop uses its own fade distances).",
        ),
        "coldworld" | "startdark" | "gametitle" | "chaptertitle" => pick(
            "Alte Half-Life-2-Einzelspieler-Einstellung — für Empires-Multiplayer einfach auf dem Standardwert (0 / leer) lassen.",
            "Legacy Half-Life 2 singleplayer setting — leave at default (0 / empty) for Empires multiplayer maps.",
        ),

        // Empires 2.39 Gameplay Keys
        "impreinf" => pick(
            "Start-Verstärkungen (Tickets) für das Brenodi Empire (BE, blau). Sinken die Tickets auf 0, kann das Team ohne Kaserne/CV verlieren (typisch: 200-400).",
            "Starting reinforcement tickets for Brenodi Empire (BE, blue). Typical match values: 200-400.",
        ),
        "nfreinf" => pick(
            "Start-Verstärkungen (Tickets) für die Northern Faction (NF, rot). Typischer Wert: 200-400.",
            "Starting reinforcement tickets for Northern Faction (NF, red). Typical match values: 200-400.",
        ),
        "impres" | "nfres" => pick(
            "Start-Rohstoffe des Teams zu Rundenbeginn für erste Raffinerien und Kasernen (typisch: 100-400).",
            "Starting team resources at round start for initial Refineries and Barracks (typical: 100-400).",
        ),
        "allowedteams" => pick(
            "Welche Teams auf der Karte spielbar sind (normalerweise 'Beide Teams (NF + BE)').",
            "Which factions are playable on this map (normally 'Both Teams (NF + BE)').",
        ),
        "autoresearch" => pick(
            "Wenn aktiv, schaltet die Karte alle Forschungen ohne Commander automatisch frei (für reine Infanterie-/Panzer-Gefechtskarten ohne Kommando-Fahrzeug).",
            "Automatically unlocks tech tree research over time without a Commander (used on combat/flag maps without Command Vehicles).",
        ),
        "spawnenabled" => pick(
            "Ob Spieler zu Rundenbeginn direkt an diesem Spawnpunkt starten können (kann später per Flaggen-Einnahme umgeschaltet werden).",
            "Whether players can spawn here right at round start (can be toggled later when a capture flag changes hands).",
        ),
        "pointnumber" => pick(
            "Nummer der verknüpften Eroberungs-Flagge: 0 = immer eigenständig aktiv, 1..N = gehört zu Flagge Nr. 1..N auf der Minimap und im Spawn-Menü.",
            "Linked Capture Point number: 0 = independent, 1..N = tied to Capture Flag #1..N on the minimap and spawn selection map.",
        ),
        "startbuilt" => pick(
            "Wenn aktiv (1), steht dieses Empires-Gebäude zu Rundenbeginn sofort fertig gebaut da (statt erst vom Pionier hochgezogen zu werden).",
            "When enabled (1), this Empires building starts the round already fully built and ready to use.",
        ),
        "recyclegivesrefund" => pick(
            "Ob der Commander beim Abreißen (Recycle) dieses vorplatzierten Gebäudes Rohstoffe zurückbekommt (meist 'Nein', um Exploit-Geld zu verhindern).",
            "Whether recycling this pre-placed building refunds resources to the team (usually 'No' to prevent free start-money exploits).",
        ),
        "resourcessecond" => pick(
            "Rohstoffe pro Sekunde, die eine Raffinerie auf diesem Punkt für ihr Team fördert (Standard: 1-2 am Rand, 3-4 in umkämpften Mitten).",
            "Resources per second generated when a team builds a Refinery on this node (typical: 1-2 near base, 3-4 at contested mid).",
        ),
        "locationname" => pick(
            "Anzeigename dieses Flaggenpunkts im Spiel und auf der Minimap (bitte immer auf Englisch schreiben, z. B. 'Central Bridge'!).",
            "In-game HUD and minimap name of this capture point (e.g. 'Central Bridge').",
        ),
        "teamowner" | "initialowner" => pick(
            "Welchem Team diese Flagge oder Mauer zu Rundenbeginn gehört (Neutral, Northern Faction NF oder Brenodi Empire BE).",
            "Which team owns this capture flag or structure at round start (Neutral, Northern Faction NF, or Brenodi Empire BE).",
        ),
        "timetocap" => pick(
            "Sekunden, die ein Soldat in der Zone stehen muss, um diese Flagge einzunehmen (typisch: 10-20 s).",
            "Seconds required for a player standing in the zone to capture this flag (typical: 10-20 s).",
        ),
        "linearmap" => pick(
            "Reihenfolge-Zwang (Push-Karte): Flaggen müssen nacheinander der Nummer nach erobert werden statt frei quer über die Karte.",
            "Linear push order: Requires teams to capture flags sequentially in pointNumber order rather than any flag freely.",
        ),
        "stfu" | "solidonspawn" => pick(
            "Sofort fest zu Rundenbeginn: 'Ja' (1) = die Pionier-Mauer/Brücke steht von Anfang an fertig da; 'Nein' (0) = sie erscheint erst als durchsichtiger Bauplan für Pioniere.",
            "Solid at round start: 'Yes' (1) = engineer wall/bridge starts already built and solid; 'No' (0) = starts as an unbuilt blueprint silhouette for Engineers.",
        ),
        "health" => pick(
            "Trefferpunkte / Haltbarkeit (0 = unzerstörbar; > 0 = öffnet bzw. zerbricht nach so viel Schaden).",
            "Hit points / durability (0 = indestructible; > 0 = breaks or opens after taking this much damage).",
        ),
        "maximumhealth" => pick(
            "Maximale Lebenspunkte der voll aufgebauten Mauer oder Barrikade.",
            "Maximum hit points when the structure is fully built/repaired.",
        ),
        "timetorespawn" => pick(
            "Sekunden nach Zerstörung, bis der Bauplan für Pioniere wieder neu erscheint.",
            "Seconds after destruction before the buildable blueprint reappears for Engineers.",
        ),
        "damage" => pick(
            "Schadenspunkte pro halber Sekunde (z. B. 10 = leichter Schaden, 500+ = sofort tödlicher Abgrund).",
            "Damage dealt per tick inside this hazard volume (e.g. 10 = light hazard, 500+ = instant lethal abyss).",
        ),
        "damagetype" | "damagemodel" => pick(
            "Art des Schadens für Anzeige und Sound im Spiel (z. B. Sturz/Fall, Verbrennen/Burn, Ertrinken/Drown oder Strahlung).",
            "In-game damage effect icon and sound type (e.g. Fall, Burn, Drown, Crush, or Radiation).",
        ),
        "effect_name" => pick(
            "Name des Partikel-Effekts (bequemer mit Live-3D-Vorschau auswählbar über 'Objekt (E) -> Audio/VFX -> Partikel'!).",
            "Particle system name (easier to browse with live 3D preview via 'Entity (E) -> Audio/VFX -> Particles'!).",
        ),
        "start_active" => pick(
            "Ob der Partikel-Effekt sofort ab Rundenstart sichtbar läuft (1 = Ja, 0 = wartet auf Start-Signal).",
            "Whether the particle effect starts playing immediately when the map loads.",
        ),
        "radius" | "soundradius" => pick(
            "Hör- bzw. Wirkungs-Reichweite in Einheiten — ziehe den Kreis direkt im 3D-Fenster größer oder kleiner!",
            "Audible or active range in units — you can also drag the radius ring directly in the 3D viewport!",
        ),
        _ => None,
    }
}
