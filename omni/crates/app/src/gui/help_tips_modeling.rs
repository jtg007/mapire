//! Beginner-friendly tooltips for Inspector Cards, Quick Settings, Decals, Instances/Prefabs,
//! Brush Operations (Safe CSG), Architectural Shapes, Face Edit (UV/Lightmap), Paste Special & I/O.

pub(crate) fn modeling_tooltip(label: &str, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    match label {
        // Inspector Transform & Preview buttons
        "90°" | "90° drehen" | "Turn 90°" | "Rotate 90°" => pick(
            "Dreht die Auswahl um 90° im Uhrzeigersinn (Taste R).",
            "Rotates the selection 90° clockwise (R).",
        ),
        "Fokus" | "Focus" => pick(
            "Fliegt mit der 3D-Kamera direkt zum ausgewählten Objekt (Taste F).",
            "Frames the 3D camera directly on the selected object (F).",
        ),
        "Kopie" | "Clone" | "Duplizieren" | "Duplicate" => pick(
            "Erstellt eine Kopie der Auswahl (Strg+D oder mit gehaltener Umschalt-Taste ziehen).",
            "Duplicates the selection (Ctrl+D or hold Shift while dragging).",
        ),
        "Löschen" | "Delete" => pick(
            "Entfernt die ausgewählten Objekte aus der Karte (Entf; Strg+Z macht es rückgängig).",
            "Deletes the selected objects from the map (Del; Ctrl+Z undoes).",
        ),
        "Zur Welt" | "To World" => pick(
            "Wandelt ein Funktions-Blockobjekt (z. B. Tür oder func_detail) wieder in ganz normale feste Welt-Wände zurück (Strg+Umschalt+W).",
            "Converts a brush entity (e.g. door or func_detail) back into regular solid world walls (Ctrl+Shift+W).",
        ),
        "Origin Mitte" | "Center Origin" | "Origins zentrieren" | "Center Origins" => pick(
            "Setzt den Drehpunkt (Origin / Scharnier) exakt in die Mitte des ausgewählten Block-Objekts.",
            "Moves the rotation pivot (Origin / hinge) cleanly to the geometric center of the selected brush entity.",
        ),
        "Einpassen" | "Fit to Face" | "Fit" => pick(
            "Streckt die Textur so, dass sie genau einmal vollständig auf die gewählte Fläche passt (ideal für Schilder, Türen und Kisten).",
            "Stretches the texture so it fits cleanly 1x across the target surface (ideal for doors, crates, and signs).",
        ),
        "Reset" | "Reset (0)" | "1:1 Reset" => pick(
            "Setzt die Ansicht bzw. Einstellung auf ihren ursprünglichen Standardwert zurück.",
            "Resets this view or setting back to its clean default state.",
        ),
        "Replay" => pick(
            "Startet den Partikel-Effekt in der Vorschau von vorn.",
            "Restarts the particle effect animation from the beginning.",
        ),
        "Pause" => pick(
            "Hält die Partikel-Animation in der Vorschau an.",
            "Pauses the live particle preview animation.",
        ),
        "Pipette" => pick(
            "Ziel im 3D-Fenster anklicken: Übernimmt den Namen (oder die Textur-Ausrichtung) des angeklickten Objekts direkt per Mausklick (Esc bricht ab).",
            "3D Eyedropper: Click an object directly in the 3D view to pick its name or surface alignment (Esc cancels).",
        ),

        // Prop, Flag, Resource & Light Quick Settings
        "Fest" | "Solid" => pick(
            "Exakte Form-Kollision: Spieler, Fahrzeuge und Kugeln prallen genau an der echten 3D-Form des Modells ab (Standard für Felsen, Mauern, Deckung).",
            "Exact mesh collision: Players, vehicles, and bullets collide against the model's true 3D shape (best for rocks, walls, and cover).",
        ),
        "Durch" | "Pass" | "Nonsolid" => pick(
            "Keine Kollision (durchgehbar): Spieler und Fahrzeuge laufen/fahren frei hindurch — spart Physik-Rechenzeit bei Büschen, Gras, Kabeln und Deko außerhalb des Spielfelds.",
            "No collision (walk-through): Players and vehicles pass freely through — saves physics cost on bushes, grass, cables, and distant scenery.",
        ),
        "Immer" | "Always" => pick(
            "Immer sichtbar auf jede Entfernung (wichtig für große Berge, Brücken und Haupt-Deckung).",
            "Always visible at every distance (use for large landmarks, bridges, and major cover).",
        ),
        "Nah" | "Near" => pick(
            "Blendet kleine Details ab ~75-115 m (3000-4500 HU) weich aus — bringt viel mehr FPS für Steine, Kisten und Kleinkram.",
            "Smoothly fades out small details past ~75-115 m (3000-4500 HU) — boosts FPS for clutter, crates, and small rocks.",
        ),
        "Mittel" | "Mid" => pick(
            "Blendet mittlere Modelle ab ~165-240 m (6500-9500 HU) aus — gut für Büsche, Fässer und Zäune.",
            "Fades medium props past ~165-240 m (6500-9500 HU) — good for bushes, barrels, and fences.",
        ),
        "Weit" | "Far" => pick(
            "Blendet große Modelle erst in weiter Ferne ab ~280-390 m (11000-15500 HU) aus — gut für Bäume.",
            "Fades larger props only at long range (~280-390 m / 11000-15500 HU) — great for trees.",
        ),
        "Schatten: An" | "Schatten: Aus" | "Shadows: On" | "Shadows: Off" => pick(
            "Schaltet den Schattenwurf dieses Modells ein oder aus.",
            "Toggles shadow casting for this model on or off.",
        ),
        "Laub-VRAD setzen" | "Laub-VRAD OK" | "Fix Foliage VRAD" | "Foliage VRAD OK" => pick(
            "Pflanzen-Lichtkorrektur: Verhindert harte schwarze Schattenflecken auf Blättern und Ästen beim Licht-Backen (setzt disableselfshadowing & ignorenormals automatisch).",
            "Foliage lighting fix: Prevents harsh black shadow blotches on leaves and branches during light baking (sets disableselfshadowing & ignorenormals).",
        ),
        "+ Spielbare Einnahme-Zone anlegen" | "+ Create playable capture zone" => pick(
            "Legt automatisch den unsichtbaren Einnahme-Bereich (emp_cap_point) passend um die Flagge an, damit Soldaten sie im Spiel erobern können.",
            "Automatically creates the invisible capture volume (emp_cap_point) around this flagpole so players can capture it in-game.",
        ),
        "Zone wählen" | "Select zone" => pick(
            "Wählt den zugehörigen unsichtbaren Einnahme-Bereich dieser Flagge aus, um seine Größe im 3D-Fenster anzupassen.",
            "Selects the capture zone brush linked to this flag so you can resize its capture area in 3D.",
        ),
        "Neutral" => pick(
            "Startet neutral (grau/weiß) oder mit ausgewogenem neutralem Weißlicht.",
            "Starts neutral (unowned by either team) or uses balanced neutral white light.",
        ),
        "Warm" => pick(
            "Warmes gelb-oranges Lampen-/Sonnenlicht.",
            "Warm golden-amber lamp light.",
        ),
        "Kalt" | "Cool" => pick(
            "Kühles bläulich-weißes Industrie- oder Neonlicht.",
            "Cool bluish-white industrial or fluorescent light.",
        ),
        "Alarm" | "Warn" | "Beacon" => pick(
            "Rotes Warn- oder Alarmlicht für Bunker und Tore.",
            "Red warning or alarm light for bunkers and gates.",
        ),
        "Feuer" | "Fire" => pick(
            "Feuerschein + Flammen-/Rauch-Effekt.",
            "Warm firelight paired with flame/smoke effect.",
        ),
        "Ton" | "Hum" => pick(
            "Fügt ein passendes Umgebungs-Brummen (Sound) zum Modell hinzu.",
            "Attaches a matching ambient machine hum sound to the prop.",
        ),

        // Decals / Overlays & Instances / Prefabs
        "Overlay" => pick(
            "Flexibles Flächen-Bild (info_overlay): Kann frei skaliert, gedreht und gestreckt werden — beste Wahl für Straßenlinien, Schilder und große Bodenflecken.",
            "Resizable surface sticker (info_overlay): Can be freely scaled, rotated, and stretched — best for road markings, signs, and large floor patches.",
        ),
        "Decal" => pick(
            "Einfacher Stempel-Aufkleber (infodecal): Sehr sparsam für Einschusslöcher, kleine Flecken und Graffiti in fester Originalgröße.",
            "Lightweight stamp decal (infodecal): Very cheap fixed-size sticker for bullet holes, small stains, and graffiti.",
        ),
        "An Fläche heften" | "Attach to surface" => pick(
            "Heftet ein schwebendes Bild sauber auf die nächste Wand- oder Bodenfläche dahinter, damit es im Spiel sichtbar wird.",
            "Snaps a floating image cleanly onto the nearest wall or floor behind it so it renders properly in-game.",
        ),
        "Bildgröße" | "Image size" => pick(
            "Setzt Breite und Höhe des Bildes wieder auf das natürliche Seitenverhältnis der Original-Textur zurück.",
            "Resets width and height back to the texture's natural size and aspect ratio.",
        ),
        "Anderes Bild wählen" | "Choose another image" => pick(
            "Öffnet links den Bilder-Browser, um ein anderes Schild oder Motiv auszuwählen.",
            "Opens the surface image browser on the left to pick a different sign or decal.",
        ),
        "Auswahl -> func_instance..." | "Selection -> func_instance..." => pick(
            "Verknüpfte Unter-Karte (func_instance): Lagert die Auswahl in eine eigene .vmf-Datei aus. Änderst du sie einmal, aktualisieren sich alle Kopien in der Karte mit!",
            "Linked Sub-Map (func_instance): Saves the selection as a shared .vmf file. Editing it once updates every placed copy across the map!",
        ),
        "Als Prefab speichern..."
        | "Save as Prefab..."
        | "+ Auswahl speichern"
        | "+ Save Selection" => pick(
            "Speichert die ausgewählten Blöcke und Objekte als wiederverwendbare Bau-Vorlage in deiner Bibliothek (jede Kopie bleibt danach unabhängig).",
            "Saves the selected blocks and objects as a reusable prefab template in your library (placed copies remain independent).",
        ),
        "In-Place bearbeiten" | "Edit In-Place" => pick(
            "Öffnet die verknüpfte Unter-Karte direkt an Ort und Stelle im 3D-Fenster zum Bearbeiten.",
            "Opens the linked sub-map right in place inside the 3D viewport for editing.",
        ),
        "Auflösen (Collapse)" | "Collapse Instance" => pick(
            "Löst die Verknüpfung auf und wandelt die Unter-Karte in normale, einzeln bearbeitbare Blöcke und Objekte in dieser Karte um.",
            "Unlinks the sub-map and turns its contents into regular editable blocks and objects directly inside this map.",
        ),
        "Speichern & Zurück" | "Save & Exit" => pick(
            "Speichert deine Änderungen an der Unter-Karte und kehrt zur Hauptkarte zurück.",
            "Saves edits to the sub-map instance and returns to the main map.",
        ),
        "+ Lesezeichen" | "+ Bookmark" | "Kamera-Lesezeichen" | "Add Camera Bookmark" => pick(
            "Merkt sich deinen aktuellen 3D-Blickwinkel unter einem Namen, damit du später mit 1 Klick hierher zurückspringen kannst.",
            "Saves your current 3D camera position and angle under a name so you can jump back here in 1 click.",
        ),

        // Brush Ops, Shapes, Face Edit, Paste Special & I/O
        _ => modeling_extra_tooltip(label, de),
    }
}

fn modeling_extra_tooltip(label: &str, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    match label {
        "Aushöhlen" | "Hollow" => pick(
            "Macht aus einem massiven Block mit 1 Klick einen dichten, hohlen Raum aus 6 Wänden mit der gewählten Wandstärke.",
            "Turns a solid block into a watertight hollow 6-wall room with the chosen wall thickness in 1 click.",
        ),
        "Öffnung stempeln" | "Stamp Opening" => pick(
            "Tür-/Fensterloch schneiden: Wähle Wand + einen kleineren Ausstecher-Block aus — der kleinere Block stanzt sauber eine Öffnung in die größeren Blöcke.",
            "Punch Door/Window Opening: Select a wall + a smaller cutter block — the smallest block carves a clean convex opening through the larger blocks.",
        ),
        "Ausstecher löschen" | "Delete cutter" => pick(
            "Entfernt den kleinen Hilfsblock nach dem Ausstanzen des Lochs automatisch.",
            "Automatically deletes the smaller cutter block right after punching the opening.",
        ),
        "Konvex verschmelzen" | "Convex Merge" => pick(
            "Verbindet mehrere ausgewählte Blöcke zu einem einzigen glatten Block ohne innere Trennwände (Strg+M).",
            "Merges multiple selected blocks into a single clean convex solid without internal seam faces (Ctrl+M).",
        ),
        "Schweißen (4 HU)" | "Weld Near (4 HU)" => pick(
            "Verschmilzt fast-gleiche Eckpunkte (Abstand <= 4 HU), um Haarrisse zwischen Nachbarblöcken sauber zu schließen.",
            "Welds nearby block corners (within 4 HU) together to seal tiny hairline gaps between neighboring brushes.",
        ),
        "Gleiche Lücken" | "Equal gaps" => pick(
            "Verteilt Objekte mit gleich großem Zwischenraum von Kante zu Kante (statt gleichem Mittelpunkts-Abstand).",
            "Spaces selected objects with equal edge-to-edge gaps between them (instead of center-to-center spacing).",
        ),
        "Formen" | "Shapes" => pick(
            "Grundformen nach Maß: Rundbögen, Tunnel, Zylinder/Rohre, Keile/Rampen und Treppen.",
            "Parametric shapes to measure: Arches, tunnels, cylinders/pipes, wedges/ramps, and staircases.",
        ),
        "Bau-Rezepte" | "Recipes" => pick(
            "Fertige taktische Bauwerke: Symmetrische Brücken, Bunker, Stützmauern und Bergtunnel mit funktionierendem zweigeteiltem Schott-Tor.",
            "Complete tactical structures: Symmetric bridges, bunkers, retaining walls, and mountain tunnels with a working split blast gate.",
        ),
        "Bogen" | "Arch" => pick(
            "Rundbogen oder Torbogen aus einzelnen Keil-Segmenten.",
            "Curved arch built from clean wedge segments.",
        ),
        "Tunnel" => pick(
            "Gewölbter Durchgang oder Straßentunnel.",
            "Vaulted passageway or vehicle road tunnel.",
        ),
        "Zylinder" | "Cylinder" => pick(
            "Runde Säule, Turm oder hohles Rohr.",
            "Round pillar, silo, tower, or hollow pipe.",
        ),
        "Keil" | "Wedge" => pick(
            "Schräge Rampe oder Dachschräge.",
            "Sloped ramp or angled roof wedge.",
        ),
        "Treppe" | "Stairs" => pick(
            "Treppe mit einzelnen Stufen und optionaler unsichtbarer Gleit-Rampe für flüssiges Hochlaufen.",
            "Staircase with individual steps plus an optional invisible smooth walk ramp.",
        ),
        "16-HU VIS-Kragen (NODRAW)" | "16-HU VIS collar (NODRAW)" => pick(
            "Legt einen unsichtbaren Sichtschutz-Rahmen um den Tunnel, damit das Spiel Räume dahinter ausblenden kann (bringt mehr FPS).",
            "Wraps an invisible 16-HU visibility seal around the tunnel so the engine can cull rooms behind it for better FPS.",
        ),
        "Auto-PlayerClip Rampe" | "Auto-PlayerClip ramp" => pick(
            "Legt eine unsichtbare glatte Schräge über die Stufen, damit Spieler flüssig ohne Ruckeln hochlaufen (Kugeln treffen weiter die echten Stufen).",
            "Places an invisible smooth ramp over the steps so players glide up stairs without camera jitter (bullets still hit the real steps).",
        ),
        "An func_detail binden (VIS-Kragen/Clip bleiben Welt)"
        | "Tie to func_detail (collar/clip stay world)" => pick(
            "Empfohlen für Bögen, Säulen und Treppen: Markiert feine Stufen/Segmente als Detail-Bauteil (func_detail), damit der Compiler viel schneller rechnet.",
            "Recommended for arches, pillars, and stairs: Marks fine segments as detail geometry (func_detail) so map visibility compiles much faster.",
        ),
        "L" => pick(
            "Textur am linken Rand der Fläche bündig ausrichten.",
            "Align texture flush with the left edge of the face.",
        ),
        "R" => pick(
            "Textur am rechten Rand der Fläche bündig ausrichten.",
            "Align texture flush with the right edge of the face.",
        ),
        "O" | "T" => pick(
            "Textur an der Oberkante der Fläche bündig ausrichten.",
            "Align texture flush with the top edge of the face.",
        ),
        "U" | "B" => pick(
            "Textur an der Unterkante der Fläche bündig ausrichten.",
            "Align texture flush with the bottom edge of the face.",
        ),
        "Mitte" | "C" => pick(
            "Textur mittig auf der Fläche zentrieren.",
            "Center the texture on the face.",
        ),
        "Als Einheit" | "Treat as One" => pick(
            "Behandelt mehrere ausgewählte Flächen beim Einpassen/Ausrichten wie eine einzige große Gesamtfläche statt jede Wand einzeln.",
            "Treats multiple selected faces as one continuous surface when fitting or aligning textures.",
        ),
        "Source-2 Hotspot" => pick(
            "Automatische Textur-Einpassung: Sucht auf unterteilten Wand-/Zierleisten-Texturen automatisch das am besten passende Rechteck für diese Fläche.",
            "Smart trim/panel fitting: Automatically matches the face's aspect ratio to the best-fitting panel rectangle of the texture.",
        ),
        "Auto-Smooth (<= 45°)" => pick(
            "Glättet den Lichtverlauf automatisch über sanfte Rundungen (Bögen, Säulen bis 45° Knick), sodass sie rund statt kantig beleuchtet wirken.",
            "Automatically smooths baked lighting across gentle curves (arches, pillars up to 45° angle) so they shade smoothly instead of faceted.",
        ),
        "3D Luxel-Grid" => pick(
            "Zeigt das Schatten-Pixel-Raster direkt auf den Wänden im 3D-Fenster: Kleinere Kästchen (8) = schärfere Schatten, größere (32-64) = kleinere Datei & schnellere Berechnung.",
            "Overlays the baked shadow pixel grid directly on walls in 3D: Smaller squares (8) = sharper shadows, larger (32-64) = smaller file & faster compile.",
        ),
        "64p Lightmap-Opt (<= 126)" => pick(
            "Optimiert die Schatten-Auflösung aller großen Flächen und Dächer automatisch für 64-Spieler-Karten und verhindert Überläufe (> 126 Schattenpixel pro Fläche).",
            "Automatically optimizes shadow resolution across large walls and roofs for 64-player maps and prevents engine face limits (> 126 luxels).",
        ),
        "Verdeckte -> Nodraw" | "Hidden -> Nodraw" | "Flächen -> NODRAW" | "Unseen -> NODRAW" => {
            pick(
                "Belegt komplett verdeckte Innenflächen zwischen aneinanderliegenden Blöcken mit unsichtbarem NODRAW — spart Schatten-Speicher und erhöht die FPS.",
                "Replaces completely hidden internal faces between touching blocks with invisible NODRAW — saves shadow memory and improves FPS.",
            )
        }
        "Exakt" | "Exact" => pick(
            "Sucht nur nach genau diesem vollständigen Materialnamen (ohne Teilwort-Treffer).",
            "Matches only the exact full material name instead of partial text matches.",
        ),
        "Paste Special..." | "Linear" => pick(
            "Mehrfach-Kopie in einer geraden Reihe mit festem Abstand (z. B. Zaunpfähle, Säulen oder Lampen entlang eines Gangs).",
            "Repeats copies in a straight row with a constant step offset (great for fence posts, pillars, or corridor lights).",
        ),
        "Radial" => pick(
            "Ordnet Kopien im Kreis oder als Wendeltreppe rund um einen Mittelpunkt (Pivot) an.",
            "Arranges copies in a circle, arc, or spiral staircase around a center pivot point.",
        ),
        "Gitter" | "Grid" => pick(
            "Erzeugt ein 2D- oder 3D-Raster aus Reihen, Spalten und Etagen (z. B. Lagerhallen-Stützen oder Kistenstapel).",
            "Creates a 2D or 3D grid of rows, columns, and floors (great for warehouse pillars or crate stacks).",
        ),
        "Spline" => pick(
            "Verteilt Kopien gleichmäßig entlang einer gebogenen Kurve aus mehreren Wegpunkten.",
            "Places copies evenly along a smooth curved path through your control points.",
        ),
        "An Tangente ausrichten" | "Align to tangent" => pick(
            "Dreht jede Kopie automatisch in Fahrtrichtung der Kurve mit (wichtig für Leitplanken, Mauern und Gleise).",
            "Automatically rotates each copy to follow the curve's forward direction (ideal for guardrails, walls, and tracks).",
        ),
        "Objekte mitdrehen" | "Rotate items along ring" => pick(
            "Dreht jede Kopie im Kreis mit, sodass alle zur Mitte (oder nach außen) zeigen.",
            "Rotates each copy around the ring so every item faces inward/outward consistently.",
        ),
        "Targetnames & I/O nummerieren" | "Number targetnames & I/O" => pick(
            "Hängt an Namen und Verknüpfungen jeder Kopie automatisch _01, _02, _03 an, damit kopierte Türen+Schalter jeweils nur ihr eigenes Paar steuern!",
            "Automatically appends _01, _02, _03 to object names and links so each copied switch+door pair operates independently!",
        ),
        "I/O-Editor"
        | "I/O Editor"
        | "I/O-Editor & Simulator"
        | "I/O Editor & Simulator"
        | "Verbindungen"
        | "Connections" => pick(
            "Ereignis-Steuerung (Wenn -> Dann): Verbinde z. B. einen Knopf, Auslöser oder eine eroberte Flagge mit einem Tor, Licht, Alarm oder Spawnpunkt.",
            "Event Wiring (When -> Then): Connect a button, trigger, or captured flag to open a gate, toggle lights, sound an alarm, or enable spawns.",
        ),
        "Empires-Simulator" | "Empires Simulator" => pick(
            "Testet deine Auslöser-, Flaggen-, Ticket- und Spielerzahl-Ketten Schritt für Schritt im Trockenlauf ohne Spielstart.",
            "Dry-runs your trigger, capture flag, ticket, and player-count logic chains step by step without launching the game.",
        ),
        "3D-Pfeile" | "3D Arrows" | "3D I/O-Pfeile" | "3D I/O Arrows" => pick(
            "Zeigt im 3D-Fenster farbige Verbindungspfeile von jedem Auslöser zu seinen Ziel-Objekten.",
            "Draws colored connection arrows in the 3D view from trigger sources to their target objects.",
        ),
        "Simulieren" | "Simulate" => pick(
            "Startet den Logik-Trockenlauf mit den gewählten Spieler-, Ressourcen- und Ticketwerten und protokolliert jede ausgelöste Aktion.",
            "Runs the logic simulation with the chosen player, resource, and ticket numbers and logs every triggered event.",
        ),
        "Größe ändern" | "Change Size" => pick(
            "Skaliert Gelände, Himmel und Straßen auf die neue Kartengröße, während Gebäude, Türen und Pflanzen ihre echte Spielgröße behalten.",
            "Rescales terrain, sky bounds, and roads to the new map span while keeping buildings, doors, and plants at true player scale.",
        ),
        "Edicts" => pick(
            "Zeigt nur Objekte, die im laufenden Spiel einen der maximal 2048 Netzwerk-Plätze (Edicts) des Servers belegen.",
            "Filters to objects that consume one of the server's 2048 live networked entity slots (Edicts) at runtime.",
        ),
        "0-Edict" => pick(
            "Zeigt kostenlose Objekte (wie prop_static, func_detail und feste Lichter), die beim Kompilieren fest eingebacken werden und 0 Server-Plätze verbrauchen.",
            "Filters to free compile-time objects (like prop_static, func_detail, and baked lights) that use 0 runtime server slots.",
        ),
        "light_dynamic"
        | "-> light_spot + env_sprite"
        | "-> light_spot + env_sprite (64p)"
        | "light_dynamic -> light_spot" => pick(
            "Wandelt teure Echtzeit-Lichter (light_dynamic drückt auf 64-Spieler-Servern die FPS) in schnelle gebackene Scheinwerfer + Leuchtschein um (0 Server-Last).",
            "Converts expensive real-time dynamic lights (which hurt FPS on 64-player servers) into fast baked spotlights + glow sprites (0 server cost).",
        ),
        "Neue Größe" | "New size" => pick(
            "Zielgröße der gesamten Karte in Prozent (100 % = aktuelle Größe). Gelände und Straßen wachsen mit, Gebäude und Bäume bleiben maßstabsgetreu.",
            "Target span of the whole map in percent (100% = current size). Terrain and roads stretch while buildings and trees keep their true size.",
        ),
        "Gefilterte auswählen" | "Select filtered" => pick(
            "Wählt alle aktuell in der Tabelle sichtbaren Objekte gemeinsam im 3D-Fenster aus.",
            "Selects all objects currently matching your filter in the 3D viewport at once.",
        ),
        "Breite" | "Width" | "Breite X" | "Width X" | "Lichte Breite" | "Clear W" => pick(
            "Breite in Einheiten (Tipp: Schwere Empires-Panzer brauchen mindestens 256 HU freie Durchfahrtsbreite!).",
            "Width in units (Tip: Heavy Empires tanks need at least 256 HU of clear passage width!).",
        ),
        "Länge" | "Length" | "Länge Y" | "Length Y" => pick(
            "Länge von vorn nach hinten in Einheiten (16 HU ~ 40 cm).",
            "Front-to-back length in units (16 HU ~ 40 cm).",
        ),
        "Höhe" | "Height" | "Höhe Z" | "Height Z" | "Wandhöhe" | "Wall H" => pick(
            "Höhe in Einheiten (Soldat = 72 HU hoch, Standard-Tür = 128 HU, Panzer-Tor = mind. 192 HU).",
            "Height in units (Player = 72 HU tall, doorway = 128 HU, tank gate = at least 192 HU).",
        ),
        "Bogenhöhe" | "Rise" => pick(
            "Zusätzliche Wölbungshöhe des Rundbogens über den senkrechten Seitenwänden.",
            "Vertical arch rise curving above the straight side walls.",
        ),
        "Dicke" | "Thick" | "Hohl-Dicke (0=voll)" | "Hollow (0=solid)" => pick(
            "Wand- bzw. Rahmenstärke in Einheiten (bei Zylindern: 0 = massiver Vollzylinder, > 0 = hohles Rohr).",
            "Wall thickness in units (for cylinders: 0 = solid pillar, > 0 = hollow pipe).",
        ),
        "Segmente" | "Segments" | "Seiten" | "Sides" => pick(
            "Anzahl der Abschnitte für die Rundung (8-12 wirkt angenehm rund, ohne unnötig viele Blöcke zu verbrauchen).",
            "Number of segments forming the curve (8-12 looks nicely smooth without wasting brushes).",
        ),
        "Stufen" | "Steps" => pick(
            "Anzahl der Treppenstufen (Tipp: Bis 18 HU Stufenhöhe können Soldaten ohne Springen hochlaufen).",
            "Number of stair steps (Tip: Soldiers walk smoothly up steps up to 18 HU high without jumping).",
        ),
        "Drehung" | "Yaw" => pick(
            "Drehwinkel um die Hochachse in Grad (-180° bis +180°).",
            "Horizontal compass rotation in degrees (-180° to +180°).",
        ),
        "Auf Boden setzen" | "Snap to Ground" => pick(
            "Setzt die Auswahl exakt auf den darunterliegenden Boden oder Hügel (Taste G).",
            "Drops the selection cleanly onto the floor or terrain surface below (G).",
        ),
        "Auf Auswahl anwenden" | "Apply to Selection" | "Zuweisen" => pick(
            "Überträgt die gewählte Einstellung, das Material oder den Sound/Partikel direkt auf deine aktuelle Auswahl.",
            "Applies the chosen material, sound, or setting directly to your active selection.",
        ),
        "+ Verknüpfen" | "+ Link" => pick(
            "Verbindet die gewählte Flaggen-Reaktion (z. B. Tor öffnen oder Spawn freischalten) sofort per I/O mit dem Ziel-Objekt (1 Schritt Rückgängig).",
            "Wires the chosen capture reaction (e.g. open gate or enable spawn) automatically to the target object in 1 undo step.",
        ),
        "Ereignis" | "Trigger" => pick(
            "Löst bei Flaggen-Einnahme ein Logik-Relais (logic_relay) für mehrstufige Abläufe aus.",
            "Triggers a logic_relay when the flag is captured.",
        ),
        "Tor/Tür" | "Door" => pick(
            "Öffnet das gewählte Tor bei Eroberung (und schließt es automatisch wieder, wenn der Gegner die Flagge zurückholt).",
            "Opens the target gate on capture (and closes it again if the enemy retakes the flag).",
        ),
        "Spawn" => pick(
            "Schaltet einen vorgeschobenen Spawnpunkt (oder Rohstoffpunkt) frei, solange das Team diese Flagge hält.",
            "Enables a forward spawn point (or resource node) while the capturing team holds this flag.",
        ),
        "Hinweis" | "HUD Text" => pick(
            "Zeigt eine Bildschirm-Meldung (game_text) oder spielt ein Signal ab, sobald die Flagge erobert wird.",
            "Displays a HUD announcement (game_text) or plays a sound cue on capture.",
        ),
        "Beide" | "Both" => pick(
            "Feuert bei Einnahme durch jedes der beiden Teams (NF und BE).",
            "Fires whenever either faction (NF or BE) captures the flag.",
        ),
        "Nur NF" | "NF only" => pick(
            "Feuert aktiv für Northern Faction (NF) - und schaltet bei BE/Neutral wieder um.",
            "Activates when Northern Faction (NF) captures (reverses on BE/Neutral).",
        ),
        "Nur BE" | "BE only" => pick(
            "Feuert aktiv für Brenodi Empire (BE) - und schaltet bei NF/Neutral wieder um.",
            "Activates when Brenodi Empire (BE) captures (reverses on NF/Neutral).",
        ),
        "Setzen" | "Set" => pick(
            "Schreibt diesen Eigenschafts-Schlüssel und Wert in 1 Schritt auf alle aktuell gefilterten Objekte.",
            "Sets this property key and value across all currently filtered objects in 1 undo step.",
        ),
        "Entfernen" | "Remove" => pick(
            "Entfernt den gewählten Eintrag bzw. blendet den Hilfs-Block aus.",
            "Removes the selected entry or clears temporary blockout geometry.",
        ),
        _ => None,
    }
}
