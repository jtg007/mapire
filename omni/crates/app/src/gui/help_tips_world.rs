//! Beginner-friendly tooltips for Terrain Sculpting, Plant/Road/River Brushes, Zones, Chalk,
//! Landscape Generator, World Dressing (Roads/Foliage/Water) & 3D Skybox/Atmosphere/VIS.

pub(crate) fn world_tooltip(label: &str, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    match label {
        // Terrain Dock: 9 Sculpt Brushes & Plant/Road/River Modes
        "Heben" | "Raise" => pick(
            "Gelände anheben: Ziehe mit gedrückter linker Maustaste über den Boden, um Hügel aufzuschütten (Alt senkt, Umschalt glättet).",
            "Raise terrain: Drag over terrain to build hills (hold Alt to lower, Shift to smooth).",
        ),
        "Senken" | "Lower" => pick(
            "Gelände absenken: Gräbt Täler, Gräben oder Krater in den Boden (Alt hebt an, Umschalt glättet).",
            "Lower terrain: Carves valleys, trenches, or craters into the ground (hold Alt to raise, Shift to smooth).",
        ),
        "Glätten" | "Smooth" => pick(
            "Gelände glätten: Macht harte Kanten und steile Zacken weich und fahrzeugfreundlich.",
            "Smooth terrain: Softens harsh ridges and jagged spikes into drivable slopes.",
        ),
        "Abflachen" | "Flatten" => pick(
            "Plateau ebnen: Bringt das Gelände auf die Höhe des ersten Klickpunkts — ideal für flache Bauplätze und Basen.",
            "Flatten plateau: Levels terrain to the elevation where your stroke started — ideal for flat base building pads.",
        ),
        "Klippe" | "Cliff" => pick(
            "Steile Felsstufe formen: Erzeugt markante Klippen und Terrassenkanten.",
            "Carve steep cliff ledges and terraced rock faces.",
        ),
        "Rampe" | "Ramp" => pick(
            "Fahrzeug-Rampe ziehen: Ziehe vom Tal zum Plateau, um eine gleichmäßige Auffahrt für Panzer anzulegen.",
            "Draw vehicle ramp: Drag from lower ground to higher ground to grade an even tank-drivable slope.",
        ),
        "Alpha" => pick(
            "2-Textur-Mischpinsel: Malt auf Gelände-Materialien weich die zweite Textur (z. B. Felsweg oder Sand auf Gras). Alt malt wieder Textur 1.",
            "2-Texture Blend Brush: Smoothly paints the secondary terrain texture (e.g. dirt road or rock onto grass). Hold Alt to paint layer 1 back.",
        ),
        "Biom" | "Biome" => pick(
            "Automatisches Hang-Malen: Färbt flache Stellen automatisch als Boden/Gras und steile Hänge ab dem gewählten Winkel als Felsklippe.",
            "Automatic Slope Painting: Paints flat ground with layer 1 (grass/dirt) and steep slopes above the chosen angle as rock cliffs.",
        ),
        "Höhle" | "Cave" => pick(
            "3D-Überhang & Höhle wölben: Drückt Geländewände seitlich ein oder heraus (und dichtet die Rückseite auf Wunsch automatisch gegen Lecks ab).",
            "3D Overhang & Cave Sculpt: Pushes terrain inward along surface normals to form overhangs or caves (auto-sealing backsides against leaks).",
        ),
        "Boden" | "Ground" => pick(
            "Boden formen & bemalen: Nutzt die 9 Gelände-Pinsel darunter (Heben, Glätten, Rampe, Textur-Mischung).",
            "Sculpt & paint ground: Uses the 9 terrain sculpting and texture-blending brushes below.",
        ),
        "Wald" | "Forest" => pick(
            "Wald malen: Verteilt beim Ziehen eine natürliche Mischung aus Bäumen, Büschen und einzelnen Felsen (Umschalt+Ziehen entfernt Pflanzen; Straßen bleiben frei).",
            "Paint forest mix: Brushes a natural blend of trees, bushes, and scattered rocks (Shift+drag removes plants; roads & water stay clear).",
        ),
        "Bäume" | "Trees" | "Plants" => pick(
            "Pflanzen malen bzw. Baum-Menge wählen (Umschalt+Ziehen radiert Pflanzen im Pinselkreis wieder weg).",
            "Paint trees/bushes or set tree density (Shift+drag erases plants inside the brush ring).",
        ),
        "Felsen" | "Rocks" => pick(
            "Felsen & Findlinge auf dem Gelände verteilen (Umschalt+Ziehen entfernt sie wieder).",
            "Scatter boulders and rock clusters across the terrain (Shift+drag removes them).",
        ),
        "Straße" | "Road" => pick(
            "Panzer-Straße ziehen: Ziehe eine Linie übers Gelände — beim Loslassen ebnet Mapire die Fahrbahn querneigungsfrei ein und legt die Straßenspur darauf.",
            "Draw tank road: Drag a path across terrain — on release Mapire grades a level roadbed and lays down road overlays.",
        ),
        "Fluss" | "River" => pick(
            "Fluss ziehen: Gräbt entlang deiner Linie automatisch ein Flussbett samt Ufer und füllt es mit echtem Wasser (Tiefe <= 48 HU = Panzer können durchfahren!).",
            "Draw river: Carves a winding riverbed along your stroke and fills it with water (depth <= 48 HU = safe tank ford!).",
        ),
        "Auto-Nodraw-Abdichtung" | "Auto Nodraw Seal" => pick(
            "Baut hinter geformtem Gelände automatisch unsichtbare Dicht-Blöcke mit, damit die Karte niemals undicht wird (Gelände allein dichtet in Source nicht ab).",
            "Automatically keeps invisible sealing walls behind sculpted terrain so the map never leaks (terrain surfaces alone don't seal Source maps).",
        ),
        "Nähte automatisch schließen" | "Close Seams Automatically" => pick(
            "Hält die Übergänge zwischen benachbarten Geländekacheln beim Formen automatisch lückenlos zusammen.",
            "Automatically stitches edges between neighboring terrain tiles together so zero cracks appear while sculpting.",
        ),
        "Objekte mitbewegen" | "Move Objects Along" => pick(
            "Hebt und senkt Bäume, Felsen, Gebäude und Spawns auf dem Gelände automatisch mit, wenn du den Boden darunter verformst!",
            "Automatically moves trees, rocks, buildings, and spawns up or down with the ground as you sculpt underneath them!",
        ),
        "Block in Gelände umwandeln" | "Turn Block into Terrain" => pick(
            "Macht aus der Oberseite ausgewählter Blöcke formbares Hügel-Gelände (Displacement), das du mit den Pinseln modellieren kannst.",
            "Converts the top surface of selected blocks into sculptable terrain (Displacement) ready for the terrain brushes.",
        ),
        "Feiner machen" | "Subdivide Smooth" => pick(
            "Verfeinert und rundet kantige Geländekacheln gleichmäßig wie einen weichen Hügel ab.",
            "Subdivides and rounds coarse terrain tiles into smooth natural rolling hills.",
        ),
        "Nähte schließen" | "Close Seams" => pick(
            "Schließt offene Spalten und Textur-Sprünge zwischen allen aneinandergrenzenden Geländekacheln.",
            "Closes height and texture-blend gaps between all touching terrain tiles.",
        ),
        "3D-Höhle einfügen" | "Insert 3D Cave" => pick(
            "Erzeugt eine fertige, außen abgedichtete 3D-Gelände-Höhle am Blickpunkt, die du mit den Pinseln weiterformen kannst.",
            "Inserts a pre-sealed 3D terrain cave chamber at the camera focus ready for sculpting.",
        ),
        "Rückseite abdichten" | "Seal Backsides" => pick(
            "Legt unsichtbare Dicht-Wände hinter alle Geländekacheln und Höhlen, damit beim Kompilieren kein Leck ins Leere entsteht.",
            "Builds invisible sealing walls behind sculpted terrain and caves so the map compiles watertight without leaks.",
        ),

        // Zones (13 Empires / Bot types)
        "Clip" | "Clip (Alle)" | "Clip (All)" => pick(
            "Unsichtbare Wand für alles: Sperrt Soldaten UND Fahrzeuge (Kugeln fliegen hindurch) — ideal als Kartenrand oder gegen Feststecken an Felsen.",
            "Invisible barrier for players AND vehicles (bullets still pass) — ideal for map borders or smoothing snagging rock corners.",
        ),
        "Spieler-Clip" | "Player Clip" | "Playerclip" => pick(
            "Unsichtbare Sperre/Gleitfläche nur für Soldaten zu Fuß (Kugeln und Granaten gehen hindurch).",
            "Invisible barrier/glide volume for infantry on foot (bullets and grenades pass right through).",
        ),
        "Kugelsperre" | "Block Bullets" => pick(
            "Unsichtbare Wand, die Spieler, Fahrzeuge UND Schüsse/Granaten aufhält (z. B. für Panzerglas oder dichte Sperrzäune).",
            "Invisible wall that blocks players, vehicles, AND gunfire/grenades.",
        ),
        "Comm-Bauverbot" | "Comm Build Restrict" => pick(
            "Verbietet dem Commander, hier Gebäude oder Türme von oben hinzusetzen (wichtig auf Hausdächern, Brücken und steilen Klippen!).",
            "Prevents Commanders from placing buildings or turrets inside this area (essential on building roofs, bridges, and steep cliffs!).",
        ),
        "Pionier-Bauverbot" | "Eng Build Restrict" => pick(
            "Verbietet Pionieren (Engineers), in diesem Bereich Mauern oder Geschütztürme aufzubauen (z. B. in engen Tunneln oder Spawns).",
            "Prevents Engineers from building walls or turrets inside this zone (great for narrow doorways, tunnels, and spawn exits).",
        ),
        "Minen-Sperrzone" | "Mine Restrict" => pick(
            "Verhindert, dass Grenadiere hier Minen legen (unverzichtbar direkt vor der Ausfahrt jeder Fahrzeugfabrik!).",
            "Prevents Grenadiers from dropping mines here (essential right in front of every Vehicle Factory exit ramp!).",
        ),
        "Infanterie-Sperre" | "Infantry Restrict" => pick(
            "Sperrt diesen Bereich gezielt für bestimmte Teams (NF/BE) oder Soldaten-Klassen (z. B. Schutz vor Spawn-Camping).",
            "Blocks access to this volume for chosen teams (NF/BE) or infantry classes (e.g. spawn protection zones).",
        ),
        "Schadenszone" | "Trigger Hurt" => pick(
            "Verursacht laufend Schaden an Spielern/Fahrzeugen darin — für tiefe Schluchten, Lava, Säure oder tödliches Tiefwasser.",
            "Deals continuous damage to players/vehicles inside — use for bottomless abysses, hazards, or lethal deep water.",
        ),
        "Fahrzeug-Reparatur" | "Vehicle Repair" => pick(
            "Repariert und munitioniert befreundete Panzer und Fahrzeuge automatisch auf, solange sie auf dieser Fläche stehen.",
            "Automatically repairs armor and restocks ammo for friendly vehicles parked inside this zone.",
        ),
        "Fahrzeug-Spawn" | "Vehicle Spawn" => pick(
            "Erlaubt Spielern, direkt in dieser Zone Fahrzeuge über das Fahrzeug-Menü zu bauen (ohne Fahrzeugfabrik-Gebäude).",
            "Allows players to spawn/customize vehicles directly inside this area without needing a Vehicle Factory building.",
        ),
        "Bot-Meidezone" | "Bot Avoid" => pick(
            "KI-Bots umgehen diesen gefährlichen Bereich nach Möglichkeit bei der Wegsuche (z. B. Minenfelder oder tiefe Gräben).",
            "Tells AI bots to avoid routing through this hazardous area when another path exists.",
        ),
        "Bot-Vorzugsroute" | "Bot Prefer" => pick(
            "KI-Bots nutzen diesen Weg bevorzugt (z. B. sichere Brücken, Hauptstraßen oder Rampen).",
            "Encourages AI bots to prefer this route (e.g. safe bridges, main roads, or ramps).",
        ),
        "Bot-Nav-Blocker" | "Bot Nav Blocker" => pick(
            "Sperrt diesen Weg für die KI-Bot-Wegsuche komplett (kann per Tor-Auslöser ein- und ausgeschaltet werden).",
            "Completely blocks AI bot pathfinding through this area (can be toggled on/off when a gate opens or closes).",
        ),

        // Landscape Generator, World Dressing & 3D Skybox/Atmosphere/VIS
        _ => world_extra_tooltip(label, de),
    }
}

fn world_extra_tooltip(label: &str, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    match label {
        "Landschaft einfügen" | "Insert Landscape" => pick(
            "Erzeugt ein komplettes spielbares Schlachtfeld-Gelände nach deinen Einstellungen (vorhandene Gebäude bleiben geschützt; 1 Schritt Rückgängig).",
            "Generates a complete playable battlefield terrain from your settings (existing buildings stay protected; 1-step Undo).",
        ),
        "Seed" => pick(
            "Bauplan-Nummer der Landschaft: Gleiche Nummer ergibt auf jedem Computer exakt dieselben Berge und Wege.",
            "Deterministic terrain number: The same seed always produces the exact same hills, valleys, and routes.",
        ),
        "Erosion" => pick(
            "Regen- & Fels-Verwitterung: Höhere Werte schleifen realistische Wasserrinnen und weiche Talsohlen in die Berghänge.",
            "Natural rain & rock weathering: Higher values carve realistic erosion gullies and smoother valley floors into hillsides.",
        ),
        "Struktur-Kragen" | "Structure Collar" => pick(
            "Breite des ebenen Übergangs-Rands rund um bestehende Gebäude, damit kein Hügel durch Mauern oder Türen ragt.",
            "Width of the flat transition apron graded around existing buildings so hillsides never poke through walls or doors.",
        ),
        "Klippen-Überhänge" | "Cliff Overhangs" => pick(
            "Formt an steilen Felswänden leichte, natürlich wirkende 3D-Felsvorsprünge.",
            "Sculpts natural 3D rock ledges along steep cliff faces.",
        ),
        "Rampen & Korridore" | "Ramps & Corridors" => pick(
            "Zieht automatisch panzertaugliche Verbindungswege und Auffahrten zwischen Tälern und Plateaus ins Gelände.",
            "Automatically grades tank-drivable connecting routes and ramps between valleys and plateaus.",
        ),
        "Prefab-Pockets" | "Prefab Pockets" => pick(
            "Ebene Bauplätze: Hält flache Plateaus frei, auf denen Basen, Kasernen und Raffinerien sauber stehen können.",
            "Flat Building Pads: Levels clean flat plateaus where bases, barracks, and refineries can sit squarely.",
        ),
        "Auto-Fundament & Anpassen" | "Auto-Foundation & Stitch" => pick(
            "Setzt Gebäuden am Hang automatisch einen festen Betonsockel darunter und schmiegt das Gelände lückenlos an die Mauern.",
            "Automatically adds solid foundations under hillside buildings and blends surrounding terrain tightly against their walls.",
        ),
        "Prozedurale Textur (_v1)" | "Procedural Texture (_v1)" => pick(
            "Erzeugt ein passendes, nahtloses Gras-/Fels-Mischmaterial für dieses Landschafts-Thema und speichert es automatisch zum Projekt.",
            "Synthesizes a seamless matching ground/cliff blend material for this biome and saves it automatically with your project.",
        ),
        "Heightmap (PNG/PGM)..." => pick(
            "Eigenes Höhenbild laden: Helle Pixel im Graustufen-Bild werden zu Bergen, dunkle Pixel zu Tälern.",
            "Load a custom grayscale heightmap image: Bright pixels become mountains, dark pixels become valleys.",
        ),
        "Verwitterung" | "Weathering" => pick(
            "Macht aus gezeichneten Hängen natürliche: Felskanten, Rinnen und Geröll. Ebenen und sanfte Rampen bleiben, wie sie sind.",
            "Turns drawn slopes into natural ones with rock edges, gullies and rubble. Level ground and gentle ramps stay as they are.",
        ),
        "Vorhandenes Gelände umformen" | "Reshape existing terrain" => pick(
            "Bringt das Gelände der Karte auf die Form des geladenen Bildes und bemalt neue Hänge. Gebäude behalten ihren ebenen Platz. Ein Schritt zum Rückgängigmachen.",
            "Brings the terrain of the map to the shape of the loaded picture and paints new slopes. Buildings keep their level ground. One undo step.",
        ),
        "Gelände als Bild..." | "Terrain as picture..." => pick(
            "Speichert das Gelände als Graustufen-Bild (oben ist Norden). Im Malprogramm ändern und wieder laden.",
            "Saves the terrain as a grayscale picture (north on top). Change it in a paint program and load it again.",
        ),
        "Passend zur Landschaft" | "Match the landscape" => pick(
            "Setzt deine eigene Modell-Auswahl zurück, sodass wieder automatisch die typischen Bäume und Felsen dieses Geländes verteilt werden.",
            "Resets custom model picks so plants and rocks automatically match the chosen landscape type again.",
        ),
        "Tal-Route" | "Valley Route" => pick(
            "Sucht automatisch eine flache, panzerfreundliche Straßenlinie durch die Täler deines Geländes.",
            "Automatically plots a low-grade, tank-friendly road path following your terrain's valleys.",
        ),
        "+ Punkt" | "+ Point" => pick(
            "Fügt den Punkt, auf den deine 3D-Kamera gerade blickt, als nächsten Straßen- oder Kurvenpunkt hinzu.",
            "Adds the current 3D camera focus point on the ground as the next road or spline waypoint.",
        ),
        "Straßen-Overlays" | "Road Overlays" => pick(
            "Legt automatisch eine sichtbare Fahrbahn-Spur als Boden-Texturband entlang der eingeebneten Straße an.",
            "Automatically lays down visible road track overlays following the graded roadbed.",
        ),
        "Klippen-Overlays" | "Cliff Overlays" => pick(
            "Setzt an steilen Felsböschungen neben der Straße zusätzliche Fels-Details für mehr optische Tiefe.",
            "Places rock detail overlays along steep cut slopes next to the road.",
        ),
        "Bankett & Straße anwenden" | "Apply Road Bench" => pick(
            "Ebnet das Gelände entlang der Punkte querneigungsfrei für Panzer (<= 28° Steigung) ein und erzeugt die Straße in 1 Rückgängig-Schritt.",
            "Grades a level, zero-cross-tilt tank roadbed (<= 28° max slope) along your waypoints in a single undo step.",
        ),
        "Smart Prop Snap" | "Smart Snap + Fade" => pick(
            "Setzt schwebende oder versunkene Bäume und Felsen exakt auf die Geländeoberfläche und richtet ihre Ausblend-Entfernungen optimal ein.",
            "Snaps floating or buried trees and rocks cleanly onto the terrain surface and applies optimal FPS fade distances.",
        ),
        "4-Stufen-Prop-Fade" | "4-Tier Prop Fade" => pick(
            "Stellt Ausblend-Entfernungen nach Modellgröße ein (kleine Büsche blenden früher aus als große Bäume) — spart enorm viel Rechenleistung auf großen Karten.",
            "Assigns fade distances by prop size (small bushes fade sooner than tall trees) — big FPS boost on large open maps.",
        ),
        "Prop-Zone sprühen" | "Spray Prop Zone" => pick(
            "Verteilt Bäume, Büsche und Felsen des gewählten Bioms natürlich rund um deinen 3D-Blickpunkt (Straßen, Wasser und Gebäude bleiben frei).",
            "Scatters biome trees, bushes, and rocks naturally around your 3D camera focus while keeping roads, water, and buildings clear.",
        ),
        "Basis dekorieren" | "Dress Base Area" => pick(
            "Schmückt den Rand um Team-Basen dezent mit Deckung und Bewuchs, hält aber Zufahrten (>= 256 HU) für Panzer komplett frei.",
            "Dresses base perimeters with cover and props while keeping wide (>= 256 HU) vehicle exit lanes completely clear.",
        ),
        "Ufer-Alpha & Overlays" | "Shoreline Alpha & Overlays" => pick(
            "Färbt flache Uferzonen am Wasserrand automatisch weich mit Sand/Schlamm für natürliche Küsten und Flussufer.",
            "Automatically blends sand/mud textures along shallow shorelines where water meets terrain.",
        ),
        "Auto-Cubemaps binden"
        | "Auto-bind Cubemaps"
        | "Wasser-Cubemaps binden"
        | "Bind Water Cubemaps" => pick(
            "Setzt und verknüpft Spiegelungs-Punkte (env_cubemap) über Wasserflächen, damit das Wasser im Spiel echt spiegelt statt lila-schwarz zu schimmern.",
            "Places and links reflection probes (env_cubemap) onto water surfaces so water reflects the sky cleanly instead of showing purple checkerboards.",
        ),
        "Furt-/Ertrink-Tiefe (48-64 HU)" | "Ford/Drown Depth (48-64 HU)" => pick(
            "Zeigt im 3D-Bild farbige Tiefen-Marker im Wasser: Grün (<= 48 HU) = Panzer können durchfahren, Gelb (48-64 HU) = knapp, Rot (> 64 HU) = Motor säuft ab!",
            "Shows 3D water depth markers: Green (<= 48 HU) = safe tank ford, Amber (48-64 HU) = caution, Red (> 64 HU) = vehicles stall/drown!",
        ),
        "Source-Wasser einfügen" | "Insert Source Water" => pick(
            "Fügt einen spielfertigen See oder Meeresspiegel auf Höhe Z ein (inkl. Spiegelung und korrekten unsichtbaren Unterseiten).",
            "Inserts a game-ready water body at elevation Z (complete with reflection setup and invisible underside faces).",
        ),
        "detail.vbsp + Foliage-.rad erzeugen" | "Stage detail.vbsp + Foliage-.rad" => pick(
            "Erzeugt automatische feine Grashalme auf Wiesen (detail.vbsp, kostet 0 Server-Plätze!) sowie weiches Licht für Baumkronen.",
            "Generates automatic grass blades on terrain (detail.vbsp, 0 server Edict cost!) plus soft light-bleed rules for tree canopies.",
        ),
        "Cubemaps backen" | "Bake Cubemaps" => pick(
            "Berechnet alle Spiegelungen für Wasser, Glas und Metall direkt im Hintergrund, damit im Spiel nichts lila-schwarz glänzt.",
            "Bakes environment reflections for water, glass, and metal automatically so shiny surfaces never show missing purple reflections.",
        ),
        "3D-Skybox-Ring erzeugen" | "Build 3D Skybox Ring" => pick(
            "Baut automatisch ferne Gebirgsketten rund um den Kartenrand (als 1:16 Miniatur-Außenwelt), damit die Karte am Horizont nicht abrupt wie eine Schachtel endet.",
            "Builds distant surrounding mountain ridges outside the map border (using a 1:16 3D skybox) so the horizon looks vast instead of boxed-in.",
        ),
        "Atmosphäre-Finish anwenden" | "Apply Atmosphere Finish" => pick(
            "Richtet Sonnenblende, HDR-Helligkeitsanpassung, Nebel-Sichtweite, Hall-Zonen (draußen/drinnen) und sparsame Akzentlichter in 1 Klick ab.",
            "Sets up sun glow, HDR auto-exposure, safe fog clip distance, indoor/outdoor ambient audio, and 0-cost accent lights in 1 click.",
        ),
        "Radius" => pick(
            "Größe des Pinsel-Kreises (bzw. Radius) in Einheiten (auch mit [ und ] schnell änderbar).",
            "Size of the brush circle (or radius) in units (can also be resized quickly with [ and ]).",
        ),
        "Stärke" | "Strength" => pick(
            "Wie stark der Pinsel das Gelände pro Zug anhebt, absenkt oder glättet.",
            "How strongly each brush stroke raises, lowers, or smooths the terrain.",
        ),
        "Tiefe" | "Depth" => pick(
            "Tiefe der Höhlen-Wölbung, des Flusses oder Bauteils in Einheiten (Flusstiefe <= 48 HU = Panzer können sicher durchfahren!).",
            "Carve or river depth in units (river depth <= 48 HU = tanks can safely ford across!).",
        ),
        "Weichheit" | "Falloff" => pick(
            "Rand-Übergang des Pinsels: 100 % = sanfter glockenförmiger Hügel, 0 % = scharfe Plateau-Kante.",
            "Brush edge softness: 100% = smooth bell-shaped hill, 0% = crisp flat-topped plateau.",
        ),
        "Hang-Winkel" | "Slope Angle" => pick(
            "Grenz-Steigung in Grad: Alle steileren Hänge erhalten automatisch die Fels-Textur, flachere Böden Gras/Erde.",
            "Cutoff slope in degrees: Steeper faces automatically receive rock cliff texture while flatter ground gets grass/dirt.",
        ),
        "Dichte" | "Density" => pick(
            "Wie dicht Bäume, Büsche oder Felsen im gewählten Bereich verteilt werden.",
            "How closely trees, bushes, or rocks are scattered across the target area.",
        ),
        "Schulter" | "Shoulder" => pick(
            "Breite des weichen Böschungs-Übergangs links und rechts neben der Fahrbahn.",
            "Width of the smooth blended embankment on either side of the roadbed.",
        ),
        "Max. Steigung" | "Max Grade" => pick(
            "Maximale Längssteigung der Straße in Grad (<= 22-28° empfohlen, damit schwere Empires-Panzer zügig bergauf kommen).",
            "Maximum uphill road grade in degrees (<= 22-28° recommended so heavy Empires tanks climb smoothly).",
        ),
        "Wasserstand Z" | "Water Level Z" => pick(
            "Höhe der Wasseroberfläche in Einheiten (Z-Koordinate).",
            "Vertical elevation (Z coordinate) of the water surface in units.",
        ),
        "Halbe Ausdehnung" | "Half-Extent" => pick(
            "Halbe Breite/Länge des Wasserbeckens vom Mittelpunkt nach außen in Einheiten.",
            "Half-width/length of the water volume measured outward from its center in units.",
        ),
        "4x4" | "6x6" | "8x8" => pick(
            "Anzahl der Geländekacheln: 4x4 für kompakte Infanterie-Karten, 6x6 mittel, 8x8 für große Panzer-Schlachtfelder.",
            "Terrain grid tile count: 4x4 for compact infantry maps, 6x6 medium, 8x8 for large vehicle battlefields.",
        ),
        "Polygon" => pick(
            "Freie Mehrpunkt-Form: Klicke nacheinander Eckpunkte ins 3D-Fenster und drücke Enter (oder Fertigstellen), um z. B. schräge Dach- oder Flusszonen exakt einzufassen.",
            "Freeform multi-point polygon: Click corner points in 3D and press Enter (or Finish) to trace angled roofs or winding zones.",
        ),
        "192 HU" | "384 HU" | "1024 HU" => pick(
            "Höhe der unsichtbaren Spielzone vom Boden nach oben (192 HU = Raum/Tor, 384 HU = Hausdach, 1024 HU = hohe Luftraum-Sperre).",
            "Vertical height of the zone volume (192 HU = doorway, 384 HU = roof/vehicle, 1024 HU = tall airspace barrier).",
        ),
        "Fertigstellen" | "Finish" => pick(
            "Schließt die gesetzten Eckpunkte zu einer fertigen konvexen Spielzone (Enter).",
            "Closes your placed corner points into a finished game zone volume (Enter).",
        ),
        "Zone am Fokus platzieren" | "Place Zone at Focus" => pick(
            "Setzt sofort eine fertige Spielzone des gewählten Typs direkt an deinen aktuellen 3D-Blickpunkt.",
            "Places a ready-to-use zone of the selected type right at your 3D camera focus point.",
        ),
        "Straßen, Props & Wasser..."
        | "Roads, Props & Water..."
        | "Straßen, Vegetation & Wasser"
        | "Roads, Foliage & Water" => pick(
            "Öffnet das Landschafts-Ausbau-Fenster für Panzer-Straßen, automatische Wälder, Modell-Sichtweiten und Flüsse/Seen.",
            "Opens the World Dressing panel for tank roads, biome foliage scattering, prop fade tuning, and rivers/water.",
        ),
        "Himmel, Wetter & Stimmung" | "Sky, Weather & Mood" => pick(
            "Öffnet Himmel, Horizont-Berge (3D-Skybox), Sonnenlicht, Spiegelungen (Cubemaps) und Wiesen-Gras (detail.vbsp).",
            "Opens skybox backdrops, distant 3D horizon mountains, atmosphere lighting, reflection cubemaps, and grass detail sprites.",
        ),
        "Karten-Eigenschaften" | "Map Properties" => pick(
            "Grundeinstellungen der ganzen Karte: Kartenname, Himmelstextur, Gesamtgröße skalieren und alle worldspawn-Werte.",
            "Global settings for the whole map: Map title, skybox name, whole-map rescaling, and worldspawn properties.",
        ),
        "Alpiner Mittag" | "Alpen-Mittag" | "Alpine Noon" | "Mittag" | "Noon" => pick(
            "Klares, helles Tageslicht mit blauem Gebirgshimmel und weiter Sicht.",
            "Crisp bright midday sunlight with clear alpine sky and long visibility.",
        ),
        "Bedeckt" | "Taktisch Bedeckt" | "Overcast" | "Overcast Tactical" => pick(
            "Ruhiges, gleichmäßiges Wolkenlicht ohne harte Schlagschatten — sehr klare Gegner-Sichtbarkeit.",
            "Balanced overcast daylight with soft shadows for high player readability.",
        ),
        "Abendangriff" | "Dämmerung" | "Dusk" | "Dusk Assault" => pick(
            "Tiefstehende warme Abendsonne mit langen Schatten und stimmungsvollem Horizont.",
            "Warm low-angle sunset lighting with dramatic long shadows.",
        ),
        "Wüstensonne" | "Wüste" | "Desert" | "Desert Sun" => pick(
            "Heißes, hellgelbes Sonnenlicht mit leichtem Sand-Dunst in der Ferne.",
            "Warm bright desert sunlight with subtle distant sand haze.",
        ),
        "Make Finer" => pick(
            "Verfeinert und rundet kantige Geländekacheln gleichmäßig wie einen weichen Hügel ab.",
            "Subdivides and rounds coarse terrain tiles into smooth natural rolling hills.",
        ),
        "Passend" | "Matching" => pick(
            "Wählt automatisch den zur gewählten Landschaft passenden Himmel und Sonnenstand.",
            "Automatically selects the sky and sunlight preset matching the chosen landscape.",
        ),
        _ => None,
    }
}
