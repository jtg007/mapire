//! Beginner-friendly tooltips for Map Optimization, Empires Build Grid/Templates/Switch,
//! Symmetry/Economy/Tactics, Minimap/Config/Release, `.mprefab`/`.glb`/PBR/Propper++ & BSP Rescue.

pub(crate) fn pipeline_tooltip(label: &str, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    match label {
        // Map Optimization Sheet
        "Empfohlene Gesamt-Optimierung (1 Undo)" | "Apply Recommended Optimization (1 Undo)" => {
            pick(
                "Rundum-Optimierung in 1 Klick: Setzt Sichtblocker in Hügel, entfernt unsichtbare Innenflächen, optimiert Ausblend-Weiten, Wasser und Schatten-Speicher (Strg+Z nimmt alles zurück).",
                "One-click full map optimization: Places hill visibility blockers, strips unseen faces, tunes prop fades, trims buried water, and balances lightmaps (1-step Undo).",
            )
        }
        "VIS & Hints" => pick(
            "Sicht-Optimierung (VVIS): Hilft dem Spiel zu erkennen, welche Täler durch Berge voneinander verdeckt sind — verkürzt die Compile-Zeit und erhöht die FPS.",
            "Visibility Optimization (VVIS): Helps the engine know which valleys are hidden behind hills — speeds up compiles and boosts in-game FPS.",
        ),
        "Culling" => pick(
            "Verdecktes ausblenden: Echtzeit-Sichtwände (Occluder), Fenster-Ausblendung, Modell-Sichtweiten und Bündelung seltener Materialien.",
            "Hidden-Object Culling: Real-time sight-blocking walls (Occluders), window distance fades, prop fade tuning, and rare material consolidation.",
        ),
        "Terrain & Physik" | "Terrain & Physics" => pick(
            "Gelände-, Wasser- & Physik-Diät: Unterirdisches Wasser abschneiden, flache Ferne vereinfachen, Büsche durchgehbar machen und Schatten-Speicher anpassen.",
            "Terrain, Water & Physics Diet: Trim water buried under hills, simplify flat outer terrain, disable collision on bushes, and tune lightmap memory.",
        ),
        "Bericht" | "Report" => pick(
            "10-Punkte-Gesundheitsbericht zur Leistung deiner Karte mit direkten 1-Klick-Reparaturknöpfen.",
            "10-point performance audit of your map with direct 1-click fix buttons.",
        ),
        "Live VIS X-Ray" => pick(
            "Zeigt im 3D-Fenster live als Röntgen-Vorschau, wie viel Prozent der Karte hinter Hügeln erfolgreich ausgeblendet werden.",
            "Shows a live 3D X-ray preview of what percentage of valley sightlines are hidden behind hills.",
        ),
        "Hügel-Kerne (toolsnodraw)"
        | "Hill Cores (toolsnodraw)"
        | "Mountain-Cores (nodraw)"
        | "Mountain Cores (nodraw)" => pick(
            "Versteckt massive unsichtbare Sichtblocker im Inneren hoher Berge (Gelände-Hüllen allein lassen in Source Sichtberechnungen hindurch!).",
            "Places solid invisible sight-blocking cores inside tall hills (sculpted terrain surfaces alone do not block visibility in Source!).",
        ),
        "Horizontale Sky-Hint/Skip-Ebene"
        | "Horizontal Sky Hint/Skip Plane"
        | "Horizontale toolshint-Ebene"
        | "Horizontal toolshint Plane" => pick(
            "Trennt den freien Luftraum über den Bergspitzen vom Bodenbereich darunter, damit Täler sich nicht 'über den Himmel hinweg' gegenseitig sehen.",
            "Separates open sky space above hilltops from valleys below so opposite bases don't render each other over the tops of hills.",
        ),
        "Sektor-Viscluster (1024-HU Raster)"
        | "Sector Visclusters (1024-HU Grid)"
        | "func_viscluster (Luft)"
        | "func_viscluster (Air)" => pick(
            "Fasst leeren hohen Luftraum zu großen Blöcken zusammen — kann die VVIS-Rechenzeit auf großen offenen Karten von Minuten auf Sekunden verkürzen!",
            "Groups empty high-altitude air into large visibility clusters — can cut VVIS compile time on open maps from minutes down to seconds!",
        ),
        "Auto-Tal-Vorhänge (vertikales Hint)" | "Auto Valley Curtains (Vertical Hint)" => pick(
            "Setzt unsichtbare Sicht-Trennlinien an engen Tal-Kurven und Pässen, damit das Spiel hinter der Biegung liegende Basen früher ausblendet.",
            "Places vertical visibility split planes across valley bends and passes so bases around corners cull out sooner.",
        ),
        "Auswahl -> Occluder" | "Selection -> Occluder" | "Auto-Wände" | "Auto Major Walls" => {
            pick(
                "Echtzeit-Sichtwand (func_occluder): Blendet Panzer und Modelle dahinter live während des Spiels aus (ideal für lange dicke Bunker- oder Schluchtmauern).",
                "Real-time sight blocker (func_occluder): Hides tanks and props behind thick walls dynamically at runtime.",
            )
        }
        "Auswahl -> AreaportalWindow + Fade-Brush"
        | "Selection -> AreaportalWindow + Fade Brush" => pick(
            "Macht aus einer Tür- oder Fensteröffnung ein Entfernungs-Portal: Aus der Ferne schließt sich die Sicht ins Gebäude weich und spart die komplette Inneneinrichtung!",
            "Turns a doorway or window into a distance-fading portal: From afar, the interior fades shut and stops rendering everything inside!",
        ),
        "Prop-Physik-Diät anwenden" | "Apply Prop Physics Diet" => pick(
            "Schaltet unnötige Kollisionsberechnungen bei Büschen, Kleingrün und Deko außerhalb des Spielfelds ab (SOLID = 0) — spürbar flüssiger für Server & Physik.",
            "Disables unneeded collision checks on bushes and out-of-bounds scenery props (SOLID = 0) — lightens server and physics load.",
        ),
        "Vergrabenes Wasser trimmen + water_lod_control"
        | "Trim Buried Water + water_lod_control" => pick(
            "Schneidet unsichtbare Wasserflächen weg, die unter Bergen begraben liegen, damit das Spiel keine teuren Wasserspiegelungen unter der Erde berechnet.",
            "Trims away hidden water tiles buried underneath mountains so the GPU doesn't waste time rendering underground water reflections.",
        ),

        // Empires Build Grid, Templates, Symmetry, Tactics, Minimap & Release
        "Bauraster" | "Build Grid" => pick(
            "Prüft mit der echten Empires-Bauregel, wo der Commander Gebäude setzen kann, wo Panzer den Hang schaffen und ob Hausdächer gesperrt werden sollten.",
            "Tests your map with the authentic Empires building placement rule: shows valid Commander build ground, vehicle slope limits, and unguarded roofs.",
        ),
        "Commander-Bau" | "Commander Build" => pick(
            "Färbt den Boden im 3D-Fenster grün, wo das gewählte Empires-Gebäude gebaut werden kann, und rot, wo es zu steil oder blockiert ist.",
            "Colors the ground green in 3D where the chosen Empires building can be placed by a Commander, and red where blocked or too steep.",
        ),
        "Fahrzeug-Hang" | "Vehicle Slope" => pick(
            "Färbt Hänge im 3D-Fenster nach Steilheit ein, damit du sofort siehst, welche Wege Panzer hochkommen und welche Felswände unüberwindbar sind.",
            "Colors terrain slopes in 3D by steepness so you immediately see which ramps tanks can climb vs impassable cliffs.",
        ),
        "Dächer mit emp_comm_restrict sperren" | "Restrict roofs with emp_comm_restrict" => pick(
            "Sperrt flache Haus- und Bunkerdächer automatisch gegen Commander-Gebäude, damit niemand unfaire Geschütztürme oder Kasernen aufs Dach baut.",
            "Automatically places invisible Commander build-restriction zones over flat building roofs to prevent unfair roof-turret or barracks exploits.",
        ),
        "VF mit emp_mine_restrict" | "VF with emp_mine_restrict" => pick(
            "Legt beim Platzieren einer Fahrzeugfabrik (VF) automatisch eine Minen-Sperrzone vor die Ausfahrt, damit Gegner frisch gebaute Panzer nicht vermienen können.",
            "Automatically places a mine-restriction zone in front of Vehicle Factory exits so enemies cannot mine-camp freshly spawned tanks.",
        ),
        "180 deg" => pick(
            "Punkt-Symmetrie (Drehung um 180°): Fairste Turnier-Spiegelung für gegenüberliegende Basen — dreht die Quell-Hälfte auf die andere Seite.",
            "180° Rotational Symmetry: Classic fair tournament layout for opposite corners — rotates the source half 180° onto the opposite side.",
        ),
        "Spiegel X" | "Mirror X" => pick(
            "Spiegelt eine Kartenhälfte links <-> rechts an der X=0-Mittellinie.",
            "Mirrors one half of the map left <-> right across the X=0 centerline.",
        ),
        "Spiegel Y" | "Mirror Y" => pick(
            "Spiegelt eine Kartenhälfte oben <-> unten an der Y=0-Mittellinie.",
            "Mirrors one half of the map north <-> south across the Y=0 centerline.",
        ),
        "BE <-> NF tauschen"
        | "Swap BE <-> NF"
        | "Auswahl BE <-> NF"
        | "Swap Selection BE <-> NF" => pick(
            "Wandelt beim Spiegeln (bzw. in der Auswahl) alle BE-Gebäude, Spawns, Flaggen und Team-Nummern automatisch in das passende NF-Gegenstück um (und umgekehrt).",
            "Automatically converts all Brenodi (BE) buildings, spawns, flags, and team IDs into their Northern Faction (NF) counterparts (and vice versa).",
        ),
        "Fix Sym (Ziel bereinigen)"
        | "Fix Sym (repair target)"
        | "Symmetrie anwenden"
        | "Symmetrie anwenden / Fix Sym"
        | "Apply Symmetry / Fix Sym" => pick(
            "Überträgt die Quell-Hälfte sauber auf die andere Kartenseite, sodass beide Seiten 100 % fair und symmetrisch sind (1 Schritt Rückgängig).",
            "Copies/repairs the target half from the source half so both sides end up 100% fair and symmetric (1-step Undo).",
        ),
        "8 Seeds prüfen" | "Sweep 8 Seeds" => pick(
            "Testet im Hintergrund 8 verschiedene Zufalls-Landschaften und bewertet sie nach Fairness, Fahrwegen und Sichtschutz zwischen den Basen.",
            "Evaluates 8 candidate terrain seeds automatically and ranks them by resource fairness, drivable routes, and base sightline cover.",
        ),
        "3D-Kamera -> emp_info_map_overview" | "3D Camera -> emp_info_map_overview" => pick(
            "Speichert den aktuellen Karten-Rahmen in das Übersichts-Objekt (emp_info_map_overview), damit Minimap, Sektoren (A1-E5) und Commander-Karte im Spiel exakt stimmen.",
            "Writes the active map bounds into emp_info_map_overview so the in-game minimap, sector grid (A1-E5), and spectator camera align accurately.",
        ),
        "Minimap speichern" | "Save minimap" => pick(
            "Erzeugt die fertige 1024x1024-Übersichtskarte (.vtf + .vmt) für Ladebildschirm, HUD-Radar und Commander-Ansicht direkt im Empires-Ordner.",
            "Exports the crisp 1024x1024 overview minimap (.vtf + .vmt) for the join screen, HUD radar, and Commander map directly into Empires.",
        ),
        "ef_baseswap" => pick(
            "Wenn aktiv, tauschen die beiden Teams in der zweiten Runde eines Server-Matches automatisch die Startbasen.",
            "When enabled, teams automatically swap starting bases for round 2 on servers.",
        ),
        "+1 Version"
        | "Release hochzählen (_a1 -> _a2)"
        | "Bump Release (_a1 -> _a2)"
        | "Release-Version +1"
        | "Bump Release +1" => pick(
            "Zählt den Dateinamen sauber hoch (z. B. _a1 -> _a2): Wichtig für Multiplayer-Server! Wenn du eine gleichnamige .bsp überschreibst, können Spieler wegen 'Map differs from server' nicht beitreten.",
            "Increments the map version suffix (e.g. _a1 -> _a2): Essential for servers! Releasing edits under an old filename causes 'Your map differs from the server' disconnects.",
        ),
        "FastDL .bsp.bz2 packen" | "Pack FastDL .bsp.bz2" => pick(
            "Erzeugt zusätzlich eine stark komprimierte .bsp.bz2-Datei für Web-FastDL-Server, damit Spieler deine Karte beim Beitreten viel schneller herunterladen.",
            "Also packages a compressed .bsp.bz2 file for HTTP FastDL servers so joining players download your map in a fraction of the time.",
        ),
        "Server-Release-Paket erzeugen" | "Build Server Release Bundle" => pick(
            "Schnürt alle Dateien synchron für einen Dedicated Server zusammen: Minimap (.vtf/.vmt), Briefing (.txt), Server-Regeln (.cfg), Ressourcenliste (.res) und optional .bsp.bz2.",
            "Bundles all files synchronously for a Dedicated Server: minimap (.vtf/.vmt), briefing (.txt), config (.cfg), resource manifest (.res), and optional .bsp.bz2.",
        ),

        // Assets, .mprefab, .glb, PBR, Propper++ Bake & BSP Rescue
        _ => pipeline_assets_rescue_tooltip(label, de),
    }
}

fn pipeline_assets_rescue_tooltip(label: &str, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    match label {
        ".mprefab" => pick(
            "Fertige 3D-Modell-Baukästen (aus Blender oder Asset-Forge) samt Texturen und Kollision — mit Live-Aktualisierung (Hot-Reload).",
            "Packaged 3D model prefabs (from Blender or Asset Forge) complete with textures and collision — supports instant live hot-reload.",
        ),
        ".glb" => pick(
            "3D-Modell-Import (.glb aus Blender): Übersetzt ein Blender-Modell samt Textur und Kollision automatisch in ein spielfertiges Source-Modell.",
            "Blender 3D Model Importer (.glb): Compiles a glTF/.glb model with its textures and collision directly into a Source Engine prop.",
        ),
        "PBR" => pick(
            "Eigene Wand-/Boden-Textur importieren: Macht aus normalen Bilddateien (Farbe, Höhe/Normalen, Rauheit) ein plastisch beleuchtetes Source-Material.",
            "Custom Brush Material Importer: Converts standard texture maps (color, height/normal, roughness) into a depth-lit Source brush material.",
        ),
        "Bake & Scale" => pick(
            "Blöcke in schnelle 3D-Modelle backen (spart das 8192-Block-Limit, jederzeit wieder in Blöcke zerlegbar!) und skalierte Modelle mit echter 1:1-Kollision backen.",
            "Bake detail brushes into 0-cost static models (reversible anytime!) and rebake scaled props so their physics collision matches their visual size 1:1.",
        ),
        "Hot-Reload" | "Veraltete neu laden" | "Reload Stale" => pick(
            "Lädt auf der Festplatte geänderte .mprefab-Modelle und Texturen sofort live im 3D-Fenster neu, ohne Mapire neu zu starten.",
            "Reloads updated .mprefab models and textures from disk live into the 3D viewport without restarting Mapire.",
        ),
        "VIS-Sealer" => pick(
            "Ersetzt einen groben Entwurfs-Bunker durch ein feines 3D-Modell, behält aber unsichtbare 16-HU-Sichtschutz-Wände (mit freien Türöffnungen!) für hohe FPS dahinter.",
            "Replaces a rough blockout structure with a detailed 3D model while keeping invisible 16-HU sight-sealing walls (leaving doorways open!) for high FPS.",
        ),
        "Valve 3-Basis $ssbump" => pick(
            "Empfohlener plastischer Licht-Modus für Stein, Ziegel und Felswände: Reagiert in Source aus jeder Lichtrichtung besonders räumlich ($ssbump).",
            "Recommended self-shadowed bump shading ($ssbump) for brick, concrete, and rock walls: gives rich directional depth from baked lights.",
        ),
        "DX9 Normalmap" => pick(
            "Klassische Normalmap für glatte Metall-, Technik- oder Fliesen-Oberflächen mit Glanz.",
            "Standard DirectX 9 normal map shading — best for smooth metal, tech panels, and glossy tiles.",
        ),
        "Normal-Y umkehren (OpenGL -> DX9)" | "Flip Normal-Y (OpenGL -> DX9)" => pick(
            "Aktivieren, wenn Dellen und Fugen auf einer aus Blender/OpenGL exportierten Normalmap falsch herum beleuchtet wirken (wie herausgedrückt statt vertieft).",
            "Enable if grooves on an OpenGL/Blender normal map look lit upside-down (Source/DirectX uses inverted green Y channel).",
        ),
        "Brushes backen" | "Bake Brushes" | "In Brushes zurückwandeln" | "Unbake to Brushes" => {
            pick(
                "Propper++: Fasst ausgewählte Detail-Blöcke zu einem einzigen schnellen 3D-Modell zusammen (0 Blöcke, 0 Server-Plätze) — oder wandelt es verlustfrei wieder in Blöcke zurück!",
                "Propper++: Bakes selected detail blocks into a single fast static model (0 brush/edict cost) — or unbakes it losslessly back into editable blocks!",
            )
        }
        "Auswahl 1:1 backen"
        | "Bake Selection 1:1"
        | "Alle skalierten Props backen"
        | "Bake All Scaled Props" => pick(
            "Wichtig bei vergrößerten/verkleinerten Modellen: Backt die Kollisionshülle passend zur neuen Größe neu, damit Kugeln und Spieler nicht an der alten Originalgröße hängenbleiben!",
            "Essential for resized props: Rebakes the model's physics collision hull to match its new visual scale so players and bullets collide accurately!",
        ),
        "BSP & Rescue" | "BSP -> VMF dekompilieren & öffnen" | "Decompile & Open BSP -> VMF" => {
            pick(
                "Öffnet eine fertig kompilierte .bsp-Spielkarte und wandelt sie wieder in eine bearbeitbare Karte mit Gelände, Modellen und eingebetteten Dateien zurück.",
                "Decompiles a compiled .bsp game map back into an editable project complete with terrain, props, overlays, and packed custom assets.",
            )
        }
        "1-Klick BSP-Rescue" | "1-Click BSP Rescue" => pick(
            "Repariert mit 1 Klick 7 typische Fehler alter oder dekompilierter Empires-Karten (schwarzer Horizont-Abstand, eingeklemmte Spawns, kaputte Baum-/Fels-Modelle, Mikro-Splitter).",
            "Fixes 7 common bugs in old or decompiled Empires maps in 1 click (black far-clip fog bug, stuck spawns, broken tree/cliff models, and micro-slivers).",
        ),
        "Power-4 -> Power-3" => pick(
            "Stuft überfeine Power-4-Geländekacheln sicher auf Power-3 herunter (Power-4 bringt Source-Multiplayer-Server bei Physik-Treffern zum Absturz!).",
            "Safely converts Power-4 terrain tiles to Power-3 (Power-4 displacements can crash Source multiplayer physics!).",
        ),
        "rockcliff Skin 0 -> 2" => pick(
            "Schaltet auf rockcliff_cluster-Felsen den defekten Skin 0 (flackert/schattiert falsch in Source) automatisch auf den sauberen Skin 2 um.",
            "Switches broken skin 0 on rockcliff_cluster models (corrupt $ssbump shading) to clean skin 2.",
        ),
        "Fog farz >= 49152" => pick(
            "Behebt den schwarzen Horizont-Fehler in Empires: Setzt die Sichtgrenze (farz) hoch genug, damit große Karten in der Ferne niemals schwarz abgeschnitten werden.",
            "Fixes the Empires black horizon cutoff bug by setting a safe positive fog far-clip plane (farz >= 49152) instead of -1.",
        ),
        "Spawns +8 HU" => pick(
            "Hebt im Boden steckende Spieler-Spawnpunkte leicht an, damit niemand beim Spawnen bewegungsunfähig im Fußboden festklemmt.",
            "Lifts embedded player spawn points slightly above the floor so spawning players never get stuck in geometry.",
        ),
        "Verbotene Props" | "Banned props" => pick(
            "Ersetzt bekannte defekte Modelle (z. B. kaputte Bäume/Palmen, die im Spiel unsichtbar verschwinden oder Fehler werfen) durch funktionierende Gegenstücke.",
            "Replaces known broken stock models (e.g. non-static palms or broken trees that vanish in-game) with safe working equivalents.",
        ),
        "Micro-Brushes" => pick(
            "Entfernt winzige kaputte Splitter-Blöcke (< 1 HU), die beim Dekompilieren alter Karten entstehen und Compiler-Fehler verursachen (echte dünne Wände bleiben geschützt).",
            "Removes tiny degenerate decompiler slivers (< 1 HU) that break compiling, while protecting real thin walls.",
        ),
        "sky_camera 1:1" => pick(
            "Gleicht die Nebel-Entfernungen der 3D-Skybox exakt 1:1 an den Hauptnebel der Karte an (verhindert harte Nebel-Kanten am Horizont).",
            "Syncs 3D skybox fog distances 1:1 with the main map fog controller (Source divides by scale internally, avoiding harsh horizon seams).",
        ),
        "Smart Rebase" | "Smart Rebase ausführen" | "Run Smart Rebase" => pick(
            "Verschiebt die gesamte Karte (samt Gelände, Bildern und Kameras) sicher zurück in die Mitte des erlaubten Source-Baubereichs (+/-16384 HU).",
            "Shifts the entire map (terrain, overlays, cameras, and objects together) cleanly back inside Source Engine's safe +/-16384 HU coordinate bounds.",
        ),
        ".nav & Server" | ".nav prüfen" | "Verify .nav" => pick(
            "Prüft das Laufwege-Netz (.nav) für KI-Bots (ob beide Basen verbunden sind) oder testet die Karte isoliert auf einem lokalen Dedicated Server mit Bots.",
            "Checks the AI bot navigation mesh (.nav) for base-to-base reachability or runs an isolated local Dedicated Server smoke test with bots.",
        ),
        "Bauplätze & Vorlagen" | "Build Sites & Templates" => pick(
            "Prüft live, wo Commander Gebäude platzieren können, setzt komplette NF/BE-Basen und richtet Commander-Schalter & Tarnfarben ein.",
            "Checks valid Commander building ground live, places complete NF/BE base setups, and configures Commander switches & biome camo.",
        ),
        "Fairness prüfen" | "Check Fairness" => pick(
            "Spiegelt eine Kartenhälfte fair für beide Teams (BE <-> NF) und prüft Ressourcen-Balance, Fahrzeiten und direkte Schusslinien von Basis zu Basis.",
            "Mirrors one half of the map fairly for both teams (BE <-> NF) and checks resource balance, travel times, and base-to-base sightlines.",
        ),
        "Karten-Optimierung" | "Map Optimization" => pick(
            "Macht große Karten schnell und flüssig: Automatische Sichtblocker in Bergen, Ausblend-Weiten für Modelle, Wasser-Diät und FPS-Bericht.",
            "Makes large maps compile and run fast: Automatic hill sight blockers, prop distance fades, buried water trimming, and 10-point FPS audit.",
        ),
        "Minimap & Veröffentlichen" | "Minimap & Publish" => pick(
            "Erstellt die fertige 1024x1024-Übersichtskarte (Minimap), Ticket-/Ressourcen-Regeln (.cfg), Kartenbeschreibung (.txt) und das Server-Paket.",
            "Builds the in-game 1024x1024 minimap, ticket/resource server config (.cfg), map briefing (.txt), and complete Dedicated Server bundle.",
        ),
        "Eigene Modelle & Texturen" | "Own Models & Textures" => pick(
            "Eigene 3D-Modelle aus Blender (.glb / .mprefab) und eigene Wandtexturen (PBR) importieren oder feine Detail-Blöcke in schnelle Modelle backen.",
            "Import custom 3D models from Blender (.glb / .mprefab), build custom PBR wall materials, or bake detail brushes into fast static props.",
        ),
        "Karte retten" | "Map Rescue" => pick(
            "Alte .bsp-Karten mit einem Klick wieder bearbeitbar machen, typische Schäden reparieren, die Karte in die Grenzen schieben und mit Bots testen.",
            "Turn old .bsp maps back into editable maps with one click, repair common damage, move a map back inside the limits, and test it with bots.",
        ),
        "Notizen in der Karte (M)" | "Map Notes (M)" => pick(
            "Schreibe farbige 3D-Notizen direkt an Stellen in der Karte und prüfe Änderungen des KI-Agenten vorab als Geister-Vorschau.",
            "Pin spatial 3D notes directly onto spots in the map and review AI agent edits as a translucent ghost preview before accepting.",
        ),
        "Alte Karte retten..." | "Rescue an Old Map..." => pick(
            "Wähle eine .bsp-Datei, ein GMod-Addon (.gma) oder eine Datei von Doom (.wad) oder Duke Nukem 3D (.grp, .map). Mapire macht daraus ein neues Projekt mit allem, was die Karte mitbringt, repariert es und baut es zur Probe. Die Datei bleibt unverändert.",
            "Choose a .bsp file, a GMod addon (.gma) or a file of Doom (.wad) or Duke Nukem 3D (.grp, .map). Mapire turns it into a new project with everything the map brings along, repairs it and builds it once as a test. The file is not changed.",
        ),
        "Gelände übernehmen" | "Bring back terrain" => pick(
            "Hügel und geformten Boden mit übernehmen.",
            "Bring back hills and shaped ground.",
        ),
        "Modelle übernehmen" | "Bring back props" => pick(
            "Fest stehende Modelle wie Bäume, Zäune und Felsen mit übernehmen.",
            "Bring back fixed models such as trees, fences and rocks.",
        ),
        "Aufkleber übernehmen" | "Bring back overlays" => pick(
            "Straßenspuren, Schilder und Flecken auf Boden und Wänden mit übernehmen.",
            "Bring back road marks, signs and stains on ground and walls.",
        ),
        "Eigene Texturen und Modelle übernehmen" | "Bring back own textures and models" => pick(
            "Holt alles heraus, was der Autor in die Datei gepackt hat.",
            "Takes out everything the author packed into the file.",
        ),
        "Gras zurückholen" | "Bring back grass" => pick(
            "Misst an der alten Karte, wo wie viel Gras stand, und sät es wieder genauso.",
            "Measures where the old map had how much grass and sows it again.",
        ),
        "Löcher abdichten" | "Seal holes" => pick(
            "Schließt feine Spalten zwischen Wänden und holt Objekte von draußen herein. Bleibt ein Loch, kommt ein geschlossener Kasten um die Karte.",
            "Closes fine gaps between walls and moves objects outside of them inside. If a hole remains, a closed box is put around the map.",
        ),
        "Karten aus anderen Spielen für Empires einrichten"
        | "Set up maps of other games for Empires" => pick(
            "Setzt Startpunkte, Kisten und Flaggen für beide Teams und ersetzt, was Empires nicht hat. Karten aus Empires bleiben, wie sie sind.",
            "Adds starts, crates and flags for both teams and replaces what Empires does not have. Maps made for Empires stay as they are.",
        ),
        "Kaputte Modelle ersetzen" | "Replace broken props" => pick(
            "Tauscht Modelle, die beim Bauen Fehler machen, gegen ein ähnliches. Gibt es keins, wird das Modell entfernt.",
            "Swaps props that cause errors for a similar one. Without one the prop is removed.",
        ),
        "Falsch beleuchtete Felsen beheben" | "Fix rocks with wrong light" => pick(
            "Gibt großen Felsen eine Oberfläche, die richtig beleuchtet wird.",
            "Gives big rocks a surface that is lit correctly.",
        ),
        "Winzige Blockreste entfernen" | "Remove tiny leftover blocks" => pick(
            "Entfernt Splitter unter einer Einheit, die man nicht sieht, die aber Fehler machen.",
            "Removes splinters below one unit that nobody sees but that cause errors.",
        ),
        "Schwarzes Bild in der Ferne verhindern" | "Prevent a black distance" => pick(
            "Sorgt dafür, dass große Karten in der Ferne nicht schwarz abgeschnitten werden. Der Nebel sieht danach aus wie vorher.",
            "Keeps big maps from being cut off in black far away. The fog looks the same as before.",
        ),
        "Nebel des Himmels angleichen" | "Match the fog of the sky" => pick(
            "Der Nebel im Hintergrund bekommt dieselben Werte wie der auf der Karte.",
            "The fog of the background gets the same values as the fog of the map.",
        ),
        "Festhängende Startpunkte befreien" | "Free stuck spawn points" => pick(
            "Hebt Startpunkte an, die im Boden oder in Modellen stecken.",
            "Lifts spawn points that are stuck in the ground or in props.",
        ),
        "Gelände gröber machen (spart Leistung)" | "Make terrain coarser (saves performance)" => {
            pick(
                "Nur einschalten, wenn die Karte ruckelt: Bäume und Felsen können danach etwas schweben.",
                "Only turn this on if the map stutters: trees and rocks may float a little afterwards.",
            )
        }
        "Schäden suchen" | "Look for Damage" => pick(
            "Sucht in der offenen Karte nach typischen Schäden. Geändert wird noch nichts.",
            "Looks for common damage in the open map. Nothing is changed yet.",
        ),
        "Alles reparieren" | "Repair All" => pick(
            "Repariert alles, was die Suche gefunden hat. Mit Strg+Z geht es zurück.",
            "Repairs everything the search found. Ctrl+Z takes it back.",
        ),
        "Nur das reparieren" | "Repair Only This" => pick(
            "Repariert nur diese eine Sorte Schaden. Mit Strg+Z geht es zurück.",
            "Repairs only this kind of damage. Ctrl+Z takes it back.",
        ),
        "Zur Mitte (0,0)" | "To Center (0,0)" => pick(
            "Schiebt den Mittelpunkt der gesamten Karte sauber auf den Ursprung (X=0, Y=0).",
            "Centers the entire map cleanly around the world origin (X=0, Y=0).",
        ),
        "In Limit (16352)" => pick(
            "Verschiebt die Karte nur genau so weit wie nötig, damit keine Ecke über die sichere Source-Grenze (+/-16352 HU) hinausragt.",
            "Shifts the map by the smallest offset needed to bring every corner safely inside Source's +/-16352 HU coordinate limit.",
        ),
        "16 HU Raster" | "16 HU Grid" => pick(
            "Rundet die Verschiebung auf volle 16er-Rasterschritte, damit alle Wände perfekt auf dem Bauraster bleiben.",
            "Rounds the shift offset to clean 16-HU grid steps so all walls stay aligned to the build grid.",
        ),
        "Z beibehalten" | "Keep Z" => pick(
            "Zentriert nur links/rechts und vorn/hinten (X/Y) und lässt alle Höhen (Z) exakt unverändert.",
            "Centers horizontally (X/Y) only while keeping all vertical elevations (Z) untouched.",
        ),
        "Source 52.49" => pick(
            "Figuren-/Charakter-Maßstab (1 Meter in Blender = 52.49 Source-Einheiten, passend zu 1.80 m Soldatenhöhe).",
            "Character/player scale (1 Blender meter = 52.49 Source units, matching soldier eye/body proportions).",
        ),
        "Metric 39.37" | "Arch 39.37" => pick(
            "Architektur-/Meter-Maßstab (1 Meter in Blender = 39.37 Zoll / Source-Einheiten).",
            "Architectural metric scale (1 Blender meter = 39.37 inches / Source units).",
        ),
        "UCX_*" => pick(
            "Nutzt eigene Kollisions-Hüllen namens UCX_* aus deiner Blender-Datei für exakte Physik.",
            "Uses custom collision meshes named UCX_* inside your Blender file for exact physics.",
        ),
        "Auto-Convex" => pick(
            "Berechnet automatisch eine passende konvexe Kollisions-Hülle um das 3D-Modell.",
            "Automatically computes a clean convex collision hull around the 3D model.",
        ),
        "Clip-Brushes" => pick(
            "Erzeugt statt Modell-Physik unsichtbare Kollisions-Blöcke passend zum Modell.",
            "Generates invisible clip brushes matching the model instead of embedded .phy collision.",
        ),
        "-X" | "+X" | "-Y" | "+Y" => pick(
            "Wählt, welche Kartenhälfte als Bau-Vorlage dient und auf die gegenüberliegende Hälfte übertragen wird.",
            "Selects which half of the map acts as the master source copied onto the opposite side.",
        ),
        "Small" | "Med" | "HE" | "Ranged" => pick(
            "Empires-Artillerie-Geschütztyp wählen, um im 3D-Fenster live die maximale Schussreichweite (Reichweiten-Ring) zu prüfen.",
            "Select Empires artillery cannon tier to preview its firing range arc in 3D (checks base-to-base shelling risk).",
        ),
        _ => None,
    }
}
