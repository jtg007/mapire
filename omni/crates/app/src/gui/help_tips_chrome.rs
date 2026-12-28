//! Beginner-friendly tooltips for Top Bar, Left Dock, Viewport HUD, Selection Mode Bar,
//! Overlays, Starter/Settings, Context Menu, Agent/Playtest, Guardian, Compile & Asset Pickers.

pub(crate) fn chrome_tooltip(label: &str, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    match label {
        // Top Bar & Status Bar
        "Projekt" | "Project" => pick(
            "Projekt-Menü: Neue Startkarte anlegen, .vmf- oder .mapire-Karte öffnen, speichern oder exportieren. Ein gelber Punkt zeigt ungespeicherte Änderungen.",
            "Project menu: Create a starter map, open a .vmf or .mapire map, save, or export. An orange dot indicates unsaved changes.",
        ),
        "Zurück" | "Undo" => pick(
            "Letzten Bauschritt rückgängig machen (Strg+Z).",
            "Undo the last editing step (Ctrl+Z).",
        ),
        "Vor" | "Redo" => pick(
            "Rückgängig gemachten Schritt wiederherstellen (Strg+Y).",
            "Redo the previously undone step (Ctrl+Y).",
        ),
        "Befehl, Objekt oder Vorlage suchen..." | "Search commands, prefabs, or entities..." => {
            pick(
                "Schnellsuche (Strg+K): Tippe einen Befehl, ein Werkzeug, ein Gebäude oder einen Objektnamen, um sofort dorthin zu springen.",
                "Quick Search (Ctrl+K): Type any tool, command, building, or object name to run or jump to it immediately.",
            )
        }
        "Play" | "Play  F9" => pick(
            "Karte übersetzen (kompilieren) und direkt in Empires zum Ausprobieren starten (F9). Über den Pfeil daneben wählst du schnelle Test- oder volle Licht-Profile.",
            "Compile the map and launch it directly in Empires to test (F9). Click the arrow next to it for fast test or full lighting profiles.",
        ),
        "Stopp" | "Kompilierung abbrechen" | "Cancel Compile" => pick(
            "Laufende Karten-Übersetzung sofort sauber abbrechen.",
            "Cleanly stop the currently running map compile.",
        ),
        "Agent" => pick(
            "KI-Assistent (MCP): Zeigt, ob ein verbundener KI-Agent gerade mitbaut. Hier kannst du ihn pausieren, seinen letzten Schritt zurücknehmen oder 3D-Kreide nutzen.",
            "AI Assistant (MCP): Shows whether a connected AI agent is helping build. Click to pause, undo its last step, or toggle 3D Chalk notes.",
        ),
        "? Tasten" | "? Shortcuts" => pick(
            "Zeigt die Übersicht aller Tastenkürzel und Maus-Steuerungen (?) und lässt dich zwischen Mapire-, Hammer- und Blender-Tasten wechseln.",
            "Opens the keyboard & mouse shortcut cheat sheet (?) and lets you switch between Mapire, Hammer, and Blender key layouts.",
        ),
        "DE" | "EN" => pick(
            "Sprache der gesamten Oberfläche sofort zwischen Deutsch (DE) und Englisch (EN) umschalten.",
            "Switch the entire editor interface immediately between English (EN) and German (DE).",
        ),
        "Schließen" | "Close" | "X" => {
            pick("Dieses Fenster schließen (Esc).", "Close this panel (Esc).")
        }

        // Left Dock: 7 Primary Tools
        "Auswahl" | "Select" => pick(
            "Auswählen & Bewegen (V): Objekte anklicken, am Pfeil-Kreuz ziehen, an den Kasten-Griffen strecken oder mit R um 90° drehen.",
            "Select & Move (V): Click objects, drag gizmo arrows, stretch block handles directly, or press R to rotate 90°.",
        ),
        "Block" => pick(
            "Block-Werkzeug (B): Wähle Wand, Boden, Block oder einen kompletten dichten Raum und ziehe ihn mit gedrückter linker Maustaste im 3D-Fenster auf.",
            "Block Tool (B): Pick Wall, Floor, Block, or a complete sealed Room and drag with the left mouse button in the 3D view.",
        ),
        "Schnitt" | "Clip" => pick(
            "Schneiden (X): Klicke zwei Punkte an, um ausgewählte Blöcke wie mit einer Säge schräg durchzuschneiden (z. B. für Dächer oder Rampen). Enter schneidet.",
            "Clip / Slice (X): Click two points to slice selected blocks along an angled plane (great for roofs or ramps). Press Enter to apply.",
        ),
        "Objekt" | "Entity" | "Object" => pick(
            "Objekt & Modell (E) / Ganzer-Block-Modus (4): Platziere 3D-Modelle (Bäume, Felsen, Deckung), Lampen, Türen, Flaggen, Basen, Sounds oder Wandbilder per Klick.",
            "Entity & Prop Tool (E) / Whole-Object Mode (4): Click in 3D to place models (trees, rocks, cover), lights, doors, flags, base buildings, sounds, or decals.",
        ),
        "Maß" | "Measure" => pick(
            "Maßband & Durchfahrts-Prüfer (C): Miss Abstände in Einheiten und Metern und prüfe live, ob ein Soldat oder schwerer Panzer durch ein Tor passt.",
            "Tape Measure & Clearance Gauge (C): Measure distances in units and meters and check whether infantry or a Heavy Tank fits through a passage.",
        ),
        "Gelände" | "Terrain" => pick(
            "Gelände-Pinsel (T): Hebe und glätte Hügel, male Gras/Fels-Übergänge oder ziehe Wälder, Felsen, Straßen und Flüsse direkt mit der Maus.",
            "Terrain Brush (T): Raise and smooth hills, paint grass/rock blends, or brush forests, rocks, roads, and rivers directly with the mouse.",
        ),
        "Zonen" | "Zones" => pick(
            "Zonen-Werkzeug (Z): Ziehe unsichtbare Spielzonen auf — z. B. Spieler-Sperren, Commander-Bauverbote auf Dächern, Fahrzeug-Reparaturflächen oder Bot-Wege.",
            "Zones Tool (Z): Draw invisible gameplay volumes — player barriers, commander roof restrictions, vehicle repair pads, damage zones, or bot routes.",
        ),

        // Left Dock: Tabs, Mode Switches & Footer
        "Bauen" | "Build" => pick(
            "Bau-Katalog: Materialien, 3D-Modelle, Spielobjekte, fertige Bausteine (Hütte, Tor, Formen) und Landschafts-Generator.",
            "Build catalog: Materials, 3D models, game objects, ready-made prefabs (hut, gate, shapes), and the landscape generator.",
        ),
        "Welt" | "World" => pick(
            "Welt & Atmosphäre (oder Block zurück in normale Welt-Wand wandeln): Sonnenlicht, Himmel, Straßen/Wasser, Empires-Bauraster, Balance-Prüfung, Optimierung & Probespiel.",
            "World & Atmosphere (or convert brush entity back into normal world wall): Sun/sky presets, roads/water, Empires build grid, balance checks, optimization & playtest.",
        ),
        "Szene" | "Scene" => pick(
            "Objektliste & Ebenen: Alle Blöcke und Objekte der Karte durchsuchen, auswählen oder nach Gruppen (Visgroups) ein- und ausblenden.",
            "Scene Outliner & Layers: Search, select, or hide/isolate any block or object in the map, organized by list or visibility layers (Visgroups).",
        ),
        "Fläche" | "Face" => pick(
            "Einzelne Fläche bearbeiten (3): Wählt nur eine Seite eines Blocks aus, um deren Textur zu ändern oder die Wand herauszuziehen.",
            "Single-Face Mode (3): Selects one side of a block to change its texture or pull/extrude just that wall.",
        ),
        "Material" | "Materials" => pick(
            "Oberflächen-Materialien (Beton, Wand, Holz, Metall, Natur) für neue oder ausgewählte Blöcke wählen.",
            "Pick surface materials (concrete, wall, wood, metal, nature) for new or selected blocks.",
        ),
        "Props / Obj." | "Props / Ent." => pick(
            "3D-Modelle (Props), Spielobjekte, Sounds/Partikel und Wandbilder zum Platzieren auswählen.",
            "Browse 3D models (props), gameplay objects, sounds/particles, and surface decals to place.",
        ),
        "Vorlagen" | "Prefabs" => pick(
            "Fertige Bausteine (Hütte, Tor, Formen, eigene Vorlagen) und den Landschafts-Generator einblenden.",
            "Show ready-made building blocks (hut, tank gate, shapes, saved prefabs) and the landscape generator.",
        ),
        "Assets & Protokoll" | "Asset Shelf & Log" => pick(
            "Untere Leiste ein-/ausklappen (Tab): Großer Material-/Modell-Browser und das Live-Protokoll beim Kompilieren.",
            "Toggle bottom drawer (Tab): Wide material/model browser and the live compiler log output.",
        ),
        "Props (.mdl)" | "Props" => pick(
            "Statische und bewegliche 3D-Modelle (Bäume, Felsen, Zäune, Kisten, Gebäude-Teile) aus Empires und eigenen Paketen.",
            "Static and dynamic 3D models (trees, rocks, fences, crates, structure pieces) from Empires and custom packs.",
        ),
        "Texturen" | "Textures" => pick(
            "Wand-, Boden-, Dach- und Natur-Oberflächen zum Bauen und Texturieren.",
            "Wall, floor, roof, and nature surface textures for building and painting.",
        ),
        "Objekte" | "Entities" => pick(
            "Funktions-Objekte fürs Spiel: Lichter, Türen, Spawnpunkte, Commander, Flaggen, Ressourcenpunkte und Auslöser.",
            "Functional game objects: lights, doors, spawn points, commanders, capture flags, resource nodes, and triggers.",
        ),
        "Protokoll" | "Log" => pick(
            "Zeigt die Ausgaben und Fortschritte beim Übersetzen (Kompilieren) der Karte.",
            "Shows live progress and diagnostic messages while compiling the map.",
        ),

        // Viewport Floating Pill & Selection Hybrid Mode Bar
        "Textur" | "Textured" | "Schattiert" | "Shaded" | "Drahtgitter" | "Wireframe" => pick(
            "Darstellungs-Modus im 3D-Fenster umschalten: Mit Texturen, neutral grau schattiert (gut für Proportionen) oder als durchsichtiges Drahtgitter.",
            "Cycle 3D shading mode: Full textures, clean grey shaded geometry (great for checking proportions), or see-through wireframe.",
        ),
        "Box" => pick(
            "Box-Modus: Ziehe das Objekt an den Pfeilen oder strecke Wände und Decken direkt an den 6 Seiten-Punkten des Rahmens.",
            "Box Cage Mode: Move via arrows or stretch walls/floors directly using the 6 face handles on the bounding box.",
        ),
        "Drehen" | "Rotate" => pick(
            "Dreh-Ringe (Umschalt+R): Objekt frei um die rote (X), grüne (Y) oder blaue (Z) Achse drehen. Mit R drehst du schnell um 90°.",
            "Rotation Rings (Shift+R): Rotate freely around the red (X), green (Y), or blue (Z) axis. Press R for an instant 90° turn.",
        ),
        "Ecken 1" | "Verts 1" => pick(
            "Ecken verformen (1): Ziehe einzelne Eckpunkte eines Blocks, um Schrägen, Keile oder Felsen zu formen (bleibt automatisch gültig/konvex).",
            "Vertex Deform (1): Drag individual block corners to shape wedges, slopes, or rock forms (automatically kept valid/convex).",
        ),
        "Kanten 2" | "Edges 2" => pick(
            "Kanten verformen (2): Ziehe eine ganze Kante eines Blocks z. B. für ein schräges Pult- oder Satteldach nach oben oder unten.",
            "Edge Deform (2): Drag a block edge up, down, or sideways — ideal for pitched roofs and ramps.",
        ),
        "Fläche 3" | "Face 3" => pick(
            "Flächen-Modus (3): Einzelne Wand- oder Dachfläche anklicken, um ihre Textur anzupassen oder sie als neuen Block herauszuziehen.",
            "Face Mode (3): Click a single wall or roof surface to adjust its texture or extrude a new connected block.",
        ),
        "Boden G" | "Ground G" => pick(
            "Auf Boden setzen (G): Setzt die Auswahl exakt auf den darunterliegenden Boden oder Hügel (mit passender Empires-Starthöhe für Spawns & Gebäude).",
            "Snap to Ground (G): Drops the selection cleanly onto the floor or terrain below (using verified Empires ground offsets for spawns & buildings).",
        ),
        "Spiegeln" | "Flip X" => pick(
            "Spiegelt die Auswahl horizontal an ihrer eigenen Mitte (inkl. Türen, Winkeln und Texturen).",
            "Mirrors the selection horizontally across its own center (updating angles, door directions, and textures).",
        ),
        "Tie" | "An Entity" | "Tie to Entity" => pick(
            "Block eine Funktion geben (Strg+T): Macht aus normalen Mauer-Blöcken z. B. eine bewegliche Tür, eine Einnehm-Zone, eine Sperre oder ein feines Detail-Bauteil (func_detail).",
            "Tie Block to Function (Ctrl+T): Turns plain blocks into a moving door, capture zone, trigger, barrier, or fine detail piece (func_detail).",
        ),
        "Aktionen" | "Ops" => pick(
            "Block-Werkzeuge: Raum mit 1 Klick aushöhlen, Tür-/Fensterloch ausstanzen, Blöcke verschmelzen, ausrichten oder gleichmäßig verteilen.",
            "Block Operations: Hollow a solid into a room in 1 click, punch door/window openings, merge blocks, align edges, or distribute evenly.",
        ),
        "UV" | "Flächen-Editor" | "Face Edit Sheet" => pick(
            "Oberflächen- & Textur-Editor (Umschalt+A): Textur skalieren, verschieben, drehen, nahtlos um Ecken wickeln und Schatten-Schärfe einstellen.",
            "Surface & Texture Editor (Shift+A): Scale, shift, rotate, wrap textures seamlessly around corners, and tune shadow sharpness.",
        ),

        // Build Cards, Scene, Visgroups, Browsers, Guardian & Compile
        _ => chrome_extra_tooltip(label, de),
    }
}

fn chrome_extra_tooltip(label: &str, de: bool) -> Option<&'static str> {
    let pick = |d: &'static str, e: &'static str| Some(if de { d } else { e });
    match label {
        "Dichte Hütte" | "Sealed Hut" => pick(
            "Fügt eine sofort spielfertige, geschlossene Hütte mit funktionierender Tür, Fenster und Satteldach am Blickpunkt ein.",
            "Places a ready-to-play enclosed hut with a working sliding door, window, and pitched roof where you are looking.",
        ),
        "Panzer-Tor" | "Heavy Tank Gate" => pick(
            "Fügt ein Tor ein, das breit und hoch genug für die größten Empires-Panzer (Heavy Tank) ist.",
            "Places an armored gate wide and tall enough for the largest Empires Heavy Tanks to drive through.",
        ),
        "Ressourcenpunkt" | "Resource Node" => pick(
            "Fügt einen kompletten Empires-Rohstoffpunkt samt passendem Boden-Modell ein, auf dem Teams eine Raffinerie bauen können.",
            "Places a paired Empires resource node and ground prop where teams can build a Refinery.",
        ),
        "Formen & Bau-Rezepte" | "Shapes & Recipes" => pick(
            "Öffnet den Generator für Bögen, Tunnel, Zylinder, Keile, Treppen (mit glatter Lauf-Rampe), Brücken, Bunker und Schott-Tore.",
            "Opens the generator for arches, tunnels, cylinders, wedges, stairs (with smooth walk ramp), bridges, bunkers, and blast gates.",
        ),
        "Alpengelände + Straße" | "Alpine Terrain + Road" => pick(
            "Erzeugt mit 1 Klick ein natürlich geformtes Hügel-Gelände mit Panzerstraße und Bewuchs zum Ausprobieren.",
            "Generates natural eroded hill terrain with a tank-friendly road and vegetation in 1 click.",
        ),
        "Liste" | "List" => pick(
            "Zeigt alle Blöcke und Objekte der Karte als durchsuchbare Liste.",
            "Shows every block and object in the map as a searchable flat list.",
        ),
        "Visgroups" => pick(
            "Sichtbarkeits-Ebenen (wie Layer im Zeichenprogramm): Blende z. B. Hilfsblöcke, Bäume, Lichter oder eigene Baugruppen im Editor ein und aus.",
            "Visibility Layers: Show or hide categories like helper blocks, trees, lights, triggers, or your own custom groups while editing.",
        ),
        "Ausblenden" | "Hide" => pick(
            "Blendet die aktuelle Auswahl im Editor vorübergehend aus (Taste H), damit du dahinter weiterbauen kannst. Im Spiel bleibt alles da!",
            "Temporarily hides selected objects in the editor view (H) so you can see and build behind them. They still export to the game!",
        ),
        "Isolieren" | "Isolate" => pick(
            "Zeigt nur noch die aktuelle Auswahl und blendet den Rest vorübergehend aus (Umschalt+H).",
            "Shows only your current selection and temporarily hides everything else (Shift+H).",
        ),
        "Alle" | "All" | "Alles einblenden" | "Show All Hidden" => pick(
            "Alle Kategorien anzeigen bzw. ausgeblendete Objekte wieder sichtbar machen (Alt+H).",
            "Show all categories or unhide all hidden objects (Alt+H).",
        ),
        "Entity-Bericht" | "Entity Report" => pick(
            "Gesamtliste aller Objekte der Karte: Nach Typ, Eigenschaft oder Server-Verbrauch filtern und viele Objekte gleichzeitig ändern.",
            "Master table of all objects in the map: Filter by class, property, or server budget cost and batch-edit many objects at once.",
        ),
        "Statisch" | "Static" => pick(
            "Unbewegliches Deko-Modell (prop_static): Kostet 0 Server-Plätze (Edicts) und ist am schnellsten für Bäume, Felsen, Zäune und Wände.",
            "Non-moving scenery model (prop_static): Costs 0 networked server slots (Edicts) — best and fastest for trees, rocks, fences, and details.",
        ),
        "Dynam." | "Dynamic" => pick(
            "Bewegliches oder animiertes Modell (prop_dynamic): Kann per Auslöser ein-/ausgeblendet oder bewegt werden, belegt aber 1 Server-Platz (Edict).",
            "Animated or toggleable model (prop_dynamic): Can move, animate, or hide via triggers, but uses 1 networked server slot (Edict).",
        ),
        "Audio/VFX" => pick(
            "Geräusche (Sounds), Umgebungs-Klangwelten (Wind, Halle, Kampf) und Partikel-Effekte (Rauch, Funken, Regen) mit Live-Vorschau.",
            "Point sound effects, ambient area soundscapes (wind, hall, battle), and particle effects (smoke, sparks, rain) with live 3D preview.",
        ),
        "Decals" => pick(
            "Bilder auf Flächen: Schilder, Markierungen, Risse, Schmutz oder Straßenlinien wie Aufkleber direkt auf Wände und Böden kleben.",
            "Surface Stickers (Overlays & Decals): Place signs, markings, cracks, grime, or road stripes directly onto walls and floors.",
        ),
        "Sounds" => pick(
            "Einzelne Geräuschquelle an einem Punkt (z. B. Generator-Brummen, Alarm, Sirene oder Türgeräusch).",
            "Single point sound source (e.g. generator hum, alarm, siren, or machinery).",
        ),
        "Klangwelten" | "Soundscapes" => pick(
            "Raum-Atmosphäre (env_soundscape): Wechselt automatisch Hintergrund-Geräusche und Hall, sobald ein Spieler den Bereich betritt (z. B. draußen Wind, drinnen Bunker-Hall).",
            "Area Ambient Audio (env_soundscape): Automatically crossfades background audio and room reverb when a player enters (e.g. windy outdoors vs echoing bunker).",
        ),
        "Partikel" | "Particles" => pick(
            "Visuelle Effekte aus Empires (Rauch, Feuer, Funken, Dampf, Regen) mit echter 3D-Vorschau.",
            "Visual particle effects from Empires (smoke, fire, sparks, steam, rain) with live 3D preview.",
        ),
        "16p" | "32p" | "48p" | "64p" => pick(
            "Ziel-Spielerzahl für Empires: Reserviert genug freie Server-Plätze, damit im Gefecht noch viele Panzer, Türme und Mauern gebaut werden können (64p = voller Server).",
            "Target Empires server size: Reserves enough free engine slots so teams can build plenty of tanks, turrets, and walls mid-match (64p = full server).",
        ),
        "Nur VBSP" | "VBSP Only" => pick(
            "Sekunden-Schnelltest (nur Geometrie): Prüft, ob die Karte dicht ist, ohne langes Sicht- und Licht-Berechnen.",
            "Geometry-only check in seconds: Verifies the map is watertight without waiting for visibility or lighting.",
        ),
        "Schnell" | "Fast" => pick(
            "Schneller Testlauf zum Probespielen: Grobe Sicht- und Lichtberechnung in wenigen Sekunden.",
            "Fast test build for gameplay checks: Coarse visibility and quick lighting in seconds.",
        ),
        "Final LDR+HDR" => pick(
            "Fertige Veröffentlichungs-Qualität: Volle Sicht-Optimierung und sauberes Licht für alle Grafikeinstellungen (LDR + HDR). Dauert länger.",
            "Release quality: Full visibility optimization and high-quality baked lighting for both standard (LDR) and HDR game settings.",
        ),
        "Nur Cordon" | "Cordon Only" => pick(
            "Übersetzt nur den markierten Ausschnitt-Kasten (Cordon-Box) — ideal, um einen einzelnen Bunker auf einer riesigen Karte in Sekunden im Spiel zu testen.",
            "Compiles only the cropped Cordon Box region — ideal for testing one bunker on a huge map in seconds.",
        ),
        "Auto-Pakfile (Custom & Skybox)" => pick(
            "Packt eigene Texturen, Modelle und Himmel automatisch direkt in die fertige .bsp-Kartendatei ein, damit andere Spieler keine rosa-schwarzen Fehler sehen.",
            "Automatically embeds custom textures, models, and skyboxes inside the compiled .bsp file so other players never see missing pink/black checkerboards.",
        ),
        "Entity-Hotpatch (< 1 s)" => pick(
            "Blitz-Update ohne Neu-Kompilieren: Wenn du seit dem letzten Lauf nur Objekte, Lichter, Spawns oder Logik (keine Wände/Gelände) geändert hast, wird die .bsp in unter 1 Sekunde aktualisiert!",
            "Instant < 1 s BSP update: When only objects, spawns, or logic changed (no wall/terrain edits), updates the existing .bsp without re-running compilers!",
        ),
        "Cordon-Box" | "Cordon bearbeiten" | "Edit Cordon" => pick(
            "Ausschnitt-Kasten (Cordon): Begrenzt den Test-Compile auf einen ziehbaren 3D-Bereich und schließt ihn automatisch dicht ab.",
            "Cordon Test Box: Crops test compiles to a draggable 3D box and seals its sides automatically for quick local testing.",
        ),
        ".prt-Portale anzeigen" | "Show .prt Portals" => pick(
            "Zeigt nach einem Compile die berechneten Sicht-Kammern (Portale) als blaue Linien im 3D-Bild — viele winzige Splitter verraten, welche Deko-Blöcke lieber func_detail sein sollten.",
            "Displays compiled visibility chambers (portals) in 3D — dense clusters of tiny splits reveal detail blocks that should be tied to func_detail.",
        ),
        "Entwurf" | "Draft" => pick(
            "Schnellstes Licht zum Testen ohne weiche Schatten.",
            "Fastest draft lighting for quick tests without soft shadows.",
        ),
        "Standard" => pick(
            "Ausgewogenes Standard-Licht für normale Testläufe.",
            "Balanced default lighting quality (or default Empires ruleset).",
        ),
        "AAA-Licht" | "AAA Light" => pick(
            "Hochwertiges weiches Licht mit feinen Modell-Schatten und sanfter Ecken-Abdunkelung (Ambient Occlusion).",
            "High-quality soft bounce lighting with detailed prop shadows and subtle corner shading (Ambient Occlusion).",
        ),
        "Ultra" => pick(
            "Maximale Licht- und Schattenqualität für das finale Release (höchste Rechenzeit).",
            "Maximum baked lighting and shadow fidelity for final map releases (longest compile time).",
        ),
        "Manuell" | "Manual" => pick(
            "Behält deine eigenen Werte unverändert bei, ohne automatische Anpassung.",
            "Keeps your manual settings untouched without automatic presets.",
        ),
        "64p Perf" => pick(
            "Spart Grafikspeicher und Dateigröße auf großen 64-Spieler-Karten durch etwas weichere Schatten auf Dächern und weiten Flächen.",
            "Saves memory and file size on large 64-player maps by using slightly softer shadow grids on roofs and wide open terrain.",
        ),
        "AAA-Budget" | "AAA-Stufe" | "AAA Tier" | "Ausgewogen" | "Balanced" => pick(
            "Scharfe Schatten im Spielbereich der Spieler, sparsam auf Dächern und fernen Hängen — beste Wahl für fast alle Karten.",
            "Crisp shadows where players walk, efficient on roofs and distant slopes — recommended for almost all maps.",
        ),
        "Scharf" | "Sharp" | "Crisp" => pick(
            "Extra scharfe Schattenkanten für kleine Innenräume oder Vorzeige-Gebäude (vergrößert die .bsp-Datei).",
            "Extra-sharp shadow edges for compact interiors or hero structures (increases .bsp file size).",
        ),
        "Empires-Ordner wählen" | "Choose Empires folder" => pick(
            "Wähle deinen Empires-Installationsordner in Steam (meist .../Steam/steamapps/common/Empires), damit Mapire alle Texturen, Modelle und das Spiel findet.",
            "Select your Steam Empires folder (usually .../Steam/steamapps/common/Empires) so Mapire can load textures, models, and launch the game.",
        ),
        "Compiler-Ordner wählen" | "Choose compiler folder" => pick(
            "Wähle den Ordner mit den Karten-Übersetzern (vbsp, vvis, vrad oder die schnelleren Tools++-Programme vbsp++, vvis++, vrad++).",
            "Select the folder containing the map compilers (vbsp, vvis, vrad, or the faster Tools++ binaries vbsp++, vvis++, vrad++).",
        ),
        "Expertenwerkzeuge im Welt-Tab zeigen" | "Show expert tools in the World tab" => pick(
            "Blendet im Welt-Tab fortgeschrittene Profi-Werkzeuge direkt ein (Entity-Bericht, I/O-Prüfung, .mprefab/PBR-Import, BSP-Reparatur & Server-Tests).",
            "Shows advanced studio tools directly in the World tab (Entity Report, I/O Audit, .mprefab/PBR pipeline, BSP Rescue & Server smoke tests).",
        ),
        "Gelände neu würfeln" | "Shuffle terrain" | "Zufall" | "Random" => pick(
            "Würfelt eine neue Zufallszahl (Seed) für eine andere Verteilung von Bergen, Tälern und Wegen.",
            "Picks a new random seed number for a fresh variation of hills, valleys, and routes.",
        ),
        "Karte erstellen" | "Create map" => pick(
            "Erzeugt die gewählte Startkarte komplett mit Himmel, Licht, Nebel, beiden Team-Basen und Rohstoffpunkten — sofort bereit zum Bauen und Spielen (F9).",
            "Creates the chosen starter map complete with sky, sun, fog, both team bases, and resource nodes — immediately ready to edit and play (F9).",
        ),
        "Geistervorschau vor Übernahme" | "Ghost preview before apply" => pick(
            "Zeigt Änderungen des KI-Agenten zuerst halbtransparent in Hellblau/Rot im 3D-Fenster, sodass du sie prüfen und annehmen oder verwerfen kannst.",
            "Stages AI agent edits as a translucent cyan/red 3D preview first so you can inspect and accept or discard them.",
        ),
        "Übernehmen" | "Accept" | "Apply" => pick(
            "Änderung bzw. Vorschau übernehmen (kann jederzeit mit Strg+Z rückgängig gemacht werden).",
            "Apply this change or preview (can always be undone with Ctrl+Z).",
        ),
        "Verwerfen" | "Discard" => pick(
            "Vorschau oder ungespeicherte Änderung verwerfen.",
            "Discard the preview or unsaved changes.",
        ),
        "3D-Kreide (M)" | "3D Chalk (M)" | "3D-Kreide aktiv (M)" | "3D Chalk active (M)" => pick(
            "3D-Notizen (Taste M): Setze farbige Punkte, Rahmen oder Pfeile mit Text direkt in die 3D-Welt — für dich selbst oder als Arbeitsauftrag an den KI-Agenten (erscheint nicht im Spiel).",
            "3D Chalk Notes (M): Place colored pins, boxes, or arrows with text in 3D space — for yourself or as spatial instructions for the AI agent (never exported to the game).",
        ),
        "Sonnenschatten" | "Sun Shadows" => pick(
            "Echtzeit-Sonnenschatten aus Richtung der Karten-Sonne direkt im 3D-Editor anzeigen.",
            "Render live directional sun shadows in the 3D editor viewport.",
        ),
        "Live-Lichter" | "Live Lights" => pick(
            "Beleuchtung von platzierten Lampen und Scheinwerfern live im 3D-Editor anzeigen.",
            "Preview illumination from placed point lights and spotlights live in the 3D viewport.",
        ),
        "3D-Skybox" => pick(
            "Zeigt die weit entfernte Hintergrund-Landschaft (1:16 Miniatur-Außenwelt rund um die Karte) nahtlos in Originalgröße im 3D-Fenster.",
            "Renders the distant 3D skybox backdrop (1:16 miniature outer world) seamlessly at full scale around the map.",
        ),
        "F5 Infanterie" | "F5 Infantry" => pick(
            "Sofort-Probespiel als Soldat (F5): Laufe, springe und öffne Türen (E) direkt hier im Editor ohne Kompilieren! Esc beendet.",
            "Instant Infantry Playtest (F5): Walk, jump, climb stairs, and test doors (E) right inside the editor without compiling! Esc exits.",
        ),
        "Shift+F5 Tank" | "Shift+F5 Fahrzeug" | "Shift+F5 Vehicle" => pick(
            "Sofort-Probefahrt mit allen 14 Empires-Fahrzeugen (Umschalt+F5): Teste live ohne Kompilieren, ob Panzer Steigungen schaffen, durch Tore passen oder im Wasser absaufen!",
            "Instant Vehicle Playtest (Shift+F5): Drive any of the 14 Empires vehicles without compiling to test slopes, gate clearance, belly scraping, and water depth!",
        ),
        "F6 Comm" | "F6 Commander" => pick(
            "Commander-Ansicht testen (F6): Prüfe die Karte von oben aus der echten Empires-Vogelperspektive samt Live-Bauplatz-Cursor für alle Gebäude!",
            "Commander View Playtest (F6): Inspect the map from the authentic top-down RTS perspective with a live building-placement cursor!",
        ),
        "AAA Baked" => pick(
            "Hochwertiges weiches Licht mit feinen Modell-Schatten und sanfter Ecken-Abdunkelung (Ambient Occlusion).",
            "High-quality soft bounce lighting with detailed prop shadows and subtle corner shading (Ambient Occlusion).",
        ),
        "AAA Budget" => pick(
            "Scharfe Schatten im Spielbereich der Spieler, sparsam auf Dächern und fernen Hängen — beste Wahl für fast alle Karten.",
            "Crisp shadows where players walk, efficient on roofs and distant slopes — recommended for almost all maps.",
        ),
        "Final GI-Strahlen (-final)" | "Final GI Rays (-final)" => pick(
            "Sendet viel mehr indirekte Lichtstrahlen für weiche, natürliche Schattenübergänge ohne Flecken (dauert länger beim Backen).",
            "Casts many more indirect light rays for smooth, natural bounce lighting without blotches (takes longer to bake).",
        ),
        "Static-Prop Vertex-Licht, Polys & TexShadows"
        | "Static Prop Vertex Light, Polys & TexShadows" => pick(
            "Berechnet exakte Schatten von Bäumen, Zäunen, Gittern und 3D-Modellen statt grober Kasten-Schatten.",
            "Computes accurate shadows from tree leaves, chainlink fences, grates, and 3D model geometry instead of boxy hull shadows.",
        ),
        "Gebackene Ambient Occlusion (-ao) [VRAD++]" | "Baked Ambient Occlusion (-ao) [VRAD++]" => {
            pick(
                "Dunkelt Innen-Ecken, Wandkanten und Nischen dezent ab, sodass Räume deutlich plastischer wirken (benötigt VRAD++, kostet 0 FPS im Spiel).",
                "Subtly shades interior corners, crevices, and wall junctions for realistic depth (requires VRAD++, 0 runtime FPS cost).",
            )
        }
        "Empires danach starten" | "Launch Empires after compile" => pick(
            "Startet nach erfolgreichem Übersetzen automatisch Empires und lädt direkt deine Karte.",
            "Automatically launches Empires and loads your compiled map as soon as compiling succeeds.",
        ),
        "Über Steam starten" | "Prefer Steam" => pick(
            "Startet Empires über deine laufende Steam-App, damit dein Steam-Profil und Overlay aktiv sind.",
            "Launches Empires through Steam so your Steam account and overlay remain active.",
        ),
        "Steam" => pick(
            "Nutzt die gewohnten Grafik- und Fenstereinstellungen aus deinem Steam-Empires.",
            "Uses your existing display settings configured inside Steam / Empires.",
        ),
        "Fenster" | "Windowed" => pick(
            "Startet Empires in einem normalen Fenster auf dem Desktop — praktisch zum schnellen Hin- und Herwechseln beim Bauen.",
            "Launches Empires in a regular desktop window — convenient for quick Alt+Tab testing while building.",
        ),
        "Randlos" | "Borderless" => pick(
            "Startet Empires als randloses Vollbild-Fenster (schnelles Umschalten ohne Flackern).",
            "Launches Empires in a borderless fullscreen window (instant Alt+Tab without screen flicker).",
        ),
        "Vollbild" | "Fullscreen" => pick(
            "Startet Empires im echten exklusiven Vollbildmodus.",
            "Launches Empires in exclusive fullscreen mode.",
        ),
        "VBSP" => pick(
            "Optionale Zusatz-Parameter für den Geometrie-Übersetzer (VBSP baut Wände, Gelände und Dichtheit).",
            "Optional extra flags for the geometry compiler (VBSP builds walls, terrain, and sealing).",
        ),
        "VVIS" => pick(
            "Optionale Zusatz-Parameter für den Sicht-Optimierer (VVIS berechnet, welche Räume und Täler einander sehen).",
            "Optional extra flags for the visibility optimizer (VVIS precomputes which rooms and valleys can see each other).",
        ),
        "VRAD" => pick(
            "Optionale Zusatz-Parameter für den Licht-Bäcker (VRAD berechnet Sonne, Lampen und Schatten vorab).",
            "Optional extra flags for the lighting baker (VRAD precomputes sun, lamps, and shadows).",
        ),
        "Start-Flags" | "Launch Flags" => pick(
            "Optionale Startparameter beim Öffnen von Empires (z. B. -dev oder +sv_cheats 1 zum Testen).",
            "Optional command-line flags passed when launching Empires (e.g. -dev or +sv_cheats 1 for testing).",
        ),
        "Neu laden" | "Reload .prt" => pick(
            "Lädt die Portal-Datei (.prt) des letzten Compiles erneut von der Festplatte.",
            "Reloads the portal file (.prt) from your last compile off disk.",
        ),
        "Ganze Karte anheben" | "Lift Whole Map" => pick(
            "Hebt die gesamte Karte gleichmäßig nach oben an, damit tiefe Täler nicht unter die untere Baugrenze geraten (1 Schritt Rückgängig).",
            "Lifts the entire map cleanly upward so low valleys stay safely above the bottom coordinate limit (1-step Undo).",
        ),
        "Platz schaffen" | "Make Room" => pick(
            "Ebnet rund um zu eng eingebaute Hauptbasen automatisch genug freie Bau- und Rangierfläche ein (1 Schritt Rückgängig).",
            "Automatically clears and levels enough open building and vehicle room around cramped main bases (1-step Undo).",
        ),
        "Erweitert" | "Advanced" => pick(
            "Klappt Profi- und Diagnose-Werkzeuge auf oder zu (Entity-Bericht, I/O-Prüfung, eigene .glb/PBR-Modelle, .bsp-Reparatur & 3D-Kreide).",
            "Expands or collapses advanced studio tools (Entity Report, I/O Audit, custom .glb/PBR assets, .bsp Rescue & 3D Chalk).",
        ),
        "Ja, Hammer-Tasten nehmen" | "Yes, use Hammer keys" => pick(
            "Aktiviert sofort die klassischen Hammer-Tastenkürzel (Umschalt+S/B/X/E, [ und ] fürs Raster). Jederzeit unter ? Tasten änderbar.",
            "Activates classic Hammer keyboard shortcuts (Shift+S/B/X/E, [ and ] for grid). Can be changed anytime under ? Shortcuts.",
        ),
        "Nein, Mapire-Tasten nehmen" | "No, use Mapire keys" => pick(
            "Nutzt die einfachen Ein-Tasten-Kürzel von Mapire (V Auswahl, B Block, E Objekt, T Gelände, G auf Boden). Jederzeit änderbar.",
            "Uses Mapire's clean single-key shortcuts (V Select, B Block, E Entity, T Terrain, G Ground). Can be changed anytime.",
        ),
        "Wieder automatisch suchen"
        | "Search automatically"
        | "Compiler automatisch suchen"
        | "Find compilers automatically" => pick(
            "Verwirft den manuell gewählten Pfad und sucht wieder automatisch in Steam und Standardordnern.",
            "Clears the custom folder override and detects installations automatically in Steam and default paths.",
        ),
        "Tools++-Webseite öffnen" | "Open the Tools++ web page" => pick(
            "Öffnet die Download-Seite für Tools++ (schnellere, moderne Ersatz-Programme für vbsp, vvis und vrad) im Browser.",
            "Opens the download page for Tools++ (much faster modern drop-in replacements for vbsp, vvis, and vrad) in your browser.",
        ),
        "Deutsch" | "English" => pick(
            "Sprache der gesamten Mapire-Oberfläche sofort umschalten.",
            "Switch the entire Mapire editor language immediately.",
        ),
        "Mapire" | "Hammer" | "Blender" => pick(
            "Tastatur-Belegung wählen: Bestimmt, mit welchen Tasten du Werkzeuge wechselst und die Kamera steuerst.",
            "Choose keyboard shortcut profile: Controls which keys switch tools and navigate the 3D view.",
        ),
        "Auswahl (V)" | "Select (V)" => pick(
            "Verlässt die 3D-Kreide und kehrt zum normalen Auswahl-Werkzeug (V) zurück.",
            "Exits 3D Chalk mode and returns to the normal Select & Move tool (V).",
        ),
        "Agent anhalten" | "Pause Agent" | "Agent fortsetzen" | "Resume Agent" => pick(
            "Pausiert oder aktiviert den verbundenen KI-Agenten, damit ihr euch beim Bauen nicht in die Quere kommt.",
            "Pauses or resumes the connected AI agent while you make manual edits.",
        ),
        "Letzten Agentenschritt zurück" | "Undo Last Agent Step" => pick(
            "Nimmt gezielt den letzten Bauschritt des KI-Agenten zurück.",
            "Undoes the most recent edit made by the AI agent.",
        ),
        "Kompilieren & Starten (F9)"
        | "Compile & Play (F9)"
        | "Kompilieren (F9)"
        | "Compile (F9)" => pick(
            "Startet jetzt die Übersetzung deiner Karte mit dem gewählten Profil (und öffnet danach auf Wunsch Empires).",
            "Starts compiling your map with the chosen profile (and launches Empires afterward if checked).",
        ),
        "Nur kompilieren" | "Compile Only" => pick(
            "Übersetzt die Karte in eine .bsp-Datei, ohne danach Empires automatisch zu starten.",
            "Compiles the map into a .bsp file without launching Empires afterward.",
        ),
        "Abbrechen" | "Cancel" => pick(
            "Bricht den laufenden Vorgang bzw. Entwurf ab.",
            "Cancels the current action or draft.",
        ),
        "Auto" => pick(
            "Automatische Erkennung: Wählt die am besten passende Einstellung automatisch aus.",
            "Automatic selection: Picks the most suitable option automatically.",
        ),
        "Auflösung" | "Resolution" | "1280×720" | "1920×1080" | "2560×1440" => pick(
            "Fenster-/Bildschirmauflösung für den Spielstart wählen (oder Auto für deine Standard-Auflösung).",
            "Choose game window resolution when launching Empires (or Auto for your default screen resolution).",
        ),
        "Weiche Sonne [VRAD++]" | "Soft Sun [VRAD++]" => pick(
            "Sonnen-Streuungswinkel (VRAD++): Größere Gradwerte (1.5°-5°) machen Sonnenschatten im Freien weicher wie bei leichtem Dunst.",
            "Sun angular spread (VRAD++): Higher angles (1.5°-5°) soften outdoor sun shadow edges naturally.",
        ),
        "Prop-Ambient-Würfel (-propambient) [VRAD++]"
        | "Prop Ambient Cubes (-propambient) [VRAD++]" => pick(
            "Beleuchtet 3D-Modelle aus allen 6 Raumrichtungen harmonisch passend zu ihrer Umgebung (VRAD++, 0 FPS-Kosten).",
            "Shades 3D props smoothly from all 6 surrounding directions for natural ambient integration (VRAD++, 0 FPS cost).",
        ),
        "Welt- & Translucent-Texturschatten [VRAD++]"
        | "World & Translucent Texture Shadows [VRAD++]" => pick(
            "Berechnet echte Schatten durch Maschendrahtzäune, Gitter, Geländer und buntes Glas (VRAD++).",
            "Bakes accurate shadows through chainlink fences, grates, railings, and tinted glass (VRAD++).",
        ),
        "Prop-Bounce [VRAD++]"
        | "Prop Bounce [VRAD++]"
        | "Modern (0)"
        | "SDK13 (1)"
        | "Hell (2)"
        | "Bright (2)" => pick(
            "Steuert, wie stark auch große 3D-Modelle (Felsen, Hallen, Bäume) indirektes Licht auf den Boden zurückwerfen (Modern = realistisch).",
            "Controls how strongly 3D props bounce indirect light onto nearby surfaces (Modern = physically balanced).",
        ),
        _ => None,
    }
}
