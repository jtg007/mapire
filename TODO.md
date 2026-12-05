# Mapire — TODO & Alternativen für nicht direkt umsetzbare Punkte

Dieses Dokument hält die 4 Punkte aus dem Community-Feedback (Gazyi & Сталь) fest, die aufgrund von Source-Engine-Grenzen oder der 2.5D-Heightfield-/Non-Destructive-Architektur **nicht direkt** so umsetzbar sind — inklusive der konkreten, machbaren Alternativen als TODO-Checkliste.

---

## 1. Freies CSG-/World-Brush-Editing (Hammer/TrenchBroom-Ersatz)

* **Warum nicht direkt umsetzbar:** Bestehende World-Brushes im VMF-Overlay-Modus sind bewusst *read-only*, damit Visleaves, Areaportals und Hint-Brushes komplexer Hammer-Maps niemals beschädigt werden. Ein vollständiger 6-DoF-CSG-Level-Editor (Vertex-Manipulation, Clipping-Planes, Hollow auf beliebigen konvexen Solids) liegt außerhalb des Scopes von Mapire; dafür bleibt Hammer++ das richtige Werkzeug.
* **Machbare Alternativen (TODO):**
  * [ ] Weitere parametrische `func_detail`-Struktur-Prefabs ergänzen (z. B. Treppen-/Rampen-Plattformen, Deckungsmauern-Varianten, Wachtürme und Sandsack-Stellungen ergänzend zu `Bridge`, `Bunker`, `Retaining Wall`).
  * [ ] Optionalen `func_instance`-Sub-VMF-Export/-Import-Workflow für saubere Arbeitsteilung zwischen Mapire und Hammer++ ausbauen.

---

## 2. Gestapelte Multi-Face-Displacement-Brushes (Top + Seitenflächen ab Höhenschwelle)

* **Warum nicht direkt umsetzbar:** Mapires gesamter Kern (`HeightField`, Walkability, Rush-Timing, Fahrzeug-Playtest, `Preview = Export`) basiert auf einem einwertigen Höhenfeld `z = f(x, y)`. Zusätzlich näht Source VBSP zwei Displacements **nur dann lückenlos**, wenn sich ihre Basis-Brush-Kanten exakt 1:1 treffen: Aufgesetzte Klippen-Brushes mit Seitenwand-Displacements erzeugen T-Junctions am Übergang zum Flachland (Risse/Löcher und fehlerhafte Kollisionsnähte).
* **Machbare Alternativen (TODO):**
  * [x] Dediziertes Klippen-Werkzeug (`SculptKind.CLIFF` im `emp_flat`-Stil) mit scharfer Steilkante, gefällsorientierten UVs und optionaler automatischer `rockcliff_cluster*`-Bestückung *(Stufe 4)*.
  * [ ] Optionale, in die Klippenwand eingebettete `func_detail`-Felsblöcke / Stützmauer-Segmente für lokale Überhänge ohne Aufbrechen des genähten Terrain-Heightfields.

---

## 3. Power-4-Displacements auf dem spielbaren Haupt-Terrain (mit Kollision)

* **Warum nicht direkt umsetzbar:** Kollisionsaktive Power-4-Displacements auf dem Spielfeld verursachen in Empires 2.39.4 reproduzierbare `vphysics`/`qhull`-Server-Abstürze beim Laden der Map (`D-101`).
* **Machbare Alternativen (TODO):**
  * [x] Einstellbare Displacement-Power (`2` / `3`), Ziel-Tilegröße und flache Basis-Brushes (`1–16 HU` statt `1870 HU`, `tools/toolsnodraw` auf Nicht-Displacement-Seiten) fürs Haupt-Terrain *(Stufe 1)*.
  * [x] Einstellbare Power `2` / `3` auf dem kollisionsfreien inneren 3D-Skybox-Naht-Ring (`DISP_FLAGS_NO_COLLISION = 14`); Power 4 ist auch dort bewusst gesperrt, weil VBSP beim Vorhandensein eines einzigen Power-4-Displacements global die `LUMP_PHYSDISP`-Kompression abschaltet (`physics 140.2% VERY FULL!`) *(Stufe 5 + DX9-HDR-Audit)*.
  * [ ] Lokale hochauflösende Deko-Displacements ohne Physik-Kollision (`flags = 14`) kombiniert mit darunterliegenden `toolsplayerclip`-Brushes als spätere Option evaluieren.

---

## 4. Vollständiger visueller Node-Graph-Editor zum Mischen mehrerer Heightmaps

* **Warum nicht direkt umsetzbar:** Ein kompletter visueller Node-Graph-Editor (à la World Machine / Gaea) wäre ein großes eigenständiges Subsystem außerhalb des Map-Editor-Scopes.
* **Machbare Alternativen (TODO):**
  * [x] Custom-Heightmap direkt als Basis-/Blend-Layer (`heightmap_blend`) innerhalb aller Archetypen (`CANYON`, `COAST`, `ISLANDS`, `HIGHLANDS`, `MESA`) inkl. Wasserlevel, Pads, Routen/Rampen und Biom-Materialien nutzbar machen *(Stufe 2)*.
  * [ ] Schlanken, formularbasierten Multi-Heightmap-Layer-Stack (`Add` / `Multiply` / `Max` / `Mask`-Blend einer zweiten Detail-Heightmap ohne Node-Graph-UI) ergänzen.
