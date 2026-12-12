# Mapire Right Sidebar Redesign — „Precision Studio“ Plan (Procedural & VMF/BSP)

**Stand:** 2026-12-12 · **Basis:** `main` (nach Fixes 1 & 2: 3D Rechtsklick+`WASD`-Flug & VMF `Props`/Quick-Place `.mprefab`)

Dieser Plan fasst sämtliche freigegebenen Design-Entscheidungen aus dem `/grill-me`-Interview in einen **konkreten, etappenweisen Umsetzungsplan** für die komplette rechte Studio-Seitenleiste (Prozedural- **und** VMF/BSP-Modus) zusammen.

> **Architektur- & Plattform-Garantie (`AGENTS.md` & `tests/test_core_boundaries.py`):**
> - Cross-Platform **Windows & Linux** (DPI-sichere Qt-Layouts ohne harte Pixel-Clips, `pathlib.Path`, `encoding="utf-8"`).
> - `ui/main_window.py <= 1.249` Z. (`0` Wachstum), `ui/viewport_3d.py <= 6.073` Z. (`0` Wachstum), alle neuen/gebundenen UI-Module `< 1.000` Z., `0` `source.*`/`tools.*`-Imports in UI-Views, `0` Main-Thread-Disk-I/O.
> - Alle neuen UI-Module in `STUDIO_UI_VIEW_MODULES` in `tests/test_core_boundaries.py` registrieren.

---

## 1. Verbindliche Design-Entscheidungen (aus `/grill-me`)

| Bereich | Verbindliche Entscheidung |
| :--- | :--- |
| **Umfang** | **Beide Modi komplett** — VMF/BSP- **und** Prozedural-Seitenleiste aus einem Guss (visuell & strukturell). |
| **Visuelle Sprache** | **Precision Studio (Blender 4 / UE5 / Figma):** Sanfte **Elevated Cards** (`6 px` Radius auf `#13151a`-Canvas, `8 px` Atemraum zwischen Karten), ruhige Typografie-Hierarchie, einheitliche `28 px`-Controls, klare Primary/Secondary/Subtle/Danger-Hierarchie — edel, luftig, sofort voll funktional. |
| **Selection-Verhalten** | **Selection-First mit sanftem Kontext-Chip:**<br>• Im **VMF `Scene`-Tab** springt ein 2D/3D-Objektklick direkt in die prominent hervorgehobene Inspector-Card.<br>• Auf anderen Tabs (`World & Style`, `Check`, `Build`) erscheint oben ein dezenter klickbarer **Selection-Banner-Chip** (*„Selected: emp_resource_point · Inspect →“*), ohne den aktiven Tab ungefragt wegzureißen.<br>• Im **Prozedural `Map`-Tab** erscheint bei Objekt-Auswahl (Base, Resource, Route, Prop, `.mprefab`, Structure, Zone) ganz oben eine ruhige **Selection-Kontext-Card** (verschwindet sauber beim Abwählen). |
| **VMF Properties (KeyValues)** | **Smart Essential Controls + direkt editierbare FGD-Property-Liste:**<br>• Oben kontextabhängige **Essential Controls** ohne Engine-Jargon (`prop_static`: Model/Swap/Skin/Collision/Fade/Shadows; `light`/`light_spot`: Farbfeld/Brightness/Cone/Pitch; `emp_*`: Name/Team/Enabled/FGD-Choices).<br>• Darunter aufklappbare **`▸ All Properties (FGD)`**-Card mit Live-Suchfilter, direkter Inline-Bearbeitung (Dropdown, Color-Swatch, Toggle, LineEdit + per-Zeile `↺`-Reset) und `+ Add Property` — **keine** Zwei-Schritt-Tabelle + extra Eingabezeile unten mehr. |
| **Transform & 3D-Vorschau** | **Maximal benutzerfreundlich bei 100 % Funktionsumfang:**<br>• Farbcodierte **Drag-to-Scrub Axis-Felder** (`X/Y/Z` & `P/Y/R`: Ziehen verschiebt/dreht live in 3D mit 1-Undo, Klick tippt exakte Zahl) + klare Action-Leiste (`Snap Ground`, `Focus`, `Duplicate`, `↺ Revert`, `Delete`).<br>• **3D-Objektvorschau** sauber im Entity-Header zuschaltbar (`QSettings`-gespeichert), aber **automatisch ausgeblendet** bei unsichtbaren Logik-/Point-Entities (`emp_resource_point`, `light`, `logic_*`), sodass nie toter Platz entsteht. |
| **Tab-Struktur (ohne Endlos-Scroll)** | **4 klare Haupt-Tabs** (`Map/Scene` · `World & Style` · `Check` · `Build`) mit schlanken Segment-Switchern:<br>• **`World & Style` (Prozedural):** `Textures | Sky & Light`<br>• **`World & Style` (VMF):** `Atmosphere | Materials & UV | Visibility`<br>• **`Check` & `Build`:** Klare **Hero-Summary-Cards** oben + eingeklappte Detail-Drawers darunter. |
| **`Expert mode`-Schalter** | **Top-Toolbar-Button entfernen** (`Ctrl+E` & `View`-Menüeintrag bleiben als Profi-Komfort). In der Seitenleiste selbst sind Einsteiger-Regler oben sofort klar getrennt von unübersehbar erkennbaren, ruhig einklappbaren **`▸ Advanced …`**-Cards mit beschreibender Unterzeile/Badge. |

---

## 2. Technische Wurzelursache des aktuellen Inspector-Clippings (Etappe A)

In `ui/collapsible_drawer.py` (`ActivePageStack`, Z. 286–315):
1. `ActivePageStack.hasHeightForWidth()` gibt hart `False` zurück und `minimumSizeHint()` liefert `cur.minimumSizeHint().height()` **ohne** `heightForWidth(width)`.
2. Sobald ein umgebrochenes `QLabel` (`setWordWrap(True)`, z. B. `sel_info_label` bei `emp_resource_point` oder `kv_hint_label`) seinen Text ändert, erhält Qt nur die 1-zeilige Mindesthöhe statt der realen mehrzeiligen Höhe — ohne `resizeEvent` wird das Layout nicht neu bemessen und die darunterliegenden Widgets schieben sich übereinander.
3. **Fix in `ActivePageStack`:**
   - `hasHeightForWidth()` delegiert ausschließlich an `currentWidget()` (nie an C++ `QStackedLayout::totalHeightForWidth()`, sodass versteckte Seiten weiter `0 px` beitragen).
   - `heightForWidth(w)` delegiert ausschließlich an `currentWidget().heightForWidth(w)`.
   - `event()` reagiert auf `QEvent.Type.LayoutRequest` und propagiert `updateGeometry()` sofort hoch bis zum umschließenden `QScrollArea`.

---

## 3. Etappenweiser Umsetzungsplan

Nach jeder Etappe `.venv/bin/python -m tools.fast_check` grün halten; am Abschluss `.venv/bin/python -m tools.fast_check --full` + `graphify update .`.

### Etappe A — Shared „Precision Studio“ Primitives, Elevated-Card-Theme & Clipping-Fix
1. **Neues Modul `ui/studio_controls.py` (`< 650` Z., in `STUDIO_UI_VIEW_MODULES`):**
   - `AxisScrubField` (farbcodiertes `X`/`Y`/`Z` & `P`/`Y`/`R`: Ziehen = Live-Preview + 1-Undo bei Release, Klick = exakte Zahl tippen, Doppelklick optional Reset).
   - `StudioColorSwatch` (`"R G B"` / `"R G B I"` mit `QColorDialog` + Live-Preview).
   - `StudioToggleSwitch` (DPI-sicherer QPainter-Pill-Switch).
   - `StudioSegmentedBar` (einheitliche Segment-Leiste für `Inspector | Outliner | Changes`, `Textures | Sky & Light`, `Atmosphere | Materials & UV | Visibility`).
   - `SelectionContextBanner` (Cross-Tab-Chip am Kopf der Seitenleiste auf Tab 2–4: `Selected: <Name> · Inspect →`).
2. **`ui/collapsible_drawer.py` & `ui/inspector_ui.py`:**
   - `ActivePageStack`: `heightForWidth`- & `LayoutRequest`-Fix gegen jedes Label-Clipping.
   - `CollapsibleAdvancedSection`: Klare, auch für Nicht-Profis sofort erkennbare Elevated-Card-Optik (dezente Card-Umrandung, Chevron, optionale Kurz-Unterzeile/Badge wie `14 keys` oder `Fine-tune`, blauer Modified-Punkt + `↺`-Reset).
   - `inspector_section()`: Einheitliche Elevated Card (`#1b1e26`, `1 px solid #2a2f3c`, `6 px` Radius, `10–12 px` Innenabstand, `8 px` Kartenabstand auf `#13151a`).
3. **`ui/theme.py`:**
   - Verfeinerte Precision-Studio-Tokens (`#13151a` Canvas, `#1b1e26` Card, `#222631` Raised/Hover, `#2a2f3c` Border, `#5c9ce6` Accent, klare Button-Tiers `#primaryButton`, Standard, `#subtleButton`, `#subtleDangerButton`, einheitliche `28 px`-Controls).

### Etappe B — Komplette VMF-Seitenleiste (Selection-First, Smart Inspector, Inline-FGD & Tabs 2–4)
1. **Neues Modul `ui/vmf_entity_essential_card.py` (`< 650` Z., in `STUDIO_UI_VIEW_MODULES`):**
   - Kontextabhängige Smart Essential Controls (live, 1-Undo):
     - **`prop_static` / Modell-Props:** Modell + `Swap 3D…` + `Same Model (N)`, `Skin`, `Collision (Solid)`-Dropdown, `Fade Preset` (`Auto / Near / Medium / Far / Never`), `Cast Shadows`- & `Foliage Lighting`-Switches.
     - **`light` / `light_spot` / `light_dynamic`:** `StudioColorSwatch` (`_light`), Helligkeits-`ScrubSlider`, bei `light_spot` zusätzlich `Pitch`, `Inner/Outer Cone` & `Focus`.
     - **Empires Gameplay (`emp_resource_point`, `emp_building_*`, `emp_info_player_*`, `emp_cap_point`, `trigger_*`):** `Name (targetname)`, `Team`-Pills (wenn FGD-relevant), `Start Disabled / Enabled`-Switch und zentrale FGD-Choices.
     - **Generische Entities:** `Name (targetname)` + wichtigste 3–4 nicht-technische FGD-Felder.
2. **Neues Modul `ui/vmf_fgd_property_list.py` (`< 650` Z., in `STUDIO_UI_VIEW_MODULES`):**
   - Ersetzt den alten Zwei-Schritt-`QTableWidget` + untere Eingabezeile durch eine direkt **inline editierbare Property-Liste** in einer aufklappbaren **`▸ All Properties (FGD)`**-Card (mit Zähler-Badge, z. B. `12 keys · 2 modified`):
     - Live-Suchleiste + `Defaults`-Toggle-Chip.
     - Jede Zeile: Property-Name links (mit Modified-/Added-Indikator + vollständigem FGD-Tooltip), **direkt editierbares Control rechts** (FGD-Choices-Dropdown, `StudioColorSwatch`, Switch, `QLineEdit`) + per-Zeile `↺`-Reset.
     - Schlanke `+ Add Property…`-Zeile am Ende — **0 überlappende Hilfezeile**, **0 abgeschnittene Rahmen**.
   - Bewahrt volle Abwärtskompatibilität für bestehende Signal-/Test-Verträge auf `VmfFgdKvEditor` (`ui/vmf_fgd_kv_editor.py` sinkt dabei von `971` auf `< 550` Z.).
3. **`ui/vmf_scene_tab.py` & `ui/vmf_fgd_kv_editor.py`:**
   - Prominente **Selection-Hero-Card** (Layer-Akzent links, Titel, `classname`- & `#id`-Pills, clipfreie FGD-Beschreibung, integrierter `3D`-Preview-Toggle nur für Modell-/Brush-Entities).
   - **Drag-to-Scrub Transform-Card** (`AxisScrubField` für X/Y/Z & P/Y/R + `Snap Ground`, `Focus`, `Duplicate`, `↺ Revert`, `Delete`).
   - **Selection-First Auto-Focus:** 2D/3D-Klick wechselt innerhalb `Scene` von `Outliner`/`Changes` auf `Inspector`; auf Tab 2–4 erscheint der `SelectionContextBanner`.
4. **VMF Tabs 2–4 (`ui/vmf_world_style_tab.py`, `ui/vmf_check_tab.py`, `ui/vmf_build_tab.py`):**
   - **`World & Style`:** `StudioSegmentedBar` (`Atmosphere | Materials & UV | Visibility`); `VmfAtmospherePanel` nutzt `StudioColorSwatch`.
   - **`Check`:** Health-Hero-Card oben (Ampel-Zähler + 1-Klick-Repair-/Audit-CTA) + Balance/Mirror & eingeklappte Warnungen.
   - **`Build`:** Build-Hero-Card oben (`Export VMF` + `Compile BSP` + `Save Overlay`) + aufklappbare Elevated Cards für `Region Cordon Box`, `Minimap & .cfg Export` und `3D Leak Viewer (.lin)`.

### Etappe C — Komplette Procedural-Seitenleiste & Top-Toolbar-Entschlackung
1. **Neues Modul `ui/procedural_selection_card.py` (`< 650` Z., in `STUDIO_UI_VIEW_MODULES`):**
   - Kontextuelle Elevated Card ganz oben im `Map`-Tab bei aktiver Selektion (Base, Resource, Build Plot, Route, Prop, `.mprefab`, Structure, MapZone) — Typ-Badge, Direktregler (`AxisScrubField`/Radius/Yaw, synchron mit unterer Leiste, 1-Undo), `Mirror` / `Focus` / `Delete`; schließt sauber beim Abwählen.
   - Auf Tab 2–4 speist dieselbe Auswahl den `SelectionContextBanner`.
2. **Procedural `World & Style` (`ui/studio_tab_pages.py`):**
   - `StudioSegmentedBar` (**`Textures | Sky & Light`**) über `ActivePageStack` statt zwei langer Panels übereinander.
3. **Procedural `Map`, `Check`, `Build` (`ui/simple_mode.py`, `ui/studio_tab_pages.py`, `ui/artifacts_panel.py`):**
   - Einheitliche Elevated Cards, klar erkennbare einsteigerfreundliche `▸ Advanced …`-Drawers mit Badges, Health-Hero-Card in `Check` und einheitliche Build-Hero-Card in `Build`.
4. **Top-Toolbar-Bereinigung (`ui/main_window_chrome.py`):**
   - `Expert mode`-Button aus der oberen Toolbar entfernen (ruhigere Top-Leiste). `actions["expert_mode"]` (`Ctrl+E`) im `View`-Menü und `MainWindow.set_expert_mode(bool)` bleiben erhalten (bestehende Tests prüfen & ggf. auf Menü/Shortcut statt Toolbar-Button aktualisieren).

### Etappe D — Verifikation, echte Screenshots & Promo-Update
1. **Neue Domain-Tests (`tests/test_studio_sidebar_redesign.py`):**
   - `ActivePageStack` `heightForWidth`- & Wrap-Label-Geometrie-Test (`0 px` Überlappung / `0 px` Clipping für mehrzeilige FGD-Beschreibungen wie `emp_resource_point`).
   - VMF Smart Essential Controls (`prop_static`, `light_spot`, `emp_resource_point`) + direkte Inline-FGD-Bearbeitung, 1-Undo-Reset & `+ Add Property`.
   - `AxisScrubField` Live-Preview + Atomic-1-Undo-Commit & Klick-Eingabe.
   - Selection-First Auto-Switch in `Scene`, `SelectionContextBanner` auf Tab 2–4, Procedural Selection Card in `Map`.
   - Segment-Switcher in `World & Style` (beide Modi) & fehlender Toolbar-`Expert mode`-Button bei aktivem `Ctrl+E`.
2. **Ratschen in `tests/test_core_boundaries.py`:**
   - Alle 4 neuen UI-Module in `STUDIO_UI_VIEW_MODULES` (`< 1.000` Z., `0` `source.*`/`tools.*`).
   - `ui/main_window.py <= 1.249` und `ui/viewport_3d.py <= 6.073` unverändert eingehalten.
3. **Abschluss-Gate & Promo-Screenshot:**
   - `.venv/bin/python -m tools.fast_check --full` + `graphify update .`.
   - Echte Screenshots (VMF mit markiertem Objekt + 3D-Gizmo + neuem High-End-Inspector sowie Prozedural) visuell prüfen und `docs/screenshots/mapire-studio-3d.jpg` / `github-social-preview.jpg` aktualisieren.
   - `TODO.md` (Punkte 3 & 4) abhaken.

---

## 4. Modul- & Zeilenbudget-Übersicht

| Datei | Status | Aktuell | Ziel / Ratsche |
| :--- | :--- | :---: | :---: |
| `ui/studio_controls.py` | **Neu** | — | `< 650` (`< 1.000`) |
| `ui/vmf_entity_essential_card.py` | **Neu** | — | `< 650` (`< 1.000`) |
| `ui/vmf_fgd_property_list.py` | **Neu** | — | `< 650` (`< 1.000`) |
| `ui/procedural_selection_card.py` | **Neu** | — | `< 650` (`< 1.000`) |
| `ui/vmf_fgd_kv_editor.py` | Verschlankt | `971` | `< 550` (`< 1.000`) |
| `ui/vmf_scene_tab.py` | Überarbeitet | `896` | `< 920` (`< 1.000`) |
| `ui/collapsible_drawer.py` | Bugfix + Polish | `320` | `< 370` (`< 1.000`) |
| `ui/studio_tab_pages.py` | Segment-Tabs + Banner | `285` | `< 450` (`< 1.000`) |
| `ui/main_window.py` | Unverändert | `1.249` | `<= 1.249` |
| `ui/viewport_3d.py` | Unverändert | `6.073` | `<= 6.073` |
