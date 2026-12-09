# Exporting & Compiling

Mapire exports clean, **Hammer-canonical VMF** files (`dispinfo` blocks formatted to open cleanly in Valve Hammer and Hammer++) and includes a built-in compile service for **VBSP**, **VVIS**, **VRAD**, and automatic **BSP pakfile** asset embedding.

---

## Export Workflows

| Menu Action | Output | Best For |
| :--- | :--- | :--- |
| **Build → Export Empires Starter VMF…** | Sealed world with displacements, water, 3D skybox ring, sky/lighting/fog, BE &amp; NF commander vehicles, starter barracks/refineries, all resource nodes, props, road overlays, overview data, and Hammer visgroups. | Ready-to-compile Empires starter maps that you can test immediately or detail further in Hammer. |
| **Build → Compile Starter Candidate…** | Runs **VBSP**, **VVIS**, and **VRAD** (`-both` HDR, Fast Draft or Final HDR profile, cancellable mid-run), injects offline fallback cubemaps, writes `cfg/maps/<mapname>.cfg`, and embeds custom materials/skyboxes into the `.bsp` pakfile lump. | One-click playable `.bsp` builds from Mapire (with optional **Launch Map in Empires** and **Build Cubemaps** actions). |
| **Expert → Export Terrain VMF…** | Terrain displacements and world hull geometry only (no gameplay entities). | Importing pure generated terrain into an existing Hammer project. |
| **Expert → Compile Terrain VMF…** | Runs **VBSP only** (fast geometry validation without VVIS/VRAD). | Checking displacement/brush validity quickly. |
| **File → Export VMF Scene (_mapire.vmf)…** | Combines an opened base `.vmf` with your `.mapire.json` sidecar edits (entity overrides, sculpted displacements, procedural foliage zones). | Non-destructive editing of existing Empires maps. |

---

## Compiler Configuration

- **Windows:** runs `vbsp.exe`, `vvis.exe`, and `vrad.exe` natively, and launches Empires via Steam (`-applaunch 17740`) with configurable launch options when requested.
- **Linux:** automatically invokes the first available `wine` or `wine64` binary (Proton is not auto-configured).
- **Game Directory Requirement:** always compile against your **Empires client** `empires` directory (the folder containing `gameinfo.txt` and the client VPK material archives). Dedicated server installs lack client material VPKs, which causes missing-texture errors during VBSP/VRAD.
- **Session-Local Paths:** compiler and game-directory paths are intentionally kept session-local and are not hardcoded into saved `.tgv2.json` project files, keeping projects portable across machines.

---

## VIS Optimization, Render Performance &amp; Compile Telemetry

- **High-End VVIS Architecture (Default-On):** Playable terrain exports automatically embed buried `tools/toolsnodraw` AABB mountain cores (4×4 grid-snapped sub-tiles, ≥ 24 HU clearance below every displacement triangle, 32-HU quantized Z tiers, continuous hull-floor sealing), a single 128-HU-snapped horizontal `tools/toolshint` separation plane, and strictly upper-sky `func_viscluster` volumes. Preview the exact export geometry live via **Overlays → VIS Blockers** in the 3D viewport (`Preview = Export`).
- **Empires GPU &amp; Water Hygiene:** 3D-skybox ocean strips and secondary water elevations use dedicated `$forcecheap 1` VMTs (`terrain_generator/water_skybox_*`) with zero competing real-time reflection/refraction passes (`water_lod_control` defaults `1200`/`2400 HU`). Props follow 4-tier Empires-safe fading (`solid 0` on bushes and unreachable vista props), displacements use adaptive `lightmapscale` (`16`/`32`/`64`, VBSP 126-luxel-safe, `flags = 0` collision intact), and unreachable outer-rim mountains switch to `%detailtype`-free `_nodetail` material twins.
- **Post-Compile VVIS &amp; Edict-Budget Telemetry:** After every compile, Mapire parses VBSP/VVIS logs (`portalclusters`, `numportals`, `Average PVS Visible (%)`, Full vs. `-fast` mode, elapsed duration) and analyzes the compiled BSP entity lump against Source's **2,048 networked edict limit** — surfacing metrics and warnings (e.g. `-fast` VIS, PVS > 55%, or < 1,200 free edicts for 40–64 player Empires matches) in the **Artifacts** panel.

---

## Automatic BSP Asset Packing

Custom assets generated or referenced by Mapire — including seamless dual-blend `.vmt` files, outer-rim `_nodetail` terrain twins, cheap `$forcecheap 1` 3D-skybox water VMTs and generic water cubemaps, managed detail tables (`detail_tg.vbsp` and legacy `auto_detail.vbsp` profiles generated from `source/compiler/detail_vbsp.py`), custom 360° skybox `.vtf`/`.vmt` sets, fallback cubemaps, and generated map overview files — are automatically embedded into the compiled `.bsp` pakfile lump (`source/compiler/pakfile.py` / `tools/pack_bsp.py`). This ensures players and dedicated servers load your map with zero missing pink-and-black checkerboards.

---

## Useful CLI Build Tools

For automated or headless pipelines, both platform launchers and direct Python invocation share the authoritative `source.compiler` pipeline (`python -m source.compiler`):

```bash
# Inspect all headless compiler options (VMF, .tgv2.json/.project.json, profiles, pakfile, delta QA)
./terrain.sh --compile --help

# Compile a VMF or project via the Linux launcher (auto-resolves Wine on Linux)
./terrain.sh --compile path/to/map.vmf --profile fast_draft --copy-to-game

# Verify a non-destructive VMF export introduces zero new leaks/areaportal errors vs. baseline
./terrain.sh --compile path/to/map_mapire.vmf --baseline-vmf path/to/map.vmf --vbsp-only

# Direct cross-platform module invocation (Windows & Linux)
python -m source.compiler path/to/project.tgv2.json --profile final_hdr --json

# Pack custom assets into an existing compiled BSP
python3 tools/pack_bsp.py path/to/map.bsp --help

# Full QA build + isolated test-server deploy helper
python3 tools/build_map.py path/to/project.tgv2.json --help
```

On Windows PowerShell, use the matching launcher switch:

```powershell
.\terrain.ps1 -Compile --help
.\terrain.ps1 -Compile path\to\map.vmf --profile fast_draft --copy-to-game
```

---

**Next:** [Architecture & Development](Architecture-and-Development.md)
