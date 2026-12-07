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

## Automatic BSP Asset Packing

Custom assets generated or referenced by Mapire — including seamless dual-blend `.vmt` files, custom 360° skybox `.vtf`/`.vmt` sets, fallback cubemaps, and generated map overview files — are automatically embedded into the compiled `.bsp` pakfile lump (`source/compiler/pakfile.py` / `tools/pack_bsp.py`). This ensures players and dedicated servers load your map with zero missing pink-and-black checkerboards.

---

## Useful CLI Build Tools

For automated or headless pipelines, Mapire provides CLI scripts under `tools/`:

```bash
# Build and compile a project file from the command line
python3 tools/build_map.py path/to/project.tgv2.json --help

# Pack custom assets into an existing compiled BSP
python3 tools/pack_bsp.py path/to/map.bsp --help

# Compile a VMF directly via the launcher
./terrain.sh --compile path/to/map.vmf
```

---

**Next:** [Architecture & Development](Architecture-and-Development.md)
