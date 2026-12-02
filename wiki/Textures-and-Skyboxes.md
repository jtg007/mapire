# Textures, Materials & Skyboxes

Mapire provides a complete Source 1 procedural texturing and atmosphere workflow, with seamless displacement blending, a live VPK material browser, and a built-in 360° custom skybox creator.

---

## Built-In Biome Presets

Selecting a landscape automatically pairs it with a matching biome preset, or you can mix and match any of the 6 built-in presets (plus save your own custom presets):

| Preset | Materials &amp; Visual Style | Coupled Atmosphere |
| :--- | :--- | :--- |
| **Canyon Grass** | Layered rock cliffs, lush valley grass, worn dirt base aprons | Clear daytime (`sky20`) |
| **Arid Sand / Rock** | Desert dunes, steep sandstone cliffs, packed-earth roads | Warm daylight (`empsky_day1`) |
| **Alpine Snow** | High-altitude snowfields, dark alpine rock, frozen tracks | Crisp overcast (`empsky_overcast1`) |
| **Coastal Sand / Grass** | Golden beaches, coastal grass, grey sea-cliff rock | Maritime daylight (`empsky_day2`) |
| **Tropical Archipelago** | Tropical volcanic rock, palm sands, jungle grass | Bright tropical sky |
| **Colorado Cliff** | Red sandstone mesa cliffs, desert dirt, dusty roads | Warm sunset (`empsky_sunset1`) |

When **Apply sky &amp; light** is enabled, switching a biome preset automatically updates the 2D skybox name, sun pitch/yaw, directional sunlight, ambient fill light, `env_sun`, and horizon fog.

---

## Procedural Look Controls

Under **Textures → Procedural Look**, four non-destructive controls shape how Source displacement blends and road details are calculated — updated live in both the 2D and 3D previews:

- **Slope threshold (°):** angle at which flat ground transitions into cliff rock.
- **Altitude blend:** shifts rock/snow/sand exposure at higher elevations.
- **Ground noise:** organic multi-scale variation to break up uniform terrain flats.
- **Route &amp; base wear:** controls ground wear around bases and along vehicle routes.
- **Road tracks &amp; Track width:** toggle road decal overlays (`all`, `main`, or `off`) and adjust track width scaling non-destructively.

### Zero-Seam Dual-Blend Stitching

Source Engine displacement tiles can show visible seams when adjacent tiles use mismatched blend textures. Mapire uses dual-blend zero-seam stitching across tile boundaries (`0.0/255` alpha delta at shared edges) and generates seamless custom `.vmt` blend pairs when needed — automatically packed into your compiled `.bsp`.

---

## VPK Material Picker &amp; Batch Search/Replace

- **VPK Material Browser:** browse real materials directly from your linked Empires VPK archives with live thumbnails and search filtering, and assign them to any material slot (Main ground/cliff, Path blend, Road overlay, Border, or 3D Skybox).
- **Batch Textures (`Terrain → Batch Textures…`):** search and replace materials (by zone or wildcard `*`) with a mandatory **Dry-Run Preview** across either the currently open project (undoable via `Ctrl+Z`) or multiple Mapire `.json` project files on disk.

---

## Custom 360° Skybox Creator

Open the **Skybox** panel to configure stock Empires skyboxes or create your own custom 6-face Source skybox from any 360° equirectangular panorama (Radiance `.hdr` or LDR `.png`/`.jpg`, such as CC0 `.hdr` skies from Poly Haven):

1. Select your 360° panorama image in the **Skybox** panel and fine-tune exposure, sun compass rotation, and sun/ambient brightness with the live sunlit-vs.-shadow lighting preview bar.
2. Mapire projects the panorama into the 6 Source cubemap faces (`up`, `dn`, `lf`, `rt`, `ft`, `bk`), converts them to `.vtf` + `.vmt`, and automatically estimates matching sun direction, sunlight color, ambient fill, and horizon fog.
3. Custom skybox assets are stored with your project settings and automatically embedded into the BSP pakfile lump during compilation so players do not need external files.
4. You can also patch a skybox non-destructively onto an existing VMF without re-exporting geometry.

---

**Next:** [Non-Destructive VMF Editor](VMF-Overlay-Editor.md)
