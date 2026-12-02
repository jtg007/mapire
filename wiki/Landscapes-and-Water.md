# Landscapes, Water & Randomizer

Mapire includes **5 curated procedural landscape archetypes**. Each archetype combines dedicated geomorphology, organic pad blending, biome ecology (VPK trees, rocks, and foliage), default texture blends, sky/fog atmosphere, and — where appropriate — reflective Source water and a 3D ocean horizon.

---

## The 5 Landscape Archetypes

| Landscape | Geomorphology &amp; Gameplay Feel | Water | Default Biome Preset | Default Symmetry |
| :--- | :--- | :---: | :--- | :--- |
| **Canyon** | Steep stratified rock canyons, terraced ledges, erosion gullies, vista passes, and lush valley floors. | No | Canyon Grass | Point 180° |
| **Coast** | Dramatic sea cliffs, crescent sandy beaches, headlands, inland passes, and an open ocean horizon. | Yes | Coastal Sand / Grass | Mirror X / Y |
| **Islands** | Tropical volcanic archipelago with harbor islands, palm beaches, driveable sandbars/causeways, and 360° ocean. | Yes | Tropical Archipelago | Point 180° |
| **Highlands** | Multi-elevation alpine valley and elevated tactical plateaus linked by vehicle ramps, ridges, and treeline snow (trees stop at 58% elevation). | No | Alpine Snow | Point 180° |
| **Mesa** | Sun-baked desert basin with wind-carved sand dunes, flat-topped sandstone caprock mesas, and dry wadis under warm sunset lighting. | No | Colorado Cliff | Point 180° |

### Organic Pads &amp; Natural Transitions

Every base, resource node, junction, and build plot uses Mapire's **organic pad blending**:
- Inside the guaranteed build radius (`radius_hu`), the ground is **strictly flat** for reliable Empires building placement.
- Outside the build radius, the transition into surrounding hills, cliffs, or shorelines forms natural coves, headlands, and rock alcoves rather than circular stamps — while preserving exact team symmetry.
- Base ground wear uses multi-scale noise masks instead of circular texture blotches.

---

## Source Water Engine &amp; 3D Skybox Horizon

When using **Coast** or **Islands**:

- **Reflective Source Water (`source/water.py`):** exports properly sealed water brushes using `common/nature/water/emp_water_tropical` paired with `water_lod_control` and `env_cubemap` entities.
- **Live 2D/3D Water Preview:** both the 2D Terrain view and the OpenGL 3.3 3D viewport render the exact water plane height, shoreline depth tinting, and surface reflections.
- **3D Skybox Horizon (`sky_camera`, 1:16 scale):**
  - Landlocked landscapes (**Canyon**, **Highlands**, **Mesa**) surround the playable world with a seamless 1:16 scale 3D skybox mountain ring blended into horizon fog.
  - Maritime landscapes (**Coast**, **Islands**) extend the ocean to the horizon with distant 3D skybox islands and coastal silhouettes.

---

## Smart Randomizer

The **Random** controls in the inspector provide two separate, unambiguous actions — both immediately generate terrain so you see the result right away:

### 1. Reroll Terrain
- Generates a new **verified terrain seed** while leaving your layout completely untouched.
- If the map is currently empty, it stays empty; if you have an auto-generated or custom-edited layout, every base, resource, route, plot, and prop stays exactly where you placed it.

### 2. Layout + Terrain
- Deterministically generates a **symmetric, multi-lane Empires layout** tailored to the active landscape (including 3 distinct archipelago topologies for **Islands** and mirrored coastal lanes for **Coast**), paired with a verified terrain seed, all in **one atomic Undo step** (`Ctrl+Z` restores your previous map immediately).
- **1-click** on an empty map or unmodified auto-layout; shows a confirmation prompt before replacing a manually edited or loaded layout.

### How Seed Verification Works

Instead of picking a blind random number, Mapire evaluates candidate seeds at **full export resolution** against objective playability checks:

1. **Terrain connectivity:** BE and NF bases are connected across traversable ground.
2. **Resource reachability:** zero unreachable resource nodes.
3. **Route slopes:** every route stays within drivable vehicle slope limits (`≤ min(max_slope_degrees, 30°)`).
4. **Water safety (Coast &amp; Islands):** bases, resource pads, and connecting routes stay dry above water, and the map maintains a balanced land-to-water ratio.

---

**Next:** [Textures, Materials & Skyboxes](Textures-and-Skyboxes.md)
