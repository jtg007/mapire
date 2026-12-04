# Analysis & Verification

Mapire follows a strict **measurement, not scoring** philosophy: rather than inventing an arbitrary quality grade, every analysis tool reports concrete geometric and topological facts measured directly on the exact heightfield exported to VMF.

---

## Layout &amp; Terrain Analysis

Open the **Analysis** panel (or run **Expert → Analyze**):

- **Route Reachability:** verifies that BE and NF bases are connected and reports any unreachable resource nodes or disconnected junctions.
- **Route Redundancy:** counts independent paths between team bases so you can spot single-chokepoint bottlenecks.
- **Corridor Widths:** measures minimum and average drivable widths along main and side routes.
- **Vehicle Slope Bands:** classifies every cell against drivable tank/APC slope thresholds and overlays steep/impassable areas directly on the 2D Terrain view.
- **Buildable Area &amp; Resource Fairness:** measures flat buildable area around bases and compares symmetric resource travel distances for BE vs. NF.

---

## Walkability Zones (`Z`)

Raised plateaus and map-edge ridges are automatically classified as **Blocked (non-walkable)** with steep perimeter cliffs so infantry and vehicles cannot accidentally climb out of bounds.

- Switch to the **Walkability Zone** tool (`Z`) to highlight all detected elevated zones in 2D.
- Click any zone to toggle it between **Walkable (green)** and **Blocked (red)** — Mapire automatically updates the surrounding ramps/slopes on regeneration.

---

## Measure &amp; Sightlines (`L`)

Use the **Measure / Sightline** tool (`L`) to drag between any two points on the map:

- Reports horizontal distance (in Hammer Units), elevation delta, maximum slope along the segment, and whether terrain blocks line of sight (using the SDK 2013 eye/target height of 64 HU).
- In the Analysis panel, you can also inspect broader terrain sightline/exposure maps across key bases and objectives.

---

## Seed / Variant Sweep Comparison

Open **Terrain → Compare Variants…** to evaluate multiple seeds against your current layout side by side:

- Measures connectivity, slope compliance, elevation relief, and terrain metrics across a range of seeds.
- Highlights the **Pareto front** (non-dominated trade-offs) without forcing a single subjective ranking, so you can click straight to the seed that best fits your gameplay goals.

---

## Offline Navmesh &amp; Map Verification Tools (CLI)

After compiling a map and generating a `.nav` file, Mapire includes standalone CLI utilities in `tools/`:

| Tool | Command Example | Purpose |
| :--- | :--- | :--- |
| **Navmesh Connectivity Check** | `python3 tools/check_nav.py map.nav --bsp map.bsp` | Verifies navmesh reachability between BE/NF bases and all resource nodes (`0 unreachable`). |
| **Navmesh Overview Image** | `python3 tools/nav_overview.py map.nav --output nav.png` | Renders a color-coded top-down overview of walkable navmesh areas and links. |
| **Material Audit** | `python3 tools/check_materials.py /path/to/Empires/empires` | Checks that referenced terrain materials and VTF textures exist in your game directory. |
| **In-Game Screenshots** (Linux) | `python3 tools/capture_map_views.py --project map.project.json --output shots map.bsp` | Runs a private, headless Empires client (`gamescope` + `wine`) and takes real screenshots: overview, eye level, grass, base, border. |

---

**Next:** [Exporting & Compiling](Exporting-and-Compiling.md)
