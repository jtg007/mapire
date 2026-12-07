# Architecture & Development

Mapire is structured into four strictly separated layers so domain logic stays fast, deterministic, testable without a GUI, and completely decoupled from Source file formats.

---

## Layer Architecture

```text
core/       Pure-Python domain model — zero Qt, zero OpenGL, zero Steam/Wine/Empires paths, zero VMF strings, zero tools imports
source/     Source Engine translation layer — VMF I/O, displacements, water, VTF/MDL readers, compiler, pakfile (no ui/ or tools/ imports)
ui/         PySide6 desktop adapter — mutates core via atomic commands; no tools/ imports and no new direct source.* calls in widgets
tools/      Standalone CLI & verification scripts — never imported by core/, source/, or ui/ (enforced by AST boundary tests with zero exceptions)
```

### Key Subpackages

- **`core/terrain/`:** heightfield generation for all 5 archetypes (`canyon.py`, `coast.py`, `islands.py`, `highlands.py`, `mesa.py`), organic pad primitives, walkability zones, sculpting/cliffs/ramps, and 3D skybox ring elevation.
- **`core/analysis/`:** layout graph reachability, vehicle slope bands, buildable footprints, rush timing (`rush_timing.py`), building placement visualizer (`building_visualizer.py`), artillery ballistics (`artillery_range.py`), sightlines, track profiles, and seed sweeps.
- **`core/scene/`:** unified scene abstraction (`SceneBackend`), BVH raycasting (`bvh.py`), non-destructive VMF overlay sidecars (`overlay.py`), displacement deltas (`vmf_displacements.py`), and procedural foliage zones (`procedural_zones.py`).
- **`core/symmetry/`:** modular deterministic symmetry measurement, geometry helpers, 4-way support, and structure-preserving `fix_symmetry` repair engine.
- **`core/playtest_sim.py` &amp; `core/structures.py`:** Qt-free walk/drive vehicle playtest physics (14 Empires vehicles) and structure prefabs/collision (`core/structure_collision.py`).
- **`source/displacement/`:** Hammer-canonical `dispinfo` writing and zero-seam dual-blend alpha stitching.
- **`source/vmf/` &amp; `source/vmf_scene/`:** Hammer-canonical VMF writer + span-preserving raw syntax parser (`source/vmf/raw_parser.py`), `srctools`-backed non-destructive VMF scene loader/exporter (`VmfSceneIoService`), Empires FGD mapping, model bounds resolver, VBSP compile-delta regression check, and preview asset extraction.
- **`source/export_and_compile_service.py` &amp; `source/vmf_scene_io_service.py`:** Qt-free Source I/O facades decoupling UI presenters and background `QThread` workers from low-level `source.*` modules.
- **`source/vtf_read.py`, `source/mdl_read.py`, `source/preview_assets.py`:** native Source `.vtf` (7.3–7.5) and `.mdl` readers powering the OpenGL 3.3 True-to-Game viewport.
- **`source/compiler/` &amp; `source/compiler/pakfile.py`:** unified VBSP/VVIS/VRAD compile service, cross-platform CLI (`python -m source.compiler` / `./terrain.sh --compile`), process cancellation, Steam launch planner, and BSP pakfile packer shared by GUI and CLI.
- **`ui/editor_session.py`, `ui/workspace_coordinator.py`, `ui/main_window.py` &amp; viewports:** headless session/coordinator layer, thin `MainWindow` view shell (`< 1,500` lines, zero `source.*`/`tools` imports), cancellable `QThread` I/O workers, OpenGL 3.3 renderer (`ui/gl_scene_3d.py`, `ui/viewport_3d.py`), 2D canvas (`ui/map_editor.py`), unified studio context bar, pinned minimap dock, and top-down VMF renderer.

---

## Engineering Invariants

1. **Small dependency stack:** runtime relies only on `PySide6`, `numpy`, `Pillow`, and `srctools` — no `SciPy`, `Numba`, `worldengine`, or `vmflib`.
2. **Strict determinism:** explicit `numpy.random.Generator` / RNG instances only; same project state and seed always yield identical output.
3. **Immutable snapshots &amp; atomic Undo/Redo:** every edit flows through `core/commands.py` (`ProjectController`), with full validation before committing state.
4. **No silent swallowing of errors:** recoverable errors return structured failures leaving project state unchanged.

---

## Running the Test Suite

Install dev dependencies (`pytest`, `pytest-xdist`) and run headless tests with Qt's offscreen platform plugin:

```bash
# Run the full test suite in parallel (use -n 4; higher worker counts can overwhelm offscreen Qt)
QT_QPA_PLATFORM=offscreen python3 -m pytest tests -q -n 4

# Run a targeted test file
QT_QPA_PLATFORM=offscreen python3 -m pytest tests/test_symmetry_fix.py -q
```

### Offline Release Smoke &amp; Archive Packaging

```bash
# Quick offline smoke check (no Wine/VBSP required)
./terrain.sh --smoke-v2

# Build a deterministic source archive outside the repository
python3 -m tools.prepare_release --output /tmp/mapire-release.tar.gz
```

---

**Next:** [Known Limitations](Known-Limitations.md)
