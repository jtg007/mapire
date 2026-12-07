# Repository Agent Guidelines

## Target Platforms: Windows & Linux

Mapire is actively developed and shipped for **both Windows and Linux** (not macOS). Every code, UI, tooling, and packaging change must remain compatible with both platforms:

- **Paths & filesystem**: Use `pathlib.Path` (never hardcode `/` or `\` separators or assume POSIX-only paths). Treat filenames case-sensitively (Linux) while respecting Windows path restrictions (no reserved characters like `<>:"|?*`, handle drive letters / UNC paths cleanly). Write critical files atomically with cross-platform Windows lock handling.
- **Encoding & line endings**: Always specify `encoding="utf-8"` explicitly when reading or writing text files (Windows defaults to locale codepages like `cp1252`).
- **Processes & compiler execution**: Never assume POSIX-only shells, signals, `os.fork()`, or Unix tools in Python code. Use `subprocess` with list arguments (avoid `shell=True` unless guarded per-OS) and preserve both native Windows (`vbsp.exe` / `vvis.exe` / `vrad.exe`) and Linux (Wine/Proton) compiler launch paths.
- **Qt / PySide6 & OpenGL UI**: Keep layouts, fonts, DPI scaling, and stylesheets portable across Windows and Linux. Avoid relying on OS-specific system fonts or fixed pixel sizes that clip on Windows DPI scaling or Linux font metrics.
- **Packaging & entrypoints**: Keep Windows (`mapire.bat`, `terrain.ps1`, `build_exe.py`, `mapire.spec`, `packaging/`) and Linux (`terrain.sh`) entrypoints and dependencies aligned. `mapire.bat` / `terrain.ps1` provide GUI launch and basic venv/smoke/build commands on Windows; `terrain.sh` provides the Linux equivalents plus additional Linux-specific dev/QA workflows. Avoid adding OS-specific runtime dependencies without conditional markers or clean fallbacks.
- **Core invariants**: Preserve determinism (`same state + seed = same output`), `Preview = Export` (UI views read the exact retained `HeightField` / `TerrainResult`), and non-destructive VMF editing.

## V2 Architecture & Guardrails

- **`core/`**: Pure domain logic (heightfields, terrain generation, layout, props, analysis, scene models). Must remain completely free of Qt (`PySide6`), OpenGL, `source/`, `ui/`, and `tools/`.
- **`source/`**: Source Engine integration (VMF/BSP, pakfile, VTF/VMT/MDL, texture synthesis, VBSP/VVIS/VRAD compiler runners). Must not import `ui/` or `tools/`.
- **`ui/`**: PySide6 desktop application and OpenGL 3.3 viewport. Must not import `tools/`.
- **`tools/`**: Standalone CLI utilities and QA harnesses. Never imported by `core/`, `source/`, or `ui/`. Note that `tools/capture_map_views.py` is explicitly a Linux/Wine/Gamescope QA tool, not a cross-platform runtime module.
- **Strict anti-bandaid rule**: Do **not** add new ad-hoc side caches, shadow Undo/Redo stacks, or loose worker/lifecycle flags onto `MainWindow` or `ProjectController`. Keep `ui/main_window.py` `< 1,500` lines and avoid creating or growing modules past ~1,000 lines; route session/coordinator state through `EditorSession`, `WorkspaceCoordinator`, `ExportAndCompileService`, and `VmfSceneIoService` (enforced by `tests/test_core_boundaries.py`).
- **No new direct `source.*` calls in UI widgets**: Route Source I/O, VMF load/export, asset staging, and compile preparation through focused application/service facades instead of coupling Qt widgets directly to `source.*`.
- **Main-thread I/O rule**: Never introduce new synchronous VPK, VMF, preview-asset, or compile/export disk I/O on the Qt main thread. Offload blocking I/O to cancellable background `QThread` workers and surface errors visibly (never silently swallow exceptions).

## Mandatory Agent Workflow & Testing Rules

- **Pre-change blast-radius check (`graphify`)**: Whenever `graphify-out/graph.json` is present, inspect dependencies and impact **before** editing code using `graphify` (`callers`, `callees`, `importers`, `affected`, `tests`, `def`, `chain`, `outline`, `query`, `path`, `explain`) and `graphify-out/GRAPH_REPORT.md`. Use `rg` for literal strings, VMF keyvalues, and config keys.
- **Separate structure from behavior**: Never mix structural refactoring (dead-code removal, layer decoupling, module splits) with behavioral changes (bug fixes, VMF/CLI output changes, concurrency rewrites) in the same Git stage or commit. *(Note: the 7-stage audit roadmap in `AUDIT_REPORT.md`, Stages 1–7c, is fully completed — do not restart completed audit stages; preserve all boundary and line-count ratchets in `tests/test_core_boundaries.py`.)*
- **Domain-named tests**: Name new test files after their domain (e.g. `test_props.py`, `test_skybox_3d.py`), not after historical waves (`wave1`/`wave2`).
- **Standard test & graph verification**: Run `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 4 -q` (aligned with CI `-n 4` to avoid overwhelming offscreen Qt) and update the graph (`graphify update .` after code changes; `/graphify . --update` after documentation changes) before concluding work.

## Hard Source Engine Rules

- **`sky_camera` fog distances**: `fogstart` and `fogend` MUST carry the exact undivided world-unit distances from `env_fog_controller` — **never** divide by 16 (Source Engine divides by `scale` internally).
- **`env_fog_controller` master & far-clip flags**: `env_fog_controller` MUST always carry `fogenable "1"`, `spawnflags "1"` (Master), and an explicit positive `farz >= 49152` (computed via `compute_safe_farz_hu` strictly beyond the playable 3D map diagonal + 8192 HU) — **never** `farz "-1"` (in Empires `client.dll` `CViewRender::GetZFar()`, `farz <= 0` falls back to `r_mapextents * sqrt(3) ≈ 28,378 HU` and hard-clips large maps to black).
- **`source/texture_synthesis.py`**: bump the filename version suffix (`_v1` -> `_v2`) on every recipe or format change to invalidate cached VTFs. Never bake horizontal rock strata into synthesized textures (`$seamless_scale` rotates textures 90° between X- and Y-facing walls).
- **VRAD `-StaticPropPolys` & prop catalog**: foliage (`FOLIAGE_KINDS`) MUST export `disableselfshadowing 1` and `ignorenormals 1`. Audited broken models (`lighttree04a/b/c`, non-`$staticprop` `palms/palm01..04.mdl`, and `$ssbump` `skin 0` on `rockcliff_cluster*`) remain banned.

## Commit Messages

- Write all commit messages in **English** with a concise subject line followed by a short `Changelog:` bullet list in the commit body summarizing the user-visible and technical changes so others can immediately see what changed.
