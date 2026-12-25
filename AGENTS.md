# Repository Agent Guidelines

> **Scope note for `omni/`:** Inside `omni/`, only **Target Platforms: Windows & Linux**, **Hard Source Engine Rules**, and **Commit Messages** apply from this file; all other rules live in `omni/AGENTS.md` and `omni/BAUPLAN.md`.

## Target Platforms: Windows & Linux

Mapire is actively developed and shipped for **both Windows and Linux** (not macOS). Every code, UI, tooling, and packaging change must remain compatible with both platforms:

- **Paths & filesystem**: Use `pathlib.Path` (never hardcode `/` or `\` separators or assume POSIX-only paths). Treat filenames case-sensitively (Linux) while respecting Windows path restrictions (no reserved characters like `<>:"|?*`, handle drive letters / UNC paths cleanly). Write critical files atomically with cross-platform Windows lock handling.
- **Encoding & line endings**: Always specify `encoding="utf-8"` explicitly when reading or writing text files (Windows defaults to locale codepages like `cp1252`).
- **Processes & compiler execution**: Never assume POSIX-only shells, signals, `os.fork()`, or Unix tools in Python code. Use `subprocess` with list arguments (avoid `shell=True` unless guarded per-OS) and preserve both native Windows (`vbsp.exe` / `vvis.exe` / `vrad.exe`) and Linux (Wine/Proton) compiler launch paths.
- **Qt / PySide6 & OpenGL UI**: Keep layouts, fonts, DPI scaling, and stylesheets portable across Windows and Linux. Avoid relying on OS-specific system fonts or fixed pixel sizes that clip on Windows DPI scaling or Linux font metrics.
- **Packaging & entrypoints**: Keep Windows (`mapire.bat`, `terrain.ps1`, `build_exe.py`, `mapire.spec`, `packaging/`) and Linux (`terrain.sh`) entrypoints and dependencies aligned. `mapire.bat` / `terrain.ps1` provide GUI launch and basic venv/smoke/build commands on Windows; `terrain.sh` provides the Linux equivalents plus additional Linux-specific dev/QA workflows. Avoid adding OS-specific runtime dependencies without conditional markers or clean fallbacks.
- **Core invariants**: Preserve determinism (`same state + seed = same output`), `Preview = Export` (UI views read the exact retained `HeightField` / `TerrainResult`), and non-destructive VMF editing (never overwrite the original `.vmf`; persist edits in `*.mapire.json` and wrap `srctools` VMF/FGD parsing/export in `c_numeric_locale()` for non-English locales).

## V2 Architecture & Guardrails

- **`core/`**: Pure domain logic (heightfields, terrain generation, layout, props, analysis, scene models). Must remain completely free of Qt (`PySide6`), OpenGL, `srctools`, `source/`, `ui/`, and `tools/`.
- **`source/`**: Source Engine integration (VMF/BSP, pakfile, VTF/VMT/MDL, texture synthesis, VBSP/VVIS/VRAD compiler runners). Must not import `ui/` or `tools/`.
- **`ui/`**: PySide6 desktop application and OpenGL 3.3 viewport. Must not import `tools/`.
- **`tools/`**: Standalone CLI utilities and QA harnesses. Never imported by `core/`, `source/`, or `ui/`. Note that `tools/capture_map_views.py` is explicitly a Linux/Wine/Gamescope QA tool, not a cross-platform runtime module.
- **Strict anti-bandaid & line-count ratchets** (enforced by `tests/test_core_boundaries.py`):
  - Do **not** add new ad-hoc side caches, shadow Undo/Redo stacks, or loose worker/lifecycle flags onto `MainWindow` or `ProjectController`.
  - Keep `ui/main_window.py` `< 1,500` lines, `ui/viewport_3d.py` `<= 7,350` lines (falling ratchet — extract all new 3D features/overlays into `< 1,000`-line `ui/` modules), and all bounded services/helpers (`ui/editor_session.py`, `ui/workspace_coordinator.py`, `ui/vmf_overlay_presenter.py`, new `core/`/`source/`/`ui/` modules) `< 1,000` lines.
  - Keep the headless application layer (`EditorSession`, `WorkspaceCoordinator`, `SceneController`, and all modules in `ALLOWED_HEADLESS_UI_MODULES`) 100% Qt-/widget-free. When `ui/workspace_coordinator.py` is near its limit, delegate new feature orchestration into a dedicated Qt-free headless service (`< 1,000` lines) rather than expanding `WorkspaceCoordinator`.
- **No new direct `source.*` calls in UI widgets**: Route Source I/O, VMF load/export, asset staging, and compile preparation through focused application/service facades (`WorkspaceCoordinator`, `ExportAndCompileService`, `VmfSceneIoService`) instead of coupling Qt widgets directly to `source.*`.
- **Main-thread I/O rule**: Never introduce new synchronous VPK, VMF, preview-asset, or compile/export disk I/O on the Qt main thread. Offload blocking I/O to cancellable background `QThread` workers and surface errors visibly (never silently swallow exceptions).

## Mandatory Agent Workflow & Testing Rules

- **Use `graphify` whenever it adds value** (when `graphify-out/graph.json` is present):
  - *Orientation & architecture questions*: consult `graphify-out/GRAPH_REPORT.md` and `graphify query` / `path` / `explain` / `outline` before crawling raw files.
  - *Pre-change blast-radius & test discovery*: before multi-file edits, refactors, signature changes, or code removal, run terse lookups (`graphify def`, `callers`, `callees`, `importers`, `affected`, `tests`, `chain`) to map impact and target tests upfront.
  - *Skip `graphify` when direct tools are faster*: use `rg` / `read_file` directly for literal strings, VMF keyvalues, config keys, UI text, or small isolated single-file/doc edits.
  - *Freshness*: if graph results look stale vs. `git rev-parse HEAD`, refresh first (`graphify update .`).
- **Never guess internal Python APIs or attributes in ad-hoc CLI snippets**:
  - For scene edits, audits, studio guardians, and viewport captures, **always use the official `mapire-mcp` tools directly** (pass `execution_mode="headless"` whenever a running Studio GUI predates recent repo commits, and remind the user to restart Studio before GUI Compile & Play).
  - Never write trial-and-error `python -c` / heredoc one-liners guessing internal attributes (e.g. `overlay.brushes` vs `convex_brushes`, `report.findings` vs `issues`, `vmf.world` vs `brushes`). When a custom Python check is genuinely needed outside MCP (e.g. pakfile byte audits or VTF inspection), verify exact function/dataclass signatures first via `read_file` or `graphify def`.
- **Separate structure from behavior**: Never mix structural refactoring (dead-code removal, layer decoupling, module splits) with behavioral changes (bug fixes, VMF/CLI output changes, concurrency rewrites) in the same Git stage or commit. *(Note: the 7-stage audit roadmap in `AUDIT_REPORT.md`, Stages 1–7c, is fully completed — do not restart completed audit stages; preserve all boundary and line-count ratchets in `tests/test_core_boundaries.py`.)*
- **Domain-named tests**: Name new test files after their domain (e.g. `test_props.py`, `test_skybox_3d.py`), not after historical waves (`wave1`/`wave2`).
- **Standard 2-stage test & graph verification**:
  - **Stage 1 — Fast intermediate gate** (for iterative development without waiting on all 1,900+ tests): `.venv/bin/python -m tools.fast_check` (uses `git diff` + `graphify-out/graph.json` to always run `tests/test_core_boundaries.py` plus all directly and indirectly affected tests with `pytest -n 4` in seconds; supports `--dry-run`, `--base <ref>`, and explicit file paths).
  - **Stage 2 — Full completion gate** (required before final completion / release): `.venv/bin/python -m tools.fast_check --full` — runs the full suite (`QT_QPA_PLATFORM=offscreen OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 .venv/bin/python -m pytest -n 4 -q`), `python -m tools.release_smoke`, and `QT_QPA_PLATFORM=offscreen .venv/bin/python -m ui --smoke-check`.
  - Targeted boundary/smoke checks remain directly runnable: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest tests/test_core_boundaries.py tests/test_offline_invariants.py -q`, `python -m tools.release_smoke`, and `QT_QPA_PLATFORM=offscreen .venv/bin/python -m ui --smoke-check`.
  - **Visual QA Contact Sheet (`OpenGL 3.3`, ~0.4 s)**: run `.venv/bin/python -m tools.render_visual_qa --archetype mountain_fortress --seed 77 --size 24576 --place-mprefab ../mapire-asset-forge/dist/nf_wall_large_01.mprefab --pocket pocket_be_north --out .cache/visual_qa/<name>.png` (uses `WarmMapireSession` with `width_hu`/`height_hu`, `mprefab_path`, `output_png`, `fov_deg`, `session._require_scene()` -> `(state, terrain)`, pocket keys `slot_id`/`origin_hu`/`yaw_degrees`, and automatic minimap inset in Panel 4).
  - Update the graph before concluding work: `graphify update .` after code changes (pass `--force` if code was intentionally deleted; AST-only, no API cost) or `/graphify . --update` after substantial documentation changes.

## Hard Source Engine Rules

- **`sky_camera` fog distances**: `fogstart` and `fogend` MUST carry the exact undivided world-unit distances from `env_fog_controller` — **never** divide by 16 (Source Engine divides by `scale` internally).
- **`env_fog_controller` master & far-clip flags**: `env_fog_controller` MUST always carry `fogenable "1"`, `spawnflags "1"` (Master), and an explicit positive `farz >= 49152` (computed via `compute_safe_farz_hu` strictly beyond the playable 3D map diagonal + 8192 HU) — **never** `farz "-1"` (in Empires `client.dll` `CViewRender::GetZFar()`, `farz <= 0` falls back to `r_mapextents * sqrt(3) ≈ 28,378 HU` and hard-clips large maps to black).
- **`source/texture_synthesis.py`**: bump the filename version suffix (`_v1` -> `_v2`) on every recipe or format change to invalidate cached VTFs. Never bake horizontal rock strata into synthesized textures (`$seamless_scale` rotates textures 90° between X- and Y-facing walls).
- **VRAD `-StaticPropPolys` & prop catalog**: foliage (`FOLIAGE_KINDS`) MUST export `disableselfshadowing 1` and `ignorenormals 1`. Audited broken models (`lighttree04a/b/c`, non-`$staticprop` `palms/palm01..04.mdl`, and `$ssbump` `skin 0` on `rockcliff_cluster*`) remain banned.

## Commit Messages

- Write all commit messages in **English** with a concise subject line followed by a short `Changelog:` bullet list in the commit body summarizing the user-visible and technical changes so others can immediately see what changed.
