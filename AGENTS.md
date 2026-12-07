# Repository Agent Guidelines

## Target Platforms: Windows & Linux

Mapire is actively developed and shipped for **both Windows and Linux**. Every code, UI, tooling, and packaging change must remain compatible with both platforms:

- **Paths & filesystem**: Use `pathlib.Path` (never hardcode `/` or `\` separators or assume POSIX-only paths). Treat filenames case-sensitively (Linux) while respecting Windows path restrictions (no reserved characters like `<>:"|?*`, handle drive letters / UNC paths cleanly).
- **Encoding & line endings**: Always specify `encoding="utf-8"` explicitly when reading or writing text files (Windows defaults to locale codepages like `cp1252`).
- **Processes & compiler execution**: Never assume POSIX-only shells, signals, `os.fork()`, or Unix tools in Python code. Use `subprocess` with list arguments (avoid `shell=True` unless guarded per-OS) and preserve both native Windows (`vbsp.exe` / `vvis.exe` / `vrad.exe`) and Linux (Wine/Proton) compiler launch paths.
- **Qt / PySide6 & OpenGL UI**: Keep layouts, fonts, DPI scaling, and stylesheets portable across Windows and Linux. Avoid relying on OS-specific system fonts or fixed pixel sizes that clip on Windows DPI scaling or Linux font metrics.
- **Packaging & entrypoints**: Keep Windows (`mapire.bat`, `terrain.ps1`, `build_exe.py`, `mapire.spec`, `packaging/`) and Linux (`terrain.sh`) entrypoints and dependencies aligned. `mapire.bat` / `terrain.ps1` provide GUI launch and basic venv/smoke/build commands on Windows; `terrain.sh` provides the Linux equivalents plus additional Linux-specific dev/QA workflows. Avoid adding OS-specific runtime dependencies without conditional markers or clean fallbacks.
- **Core invariants**: Preserve determinism (`same state + seed = same output`), `Preview = Export` (UI views read the exact retained `HeightField` / `TerrainResult`), and non-destructive VMF editing.

## V2 Architecture

- **`core/`**: Pure domain logic (heightfields, terrain generation, layout, props, analysis). Must remain free of Qt (`PySide6`) and Source Engine I/O.
- **`source/`**: Source Engine integration (VMF/BSP, pakfile, VTF/VMT/MDL, texture synthesis, VBSP/VVIS/VRAD compiler runners).
- **`ui/`**: PySide6 desktop application and OpenGL 3.3 viewport.
- **`tools/`**: CLI utilities and QA harnesses. Note that `tools/capture_map_views.py` is explicitly a Linux/Wine/Gamescope QA tool, not a cross-platform runtime module.

## Context, File & Testing Rules

- **Never read `map_rules.json` (~2.28 MB) in full**: inspect only targeted keys/lines if ever needed.
- **No new monoliths**: avoid creating or growing new modules past ~1,000 lines; split by responsibility.
- **Domain-named tests**: name new test files after their domain (e.g. `test_props.py`, `test_skybox_3d.py`), not after historical waves (`wave1`/`wave2`).
- **Standard test command**: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -n 8 -q`.
- **Knowledge graph (`graphify-out/graph.json`)**: When `graphify-out/graph.json` is present, prefer `graphify` structural commands (`graphify def`, `callers`, `callees`, `chain`, `importers`, `tests`, `outline`, `query`, `path`, `explain`) and `graphify-out/GRAPH_REPORT.md` to navigate architecture and blast radius before broad file searches. Run `graphify update .` (automatic via post-commit hook) after code changes, and `/graphify . --update` after documentation changes; use `rg` for literal strings, VMF keyvalues, and config keys.

## Hard Source Engine Rules

- **`sky_camera` fog distances**: `fogstart` and `fogend` MUST carry the exact undivided world-unit distances from `env_fog_controller` — **never** divide by 16 (Source Engine divides by `scale` internally).
- **`env_fog_controller` master & far-clip flags**: `env_fog_controller` MUST always carry `fogenable "1"`, `spawnflags "1"` (Master), and an explicit positive `farz >= 49152` (computed via `compute_safe_farz_hu` strictly beyond the playable 3D map diagonal + 8192 HU) — **never** `farz "-1"` (in Empires `client.dll` `CViewRender::GetZFar()`, `farz <= 0` falls back to `r_mapextents * sqrt(3) ≈ 28,378 HU` and hard-clips large maps to black).
- **`source/texture_synthesis.py`**: bump the filename version suffix (`_v1` -> `_v2`) on every recipe or format change to invalidate cached VTFs. Never bake horizontal rock strata into synthesized textures (`$seamless_scale` rotates textures 90° between X- and Y-facing walls).
- **VRAD `-StaticPropPolys` & prop catalog**: foliage (`FOLIAGE_KINDS`) MUST export `disableselfshadowing 1` and `ignorenormals 1`. Audited broken models (`lighttree04a/b/c`, non-`$staticprop` `palms/palm01..04.mdl`, and `$ssbump` `skin 0` on `rockcliff_cluster*`) remain banned.

## Commit Messages

- Write all commit messages in **English** with a concise subject line followed by a short `Changelog:` bullet list in the commit body summarizing the user-visible and technical changes so others can immediately see what changed.
