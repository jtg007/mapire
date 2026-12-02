# Repository Agent Guidelines

## Target Platforms: Windows & Linux

Mapire is actively developed and shipped for **both Windows and Linux**. Every code, UI, tooling, and packaging change must remain compatible with both platforms:

- **Paths & filesystem**: Use `pathlib.Path` (never hardcode `/` or `\` separators or assume POSIX-only paths). Treat filenames case-sensitively (Linux) while respecting Windows path restrictions (no reserved characters like `<>:"|?*`, handle drive letters / UNC paths cleanly).
- **Encoding & line endings**: Always specify `encoding="utf-8"` explicitly when reading or writing text files (Windows defaults to locale codepages like `cp1252`).
- **Processes & compiler execution**: Never assume POSIX-only shells, signals, `os.fork()`, or Unix tools in Python code. Use `subprocess` with list arguments (avoid `shell=True` unless guarded per-OS) and preserve both native Windows (`vbsp.exe` / `vvis.exe` / `vrad.exe`) and Linux (Wine/Proton) compiler launch paths.
- **Qt / PySide6 & OpenGL UI**: Keep layouts, fonts, DPI scaling, and stylesheets portable across Windows and Linux. Avoid relying on OS-specific system fonts or fixed pixel sizes that clip on Windows DPI scaling or Linux font metrics.
- **Packaging & entrypoints**: Keep Windows (`mapire.bat`, `terrain.ps1`, `build_exe.py`, `mapire.spec`, `packaging/`) and Linux (`terrain.sh`) entrypoints and dependencies aligned. Avoid adding OS-specific runtime dependencies without conditional markers or clean fallbacks.
- **Core invariants**: Preserve determinism (`same state + seed = same output`), `Preview = Export` (UI views read the exact retained `HeightField` / `TerrainResult`), and non-destructive VMF editing.

## Commit Messages

- Write all commit messages in **English** with a concise subject line followed by a short `Changelog:` bullet list in the commit body summarizing the user-visible and technical changes so others can immediately see what changed.
