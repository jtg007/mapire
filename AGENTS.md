# Repository Agent Guidelines

Mapire 3 is a native Rust + `wgpu` workspace located in `omni/`. Read [`omni/AGENTS.md`](omni/AGENTS.md) and `omni/BAUPLAN.md` for architecture, crate boundaries, verification, and workflow rules.

## Target Platforms: Windows & Linux

Mapire is actively developed and shipped for **both Windows and Linux** (not macOS). Every code, UI, tooling, and packaging change must remain compatible with both platforms:

- **Paths & filesystem**: Use `Path` / `PathBuf` (never hardcode `/` or `\` separators or assume POSIX-only paths). Treat filenames case-sensitively (Linux) while respecting Windows path restrictions (no reserved characters like `<>:"|?*`, handle drive letters / UNC paths cleanly). Write critical files atomically with cross-platform Windows lock handling.
- **Encoding & line endings**: Always read and write text files as UTF-8.
- **Processes & compiler execution**: Never assume POSIX-only shells, signals, or Unix tools. Pass argument lists explicitly to `Command` and preserve both native Windows (`vbsp.exe` / `vvis.exe` / `vrad.exe`) and Linux (Wine/Proton) compiler launch paths.
- **Packaging & entrypoints**: Keep Windows (`omni/packaging/windows/`) and Linux (`omni/packaging/linux/`) packaging and dependencies aligned, and avoid adding OS-specific runtime dependencies without clean cross-platform support.
- **Core invariants**: Preserve determinism (`same state + seed = same output`), `Preview = Export`, and non-destructive VMF editing (never overwrite the original `.vmf`).

## Hard Source Engine Rules

- **`sky_camera` fog distances**: `fogstart` and `fogend` MUST carry the exact undivided world-unit distances from `env_fog_controller` — **never** divide by 16 (Source Engine divides by `scale` internally).
- **`env_fog_controller` master & far-clip flags**: `env_fog_controller` MUST always carry `fogenable "1"`, `spawnflags "1"` (Master), and an explicit positive `farz >= 49152` (strictly beyond the playable 3D map diagonal + 8192 HU) — **never** `farz "-1"` (in Empires `client.dll` `CViewRender::GetZFar()`, `farz <= 0` falls back to `r_mapextents * sqrt(3) ≈ 28,378 HU` and hard-clips large maps to black).
- **Synthesized textures**: Never bake horizontal rock strata into synthesized textures (`$seamless_scale` rotates textures 90° between X- and Y-facing walls), and bump cache version suffixes on recipe or format changes.
- **VRAD `-StaticPropPolys` & prop catalog**: Foliage static props MUST export `disableselfshadowing 1` and `ignorenormals 1`. Audited broken models (`lighttree04a/b/c`, non-`$staticprop` `palms/palm01..04.mdl`, and `$ssbump` `skin 0` on `rockcliff_cluster*`) remain banned.

## Commit Messages

- Write all commit messages in **English** with a concise subject line followed by a short `Changelog:` bullet list in the commit body summarizing the user-visible and technical changes so others can immediately see what changed.
