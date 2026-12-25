# Omni Agent Guidelines

> Authoritative blueprint: `omni/BAUPLAN.md`. From root `AGENTS.md`, only **Target Platforms: Windows & Linux**, **Hard Source Engine Rules**, and **Commit Messages** apply inside `omni/`.

## Reading & Scope
- Read your assigned package plus sections **2–6, 11, and 12** of `omni/BAUPLAN.md`.
- **Never** read all of `ULTIMATE_EDITOR_MASTERPLAN.md`; inspect only exact line ranges in `BAUPLAN.md` §12 (`BAUPLAN.md` wins on conflicts; see `MASTERPLAN_AENDERUNGEN.md`).
- Build **only** the current package. Put new ideas as one line in `omni/IDEEN.md`. Split oversized packages in `BAUPLAN.md` before starting, and report plan flaws instead of working around them.

## Four Core Rules (`BAUPLAN.md` §2–§3)
- **Eine Karte (One Map):** One map model for built, opened, and generated maps (`worldspawn` + entities are authoritative; `map.toml` only mirrors); `view` and export compute identical geometry.
- **Eine Befehlsliste (One Command List):** Every edit exists once; mouse, keyboard, MCP, and undo/redo all mutate maps exclusively through `commands`.
- **Sparsamer MCP (Lean MCP):** Fixed 8-tool schema, details on demand (`describe`), short responses, startup budget `<= 3,000` tokens (`7,200` chars).
- **Feste Plätze (Fixed Places):** Every `.rs` file stays **`<= 600` lines**, and crate boundaries are enforced by `xtask`:
  - `map` -> none (no `std::fs`) · `commands` / `checks` / `logic` / `terrain` -> `map` (no `std::fs`) · `source` / `view` -> `map`
  - `session` -> `map`, `commands`, `source`, `checks`, `logic`, `terrain` · `mcp` -> `session` · `app` -> `session`, `view`, `mcp`

## Anti-Regression Discipline (Prevent End-of-Phase Debugging)
- **Pre-split at `>= 540` lines:** Split tight `.rs` files into cohesive `< 450`-line submodules *before* adding features (keep structural splits separate from behavioral logic). Read exact Rust signatures before writing callers/tests.
- **Vertical slice (no dead inventory):** Wire every package feature end-to-end (`Domain -> Command/Session -> UI + MCP -> Regression Test`); never leave unwired helpers, `todo!`/`unimplemented!` stubs, or modal popups (`egui::Window`/`Modal`, `rfd::MessageDialog`).
- **5-point map-datum checklist:** Every new or changed datum on `Map`/`Block`/`Face`/`Entity` must in the same package update & test: (1) `canonical_map_hash`, (2) `translate`/`rotate_around`/`flip_around`/Clipboard, (3) `.mapire` + `.local/` autosave (`next_seq`/IDs) + `Undo`/`Redo` sync, (4) VMF import/export roundtrip, and (5) `view` mesh/picking + `mcp` `describe`/error hints.
- **Responsive UI & real contracts:** Continuous mouse drags and `DragValue` scrubs preview transiently (`GestureGate`) and commit **1 `Command`** on release. Gate caches on `Session::revision()` (`O(1)`), never hold the `Session` lock across disk/VPK/compiler work, keep shared Empires rules (`banned_models`, foliage VRAD flags, fade tiers) in `omni-map`, and verify UI (`<= 25` via AccessKit `Role::Button`) and MCP budgets against real outputs.

## Technical, Legal & Ask-First Guardrails (`BAUPLAN.md` §6, §12)
- **Rust 2024** (`>= 1.95`); map math in **`f64`** (`f32` only in `view`); **trig via `libm` (`glam`) only** (stdlib float trig is rejected by `xtask`); `panic = "unwind"` with command-level fault isolation.
- **Language, IP & Portability:** Code/CLI in **English** (UI DE/EN). Valve reference code: public **`source-sdk-2013`** with license only (never leaked `source-engine`). Cross-platform Windows & Linux `PathBuf`, UTF-8, arg-list `Command`, atomic writes/locks, and Hard Source Engine Rules (`sky_camera` undivided fog, `env_fog_controller` `fogenable 1` + `spawnflags 1` + `farz >= 49152`, foliage VRAD flags, banned models).
- **Ask the user before:** Any download, any new dependency (`BAUPLAN.md` §6 + `Cargo.lock` + allowed SPDX license), any edit outside `omni/`, or any `git commit` (English subject + `Changelog:` bullets).

## Two-Stage Verification & Definition of Done
1. **Inner loop (every 1–4 edited files):** `cd omni && CARGO_TARGET_DIR=/tmp/omni-target cargo xtask quick -p <crates>` (seconds; run `cargo xtask prune` if target disk grows).
2. **Package completion gate:** `cd omni && CARGO_TARGET_DIR=/tmp/omni-target cargo xtask check --wine` (**7/7 green** on Linux + Windows/Wine).
3. **Independent second-agent audit:** Spawn a read-only `research` subagent to audit the diff + invariants against the package spec and §§2–6, 11; fix all `Critical`/`Important` findings and re-run `xtask` *before* user handoff.
4. **User smoke test & closeout:** After user verification, check off the package in `omni/BAUPLAN.md` (with 1-line duration/scope/surprises note) and commit only with explicit user approval.
