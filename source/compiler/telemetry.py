"""Post-compile VVIS visibility telemetry and Empires runtime edict-budget analysis.

Parses VBSP/VVIS logs for ``portalclusters``, ``numportals``, ``Average clusters visible``,
computes **Average PVS Visible (%)** and VVIS execution mode (``Full`` vs ``-fast``), and
inspects the compiled BSP entity lump to report runtime networked edict usage against Source's
2,048-edict ceiling (recommending >= 1,200 free edicts for 40-64 player Empires matches with
Commander buildings and tanks).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import io
from pathlib import Path
import re
from typing import Literal, Sequence
import zipfile

from core.mprefab import MPREFAB_MODEL_NAMESPACE
from ..bsp_budget import BSPReadError
from ..bsp_entities import read_bsp_entities
from .pakfile import LUMP_PAKFILE, PakfileError, _read_bsp
from .profiles import CompileProfile, parse_compile_profile
from .results import CompileDiagnostic, CompileResult, DiagnosticSeverity

SOURCE_MAX_EDICTS: int = 2048
EMPIRES_MIN_FREE_EDICTS_RECOMMENDED: int = 1200
HIGH_PVS_VISIBLE_WARNING_PCT: float = 55.0

# Source 2013 / Empires entity classes that are stripped during compile or never occupy a
# networked runtime server edict slot (worldspawn itself always occupies edict 0).
NON_EDICT_ENTITY_CLASSES: frozenset[str] = frozenset(
    {
        "func_detail",
        "func_viscluster",
        "func_occluder",
        "func_areaportal",
        "func_areaportalwindow",
        "prop_static",
        "info_lighting",
        "info_overlay",
        "info_overlay_accessor",
        "infodecal",
        "env_cubemap",
        "light",
        "light_environment",
        "light_spot",
        "info_null",
        "info_no_dynamic_shadow",
        "info_node",
        "info_node_air",
        "info_node_hint",
        "info_node_air_hint",
        "info_node_climb",
    }
)

VvisMode = Literal["full", "fast", "skipped", "unknown"]

_PORTALCLUSTERS_RE = re.compile(r"(\d+)\s+portalclusters", re.IGNORECASE)
_NUMPORTALS_RE = re.compile(r"(\d+)\s+numportals", re.IGNORECASE)
_AVG_CLUSTERS_RE = re.compile(
    r"(?:Average|ave)\s+clusters\s+visible\s*:\s*([0-9]+(?:\.[0-9]+)?)(?:\s*\(([0-9]+(?:\.[0-9]+)?)%\))?",
    re.IGNORECASE,
)
_FASTVIS_RE = re.compile(r"\bfastvis\s*=\s*true\b|\bvvis(?:\.exe)?\b[^\n]*\s-fast\b|\bfast\s+vis\b", re.IGNORECASE)
_ELAPSED_RE = re.compile(
    r"(?:"
    r"(?P<hours>\d+)\s+hours?"
    r"(?:(?:,\s*|\s+)(?P<h_minutes>\d+)\s+minutes?)?"
    r"(?:(?:,\s*|\s+)(?P<h_seconds>\d+(?:\.\d+)?)\s+seconds?)?"
    r"|(?P<minutes>\d+)\s+minutes?"
    r"(?:(?:,\s*|\s+)(?P<m_seconds>\d+(?:\.\d+)?)\s+seconds?)?"
    r"|(?P<seconds>\d+(?:\.\d+)?)\s+seconds?"
    r")\s+elapsed",
    re.IGNORECASE,
)


def _match_to_elapsed_seconds(match: re.Match[str]) -> float:
    hours = float(match.group("hours") or 0.0)
    minutes = float(match.group("h_minutes") or match.group("minutes") or 0.0)
    seconds = float(match.group("h_seconds") or match.group("m_seconds") or match.group("seconds") or 0.0)
    return hours * 3600.0 + minutes * 60.0 + seconds
_VVIS_SECTION_RE = re.compile(r"---\s*vvis\s*---(.*?)(?=\n---\s*\w+\s*---|\Z)", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class VvisTelemetry:
    """Parsed visibility flow metrics extracted from VBSP/VVIS compiler logs."""

    portalclusters: int | None = None
    numportals: int | None = None
    avg_clusters_visible: float | None = None
    avg_pvs_visible_pct: float | None = None
    vvis_mode: VvisMode = "unknown"
    vvis_elapsed_seconds: float | None = None
    vvis_ran: bool = False


@dataclass(frozen=True)
class EdictBudgetReport:
    """Runtime networked server edict usage parsed from a compiled BSP entity lump."""

    max_edicts: int = SOURCE_MAX_EDICTS
    used_edicts: int = 0
    free_edicts: int = SOURCE_MAX_EDICTS
    total_bsp_entities: int = 0
    non_edict_entities: int = 0
    top_edict_classes: tuple[tuple[str, int], ...] = ()

    @property
    def used_pct(self) -> float:
        if self.max_edicts <= 0:
            return 0.0
        return round(100.0 * float(self.used_edicts) / float(self.max_edicts), 1)


@dataclass(frozen=True)
class MprefabPakTelemetry:
    """Embedded ``.mprefab`` custom-asset summary read from a compiled BSP's pakfile lump."""

    asset_ids: tuple[str, ...] = ()
    packed_files: int = 0
    packed_bytes: int = 0
    uncompressed_ok: bool = True

    @property
    def asset_count(self) -> int:
        return len(self.asset_ids)


@dataclass(frozen=True)
class CompilePerformanceReport:
    """Combined VVIS visibility + Empires runtime edict + .mprefab pakfile telemetry."""

    vvis: VvisTelemetry
    edicts: EdictBudgetReport | None = None
    warnings: tuple[CompileDiagnostic, ...] = ()
    compile_profile: str | None = None
    mprefab_pak: MprefabPakTelemetry | None = None

    def format_headline(self) -> str:
        return format_compile_performance_headline(self)

    def format_summary(self) -> str:
        return format_compile_performance_report(self)


def parse_vvis_telemetry(
    stdout: str,
    stderr: str = "",
    *,
    vvis_fast_requested: bool | None = None,
    vvis_ran_hint: bool | None = None,
) -> VvisTelemetry:
    """Parse ``portalclusters``, ``numportals``, ``Average clusters visible``, and VVIS mode from logs."""

    combined = f"{stdout or ''}\n{stderr or ''}"
    section_match = _VVIS_SECTION_RE.search(combined)
    vvis_text = section_match.group(1) if section_match is not None else combined

    pc_matches = _PORTALCLUSTERS_RE.findall(vvis_text) or _PORTALCLUSTERS_RE.findall(combined)
    np_matches = _NUMPORTALS_RE.findall(vvis_text) or _NUMPORTALS_RE.findall(combined)
    avg_matches = _AVG_CLUSTERS_RE.findall(vvis_text) or _AVG_CLUSTERS_RE.findall(combined)

    portalclusters = int(pc_matches[-1]) if pc_matches else None
    numportals = int(np_matches[-1]) if np_matches else None
    avg_clusters_visible: float | None = None
    avg_pvs_visible_pct: float | None = None
    if avg_matches:
        raw_avg, raw_pct = avg_matches[-1]
        avg_clusters_visible = float(raw_avg)
        if portalclusters is not None and portalclusters > 0:
            avg_pvs_visible_pct = round(100.0 * avg_clusters_visible / float(portalclusters), 1)
        elif raw_pct:
            avg_pvs_visible_pct = round(float(raw_pct), 1)

    elapsed_seconds: float | None = None
    if section_match is not None:
        elapsed_hits = list(_ELAPSED_RE.finditer(vvis_text))
        if elapsed_hits:
            elapsed_seconds = _match_to_elapsed_seconds(elapsed_hits[-1])
    elif avg_matches:
        # Look for an elapsed-time line shortly after Average clusters visible.
        last_avg = list(_AVG_CLUSTERS_RE.finditer(combined))[-1]
        tail = combined[last_avg.end() : last_avg.end() + 256]
        e_hit = _ELAPSED_RE.search(tail)
        if e_hit is not None:
            elapsed_seconds = _match_to_elapsed_seconds(e_hit)

    saw_vvis_output = any(v is not None for v in (portalclusters, numportals, avg_clusters_visible)) or (
        section_match is not None
    )
    vvis_ran = bool(saw_vvis_output or vvis_ran_hint is True)

    fast_in_log = bool(_FASTVIS_RE.search(vvis_text) or _FASTVIS_RE.search(combined))
    mode: VvisMode
    if vvis_ran_hint is False and not saw_vvis_output:
        mode = "skipped"
    elif vvis_fast_requested is True or fast_in_log:
        mode = "fast"
    elif vvis_fast_requested is False:
        mode = "full" if vvis_ran else "skipped"
    elif saw_vvis_output:
        mode = "full"
    else:
        mode = "unknown"

    return VvisTelemetry(
        portalclusters=portalclusters,
        numportals=numportals,
        avg_clusters_visible=avg_clusters_visible,
        avg_pvs_visible_pct=avg_pvs_visible_pct,
        vvis_mode=mode,
        vvis_elapsed_seconds=elapsed_seconds,
        vvis_ran=vvis_ran,
    )


def analyze_entity_list_edict_budget(
    entities: Sequence[dict[str, str]],
    *,
    max_edicts: int = SOURCE_MAX_EDICTS,
) -> EdictBudgetReport:
    """Compute networked runtime edict usage and free headroom from parsed BSP/VMF entity dicts."""

    total = len(entities)
    counts: Counter[str] = Counter()
    non_edict = 0
    for ent in entities:
        cls = str(ent.get("classname", "")).strip().lower()
        if not cls:
            continue
        if cls in NON_EDICT_ENTITY_CLASSES:
            non_edict += 1
            continue
        counts[cls] += 1
    used = sum(counts.values())
    free = max(0, int(max_edicts) - used)
    top_classes = tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5])
    return EdictBudgetReport(
        max_edicts=int(max_edicts),
        used_edicts=used,
        free_edicts=free,
        total_bsp_entities=total,
        non_edict_entities=non_edict,
        top_edict_classes=top_classes,
    )


def analyze_bsp_edict_budget(
    bsp_path: Path | str,
    *,
    max_edicts: int = SOURCE_MAX_EDICTS,
) -> EdictBudgetReport:
    """Read a compiled BSP entity lump and compute its Empires runtime edict budget."""

    entities = read_bsp_entities(bsp_path)
    return analyze_entity_list_edict_budget(entities, max_edicts=max_edicts)


def analyze_bsp_mprefab_pak_telemetry(bsp_path: Path | str) -> MprefabPakTelemetry | None:
    """Inspect a compiled BSP's pakfile lump for embedded ``mapire_custom`` `.mprefab` assets."""

    bsp = _read_bsp(Path(bsp_path))
    raw = bsp.lump(LUMP_PAKFILE)
    if not raw:
        return None
    asset_ids: set[str] = set()
    packed_files = 0
    packed_bytes = 0
    uncompressed_ok = True
    model_prefix = f"models/{MPREFAB_MODEL_NAMESPACE}/"
    mat_prefix = f"materials/models/{MPREFAB_MODEL_NAMESPACE}/"
    with zipfile.ZipFile(io.BytesIO(raw), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            norm = info.filename.replace("\\", "/").lstrip("/").lower()
            aid: str | None = None
            if norm.startswith(model_prefix):
                tail = norm[len(model_prefix):]
                aid = tail.split("/", 1)[0] if "/" in tail else None
            elif norm.startswith(mat_prefix):
                tail = norm[len(mat_prefix):]
                aid = tail.split("/", 1)[0] if "/" in tail else None
            if aid:
                asset_ids.add(aid)
                packed_files += 1
                packed_bytes += int(info.file_size)
                if info.compress_type != zipfile.ZIP_STORED:
                    uncompressed_ok = False
    if packed_files == 0:
        return None
    return MprefabPakTelemetry(
        asset_ids=tuple(sorted(asset_ids)),
        packed_files=packed_files,
        packed_bytes=packed_bytes,
        uncompressed_ok=uncompressed_ok,
    )


def build_compile_performance_report(
    stdout: str,
    stderr: str = "",
    *,
    bsp_path: Path | str | None = None,
    vvis_fast_requested: bool | None = None,
    compile_profile: CompileProfile | str | None = None,
    vvis_ran_hint: bool | None = None,
) -> CompilePerformanceReport:
    """Build a complete post-compile VVIS + Empires Edict performance report with warnings."""

    vvis = parse_vvis_telemetry(
        stdout,
        stderr,
        vvis_fast_requested=vvis_fast_requested,
        vvis_ran_hint=vvis_ran_hint,
    )
    edicts: EdictBudgetReport | None = None
    mprefab_pak: MprefabPakTelemetry | None = None
    if bsp_path is not None:
        p = Path(bsp_path)
        if p.is_file():
            try:
                edicts = analyze_bsp_edict_budget(p)
            except (BSPReadError, OSError, ValueError):
                edicts = None
            try:
                mprefab_pak = analyze_bsp_mprefab_pak_telemetry(p)
            except (PakfileError, OSError, ValueError, zipfile.BadZipFile):
                mprefab_pak = None

    profile_name: str | None = None
    is_release_profile = False
    if compile_profile is not None:
        parsed_prof = parse_compile_profile(compile_profile)
        profile_name = parsed_prof.value
        is_release_profile = parsed_prof is CompileProfile.FINAL_HDR

    warnings: list[CompileDiagnostic] = []
    if vvis.vvis_mode == "fast":
        release_note = (
            "Release build used VVIS -fast! "
            if is_release_profile
            else "VVIS ran in -fast mode (draft visibility — not suitable for a final release build): "
        )
        warnings.append(
            CompileDiagnostic(
                "vvis_fast_mode_active",
                (
                    f"{release_note}run Final HDR Release (Full VVIS) before shipping so mountains "
                    "properly occlude hidden valleys and maximize Empires client FPS."
                ),
                DiagnosticSeverity.WARNING,
            )
        )
    if vvis.avg_pvs_visible_pct is not None and vvis.avg_pvs_visible_pct > HIGH_PVS_VISIBLE_WARNING_PCT:
        warnings.append(
            CompileDiagnostic(
                "vvis_high_pvs_visible",
                (
                    f"Average PVS Visible is high ({vvis.avg_pvs_visible_pct:.1f}% > "
                    f"{HIGH_PVS_VISIBLE_WARNING_PCT:.0f}%): check mountain VIS blockers, open sightlines, "
                    "or use Full VVIS."
                ),
                DiagnosticSeverity.WARNING,
            )
        )
    if edicts is not None and edicts.free_edicts < EMPIRES_MIN_FREE_EDICTS_RECOMMENDED:
        warnings.append(
            CompileDiagnostic(
                "edict_budget_low_headroom",
                (
                    f"Low Empires runtime edict headroom: map uses {edicts.used_edicts}/{edicts.max_edicts} "
                    f"networked edicts ({edicts.free_edicts} free < {EMPIRES_MIN_FREE_EDICTS_RECOMMENDED} "
                    "recommended for 40-64 players + Commander buildings + tanks)."
                ),
                DiagnosticSeverity.WARNING,
            )
        )

    return CompilePerformanceReport(
        vvis=vvis,
        edicts=edicts,
        warnings=tuple(warnings),
        compile_profile=profile_name,
        mprefab_pak=mprefab_pak,
    )


def format_compile_performance_headline(report: CompilePerformanceReport) -> str:
    """Return a single compact summary line suitable for the Artifacts panel header."""

    parts: list[str] = []
    vvis = report.vvis
    mode_label = {
        "full": "Full",
        "fast": "-fast",
        "skipped": "Skipped",
        "unknown": "Unknown",
    }[vvis.vvis_mode]
    if vvis.portalclusters is not None or vvis.avg_pvs_visible_pct is not None:
        vvis_bits = [f"VVIS {mode_label}"]
        if vvis.avg_clusters_visible is not None and vvis.portalclusters is not None and vvis.avg_pvs_visible_pct is not None:
            vvis_bits.append(f"PVS {vvis.avg_pvs_visible_pct:.1f}% ({vvis.avg_clusters_visible:g}/{vvis.portalclusters} clusters)")
        elif vvis.portalclusters is not None:
            vvis_bits.append(f"{vvis.portalclusters} clusters")
        if vvis.numportals is not None:
            vvis_bits.append(f"{vvis.numportals} portals")
        if vvis.vvis_elapsed_seconds is not None:
            vvis_bits.append(f"{vvis.vvis_elapsed_seconds:.1f}s")
        parts.append(", ".join(vvis_bits))
    elif vvis.vvis_mode in ("fast", "full", "skipped"):
        parts.append(f"VVIS {mode_label}")

    if report.edicts is not None:
        ed = report.edicts
        parts.append(f"Edicts: {ed.used_edicts}/{ed.max_edicts} ({ed.free_edicts} free)")

    if report.mprefab_pak is not None and report.mprefab_pak.packed_files > 0:
        mp = report.mprefab_pak
        kb = mp.packed_bytes / 1024.0
        parts.append(f"Prefabs packed: {mp.asset_count} ({mp.packed_files} files, {kb:.0f} KB)")

    if report.warnings:
        codes = ", ".join(w.code for w in report.warnings)
        parts.append(f"WARNINGS: {codes}")

    return " | ".join(parts) if parts else "No VVIS/Edict telemetry recorded."


def format_compile_performance_report(report: CompilePerformanceReport) -> str:
    """Return a structured multi-line performance telemetry block for compile result details."""

    vvis = report.vvis
    mode_label = {
        "full": "Full (release visibility)",
        "fast": "-fast (draft/approximate)",
        "skipped": "Skipped (VBSP only)",
        "unknown": "Unknown",
    }[vvis.vvis_mode]
    lines: list[str] = ["Compile Performance Telemetry (VVIS & Empires Edict Budget):"]
    lines.append(f"  VVIS mode: {mode_label}")
    if vvis.portalclusters is not None or vvis.numportals is not None:
        pc_str = str(vvis.portalclusters) if vvis.portalclusters is not None else "—"
        np_str = str(vvis.numportals) if vvis.numportals is not None else "—"
        elapsed_str = f", elapsed: {vvis.vvis_elapsed_seconds:.1f}s" if vvis.vvis_elapsed_seconds is not None else ""
        lines.append(f"  Portal clusters: {pc_str} | Portals: {np_str}{elapsed_str}")
    if vvis.avg_clusters_visible is not None and vvis.avg_pvs_visible_pct is not None:
        pc_ref = f" / {vvis.portalclusters}" if vvis.portalclusters is not None else ""
        lines.append(
            f"  Average PVS Visible: {vvis.avg_pvs_visible_pct:.1f}% "
            f"({vvis.avg_clusters_visible:g}{pc_ref} clusters)"
        )
    if report.edicts is not None:
        ed = report.edicts
        headroom_tag = "OK" if ed.free_edicts >= EMPIRES_MIN_FREE_EDICTS_RECOMMENDED else "LOW HEADROOM"
        lines.append(
            f"  Empires Edict Budget: {ed.used_edicts} / {ed.max_edicts} networked edicts used "
            f"({ed.free_edicts} free — {headroom_tag}; >={EMPIRES_MIN_FREE_EDICTS_RECOMMENDED} recommended)"
        )
        if ed.top_edict_classes:
            top_str = ", ".join(f"{cls}={cnt}" for cls, cnt in ed.top_edict_classes)
            lines.append(f"  Top edict classes: {top_str}")
    if report.mprefab_pak is not None and report.mprefab_pak.packed_files > 0:
        mp = report.mprefab_pak
        mb = mp.packed_bytes / (1024.0 * 1024.0)
        ids_str = ", ".join(mp.asset_ids[:8]) + (f" (+{len(mp.asset_ids) - 8} more)" if len(mp.asset_ids) > 8 else "")
        zip_tag = "ZIP_STORED" if mp.uncompressed_ok else "COMPRESSED WARNING"
        lines.append(
            f"  Embedded .mprefab Pakfile: {mp.asset_count} asset(s), {mp.packed_files} file(s), "
            f"{mb:.2f} MB ({zip_tag}): {ids_str}"
        )
    if report.warnings:
        for warn in report.warnings:
            lines.append(f"  WARNING [{warn.code}]: {warn.message}")
    return "\n".join(lines)


def attach_compile_performance_telemetry(
    result: CompileResult,
    *,
    vvis_fast_requested: bool | None = None,
    compile_profile: CompileProfile | str | None = None,
    vvis_ran_hint: bool | None = None,
) -> CompileResult:
    """Attach a :class:`CompilePerformanceReport` and warning diagnostics to *result* (off main thread)."""

    report = build_compile_performance_report(
        result.stdout,
        result.stderr,
        bsp_path=result.output_bsp_path,
        vvis_fast_requested=vvis_fast_requested,
        compile_profile=compile_profile,
        vvis_ran_hint=vvis_ran_hint,
    )
    existing_codes = {d.code for d in result.diagnostics}
    new_warnings = tuple(w for w in report.warnings if w.code not in existing_codes)
    return replace(
        result,
        diagnostics=(*result.diagnostics, *new_warnings),
        performance_report=report,
    )


__all__ = [
    "CompilePerformanceReport",
    "EMPIRES_MIN_FREE_EDICTS_RECOMMENDED",
    "EdictBudgetReport",
    "HIGH_PVS_VISIBLE_WARNING_PCT",
    "MprefabPakTelemetry",
    "NON_EDICT_ENTITY_CLASSES",
    "SOURCE_MAX_EDICTS",
    "VvisMode",
    "VvisTelemetry",
    "analyze_bsp_edict_budget",
    "analyze_bsp_mprefab_pak_telemetry",
    "analyze_entity_list_edict_budget",
    "attach_compile_performance_telemetry",
    "build_compile_performance_report",
    "format_compile_performance_headline",
    "format_compile_performance_report",
    "parse_vvis_telemetry",
]
