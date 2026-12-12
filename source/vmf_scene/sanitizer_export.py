"""Source-layer BSPSource-Decompile-Sanitizer dry-run analyzer & export-time applier (VMF 6c).

Runs dry-run analysis off the Qt main thread via :class:`source.vmf_scene_io_service.VmfSceneIoService`
and applies configured cleanup rules strictly during non-destructive VMF export (never mutating
the loaded original ``.vmf`` file):
- Downsample Power-4 (17x17) displacements to safe Power-3 (9x9) via ``srctools_adapter``.
- Replace or remove audited banned props (preserving VRAD foliage flags for foliage replacements).
- Patch ``rockcliff_cluster*`` skin 0 (broken ``$ssbump``) to safe skin (default skin 2).
- Snap floating/buried ``prop_static`` entities onto surface Z.
- Optionally filter ``< 1 HU`` BSPSource micro-brushes and degenerate/collinear solids.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Mapping

from srctools import Keyvalues, VMF
from srctools.vmf import Solid

from core.scene.vmf_audit import (
    is_banned_prop_model_path,
    is_foliage_model_path,
    is_rockcliff_cluster_skin0,
    normalize_asset_path,
)
from core.scene.vmf_backend import VmfOverlaySceneBackend
from core.scene.vmf_math import fmt_num as _fmt_num
from core.scene.vmf_sanitizer import (
    VmfSanitizerConfig,
    VmfSanitizerDryRunReport,
    VmfSanitizerFinding,
    collect_entity_sanitizer_findings,
    resolve_banned_prop_replacement,
)

from ._locale import c_numeric_locale
from .loader import _ReconstructedSolid, _reconstruct_solid_faces, _reconstruct_solids_batch
from .srctools_adapter import downsample_displacement_side_power4_to_power3, iter_vmf_solids


def _parse_vmf_readonly(path: Path) -> VMF:
    text = path.read_text(encoding="utf-8", errors="replace")
    with c_numeric_locale():
        return VMF.parse(Keyvalues.parse(text, str(path)))


@dataclass(frozen=True)
class VmfSanitizerExportSummary:
    """Counters recorded when export-time BSPSource sanitization runs on a VMF."""

    power4_downsampled: int = 0
    banned_props_fixed: int = 0
    rockcliff_skin0_patched: int = 0
    props_snapped: int = 0
    micro_brushes_removed: int = 0
    degenerate_solids_removed: int = 0

    @property
    def total_changes(self) -> int:
        return (
            self.power4_downsampled
            + self.banned_props_fixed
            + self.rockcliff_skin0_patched
            + self.props_snapped
            + self.micro_brushes_removed
            + self.degenerate_solids_removed
        )


def _solid_id_int(solid: Solid) -> int:
    try:
        return int(solid.id)
    except (TypeError, ValueError):
        return -1


def _side_id_int(side: object) -> int:
    try:
        return int(getattr(side, "id", -1))
    except (TypeError, ValueError):
        return -1


def _ent_id_int(ent: object) -> int | None:
    try:
        return int(getattr(ent, "id"))
    except (TypeError, ValueError, AttributeError):
        return None


def _classify_reconstructed_solid(
    solid: Solid,
    rec: _ReconstructedSolid | None,
    *,
    micro_threshold_hu: float,
) -> tuple[bool, bool, tuple[float, float, float] | None]:
    if rec is None:
        pts = [pt for side in solid.sides for pt in (side.planes or ())]
        if pts:
            cx = sum(float(p.x) for p in pts) / len(pts)
            cy = sum(float(p.y) for p in pts) / len(pts)
            cz = sum(float(p.z) for p in pts) / len(pts)
            return True, False, (cx, cy, cz)
        return True, False, None
    cx = 0.5 * (rec.bmin[0] + rec.bmax[0])
    cy = 0.5 * (rec.bmin[1] + rec.bmax[1])
    cz = 0.5 * (rec.bmin[2] + rec.bmax[2])
    dx = rec.bmax[0] - rec.bmin[0]
    dy = rec.bmax[1] - rec.bmin[1]
    dz = rec.bmax[2] - rec.bmin[2]
    is_micro = bool(dx < micro_threshold_hu and dy < micro_threshold_hu and dz < micro_threshold_hu)
    return False, is_micro, (cx, cy, cz)


def _classify_solid_geometry(
    solid: Solid,
    owner_classname: str,
    owner_id: int | None,
    *,
    micro_threshold_hu: float,
) -> tuple[bool, bool, tuple[float, float, float] | None]:
    """Return ``(is_degenerate, is_micro, centroid_or_none)`` for *solid*."""
    rec = _reconstruct_solid_faces(solid, owner_classname, owner_id)
    return _classify_reconstructed_solid(solid, rec, micro_threshold_hu=micro_threshold_hu)


def analyze_vmf_sanitizer_dry_run(
    backend: VmfOverlaySceneBackend,
    config: VmfSanitizerConfig,
) -> VmfSanitizerDryRunReport:
    """Compute a complete non-destructive dry-run preview of BSPSource cleanup actions."""
    findings: list[VmfSanitizerFinding] = []
    p4_count = 0
    micro_count = 0
    degen_count = 0

    vmf_path = Path(backend.base_data.source_vmf_path) if backend.base_data.source_vmf_path else None
    deleted_ids = backend.overlay.deleted_hammer_ids()

    if vmf_path is not None and vmf_path.is_file():
        vmf = _parse_vmf_readonly(vmf_path)

        # Inspect worldspawn & surviving brush-entity solids
        solid_entries: list[tuple[Solid, str, int | None]] = [(s, "worldspawn", None) for s in vmf.brushes]
        for ent in vmf.entities:
            eid = _ent_id_int(ent)
            if eid is not None and eid in deleted_ids:
                continue
            cls_name = str(ent.get("classname", "")).strip().lower()
            for s in ent.solids:
                solid_entries.append((s, cls_name, eid))

        non_disp_indices: list[int] = []
        non_disp_specs: list[tuple[Solid, str, int | None]] = []
        if config.filter_micro_brushes or config.filter_degenerate_faces:
            for idx_s, (solid, owner_cls, owner_id) in enumerate(solid_entries):
                if not any(getattr(side, "is_disp", False) for side in solid.sides):
                    non_disp_indices.append(idx_s)
                    non_disp_specs.append((solid, owner_cls, owner_id))
        reconstructed_by_idx: dict[int, _ReconstructedSolid | None] = (
            dict(zip(non_disp_indices, _reconstruct_solids_batch(non_disp_specs)))
            if non_disp_specs
            else {}
        )

        for idx_s, (solid, owner_cls, owner_id) in enumerate(solid_entries):
            sid_solid = _solid_id_int(solid)
            if config.downsample_power4_displacements:
                for side in solid.sides:
                    if getattr(side, "is_disp", False) and int(getattr(side, "disp_power", 0) or 0) >= 4:
                        side_id = _side_id_int(side)
                        p4_count += 1
                        pos = (float(side.disp_pos.x), float(side.disp_pos.y), float(side.disp_pos.z))
                        findings.append(
                            VmfSanitizerFinding(
                                rule="power4_disp",
                                severity="error",
                                target_id=f"side:{side_id}",
                                hammer_id=side_id,
                                summary=f"Downsample Power-{side.disp_power} displacement Side #{side_id} → Power-3 (9×9)",
                                detail=(
                                    "Prevents Empires 2.39.4 vphysics/qhull crashes and VBSP LUMP_PHYSDISP "
                                    "disablement while preserving exact shared seam vertices."
                                ),
                                position=pos,
                            )
                        )

            if idx_s in reconstructed_by_idx:
                is_degen, is_micro, centroid = _classify_reconstructed_solid(
                    solid,
                    reconstructed_by_idx[idx_s],
                    micro_threshold_hu=config.micro_brush_threshold_hu,
                )
                if is_degen and config.filter_degenerate_faces:
                    degen_count += 1
                    findings.append(
                        VmfSanitizerFinding(
                            rule="degenerate_solid",
                            severity="warning",
                            target_id=f"solid:{sid_solid}",
                            hammer_id=sid_solid,
                            summary=f"Filter degenerate solid #{sid_solid} ({owner_cls})",
                            detail="Solid has invalid/collinear face planes and cannot reconstruct a convex hull.",
                            position=centroid,
                        )
                    )
                elif is_micro and config.filter_micro_brushes:
                    micro_count += 1
                    findings.append(
                        VmfSanitizerFinding(
                            rule="micro_brush",
                            severity="info",
                            target_id=f"solid:{sid_solid}",
                            hammer_id=sid_solid,
                            summary=f"Filter < {config.micro_brush_threshold_hu:g} HU micro-brush #{sid_solid} ({owner_cls})",
                            detail="Typical BSPSource decompile sliver brush; safe to strip on export.",
                            position=centroid,
                        )
                    )
    else:
        # Synthetic in-memory fallback (no VMF file on disk)
        if config.downsample_power4_displacements:
            for patch in backend.base_data.displacement_patches:
                if patch.power >= 4:
                    p4_count += 1
                    findings.append(
                        VmfSanitizerFinding(
                            rule="power4_disp",
                            severity="error",
                            target_id=f"side:{patch.side_id}",
                            hammer_id=patch.side_id,
                            summary=f"Downsample Power-{patch.power} displacement Side #{patch.side_id} → Power-3",
                            detail="Power-4 displacement detected in base displacement patches.",
                        )
                    )

    ent_findings, snap_targets = collect_entity_sanitizer_findings(
        backend.objects.active_objects(),
        backend.surface,
        config,
    )
    findings.extend(ent_findings)

    banned_cnt = sum(1 for f in ent_findings if f.rule == "banned_prop")
    rock_cnt = sum(1 for f in ent_findings if f.rule == "rockcliff_skin0")
    snap_cnt = sum(1 for f in ent_findings if f.rule == "snap_prop")

    return VmfSanitizerDryRunReport(
        scene_name=backend.scene_name,
        config=config,
        findings=tuple(findings),
        power4_count=p4_count,
        banned_prop_count=banned_cnt,
        rockcliff_skin0_count=rock_cnt,
        snap_prop_count=snap_cnt,
        micro_brush_count=micro_count,
        degenerate_solid_count=degen_count,
        computed_snap_targets=snap_targets,
    )


def apply_sanitizer_to_vmf(
    vmf: VMF,
    config: VmfSanitizerConfig | None,
    *,
    snap_targets: Mapping[int, float] | None = None,
) -> VmfSanitizerExportSummary:
    """Apply enabled BSPSource sanitizer rules deterministically to an in-memory export *vmf*."""
    if config is None or config.is_empty:
        return VmfSanitizerExportSummary()

    p4_down = 0
    banned_fixed = 0
    rock_patched = 0
    props_snapped = 0
    micro_removed = 0
    degen_removed = 0

    # 1) Filter micro-brushes & degenerate solids (never dropping displacement carriers)
    if config.filter_micro_brushes or config.filter_degenerate_faces:
        kept_world: list[Solid] = []
        for solid in list(vmf.brushes):
            if any(getattr(side, "is_disp", False) for side in solid.sides):
                kept_world.append(solid)
                continue
            is_degen, is_micro, _ = _classify_solid_geometry(
                solid, "worldspawn", None, micro_threshold_hu=config.micro_brush_threshold_hu
            )
            if is_degen and config.filter_degenerate_faces:
                degen_removed += 1
                continue
            if is_micro and config.filter_micro_brushes:
                micro_removed += 1
                continue
            kept_world.append(solid)
        if len(kept_world) != len(vmf.brushes):
            vmf.brushes[:] = kept_world

        empty_detail_ents: list[object] = []
        for ent in list(vmf.entities):
            if not ent.solids:
                continue
            cls_l = str(ent.get("classname", "")).strip().lower()
            eid = _ent_id_int(ent)
            kept_solids: list[Solid] = []
            for solid in list(ent.solids):
                if any(getattr(side, "is_disp", False) for side in solid.sides):
                    kept_solids.append(solid)
                    continue
                is_degen, is_micro, _ = _classify_solid_geometry(
                    solid, cls_l, eid, micro_threshold_hu=config.micro_brush_threshold_hu
                )
                if is_degen and config.filter_degenerate_faces:
                    degen_removed += 1
                    continue
                if is_micro and config.filter_micro_brushes:
                    micro_removed += 1
                    continue
                kept_solids.append(solid)
            if len(kept_solids) != len(ent.solids):
                ent.solids[:] = kept_solids
                if not kept_solids and cls_l == "func_detail":
                    empty_detail_ents.append(ent)
        for ent in empty_detail_ents:
            vmf.remove_ent(ent)  # type: ignore[arg-type]

    # 2) Downsample Power-4 displacements -> safe Power-3 (runs after sculpt deltas so edits survive!)
    if config.downsample_power4_displacements:
        for solid in iter_vmf_solids(vmf):
            for idx, side in enumerate(solid.sides):
                if getattr(side, "is_disp", False) and int(getattr(side, "disp_power", 0) or 0) == 4:
                    downsampled = downsample_displacement_side_power4_to_power3(vmf, side)
                    if downsampled is not None:
                        solid.sides[idx] = downsampled
                        p4_down += 1

    # 3) Entity fixes: banned props, rockcliff_cluster* skin 0, and floating/buried prop snap
    resolved_snaps: dict[int, float] = dict(config.snap_target_map())
    if snap_targets:
        for hid, z_val in snap_targets.items():
            resolved_snaps[int(hid)] = float(z_val)

    for ent in list(vmf.entities):
        mdl = normalize_asset_path(str(ent.get("model", "")))
        hid = _ent_id_int(ent)

        if config.replace_banned_props and mdl and is_banned_prop_model_path(mdl):
            if config.banned_prop_action == "delete":
                vmf.remove_ent(ent)
                banned_fixed += 1
                continue
            repl = resolve_banned_prop_replacement(mdl)
            if repl:
                ent["model"] = repl
                if is_foliage_model_path(repl):
                    ent["disableselfshadowing"] = "1"
                    ent["ignorenormals"] = "1"
                banned_fixed += 1
                mdl = repl

        if config.patch_rockcliff_skin0 and mdl and is_rockcliff_cluster_skin0(mdl, ent.get("skin", "0")):
            ent["skin"] = str(int(config.rockcliff_safe_skin))
            rock_patched += 1

        if config.snap_floating_buried_props and hid is not None and hid in resolved_snaps:
            raw_o = str(ent.get("origin", "")).strip().split()
            if len(raw_o) >= 3:
                try:
                    ox, oy, oz = float(raw_o[0]), float(raw_o[1]), float(raw_o[2])
                    new_z = float(resolved_snaps[hid])
                    if math.isfinite(new_z) and abs(new_z - oz) >= 1e-3:
                        ent["origin"] = f"{_fmt_num(ox)} {_fmt_num(oy)} {_fmt_num(new_z)}"
                        props_snapped += 1
                except ValueError:
                    pass

    return VmfSanitizerExportSummary(
        power4_downsampled=p4_down,
        banned_props_fixed=banned_fixed,
        rockcliff_skin0_patched=rock_patched,
        props_snapped=props_snapped,
        micro_brushes_removed=micro_removed,
        degenerate_solids_removed=degen_removed,
    )


__all__ = [
    "VmfSanitizerExportSummary",
    "analyze_vmf_sanitizer_dry_run",
    "apply_sanitizer_to_vmf",
]
