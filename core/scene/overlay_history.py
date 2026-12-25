"""Non-destructive VMF overlay sidecar persistence, reconciliation & undo history.

Pure structural extraction from ``core/scene/overlay.py`` to keep both modules
well below the 1,000-line ratchet. Zero Qt, OpenGL, ``srctools``, ``source/``,
``ui/``, or ``tools/`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Callable, Literal

from .interfaces import SceneWarning
from .vmf_balance_audit import VmfMirrorAxis

if TYPE_CHECKING:
    from .overlay import VmfCameraBookmark, VmfOverlayDocument

EntityOverrideOp = Literal["move", "delete", "set_kv", "scale"]


@dataclass(frozen=True)
class OverlayConflict:
    """One orphaned Hammer ID detected when reconciling ``*.mapire.json`` with a changed VMF."""

    hammer_id: int
    op: EntityOverrideOp
    reason: str


@dataclass(frozen=True)
class OverlayReconciliation:
    """Result of checking a loaded ``*.mapire.json`` against the current read-only base VMF."""

    sha256_matches: bool
    expected_sha256: str
    actual_sha256: str
    conflicts: tuple[OverlayConflict, ...]
    warnings: tuple[SceneWarning, ...]
    applied_override_count: int


_CHECKPOINT_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_checkpoint_label(label: str) -> str:
    """Validate a cross-platform filename-safe checkpoint label (1..64 ``[A-Za-z0-9_-]`` chars)."""
    cleaned = str(label or "").strip()
    if not _CHECKPOINT_LABEL_RE.match(cleaned):
        raise ValueError(
            f"Invalid checkpoint_label {label!r}: expected 1..64 alphanumeric/underscore/hyphen characters."
        )
    return cleaned


def default_sidecar_path(source_vmf_path: str | Path) -> Path:
    """Return ``<mapname>.mapire.json`` sitting alongside ``source_vmf_path``."""
    src = Path(source_vmf_path)
    return src.with_name(f"{src.stem}.mapire.json")


def checkpoint_stem_for_path(main_path: str | Path) -> str:
    """Return canonical map/project stem stripping ``.mapire.json`` or ``.json``."""
    p = Path(main_path)
    name = p.name
    if name.lower().endswith(".mapire.json"):
        return name[: -len(".mapire.json")]
    if name.lower().endswith(".json"):
        return name[: -len(".json")]
    return p.stem


def checkpoint_sidecar_path(main_overlay_path: str | Path, checkpoint_label: str) -> Path:
    """Return ``<stem>.checkpoint_<label>.mapire.json`` in the same folder as ``main_overlay_path``."""
    clean_label = validate_checkpoint_label(checkpoint_label)
    p = Path(main_overlay_path)
    stem = checkpoint_stem_for_path(p)
    return p.with_name(f"{stem}.checkpoint_{clean_label}.mapire.json")


def procedural_checkpoint_path(main_project_path: str | Path, checkpoint_label: str) -> Path:
    """Return ``<stem>.checkpoint_<label><suffix>`` in the same folder as ``main_project_path``."""
    clean_label = validate_checkpoint_label(checkpoint_label)
    p = Path(main_project_path)
    suffix = p.suffix or ".json"
    return p.with_name(f"{p.stem}.checkpoint_{clean_label}{suffix}")


def resolve_checkpoint_file(
    main_path: str | Path,
    checkpoint_label: str,
    *,
    workflow: str = "vmf_overlay",
) -> Path:
    """Resolve the checkpoint snapshot path for *workflow* without touching disk."""
    if str(workflow or "").strip().lower() == "vmf_overlay":
        return checkpoint_sidecar_path(main_path, checkpoint_label)
    return procedural_checkpoint_path(main_path, checkpoint_label)


def list_checkpoint_files(
    main_path: str | Path,
    *,
    workflow: str = "vmf_overlay",
    label_filter: str | None = None,
) -> list[dict[str, Any]]:
    """List existing named checkpoint files alongside *main_path*, newest first."""
    p = Path(main_path)
    folder = p.parent
    if not folder.is_dir():
        return []
    is_vmf = str(workflow or "").strip().lower() == "vmf_overlay"
    stem = checkpoint_stem_for_path(p) if is_vmf else p.stem
    suffix = ".mapire.json" if is_vmf else (p.suffix or ".json")
    pattern = re.compile(
        rf"^{re.escape(stem)}\.checkpoint_([A-Za-z0-9][A-Za-z0-9_-]{{0,63}}){re.escape(suffix)}$",
        re.IGNORECASE,
    )
    flt = str(label_filter or "").strip().lower()
    rows: list[dict[str, Any]] = []
    for entry in folder.iterdir():
        if not entry.is_file():
            continue
        name = entry.name
        if not is_vmf and name.lower().endswith(".mapire.json"):
            continue
        m = pattern.match(name)
        if not m:
            continue
        label = m.group(1)
        if flt and flt not in label.lower():
            continue
        try:
            st = entry.stat()
            mtime = float(st.st_mtime)
            size_b = int(st.st_size)
        except OSError:
            mtime = 0.0
            size_b = 0
        rows.append(
            {
                "checkpoint_label": label,
                "path": str(entry.resolve()),
                "filename": name,
                "size_bytes": size_b,
                "mtime_epoch": round(mtime, 2),
                "mtime_utc": datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat() if mtime > 0 else None,
            }
        )
    rows.sort(key=lambda item: (-float(item["mtime_epoch"]), str(item["checkpoint_label"]).lower()))
    return rows


def save_overlay_sidecar(overlay: VmfOverlayDocument, path: str | Path) -> Path:
    """Atomically write ``overlay`` as formatted deterministic JSON."""
    from ..atomic_io import atomic_write_text

    out = Path(path)
    text = json.dumps(overlay.to_dict(), indent=2, ensure_ascii=False) + "\n"
    return atomic_write_text(out, text, encoding="utf-8", newline="\n")


def load_overlay_sidecar(path: str | Path) -> VmfOverlayDocument:
    """Load and validate a ``*.mapire.json`` sidecar file."""
    from .overlay import VmfOverlayDocument

    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in sidecar {p.name}: {exc}") from exc
    return VmfOverlayDocument.from_dict(raw)


def reconcile_overlay_with_base(
    overlay: VmfOverlayDocument,
    *,
    base_sha256: str,
    base_hammer_ids: frozenset[int],
    base_solid_ids: frozenset[int] | None = None,
) -> OverlayReconciliation:
    """Validate SHA-256 and detect orphaned Hammer IDs when loading an overlay over a base VMF."""
    warnings: list[SceneWarning] = []
    conflicts: list[OverlayConflict] = []

    sha_ok = (not overlay.source_vmf_sha256) or (overlay.source_vmf_sha256 == base_sha256)
    if not sha_ok:
        warnings.append(
            SceneWarning(
                code="VMF_SHA256_MISMATCH",
                severity="warning",
                message=(
                    f"Base VMF SHA-256 changed (sidecar expects {overlay.source_vmf_sha256[:12]}…, "
                    f"loaded {base_sha256[:12]}…). If the VMF was edited in Hammer or re-decompiled "
                    "with BSPSource, Hammer IDs may have shifted."
                ),
            )
        )

    applied = 0
    seen_conflict_hids: set[int] = set()
    for ov in overlay.entity_overrides:
        if ov.hammer_id not in base_hammer_ids:
            seen_conflict_hids.add(int(ov.hammer_id))
            conflicts.append(
                OverlayConflict(
                    hammer_id=ov.hammer_id,
                    op=ov.op,
                    reason=f"Hammer ID {ov.hammer_id} no longer exists in the current base VMF (skipped).",
                )
            )
        else:
            applied += 1
    for iov in overlay.entity_io_overrides:
        hid = int(iov.hammer_id)
        if hid not in base_hammer_ids and hid not in seen_conflict_hids:
            seen_conflict_hids.add(hid)
            conflicts.append(
                OverlayConflict(
                    hammer_id=hid,
                    op="set_kv",
                    reason=f"Hammer ID {hid} (I/O override) no longer exists in the current base VMF (skipped).",
                )
            )

    if conflicts:
        sample = ", ".join(str(c.hammer_id) for c in conflicts[:8])
        more = f" (+{len(conflicts) - 8} more)" if len(conflicts) > 8 else ""
        warnings.append(
            SceneWarning(
                code="OVERLAY_ORPHANED_HAMMER_IDS",
                severity="warning",
                message=(
                    f"{len(conflicts)} orphaned Hammer ID override(s) found in sidecar and safely "
                    f"skipped: {sample}{more}."
                ),
            )
        )

    if base_solid_ids is not None and overlay.replaced_world_solid_ids:
        orphaned_solids = [int(sid) for sid in overlay.replaced_world_solid_ids if int(sid) not in base_solid_ids]
        if orphaned_solids:
            sample_s = ", ".join(str(sid) for sid in orphaned_solids[:8])
            more_s = f" (+{len(orphaned_solids) - 8} more)" if len(orphaned_solids) > 8 else ""
            warnings.append(
                SceneWarning(
                    code="OVERLAY_ORPHANED_REPLACED_SOLIDS",
                    severity="warning",
                    message=(
                        f"{len(orphaned_solids)} thawed base solid ID(s) no longer exist in the current VMF "
                        f"({sample_s}{more_s}); run Smart Rebase to re-match shifted solid IDs."
                    ),
                )
            )

    return OverlayReconciliation(
        sha256_matches=sha_ok,
        expected_sha256=overlay.source_vmf_sha256,
        actual_sha256=base_sha256,
        conflicts=tuple(conflicts),
        warnings=tuple(warnings),
        applied_override_count=applied,
    )


class OverlayHistory:
    """Deterministic undo/redo history stack with coalesced live-preview transactions."""

    def __init__(self, initial: VmfOverlayDocument, *, max_depth: int = 200) -> None:
        self._stack: list[VmfOverlayDocument] = [initial]
        self._revs: list[int] = [0]
        self._next_rev: int = 1
        self._index: int = 0
        self._saved_rev: int | None = 0
        self._max_depth = max(10, int(max_depth))
        self._preview_base: VmfOverlayDocument | None = None
        self._preview_key: str | None = None

    @property
    def current(self) -> VmfOverlayDocument:
        return self._stack[self._index]

    @property
    def current_rev(self) -> int:
        return self._revs[self._index]

    @property
    def saved_rev(self) -> int | None:
        return self._saved_rev

    @property
    def has_active_preview(self) -> bool:
        return self._preview_base is not None

    @property
    def active_preview_key(self) -> str | None:
        return self._preview_key

    @property
    def undo_depth(self) -> int:
        pending = (
            1
            if (self._preview_base is not None and self._stack[self._index] != self._preview_base)
            else 0
        )
        return self._index + pending

    @property
    def can_undo(self) -> bool:
        return self.undo_depth > 0

    @property
    def can_redo(self) -> bool:
        return self._preview_base is None and self._index < len(self._stack) - 1

    @property
    def is_dirty(self) -> bool:
        if self._preview_base is not None and self._stack[self._index] != self._preview_base:
            return True
        return self._revs[self._index] != self._saved_rev

    def _push_committed(self, nxt: VmfOverlayDocument) -> VmfOverlayDocument:
        if nxt == self.current:
            return self.current
        del self._stack[self._index + 1 :]
        del self._revs[self._index + 1 :]
        rev = self._next_rev
        self._next_rev += 1
        self._stack.append(nxt)
        self._revs.append(rev)
        self._index += 1
        if len(self._stack) > self._max_depth:
            overflow = len(self._stack) - self._max_depth
            del self._stack[:overflow]
            del self._revs[:overflow]
            self._index -= overflow
        return nxt

    def preview(
        self,
        nxt: VmfOverlayDocument,
        *,
        transaction_key: str | None = None,
    ) -> VmfOverlayDocument:
        """Apply an interactive live-preview snapshot without pushing intermediate undo steps."""
        if (
            self._preview_base is not None
            and self._preview_key is not None
            and transaction_key is not None
            and transaction_key != self._preview_key
        ):
            self.commit()
        if self._preview_base is None:
            self._preview_base = self._stack[self._index]
            self._preview_key = transaction_key
        elif self._preview_key is None and transaction_key is not None:
            self._preview_key = transaction_key
        self._stack[self._index] = nxt
        return nxt

    def commit(
        self,
        nxt: VmfOverlayDocument | None = None,
        *,
        transaction_key: str | None = None,
    ) -> VmfOverlayDocument:
        """Finalize any active preview transaction into a single atomic undo step."""
        if nxt is None:
            if self._preview_base is None:
                return self.current
            target = self._stack[self._index]
            base = self._preview_base
            self._preview_base = None
            self._preview_key = None
            self._stack[self._index] = base
            return self._push_committed(target)
        if self._preview_base is not None:
            if self._preview_key is not None and transaction_key != self._preview_key:
                # An unrelated discrete edit interrupted an open preview: preserve the preview
                # as its own atomic undo step first so baselines never merge or corrupt.
                self.commit()
                return self._push_committed(nxt)
            base = self._preview_base
            self._preview_base = None
            self._preview_key = None
            self._stack[self._index] = base
        return self._push_committed(nxt)

    def cancel_preview(self) -> VmfOverlayDocument | None:
        """Discard an uncommitted live preview and restore the pre-interaction snapshot."""
        if self._preview_base is None:
            return None
        base = self._preview_base
        self._preview_base = None
        self._preview_key = None
        self._stack[self._index] = base
        return base

    def push(self, nxt: VmfOverlayDocument) -> VmfOverlayDocument:
        if self._preview_base is not None:
            self.commit()
        return self._push_committed(nxt)

    def undo(self) -> VmfOverlayDocument | None:
        if self._preview_base is not None:
            self.commit()
        if self._index <= 0:
            return None
        self._index -= 1
        return self._stack[self._index]

    def redo(self) -> VmfOverlayDocument | None:
        if not self.can_redo:
            return None
        self._index += 1
        return self._stack[self._index]

    def mark_saved(self) -> None:
        if self._preview_base is not None:
            self.commit()
        self._saved_rev = self._revs[self._index]

    def rewrite_snapshots(
        self,
        transform: Callable[[VmfOverlayDocument], VmfOverlayDocument],
    ) -> bool:
        """Rewrite retained snapshots (and active preview base) in place without pushing Undo."""
        changed = False
        for idx, snap in enumerate(self._stack):
            updated = transform(snap)
            if updated != snap:
                self._stack[idx] = updated
                changed = True
        if self._preview_base is not None:
            updated_base = transform(self._preview_base)
            if updated_base != self._preview_base:
                self._preview_base = updated_base
                changed = True
        return changed


class OverlaySidecarMetadata:
    """Sidecar/session metadata stored outside ``OverlayHistory`` (camera bookmarks, mirror axis)."""

    def __init__(
        self,
        initial_bookmarks: tuple[VmfCameraBookmark, ...] = (),
        initial_mirror_axis: VmfMirrorAxis | None = None,
    ) -> None:
        norm = tuple(sorted(initial_bookmarks, key=lambda bm: bm.slot))
        norm_axis = initial_mirror_axis if initial_mirror_axis is not None else VmfMirrorAxis()
        self._camera_bookmarks: tuple[VmfCameraBookmark, ...] = norm
        self._saved_camera_bookmarks: tuple[VmfCameraBookmark, ...] = norm
        self._mirror_axis: VmfMirrorAxis = norm_axis
        self._saved_mirror_axis: VmfMirrorAxis = norm_axis
        self._external_dirty: bool = False
        self._view_cache: tuple[int, tuple[VmfCameraBookmark, ...], VmfMirrorAxis, VmfOverlayDocument] | None = None

    @property
    def camera_bookmarks(self) -> tuple[VmfCameraBookmark, ...]:
        return self._camera_bookmarks

    @property
    def mirror_axis(self) -> VmfMirrorAxis:
        return self._mirror_axis

    @property
    def is_dirty(self) -> bool:
        return (
            self._external_dirty
            or (self._camera_bookmarks != self._saved_camera_bookmarks)
            or (self._mirror_axis != self._saved_mirror_axis)
        )

    def mark_external_dirty(self) -> None:
        self._external_dirty = True
        self._view_cache = None

    def reset(
        self,
        bookmarks: tuple[VmfCameraBookmark, ...],
        mirror_axis: VmfMirrorAxis | None = None,
        *,
        mark_saved: bool = True,
    ) -> None:
        norm = tuple(sorted(bookmarks, key=lambda bm: bm.slot))
        norm_axis = mirror_axis if mirror_axis is not None else VmfMirrorAxis()
        self._camera_bookmarks = norm
        self._mirror_axis = norm_axis
        if mark_saved:
            self._saved_camera_bookmarks = norm
            self._saved_mirror_axis = norm_axis
            self._external_dirty = False
        self._view_cache = None

    def mark_saved(self) -> None:
        self._saved_camera_bookmarks = self._camera_bookmarks
        self._saved_mirror_axis = self._mirror_axis
        self._external_dirty = False

    def set_mirror_axis(self, axis: VmfMirrorAxis | None) -> VmfMirrorAxis:
        norm_axis = axis if axis is not None else VmfMirrorAxis()
        if norm_axis != self._mirror_axis:
            self._mirror_axis = norm_axis
            self._view_cache = None
        return self._mirror_axis

    def set_camera_bookmark(self, bookmark: VmfCameraBookmark) -> tuple[VmfCameraBookmark, ...]:
        kept = [bm for bm in self._camera_bookmarks if bm.slot != bookmark.slot]
        kept.append(bookmark)
        norm = tuple(sorted(kept, key=lambda bm: bm.slot))
        if norm != self._camera_bookmarks:
            self._camera_bookmarks = norm
            self._view_cache = None
        return self._camera_bookmarks

    def remove_camera_bookmark(self, slot: int) -> bool:
        target = int(slot)
        kept = tuple(bm for bm in self._camera_bookmarks if bm.slot != target)
        if len(kept) == len(self._camera_bookmarks):
            return False
        self._camera_bookmarks = kept
        self._view_cache = None
        return True

    def attach_to(self, doc: VmfOverlayDocument) -> VmfOverlayDocument:
        bms = self._camera_bookmarks
        m_axis = self._mirror_axis
        persisted_axis = None if m_axis.is_default else m_axis
        if not bms and persisted_axis is None:
            return doc
        cached = self._view_cache
        if cached is not None and cached[0] == id(doc) and cached[1] == bms and cached[2] == m_axis:
            return cached[3]
        merged = replace(doc, camera_bookmarks=bms, mirror_axis=persisted_axis)
        self._view_cache = (id(doc), bms, m_axis, merged)
        return merged


__all__ = [
    "EntityOverrideOp",
    "OverlayConflict",
    "OverlayHistory",
    "OverlayReconciliation",
    "OverlaySidecarMetadata",
    "checkpoint_sidecar_path",
    "checkpoint_stem_for_path",
    "default_sidecar_path",
    "list_checkpoint_files",
    "load_overlay_sidecar",
    "procedural_checkpoint_path",
    "reconcile_overlay_with_base",
    "resolve_checkpoint_file",
    "save_overlay_sidecar",
    "validate_checkpoint_label",
]
