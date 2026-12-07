"""Stateless QObject workers for asynchronous VPK StudioMDL, static-prop discovery, and material catalog I/O (Stage 7a).

Offloads heavy VPK directory parsing, StudioMDL mesh decoding, ``$staticprop`` header
scanning, VMT shader catalog listing, and VTF-to-PNG thumbnail pre-warming off the Qt
main thread for ``PropPickerDialog``, ``PropCategoriesDialog``, ``TexturesPanel``, and
``MaterialPickerDialog``.

Never touches ``EditorSession``, ``QWidget``, ``QPixmap``, ``QIcon``, or OpenGL objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, Signal, Slot

from source.material_catalog import MaterialCatalog, MaterialCatalogEntry, MaterialCatalogError
from source.material_thumbnails import MaterialThumbnailCache
from source.mdl_read import ParsedModel, game_model_library
from source.prop_catalog import AuditedPropEntry, discover_vpk_static_props


@dataclass(frozen=True)
class VpkModelPreviewRequest:
    """Immutable request to decode one StudioMDL preview mesh from Empires VPKs."""

    job_id: int
    game_dir: Path
    model_path: str
    skin: int = 0
    max_texture_px: int = 256
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)


@dataclass(frozen=True)
class VpkModelPreviewResult:
    """Immutable decoded StudioMDL preview payload."""

    request: VpkModelPreviewRequest
    parsed_model: ParsedModel | None


class VpkModelPreviewWorker(QObject):
    """Decode one StudioMDL ``ParsedModel`` off the Qt main thread."""

    completed = Signal(object)
    finished = Signal()

    def __init__(self, request: VpkModelPreviewRequest) -> None:
        super().__init__()
        self._request = request

    @property
    def request(self) -> VpkModelPreviewRequest:
        return self._request

    def cancel(self) -> None:
        self._request.cancel_event.set()

    @Slot()
    def run(self) -> None:
        try:
            if self._request.cancel_event.is_set():
                return
            parsed: ParsedModel | None = None
            try:
                lib = game_model_library(self._request.game_dir, max_texture_px=self._request.max_texture_px)
                if not self._request.cancel_event.is_set():
                    parsed = lib.load_model(self._request.model_path, skin=self._request.skin)
            except Exception:
                parsed = None
            if self._request.cancel_event.is_set():
                return
            self.completed.emit(VpkModelPreviewResult(self._request, parsed))
        finally:
            self.finished.emit()


@dataclass(frozen=True)
class VpkStaticPropScanRequest:
    """Immutable request to discover verified ``$staticprop`` models across Empires VPKs."""

    job_id: int
    game_dir: Path
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)


@dataclass(frozen=True)
class VpkStaticPropScanResult:
    """Immutable result of an Empires VPK ``$staticprop`` scan."""

    request: VpkStaticPropScanRequest
    entries: tuple[AuditedPropEntry, ...]
    error_message: str | None = None


class VpkStaticPropScanWorker(QObject):
    """Scan Empires VPKs for ``$staticprop`` MDL assets off the Qt main thread."""

    completed = Signal(object)
    finished = Signal()

    def __init__(self, request: VpkStaticPropScanRequest) -> None:
        super().__init__()
        self._request = request

    @property
    def request(self) -> VpkStaticPropScanRequest:
        return self._request

    def cancel(self) -> None:
        self._request.cancel_event.set()

    @Slot()
    def run(self) -> None:
        try:
            if self._request.cancel_event.is_set():
                return
            entries: tuple[AuditedPropEntry, ...] = ()
            err: str | None = None
            try:
                entries = discover_vpk_static_props(self._request.game_dir)
            except Exception as exc:
                err = str(exc).strip() or exc.__class__.__name__
            if self._request.cancel_event.is_set():
                return
            self.completed.emit(VpkStaticPropScanResult(self._request, entries, err))
        finally:
            self.finished.emit()


@dataclass(frozen=True)
class MaterialCatalogLoadRequest:
    """Immutable request to open ``MaterialCatalog``, list usable shaders, and warm PNG thumbnails."""

    job_id: int
    game_dir: Path
    cache_root: Path | None = None
    warm_materials: tuple[str, ...] = ()
    include_entries: bool = True
    existing_catalog: MaterialCatalog | None = None
    existing_thumb_cache: MaterialThumbnailCache | None = None
    cancel_event: Event = field(default_factory=Event, compare=False, repr=False)


@dataclass(frozen=True)
class MaterialCatalogLoadResult:
    """Immutable VPK material catalog, thumbnail cache, usable entries, and warmed PNG paths."""

    request: MaterialCatalogLoadRequest
    catalog: MaterialCatalog | None
    thumb_cache: MaterialThumbnailCache | None
    entries: tuple[MaterialCatalogEntry, ...]
    warmed_thumbnails: tuple[tuple[str, Path], ...] = ()
    error_message: str | None = None


class MaterialCatalogWorker(QObject):
    """Load VPK ``MaterialCatalog`` and warm disk-cached PNG thumbnails off the Qt main thread."""

    completed = Signal(object)
    finished = Signal()

    def __init__(self, request: MaterialCatalogLoadRequest) -> None:
        super().__init__()
        self._request = request

    @property
    def request(self) -> MaterialCatalogLoadRequest:
        return self._request

    def cancel(self) -> None:
        self._request.cancel_event.set()

    @Slot()
    def run(self) -> None:
        try:
            if self._request.cancel_event.is_set():
                return
            catalog = self._request.existing_catalog
            thumb_cache = self._request.existing_thumb_cache
            entries: tuple[MaterialCatalogEntry, ...] = ()
            warmed: list[tuple[str, Path]] = []
            err: str | None = None
            try:
                if catalog is None:
                    catalog = MaterialCatalog(self._request.game_dir)
                if thumb_cache is None and catalog is not None:
                    thumb_cache = MaterialThumbnailCache(catalog, cache_root=self._request.cache_root)
                if self._request.cancel_event.is_set():
                    return
                if self._request.include_entries and catalog is not None:
                    entries = catalog.list_usable_materials()
                if thumb_cache is not None:
                    for mat_name in self._request.warm_materials:
                        if self._request.cancel_event.is_set():
                            return
                        png = thumb_cache.get_thumbnail_path(mat_name)
                        if png is not None and png.is_file():
                            warmed.append((mat_name, png))
            except (MaterialCatalogError, OSError, ValueError) as exc:
                err = str(exc).strip() or exc.__class__.__name__
            if self._request.cancel_event.is_set():
                return
            self.completed.emit(
                MaterialCatalogLoadResult(
                    request=self._request,
                    catalog=catalog,
                    thumb_cache=thumb_cache,
                    entries=entries,
                    warmed_thumbnails=tuple(warmed),
                    error_message=err,
                )
            )
        finally:
            self.finished.emit()


__all__ = [
    "MaterialCatalogLoadRequest",
    "MaterialCatalogLoadResult",
    "MaterialCatalogWorker",
    "VpkModelPreviewRequest",
    "VpkModelPreviewResult",
    "VpkModelPreviewWorker",
    "VpkStaticPropScanRequest",
    "VpkStaticPropScanResult",
    "VpkStaticPropScanWorker",
]
