"""Qt-free UI application facade for Blockout-to-Blender ``.glb`` export & metadata (Etappe 4a.3).

Mediates ``source/blockout_glb_export.py`` so Qt widgets, QThread workers, and
``StudioLiveBridge`` remain 100% free of direct ``source.*`` imports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from core.convex_brush import ConvexBrush
from source.blockout_glb_export import (
    BLOCKOUT_METADATA_SCHEMA,
    BlockoutGlbExportError,
    BlockoutGlbExportResult,
    export_blockout_brushes_to_glb,
    read_blockout_glb_metadata,
)
from source.glb_read import DEFAULT_GLB_SCALE_PRESET


class BlockoutGlbService:
    """Headless service for exporting selected ``ConvexBrush`` blockouts to ``.glb``."""

    def export_brushes_to_glb(
        self,
        brushes: Sequence[ConvexBrush],
        output_path: str | Path,
        *,
        scale_preset: str | float | int = DEFAULT_GLB_SCALE_PRESET,
        include_collision_hulls: bool = True,
        write_sidecar: bool = True,
        anchor_override_hu: tuple[float, float, float] | None = None,
    ) -> BlockoutGlbExportResult:
        """Atomically export ``1..N`` blockout brushes to a glTF 2.0 ``.glb`` file."""
        return export_blockout_brushes_to_glb(
            brushes,
            output_path,
            scale_preset=scale_preset,
            include_collision_hulls=include_collision_hulls,
            write_sidecar=write_sidecar,
            anchor_override_hu=anchor_override_hu,
        )

    def read_blockout_metadata(self, glb_path: str | Path) -> dict[str, Any] | None:
        """Read ``mapire_blockout_v1`` metadata embedded inside a ``.glb`` file, if present."""
        return read_blockout_glb_metadata(glb_path)


__all__ = [
    "BLOCKOUT_METADATA_SCHEMA",
    "BlockoutGlbExportError",
    "BlockoutGlbExportResult",
    "BlockoutGlbService",
    "DEFAULT_GLB_SCALE_PRESET",
]
