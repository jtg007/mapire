"""Typed, GUI-independent minimap results and deterministic PNG output."""

from __future__ import annotations

from dataclasses import dataclass
import io
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from ..errors import MinimapExportError, MinimapRenderError
from .transform import MinimapTransform, MinimapViewport


@dataclass(frozen=True)
class MinimapMetadata:
    """Facts about one rendered minimap, without analysis or gameplay claims."""

    terrain_min_height_hu: float
    terrain_max_height_hu: float
    terrain_is_flat: bool
    layer_order: tuple[str, ...]
    route_render_order: tuple[str, ...]


@dataclass(frozen=True)
class MinimapResult:
    """One immutable RGB raster and the transform used to produce it."""

    image: np.ndarray
    transform: MinimapTransform
    metadata: MinimapMetadata

    def __post_init__(self) -> None:
        image = np.asarray(self.image)
        expected_shape = (self.transform.output_height_px, self.transform.output_width_px, 3)
        if image.dtype != np.uint8 or image.shape != expected_shape:
            raise MinimapRenderError(
                "invalid_image",
                f"image must be uint8 RGB with shape {expected_shape}",
                "result.image",
            )
        immutable_copy = np.array(image, dtype=np.uint8, copy=True)
        immutable_copy.setflags(write=False)
        object.__setattr__(self, "image", immutable_copy)

    @property
    def output_width_px(self) -> int:
        return self.transform.output_width_px

    @property
    def output_height_px(self) -> int:
        return self.transform.output_height_px

    @property
    def map_viewport(self) -> MinimapViewport:
        return self.transform.viewport

    def png_bytes(self) -> bytes:
        """Return deterministic generic PNG bytes without timestamps or EXIF."""

        image = Image.fromarray(self.image, mode="RGB")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=False, compress_level=9)
        return buffer.getvalue()

    def save_png(self, path: str | os.PathLike[str], *, overwrite: bool = False) -> Path:
        """Atomically save a generic PNG, refusing implicit replacement.

        The file contains no Source/Empires-specific metadata or destination
        knowledge.  Replacement is possible only with explicit ``overwrite``.
        """

        target = Path(path)
        if target.exists() and not overwrite:
            raise MinimapExportError("destination_exists", "refusing to overwrite an existing file", str(target))
        temporary_path: str | None = None
        try:
            descriptor, temporary_path = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(self.png_bytes())
                handle.flush()
                os.fsync(handle.fileno())
            if target.exists() and not overwrite:
                raise MinimapExportError("destination_exists", "refusing to overwrite an existing file", str(target))
            os.replace(temporary_path, target)
            temporary_path = None
        except MinimapExportError:
            raise
        except OSError as error:
            raise MinimapExportError("png_save_failed", f"could not save PNG: {error}", str(target)) from error
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except OSError:
                    pass
        return target


def save_minimap_png(
    result: MinimapResult,
    path: str | os.PathLike[str],
    *,
    overwrite: bool = False,
) -> Path:
    """Save a rendered minimap through its single generic PNG path."""

    if not isinstance(result, MinimapResult):
        raise MinimapExportError("invalid_result", "expected MinimapResult", "result")
    return result.save_png(path, overwrite=overwrite)
