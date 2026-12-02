"""Background rendering of the in-game terrain look (D-144); owned by Python only (D-143)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtGui import QImage

from core import ProjectState, TerrainResult
from core.props import PropPlacement
from source.skybox_assets import gui_starter_profile
from source.terrain_appearance import (
    AppearanceImage,
    AppearanceRenderer,
    composite_props_on_appearance,
    game_texture_source,
    render_terrain_appearance,
)


@dataclass(frozen=True)
class AppearanceRequest:
    state: ProjectState
    terrain: TerrainResult
    game_dir: Path
    longest_side_px: int = 2048
    placements: tuple[PropPlacement, ...] | None = field(default=None, compare=False, repr=False)
    base_rgb: np.ndarray | None = field(default=None, compare=False, repr=False)
    generation_id: int = 0
    cancel_event: Event | None = field(default=None, compare=False, repr=False)
    includes_generated_props: bool = True


@dataclass(frozen=True)
class AppearanceResult:
    request: AppearanceRequest
    image: AppearanceImage
    qimage: QImage | None = field(default=None, compare=False, repr=False)


def _rgb_to_qimage_rgb32(rgb: np.ndarray) -> QImage | None:
    """Build an owning Format_RGB32 QImage off the UI thread so painting needs zero copy/conversion."""

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        return None
    contiguous = np.ascontiguousarray(rgb)
    view = QImage(
        contiguous.data,
        contiguous.shape[1],
        contiguous.shape[0],
        contiguous.strides[0],
        QImage.Format.Format_RGB888,
    )
    return view.convertToFormat(QImage.Format.Format_RGB32)


class AppearanceWorker(QObject):
    succeeded = Signal(object)
    failed = Signal(object, str)
    finished = Signal()

    def __init__(self, request: AppearanceRequest, *, renderer: AppearanceRenderer | None = None):
        super().__init__()
        self.request = request
        self._renderer = renderer

    def _is_cancelled(self) -> bool:
        event = self.request.cancel_event
        return event is not None and event.is_set()

    @Slot()
    def run(self) -> None:
        request = self.request
        try:
            if self._is_cancelled():
                return
            profile = gui_starter_profile(request.state)
            if request.base_rgb is not None:
                if self._renderer is not None:
                    image = self._renderer.composite_props(
                        request.state,
                        request.terrain,
                        profile,
                        request.base_rgb,
                        placements=request.placements,
                    )
                else:
                    image = composite_props_on_appearance(
                        request.state,
                        request.terrain,
                        profile,
                        request.base_rgb,
                        placements=request.placements,
                    )
            else:
                textures = game_texture_source(str(request.game_dir))
                if self._is_cancelled():
                    return
                if self._renderer is not None:
                    image = self._renderer.render(
                        request.state,
                        request.terrain,
                        textures,
                        profile,
                        longest_side_px=request.longest_side_px,
                        include_clean_rgb=True,
                        placements=request.placements,
                    )
                else:
                    image = render_terrain_appearance(
                        request.state,
                        request.terrain,
                        textures,
                        profile,
                        longest_side_px=request.longest_side_px,
                        include_clean_rgb=True,
                        placements=request.placements,
                    )
            if self._is_cancelled():
                return
            qimage = _rgb_to_qimage_rgb32(image.rgb)
            if self._is_cancelled():
                return
            self.succeeded.emit(AppearanceResult(request, image, qimage))
        except (OSError, ValueError) as error:
            if not self._is_cancelled():
                self.failed.emit(request, str(error) or error.__class__.__name__)
        finally:
            self.finished.emit()


__all__ = ["AppearanceRequest", "AppearanceResult", "AppearanceWorker"]
