"""Skybox creator: 360° panorama → Source 2D skybox, stored in the project or patched into a VMF (D-141).

The panel never edits project state directly: a finished conversion and every
later light/fog option change become undoable :class:`core.SetSkybox` commands.
Conversion and VMF patching run in a background thread because an 8k HDR takes
seconds in numpy.

Options and their measured effect:

* Face size (Auto = panorama width / 4, capped to 1024/2048) and VTF format → output files.
* Exposure (EV) and Rotation (°) → sky pixels and the measured sun direction/colours.
* Match light & fog, sun/ambient brightness, sun sprite → ``light_environment``,
  ``env_sun``, ``env_fog_controller`` values in the exported or patched VMF.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import Callable

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, QSettings, QSize, Qt, QThread, Signal, Slot
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from core import (
    SKYBOX_BRIGHTNESS_RANGE,
    SKYBOX_EXPOSURE_RANGE_EV,
    SKYBOX_FACE_SIZES_PX,
    SKYBOX_FORMATS,
    CoreError,
    SetSkybox,
    SkyboxSettings,
)
from source.skybox_2d import SKYBOX_FACE_SUFFIXES, auto_face_size, panorama_dimensions, read_vtf_72_bgr888
from source.skybox_assets import (
    SKYBOX_GAME_SUBDIR,
    SkyboxAssetError,
    SkyboxConversion,
    atmosphere_from_settings,
    cache_dir_for,
    cache_dir_for_key,
    cache_is_valid,
    convert_panorama_to_settings,
    copy_skybox_files,
    ensure_skybox_files,
    panorama_sha256,
)
from source.vmf_skybox_patch import VMFSkyboxPatchError, VMFSkyboxPatchResult, patch_vmf_skybox_file

from .collapsible_drawer import CollapsibleAdvancedSection
from .inspector_ui import ScrubSlider, inspector_field_label, inspector_footer, inspector_form, inspector_section
from .project_controller import ProjectController

PANORAMA_FILTER = "360° panoramas (*.hdr *.jpg *.jpeg *.png);;All files (*)"
PREVIEW_FACE_PX = 72
AUTO_FACE_SIZE = 0
DEFAULT_SUN_BRIGHTNESS = 450
DEFAULT_AMBIENT_BRIGHTNESS = 170
_SUN_SLIDER_MAX = 1200
_AMBIENT_SLIDER_MAX = 600
_EXPOSURE_STEP_EV = 0.05
# Horizontal-cross layout (row, column) of the six faces as seen from inside the cube.
_CROSS_LAYOUT: dict[str, tuple[int, int]] = {
    "up": (0, 1),
    "lf": (1, 0),
    "ft": (1, 1),
    "rt": (1, 2),
    "bk": (1, 3),
    "dn": (2, 1),
}
_BYTES_PER_PIXEL = {"bgr888": 3.0, "dxt1": 0.5}
_RECOVERABLE = (OSError, ValueError, SkyboxAssetError, VMFSkyboxPatchError, CoreError)


def _clamp_u8(val: float) -> int:
    return max(0, min(255, int(round(val))))


def _exposure_words(ev: float) -> str:
    if ev <= -2.0:
        return "Very dark"
    if ev <= -0.75:
        return "Dark"
    if ev <= -0.15:
        return "Slightly dark"
    if ev < 0.15:
        return "Natural"
    if ev < 0.75:
        return "Slightly bright"
    if ev < 2.0:
        return "Bright"
    return "Very bright"


def _exposure_swatch(ev: float) -> QColor:
    luma = max(0.08, min(1.0, 0.50 * (2.0 ** (ev * 0.45))))
    return QColor(_clamp_u8(215 * luma), _clamp_u8(228 * luma), _clamp_u8(248 * luma))


def _compass_words(degrees: float) -> str:
    dirs = ("East", "North-East", "North", "North-West", "West", "South-West", "South", "South-East")
    idx = int(round((degrees % 360.0) / 45.0)) % 8
    return dirs[idx]


def _sun_brightness_words(brightness: int) -> str:
    if brightness < 120:
        return "Night"
    if brightness < 250:
        return "Dusk / Dawn"
    if brightness < 380:
        return "Overcast"
    if brightness < 560:
        return "Daylight"
    if brightness < 800:
        return "Bright sun"
    return "Harsh noon"


def _sun_swatch(brightness: int) -> QColor:
    t = max(0.0, min(1.0, (brightness / 750.0) ** 0.72))
    return QColor(_clamp_u8(34 + 221 * t), _clamp_u8(40 + 196 * t), _clamp_u8(62 + 138 * (t ** 1.15)))


def _ambient_brightness_words(brightness: int) -> str:
    if brightness < 60:
        return "Pitch dark"
    if brightness < 130:
        return "Deep shadows"
    if brightness < 220:
        return "Balanced"
    if brightness < 340:
        return "Soft shadows"
    return "Bright fill"


def _ambient_swatch(brightness: int) -> QColor:
    t = max(0.0, min(1.0, (brightness / 420.0) ** 0.75))
    return QColor(_clamp_u8(22 + 148 * t), _clamp_u8(28 + 168 * t), _clamp_u8(44 + 188 * t))


class _LightPreviewBar(QWidget):
    """Live visual preview showing how bright sunlit ground and shadows look at the current settings."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._sun = DEFAULT_SUN_BRIGHTNESS
        self._ambient = DEFAULT_AMBIENT_BRIGHTNESS
        self._enabled_matching = True
        self.setFixedHeight(40)
        self.setToolTip(
            "Approximate in-game terrain brightness: sunlit ground vs. shadow side "
            "(calibrated to Mapire's 2D/3D lighting)."
        )

    def set_lighting(self, sun_brightness: int, ambient_brightness: int, *, active: bool = True) -> None:
        self._sun = max(1, int(sun_brightness))
        self._ambient = max(1, int(ambient_brightness))
        self._enabled_matching = bool(active)
        self.update()

    def _tone_colors(self) -> tuple[QColor, QColor, float, float]:
        sun_norm = self._sun / float(DEFAULT_SUN_BRIGHTNESS)
        amb_norm = self._ambient / float(DEFAULT_AMBIENT_BRIGHTNESS)
        lit_f = min(1.65, 0.62 * sun_norm + 0.38 * amb_norm)
        shd_f = min(1.40, 0.38 * amb_norm)

        def _tonemap(v: float) -> float:
            return v / (1.0 + 0.35 * max(0.0, v - 0.85))

        lt = _tonemap(lit_f)
        st = _tonemap(shd_f)
        lit_col = QColor(_clamp_u8(168 * lt), _clamp_u8(156 * lt), _clamp_u8(126 * lt))
        shd_col = QColor(_clamp_u8(116 * st), _clamp_u8(130 * st), _clamp_u8(154 * st))
        return lit_col, shd_col, lit_f, shd_f

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API name
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(0.5, 0.5, max(1.0, self.width() - 1.0), max(1.0, self.height() - 1.0))
        path = QPainterPath()
        path.addRoundedRect(rect, 4.0, 4.0)
        painter.fillPath(path, QColor("#151618"))
        painter.setPen(QPen(QColor("#2c2f36"), 1.0))
        painter.drawPath(path)

        lit_col, shd_col, lit_f, shd_f = self._tone_colors()
        active = self._enabled_matching and self.isEnabled()

        # Left: mini 3D lit sphere showing sun vs shadow contrast
        sphere_r = 12.0
        cx = rect.left() + 20.0
        cy = rect.center().y()
        grad = QRadialGradient(QPointF(cx - 4.0, cy - 4.5), sphere_r * 1.45)
        grad.setColorAt(0.0, lit_col.lighter(118))
        grad.setColorAt(0.55, lit_col)
        grad.setColorAt(1.0, shd_col)
        painter.setPen(QPen(QColor(255, 255, 255, 55 if active else 25), 1.0))
        painter.setBrush(QBrush(grad))
        painter.drawEllipse(QPointF(cx, cy), sphere_r, sphere_r)

        # Right: 2-tone Sun | Shade swatch strip
        chip_w = 54.0
        chip_h = 18.0
        chip_x = rect.right() - chip_w - 8.0
        chip_y = rect.center().y() - chip_h * 0.5
        chip_rect = QRectF(chip_x, chip_y, chip_w, chip_h)
        chip_path = QPainterPath()
        chip_path.addRoundedRect(chip_rect, 3.0, 3.0)
        painter.save()
        painter.setClipPath(chip_path)
        painter.fillRect(QRectF(chip_x, chip_y, chip_w * 0.5, chip_h), lit_col)
        painter.fillRect(QRectF(chip_x + chip_w * 0.5, chip_y, chip_w * 0.5, chip_h), shd_col)
        painter.restore()
        painter.setPen(QPen(QColor("#3d414b"), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(chip_path)

        # Middle: plain-language brightness & shadow readout
        text_left = rect.left() + 40.0
        text_w = max(40.0, chip_x - text_left - 8.0)
        top_rect = QRectF(text_left, rect.top() + 4.0, text_w, 16.0)
        bot_rect = QRectF(text_left, rect.top() + 20.0, text_w, 15.0)
        if active:
            summary = f"{_sun_brightness_words(self._sun)} · {_ambient_brightness_words(self._ambient)}"
            lit_pct = int(round(lit_f * 100.0))
            shd_pct = int(round(shd_f * 100.0))
            detail = f"Sunlit {lit_pct}% · Shadow {shd_pct}% (100% = default day)"
            painter.setPen(QColor("#e5e7eb"))
        else:
            summary = "Using default map lighting"
            detail = "Enable matching above to adjust sun & shadows"
            painter.setPen(QColor("#7c828f"))
        painter.drawText(top_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, summary)
        small = painter.font()
        small.setPointSizeF(max(7.5, small.pointSizeF() - 1.0))
        painter.setFont(small)
        painter.setPen(QColor("#848a96" if active else "#5a606c"))
        painter.drawText(bot_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, detail)
        painter.end()


def suggested_skyname(map_name: str) -> str:
    """``tg_<map>_sky`` reduced to the characters Source accepts in a skyname."""

    base = re.sub(r"[^a-zA-Z0-9_]+", "_", map_name or "").strip("_").lower() or "map"
    if base.startswith("tg_"):
        base = base[3:] or "map"
    return f"tg_{base}_sky"


def estimated_size_mb(face_size: int, vtf_format: str) -> float:
    """Size of the six VTF faces in MiB (headers ignored)."""

    return 6 * face_size * face_size * _BYTES_PER_PIXEL[vtf_format] / (1024 * 1024)


def _thumbnail(face: np.ndarray, target: int = 256) -> np.ndarray:
    step = max(1, face.shape[0] // target)
    return face[::step, ::step]


@dataclass(frozen=True)
class _TaskFailure:
    message: str


class _BackgroundTask(QObject):
    """Run one callable off the GUI thread; report a value or a recoverable error."""

    succeeded = Signal(object)
    failed = Signal(object)
    finished = Signal()

    def __init__(self, job: Callable[[], object]):
        super().__init__()
        self._job = job

    @Slot()
    def run(self) -> None:
        try:
            self.succeeded.emit(self._job())
        except _RECOVERABLE as error:
            self.failed.emit(_TaskFailure(str(error)))
        except MemoryError:
            self.failed.emit(_TaskFailure("Not enough memory to convert this panorama."))
        finally:
            self.finished.emit()


def _face_pixmap(face: np.ndarray, size: int = PREVIEW_FACE_PX) -> QPixmap:
    rgb = np.ascontiguousarray(face[:, :, :3], dtype=np.uint8)
    height, width = rgb.shape[:2]
    image = QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(image).scaled(
        size, size, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation
    )


def _swatch(colour_text: str) -> str:
    parts = colour_text.split()
    try:
        red, green, blue = (max(0, min(255, int(part))) for part in parts[:3])
    except ValueError:
        return colour_text
    hex_colour = QColor(red, green, blue).name()
    return f'<span style="background:{hex_colour};">&nbsp;&nbsp;&nbsp;&nbsp;</span> {colour_text}'


class SkyboxPanel(QWidget):
    """Open a panorama, convert it, use it in the project and/or patch an existing VMF."""

    message = Signal(str)

    def __init__(
        self,
        controller: ProjectController,
        parent: QWidget | None = None,
        *,
        embed_scroll: bool = True,
        settings: QSettings | None = None,
    ):
        super().__init__(parent)
        self.controller = controller
        self._embed_scroll = bool(embed_scroll)
        self._settings = settings
        self._thread: QThread | None = None
        self._task: _BackgroundTask | None = None
        self._task_job_id: int = 0
        self._active_task_job_id: int = 0
        self._task_on_success: Callable[[object], None] | None = None
        self._task_expected_doc_rev: int = controller.document_revision
        self._closing: bool = False
        self._preview_key: str | None = None
        self._panorama_width: int | None = None
        self._syncing = False
        self._build_ui()
        self.controller.subscribe(self._on_state_changed)

        def _on_destroyed(*_args: object, panel: SkyboxPanel = self) -> None:
            panel.wait_for_shutdown()

        self.destroyed.connect(_on_destroyed, Qt.ConnectionType.DirectConnection)
        self.refresh()

    # ------------------------------------------------------------------ UI
    @staticmethod
    def _fixed_height(widget: QWidget) -> QWidget:
        widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        return widget

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        if self._embed_scroll:
            scroll = QScrollArea(self)
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            outer.addWidget(scroll, 1)
            body = QWidget(scroll)
            scroll.setWidget(body)
        else:
            body = QWidget(self)
            outer.addWidget(body, 0)
        columns = QBoxLayout(QBoxLayout.Direction.TopToBottom, body)
        self._columns = columns
        columns.setContentsMargins(0, 0, 0, 0)
        columns.setSpacing(8)
        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(8)
        columns.addLayout(left, 0)
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(8)
        columns.addLayout(right, 0)

        # 1 · Panorama -------------------------------------------------------
        pano_hint = QLabel("360° equirectangular", body)
        pano_hint.setObjectName("hintLabel")
        source_group, source_box = inspector_section(body, "PANORAMA", pano_hint)
        self._fixed_height(source_group)
        source_form = inspector_form()
        path_row = QHBoxLayout()
        path_row.setContentsMargins(0, 0, 0, 0)
        path_row.setSpacing(6)
        self.panorama_edit = QLineEdit(source_group)
        self.panorama_edit.setReadOnly(True)
        self.panorama_edit.setPlaceholderText("360° equirectangular image (.hdr, .jpg, .png) – 8k HDR recommended")
        self.open_button = QPushButton("Open…", source_group)
        self.open_button.clicked.connect(self.choose_panorama)
        path_row.addWidget(self.panorama_edit, 1)
        path_row.addWidget(self.open_button)
        source_form.addRow(inspector_field_label(source_group, "Image", min_width=92), path_row)
        self.image_info_label = QLabel("", source_group)
        self.image_info_label.setObjectName("hintLabel")
        self.image_info_label.setWordWrap(True)
        source_form.addRow(QLabel("", source_group), self.image_info_label)
        source_form.setRowVisible(self.image_info_label, False)
        self.skyname_edit = QLineEdit(source_group)
        self.skyname_edit.setPlaceholderText("tg_mymap_sky")
        self.skyname_edit.setToolTip("Source skybox name (letters, digits, _). Files: materials/skybox/<name>ft.vtf …")
        source_form.addRow(inspector_field_label(source_group, "Sky name", min_width=92), self.skyname_edit)
        self._source_form = source_form
        source_box.addLayout(source_form)
        left.addWidget(source_group)

        # 2 · Sky look (needs Convert) --------------------------------------
        look_group, look_box = inspector_section(body, "SKY LOOK")
        self._fixed_height(look_group)
        look_form = inspector_form(h_spacing=10, v_spacing=7)
        self.face_size_combo = QComboBox(look_group)
        self.face_size_combo.addItem("Auto (from image)", AUTO_FACE_SIZE)
        for size in SKYBOX_FACE_SIZES_PX:
            self.face_size_combo.addItem(f"{size} × {size} px", size)
        self.face_size_combo.setToolTip(
            "Resolution per cube face. Auto = image width / 4 (8k → 2048, 4k → 1024); "
            "larger than the image adds no detail."
        )
        look_form.addRow(inspector_field_label(look_group, "Face size", min_width=92), self.face_size_combo)
        self.format_combo = QComboBox(look_group)
        labels = {"bgr888": "BGR888 – lossless (no banding)", "dxt1": "DXT1 – compressed, 6× smaller"}
        for name in SKYBOX_FORMATS:
            self.format_combo.addItem(labels.get(name, name), name)
        look_form.addRow(inspector_field_label(look_group, "VTF format", min_width=92), self.format_combo)
        self._look_form = look_form

        # Exposure: ScrubSlider with live brightness dot + hidden synced spinbox
        self.exposure_spin = QDoubleSpinBox(look_group)
        self.exposure_spin.setRange(*SKYBOX_EXPOSURE_RANGE_EV)
        self.exposure_spin.setSingleStep(0.25)
        self.exposure_spin.setDecimals(2)
        self.exposure_spin.setSuffix(" EV")
        self.exposure_spin.setVisible(False)
        self.exposure_slider = ScrubSlider(look_group)
        self.exposure_slider.setRange(
            int(round(SKYBOX_EXPOSURE_RANGE_EV[0] / _EXPOSURE_STEP_EV)),
            int(round(SKYBOX_EXPOSURE_RANGE_EV[1] / _EXPOSURE_STEP_EV)),
        )
        self.exposure_slider.setValue(0)
        self.exposure_slider.set_bipolar(True)
        self.exposure_slider.set_numeric_mapping(_EXPOSURE_STEP_EV, decimals=2)
        self.exposure_slider.set_default_value(0)
        self.exposure_slider.setToolTip("Brighter (+) or darker (−) sky in photographic stops; +1 EV = twice as bright.")
        look_form.addRow(inspector_field_label(look_group, "Exposure", min_width=92), self.exposure_slider)

        # Rotation: ScrubSlider with compass direction + hidden synced spinbox
        self.rotation_spin = QDoubleSpinBox(look_group)
        self.rotation_spin.setRange(0.0, 359.9)
        self.rotation_spin.setSingleStep(15.0)
        self.rotation_spin.setDecimals(1)
        self.rotation_spin.setSuffix(" °")
        self.rotation_spin.setWrapping(True)
        self.rotation_spin.setVisible(False)
        self.rotation_slider = ScrubSlider(look_group)
        self.rotation_slider.setRange(0, 359)
        self.rotation_slider.setValue(0)
        self.rotation_slider.set_numeric_mapping(1.0, decimals=0)
        self.rotation_slider.set_default_value(0)
        self.rotation_slider.setToolTip(
            "Turns the whole sky counter-clockwise; the sun direction and shadows turn with it "
            "(e.g. keep the sun out of one team's line of sight)."
        )
        look_form.addRow(inspector_field_label(look_group, "Rotation", min_width=92), self.rotation_slider)

        self.size_label = QLabel(look_group)
        self.size_label.setObjectName("hintLabel")
        look_form.addRow(QLabel("", look_group), self.size_label)
        look_box.addLayout(look_form)
        left.addWidget(look_group)

        # 3 · Light & fog (applies immediately) -----------------------------
        light_group, light_box = inspector_section(body, "LIGHT & FOG")
        self._fixed_height(light_group)
        self.match_atmosphere_check = QCheckBox("Match sun direction, light and fog colour to the sky", light_group)
        self.match_atmosphere_check.setChecked(True)
        light_box.addWidget(self.match_atmosphere_check)
        light_form = inspector_form(h_spacing=10, v_spacing=7)

        self.sun_brightness_spin = QSpinBox(light_group)
        self.sun_brightness_spin.setRange(*SKYBOX_BRIGHTNESS_RANGE)
        self.sun_brightness_spin.setSingleStep(25)
        self.sun_brightness_spin.setValue(DEFAULT_SUN_BRIGHTNESS)
        self.sun_brightness_spin.setVisible(False)
        self.sun_brightness_slider = ScrubSlider(light_group)
        self.sun_brightness_slider.setRange(SKYBOX_BRIGHTNESS_RANGE[0], _SUN_SLIDER_MAX)
        self.sun_brightness_slider.setValue(DEFAULT_SUN_BRIGHTNESS)
        self.sun_brightness_slider.set_numeric_mapping(1.0, decimals=0)
        self.sun_brightness_slider.set_default_value(DEFAULT_SUN_BRIGHTNESS)
        self.sun_brightness_slider.setToolTip(
            "Direct sunlight intensity (light_environment _light; 450 = normal daylight)."
        )
        light_form.addRow(inspector_field_label(light_group, "Sun brightness", min_width=92), self.sun_brightness_slider)

        self.ambient_brightness_spin = QSpinBox(light_group)
        self.ambient_brightness_spin.setRange(*SKYBOX_BRIGHTNESS_RANGE)
        self.ambient_brightness_spin.setSingleStep(10)
        self.ambient_brightness_spin.setValue(DEFAULT_AMBIENT_BRIGHTNESS)
        self.ambient_brightness_spin.setVisible(False)
        self.ambient_brightness_slider = ScrubSlider(light_group)
        self.ambient_brightness_slider.setRange(SKYBOX_BRIGHTNESS_RANGE[0], _AMBIENT_SLIDER_MAX)
        self.ambient_brightness_slider.setValue(DEFAULT_AMBIENT_BRIGHTNESS)
        self.ambient_brightness_slider.set_numeric_mapping(1.0, decimals=0)
        self.ambient_brightness_slider.set_default_value(DEFAULT_AMBIENT_BRIGHTNESS)
        self.ambient_brightness_slider.setToolTip(
            "Shadow & indirect sky fill brightness (light_environment _ambient; 170 = balanced shadows)."
        )
        light_form.addRow(inspector_field_label(light_group, "Ambient light", min_width=92), self.ambient_brightness_slider)
        light_box.addLayout(light_form)

        self.light_preview_bar = _LightPreviewBar(light_group)
        light_box.addWidget(self.light_preview_bar)

        self.env_sun_check = QCheckBox("Sun sprite in the sky (env_sun)", light_group)
        self.env_sun_check.setChecked(True)
        light_box.addWidget(self.env_sun_check)
        for widget in (self.match_atmosphere_check, self.env_sun_check):
            widget.toggled.connect(self._export_options_changed)
        for spin in (self.sun_brightness_spin, self.ambient_brightness_spin):
            spin.editingFinished.connect(self._export_options_changed)
        left.addWidget(light_group)

        # 3D Skybox Terrain --------------------------------------------------
        sky3d_hint = QLabel("1:16 mountain ring", body)
        sky3d_hint.setObjectName("hintLabel")
        sky3d_group, sky3d_box = inspector_section(body, "3D SKYBOX TERRAIN", sky3d_hint)
        self._fixed_height(sky3d_group)
        self.skybox_3d_enabled_check = QCheckBox("Enable 3D skybox mountains", sky3d_group)
        self.skybox_3d_enabled_check.setChecked(True)
        self.skybox_3d_enabled_check.setToolTip(
            "Generate the surrounding 1:16 3D skybox mountain horizon ring in 3D preview and starter VMF export."
        )
        sky3d_box.addWidget(self.skybox_3d_enabled_check)
        sky3d_form = inspector_form()
        self.skybox_3d_ridge_spin = QDoubleSpinBox(sky3d_group)
        self.skybox_3d_ridge_spin.setRange(0.25, 2.50)
        self.skybox_3d_ridge_spin.setSingleStep(0.10)
        self.skybox_3d_ridge_spin.setDecimals(2)
        self.skybox_3d_ridge_spin.setSuffix("×")
        self.skybox_3d_ridge_spin.setValue(1.0)
        self.skybox_3d_ridge_spin.setToolTip("Scale factor applied to the 3D skybox mountain ridge height.")
        sky3d_form.addRow(
            inspector_field_label(sky3d_group, "Relief scale", min_width=86),
            self.skybox_3d_ridge_spin,
        )
        self.skybox_3d_power_combo = QComboBox(sky3d_group)
        self.skybox_3d_power_combo.addItem("Power 2 (5×5)", 2)
        self.skybox_3d_power_combo.addItem("Power 3 (9×9 · Default)", 3)
        self.skybox_3d_power_combo.setCurrentIndex(1)
        self.skybox_3d_power_combo.setToolTip(
            "Displacement power for the collision-free inner 3D-skybox seam ring (Ring 1, flags=14). "
            "Power 4 is excluded because VBSP globally disables map-wide terrain physics compression (LUMP_PHYSDISP) "
            "whenever any Power-4 displacement exists in the map."
        )
        sky3d_form.addRow(
            inspector_field_label(sky3d_group, "Seam power", min_width=86),
            self.skybox_3d_power_combo,
        )
        sky3d_box.addLayout(sky3d_form)
        left.addWidget(sky3d_group)
        self.skybox_3d_group = sky3d_group

        # 4 · Advanced Skybox Format & VMF Patching (collapsible drawer) ----
        self.advanced_drawer = CollapsibleAdvancedSection(
            "Advanced Skybox Format && VMF Patching",
            body,
            settings=self._settings,
            settings_key="studio/adv_skybox",
            subtitle="VTF compression format & direct VMF skybox patching",
            badge="Advanced",
        )
        vmf_hint = QLabel("Optional", body)
        vmf_hint.setObjectName("hintLabel")
        vmf_group, vmf_box = inspector_section(body, "APPLY TO EXISTING VMF", vmf_hint, divider=False)
        self._fixed_height(vmf_group)
        vmf_form = inspector_form()
        vmf_row = QHBoxLayout()
        vmf_row.setContentsMargins(0, 0, 0, 0)
        vmf_row.setSpacing(6)
        self.vmf_edit = QLineEdit(vmf_group)
        self.vmf_edit.setPlaceholderText("Any Hammer .vmf – patched in place, original kept as *.pre-skybox.vmf")
        vmf_browse = QPushButton("Browse…", vmf_group)
        vmf_browse.clicked.connect(self._choose_vmf)
        vmf_row.addWidget(self.vmf_edit, 1)
        vmf_row.addWidget(vmf_browse)
        vmf_form.addRow(inspector_field_label(vmf_group, "VMF", min_width=78), vmf_row)
        game_row = QHBoxLayout()
        game_row.setContentsMargins(0, 0, 0, 0)
        game_row.setSpacing(6)
        self.game_edit = QLineEdit(vmf_group)
        self.game_edit.setPlaceholderText("optional: …/Empires/empires – sky files are copied to materials/skybox/")
        game_browse = QPushButton("Browse…", vmf_group)
        game_browse.clicked.connect(self._choose_game_dir)
        game_row.addWidget(self.game_edit, 1)
        game_row.addWidget(game_browse)
        vmf_form.addRow(inspector_field_label(vmf_group, "Game dir", min_width=78), game_row)
        vmf_box.addLayout(vmf_form)
        self.apply_vmf_button = QPushButton("Apply skybox to VMF", vmf_group)
        self.apply_vmf_button.clicked.connect(self.apply_to_selected_vmf)
        vmf_box.addWidget(self.apply_vmf_button)
        self.vmf_group = vmf_group
        self.advanced_drawer.add_widget(vmf_group)
        self.advanced_drawer.toggled.connect(self._sync_advanced_rows)
        left.addWidget(self.advanced_drawer)
        self._left_spacer = QWidget(body)
        self._left_spacer.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self._left_spacer.hide()
        left.addWidget(self._left_spacer)

        # Preview ------------------------------------------------------------
        preview_hint = QLabel("Cubemap cross", body)
        preview_hint.setObjectName("hintLabel")
        preview_group, preview_layout = inspector_section(body, "PREVIEW", preview_hint, divider=False)
        self._fixed_height(preview_group)
        grid = QGridLayout()
        grid.setContentsMargins(0, 2, 0, 2)
        grid.setSpacing(2)
        self.face_labels: dict[str, QLabel] = {}
        for suffix, (row, column) in _CROSS_LAYOUT.items():
            label = QLabel(suffix, preview_group)
            label.setFixedSize(PREVIEW_FACE_PX, PREVIEW_FACE_PX)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setObjectName("skyFace")
            grid.addWidget(label, row, column)
            self.face_labels[suffix] = label
        grid_wrap = QHBoxLayout()
        grid_wrap.setContentsMargins(0, 0, 0, 0)
        grid_wrap.addStretch(1)
        grid_wrap.addLayout(grid)
        grid_wrap.addStretch(1)
        preview_layout.addLayout(grid_wrap)
        self.stale_label = QLabel(preview_group)
        self.stale_label.setObjectName("hintLabel")
        self.stale_label.setProperty("error", True)
        self.stale_label.setWordWrap(True)
        self.stale_label.hide()
        preview_layout.addWidget(self.stale_label)
        self.atmosphere_label = QLabel(preview_group)
        self.atmosphere_label.setTextFormat(Qt.TextFormat.RichText)
        self.atmosphere_label.setObjectName("hintLabel")
        self.atmosphere_label.setWordWrap(True)
        preview_layout.addWidget(self.atmosphere_label)
        right.addWidget(preview_group)
        right.addStretch(1)

        # Clean pinned studio footer matching the Terrain tab
        footer, footer_box = inspector_footer(self)
        actions = QHBoxLayout()
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(6)
        self.convert_button = QPushButton("Convert && use in project", footer)
        self.convert_button.setObjectName("primaryButton")
        self.convert_button.setMinimumHeight(32)
        self.convert_button.clicked.connect(self.convert_selected)
        self.remove_button = QPushButton("Remove skybox", footer)
        self.remove_button.setMinimumHeight(32)
        self.remove_button.clicked.connect(self.remove_skybox)
        actions.addWidget(self.convert_button, 2)
        actions.addWidget(self.remove_button, 1)
        footer_box.addLayout(actions)
        self.progress = QProgressBar(footer)
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(5)
        self.progress.hide()
        footer_box.addWidget(self.progress)
        self.status_label = QLabel(footer)
        self.status_label.setWordWrap(True)
        self.status_label.setObjectName("hintLabel")
        self.status_label.hide()
        footer_box.addWidget(self.status_label)
        outer.addWidget(footer, 0)

        # Bidirectional sync: ScrubSliders <-> hidden backing spinboxes
        self._slider_sync = False
        self.exposure_slider.valueChanged.connect(self._on_exposure_slider_moved)
        self.rotation_slider.valueChanged.connect(self._on_rotation_slider_moved)
        self.sun_brightness_slider.valueChanged.connect(self._on_sun_slider_moved)
        self.sun_brightness_slider.sliderReleased.connect(self._export_options_changed)
        self.ambient_brightness_slider.valueChanged.connect(self._on_ambient_slider_moved)
        self.ambient_brightness_slider.sliderReleased.connect(self._export_options_changed)

        self.exposure_spin.valueChanged.connect(self._on_exposure_spin_changed)
        self.rotation_spin.valueChanged.connect(self._on_rotation_spin_changed)
        self.sun_brightness_spin.valueChanged.connect(self._on_sun_spin_changed)
        self.ambient_brightness_spin.valueChanged.connect(self._on_ambient_spin_changed)

        self.vmf_edit.textChanged.connect(lambda _text: self._update_enabled())
        self.skyname_edit.textChanged.connect(lambda _text: self._update_hints())
        self.face_size_combo.currentIndexChanged.connect(lambda _index: self._update_hints())
        self.format_combo.currentIndexChanged.connect(lambda _index: self._update_hints())
        self.skybox_3d_enabled_check.toggled.connect(self._on_skybox_3d_changed)
        self.skybox_3d_ridge_spin.valueChanged.connect(self._on_skybox_3d_changed)
        self.skybox_3d_power_combo.currentIndexChanged.connect(self._on_skybox_3d_changed)
        self._sync_sliders_from_spins()

    def _sync_sliders_from_spins(self) -> None:
        self._slider_sync = True
        try:
            ev = float(self.exposure_spin.value())
            self.exposure_slider.setValue(int(round(ev / _EXPOSURE_STEP_EV)))
            self.exposure_slider.set_display_text(_exposure_words(ev), f"{ev:+.2f} EV")
            self.exposure_slider.set_swatch_color(_exposure_swatch(ev))

            deg = float(self.rotation_spin.value()) % 360.0
            self.rotation_slider.setValue(int(round(deg)) % 360)
            self.rotation_slider.set_display_text(_compass_words(deg), f"{deg:.0f}°")

            sun = int(self.sun_brightness_spin.value())
            self.sun_brightness_slider.setValue(min(_SUN_SLIDER_MAX, max(SKYBOX_BRIGHTNESS_RANGE[0], sun)))
            self.sun_brightness_slider.set_display_text(_sun_brightness_words(sun), str(sun))
            self.sun_brightness_slider.set_swatch_color(_sun_swatch(sun))

            amb = int(self.ambient_brightness_spin.value())
            self.ambient_brightness_slider.setValue(min(_AMBIENT_SLIDER_MAX, max(SKYBOX_BRIGHTNESS_RANGE[0], amb)))
            self.ambient_brightness_slider.set_display_text(_ambient_brightness_words(amb), str(amb))
            self.ambient_brightness_slider.set_swatch_color(_ambient_swatch(amb))

            self.light_preview_bar.set_lighting(sun, amb, active=self.match_atmosphere_check.isChecked())
        finally:
            self._slider_sync = False

    def _on_exposure_slider_moved(self, step: int) -> None:
        if self._slider_sync:
            return
        ev = round(step * _EXPOSURE_STEP_EV, 2)
        self._slider_sync = True
        try:
            self.exposure_spin.setValue(ev)
            self.exposure_slider.set_display_text(_exposure_words(ev), f"{ev:+.2f} EV")
            self.exposure_slider.set_swatch_color(_exposure_swatch(ev))
        finally:
            self._slider_sync = False
        self._update_hints()

    def _on_rotation_slider_moved(self, deg: int) -> None:
        if self._slider_sync:
            return
        self._slider_sync = True
        try:
            self.rotation_spin.setValue(float(deg))
            self.rotation_slider.set_display_text(_compass_words(deg), f"{deg}°")
        finally:
            self._slider_sync = False
        self._update_hints()

    def _on_sun_slider_moved(self, val: int) -> None:
        if self._slider_sync:
            return
        self._slider_sync = True
        try:
            self.sun_brightness_spin.setValue(val)
            self.sun_brightness_slider.set_display_text(_sun_brightness_words(val), str(val))
            self.sun_brightness_slider.set_swatch_color(_sun_swatch(val))
            self.light_preview_bar.set_lighting(
                val, int(self.ambient_brightness_spin.value()), active=self.match_atmosphere_check.isChecked()
            )
        finally:
            self._slider_sync = False
        if not self._syncing and not self.sun_brightness_slider.isSliderDown():
            self._export_options_changed()

    def _on_ambient_slider_moved(self, val: int) -> None:
        if self._slider_sync:
            return
        self._slider_sync = True
        try:
            self.ambient_brightness_spin.setValue(val)
            self.ambient_brightness_slider.set_display_text(_ambient_brightness_words(val), str(val))
            self.ambient_brightness_slider.set_swatch_color(_ambient_swatch(val))
            self.light_preview_bar.set_lighting(
                int(self.sun_brightness_spin.value()), val, active=self.match_atmosphere_check.isChecked()
            )
        finally:
            self._slider_sync = False
        if not self._syncing and not self.ambient_brightness_slider.isSliderDown():
            self._export_options_changed()

    def _on_exposure_spin_changed(self, _value: float) -> None:
        if not self._slider_sync:
            self._sync_sliders_from_spins()
        self._update_hints()

    def _on_rotation_spin_changed(self, _value: float) -> None:
        if not self._slider_sync:
            self._sync_sliders_from_spins()
        self._update_hints()

    def _on_sun_spin_changed(self, _value: int) -> None:
        if not self._slider_sync:
            self._sync_sliders_from_spins()

    def _on_ambient_spin_changed(self, _value: int) -> None:
        if not self._slider_sync:
            self._sync_sliders_from_spins()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        # D-142: stack the preview tightly under the controls when the panel is a narrow side column.
        stacked = self.width() < 820
        direction = QBoxLayout.Direction.TopToBottom if stacked else QBoxLayout.Direction.LeftToRight
        if self._columns.direction() != direction:
            self._columns.setDirection(direction)
        self._columns.setStretch(0, 0 if stacked else 3)
        self._columns.setStretch(1, 0 if stacked else 2)
        self._left_spacer.setVisible(not stacked)
        super().resizeEvent(event)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API name
        return QSize(0, max(0, super().minimumSizeHint().height()))

    def _sync_advanced_rows(self, expanded: bool) -> None:
        flag = bool(expanded)
        self._source_form.setRowVisible(self.skyname_edit, flag)
        self._look_form.setRowVisible(self.face_size_combo, flag)
        self._look_form.setRowVisible(self.format_combo, flag)
        self._look_form.setRowVisible(self.size_label, flag)

    def set_expert_mode(self, expert: bool) -> None:
        """Progressive disclosure: toggle skybox file-format options and VMF patching drawer."""

        flag = bool(expert)
        self.advanced_drawer.set_expanded(flag, persist=False)
        self._sync_advanced_rows(flag)

    # ------------------------------------------------------------- state
    @property
    def running(self) -> bool:
        return self._thread is not None

    def _on_state_changed(self, state, analysis) -> None:
        del state, analysis
        self.refresh()

    def set_vmf_path(self, path: str | Path) -> None:
        self.vmf_edit.setText(str(path))

    def resolved_face_size(self) -> int:
        chosen = int(self.face_size_combo.currentData())
        if chosen != AUTO_FACE_SIZE:
            return chosen
        return auto_face_size(self._panorama_width or 0, SKYBOX_FACE_SIZES_PX)

    def _on_skybox_3d_changed(self, *_args) -> None:
        if self._syncing:
            return
        enabled = bool(self.skybox_3d_enabled_check.isChecked())
        ridge_scale = float(self.skybox_3d_ridge_spin.value())
        inner_power = int(self.skybox_3d_power_combo.currentData() or 3)
        self.skybox_3d_ridge_spin.setEnabled(enabled)
        self.skybox_3d_power_combo.setEnabled(enabled)
        state = self.controller.state
        if (
            state.skybox_3d_enabled == enabled
            and abs(float(state.skybox_3d_ridge_scale) - ridge_scale) <= 1e-6
            and int(state.skybox_3d_inner_power) == inner_power
        ):
            return
        try:
            self.controller.set_skybox_3d_settings(enabled, ridge_scale, inner_power)
        except CoreError:
            pass

    def refresh(self) -> None:
        state = self.controller.state
        skybox = state.skybox
        self._syncing = True
        try:
            self.skybox_3d_enabled_check.setChecked(bool(state.skybox_3d_enabled))
            self.skybox_3d_ridge_spin.setValue(float(state.skybox_3d_ridge_scale))
            p_idx = self.skybox_3d_power_combo.findData(int(state.skybox_3d_inner_power))
            if p_idx >= 0:
                self.skybox_3d_power_combo.setCurrentIndex(p_idx)
            self.skybox_3d_ridge_spin.setEnabled(bool(state.skybox_3d_enabled))
            self.skybox_3d_power_combo.setEnabled(bool(state.skybox_3d_enabled))
            if skybox is not None:
                if not self.panorama_edit.text():
                    self._set_panorama_path(skybox.panorama_path)
                    self.exposure_spin.setValue(skybox.exposure_ev)
                    self.rotation_spin.setValue(skybox.rotation_degrees)
                    index = self.format_combo.findData(skybox.vtf_format)
                    if index >= 0:
                        self.format_combo.setCurrentIndex(index)
                    if self.resolved_face_size() != skybox.face_size_px:
                        self.face_size_combo.setCurrentIndex(self.face_size_combo.findData(skybox.face_size_px))
                if not self.skyname_edit.text():
                    self.skyname_edit.setText(skybox.skyname)
                self.match_atmosphere_check.setChecked(skybox.match_atmosphere)
                self.env_sun_check.setChecked(skybox.env_sun_enabled)
                self.sun_brightness_spin.setValue(skybox.sun_brightness)
                self.ambient_brightness_spin.setValue(skybox.ambient_brightness)
                self.atmosphere_label.setText(self._atmosphere_html(skybox))
                key = str(sorted(skybox.conversion_key().items()))
                if self._preview_key != key:
                    self._load_cached_preview(skybox, key)
            else:
                if not self.skyname_edit.text():
                    self.skyname_edit.setText(suggested_skyname(self.controller.state.map_name))
                self.atmosphere_label.setText(
                    "<i>No custom skybox – the map uses the default sky (sky20) and default light.</i>"
                )
                if self._preview_key is not None:
                    self._clear_preview("—")
        finally:
            self._syncing = False
        self._update_hints()

    def _wanted_conversion(self) -> dict[str, object]:
        return {
            "skyname": self.skyname_edit.text().strip(),
            "face_size_px": self.resolved_face_size(),
            "vtf_format": str(self.format_combo.currentData()),
            "exposure_ev": round(float(self.exposure_spin.value()), 4),
            "rotation_degrees": round(float(self.rotation_spin.value()), 4),
        }

    def _update_hints(self) -> None:
        wanted = self._wanted_conversion()
        auto = int(self.face_size_combo.currentData()) == AUTO_FACE_SIZE
        face = int(wanted["face_size_px"])
        self.size_label.setText(
            f"Output: 6 × {face} px{' (auto)' if auto else ''} · "
            f"≈ {estimated_size_mb(face, str(wanted['vtf_format'])):.0f} MB"
        )
        skybox = self.controller.state.skybox
        stale = ""
        if skybox is not None and self.panorama_edit.text().strip():
            current = {
                "skyname": skybox.skyname,
                "face_size_px": skybox.face_size_px,
                "vtf_format": skybox.vtf_format,
                "exposure_ev": round(float(skybox.exposure_ev), 4),
                "rotation_degrees": round(float(skybox.rotation_degrees), 4),
            }
            path_changed = str(Path(self.panorama_edit.text().strip()).resolve()) != skybox.panorama_path
            if wanted != current or path_changed:
                stale = "Sky look settings differ from the project's sky – press Convert to apply them."
        self.stale_label.setText(stale)
        self.stale_label.setVisible(bool(stale))
        self._update_enabled()

    def _update_enabled(self) -> None:
        idle = not self.running
        has_sky = self.controller.state.skybox is not None
        matching = self.match_atmosphere_check.isChecked()
        self.open_button.setEnabled(idle)
        self.convert_button.setEnabled(idle and bool(self.panorama_edit.text().strip()))
        self.remove_button.setEnabled(idle and has_sky)
        self.match_atmosphere_check.setEnabled(idle)
        self.env_sun_check.setEnabled(idle)
        self.exposure_slider.setEnabled(idle)
        self.rotation_slider.setEnabled(idle)
        self.sun_brightness_spin.setEnabled(idle and matching)
        self.ambient_brightness_spin.setEnabled(idle and matching)
        self.sun_brightness_slider.setEnabled(idle and matching)
        self.ambient_brightness_slider.setEnabled(idle and matching)
        self.light_preview_bar.set_lighting(
            int(self.sun_brightness_spin.value()),
            int(self.ambient_brightness_spin.value()),
            active=idle and matching,
        )
        self.apply_vmf_button.setEnabled(idle and has_sky and bool(self.vmf_edit.text().strip()))

    @staticmethod
    def _atmosphere_html(skybox: SkyboxSettings) -> str:
        atmosphere = atmosphere_from_settings(skybox)
        rows = [
            f"<b>{skybox.skyname}</b> · {skybox.face_size_px}px · {skybox.vtf_format.upper()}"
            f" · {skybox.exposure_ev:+.2f} EV · rotated {skybox.rotation_degrees:.1f}°",
        ]
        if skybox.match_atmosphere:
            rows += [
                f"Sun: pitch {skybox.sun_pitch_degrees:.1f}°, yaw {skybox.sun_yaw_degrees:.1f}°",
                f"Sun light {_swatch(atmosphere.sun_light)}",
                f"Ambient {_swatch(atmosphere.ambient_light)}",
                f"Horizon fog {_swatch(atmosphere.fog_color)}",
            ]
            if skybox.env_sun_enabled:
                rows.append(f"Sun sprite {_swatch(atmosphere.env_sun_color)}")
        else:
            rows.append("<i>Light and fog keep the default values; only the sky texture changes.</i>")
        return "<br>".join(rows)

    def _clear_preview(self, text: str) -> None:
        self._preview_key = None
        for suffix, label in self.face_labels.items():
            label.clear()
            label.setText(f"{suffix}\n{text}" if text != "—" else suffix)

    def _show_preview(self, faces: dict[str, np.ndarray], key: str) -> None:
        self._preview_key = key
        for suffix, label in self.face_labels.items():
            if suffix in faces:
                label.setPixmap(_face_pixmap(faces[suffix]))

    def _load_cached_preview(self, skybox: SkyboxSettings, key: str) -> None:
        """Show the project's sky from the BGR888 cache without converting again."""

        directory = cache_dir_for(skybox)
        if skybox.vtf_format == "bgr888" and cache_is_valid(skybox, directory):
            faces: dict[str, np.ndarray] = {}
            for suffix in SKYBOX_FACE_SUFFIXES:
                face = read_vtf_72_bgr888(directory / f"{skybox.skyname}{suffix}.vtf")
                if face is None:
                    break
                faces[suffix] = _thumbnail(face)
            if len(faces) == len(SKYBOX_FACE_SUFFIXES):
                self._show_preview(faces, key)
                return
        self._clear_preview("convert to preview")

    # ------------------------------------------------------------ actions
    def _set_panorama_path(self, path: str) -> None:
        self.panorama_edit.setText(path)
        try:
            width, height, is_hdr = panorama_dimensions(path)
        except (OSError, ValueError) as error:
            self._panorama_width = None
            self.image_info_label.setText(f"Cannot read image header: {error}")
            self._source_form.setRowVisible(self.image_info_label, True)
            return
        self._panorama_width = width
        kind = "HDR" if is_hdr else "LDR (8-bit – HDR measures sun and light better)"
        ratio = "" if width == 2 * height else " · ⚠ not 2:1 – is this a 360° equirectangular image?"
        self.image_info_label.setText(
            f"{width} × {height} px · {kind} · native face size "
            f"{auto_face_size(width, SKYBOX_FACE_SIZES_PX)} px{ratio}"
        )
        self._source_form.setRowVisible(self.image_info_label, True)

    def choose_panorama(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open 360° panorama", "", PANORAMA_FILTER)
        if path:
            self._set_panorama_path(path)
            self._clear_preview("not converted")
            self._update_hints()

    def _choose_vmf(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Choose VMF to patch", "", "VMF map (*.vmf);;All files (*)")
        if path:
            self.vmf_edit.setText(path)

    def _choose_game_dir(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose game directory containing gameinfo.txt")
        if path:
            self.game_edit.setText(path)

    def _export_options_changed(self, *_args: object) -> None:
        """Light/fog options change only entity values: apply as one undoable command at once."""

        self._update_enabled()
        skybox = self.controller.state.skybox
        if self._syncing or skybox is None:
            return
        updated = replace(
            skybox,
            match_atmosphere=self.match_atmosphere_check.isChecked(),
            env_sun_enabled=self.env_sun_check.isChecked(),
            sun_brightness=int(self.sun_brightness_spin.value()),
            ambient_brightness=int(self.ambient_brightness_spin.value()),
        )
        if updated == skybox:
            return
        try:
            self.controller.execute(SetSkybox(updated))
        except CoreError as error:
            self._report(str(error), error=True)

    def convert_selected(self) -> bool:
        panorama_text = self.panorama_edit.text().strip()
        panorama = Path(panorama_text)
        if not panorama.is_file():
            self._report(f"Panorama not found: {panorama}", error=True)
            return False
        if self._panorama_width is None:
            self._set_panorama_path(panorama_text)
        wanted = self._wanted_conversion()
        skyname = str(wanted["skyname"])
        if not re.match(r"^[a-zA-Z0-9_]+$", skyname):
            self._report("Sky name may only contain letters, digits and _.", error=True)
            return False
        options = {
            "face_size": int(wanted["face_size_px"]),
            "vtf_format": str(wanted["vtf_format"]),
            "exposure_ev": float(wanted["exposure_ev"]),
            "rotation_degrees": float(wanted["rotation_degrees"]),
            "sun_brightness": int(self.sun_brightness_spin.value()),
            "ambient_brightness": int(self.ambient_brightness_spin.value()),
            "match_atmosphere": self.match_atmosphere_check.isChecked(),
            "env_sun_enabled": self.env_sun_check.isChecked(),
        }

        def job() -> SkyboxConversion:
            key = {
                "panorama_sha256": panorama_sha256(panorama),
                "skyname": skyname,
                "face_size_px": options["face_size"],
                "vtf_format": options["vtf_format"],
                "exposure_ev": options["exposure_ev"],
                "rotation_degrees": options["rotation_degrees"],
            }
            return convert_panorama_to_settings(panorama, skyname, cache_dir_for_key(key), **options)

        return self._start(
            job, self._conversion_done, f"Converting {panorama.name} → 6 × {options['face_size']} px …"
        )

    def _conversion_done(self, conversion: SkyboxConversion) -> None:
        if self._closing or self.controller.document_revision != self._task_expected_doc_rev:
            return
        settings = conversion.settings
        if conversion.result.faces is not None:
            faces = {suffix: _thumbnail(face) for suffix, face in conversion.result.faces.items()}
            self._show_preview(faces, str(sorted(settings.conversion_key().items())))
        try:
            self.controller.execute(SetSkybox(settings))
        except CoreError as error:
            self._report(f"Skybox could not be stored: {error}", error=True)
            return
        self._report(
            f"Skybox '{settings.skyname}' ({settings.face_size_px} px) is part of the project. Export the starter "
            f"VMF to build it in (files go to materials/skybox/ beside the VMF and into the game dir on compile)."
        )

    def remove_skybox(self) -> None:
        try:
            self.controller.execute(SetSkybox(None))
        except CoreError as error:
            self._report(str(error), error=True)
            return
        self._clear_preview("—")
        self._report("Custom skybox removed; the default sky is used again.")

    def apply_to_selected_vmf(self) -> bool:
        skybox = self.controller.state.skybox
        vmf_text = self.vmf_edit.text().strip()
        if skybox is None or not vmf_text:
            return False
        vmf = Path(vmf_text)
        if not vmf.is_file():
            self._report(f"VMF not found: {vmf}", error=True)
            return False
        game_text = self.game_edit.text().strip()
        game = Path(game_text) if game_text else None
        if game is not None and not (game / "gameinfo.txt").is_file():
            self._report("Game dir must contain gameinfo.txt.", error=True)
            return False

        def job() -> tuple[VMFSkyboxPatchResult, list[Path]]:
            files = ensure_skybox_files(skybox)
            result = patch_vmf_skybox_file(
                vmf,
                skybox.skyname,
                atmosphere_from_settings(skybox),
                apply_atmosphere=skybox.match_atmosphere,
                include_env_sun=skybox.env_sun_enabled,
            )
            targets = [vmf.parent / SKYBOX_GAME_SUBDIR]
            if game is not None:
                targets.append(game / SKYBOX_GAME_SUBDIR)
            for target in targets:
                copy_skybox_files(files, target)
            return result, targets

        return self._start(job, self._vmf_done, f"Patching {vmf.name} …")

    def _vmf_done(self, payload: tuple[VMFSkyboxPatchResult, list[Path]]) -> None:
        if self._closing:
            return
        result, targets = payload
        lines = [f"{result.output_path.name}: {len(result.changes)} value(s) changed."]
        if result.added_entities:
            lines.append("Added: " + "; ".join(result.added_entities))
        lines.extend(f"⚠ {warning}" for warning in result.warnings)
        if result.backup_path is not None:
            lines.append(f"Original kept as {result.backup_path.name}.")
        lines.append("Sky files copied to: " + ", ".join(str(target) for target in targets))
        self._report("\n".join(lines))

    # --------------------------------------------------------- threading
    def _start(self, job: Callable[[], object], on_success: Callable[[object], None], text: str) -> bool:
        if self.running or self._closing:
            return False
        self._task_job_id += 1
        self._active_task_job_id = self._task_job_id
        self._task_on_success = on_success
        self._task_expected_doc_rev = self.controller.document_revision
        task = _BackgroundTask(job)
        thread = QThread(self)
        task.moveToThread(thread)
        task.succeeded.connect(self._on_task_succeeded, Qt.ConnectionType.QueuedConnection)
        task.failed.connect(self._task_failed, Qt.ConnectionType.QueuedConnection)
        task.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        # No task.deleteLater: Python owns the task; dropping the reference in the
        # finished handler deletes it once. Both together double-deleted it (segfault).
        thread.finished.connect(self._finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(task.run)
        self._task = task
        self._thread = thread
        self.progress.show()
        self._report(text)
        self._update_enabled()
        thread.start()
        return True

    @Slot(object)
    def _on_task_succeeded(self, payload: object) -> None:
        if self._closing or self._active_task_job_id != self._task_job_id or self._task_on_success is None:
            return
        self._task_on_success(payload)

    def _task_failed(self, failure: _TaskFailure) -> None:
        if not self._closing:
            self._report(failure.message, error=True)

    def _finished(self) -> None:
        thread = self._thread
        self._thread = None
        self._task = None
        self._task_on_success = None
        if thread is not None:
            thread.deleteLater()
        if not self._closing:
            self.progress.hide()
            self._update_hints()

    def wait_for_shutdown(self) -> None:
        self._closing = True
        self._task_job_id += 1
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait()

    def _report(self, text: str, *, error: bool = False) -> None:
        self.status_label.setText(text)
        self.status_label.setVisible(bool(text))
        self.status_label.setProperty("error", error)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)
        self.message.emit(text.splitlines()[0])
        if error and QApplication.platformName() != "offscreen":
            QMessageBox.warning(self, "Skybox", text)


__all__ = ["SkyboxPanel", "estimated_size_mb", "suggested_skyname"]
