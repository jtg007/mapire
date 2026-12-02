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
from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QColor, QImage, QPixmap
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

from .project_controller import ProjectController

PANORAMA_FILTER = "360° panoramas (*.hdr *.jpg *.jpeg *.png);;All files (*)"
PREVIEW_FACE_PX = 96
AUTO_FACE_SIZE = 0
DEFAULT_SUN_BRIGHTNESS = 450
DEFAULT_AMBIENT_BRIGHTNESS = 170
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
    busy_changed = Signal(bool)

    def __init__(self, controller: ProjectController, parent: QWidget | None = None):
        super().__init__(parent)
        self.controller = controller
        self._thread: QThread | None = None
        self._task: _BackgroundTask | None = None
        self._preview_key: str | None = None
        self._panorama_width: int | None = None
        self._syncing = False
        self._build_ui()
        self.controller.subscribe(self._on_state_changed)
        self.refresh()

    # ------------------------------------------------------------------ UI
    @staticmethod
    def _fixed_height(group: QGroupBox) -> QGroupBox:
        group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        return group

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll)
        body = QWidget(scroll)
        scroll.setWidget(body)
        columns = QBoxLayout(QBoxLayout.Direction.LeftToRight, body)
        self._columns = columns
        columns.setContentsMargins(8, 8, 8, 8)
        columns.setSpacing(12)
        left = QVBoxLayout()
        columns.addLayout(left, 3)
        right = QVBoxLayout()
        columns.addLayout(right, 2)

        # 1 · Panorama -------------------------------------------------------
        source_group = self._fixed_height(QGroupBox("1 · Panorama", body))
        source_form = QFormLayout(source_group)
        path_row = QHBoxLayout()
        self.panorama_edit = QLineEdit(source_group)
        self.panorama_edit.setReadOnly(True)
        self.panorama_edit.setPlaceholderText("360° equirectangular image (.hdr, .jpg, .png) – 8k HDR recommended")
        self.open_button = QPushButton("Open…", source_group)
        self.open_button.clicked.connect(self.choose_panorama)
        path_row.addWidget(self.panorama_edit, 1)
        path_row.addWidget(self.open_button)
        source_form.addRow("Image", path_row)
        self.image_info_label = QLabel("—", source_group)
        self.image_info_label.setObjectName("hintLabel")
        self.image_info_label.setWordWrap(True)
        source_form.addRow("", self.image_info_label)
        self.skyname_edit = QLineEdit(source_group)
        self.skyname_edit.setPlaceholderText("tg_mymap_sky")
        self.skyname_edit.setToolTip("Source skybox name (letters, digits, _). Files: materials/skybox/<name>ft.vtf …")
        source_form.addRow("Sky name", self.skyname_edit)
        self._source_form = source_form
        left.addWidget(source_group)

        # 2 · Sky look (needs Convert) --------------------------------------
        look_group = self._fixed_height(QGroupBox("2 · Sky look", body))
        look_form = QFormLayout(look_group)
        self.face_size_combo = QComboBox(look_group)
        self.face_size_combo.addItem("Auto (from image)", AUTO_FACE_SIZE)
        for size in SKYBOX_FACE_SIZES_PX:
            self.face_size_combo.addItem(f"{size} × {size} px", size)
        self.face_size_combo.setToolTip(
            "Resolution per cube face. Auto = image width / 4 (8k → 2048, 4k → 1024); "
            "larger than the image adds no detail."
        )
        look_form.addRow("Face size", self.face_size_combo)
        self.format_combo = QComboBox(look_group)
        labels = {"bgr888": "BGR888 – lossless (no banding)", "dxt1": "DXT1 – compressed, 6× smaller"}
        for name in SKYBOX_FORMATS:
            self.format_combo.addItem(labels.get(name, name), name)
        look_form.addRow("VTF format", self.format_combo)
        self._look_form = look_form
        self.exposure_spin = QDoubleSpinBox(look_group)
        self.exposure_spin.setRange(*SKYBOX_EXPOSURE_RANGE_EV)
        self.exposure_spin.setSingleStep(0.25)
        self.exposure_spin.setDecimals(2)
        self.exposure_spin.setSuffix(" EV")
        self.exposure_spin.setToolTip("Brighter (+) or darker (−) sky in photographic stops; +1 EV = twice as bright.")
        look_form.addRow("Exposure", self.exposure_spin)
        self.rotation_spin = QDoubleSpinBox(look_group)
        self.rotation_spin.setRange(0.0, 359.9)
        self.rotation_spin.setSingleStep(15.0)
        self.rotation_spin.setDecimals(1)
        self.rotation_spin.setSuffix(" °")
        self.rotation_spin.setWrapping(True)
        self.rotation_spin.setToolTip(
            "Turns the whole sky counter-clockwise; the sun direction and shadows turn with it "
            "(e.g. keep the sun out of one team's line of sight)."
        )
        look_form.addRow("Rotation", self.rotation_spin)
        self.size_label = QLabel(look_group)
        self.size_label.setObjectName("hintLabel")
        look_form.addRow("", self.size_label)
        left.addWidget(look_group)

        # 3 · Light & fog (applies immediately) -----------------------------
        light_group = self._fixed_height(QGroupBox("3 · Light && fog", body))
        light_form = QFormLayout(light_group)
        self.match_atmosphere_check = QCheckBox("Match sun direction, light and fog colour to the sky", light_group)
        self.match_atmosphere_check.setChecked(True)
        light_form.addRow(self.match_atmosphere_check)
        self.sun_brightness_spin = QSpinBox(light_group)
        self.sun_brightness_spin.setRange(*SKYBOX_BRIGHTNESS_RANGE)
        self.sun_brightness_spin.setSingleStep(25)
        self.sun_brightness_spin.setValue(DEFAULT_SUN_BRIGHTNESS)
        self.sun_brightness_spin.setToolTip("light_environment _light brightness (starter default 450).")
        light_form.addRow("Sun brightness", self.sun_brightness_spin)
        self.ambient_brightness_spin = QSpinBox(light_group)
        self.ambient_brightness_spin.setRange(*SKYBOX_BRIGHTNESS_RANGE)
        self.ambient_brightness_spin.setSingleStep(10)
        self.ambient_brightness_spin.setValue(DEFAULT_AMBIENT_BRIGHTNESS)
        self.ambient_brightness_spin.setToolTip("light_environment _ambient brightness (starter default 170).")
        light_form.addRow("Ambient brightness", self.ambient_brightness_spin)
        self.env_sun_check = QCheckBox("Sun sprite in the sky (env_sun)", light_group)
        self.env_sun_check.setChecked(True)
        light_form.addRow(self.env_sun_check)
        for widget in (self.match_atmosphere_check, self.env_sun_check):
            widget.toggled.connect(self._export_options_changed)
        for spin in (self.sun_brightness_spin, self.ambient_brightness_spin):
            spin.editingFinished.connect(self._export_options_changed)
        left.addWidget(light_group)

        actions = QHBoxLayout()
        self.convert_button = QPushButton("Convert && use in project", body)
        self.convert_button.setObjectName("primaryButton")
        self.convert_button.clicked.connect(self.convert_selected)
        self.remove_button = QPushButton("Remove skybox", body)
        self.remove_button.clicked.connect(self.remove_skybox)
        actions.addWidget(self.convert_button)
        actions.addWidget(self.remove_button)
        actions.addStretch(1)
        left.addLayout(actions)

        # 4 · Existing VMF ---------------------------------------------------
        vmf_group = self._fixed_height(QGroupBox("4 · Apply to an existing VMF (optional)", body))
        vmf_form = QFormLayout(vmf_group)
        vmf_row = QHBoxLayout()
        self.vmf_edit = QLineEdit(vmf_group)
        self.vmf_edit.setPlaceholderText("Any Hammer .vmf – patched in place, original kept as *.pre-skybox.vmf")
        vmf_browse = QPushButton("Browse…", vmf_group)
        vmf_browse.clicked.connect(self._choose_vmf)
        vmf_row.addWidget(self.vmf_edit, 1)
        vmf_row.addWidget(vmf_browse)
        vmf_form.addRow("VMF", vmf_row)
        game_row = QHBoxLayout()
        self.game_edit = QLineEdit(vmf_group)
        self.game_edit.setPlaceholderText("optional: …/Empires/empires – sky files are copied to materials/skybox/")
        game_browse = QPushButton("Browse…", vmf_group)
        game_browse.clicked.connect(self._choose_game_dir)
        game_row.addWidget(self.game_edit, 1)
        game_row.addWidget(game_browse)
        vmf_form.addRow("Game dir", game_row)
        self.apply_vmf_button = QPushButton("Apply skybox to VMF", vmf_group)
        self.apply_vmf_button.clicked.connect(self.apply_to_selected_vmf)
        vmf_form.addRow(self.apply_vmf_button)
        left.addWidget(vmf_group)
        self.vmf_group = vmf_group

        self.progress = QProgressBar(body)
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(6)
        self.progress.hide()
        left.addWidget(self.progress)
        self.status_label = QLabel(body)
        self.status_label.setWordWrap(True)
        self.status_label.setObjectName("hintLabel")
        left.addWidget(self.status_label)
        left.addStretch(1)

        # Preview ------------------------------------------------------------
        preview_group = self._fixed_height(QGroupBox("Preview", body))
        preview_layout = QVBoxLayout(preview_group)
        grid = QGridLayout()
        grid.setSpacing(2)
        self.face_labels: dict[str, QLabel] = {}
        for suffix, (row, column) in _CROSS_LAYOUT.items():
            label = QLabel(suffix, preview_group)
            label.setFixedSize(PREVIEW_FACE_PX, PREVIEW_FACE_PX)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setObjectName("skyFace")
            grid.addWidget(label, row, column)
            self.face_labels[suffix] = label
        preview_layout.addLayout(grid)
        self.stale_label = QLabel(preview_group)
        self.stale_label.setObjectName("hintLabel")
        self.stale_label.setProperty("error", True)
        self.stale_label.setWordWrap(True)
        self.stale_label.hide()
        preview_layout.addWidget(self.stale_label)
        self.atmosphere_label = QLabel(preview_group)
        self.atmosphere_label.setTextFormat(Qt.TextFormat.RichText)
        self.atmosphere_label.setWordWrap(True)
        preview_layout.addWidget(self.atmosphere_label)
        right.addWidget(preview_group)
        right.addStretch(1)

        self.vmf_edit.textChanged.connect(lambda _text: self._update_enabled())
        self.skyname_edit.textChanged.connect(lambda _text: self._update_hints())
        self.face_size_combo.currentIndexChanged.connect(lambda _index: self._update_hints())
        self.format_combo.currentIndexChanged.connect(lambda _index: self._update_hints())
        self.exposure_spin.valueChanged.connect(lambda _value: self._update_hints())
        self.rotation_spin.valueChanged.connect(lambda _value: self._update_hints())

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API name
        # D-142: stack the preview under the controls when the panel is a narrow side column.
        direction = QBoxLayout.Direction.TopToBottom if self.width() < 820 else QBoxLayout.Direction.LeftToRight
        if self._columns.direction() != direction:
            self._columns.setDirection(direction)
        super().resizeEvent(event)

    def set_expert_mode(self, expert: bool) -> None:
        """D-142: simple mode keeps image, look and light; file-format details and VMF patching are expert."""

        self._source_form.setRowVisible(self.skyname_edit, expert)
        self._look_form.setRowVisible(self.face_size_combo, expert)
        self._look_form.setRowVisible(self.format_combo, expert)
        self._look_form.setRowVisible(self.size_label, expert)
        self.vmf_group.setVisible(expert)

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

    def refresh(self) -> None:
        skybox = self.controller.state.skybox
        self._syncing = True
        try:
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
        self.sun_brightness_spin.setEnabled(idle and matching)
        self.ambient_brightness_spin.setEnabled(idle and matching)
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
            return
        self._panorama_width = width
        kind = "HDR" if is_hdr else "LDR (8-bit – HDR measures sun and light better)"
        ratio = "" if width == 2 * height else " · ⚠ not 2:1 – is this a 360° equirectangular image?"
        self.image_info_label.setText(
            f"{width} × {height} px · {kind} · native face size "
            f"{auto_face_size(width, SKYBOX_FACE_SIZES_PX)} px{ratio}"
        )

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
        if self.running:
            return False
        task = _BackgroundTask(job)
        thread = QThread(self)
        task.moveToThread(thread)
        task.succeeded.connect(on_success, Qt.ConnectionType.QueuedConnection)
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
        self.busy_changed.emit(True)
        self._update_enabled()
        thread.start()
        return True

    def _task_failed(self, failure: _TaskFailure) -> None:
        self._report(failure.message, error=True)

    def _finished(self) -> None:
        thread = self._thread
        self._thread = None
        self._task = None
        if thread is not None:
            thread.deleteLater()
        self.progress.hide()
        self.busy_changed.emit(False)
        self._update_hints()

    def wait_for_shutdown(self) -> None:
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait()

    def _report(self, text: str, *, error: bool = False) -> None:
        self.status_label.setText(text)
        self.status_label.setProperty("error", error)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)
        self.message.emit(text.splitlines()[0])
        if error and QApplication.platformName() != "offscreen":
            QMessageBox.warning(self, "Skybox", text)


__all__ = ["SkyboxPanel", "estimated_size_mb", "suggested_skyname"]
