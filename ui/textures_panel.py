"""Right-side 'Textures' tab: material slots, 4 procedural auto-blend rules & pure texture presets.

Never mutates ``ProjectState`` directly; every change goes through
``ProjectController.set_textures(...)`` so Undo/Redo, dirty tracking, and
in-game appearance updates stay unified without invalidating the heightfield
or modifying ``Sky & light`` settings.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from threading import Event
from typing import Callable

from PySide6.QtCore import QSettings, Qt, QThread, Signal, Slot
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core import (
    DEFAULT_SEAMLESS_REPEAT_HU,
    DEFAULT_SLOPE_THRESHOLD_DEG,
    SEAMLESS_REPEAT_HU_RANGE,
    SLOPE_THRESHOLD_RANGE_DEG,
    CoreError,
    SerializationError,
    TextureBlendLook,
    TexturePreset,
    TextureSettings,
    TextureSlots,
    all_texture_presets,
    delete_custom_preset,
    implicit_biome_preset,
    save_custom_preset,
)
from source.empires_starter import DEFAULT_EMPIRES_STARTER_PROFILE
from source.material_catalog import MaterialCatalog, MaterialCatalogEntry, vmt_parameters
from source.material_thumbnails import MaterialThumbnailCache
from source.path_overlays import TRACK_MATERIAL
from source.skybox_3d import SKYBOX_TERRAIN_MATERIAL
from source.terrain_materials import custom_terrain_vmt_text

from .collapsible_drawer import CollapsibleAdvancedSection
from .inspector_ui import ScrubSlider, inspector_field_label, inspector_form, inspector_section
from .material_picker_dialog import MaterialPickerDialog
from .project_controller import ProjectController
from .vpk_asset_worker import (
    MaterialCatalogLoadRequest,
    MaterialCatalogLoadResult,
    MaterialCatalogWorker,
)

_DEFAULT_SLOT_MATERIALS: dict[str, str] = {
    "main_material": DEFAULT_EMPIRES_STARTER_PROFILE.path_offroad_material,
    "path_material": DEFAULT_EMPIRES_STARTER_PROFILE.ground_dirt_material,
    "skybox_3d_material": SKYBOX_TERRAIN_MATERIAL,
    "track_overlay_material": TRACK_MATERIAL,
    "border_material": "common/terrain/terrain_rock_02",
}


class _MaterialSlotRow(QFrame):
    """Compact row: 40x40 thumbnail swatch, label, material name, Pick… & Reset."""

    pick_requested = Signal(str)
    reset_requested = Signal(str)

    def __init__(self, slot_key: str, title: str, subtitle: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.slot_key = slot_key
        self.setFrameShape(QFrame.Shape.NoFrame)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 3, 2, 3)
        layout.setSpacing(8)

        self.thumb_label = QLabel(self)
        self.thumb_label.setFixedSize(40, 40)
        self.thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb_label.setStyleSheet("border: 1px solid #2c2f36; border-radius: 3px; background: #151618;")
        layout.addWidget(self.thumb_label, 0)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)
        self.title_label = QLabel(f"<b>{title}</b>", self)
        self.value_label = QLabel("", self)
        self.value_label.setObjectName("hintLabel")
        self.value_label.setToolTip(subtitle)
        self.value_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        text_col.addWidget(self.title_label)
        text_col.addWidget(self.value_label)
        layout.addLayout(text_col, 1)

        self.pick_button = QPushButton("Pick…", self)
        self.pick_button.setToolTip(f"Choose a Source material from Empires VPKs for {title}.")
        self.pick_button.clicked.connect(lambda: self.pick_requested.emit(self.slot_key))
        layout.addWidget(self.pick_button, 0)

        self.reset_button = QPushButton("↺", self)
        self.reset_button.setFixedWidth(28)
        self.reset_button.setToolTip(f"Reset {title} back to profile default.")
        self.reset_button.clicked.connect(lambda: self.reset_requested.emit(self.slot_key))
        layout.addWidget(self.reset_button, 0)

    def set_material(
        self,
        override_material: str | None,
        effective_material: str,
        thumb_cache: MaterialThumbnailCache | None,
    ) -> None:
        is_override = override_material is not None
        display = override_material if is_override else f"Auto ({effective_material})"
        self.value_label.setText(display)
        self.value_label.setToolTip(effective_material)
        self.reset_button.setEnabled(is_override)

        pix = QPixmap(38, 38)
        pix.fill(QColor("#24262b"))
        if thumb_cache is not None:
            png_path = thumb_cache.thumbnail_path(effective_material)
            if png_path.is_file():
                loaded = QPixmap(str(png_path))
                if not loaded.isNull():
                    pix = loaded.scaled(
                        38,
                        38,
                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.SmoothTransformation,
                    )
        self.thumb_label.setPixmap(pix)


class TexturesPanel(QWidget):
    """4th right-side workflow tab: material slots, 4 auto-blend rules & pure texture presets."""

    batch_requested = Signal()
    message = Signal(str)

    def __init__(
        self,
        controller: ProjectController,
        *,
        game_dir_provider: Callable[[], Path | None] | None = None,
        presets_path: str | Path | None = None,
        thumbnail_cache_root: str | Path | None = None,
        settings: QSettings | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.controller = controller
        self._game_dir_provider = game_dir_provider
        self._presets_path = Path(presets_path) if presets_path is not None else None
        self._thumbnail_cache_root = Path(thumbnail_cache_root) if thumbnail_cache_root is not None else None
        self._catalog: MaterialCatalog | None = None
        self._thumb_cache: MaterialThumbnailCache | None = None
        self._catalog_game_dir: Path | None = None
        self._requested_game_dir: Path | None = None
        self._entries_cache: tuple[MaterialCatalogEntry, ...] | None = None
        self._attempted_thumbs: set[str] = set()
        self._catalog_job_id: int = 0
        self._catalog_thread: QThread | None = None
        self._catalog_worker: MaterialCatalogWorker | None = None
        self._pending_warm_materials: tuple[str, ...] = ()
        self._closing: bool = False
        self._presets: tuple[TexturePreset, ...] = ()
        self._syncing = False
        self._expert_mode = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        # ---- 1. Material Slots + compact Batch / Reset actions ----
        self.slots_box, s_layout = inspector_section(self, "MATERIAL SLOTS", divider=True)
        self.slot_rows: dict[str, _MaterialSlotRow] = {}
        for slot_key, title, subtitle in (
            ("main_material", "Main terrain", "Primary floor & cliff WorldVertexTransition blend."),
            ("path_material", "Paths & bases", "Worn dirt/road blend on flat base aprons and routes."),
            ("skybox_3d_material", "3D Skybox", "Distant 1:16 mountain ring (auto detail-free when blank)."),
        ):
            row = _MaterialSlotRow(slot_key, title, subtitle, self.slots_box)
            row.pick_requested.connect(self._pick_slot_material)
            row.reset_requested.connect(self._reset_slot_material)
            s_layout.addWidget(row)
            self.slot_rows[slot_key] = row

        actions_row = QHBoxLayout()
        actions_row.setContentsMargins(0, 4, 0, 0)
        actions_row.setSpacing(6)
        self.batch_button = QPushButton("Batch / Replace…", self.slots_box)
        self.batch_button.setToolTip("Search & replace materials in this project or across multiple .project.json files.")
        self.reset_all_button = QPushButton("Reset all", self.slots_box)
        self.reset_all_button.setToolTip(
            "Reset material slots & auto-blend rules to defaults (paint strokes, road tracks & sky stay untouched)."
        )
        actions_row.addWidget(self.batch_button, 1)
        actions_row.addWidget(self.reset_all_button, 0)
        s_layout.addLayout(actions_row)
        outer.addWidget(self.slots_box)

        # ---- 2. Auto-Blend Rules (4 surface blend sliders; non-destructive, no heightfield rebuild) ----
        look_hint = QLabel("Live · no rebuild", self)
        look_hint.setObjectName("hintLabel")
        self.look_box, look_outer = inspector_section(self, "AUTO-BLEND RULES", look_hint, divider=True)
        look_form = inspector_form(h_spacing=10, v_spacing=7)

        # 1. Cliff / slope threshold (5° .. 55°, default 20°)
        self.slope_threshold_slider = ScrubSlider(self.look_box)
        self.slope_threshold_slider.setRange(int(SLOPE_THRESHOLD_RANGE_DEG[0]), int(SLOPE_THRESHOLD_RANGE_DEG[1]))
        self.slope_threshold_slider.setValue(int(DEFAULT_SLOPE_THRESHOLD_DEG))
        self.slope_threshold_slider.set_numeric_mapping(1.0, decimals=0)
        self.slope_threshold_slider.set_default_value(int(DEFAULT_SLOPE_THRESHOLD_DEG))
        self.slope_threshold_slider.setToolTip("Slope angle where flat ground starts blending into cliff rock/snow.")
        self.slope_threshold_value = QLabel(self.look_box)
        self.slope_threshold_value.setVisible(False)
        look_form.addRow(inspector_field_label(self.look_box, "Cliff / slope", min_width=92), self.slope_threshold_slider)

        # 2. Altitude layering (0% .. 100%, default 0%)
        self.altitude_blend_slider = ScrubSlider(self.look_box)
        self.altitude_blend_slider.setRange(0, 100)
        self.altitude_blend_slider.setValue(0)
        self.altitude_blend_slider.set_numeric_mapping(1.0, decimals=0)
        self.altitude_blend_slider.set_default_value(0)
        self.altitude_blend_slider.setToolTip("How strongly high ridges and peaks blend toward cliff rock or snow.")
        self.altitude_blend_value = QLabel(self.look_box)
        self.altitude_blend_value.setVisible(False)
        look_form.addRow(inspector_field_label(self.look_box, "Altitude layer", min_width=92), self.altitude_blend_slider)

        # 3. Ground variation / noise (-1 = Auto terrain setting, 0..100%)
        self.ground_noise_slider = ScrubSlider(self.look_box)
        self.ground_noise_slider.setRange(-1, 100)
        self.ground_noise_slider.setValue(-1)
        self.ground_noise_slider.set_numeric_mapping(1.0, decimals=0)
        self.ground_noise_slider.set_default_value(-1)
        self.ground_noise_slider.setToolTip("Organic variation patches on flat ground (-1 = Auto from terrain preset).")
        self.ground_noise_value = QLabel(self.look_box)
        self.ground_noise_value.setVisible(False)
        look_form.addRow(inspector_field_label(self.look_box, "Ground noise", min_width=92), self.ground_noise_slider)

        # 4. Paths & bases dirt/wear blend strength (0% .. 200%, default 100%)
        self.route_wear_slider = ScrubSlider(self.look_box)
        self.route_wear_slider.setRange(0, 200)
        self.route_wear_slider.setValue(100)
        self.route_wear_slider.set_numeric_mapping(1.0, decimals=0)
        self.route_wear_slider.set_default_value(100)
        self.route_wear_slider.setToolTip("Dirt / wear blend strength on flat paths and base aprons.")
        self.route_wear_value = QLabel(self.look_box)
        self.route_wear_value.setVisible(False)
        look_form.addRow(inspector_field_label(self.look_box, "Paths & bases", min_width=92), self.route_wear_slider)

        look_outer.addLayout(look_form)
        outer.addWidget(self.look_box)

        # ---- 3. Texture Presets (pure surface slots & auto-blend rules; never touches Sky & light) ----
        self._preset_count_label = QLabel("", self)
        self._preset_count_label.setObjectName("hintLabel")
        self.presets_box, p_layout = inspector_section(self, "TEXTURE PRESETS", self._preset_count_label, divider=False)

        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(6)
        self.preset_combo = QComboBox(self.presets_box)
        self.preset_combo.setToolTip("Select a verified surface texture preset (material slots & auto-blend rules only).")
        self.apply_preset_button = QPushButton("Apply", self.presets_box)
        self.apply_preset_button.setObjectName("primaryButton")
        self.apply_preset_button.setToolTip(
            "Apply the selected preset's material slots & auto-blend rules without changing Sky & light (1 Undo step)."
        )
        preset_row.addWidget(self.preset_combo, 1)
        preset_row.addWidget(self.apply_preset_button, 0)
        p_layout.addLayout(preset_row)

        self.preset_hint = QLabel("", self.presets_box)
        self.preset_hint.setObjectName("hintLabel")
        self.preset_hint.setWordWrap(True)
        p_layout.addWidget(self.preset_hint)

        custom_row = QHBoxLayout()
        custom_row.setContentsMargins(0, 0, 0, 0)
        custom_row.setSpacing(6)
        self.save_preset_button = QPushButton("Save preset…", self.presets_box)
        self.save_preset_button.setToolTip("Save current material slots & auto-blend rules as a custom texture preset.")
        self.delete_preset_button = QPushButton("Delete", self.presets_box)
        self.delete_preset_button.setToolTip("Delete the selected custom preset (built-in presets stay protected).")
        custom_row.addWidget(self.save_preset_button, 1)
        custom_row.addWidget(self.delete_preset_button, 0)
        p_layout.addLayout(custom_row)
        outer.addWidget(self.presets_box)

        # ---- 4. Expert Section ($seamless_scale, extra slots & seam check) ----
        expert_hint = QLabel("Seamless & extra slots", self)
        expert_hint.setObjectName("hintLabel")
        self.expert_box, e_layout = inspector_section(self, "EXPERT OPTIONS", expert_hint, divider=False)

        self.auto_seamless_check = QCheckBox("Auto $seamless_scale wrapper (prevents cliff stretching)", self.expert_box)
        self.auto_seamless_check.setChecked(True)
        e_layout.addWidget(self.auto_seamless_check)

        scale_row = QHBoxLayout()
        scale_row.setContentsMargins(0, 0, 0, 0)
        scale_row.setSpacing(6)
        scale_row.addWidget(inspector_field_label(self.expert_box, "Seamless repeat", min_width=92))
        self.seamless_repeat_spin = QDoubleSpinBox(self.expert_box)
        self.seamless_repeat_spin.setRange(0.0, SEAMLESS_REPEAT_HU_RANGE[1])
        self.seamless_repeat_spin.setSingleStep(64.0)
        self.seamless_repeat_spin.setDecimals(0)
        self.seamless_repeat_spin.setSpecialValueText(f"Auto ({DEFAULT_SEAMLESS_REPEAT_HU:.0f} HU)")
        self.seamless_repeat_spin.setValue(0.0)
        self.seamless_scale_label = QLabel("", self.expert_box)
        self.seamless_scale_label.setObjectName("hintLabel")
        scale_row.addWidget(self.seamless_repeat_spin, 0)
        scale_row.addWidget(self.seamless_scale_label, 1)
        e_layout.addLayout(scale_row)

        for slot_key, title, subtitle in (
            ("track_overlay_material", "Track overlay", "info_overlay material projected along vehicle routes."),
            ("border_material", "Border rim", "Perimeter hull material (rock edge or fortified wall)."),
        ):
            row = _MaterialSlotRow(slot_key, title, subtitle, self.expert_box)
            row.pick_requested.connect(self._pick_slot_material)
            row.reset_requested.connect(self._reset_slot_material)
            e_layout.addWidget(row)
            self.slot_rows[slot_key] = row

        self.seam_check_label = QLabel("", self.expert_box)
        self.seam_check_label.setObjectName("hintLabel")
        self.seam_check_label.setWordWrap(True)
        e_layout.addWidget(self.seam_check_label)

        self.advanced_drawer = CollapsibleAdvancedSection(
            "Advanced VTF && Seamless Scale",
            self,
            settings=settings,
            settings_key="studio/adv_textures",
            subtitle="Seamless cliff wrapper, extra material slots & seam check",
            badge="Advanced",
        )
        self.advanced_drawer.add_widget(self.expert_box)
        outer.addWidget(self.advanced_drawer)
        outer.addStretch(1)

        # Signals
        self.preset_combo.currentIndexChanged.connect(self._on_preset_selection_changed)
        self.apply_preset_button.clicked.connect(self._apply_selected_preset)
        self.save_preset_button.clicked.connect(self._save_custom_preset)
        self.delete_preset_button.clicked.connect(self._delete_selected_preset)
        self.batch_button.clicked.connect(self.batch_requested)
        self.reset_all_button.clicked.connect(self._reset_all)
        self.auto_seamless_check.toggled.connect(self._on_seamless_changed)
        self.seamless_repeat_spin.valueChanged.connect(self._on_seamless_changed)
        for slider in (
            self.slope_threshold_slider,
            self.altitude_blend_slider,
            self.ground_noise_slider,
            self.route_wear_slider,
        ):
            slider.valueChanged.connect(self._on_look_slider_moved)
            slider.sliderReleased.connect(self._commit_look_sliders)

        self.controller.subscribe(self._on_controller_changed)

        def _on_destroyed(*_args: object, panel: TexturesPanel = self) -> None:
            panel.wait_for_shutdown()

        self.destroyed.connect(_on_destroyed, Qt.ConnectionType.DirectConnection)
        self._reload_presets()
        self.refresh()

    # ------------------------------------------------------------------ asynchronous catalog & thumbnails
    @property
    def catalog_loading(self) -> bool:
        return self._catalog_thread is not None

    def _current_game_dir(self) -> Path | None:
        raw = self._game_dir_provider() if self._game_dir_provider is not None else None
        return Path(raw) if raw is not None else None

    def loaded_catalog(self) -> MaterialCatalog | None:
        """Return the active VPK ``MaterialCatalog`` if already loaded (never blocks the main thread)."""
        gd = self._current_game_dir()
        if gd is None or self._catalog_game_dir != gd:
            return None
        return self._catalog

    def _cancel_catalog_worker(self) -> None:
        self._catalog_job_id += 1
        self._pending_warm_materials = ()
        if self._catalog_worker is not None:
            self._catalog_worker.cancel()

    def wait_for_catalog(self) -> None:
        """Deterministically drain any active background VPK catalog/thumbnail worker without sleeping."""
        while self._catalog_thread is not None:
            if isinstance(self._catalog_thread, QThread):
                self._catalog_thread.wait()
            QApplication.processEvents()

    def wait_for_shutdown(self) -> None:
        self._closing = True
        self._cancel_catalog_worker()
        if self._catalog_thread is not None and self._catalog_thread.isRunning():
            self._catalog_thread.quit()
            self._catalog_thread.wait()

    def _schedule_catalog_worker(
        self,
        game_dir: Path,
        *,
        include_entries: bool,
        warm_materials: tuple[str, ...],
        existing_catalog: MaterialCatalog | None = None,
        existing_thumb_cache: MaterialThumbnailCache | None = None,
    ) -> None:
        if self._closing:
            return
        if self._catalog_thread is not None:
            if self._requested_game_dir == game_dir and not include_entries:
                merged = list(self._pending_warm_materials)
                for m in warm_materials:
                    if m not in merged:
                        merged.append(m)
                self._pending_warm_materials = tuple(merged)
                return
            self._cancel_catalog_worker()
            self._requested_game_dir = game_dir
            self._pending_warm_materials = warm_materials
            return
        self._catalog_job_id += 1
        self._requested_game_dir = game_dir
        req = MaterialCatalogLoadRequest(
            job_id=self._catalog_job_id,
            game_dir=game_dir,
            cache_root=self._thumbnail_cache_root,
            warm_materials=warm_materials,
            include_entries=include_entries,
            existing_catalog=existing_catalog,
            existing_thumb_cache=existing_thumb_cache,
            cancel_event=Event(),
        )
        worker = MaterialCatalogWorker(req)
        thread = QThread(self)
        worker.moveToThread(thread)
        worker.completed.connect(self._on_catalog_worker_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        thread.finished.connect(self._on_catalog_worker_finished, Qt.ConnectionType.QueuedConnection)
        thread.started.connect(worker.run)
        self._catalog_worker = worker
        self._catalog_thread = thread
        thread.start()

    @Slot(object)
    def _on_catalog_worker_completed(self, result: MaterialCatalogLoadResult) -> None:
        if self._closing or result.request.job_id != self._catalog_job_id:
            return
        cur_gd = self._current_game_dir()
        if cur_gd != result.request.game_dir:
            return
        self._catalog_game_dir = result.request.game_dir
        self._catalog = result.catalog
        self._thumb_cache = result.thumb_cache
        if result.request.include_entries:
            self._entries_cache = result.entries
        for mat in result.request.warm_materials:
            self._attempted_thumbs.add(mat)
        self.refresh()

    @Slot()
    def _on_catalog_worker_finished(self) -> None:
        thread = self._catalog_thread
        self._catalog_worker = None
        self._catalog_thread = None
        if thread is not None and isinstance(thread, QThread):
            thread.deleteLater()
        if self._closing:
            return
        cur_gd = self._current_game_dir()
        if cur_gd is None:
            return
        if self._catalog_game_dir != cur_gd:
            pending = self._pending_warm_materials
            self._pending_warm_materials = ()
            self._schedule_catalog_worker(cur_gd, include_entries=True, warm_materials=pending)
        elif self._pending_warm_materials and self._thumb_cache is not None:
            pending = self._pending_warm_materials
            self._pending_warm_materials = ()
            self._schedule_catalog_worker(
                cur_gd,
                include_entries=False,
                warm_materials=pending,
                existing_catalog=self._catalog,
                existing_thumb_cache=self._thumb_cache,
            )

    def _ensure_catalog(
        self,
        *,
        warm_materials: tuple[str, ...] = (),
    ) -> tuple[MaterialCatalog | None, MaterialThumbnailCache | None]:
        game_dir = self._current_game_dir()
        if game_dir is None:
            if self._catalog_thread is not None:
                self._cancel_catalog_worker()
            self._catalog_game_dir = None
            self._requested_game_dir = None
            self._catalog = None
            self._thumb_cache = None
            self._entries_cache = None
            self._attempted_thumbs.clear()
            return None, None
        if game_dir != self._catalog_game_dir:
            self._catalog = None
            self._thumb_cache = None
            self._entries_cache = None
            self._attempted_thumbs.clear()
            if self._catalog_thread is None or self._requested_game_dir != game_dir:
                self._schedule_catalog_worker(game_dir, include_entries=True, warm_materials=warm_materials)
            return None, None
        if self._thumb_cache is not None and warm_materials:
            missing = tuple(
                m
                for m in dict.fromkeys(warm_materials)
                if m not in self._attempted_thumbs and not self._thumb_cache.thumbnail_path(m).is_file()
            )
            if missing:
                self._schedule_catalog_worker(
                    game_dir,
                    include_entries=False,
                    warm_materials=missing,
                    existing_catalog=self._catalog,
                    existing_thumb_cache=self._thumb_cache,
                )
        return self._catalog, self._thumb_cache

    def refresh_catalog(self) -> None:
        self._cancel_catalog_worker()
        self._catalog_game_dir = None
        self._requested_game_dir = None
        self._catalog = None
        self._thumb_cache = None
        self._entries_cache = None
        self._attempted_thumbs.clear()
        self.refresh()

    def catalog_and_cache(self) -> tuple[MaterialCatalog | None, MaterialThumbnailCache | None]:
        return self._ensure_catalog()

    def usable_entries(self) -> tuple[MaterialCatalogEntry, ...]:
        self._ensure_catalog()
        return self._entries_cache or ()

    # ------------------------------------------------------------------ expert mode & refresh
    def set_expert_mode(self, expert: bool) -> None:
        self._expert_mode = bool(expert)
        self.advanced_drawer.set_expanded(self._expert_mode, persist=False)
        self.refresh()

    def _on_controller_changed(self, _state, _analysis) -> None:
        self.refresh()

    def _reload_presets(self, select_key: str | None = None) -> None:
        try:
            self._presets = all_texture_presets(self._presets_path)
        except SerializationError as error:
            self._presets = all_texture_presets(None)
            self.message.emit(f"Custom presets could not be loaded: {error}")
        self._syncing = True
        try:
            self.preset_combo.clear()
            for preset in self._presets:
                suffix = "" if preset.builtin else "  [Custom]"
                self.preset_combo.addItem(f"{preset.title}{suffix}", preset.key)
            if select_key is not None:
                idx = self.preset_combo.findData(select_key)
                if idx >= 0:
                    self.preset_combo.setCurrentIndex(idx)
        finally:
            self._syncing = False
        self._preset_count_label.setText(f"{len(self._presets)} presets")
        self._on_preset_selection_changed()

    def _current_preset(self) -> TexturePreset | None:
        key = self.preset_combo.currentData()
        return next((p for p in self._presets if p.key == key), None)

    def _on_preset_selection_changed(self) -> None:
        preset = self._current_preset()
        if preset is None:
            self.preset_hint.setText("")
            self.delete_preset_button.setEnabled(False)
            return
        self.preset_hint.setText(preset.description)
        self.delete_preset_button.setEnabled(not preset.builtin)

    def _update_look_labels(self) -> None:
        slope_deg = self.slope_threshold_slider.value()
        slope_word = "Gentle" if slope_deg <= 15 else ("Normal" if slope_deg <= 28 else "Steep")
        self.slope_threshold_value.setText(f"{slope_deg}°")
        self.slope_threshold_slider.set_display_text(slope_word, f"{slope_deg}°")

        alt_pct = self.altitude_blend_slider.value()
        alt_word = "Off" if alt_pct == 0 else ("Subtle" if alt_pct <= 35 else ("Medium" if alt_pct <= 70 else "Strong"))
        self.altitude_blend_value.setText(f"{alt_pct}%")
        self.altitude_blend_slider.set_display_text(alt_word, f"{alt_pct}%")

        noise_val = self.ground_noise_slider.value()
        if noise_val < 0:
            self.ground_noise_value.setText("Auto")
            self.ground_noise_slider.set_display_text("Auto", "Preset")
        else:
            noise_word = "Off" if noise_val == 0 else ("Light" if noise_val <= 35 else ("Medium" if noise_val <= 70 else "Rich"))
            self.ground_noise_value.setText(f"{noise_val}%")
            self.ground_noise_slider.set_display_text(noise_word, f"{noise_val}%")

        wear_pct = self.route_wear_slider.value()
        wear_word = "Off" if wear_pct == 0 else ("Subtle" if wear_pct < 75 else ("Normal" if wear_pct <= 125 else "Heavy"))
        self.route_wear_value.setText(f"{wear_pct}%")
        self.route_wear_slider.set_display_text(wear_word, f"{wear_pct}%")

    def _update_seam_check_summary(self, main_mat: str, path_mat: str, catalog: MaterialCatalog | None) -> None:
        if main_mat == path_mat:
            self.seam_check_label.setText("Seam check: ✔ Main & path share the exact same material.")
            return
        if catalog is None:
            self.seam_check_label.setText("Seam check: Set Empires game folder to compare VMT base textures.")
            return

        def _base1(mat: str) -> str | None:
            raw = catalog.read_file(f"materials/{mat}.vmt")
            text = raw.decode("latin-1", errors="replace") if raw is not None else custom_terrain_vmt_text(mat)
            if not text:
                return None
            return vmt_parameters(text).get("$basetexture")

        b1_main = _base1(main_mat)
        b1_path = _base1(path_mat)
        if b1_main and b1_path and b1_main.lower() == b1_path.lower():
            self.seam_check_label.setText(
                f"Seam check: ✔ Main & path share $basetexture ({b1_main}) — tile boundaries stay seamless."
            )
        else:
            self.seam_check_label.setText(
                f"Seam check: ⚠ Main ({b1_main or '?'}) and path ({b1_path or '?'}) use different base textures "
                "— visible tile seams possible on flat path borders."
            )

    def refresh(self) -> None:
        state = self.controller.state
        textures = state.textures
        implicit_preset = implicit_biome_preset(state.terrain_settings.style, textures)
        has_overrides = textures is not None and textures.has_surface_overrides()
        slots = textures.slots if has_overrides else TextureSlots()
        look = (
            textures.look
            if has_overrides
            else (implicit_preset.look if implicit_preset is not None else TextureBlendLook())
        )
        effective_slot_mats: list[str] = []
        for key in self.slot_rows:
            override_val = getattr(slots, key)
            eff = override_val if override_val is not None else _DEFAULT_SLOT_MATERIALS[key]
            if key == "skybox_3d_material" and override_val is None and slots.main_material is not None:
                eff = slots.main_material
            effective_slot_mats.append(eff)
        catalog, thumb_cache = self._ensure_catalog(warm_materials=tuple(effective_slot_mats))

        self._syncing = True
        try:
            if textures is not None and textures.preset_key:
                idx = self.preset_combo.findData(textures.preset_key)
                if idx >= 0:
                    self.preset_combo.setCurrentIndex(idx)

            self.slope_threshold_slider.setValue(round(float(look.slope_threshold_degrees)))
            self.altitude_blend_slider.setValue(round(float(look.altitude_blend_strength) * 100.0))
            self.ground_noise_slider.setValue(
                -1 if look.ground_noise_strength is None else round(float(look.ground_noise_strength) * 100.0)
            )
            self.route_wear_slider.setValue(round(float(look.route_base_wear) * 100.0))
            self._update_look_labels()

            for key, row in self.slot_rows.items():
                override_val = getattr(slots, key)
                effective = override_val if override_val is not None else _DEFAULT_SLOT_MATERIALS[key]
                if key == "skybox_3d_material" and override_val is None and slots.main_material is not None:
                    effective = slots.main_material
                row.set_material(override_val, effective, thumb_cache)

            self.auto_seamless_check.setChecked(slots.auto_seamless)
            self.seamless_repeat_spin.setValue(
                0.0 if slots.seamless_repeat_hu is None else float(slots.seamless_repeat_hu)
            )
            eff_repeat = DEFAULT_SEAMLESS_REPEAT_HU if slots.seamless_repeat_hu is None else float(slots.seamless_repeat_hu)
            self.seamless_scale_label.setText(f"$seamless_scale = {1.0 / eff_repeat:.7f}")
            has_surface_resettable = textures is not None and (
                not textures.slots.is_default()
                or textures.preset_key is not None
                or abs(float(textures.look.slope_threshold_degrees) - DEFAULT_SLOPE_THRESHOLD_DEG) >= 1e-6
                or abs(float(textures.look.altitude_blend_strength)) >= 1e-6
                or textures.look.ground_noise_strength is not None
                or abs(float(textures.look.route_base_wear) - 1.0) >= 1e-6
            )
            self.reset_all_button.setEnabled(has_surface_resettable)
            if self._expert_mode:
                eff_main = slots.main_material or _DEFAULT_SLOT_MATERIALS["main_material"]
                eff_path = slots.path_material or _DEFAULT_SLOT_MATERIALS["path_material"]
                self._update_seam_check_summary(eff_main, eff_path, catalog)
        finally:
            self._syncing = False
        self._on_preset_selection_changed()

    # ------------------------------------------------------------------ mutations (via controller)
    def _commit_textures(
        self,
        *,
        slots: TextureSlots | None = None,
        look: TextureBlendLook | None = None,
        atmosphere: object = None,
        keep_atmosphere: bool = False,
        preset_key: str | None = None,
        clear_custom_skybox: bool = False,
    ) -> None:
        current = self.controller.state.textures
        implicit = implicit_biome_preset(self.controller.state.terrain_settings.style, current)
        has_overrides = current is not None and current.has_surface_overrides()
        eff_slots = (
            slots
            if slots is not None
            else (
                current.slots
                if has_overrides
                else (implicit.slots if implicit is not None else TextureSlots())
            )
        )
        eff_look = (
            look
            if look is not None
            else (
                current.look
                if has_overrides
                else (implicit.look if implicit is not None else TextureBlendLook())
            )
        )
        if keep_atmosphere or atmosphere is _KEEP_ATMOSPHERE:
            eff_atmos = (
                current.atmosphere
                if has_overrides
                else (implicit.atmosphere if implicit is not None else None)
            )
        else:
            eff_atmos = atmosphere
        next_textures = TextureSettings(
            slots=eff_slots,
            look=eff_look,
            atmosphere=eff_atmos,
            preset_key=preset_key,
            paint_strokes=current.paint_strokes if current is not None else (),
        )
        try:
            self.controller.set_textures(
                None if next_textures.is_empty() else next_textures,
                clear_custom_skybox=clear_custom_skybox,
            )
        except CoreError as error:
            QMessageBox.warning(self, "Invalid texture setting", str(error))

    def _on_look_slider_moved(self, _value: int) -> None:
        self._update_look_labels()
        if not self._syncing and not any(
            s.isSliderDown()
            for s in (
                self.slope_threshold_slider,
                self.altitude_blend_slider,
                self.ground_noise_slider,
                self.route_wear_slider,
            )
        ):
            self._commit_look_sliders()

    def _commit_look_sliders(self) -> None:
        if self._syncing:
            return
        current = self.controller.state.textures
        implicit = implicit_biome_preset(self.controller.state.terrain_settings.style, current)
        has_overrides = current is not None and current.has_surface_overrides()
        cur_look = (
            current.look
            if has_overrides
            else (implicit.look if implicit is not None else TextureBlendLook())
        )
        noise_raw = self.ground_noise_slider.value()
        new_look = replace(
            cur_look,
            slope_threshold_degrees=float(self.slope_threshold_slider.value()),
            altitude_blend_strength=float(self.altitude_blend_slider.value()) / 100.0,
            ground_noise_strength=None if noise_raw < 0 else float(noise_raw) / 100.0,
            route_base_wear=float(self.route_wear_slider.value()) / 100.0,
        )
        if new_look == cur_look and has_overrides:
            return
        base_slots = implicit.slots if implicit is not None else None
        self._commit_textures(slots=base_slots, look=new_look, atmosphere=_KEEP_ATMOSPHERE, preset_key=None)

    def _apply_selected_preset(self) -> None:
        preset = self._current_preset()
        if preset is None:
            return
        current = self.controller.state.textures
        implicit = implicit_biome_preset(self.controller.state.terrain_settings.style, current)
        has_overrides = current is not None and current.has_surface_overrides()
        cur_look = (
            current.look
            if has_overrides
            else (implicit.look if implicit is not None else TextureBlendLook())
        )
        style = self.controller.state.terrain_settings.style
        effective_preset = preset
        if preset.key == "alpine_snow" and style.value == "MOUNTAIN_FORTRESS":
            from core.texture_settings import archetype_default_texture_preset

            mf_preset = archetype_default_texture_preset(style)
            if mf_preset is not None:
                effective_preset = mf_preset
        surface_look = replace(
            cur_look,
            slope_threshold_degrees=effective_preset.look.slope_threshold_degrees,
            altitude_blend_strength=effective_preset.look.altitude_blend_strength,
            ground_noise_strength=effective_preset.look.ground_noise_strength,
            route_base_wear=effective_preset.look.route_base_wear,
            concavity_snow_strength=effective_preset.look.concavity_snow_strength,
            wind_lee_snow_strength=effective_preset.look.wind_lee_snow_strength,
        )
        self._commit_textures(
            slots=preset.slots,
            look=surface_look,
            atmosphere=_KEEP_ATMOSPHERE,
            preset_key=preset.key,
            clear_custom_skybox=False,
        )
        self.message.emit(f"Applied texture preset: {preset.title} (Ctrl+Z to undo).")

    def apply_preset_by_key(self, key: str) -> bool:
        idx = self.preset_combo.findData(key)
        if idx < 0:
            return False
        self.preset_combo.setCurrentIndex(idx)
        self._apply_selected_preset()
        return True

    def _save_custom_preset(self) -> None:
        title, ok = QInputDialog.getText(self, "Save custom texture preset", "Preset name:")
        if not ok or not title.strip():
            return
        current = self.controller.state.textures
        slots = current.slots if current is not None else TextureSlots()
        look = current.look if current is not None else TextureBlendLook()
        try:
            saved = save_custom_preset(
                title.strip(),
                slots,
                look=look,
                atmosphere=None,
                path=self._presets_path,
            )
        except (CoreError, SerializationError) as error:
            QMessageBox.warning(self, "Could not save preset", str(error))
            return
        self._reload_presets(select_key=saved.key)
        self._commit_textures(slots=slots, look=look, atmosphere=_KEEP_ATMOSPHERE, preset_key=saved.key)
        self.message.emit(f"Saved custom texture preset '{saved.title}'.")

    def _delete_selected_preset(self) -> None:
        preset = self._current_preset()
        if preset is None or preset.builtin:
            return
        if delete_custom_preset(preset.key, path=self._presets_path):
            self._reload_presets()
            self.message.emit(f"Deleted custom preset '{preset.title}'.")

    def _pick_slot_material(self, slot_key: str) -> None:
        game_dir = self._current_game_dir()
        catalog, thumb_cache = self._ensure_catalog()
        entries = self._entries_cache if self._catalog_game_dir == game_dir else None
        current = self.controller.state.textures
        implicit = implicit_biome_preset(self.controller.state.terrain_settings.style, current)
        current_slots = (
            current.slots
            if current is not None and current.has_surface_overrides()
            else (implicit.slots if implicit is not None else TextureSlots())
        )
        current_val = getattr(current_slots, slot_key)
        prefer_blends = slot_key in ("main_material", "path_material", "skybox_3d_material")
        dialog = MaterialPickerDialog(
            current_material=current_val,
            catalog=catalog,
            thumbnail_cache=thumb_cache,
            entries=entries,
            game_dir=game_dir,
            thumbnail_cache_root=self._thumbnail_cache_root,
            prefer_blends=prefer_blends,
            title=f"Pick material — {slot_key.replace('_', ' ')}",
            parent=self,
        )
        if dialog.exec() != MaterialPickerDialog.DialogCode.Accepted:
            return
        chosen = dialog.selected_material
        if chosen == current_val:
            return
        self._commit_textures(
            slots=replace(current_slots, **{slot_key: chosen}),
            atmosphere=_KEEP_ATMOSPHERE,
            preset_key=None,
        )
        self.message.emit(f"Updated {slot_key} → {chosen or 'Auto'}.")

    def _reset_slot_material(self, slot_key: str) -> None:
        current_slots = self.controller.state.textures.slots if self.controller.state.textures is not None else TextureSlots()
        if getattr(current_slots, slot_key) is None:
            return
        self._commit_textures(
            slots=replace(current_slots, **{slot_key: None}),
            atmosphere=_KEEP_ATMOSPHERE,
            preset_key=None,
        )
        self.message.emit(f"Reset {slot_key} to profile default.")

    def _on_seamless_changed(self) -> None:
        if self._syncing:
            return
        current = self.controller.state.textures
        implicit = implicit_biome_preset(self.controller.state.terrain_settings.style, current)
        current_slots = (
            current.slots
            if current is not None and current.has_surface_overrides()
            else (implicit.slots if implicit is not None else TextureSlots())
        )
        auto_seamless = self.auto_seamless_check.isChecked()
        raw_repeat = float(self.seamless_repeat_spin.value())
        repeat_hu = None if raw_repeat < SEAMLESS_REPEAT_HU_RANGE[0] else raw_repeat
        if current_slots.auto_seamless == auto_seamless and current_slots.seamless_repeat_hu == repeat_hu:
            return
        self._commit_textures(
            slots=replace(current_slots, auto_seamless=auto_seamless, seamless_repeat_hu=repeat_hu),
            atmosphere=_KEEP_ATMOSPHERE,
            preset_key=None,
        )

    def _reset_all(self) -> None:
        current = self.controller.state.textures
        if current is None:
            return
        kept_look = TextureBlendLook(
            track_overlay_mode=current.look.track_overlay_mode,
            track_width_scale=current.look.track_width_scale,
        )
        next_tex = TextureSettings(
            slots=TextureSlots(),
            look=kept_look,
            atmosphere=current.atmosphere,
            preset_key=None,
            paint_strokes=current.paint_strokes,
        )
        self.controller.set_textures(None if next_tex.is_empty() else next_tex)
        self.message.emit(
            "Reset material slots & auto-blend rules to defaults (paint strokes, road tracks & sky kept; Ctrl+Z to undo)."
        )


_KEEP_ATMOSPHERE = object()


__all__ = ["TexturesPanel"]
