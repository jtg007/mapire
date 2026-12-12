"""VMF-mode contextual strip and mode-switching helpers for MapToolOptionsBar (Etappe 2).

Provides full bottom-bar tool-options parity in VMF/BSP overlay mode without
expanding ``ui/tool_options_bar.py``:
- ``Props (O)``: catalog category/entry selector, ``Pick 3D…``, Single / Spray / Foliage
  mode toggle, Spray radius/count sliders, and inline ``Yaw`` / ``Z`` ``ScrubSlider``s.
- ``Structures (U)``: mode switcher (``Structure`` | ``func_instance`` | ``Blender .mprefab``)
  with inline kind, ``L``/``W``/``H``/``Yaw`` or sub-VMF path without modal dialog walls.
- ``Routes (M/S)``: road material combo, width slider, ``Decal`` & ``Blend Alpha`` toggles.
- ``Select (V)``: live-preview inline ``Yaw`` & ``Z`` ``ScrubSlider``s for the selected
  VMF entity (1 atomic Undo commit on release).

Strictly free of ``source.*`` and ``tools.*`` imports (< 1,000 lines).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSizePolicy,
    QToolButton,
    QWidget,
)

from core import Faction, MapZoneKind, SculptKind, TexturePaintMode
from core.scene import (
    DEFAULT_OVERLAY_ROUTE_MATERIALS,
    VMF_STRUCTURE_DEFAULTS,
    VMF_STRUCTURE_KINDS,
    PlaceableCatalogEntry,
    has_displacement_alpha_deltas,
)

from .inspector_ui import ScrubSlider
from .tools import EditorTool

if TYPE_CHECKING:
    from .tool_options_bar import MapToolOptionsBar


def _make_scrub(
    parent: QWidget,
    *,
    minimum: int,
    maximum: int,
    value: int,
    width: int,
    tooltip: str,
    default_value: int | None = None,
) -> ScrubSlider:
    sl = ScrubSlider(parent)
    sl.setRange(minimum, maximum)
    sl.setValue(value)
    sl.setFixedWidth(width)
    sl.setToolTip(tooltip)
    if default_value is not None:
        sl.set_default_value(default_value)
    return sl


def _make_seg_buttons(
    parent: QWidget,
    items: Sequence[tuple[str, str, str]],
    default_key: str,
) -> tuple[QFrame, dict[str, QToolButton]]:
    frame = QFrame(parent)
    frame.setObjectName("toolOptionSegGroup")
    frame.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    lay = QHBoxLayout(frame)
    lay.setContentsMargins(2, 2, 2, 2)
    lay.setSpacing(2)
    grp = QButtonGroup(frame)
    grp.setExclusive(True)
    buttons: dict[str, QToolButton] = {}
    for key, text, tip in items:
        btn = QToolButton(frame)
        btn.setObjectName("toolOptionSegment")
        btn.setText(text)
        btn.setToolTip(tip)
        btn.setCheckable(True)
        btn.setFixedHeight(22)
        btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        if key == default_key:
            btn.setChecked(True)
        grp.addButton(btn)
        lay.addWidget(btn)
        buttons[key] = btn
    return frame, buttons


class VmfBaseOptionsWidget(QWidget):
    """Compact VMF-overlay Base bar showing live faction CV / Barracks / Spawn inventory."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._faction: Faction = Faction.BE
        self._backend: Any | None = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.faction_label = QLabel("BE Base:", self)
        self.faction_label.setObjectName("hintLabel")
        self.faction_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.inventory_label = QLabel("0 CV · 0 Rax", self)
        self.inventory_label.setObjectName("hintLabel")
        self.inventory_label.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        layout.addWidget(self.faction_label, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addWidget(self.inventory_label, 0, Qt.AlignmentFlag.AlignVCenter)
        self._sync_ui()

    def set_context(self, *, faction: Faction | None = None, backend: Any | None = None) -> None:
        if faction is not None:
            self._faction = faction
        self._backend = backend
        self._sync_ui()

    def refresh_backend(self, backend: Any | None) -> None:
        self._backend = backend
        self._sync_ui()

    def _sync_ui(self) -> None:
        fac_name = "BE" if self._faction is Faction.BE else "NF"
        prefix = "imp" if self._faction is Faction.BE else "nf"
        cv_cls = f"emp_{prefix}_commander"
        rax_cls = f"emp_building_{prefix}_barracks"
        spawn_cls = f"emp_info_player_{prefix}"

        self.faction_label.setText(f"{fac_name} Base:")

        cv_count = 0
        rax_count = 0
        spawn_count = 0
        be = self._backend
        if be is not None and hasattr(be, "objects"):
            for obj in be.objects.active_objects():
                cl = str(getattr(obj, "classname", "")).strip().lower()
                if cl == cv_cls:
                    cv_count += 1
                elif cl == rax_cls:
                    rax_count += 1
                elif cl == spawn_cls:
                    spawn_count += 1

        summary = f"{cv_count} CV · {rax_count} Rax"
        if rax_count == 0 and spawn_count > 0:
            summary += f" · {spawn_count} Spawns"
        self.inventory_label.setText(summary)

        has_spawn_source = rax_count > 0 or spawn_count > 0
        if cv_count > 0 and has_spawn_source:
            self.inventory_label.setStyleSheet("color: #5ec285; font-weight: 600;")
            self.inventory_label.setToolTip(
                f"{fac_name} has {cv_count} Command Vehicle(s) and {rax_count} Barracks in this VMF."
            )
        else:
            missing = []
            if cv_count == 0:
                missing.append(f"{fac_name} Command Vehicle ({cv_cls})")
            if not has_spawn_source:
                missing.append(f"{fac_name} Barracks ({rax_cls})")
            self.inventory_label.setStyleSheet("color: #d9a24c; font-weight: 600;")
            self.inventory_label.setToolTip(
                "Missing " + " and ".join(missing) + " — Empires may end the match immediately without them."
            )


class VmfToolOptionsStrip(QWidget):
    """Dedicated VMF-mode tool-options strip host inside ``MapToolOptionsBar``."""

    catalog_entry_selected = Signal(object)  # PlaceableCatalogEntry
    browse_3d_prop_requested = Signal()
    draw_foliage_zone_requested = Signal()
    browse_instance_vmf_requested = Signal()
    open_mprefab_library_requested = Signal()
    open_structures_dialog_requested = Signal()
    vmf_selected_transform_changed = Signal(str, object, object, bool)  # (object_id, origin, angles, record_history)
    gizmo_mode_changed = Signal(str)  # "universal" | "move" | "rotate"
    normal_snap_toggled = Signal(bool)
    options_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._catalog: tuple[PlaceableCatalogEntry, ...] = ()
        self._syncing: bool = False
        self._prop_mode: str = "single"
        self._structure_mode: str = "structure"
        self._gizmo_mode: str = "universal"
        self._bound_object_id: str | None = None
        self._bound_origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._bound_angles: tuple[float, float, float] = (0.0, 0.0, 0.0)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        self._build_props_section(root)
        self._build_structure_section(root)
        self._build_route_section(root)
        self._build_select_transform_section(root)
        self.setVisible(False)

    # ------------------------------------------------------------------ Builders

    def _build_props_section(self, root: QHBoxLayout) -> None:
        self.props_container = QWidget(self)
        lay = QHBoxLayout(self.props_container)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        seg, self.prop_mode_buttons = _make_seg_buttons(
            self.props_container,
            (
                ("single", "Single", "Place one VMF prop/entity per click."),
                ("spray", "Spray", "Scatter a deterministic ground-snapped prop cluster in 1 Undo step."),
                ("foliage", "Foliage", "Draw a procedural foliage polygon directly on the VMF surface."),
            ),
            "single",
        )
        for key, btn in self.prop_mode_buttons.items():
            btn.clicked.connect(lambda _c=False, k=key: self.set_prop_mode(k))

        self.prop_category_combo = QComboBox(self.props_container)
        self.prop_category_combo.setFixedHeight(26)
        self.prop_category_combo.setMinimumWidth(92)
        self.prop_category_combo.setToolTip("VMF placeable asset category.")
        self.prop_category_combo.currentTextChanged.connect(self._on_prop_category_changed)

        self.prop_entry_combo = QComboBox(self.props_container)
        self.prop_entry_combo.setFixedHeight(26)
        self.prop_entry_combo.setMinimumWidth(148)
        self.prop_entry_combo.setToolTip("Active VMF catalog prop or entity to place.")
        self.prop_entry_combo.currentIndexChanged.connect(self._on_prop_entry_changed)

        self.browse_3d_prop_button = QToolButton(self.props_container)
        self.browse_3d_prop_button.setObjectName("toolOptionChip")
        self.browse_3d_prop_button.setText("Pick 3D…")
        self.browse_3d_prop_button.setToolTip("Browse all Empires StudioMDL prop models in 3D.")
        self.browse_3d_prop_button.setFixedHeight(26)
        self.browse_3d_prop_button.clicked.connect(self.browse_3d_prop_requested)

        self.blender_prefabs_button = QToolButton(self.props_container)
        self.blender_prefabs_button.setObjectName("toolOptionChip")
        self.blender_prefabs_button.setText("Blender Prefabs…")
        self.blender_prefabs_button.setToolTip(
            "Open Blender Prefabs (.mprefab) library to import, hot-reload, and place custom assets."
        )
        self.blender_prefabs_button.setFixedHeight(26)
        self.blender_prefabs_button.clicked.connect(self.open_mprefab_library_requested)

        self.prop_yaw_slider = _make_scrub(
            self.props_container, minimum=0, maximum=23, value=0, width=84,
            tooltip="Placement Yaw in 15° steps (0°–345°).", default_value=0,
        )
        self.prop_yaw_slider.set_display_text("Yaw", "0°")
        self.prop_yaw_slider.valueChanged.connect(self._on_prop_yaw_or_z_changed)

        self.prop_z_slider = _make_scrub(
            self.props_container, minimum=-64, maximum=128, value=0, width=84,
            tooltip="Vertical ground offset in 4 HU steps (-256..+512 HU).", default_value=0,
        )
        self.prop_z_slider.set_display_text("Z", "+0")
        self.prop_z_slider.valueChanged.connect(self._on_prop_yaw_or_z_changed)

        self.spray_radius_slider = _make_scrub(
            self.props_container, minimum=2, maximum=16, value=5, width=92,
            tooltip="Prop-Spray cluster radius in 64 HU steps (128–1024 HU).", default_value=5,
        )
        self.spray_radius_slider.set_display_text("Radius", "320")
        self.spray_radius_slider.valueChanged.connect(self._on_spray_params_changed)

        self.spray_count_slider = _make_scrub(
            self.props_container, minimum=3, maximum=16, value=6, width=82,
            tooltip="Number of props scattered per Spray click (1 Undo step).", default_value=6,
        )
        self.spray_count_slider.set_display_text("Count", "6")
        self.spray_count_slider.valueChanged.connect(self._on_spray_params_changed)

        self.draw_foliage_button = QToolButton(self.props_container)
        self.draw_foliage_button.setObjectName("toolOptionChip")
        self.draw_foliage_button.setText("Draw Foliage Polygon")
        self.draw_foliage_button.setToolTip("Draw a non-destructive VMF procedural foliage zone in 2D.")
        self.draw_foliage_button.setFixedHeight(26)
        self.draw_foliage_button.clicked.connect(self.draw_foliage_zone_requested)

        for w in (
            seg,
            self.prop_category_combo,
            self.prop_entry_combo,
            self.browse_3d_prop_button,
            self.blender_prefabs_button,
            self.prop_yaw_slider,
            self.prop_z_slider,
            self.spray_radius_slider,
            self.spray_count_slider,
            self.draw_foliage_button,
        ):
            lay.addWidget(w, 0, Qt.AlignmentFlag.AlignVCenter)
        self.props_container.setVisible(False)
        root.addWidget(self.props_container, 0, Qt.AlignmentFlag.AlignVCenter)
        self._sync_prop_subcontrols()

    def _build_structure_section(self, root: QHBoxLayout) -> None:
        self.structure_container = QWidget(self)
        lay = QHBoxLayout(self.structure_container)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        seg, self.structure_mode_buttons = _make_seg_buttons(
            self.structure_container,
            (
                ("structure", "Structure", "Place native func_detail VMF brush structures directly on click."),
                ("instance", "func_instance", "Place a sub-VMF func_instance directly on click."),
                ("mprefab", "Blender .mprefab", "Open or manage Blender .mprefab modular assets."),
            ),
            "structure",
        )
        for key, btn in self.structure_mode_buttons.items():
            btn.clicked.connect(lambda _c=False, k=key: self.set_structure_mode(k))

        self.structure_kind_combo = QComboBox(self.structure_container)
        self.structure_kind_combo.setFixedHeight(26)
        self.structure_kind_combo.setMinimumWidth(118)
        for kind in VMF_STRUCTURE_KINDS:
            self.structure_kind_combo.addItem(kind.replace("_", " ").title(), kind)
        self.structure_kind_combo.currentIndexChanged.connect(self._on_structure_kind_changed)

        self.structure_length_slider = _make_scrub(
            self.structure_container, minimum=2, maximum=32, value=6, width=76,
            tooltip="Structure length in 64 HU steps.", default_value=6,
        )
        self.structure_width_slider = _make_scrub(
            self.structure_container, minimum=1, maximum=16, value=5, width=74,
            tooltip="Structure width in 64 HU steps.", default_value=5,
        )
        self.structure_height_slider = _make_scrub(
            self.structure_container, minimum=2, maximum=20, value=6, width=74,
            tooltip="Structure height in 32 HU steps.", default_value=6,
        )
        self.structure_yaw_slider = _make_scrub(
            self.structure_container, minimum=0, maximum=23, value=0, width=80,
            tooltip="Structure / func_instance placement Yaw in 15° steps.", default_value=0,
        )
        for sl in (
            self.structure_length_slider,
            self.structure_width_slider,
            self.structure_height_slider,
            self.structure_yaw_slider,
        ):
            sl.valueChanged.connect(self._on_structure_dims_or_yaw_changed)

        self.instance_file_edit = QLineEdit("instances/prefab.vmf", self.structure_container)
        self.instance_file_edit.setFixedHeight(26)
        self.instance_file_edit.setFixedWidth(164)
        self.instance_file_edit.setPlaceholderText("instances/prefab.vmf")
        self.instance_file_edit.setToolTip("Relative sub-VMF path for func_instance placement.")

        self.instance_browse_button = QToolButton(self.structure_container)
        self.instance_browse_button.setObjectName("toolOptionChip")
        self.instance_browse_button.setText("Browse…")
        self.instance_browse_button.setFixedHeight(26)
        self.instance_browse_button.clicked.connect(self.browse_instance_vmf_requested)

        self.mprefab_library_button = QToolButton(self.structure_container)
        self.mprefab_library_button.setObjectName("toolOptionChip")
        self.mprefab_library_button.setText("Blender .mprefab Library…")
        self.mprefab_library_button.setFixedHeight(26)
        self.mprefab_library_button.clicked.connect(self.open_mprefab_library_requested)

        self.manage_structures_button = QToolButton(self.structure_container)
        self.manage_structures_button.setObjectName("toolOptionChip")
        self.manage_structures_button.setText("List…")
        self.manage_structures_button.setToolTip("Open Structures & func_instance manager.")
        self.manage_structures_button.setFixedHeight(26)
        self.manage_structures_button.clicked.connect(self.open_structures_dialog_requested)

        for w in (
            seg,
            self.structure_kind_combo,
            self.structure_length_slider,
            self.structure_width_slider,
            self.structure_height_slider,
            self.instance_file_edit,
            self.instance_browse_button,
            self.structure_yaw_slider,
            self.mprefab_library_button,
            self.manage_structures_button,
        ):
            lay.addWidget(w, 0, Qt.AlignmentFlag.AlignVCenter)
        self.structure_container.setVisible(False)
        root.addWidget(self.structure_container, 0, Qt.AlignmentFlag.AlignVCenter)
        self._apply_defaults_for_structure_kind(self.structure_kind)
        self._sync_structure_subcontrols()

    def _build_route_section(self, root: QHBoxLayout) -> None:
        self.route_container = QWidget(self)
        lay = QHBoxLayout(self.route_container)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        self.route_material_combo = QComboBox(self.route_container)
        self.route_material_combo.setFixedHeight(26)
        self.route_material_combo.setMinimumWidth(168)
        self.route_material_combo.setToolTip("Overlay road material applied when finishing a VMF route.")
        for mat in DEFAULT_OVERLAY_ROUTE_MATERIALS:
            short = mat.rsplit("/", 1)[-1]
            self.route_material_combo.addItem(short, mat)

        self.route_width_slider = _make_scrub(
            self.route_container, minimum=4, maximum=32, value=10, width=96,
            tooltip="VMF overlay road width in 32 HU steps (128–1024 HU).", default_value=10,
        )
        self.route_width_slider.set_display_text("Width", "320")
        self.route_width_slider.valueChanged.connect(self._on_route_width_changed)

        self.route_decal_button = QToolButton(self.route_container)
        self.route_decal_button.setObjectName("toolOptionChip")
        self.route_decal_button.setText("Decal")
        self.route_decal_button.setToolTip("Emit info_overlay road decals along the drawn VMF route.")
        self.route_decal_button.setCheckable(True)
        self.route_decal_button.setChecked(True)
        self.route_decal_button.setFixedHeight(26)

        self.route_alpha_button = QToolButton(self.route_container)
        self.route_alpha_button.setObjectName("toolOptionChip")
        self.route_alpha_button.setText("Blend Alpha")
        self.route_alpha_button.setToolTip("Paint displacement blend alpha underneath the drawn VMF route.")
        self.route_alpha_button.setCheckable(True)
        self.route_alpha_button.setChecked(True)
        self.route_alpha_button.setFixedHeight(26)

        for w in (
            self.route_material_combo,
            self.route_width_slider,
            self.route_decal_button,
            self.route_alpha_button,
        ):
            lay.addWidget(w, 0, Qt.AlignmentFlag.AlignVCenter)
        self.route_container.setVisible(False)
        root.addWidget(self.route_container, 0, Qt.AlignmentFlag.AlignVCenter)

    def _build_select_transform_section(self, root: QHBoxLayout) -> None:
        self.select_transform_container = QWidget(self)
        lay = QHBoxLayout(self.select_transform_container)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        self.sel_yaw_slider = _make_scrub(
            self.select_transform_container, minimum=0, maximum=359, value=0, width=96,
            tooltip="Live Yaw rotation for selected VMF entity (scrub previews; release commits 1 Undo).",
            default_value=0,
        )
        self.sel_yaw_slider.set_display_text("Yaw", "0°")
        self.sel_yaw_slider.valueChanged.connect(self._on_sel_yaw_changed)
        self.sel_yaw_slider.sliderReleased.connect(self._on_sel_transform_released)

        self.sel_z_slider = _make_scrub(
            self.select_transform_container, minimum=-1024, maximum=2048, value=0, width=102,
            tooltip="Live world Z elevation in 4 HU steps (scrub previews; release commits 1 Undo).",
            default_value=0,
        )
        self.sel_z_slider.set_display_text("Z", "0")
        self.sel_z_slider.valueChanged.connect(self._on_sel_z_changed)
        self.sel_z_slider.sliderReleased.connect(self._on_sel_transform_released)

        giz_seg, self.gizmo_mode_buttons = _make_seg_buttons(
            self.select_transform_container,
            (
                ("universal", "All", "3D Transform Gizmo: Move arrows + Plane handles + Rotate rings."),
                ("move", "Move", "3D Transform Gizmo: X/Y/Z Move arrows & plane handles only."),
                ("rotate", "Rot", "3D Transform Gizmo: Pitch/Yaw/Roll rotation rings only."),
            ),
            "universal",
        )
        for key, btn in self.gizmo_mode_buttons.items():
            btn.clicked.connect(lambda _c=False, k=key: self.set_gizmo_mode(k))

        self.normal_snap_button = QToolButton(self.select_transform_container)
        self.normal_snap_button.setObjectName("toolOptionChip")
        self.normal_snap_button.setText("Normal-Snap")
        self.normal_snap_button.setToolTip(
            "Snap moved entities (lamps, decals, pipes) flush to wall, ceiling, and slope normals (or drag the 3D gizmo center hub)."
        )
        self.normal_snap_button.setCheckable(True)
        self.normal_snap_button.setChecked(False)
        self.normal_snap_button.setFixedHeight(26)
        self.normal_snap_button.toggled.connect(self._on_normal_snap_toggled)

        lay.addWidget(giz_seg, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.normal_snap_button, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.sel_yaw_slider, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(self.sel_z_slider, 0, Qt.AlignmentFlag.AlignVCenter)
        self.select_transform_container.setVisible(False)
        root.addWidget(self.select_transform_container, 0, Qt.AlignmentFlag.AlignVCenter)

    @property
    def gizmo_mode(self) -> str:
        return self._gizmo_mode

    def set_gizmo_mode(self, mode: str, *, emit: bool = True) -> None:
        norm = mode if mode in ("universal", "move", "rotate") else "universal"
        self._gizmo_mode = norm
        btn = self.gizmo_mode_buttons.get(norm)
        if btn is not None:
            btn.setChecked(True)
        if emit and not self._syncing:
            self.gizmo_mode_changed.emit(norm)

    def set_normal_snap_enabled(self, enabled: bool, *, emit: bool = True) -> None:
        self.normal_snap_button.blockSignals(True)
        self.normal_snap_button.setChecked(bool(enabled))
        self.normal_snap_button.blockSignals(False)
        if emit and not self._syncing:
            self.normal_snap_toggled.emit(bool(enabled))

    def _on_normal_snap_toggled(self, checked: bool) -> None:
        if not self._syncing:
            self.normal_snap_toggled.emit(bool(checked))

    # ------------------------------------------------------------------ Public Getters & Sync

    @property
    def prop_mode(self) -> str:
        return self._prop_mode

    def set_prop_mode(self, mode: str) -> None:
        norm = mode if mode in ("single", "spray", "foliage") else "single"
        self._prop_mode = norm
        btn = self.prop_mode_buttons.get(norm)
        if btn is not None:
            btn.setChecked(True)
        self._sync_prop_subcontrols()
        if not self._syncing:
            self.options_changed.emit()

    @property
    def prop_yaw_degrees(self) -> float:
        return float((self.prop_yaw_slider.value() * 15) % 360)

    @property
    def prop_z_offset_hu(self) -> float:
        return float(self.prop_z_slider.value() * 4)

    @property
    def spray_radius_hu(self) -> float:
        return float(self.spray_radius_slider.value() * 64)

    @property
    def spray_count(self) -> int:
        return int(self.spray_count_slider.value())

    @property
    def structure_mode(self) -> str:
        return self._structure_mode

    def set_structure_mode(self, mode: str) -> None:
        norm = mode if mode in ("structure", "instance", "mprefab") else "structure"
        self._structure_mode = norm
        btn = self.structure_mode_buttons.get(norm)
        if btn is not None:
            btn.setChecked(True)
        self._sync_structure_subcontrols()
        if not self._syncing:
            self.options_changed.emit()

    @property
    def structure_kind(self) -> str:
        return str(self.structure_kind_combo.currentData() or "bunker")

    @property
    def structure_dims_hu(self) -> tuple[float, float, float]:
        return (
            float(self.structure_length_slider.value() * 64),
            float(self.structure_width_slider.value() * 64),
            float(self.structure_height_slider.value() * 32),
        )

    @property
    def structure_yaw_degrees(self) -> float:
        return float((self.structure_yaw_slider.value() * 15) % 360)

    @property
    def instance_vmf_file(self) -> str:
        return self.instance_file_edit.text().strip() or "instances/prefab.vmf"

    @property
    def route_material(self) -> str:
        return str(self.route_material_combo.currentData() or DEFAULT_OVERLAY_ROUTE_MATERIALS[0])

    @property
    def route_width_hu(self) -> float:
        return float(self.route_width_slider.value() * 32)

    @property
    def route_add_decal(self) -> bool:
        return bool(self.route_decal_button.isChecked())

    @property
    def route_paint_alpha(self) -> bool:
        return bool(self.route_alpha_button.isChecked())

    def set_catalog(self, entries: Sequence[PlaceableCatalogEntry]) -> None:
        self._catalog = tuple(entries)
        self._syncing = True
        try:
            prev_cat = self.prop_category_combo.currentText()
            cats: list[str] = []
            for e in self._catalog:
                if e.category not in cats:
                    cats.append(e.category)
            self.prop_category_combo.clear()
            self.prop_category_combo.addItems(cats)
            if prev_cat and prev_cat in cats:
                self.prop_category_combo.setCurrentText(prev_cat)
            self._repopulate_entries()
        finally:
            self._syncing = False

    def select_catalog_entry(self, entry: PlaceableCatalogEntry | None) -> None:
        if entry is None:
            return
        self._syncing = True
        try:
            if entry.category:
                idx_c = self.prop_category_combo.findText(entry.category)
                if idx_c >= 0:
                    self.prop_category_combo.setCurrentIndex(idx_c)
                    self._repopulate_entries()
            for i in range(self.prop_entry_combo.count()):
                data = self.prop_entry_combo.itemData(i)
                if isinstance(data, PlaceableCatalogEntry) and data.entry_id == entry.entry_id:
                    self.prop_entry_combo.setCurrentIndex(i)
                    return
            self.prop_entry_combo.insertItem(0, entry.label, entry)
            self.prop_entry_combo.setCurrentIndex(0)
        finally:
            self._syncing = False

    def active_catalog_entry(self) -> PlaceableCatalogEntry | None:
        data = self.prop_entry_combo.currentData()
        return data if isinstance(data, PlaceableCatalogEntry) else None

    def bind_selected_entity(self, obj: Any | None) -> bool:
        """Bind a single editable VMF ``SceneObject`` into the inline Yaw/Z scrubbers."""
        if obj is None or getattr(obj, "locked", False) or getattr(obj, "origin_layer", "") == "procedural_zone":
            self._bound_object_id = None
            return False
        self._syncing = True
        try:
            self._bound_object_id = str(obj.object_id)
            ox, oy, oz = float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])
            ap, ay, ar = float(obj.angles[0]), float(obj.angles[1]) % 360.0, float(obj.angles[2])
            self._bound_origin = (ox, oy, oz)
            self._bound_angles = (ap, ay, ar)
            yaw_i = int(round(ay)) % 360
            z_step = max(-1024, min(2048, int(round(oz / 4.0))))
            self.sel_yaw_slider.setValue(yaw_i)
            self.sel_yaw_slider.set_display_text("Yaw", f"{yaw_i}°")
            self.sel_z_slider.setValue(z_step)
            self.sel_z_slider.set_display_text("Z", f"{z_step * 4:g}")
        finally:
            self._syncing = False
        return True

    def sync_from_other(self, other: VmfToolOptionsStrip) -> None:
        """Keep 2D and 3D VMF bottom strips cleanly mirrored."""
        self._syncing = True
        try:
            self._prop_mode = other.prop_mode
            if self._prop_mode in self.prop_mode_buttons:
                self.prop_mode_buttons[self._prop_mode].setChecked(True)
            self.prop_yaw_slider.setValue(other.prop_yaw_slider.value())
            self.prop_z_slider.setValue(other.prop_z_slider.value())
            self.spray_radius_slider.setValue(other.spray_radius_slider.value())
            self.spray_count_slider.setValue(other.spray_count_slider.value())
            self._structure_mode = other.structure_mode
            if self._structure_mode in self.structure_mode_buttons:
                self.structure_mode_buttons[self._structure_mode].setChecked(True)
            self.structure_kind_combo.setCurrentIndex(other.structure_kind_combo.currentIndex())
            self.structure_length_slider.setValue(other.structure_length_slider.value())
            self.structure_width_slider.setValue(other.structure_width_slider.value())
            self.structure_height_slider.setValue(other.structure_height_slider.value())
            self.structure_yaw_slider.setValue(other.structure_yaw_slider.value())
            self.instance_file_edit.setText(other.instance_file_edit.text())
            self.route_material_combo.setCurrentIndex(other.route_material_combo.currentIndex())
            self.route_width_slider.setValue(other.route_width_slider.value())
            self.route_decal_button.setChecked(other.route_decal_button.isChecked())
            self.route_alpha_button.setChecked(other.route_alpha_button.isChecked())
            self._sync_prop_subcontrols()
            self._sync_structure_subcontrols()
            self._sync_structure_slider_labels()
        finally:
            self._syncing = False

    # ------------------------------------------------------------------ Internal Slots

    def _repopulate_entries(self) -> None:
        cat = self.prop_category_combo.currentText()
        self.prop_entry_combo.clear()
        for e in self._catalog:
            if not cat or e.category == cat:
                self.prop_entry_combo.addItem(e.label, e)

    def _on_prop_category_changed(self, _cat: str) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self._repopulate_entries()
        finally:
            self._syncing = False
        entry = self.active_catalog_entry()
        if entry is not None:
            self.catalog_entry_selected.emit(entry)

    def _on_prop_entry_changed(self, _idx: int) -> None:
        if self._syncing:
            return
        entry = self.active_catalog_entry()
        if entry is not None:
            self.catalog_entry_selected.emit(entry)

    def _on_prop_yaw_or_z_changed(self) -> None:
        self.prop_yaw_slider.set_display_text("Yaw", f"{self.prop_yaw_degrees:.0f}°")
        self.prop_z_slider.set_display_text("Z", f"{self.prop_z_offset_hu:+.0f}")
        if not self._syncing:
            self.options_changed.emit()

    def _on_spray_params_changed(self) -> None:
        self.spray_radius_slider.set_display_text("Radius", f"{self.spray_radius_hu:.0f}")
        self.spray_count_slider.set_display_text("Count", f"{self.spray_count}")
        if not self._syncing:
            self.options_changed.emit()

    def _sync_prop_subcontrols(self) -> None:
        is_spray = self._prop_mode == "spray"
        is_foliage = self._prop_mode == "foliage"
        for w in (self.prop_category_combo, self.prop_entry_combo, self.browse_3d_prop_button, self.prop_z_slider):
            w.setVisible(not is_foliage)
        self.blender_prefabs_button.setVisible(self._prop_mode == "single")
        self.prop_yaw_slider.setVisible(self._prop_mode == "single")
        self.spray_radius_slider.setVisible(is_spray)
        self.spray_count_slider.setVisible(is_spray)
        self.draw_foliage_button.setVisible(is_foliage)

    def _apply_defaults_for_structure_kind(self, kind: str) -> None:
        dims = VMF_STRUCTURE_DEFAULTS.get(kind)  # type: ignore[arg-type]
        if dims is None:
            return
        d_len, d_wid, d_hei, _ = dims
        self._syncing = True
        try:
            self.structure_length_slider.setValue(max(2, min(32, int(round(d_len / 64.0)))))
            self.structure_width_slider.setValue(max(1, min(16, int(round(d_wid / 64.0)))))
            self.structure_height_slider.setValue(max(2, min(20, int(round(d_hei / 32.0)))))
            self._sync_structure_slider_labels()
        finally:
            self._syncing = False

    def _on_structure_kind_changed(self, _idx: int) -> None:
        if self._syncing:
            return
        self._apply_defaults_for_structure_kind(self.structure_kind)
        self.options_changed.emit()

    def _on_route_width_changed(self, value: int) -> None:
        self.route_width_slider.set_display_text("Width", f"{int(value) * 32}")
        if not self._syncing:
            self.options_changed.emit()

    def _on_structure_dims_or_yaw_changed(self, _value: int = 0) -> None:
        self._sync_structure_slider_labels()
        if not self._syncing:
            self.options_changed.emit()

    def _sync_structure_slider_labels(self) -> None:
        l_hu, w_hu, h_hu = self.structure_dims_hu
        self.structure_length_slider.set_display_text("L", f"{l_hu:.0f}")
        self.structure_width_slider.set_display_text("W", f"{w_hu:.0f}")
        self.structure_height_slider.set_display_text("H", f"{h_hu:.0f}")
        self.structure_yaw_slider.set_display_text("Yaw", f"{self.structure_yaw_degrees:.0f}°")

    def _sync_structure_subcontrols(self) -> None:
        is_st = self._structure_mode == "structure"
        is_inst = self._structure_mode == "instance"
        is_mp = self._structure_mode == "mprefab"
        for w in (self.structure_kind_combo, self.structure_length_slider, self.structure_width_slider, self.structure_height_slider):
            w.setVisible(is_st)
        self.instance_file_edit.setVisible(is_inst)
        self.instance_browse_button.setVisible(is_inst)
        self.structure_yaw_slider.setVisible(is_st or is_inst)
        self.mprefab_library_button.setVisible(is_mp)
        self.manage_structures_button.setVisible(is_st or is_inst)

    def _emit_sel_transform(self, *, record_history: bool) -> None:
        if self._syncing or self._bound_object_id is None:
            return
        ox, oy, _oz = self._bound_origin
        ap, _ay, ar = self._bound_angles
        new_yaw = float(self.sel_yaw_slider.value() % 360)
        new_z = float(self.sel_z_slider.value() * 4)
        self._bound_origin = (ox, oy, new_z)
        self._bound_angles = (ap, new_yaw, ar)
        self.vmf_selected_transform_changed.emit(
            self._bound_object_id,
            self._bound_origin,
            self._bound_angles,
            bool(record_history),
        )

    def _on_sel_yaw_changed(self, deg: int) -> None:
        self.sel_yaw_slider.set_display_text("Yaw", f"{int(deg) % 360}°")
        self._emit_sel_transform(record_history=not self.sel_yaw_slider.isSliderDown())

    def _on_sel_z_changed(self, step: int) -> None:
        self.sel_z_slider.set_display_text("Z", f"{int(step) * 4:g}")
        self._emit_sel_transform(record_history=not self.sel_z_slider.isSliderDown())

    def _on_sel_transform_released(self) -> None:
        self._emit_sel_transform(record_history=True)


def sync_vmf_tool_options_strip(
    bar: MapToolOptionsBar,
    tool: EditorTool,
    *,
    vmf_backend: Any | None,
    vmf_selected_object_id: str | None,
    vmf_selected_object_ids: Sequence[str] = (),
    suppress: bool = False,
) -> bool:
    """Update VMF bottom-bar strip visibility for *tool* and return True if any VMF strip section is active."""

    strip = bar.vmf_options_strip
    if not bar._vmf_mode or suppress:
        strip.props_container.setVisible(False)
        strip.structure_container.setVisible(False)
        strip.route_container.setVisible(False)
        strip.select_transform_container.setVisible(False)
        strip.setVisible(False)
        return False

    show_props = tool is EditorTool.PROP
    show_struct = tool is EditorTool.STRUCTURE
    show_route = tool in (EditorTool.MAIN_ROUTE, EditorTool.SIDE_ROUTE)
    show_sel_xform = False
    if tool is EditorTool.SELECT and vmf_backend is not None and vmf_selected_object_id:
        ids = tuple(vmf_selected_object_ids) if vmf_selected_object_ids else (vmf_selected_object_id,)
        if len(ids) == 1:
            obj = vmf_backend.objects.get(vmf_selected_object_id)
            show_sel_xform = strip.bind_selected_entity(obj)
        else:
            strip.bind_selected_entity(None)
    else:
        strip.bind_selected_entity(None)

    strip.props_container.setVisible(show_props)
    strip.structure_container.setVisible(show_struct)
    strip.route_container.setVisible(show_route)
    strip.select_transform_container.setVisible(show_sel_xform)
    any_vis = show_props or show_struct or show_route or show_sel_xform
    strip.setVisible(any_vis)
    return any_vis


def resolve_vmf_sculpt_mode(sculpt_kind: SculptKind, alpha_mode: str | None) -> str:
    """Map the active sculpt/alpha button state to the VMF displacement brush mode key."""
    if alpha_mode is not None:
        return alpha_mode
    return {
        SculptKind.RAISE: "raise",
        SculptKind.LOWER: "lower",
        SculptKind.FLATTEN: "flatten",
        SculptKind.SMOOTH: "smooth",
        SculptKind.PLATEAU: "plateau",
        SculptKind.RAMP: "ramp",
        SculptKind.ROUGHEN: "roughen",
        SculptKind.CLIFF: "cliff",
    }.get(sculpt_kind, "raise")


def resolve_vmf_sculpt_strength(mode: str, slider_value: int) -> float:
    """Compute Hammer-unit or alpha percentage strength for VMF displacement brushes."""
    if mode in ("flatten", "smooth", "ramp", "alpha_raise", "alpha_lower", "alpha_reset"):
        return float(slider_value * 5.0)
    return float(slider_value * 12.0)


def sync_vmf_paint_clear_enabled(vmf_backend: Any) -> bool:
    """Return True when the active VMF overlay holds displacement blend-alpha deltas."""
    return has_displacement_alpha_deltas(getattr(vmf_backend, "overlay", None))


def apply_vmf_mode_to_tool_options_bar(bar: MapToolOptionsBar, enabled: bool) -> None:
    """Toggle VMF-specific vs. procedural controls on ``MapToolOptionsBar``."""
    bar._vmf_mode = bool(enabled)
    bar.alpha_raise_button.setVisible(bar._vmf_mode)
    bar.alpha_lower_button.setVisible(bar._vmf_mode)
    bar._falloff_divider.setVisible(True)
    bar._falloff_seg.setVisible(True)
    bar.reground_props_button.setVisible(bar._vmf_mode)
    bar.auto_slope_blend_button.setVisible(bar._vmf_mode)
    bar.plot_faction_combo.setVisible(not bar._vmf_mode)
    bar.propose_plots_button.setVisible(not bar._vmf_mode)
    bar._plot_divider.setVisible(not bar._vmf_mode)
    for kind in (SculptKind.RAMP, SculptKind.ROUGHEN, SculptKind.CLIFF):
        btn = bar.sculpt_buttons.get(kind)
        if btn is not None:
            btn.setVisible(True)
    if not bar._vmf_mode and bar._vmf_alpha_mode is not None:
        bar._vmf_alpha_mode = None
        bar.sculpt_buttons[bar._sculpt_kind].setChecked(True)

    dirt_btn = bar.texture_paint_buttons.get(TexturePaintMode.DIRT_GRAVEL)
    if dirt_btn is not None:
        dirt_btn.setVisible(not bar._vmf_mode)
    if bar._vmf_mode:
        if bar._texture_paint_mode is TexturePaintMode.DIRT_GRAVEL:
            bar._texture_paint_mode = TexturePaintMode.CLIFF_ROCK
            bar.texture_paint_buttons[TexturePaintMode.CLIFF_ROCK].setChecked(True)
        for pmode, title, tip in (
            (TexturePaintMode.CLIFF_ROCK, "Blend + (L2)", "Paint VMF displacement blend alpha toward layer 2."),
            (TexturePaintMode.GRASS_FLOOR, "Blend − (L1)", "Paint VMF displacement blend alpha back toward layer 1."),
            (TexturePaintMode.ERASE_PAINT, "Reset Alpha", "Restore original base VMF displacement blend alpha."),
        ):
            pbtn = bar.texture_paint_buttons.get(pmode)
            if pbtn is not None:
                pbtn.setText(title)
                pbtn.setToolTip(tip)
    else:
        bar._active_paint_label_key = None
        style = getattr(bar, "_active_terrain_style", None)
        if style is not None:
            bar.set_terrain_style(style, None)
        else:
            for pmode, title in (
                (TexturePaintMode.CLIFF_ROCK, "Cliff / Rock"),
                (TexturePaintMode.GRASS_FLOOR, "Grass / Floor"),
                (TexturePaintMode.DIRT_GRAVEL, "Dirt / Gravel"),
                (TexturePaintMode.ERASE_PAINT, "Erase Paint"),
            ):
                pbtn = bar.texture_paint_buttons.get(pmode)
                if pbtn is not None:
                    pbtn.setText(title)

    bar.walkability_buttons["toggle"].setVisible(not bar._vmf_mode)
    bar.walkability_auto_button.setVisible(not bar._vmf_mode)
    bar.walkability_full_height_button.setVisible(bar._vmf_mode)
    if bar._vmf_mode and bar._walkability_mode == "toggle":
        bar._walkability_mode = "block"
        bar.walkability_buttons["block"].setChecked(True)
    bar._sync_walkability_subcontrols()
    if bar._vmf_mode:
        bar._route_track_divider.setVisible(False)
        bar.route_track_options.setVisible(False)
        bar._base_starter_divider.setVisible(False)
        bar.base_starter_container.setVisible(False)
    else:
        bar.vmf_options_strip.setVisible(False)
    bar._update_labels()


def can_use_walkability_brush_in_mode(vmf_mode: bool, kind: MapZoneKind) -> bool:
    """Return True when freehand round brush shape is available for *kind*."""
    return (not vmf_mode) and (kind is MapZoneKind.CLIP_ALL)


__all__ = [
    "VmfBaseOptionsWidget",
    "VmfToolOptionsStrip",
    "apply_vmf_mode_to_tool_options_bar",
    "can_use_walkability_brush_in_mode",
    "resolve_vmf_sculpt_mode",
    "resolve_vmf_sculpt_strength",
    "sync_vmf_paint_clear_enabled",
    "sync_vmf_tool_options_strip",
]
