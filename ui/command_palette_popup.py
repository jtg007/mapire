"""Thin Qt ``Ctrl+K`` Command Palette popup and canonical action/bookmark controller.

All registration, fuzzy matching, context/mode/playtest filtering, goto parsing, MRU ranking,
and camera bookmark state live in the 100% Qt-free :mod:`ui.command_palette_service`.
This module renders the lightweight popup and delegates execution exclusively to existing
canonical ``MainWindow`` / Presenter actions without duplicating business logic.

Boundary rules: zero ``source.*`` imports, zero ``tools.*`` imports, strictly ``< 1,000`` lines.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QEvent, QObject, QSize, Qt
from PySide6.QtGui import QKeySequence, QShortcut, QWindow
from PySide6.QtWidgets import (
    QAbstractSpinBox, QApplication, QComboBox, QDialog, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QPlainTextEdit, QTextEdit, QToolButton, QVBoxLayout, QWidget,
)

from core import STRUCTURE_KIND_ORDER, StructureKind
from core.playtest_sim import PlaytestMode
from core.props import PROP_KINDS
from core.texture_settings import (
    BUILTIN_TEXTURE_PRESETS,
    archetype_default_texture_preset,
    implicit_biome_preset,
)

from .command_palette_service import (
    ACTION_PALETTE_METADATA, SELECTION_REQUIRED_ACTIONS, CameraBookmarkSnapshot,
    CommandPaletteService, PaletteAssetEntry, PaletteCommand, PaletteContext,
    PaletteEntityEntry, PaletteMatch, build_studio_builtin_commands, category_display_label,
)
from .map_overlay import SIDEBAR_TOOLS, TOOL_INFO, VIEW_3D, VIEW_LAYOUT
from .studio_live_bridge import copy_agent_scene_dossier_to_clipboard
from .tools import EditorTool
from .viewport_context_menu import reset_viewport_input_states

if TYPE_CHECKING:
    from .main_window import MainWindow


def _append_slot_materials(mats: list[str], slots: Any) -> None:
    for attr in (
        "main_material",
        "path_material",
        "skybox_3d_material",
        "track_overlay_material",
        "border_material",
    ):
        val = getattr(slots, attr, None)
        if val:
            mats.append(str(val))
    decals = getattr(slots, "decal_materials", None)
    if decals:
        mats.extend(str(d) for d in decals if d)


def _collect_procedural_materials(state: Any) -> list[str]:
    """Collect active procedural terrain material paths from explicit overrides or biome defaults."""
    mats: list[str] = []
    textures = getattr(state, "textures", None)
    if textures is not None and getattr(textures, "slots", None) is not None:
        _append_slot_materials(mats, textures.slots)
    terrain_settings = getattr(state, "terrain_settings", None)
    style = getattr(terrain_settings, "style", None)
    if style is not None:
        preset = implicit_biome_preset(style, textures) or archetype_default_texture_preset(style)
        if preset is not None:
            _append_slot_materials(mats, preset.slots)
    if not mats and BUILTIN_TEXTURE_PRESETS:
        _append_slot_materials(mats, BUILTIN_TEXTURE_PRESETS[0].slots)
    return mats


class _OutsideClickDismissFilter(QObject):
    """Dismisses the frameless modal Command Palette when the user clicks outside it."""

    def __init__(self, popup: "CommandPalettePopup") -> None:
        super().__init__(popup)
        self._popup = popup

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt API name
        if (
            event.type() == QEvent.Type.MouseButtonPress
            and self._popup.isVisible()
            and QApplication.activePopupWidget() is None
            and QApplication.activeModalWidget() is self._popup
        ):
            inside = (
                obj is self._popup
                or obj is self._popup.windowHandle()
                or (isinstance(obj, QWidget) and self._popup.isAncestorOf(obj))
            )
            if not inside and isinstance(obj, (QWidget, QWindow)):
                self._popup.reject()
                return True
        return False


class CommandPalettePopup(QDialog):
    """Lightweight dark Studio ``Ctrl+K`` modal popup backed by :class:`CommandPaletteController`."""

    def __init__(self, controller: "CommandPaletteController", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._ctrl = controller
        self._matches: tuple[PaletteMatch, ...] = ()
        self._outside_filter = _OutsideClickDismissFilter(self)
        self._outside_filter_installed = False
        self.setObjectName("commandPalettePopup")
        self.setWindowTitle("Command Palette")
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setModal(True)
        self.setMinimumWidth(560)
        self.setMaximumWidth(680)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        self.search_edit = QLineEdit(self)
        self.search_edit.setObjectName("commandPaletteSearch")
        self.search_edit.setPlaceholderText(
            "Search commands, tools, assets, entities, #HammerID, sector (C4), X Y Z, or bookmarks…"
        )
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.installEventFilter(self)
        header.addWidget(self.search_edit, 1)

        self.mode_badge = QLabel("Procedural", self)
        self.mode_badge.setObjectName("commandPaletteModeBadge")
        header.addWidget(self.mode_badge)

        self.close_button = QToolButton(self)
        self.close_button.setObjectName("commandPaletteCloseButton")
        self.close_button.setText("✕")
        self.close_button.setToolTip("Close Command Palette (Esc)")
        self.close_button.setAutoRaise(True)
        self.close_button.clicked.connect(self.reject)
        header.addWidget(self.close_button)
        layout.addLayout(header)

        self.results_list = QListWidget(self)
        self.results_list.setObjectName("commandPaletteResults")
        self.results_list.setUniformItemSizes(False)
        self.results_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.results_list.setMinimumHeight(260)
        self.results_list.setMaximumHeight(380)
        self.results_list.itemActivated.connect(self._on_item_activated)
        self.results_list.itemClicked.connect(self._on_item_activated)
        layout.addWidget(self.results_list, 1)

        self.hint_label = QLabel(
            "Enter: Execute  ·  ↑/↓: Navigate  ·  Esc: Close  ·  Ctrl+1..9: Save Bookmark  ·  Alt+1..9: Jump",
            self,
        )
        self.hint_label.setObjectName("commandPaletteHint")
        layout.addWidget(self.hint_label)

        self.setStyleSheet(
            "QDialog#commandPalettePopup { background: #1e2228; border: 1px solid #3a424e; border-radius: 6px; }"
            "QLineEdit#commandPaletteSearch { background: #15181d; color: #eef2f6; border: 1px solid #445063;"
            " border-radius: 4px; padding: 6px 8px; font-size: 13px; }"
            "QLabel#commandPaletteModeBadge { background: #293240; color: #b8c9e0; border: 1px solid #3c4b61;"
            " border-radius: 4px; padding: 3px 7px; font-size: 11px; }"
            "QToolButton#commandPaletteCloseButton { color: #8b96a6; border: 1px solid transparent;"
            " border-radius: 4px; padding: 3px 6px; font-size: 12px; }"
            "QToolButton#commandPaletteCloseButton:hover { background: #2c333d; color: #eef2f6; }"
            "QListWidget#commandPaletteResults { background: #181b20; color: #e2e7ee; border: 1px solid #2c333d;"
            " border-radius: 4px; outline: none; }"
            "QListWidget#commandPaletteResults::item { padding: 5px 8px; border-bottom: 1px solid #22272f; }"
            "QListWidget#commandPaletteResults::item:selected { background: #2a3a50; color: #ffffff; }"
            "QLabel#commandPaletteHint { color: #8b96a6; font-size: 11px; }"
        )
        self.search_edit.textChanged.connect(self.refresh_results)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API name
        super().showEvent(event)
        if not self._outside_filter_installed:
            app = QApplication.instance()
            if app is not None:
                app.installEventFilter(self._outside_filter)
                self._outside_filter_installed = True

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if self._outside_filter_installed:
            app = QApplication.instance()
            if app is not None:
                app.removeEventFilter(self._outside_filter)
            self._outside_filter_installed = False
        super().hideEvent(event)

    def done(self, result: int) -> None:
        super().done(result)
        parent = self.parentWidget()
        if parent is not None and parent.isVisible() and QApplication.activeModalWidget() is None:
            parent.activateWindow()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API name
        if event.key() == Qt.Key.Key_K and (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            self.reject()
            event.accept()
            return
        super().keyPressEvent(event)

    @property
    def current_matches(self) -> tuple[PaletteMatch, ...]:
        return self._matches

    def prepare_open(self, initial_query: str = "") -> None:
        ctx = self._ctrl.build_context()
        self.mode_badge.setText(
            "Playtest" if ctx.is_playtest_active else ("VMF Overlay" if ctx.is_vmf_mode else "Procedural")
        )
        self.search_edit.blockSignals(True)
        self.search_edit.setText(initial_query)
        self.search_edit.blockSignals(False)
        self.refresh_results(initial_query)
        self.search_edit.setFocus(Qt.FocusReason.PopupFocusReason)
        self.search_edit.selectAll()

    def refresh_results(self, query: str = "") -> None:
        self._matches = self._ctrl.search(query)
        self.results_list.clear()
        for match in self._matches:
            cmd = match.command
            cat = category_display_label(cmd.category)
            right = f"  [{cmd.shortcut}]" if cmd.shortcut else ""
            primary = f"[{cat}]  {cmd.title}{right}"
            text = f"{primary}\n    {cmd.subtitle}" if cmd.subtitle else primary
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, cmd.command_id)
            item.setSizeHint(QSize(0, 38 if cmd.subtitle else 26))
            self.results_list.addItem(item)
        if self._matches:
            self.results_list.setCurrentRow(0)

    def execute_selected(self) -> bool:
        row = self.results_list.currentRow()
        if row < 0 or row >= len(self._matches):
            return False
        chosen = self._matches[row]
        self.accept()
        return self._ctrl.execute_match(chosen)

    def _on_item_activated(self, item: QListWidgetItem) -> None:
        if not self.isVisible():
            return
        self.results_list.setCurrentItem(item)
        self.execute_selected()

    def eventFilter(self, obj: Any, event: QEvent) -> bool:  # noqa: N802 - Qt API name
        if obj is self.search_edit and event.type() == QEvent.Type.KeyPress:
            key = event.key()  # type: ignore[attr-defined]
            mods = event.modifiers()  # type: ignore[attr-defined]
            if key == Qt.Key.Key_K and (mods & Qt.KeyboardModifier.ControlModifier):
                self.reject()
                return True
            if key == Qt.Key.Key_Down and self.results_list.count() > 0:
                self.results_list.setCurrentRow((self.results_list.currentRow() + 1) % self.results_list.count())
                return True
            if key == Qt.Key.Key_Up and self.results_list.count() > 0:
                self.results_list.setCurrentRow((self.results_list.currentRow() - 1) % self.results_list.count())
                return True
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
                self.execute_selected()
                return True
            if key == Qt.Key.Key_Escape:
                self.reject()
                return True
        return super().eventFilter(obj, event)


_BOOKMARK_MODIFIER_MASK = (
    Qt.KeyboardModifier.ControlModifier
    | Qt.KeyboardModifier.AltModifier
    | Qt.KeyboardModifier.ShiftModifier
    | Qt.KeyboardModifier.MetaModifier
    | Qt.KeyboardModifier.GroupSwitchModifier
)


def is_exact_bookmark_modifier(
    modifiers: Qt.KeyboardModifier,
    expected: Qt.KeyboardModifier,
) -> bool:
    """Return True iff *modifiers* matches *expected* exclusively (blocks Ctrl+Alt / AltGr / Shift / Meta)."""
    return (modifiers & _BOOKMARK_MODIFIER_MASK) == expected


class _BookmarkShortcutFilter(QObject):
    """Captures exact key-event modifiers and blocks bookmark shortcuts in text inputs, AltGr, or playtest."""

    def __init__(self, controller: "CommandPaletteController", parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._ctrl = controller

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        etype = event.type()
        if etype == QEvent.Type.ShortcutOverride:
            key = event.key()  # type: ignore[attr-defined]
            if Qt.Key.Key_1 <= key <= Qt.Key.Key_9:
                mods = event.modifiers() & _BOOKMARK_MODIFIER_MASK  # type: ignore[attr-defined]
                self._ctrl._pending_key_modifiers = mods
                pure = mods in (Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.AltModifier)
                if (
                    not pure
                    or self._ctrl._is_text_input_focused()
                    or self._ctrl._is_playtest_active()
                    or self._ctrl._win.has_active_drag_gesture()
                ):
                    # Prevent QShortcut from swallowing AltGr/Ctrl+Alt, text-input keys, playtest, or active drags.
                    event.accept()
                    return True
        elif etype == QEvent.Type.KeyPress:
            self._ctrl._pending_key_modifiers = None
        return False


class CommandPaletteController:
    """Thin Qt coordinator connecting :class:`CommandPaletteService` to canonical ``MainWindow`` actions."""

    def __init__(self, window: MainWindow) -> None:
        self._win = window
        self.service = CommandPaletteService()
        self._popup: CommandPalettePopup | None = None
        self._shortcuts: tuple[QShortcut, ...] = ()
        self._shortcut_filter: _BookmarkShortcutFilter | None = None
        self._pending_key_modifiers: Qt.KeyboardModifier | None = None

    @property
    def popup(self) -> CommandPalettePopup | None:
        return self._popup

    def install_shortcuts(self) -> None:
        if self._shortcuts:
            return
        w = self._win
        self._shortcut_filter = _BookmarkShortcutFilter(self, w)
        w.installEventFilter(self._shortcut_filter)
        created: list[QShortcut] = []
        for slot in range(1, 10):
            sc_save = QShortcut(QKeySequence(f"Ctrl+{slot}"), w)
            sc_save.setContext(Qt.ShortcutContext.WindowShortcut)
            sc_save.activated.connect(lambda s=slot: self._on_save_bookmark_shortcut(s))
            created.append(sc_save)
            sc_goto = QShortcut(QKeySequence(f"Alt+{slot}"), w)
            sc_goto.setContext(Qt.ShortcutContext.WindowShortcut)
            sc_goto.activated.connect(lambda s=slot: self._on_goto_bookmark_shortcut(s))
            created.append(sc_goto)
        sc_tie = QShortcut(QKeySequence("Ctrl+T"), w)
        sc_tie.setContext(Qt.ShortcutContext.WindowShortcut)
        sc_tie.activated.connect(self._on_tie_brushes_shortcut)
        created.append(sc_tie)
        sc_world = QShortcut(QKeySequence("Ctrl+Shift+W"), w)
        sc_world.setContext(Qt.ShortcutContext.WindowShortcut)
        sc_world.activated.connect(self._on_move_brushes_to_world_shortcut)
        created.append(sc_world)
        self._shortcuts = tuple(created)

    def _is_text_input_focused(self) -> bool:
        fw = QApplication.focusWidget()
        if isinstance(fw, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
            return True
        if isinstance(fw, QComboBox) and fw.isEditable():
            return True
        return False

    def _resolve_shortcut_modifiers(self, explicit: Qt.KeyboardModifier | None) -> Qt.KeyboardModifier:
        if explicit is not None:
            return explicit
        if self._pending_key_modifiers is not None:
            mods = self._pending_key_modifiers
            self._pending_key_modifiers = None
            return mods
        return QApplication.keyboardModifiers()

    def _on_save_bookmark_shortcut(
        self, slot: int, *, modifiers: Qt.KeyboardModifier | None = None
    ) -> bool:
        mods = self._resolve_shortcut_modifiers(modifiers)
        if self._is_text_input_focused() or self._is_playtest_active() or self._win.has_active_drag_gesture():
            return False
        if not is_exact_bookmark_modifier(mods, Qt.KeyboardModifier.ControlModifier):
            return False
        self.save_camera_bookmark(slot)
        return True

    def _on_goto_bookmark_shortcut(
        self, slot: int, *, modifiers: Qt.KeyboardModifier | None = None
    ) -> bool:
        mods = self._resolve_shortcut_modifiers(modifiers)
        if self._is_text_input_focused() or self._is_playtest_active() or self._win.has_active_drag_gesture():
            return False
        if not is_exact_bookmark_modifier(mods, Qt.KeyboardModifier.AltModifier):
            return False
        return self.jump_to_bookmark(slot)

    def _on_tie_brushes_shortcut(self) -> bool:
        if self._is_text_input_focused() or self._is_playtest_active() or self._win.has_active_drag_gesture():
            return False
        from .brush_entity_studio_ops import tie_selected_brushes_to_entity_studio

        return bool(tie_selected_brushes_to_entity_studio(self._win))

    def _on_move_brushes_to_world_shortcut(self) -> bool:
        if self._is_text_input_focused() or self._is_playtest_active() or self._win.has_active_drag_gesture():
            return False
        from .brush_entity_studio_ops import move_selected_brushes_to_world_studio

        return bool(move_selected_brushes_to_world_studio(self._win))

    def _is_playtest_active(self) -> bool:
        vp = self._win._viewport_3d
        return bool(vp is not None and getattr(vp._playtest, "active", False))

    def build_context(self) -> PaletteContext:
        w = self._win
        is_vmf = bool(w.session.is_vmf_overlay_mode)
        is_3d = bool(w._viewport_3d is not None and w.map_stack.currentWidget() is w._viewport_3d)
        is_playtest = self._is_playtest_active()
        has_sel, sel_count, sel_label = False, 0, ""
        bounds_xy = (-8192.0, 8192.0, -8192.0, 8192.0)
        default_z = 0.0

        if is_vmf:
            be = w.scene_controller.vmf_backend
            sel_objs = w.scene_controller.selected_objects
            if sel_objs:
                has_sel, sel_count = True, len(sel_objs)
                sel_label = sel_objs[0].label or sel_objs[0].classname
            else:
                extra = w._vmf_presenter.selection_presenter.active_unified_selection_summary()
                if extra is not None:
                    has_sel, sel_label, sel_count = True, extra[0], extra[1]
            if be is not None:
                b = be.surface.bounds
                bounds_xy = (float(b.min_x), float(b.max_x), float(b.min_y), float(b.max_y))
                g_hit = be.surface.sample_ground(0.5 * (b.min_x + b.max_x), 0.5 * (b.min_y + b.max_y))
                default_z = float(g_hit.z) if g_hit is not None else float(b.min_z)
        else:
            st = w.project_controller.state
            bounds_xy = (-0.5 * float(st.map_width_hu), 0.5 * float(st.map_width_hu), -0.5 * float(st.map_height_hu), 0.5 * float(st.map_height_hu))
            if w.project_controller.terrain_result is not None:
                hf = w.project_controller.terrain_result.heightfield
                default_z = float(hf.sample_world(hf.origin_x_hu, hf.origin_y_hu))
            src = w._viewport_3d if (is_3d and w._viewport_3d is not None) else w.map_editor
            sels = src._multi_selection or ([src.selection] if src.selection is not None else [])
            has_sel, sel_count = bool(sels), len(sels)

        return PaletteContext(
            is_vmf_mode=is_vmf, is_3d_view=is_3d, is_playtest_active=is_playtest,
            has_selection=has_sel, selection_count=sel_count, selection_label=sel_label,
            world_bounds_xy=bounds_xy, default_ground_z=default_z,
        )

    def sync_registered_commands(self) -> None:
        w = self._win
        cmds: list[PaletteCommand] = []
        for key, act in w._actions.items():
            if key == "command_palette":
                continue
            mode, subtitle, kws = ACTION_PALETTE_METADATA.get(key, ("any", act.toolTip() or "", ()))
            title = act.text().replace("&&", "&").replace("&", "").strip()
            shortcut = act.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
            cmds.append(
                PaletteCommand(
                    command_id=f"action:{key}", title=title, subtitle=subtitle, category="command",
                    shortcut=shortcut, keywords=(key, *kws), mode=mode,
                    requires_selection=(key in SELECTION_REQUIRED_ACTIONS),
                    allowed_in_playtest=(key in ("controls_guide",)),
                    enabled=bool(act.isEnabled()),
                    payload=(("kind", "action"), ("action_key", key)),
                )
            )
        for tool in SIDEBAR_TOOLS:
            title, key_txt, how = TOOL_INFO[tool]
            t_act = w.map_editor.tool_actions.get(tool)
            eff_sc = (
                t_act.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
                if t_act is not None
                else key_txt
            )
            cmds.append(
                PaletteCommand(
                    command_id=f"tool:{tool.value}", title=f"Tool: {title}", subtitle=how,
                    category="tool", shortcut=eff_sc, keywords=(tool.value, title, "tool"),
                    allowed_in_playtest=False, enabled=(bool(t_act.isEnabled()) if t_act is not None else True),
                    payload=(("kind", "tool"), ("tool", tool.value)),
                )
            )
        be = w.scene_controller.vmf_backend
        cmds.extend(
            build_studio_builtin_commands(
                is_playtest_active=self._is_playtest_active(),
                quick_hide_active=bool(be is not None and getattr(be, "quick_hide_active", False)),
                cutaway_enabled=bool(w._studio_tabs.z_cutaway_controller.state.enabled),
            )
        )
        self.service.clear_commands()
        self.service.register_many(cmds)

    def _gather_dynamic_sources(
        self, ctx: PaletteContext
    ) -> tuple[tuple[PaletteEntityEntry, ...], tuple[PaletteAssetEntry, ...], tuple[str, ...], tuple[CameraBookmarkSnapshot, ...]]:
        w = self._win
        be = w.scene_controller.vmf_backend
        bookmarks = self.service.bookmarks.list_bookmarks(is_vmf_mode=ctx.is_vmf_mode, vmf_backend=be)
        entities: list[PaletteEntityEntry] = []
        assets: list[PaletteAssetEntry] = []
        materials: list[str] = []

        if ctx.is_vmf_mode and be is not None:
            for obj in be.objects.active_objects():
                kv_dict = dict(getattr(obj, "kv", ()) or ())
                entities.append(
                    PaletteEntityEntry(
                        object_id=obj.object_id, classname=obj.classname,
                        targetname=str(kv_dict.get("targetname", "") or ""),
                        label=obj.label or "", model=obj.model or "", hammer_id=obj.hammer_id,
                        origin=(float(obj.origin[0]), float(obj.origin[1]), float(obj.origin[2])),
                    )
                )
            for br in be.overlay.convex_brushes:
                entities.append(
                    PaletteEntityEntry(
                        object_id=f"convex_brush:{br.brush_id}",
                        classname=br.target_class,
                        targetname=br.brush_id,
                        label=br.label or br.brush_id,
                        model=br.primary_material,
                        origin=br.center_xyz,
                    )
                )
            cat_entries = w.vmf_inspector_panel.catalog_entries or w._workspace.vmf_editing.placeable_catalog()
            for entry in cat_entries:
                assets.append(
                    PaletteAssetEntry(
                        entry_id=entry.entry_id, display_name=entry.label,
                        category=entry.category, classname=entry.classname, model=entry.model, mode="vmf",
                    )
                )
            materials.extend(be.surface.triangle_mesh.material_names)
        else:
            for kind in PROP_KINDS:
                kid = kind.kind_id
                assets.append(PaletteAssetEntry(f"proc_prop:{kid}", f"Prop: {kid.replace('_', ' ').title()}", "Prop", kid, "", "procedural"))
            for skind in STRUCTURE_KIND_ORDER:
                sid = skind.value
                assets.append(PaletteAssetEntry(f"proc_struct:{sid}", f"Structure: {sid.replace('_', ' ').title()}", "Structure", sid, "", "procedural"))
            st = w.project_controller.state
            for br in st.convex_brushes:
                entities.append(
                    PaletteEntityEntry(
                        object_id=f"convex_brush:{br.brush_id}",
                        classname=br.target_class,
                        targetname=br.brush_id,
                        label=br.label or br.brush_id,
                        model=br.primary_material,
                        origin=br.center_xyz,
                    )
                )
            materials.extend(_collect_procedural_materials(st))

        return (tuple(entities), tuple(assets), tuple(materials), bookmarks)

    def search(self, query: str) -> tuple[PaletteMatch, ...]:
        self.sync_registered_commands()
        ctx = self.build_context()
        entities, assets, materials, bookmarks = self._gather_dynamic_sources(ctx)
        return self.service.search(query, ctx, entities=entities, assets=assets, materials=materials, bookmarks=bookmarks, limit=40)

    def open_palette(self, initial_query: str = "") -> CommandPalettePopup:
        w = self._win
        reset_viewport_input_states(w)
        if self._popup is None:
            self._popup = CommandPalettePopup(self, parent=w)
        self._popup.prepare_open(initial_query)
        geo = w.frameGeometry()
        pw = max(560, min(660, int(w.width() * 0.52)))
        self._popup.resize(pw, 380)
        self._popup.move(geo.x() + max(16, (geo.width() - pw) // 2), geo.y() + max(48, int(geo.height() * 0.14)))
        self._popup.show()
        self._popup.raise_()
        self._popup.activateWindow()
        self._popup.search_edit.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
        self._popup.search_edit.selectAll()
        return self._popup

    def capture_camera_snapshot(
        self, slot: int, *, name: str = "", world_pos: tuple[float, float, float] | None = None
    ) -> CameraBookmarkSnapshot:
        w = self._win
        vp = w._viewport_3d
        if vp is not None:
            cam = vp.camera
            zs = max(float(vp.canvas.z_scale), 1e-4)
            target = (
                (float(world_pos[0]), float(world_pos[1]), float(world_pos[2]))
                if world_pos is not None
                else (float(cam.target_x), float(cam.target_y), float(cam.target_z) / zs)
            )
            return CameraBookmarkSnapshot(
                slot=slot, name=name or f"Bookmark {slot}", target_xyz=target,
                yaw_deg=float(cam.yaw_deg), pitch_deg=float(cam.pitch_deg),
                distance_hu=float(cam.distance_hu), fov_deg=float(cam.fov_deg),
                persisted_in_vmf=bool(w.session.is_vmf_overlay_mode),
            )
        pt = world_pos if world_pos is not None else w.map_editor.cursor_world_xyz()
        return CameraBookmarkSnapshot(
            slot=slot, name=name or f"Bookmark {slot}",
            target_xyz=(float(pt[0]), float(pt[1]), float(pt[2])),
            persisted_in_vmf=bool(w.session.is_vmf_overlay_mode),
        )

    def save_camera_bookmark(
        self, slot: int | None = None, *, name: str = "", world_pos: tuple[float, float, float] | None = None
    ) -> CameraBookmarkSnapshot:
        w = self._win
        is_vmf = bool(w.session.is_vmf_overlay_mode)
        be = w.scene_controller.vmf_backend
        chosen_slot = int(slot) if slot is not None else self.service.bookmarks.next_free_slot(is_vmf_mode=is_vmf, vmf_backend=be)
        snap = self.capture_camera_snapshot(chosen_slot, name=name, world_pos=world_pos)
        saved = self.service.bookmarks.save_bookmark(snap, is_vmf_mode=is_vmf, vmf_backend=be)
        if is_vmf:
            w.scene_controller.notify_vmf_view_changed()
            w._actions["save"].setEnabled(True)
            w.setWindowTitle(w.session.window_title(w._release_info.product_name))
        tx, ty, tz = saved.target_xyz
        scope = "VMF sidecar" if saved.persisted_in_vmf else "session"
        w.statusBar().showMessage(
            f"Saved camera bookmark #{saved.slot} ({scope}) at ({tx:.0f}, {ty:.0f}, {tz:.0f}) — Alt+{saved.slot} to jump."
        )
        return saved

    def jump_to_bookmark(self, slot: int) -> bool:
        w = self._win
        if self._is_playtest_active() or w.has_active_drag_gesture():
            return False
        w._vmf_presenter.commit_active_preview(refresh_panel=False)
        is_vmf = bool(w.session.is_vmf_overlay_mode)
        be = w.scene_controller.vmf_backend
        bm = self.service.bookmarks.get_slot(slot, is_vmf_mode=is_vmf, vmf_backend=be)
        if bm is None:
            w.statusBar().showMessage(f"Camera bookmark #{slot} is empty (press Ctrl+{slot} to save).")
            return False
        tx, ty, tz = bm.target_xyz
        w.map_editor.pan_to_world(tx, ty)
        vp = w._viewport_3d
        if vp is not None:
            zs = float(vp.canvas.z_scale)
            vp.camera.set_target(tx, ty, tz * zs)
            vp.camera.yaw_deg = float(bm.yaw_deg)
            vp.camera.pitch_deg = float(bm.pitch_deg)
            vp.camera.distance_hu = float(bm.distance_hu)
            vp.camera.fov_deg = float(bm.fov_deg)
            if hasattr(vp.canvas, "_mark_dirty_and_update"):
                vp.canvas._mark_dirty_and_update()
            else:
                vp.canvas.update()
        w.statusBar().showMessage(f"Jumped to camera bookmark #{bm.slot}: {bm.name} ({tx:.0f}, {ty:.0f}, {tz:.0f}).")
        return True

    def _focus_world_position(self, x: float, y: float, z: float) -> None:
        w = self._win
        if w.session.is_vmf_overlay_mode:
            w._vmf_presenter.selection_presenter.on_focus_position(x, y, z)
            return
        w.map_editor.pan_to_world(float(x), float(y))
        if w._viewport_3d is not None:
            w._viewport_3d.focus_world(float(x), float(y), float(z))

    def execute_match(self, match: PaletteMatch) -> bool:
        w = self._win
        cmd = match.command
        w._vmf_presenter.commit_active_preview(refresh_panel=False)
        ctx = self.build_context()
        if not self.service.is_command_allowed(cmd, ctx):
            return False

        payload = cmd.payload_dict()
        kind = str(payload.get("kind", ""))
        executed = False
        if kind == "action":
            act = w._actions.get(str(payload.get("action_key", "")))
            if act is not None and act.isEnabled():
                act.trigger()
                executed = True
        elif kind == "tool":
            tool = EditorTool(str(payload.get("tool", "")))
            t_act = w.map_editor.tool_actions.get(tool)
            if t_act is None or t_act.isEnabled():
                w.map_editor.set_tool(tool)
                executed = True
        elif kind == "view":
            req_view = str(payload.get("view_mode", VIEW_LAYOUT))
            w.map_editor.set_view_mode(req_view, user=True)
            if req_view != VIEW_LAYOUT and w.map_editor.view_mode != req_view:
                w.statusBar().showMessage("Generate terrain or open a VMF first to switch to 2D Terrain / Topo / 3D view.")
                return False
            executed = True
        elif kind in ("goto_coord", "goto_sector"):
            x, y, z = payload["xyz"]
            self._focus_world_position(float(x), float(y), float(z))
            label = f"sector {payload['sector']}" if kind == "goto_sector" else f"({x:.0f}, {y:.0f}, {z:.0f})"
            w.statusBar().showMessage(f"Jumped to {label}.")
            executed = True
        elif kind == "entity":
            oid = str(payload.get("object_id", ""))
            if oid and w.session.is_vmf_overlay_mode:
                w._vmf_presenter.selection_presenter.on_focus_object(oid)
                executed = True
        elif kind == "convex_brush":
            bid = str(payload.get("brush_id", ""))
            xyz = payload.get("xyz")
            if bid:
                if w.session.is_vmf_overlay_mode:
                    from core.scene.vmf_selection import VmfSelectionRef

                    w.scene_controller.select_refs((VmfSelectionRef("convex_brush", bid),))
                    w._vmf_presenter.sync_views(refresh_panel=True)
                else:
                    from .tools import Selection

                    sel = Selection.convex_brush(bid)
                    w.map_editor._set_selection(sel)
                    if w._viewport_3d is not None:
                        w._viewport_3d._set_selection_3d(sel)
                if xyz is not None and len(xyz) == 3:
                    self._focus_world_position(float(xyz[0]), float(xyz[1]), float(xyz[2]))
                w.statusBar().showMessage(f"Jumped to ConvexBrush {bid}.")
                executed = True
        elif kind == "ortho_view":
            mode_s = str(payload.get("mode", "perspective"))
            w.map_editor.set_view_mode(VIEW_3D, user=True)
            if w._viewport_3d is not None:
                w._viewport_3d.set_ortho_view_mode(mode_s)
                w.statusBar().showMessage(f"3D Camera: {mode_s.title()}")
                executed = True
        elif kind == "hammer_grid":
            delta = int(payload.get("delta", 1))
            if w._viewport_3d is not None:
                val = w._viewport_3d.step_hammer_grid_hu(delta)
                w.statusBar().showMessage(f"Hammer Grid: {val} HU")
                executed = True
        elif kind == "brush_op":
            bop = str(payload.get("op", ""))
            if bop == "tie_to_entity":
                from .brush_entity_studio_ops import tie_selected_brushes_to_entity_studio

                executed = bool(tie_selected_brushes_to_entity_studio(w))
            elif bop == "move_to_world":
                from .brush_entity_studio_ops import move_selected_brushes_to_world_studio

                executed = bool(move_selected_brushes_to_world_studio(w))
            else:
                w.map_editor.set_view_mode(VIEW_3D, user=True)
                if w._viewport_3d is not None:
                    from .brush_clip_tool_3d import (
                        apply_quick_bevel_selected_edge_3d,
                        prompt_and_hollow_selected_brush_3d,
                        prompt_and_punch_opening_3d,
                    )
                    from .viewport_3d_brush_ops import sync_brush_options_widgets_3d

                    if bop == "clip":
                        executed = bool(w._viewport_3d.canvas._brush_clip.activate_or_cycle(w._viewport_3d.canvas))
                        sync_brush_options_widgets_3d(w._viewport_3d)
                    elif bop == "hollow":
                        executed = bool(prompt_and_hollow_selected_brush_3d(w._viewport_3d))
                    elif bop == "opening":
                        executed = bool(prompt_and_punch_opening_3d(w._viewport_3d))
                    elif bop == "bevel":
                        executed = bool(apply_quick_bevel_selected_edge_3d(w._viewport_3d))
        elif kind == "asset":
            entry_id = str(payload.get("entry_id", ""))
            if w.session.is_vmf_overlay_mode:
                w.vmf_inspector_panel.select_catalog_entry_by_id(entry_id)
                w._vmf_presenter.selection_presenter.on_place_mode_requested()
                executed = True
            elif entry_id.startswith("proc_prop:"):
                kind_id = entry_id.split(":", 1)[1]
                for bar in (
                    w.map_editor.tool_options_bar,
                    w._viewport_3d.tool_options_bar if w._viewport_3d is not None else None,
                ):
                    if bar is not None:
                        idx = bar.prop_kind_combo.findData(kind_id)
                        if idx >= 0:
                            bar.prop_kind_combo.setCurrentIndex(idx)
                w.map_editor.set_tool(EditorTool.PROP)
                executed = True
            elif entry_id.startswith("proc_struct:"):
                struct_id = entry_id.split(":", 1)[1]
                try:
                    skind = StructureKind(struct_id)
                except ValueError:
                    skind = None
                if skind is not None:
                    for bar in (
                        w.map_editor.tool_options_bar,
                        w._viewport_3d.tool_options_bar if w._viewport_3d is not None else None,
                    ):
                        if bar is not None:
                            bar._set_structure_kind(skind)
                w.map_editor.set_tool(EditorTool.STRUCTURE)
                executed = True
        elif kind == "material":
            mat_name = str(payload.get("material", ""))
            if w.session.is_vmf_overlay_mode:
                w._vmf_presenter._opt_presenter.open_dialog(0)
                w.statusBar().showMessage(f"Material '{mat_name}' — opened VMF Materials & Swap.")
                executed = True
            else:
                paint_act = w.map_editor.tool_actions.get(EditorTool.TEXTURE_PAINT)
                if paint_act is None or paint_act.isEnabled():
                    w.map_editor.set_tool(EditorTool.TEXTURE_PAINT)
                    w.statusBar().showMessage(f"Switched to Texture Paint ({mat_name}).")
                else:
                    w.workflow_tabs.setCurrentIndex(1)
                    w.statusBar().showMessage(
                        f"Material '{mat_name}' — generate terrain to paint, or edit slots in World & Style."
                    )
                executed = True
        elif kind == "bookmark_goto":
            executed = self.jump_to_bookmark(int(payload.get("slot", 1)))
        elif kind == "bookmark_save":
            self.save_camera_bookmark(int(payload.get("slot", 1)))
            executed = True
        elif kind == "playtest":
            mode_s = str(payload.get("mode", "editor"))
            if mode_s == "editor":
                if w._viewport_3d is not None:
                    w._viewport_3d.set_playtest_mode(PlaytestMode.EDITOR)
                    executed = True
            else:
                w.map_editor.set_view_mode(VIEW_3D, user=True)
                if w._viewport_3d is not None:
                    w._viewport_3d.set_playtest_mode(PlaytestMode.TANK if mode_s == "tank" else PlaytestMode.WALK)
                    executed = True
                else:
                    w.statusBar().showMessage("Generate terrain or open a VMF first to start 3D Playtest.")
        elif kind == "vmf_op":
            executed = self._execute_vmf_op(str(payload.get("op", "")))
        elif kind == "exclusive_op":
            from .studio_exclusive_ops import (
                clear_outdoor_weather_studio,
                export_selected_blockout_glb_studio,
                generate_outdoor_weather_studio,
                replace_selected_blockout_with_model_studio,
                snap_terrain_foundation_studio,
            )

            eop = str(payload.get("op", ""))
            if eop == "weather_generate":
                executed = bool(generate_outdoor_weather_studio(w))
            elif eop == "weather_clear":
                executed = bool(clear_outdoor_weather_studio(w))
            elif eop == "snap_terrain_foundation":
                executed = bool(snap_terrain_foundation_studio(w))
            elif eop == "export_blockout_glb":
                executed = bool(export_selected_blockout_glb_studio(w))
            elif eop == "replace_blockout_model":
                executed = bool(replace_selected_blockout_with_model_studio(w))
        elif kind == "guardian_op":
            from .studio_guardians_ops import handle_guardian_palette_command

            executed = bool(handle_guardian_palette_command(w, str(payload.get("op", ""))))
        elif kind == "source_detail_op":
            from .source_details_studio_ops import handle_source_detail_palette_command

            executed = bool(handle_source_detail_palette_command(w, str(payload.get("op", ""))))
        elif kind == "copy_agent_dossier":
            copy_agent_scene_dossier_to_clipboard(w)
            executed = True

        if executed:
            self.service.record_execution(cmd.command_id)
        return executed

    def _execute_vmf_op(self, op: str) -> bool:
        w = self._win
        if not w.session.is_vmf_overlay_mode:
            return False
        wf = w._vmf_presenter.workflow_presenter
        if op == "toggle_z_cutaway":
            zc = w._studio_tabs.z_cutaway_controller
            zc.set_state(zc.state.with_enabled(not zc.state.enabled))
            return True
        if op == "quick_hide":
            return bool(wf.on_quick_hide())
        if op == "quick_isolate":
            return bool(wf.on_quick_isolate())
        if op == "quick_unhide_all":
            return bool(wf.on_quick_unhide_all())
        if op == "thaw_world_brush":
            from .brush_entity_studio_ops import thaw_targeted_base_vmf_solid_studio

            return bool(thaw_targeted_base_vmf_solid_studio(w))
        if op == "reset_thawed_brush":
            from .brush_entity_studio_ops import reset_selected_thawed_solid_studio

            return bool(reset_selected_thawed_solid_studio(w))
        actions_map = {
            "snap_ground": w._vmf_presenter.selection_presenter.on_snap_ground_batch,
            "select_same_model": lambda: w._vmf_presenter.on_select_matching("model"),
            "select_same_class": lambda: w._vmf_presenter.on_select_matching("classname"),
            "material_swap": lambda: w._vmf_presenter._opt_presenter.open_dialog(0),
            "bsp_rescue": wf.on_apply_bsp_rescue,
        }
        fn = actions_map.get(op)
        if fn is None:
            return False
        fn()
        return True


__all__ = ["CommandPaletteController", "CommandPalettePopup"]
