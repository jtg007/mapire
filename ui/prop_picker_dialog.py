"""Searchable 3D VPK Prop Picker dialog over all audited Empires static-prop catalog models.

Renders an interactive, turntable-shaded 3D StudioMDL preview directly from Empires VPKs
via pure-Python/NumPy ``source.mdl_read`` + ``QPainter`` projection so it works reliably
across Windows, Linux Wayland/X11, and offscreen test runs with zero secondary GL-context hazards.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from source.mdl_read import GameModelLibrary, ParsedModel, game_model_library
from source.prop_catalog import AuditedPropEntry, audited_prop_catalog_entries, discover_vpk_static_props

_KIND_LABELS: dict[str, str] = {
    "tree": "Tree (large)",
    "tree_small": "Tree (small)",
    "bush": "Bush / Fern",
    "rock_large": "Rock (large)",
    "rock_medium": "Rock (medium)",
    "cliff_rock": "Cliff Rock",
}

_ECOLOGY_LABELS: dict[str, str] = {
    "temperate_canyon": "Temperate Canyon",
    "maritime_coast": "Maritime Coast",
    "tropical_archipelago": "Tropical Archipelago",
    "alpine_highlands": "Alpine Highlands",
    "arid_mesa": "Arid Mesa",
}


class PropModelPreview3DWidget(QWidget):
    """Interactive turntable 3D StudioMDL preview (pure QPainter + NumPy, cross-platform safe)."""

    _MAX_TRIS_DRAW = 1400

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(240, 240)
        self._entry: AuditedPropEntry | None = None
        self._parsed: ParsedModel | None = None
        self._tris: np.ndarray | None = None      # (T, 3, 3) centered float32 vertices
        self._tri_rgb: np.ndarray | None = None   # (T, 3) base uint8/float32 albedo
        self._tri_norm: np.ndarray | None = None  # (T, 3) unit face normals
        self._radius: float = 120.0
        self._yaw: float = 0.65
        self._pitch: float = 0.32
        self._drag_pos: QPointF | None = None

        self._turntable = QTimer(self)
        self._turntable.setInterval(45)
        self._turntable.timeout.connect(self._spin_step)
        self._turntable.start()

    def set_model(self, entry: AuditedPropEntry | None, parsed: ParsedModel | None) -> None:
        self._entry = entry
        self._parsed = parsed
        self._tris = None
        self._tri_rgb = None
        self._tri_norm = None
        self._radius = 120.0
        if parsed is not None and parsed.submeshes:
            self._prepare_mesh(parsed)
        self.update()

    def _prepare_mesh(self, parsed: ParsedModel) -> None:
        bmin = np.asarray(parsed.bounds_min, dtype=np.float32)
        bmax = np.asarray(parsed.bounds_max, dtype=np.float32)
        center = 0.5 * (bmin + bmax)
        extent = np.maximum(bmax - bmin, 1.0)
        self._radius = max(float(np.linalg.norm(extent)) * 0.5, 16.0)

        tri_chunks: list[np.ndarray] = []
        rgb_chunks: list[np.ndarray] = []
        for sub in parsed.submeshes:
            if sub.vertices.size == 0 or sub.indices.size < 3:
                continue
            idx = sub.indices[: (len(sub.indices) // 3) * 3].reshape(-1, 3)
            pos = sub.vertices[:, :3] - center
            tris = pos[idx]
            if sub.material.rgba is not None and sub.material.rgba.size >= 4:
                rgba = sub.material.rgba
                alpha = rgba[..., 3]
                opaque = alpha > 64
                if np.any(opaque):
                    mean_rgb = rgba[opaque, :3].mean(axis=0).astype(np.float32) / 255.0
                else:
                    mean_rgb = rgba[..., :3].mean(axis=0).astype(np.float32) / 255.0
            else:
                mean_rgb = np.asarray(sub.material.tint_rgb, dtype=np.float32)
            tri_chunks.append(tris)
            rgb_chunks.append(np.broadcast_to(mean_rgb, (len(tris), 3)).copy())

        if not tri_chunks:
            return
        all_tris = np.concatenate(tri_chunks, axis=0)
        all_rgb = np.concatenate(rgb_chunks, axis=0)
        if len(all_tris) > self._MAX_TRIS_DRAW:
            stride = max(1, len(all_tris) // self._MAX_TRIS_DRAW)
            all_tris = all_tris[::stride]
            all_rgb = all_rgb[::stride]
        e1 = all_tris[:, 1, :] - all_tris[:, 0, :]
        e2 = all_tris[:, 2, :] - all_tris[:, 0, :]
        normals = np.cross(e1, e2)
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(norms, 1e-6)
        self._tris = np.ascontiguousarray(all_tris, dtype=np.float32)
        self._tri_rgb = np.ascontiguousarray(all_rgb, dtype=np.float32)
        self._tri_norm = np.ascontiguousarray(normals, dtype=np.float32)

    def _spin_step(self) -> None:
        if self._drag_pos is None and self.isVisible():
            self._yaw = (self._yaw + 0.03) % math.tau
            self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.position()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._drag_pos is not None:
            delta = event.position() - self._drag_pos
            self._drag_pos = event.position()
            self._yaw = (self._yaw + float(delta.x()) * 0.014) % math.tau
            self._pitch = max(-1.1, min(1.25, self._pitch + float(delta.y()) * 0.012))
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._drag_pos = None
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        painter.fillRect(0, 0, w, h, QColor("#16191f"))
        painter.setPen(QPen(QColor("#2c313b"), 1.0))
        painter.drawRect(0, 0, w - 1, h - 1)

        if self._tris is not None and self._tri_rgb is not None and self._tri_norm is not None:
            self._draw_mesh(painter, w, h)
        elif self._entry is not None:
            self._draw_fallback_silhouette(painter, w, h, self._entry)
        else:
            painter.setPen(QColor("#7d8796"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Select a prop model")
        painter.end()

    def _draw_mesh(self, painter: QPainter, w: int, h: int) -> None:
        assert self._tris is not None and self._tri_rgb is not None and self._tri_norm is not None
        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)

        # Rotate around Z (yaw), then tilt X (pitch); Source Z is up.
        v = self._tris
        x1 = v[..., 0] * cy - v[..., 1] * sy
        y1 = v[..., 0] * sy + v[..., 1] * cy
        z1 = v[..., 2]

        # Camera looks along +Y; screen X = x1, screen Y = -(z1*cp - y1*sp), depth = y1*cp + z1*sp
        sx = x1
        sy_3d = z1 * cp - y1 * sp
        depth = y1 * cp + z1 * sp

        cam_dist = self._radius * 2.85
        scale = min(w, h) * 0.42 / max(self._radius, 1.0)
        persp = cam_dist / np.maximum(cam_dist - depth, self._radius * 0.35)
        px = w * 0.5 + sx * scale * persp
        py = h * 0.54 - sy_3d * scale * persp

        # Rotate normals by yaw for directional lighting.
        n = self._tri_norm
        nx = n[:, 0] * cy - n[:, 1] * sy
        ny = n[:, 0] * sy + n[:, 1] * cy
        nz = n[:, 2]
        ndl = np.abs(nx * 0.45 - ny * 0.48 + nz * 0.75)
        shade = np.clip(0.42 + 0.68 * ndl, 0.25, 1.12)

        order = np.argsort(depth.mean(axis=1))
        painter.setPen(Qt.PenStyle.NoPen)
        for idx in order:
            rgb = np.clip(self._tri_rgb[idx] * shade[idx] * 255.0, 0.0, 255.0).astype(np.uint8)
            painter.setBrush(QBrush(QColor(int(rgb[0]), int(rgb[1]), int(rgb[2]))))
            poly = QPolygonF(
                (
                    QPointF(float(px[idx, 0]), float(py[idx, 0])),
                    QPointF(float(px[idx, 1]), float(py[idx, 1])),
                    QPointF(float(px[idx, 2]), float(py[idx, 2])),
                )
            )
            painter.drawPolygon(poly)

        painter.setPen(QColor("#8c96a6"))
        painter.drawText(8, h - 8, "Drag to orbit 3D preview")

    def _draw_fallback_silhouette(self, painter: QPainter, w: int, h: int, entry: AuditedPropEntry) -> None:
        cx, cy = w * 0.5, h * 0.55
        if entry.kind_id in ("tree", "tree_small"):
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor("#6e4f35")))
            painter.drawRect(int(cx - 8), int(cy + 10), 16, 48)
            painter.setBrush(QBrush(QColor("#3c8c4a")))
            painter.drawEllipse(QPointF(cx, cy - 16), 46 if entry.kind_id == "tree" else 34, 48)
        elif entry.kind_id == "bush":
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor("#52a858")))
            painter.drawEllipse(QPointF(cx - 18, cy + 12), 26, 20)
            painter.drawEllipse(QPointF(cx + 16, cy + 14), 24, 18)
            painter.drawEllipse(QPointF(cx, cy), 30, 22)
        else:
            painter.setPen(QPen(QColor("#75685a"), 1.5))
            painter.setBrush(QBrush(QColor("#8c7c6a")))
            poly = QPolygonF(
                [
                    QPointF(cx - 52, cy + 36),
                    QPointF(cx - 38, cy - 18),
                    QPointF(cx + 4, cy - 36),
                    QPointF(cx + 48, cy - 8),
                    QPointF(cx + 54, cy + 36),
                ]
            )
            painter.drawPolygon(poly)
        painter.setPen(QColor("#8c96a6"))
        painter.drawText(
            8,
            h - 10,
            "Set Empires Game Folder for live VPK 3D mesh preview",
        )


class PropPickerDialog(QDialog):
    """Searchable 3D VPK prop browser over all audited Empires static-prop catalog models."""

    def __init__(
        self,
        *,
        current_model_path: str | None = None,
        current_kind_id: str | None = None,
        game_dir: str | Path | None = None,
        entries: tuple[AuditedPropEntry, ...] | None = None,
        multi_select: bool = False,
        allow_auto_button: bool = True,
        include_cliff_with_large_rock: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Choose Audited 3D Prop Model" + ("s" if multi_select else ""))
        self.resize(760, 500)
        self._base_entries = entries if entries is not None else audited_prop_catalog_entries()
        self._entries = self._base_entries
        self._vpk_extra_entries: tuple[AuditedPropEntry, ...] | None = None
        self._game_dir = Path(game_dir) if game_dir is not None else None
        self._multi_select = bool(multi_select)
        self._include_cliff_with_large_rock = bool(include_cliff_with_large_rock)
        self._model_lib: GameModelLibrary | None = None
        if self._game_dir is not None:
            try:
                self._model_lib = game_model_library(self._game_dir, max_texture_px=256)
            except Exception:
                self._model_lib = None
        self._selected_entry: AuditedPropEntry | None = None
        self._selected_entries: tuple[AuditedPropEntry, ...] = ()
        self._use_auto_default: bool = False
        self._initial_model = (
            current_model_path.strip().replace("\\", "/").lstrip("/").lower() if current_model_path else None
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 10)
        outer.setSpacing(8)

        filter_row = QHBoxLayout()
        self.search_edit = QLineEdit(self)
        self.search_edit.setPlaceholderText("Search audited props (e.g. pine, fir, poplar, palm, fern, rockcliff)…")
        self.kind_combo = QComboBox(self)
        self.kind_combo.addItem("All kinds", None)
        for kind_id, label in _KIND_LABELS.items():
            self.kind_combo.addItem(label, kind_id)
        if current_kind_id and self._initial_model is None:
            idx = self.kind_combo.findData(current_kind_id)
            if idx >= 0:
                self.kind_combo.setCurrentIndex(idx)

        self.ecology_combo = QComboBox(self)
        self.ecology_combo.addItem("All biomes", None)
        for eco_key, label in _ECOLOGY_LABELS.items():
            self.ecology_combo.addItem(label, eco_key)

        filter_row.addWidget(self.search_edit, 1)
        filter_row.addWidget(self.kind_combo, 0)
        filter_row.addWidget(self.ecology_combo, 0)
        outer.addLayout(filter_row)

        self.vpk_all_checkbox = QCheckBox("Show all verified VPK static props", self)
        self.vpk_all_checkbox.setToolTip(
            "Scan the configured Empires VPKs for additional $staticprop MDL models (banned broken models remain excluded)."
        )
        self.vpk_all_checkbox.setEnabled(self._game_dir is not None)
        self.vpk_all_checkbox.toggled.connect(self._on_vpk_scan_toggled)
        outer.addWidget(self.vpk_all_checkbox)

        self.status_label = QLabel(self)
        self.status_label.setObjectName("hintLabel")
        outer.addWidget(self.status_label)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.list_widget = QListWidget(splitter)
        self.list_widget.setSpacing(2)
        self.list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_widget.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        if self._multi_select:
            self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)

        preview_panel = QWidget(splitter)
        p_layout = QVBoxLayout(preview_panel)
        p_layout.setContentsMargins(6, 0, 0, 0)
        p_layout.setSpacing(6)
        self.preview_3d = PropModelPreview3DWidget(preview_panel)
        p_layout.addWidget(self.preview_3d, 1)
        self.details_label = QLabel("", preview_panel)
        self.details_label.setObjectName("hintLabel")
        self.details_label.setWordWrap(True)
        p_layout.addWidget(self.details_label, 0)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        outer.addWidget(splitter, 1)

        footer = QHBoxLayout()
        self.auto_button = QPushButton("Use Auto (Biome Default)", self)
        self.auto_button.setToolTip("Clear explicit model pin so props automatically follow the active biome catalog.")
        self.auto_button.clicked.connect(self._accept_auto)
        self.auto_button.setVisible(bool(allow_auto_button))
        footer.addWidget(self.auto_button, 0)
        footer.addStretch(1)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        self.buttons.accepted.connect(self._accept_current)
        self.buttons.rejected.connect(self.reject)
        footer.addWidget(self.buttons, 0)
        outer.addLayout(footer)

        self.search_edit.textChanged.connect(self._rebuild_list)
        self.kind_combo.currentIndexChanged.connect(self._rebuild_list)
        self.ecology_combo.currentIndexChanged.connect(self._rebuild_list)
        self.list_widget.currentItemChanged.connect(self._on_current_changed)
        self.list_widget.itemDoubleClicked.connect(lambda _item: self._accept_current())

        self._rebuild_list()

    def _on_vpk_scan_toggled(self, checked: bool) -> None:
        if checked and self._game_dir is not None:
            if self._vpk_extra_entries is None:
                self._vpk_extra_entries = discover_vpk_static_props(self._game_dir)
            self._entries = self._base_entries + self._vpk_extra_entries
        else:
            self._entries = self._base_entries
        self._rebuild_list()

    @property
    def selected_entry(self) -> AuditedPropEntry | None:
        return None if self._use_auto_default else self._selected_entry

    @property
    def selected_entries(self) -> tuple[AuditedPropEntry, ...]:
        if self._use_auto_default:
            return ()
        if self._selected_entries:
            return self._selected_entries
        return (self._selected_entry,) if self._selected_entry is not None else ()

    @property
    def selected_model_path(self) -> str | None:
        return None if self._use_auto_default or self._selected_entry is None else self._selected_entry.model_path

    @property
    def selected_model_paths(self) -> tuple[str, ...]:
        out: list[str] = []
        for entry in self.selected_entries:
            if entry.model_path not in out:
                out.append(entry.model_path)
        return tuple(out)

    @property
    def selected_kind_id(self) -> str | None:
        if self._use_auto_default or self._selected_entry is None:
            return None
        kind_filter = self.kind_combo.currentData()
        allowed = self._selected_entry.kind_ids or (self._selected_entry.kind_id,)
        if kind_filter is not None and kind_filter in allowed:
            return str(kind_filter)
        return self._selected_entry.kind_id

    @property
    def cleared_to_auto(self) -> bool:
        return self._use_auto_default

    def _filtered_entries(self) -> list[AuditedPropEntry]:
        needle = self.search_edit.text().strip().lower()
        kind_filter = self.kind_combo.currentData()
        eco_filter = self.ecology_combo.currentData()
        out: list[AuditedPropEntry] = []
        for entry in self._entries:
            allowed_kinds = entry.kind_ids or (entry.kind_id,)
            if kind_filter is not None:
                matches_kind = kind_filter in allowed_kinds or (
                    self._include_cliff_with_large_rock
                    and kind_filter == "rock_large"
                    and "cliff_rock" in allowed_kinds
                )
                if not matches_kind:
                    continue
            if eco_filter is not None and eco_filter not in entry.ecologies:
                continue
            if needle:
                skin_tag = (
                    "skin 2 sandstone"
                    if entry.skin == 2
                    else ("skin 3 granite" if entry.skin == 3 else f"skin {entry.skin}")
                )
                hay = f"{entry.display_name} {entry.model_path} {' '.join(allowed_kinds)} {' '.join(entry.ecologies)} {skin_tag}".lower()
                tokens = [tok for tok in needle.split() if tok]
                if any(tok not in hay for tok in tokens):
                    continue
            out.append(entry)
        return out

    def _rebuild_list(self) -> None:
        self.list_widget.clear()
        filtered = self._filtered_entries()
        self.status_label.setText(
            f"Showing {len(filtered)} of {len(self._entries)} VPK-audited static props "
            "(broken/unlit/black-foliage models automatically excluded)."
        )
        select_row = 0 if filtered else -1
        for row, entry in enumerate(filtered):
            kind_lbl = _KIND_LABELS.get(entry.kind_id, entry.kind_id)
            ecos = ", ".join(_ECOLOGY_LABELS.get(e, e) for e in entry.ecologies)
            text = f"{entry.display_name}  [{kind_lbl}]\n{entry.model_path} · {ecos}"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, entry)
            self.list_widget.addItem(item)
            if self._initial_model and entry.model_path == self._initial_model:
                select_row = row
        if select_row >= 0:
            self.list_widget.setCurrentRow(select_row)
        else:
            self._selected_entry = None
            self.preview_3d.set_model(None, None)
            self.details_label.setText("No matching audited models.")

    def _on_current_changed(self, current: QListWidgetItem | None, _prev: QListWidgetItem | None) -> None:
        if current is None:
            self._selected_entry = None
            self.preview_3d.set_model(None, None)
            self.details_label.setText("")
            return
        entry = current.data(Qt.ItemDataRole.UserRole)
        if not isinstance(entry, AuditedPropEntry):
            return
        self._selected_entry = entry
        parsed: ParsedModel | None = None
        if self._model_lib is not None:
            try:
                parsed = self._model_lib.load_model(entry.model_path, skin=entry.skin)
            except Exception:
                parsed = None
        self.preview_3d.set_model(entry, parsed)

        size_str = ""
        if parsed is not None:
            dx = parsed.bounds_max[0] - parsed.bounds_min[0]
            dy = parsed.bounds_max[1] - parsed.bounds_min[1]
            dz = parsed.bounds_max[2] - parsed.bounds_min[2]
            size_str = f"\nHull: {dx:.0f} × {dy:.0f} × {dz:.0f} HU"
        solid_str = "Solid (VPhysics)" if entry.collides else "Non-solid (pass-through)"
        foliage_str = " · Foliage VRAD-safe" if entry.is_foliage else ""
        self.details_label.setText(
            f"<b>{entry.display_name}</b><br>"
            f"<code>{entry.model_path}</code><br>"
            f"Kind: {_KIND_LABELS.get(entry.kind_id, entry.kind_id)} · Skin: {entry.skin} · "
            f"Footprint: {entry.footprint_radius_hu:.0f} HU<br>"
            f"{solid_str}{foliage_str}{size_str.replace(chr(10), '<br>')}"
        )

    def _accept_auto(self) -> None:
        self._use_auto_default = True
        self._selected_entries = ()
        self.accept()

    def _accept_current(self) -> None:
        if self._multi_select:
            picked: list[AuditedPropEntry] = []
            for item in self.list_widget.selectedItems():
                entry = item.data(Qt.ItemDataRole.UserRole)
                if isinstance(entry, AuditedPropEntry):
                    picked.append(entry)
            if not picked and self._selected_entry is not None:
                picked.append(self._selected_entry)
            if not picked:
                return
            self._selected_entries = tuple(picked)
            self._selected_entry = picked[0]
            self._use_auto_default = False
            self.accept()
            return
        if self._selected_entry is None:
            return
        self._selected_entries = (self._selected_entry,)
        self._use_auto_default = False
        self.accept()


__all__ = ["PropModelPreview3DWidget", "PropPickerDialog"]
