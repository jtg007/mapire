"""Qt dialog for importing a compiled Source ``.bsp`` into non-destructive VMF overlay mode.

Contains pure Qt widgets and plain DTOs with zero ``source.*`` or ``tools.*`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


@dataclass(frozen=True)
class BspImportSelection:
    """Plain user selections returned by :class:`BspImportDialog`."""

    bsp_path: Path
    output_vmf_path: Path
    fix_cubemap_textures: bool = True
    restore_tool_materials: bool = True
    separate_func_detail: bool = True
    merge_touching_func_detail: bool = True
    include_displacements: bool = True
    include_static_props: bool = True
    include_overlays: bool = True
    include_cubemaps: bool = True
    include_areaportals_and_occluders: bool = True
    extract_pakfile_assets: bool = True

    def to_import_kwargs(self) -> dict[str, object]:
        return {
            "output_vmf_path": self.output_vmf_path,
            "fix_cubemap_textures": self.fix_cubemap_textures,
            "restore_tool_materials": self.restore_tool_materials,
            "separate_func_detail": self.separate_func_detail,
            "merge_touching_func_detail": self.merge_touching_func_detail,
            "include_displacements": self.include_displacements,
            "include_static_props": self.include_static_props,
            "include_overlays": self.include_overlays,
            "include_cubemaps": self.include_cubemaps,
            "include_areaportals_and_occluders": self.include_areaportals_and_occluders,
            "extract_pakfile_assets": self.extract_pakfile_assets,
        }


class BspImportDialog(QDialog):
    """Configure BSP → VMF decompilation options before opening in non-destructive VMF mode."""

    def __init__(
        self,
        *,
        suggest_output_vmf: Callable[[Path], Path],
        initial_bsp_path: Path | None = None,
        default_browse_dir: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Import Source BSP Scene (Decompile → Non-Destructive VMF)")
        self.setMinimumWidth(560)
        self._suggest_output_vmf = suggest_output_vmf
        self._default_browse_dir = default_browse_dir
        self._user_edited_output = False
        self._selection: BspImportSelection | None = None

        root = QVBoxLayout(self)
        root.setSpacing(10)

        intro = QLabel(
            "Decompiles a compiled Source <b>.bsp</b> into a clean, read-only base <b>.vmf</b> "
            "(brushes, displacements, entities, I/O, static props, overlays, cubemaps, areaportals &amp; occluders) "
            "and opens it in Mapire's non-destructive VMF overlay editor. "
            "Your original <b>.bsp</b> is never modified; edits save to <code>*.mapire.json</code>.",
            self,
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        paths_box = QGroupBox("Files", self)
        form = QFormLayout(paths_box)

        bsp_row = QHBoxLayout()
        self.bsp_edit = QLineEdit(self)
        self.bsp_edit.setPlaceholderText("Select compiled Source map (.bsp)…")
        self.bsp_browse_btn = QPushButton("Browse…", self)
        self.bsp_browse_btn.clicked.connect(self._browse_bsp)
        bsp_row.addWidget(self.bsp_edit, 1)
        bsp_row.addWidget(self.bsp_browse_btn)
        form.addRow("Source BSP:", bsp_row)

        vmf_row = QHBoxLayout()
        self.vmf_edit = QLineEdit(self)
        self.vmf_edit.setPlaceholderText("Decompiled base VMF path (.vmf)…")
        self.vmf_edit.textEdited.connect(self._on_output_manually_edited)
        self.vmf_browse_btn = QPushButton("Browse…", self)
        self.vmf_browse_btn.clicked.connect(self._browse_vmf)
        vmf_row.addWidget(self.vmf_edit, 1)
        vmf_row.addWidget(self.vmf_browse_btn)
        form.addRow("Decompiled VMF:", vmf_row)
        root.addWidget(paths_box)

        opts_box = QGroupBox("Decompilation Accuracy Options", self)
        opts_layout = QVBoxLayout(opts_box)

        self.fix_cubemap_chk = QCheckBox(
            "Restore cubemap-patched materials (maps/<map>/<mat>_x_y_z → original material)",
            self,
        )
        self.fix_cubemap_chk.setChecked(True)
        opts_layout.addWidget(self.fix_cubemap_chk)

        self.restore_tools_chk = QCheckBox(
            "Restore tool textures from brush contents (playerclip, clip, trigger, ladder, areaportal)",
            self,
        )
        self.restore_tools_chk.setChecked(True)
        opts_layout.addWidget(self.restore_tools_chk)

        self.separate_detail_chk = QCheckBox(
            "Separate detail brushes into func_detail entities (keeps clip/water/skybox in worldspawn)",
            self,
        )
        self.separate_detail_chk.setChecked(True)
        self.separate_detail_chk.toggled.connect(self._sync_detail_merge_enabled)
        opts_layout.addWidget(self.separate_detail_chk)

        self.merge_detail_chk = QCheckBox(
            "Group touching func_detail brushes into clean logical entities",
            self,
        )
        self.merge_detail_chk.setChecked(True)
        opts_layout.addWidget(self.merge_detail_chk)

        self.include_lumps_chk = QCheckBox(
            "Include displacements, static props, overlays, cubemaps, areaportals & occluders",
            self,
        )
        self.include_lumps_chk.setChecked(True)
        opts_layout.addWidget(self.include_lumps_chk)

        self.extract_pak_chk = QCheckBox(
            "Extract custom BSP pakfile assets to <map>_assets/ beside the VMF (recommended for recompile)",
            self,
        )
        self.extract_pak_chk.setChecked(True)
        self.extract_pak_chk.setToolTip(
            "Extracts genuine custom textures, skyboxes, models & sounds from the source .bsp pakfile "
            "(skipping auto-generated cubemap/WVT patches) so VBSP/VRAD and BSP packing preserve them on recompile."
        )
        opts_layout.addWidget(self.extract_pak_chk)
        root.addWidget(opts_box)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            self,
        )
        ok_btn = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText("Decompile && Open")
        self.buttons.accepted.connect(self._on_accept)
        self.buttons.rejected.connect(self.reject)
        root.addWidget(self.buttons)

        if initial_bsp_path is not None:
            self._set_bsp_path(Path(initial_bsp_path))

    @property
    def selection(self) -> BspImportSelection | None:
        return self._selection

    def _sync_detail_merge_enabled(self, checked: bool) -> None:
        self.merge_detail_chk.setEnabled(bool(checked))

    def _on_output_manually_edited(self, _text: str) -> None:
        self._user_edited_output = True

    def _set_bsp_path(self, path: Path) -> None:
        self.bsp_edit.setText(str(path))
        if not self._user_edited_output or not self.vmf_edit.text().strip():
            suggested = self._suggest_output_vmf(path)
            self.vmf_edit.setText(str(suggested))
            self._user_edited_output = False

    def _browse_bsp(self) -> None:
        cur = self.bsp_edit.text().strip()
        if cur:
            start = str(Path(cur).parent)
        elif self._default_browse_dir is not None and self._default_browse_dir.is_dir():
            start = str(self._default_browse_dir)
        else:
            start = ""
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Select Compiled Source BSP Map",
            start,
            "Source BSP Maps (*.bsp);;All Files (*)",
        )
        if selected:
            self._set_bsp_path(Path(selected))

    def _browse_vmf(self) -> None:
        cur = self.vmf_edit.text().strip()
        start = cur if cur else (str(self._default_browse_dir) if self._default_browse_dir else "")
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Choose Decompiled Base VMF Output Path",
            start,
            "Valve Map Files (*.vmf)",
        )
        if selected:
            out = Path(selected)
            if out.suffix.lower() != ".vmf":
                out = out.with_suffix(".vmf")
            self.vmf_edit.setText(str(out))
            self._user_edited_output = True

    def _on_accept(self) -> None:
        bsp_text = self.bsp_edit.text().strip()
        vmf_text = self.vmf_edit.text().strip()
        if not bsp_text:
            QMessageBox.warning(self, "Missing BSP file", "Please select a source .bsp file to import.")
            return
        bsp_path = Path(bsp_text)
        if not bsp_path.is_file():
            QMessageBox.warning(self, "BSP not found", f"Source BSP file does not exist:\n{bsp_path}")
            return
        vmf_path = Path(vmf_text) if vmf_text else self._suggest_output_vmf(bsp_path)
        if vmf_path.suffix.lower() != ".vmf":
            vmf_path = vmf_path.with_suffix(".vmf")
        try:
            same_file = vmf_path.resolve() == bsp_path.resolve()
        except OSError as exc:
            QMessageBox.warning(self, "Invalid output path", f"Output VMF path is not valid:\n{exc}")
            return
        if same_file:
            QMessageBox.warning(self, "Invalid output path", "Output VMF path must differ from the source BSP.")
            return
        inc_all = self.include_lumps_chk.isChecked()
        self._selection = BspImportSelection(
            bsp_path=bsp_path,
            output_vmf_path=vmf_path,
            fix_cubemap_textures=self.fix_cubemap_chk.isChecked(),
            restore_tool_materials=self.restore_tools_chk.isChecked(),
            separate_func_detail=self.separate_detail_chk.isChecked(),
            merge_touching_func_detail=self.merge_detail_chk.isChecked() and self.separate_detail_chk.isChecked(),
            include_displacements=inc_all,
            include_static_props=inc_all,
            include_overlays=inc_all,
            include_cubemaps=inc_all,
            include_areaportals_and_occluders=inc_all,
            extract_pakfile_assets=self.extract_pak_chk.isChecked(),
        )
        self.accept()


def prompt_bsp_import_dialog(
    parent: QWidget,
    *,
    suggest_output_vmf: Callable[[Path], Path],
    initial_bsp_path: Path | None = None,
    game_dir: Path | None = None,
    project_dir: Path | None = None,
) -> BspImportSelection | None:
    """Show :class:`BspImportDialog` modally and return the confirmed selection or ``None``."""
    browse_dir: Path | None = None
    if game_dir is not None and (game_dir / "maps").is_dir():
        browse_dir = game_dir / "maps"
    elif project_dir is not None and project_dir.is_dir():
        browse_dir = project_dir
    dlg = BspImportDialog(
        suggest_output_vmf=suggest_output_vmf,
        initial_bsp_path=initial_bsp_path,
        default_browse_dir=browse_dir,
        parent=parent,
    )
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    return dlg.selection


def prompt_open_source_map_path(parent: QWidget, *, project_dir: Path | None = None) -> Path | None:
    """Open a file chooser accepting both ``.vmf`` and ``.bsp`` source maps."""
    start_dir = str(project_dir) if project_dir is not None and project_dir.is_dir() else ""
    selected, _ = QFileDialog.getOpenFileName(
        parent,
        "Open Source Map (Non-Destructive Overlay)",
        start_dir,
        "Source Maps (*.vmf *.bsp);;Valve Map Files (*.vmf);;Compiled BSP Maps (*.bsp);;All Files (*)",
    )
    return Path(selected) if selected else None


__all__ = [
    "BspImportDialog",
    "BspImportSelection",
    "prompt_bsp_import_dialog",
    "prompt_open_source_map_path",
]
