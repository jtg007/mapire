//! Cross-platform native OS file dialogs (`rfd` — Windows COM / Linux XDG Portal + Zenity)
//! and Drag-&-Drop path resolution / viewport drop-zone overlay.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use egui::{Align2, Color32, FontId, Order, Rect, Stroke, StrokeKind, pos2, vec2};
use omni_session::{CustomHeightmapGrid, Session, load_custom_heightmap_from_path};

use crate::gui::i18n::{Lang, UiStrings};
use crate::gui::theme;

/// Resolved target produced by picking or dropping a path onto Omni.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenTarget {
    VmfFile(PathBuf),
    ProjectDir(PathBuf),
}

/// Native OS dialog flow dispatched off the UI thread.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileDialogKind {
    OpenFile,
    OpenProjectFolder,
    SaveProjectAs { suggested_name: String },
    ExportVmf { suggested_name: String },
    ExportHeightmap,
}

/// Non-blocking result delivered back to [`StudioHost`] once the native dialog closes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileDialogOutcome {
    pub kind: FileDialogKind,
    pub selected: Option<PathBuf>,
}

/// Non-blocking result delivered back to [`StudioHost`] once a native dialog / decode finishes.
#[derive(Debug, Clone, PartialEq)]
pub enum DialogOutcome {
    Path(FileDialogOutcome),
    HeightmapLoaded {
        path: PathBuf,
        result: Result<CustomHeightmapGrid, String>,
    },
    Cancelled,
}

/// Manages non-blocking native file dialogs and remembers the user's last working folder.
#[derive(Default)]
pub struct FileDialogController {
    rx: Option<mpsc::Receiver<DialogOutcome>>,
    last_dir: Option<PathBuf>,
}

impl FileDialogController {
    pub fn is_busy(&self) -> bool {
        self.rx.is_some()
    }

    pub fn last_dir(&self) -> Option<&Path> {
        self.last_dir.as_deref()
    }

    /// Remembers the container folder for `path`, climbing out of `.mapire` project bundles so
    /// subsequent Save As / Export dialogs never default to writing inside an existing `.mapire/`.
    pub fn remember_path(&mut self, path: &Path) {
        let mut dir = if is_map_toml_file(path) {
            let proj_dir = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            proj_dir
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(proj_dir)
        } else if path.is_dir() {
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(path)
        } else {
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
        };
        if is_project_bundle_dir(dir)
            && let Some(parent) = dir.parent().filter(|p| !p.as_os_str().is_empty())
        {
            dir = parent;
        }
        if !dir.as_os_str().is_empty() && dir.is_dir() {
            self.last_dir = Some(dir.to_path_buf());
        }
    }

    /// Spawns a native OS file dialog on a background thread so rendering & MCP IPC stay live.
    /// Returns `false` if another dialog is already open.
    pub fn spawn(
        &mut self,
        kind: FileDialogKind,
        preferred_dir: Option<&Path>,
        lang: Lang,
    ) -> bool {
        if self.rx.is_some() {
            return false;
        }
        let start_dir = preferred_dir
            .filter(|p| p.is_dir())
            .map(Path::to_path_buf)
            .or_else(|| self.last_dir.clone().filter(|p| p.is_dir()));

        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        thread::spawn(move || {
            let selected = run_native_dialog(&kind, start_dir.as_deref(), lang);
            let _ = tx.send(DialogOutcome::Path(FileDialogOutcome { kind, selected }));
        });
        true
    }

    /// Spawns a native heightmap picker and decodes the selected PNG/PGM/RAW off the UI thread.
    pub fn spawn_open_heightmap_dialog(
        &mut self,
        preferred_dir: Option<&Path>,
        lang: Lang,
    ) -> bool {
        if self.rx.is_some() {
            return false;
        }
        let start_dir = preferred_dir
            .filter(|p| p.is_dir())
            .map(Path::to_path_buf)
            .or_else(|| self.last_dir.clone().filter(|p| p.is_dir()));
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        thread::spawn(move || {
            let mut dlg = rfd::FileDialog::new();
            if let Some(dir) = start_dir.as_deref() {
                dlg = dlg.set_directory(dir);
            }
            let (title, filter_lbl) = match lang {
                Lang::De => (
                    "Heightmap laden (PNG / PGM / R16 / RAW)",
                    "Heightmaps (png, pgm, r16, raw)",
                ),
                Lang::En => (
                    "Load Heightmap (PNG / PGM / R16 / RAW)",
                    "Heightmaps (png, pgm, r16, raw)",
                ),
            };
            let outcome = match dlg
                .set_title(title)
                .add_filter(
                    filter_lbl,
                    &["png", "PNG", "pgm", "PGM", "r16", "R16", "raw", "RAW"],
                )
                .pick_file()
            {
                Some(path) => {
                    let result =
                        load_custom_heightmap_from_path(&path).map_err(|err| err.to_string());
                    DialogOutcome::HeightmapLoaded { path, result }
                }
                None => DialogOutcome::Cancelled,
            };
            let _ = tx.send(outcome);
        });
        true
    }

    /// Polls for a completed dialog outcome without blocking the frame loop.
    pub fn poll(&mut self) -> Option<DialogOutcome> {
        let rx = self.rx.as_ref()?;
        match rx.try_recv() {
            Ok(outcome) => {
                self.rx = None;
                match &outcome {
                    DialogOutcome::Path(FileDialogOutcome {
                        selected: Some(path),
                        ..
                    })
                    | DialogOutcome::HeightmapLoaded {
                        path,
                        result: Ok(_),
                    } => self.remember_path(path),
                    _ => {}
                }
                Some(outcome)
            }
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.rx = None;
                None
            }
        }
    }
}

fn run_native_dialog(
    kind: &FileDialogKind,
    start_dir: Option<&Path>,
    lang: Lang,
) -> Option<PathBuf> {
    let mut dlg = rfd::FileDialog::new();
    if let Some(dir) = start_dir {
        dlg = dlg.set_directory(dir);
    }

    match kind {
        FileDialogKind::OpenFile => {
            let (title, all_map, proj_lbl, all_files) = match lang {
                Lang::De => (
                    "VMF-Datei oder Mapire-Projekt öffnen",
                    "Source VMF / Mapire (map.toml)",
                    "Mapire-Projekt (map.toml)",
                    "Alle Dateien (*)",
                ),
                Lang::En => (
                    "Open Source VMF or Mapire Project",
                    "Source VMF / Mapire (map.toml)",
                    "Mapire Project (map.toml)",
                    "All Files (*)",
                ),
            };
            dlg.set_title(title)
                .add_filter(all_map, &["vmf", "VMF", "toml", "TOML"])
                .add_filter("Source VMF (*.vmf)", &["vmf", "VMF"])
                .add_filter(proj_lbl, &["toml", "TOML"])
                .add_filter(all_files, &["*"])
                .pick_file()
        }
        FileDialogKind::OpenProjectFolder => {
            let title = match lang {
                Lang::De => ".mapire-Projektordner öffnen",
                Lang::En => "Open .mapire Project Folder",
            };
            dlg.set_title(title).pick_folder()
        }
        FileDialogKind::SaveProjectAs { suggested_name } => {
            let (title, filter) = match lang {
                Lang::De => (
                    "Mapire-Projekt speichern unter (.mapire)",
                    "Mapire-Projekt (*.mapire)",
                ),
                Lang::En => (
                    "Save Mapire Project As (.mapire)",
                    "Mapire Project (*.mapire)",
                ),
            };
            dlg.set_title(title)
                .set_file_name(suggested_name)
                .add_filter(filter, &["mapire"])
                .save_file()
        }
        FileDialogKind::ExportVmf { suggested_name } => {
            let title = match lang {
                Lang::De => "Source 2013 VMF exportieren",
                Lang::En => "Export Source 2013 VMF",
            };
            dlg.set_title(title)
                .set_file_name(suggested_name)
                .add_filter("Source VMF (*.vmf)", &["vmf"])
                .save_file()
        }
        FileDialogKind::ExportHeightmap => {
            let (title, name) = match lang {
                Lang::De => ("Gelände als Bild speichern", "gelaende.pgm"),
                Lang::En => ("Save terrain as picture", "terrain.pgm"),
            };
            dlg.set_title(title)
                .set_file_name(name)
                .add_filter("Heightmap (*.pgm)", &["pgm"])
                .save_file()
        }
    }
}

/// Classifies a dropped or picked path into either a `.vmf` file or a `.mapire` project directory.
pub fn resolve_open_target(path: &Path) -> Result<OpenTarget, String> {
    if !path.exists() {
        return Err(format!("Path does not exist: {}", path.display()));
    }
    if path.is_dir() {
        if path.join("map.toml").is_file() {
            return Ok(OpenTarget::ProjectDir(path.to_path_buf()));
        }
        return Err(format!(
            "Folder `{}` is not a Mapire project (missing map.toml)",
            path.display()
        ));
    }
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("vmf"))
    {
        return Ok(OpenTarget::VmfFile(path.to_path_buf()));
    }
    if is_map_toml_file(path) {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        return Ok(OpenTarget::ProjectDir(dir.to_path_buf()));
    }
    Err(format!(
        "Unsupported file `{}` — open or drop a .vmf file or .mapire project folder",
        path.display()
    ))
}

/// Fast check used to style the live Drag-&-Drop hover overlay before the user releases the mouse.
pub fn is_supported_drop_path(path: &Path) -> bool {
    if path.is_dir() {
        return path.join("map.toml").is_file();
    }
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("vmf"))
    {
        return true;
    }
    is_map_toml_file(path)
}

/// Returns `true` if `target_dir` lies strictly inside an existing `.mapire` project ancestor
/// (preventing accidental nested `.mapire/.mapire` bundles).
pub fn has_project_ancestor(target_dir: &Path) -> bool {
    let mut cur = target_dir.parent();
    while let Some(anc) = cur {
        if anc.as_os_str().is_empty() {
            break;
        }
        if anc.join("map.toml").is_file() {
            return true;
        }
        cur = anc.parent();
    }
    false
}

/// Normalizes a chosen Save-Project destination to a `.mapire` directory path without clobbering
/// dots in map names (e.g. `emp_canyon_v1.2` -> `emp_canyon_v1.2.mapire`).
pub fn normalize_save_project_path(path: PathBuf) -> PathBuf {
    if is_map_toml_file(&path) {
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        return dir.to_path_buf();
    }
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("mapire"))
    {
        return path;
    }
    if path.is_dir() && path.join("map.toml").is_file() {
        return path;
    }
    append_extension_preserving_dots(path, ".mapire")
}

fn is_map_toml_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("map.toml"))
}

fn is_project_bundle_dir(path: &Path) -> bool {
    path.join("map.toml").is_file()
        || path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("mapire"))
}

/// Normalizes a chosen Export-VMF destination so it always ends in `.vmf`.
pub fn normalize_export_vmf_path(path: PathBuf) -> PathBuf {
    if path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("vmf"))
    {
        return path;
    }
    append_extension_preserving_dots(path, ".vmf")
}

fn append_extension_preserving_dots(path: PathBuf, dot_ext: &str) -> PathBuf {
    let mut os: OsString = path.into_os_string();
    os.push(dot_ext);
    PathBuf::from(os)
}

/// Computes a Windows- & Linux-safe suggested `.mapire` directory name for Save As.
pub fn suggest_project_filename(session: &Session) -> String {
    let base = sanitize_filename_stem(&session.overview().map_name);
    format!("{base}.mapire")
}

/// Computes a safe default `.vmf` export filename, automatically appending `_omni` if the map was
/// imported from a source `.vmf` of the same stem (preventing accidental overwrite guard hits).
pub fn suggest_export_vmf_name(session: &Session) -> String {
    let base = sanitize_filename_stem(&session.overview().map_name);
    let candidate = format!("{base}.vmf");
    if let Some(src) = session.source_vmf()
        && let Some(src_name) = src.file_name().and_then(|n| n.to_str())
        && src_name.eq_ignore_ascii_case(&candidate)
    {
        return format!("{base}_omni.vmf");
    }
    candidate
}

fn strip_suffix_ignore_ascii_case<'a>(s: &'a str, suffix: &str) -> &'a str {
    if s.len() >= suffix.len() && s[s.len() - suffix.len()..].eq_ignore_ascii_case(suffix) {
        &s[..s.len() - suffix.len()]
    } else {
        s
    }
}

fn is_windows_reserved_stem(stem: &str) -> bool {
    let base = stem.split('.').next().unwrap_or(stem);
    matches!(
        base.to_ascii_uppercase().as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    )
}

fn sanitize_filename_stem(raw: &str) -> String {
    let mut s = raw.trim();
    s = strip_suffix_ignore_ascii_case(s, ".mapire");
    s = strip_suffix_ignore_ascii_case(s, ".vmf");
    let cleaned: String = s
        .trim()
        .chars()
        .map(|c| {
            if matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect();
    let trimmed = cleaned.trim().trim_matches('.');
    if trimmed.is_empty() {
        "untitled".to_owned()
    } else if is_windows_reserved_stem(trimmed) {
        format!("_{trimmed}")
    } else {
        trimmed.to_owned()
    }
}

/// Paints a frosted Brenodi Drag-&-Drop overlay directly inside the viewport while hovering a file.
pub fn draw_drop_zone_overlay(ctx: &egui::Context, panel_rect: Rect, path: &Path, lang: Lang) {
    let supported = is_supported_drop_path(path);
    let s = UiStrings::for_lang(lang);
    let accent = if supported {
        theme::ACCENT
    } else {
        theme::WARN_TEXT
    };
    let border = if supported {
        theme::ACCENT
    } else {
        theme::WARN_BORDER
    };
    let display_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned)
        .unwrap_or_else(|| path.to_string_lossy().into_owned());
    let subtitle = if supported {
        s.drop_hint_open
    } else {
        s.drop_hint_unsupported
    };

    let painter = ctx
        .layer_painter(egui::LayerId::new(
            Order::Foreground,
            egui::Id::unique("omni_dnd_drop_zone"),
        ))
        .with_clip_rect(panel_rect);

    painter.rect_filled(
        panel_rect,
        0.0,
        Color32::from_rgba_unmultiplied(8, 12, 18, 178),
    );
    let inset = panel_rect.shrink(14.0);
    painter.rect(
        inset,
        theme::RADIUS_MD,
        Color32::TRANSPARENT,
        Stroke::new(2.0, border),
        StrokeKind::Inside,
    );

    let card_size = vec2(360.0_f32.min((panel_rect.width() - 48.0).max(220.0)), 86.0);
    let card_rect = Rect::from_center_size(panel_rect.center(), card_size);
    painter.rect(
        card_rect,
        theme::RADIUS_MD,
        theme::SURFACE_CARD,
        Stroke::new(1.5, border),
        StrokeKind::Inside,
    );
    painter.text(
        pos2(card_rect.center().x, card_rect.top() + 30.0),
        Align2::CENTER_CENTER,
        display_name,
        FontId::proportional(14.5),
        theme::TEXT_TITLE,
    );
    painter.text(
        pos2(card_rect.center().x, card_rect.bottom() - 26.0),
        Align2::CENTER_CENTER,
        subtitle,
        FontId::proportional(11.5),
        accent,
    );
}
