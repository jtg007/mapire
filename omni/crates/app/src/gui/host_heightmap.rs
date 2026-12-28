//! Heightmap actions of the landscape sheet: shape the terrain after a picture and save it as one.

use std::path::{Path, PathBuf};

use omni_session::HeightmapOptions;

use crate::gui::file_dialogs::FileDialogKind;
use crate::gui::i18n::Lang;
use crate::gui::workspace_host::StudioHost;

impl StudioHost {
    /// Folder in which the heightmap dialogs open.
    pub(crate) fn heightmap_folder(&self) -> Option<PathBuf> {
        let arc = self.backend().session();
        let sess = arc.lock().unwrap_or_else(|e| e.into_inner());
        let parent = |p: Option<&Path>| p.and_then(Path::parent).map(PathBuf::from);
        self.dialogs
            .last_dir()
            .map(PathBuf::from)
            .or_else(|| parent(sess.project_dir()))
            .or_else(|| parent(sess.source_vmf()))
    }

    pub(crate) fn exec_export_heightmap_dialog(&mut self) {
        let preferred = self.heightmap_folder();
        self.dialogs.spawn(
            FileDialogKind::ExportHeightmap,
            preferred.as_deref(),
            self.ui_state.lang,
        );
    }

    pub(crate) fn export_heightmap_to_path(&mut self, path: &Path) {
        let de = self.ui_state.lang == Lang::De;
        let path = path.with_extension("pgm");
        let arc = self.backend().session();
        let result = arc
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .export_heightmap(&path);
        match result {
            Ok(s) => {
                let ([w, h], low, high) = (s.points, s.min_z, s.max_z);
                let file = path.display();
                self.ui_state.compile_log.push(if de {
                    format!("Gelände gespeichert: {file} ({w}x{h}, Höhe {low:.0} bis {high:.0} HU)")
                } else {
                    format!("Terrain saved: {file} ({w}x{h}, height {low:.0} to {high:.0} HU)")
                });
            }
            Err(err) => self.heightmap_failed(&err.to_string()),
        }
    }

    pub(crate) fn exec_reshape_terrain(&mut self) {
        let de = self.ui_state.lang == Lang::De;
        let landscape = &self.ui_state.terrain_sculpt.landscape;
        let Some(image) = landscape.custom_heightmap.clone() else {
            return;
        };
        let name = landscape.custom_heightmap_name.clone().unwrap_or_default();
        let (weather, amplitude) = (landscape.heightmap_weather, landscape.amplitude_hu);
        let seed = landscape.seed;
        let arc = self.backend().session();
        let result = {
            let mut sess = arc.lock().unwrap_or_else(|e| e.into_inner());
            let lowest = omni_session::read_ground(sess.map()).map_or(0.0, |g| {
                g.heights.iter().copied().fold(f64::INFINITY, f64::min)
            });
            let options = HeightmapOptions {
                min_z: Some(lowest),
                max_z: Some(lowest + amplitude),
                weather: Some(weather),
                seed: Some(seed),
                ..HeightmapOptions::default()
            };
            sess.shape_ground_after(Path::new(&name), &image, &options)
        };
        match result {
            Ok(s) => {
                self.ui_state.terrain_sculpt.landscape.open = false;
                let steep = s.steep_percent;
                self.ui_state.compile_log.push(if de {
                    format!("Gelände nach {name} geformt ({steep:.0} % zu steil für Fahrzeuge)")
                } else {
                    format!("Terrain shaped after {name} ({steep:.0} % too steep for vehicles)")
                });
                self.bump_scene();
            }
            Err(err) => self.heightmap_failed(&err.to_string()),
        }
    }

    fn heightmap_failed(&mut self, err: &str) {
        self.ui_state.compile_log.push(format!("Heightmap: {err}"));
        self.open_log_shelf();
    }
}
