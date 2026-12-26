//! Minimap of a build: Empires shows none unless the map brings its own.

use omni_map::Map;
use omni_source::{MapReleaseConfig, prepare_minimap_files};

use crate::empires::PreparedPlayJob;
use crate::error::SessionError;

const MINIMAP_DIR: &str = "minimap";

/// What the worker thread needs to draw the minimap.
#[derive(Debug, Clone)]
pub(crate) struct PendingMinimap {
    pub(crate) map: Map,
    pub(crate) config: MapReleaseConfig,
}

impl PreparedPlayJob {
    /// Draws the minimap next to the build, so that it gets packed into the finished map. Its folder
    /// is searched last: a minimap made by hand in the project wins.
    pub(crate) fn stage_minimap(&mut self) -> Result<(), SessionError> {
        let Some(mut pending) = self.pending_minimap.take() else {
            return Ok(());
        };
        pending.config.map_name.clone_from(&self.map_name);
        let root = self.compile_dir.join(MINIMAP_DIR);
        prepare_minimap_files(&pending.map, &pending.config)
            .and_then(|minimap| minimap.write(&root))
            .map_err(|e| SessionError::Compile(format!("minimap failed: {e}")))?;
        self.search_roots.push(root);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::{PlayRequest, Session, StarterOptions};

    #[test]
    fn build_brings_its_own_minimap() {
        let session = Session::new_from_starter(&StarterOptions::default()).expect("starter");
        let mut job = session
            .prepare_play_job(&PlayRequest::default())
            .expect("job");
        job.stage_minimap().expect("minimap");
        let root = job.search_roots.last().expect("search root").clone();
        let name = &job.map_name;
        for file in [
            format!("materials/maps/{name}.vtf"),
            format!("materials/maps/{name}.vmt"),
            format!("materials/vgui/maps/{name}.vtf"),
            format!("materials/vgui/maps/{name}.vmt"),
            format!("resource/maps/{name}.txt"),
        ] {
            assert!(root.join(&file).is_file(), "{file}");
        }
        let roots = job.search_roots.len();
        job.stage_minimap().expect("nothing left to draw");
        assert_eq!(job.search_roots.len(), roots);
        std::fs::remove_dir_all(&job.compile_dir).expect("temporary folder");

        let unpacked = PlayRequest {
            auto_pak: false,
            ..PlayRequest::default()
        };
        let mut job = session.prepare_play_job(&unpacked).expect("job");
        job.stage_minimap().expect("no minimap wanted");
        assert!(!job.search_roots.iter().any(|r| r.ends_with("minimap")));
        std::fs::remove_dir_all(&job.compile_dir).expect("temporary folder");
    }
}
