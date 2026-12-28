//! Lazy audio, soundscape, and `.pcf` particle lookup helpers for [`AssetCatalog`] (Paket 4.3b).

use std::collections::{BTreeMap, BTreeSet};

use omni_source::{
    AudioVfxLibrary, ParticleEntry, PcfSystemBundle, SoundCategory, SoundEntry, SoundscapeEntry,
    VtfSpriteSheet,
};

use crate::assets::{AssetCatalog, SessionTexture};

/// Resolved `.pcf` particle bundle plus optional decoded VPK textures, VTF sprite sheets, and
/// VMT blend/overbright flags ready for off-thread streaming to `omni-view` / `omni-app`.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionParticleBundle {
    pub effect_name: String,
    pub bundle: PcfSystemBundle,
    pub textures: Vec<SessionTexture>,
    pub sprite_sheets: BTreeMap<String, VtfSpriteSheet>,
    /// Keyed by normalized material name -> `(additive, overbright)`.
    pub vmt_flags: BTreeMap<String, (bool, f32)>,
}

fn normalize_particle_material_key(material: &str) -> String {
    let lower = material
        .trim()
        .replace('\\', "/")
        .trim_start_matches('/')
        .to_ascii_lowercase();
    let stripped = lower.strip_prefix("materials/").unwrap_or(&lower);
    stripped.strip_suffix(".vmt").unwrap_or(stripped).to_owned()
}

impl AssetCatalog {
    pub(crate) fn audio_vfx(&self) -> &AudioVfxLibrary {
        self.audio_vfx.get_or_init(|| {
            self.game_dir
                .as_deref()
                .map(AudioVfxLibrary::open_empires)
                .unwrap_or_else(AudioVfxLibrary::builtin_fallback)
        })
    }

    /// Sounds and effects in the open project's own game folder.
    pub(crate) fn project_media(&self) -> Option<AudioVfxLibrary> {
        let state = self.custom_roots.read().ok()?;
        let root = state.project_asset_root.as_deref()?;
        ["sound", "particles", "scripts"]
            .iter()
            .any(|dir| root.join(dir).is_dir())
            .then(|| AudioVfxLibrary::of_folder(root))
    }

    /// Searches indexed sounds (lazily scanned on first call) filtered by optional category.
    pub fn search_sounds(
        &self,
        query: &str,
        category: Option<SoundCategory>,
        limit: usize,
    ) -> Vec<SoundEntry> {
        let own = self.project_media();
        [own.as_ref(), Some(self.audio_vfx())]
            .into_iter()
            .flatten()
            .flat_map(|lib| lib.search_sounds(query, category, limit))
            .take(limit.max(1))
            .cloned()
            .collect()
    }

    /// Searches indexed soundscape definitions (lazily scanned on first call).
    pub fn search_soundscapes(&self, query: &str, limit: usize) -> Vec<SoundscapeEntry> {
        let own = self.project_media();
        [own.as_ref(), Some(self.audio_vfx())]
            .into_iter()
            .flatten()
            .flat_map(|lib| lib.search_soundscapes(query, limit))
            .take(limit.max(1))
            .cloned()
            .collect()
    }

    /// Searches indexed `.pcf` particle systems (lazily scanned on first call).
    pub fn search_particles(&self, query: &str, limit: usize) -> Vec<ParticleEntry> {
        let own = self.project_media();
        [own.as_ref(), Some(self.audio_vfx())]
            .into_iter()
            .flatten()
            .flat_map(|lib| lib.search_particles(query, limit))
            .take(limit.max(1))
            .cloned()
            .collect()
    }

    /// Returns `(sound_count, soundscape_count, particle_count)` from the lazy Audio/VFX index.
    pub fn audio_vfx_counts(&self) -> (usize, usize, usize) {
        let lib = self.audio_vfx();
        (
            lib.sounds().len(),
            lib.soundscapes().len(),
            lib.particles().len(),
        )
    }

    /// Returns `true` when Audio/VFX entries came from a live Empires installation rather than
    /// the offline built-in fallback.
    pub fn audio_vfx_is_live(&self) -> bool {
        self.audio_vfx().is_live()
    }

    /// Loads a `.pcf` particle effect bundle (falling back to built-in offline definitions when
    /// unavailable) together with deduped RGBA8 textures, VTF `0x10` sprite sheets, and VMT
    /// `(additive, overbright)` flags for each unique non-empty system material.
    pub fn load_particle_effect(&self, effect_name: &str) -> Option<SessionParticleBundle> {
        let trimmed = effect_name.trim();
        if trimmed.is_empty() {
            return None;
        }
        let bundle = self.audio_vfx().load_particle_bundle(trimmed)?;
        let mut seen = BTreeSet::<String>::new();
        let mut textures = Vec::<SessionTexture>::new();
        let mut sprite_sheets = BTreeMap::<String, VtfSpriteSheet>::new();
        let mut vmt_flags = BTreeMap::<String, (bool, f32)>::new();

        for sys in &bundle.systems {
            let mat = normalize_particle_material_key(&sys.material);
            if mat.is_empty() || !seen.insert(mat.clone()) {
                continue;
            }
            if let Ok(guard) = self.materials.read()
                && let Some(materials) = guard.as_ref()
            {
                if let Ok(hints) = materials.read_vmt_hints(&mat) {
                    vmt_flags.insert(mat.clone(), (hints.additive, hints.overbright));
                }
                if let Some(sheet) = materials.load_sprite_sheet(&mat) {
                    sprite_sheets.insert(mat.clone(), sheet);
                }
            }
            if let Some(tex) = self.load_texture_rgba(&mat) {
                textures.push(tex);
            }
        }

        Some(SessionParticleBundle {
            effect_name: bundle.root.clone(),
            bundle,
            textures,
            sprite_sheets,
            vmt_flags,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_vfx_is_lazy_and_supports_builtin_fallback() {
        let mut catalog = AssetCatalog::discover();
        assert!(catalog.audio_vfx.get().is_none());

        // Force fallback mode on this local instance to verify offline entries deterministically.
        catalog.game_dir = None;
        assert!(catalog.audio_vfx.get().is_none());

        assert!(!catalog.audio_vfx_is_live());
        assert!(catalog.audio_vfx.get().is_some());

        let (sounds, soundscapes, particles) = catalog.audio_vfx_counts();
        assert!(sounds > 0 && soundscapes > 0 && particles > 0);
        assert!(
            !catalog
                .search_sounds("refinery", Some(SoundCategory::Buildings), 10)
                .is_empty()
        );
        assert!(!catalog.search_soundscapes("canyon", 10).is_empty());
        assert!(!catalog.search_particles("nuke", 10).is_empty());
    }
}
