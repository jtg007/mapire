//! Overlay and decal materials of the Empires install.

use crate::assets::{AssetCatalog, SessionTexture};

/// Decal-ready texture plus its natural world size.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionDecal {
    pub texture: SessionTexture,
    pub size_hu: [f64; 2],
    /// `true` when the material sets `$decalscale` itself.
    pub has_own_scale: bool,
}

impl SessionDecal {
    /// Sensible first size for an overlay: overlay textures are large and rarely carry a scale,
    /// so they start at a quarter of their pixel size like in Hammer.
    pub fn default_overlay_size(&self) -> [f64; 2] {
        overlay_start_size(self.size_hu, self.has_own_scale)
    }
}

/// See [`SessionDecal::default_overlay_size`]; keeps the aspect ratio within `16..=512` HU.
pub fn overlay_start_size(size_hu: [f64; 2], has_own_scale: bool) -> [f64; 2] {
    let factor = if has_own_scale { 1.0 } else { 0.25 };
    let size = size_hu.map(|v| (v * factor).max(1.0));
    let longest = size[0].max(size[1]);
    let fit = longest.clamp(16.0, 512.0) / longest;
    size.map(|v| (v * fit).round().max(1.0))
}

impl AssetCatalog {
    /// Loads a material the way it looks as a decal or overlay.
    pub fn load_decal(&self, material: &str) -> Option<SessionDecal> {
        let guard = self.materials.read().ok()?;
        let decoded = guard.as_ref()?.load_decal(material).ok()?;
        Some(SessionDecal {
            texture: SessionTexture {
                material: decoded.texture.material,
                width: decoded.texture.width,
                height: decoded.texture.height,
                rgba8: decoded.texture.rgba8,
            },
            size_hu: decoded.size_hu,
            has_own_scale: decoded.has_own_scale,
        })
    }

    /// Texture for UI thumbnails; `omni_decal/<material>` asks for the blended decal look.
    pub(crate) fn load_picker_texture(&self, material: &str) -> Option<SessionTexture> {
        match material.strip_prefix("omni_decal/") {
            Some(decal) => self.load_decal(decal).map(|d| d.texture),
            None => self.load_texture_rgba(material),
        }
    }

    /// Names of all materials meant for overlays and decals, sorted.
    pub fn decal_materials(&self) -> Vec<String> {
        self.materials
            .read()
            .ok()
            .and_then(|g| g.as_ref().map(|lib| lib.decal_materials()))
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::overlay_start_size;

    #[test]
    fn overlay_start_size_keeps_aspect_and_stays_usable() {
        assert_eq!(overlay_start_size([1024.0, 512.0], false), [256.0, 128.0]);
        assert_eq!(overlay_start_size([4096.0, 1024.0], false), [512.0, 128.0]);
        assert_eq!(overlay_start_size([32.0, 32.0], false), [16.0, 16.0]);
        assert_eq!(overlay_start_size([64.0, 32.0], true), [64.0, 32.0]);
    }
}
