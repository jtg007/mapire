//! Alternate keymap profiles (`Omni | Hammer | Blender`) layered cleanly on top of the
//! authoritative shortcut table (`shortcuts_table.rs`).

use std::collections::BTreeSet;

use crate::gui::i18n::Lang;
use crate::gui::shortcuts::{KeyTrigger, LogicalKey, ShortcutAction, ShortcutBinding};
use crate::gui::shortcuts_table::BINDINGS;

/// Selectable editor keymap profile (`Omni` default, `Hammer` VHE muscle memory, `Blender`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum KeymapProfile {
    #[default]
    Omni,
    Hammer,
    Blender,
}

impl KeymapProfile {
    pub const ALL: &[Self] = &[Self::Omni, Self::Hammer, Self::Blender];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Omni => "Mapire",
            Self::Hammer => "Hammer",
            Self::Blender => "Blender",
        }
    }

    /// Stable name used in the settings file.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Omni => "omni",
            Self::Hammer => "hammer",
            Self::Blender => "blender",
        }
    }

    /// Reads a profile back from its stored [`Self::id`].
    pub fn parse(id: &str) -> Option<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|p| p.id().eq_ignore_ascii_case(id.trim()))
    }
}

#[derive(Debug, Clone, Copy)]
struct ProfileOverride {
    action: ShortcutAction,
    trigger: KeyTrigger,
    hint_de: &'static str,
    hint_en: &'static str,
}

const fn logical(key: LogicalKey, ctrl: bool, shift: bool, alt: bool) -> KeyTrigger {
    KeyTrigger::Logical {
        key,
        ctrl,
        shift,
        alt,
    }
}

const HAMMER_OVERRIDES: &[ProfileOverride] = &[
    ProfileOverride {
        action: ShortcutAction::ToolSelect,
        trigger: logical(LogicalKey::Char('S'), false, true, false),
        hint_de: "Umschalt+S",
        hint_en: "Shift+S",
    },
    ProfileOverride {
        action: ShortcutAction::ToolBlock,
        trigger: logical(LogicalKey::Char('B'), false, true, false),
        hint_de: "Umschalt+B",
        hint_en: "Shift+B",
    },
    ProfileOverride {
        action: ShortcutAction::ToolClip,
        trigger: logical(LogicalKey::Char('X'), false, true, false),
        hint_de: "Umschalt+X",
        hint_en: "Shift+X",
    },
    ProfileOverride {
        action: ShortcutAction::ToolEntity,
        trigger: logical(LogicalKey::Char('E'), false, true, false),
        hint_de: "Umschalt+E",
        hint_en: "Shift+E",
    },
    ProfileOverride {
        action: ShortcutAction::GridFiner,
        trigger: logical(LogicalKey::Char('['), false, false, false),
        hint_de: "[",
        hint_en: "[",
    },
    ProfileOverride {
        action: ShortcutAction::GridCoarser,
        trigger: logical(LogicalKey::Char(']'), false, false, false),
        hint_de: "]",
        hint_en: "]",
    },
    ProfileOverride {
        action: ShortcutAction::OpenPasteSpecial,
        trigger: logical(LogicalKey::Char('M'), true, false, false),
        hint_de: "Strg+M",
        hint_en: "Ctrl+M",
    },
    ProfileOverride {
        action: ShortcutAction::ConvexMerge,
        trigger: logical(LogicalKey::Char('M'), true, true, false),
        hint_de: "Strg+Umschalt+M",
        hint_en: "Ctrl+Shift+M",
    },
    ProfileOverride {
        action: ShortcutAction::ToggleMouseLook,
        trigger: logical(LogicalKey::Char('Z'), false, false, false),
        hint_de: "Z",
        hint_en: "Z",
    },
    ProfileOverride {
        action: ShortcutAction::ToolZones,
        trigger: logical(LogicalKey::Char('Z'), false, true, false),
        hint_de: "Umschalt+Z",
        hint_en: "Shift+Z",
    },
    ProfileOverride {
        action: ShortcutAction::ModeVertex,
        trigger: logical(LogicalKey::Char('V'), false, true, false),
        hint_de: "Umschalt+V",
        hint_en: "Shift+V",
    },
    ProfileOverride {
        action: ShortcutAction::FrameSelection,
        trigger: logical(LogicalKey::Char('E'), true, false, false),
        hint_de: "Strg+E",
        hint_en: "Ctrl+E",
    },
    ProfileOverride {
        action: ShortcutAction::ExportVmf,
        trigger: logical(LogicalKey::Char('E'), false, false, true),
        hint_de: "Alt+E",
        hint_en: "Alt+E",
    },
];

const BLENDER_OVERRIDES: &[ProfileOverride] = &[
    ProfileOverride {
        action: ShortcutAction::Duplicate,
        trigger: logical(LogicalKey::Char('D'), false, true, false),
        hint_de: "Umschalt+D",
        hint_en: "Shift+D",
    },
    ProfileOverride {
        action: ShortcutAction::ToolSelect,
        trigger: logical(LogicalKey::Char('G'), false, false, false),
        hint_de: "G",
        hint_en: "G",
    },
    ProfileOverride {
        action: ShortcutAction::SnapToGround,
        trigger: logical(LogicalKey::Char('G'), false, true, false),
        hint_de: "Umschalt+G",
        hint_en: "Shift+G",
    },
    ProfileOverride {
        action: ShortcutAction::Delete,
        trigger: logical(LogicalKey::Char('X'), false, false, false),
        hint_de: "X",
        hint_en: "X",
    },
    ProfileOverride {
        action: ShortcutAction::ToolClip,
        trigger: logical(LogicalKey::Char('X'), false, true, false),
        hint_de: "Umschalt+X",
        hint_en: "Shift+X",
    },
    ProfileOverride {
        action: ShortcutAction::ToolDecal,
        trigger: logical(LogicalKey::Char('D'), false, false, true),
        hint_de: "Alt+D",
        hint_en: "Alt+D",
    },
];

const fn overrides_for(profile: KeymapProfile) -> &'static [ProfileOverride] {
    match profile {
        KeymapProfile::Omni => &[],
        KeymapProfile::Hammer => HAMMER_OVERRIDES,
        KeymapProfile::Blender => BLENDER_OVERRIDES,
    }
}

/// Returns the resolved shortcut binding table for `profile`.
pub fn bindings_for_profile(profile: KeymapProfile) -> Vec<ShortcutBinding> {
    let overrides = overrides_for(profile);
    BINDINGS
        .iter()
        .map(|base| {
            if let Some(ov) = overrides.iter().find(|o| o.action == base.action) {
                ShortcutBinding {
                    action: base.action,
                    trigger: ov.trigger,
                    label_de: base.label_de,
                    label_en: base.label_en,
                    key_hint_de: ov.hint_de,
                    key_hint_en: ov.hint_en,
                }
            } else {
                *base
            }
        })
        .collect()
}

/// Looks up a logical key+modifier shortcut under the selected [`KeymapProfile`].
pub fn lookup_logical_for_profile(
    profile: KeymapProfile,
    key: LogicalKey,
    ctrl: bool,
    shift: bool,
    alt: bool,
) -> Option<ShortcutAction> {
    let normalized = match key {
        LogicalKey::Char(c) => LogicalKey::Char(c.to_ascii_uppercase()),
        other => other,
    };
    let eff_shift = if normalized == LogicalKey::Char('?') && !ctrl && !alt {
        false
    } else {
        shift
    };
    let want = KeyTrigger::Logical {
        key: normalized,
        ctrl,
        shift: eff_shift,
        alt,
    };
    let overrides = overrides_for(profile);
    if let Some(ov) = overrides.iter().find(|o| o.trigger == want) {
        return Some(ov.action);
    }
    BINDINGS
        .iter()
        .filter(|b| !overrides.iter().any(|o| o.action == b.action))
        .find(|b| b.trigger == want)
        .map(|b| b.action)
}

/// Returns the localized shortcut key hint for `action` under `profile`.
pub fn shortcut_hint_for_profile(
    profile: KeymapProfile,
    action: ShortcutAction,
    lang: Lang,
) -> &'static str {
    let overrides = overrides_for(profile);
    if let Some(ov) = overrides.iter().find(|o| o.action == action) {
        return match lang {
            Lang::De => ov.hint_de,
            Lang::En => ov.hint_en,
        };
    }
    BINDINGS
        .iter()
        .find(|b| b.action == action)
        .map(|b| match lang {
            Lang::De => b.key_hint_de,
            Lang::En => b.key_hint_en,
        })
        .unwrap_or("")
}

/// Returns `(key_hint, label)` rows for the Cheat-Sheet matching `profile` and `lang`.
pub fn cheat_sheet_rows_for_profile(
    profile: KeymapProfile,
    lang: Lang,
) -> Vec<(&'static str, &'static str)> {
    bindings_for_profile(profile)
        .into_iter()
        .map(|b| match lang {
            Lang::De => (b.key_hint_de, b.label_de),
            Lang::En => (b.key_hint_en, b.label_en),
        })
        .collect()
}

/// Validates that no two actions share a trigger within `profile`.
pub fn validate_profile_table(profile: KeymapProfile) -> Result<(), String> {
    let mut seen_triggers = BTreeSet::new();
    for binding in bindings_for_profile(profile) {
        if !seen_triggers.insert(binding.trigger) {
            return Err(format!(
                "profile {:?}: duplicate shortcut trigger {:?} on {:?}",
                profile, binding.trigger, binding.action
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_three_keymap_profiles_have_zero_duplicate_bindings() {
        for &profile in KeymapProfile::ALL {
            validate_profile_table(profile).expect("profile bindings must be conflict-free");
            assert!(
                bindings_for_profile(profile)
                    .iter()
                    .any(|b| b.action == ShortcutAction::OpenPasteSpecial)
            );
            assert_eq!(
                lookup_logical_for_profile(profile, LogicalKey::Char('m'), false, false, false),
                Some(ShortcutAction::ToolChalk)
            );
        }

        // Omni defaults
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Omni,
                LogicalKey::Char('v'),
                true,
                true,
                false
            ),
            Some(ShortcutAction::OpenPasteSpecial)
        );
        // Hammer muscle memory
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Hammer,
                LogicalKey::Char('s'),
                false,
                true,
                false
            ),
            Some(ShortcutAction::ToolSelect)
        );
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Hammer,
                LogicalKey::Char('b'),
                false,
                true,
                false
            ),
            Some(ShortcutAction::ToolBlock)
        );
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Hammer,
                LogicalKey::Char('x'),
                false,
                true,
                false
            ),
            Some(ShortcutAction::ToolClip)
        );
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Hammer,
                LogicalKey::Char('e'),
                false,
                true,
                false
            ),
            Some(ShortcutAction::ToolEntity)
        );
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Hammer,
                LogicalKey::Char('['),
                false,
                false,
                false
            ),
            Some(ShortcutAction::GridFiner)
        );
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Hammer,
                LogicalKey::Char(']'),
                false,
                false,
                false
            ),
            Some(ShortcutAction::GridCoarser)
        );
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Hammer,
                LogicalKey::Char('m'),
                true,
                false,
                false
            ),
            Some(ShortcutAction::OpenPasteSpecial)
        );
        // Blender muscle memory
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Blender,
                LogicalKey::Char('d'),
                false,
                true,
                false
            ),
            Some(ShortcutAction::Duplicate)
        );
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Blender,
                LogicalKey::Char('g'),
                false,
                false,
                false
            ),
            Some(ShortcutAction::ToolSelect)
        );
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Blender,
                LogicalKey::Char('x'),
                false,
                false,
                false
            ),
            Some(ShortcutAction::Delete)
        );
        // Replaced Omni keys must not keep old bindings inside Blender/Hammer
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Hammer,
                LogicalKey::Char('v'),
                false,
                false,
                false
            ),
            None
        );
        assert_eq!(
            lookup_logical_for_profile(
                KeymapProfile::Blender,
                LogicalKey::Char('d'),
                true,
                false,
                false
            ),
            None
        );
    }
}
