use std::collections::BTreeSet;

use crate::gui::i18n::Lang;
use crate::gui::shortcuts_table::BINDINGS;

/// Physical keyboard positions used EXCLUSIVELY for RMB camera flight (layout-independent).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FlyKey {
    KeyW,
    KeyA,
    KeyS,
    KeyD,
    KeyQ,
    KeyE,
}

/// Logical / character keys used for all non-flight actions (per `BAUPLAN.md` section 8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LogicalKey {
    Char(char),
    Space,
    Tab,
    Enter,
    Delete,
    Escape,
    ArrowLeft,
    ArrowRight,
    ArrowUp,
    ArrowDown,
    PageUp,
    PageDown,
    F5,
    F6,
    F9,
}

/// Trigger type distinguishing physical flight keys, logical shortcuts, and drag modifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KeyTrigger {
    PhysicalFly(FlyKey),
    Logical {
        key: LogicalKey,
        ctrl: bool,
        shift: bool,
        alt: bool,
    },
    DragModifier {
        ctrl: bool,
        shift: bool,
    },
}

/// All authoritative editor shortcut actions (`omni/BAUPLAN.md` §8 + Phase 3.2 file dialogs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShortcutAction {
    FlyForward,
    FlyBack,
    FlyLeft,
    FlyRight,
    FlyDown,
    FlyUp,
    ToolSelect,
    ToolBlock,
    ToolClip,
    ToolEntity,
    ToolMeasure,
    ToolTerrain,
    ToolZones,
    ToolChalk,
    ModeVertex,
    ModeEdge,
    ModeFace,
    ModeObject,
    ToggleFaceEditSheet,
    ToggleRotateGizmo,
    SnapToGround,
    DragDuplicate,
    DragFreeSnap,
    GridFiner,
    GridCoarser,
    ViewMaximize,
    ViewToggleQuad,
    ToggleToolBrushes,
    FrameSelection,
    ToggleShelf,
    ToggleSearch,
    ToggleCheatSheet,
    HideSelected,
    IsolateSelected,
    UnhideAll,
    Undo,
    Redo,
    Copy,
    Paste,
    OpenPasteSpecial,
    SelectAll,
    Duplicate,
    Rotate90,
    TieToEntity,
    MoveToWorld,
    ConvexMerge,
    OpenFile,
    OpenProjectFolder,
    Save,
    SaveAs,
    ExportVmf,
    Delete,
    Confirm,
    ConfirmFlip,
    Play,
    ToggleCompilePopover,
    PlaytestInfantry,
    PlaytestVehicle,
    PlaytestCommander,
    Cancel,
    NudgeLeft,
    NudgeRight,
    /// Away from the viewer in 3D, up in the 2D views.
    NudgeForward,
    NudgeBack,
    NudgeUp,
    NudgeDown,
    FlipHorizontal,
    FlipVertical,
    ToolOverlay,
    ToolDecal,
    ToggleMouseLook,
    ToggleProblems,
}

/// Single entry in the authoritative shortcut table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShortcutBinding {
    pub action: ShortcutAction,
    pub trigger: KeyTrigger,
    pub label_de: &'static str,
    pub label_en: &'static str,
    pub key_hint_de: &'static str,
    pub key_hint_en: &'static str,
}

/// Reserved unmodified keys kept free for future tools (`BAUPLAN.md` §8: `F5` assigned in 7.2).
pub const RESERVED_KEYS: &[LogicalKey] = &[];

/// Returns the complete authoritative shortcut table.
pub fn all_bindings() -> &'static [ShortcutBinding] {
    BINDINGS
}

/// Looks up a logical key+modifier shortcut.
pub fn lookup_logical(
    key: LogicalKey,
    ctrl: bool,
    shift: bool,
    alt: bool,
) -> Option<ShortcutAction> {
    let normalized = match key {
        LogicalKey::Char(c) => LogicalKey::Char(c.to_ascii_uppercase()),
        other => other,
    };
    // `?` requires Shift on both US (`Shift+/`) and DE (`Shift+ß`) layouts; match regardless of shift.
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
    BINDINGS
        .iter()
        .find(|b| b.trigger == want)
        .map(|b| b.action)
}

/// Validates that no two actions share a trigger and no unmodified reserved key is bound.
pub fn validate_shortcut_table() -> Result<(), String> {
    let mut seen_triggers = BTreeSet::new();
    for binding in BINDINGS {
        if !seen_triggers.insert(binding.trigger) {
            return Err(format!(
                "duplicate shortcut trigger {:?} on {:?}",
                binding.trigger, binding.action
            ));
        }
        if let KeyTrigger::Logical {
            key,
            ctrl: false,
            shift: false,
            alt: false,
        } = binding.trigger
            && RESERVED_KEYS.contains(&key)
        {
            return Err(format!(
                "shortcut {:?} collides with reserved key {:?}",
                binding.action, key
            ));
        }
    }
    Ok(())
}

/// Returns `(key_hint, label)` rows for the inline `?` cheat sheet.
pub fn cheat_sheet_rows(lang: Lang) -> Vec<(&'static str, &'static str)> {
    BINDINGS
        .iter()
        .map(|b| match lang {
            Lang::De => (b.key_hint_de, b.label_de),
            Lang::En => (b.key_hint_en, b.label_en),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortcut_table_has_zero_duplicates_and_respects_reserved_keys() {
        validate_shortcut_table().expect("shortcut table must be conflict-free");
        assert_eq!(
            lookup_logical(LogicalKey::Char('v'), false, false, false),
            Some(ShortcutAction::ToolSelect)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('z'), true, false, false),
            Some(ShortcutAction::Undo)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('o'), true, false, false),
            Some(ShortcutAction::OpenFile)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('o'), true, true, false),
            Some(ShortcutAction::OpenProjectFolder)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('s'), true, true, false),
            Some(ShortcutAction::SaveAs)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('e'), true, false, false),
            Some(ShortcutAction::ExportVmf)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('t'), true, false, false),
            Some(ShortcutAction::TieToEntity)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('w'), true, true, false),
            Some(ShortcutAction::MoveToWorld)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('m'), true, false, false),
            Some(ShortcutAction::ConvexMerge)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('c'), false, false, false),
            Some(ShortcutAction::ToolMeasure)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('t'), false, false, false),
            Some(ShortcutAction::ToolTerrain)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('a'), false, true, false),
            Some(ShortcutAction::ToggleFaceEditSheet)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('z'), false, false, false),
            Some(ShortcutAction::ToolZones)
        );
        assert_eq!(
            lookup_logical(LogicalKey::Char('m'), false, false, false),
            Some(ShortcutAction::ToolChalk)
        );
        assert_eq!(
            lookup_logical(LogicalKey::F5, false, false, false),
            Some(ShortcutAction::PlaytestInfantry)
        );
        assert_eq!(
            lookup_logical(LogicalKey::F5, false, true, false),
            Some(ShortcutAction::PlaytestVehicle)
        );
        assert_eq!(
            lookup_logical(LogicalKey::F6, false, false, false),
            Some(ShortcutAction::PlaytestCommander)
        );
    }
}
