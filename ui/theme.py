"""Application look: Mapire 'Terrain Forge' neutral dark studio theme (D-164).

Deep neutral charcoal surfaces (``#151618`` / ``#1c1d20`` / ``#24262b``) keep 3D
viewport colours colour-accurate, separated by 1px hairline dividers instead of
floating cards.  Brenodi steel-blue (``#5c9ce6``) acts as the single calm primary
accent, with Northern Faction crimson (``#dc575c``) reserved for destructive or
error states.  Purely visual: no widget behaviour depends on the theme.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from .viewport_header_style import build_viewport_header_stylesheet

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_CHEVRON_DOWN_URL = (
    f'url("{(_ASSETS_DIR / "chevron_down.svg").as_posix()}")'
    if (_ASSETS_DIR / "chevron_down.svg").is_file()
    else "none"
)
_CHECK_MARK_URL = (
    f'url("{(_ASSETS_DIR / "check_mark.svg").as_posix()}")'
    if (_ASSETS_DIR / "check_mark.svg").is_file()
    else "none"
)

BACKGROUND = "#151618"
SURFACE = "#1c1d20"
SURFACE_RAISED = "#24262b"
SURFACE_HOVER = "#2d3036"
BORDER = "#2c2f36"
BORDER_STRONG = "#3d414b"
STUDIO_CANVAS = "#13151a"
STUDIO_CARD = "#1b1e26"
STUDIO_RAISED = "#222631"
STUDIO_BORDER = "#2a2f3c"
STUDIO_BORDER_STRONG = "#3b4254"
TEXT = "#e5e7eb"
TEXT_MUTED = "#848a96"
TEXT_SUBTLE = "#666c78"
ACCENT = "#5c9ce6"
ACCENT_HOVER = "#72acef"
ACCENT_SOFT = "rgba(92, 156, 230, 42)"
ACCENT_TEXT = "#0f141c"
SUCCESS = "#5ec285"
WARN = "#d9a24c"
ERROR = "#dc575c"

STYLE_SHEET = f"""
QWidget {{
    font-size: 9.5pt;
    color: {TEXT};
}}
QMainWindow, QDialog {{
    background: {BACKGROUND};
}}

/* Menu bar & top toolbar — flat docked chrome */
QMenuBar {{
    background: {SURFACE};
    border-bottom: 1px solid {BORDER};
    padding: 2px 6px;
    spacing: 2px;
}}
QMenuBar::item {{
    padding: 4px 9px;
    border-radius: 3px;
    color: {TEXT};
}}
QMenuBar::item:selected {{
    background: {SURFACE_HOVER};
}}
QMenu {{
    background: {SURFACE};
    border: 1px solid {BORDER_STRONG};
    border-radius: 4px;
    padding: 4px;
}}
QMenu::item {{
    padding: 5px 22px 5px 12px;
    border-radius: 3px;
}}
QMenu::item:selected {{
    background: {SURFACE_HOVER};
    color: {TEXT};
}}
QMenu::separator {{
    height: 1px;
    background: {BORDER};
    margin: 4px 6px;
}}

QToolBar {{
    background: {SURFACE};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 2px 6px;
    spacing: 3px;
}}
QToolBar::separator {{
    width: 1px;
    background: {BORDER};
    margin: 4px 5px;
}}
QToolBar QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 3px 8px;
    color: {TEXT};
}}
QToolBar QToolButton:hover {{
    background: {SURFACE_HOVER};
}}
QToolBar QToolButton:pressed {{
    background: {BORDER};
}}
QToolBar QToolButton:checked {{
    background: {ACCENT_SOFT};
    border-color: {ACCENT};
    color: {TEXT};
    font-weight: 600;
}}
QToolBar QToolButton:disabled {{
    color: {TEXT_SUBTLE};
}}
QToolBar QToolButton#commandPaletteButton {{
    background: #131519;
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 3px 12px;
    color: {TEXT_MUTED};
    font-size: 8.7pt;
}}
QToolBar QToolButton#commandPaletteButton:hover {{
    background: #1a1d24;
    border-color: {BORDER_STRONG};
    color: {TEXT};
}}
QToolBar QToolButton#compilePlayButton {{
    background: rgba(92, 156, 230, 28);
    border: 1px solid #355880;
    border-radius: 5px;
    padding: 3px 10px;
    color: #dbeafe;
    font-size: 8.6pt;
    font-weight: 600;
}}
QToolBar QToolButton#compilePlayButton:hover {{
    background: rgba(92, 156, 230, 52);
    border-color: {ACCENT};
    color: #f4f8ff;
}}
QToolBar QToolButton#compilePlayButton:pressed {{
    background: rgba(92, 156, 230, 72);
}}
QToolBar QToolButton#compilePlayButton:disabled {{
    background: #16181d;
    border-color: {BORDER};
    color: {TEXT_SUBTLE};
    font-weight: 500;
}}
QToolBar QToolButton#expertToggle {{
    background: #131519;
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 3px 10px;
    color: {TEXT_MUTED};
    font-size: 8.6pt;
}}
QToolBar QToolButton#expertToggle:hover {{
    background: #1a1d24;
    border-color: {BORDER_STRONG};
    color: {TEXT};
}}
QToolBar QToolButton#expertToggle:checked {{
    background: {ACCENT_SOFT};
    color: #dbeafe;
    border-color: {ACCENT};
    font-weight: 600;
}}
QLabel#brandBadge {{
    color: {TEXT};
    font-weight: 600;
    font-size: 9.5pt;
    padding: 0 4px 0 2px;
}}
QLabel#modePill {{
    background: {SURFACE_RAISED};
    border: 1px solid {BORDER};
    border-radius: 3px;
    padding: 1px 7px;
    color: {TEXT_MUTED};
    font-size: 8.5pt;
}}

QStatusBar {{
    background: {BACKGROUND};
    color: {TEXT_MUTED};
    border-top: 1px solid {BORDER};
    font-size: 8.5pt;
}}
QStatusBar::item {{
    border: none;
}}
QLabel#statusToolHint {{
    color: {TEXT_MUTED};
    font-size: 8.5pt;
    padding: 0 6px;
    background: transparent;
}}
QLabel#statusMapSizeLabel {{
    color: #7d8594;
    font-family: monospace;
    font-size: 8.3pt;
    padding: 0 10px;
    border-left: 1px solid {BORDER};
    background: transparent;
}}
QToolButton#statusGuideButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 1px 6px;
    color: {TEXT_MUTED};
    font-size: 8.5pt;
}}
QToolButton#statusGuideButton:hover {{
    background: {SURFACE_HOVER};
    border-color: {BORDER};
    color: {TEXT};
}}

/* Flat docked frames & inspector tabs */
QFrame[frameShape="6"] {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 4px;
}}
QTabBar {{
    qproperty-drawBase: 0;
    background: #131519;
}}
QTabWidget::pane {{
    border: none;
    border-top: 1px solid {BORDER};
    background: {SURFACE};
}}
QTabWidget#studioWorkflowTabs::pane {{
    border: none;
    border-top: 1px solid #242832;
    background: {STUDIO_CANVAS};
}}
QTabWidget#studioWorkflowTabs > QTabBar {{
    background: {STUDIO_CANVAS};
}}
QTabWidget#studioWorkflowTabs > QTabBar::tab {{
    background: {STUDIO_CANVAS};
    color: #828a9a;
    padding: 8px 10px;
    margin: 0px;
    border: none;
    border-bottom: 2px solid transparent;
    font-size: 8.7pt;
    font-weight: 500;
}}
QTabWidget#studioWorkflowTabs > QTabBar::tab:hover {{
    color: #dfe4ee;
    background: #1a1d26;
}}
QTabWidget#studioWorkflowTabs > QTabBar::tab:selected {{
    color: #f3f6fb;
    background: {STUDIO_CARD};
    border-bottom: 2px solid {ACCENT};
    font-weight: 600;
}}
QTabWidget::tab-bar {{
    left: 0px;
}}
QScrollArea {{
    background: transparent;
    border: none;
}}
QScrollArea > QWidget > QWidget {{
    background: transparent;
}}
QTabBar::tab {{
    background: {BACKGROUND};
    color: {TEXT_MUTED};
    padding: 7px 13px;
    margin-right: 0px;
    border: none;
    border-bottom: 2px solid transparent;
}}
QTabBar::tab:hover {{
    color: {TEXT};
    background: {SURFACE};
}}
QTabBar::tab:selected {{
    color: {TEXT};
    background: {SURFACE};
    border-bottom: 2px solid {ACCENT};
    font-weight: 600;
}}

/* Flat hairline section dividers instead of boxed 2005 QGroupBox frames */
QGroupBox {{
    border: none;
    border-top: 1px solid {BORDER};
    border-radius: 0px;
    margin-top: 18px;
    padding: 10px 4px 6px 4px;
    background: transparent;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 2px;
    top: 2px;
    padding: 0 6px 0 0;
    background: transparent;
    color: {TEXT_MUTED};
    font-size: 8.5pt;
    letter-spacing: 0.6px;
}}

/* Precision Studio Elevated Cards & Accordions (Blender 4 / UE5 / Figma aesthetic) */
QFrame#inspectorSection,
QFrame#inspectorSectionPlain {{
    background: {STUDIO_CARD};
    border: 1px solid {STUDIO_BORDER};
    border-radius: 6px;
    margin: 0px;
}}
QWidget#collapsibleAdvancedBody QFrame#inspectorSection,
QWidget#collapsibleAdvancedBody QFrame#inspectorSectionPlain {{
    background: transparent;
    border: none;
    border-radius: 0px;
}}
QLabel#inspectorSectionSubtitle {{
    color: {TEXT_MUTED};
    font-size: 8.1pt;
    background: transparent;
}}
QFrame#inspectorMinimapSection {{
    background: transparent;
    border: none;
}}
QFrame#inspectorMinimapSection[pinned="true"] {{
    background: {STUDIO_CANVAS};
    border: none;
    border-top: 1px solid {STUDIO_BORDER};
}}
QFrame#collapsibleAdvancedSection {{
    background: {STUDIO_CARD};
    border: 1px solid {STUDIO_BORDER};
    border-radius: 6px;
}}
QFrame#collapsibleAdvancedSection:hover {{
    border-color: #343b4c;
}}
QFrame#collapsibleAdvancedHeader {{
    background: transparent;
    border: none;
    border-radius: 5px;
}}
QFrame#collapsibleAdvancedHeader:hover {{
    background: {STUDIO_RAISED};
}}
QFrame#collapsibleAdvancedSection[expanded="true"] QFrame#collapsibleAdvancedHeader {{
    background: {STUDIO_RAISED};
    border-bottom: 1px solid {STUDIO_BORDER};
    border-bottom-left-radius: 0px;
    border-bottom-right-radius: 0px;
}}
QWidget#collapsibleAdvancedBody {{
    background: #171a22;
    border: none;
    border-bottom-left-radius: 5px;
    border-bottom-right-radius: 5px;
}}
QLabel#drawerSubtitleLabel {{
    color: #7d8699;
    font-size: 7.9pt;
    padding-left: 16px;
    background: transparent;
}}
QPushButton#collapsibleAdvancedToggle,
QToolButton#collapsibleAdvancedToggle {{
    background: transparent;
    border: none;
    text-align: left;
    font-weight: 600;
    font-size: 8.7pt;
    color: #d2d9e6;
    padding: 1px 2px;
}}
QPushButton#collapsibleAdvancedToggle:hover,
QToolButton#collapsibleAdvancedToggle:hover {{
    background: transparent;
    color: #f6f8fc;
}}
QToolButton#drawerResetButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    color: {TEXT_MUTED};
    font-size: 9pt;
}}
QToolButton#drawerResetButton:hover {{
    background: {SURFACE_HOVER};
    border-color: {BORDER_STRONG};
    color: {TEXT};
}}
QLabel#drawerStatusBadge {{
    background: #252a36;
    border: 1px solid #353c4e;
    border-radius: 9px;
    padding: 1px 7px;
    color: #a4aebf;
    font-size: 7.7pt;
    font-weight: 600;
}}
QLabel#drawerStatusBadge[tone="accent"] {{
    background: rgba(92, 156, 230, 38);
    border-color: rgba(92, 156, 230, 120);
    color: #b7d7ff;
}}
QLabel#drawerStatusBadge[tone="warn"] {{
    background: rgba(217, 162, 76, 40);
    border-color: rgba(217, 162, 76, 130);
    color: #fbd38d;
}}
QLabel#drawerStatusBadge[tone="danger"] {{
    background: rgba(220, 87, 92, 46);
    border-color: rgba(220, 87, 92, 145);
    color: #fda4af;
}}

/* Cross-Tab Selection Context Banner & Studio Hero Cards */
QFrame#selectionContextBanner {{
    background: #1b2230;
    border: 1px solid #31445f;
    border-left: 3px solid {ACCENT};
    border-radius: 6px;
}}
QLabel#selectionBannerTitle {{
    color: #e4ecf8;
    font-size: 8.5pt;
    font-weight: 600;
    background: transparent;
}}
QPushButton#selectionBannerInspectBtn {{
    background: rgba(92, 156, 230, 34);
    border: 1px solid rgba(92, 156, 230, 120);
    border-radius: 4px;
    padding: 1px 9px;
    min-height: 22px;
    color: #dbeafe;
    font-size: 8.2pt;
    font-weight: 600;
}}
QPushButton#selectionBannerInspectBtn:hover {{
    background: rgba(92, 156, 230, 62);
    border-color: {ACCENT};
    color: #ffffff;
}}
QFrame#studioHeroCard {{
    background: {STUDIO_CARD};
    border: 1px solid {STUDIO_BORDER};
    border-left: 3px solid {ACCENT};
    border-radius: 6px;
}}
QFrame#studioHeroCard[tone="ok"] {{
    border-left-color: {SUCCESS};
}}
QFrame#studioHeroCard[tone="warn"] {{
    border-left-color: {WARN};
}}
QFrame#studioHeroCard[tone="danger"] {{
    border-left-color: {ERROR};
}}
QFrame#studioHeroCard[tone="neutral"] {{
    border-left-color: #64748b;
}}
QLabel#studioHeroTitle {{
    color: #f3f6fb;
    font-size: 9.6pt;
    font-weight: 600;
    background: transparent;
}}
QLabel#studioHeroSubtitle {{
    color: #939cad;
    font-size: 8.3pt;
    background: transparent;
}}
QFrame#fgdPropertyRow {{
    background: #151820;
    border: 1px solid #232836;
    border-radius: 4px;
}}
QFrame#fgdPropertyRow[status="override"] {{
    background: #17202d;
    border-color: #2c4362;
}}
QFrame#fgdPropertyRow[status="added"] {{
    background: #15231e;
    border-color: #294c3e;
}}
QLabel#fgdPropKeyLabel {{
    color: #b7c0d1;
    font-size: 8.4pt;
    background: transparent;
}}
QLabel#fgdPropKeyLabel[status="override"] {{
    color: #93c5fd;
    font-weight: 600;
}}
QLabel#fgdPropKeyLabel[status="added"] {{
    color: #86efac;
    font-weight: 600;
}}

/* Segmented Studio View Switcher & Quick Filter Chips */
QFrame#studioSegmentedBar {{
    background: #0f1116;
    border: 1px solid {STUDIO_BORDER};
    border-radius: 6px;
}}
QToolButton#studioSegmentBtn {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    padding: 4px 8px;
    min-height: 20px;
    color: #8b94a6;
    font-size: 8.5pt;
    font-weight: 500;
}}
QToolButton#studioSegmentBtn:hover {{
    background: #1b1f29;
    color: #e4e9f2;
}}
QToolButton#studioSegmentBtn:checked {{
    background: #252b39;
    border-color: #3d475d;
    color: #ffffff;
    font-weight: 600;
}}
QToolButton#studioPreview3DToggle {{
    background: #14171e;
    border: 1px solid #272b35;
    border-radius: 6px;
    padding: 4px 8px;
    color: #8890a0;
    font-size: 8.5pt;
    font-weight: 600;
}}
QToolButton#studioPreview3DToggle:hover {{
    background: #1d222d;
    border-color: #3a4254;
    color: #e2e7f0;
}}
QToolButton#studioPreview3DToggle:checked {{
    background: rgba(92, 156, 230, 48);
    border-color: {ACCENT};
    color: #d8ecff;
}}
QToolButton#studioFilterChip {{
    background: #15181f;
    border: 1px solid #282d38;
    border-radius: 10px;
    padding: 2px 8px;
    color: #8f98a8;
    font-size: 8pt;
    font-weight: 500;
}}
QToolButton#studioFilterChip:hover {{
    background: #1e232d;
    border-color: #3c4455;
    color: #e5e9f2;
}}
QToolButton#studioFilterChip:checked {{
    background: rgba(92, 156, 230, 44);
    border-color: {ACCENT};
    color: #e2f0ff;
    font-weight: 600;
}}

/* Modern Entity Identity Header Card & Color-Coded Axis Inputs */
QFrame#entityIdentityCard {{
    background: #21252f;
    border: 1px solid #2e3443;
    border-left: 3px solid #64748b;
    border-radius: 6px;
}}
QFrame#entityIdentityCard[layer="override"] {{
    border-left-color: #38bdf8;
}}
QFrame#entityIdentityCard[layer="added"] {{
    border-left-color: #4ade80;
}}
QFrame#entityIdentityCard[layer="procedural_zone"] {{
    border-left-color: #a78bfa;
}}
QLabel#entityTitleLabel {{
    color: #f4f6fb;
    font-size: 9.8pt;
    font-weight: 600;
    background: transparent;
}}
QLabel#entityMetaPill {{
    background: #151820;
    border: 1px solid #2c313f;
    border-radius: 4px;
    padding: 1px 6px;
    color: #9ba5b7;
    font-size: 7.9pt;
    font-family: monospace;
}}
QLabel#entityLayerPill {{
    background: #272c38;
    border: 1px solid #383f50;
    border-radius: 4px;
    padding: 1px 6px;
    color: #cbd5e1;
    font-size: 7.7pt;
    font-weight: 600;
}}
QLabel#entityLayerPill[layer="override"] {{
    background: rgba(56, 189, 248, 34);
    border-color: rgba(56, 189, 248, 120);
    color: #7dd3fc;
}}
QLabel#entityLayerPill[layer="added"] {{
    background: rgba(74, 222, 128, 34);
    border-color: rgba(74, 222, 128, 120);
    color: #86efac;
}}
QLabel#entityModelPath {{
    color: #828b9c;
    font-size: 8pt;
    font-family: monospace;
    background: transparent;
}}
QDoubleSpinBox#axisSpin {{
    background: #121419;
    border: 1px solid #2b2f3b;
    border-radius: 4px;
    padding: 3px 5px;
    min-height: 22px;
    color: #edf1f7;
    font-family: monospace;
    font-size: 8.6pt;
}}
QDoubleSpinBox#axisSpin:hover {{
    border-color: #404758;
}}
QDoubleSpinBox#axisSpin:focus {{
    border-color: {ACCENT};
    background: #141821;
}}
QDoubleSpinBox#axisSpin[axis="x"] {{
    border-left: 3px solid #ef5350;
}}
QDoubleSpinBox#axisSpin[axis="y"] {{
    border-left: 3px solid #4ade80;
}}
QDoubleSpinBox#axisSpin[axis="z"] {{
    border-left: 3px solid #60a5fa;
}}
QPushButton#subtleDangerButton {{
    background: transparent;
    border: 1px solid #2f333e;
    border-radius: 4px;
    padding: 4px 10px;
    color: #b79598;
}}
QPushButton#subtleDangerButton:hover {{
    background: rgba(220, 87, 92, 34);
    border-color: rgba(220, 87, 92, 140);
    color: #fecdd3;
}}
QPushButton#subtleDangerButton:disabled {{
    color: {TEXT_SUBTLE};
    border-color: #242730;
    background: transparent;
}}
QFrame#outlinerQuickBar {{
    background: #20242e;
    border: 1px solid #303747;
    border-radius: 6px;
}}
QPlainTextEdit#inspectorReadout {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 6px 8px;
    color: {TEXT};
    font-family: monospace;
    font-size: 8.5pt;
}}
QPlainTextEdit#inspectorReadout:focus {{
    border-color: {BORDER_STRONG};
}}
QLabel#inspectorSectionTitle {{
    color: {TEXT_MUTED};
    font-weight: 600;
    font-size: 8pt;
    letter-spacing: 0.8px;
}}
QLabel#inspectorFieldLabel {{
    color: {TEXT_MUTED};
    font-size: 9pt;
}}
QFrame#inspectorFooter {{
    background: {BACKGROUND};
    border: none;
    border-top: 1px solid {BORDER};
}}
QFrame#routeInspectorBar {{
    background: #1d1f24;
    border: none;
    border-bottom: 1px solid {BORDER};
    border-radius: 0px;
}}
QLabel#inspectorContextBadge {{
    background: {BACKGROUND};
    border: 1px solid #30343d;
    border-radius: 4px;
    padding: 2px 9px;
    color: {TEXT};
    font-weight: 600;
    font-size: 8.6pt;
}}

/* Buttons — clear primary vs. secondary vs. subtle vs. danger hierarchy (28px uniform rhythm) */
QPushButton {{
    background: {STUDIO_RAISED};
    border: 1px solid {STUDIO_BORDER};
    border-radius: 4px;
    padding: 4px 11px;
    min-height: 20px;
    color: {TEXT};
}}
QPushButton:hover {{
    background: #2a2f3e;
    border-color: {STUDIO_BORDER_STRONG};
}}
QPushButton:pressed {{
    background: #1d212b;
}}
QPushButton:disabled {{
    color: {TEXT_SUBTLE};
    background: {STUDIO_CARD};
    border-color: #232733;
}}
QPushButton#primaryButton {{
    background: {ACCENT};
    color: {ACCENT_TEXT};
    border: 1px solid {ACCENT};
    border-radius: 4px;
    padding: 5px 14px;
    min-height: 20px;
    font-weight: 600;
}}
QPushButton#primaryButton:hover {{
    background: {ACCENT_HOVER};
    border-color: {ACCENT_HOVER};
}}
QPushButton#primaryButton:pressed {{
    background: #4b89d1;
}}
QPushButton#primaryButton:disabled {{
    background: {STUDIO_RAISED};
    color: {TEXT_SUBTLE};
    border-color: {STUDIO_BORDER};
}}
QPushButton#subtleButton {{
    background: transparent;
    border: 1px solid {STUDIO_BORDER};
    border-radius: 4px;
    padding: 4px 10px;
    min-height: 20px;
    color: #9ba3b4;
}}
QPushButton#subtleButton:hover {{
    background: {STUDIO_RAISED};
    color: {TEXT};
    border-color: {STUDIO_BORDER_STRONG};
}}
QPushButton#kvResetCellButton {{
    background: #1b222e;
    border: 1px solid #303a4b;
    border-radius: 3px;
    padding: 0px 6px;
    margin: 2px 3px;
    min-height: 18px;
    color: #93c5fd;
    font-size: 8.2pt;
    font-weight: 600;
}}
QPushButton#kvResetCellButton:hover {{
    background: #253042;
    border-color: {ACCENT};
    color: #e0f2fe;
}}
QPushButton#kvResetCellButton:pressed {{
    background: #1a2434;
}}

/* Inputs & dropdowns — clean modern studio fields (no 1990s spinbox stepper boxes) */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
    background: #14161b;
    border: 1px solid #282c35;
    border-radius: 4px;
    padding: 3px 8px;
    min-height: 20px;
    color: {TEXT};
    selection-background-color: {ACCENT};
    selection-color: {ACCENT_TEXT};
}}
QSpinBox, QDoubleSpinBox {{
    qproperty-buttonSymbols: NoButtons;
    font-family: monospace;
    padding: 3px 8px;
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    width: 0px;
    height: 0px;
    border: none;
    background: transparent;
}}
QSpinBox::up-arrow, QSpinBox::down-arrow,
QDoubleSpinBox::up-arrow, QDoubleSpinBox::down-arrow {{
    width: 0px;
    height: 0px;
    image: none;
}}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: #404654;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {{
    border-color: {ACCENT};
}}
QLineEdit:read-only {{
    color: {TEXT_MUTED};
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    border: none;
    width: 22px;
    background: transparent;
}}
QComboBox::down-arrow {{
    image: {_CHEVRON_DOWN_URL};
    width: 11px;
    height: 11px;
}}
QComboBox QAbstractItemView {{
    background: {SURFACE};
    border: 1px solid {BORDER_STRONG};
    selection-background-color: {SURFACE_HOVER};
    selection-color: {TEXT};
    outline: 0;
}}

/* Sliders (fallback for expert & floating tool-options sliders) */
QSlider::groove:horizontal {{
    height: 4px;
    background: {BACKGROUND};
    border: 1px solid {BORDER};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {TEXT};
    border: 1px solid {BACKGROUND};
    width: 11px;
    height: 11px;
    margin: -4px 0;
    border-radius: 3px;
}}
QSlider::handle:horizontal:hover {{
    background: #ffffff;
}}

/* Checkboxes */
QCheckBox {{
    spacing: 7px;
    color: {TEXT};
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1px solid {BORDER_STRONG};
    background: {BACKGROUND};
}}
QCheckBox::indicator:hover {{
    border-color: {ACCENT};
}}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    image: {_CHECK_MARK_URL};
}}

/* Lists, tables, splitters, scrollbars */
QTableView, QTableWidget, QListView, QTreeView {{
    background: #13151a;
    alternate-background-color: #171a21;
    gridline-color: #232732;
    border: 1px solid #282c36;
    border-radius: 5px;
    outline: 0;
}}
QListView::item, QTreeView::item {{
    padding: 3px 6px;
    border-radius: 3px;
}}
QListView::item:hover, QTreeView::item:hover {{
    background: #212530;
}}
QListView::item:selected, QTreeView::item:selected,
QTableView::item:selected, QTableWidget::item:selected {{
    background: rgba(92, 156, 230, 56);
    color: #f4f7fc;
}}
QHeaderView::section {{
    background: #1f232c;
    color: #8b94a6;
    border: none;
    border-right: 1px solid #282c36;
    border-bottom: 1px solid #282c36;
    padding: 4px 6px;
    font-size: 8.2pt;
    font-weight: 600;
}}
QSplitter::handle {{
    background: {BORDER};
}}
QSplitter::handle:vertical {{
    height: 1px;
}}
QSplitter::handle:horizontal {{
    width: 1px;
}}
QSplitter#minimapRightSplitter::handle:vertical {{
    background: {BACKGROUND};
    border-top: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    height: 5px;
}}
QSplitter#minimapRightSplitter::handle:vertical:hover {{
    background: {ACCENT_SOFT};
    border-top: 1px solid {ACCENT};
    border-bottom: 1px solid {ACCENT};
}}
QScrollBar:vertical {{
    background: transparent;
    width: 8px;
    margin: 2px 1px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 8px;
    margin: 1px 2px;
}}
QScrollBar::handle {{
    background: {BORDER_STRONG};
    border-radius: 3px;
    min-height: 24px;
    min-width: 24px;
}}
QScrollBar::handle:hover {{
    background: {TEXT_MUTED};
}}
QScrollBar::add-line, QScrollBar::sub-line {{
    width: 0;
    height: 0;
}}
QScrollBar::add-page, QScrollBar::sub-page {{
    background: none;
}}
QProgressBar {{
    background: {BACKGROUND};
    border: none;
    border-radius: 2px;
    max-height: 5px;
}}
QProgressBar::chunk {{
    background: {ACCENT};
    border-radius: 2px;
}}
QToolTip {{
    background: {SURFACE_RAISED};
    color: {TEXT};
    border: 1px solid {BORDER_STRONG};
    border-radius: 3px;
    padding: 5px 7px;
}}

/* Status & specialized labels */
QLabel#hintLabel {{
    color: {TEXT_MUTED};
    font-size: 8.8pt;
}}
QLabel#hintLabel[error="true"] {{
    color: {ERROR};
}}
QLabel#skyFace {{
    background: {BACKGROUND};
    border: 1px solid {BORDER};
    color: {TEXT_MUTED};
    font-size: 8pt;
}}
QLabel#compilerExecutionLabel {{
    padding: 5px 8px;
    border: 1px solid {BORDER};
    border-radius: 4px;
    background: {BACKGROUND};
    color: {TEXT_MUTED};
    font-size: 8.5pt;
}}

/* Left docked tool rail — flush studio surface */
QFrame#toolRail {{
    background: {SURFACE};
    border: none;
    border-right: 1px solid {BORDER};
    border-radius: 0px;
}}
QLabel#toolRailHeader {{
    color: {TEXT_MUTED};
    font-weight: 600;
    font-size: 8pt;
    letter-spacing: 0.9px;
    padding-left: 2px;
}}
QLabel#toolCategoryLabel {{
    color: {TEXT_SUBTLE};
    font-weight: 600;
    font-size: 7.5pt;
    letter-spacing: 0.9px;
    padding: 5px 4px 1px 4px;
}}
QToolButton#toolRailToggle {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    color: {TEXT_MUTED};
    padding: 2px 4px;
}}
QToolButton#toolRailToggle:hover {{
    background: {SURFACE_HOVER};
    color: {TEXT};
}}
QToolButton#mapToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
}}
QToolButton#mapToolButton:hover {{
    background: {SURFACE_HOVER};
}}
QToolButton#mapToolButton:checked {{
    background: {ACCENT_SOFT};
    border-color: {ACCENT};
}}
QToolButton#mapToolRailButton {{
    background: transparent;
    border: none;
    border-left: 2px solid transparent;
    border-radius: 3px;
    padding: 4px 5px 4px 6px;
    color: {TEXT};
    text-align: left;
    font-size: 9pt;
}}
QToolButton#mapToolRailButton:hover {{
    background: {SURFACE_HOVER};
    color: {TEXT};
}}
QToolButton#mapToolRailButton:checked {{
    background: {ACCENT_SOFT};
    border-left: 2px solid {ACCENT};
    color: #ffffff;
    font-weight: 600;
}}
QToolButton#mapToolRailButton[expandedParent="true"] {{
    background: transparent;
    border-left: 2px solid {ACCENT};
    color: #eef1f6;
    font-weight: 600;
}}
QToolButton#mapToolRailButton[expandedParent="true"]:hover {{
    background: {SURFACE_HOVER};
}}
QToolButton#mapToolRailButton:disabled {{
    color: {TEXT_SUBTLE};
}}
QToolButton#toolRailChevron {{
    background: transparent;
    border: none;
    border-radius: 3px;
    padding: 0px;
}}
QToolButton#toolRailChevron:hover {{
    background: rgba(255, 255, 255, 0.08);
}}
QFrame#toolRailSubDrawer {{
    background: transparent;
    border: none;
    border-left: 1px solid {BORDER};
    margin-left: 14px;
}}
QFrame#toolRailTeamSegment {{
    background: rgba(255, 255, 255, 0.03);
    border: none;
    border-radius: 3px;
    margin: 1px 0 2px 0;
}}
QToolButton#mapToolSubButton {{
    background: transparent;
    border: none;
    border-radius: 3px;
    padding: 2px 6px;
    color: {TEXT_MUTED};
    text-align: left;
    font-size: 8.5pt;
}}
QToolButton#mapToolSubButton:hover {{
    background: {SURFACE_HOVER};
    color: {TEXT};
}}
QToolButton#mapToolSubButton:checked {{
    background: {ACCENT_SOFT};
    color: #ffffff;
    font-weight: 600;
}}
QToolButton#mapToolSubButton:disabled {{
    color: {TEXT_SUBTLE};
}}
QToolButton#mapToolTeamButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 1px 10px;
    color: {TEXT_MUTED};
    text-align: center;
    font-size: 8pt;
    font-weight: 600;
}}
QToolButton#mapToolTeamButton:hover {{
    background: {SURFACE_HOVER};
    color: {TEXT};
}}
QToolButton#mapToolTeamButton[team="BE"]:checked {{
    background: rgba(78, 152, 232, 0.22);
    border-color: rgba(102, 174, 248, 0.45);
    color: #dbeafe;
}}
QToolButton#mapToolTeamButton[team="NF"]:checked {{
    background: rgba(224, 96, 96, 0.22);
    border-color: rgba(242, 136, 136, 0.45);
    color: #fee2e2;
}}
QToolButton#mapToolTeamButton:disabled {{
    color: {TEXT_SUBTLE};
}}
QFrame#toolRailFlyout {{
    background: {SURFACE};
    border: 1px solid {BORDER_STRONG};
    border-radius: 5px;
}}
QLabel#toolRailFlyoutHeader {{
    color: {TEXT};
    font-weight: 600;
    font-size: 8.5pt;
    padding: 1px 4px;
}}

{build_viewport_header_stylesheet()}
QToolButton#popoverCheckRow {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 5px 8px;
    text-align: left;
    color: {TEXT};
    font-size: 9pt;
}}
QToolButton#popoverCheckRow:hover {{
    background: {SURFACE_HOVER};
}}
QToolButton#popoverCheckRow:checked {{
    background: {ACCENT_SOFT};
    border-color: rgba(92, 156, 230, 120);
    color: #ffffff;
    font-weight: 600;
}}
QToolButton#popoverCheckRow:disabled {{
    color: {TEXT_SUBTLE};
}}
QLabel#popoverSectionTitle {{
    color: {TEXT_MUTED};
    font-weight: 600;
    font-size: 7.5pt;
    letter-spacing: 0.9px;
    padding: 6px 12px 3px 12px;
}}
QLabel#popoverRowSub {{
    color: {TEXT_MUTED};
    font-size: 8pt;
    padding: 0 8px 3px 8px;
}}

/* Docked studio contextual tool-options & selection action bar */
QFrame#toolContextBar {{
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #202228, stop:1 #1b1d22);
    border: none;
    border-top: 1px solid #323640;
    border-radius: 0px;
}}
QScrollArea#toolOptionScroll,
QScrollArea#toolOptionScroll > QWidget > QWidget,
QWidget#toolContextStrip {{
    background: transparent;
    border: none;
}}
QScrollArea#toolOptionScroll QScrollBar:horizontal {{
    height: 4px;
    margin: 0px;
    background: transparent;
}}
QScrollArea#toolOptionScroll QScrollBar::handle:horizontal {{
    background: #3d424e;
    border-radius: 2px;
    min-width: 28px;
}}
QFrame#toolOptionSegGroup {{
    background: #141519;
    border: 1px solid #2b2f38;
    border-radius: 5px;
}}
QToolButton#toolOptionSegment {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3.5px;
    padding: 0px 6px;
    min-width: 0px;
    color: #9ba2b0;
    font-size: 8.5pt;
    font-weight: 500;
}}
QToolButton#toolOptionSegment:hover {{
    color: #eef1f6;
    background: #252831;
}}
QToolButton#toolOptionSegment:checked {{
    background: {ACCENT};
    border-color: #72acef;
    color: {ACCENT_TEXT};
    font-weight: 600;
}}
QToolButton#toolOptionSegment:disabled {{
    color: {TEXT_SUBTLE};
}}
QFrame#toolOptionDivider {{
    background: #2f333d;
    border: none;
}}
QToolButton#toolOptionStepper {{
    background: #23262d;
    border: 1px solid #30343e;
    border-radius: 4px;
    padding: 0px 5px;
    min-width: 0px;
    color: #b4bcc9;
    font-family: monospace;
    font-size: 8pt;
}}
QToolButton#toolOptionStepper:hover {{
    background: #2d313b;
    border-color: #444a58;
    color: #ffffff;
}}
QToolButton#toolOptionStepper:pressed {{
    background: #1b1d23;
}}
QToolButton#toolOptionChip,
QPushButton#toolOptionAction {{
    background: #23262d;
    border: 1px solid #30343e;
    border-radius: 4.5px;
    padding: 0px 8px;
    min-width: 0px;
    color: #cfd5df;
    font-size: 8.5pt;
    font-weight: 500;
}}
QToolButton#toolOptionChip:hover,
QPushButton#toolOptionAction:hover {{
    background: #2c303a;
    border-color: #444a58;
    color: #ffffff;
}}
QToolButton#toolOptionChip:checked {{
    background: {ACCENT_SOFT};
    border-color: {ACCENT};
    color: #ffffff;
    font-weight: 600;
}}
QToolButton#toolOptionChip:disabled,
QPushButton#toolOptionAction:disabled {{
    color: {TEXT_SUBTLE};
    background: #1b1d22;
    border-color: #272a32;
}}
QPushButton#toolOptionGhost {{
    background: transparent;
    border: 1px solid #2e323c;
    border-radius: 4.5px;
    padding: 0px 8px;
    min-width: 0px;
    color: #9ba2b0;
    font-size: 8.5pt;
    font-weight: 500;
}}
QPushButton#toolOptionGhost:hover {{
    background: #282b34;
    border-color: #444a58;
    color: #eef1f6;
}}
QPushButton#toolOptionGhost:disabled {{
    color: #4d525e;
    border-color: #24272f;
}}
QPushButton#toolOptionPrimary {{
    background: {ACCENT};
    border: 1px solid #72acef;
    border-radius: 4.5px;
    padding: 0px 10px;
    color: {ACCENT_TEXT};
    font-size: 8.7pt;
    font-weight: 600;
}}
QPushButton#toolOptionPrimary:hover {{
    background: {ACCENT_HOVER};
}}
QPushButton#toolOptionPrimary:disabled {{
    background: #23262d;
    border-color: #2d3039;
    color: {TEXT_SUBTLE};
}}
QPushButton#toolOptionDanger {{
    background: rgba(220, 87, 92, 26);
    border: 1px solid rgba(220, 87, 92, 118);
    border-radius: 4.5px;
    padding: 0px 11px;
    color: #f4a4a8;
    font-size: 8.7pt;
    font-weight: 600;
}}
QPushButton#toolOptionDanger:hover {{
    background: #c9454b;
    border-color: #e4666b;
    color: #ffffff;
}}
QPushButton#toolOptionDanger:pressed {{
    background: #a8373d;
    border-color: #c9454b;
    color: #ffffff;
}}
QComboBox#toolOptionCombo {{
    background: #141519;
    border: 1px solid #2e323c;
    border-radius: 4.5px;
    padding: 0px 8px;
    min-height: 24px;
    color: {TEXT};
    font-size: 8.7pt;
}}
QComboBox#toolOptionCombo:hover {{
    border-color: #444a58;
}}
QComboBox#toolOptionCombo:focus {{
    border-color: {ACCENT};
}}
QFrame#selectionIdentityChip {{
    background: #141519;
    border: 1px solid #30343e;
    border-radius: 4.5px;
}}
QLabel#selectionIdentityLabel {{
    color: #e8ecf2;
    font-weight: 600;
    font-size: 8.7pt;
    background: transparent;
}}

/* Subtle corner HUD & fallback hint */
QLabel#mapHint {{
    background: rgba(21, 22, 24, 225);
    border: 1px solid {BORDER_STRONG};
    border-radius: 4px;
    padding: 4px 12px;
    color: {TEXT};
}}
QLabel#mapCursorHud {{
    background: rgba(21, 22, 24, 210);
    border: 1px solid {BORDER};
    border-radius: 3px;
    padding: 3px 8px;
    color: #cfd4dc;
    font-family: monospace;
    font-size: 8.5pt;
}}
QLabel#sectionTitle {{
    color: {ACCENT};
    font-weight: 600;
    font-size: 10pt;
}}
QLabel#panelTitle {{
    color: {TEXT_MUTED};
    font-weight: 600;
    letter-spacing: 0.8px;
}}
QFrame#inspectorMinimapSection[radar="true"] {{
    background: rgba(20, 22, 27, 238);
    border: 1px solid #343944;
    border-radius: 7px;
}}
"""


def dark_palette() -> QPalette:
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: BACKGROUND,
        QPalette.ColorRole.WindowText: TEXT,
        QPalette.ColorRole.Base: BACKGROUND,
        QPalette.ColorRole.AlternateBase: SURFACE,
        QPalette.ColorRole.ToolTipBase: SURFACE_RAISED,
        QPalette.ColorRole.ToolTipText: TEXT,
        QPalette.ColorRole.Text: TEXT,
        QPalette.ColorRole.Button: SURFACE_RAISED,
        QPalette.ColorRole.ButtonText: TEXT,
        QPalette.ColorRole.BrightText: ERROR,
        QPalette.ColorRole.Highlight: ACCENT,
        QPalette.ColorRole.HighlightedText: ACCENT_TEXT,
        QPalette.ColorRole.Link: ACCENT,
        QPalette.ColorRole.PlaceholderText: TEXT_MUTED,
    }
    for role, colour in roles.items():
        palette.setColor(role, QColor(colour))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(TEXT_SUBTLE))
    return palette


_THEME_APPLIED_PROPERTY = "_mapire_theme_applied"


def apply_theme(app: QApplication, *, force: bool = False) -> None:
    """Apply the Mapire Terrain Forge dark theme to ``app`` (idempotent).

    Skips redundant ``setStyle`` / ``setPalette`` / ``setStyleSheet`` calls when
    the exact stylesheet and Fusion style are already active on ``app`` unless
    ``force=True`` is requested.
    """

    if not force and bool(app.property(_THEME_APPLIED_PROPERTY)):
        style = app.style()
        if (
            style is not None
            and style.objectName().casefold() in ("", "fusion")
            and app.styleSheet() == STYLE_SHEET
        ):
            return
    app.setStyle("Fusion")
    app.setPalette(dark_palette())
    app.setStyleSheet(STYLE_SHEET)
    app.setProperty(_THEME_APPLIED_PROPERTY, True)


__all__ = [
    "ACCENT",
    "ACCENT_HOVER",
    "ACCENT_SOFT",
    "ACCENT_TEXT",
    "BACKGROUND",
    "BORDER",
    "BORDER_STRONG",
    "ERROR",
    "STUDIO_BORDER",
    "STUDIO_BORDER_STRONG",
    "STUDIO_CANVAS",
    "STUDIO_CARD",
    "STUDIO_RAISED",
    "STYLE_SHEET",
    "SUCCESS",
    "SURFACE",
    "SURFACE_HOVER",
    "SURFACE_RAISED",
    "TEXT",
    "TEXT_MUTED",
    "TEXT_SUBTLE",
    "WARN",
    "apply_theme",
    "dark_palette",
]
