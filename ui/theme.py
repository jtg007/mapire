"""Application look: Mapire 'Terrain Forge' neutral dark studio theme (D-164).

Deep neutral charcoal surfaces (``#151618`` / ``#1c1d20`` / ``#24262b``) keep 3D
viewport colours colour-accurate, separated by 1px hairline dividers instead of
floating cards.  Brenodi steel-blue (``#5c9ce6``) acts as the single calm primary
accent, with Northern Faction crimson (``#dc575c``) reserved for destructive or
error states.  Purely visual: no widget behaviour depends on the theme.
"""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

BACKGROUND = "#151618"
SURFACE = "#1c1d20"
SURFACE_RAISED = "#24262b"
SURFACE_HOVER = "#2d3036"
BORDER = "#2c2f36"
BORDER_STRONG = "#3d414b"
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
QToolBar QToolButton#expertToggle {{
    background: {BACKGROUND};
    border: 1px solid {BORDER};
    border-radius: 3px;
    padding: 3px 10px;
    color: {TEXT_MUTED};
}}
QToolBar QToolButton#expertToggle:hover {{
    border-color: {BORDER_STRONG};
    color: {TEXT};
}}
QToolBar QToolButton#expertToggle:checked {{
    background: {ACCENT_SOFT};
    color: {TEXT};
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
    background: {BACKGROUND};
}}
QTabWidget::pane {{
    border: none;
    border-top: 1px solid {BORDER};
    background: {SURFACE};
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

/* Clean inspector section framing */
QFrame#inspectorSection {{
    background: transparent;
    border: none;
    border-bottom: 1px solid {BORDER};
}}
QFrame#inspectorSectionPlain,
QFrame#inspectorMinimapSection {{
    background: transparent;
    border: none;
}}
QFrame#inspectorMinimapSection[pinned="true"] {{
    background: {SURFACE};
    border: none;
    border-top: 1px solid {BORDER};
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

/* Buttons — clear primary vs. secondary hierarchy */
QPushButton {{
    background: {SURFACE_RAISED};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 5px 12px;
    color: {TEXT};
}}
QPushButton:hover {{
    background: {SURFACE_HOVER};
    border-color: {BORDER_STRONG};
}}
QPushButton:pressed {{
    background: {BORDER};
}}
QPushButton:disabled {{
    color: {TEXT_SUBTLE};
    background: {SURFACE};
    border-color: {BORDER};
}}
QPushButton#primaryButton {{
    background: {ACCENT};
    color: {ACCENT_TEXT};
    border: 1px solid {ACCENT};
    border-radius: 4px;
    padding: 6px 14px;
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
    background: {SURFACE_RAISED};
    color: {TEXT_SUBTLE};
    border-color: {BORDER};
}}
QPushButton#subtleButton {{
    background: transparent;
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 4px 10px;
    color: {TEXT_MUTED};
}}
QPushButton#subtleButton:hover {{
    background: {SURFACE_HOVER};
    color: {TEXT};
    border-color: {BORDER_STRONG};
}}

/* Inputs & dropdowns */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
    background: {BACKGROUND};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 3px 7px;
    min-height: 20px;
    color: {TEXT};
    selection-background-color: {ACCENT};
    selection-color: {ACCENT_TEXT};
}}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: {BORDER_STRONG};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {{
    border-color: {ACCENT};
}}
QLineEdit:read-only {{
    color: {TEXT_MUTED};
}}
QComboBox::drop-down {{
    border: none;
    width: 22px;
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
}}

/* Lists, tables, splitters, scrollbars */
QTableView, QTableWidget, QListView, QTreeView {{
    background: {BACKGROUND};
    alternate-background-color: {SURFACE};
    gridline-color: {BORDER};
    border: 1px solid {BORDER};
    border-radius: 4px;
}}
QHeaderView::section {{
    background: {SURFACE_RAISED};
    color: {TEXT_MUTED};
    border: none;
    border-right: 1px solid {BORDER};
    border-bottom: 1px solid {BORDER};
    padding: 4px 6px;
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

/* Unified docked viewport header bar (2D & 3D) */
QFrame#viewportHeader {{
    background: {SURFACE};
    border: none;
    border-bottom: 1px solid {BORDER};
    border-radius: 0px;
}}
QFrame#viewportSegmentGroup {{
    background: {BACKGROUND};
    border: 1px solid {BORDER};
    border-radius: 4px;
}}
QFrame#mapOverlay {{
    background: rgba(24, 25, 29, 232);
    border: 1px solid {BORDER_STRONG};
    border-radius: 4px;
}}
QFrame#mapOverlay[docked="true"] {{
    background: transparent;
    border: none;
    border-radius: 0px;
}}
QFrame#mapOverlaySeparator {{
    background: {BORDER};
    border: none;
}}
QToolButton#mapSegmentButton {{
    background: transparent;
    border: none;
    border-radius: 3px;
    padding: 3px 10px;
    color: {TEXT_MUTED};
    font-size: 9pt;
}}
QToolButton#mapSegmentButton:hover {{
    color: {TEXT};
    background: {SURFACE_HOVER};
}}
QToolButton#mapSegmentButton:checked {{
    background: {ACCENT};
    color: {ACCENT_TEXT};
    font-weight: 600;
}}
QToolButton#mapSegmentButton:disabled {{
    color: {TEXT_SUBTLE};
}}
QToolButton#minimapSegmentButton {{
    background: transparent;
    border: none;
    border-radius: 3px;
    padding: 2px 4px;
    color: {TEXT_MUTED};
    font-size: 8.5pt;
}}
QToolButton#minimapSegmentButton:hover {{
    color: {TEXT};
    background: {SURFACE_HOVER};
}}
QToolButton#minimapSegmentButton:checked {{
    background: {ACCENT};
    color: {ACCENT_TEXT};
    font-weight: 600;
}}
QToolButton#minimapSegmentButton:disabled {{
    color: {TEXT_SUBTLE};
}}
QToolButton#minimapOverlayToggle {{
    background: {SURFACE_RAISED};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 2px 6px;
    color: {TEXT_MUTED};
    font-size: 8.5pt;
}}
QToolButton#minimapOverlayToggle:hover {{
    color: {TEXT};
    background: {SURFACE_HOVER};
    border-color: {BORDER_STRONG};
}}
QToolButton#minimapOverlayToggle:checked {{
    background: {ACCENT_SOFT};
    border-color: {ACCENT};
    color: {TEXT};
    font-weight: 600;
}}
QToolButton#minimapOverlayToggle:disabled {{
    color: {TEXT_SUBTLE};
    background: {SURFACE};
    border-color: {BORDER};
}}
QToolButton#minimapHeaderButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    padding: 2px;
    color: {TEXT_MUTED};
}}
QToolButton#minimapHeaderButton:hover {{
    background: {SURFACE_HOVER};
    border-color: {BORDER_STRONG};
    color: {TEXT};
}}
QToolButton#minimapHeaderButton:checked {{
    background: {ACCENT_SOFT};
    border-color: {ACCENT};
    color: {TEXT};
}}
QToolButton#mapLayerButton {{
    background: {SURFACE_RAISED};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 3px 9px;
    color: {TEXT_MUTED};
    font-size: 9pt;
}}
QToolButton#mapLayerButton:hover {{
    color: {TEXT};
    background: {SURFACE_HOVER};
    border-color: {BORDER_STRONG};
}}
QToolButton#mapLayerButton:checked {{
    background: {ACCENT_SOFT};
    border-color: {ACCENT};
    color: {TEXT};
    font-weight: 600;
}}
QToolButton#mapLayerButton:disabled {{
    color: {TEXT_SUBTLE};
    background: {SURFACE};
    border-color: {BORDER};
}}
QToolButton#mapLayerButton::menu-indicator {{
    image: none;
    width: 0px;
}}
QToolButton#mapLayerSplitButton {{
    background: {SURFACE_RAISED};
    border: 1px solid {BORDER};
    border-radius: 4px;
    padding: 3px 22px 3px 9px;
    color: {TEXT_MUTED};
    font-size: 9pt;
}}
QToolButton#mapLayerSplitButton:hover {{
    color: {TEXT};
    background: {SURFACE_HOVER};
    border-color: {BORDER_STRONG};
}}
QToolButton#mapLayerSplitButton:disabled {{
    color: {TEXT_SUBTLE};
    background: {SURFACE};
    border-color: {BORDER};
}}
QToolButton#mapLayerSplitButton::menu-button {{
    border: none;
    border-left: 1px solid {BORDER};
    border-top-right-radius: 4px;
    border-bottom-right-radius: 4px;
    width: 16px;
    background: transparent;
}}
QToolButton#mapLayerSplitButton::menu-button:hover {{
    background: {SURFACE_HOVER};
}}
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

/* Bottom Blender-style active tool context strip */
QFrame#activeToolBanner {{
    background: #17181c;
    border: none;
    border-top: 1px solid {BORDER};
    border-radius: 0px;
}}
QLabel#activeToolBadge {{
    background: {ACCENT_SOFT};
    border: 1px solid {ACCENT};
    border-radius: 3px;
    padding: 1px 7px;
    color: #ffffff;
    font-weight: 600;
    font-size: 8.8pt;
}}
QLabel#activeToolBadge[selectMode="true"] {{
    background: {SURFACE_RAISED};
    border-color: {BORDER};
    color: {TEXT};
}}
QLabel#activeToolAction {{
    color: {TEXT_MUTED};
    font-size: 8.8pt;
}}
QLabel#activeToolFeedback {{
    background: rgba(94, 194, 133, 28);
    border: 1px solid rgba(94, 194, 133, 95);
    border-radius: 3px;
    padding: 1px 7px;
    color: #b7eed0;
    font-size: 8.5pt;
}}
QPushButton#exitToolButton {{
    background: {SURFACE_RAISED};
    border: 1px solid {ACCENT};
    border-radius: 3px;
    padding: 2px 9px;
    color: {TEXT};
    font-weight: 600;
    font-size: 8.5pt;
}}
QPushButton#exitToolButton:hover {{
    background: {ACCENT};
    color: {ACCENT_TEXT};
}}
QPushButton#helpGuideButton {{
    background: transparent;
    border: 1px solid {BORDER};
    border-radius: 3px;
    padding: 2px 8px;
    color: {TEXT_MUTED};
    font-size: 8.5pt;
}}
QPushButton#helpGuideButton:hover {{
    background: {SURFACE_HOVER};
    color: {TEXT};
    border-color: {BORDER_STRONG};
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


def apply_theme(app: QApplication) -> None:
    """Apply the Mapire Terrain Forge dark theme to ``app`` (idempotent)."""

    app.setStyle("Fusion")
    app.setPalette(dark_palette())
    app.setStyleSheet(STYLE_SHEET)


__all__ = [
    "ACCENT",
    "ACCENT_HOVER",
    "ACCENT_SOFT",
    "ACCENT_TEXT",
    "BACKGROUND",
    "BORDER",
    "BORDER_STRONG",
    "ERROR",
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
