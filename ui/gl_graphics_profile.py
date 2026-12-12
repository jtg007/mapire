"""Three-tier 3D viewport graphics profile (Auto | Desktop / High | Laptop / iGPU) & playtest idle policy.

Keeps ``Preview = Export`` 100% invariant: only viewport render density (DPR cap),
shadow-map resolution/PCF taps, and fast-triplanar fragment sampling vary across tiers;
terrain heights, collisions, VIS blockers, and picking remain bit-identical.

Boundary rules:
  - Zero ``source.*`` or ``tools.*`` imports.
  - Strictly ``< 1,000`` lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QSizePolicy, QToolButton, QWidget

from .viewport_header_style import (
    HEADER_CONTROL_HEIGHT,
    HEADER_SEGMENT_INNER_HEIGHT,
    style_segment_group_frame,
)


class GraphicsProfileMode(str, Enum):
    """User-selectable 3D viewport graphics profile."""

    AUTO = "auto"
    DESKTOP_HIGH = "desktop_high"
    LAPTOP_IGPU = "laptop_igpu"


@dataclass(frozen=True)
class ResolvedGraphicsProfile:
    """Effective runtime OpenGL rendering parameters derived from profile mode + GPU renderer."""

    selected_mode: GraphicsProfileMode
    effective_tier: GraphicsProfileMode  # DESKTOP_HIGH or LAPTOP_IGPU
    dpr_cap: float
    shadow_map_size: int
    shadow_fast_pcf: bool
    fast_triplanar: bool
    detected_renderer: str = ""

    @property
    def is_laptop_igpu(self) -> bool:
        return self.effective_tier is GraphicsProfileMode.LAPTOP_IGPU

    def display_summary(self) -> str:
        tier_label = "Laptop / iGPU" if self.is_laptop_igpu else "Desktop / High"
        gpu_part = f" · GPU: {self.detected_renderer}" if self.detected_renderer else ""
        if self.selected_mode is GraphicsProfileMode.AUTO:
            return f"Auto → {tier_label}{gpu_part}"
        return f"{tier_label}{gpu_part}"


# Dedicated discrete GPUs MUST always remain on Desktop / High under Auto.
_DEDICATED_GPU_RE = re.compile(
    r"("
    r"nvidia|geforce|rtx\s*\d|gtx\s*\d|quadro|titan|tesla|ada\s+generation|"
    r"radeon(?:\(tm\))?\s+rx\b(?!\s+vega\s*(?:[3-9]|1[01])\b)|"
    r"radeon(?:\(tm\))?\s*(?:pro\s+w|pro\s+v|r9|r7\s+3[6789]0|fury|vii|vega\s+(?:56|64))|"
    r"\bnavi\s*(?:10|12|14|21|22|23|24|31|32|33|44|48)\b|"
    r"intel.*arc(?:\(tm\))?\s*(?:a\d{3}|b\d{3}|pro\s+a)"
    r")",
    re.IGNORECASE,
)

# Integrated laptop GPUs, APUs, mobile GPUs, and software rasterizers -> Laptop / iGPU under Auto.
_INTEGRATED_GPU_RE = re.compile(
    r"("
    r"intel.*(?:uhd|hd\s+graphics|iris|xe\s+graphics|arc(?:\(tm\))?\s+graphics|mesa\s+intel|gen\d+|kbl|cfl|icl|tgl|adl|rpl|mtl|lnl|arl)|"
    r"amd\s+radeon(?:\(tm\))?\s+graphics|"
    r"radeon(?:\(tm\))?\s+(?:(?:rx\s+)?vega\s*(?:[3-9]|1[01])\b|\d{3}m\b)|"
    r"\b(?:renoir|cezanne|barcelo|rembrandt|phoenix|hawk\s*point|strix|raphael|granite\s+ridge|picasso|raven|mendocino|vangogh|lucienne)\b|"
    r"qualcomm|adreno|mali-|powervr|"
    r"llvmpipe|softpipe|swrast|swiftshader|microsoft\s+basic\s+render"
    r")",
    re.IGNORECASE,
)


def parse_graphics_profile_mode(raw: object) -> GraphicsProfileMode:
    """Parse stored QSettings/CLI string into a :class:`GraphicsProfileMode` (defaulting to AUTO)."""

    if isinstance(raw, GraphicsProfileMode):
        return raw
    text = str(raw or "").strip().lower()
    if text in ("desktop", "desktop_high", "high"):
        return GraphicsProfileMode.DESKTOP_HIGH
    if text in ("laptop", "laptop_igpu", "igpu", "low"):
        return GraphicsProfileMode.LAPTOP_IGPU
    return GraphicsProfileMode.AUTO


def is_integrated_gpu_renderer(renderer: str, vendor: str = "") -> bool:
    """Return True when OpenGL ``GL_RENDERER``/``GL_VENDOR`` identifies an integrated laptop iGPU."""

    combined = f"{vendor or ''} {renderer or ''}".strip()
    if not combined:
        return False
    # Check integrated AMD APU/Intel iGPU patterns before broad vendor checks, while protecting
    # dedicated RX/RTX/GTX/Arc-discrete cards first.
    if _DEDICATED_GPU_RE.search(combined):
        return False
    return bool(_INTEGRATED_GPU_RE.search(combined))


def resolve_graphics_profile(
    mode: GraphicsProfileMode | str,
    *,
    renderer: str = "",
    vendor: str = "",
) -> ResolvedGraphicsProfile:
    """Resolve user-selected mode + detected OpenGL renderer into concrete render settings."""

    parsed = parse_graphics_profile_mode(mode)
    if parsed is GraphicsProfileMode.AUTO:
        tier = (
            GraphicsProfileMode.LAPTOP_IGPU
            if is_integrated_gpu_renderer(renderer, vendor)
            else GraphicsProfileMode.DESKTOP_HIGH
        )
    else:
        tier = parsed

    if tier is GraphicsProfileMode.LAPTOP_IGPU:
        return ResolvedGraphicsProfile(
            selected_mode=parsed,
            effective_tier=GraphicsProfileMode.LAPTOP_IGPU,
            dpr_cap=1.0,
            shadow_map_size=1024,
            shadow_fast_pcf=True,
            fast_triplanar=True,
            detected_renderer=str(renderer or "").strip(),
        )
    return ResolvedGraphicsProfile(
        selected_mode=parsed,
        effective_tier=GraphicsProfileMode.DESKTOP_HIGH,
        dpr_cap=2.0,
        shadow_map_size=2048,
        shadow_fast_pcf=False,
        fast_triplanar=False,
        detected_renderer=str(renderer or "").strip(),
    )


def evaluate_playtest_idle_step(
    idle_ticks: int,
    *,
    has_keys_down: bool,
    has_animated_env: bool,
    is_laptop_profile: bool,
) -> tuple[bool, int, bool]:
    """Compute ``(should_redraw, next_interval_ms, should_pause_timer)`` when playtest state is stationary.

    - Active input (``has_keys_down``): keep crisp 60 Hz (``16 ms``) polling, no extra idle redraw.
    - Brief settle window (``idle_ticks < 12``, ~200 ms): keep ``16 ms`` ready for rapid taps.
    - Stationary with no animated grass/water OR on ``Laptop / iGPU``: pause timer completely (``0 Hz``)
      until any key press, mouse look, wheel, or mode change wakes it immediately.
    - Stationary on ``Desktop / High`` with animated grass/water: throttle to gentle ``200 ms`` (5 Hz)
      for ~3 seconds, then pause timer cleanly until user input resumes.
    """

    if has_keys_down:
        return (False, 16, False)
    ticks = max(0, int(idle_ticks))
    if ticks < 12:
        return (False, 16, False)
    if is_laptop_profile or not has_animated_env:
        return (False, 16, True)
    if ticks < 27:
        return (True, 200, False)
    return (False, 200, True)


class GraphicsProfileMenuRow(QWidget):
    """Segmented ``Auto | Desktop | Laptop / iGPU`` selector embedded in the 3D Overlays popover."""

    profile_selected = Signal(object)  # GraphicsProfileMode

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._mode = GraphicsProfileMode.AUTO

        outer = QHBoxLayout(self)
        outer.setContentsMargins(8, 3, 8, 5)
        outer.setSpacing(0)

        seg_frame = QFrame(self)
        seg_layout = style_segment_group_frame(seg_frame, height=HEADER_CONTROL_HEIGHT)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.profile_buttons: dict[GraphicsProfileMode, QToolButton] = {}
        specs = (
            (
                GraphicsProfileMode.AUTO,
                "Auto",
                "Automatically select Desktop / High for dedicated GPUs and Laptop / iGPU for integrated laptop GPUs.",
            ),
            (
                GraphicsProfileMode.DESKTOP_HIGH,
                "Desktop",
                "Full Desktop / High quality: native HiDPI (up to 2x), 2048px shadows (9-tap PCF), full macro triplanar.",
            ),
            (
                GraphicsProfileMode.LAPTOP_IGPU,
                "Laptop / iGPU",
                "Optimized for integrated laptop GPUs: 1x DPR cap, 1024px shadows (4-tap PCF), fast triplanar (100% identical Preview = Export).",
            ),
        )
        for mode, label, tip in specs:
            btn = QToolButton(seg_frame)
            btn.setObjectName("mapSegmentButton")
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setCheckable(True)
            btn.setFixedHeight(HEADER_SEGMENT_INNER_HEIGHT)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.setText(label)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _checked=False, chosen=mode: self.profile_selected.emit(chosen))
            self._group.addButton(btn)
            seg_layout.addWidget(btn, 1)
            self.profile_buttons[mode] = btn

        outer.addWidget(seg_frame, 1)
        self.set_mode(GraphicsProfileMode.AUTO)

    @property
    def current_mode(self) -> GraphicsProfileMode:
        return self._mode

    def set_mode(self, mode: GraphicsProfileMode, *, resolved: ResolvedGraphicsProfile | None = None) -> None:
        self._mode = parse_graphics_profile_mode(mode)
        for key, btn in self.profile_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key is self._mode)
            btn.blockSignals(False)
        if resolved is not None:
            summary = resolved.display_summary()
            self.setToolTip(summary)
            auto_btn = self.profile_buttons.get(GraphicsProfileMode.AUTO)
            if auto_btn is not None:
                auto_btn.setToolTip(
                    f"{summary}\nAuto detects integrated laptop GPUs via GL_RENDERER while keeping dedicated desktop GPUs on Desktop / High."
                )


__all__ = [
    "GraphicsProfileMenuRow",
    "GraphicsProfileMode",
    "ResolvedGraphicsProfile",
    "evaluate_playtest_idle_step",
    "is_integrated_gpu_renderer",
    "parse_graphics_profile_mode",
    "resolve_graphics_profile",
]
