"""Pure-core Source Engine live ``light`` / ``light_spot`` evaluator and Top-K GPU budget selector.

Evaluates authentic Valve VRAD lighting conventions directly from VMF ``SceneObject``
keyvalues (separate ``pitch`` override vs. ``AngleVectors(angles)``, ``_light``, ``_cone``,
``_inner_cone``, and attenuation/falloff distances), filters out overlay-deleted,
visgroup-hidden, and Quick-Hidden lights so zero ghost light is ever emitted, and selects
a deterministic Top-K (default 64) light budget where currently selected lights ALWAYS have
highest priority.

Pure Core + stdlib only — zero Qt, OpenGL, ``srctools``, ``source/``, ``ui/``, or ``tools/``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math
from typing import Any, Iterable, Mapping, Sequence

from ..accent_lights import StaticAccentLight

VMF_LIVE_LIGHT_CLASSES: frozenset[str] = frozenset(("light", "light_spot", "light_dynamic"))
VMF_DIRECTIONAL_LIGHT_CLASSES: frozenset[str] = frozenset(("light_spot", "light_environment"))
DEFAULT_MAX_LIVE_LIGHTS: int = 64


@dataclass(frozen=True)
class VmfLiveLight:
    """Resolved Source Engine live light ready for OpenGL 3.3 uniform upload & 3D gizmos."""

    object_id: str
    hammer_id: int | None
    classname: str
    is_spot: bool
    origin: tuple[float, float, float]
    dir_xyz: tuple[float, float, float]
    pitch_degrees: float
    yaw_degrees: float
    color_rgb: tuple[int, int, int]
    intensity: float
    inner_cone: float
    outer_cone: float
    fifty_percent_distance: float
    zero_percent_distance: float
    is_selected: bool = False

    def to_static_accent_light(self) -> StaticAccentLight:
        return StaticAccentLight(
            light_id=self.object_id,
            light_kind="light_spot" if self.is_spot else "light",
            x=float(self.origin[0]),
            y=float(self.origin[1]),
            z=float(self.origin[2]),
            pitch_degrees=float(self.pitch_degrees),
            yaw_degrees=float(self.yaw_degrees),
            dir_xyz=self.dir_xyz,
            color_rgb=self.color_rgb,
            intensity=float(self.intensity),
            inner_cone=float(self.inner_cone),
            outer_cone=float(self.outer_cone),
            fifty_percent_distance=float(self.fifty_percent_distance),
            zero_percent_distance=float(self.zero_percent_distance),
            source_tag="vmf_live_light",
        )


def is_vmf_light_classname(classname: str | None) -> bool:
    """Return True when *classname* is a live-previewable Source point/spot light entity."""
    return str(classname or "").strip().lower() in VMF_LIVE_LIGHT_CLASSES


def is_directional_light_classname(classname: str | None) -> bool:
    """Return True when *classname* uses VRAD's separate ``pitch`` override (``light_spot`` / ``light_environment``)."""
    return str(classname or "").strip().lower() in VMF_DIRECTIONAL_LIGHT_CLASSES


def _safe_float(raw: Any, default: float) -> float:
    if raw is None:
        return float(default)
    text = str(raw).strip()
    if not text:
        return float(default)
    try:
        val = float(text.split()[0])
    except (ValueError, IndexError):
        return float(default)
    return val if math.isfinite(val) else float(default)


def _optional_float(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        val = float(text.split()[0])
    except (ValueError, IndexError):
        return None
    return val if math.isfinite(val) else None


def _normalize3(dx: float, dy: float, dz: float) -> tuple[float, float, float]:
    mag = math.sqrt(dx * dx + dy * dy + dz * dz)
    if mag <= 1e-9:
        return (0.0, 0.0, -1.0)
    return (dx / mag, dy / mag, dz / mag)


def resolve_source_light_direction(
    angles: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pitch_kv: str | float | None = None,
) -> tuple[tuple[float, float, float], float, float]:
    """Resolve Source Engine ``light_spot`` / ``light_environment`` aim direction.

    Follows exact Valve VRAD ``ParseLightSpot`` / ``ParseLightEnvironment`` convention:
    - When separate ``pitch`` keyvalue is present and **non-zero** (``abs(pitch) > 1e-6``),
      it overrides ``angles[0]`` with negative-down sign (``pitch "-90"`` -> ``(0, 0, -1)``;
      ``+90`` -> ``(0, 0, +1)``).
    - When ``pitch`` is absent, empty, or ``0`` / ``"0"`` (VRAD ``FloatForKey`` returns ``0.0``
      and executes ``if (!pitch) pitch = angles[0]``), falls back to Source
      ``AngleVectors(angles)`` where positive ``angles[0]`` tilts downward
      (``angles "45 90 0"`` with ``pitch "0"`` -> ``(0, cos 45°, -sin 45°)``).

    Returns ``(unit_dir_xyz, source_pitch_deg, yaw_deg)`` where ``source_pitch_deg`` uses the
    negative-down ``pitch`` convention.
    """
    a_pitch = float(angles[0]) if len(angles) >= 1 else 0.0
    a_yaw = float(angles[1]) if len(angles) >= 2 else 0.0
    pitch_override = _optional_float(pitch_kv)

    yaw_rad = math.radians(a_yaw)
    if pitch_override is not None and abs(pitch_override) > 1e-6:
        eff_pitch = max(-90.0, min(90.0, float(pitch_override)))
        p_rad = math.radians(eff_pitch)
        dx = math.cos(p_rad) * math.cos(yaw_rad)
        dy = math.cos(p_rad) * math.sin(yaw_rad)
        dz = math.sin(p_rad)
    else:
        p_rad = math.radians(a_pitch)
        dx = math.cos(p_rad) * math.cos(yaw_rad)
        dy = math.cos(p_rad) * math.sin(yaw_rad)
        dz = -math.sin(p_rad)
        eff_pitch = max(-90.0, min(90.0, -a_pitch))
    return (_normalize3(dx, dy, dz), eff_pitch, a_yaw)


def resolve_source_light_qangle(
    angles: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pitch_kv: str | float | None = None,
) -> tuple[float, float, float]:
    """Return effective Source ``QAngle(pitch, yaw, roll)`` honoring non-zero ``pitch`` KV override."""
    a_pitch = float(angles[0]) if len(angles) >= 1 else 0.0
    a_yaw = float(angles[1]) if len(angles) >= 2 else 0.0
    a_roll = float(angles[2]) if len(angles) >= 3 else 0.0
    pitch_override = _optional_float(pitch_kv)
    if pitch_override is not None and abs(pitch_override) > 1e-6:
        q_pitch = max(-90.0, min(90.0, -float(pitch_override)))
        return (q_pitch, a_yaw, a_roll)
    return (a_pitch, a_yaw, a_roll)


def format_source_light_pitch_kv(angles: tuple[float, float, float]) -> str:
    """Convert Source ``QAngle(pitch, yaw, roll)`` (positive-down) to VRAD ``pitch`` KV (negative-down)."""
    a_pitch = float(angles[0]) if len(angles) >= 1 else 0.0
    val = max(-90.0, min(90.0, -a_pitch))
    rounded = round(val, 4)
    if abs(rounded) < 1e-6:
        return "0"
    text = f"{rounded:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def sync_source_light_pitch_kvs(
    classname: str,
    angles: tuple[float, float, float],
    kvs: Sequence[tuple[str, str]],
) -> tuple[tuple[str, str], ...]:
    """Atomically synchronize the separate ``pitch`` KV with ``angles`` for directional Source lights."""
    if not is_directional_light_classname(classname):
        return tuple((str(k), str(v)) for k, v in kvs)
    pitch_str = format_source_light_pitch_kv(angles)
    found = False
    out: list[tuple[str, str]] = []
    for k, v in kvs:
        if str(k).strip().lower() == "pitch":
            out.append(("pitch", pitch_str))
            found = True
        else:
            out.append((str(k), str(v)))
    if not found:
        out.append(("pitch", pitch_str))
    return tuple(out)


def parse_source_light_color(raw: Any) -> tuple[tuple[int, int, int], float]:
    """Parse Source ``_light`` (``"R G B [brightness]"``) into ``((r, g, b), intensity)``."""
    text = str(raw or "").strip()
    if not text:
        return ((255, 255, 255), 200.0)
    parts = text.replace(",", " ").split()
    nums: list[float] = []
    for tok in parts[:4]:
        try:
            v = float(tok)
        except ValueError:
            break
        if math.isfinite(v):
            nums.append(v)
    if len(nums) < 3:
        return ((255, 255, 255), 200.0)
    rgb = (
        max(0, min(255, int(round(nums[0])))),
        max(0, min(255, int(round(nums[1])))),
        max(0, min(255, int(round(nums[2])))),
    )
    intensity = max(0.0, float(nums[3])) if len(nums) >= 4 else 200.0
    return (rgb, intensity)


def _compute_falloff_distances(
    kvs: Mapping[str, str],
    intensity: float,
    *,
    is_spot: bool,
) -> tuple[float, float]:
    """Derive ``(fifty_percent_distance, zero_percent_distance)`` in HU from Source light KVs."""
    zero_d = _optional_float(kvs.get("_zero_percent_distance"))
    fifty_d = _optional_float(kvs.get("_fifty_percent_distance"))
    max_cap = _optional_float(kvs.get("_distance"))

    if zero_d is not None and zero_d > 0.0:
        z_dist = max(64.0, zero_d)
        f_dist = max(32.0, min(z_dist * 0.9, fifty_d)) if (fifty_d is not None and fifty_d > 0.0) else z_dist * 0.42
    elif fifty_d is not None and fifty_d > 0.0:
        f_dist = max(32.0, fifty_d)
        z_dist = max(f_dist * 2.4, 96.0)
    else:
        const_a = max(0.0, _safe_float(kvs.get("_constant_attn"), 0.0))
        lin_a = max(0.0, _safe_float(kvs.get("_linear_attn"), 0.0))
        quad_a = max(0.0, _safe_float(kvs.get("_quadratic_attn"), 1.0))
        # Calibrated Source VRAD reach estimate so indoor/outdoor lamps preview naturally.
        scale = 1.25 if is_spot else 1.0
        if quad_a > 0.0:
            est = math.sqrt(max(intensity, 1.0) / max(quad_a * 0.00055, 1e-6)) * scale
        elif lin_a > 0.0:
            est = (max(intensity, 1.0) / max(lin_a * 0.08, 1e-4)) * scale
        else:
            est = (384.0 + max(intensity, 1.0) * 1.4 / max(1.0 + const_a, 1.0)) * scale
        z_dist = max(192.0, min(4096.0, est))
        f_dist = z_dist * 0.42

    if max_cap is not None and max_cap > 0.0:
        z_dist = max(64.0, min(z_dist, max_cap))
        f_dist = min(f_dist, z_dist * 0.85)
    return (float(f_dist), float(z_dist))


def parse_vmf_light_entity(
    obj: Any,
    *,
    is_selected: bool = False,
) -> VmfLiveLight | None:
    """Convert one VMF ``SceneObject`` into a :class:`VmfLiveLight`, or ``None`` if not a live light."""
    cname = str(getattr(obj, "classname", "") or "").strip().lower()
    if cname not in VMF_LIVE_LIGHT_CLASSES:
        return None
    raw_kvs = getattr(obj, "kv", None)
    if not raw_kvs:
        raw_kvs = getattr(obj, "keyvalues", None) or ()
    items = raw_kvs.items() if isinstance(raw_kvs, Mapping) else raw_kvs
    kvs = {str(k).strip().lower(): str(v) for k, v in items}
    rgb, intensity = parse_source_light_color(kvs.get("_light"))
    if intensity <= 0.0 or (rgb[0] == 0 and rgb[1] == 0 and rgb[2] == 0):
        return None

    is_spot = cname == "light_spot"
    if cname == "light_dynamic":
        outer_dyn = _safe_float(kvs.get("_cone"), 0.0)
        is_spot = 0.0 < outer_dyn < 179.0

    origin = tuple(float(c) for c in getattr(obj, "origin", (0.0, 0.0, 0.0)))
    angles = tuple(float(c) for c in getattr(obj, "angles", (0.0, 0.0, 0.0)))
    pitch_kv = kvs.get("pitch")
    dir_xyz, eff_pitch, eff_yaw = resolve_source_light_direction(
        (angles[0], angles[1], angles[2]) if len(angles) >= 3 else (0.0, 0.0, 0.0),
        pitch_kv=pitch_kv,
    )

    if is_spot:
        outer_cone = max(1.0, min(89.5, _safe_float(kvs.get("_cone"), 45.0)))
        inner_default = min(30.0, outer_cone)
        inner_cone = max(0.0, min(outer_cone, _safe_float(kvs.get("_inner_cone"), inner_default)))
    else:
        outer_cone = 180.0
        inner_cone = 180.0

    fifty_d, zero_d = _compute_falloff_distances(kvs, intensity, is_spot=is_spot)
    return VmfLiveLight(
        object_id=str(getattr(obj, "object_id", "")),
        hammer_id=getattr(obj, "hammer_id", None),
        classname=cname,
        is_spot=is_spot,
        origin=(origin[0], origin[1], origin[2]),
        dir_xyz=dir_xyz,
        pitch_degrees=eff_pitch,
        yaw_degrees=eff_yaw,
        color_rgb=rgb,
        intensity=intensity,
        inner_cone=inner_cone,
        outer_cone=outer_cone,
        fifty_percent_distance=fifty_d,
        zero_percent_distance=zero_d,
        is_selected=bool(is_selected),
    )


def extract_vmf_live_lights(
    backend: Any,
    *,
    selected_ids: Iterable[str] = (),
) -> tuple[VmfLiveLight, ...]:
    """Extract all visible, non-deleted, non-Quick-Hidden VMF lights from *backend*."""
    if backend is None:
        return ()
    sel_set = frozenset(str(x) for x in selected_ids if x)
    overlay = getattr(backend, "overlay", None)
    deleted_hids = overlay.deleted_hammer_ids() if overlay is not None else frozenset()
    qh_state = getattr(backend, "quick_hide_state", None)
    vg_hidden = (
        backend.visgroup_hidden_object_ids()
        if hasattr(backend, "visgroup_hidden_object_ids")
        else frozenset()
    )

    out: list[VmfLiveLight] = []
    for obj in backend.objects.active_objects():
        oid = str(getattr(obj, "object_id", ""))
        hid = getattr(obj, "hammer_id", None)
        if hid is not None and hid in deleted_hids:
            continue
        if oid in vg_hidden:
            continue
        if qh_state is not None and qh_state.is_active:
            if oid in qh_state.hidden_object_ids:
                continue
            if qh_state.isolated_active and oid not in qh_state.isolated_object_ids:
                continue
        parsed = parse_vmf_light_entity(obj, is_selected=(oid in sel_set))
        if parsed is not None:
            out.append(parsed)
    out.sort(key=lambda lt: (0 if lt.is_selected else 1, lt.object_id))
    return tuple(out)


def is_light_only_overlay_diff(backend: Any, before_doc: Any, after_doc: Any) -> bool:
    """Return True iff the diff ``before_doc -> after_doc`` touches ONLY visual live-light parameters.

    Strict Spur B P1-8 invariant: deleting/adding a light, changing ``targetname``, or modifying
    ``connections`` / ``entity_io_overrides`` MUST return False so ``IO_TOPOLOGY`` (I/O graph,
    broken outputs, and 3D I/O arrows) updates immediately.
    """
    if backend is None or before_doc is None or after_doc is None or before_doc == after_doc:
        return False
    from .vmf_overlay_domains import compute_overlay_change_mask, is_light_visual_only_mask

    base_map = getattr(backend, "_base_by_hammer_id", None)
    if base_map is None:
        base_map = {}
        if hasattr(backend, "base_object_by_hammer_id"):
            seen_hids = {
                int(ov.hammer_id)
                for ov in (*getattr(before_doc, "entity_overrides", ()), *getattr(after_doc, "entity_overrides", ()))
            }
            for hid in seen_hids:
                obj = backend.base_object_by_hammer_id(hid)
                if obj is not None:
                    base_map[hid] = obj
    mask = compute_overlay_change_mask(before_doc, after_doc, base_map)
    return is_light_visual_only_mask(mask)


def select_top_k_vmf_lights(
    lights: Sequence[VmfLiveLight],
    focus_xyz: tuple[float, float, float],
    *,
    max_lights: int = DEFAULT_MAX_LIVE_LIGHTS,
    z_scale: float = 1.0,
) -> tuple[VmfLiveLight, ...]:
    """Deterministic Top-K selection where selected lights ALWAYS precede unselected camera-nearest ones."""
    cap = max(0, int(max_lights))
    if cap <= 0 or not lights:
        return ()
    fx, fy, fz = float(focus_xyz[0]), float(focus_xyz[1]), float(focus_xyz[2])
    zs = float(z_scale)
    ordered = sorted(
        lights,
        key=lambda lt: (
            0 if lt.is_selected else 1,
            round(
                (lt.origin[0] - fx) ** 2
                + (lt.origin[1] - fy) ** 2
                + (lt.origin[2] * zs - fz) ** 2,
                3,
            ),
            lt.object_id,
        ),
    )
    return tuple(ordered[:cap])


__all__ = [
    "DEFAULT_MAX_LIVE_LIGHTS",
    "VMF_DIRECTIONAL_LIGHT_CLASSES",
    "VMF_LIVE_LIGHT_CLASSES",
    "VmfLiveLight",
    "extract_vmf_live_lights",
    "format_source_light_pitch_kv",
    "is_directional_light_classname",
    "is_light_only_overlay_diff",
    "is_vmf_light_classname",
    "parse_source_light_color",
    "parse_vmf_light_entity",
    "resolve_source_light_direction",
    "resolve_source_light_qangle",
    "select_top_k_vmf_lights",
    "sync_source_light_pitch_kvs",
]
