"""Interactive Triple-A 3D asset preview card for the VMF Scene Inspector.

Renders live orbitable 3D previews for ANY selected VMF entity right at the top of the
Inspector (both single-entity and multi-select Batch Edit):
- StudioMDL ``.mdl`` assets (props, trees, rocks, Empires buildings, vehicles, flags) decoded
  asynchronously off the Qt main thread with per-triangle VTF texture colors and 3-point lighting.
- Brush entities (``func_*``, ``trigger_*``, clip volumes) in true Hammer-unit proportions.
- Light entities (``light_environment``, ``light_spot``, ``light``, ``env_sun``) tinted with
  their live ``_light`` RGB color and oriented directional cone.
- Point & gameplay entities (spawns, commanders, resources, logic) as faction-tinted 3D markers.

Strictly free of direct ``source.*`` and ``tools.*`` imports and secondary OpenGL contexts.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any
import weakref

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Slot
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import QApplication, QFrame, QPushButton, QSizePolicy, QWidget

from core.scene import SceneObject, is_vmf_light_classname

from .inspector_preview_raster import rasterize_textured_preview_zbuffer
from .vpk_asset_worker import (
    InspectorPreviewMesh,
    VpkModelPreviewRequest,
    VpkModelPreviewResult,
    VpkModelPreviewWorker,
)

_MAX_CACHE_ENTRIES = 48
_DEFAULT_YAW = 0.68
_DEFAULT_PITCH = 0.34


def _kv_lookup(obj: SceneObject, key: str) -> str:
    kl = key.lower()
    for k, v in obj.kv:
        if str(k).lower() == kl:
            return str(v).strip()
    return ""


def _parse_skin(obj: SceneObject) -> int:
    raw = _kv_lookup(obj, "skin")
    if not raw:
        return 0
    try:
        return max(0, int(float(raw)))
    except (TypeError, ValueError):
        return 0


def _parse_light_rgb(obj: SceneObject) -> tuple[float, float, float]:
    raw = _kv_lookup(obj, "_light") or _kv_lookup(obj, "rendercolor")
    if raw:
        parts = raw.split()
        if len(parts) >= 3:
            try:
                r = max(0.0, min(255.0, float(parts[0]))) / 255.0
                g = max(0.0, min(255.0, float(parts[1]))) / 255.0
                b = max(0.0, min(255.0, float(parts[2]))) / 255.0
                if max(r, g, b) > 0.02:
                    return (r, g, b)
            except (TypeError, ValueError):
                pass
    return (1.0, 0.90, 0.66)


def _entity_role_color(obj: SceneObject) -> tuple[float, float, float]:
    cls = obj.classname.lower()
    if obj.faction == "BE" or "_be_" in cls or "imp_" in cls:
        return (0.34, 0.62, 0.96)
    if obj.faction == "NF" or "_nf_" in cls:
        return (0.88, 0.36, 0.32)
    if "trigger" in cls:
        return (0.88, 0.60, 0.24)
    if "clip" in cls or "restrict" in cls:
        return (0.30, 0.72, 0.80)
    if "resource" in cls or "cap" in cls or "flag" in cls:
        return (0.86, 0.72, 0.30)
    if cls.startswith("func_"):
        return (0.44, 0.62, 0.84)
    return (0.56, 0.64, 0.76)


def _make_box_mesh(
    size_xyz: tuple[float, float, float],
    rgb: tuple[float, float, float],
    *,
    model_path: str = "",
) -> InspectorPreviewMesh:
    dx, dy, dz = (max(8.0, float(size_xyz[0])), max(8.0, float(size_xyz[1])), max(8.0, float(size_xyz[2])))
    hx, hy, hz = 0.5 * dx, 0.5 * dy, 0.5 * dz
    v = np.array(
        [
            [-hx, -hy, -hz],
            [+hx, -hy, -hz],
            [+hx, +hy, -hz],
            [-hx, +hy, -hz],
            [-hx, -hy, +hz],
            [+hx, -hy, +hz],
            [+hx, +hy, +hz],
            [-hx, +hy, +hz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [4, 5, 6], [4, 6, 7],  # +Z top
            [0, 2, 1], [0, 3, 2],  # -Z bottom
            [1, 2, 6], [1, 6, 5],  # +X
            [0, 4, 7], [0, 7, 3],  # -X
            [2, 3, 7], [2, 7, 6],  # +Y
            [0, 1, 5], [0, 5, 4],  # -Y
        ],
        dtype=np.int32,
    )
    normals = np.array(
        [
            [0, 0, 1], [0, 0, 1],
            [0, 0, -1], [0, 0, -1],
            [1, 0, 0], [1, 0, 0],
            [-1, 0, 0], [-1, 0, 0],
            [0, 1, 0], [0, 1, 0],
            [0, -1, 0], [0, -1, 0],
        ],
        dtype=np.float32,
    )
    tris = v[faces]
    tri_rgb = np.broadcast_to(np.asarray(rgb, dtype=np.float32), (len(tris), 3)).copy()
    radius = max(float(np.linalg.norm([dx, dy, dz])) * 0.5, 16.0)
    return InspectorPreviewMesh(
        tris=np.ascontiguousarray(tris, dtype=np.float32),
        tri_rgb=np.ascontiguousarray(tri_rgb, dtype=np.float32),
        tri_norm=np.ascontiguousarray(normals, dtype=np.float32),
        bounds_size=(dx, dy, dz),
        radius=radius,
        base_z=-hz,
        total_tris=len(tris),
        model_path=model_path,
    )


def _make_sphere_and_ray_mesh(
    rgb: tuple[float, float, float],
    *,
    pitch_deg: float = -45.0,
    yaw_deg: float = 0.0,
    directional: bool = True,
    model_path: str = "",
) -> InspectorPreviewMesh:
    r = 26.0
    lat_n, lon_n = 7, 14
    tri_list: list[np.ndarray] = []
    nrm_list: list[np.ndarray] = []
    rgb_list: list[tuple[float, float, float]] = []
    for i in range(lat_n):
        t0 = -0.5 * math.pi + math.pi * (i / lat_n)
        t1 = -0.5 * math.pi + math.pi * ((i + 1) / lat_n)
        for j in range(lon_n):
            p0 = math.tau * (j / lon_n)
            p1 = math.tau * ((j + 1) / lon_n)
            pts = [
                np.array([math.cos(t0) * math.cos(p0), math.cos(t0) * math.sin(p0), math.sin(t0)], dtype=np.float32),
                np.array([math.cos(t0) * math.cos(p1), math.cos(t0) * math.sin(p1), math.sin(t0)], dtype=np.float32),
                np.array([math.cos(t1) * math.cos(p1), math.cos(t1) * math.sin(p1), math.sin(t1)], dtype=np.float32),
                np.array([math.cos(t1) * math.cos(p0), math.cos(t1) * math.sin(p0), math.sin(t1)], dtype=np.float32),
            ]
            for a, b, c in ((pts[0], pts[1], pts[2]), (pts[0], pts[2], pts[3])):
                tri_list.append(np.stack((a * r, b * r, c * r), axis=0))
                nm = a + b + c
                nrm_list.append(nm / max(float(np.linalg.norm(nm)), 1e-6))
                rgb_list.append(rgb)

    if directional:
        pr = math.radians(max(-89.0, min(89.0, float(pitch_deg))))
        yr = math.radians(float(yaw_deg))
        fwd = np.array([math.cos(pr) * math.cos(yr), math.cos(pr) * math.sin(yr), math.sin(pr)], dtype=np.float32)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(float(np.dot(fwd, up))) > 0.96:
            up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        side = np.cross(fwd, up)
        side /= max(float(np.linalg.norm(side)), 1e-6)
        u2 = np.cross(side, fwd)
        tip = fwd * 74.0
        base_c = fwd * 30.0
        cone_r = 12.0
        cone_rgb = (min(1.0, rgb[0] * 0.92 + 0.08), min(1.0, rgb[1] * 0.92 + 0.08), min(1.0, rgb[2] * 0.85))
        seg = 10
        for k in range(seg):
            a0 = math.tau * (k / seg)
            a1 = math.tau * ((k + 1) / seg)
            p0 = base_c + (side * math.cos(a0) + u2 * math.sin(a0)) * cone_r
            p1 = base_c + (side * math.cos(a1) + u2 * math.sin(a1)) * cone_r
            tri_list.append(np.stack((p0, p1, tip), axis=0))
            n = np.cross(p1 - p0, tip - p0)
            nrm_list.append(n / max(float(np.linalg.norm(n)), 1e-6))
            rgb_list.append(cone_rgb)

    tris = np.ascontiguousarray(np.stack(tri_list, axis=0), dtype=np.float32)
    nrms = np.ascontiguousarray(np.stack(nrm_list, axis=0), dtype=np.float32)
    rgbs = np.ascontiguousarray(np.asarray(rgb_list, dtype=np.float32))
    all_pts = tris.reshape(-1, 3)
    bmin = all_pts.min(axis=0)
    bmax = all_pts.max(axis=0)
    ext = np.maximum(bmax - bmin, 1.0)
    return InspectorPreviewMesh(
        tris=tris,
        tri_rgb=rgbs,
        tri_norm=nrms,
        bounds_size=(float(ext[0]), float(ext[1]), float(ext[2])),
        radius=max(float(np.linalg.norm(ext)) * 0.5, 42.0),
        base_z=float(bmin[2]) - 8.0,
        total_tris=len(tris),
        model_path=model_path,
    )


def _make_point_marker_mesh(rgb: tuple[float, float, float], *, model_path: str = "") -> InspectorPreviewMesh:
    s = 28.0
    top = np.array([0.0, 0.0, s * 1.15], dtype=np.float32)
    bot = np.array([0.0, 0.0, -s * 1.15], dtype=np.float32)
    ring = [
        np.array([s, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, s, 0.0], dtype=np.float32),
        np.array([-s, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, -s, 0.0], dtype=np.float32),
    ]
    tris_l: list[np.ndarray] = []
    nrms_l: list[np.ndarray] = []
    rgbs_l: list[tuple[float, float, float]] = []
    for k in range(4):
        a, b = ring[k], ring[(k + 1) % 4]
        for tri in (np.stack((a, b, top)), np.stack((b, a, bot))):
            tris_l.append(tri)
            n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            nrms_l.append(n / max(float(np.linalg.norm(n)), 1e-6))
            rgbs_l.append(rgb)
    # Subtle forward (+X) arrow wedge
    arrow_rgb = (0.94, 0.80, 0.34)
    p_tip = np.array([s * 1.85, 0.0, 0.0], dtype=np.float32)
    p_l = np.array([s * 1.10, +s * 0.36, 0.0], dtype=np.float32)
    p_r = np.array([s * 1.10, -s * 0.36, 0.0], dtype=np.float32)
    p_u = np.array([s * 1.10, 0.0, +s * 0.24], dtype=np.float32)
    p_d = np.array([s * 1.10, 0.0, -s * 0.24], dtype=np.float32)
    for tri in (
        np.stack((p_l, p_u, p_tip)),
        np.stack((p_u, p_r, p_tip)),
        np.stack((p_r, p_d, p_tip)),
        np.stack((p_d, p_l, p_tip)),
    ):
        tris_l.append(tri)
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        nrms_l.append(n / max(float(np.linalg.norm(n)), 1e-6))
        rgbs_l.append(arrow_rgb)

    return InspectorPreviewMesh(
        tris=np.ascontiguousarray(np.stack(tris_l, axis=0), dtype=np.float32),
        tri_rgb=np.ascontiguousarray(np.asarray(rgbs_l, dtype=np.float32)),
        tri_norm=np.ascontiguousarray(np.stack(nrms_l, axis=0), dtype=np.float32),
        bounds_size=(64.0, 64.0, 64.0),
        radius=54.0,
        base_z=-s * 1.18,
        total_tris=len(tris_l),
        model_path=model_path,
    )


def _mesh_for_non_mdl_entity(obj: SceneObject) -> tuple[InspectorPreviewMesh, bool, str]:
    """Build an instant 3D studio preview mesh for brush, light, or point entities."""

    cls = obj.classname.lower()
    if is_vmf_light_classname(obj.classname) or cls in ("light_environment", "env_sun"):
        rgb = _parse_light_rgb(obj)
        pitch_raw = _kv_lookup(obj, "pitch")
        pitch = float(pitch_raw) if pitch_raw else float(obj.angles[0] if obj.angles else -45.0)
        yaw = float(obj.angles[1]) if obj.angles else 0.0
        directional = cls in ("light_environment", "light_spot", "env_sun")
        return (
            _make_sphere_and_ray_mesh(rgb, pitch_deg=pitch, yaw_deg=yaw, directional=directional, model_path=cls),
            False,
            f"Light · RGB ({int(rgb[0]*255)}, {int(rgb[1]*255)}, {int(rgb[2]*255)})",
        )

    has_brush_bounds = (
        obj.bounds_min is not None
        and obj.bounds_max is not None
        and not obj.bounds_is_fallback
        and (
            (obj.model is not None and str(obj.model).startswith("*"))
            or cls.startswith(("func_", "trigger_", "emp_comm_restrict", "emp_eng_restrict"))
        )
    )
    if has_brush_bounds and obj.bounds_min is not None and obj.bounds_max is not None:
        sz = (
            max(8.0, float(obj.bounds_max[0] - obj.bounds_min[0])),
            max(8.0, float(obj.bounds_max[1] - obj.bounds_min[1])),
            max(8.0, float(obj.bounds_max[2] - obj.bounds_min[2])),
        )
        return (_make_box_mesh(sz, _entity_role_color(obj), model_path=cls), True, "Brush volume")

    return (_make_point_marker_mesh(_entity_role_color(obj), model_path=cls), False, obj.classname)


class InspectorModelPreview3DWidget(QFrame):
    """Interactive turntable 3D Studio Preview card mounted at the top of the Inspector."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("inspectorModelPreview3D")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(184)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setMouseTracking(False)

        self._game_dir: Path | None = None
        self._model_library: Any = None
        self._mesh: InspectorPreviewMesh | None = None
        self._draw_wire_edges: bool = False
        self._title_text: str = ""
        self._count_badge: str = ""
        self._size_badge: str = ""
        self._subtitle_hint: str = "Drag orbit · R-drag zoom"
        self._loading: bool = False
        self._active_request_key: tuple[str, int] | None = None

        self._yaw: float = _DEFAULT_YAW
        self._pitch: float = _DEFAULT_PITCH
        self._zoom: float = 1.0
        self._drag_pos: QPointF | None = None
        self._drag_mode: str = ""
        self._spinning: bool = True
        self._rendered_image: QImage | None = None
        self._rendered_key: tuple[object, ...] | None = None

        self._cache: OrderedDict[tuple[str, str, int], InspectorPreviewMesh] = OrderedDict()
        self._job_counter: int = 0
        self._thread: QThread | None = None
        self._worker: VpkModelPreviewWorker | None = None
        self._retiring: list[tuple[QThread, VpkModelPreviewWorker]] = []
        self._closing: bool = False

        # Tiny discreet turntable pause/play button in bottom-right corner
        self.spin_toggle_btn = QPushButton("⏸", self)
        self.spin_toggle_btn.setObjectName("kvResetCellButton")
        self.spin_toggle_btn.setToolTip("Pause / resume 3D turntable rotation")
        self.spin_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.spin_toggle_btn.setFixedSize(26, 22)
        self.spin_toggle_btn.clicked.connect(self._toggle_spin)

        self._timer = QTimer(self)
        self._timer.setInterval(55)
        self._timer.timeout.connect(self._on_spin_tick)

        self._weak_self = weakref.ref(self)
        self._about_to_quit_cb = None
        app = QApplication.instance()
        if app is not None:
            ref = self._weak_self
            def _on_quit() -> None:
                obj = ref()
                if obj is not None:
                    obj.cleanup()
            self._about_to_quit_cb = _on_quit
            app.aboutToQuit.connect(_on_quit)
        self.setVisible(False)

    # ------------------------------------------------------------------ Public API

    def set_asset_context(self, game_dir: Path | str | None, model_library: Any = None) -> None:
        new_dir = Path(game_dir) if game_dir else None
        changed = new_dir != self._game_dir or model_library is not self._model_library
        self._game_dir = new_dir
        self._model_library = model_library
        if changed:
            self._cache.clear()
            if self._active_request_key is not None and self.isVisible():
                mdl_path, skin = self._active_request_key
                self._request_mdl_preview(mdl_path, skin)

    def set_selected_objects(
        self,
        primary: SceneObject | None,
        selected_objects: Sequence[SceneObject] = (),
        *,
        visible_in_context: bool = True,
    ) -> None:
        objs = tuple(selected_objects)
        if not objs and primary is not None:
            objs = (primary,)
        if primary is None and objs:
            primary = objs[0]

        if primary is None or not visible_in_context:
            self._cancel_active_worker()
            self._active_request_key = None
            self._loading = False
            self._mesh = None
            self.setVisible(False)
            self._sync_timer_state()
            return

        self.setVisible(True)
        mdl = str(primary.model or "").strip().replace("\\", "/")
        is_mdl = mdl.lower().endswith(".mdl")
        skin = _parse_skin(primary) if is_mdl else 0

        # Title & multi-select badge
        if is_mdl:
            self._title_text = mdl.rsplit("/", 1)[-1]
        else:
            self._title_text = primary.classname
        if len(objs) >= 2:
            same_mdl = is_mdl and all(
                str(o.model or "").strip().replace("\\", "/").lower() == mdl.lower() for o in objs
            )
            self._count_badge = f"×{len(objs)}" if same_mdl else f"1 / {len(objs)}"
        else:
            self._count_badge = f"skin {skin}" if (is_mdl and skin > 0) else ""

        if is_mdl:
            req_key = (mdl.lower(), skin)
            cached = self._lookup_cache(mdl, skin)
            if cached is not None:
                self._cancel_active_worker()
                self._active_request_key = req_key
                self._loading = False
                self._apply_mesh(cached, wire_edges=False)
                self._subtitle_hint = f"{cached.total_tris:,} tris · Drag orbit"
                return

            # Show immediate proportional bounding-box placeholder while MDL decodes asynchronously
            self._active_request_key = req_key
            fallback_sz = (96.0, 96.0, 96.0)
            if primary.bounds_min is not None and primary.bounds_max is not None:
                fallback_sz = (
                    max(12.0, float(primary.bounds_max[0] - primary.bounds_min[0])),
                    max(12.0, float(primary.bounds_max[1] - primary.bounds_min[1])),
                    max(12.0, float(primary.bounds_max[2] - primary.bounds_min[2])),
                )
            placeholder = _make_box_mesh(fallback_sz, _entity_role_color(primary), model_path=mdl)
            self._apply_mesh(placeholder, wire_edges=True)

            if self._model_library is not None or (self._game_dir is not None and self._game_dir.is_dir()):
                self._loading = True
                self._size_badge = "Loading 3D…"
                self._subtitle_hint = "Decoding StudioMDL…"
                self._request_mdl_preview(mdl, skin)
            else:
                self._loading = False
                self._subtitle_hint = "Bounds preview · set Empires folder for MDL"
            self.update()
            return

        # Non-MDL entity (brush volume, light, gameplay / point entity)
        self._cancel_active_worker()
        self._active_request_key = None
        self._loading = False
        mesh, wire_edges, hint = _mesh_for_non_mdl_entity(primary)
        self._apply_mesh(mesh, wire_edges=wire_edges)
        self._subtitle_hint = f"{hint} · Drag orbit"

    def set_preview_mesh_direct(self, mesh: InspectorPreviewMesh | None, *, title: str = "") -> None:
        """Directly inject a prebuilt pure-NumPy mesh (useful for tests & instant previews)."""
        self._cancel_active_worker()
        self._loading = False
        if title:
            self._title_text = title
        if mesh is None:
            self._mesh = None
            self.update()
            return
        self._apply_mesh(mesh, wire_edges=False)
        self._subtitle_hint = f"{mesh.total_tris:,} tris · Drag orbit"

    def cleanup(self) -> None:
        self._closing = True
        self._timer.stop()
        if self._about_to_quit_cb is not None:
            app = QApplication.instance()
            if app is not None:
                try:
                    app.aboutToQuit.disconnect(self._about_to_quit_cb)
                except (RuntimeError, TypeError):
                    pass
            self._about_to_quit_cb = None
        self._cancel_active_worker(wait_ms=2000)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self.cleanup()
        super().closeEvent(event)

    # ------------------------------------------------------------------ Async Worker & Cache

    def _cache_key(self, model_path: str, skin: int) -> tuple[str, str, int]:
        dir_key = str(self._game_dir) if self._game_dir is not None else ""
        lib_tag = str(id(self._model_library)) if self._model_library is not None else dir_key
        return (lib_tag, model_path.strip().replace("\\", "/").lower(), int(skin))

    def _lookup_cache(self, model_path: str, skin: int) -> InspectorPreviewMesh | None:
        key = self._cache_key(model_path, skin)
        mesh = self._cache.get(key)
        if mesh is not None:
            self._cache.move_to_end(key)
        return mesh

    def _store_cache(self, model_path: str, skin: int, mesh: InspectorPreviewMesh) -> None:
        key = self._cache_key(model_path, skin)
        self._cache[key] = mesh
        self._cache.move_to_end(key)
        while len(self._cache) > _MAX_CACHE_ENTRIES:
            self._cache.popitem(last=False)

    def _cancel_active_worker(self, *, wait_ms: int = 0) -> None:
        if self._worker is not None:
            self._worker.cancel()
        if self._thread is not None:
            if wait_ms > 0:
                self._thread.quit()
                self._thread.wait(wait_ms)
            elif self._worker is not None:
                self._retiring.append((self._thread, self._worker))
            self._thread = None
            self._worker = None
        if wait_ms > 0 and self._retiring:
            for t, w in list(self._retiring):
                w.cancel()
                t.quit()
                t.wait(wait_ms)
            self._retiring.clear()

    def _request_mdl_preview(self, model_path: str, skin: int) -> None:
        if self._closing:
            return
        self._cancel_active_worker()
        self._job_counter += 1
        req = VpkModelPreviewRequest(
            job_id=self._job_counter,
            game_dir=self._game_dir,
            model_path=model_path,
            skin=int(skin),
            max_texture_px=256,
            model_library=self._model_library,
            build_inspector_mesh=True,
        )
        thread = QThread()
        worker = VpkModelPreviewWorker(req)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self._on_worker_completed, Qt.ConnectionType.QueuedConnection)
        worker.finished.connect(thread.quit, Qt.ConnectionType.DirectConnection)
        # Python owns `worker` via self._worker / self._retiring; never call worker.deleteLater() (avoids double-delete).
        thread.finished.connect(thread.deleteLater)
        ref = self._weak_self
        def _finish_cb(t: QThread = thread, w: VpkModelPreviewWorker = worker) -> None:
            obj = ref()
            if obj is not None:
                obj._on_thread_finished(t, w)
        thread.finished.connect(_finish_cb, Qt.ConnectionType.QueuedConnection)
        self._thread = thread
        self._worker = worker
        thread.start()

    @Slot(object)
    def _on_worker_completed(self, result: object) -> None:
        if self._closing or not isinstance(result, VpkModelPreviewResult):
            return
        req = result.request
        if req.job_id != self._job_counter:
            return
        self._loading = False
        req_key = (req.model_path.strip().replace("\\", "/").lower(), int(req.skin))
        if self._active_request_key != req_key:
            return
        if result.inspector_mesh is not None:
            self._store_cache(req.model_path, req.skin, result.inspector_mesh)
            self._apply_mesh(result.inspector_mesh, wire_edges=False)
            self._subtitle_hint = f"{result.inspector_mesh.total_tris:,} tris · Drag orbit"
        else:
            if self._mesh is not None:
                dx, dy, dz = self._mesh.bounds_size
                self._size_badge = f"{dx:.0f} × {dy:.0f} × {dz:.0f} HU"
            self._subtitle_hint = "MDL not in VPK · bounds preview"
            self.update()

    def _on_thread_finished(self, thread: QThread, worker: VpkModelPreviewWorker) -> None:
        if self._thread is thread:
            self._thread = None
        if self._worker is worker:
            self._worker = None
        self._retiring = [(t, w) for (t, w) in self._retiring if t is not thread]

    def _sync_timer_state(self) -> None:
        want = bool(self._spinning and not self._closing and self.isVisible() and self._mesh is not None)
        if want and not self._timer.isActive():
            self._timer.start()
        elif not want and self._timer.isActive():
            self._timer.stop()

    def _apply_mesh(self, mesh: InspectorPreviewMesh, *, wire_edges: bool) -> None:
        self._mesh = mesh
        self._draw_wire_edges = bool(wire_edges)
        self._rendered_image = None
        self._rendered_key = None
        dx, dy, dz = mesh.bounds_size
        self._size_badge = f"{dx:.0f} × {dy:.0f} × {dz:.0f} HU"
        self._sync_timer_state()
        self.update()

    # ------------------------------------------------------------------ Interaction

    def _toggle_spin(self) -> None:
        self._spinning = not self._spinning
        self.spin_toggle_btn.setText("⏸" if self._spinning else "▶")
        self._sync_timer_state()
        self.update()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._sync_timer_state()

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._timer.stop()
        super().hideEvent(event)

    def _on_spin_tick(self) -> None:
        if self._spinning and self._drag_pos is None and self.isVisible() and self._mesh is not None:
            self._yaw = (self._yaw + 0.022) % math.tau
            self.update()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self.spin_toggle_btn.move(max(4, self.width() - self.spin_toggle_btn.width() - 6), max(4, self.height() - self.spin_toggle_btn.height() - 6))

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.position()
            self._drag_mode = "orbit"
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self._drag_pos = event.position()
            self._drag_mode = "zoom"
            self.setCursor(Qt.CursorShape.SizeVerCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._drag_pos is not None:
            delta = event.position() - self._drag_pos
            self._drag_pos = event.position()
            if self._drag_mode == "orbit":
                self._yaw = (self._yaw + float(delta.x()) * 0.015) % math.tau
                self._pitch = max(-1.10, min(1.25, self._pitch + float(delta.y()) * 0.012))
            elif self._drag_mode == "zoom":
                self._zoom = max(0.55, min(2.20, self._zoom * math.exp(-float(delta.y()) * 0.01)))
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._drag_pos = None
        self._drag_mode = ""
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton:
            self._yaw = _DEFAULT_YAW
            self._pitch = _DEFAULT_PITCH
            self._zoom = 1.0
            self.update()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        # Only capture Ctrl+Wheel for zoom so normal wheel scrolling moves the Inspector scroll area cleanly.
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            dy = event.angleDelta().y()
            if dy != 0:
                self._zoom = max(0.55, min(2.20, self._zoom * (1.10 if dy > 0 else 1.0 / 1.10)))
                self.update()
                event.accept()
                return
        event.ignore()

    # ------------------------------------------------------------------ Studio Rendering

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = self.width(), self.height()
        if w <= 2 or h <= 2:
            painter.end()
            return

        # 1) Studio radial graphite backdrop
        rect = QRectF(0.5, 0.5, w - 1.0, h - 1.0)
        grad = QRadialGradient(w * 0.5, h * 0.44, max(w, h) * 0.68)
        grad.setColorAt(0.0, QColor("#1f2533"))
        grad.setColorAt(0.58, QColor("#151922"))
        grad.setColorAt(1.0, QColor("#0f1218"))
        painter.setBrush(QBrush(grad))
        painter.setPen(QPen(QColor("#2b3242"), 1.0))
        painter.drawRoundedRect(rect, 6.0, 6.0)

        # Clip 3D stage inside rounded frame
        painter.setClipRect(QRectF(2.0, 2.0, w - 4.0, h - 4.0))
        if self._mesh is not None:
            self._draw_stage_and_mesh(painter, w, h, self._mesh)
        self._draw_hud_overlays(painter, w, h)
        painter.end()

    def _project_points(
        self,
        pts: np.ndarray,
        w: int,
        h: int,
        radius: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        x1 = pts[..., 0] * cy - pts[..., 1] * sy
        y1 = pts[..., 0] * sy + pts[..., 1] * cy
        z1 = pts[..., 2]
        sx = x1
        sy_3d = z1 * cp - y1 * sp
        depth = y1 * cp + z1 * sp
        cam_dist = radius * 2.95
        scale = min(w, h) * 0.49 * self._zoom / max(radius, 1.0)
        persp = cam_dist / np.maximum(cam_dist - depth, radius * 0.35)
        px = w * 0.5 + sx * scale * persp
        py = h * 0.54 - sy_3d * scale * persp
        return px, py, depth

    def _draw_stage_and_mesh(
        self,
        painter: QPainter,
        w: int,
        h: int,
        mesh: InspectorPreviewMesh,
    ) -> None:
        # Turntable studio floor disc + cardinal crosshairs at mesh.base_z
        ring_r = max(mesh.radius * 0.88, 18.0)
        ang = np.linspace(0.0, math.tau, 33, dtype=np.float32)
        ring_pts = np.stack(
            (np.cos(ang) * ring_r, np.sin(ang) * ring_r, np.full_like(ang, mesh.base_z)),
            axis=-1,
        )
        rx, ry, _ = self._project_points(ring_pts, w, h, mesh.radius)
        ring_poly = QPolygonF([QPointF(float(rx[i]), float(ry[i])) for i in range(len(ang) - 1)])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(8, 10, 14, 96))
        painter.drawPolygon(ring_poly)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(110, 132, 168, 54), 1.0))
        painter.drawPolygon(ring_poly)

        axes_pts = np.array(
            [
                [-ring_r, 0.0, mesh.base_z],
                [+ring_r, 0.0, mesh.base_z],
                [0.0, -ring_r, mesh.base_z],
                [0.0, +ring_r, mesh.base_z],
            ],
            dtype=np.float32,
        )
        ax, ay, _ = self._project_points(axes_pts, w, h, mesh.radius)
        painter.setPen(QPen(QColor(110, 132, 168, 38), 1.0))
        painter.drawLine(QPointF(float(ax[0]), float(ay[0])), QPointF(float(ax[1]), float(ay[1])))
        painter.drawLine(QPointF(float(ax[2]), float(ay[2])), QPointF(float(ax[3]), float(ay[3])))

        # True per-pixel VTF-textured Z-buffer path for all real StudioMDL meshes (zero sorting artifacts!)
        if mesh.submeshes and not self._draw_wire_edges:
            key = (id(mesh), w, h, round(self._yaw, 3), round(self._pitch, 3), round(self._zoom, 3))
            if self._rendered_key != key or self._rendered_image is None:
                self._rendered_image = rasterize_textured_preview_zbuffer(
                    mesh, width=w, height=h, yaw=self._yaw, pitch=self._pitch, zoom=self._zoom
                )
                self._rendered_key = key
            painter.drawImage(0, 0, self._rendered_image)
            return

        # Procedural mesh path (brush boxes, light orbs, point markers)
        px, py, depth = self._project_points(mesh.tris, w, h, mesh.radius)
        if mesh.tri_no_cull is not None and not self._draw_wire_edges:
            area = (px[:, 1] - px[:, 0]) * (py[:, 2] - py[:, 0]) - (py[:, 1] - py[:, 0]) * (px[:, 2] - px[:, 0])
            keep_mask = (area < 0.0) | mesh.tri_no_cull
            vis_idxs = np.nonzero(keep_mask)[0]
        else:
            vis_idxs = np.arange(len(mesh.tris), dtype=np.int32)

        if vis_idxs.size == 0:
            return

        # 3-point studio lighting in camera-aligned frame
        cy, sy = math.cos(self._yaw), math.sin(self._yaw)
        cp, sp = math.cos(self._pitch), math.sin(self._pitch)
        n = mesh.tri_norm[vis_idxs]
        nx = n[:, 0] * cy - n[:, 1] * sy
        ny = n[:, 0] * sy + n[:, 1] * cy
        nz = n[:, 2]
        nv_z = -(ny * cp + nz * sp)

        key_nd = np.abs(nx * 0.48 - ny * 0.52 + nz * 0.71)
        hemi = np.clip(0.5 + 0.5 * nz, 0.0, 1.0)
        rim = np.power(np.clip(1.0 - np.abs(nv_z), 0.0, 1.0), 2.4) * 0.24

        r_gain = 0.26 + 0.72 * key_nd * 1.04 + 0.22 * hemi * 0.80 + rim * 0.85
        g_gain = 0.26 + 0.72 * key_nd * 1.01 + 0.22 * hemi * 0.88 + rim * 0.92
        b_gain = 0.27 + 0.72 * key_nd * 0.96 + 0.22 * hemi * 1.02 + rim * 1.05

        base_rgb = mesh.tri_rgb[vis_idxs]
        shaded = np.empty_like(base_rgb)
        shaded[:, 0] = np.clip(base_rgb[:, 0] * r_gain, 0.0, 1.0)
        shaded[:, 1] = np.clip(base_rgb[:, 1] * g_gain, 0.0, 1.0)
        shaded[:, 2] = np.clip(base_rgb[:, 2] * b_gain, 0.0, 1.0)
        rgb_u8 = (shaded * 255.0).astype(np.uint8)

        d_sub = depth[vis_idxs]
        sort_local = np.argsort(d_sub.mean(axis=1))
        wire_pen = QPen(QColor(215, 232, 255, 84), 0.9) if self._draw_wire_edges else Qt.PenStyle.NoPen
        # Disable AA during dense solid MDL polygon fill so adjacent wall triangles never show hairline cracks.
        if not self._draw_wire_edges and vis_idxs.size > 48:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.setPen(wire_pen)
        alpha = 185 if self._draw_wire_edges else 255
        for local_i in sort_local:
            idx = int(vis_idxs[local_i])
            c = rgb_u8[local_i]
            painter.setBrush(QBrush(QColor(int(c[0]), int(c[1]), int(c[2]), alpha)))
            painter.drawPolygon(
                QPolygonF(
                    (
                        QPointF(float(px[idx, 0]), float(py[idx, 0])),
                        QPointF(float(px[idx, 1]), float(py[idx, 1])),
                        QPointF(float(px[idx, 2]), float(py[idx, 2])),
                    )
                )
            )
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    def _draw_hud_overlays(self, painter: QPainter, w: int, h: int) -> None:
        title_font = QFont(self.font())
        title_font.setPointSizeF(8.3)
        title_font.setBold(True)
        painter.setFont(title_font)
        fm_t = QFontMetrics(title_font)

        # Top-left title pill (+ count/skin chip)
        if self._title_text:
            max_title_w = max(80, w - 155)
            elided = fm_t.elidedText(self._title_text, Qt.TextElideMode.ElideMiddle, max_title_w)
            pill_text = f"{elided}  {self._count_badge}" if self._count_badge else elided
            tw = fm_t.horizontalAdvance(pill_text) + 14
            pill_rect = QRectF(7.0, 7.0, min(tw, w - 14), 20.0)
            painter.setPen(QPen(QColor(56, 68, 90, 150), 1.0))
            painter.setBrush(QColor(15, 18, 25, 188))
            painter.drawRoundedRect(pill_rect, 4.0, 4.0)
            painter.setPen(QColor("#e5ecf8"))
            painter.drawText(pill_rect.adjusted(7, 0, -7, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, pill_text)

        # Top-right HU dimensions / loading pill
        if self._size_badge:
            meta_font = QFont(self.font())
            meta_font.setPointSizeF(7.8)
            meta_font.setFamily("monospace")
            painter.setFont(meta_font)
            fm_m = QFontMetrics(meta_font)
            sw = fm_m.horizontalAdvance(self._size_badge) + 12
            if sw < w - 110:
                s_rect = QRectF(w - sw - 7.0, 7.0, sw, 20.0)
                painter.setPen(QPen(QColor(56, 68, 90, 130), 1.0))
                painter.setBrush(QColor(15, 18, 25, 178))
                painter.drawRoundedRect(s_rect, 4.0, 4.0)
                painter.setPen(QColor("#8fc7ff") if self._loading else QColor("#98a4ba"))
                painter.drawText(s_rect, Qt.AlignmentFlag.AlignCenter, self._size_badge)

        # Bottom-left subtle hint
        hint_font = QFont(self.font())
        hint_font.setPointSizeF(7.6)
        painter.setFont(hint_font)
        painter.setPen(QColor(146, 158, 178, 175))
        painter.drawText(QRectF(8.0, h - 22.0, max(40.0, w - 44.0), 16.0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self._subtitle_hint)


__all__ = ["InspectorModelPreview3DWidget"]
