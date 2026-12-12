"""Revision-tracked GPU instance VBO cache and transform packing for StudioMDL props."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import numpy as np
from PySide6.QtGui import QOpenGLContext
from PySide6.QtOpenGL import QOpenGLBuffer

from .gl_buffer_streaming import upload_buffer_zero_copy

# Instance layout per prop: [x, y, z, scale, rot_c0(3), rot_c1(3), rot_c2(3)] = 13 float32 = 52 B.
PROP_INSTANCE_FLOATS = 13
PROP_INSTANCE_STRIDE = PROP_INSTANCE_FLOATS * 4


def pack_prop_instance_buffer(instances: Sequence[object]) -> np.ndarray:
    """Pack prop transforms into a contiguous ``(N, 13)`` float32 buffer for GL instancing.

    Layout per instance (52 bytes):
      ``[x, y, z, scale, rot_col0(3), rot_col1(3), rot_col2(3)]``
    matching ``mat3(aInstRot0, aInstRot1, aInstRot2) == uRotMat`` identically.
    """

    n = len(instances)
    if n == 0:
        return np.empty((0, PROP_INSTANCE_FLOATS), dtype=np.float32)
    xs = np.fromiter((float(inst.x) for inst in instances), dtype=np.float64, count=n)
    ys = np.fromiter((float(inst.y) for inst in instances), dtype=np.float64, count=n)
    zs = np.fromiter((float(inst.z) for inst in instances), dtype=np.float64, count=n)
    scales = np.fromiter((float(inst.scale) for inst in instances), dtype=np.float64, count=n)
    pitch = np.radians(np.fromiter((float(inst.pitch_degrees) for inst in instances), dtype=np.float64, count=n))
    yaw = np.radians(np.fromiter((float(inst.yaw_degrees) for inst in instances), dtype=np.float64, count=n))
    roll = np.radians(np.fromiter((float(inst.roll_degrees) for inst in instances), dtype=np.float64, count=n))

    sp, cp = np.sin(pitch), np.cos(pitch)
    sy, cy = np.sin(yaw), np.cos(yaw)
    sr, cr = np.sin(roll), np.cos(roll)

    out = np.empty((n, PROP_INSTANCE_FLOATS), dtype=np.float32)
    out[:, 0] = xs
    out[:, 1] = ys
    out[:, 2] = zs
    out[:, 3] = scales
    # Column 0 of Valve AngleMatrix(pitch, yaw, roll)
    out[:, 4] = cp * cy
    out[:, 5] = cp * sy
    out[:, 6] = -sp
    # Column 1
    out[:, 7] = sr * sp * cy - cr * sy
    out[:, 8] = sr * sp * sy + cr * cy
    out[:, 9] = sr * cp
    # Column 2
    out[:, 10] = cr * sp * cy + sr * sy
    out[:, 11] = cr * sp * sy - sr * cy
    out[:, 12] = cr * cp
    return np.ascontiguousarray(out)


class GLPropInstanceCache:
    """Revision-tracked GPU instance VBO cache keyed by ``(slot, model_path, skin)``.

    Never keys on Python object addresses (``id(...)``). Call ``sync_slot(slot, groups)``
    whenever a logical prop-group dictionary changes: only models whose ``PropInstance``
    sequence actually changed receive an incremented monotonic revision and re-upload.
    """

    def __init__(self, max_entries: int = 256) -> None:
        self._max_entries = max(32, int(max_entries))
        # key (slot, model_path, skin) -> (revision, snapshot_or_none, vbo, count, cap_bytes)
        self._entries: dict[
            tuple[str, str, int], tuple[int, tuple[object, ...] | None, QOpenGLBuffer, int, int]
        ] = {}
        self._slot_lists: dict[tuple[str, str], list[object]] = {}
        self._slot_skin_buckets: dict[tuple[str, str], dict[int, list[object]]] = {}
        self._slot_skin_pos_bounds: dict[
            tuple[str, str, int], tuple[tuple[float, float, float], tuple[float, float, float], float]
        ] = {}
        self._model_revisions: dict[tuple[str, str], int] = {}
        self._tracked_slots: set[str] = set()
        self._revision: int = 0
        self._deferred_destroy: list[QOpenGLBuffer] = []

    def _retire_vbo(self, vbo: QOpenGLBuffer) -> None:
        if QOpenGLContext.currentContext() is not None or not isinstance(vbo, QOpenGLBuffer) or not vbo.isCreated():
            vbo.destroy()
        else:
            self._deferred_destroy.append(vbo)

    def drain_deferred_destroy(self) -> None:
        """Destroy any VBOs retired off-context once an OpenGL context is current."""

        if not self._deferred_destroy or QOpenGLContext.currentContext() is None:
            return
        for vbo in self._deferred_destroy:
            vbo.destroy()
        self._deferred_destroy.clear()

    def model_revision(self, slot: str, model_path: str) -> int:
        """Return the current monotonic revision integer for ``(slot, model_path)``."""

        return self._model_revisions.get((str(slot), model_path), 0)

    def sync_slot(self, slot: str, new_groups: Mapping[str, Sequence[object]]) -> dict[str, list[object]]:
        """Diff *new_groups* into *slot*, advance revisions ONLY for changed models, and return a copy."""

        slot_name = str(slot)
        self._tracked_slots.add(slot_name)
        out: dict[str, list[object]] = {}
        removed = [mp for (s, mp) in self._slot_lists if s == slot_name and not new_groups.get(mp)]
        for mp in removed:
            self._slot_lists.pop((slot_name, mp), None)
            self._slot_skin_buckets.pop((slot_name, mp), None)
            self._model_revisions.pop((slot_name, mp), None)
            for bkey in [k for k in self._slot_skin_pos_bounds if k[0] == slot_name and k[1] == mp]:
                self._slot_skin_pos_bounds.pop(bkey, None)
            for key in [k for k in self._entries if k[0] == slot_name and k[1] == mp]:
                self._retire_vbo(self._entries.pop(key)[2])
        for mp, vals in new_groups.items():
            cur = list(vals)
            if not cur:
                continue
            if self._slot_lists.get((slot_name, mp)) != cur:
                self._revision += 1
                self._model_revisions[(slot_name, mp)] = self._revision
                self._slot_lists[(slot_name, mp)] = cur
                by_skin: dict[int, list[object]] = {}
                for inst in cur:
                    by_skin.setdefault(int(inst.skin), []).append(inst)
                self._slot_skin_buckets[(slot_name, mp)] = by_skin
                for bkey in [k for k in self._slot_skin_pos_bounds if k[0] == slot_name and k[1] == mp]:
                    self._slot_skin_pos_bounds.pop(bkey, None)
                for skin_idx, skin_insts in by_skin.items():
                    self._slot_skin_pos_bounds[(slot_name, mp, skin_idx)] = self._compute_pos_bounds(skin_insts)
            out[mp] = cur
        return out

    @staticmethod
    def _compute_pos_bounds(
        instances: Sequence[object],
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
        xs = [float(inst.x) for inst in instances]
        ys = [float(inst.y) for inst in instances]
        zs = [float(inst.z) for inst in instances]
        max_scale = max(abs(float(inst.scale)) for inst in instances)
        return ((min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs)), max_scale)

    def get_skin_buckets(
        self,
        slot: str,
        model_path: str,
        instances: Sequence[object],
    ) -> dict[int, list[object]]:
        """Return cached per-skin instance buckets for tracked slots without rebuilding dicts per frame."""

        slot_name = str(slot)
        if slot_name in self._tracked_slots:
            cached = self._slot_skin_buckets.get((slot_name, model_path))
            if cached is not None:
                return cached
        by_skin: dict[int, list[object]] = {}
        for inst in instances:
            by_skin.setdefault(int(inst.skin), []).append(inst)
        return by_skin

    def get_skin_world_bounds(
        self,
        slot: str,
        model_path: str,
        skin_idx: int,
        model_bmin: tuple[float, float, float],
        model_bmax: tuple[float, float, float],
        instances: Sequence[object] | None = None,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
        """Compute conservative rotation-safe world AABB enclosing all instances for frustum culling."""

        pos_bounds = self._slot_skin_pos_bounds.get((str(slot), model_path, int(skin_idx)))
        if pos_bounds is None:
            if not instances:
                return None
            pos_bounds = self._compute_pos_bounds(instances)
        pmin, pmax, max_scale = pos_bounds
        # Conservative bounding sphere radius of model local AABB covers arbitrary pitch/yaw/roll rotations.
        rx = max(abs(float(model_bmin[0])), abs(float(model_bmax[0])))
        ry = max(abs(float(model_bmin[1])), abs(float(model_bmax[1])))
        rz = max(abs(float(model_bmin[2])), abs(float(model_bmax[2])))
        pad = float(np.sqrt(rx * rx + ry * ry + rz * rz)) * max(0.01, float(max_scale))
        return (
            (pmin[0] - pad, pmin[1] - pad, pmin[2] - pad),
            (pmax[0] + pad, pmax[1] + pad, pmax[2] + pad),
        )

    def get_or_upload(
        self,
        slot: str,
        model_path: str,
        skin_idx: int,
        instances: Sequence[object],
        *,
        revision: int | None = None,
    ) -> tuple[QOpenGLBuffer, int] | None:
        self.drain_deferred_destroy()
        n = len(instances)
        if n == 0:
            return None
        slot_name = str(slot)
        key = (slot_name, model_path, int(skin_idx))
        eff_rev = int(revision) if revision is not None else self._model_revisions.get((slot_name, model_path), 0)
        tracked = revision is not None or slot_name in self._tracked_slots
        cached = self._entries.get(key)
        snap = None if tracked else tuple(instances)
        if cached is not None and cached[0] == eff_rev and cached[3] == n and (tracked or cached[1] == snap):
            return cached[2], cached[3]

        buf = pack_prop_instance_buffer(instances)
        cap = buf.nbytes
        if cached is not None:
            vbo, prev_cap = cached[2], cached[4]
        else:
            if len(self._entries) >= self._max_entries:
                self._retire_vbo(self._entries.pop(next(iter(self._entries)))[2])
            vbo = QOpenGLBuffer(QOpenGLBuffer.Type.VertexBuffer)
            vbo.setUsagePattern(QOpenGLBuffer.UsagePattern.StaticDraw)
            if not vbo.create():
                return None
            prev_cap = 0
        vbo.bind()
        if prev_cap >= cap > 0:
            upload_buffer_zero_copy(vbo, buf, offset_bytes=0, reallocate=False)
            cap = prev_cap
        else:
            upload_buffer_zero_copy(vbo, buf, reallocate=True)
        vbo.release()
        self._entries[key] = (eff_rev, snap, vbo, n, cap)
        return vbo, n

    def invalidate_models(self, model_paths: Iterable[str], *, slot: str | None = None) -> None:
        """Destroy cached VBOs and bump revisions only for *model_paths*."""

        targets = set(model_paths)
        if not targets:
            return
        self._revision += 1
        slots = (str(slot),) if slot is not None else tuple(self._tracked_slots or {"props", "mprefabs"})
        for s in slots:
            for mp in targets:
                self._model_revisions[(s, mp)] = self._revision
                self._slot_lists.pop((s, mp), None)
                self._slot_skin_buckets.pop((s, mp), None)
                for bkey in [k for k in self._slot_skin_pos_bounds if k[0] == s and k[1] == mp]:
                    self._slot_skin_pos_bounds.pop(bkey, None)
        for key in [k for k in self._entries if k[1] in targets and (slot is None or k[0] == slot)]:
            self._retire_vbo(self._entries.pop(key)[2])

    def clear(self) -> None:
        self.drain_deferred_destroy()
        for entry in self._entries.values():
            self._retire_vbo(entry[2])
        self._entries.clear()
        self._slot_lists.clear()
        self._slot_skin_buckets.clear()
        self._slot_skin_pos_bounds.clear()
        self._model_revisions.clear()
        self._revision += 1


__all__ = [
    "GLPropInstanceCache",
    "PROP_INSTANCE_FLOATS",
    "PROP_INSTANCE_STRIDE",
    "pack_prop_instance_buffer",
]
