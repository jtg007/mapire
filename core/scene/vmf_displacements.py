"""Non-destructive VMF displacement sculpting, alpha painting & seam stitching (D-162 / Wave 3).

Pure Python + NumPy only — zero Qt, ``srctools``, or Source/Empires path imports.

Architecture:
- Each VMF displacement face is tracked by its immutable Hammer ``side_id`` and its
  contiguous ``size * size`` slice inside ``TriangleMeshData`` (``vertex_start``).
- Coincident edge/corner vertices across neighboring displacements (Power 2/3/4) are
  grouped once on load via a 0.5 HU spatial hash so every sculpt/flatten/smooth/alpha
  stroke stitches seams automatically with zero cracks or holes.
- Sparse per-side deltas serialize cleanly into the reserved
  ``VmfOverlayDocument.displacement_deltas`` slot for full Undo/Redo, sidecar
  persistence (``*.mapire.json``), and lossless VMF merge export.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

from ..layout import Point2D
from ..terrain.cliff_escarpment import _signed_polyline_coords
from ..terrain.grade_ramp import (
    RAMP_DECK_WIDTH_FRACTION,
    RAMP_END_FEATHER_FRACTION,
    RampMetrics,
    _quintic_fade,
    _symmetric_fbm_micro_relief,
    classify_ramp_slope,
)
from ..terrain.prefab_pocket import PrefabPocketSpec
from ..terrain.sculpt import _distance_to_polyline, sculpt_falloff_weights
from ..terrain_settings import SculptFalloff
from .interfaces import SurfaceQuery, TriangleMeshData


def normalize_sculpt_falloff(falloff: SculptFalloff | str | None) -> SculptFalloff:
    """Normalize a :class:`SculptFalloff` enum or string name (defaults to ``SOFT``)."""
    if isinstance(falloff, SculptFalloff):
        return falloff
    key = str(falloff or "soft").strip().lower()
    if key == "linear":
        return SculptFalloff.LINEAR
    if key == "sharp":
        return SculptFalloff.SHARP
    return SculptFalloff.SOFT


def measure_vmf_ramp_metrics(
    surface: SurfaceQuery,
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    *,
    start_z_hu: float | None = None,
    end_z_hu: float | None = None,
) -> RampMetrics:
    """Measure horizontal span, ΔZ, slope angle, and tank climbability class on a 3D VMF surface."""
    ax, ay = float(start_xy[0]), float(start_xy[1])
    bx, by = float(end_xy[0]), float(end_xy[1])
    if start_z_hu is None:
        h0 = surface.sample_ground(ax, ay)
        z0 = float(h0.z) if h0 is not None else 0.0
    else:
        z0 = float(start_z_hu)
    if end_z_hu is None:
        h1 = surface.sample_ground(bx, by)
        z1 = float(h1.z) if h1 is not None else z0
    else:
        z1 = float(end_z_hu)
    length = math.hypot(bx - ax, by - ay)
    dz = z1 - z0
    slope_deg = (0.0 if abs(dz) <= 1e-6 else 90.0) if length <= 1e-6 else math.degrees(math.atan2(abs(dz), length))
    return RampMetrics(
        start=Point2D(ax, ay),
        end=Point2D(bx, by),
        start_z_hu=z0,
        end_z_hu=z1,
        length_hu=length,
        delta_z_hu=dz,
        slope_degrees=slope_deg,
        grade_class=classify_ramp_slope(slope_deg),
    )


@dataclass(frozen=True)
class VmfDisplacementPatch:
    """Immutable mapping from one VMF displacement ``side_id`` into ``TriangleMeshData``."""

    side_id: int
    size: int  # 2**power + 1 (5, 9, or 17)
    power: int  # 2, 3, or 4
    vertex_start: int  # start index in TriangleMeshData.vertices (count = size * size)
    base_normal: tuple[float, float, float]
    material_name: str = ""
    lightmapscale: int = 16
    uaxis_vec: tuple[float, float, float] = (1.0, 0.0, 0.0)
    vaxis_vec: tuple[float, float, float] = (0.0, -1.0, 0.0)

    @property
    def vertex_count(self) -> int:
        return self.size * self.size


def _smoothstep(t: np.ndarray) -> np.ndarray:
    c = np.clip(t, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def _is_path_or_seabed_only_material(material_name: str) -> bool:
    """Return True for road/path/seabed blend materials whose alpha encodes flat roads/beaches rather than cliff rock."""
    low = material_name.lower()
    if "rock" in low or "cliff" in low:
        return False
    return any(tok in low for tok in ("dirt", "road", "track", "sand", "mud", "gravel", "beach"))


class VmfDisplacementEngine:
    """Fast pure-NumPy displacement sculpting, alpha painting & seam-stitching engine."""

    def __init__(
        self,
        base_mesh: TriangleMeshData,
        patches: tuple[VmfDisplacementPatch, ...],
    ) -> None:
        self._base_mesh = base_mesh
        self._patches = tuple(patches)
        self._patch_by_side_id: dict[int, int] = {p.side_id: i for i, p in enumerate(self._patches)}

        # Working copies of mutable channels (base_mesh arrays are NEVER mutated).
        self._base_verts = np.asarray(base_mesh.vertices, dtype=np.float32)
        self._base_normals = (
            np.asarray(base_mesh.vertex_normals, dtype=np.float32)
            if base_mesh.vertex_normals is not None
            else np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (self._base_verts.shape[0], 1))
        )
        self._base_alphas = (
            np.asarray(base_mesh.vertex_alphas, dtype=np.float32)
            if base_mesh.vertex_alphas is not None
            else np.zeros((self._base_verts.shape[0],), dtype=np.float32)
        )

        self._verts = self._base_verts.copy()
        self._normals = self._base_normals.copy()
        self._alphas = self._base_alphas.copy()
        self._committed_verts_z = self._base_verts[:, 2].copy()

        # Precompute flat displacement vertex lookup + 0.5 HU seam equivalence groups.
        n_total = int(self._base_verts.shape[0])
        self._vert_to_patch = np.full((n_total,), -1, dtype=np.int32)
        disp_indices_list: list[np.ndarray] = []
        for p_idx, p in enumerate(self._patches):
            end = p.vertex_start + p.vertex_count
            if end <= n_total and p.vertex_count > 0:
                idx_slice = np.arange(p.vertex_start, end, dtype=np.int32)
                self._vert_to_patch[idx_slice] = p_idx
                disp_indices_list.append(idx_slice)

        if disp_indices_list:
            self._disp_vidx = np.concatenate(disp_indices_list)
            self._disp_xy = np.ascontiguousarray(self._base_verts[self._disp_vidx, :2], dtype=np.float32)
        else:
            self._disp_vidx = np.zeros((0,), dtype=np.int32)
            self._disp_xy = np.zeros((0, 2), dtype=np.float32)

        # Build seam equivalence groups (0.5 HU quantization catches shared edges/corners cleanly)
        buckets: dict[tuple[int, int, int], list[int]] = {}
        if self._disp_vidx.size > 0:
            q = np.rint(self._base_verts[self._disp_vidx] * 2.0).astype(np.int64)
            for local_i in range(int(self._disp_vidx.size)):
                key = (int(q[local_i, 0]), int(q[local_i, 1]), int(q[local_i, 2]))
                buckets.setdefault(key, []).append(int(self._disp_vidx[local_i]))

        seam_groups: list[tuple[np.ndarray, bool]] = []
        self._vert_to_seam = np.full((n_total,), -1, dtype=np.int32)
        for members in buckets.values():
            if len(members) < 2:
                continue
            arr = np.asarray(members, dtype=np.int32)
            mats = {self._patches[int(self._vert_to_patch[v])].material_name for v in members}
            same_mat = len(mats) == 1
            gid = len(seam_groups)
            seam_groups.append((arr, same_mat))
            self._vert_to_seam[arr] = gid
        self._seam_groups = seam_groups
        self._dirty_side_ids: set[int] = set()
        self._dirty_all_sides: bool = True

    def consume_dirty_side_ids(self) -> frozenset[int] | None:
        """Return modified displacement ``side_id`` set since last GPU upload, or ``None`` for full refresh."""
        if self._dirty_all_sides:
            self._dirty_all_sides = False
            self._dirty_side_ids.clear()
            return None
        dirty = frozenset(self._dirty_side_ids)
        self._dirty_side_ids.clear()
        return dirty

    @property
    def patch_count(self) -> int:
        return len(self._patches)

    @property
    def seam_group_count(self) -> int:
        return len(self._seam_groups)

    @property
    def has_displacements(self) -> bool:
        return self._disp_vidx.size > 0

    def mark_committed(self) -> None:
        """Snapshot current vertex Z heights as committed baseline for auto-reground change detection."""
        self._committed_verts_z[:] = self._verts[:, 2]

    def pending_z_change_info(
        self,
        *,
        pad_hu: float = 64.0,
        tol_hu: float = 1e-3,
    ) -> tuple[tuple[float, float, float, float], frozenset[int]] | None:
        """Return ``(padded_xy_aabb, modified_side_ids)`` for pending Z changes, or ``None`` if Z is unchanged."""
        if self._disp_vidx.size == 0:
            return None
        dz = np.abs(self._verts[self._disp_vidx, 2] - self._committed_verts_z[self._disp_vidx])
        changed = dz >= float(tol_hu)
        if not np.any(changed):
            return None
        changed_vidx = self._disp_vidx[changed]
        xy = self._verts[changed_vidx, :2]
        pad = max(0.0, float(pad_hu))
        aabb = (
            float(xy[:, 0].min()) - pad,
            float(xy[:, 1].min()) - pad,
            float(xy[:, 0].max()) + pad,
            float(xy[:, 1].max()) + pad,
        )
        p_ids = np.unique(self._vert_to_patch[changed_vidx])
        side_ids = frozenset(int(self._patches[int(pi)].side_id) for pi in p_ids.tolist() if pi >= 0)
        return aabb, side_ids

    def sample_vertex_height(self, x: float, y: float) -> float | None:
        """Fast IDW height sample over live displacement vertices near ``(x, y)``."""
        if self._disp_vidx.size == 0:
            return None
        dx = self._disp_xy[:, 0] - float(x)
        dy = self._disp_xy[:, 1] - float(y)
        d2 = dx * dx + dy * dy
        k = min(4, int(d2.size))
        if k <= 0:
            return None
        if k < int(d2.size):
            near = np.argpartition(d2, k - 1)[:k]
        else:
            near = np.arange(k, dtype=np.int64)
        near_d2 = d2[near]
        best = int(near[int(np.argmin(near_d2))])
        if float(near_d2.min()) <= 1.0:
            return float(self._verts[int(self._disp_vidx[best]), 2])
        weights = 1.0 / np.maximum(np.sqrt(near_d2.astype(np.float64)), 1e-3)
        zs = self._verts[self._disp_vidx[near], 2].astype(np.float64)
        return float(np.sum(weights * zs) / np.sum(weights))

    def clear_alpha_deltas(self) -> bool:
        """Reset all displacement blend alphas to base VMF values while keeping sculpted Z intact."""
        if self._disp_vidx.size == 0:
            return False
        diff = np.abs(self._alphas[self._disp_vidx] - self._base_alphas[self._disp_vidx])
        if not np.any(diff >= 1e-4):
            return False
        self._alphas[:] = self._base_alphas
        self._dirty_all_sides = True
        return True

    def current_mesh(self) -> TriangleMeshData:
        """Return an immutable ``TriangleMeshData`` view reflecting all active displacement deltas."""
        return TriangleMeshData(
            vertices=self._verts.copy(),
            indices=self._base_mesh.indices,
            surface_kinds=self._base_mesh.surface_kinds,
            source_ids=self._base_mesh.source_ids,
            face_colors=self._base_mesh.face_colors,
            vertex_normals=self._normals.copy(),
            vertex_uvs=self._base_mesh.vertex_uvs,
            vertex_alphas=self._alphas.copy(),
            material_ids=self._base_mesh.material_ids,
            material_names=self._base_mesh.material_names,
        )

    def current_channels_readonly(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Direct zero-copy ``(vertices, normals, alphas)`` for < 5 ms live GPU VBO streaming."""
        return self._verts, self._normals, self._alphas

    def _recompute_patch_normals(self, patch_indices: set[int]) -> None:
        for p_idx in patch_indices:
            p = self._patches[p_idx]
            s = p.size
            st = p.vertex_start
            g3 = self._verts[st : st + s * s].reshape(s, s, 3).astype(np.float64)
            du = np.empty_like(g3)
            dv = np.empty_like(g3)
            du[:, 1:-1, :] = g3[:, 2:, :] - g3[:, :-2, :]
            du[:, 0, :] = g3[:, 1, :] - g3[:, 0, :]
            du[:, -1, :] = g3[:, -1, :] - g3[:, -2, :]
            dv[1:-1, :, :] = g3[2:, :, :] - g3[:-2, :, :]
            dv[0, :, :] = g3[1, :, :] - g3[0, :, :]
            dv[-1, :, :] = g3[-1, :, :] - g3[-2, :, :]
            n = np.cross(dv, du).reshape(s * s, 3)
            nl = np.linalg.norm(n, axis=1, keepdims=True)
            n_out = np.asarray(p.base_normal, dtype=np.float64)
            n = np.where(nl > 1e-6, n / np.maximum(nl, 1e-6), n_out[None, :])
            if float(np.mean(n @ n_out)) < 0.0:
                n = -n
            self._normals[st : st + s * s] = n.astype(np.float32)

    def _stitch_seams(self, touched_vidx: np.ndarray, *, stitch_z: bool, stitch_alpha: bool) -> set[int]:
        """Synchronize coincident seam vertices across neighboring displacement patches."""
        touched_patches: set[int] = set()
        if touched_vidx.size == 0:
            return touched_patches
        for p_idx in np.unique(self._vert_to_patch[touched_vidx]).tolist():
            if p_idx >= 0:
                touched_patches.add(int(p_idx))

        seam_ids = np.unique(self._vert_to_seam[touched_vidx])
        for gid in seam_ids.tolist():
            if gid < 0:
                continue
            members, same_mat = self._seam_groups[gid]
            if stitch_z:
                mean_z = float(np.mean(self._verts[members, 2]))
                self._verts[members, 2] = mean_z
            if stitch_alpha and same_mat:
                mean_a = float(np.clip(np.mean(self._alphas[members]), 0.0, 1.0))
                self._alphas[members] = mean_a
            for p_idx in self._vert_to_patch[members].tolist():
                if p_idx >= 0:
                    touched_patches.add(int(p_idx))
        for p_idx in touched_patches:
            self._dirty_side_ids.add(int(self._patches[p_idx].side_id))
        return touched_patches

    def apply_brush(
        self,
        mode: str,
        x: float,
        y: float,
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
        falloff: SculptFalloff | str = SculptFalloff.SOFT,
    ) -> bool:
        """Apply one brush dab in-place onto all displacement vertices within ``radius_hu``.

        Supported modes: ``raise``, ``lower``, ``smooth``, ``flatten``, ``plateau``,
        ``build_plot``, ``roughen``, ``alpha_raise``, ``alpha_lower``, ``alpha_reset``.
        Returns True if any displacement vertex changed.
        """
        if self._disp_vidx.size == 0 or radius_hu <= 1.0:
            return False
        m = mode.strip().lower()
        fo_kind = normalize_sculpt_falloff(falloff)
        eff_radius = float(radius_hu) * (1.45 if m == "build_plot" else 1.0)
        dx = self._disp_xy[:, 0] - float(x)
        dy = self._disp_xy[:, 1] - float(y)
        dist2 = dx * dx + dy * dy
        mask = dist2 <= (eff_radius * eff_radius)
        if not np.any(mask):
            return False

        vidx = self._disp_vidx[mask]
        dist = np.sqrt(dist2[mask]).astype(np.float64)
        norm = np.clip(dist / max(eff_radius, 1e-3), 0.0, 1.0)
        falloff_w = sculpt_falloff_weights(norm, fo_kind)

        stitch_z = False
        stitch_alpha = False

        if m == "raise":
            delta = float(strength) * falloff_w
            self._verts[vidx, 2] += delta.astype(np.float32)
            stitch_z = True
        elif m == "lower":
            delta = float(strength) * falloff_w
            self._verts[vidx, 2] -= delta.astype(np.float32)
            stitch_z = True
        elif m == "flatten":
            tz = float(target_z) if target_z is not None else float(np.median(self._verts[vidx, 2]))
            blend = np.clip((float(strength) / 100.0) * falloff_w, 0.0, 1.0)
            cur = self._verts[vidx, 2]
            self._verts[vidx, 2] = (cur + (tz - cur) * blend).astype(np.float32)
            stitch_z = True
        elif m == "plateau":
            if fo_kind is SculptFalloff.SHARP:
                inner_frac = 0.84
            elif fo_kind is SculptFalloff.LINEAR:
                inner_frac = 0.72
            else:
                inner_frac = 0.62
            inner = float(radius_hu) * inner_frac
            ramp_t = np.clip(1.0 - (dist - inner) / max(float(radius_hu) - inner, 1.0), 0.0, 1.0)
            outer_curve = ramp_t if fo_kind is SculptFalloff.LINEAR else _quintic_fade(ramp_t)
            plat_falloff = np.where(dist <= inner, 1.0, outer_curve)
            tz = (
                float(target_z)
                if target_z is not None
                else float(np.median(self._verts[vidx, 2]) + max(16.0, float(strength)))
            )
            blend = np.clip(0.85 * plat_falloff, 0.0, 1.0)
            cur = self._verts[vidx, 2]
            self._verts[vidx, 2] = (cur + (tz - cur) * blend).astype(np.float32)
            stitch_z = True
        elif m == "build_plot":
            inner = float(radius_hu)
            pad_falloff = np.where(
                dist <= inner,
                1.0,
                _smoothstep(1.0 - (dist - inner) / max(eff_radius - inner, 1.0)),
            )
            tz = float(target_z) if target_z is not None else float(np.median(self._verts[vidx, 2]))
            cur = self._verts[vidx, 2]
            self._verts[vidx, 2] = (cur + (tz - cur) * pad_falloff).astype(np.float32)
            stitch_z = True
        elif m == "roughen":
            xs = self._disp_xy[mask, 0].astype(np.float64)
            ys = self._disp_xy[mask, 1].astype(np.float64)
            seed_bias = int(round(float(target_z))) if target_z is not None else 0
            relief = _symmetric_fbm_micro_relief(xs, ys, seed_bias=seed_bias)
            delta = falloff_w * relief * float(strength)
            self._verts[vidx, 2] += delta.astype(np.float32)
            stitch_z = True
        elif m == "smooth":
            # Blend each touched vertex toward the mean of its grid 4-neighbors
            alpha_w = np.clip((float(strength) / 100.0) * 0.65 * falloff_w, 0.0, 0.85)
            new_z = self._verts[vidx, 2].copy()
            for k_i, v_i in enumerate(vidx.tolist()):
                p_idx = int(self._vert_to_patch[v_i])
                if p_idx < 0:
                    continue
                p = self._patches[p_idx]
                s = p.size
                local = v_i - p.vertex_start
                r_i, c_i = divmod(local, s)
                acc = float(self._verts[v_i, 2])
                cnt = 1
                if r_i > 0:
                    acc += float(self._verts[v_i - s, 2])
                    cnt += 1
                if r_i < s - 1:
                    acc += float(self._verts[v_i + s, 2])
                    cnt += 1
                if c_i > 0:
                    acc += float(self._verts[v_i - 1, 2])
                    cnt += 1
                if c_i < s - 1:
                    acc += float(self._verts[v_i + 1, 2])
                    cnt += 1
                avg = acc / cnt
                w = float(alpha_w[k_i])
                new_z[k_i] = float(self._verts[v_i, 2]) * (1.0 - w) + avg * w
            self._verts[vidx, 2] = new_z
            stitch_z = True
        elif m == "alpha_raise":
            step = np.clip(float(strength) / 160.0, 0.04, 0.65) * falloff_w
            self._alphas[vidx] = np.clip(self._alphas[vidx] + step, 0.0, 1.0).astype(np.float32)
            stitch_alpha = True
        elif m == "alpha_lower":
            step = np.clip(float(strength) / 160.0, 0.04, 0.65) * falloff_w
            self._alphas[vidx] = np.clip(self._alphas[vidx] - step, 0.0, 1.0).astype(np.float32)
            stitch_alpha = True
        elif m == "alpha_reset":
            blend = np.clip((float(strength) / 100.0) * falloff_w, 0.0, 1.0)
            cur_a = self._alphas[vidx]
            base_a = self._base_alphas[vidx]
            self._alphas[vidx] = np.clip(cur_a + (base_a - cur_a) * blend, 0.0, 1.0).astype(np.float32)
            stitch_alpha = True
        else:
            return False

        touched_patches = self._stitch_seams(vidx, stitch_z=stitch_z, stitch_alpha=stitch_alpha)
        if stitch_z and touched_patches:
            self._recompute_patch_normals(touched_patches)
        return True

    def _apply_ramp_stroke(
        self,
        points: Sequence[tuple[float, float]],
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
        start_z: float | None = None,
        falloff: SculptFalloff = SculptFalloff.SOFT,
    ) -> bool:
        """Grade a laterally level, tank-drivable ramp along ``points`` with seam stitching."""
        if len(points) < 2 or self._disp_vidx.size == 0 or radius_hu <= 1.0 or strength <= 0.0:
            return False
        cum = [0.0]
        for a, b in zip(points, points[1:]):
            cum.append(cum[-1] + math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1])))
        total_len = cum[-1]
        if total_len <= 1e-3:
            return False

        z_start = float(start_z) if start_z is not None else (self.sample_vertex_height(points[0][0], points[0][1]) or 0.0)
        z_end = float(target_z) if target_z is not None else (self.sample_vertex_height(points[-1][0], points[-1][1]) or z_start)

        outer_half = float(radius_hu)
        deck_frac = 0.72 if falloff is SculptFalloff.SHARP else RAMP_DECK_WIDTH_FRACTION
        deck_half = max(32.0, outer_half * deck_frac)
        bank_span = max(outer_half - deck_half, 1e-6)
        end_fade = min(outer_half * RAMP_END_FEATHER_FRACTION, max(64.0, total_len * 0.25))
        margin = outer_half + end_fade

        xs_pts = [float(p[0]) for p in points]
        ys_pts = [float(p[1]) for p in points]
        mask = (
            (self._disp_xy[:, 0] >= min(xs_pts) - margin)
            & (self._disp_xy[:, 0] <= max(xs_pts) + margin)
            & (self._disp_xy[:, 1] >= min(ys_pts) - margin)
            & (self._disp_xy[:, 1] <= max(ys_pts) + margin)
        )
        if not np.any(mask):
            return False

        vidx = self._disp_vidx[mask]
        xx = self._disp_xy[mask, 0].astype(np.float64)
        yy = self._disp_xy[mask, 1].astype(np.float64)

        if len(points) == 2:
            ax, ay = float(points[0][0]), float(points[0][1])
            bx, by = float(points[1][0]), float(points[1][1])
            ux, uy = (bx - ax) / total_len, (by - ay) / total_len
            rx, ry = xx - ax, yy - ay
            s_along = rx * ux + ry * uy
            d_lat = np.abs(-rx * uy + ry * ux)
        else:
            best_d2 = np.full(xx.shape, np.inf, dtype=np.float64)
            s_along = np.zeros(xx.shape, dtype=np.float64)
            d_lat = np.full(xx.shape, np.inf, dtype=np.float64)
            seg_count = len(points) - 1
            for seg_i in range(seg_count):
                ax, ay = float(points[seg_i][0]), float(points[seg_i][1])
                bx, by = float(points[seg_i + 1][0]), float(points[seg_i + 1][1])
                seg_len = cum[seg_i + 1] - cum[seg_i]
                if seg_len <= 1e-6:
                    continue
                ux, uy = (bx - ax) / seg_len, (by - ay) / seg_len
                rx, ry = xx - ax, yy - ay
                proj = rx * ux + ry * uy
                clamped = np.clip(proj, 0.0, seg_len)
                px, py = ax + clamped * ux, ay + clamped * uy
                d2 = (xx - px) ** 2 + (yy - py) ** 2
                closer = d2 < best_d2
                if np.any(closer):
                    best_d2 = np.where(closer, d2, best_d2)
                    lat = np.abs(-rx * uy + ry * ux)
                    if seg_i == 0:
                        s_cand = np.where(proj < 0.0, proj, cum[0] + clamped)
                    elif seg_i == seg_count - 1:
                        s_cand = np.where(proj > seg_len, cum[-2] + proj, cum[seg_i] + clamped)
                    else:
                        s_cand = cum[seg_i] + clamped
                    s_along = np.where(closer, s_cand, s_along)
                    d_lat = np.where(closer, lat, d_lat)

        bank_u = np.clip((d_lat - deck_half) / bank_span, 0.0, 1.0)
        bank_fade = bank_u if falloff is SculptFalloff.LINEAR else _quintic_fade(bank_u)
        bank_weight = np.where(d_lat <= deck_half, 1.0, 1.0 - bank_fade)

        d_beyond = np.where(s_along < 0.0, -s_along, np.where(s_along > total_len, s_along - total_len, 0.0))
        long_u = np.clip(d_beyond / max(end_fade, 1e-6), 0.0, 1.0)
        long_weight = np.where(d_beyond <= 0.0, 1.0, 1.0 - _quintic_fade(long_u))

        raw_s = float(strength)
        blend_strength = min(1.0, raw_s / 100.0) if raw_s > 1.0 else min(1.0, raw_s)
        weight = np.clip(bank_weight * long_weight * blend_strength, 0.0, 1.0)
        active = weight > 1e-6
        if not np.any(active):
            return False

        v_act = vidx[active]
        w_act = weight[active]
        t_elev = np.clip(s_along[active] / total_len, 0.0, 1.0)
        z_goal = z_start + (z_end - z_start) * t_elev
        cur_z = self._verts[v_act, 2].astype(np.float64)
        self._verts[v_act, 2] = (cur_z * (1.0 - w_act) + z_goal * w_act).astype(np.float32)

        touched = self._stitch_seams(v_act, stitch_z=True, stitch_alpha=False)
        if touched:
            self._recompute_patch_normals(touched)
        return True

    def _apply_cliff_stroke(
        self,
        points: Sequence[tuple[float, float]],
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
        falloff: SculptFalloff = SculptFalloff.SOFT,
    ) -> bool:
        """Carve a directed cliff escarpment (left side raised, right side floor) with seam stitching."""
        if len(points) < 2 or self._disp_vidx.size == 0 or radius_hu <= 1.0:
            return False
        radius = float(radius_hu)
        xs_pts = [float(p[0]) for p in points]
        ys_pts = [float(p[1]) for p in points]
        mask = (
            (self._disp_xy[:, 0] >= min(xs_pts) - radius)
            & (self._disp_xy[:, 0] <= max(xs_pts) + radius)
            & (self._disp_xy[:, 1] >= min(ys_pts) - radius)
            & (self._disp_xy[:, 1] <= max(ys_pts) + radius)
        )
        if not np.any(mask):
            return False

        vidx = self._disp_vidx[mask]
        xx = self._disp_xy[mask, 0].astype(np.float64)
        yy = self._disp_xy[mask, 1].astype(np.float64)
        pts_2d = tuple(Point2D(float(p[0]), float(p[1])) for p in points)
        signed_dist, abs_dist, end_taper = _signed_polyline_coords(xx, yy, pts_2d)
        in_band = abs_dist < radius
        if not np.any(in_band):
            return False

        face_frac = 0.09 if falloff is SculptFalloff.SHARP else (0.18 if falloff is SculptFalloff.LINEAR else 0.14)
        face_half = max(32.0, radius * face_frac)
        face_u = np.clip((signed_dist + face_half) / (2.0 * face_half), 0.0, 1.0)
        step_profile = _quintic_fade(face_u)

        outer_norm = np.clip(abs_dist / radius, 0.0, 1.0)
        shelf_env = sculpt_falloff_weights(outer_norm, falloff)
        weight = np.where(in_band, step_profile * shelf_env * end_taper, 0.0)
        active = weight > 1e-6
        if not np.any(active):
            return False

        v_act = vidx[active]
        w_act = weight[active]
        cur_z = self._verts[v_act, 2].astype(np.float64)
        if target_z is not None:
            tz = float(target_z)
            self._verts[v_act, 2] = (cur_z * (1.0 - w_act) + np.maximum(cur_z, tz) * w_act).astype(np.float32)
        else:
            self._verts[v_act, 2] = (cur_z + w_act * float(strength)).astype(np.float32)

        touched = self._stitch_seams(v_act, stitch_z=True, stitch_alpha=False)
        if touched:
            self._recompute_patch_normals(touched)
        return True

    def _apply_roughen_polyline(
        self,
        points: Sequence[tuple[float, float]],
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
        falloff: SculptFalloff = SculptFalloff.SOFT,
    ) -> bool:
        """Apply deterministic multi-octave fBm micro-relief once over the full polyline."""
        if not points or self._disp_vidx.size == 0 or radius_hu <= 1.0 or strength <= 0.0:
            return False
        radius = float(radius_hu)
        xs_pts = [float(p[0]) for p in points]
        ys_pts = [float(p[1]) for p in points]
        mask = (
            (self._disp_xy[:, 0] >= min(xs_pts) - radius)
            & (self._disp_xy[:, 0] <= max(xs_pts) + radius)
            & (self._disp_xy[:, 1] >= min(ys_pts) - radius)
            & (self._disp_xy[:, 1] <= max(ys_pts) + radius)
        )
        if not np.any(mask):
            return False

        vidx = self._disp_vidx[mask]
        xx = self._disp_xy[mask, 0].astype(np.float64)
        yy = self._disp_xy[mask, 1].astype(np.float64)
        pts_2d = tuple(Point2D(float(p[0]), float(p[1])) for p in points)
        dist = _distance_to_polyline(xx, yy, pts_2d)
        falloff_w = sculpt_falloff_weights(np.clip(dist / radius, 0.0, 1.0), falloff)
        active = falloff_w > 1e-6
        if not np.any(active):
            return False

        v_act = vidx[active]
        seed_bias = int(round(float(target_z))) if target_z is not None else 0
        relief = _symmetric_fbm_micro_relief(xx[active], yy[active], seed_bias=seed_bias)
        delta = falloff_w[active] * relief * float(strength)
        self._verts[v_act, 2] += delta.astype(np.float32)

        touched = self._stitch_seams(v_act, stitch_z=True, stitch_alpha=False)
        if touched:
            self._recompute_patch_normals(touched)
        return True

    def apply_auto_slope_alpha(
        self,
        *,
        slope_start_deg: float = 22.0,
        slope_full_deg: float = 42.0,
        min_z_hu: float | None = None,
        max_z_hu: float | None = None,
        invert: bool = False,
    ) -> int:
        """Compute displacement blend alpha from surface slope (and optional Z range).

        Smoothsteps alpha from 0.0 at ``slope_start_deg`` to 1.0 at ``slope_full_deg``
        (inverted when ``invert=True``), stitches matching-material seams, and returns
        the number of updated displacement vertices.
        """
        if self._disp_vidx.size == 0:
            return 0
        lo = float(min(slope_start_deg, slope_full_deg))
        hi = float(max(slope_start_deg, slope_full_deg))
        span = max(hi - lo, 1e-3)

        target_vidx = self._disp_vidx
        eligible_patch_ids = {
            i for i, p in enumerate(self._patches) if not _is_path_or_seabed_only_material(p.material_name)
        }
        if eligible_patch_ids and len(eligible_patch_ids) < len(self._patches):
            p_ids = self._vert_to_patch[target_vidx]
            keep = np.isin(p_ids, list(eligible_patch_ids))
            if np.any(keep):
                target_vidx = target_vidx[keep]
        if min_z_hu is not None or max_z_hu is not None:
            zs = self._verts[target_vidx, 2]
            mask = np.ones(zs.shape, dtype=bool)
            if min_z_hu is not None:
                mask &= zs >= float(min_z_hu)
            if max_z_hu is not None:
                mask &= zs <= float(max_z_hu)
            if not np.any(mask):
                return 0
            target_vidx = target_vidx[mask]

        nz = np.clip(np.abs(self._normals[target_vidx, 2].astype(np.float64)), 0.0, 1.0)
        slope_deg = np.degrees(np.arccos(nz))
        t = np.clip((slope_deg - lo) / span, 0.0, 1.0)
        alpha = _smoothstep(t)
        if invert:
            alpha = 1.0 - alpha
        self._alphas[target_vidx] = np.clip(alpha, 0.0, 1.0).astype(np.float32)
        self._stitch_seams(target_vidx, stitch_z=False, stitch_alpha=True)
        return int(target_vidx.size)

    def apply_cliff_pocket(self, spec: PrefabPocketSpec) -> int:
        """Carve a flat ``Z = floor_z_hu`` pad + smooth U-shaped cliff pocket into VMF displacements."""
        if self._disp_vidx.size == 0:
            return 0
        hl = max(24.0, float(spec.half_length_hu))
        hw = max(24.0, float(spec.half_width_hu))
        skirt = max(96.0, float(spec.skirt_hu))
        front_run = max(skirt, float(spec.front_apron_hu))
        back_run = max(96.0, min(skirt, float(spec.back_wall_run_hu)))
        strength = float(np.clip(spec.strength, 0.0, 1.0))
        if strength <= 0.0:
            return 0

        rad = math.radians(float(spec.yaw_degrees) % 360.0)
        c, s = math.cos(rad), math.sin(rad)
        max_reach = math.hypot(hl + max(front_run, back_run), hw + skirt) + 64.0
        dx_all = self._disp_xy[:, 0].astype(np.float64) - float(spec.center_x)
        dy_all = self._disp_xy[:, 1].astype(np.float64) - float(spec.center_y)
        near = (np.abs(dx_all) <= max_reach) & (np.abs(dy_all) <= max_reach)
        if not np.any(near):
            return 0

        vidx = self._disp_vidx[near]
        dx = dx_all[near]
        dy = dy_all[near]
        lx = dx * c + dy * s
        ly = -dx * s + dy * c

        ex_front = np.maximum(0.0, lx - hl)
        ex_back = np.maximum(0.0, -lx - hl)
        ex_side = np.maximum(0.0, np.abs(ly) - hw)

        cur_z = self._verts[vidx, 2].astype(np.float64)
        floor_z = float(spec.floor_z_hu)
        above_floor = cur_z > floor_z
        eff_back_run = np.where(above_floor, back_run, skirt)
        eff_side_run = np.where(above_floor, back_run * 1.15, skirt)

        norm_dist = np.hypot(np.maximum(ex_front / front_run, ex_back / eff_back_run), ex_side / eff_side_run)
        w = (1.0 - _quintic_fade(np.clip(norm_dist, 0.0, 1.0))) * strength

        in_front_cone = (lx > hl * 0.35) & (ex_front < front_run)
        if np.any(in_front_cone):
            mouth_flare_hw = hw + 0.35 * np.clip(ex_front, 0.0, front_run)
            mouth_ex_y = np.maximum(0.0, np.abs(ly) - mouth_flare_hw)
            mouth_norm = np.hypot(ex_front / front_run, mouth_ex_y / max(skirt, 128.0))
            mouth_w = (1.0 - _quintic_fade(np.clip(mouth_norm, 0.0, 1.0))) * strength * 0.92
            w = np.where(in_front_cone & above_floor, np.maximum(w, mouth_w), w)

        active = w > 1e-6
        if not np.any(active):
            return 0

        v_act = vidx[active]
        w_act = w[active]
        z_old = cur_z[active]
        z_new = z_old * (1.0 - w_act) + floor_z * w_act
        if strength >= 0.999:
            z_new = np.where(norm_dist[active] <= 1e-9, floor_z, z_new)
        self._verts[v_act, 2] = z_new.astype(np.float32)

        touched = self._stitch_seams(v_act, stitch_z=True, stitch_alpha=False)
        if touched:
            self._recompute_patch_normals(touched)
        return int(v_act.size)

    def apply_stroke_points(
        self,
        mode: str,
        points: tuple[tuple[float, float], ...],
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
        falloff: SculptFalloff | str = SculptFalloff.SOFT,
    ) -> bool:
        """Apply a brush stroke along ``points`` (dense dabs or polyline ramp/cliff/roughen)."""
        if not points or self._disp_vidx.size == 0:
            return False
        m = mode.strip().lower()
        fo_kind = normalize_sculpt_falloff(falloff)
        if m == "ramp":
            return self._apply_ramp_stroke(
                points, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=fo_kind
            )
        if m == "cliff":
            return self._apply_cliff_stroke(
                points, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=fo_kind
            )
        if m == "roughen":
            return self._apply_roughen_polyline(
                points, radius_hu=radius_hu, strength=strength, target_z=target_z, falloff=fo_kind
            )

        step = max(32.0, float(radius_hu) * 0.35)
        dabs: list[tuple[float, float]] = [points[0]]
        for a, b in zip(points, points[1:]):
            dist = math.hypot(b[0] - a[0], b[1] - a[1])
            n_seg = max(1, int(math.ceil(dist / step)))
            for s in range(1, n_seg + 1):
                frac = s / n_seg
                dabs.append((a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac))

        # Scale per-dab strength so a continuous drag feels consistent with procedural sculpting
        per_dab_strength = (
            float(strength) * 0.32 if m in ("raise", "lower", "alpha_raise", "alpha_lower") else float(strength)
        )
        changed = False
        for px, py in dabs:
            if self.apply_brush(
                m,
                px,
                py,
                radius_hu=radius_hu,
                strength=per_dab_strength,
                target_z=target_z,
                falloff=fo_kind,
            ):
                changed = True
        return changed

    def to_overlay_deltas(self) -> tuple[dict[str, Any], ...]:
        """Serialize sparse non-zero displacement Z and alpha deltas sorted by ``side_id``."""
        out: list[dict[str, Any]] = []
        for p in sorted(self._patches, key=lambda item: item.side_id):
            st = p.vertex_start
            en = st + p.vertex_count
            dz_arr = self._verts[st:en, 2] - self._base_verts[st:en, 2]
            da_arr = self._alphas[st:en] - self._base_alphas[st:en]

            dz_map: dict[str, float] = {}
            da_map: dict[str, float] = {}
            nz_z = np.nonzero(np.abs(dz_arr) >= 1e-3)[0]
            for idx in nz_z.tolist():
                dz_map[str(idx)] = round(float(dz_arr[idx]), 3)
            nz_a = np.nonzero(np.abs(da_arr) >= 1e-4)[0]
            for idx in nz_a.tolist():
                da_map[str(idx)] = round(float(da_arr[idx]), 4)

            if dz_map or da_map:
                entry: dict[str, Any] = {"side_id": int(p.side_id)}
                if dz_map:
                    entry["dz"] = dz_map
                if da_map:
                    entry["d_alpha"] = da_map
                out.append(entry)
        return tuple(out)

    def load_overlay_deltas(self, deltas: tuple[dict[str, Any], ...]) -> set[int]:
        """Reset to immutable base displacement mesh and replay sparse ``displacement_deltas``."""
        self._verts[:] = self._base_verts
        self._normals[:] = self._base_normals
        self._alphas[:] = self._base_alphas
        touched_patches: set[int] = set()

        for entry in deltas:
            if not isinstance(entry, dict) or "side_id" not in entry:
                continue
            try:
                sid = int(entry["side_id"])
            except (TypeError, ValueError):
                continue
            p_idx = self._patch_by_side_id.get(sid)
            if p_idx is None:
                continue
            p = self._patches[p_idx]
            st = p.vertex_start
            vcnt = p.vertex_count

            raw_dz = entry.get("dz")
            if isinstance(raw_dz, dict):
                for k_str, val in raw_dz.items():
                    try:
                        li = int(k_str)
                        dv = float(val)
                    except (TypeError, ValueError):
                        continue
                    if 0 <= li < vcnt and math.isfinite(dv):
                        self._verts[st + li, 2] = self._base_verts[st + li, 2] + dv
                        touched_patches.add(p_idx)

            raw_da = entry.get("d_alpha")
            if isinstance(raw_da, dict):
                for k_str, val in raw_da.items():
                    try:
                        li = int(k_str)
                        da = float(val)
                    except (TypeError, ValueError):
                        continue
                    if 0 <= li < vcnt and math.isfinite(da):
                        self._alphas[st + li] = float(
                            np.clip(self._base_alphas[st + li] + da, 0.0, 1.0)
                        )

        if touched_patches:
            self._recompute_patch_normals(touched_patches)
        self._committed_verts_z[:] = self._verts[:, 2]
        self._dirty_all_sides = True
        return touched_patches


__all__ = [
    "VmfDisplacementEngine",
    "VmfDisplacementPatch",
    "measure_vmf_ramp_metrics",
    "normalize_sculpt_falloff",
]
