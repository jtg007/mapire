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
from typing import Any

import numpy as np

from .interfaces import TriangleMeshData


@dataclass(frozen=True)
class VmfDisplacementPatch:
    """Immutable mapping from one VMF displacement ``side_id`` into ``TriangleMeshData``."""

    side_id: int
    size: int  # 2**power + 1 (5, 9, or 17)
    power: int  # 2, 3, or 4
    vertex_start: int  # start index in TriangleMeshData.vertices (count = size * size)
    base_normal: tuple[float, float, float]
    material_name: str = ""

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

    @property
    def patch_count(self) -> int:
        return len(self._patches)

    @property
    def seam_group_count(self) -> int:
        return len(self._seam_groups)

    @property
    def has_displacements(self) -> bool:
        return self._disp_vidx.size > 0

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
    ) -> bool:
        """Apply one brush dab in-place onto all displacement vertices within ``radius_hu``.

        Supported modes: ``raise``, ``lower``, ``smooth``, ``flatten``, ``plateau``,
        ``build_plot``, ``alpha_raise``, ``alpha_lower``.
        Returns True if any displacement vertex changed.
        """
        if self._disp_vidx.size == 0 or radius_hu <= 1.0:
            return False
        m = mode.strip().lower()
        eff_radius = float(radius_hu) * (1.45 if m == "build_plot" else 1.0)
        dx = self._disp_xy[:, 0] - float(x)
        dy = self._disp_xy[:, 1] - float(y)
        dist2 = dx * dx + dy * dy
        mask = dist2 <= (eff_radius * eff_radius)
        if not np.any(mask):
            return False

        vidx = self._disp_vidx[mask]
        dist = np.sqrt(dist2[mask])
        t = 1.0 - dist / max(eff_radius, 1e-3)
        falloff = _smoothstep(t)

        stitch_z = False
        stitch_alpha = False

        if m == "raise":
            delta = float(strength) * falloff
            self._verts[vidx, 2] += delta.astype(np.float32)
            stitch_z = True
        elif m == "lower":
            delta = float(strength) * falloff
            self._verts[vidx, 2] -= delta.astype(np.float32)
            stitch_z = True
        elif m == "flatten":
            tz = float(target_z) if target_z is not None else float(np.median(self._verts[vidx, 2]))
            blend = np.clip((float(strength) / 100.0) * falloff, 0.0, 1.0)
            cur = self._verts[vidx, 2]
            self._verts[vidx, 2] = (cur + (tz - cur) * blend).astype(np.float32)
            stitch_z = True
        elif m == "plateau":
            inner = float(radius_hu) * 0.62
            plat_falloff = np.where(
                dist <= inner,
                1.0,
                _smoothstep(1.0 - (dist - inner) / max(float(radius_hu) - inner, 1.0)),
            )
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
        elif m == "smooth":
            # Blend each touched vertex toward the mean of its grid 4-neighbors
            alpha_w = np.clip((float(strength) / 100.0) * 0.65 * falloff, 0.0, 0.85)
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
            step = np.clip(float(strength) / 160.0, 0.04, 0.65) * falloff
            self._alphas[vidx] = np.clip(self._alphas[vidx] + step, 0.0, 1.0).astype(np.float32)
            stitch_alpha = True
        elif m == "alpha_lower":
            step = np.clip(float(strength) / 160.0, 0.04, 0.65) * falloff
            self._alphas[vidx] = np.clip(self._alphas[vidx] - step, 0.0, 1.0).astype(np.float32)
            stitch_alpha = True
        else:
            return False

        touched_patches = self._stitch_seams(vidx, stitch_z=stitch_z, stitch_alpha=stitch_alpha)
        if stitch_z and touched_patches:
            self._recompute_patch_normals(touched_patches)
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

    def apply_stroke_points(
        self,
        mode: str,
        points: tuple[tuple[float, float], ...],
        *,
        radius_hu: float,
        strength: float,
        target_z: float | None = None,
    ) -> bool:
        """Apply a sequence of brush dabs along ``points`` (dense-spaced by radius * 0.35)."""
        if not points or self._disp_vidx.size == 0:
            return False
        step = max(32.0, float(radius_hu) * 0.35)
        dabs: list[tuple[float, float]] = [points[0]]
        for a, b in zip(points, points[1:]):
            dist = math.hypot(b[0] - a[0], b[1] - a[1])
            n_seg = max(1, int(math.ceil(dist / step)))
            for s in range(1, n_seg + 1):
                frac = s / n_seg
                dabs.append((a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac))

        # Scale per-dab strength so a continuous drag feels consistent with procedural sculpting
        m = mode.strip().lower()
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
        return touched_patches


__all__ = [
    "VmfDisplacementEngine",
    "VmfDisplacementPatch",
]
