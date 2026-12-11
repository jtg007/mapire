"""Pure-NumPy per-pixel textured Z-buffer rasterizer for Inspector 3D StudioMDL previews.

Renders true depth-buffered, VTF-textured, alpha-tested, 3-point-lit Source Engine ``.mdl``
meshes into a transparent-background RGBA ``QImage`` with zero OpenGL context hazards across
Windows, Linux X11/Wayland, and offscreen test environments.
"""

from __future__ import annotations

import math

import numpy as np
from PySide6.QtGui import QImage

from .vpk_asset_worker import InspectorPreviewMesh


def rasterize_textured_preview_zbuffer(
    mesh: InspectorPreviewMesh,
    *,
    width: int,
    height: int,
    yaw: float,
    pitch: float,
    zoom: float = 1.0,
) -> QImage:
    """Rasterize *mesh.submeshes* with true float32 Z-buffering and real per-pixel VTF textures."""

    w = max(8, int(width))
    h = max(8, int(height))
    fb = np.zeros((h, w, 4), dtype=np.uint8)
    zbuf = np.full((h, w), -1e9, dtype=np.float32)
    if not mesh.submeshes:
        return QImage(fb.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    radius = max(float(mesh.radius), 1.0)
    cam_dist = radius * 2.95
    scale = min(w, h) * 0.49 * float(zoom) / radius

    for sub in mesh.submeshes:
        if sub.verts_xyz.size == 0 or sub.indices.size == 0:
            continue
        pos = sub.verts_xyz
        x1 = pos[:, 0] * cy - pos[:, 1] * sy
        y1 = pos[:, 0] * sy + pos[:, 1] * cy
        z1 = pos[:, 2]
        sx = x1
        sy_3d = z1 * cp - y1 * sp
        dep = y1 * cp + z1 * sp
        persp = cam_dist / np.maximum(cam_dist - dep, radius * 0.35)
        vpx = w * 0.5 + sx * scale * persp
        vpy = h * 0.54 - sy_3d * scale * persp

        # Smooth per-vertex 3-point studio lighting (warm key + cool sky hemisphere + subtle rim)
        vn = sub.verts_nrm
        nx = vn[:, 0] * cy - vn[:, 1] * sy
        ny = vn[:, 0] * sy + vn[:, 1] * cy
        nz = vn[:, 2]
        nv_z = -(ny * cp + nz * sp)
        nd_key = nx * 0.48 - ny * 0.52 + nz * 0.71
        key_front = np.clip(nd_key, 0.0, 1.0)
        key_back = np.clip(-nd_key, 0.0, 1.0) * 0.40 if sub.double_sided else 0.0
        lit = key_front + key_back
        hemi = np.clip(0.5 + 0.5 * nz, 0.0, 1.0)
        rim = np.power(np.clip(1.0 - np.abs(nv_z), 0.0, 1.0), 2.4) * 0.22
        tr, tg, tb = sub.tint_rgb
        v_gain = np.stack(
            (
                (0.28 + 0.78 * lit * 1.04 + 0.24 * hemi * 0.82 + rim * 0.85) * tr,
                (0.28 + 0.78 * lit * 1.01 + 0.24 * hemi * 0.90 + rim * 0.92) * tg,
                (0.29 + 0.78 * lit * 0.96 + 0.24 * hemi * 1.02 + rim * 1.05) * tb,
            ),
            axis=1,
        ).astype(np.float32, copy=False)

        idx = sub.indices
        px = vpx[idx]
        py = vpy[idx]
        pz = dep[idx]
        area = (px[:, 1] - px[:, 0]) * (py[:, 2] - py[:, 0]) - (py[:, 1] - py[:, 0]) * (px[:, 2] - px[:, 0])
        keep = (np.abs(area) > 0.12) if sub.double_sided else (area < -0.12)
        vis = np.nonzero(keep)[0]
        if vis.size == 0:
            continue

        rgba = sub.rgba
        vuv = sub.verts_uv
        has_tex = (
            rgba is not None
            and vuv is not None
            and rgba.ndim == 3
            and rgba.shape[0] > 0
            and rgba.shape[1] > 0
            and rgba.shape[2] >= 4
        )
        th = int(rgba.shape[0]) if has_tex else 0
        tw = int(rgba.shape[1]) if has_tex else 0
        alpha_test = bool(sub.alpha_test) and has_tex

        px_v = px[vis]
        py_v = py[vis]
        pz_v = pz[vis]
        area_v = area[vis]
        x0s = np.maximum(0, np.floor(px_v.min(axis=1)).astype(np.int32))
        x1s = np.minimum(w - 1, np.ceil(px_v.max(axis=1)).astype(np.int32))
        y0s = np.maximum(0, np.floor(py_v.min(axis=1)).astype(np.int32))
        y1s = np.minimum(h - 1, np.ceil(py_v.max(axis=1)).astype(np.int32))
        valid_bb = (x1s >= x0s) & (y1s >= y0s)

        # Fast vectorized path for micro-triangles (<= 2x2 px) such as bolts, crate slats, and distant detail.
        bw = x1s - x0s
        bh = y1s - y0s
        tiny = valid_bb & (bw <= 2) & (bh <= 2)
        if np.any(tiny):
            ti = np.nonzero(tiny)[0]
            gi = vis[ti]
            cx = np.clip(px_v[ti].mean(axis=1).astype(np.int32), 0, w - 1)
            cy_i = np.clip(py_v[ti].mean(axis=1).astype(np.int32), 0, h - 1)
            cz = pz_v[ti].mean(axis=1)
            order = np.argsort(cz)
            cx = cx[order]
            cy_i = cy_i[order]
            cz = cz[order]
            gi = gi[order]
            gain_t = v_gain[idx[gi]].mean(axis=1)
            if has_tex and vuv is not None and rgba is not None:
                uv_t = vuv[idx[gi]].mean(axis=1)
                tx = np.clip((np.mod(uv_t[:, 0], 1.0) * tw).astype(np.int32), 0, tw - 1)
                ty = np.clip((np.mod(uv_t[:, 1], 1.0) * th).astype(np.int32), 0, th - 1)
                samp = rgba[ty, tx]
                if alpha_test:
                    ok = samp[:, 3] >= 96
                    cx = cx[ok]
                    cy_i = cy_i[ok]
                    cz = cz[ok]
                    gain_t = gain_t[ok]
                    samp = samp[ok]
                col = np.clip(samp[:, :3].astype(np.float32) * gain_t, 0.0, 255.0).astype(np.uint8)
            else:
                col = np.clip(210.0 * gain_t, 0.0, 255.0).astype(np.uint8)
            for k in range(len(cx)):
                x_, y_, z_ = int(cx[k]), int(cy_i[k]), float(cz[k])
                if z_ > zbuf[y_, x_]:
                    zbuf[y_, x_] = z_
                    fb[y_, x_, :3] = col[k]
                    fb[y_, x_, 3] = 255

        # Full per-pixel barycentric textured Z-buffer pass for all remaining visible triangles.
        big = np.nonzero(valid_bb & ~tiny)[0]
        for bi in big:
            ti_g = int(vis[bi])
            x0, x1, y0, y1 = int(x0s[bi]), int(x1s[bi]) + 1, int(y0s[bi]), int(y1s[bi]) + 1
            a0x, a1x, a2x = float(px_v[bi, 0]), float(px_v[bi, 1]), float(px_v[bi, 2])
            a0y, a1y, a2y = float(py_v[bi, 0]), float(py_v[bi, 1]), float(py_v[bi, 2])
            inv_a = 1.0 / float(area_v[bi])
            gx = xx[y0:y1, x0:x1] + 0.5
            gy = yy[y0:y1, x0:x1] + 0.5
            w0 = ((a1x - gx) * (a2y - gy) - (a1y - gy) * (a2x - gx)) * inv_a
            w1 = ((a2x - gx) * (a0y - gy) - (a2y - gy) * (a0x - gx)) * inv_a
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue
            zv = w0 * float(pz_v[bi, 0]) + w1 * float(pz_v[bi, 1]) + w2 * float(pz_v[bi, 2])
            zslice = zbuf[y0:y1, x0:x1]
            mask = inside & (zv > zslice)
            if not np.any(mask):
                continue
            vi0, vi1, vi2 = int(idx[ti_g, 0]), int(idx[ti_g, 1]), int(idx[ti_g, 2])
            wm0, wm1, wm2 = w0[mask], w1[mask], w2[mask]
            g_pix = (
                wm0[:, None] * v_gain[vi0]
                + wm1[:, None] * v_gain[vi1]
                + wm2[:, None] * v_gain[vi2]
            )
            if has_tex and vuv is not None and rgba is not None:
                u = wm0 * float(vuv[vi0, 0]) + wm1 * float(vuv[vi1, 0]) + wm2 * float(vuv[vi2, 0])
                v = wm0 * float(vuv[vi0, 1]) + wm1 * float(vuv[vi1, 1]) + wm2 * float(vuv[vi2, 1])
                tx = np.clip((np.mod(u, 1.0) * tw).astype(np.int32), 0, tw - 1)
                ty = np.clip((np.mod(v, 1.0) * th).astype(np.int32), 0, th - 1)
                samp = rgba[ty, tx]
                if alpha_test:
                    keep_px = samp[:, 3] >= 96
                    if not np.any(keep_px):
                        continue
                    ys_m, xs_m = np.nonzero(mask)
                    ys_m = ys_m[keep_px]
                    xs_m = xs_m[keep_px]
                    zslice[ys_m, xs_m] = zv[mask][keep_px]
                    sub_fb = fb[y0:y1, x0:x1]
                    sub_fb[ys_m, xs_m, :3] = np.clip(
                        samp[keep_px, :3].astype(np.float32) * g_pix[keep_px], 0.0, 255.0
                    ).astype(np.uint8)
                    sub_fb[ys_m, xs_m, 3] = 255
                    continue
                rgb_out = np.clip(samp[:, :3].astype(np.float32) * g_pix, 0.0, 255.0).astype(np.uint8)
            else:
                rgb_out = np.clip(210.0 * g_pix, 0.0, 255.0).astype(np.uint8)
            zslice[mask] = zv[mask]
            sub_fb = fb[y0:y1, x0:x1]
            sub_fb[mask, :3] = rgb_out
            sub_fb[mask, 3] = 255

    return QImage(fb.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


__all__ = ["rasterize_textured_preview_zbuffer"]
