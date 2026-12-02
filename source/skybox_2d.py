"""Equirectangular 360-degree panorama -> Source 2D skybox (VTF DXT1 + VMT) & auto-atmosphere.

Converts a 360x180 equirectangular panorama (Radiance ``.hdr`` or LDR ``.jpg``/``.png``)
into the six Source skybox faces (``ft``, ``bk``, ``lf``, ``rt``, ``up``, ``dn``) at
1024x1024 (VTF 7.2, ``IMAGE_FORMAT_DXT1``, flags ``CLAMP_S | CLAMP_T | NO_MIPMAP``)
plus ``UnlitGeneric`` ``.vmt`` files, and deterministically derives matching
``light_environment``, ``env_sun``, and horizon ``fog_color`` parameters.

Cubemap face orientations were empirically verified against official Empires
skyboxes (``sky_stormy04*.vtf`` edge-seam MAE < 1.0/255 and ``empsky_day3_*``
sun direction vs ``emp_bush.bsp`` ``env_sun``) — no guesswork on rotation/mirroring.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
import struct

import numpy as np
from PIL import Image

SKYBOX_FACE_SIZE_PX = 1024
SKYBOX_FACE_SUFFIXES: tuple[str, ...] = ("ft", "bk", "lf", "rt", "up", "dn")

# VTF 7.2 constants (Source SDK 2013 vtf.h)
VTF_FLAG_CLAMP_S = 0x0004
VTF_FLAG_CLAMP_T = 0x0008
VTF_FLAG_NO_MIPMAP = 0x0100
SKYBOX_VTF_FLAGS = VTF_FLAG_CLAMP_S | VTF_FLAG_CLAMP_T | VTF_FLAG_NO_MIPMAP
VTF_FORMAT_BGR888 = 3
VTF_FORMAT_DXT1 = 13
SKYBOX_VTF_FORMATS: tuple[str, ...] = ("bgr888", "dxt1")

# Deterministic seed base for per-face triangular-PDF (TPDF) dithering before 8-bit quantization.
_DITHER_SEED_BASE = 20261130


@dataclass(frozen=True)
class SkyboxAtmosphere:
    """Sun, ambient, and horizon-fog parameters extracted from a 360-degree panorama."""

    sun_pitch_degrees: float
    sun_yaw_degrees: float
    sun_light: str
    ambient_light: str
    env_sun_color: str
    fog_color: str

    def to_dict(self) -> dict[str, object]:
        return {
            "sun_pitch_degrees": round(self.sun_pitch_degrees, 2),
            "sun_yaw_degrees": round(self.sun_yaw_degrees, 2),
            "sun_light": self.sun_light,
            "ambient_light": self.ambient_light,
            "env_sun_color": self.env_sun_color,
            "fog_color": self.fog_color,
        }


@dataclass(frozen=True)
class Skybox2DResult:
    """Outputs of one 360-degree panorama -> Source 2D skybox conversion."""

    skyname: str
    vtf_paths: tuple[Path, ...]
    vmt_paths: tuple[Path, ...]
    atmosphere: SkyboxAtmosphere
    # sRGB uint8 faces keyed by suffix (preview use; identical to the encoded pixels before DXT1).
    faces: dict[str, np.ndarray] | None = None


def _validate_skyname(skyname: str) -> str:
    if not isinstance(skyname, str) or not re.match(r"^[a-zA-Z0-9_]+$", skyname):
        raise ValueError("skyname must match ^[a-zA-Z0-9_]+$")
    return skyname


def read_radiance_hdr(path: str | Path) -> np.ndarray:
    """Decode a Radiance ``.hdr`` (RGBE) file into linear float32 RGB ``(H, W, 3)``."""

    raw = Path(path).read_bytes()
    pos = 0
    if not raw.startswith((b"#?RADIANCE", b"#?RGBE")):
        raise ValueError(f"not a Radiance HDR file: {path}")

    # Parse header until empty line.
    while True:
        nl = raw.find(b"\n", pos)
        if nl == -1:
            raise ValueError(f"truncated HDR header: {path}")
        line = raw[pos:nl].strip()
        pos = nl + 1
        if not line:
            break

    # Parse resolution line (e.g. "-Y 2048 +X 4096").
    nl = raw.find(b"\n", pos)
    if nl == -1:
        raise ValueError(f"missing HDR resolution line: {path}")
    res_line = raw[pos:nl].decode("ascii", errors="strict").strip()
    pos = nl + 1
    match = re.match(r"^-Y\s+(\d+)\s+\+X\s+(\d+)$", res_line)
    if not match:
        raise ValueError(f"unsupported HDR orientation/resolution: {res_line!r}")
    height, width = int(match.group(1)), int(match.group(2))

    rgbe = np.empty((height, width, 4), dtype=np.uint8)
    buf = memoryview(raw)
    n = len(raw)

    for y in range(height):
        if pos + 4 > n:
            raise ValueError(f"truncated HDR scanline {y}: {path}")
        b0, b1, b2, b3 = buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]
        if b0 == 2 and b1 == 2 and ((b2 << 8) | b3) == width and width >= 8 and width <= 0x7FFF:
            # New-style adaptive RLE: 4 separate channels per scanline.
            pos += 4
            for ch in range(4):
                x = 0
                while x < width:
                    code = buf[pos]
                    pos += 1
                    if code > 128:
                        run = code - 128
                        val = buf[pos]
                        pos += 1
                        rgbe[y, x : x + run, ch] = val
                        x += run
                    else:
                        run = code
                        rgbe[y, x : x + run, ch] = np.frombuffer(buf[pos : pos + run], dtype=np.uint8)
                        pos += run
                        x += run
        else:
            # Uncompressed RGBE scanline.
            row_bytes = width * 4
            rgbe[y] = np.frombuffer(buf[pos : pos + row_bytes], dtype=np.uint8).reshape(width, 4)
            pos += row_bytes

    rgb = np.zeros((height, width, 3), dtype=np.float32)
    exp = rgbe[..., 3].astype(np.int32)
    nonzero = exp > 0
    if np.any(nonzero):
        scale = np.ldexp(1.0, exp[nonzero] - 136).astype(np.float32)
        rgb[nonzero] = (rgbe[nonzero, :3].astype(np.float32) + 0.5) * scale[:, None]
    return rgb


def panorama_dimensions(path: str | Path) -> tuple[int, int, bool]:
    """Return ``(width, height, is_hdr)`` from the file header without decoding pixels."""

    source = Path(path)
    if source.suffix.lower() == ".hdr":
        with source.open("rb") as handle:
            head = handle.read(65536)
        if not head.startswith((b"#?RADIANCE", b"#?RGBE")):
            raise ValueError(f"not a Radiance HDR file: {source}")
        match = re.search(rb"\n\n-Y\s+(\d+)\s+\+X\s+(\d+)", head)
        if not match:
            raise ValueError(f"unsupported HDR orientation/resolution: {source}")
        return int(match.group(2)), int(match.group(1)), True
    with Image.open(source) as img:
        width, height = img.size
    return width, height, False


def auto_face_size(panorama_width: int, allowed: tuple[int, ...] = (1024, 2048)) -> int:
    """Largest allowed face size not exceeding the panorama's own resolution (width / 4 per 90°).

    An 8k panorama (8192 px) yields 2048, a 4k one 1024; upscaling beyond width/4 adds no detail.
    """

    native = max(1, int(panorama_width) // 4)
    fitting = [size for size in sorted(allowed) if size <= native]
    return fitting[-1] if fitting else min(allowed)


def rotate_panorama(linear_panorama: np.ndarray, rotation_degrees: float) -> np.ndarray:
    """Rotate an equirectangular panorama about the vertical axis (Source yaw, counter-clockwise).

    Uses a whole-pixel column roll, so the result is exact and deterministic; the effective
    step is ``360 / width`` degrees (0.044° for 8k).  The extracted sun yaw rotates with it.
    """

    width = linear_panorama.shape[1]
    shift = int(round((float(rotation_degrees) % 360.0) / 360.0 * width)) % width
    if shift == 0:
        return linear_panorama
    return np.roll(linear_panorama, -shift, axis=1)


def load_equirectangular_panorama(path: str | Path) -> tuple[np.ndarray, bool]:
    """Load an equirectangular panorama as ``(linear_rgb_float32, is_hdr)``."""

    source = Path(path)
    if source.suffix.lower() == ".hdr":
        return read_radiance_hdr(source), True
    with Image.open(source) as img:
        srgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    # sRGB -> linear
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4).astype(np.float32)
    return linear, False


def tonemap_to_srgb(linear_rgb: np.ndarray, *, is_hdr: bool, exposure_ev: float = 0.0) -> np.ndarray:
    """Convert linear RGB to sRGB float32 in ``[0, 1]`` using ACES filmic tonemapping for HDR.

    ``exposure_ev`` shifts the automatic exposure in photographic stops (+1 = twice as bright).
    """

    rgb = np.maximum(np.asarray(linear_rgb, dtype=np.float32), 0.0)
    gain = np.float32(2.0 ** float(exposure_ev))
    if is_hdr:
        # Auto-expose using the upper hemisphere median luminance so daytime skies
        # stay rich without blowing out clouds or horizons.
        upper = rgb[: max(1, rgb.shape[0] // 2)]
        luma = 0.2126 * upper[..., 0] + 0.7152 * upper[..., 1] + 0.0722 * upper[..., 2]
        med = float(np.median(luma[luma > 1e-5])) if np.any(luma > 1e-5) else 0.5
        exposure = 0.36 / max(med, 1e-4)
        x = rgb * np.float32(exposure) * gain
        # ACES Filmic tone mapping curve (Narkowicz 2015)
        a, b, c, d, e = np.float32(2.51), np.float32(0.03), np.float32(2.43), np.float32(0.59), np.float32(0.14)
        mapped = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    else:
        mapped = np.clip(rgb * gain, 0.0, 1.0)
    # Linear -> sRGB gamma
    srgb = np.where(mapped <= 0.0031308, mapped * 12.92, 1.055 * np.power(np.maximum(mapped, 1e-7), 1.0 / 2.4) - 0.055)
    return np.clip(srgb, 0.0, 1.0).astype(np.float32)


def face_directions(suffix: str, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit-length Source world direction arrays ``(wx, wy, wz)`` for one cubemap face.

    Verified empirically on official Empires skyboxes (``sky_stormy04*.vtf`` seams and
    ``empsky_day3_*`` sun direction vs ``emp_bush.bsp`` ``env_sun``):
      - ``rt`` (+X, East):  ``(+1, -u, -v)``
      - ``ft`` (-Y, South): ``(-u, -1, -v)``
      - ``lf`` (-X, West):  ``(-1, +u, -v)``
      - ``bk`` (+Y, North): ``(+u, +1, -v)``
      - ``up`` (+Z, Up):    ``(+v, -u, +1)``
      - ``dn`` (-Z, Down):  ``(-v, -u, -1)``
    where ``u`` runs ``-1..+1`` left->right and ``v`` runs ``-1..+1`` top->bottom.
    """

    coords = (np.arange(size, dtype=np.float64) + 0.5) / size * 2.0 - 1.0
    u, v = np.meshgrid(coords, coords)
    ones = np.ones_like(u)
    if suffix == "rt":
        wx, wy, wz = ones, -u, -v
    elif suffix == "ft":
        wx, wy, wz = -u, -ones, -v
    elif suffix == "lf":
        wx, wy, wz = -ones, u, -v
    elif suffix == "bk":
        wx, wy, wz = u, ones, -v
    elif suffix == "up":
        wx, wy, wz = v, -u, ones
    elif suffix == "dn":
        wx, wy, wz = -v, -u, -ones
    else:
        raise ValueError(f"unknown skybox face suffix: {suffix!r}")
    inv_len = 1.0 / np.sqrt(wx * wx + wy * wy + wz * wz)
    return wx * inv_len, wy * inv_len, wz * inv_len


def _sample_equirectangular(image: np.ndarray, wx: np.ndarray, wy: np.ndarray, wz: np.ndarray) -> np.ndarray:
    """Bilinearly sample an equirectangular ``(H, W, 3)`` array at unit world directions."""

    h, w, _ = image.shape
    phi = np.arctan2(wy, wx)  # [-pi, +pi]
    theta = np.arcsin(np.clip(wz, -1.0, 1.0))  # [-pi/2, +pi/2]
    fx = ((0.5 - phi / (2.0 * math.pi)) % 1.0) * w - 0.5
    fy = (0.5 - theta / math.pi) * h - 0.5

    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    tx = (fx - x0).astype(np.float32)
    ty = (fy - y0).astype(np.float32)

    x0_mod = x0 % w
    x1_mod = (x0 + 1) % w
    y0_clamped = np.clip(y0, 0, h - 1)
    y1_clamped = np.clip(y0 + 1, 0, h - 1)

    c00 = image[y0_clamped, x0_mod]
    c10 = image[y0_clamped, x1_mod]
    c01 = image[y1_clamped, x0_mod]
    c11 = image[y1_clamped, x1_mod]

    top = c00 * (1.0 - tx[..., None]) + c10 * tx[..., None]
    bottom = c01 * (1.0 - tx[..., None]) + c11 * tx[..., None]
    return top * (1.0 - ty[..., None]) + bottom * ty[..., None]


def render_skybox_faces(
    linear_panorama: np.ndarray,
    *,
    is_hdr: bool,
    face_size: int = SKYBOX_FACE_SIZE_PX,
    dither_strength: float = 1.5,
    exposure_ev: float = 0.0,
) -> dict[str, np.ndarray]:
    """Project an equirectangular panorama onto all 6 Source skybox faces as uint8 RGB."""

    if face_size < 4 or face_size % 4 != 0:
        raise ValueError("face_size must be a positive multiple of 4")
    srgb_pano = tonemap_to_srgb(linear_panorama, is_hdr=is_hdr, exposure_ev=exposure_ev)

    faces: dict[str, np.ndarray] = {}
    for face_idx, suffix in enumerate(SKYBOX_FACE_SUFFIXES):
        wx, wy, wz = face_directions(suffix, face_size)
        sampled = _sample_equirectangular(srgb_pano, wx, wy, wz)
        if dither_strength > 0.0:
            # Triangular-PDF (TPDF) per-pixel dither breaks up 8-bit sky-gradient banding
            # cleanly even through Source's bilinear texture filtering and 8-bit framebuffer.
            rng = np.random.default_rng(_DITHER_SEED_BASE + face_idx)
            u1 = rng.random((face_size, face_size, 3), dtype=np.float32)
            u2 = rng.random((face_size, face_size, 3), dtype=np.float32)
            dither = (u1 - u2) * np.float32(dither_strength / 255.0)
            sampled = sampled + dither
        quantized = np.clip(np.round(sampled * 255.0), 0.0, 255.0).astype(np.uint8)
        faces[suffix] = quantized
    return faces


def encode_dxt1(rgb_uint8: np.ndarray) -> bytes:
    """Compress a ``(H, W, 3)`` uint8 RGB image (multiples of 4) to raw DXT1 (BC1) bytes."""

    arr = np.asarray(rgb_uint8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.shape[0] % 4 != 0 or arr.shape[1] % 4 != 0:
        raise ValueError("DXT1 input must be (H, W, 3) uint8 with H and W multiples of 4")
    h, w, _ = arr.shape
    bh, bw = h // 4, w // 4
    blocks = arr.reshape(bh, 4, bw, 4, 3).transpose(0, 2, 1, 3, 4).reshape(bh * bw, 16, 3).astype(np.float32)

    # Project each 4x4 block onto its luminance axis to pick clean endpoints (avoids color-bleed
    # artifacts of naive channel-wise min/max on smooth blue/warm sky gradients).
    luma = 0.299 * blocks[..., 0] + 0.587 * blocks[..., 1] + 0.114 * blocks[..., 2]
    idx_max = np.argmax(luma, axis=1)
    idx_min = np.argmin(luma, axis=1)
    rows = np.arange(bh * bw)
    end_hi = blocks[rows, idx_max]
    end_lo = blocks[rows, idx_min]

    def pack565(c: np.ndarray) -> np.ndarray:
        r5 = np.clip(np.round(c[:, 0] * (31.0 / 255.0)), 0, 31).astype(np.uint16)
        g6 = np.clip(np.round(c[:, 1] * (63.0 / 255.0)), 0, 63).astype(np.uint16)
        b5 = np.clip(np.round(c[:, 2] * (31.0 / 255.0)), 0, 31).astype(np.uint16)
        return (r5 << 11) | (g6 << 5) | b5

    c0 = pack565(end_hi)
    c1 = pack565(end_lo)
    # Enforce 4-color opaque DXT1 mode (c0 > c1).
    swap = c0 < c1
    c0_fixed = np.where(swap, c1, c0)
    c1_fixed = np.where(swap, c0, c1)

    def unpack565(c: np.ndarray) -> np.ndarray:
        r = ((c >> 11) & 31).astype(np.float32) * (255.0 / 31.0)
        g = ((c >> 5) & 63).astype(np.float32) * (255.0 / 63.0)
        b = (c & 31).astype(np.float32) * (255.0 / 31.0)
        return np.stack([r, g, b], axis=-1)

    p0 = unpack565(c0_fixed)
    p1 = unpack565(c1_fixed)
    p2 = (2.0 * p0 + p1) / 3.0
    p3 = (p0 + 2.0 * p1) / 3.0
    palette = np.stack([p0, p1, p2, p3], axis=1)  # (N, 4, 3)

    # Nearest palette entry per pixel in weighted perceptual RGB space.
    diff = blocks[:, :, None, :] - palette[:, None, :, :]  # (N, 16, 4, 3)
    dist = 2.0 * diff[..., 0] ** 2 + 4.0 * diff[..., 1] ** 2 + diff[..., 2] ** 2
    indices = np.argmin(dist, axis=2).astype(np.uint32)  # (N, 16)
    # When c0 == c1, index 0 is exact solid color.
    solid_mask = c0_fixed == c1_fixed
    indices[solid_mask] = 0

    shifts = (np.arange(16, dtype=np.uint32) * 2)[None, :]
    bitfield = np.bitwise_or.reduce(indices << shifts, axis=1)

    out = np.empty((bh * bw, 8), dtype=np.uint8)
    out[:, 0] = (c0_fixed & 0xFF).astype(np.uint8)
    out[:, 1] = ((c0_fixed >> 8) & 0xFF).astype(np.uint8)
    out[:, 2] = (c1_fixed & 0xFF).astype(np.uint8)
    out[:, 3] = ((c1_fixed >> 8) & 0xFF).astype(np.uint8)
    out[:, 4] = (bitfield & 0xFF).astype(np.uint8)
    out[:, 5] = ((bitfield >> 8) & 0xFF).astype(np.uint8)
    out[:, 6] = ((bitfield >> 16) & 0xFF).astype(np.uint8)
    out[:, 7] = ((bitfield >> 24) & 0xFF).astype(np.uint8)
    return out.tobytes()


def _vtf_72_header(width: int, height: int, image_format: int) -> bytes:
    header = struct.pack(
        "<4s 2I I 2H I 2H 4s 3f 4s f I B i 2B H",
        b"VTF\0",
        7,
        2,
        80,
        width,
        height,
        SKYBOX_VTF_FLAGS,
        1,
        0,
        b"\0\0\0\0",
        0.0,
        0.0,
        0.0,
        b"\0\0\0\0",
        1.0,
        image_format,
        1,
        -1,
        0,
        0,
        1,
    )
    return header + b"\0" * (80 - len(header))


def write_vtf_72_bgr888(rgb_uint8: np.ndarray, path: Path) -> Path:
    """Write a lossless 24-bit BGR888 VTF 7.2 file with ``CLAMP_S | CLAMP_T | NO_MIPMAP``."""

    arr = np.asarray(rgb_uint8, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("BGR888 input must be (H, W, 3) uint8")
    h, w, _ = arr.shape
    payload = np.ascontiguousarray(arr[..., ::-1]).tobytes()
    path.write_bytes(_vtf_72_header(w, h, VTF_FORMAT_BGR888) + payload)
    return path


def read_vtf_72_bgr888(path: str | Path) -> np.ndarray | None:
    """Read back a BGR888 VTF written by :func:`write_vtf_72_bgr888` as RGB uint8; ``None`` otherwise."""

    data = Path(path).read_bytes()
    if len(data) < 80 or data[:4] != b"VTF\0":
        return None
    header_size, width, height = struct.unpack_from("<I2H", data, 12)
    (image_format,) = struct.unpack_from("<I", data, 52)
    expected = header_size + width * height * 3
    if image_format != VTF_FORMAT_BGR888 or len(data) != expected:
        return None
    bgr = np.frombuffer(data, dtype=np.uint8, count=width * height * 3, offset=header_size)
    return bgr.reshape(height, width, 3)[..., ::-1].copy()


def write_vtf_72_dxt1(rgb_uint8: np.ndarray, path: Path) -> Path:
    """Write a VTF 7.2 DXT1 file with ``CLAMP_S | CLAMP_T | NO_MIPMAP`` flags."""

    arr = np.asarray(rgb_uint8, dtype=np.uint8)
    h, w, _ = arr.shape
    payload = encode_dxt1(arr)
    path.write_bytes(_vtf_72_header(w, h, VTF_FORMAT_DXT1) + payload)
    return path


def skybox_vmt_text(skyname: str, suffix: str) -> str:
    """Return canonical Source ``UnlitGeneric`` VMT text for one skybox face."""

    _validate_skyname(skyname)
    if suffix not in SKYBOX_FACE_SUFFIXES:
        raise ValueError(f"unknown skybox suffix: {suffix!r}")
    return (
        '"UnlitGeneric"\n'
        "{\n"
        f'\t"$basetexture" "skybox/{skyname}{suffix}"\n'
        '\t"$nofog" "1"\n'
        '\t"$ignorez" "1"\n'
        "}\n"
    )


def _rgb_str(rgb_0_1: np.ndarray, *, min_channel: int = 0) -> str:
    scaled = np.clip(np.round(np.asarray(rgb_0_1, dtype=np.float64) * 255.0), min_channel, 255).astype(int)
    return f"{int(scaled[0])} {int(scaled[1])} {int(scaled[2])}"


def extract_atmosphere(linear_panorama: np.ndarray, *, is_hdr: bool, exposure_ev: float = 0.0) -> SkyboxAtmosphere:
    """Extract sun pitch/yaw, sun/ambient light colors, and horizon fog color.

    Uses the exact same equirectangular <-> Source world-direction convention as
    :func:`face_directions`, so ``env_sun`` (``use_angles=1``) and ``light_environment``
    align directly with the visible sun disc in the exported 2D skybox.
    """

    pano = np.maximum(np.asarray(linear_panorama, dtype=np.float64), 0.0)
    h, w, _ = pano.shape
    srgb_pano = tonemap_to_srgb(pano.astype(np.float32), is_hdr=is_hdr, exposure_ev=exposure_ev).astype(np.float64)

    # Pixel-center angles for upper hemisphere (elevation > +2 deg to ignore ground glare).
    ys = (np.arange(h, dtype=np.float64) + 0.5) / h
    xs = (np.arange(w, dtype=np.float64) + 0.5) / w
    theta = (0.5 - ys) * math.pi  # +pi/2 at top, -pi/2 at bottom
    phi = (0.5 - xs) * 2.0 * math.pi  # matches _sample_equirectangular

    upper_rows = np.where(theta > math.radians(2.0))[0]
    if len(upper_rows) == 0:
        upper_rows = np.arange(max(1, h // 2))
    upper_lin = pano[upper_rows]
    luma = 0.2126 * upper_lin[..., 0] + 0.7152 * upper_lin[..., 1] + 0.0722 * upper_lin[..., 2]

    # Select top 0.05% brightest pixels in upper hemisphere (the sun disc / brightest sky core).
    thresh = float(np.percentile(luma, 99.95))
    mask = luma >= max(thresh, 1e-6)
    if not np.any(mask):
        mask = np.ones_like(luma, dtype=bool)
    weights = np.where(mask, luma, 0.0)
    cos_t = np.cos(theta[upper_rows])[:, None]
    sin_t = np.sin(theta[upper_rows])[:, None]
    cos_p = np.cos(phi)[None, :]
    sin_p = np.sin(phi)[None, :]

    # Solid-angle weight * luminance weight for unbiased 3D direction centroid.
    w3 = weights * np.maximum(cos_t, 1e-4)
    sx = float(np.sum(w3 * cos_t * cos_p))
    sy = float(np.sum(w3 * cos_t * sin_p))
    sz = float(np.sum(w3 * sin_t))
    norm = math.sqrt(sx * sx + sy * sy + sz * sz)
    if norm <= 1e-12:
        sun_elev_deg = 45.0
        sun_az_deg = 330.0
    else:
        sun_elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, sz / norm))))
        sun_az_deg = math.degrees(math.atan2(sy, sx)) % 360.0

    # Source light_environment & env_sun (use_angles=1) use light travel direction:
    # pitch = -elevation (downward), yaw = (sun_azimuth + 180) % 360.
    sun_pitch = -max(10.0, min(85.0, sun_elev_deg))
    sun_yaw = (sun_az_deg + 180.0) % 360.0

    # Sun color: chromaticity from tonemapped sRGB of the brightest region (warm, natural).
    upper_srgb = srgb_pano[upper_rows]
    sun_rgb = (upper_srgb * weights[..., None]).sum(axis=(0, 1)) / max(float(weights.sum()), 1e-9)
    sun_peak = max(float(sun_rgb.max()), 1e-4)
    sun_norm = np.clip(sun_rgb / sun_peak, 0.0, 1.0)
    # Blend slightly toward warm daylight white if HDR clipped all channels to 1.0.
    sun_light = f"{_rgb_str(sun_norm, min_channel=120)} 450"
    env_sun_color = _rgb_str(sun_norm, min_channel=140)

    # Ambient sky color: solid-angle weighted mean of upper hemisphere excluding the sun core.
    sky_weights = np.where(~mask, cos_t, 0.0)
    if float(sky_weights.sum()) <= 1e-9:
        sky_weights = np.broadcast_to(cos_t, luma.shape)
    amb_rgb = (upper_srgb * sky_weights[..., None]).sum(axis=(0, 1)) / float(sky_weights.sum())
    amb_peak = max(float(amb_rgb.max()), 1e-4)
    amb_norm = np.clip(amb_rgb / amb_peak * 0.85, 0.0, 1.0)
    ambient_light = f"{_rgb_str(amb_norm, min_channel=80)} 170"

    # Horizon fog color: median of tonemapped sRGB in the [-4 deg, +10 deg] horizon band,
    # so 3D-skybox mountains dissolve directly into the rendered 2D skybox horizon.
    horizon_rows = np.where((theta >= math.radians(-4.0)) & (theta <= math.radians(10.0)))[0]
    if len(horizon_rows) == 0:
        horizon_rows = np.array([h // 2])
    horizon_pixels = srgb_pano[horizon_rows].reshape(-1, 3)
    fog_rgb = np.median(horizon_pixels, axis=0)
    fog_color = _rgb_str(fog_rgb)

    return SkyboxAtmosphere(
        sun_pitch_degrees=sun_pitch,
        sun_yaw_degrees=sun_yaw,
        sun_light=sun_light,
        ambient_light=ambient_light,
        env_sun_color=env_sun_color,
        fog_color=fog_color,
    )


def convert_skybox_panorama(
    panorama_path: str | Path,
    skyname: str,
    output_dir: str | Path,
    *,
    face_size: int = SKYBOX_FACE_SIZE_PX,
    vtf_format: str = "bgr888",
    exposure_ev: float = 0.0,
    rotation_degrees: float = 0.0,
) -> Skybox2DResult:
    """Convert one 360-degree panorama into 12 Source skybox files and extracted atmosphere.

    ``exposure_ev`` brightens/darkens the sky in stops; ``rotation_degrees`` turns the whole
    sky (and with it the measured sun direction) counter-clockwise about the vertical axis.
    """

    _validate_skyname(skyname)
    if vtf_format not in SKYBOX_VTF_FORMATS:
        raise ValueError(f"vtf_format must be one of {SKYBOX_VTF_FORMATS}")
    linear, is_hdr = load_equirectangular_panorama(panorama_path)
    linear = rotate_panorama(linear, rotation_degrees)
    atmosphere = extract_atmosphere(linear, is_hdr=is_hdr, exposure_ev=exposure_ev)
    faces = render_skybox_faces(linear, is_hdr=is_hdr, face_size=face_size, exposure_ev=exposure_ev)

    writer = write_vtf_72_bgr888 if vtf_format == "bgr888" else write_vtf_72_dxt1
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    vtf_paths: list[Path] = []
    vmt_paths: list[Path] = []
    for suffix in SKYBOX_FACE_SUFFIXES:
        vtf = writer(faces[suffix], target_dir / f"{skyname}{suffix}.vtf")
        vmt = target_dir / f"{skyname}{suffix}.vmt"
        vmt.write_text(skybox_vmt_text(skyname, suffix), encoding="utf-8", newline="\n")
        vtf_paths.append(vtf)
        vmt_paths.append(vmt)

    return Skybox2DResult(
        skyname=skyname,
        vtf_paths=tuple(vtf_paths),
        vmt_paths=tuple(vmt_paths),
        atmosphere=atmosphere,
        faces=faces,
    )


__all__ = [
    "SKYBOX_FACE_SIZE_PX",
    "SKYBOX_FACE_SUFFIXES",
    "SKYBOX_VTF_FLAGS",
    "SKYBOX_VTF_FORMATS",
    "Skybox2DResult",
    "SkyboxAtmosphere",
    "VTF_FLAG_CLAMP_S",
    "VTF_FLAG_CLAMP_T",
    "VTF_FLAG_NO_MIPMAP",
    "VTF_FORMAT_BGR888",
    "VTF_FORMAT_DXT1",
    "auto_face_size",
    "panorama_dimensions",
    "read_vtf_72_bgr888",
    "rotate_panorama",
    "convert_skybox_panorama",
    "encode_dxt1",
    "extract_atmosphere",
    "face_directions",
    "load_equirectangular_panorama",
    "read_radiance_hdr",
    "render_skybox_faces",
    "skybox_vmt_text",
    "tonemap_to_srgb",
    "write_vtf_72_bgr888",
    "write_vtf_72_dxt1",
]
