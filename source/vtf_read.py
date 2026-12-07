"""Read Valve Texture Format (VTF 7.0–7.5) mip levels as RGBA arrays (D-144, D-158).

Only what the terrain and prop previews need: uncompressed 8-bit formats and
DXT1/DXT3/DXT5, single frame/face/slice.  Pure numpy, no third-party decoder.
Layout (Valve Developer Wiki "VTF (Valve Texture Format)"): header (with optional
7.3+ resource table), optional low-resolution thumbnail, then high-resolution
mips from the smallest to the largest, each holding frames × faces × slices images.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np

FORMAT_RGBA8888 = 0
FORMAT_ABGR8888 = 1
FORMAT_RGB888 = 2
FORMAT_BGR888 = 3
FORMAT_ARGB8888 = 11
FORMAT_BGRA8888 = 12
FORMAT_DXT1 = 13
FORMAT_DXT3 = 14
FORMAT_DXT5 = 15
FORMAT_BGRX8888 = 16
FORMAT_DXT1_ONEBITALPHA = 20
FORMAT_NONE = -1

_UNCOMPRESSED = {
    FORMAT_RGBA8888: (4, (0, 1, 2, 3)),
    FORMAT_ABGR8888: (4, (3, 2, 1, 0)),
    FORMAT_RGB888: (3, (0, 1, 2, None)),
    FORMAT_BGR888: (3, (2, 1, 0, None)),
    FORMAT_ARGB8888: (4, (1, 2, 3, 0)),
    FORMAT_BGRA8888: (4, (2, 1, 0, 3)),
    FORMAT_BGRX8888: (4, (2, 1, 0, None)),
}
_BLOCK_BYTES = {FORMAT_DXT1: 8, FORMAT_DXT1_ONEBITALPHA: 8, FORMAT_DXT3: 16, FORMAT_DXT5: 16}
_PIL_BCN_MODE = {FORMAT_DXT1: 1, FORMAT_DXT1_ONEBITALPHA: 1, FORMAT_DXT3: 2, FORMAT_DXT5: 3}
_FLAG_ENVMAP = 0x4000
_RES_TAG_HIGHRES = b"\x30\x00\x00"

try:
    from PIL import Image as _PIL_Image

    # Verify Pillow's compiled C BCN decoder is present on this platform/build.
    _PIL_Image.frombytes("RGBA", (4, 4), b"\x00" * 8, "bcn", (1,))
    _HAS_PIL_BCN = True
except Exception:  # pragma: no cover - fallback for stripped Pillow builds
    _PIL_Image = None  # type: ignore[assignment]
    _HAS_PIL_BCN = False


class VTFError(ValueError):
    """Unreadable or unsupported VTF data."""


@dataclass(frozen=True)
class VTFHeader:
    version: tuple[int, int]
    header_size: int
    width: int
    height: int
    flags: int
    frames: int
    image_format: int
    mip_count: int
    low_format: int
    low_width: int
    low_height: int
    depth: int


def image_bytes(image_format: int, width: int, height: int) -> int:
    if image_format in _BLOCK_BYTES:
        return max(1, (width + 3) // 4) * max(1, (height + 3) // 4) * _BLOCK_BYTES[image_format]
    if image_format in _UNCOMPRESSED:
        return width * height * _UNCOMPRESSED[image_format][0]
    if image_format == FORMAT_NONE:
        return 0
    raise VTFError(f"unsupported VTF image format {image_format}")


def read_header(data: bytes) -> VTFHeader:
    if len(data) < 64 or data[:4] != b"VTF\0":
        raise VTFError("not a VTF file")
    major, minor, header_size = struct.unpack_from("<3I", data, 4)
    if major != 7 or minor > 5:
        raise VTFError(f"unsupported VTF version {major}.{minor}")
    width, height, flags, frames = struct.unpack_from("<2HIH", data, 16)
    image_format = struct.unpack_from("<i", data, 52)[0]
    mip_count = data[56]
    low_format = struct.unpack_from("<i", data, 57)[0]
    low_width, low_height = data[61], data[62]
    depth = struct.unpack_from("<H", data, 63)[0] if minor >= 2 else 1
    return VTFHeader((major, minor), header_size, width, height, flags, max(1, frames), image_format,
                     mip_count, low_format, low_width, low_height, max(1, depth))


def _highres_data_offset(data: bytes, header: VTFHeader) -> int:
    """Return byte offset where the high-resolution mip chain begins (supports VTF 7.0–7.5)."""

    if header.version[1] >= 3 and len(data) >= 80:
        num_resources = struct.unpack_from("<I", data, 72)[0]
        table_end = 80 + num_resources * 8
        if num_resources > 0 and table_end <= len(data):
            for idx in range(num_resources):
                pos = 80 + idx * 8
                tag = data[pos : pos + 3]
                res_offset = struct.unpack_from("<I", data, pos + 4)[0]
                if tag == _RES_TAG_HIGHRES:
                    return int(res_offset)
    return header.header_size + image_bytes(header.low_format, header.low_width, header.low_height)


def _decode_565(colour: np.ndarray) -> np.ndarray:
    r = (colour >> 11) & 0x1F
    g = (colour >> 5) & 0x3F
    b = colour & 0x1F
    return np.stack([(r * 527 + 23) >> 6, (g * 259 + 33) >> 6, (b * 527 + 23) >> 6], axis=-1).astype(np.int32)


def _colour_blocks(blocks: np.ndarray, *, dxt1: bool) -> tuple[np.ndarray, np.ndarray]:
    """RGB (n, 16, 3) and DXT1 punch-through alpha (n, 16) for 8-byte colour blocks."""

    c0 = blocks[:, 0].astype(np.int32) | (blocks[:, 1].astype(np.int32) << 8)
    c1 = blocks[:, 2].astype(np.int32) | (blocks[:, 3].astype(np.int32) << 8)
    p0, p1 = _decode_565(c0), _decode_565(c1)
    four = (c0 > c1) | (not dxt1)
    four = four[:, None]
    p2 = np.where(four, (2 * p0 + p1) // 3, (p0 + p1) // 2)
    p3 = np.where(four, (p0 + 2 * p1) // 3, 0)
    palette = np.stack([p0, p1, p2, p3], axis=1)  # (n, 4, 3)
    bits = (blocks[:, 4:8].astype(np.uint32) << np.array([0, 8, 16, 24], dtype=np.uint32)).sum(axis=1)
    indices = (bits[:, None] >> (2 * np.arange(16, dtype=np.uint32))) & 3
    rgb = np.take_along_axis(palette, indices[..., None].astype(np.int64).repeat(3, axis=2), axis=1)
    alpha = np.where((~four) & (indices == 3), 0, 255)
    return rgb, alpha


def _dxt5_alpha(blocks: np.ndarray) -> np.ndarray:
    a0 = blocks[:, 0].astype(np.int32)[:, None]
    a1 = blocks[:, 1].astype(np.int32)[:, None]
    steps = np.arange(8)[None, :]
    eight = np.where(steps == 0, a0, np.where(steps == 1, a1, ((8 - steps) * a0 + (steps - 1) * a1) // 7))
    six = np.where(steps == 0, a0, np.where(steps == 1, a1, ((6 - steps) * a0 + (steps - 1) * a1) // 5))
    six = np.where(steps == 6, 0, np.where(steps == 7, 255, six))
    palette = np.where(a0 > a1, eight, six)
    bits = (blocks[:, 2:8].astype(np.uint64) << (8 * np.arange(6, dtype=np.uint64))).sum(axis=1)
    indices = (bits[:, None] >> (3 * np.arange(16, dtype=np.uint64))) & 7
    return np.take_along_axis(palette, indices.astype(np.int64), axis=1)


def _decode_dxt_numpy(payload: bytes, image_format: int, width: int, height: int) -> np.ndarray:
    """Pure-NumPy fallback DXT1/DXT3/DXT5 decoder returning RGBA uint8 ``(height, width, 4)``."""

    block_bytes = _BLOCK_BYTES[image_format]
    bw, bh = max(1, (width + 3) // 4), max(1, (height + 3) // 4)
    raw = np.frombuffer(payload, dtype=np.uint8, count=bw * bh * block_bytes).reshape(bw * bh, block_bytes)
    if image_format in (FORMAT_DXT1, FORMAT_DXT1_ONEBITALPHA):
        rgb, alpha = _colour_blocks(raw, dxt1=True)
    else:
        rgb, _ = _colour_blocks(raw[:, 8:], dxt1=False)
        if image_format == FORMAT_DXT3:
            nibbles = (raw[:, :8, None] >> np.array([0, 4], dtype=np.uint8)) & 0x0F
            alpha = nibbles.reshape(-1, 16).astype(np.int32) * 17
        else:
            alpha = _dxt5_alpha(raw[:, :8])
    rgba = np.concatenate([rgb, alpha[..., None]], axis=-1).astype(np.uint8)
    image = rgba.reshape(bh, bw, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(bh * 4, bw * 4, 4)
    return np.ascontiguousarray(image[:height, :width])


def decode_dxt(payload: bytes, image_format: int, width: int, height: int) -> np.ndarray:
    """Decode one DXT1/DXT3/DXT5 image to RGBA uint8 ``(height, width, 4)``."""

    block_bytes = _BLOCK_BYTES[image_format]
    bw, bh = max(1, (width + 3) // 4), max(1, (height + 3) // 4)
    needed = bw * bh * block_bytes
    if len(payload) < needed:
        raise ValueError(f"DXT payload too short: need {needed} bytes, got {len(payload)}")
    if _HAS_PIL_BCN and _PIL_Image is not None:
        bcn_mode = _PIL_BCN_MODE.get(image_format)
        if bcn_mode is not None:
            buf = payload if len(payload) == needed else memoryview(payload)[:needed]
            decoded = _PIL_Image.frombytes("RGBA", (bw * 4, bh * 4), buf, "bcn", (bcn_mode,))
            arr = np.array(decoded, dtype=np.uint8, copy=True)
            if arr.shape[0] == height and arr.shape[1] == width:
                return arr
            return np.ascontiguousarray(arr[:height, :width])
    return _decode_dxt_numpy(payload, image_format, width, height)


def read_vtf_mip(data: bytes, *, min_size: int = 1, max_size: int | None = None) -> np.ndarray:
    """Return the largest mip with ``min(w, h) >= min_size`` and ``max(w, h) <= max_size`` as RGBA uint8."""

    header = read_header(data)
    if header.flags & _FLAG_ENVMAP:
        raise VTFError("cube-map VTFs are not supported")
    offset = _highres_data_offset(data, header)
    images = header.frames * header.depth
    chosen: tuple[int, int, int] | None = None
    for mip in range(header.mip_count - 1, -1, -1):  # smallest first
        w, h = max(1, header.width >> mip), max(1, header.height >> mip)
        size = image_bytes(header.image_format, w, h)
        fits = min(w, h) >= min_size and (max_size is None or max(w, h) <= max_size)
        if fits or chosen is None:
            chosen = (offset, w, h)
        offset += size * images
    if offset > len(data):
        raise VTFError("truncated VTF image data")
    start, w, h = chosen
    payload = data[start:start + image_bytes(header.image_format, w, h)]
    if header.image_format in _BLOCK_BYTES:
        return decode_dxt(payload, header.image_format, w, h)
    channels, order = _UNCOMPRESSED[header.image_format]
    pixels = np.frombuffer(payload, dtype=np.uint8).reshape(h, w, channels)
    out = np.full((h, w, 4), 255, dtype=np.uint8)
    for target, source in enumerate(order):
        if source is not None:
            out[..., target] = pixels[..., source]
    return out


__all__ = ["VTFError", "VTFHeader", "decode_dxt", "image_bytes", "read_header", "read_vtf_mip"]
