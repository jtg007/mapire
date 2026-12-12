"""Generate a crisp multi-resolution Windows ``.ico`` from ``ui.branding.mapire_pixmap``."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_OUTPUT = PROJECT_ROOT / "packaging" / "windows" / "mapire.ico"
ICON_SIZES: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256)


def generate_windows_icon(output_path: Path = DEFAULT_OUTPUT) -> Path:
    """Render the Mapire brand emblem to a multi-size ``.ico`` file."""

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    from PIL import Image
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtWidgets import QApplication

    from ui.branding import mapire_pixmap

    _app = QApplication.instance() or QApplication([sys.argv[0]])

    images: list[Image.Image] = []
    for size in ICON_SIZES:
        pixmap = mapire_pixmap(size)
        qimage = pixmap.toImage()
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        qimage.save(buf, "PNG")
        raw = bytes(buf.data())
        buf.close()

        import io

        with Image.open(io.BytesIO(raw)) as decoded:
            pil_img = decoded.convert("RGBA")
        if pil_img.size != (size, size):
            pil_img = pil_img.resize((size, size), Image.Resampling.LANCZOS)
        images.append(pil_img)

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Pillow writes all provided sizes when largest is the base image and smaller
    # ones are passed via append_images.
    largest = images[-1]
    extras = list(reversed(images[:-1]))
    largest.save(
        target,
        format="ICO",
        sizes=[(img.width, img.height) for img in images],
        append_images=extras,
    )
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Mapire Windows .ico from ui/branding.py")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Output .ico path (default: {DEFAULT_OUTPUT})",
    )
    args = parser.parse_args(argv)
    out = generate_windows_icon(args.output)
    print(f"Generated Windows icon: {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
