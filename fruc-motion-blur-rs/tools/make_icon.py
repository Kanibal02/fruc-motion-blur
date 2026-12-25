"""Writes crates/gui/assets/icon.ico from icon.svg next to it.

Usage: python tools/make_icon.py   (needs Pillow and Microsoft Edge, which draws the SVG)

Sizes up to 128 are stored as 32-bit BMP (build.rs reads the 128 one for the window icon), 256 as
PNG. Up to 24 pixels the play triangle is drawn larger, so it stays clear.
"""

import io
import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

ASSETS = Path(__file__).resolve().parent.parent / "crates" / "gui" / "assets"
EDGE = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft/Edge/Application/msedge.exe"
SIZES = [16, 20, 24, 32, 40, 48, 64, 128, 256]
SMALL = 24


def draw(svg: str) -> Image.Image:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        d = Path(d)
        (d / "i.svg").write_text(svg, encoding="utf-8")
        (d / "i.html").write_text(
            "<style>body{margin:0}img{display:block}</style><img src=i.svg width=1024 height=1024>"
        )
        subprocess.run(
            [EDGE, "--headless=new", "--disable-gpu", f"--user-data-dir={d / 'edge'}",
             "--default-background-color=00000000", "--window-size=1024,1024", "--hide-scrollbars",
             f"--screenshot={d / 'i.png'}", (d / "i.html").as_uri()],
            check=True, capture_output=True, timeout=60)
        return Image.open(d / "i.png").convert("RGBA").copy()


def bmp(im: Image.Image) -> bytes:
    n = im.width
    rows = [im.crop((0, y, n, y + 1)).tobytes("raw", "BGRA") for y in reversed(range(n))]
    mask = bytes(((n + 31) // 32 * 4) * n)
    head = struct.pack("<IiiHHIIiiII", 40, n, 2 * n, 1, 32, 0, 0, 0, 0, 0, 0)
    return head + b"".join(rows) + mask


def main() -> None:
    svg = (ASSETS / "icon.svg").read_text(encoding="utf-8")
    big = draw(svg)
    # the play triangle is the last group: 30 % larger around the middle
    larger, n = re.subn(r'<g transform="translate\(-26 0\)">',
                        '<g transform="translate(128 128) scale(1.3) translate(-154 -128)">', svg)
    assert n == 1, "the play triangle's group moved: adapt make_icon.py"
    small = draw(larger)
    images = []
    for n in SIZES:
        im = (small if n <= SMALL else big).resize((n, n), Image.Resampling.LANCZOS, reducing_gap=3)
        if n == 256:
            out = io.BytesIO()
            im.save(out, "PNG", optimize=True)
            images.append((n, out.getvalue()))
        else:
            images.append((n, bmp(im)))
    head = struct.pack("<HHH", 0, 1, len(images))
    at = 6 + 16 * len(images)
    body = b""
    for n, data in images:
        head += struct.pack("<BBBBHHII", n % 256, n % 256, 0, 0, 1, 32, len(data), at + len(body))
        body += data
    (ASSETS / "icon.ico").write_bytes(head + body)
    print("icon.ico:", len(head + body), "bytes")


if __name__ == "__main__":
    main()
