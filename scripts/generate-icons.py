#!/usr/bin/env python3
"""Generates the PWA / home-screen icons from the same design as the Android
launcher icon (face outline + mint smile + swap arrows on deep navy).

PNG icons are generated rather than stored in git (the repo push flow is
text-only); the GitHub Pages workflow runs this script before deploying.
Requires Pillow:  pip install pillow
"""
import math
import os
from PIL import Image, ImageDraw

OUT = os.path.join(os.path.dirname(__file__), "..", "icons")
NAVY = (11, 31, 42)
GLOW = (18, 59, 58)
WHITE = (255, 255, 255)
MINT = (16, 185, 129)


def draw_icon(size: int, maskable: bool = False) -> Image.Image:
    # Draw at 4x then downscale for smooth edges.
    scale = 4
    s = size * scale
    img = Image.new("RGB", (s, s), NAVY)
    d = ImageDraw.Draw(img)
    cx = cy = s / 2
    # Maskable icons keep artwork inside the central safe zone.
    unit = s / (108 if not maskable else 132)
    def X(v): return cx + (v - 54) * unit
    def Y(v): return cy + (v - 54) * unit
    def W(v): return max(1, int(v * unit))

    # Soft glow behind the face
    r = 34 * unit
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=GLOW)

    # Swap arrows circling the face
    bbox = [X(21), Y(21), X(87), Y(87)]
    d.arc(bbox, start=-55, end=55, fill=MINT, width=W(5))
    d.arc(bbox, start=125, end=235, fill=MINT, width=W(5))
    # Arrowheads
    d.polygon([(X(87), Y(63)), (X(87), Y(50)), (X(76), Y(57))], fill=MINT)
    d.polygon([(X(21), Y(45)), (X(21), Y(58)), (X(32), Y(51))], fill=MINT)

    # Face outline
    d.ellipse([X(34), Y(28), X(74), Y(80)], outline=WHITE, width=W(5))
    # Eyes
    for ex in (46, 62):
        r = 3.2 * unit
        d.ellipse([X(ex) - r, Y(47) - r, X(ex) + r, Y(47) + r], fill=WHITE)
    # Smile
    d.arc([X(43), Y(52), X(65), Y(72)], start=25, end=155, fill=MINT, width=W(4.5))

    return img.resize((size, size), Image.LANCZOS)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    targets = [
        ("icon-192.png", 192, False),
        ("icon-512.png", 512, False),
        ("icon-maskable-512.png", 512, True),
        ("apple-touch-icon.png", 180, False),
    ]
    for name, size, maskable in targets:
        path = os.path.join(OUT, name)
        draw_icon(size, maskable).save(path)
        print("wrote", path)


if __name__ == "__main__":
    main()
