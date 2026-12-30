#!/usr/bin/env python3
"""Render docs/assets/hero-film.mp4: a 13 s terminal demo of the calc tool."""

import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS, DUR = 1280, 720, 24, 13.0
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "hero-film.mp4"
BG = (8, 10, 15)
PANEL = (13, 17, 23)
INK = (244, 245, 247)
MUTED = (140, 150, 168)
DIM = (86, 95, 112)
ORANGE = (224, 108, 79)
GREEN = (63, 185, 80)
BORDER = (42, 50, 63)

MONO_B = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-ExtraBold.ttf"
MONO_R = "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf"
if not Path(MONO_B).exists():
    MONO_B = "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf"
if not Path(MONO_R).exists():
    MONO_R = "/usr/share/fonts/TTF/DejaVuSansMono.ttf"


def F(path, size):
    return ImageFont.truetype(path, size)


def frame(t: float) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    # grid
    for x in range(0, W, 40):
        d.line([(x, 0), (x, H)], fill=(13, 16, 23) if (x // 40) % 4 else (18, 22, 30))
    for y in range(0, H, 40):
        d.line([(0, y), (W, y)], fill=(13, 16, 23) if (y // 40) % 4 else (18, 22, 30))

    # terminal card
    x0, y0, x1, y1 = 150, 120, W - 150, H - 120
    d.rounded_rectangle([x0, y0, x1, y1], radius=16, fill=PANEL, outline=BORDER, width=2)
    for i, c in enumerate([(248, 81, 73), (210, 153, 34), (63, 185, 80)]):
        d.ellipse([x0 + 22 + i * 20, y0 + 18, x0 + 32 + i * 20, y0 + 28], fill=c)
    d.text((x0 + 270, y0 + 17), "llama-server  ·  tools=[calc]", font=F(MONO_R, 15), fill=DIM)

    def line(y, who, text, col, shown=None):
        s = text if shown is None else text[:shown]
        d.text((x0 + 26, y), f"{who:<5}", font=F(MONO_R, 17), fill=GREEN if who == "calc" else DIM)
        d.text((x0 + 118, y), s, font=F(MONO_B if col == ORANGE else MONO_R, 19), fill=col)

    # beat 1: title
    if t < 2.2:
        d.text((x0 + 26, y0 + 96), "PyCalc Pro 3.0", font=F(MONO_B, 58), fill=INK)
        d.text((x0 + 26, y0 + 176), "Exact math for small models.", font=F(MONO_R, 26), fill=ORANGE)
        d.text((x0 + 26, y0 + 224), "pip install pycalc-pro", font=F(MONO_R, 20), fill=MUTED)
        return img

    # beat 2+: conversation lines appearing over time
    rows = [
        (2.2, "you", "What is 770562 * 3241?", INK, 2.2),
        (3.6, "tool", 'calc{op:"eval", expression:"770562 * 3241"}', MUTED, 3.6),
        (5.2, "calc", "2497391442   exact", ORANGE, 5.2),
        (6.6, "you", "0.1 + 0.2", INK, 6.6),
        (7.6, "calc", "0.3   exact", ORANGE, 7.6),
        (8.6, "you", "convert(100 km/h, m/s)", INK, 8.6),
        (9.6, "calc", "250/9   (27.777…)", ORANGE, 9.6),
    ]
    y = y0 + 74
    for t0, who, text, col, ttype in rows:
        if t >= t0:
            n = int((t - ttype) * 55) + 1
            line(y, who, text, col, min(len(text), n))
        y += 42

    if t >= 10.8:
        d.line([(x0 + 26, y1 - 108), (x1 - 26, y1 - 108)], fill=BORDER, width=1)
        d.text((x0 + 26, y1 - 90), "base 34–60%  →  +calc 63–93%   (4 models, n=100 each)", font=F(MONO_B, 22), fill=GREEN)
        d.text((x0 + 26, y1 - 52), "one tool call  ·  stdlib-only  ·  MIT", font=F(MONO_R, 18), fill=MUTED)
    return img


def main():
    tmp = Path(tempfile.mkdtemp(prefix="pycalc-film-"))
    try:
        n = int(FPS * DUR)
        for i in range(n):
            frame(i / FPS).save(tmp / f"f{i:04d}.png")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(tmp / "f%04d.png"),
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26", "-movflags", "+faststart", str(OUT)],
            check=True,
        )
        print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
