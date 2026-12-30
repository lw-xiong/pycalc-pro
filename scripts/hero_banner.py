#!/usr/bin/env python3
"""Render the 1600x520 PyCalc Pro README banner (docs/assets/banner.png)."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, S = 1600, 520, 2
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "banner.png"

BG = (8, 10, 15)
INK = (244, 245, 247)
MUTED = (140, 150, 168)
DIM = (86, 95, 112)
ORANGE = (224, 108, 79)
GREEN = (63, 185, 80)
PANEL = (13, 17, 23)
BORDER = (42, 50, 63)

_MONO_CANDIDATES = [
    "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-ExtraBold.ttf",
    "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono-Bold.ttf",
]
_MONO_REG = [
    "/usr/share/fonts/TTF/JetBrainsMonoNerdFont-Regular.ttf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
]
_F = {}


def _pick(cands):
    for c in cands:
        if Path(c).exists():
            return c
    raise SystemExit("no mono font found")


MONO_B = _pick(_MONO_CANDIDATES)
MONO_R = _pick(_MONO_REG)


def font(path, size):
    key = (path, size)
    if key not in _F:
        _F[key] = ImageFont.truetype(path, int(size * S))
    return _F[key]


def T(d, x, y, text, path, size, fill, anchor="la"):
    d.text((int(x * S), int(y * S)), text, font=font(path, size), fill=fill, anchor=anchor)


def line(d, pts, fill, width=1):
    d.line([(int(x * S), int(y * S)) for x, y in pts], fill=fill, width=max(1, int(width * S)))


def round_rect(d, box, r, fill=None, outline=None, width=1):
    x0, y0, x1, y1 = [int(v * S) for v in box]
    d.rounded_rectangle([x0, y0, x1, y1], radius=int(r * S), fill=fill, outline=outline, width=max(1, int(width * S)))


def render():
    img = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(img)

    # blueprint grid
    for x in range(0, W + 1, 40):
        line(d, [(x, 0), (x, H)], (12, 15, 21) if (x // 40) % 4 else (16, 20, 28))
    for y in range(0, H + 1, 40):
        line(d, [(0, y), (W, y)], (12, 15, 21) if (y // 40) % 4 else (16, 20, 28))

    # warm corner glow accents
    for i in range(90):
        a = (90 - i) / 90
        line(d, [(0, H - i * 2), (int(180 * a), H - i * 2)], (BG[0] + int((ORANGE[0] - BG[0]) * a * 0.18), BG[1] + int((ORANGE[1] - BG[1]) * a * 0.06), BG[2]), 2)

    # corner registration crosses
    for cx, cy in [(56, 52), (W - 56, 52), (56, H - 52), (W - 56, H - 52)]:
        line(d, [(cx - 9, cy), (cx + 9, cy)], ORANGE, 1.5)
        line(d, [(cx, cy - 9), (cx, cy + 9)], ORANGE, 1.5)

    # left: title block
    T(d, 78, 108, "EXACT MATH FOR SMALL MODELS", MONO_B, 17, ORANGE)
    T(d, 74, 142, "PyCalc Pro", MONO_B, 82, INK)
    T(d, 78, 258, "One tool call. Exact values, not good guesses.", MONO_R, 21, MUTED)
    T(d, 78, 292, "3.0.0  ·  stdlib-only Python  ·  MIT", MONO_R, 17, DIM)

    # bottom-left proof line
    line(d, [(78, 374), (78, 374)], ORANGE)
    for i, (label, val) in enumerate([("ARITHMETIC", "25/25"), ("TOOL LATENCY", "0.02 ms"), ("IMPORT", "~30 ms"), ("DEPS", "0")]):
        x = 78 + i * 190
        T(d, x, 356, label, MONO_R, 12, DIM)
        T(d, x, 378, val, MONO_B, 24, INK if i else ORANGE)

    # right: terminal card
    tx0, ty0, tx1, ty1 = 1010, 96, 1540, 424
    round_rect(d, (tx0, ty0, tx1, ty1), 14, fill=PANEL, outline=BORDER, width=1.5)
    for i, c in enumerate([(248, 81, 73), (210, 153, 34), (63, 185, 80)]):
        d.ellipse([int((tx0 + 20 + i * 18) * S), int((ty0 + 16) * S), int((tx0 + 30 + i * 18) * S), int((ty0 + 26) * S)], fill=c)
    T(d, tx0 + 270, ty0 + 15, "llama-server  ·  tools=[calc]", MONO_R, 12, DIM)

    lines = [
        ("you", "What is 770562 * 3241?", INK),
        ("tool", 'calc{"op":"eval", ...}', MUTED),
        ("calc", "2497391442", ORANGE),
        ("you", "0.1 + 0.2", INK),
        ("calc", "0.3", ORANGE),
        ("you", "convert(100 km/h, m/s)", INK),
        ("calc", "250/9", ORANGE),
    ]
    y = ty0 + 54
    for who, text, col in lines:
        T(d, tx0 + 22, y, f"{who:<5}", MONO_R, 14, GREEN if who == "calc" else DIM)
        T(d, tx0 + 82, y, text, MONO_B if col == ORANGE else MONO_R, 16, col)
        y += 30
    line(d, [(tx0 + 22, ty1 - 72), (tx1 - 22, ty1 - 72)], BORDER, 1)
    T(d, tx0 + 22, ty1 - 58, "base 51%  →  +calc 90%  (Qwen3.5-2B, n=100)", MONO_B, 15, GREEN)
    T(d, tx0 + 22, ty1 - 32, "pip install pycalc-pro", MONO_R, 14, MUTED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    img.resize((W, H), Image.Resampling.LANCZOS).save(OUT, optimize=True)
    print(f"wrote {OUT} ({W}x{H})")


if __name__ == "__main__":
    render()
