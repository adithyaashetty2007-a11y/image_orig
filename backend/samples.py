"""Built-in high-texture offline demo images for instant hackathon demos & automated tests."""

from __future__ import annotations

import io
import math
import random

from PIL import Image, ImageDraw, ImageFont


def _font(size: int):
    for p in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _make_sahyadri_scene() -> bytes:
    """Rich outdoor hills + architecture + signage scene with abundant local texture/keypoints."""
    w, h = 960, 640
    img = Image.new("RGB", (w, h), (95, 148, 206))
    draw = ImageDraw.Draw(img)
    rng = random.Random(42)

    # Sky gradient
    for y in range(280):
        t = y / 280.0
        col = (int(62 + 125 * t), int(112 + 100 * t), int(188 + 52 * t))
        draw.line([(0, y), (w, y)], fill=col)

    # Layered clouds with textured edges
    for cx, cy, r in [(190, 95, 42), (245, 92, 50), (305, 102, 34), (660, 118, 46), (725, 112, 56), (788, 126, 36)]:
        draw.ellipse([cx - r, cy - r // 2, cx + r, cy + r // 2], fill=(244, 246, 250))

    # Sun
    draw.ellipse([810, 42, 886, 118], fill=(255, 224, 130))

    # Sahyadri mountain ridges
    ridges = [
        ([(0, 290), (140, 175), (275, 235), (440, 148), (610, 220), (770, 165), (960, 250), (960, 640), (0, 640)], (44, 88, 76)),
        ([(0, 340), (185, 230), (365, 300), (540, 215), (720, 290), (880, 225), (960, 295), (960, 640), (0, 640)], (36, 108, 72)),
        ([(0, 400), (160, 340), (320, 372), (520, 325), (710, 368), (960, 330), (960, 640), (0, 640)], (58, 126, 68)),
    ]
    for poly, col in ridges:
        draw.polygon(poly, fill=col)

    # Stone lookout fortress / tower on ridge
    draw.rectangle([140, 285, 270, 420], fill=(176, 152, 126), outline=(92, 74, 58), width=3)
    for bx in range(140, 270, 26):
        draw.rectangle([bx, 268, bx + 16, 285], fill=(158, 134, 108), outline=(92, 74, 58), width=2)
    for row in range(295, 415, 22):
        offset = 12 if ((row // 22) % 2) else 0
        for col_x in range(140 + offset, 265, 30):
            draw.rectangle([col_x, row, min(268, col_x + 26), row + 18], outline=(112, 92, 74), width=1)
    draw.rounded_rectangle([182, 348, 228, 420], radius=22, fill=(48, 36, 30))

    # Foreground road & market plaza
    draw.rectangle([0, 425, w, h], fill=(78, 86, 94))
    draw.polygon([(260, 425), (690, 425), (960, 640), (0, 640)], fill=(104, 108, 116))
    for i in range(6):
        y = 445 + i * 32
        draw.rectangle([w // 2 - 6 - i * 2, y, w // 2 + 6 + i * 2, y + 18], fill=(242, 208, 72))

    # Market stalls & banners (high contrast features)
    stalls = [(320, 355, (204, 64, 54)), (485, 348, (46, 118, 204)), (665, 360, (226, 148, 38))]
    for sx, sy, scol in stalls:
        draw.rectangle([sx, sy + 28, sx + 128, sy + 115], fill=(232, 224, 210), outline=(72, 62, 54), width=2)
        draw.polygon([(sx - 12, sy + 32), (sx + 64, sy - 6), (sx + 140, sy + 32)], fill=scol)
        for stripe in range(0, 130, 22):
            draw.line([(sx + stripe, sy + 32), (sx + 64, sy - 4)], fill=(255, 255, 255), width=3)
        draw.rectangle([sx + 18, sy + 52, sx + 108, sy + 95], fill=(64, 72, 86))

    # Signboard
    draw.rectangle([38, 455, 265, 575], fill=(245, 240, 225), outline=(36, 48, 66), width=5)
    draw.rectangle([48, 465, 255, 502], fill=(28, 72, 118))
    draw.text((62, 472), "SAHYADRI VISTA", fill=(255, 255, 255), font=_font(22))
    draw.text((62, 512), "ELEV: 1,420 M", fill=(32, 36, 44), font=_font(20))
    draw.text((62, 540), "GATE #07 • 2026", fill=(90, 96, 106), font=_font(18))

    # Trees & textured foliage
    for tx, ty, tr in [(82, 390, 38), (112, 370, 32), (835, 395, 42), (890, 375, 46), (860, 445, 36)]:
        draw.rectangle([tx - 7, ty + 18, tx + 7, ty + 78], fill=(92, 62, 38))
        for _ in range(18):
            ox = rng.randint(-tr // 2, tr // 2)
            oy = rng.randint(-tr // 2, tr // 2)
            rr = rng.randint(10, 22)
            g = rng.randint(98, 165)
            draw.ellipse([tx + ox - rr, ty + oy - rr, tx + ox + rr, ty + oy + rr], fill=(32, g, 48))

    # Add fine deterministic grain/texture so keypoints are super realistic
    for _ in range(550):
        px = rng.randint(0, w - 1)
        py = rng.randint(160, h - 1)
        d = rng.randint(2, 5)
        shade = rng.randint(18, 235)
        draw.ellipse([px, py, px + d, py + d], fill=(shade, shade, min(255, shade + 10)))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_press_bulletin() -> bytes:
    """High-contrast press bulletin / document scene ideal for testing text/number edit localization."""
    w, h = 960, 640
    img = Image.new("RGB", (w, h), (238, 235, 226))
    draw = ImageDraw.Draw(img)
    rng = random.Random(99)

    # Wooden desk border
    draw.rectangle([0, 0, w, h], fill=(104, 72, 48))
    for y in range(0, h, 14):
        shade = rng.randint(-8, 8)
        draw.line([(0, y), (w, y)], fill=(104 + shade, 72 + shade, 48 + shade), width=3)

    # Paper card
    draw.rectangle([72, 52, w - 72, h - 52], fill=(252, 250, 245), outline=(44, 52, 64), width=3)
    draw.rectangle([72, 52, w - 72, 144], fill=(22, 46, 84))
    draw.text((112, 74), "CITY TRANSIT PUBLIC NOTICE", fill=(255, 255, 255), font=_font(36))
    draw.text((112, 118), "OFFICIAL PRESS BULLETIN  •  REF #CT-2026-114", fill=(186, 210, 245), font=_font(18))

    # Emblem
    draw.ellipse([760, 72, 836, 128], fill=(242, 188, 62), outline=(255, 255, 255), width=3)
    draw.text((778, 88), "EG", fill=(22, 46, 84), font=_font(28))

    # Structured blocks + grid
    draw.text((112, 178), "ROUTE 14 FARE UPDATE:", fill=(24, 32, 48), font=_font(28))
    draw.rounded_rectangle([112, 224, 430, 328], radius=10, fill=(232, 242, 255), outline=(40, 100, 186), width=3)
    draw.text((140, 246), "NEW FARE: Rs. 25", fill=(22, 62, 128), font=_font(34))
    draw.text((140, 290), "Effective: Jan 15, 2027", fill=(70, 88, 116), font=_font(19))

    # Bar chart graphic (adds great texture + visual meaning)
    draw.rectangle([485, 216, 848, 415], fill=(246, 248, 252), outline=(180, 192, 212), width=2)
    draw.text((505, 228), "Daily Ridership (thousands)", fill=(50, 62, 82), font=_font(18))
    bars = [("MON", 85, (58, 124, 212)), ("TUE", 112, (58, 124, 212)), ("WED", 136, (44, 168, 112)), ("THU", 98, (58, 124, 212)), ("FRI", 148, (226, 138, 42))]
    for i, (lbl, bh, bcol) in enumerate(bars):
        bx = 515 + i * 64
        draw.rectangle([bx, 382 - bh, bx + 42, 382], fill=bcol)
        draw.text((bx + 2, 388), lbl, fill=(62, 72, 88), font=_font(14))

    # Lines of body text
    for i, line in enumerate([
        "• Evening express buses will operate every 12 minutes.",
        "• Student pass holders receive a 40% monthly discount.",
        "• Station QR validators verified across all 18 stops.",
        "• Verified public statement — signed by City Desk.",
    ]):
        draw.text((112, 368 + i * 38), line, fill=(44, 52, 64), font=_font(20))

    # Decorative stamp + corner ticks
    draw.ellipse([700, 448, 836, 560], outline=(196, 58, 52), width=5)
    draw.text((728, 492), "SIGNED", fill=(196, 58, 52), font=_font(24))
    draw.rectangle([112, 535, 620, 558], fill=(224, 228, 236))
    for k in range(116, 616, 16):
        h_bar = 18 if (k % 32 == 0) else 10
        draw.rectangle([k, 540, k + 8, 540 + h_bar], fill=(40, 48, 60))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_unrelated_city_night() -> bytes:
    """Visually distinct city skyline at night (for Unknown + Watermark Transplant Attack demos)."""
    w, h = 960, 640
    img = Image.new("RGB", (w, h), (16, 20, 42))
    draw = ImageDraw.Draw(img)
    rng = random.Random(777)

    for y in range(h):
        t = y / h
        draw.line([(0, y), (w, y)], fill=(int(18 + 68 * t), int(16 + 34 * t), int(48 + 72 * (1 - t))))

    for _ in range(140):
        sx, sy = rng.randint(0, w), rng.randint(0, 260)
        br = rng.randint(155, 255)
        draw.ellipse([sx, sy, sx + 2, sy + 2], fill=(br, br, br))

    # Crescent moon
    draw.ellipse([120, 68, 206, 154], fill=(252, 232, 168))
    draw.ellipse([146, 60, 230, 146], fill=(24, 22, 54))

    # Buildings + glowing windows
    x = 0
    while x < w:
        bw = rng.randint(58, 108)
        bh = rng.randint(180, 420)
        by = h - 110 - bh
        body = (rng.randint(24, 48), rng.randint(28, 52), rng.randint(52, 86))
        draw.rectangle([x, by, x + bw, h - 110], fill=body, outline=(12, 16, 30), width=2)
        for wy in range(by + 18, h - 130, 22):
            for wx in range(x + 10, x + bw - 14, 18):
                if rng.random() > 0.35:
                    col = rng.choice([(255, 220, 118), (112, 220, 255), (255, 130, 185)])
                    draw.rectangle([wx, wy, wx + 9, wy + 12], fill=col)
        x += bw - 4

    # Water reflections
    draw.rectangle([0, h - 110, w, h], fill=(22, 26, 56))
    for i in range(95):
        ry = h - 104 + int(i * 1.05)
        rx = rng.randint(0, w - 80)
        rw = rng.randint(24, 86)
        col = rng.choice([(220, 185, 92), (92, 182, 225), (210, 92, 152)])
        draw.line([(rx, ry), (rx + rw, ry)], fill=col, width=2)

    draw.text((38, 582), "UNRELATED NIGHT SCENE  •  NOT SIGNED", fill=(215, 224, 244), font=_font(22))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


SAMPLES = {
    "sahyadri_scene": {
        "title": "Sahyadri Lookout (Field Photo)",
        "description": "High-texture outdoor scene with ridge, fort, market stalls, and signboard.",
        "builder": _make_sahyadri_scene,
    },
    "press_bulletin": {
        "title": "City Transit Notice (Document)",
        "description": "Structured notice with numbers, chart, and stamp — great for edit detection.",
        "builder": _make_press_bulletin,
    },
    "unrelated_night": {
        "title": "City Night Skyline (Unrelated)",
        "description": "Distinct scene ideal for testing Unknown verdicts and Watermark Transplant attacks.",
        "builder": _make_unrelated_city_night,
    },
}


def get_sample_bytes(sample_id: str) -> bytes:
    if sample_id not in SAMPLES:
        raise KeyError(sample_id)
    return SAMPLES[sample_id]["builder"]()
