"""Transformation simulator (Transform Lab) + attack generators for live demos & testing."""

from __future__ import annotations

import io
import json
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, PngImagePlugin

from crypto_log import MANIFEST_PNG_KEY
from watermark import embed_watermark


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_pil(img_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def read_png_manifest(raw_bytes: bytes) -> dict[str, Any] | None:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            raw_json = im.info.get(MANIFEST_PNG_KEY)
            if not raw_json:
                return None
            return json.loads(raw_json)
    except Exception:
        return None


def encode_png_with_manifest(img_bgr: np.ndarray, manifest: dict[str, Any] | None) -> bytes:
    pil = bgr_to_pil(img_bgr)
    buf = io.BytesIO()
    if manifest is not None:
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text(MANIFEST_PNG_KEY, json.dumps(manifest, separators=(",", ":")))
        pil.save(buf, format="PNG", pnginfo=pnginfo, optimize=False)
    else:
        pil.save(buf, format="PNG")
    return buf.getvalue()


def apply_single_transform(raw_bytes: bytes, step: dict[str, Any]) -> tuple[bytes, str]:
    """Apply a single named transformation; returns (new_bytes, summary_text)."""
    kind = step.get("type", "")
    params = step.get("params") or {}

    if kind == "strip_metadata":
        with Image.open(io.BytesIO(raw_bytes)) as im:
            clean = im.convert("RGB")
            buf = io.BytesIO()
            clean.save(buf, format="PNG")
            return buf.getvalue(), "Stripped all PNG/EXIF metadata & manifest chunks"

    if kind == "jpeg_compress":
        quality = int(np.clip(params.get("quality", 30), 10, 95))
        with Image.open(io.BytesIO(raw_bytes)) as im:
            buf = io.BytesIO()
            im.convert("RGB").save(buf, format="JPEG", quality=quality)
            return buf.getvalue(), f"Re-encoded as JPEG (quality={quality}) — metadata stripped"

    if kind == "resize":
        scale = float(np.clip(params.get("scale", 0.55), 0.15, 1.5))
        with Image.open(io.BytesIO(raw_bytes)) as im:
            nw = max(64, int(im.width * scale))
            nh = max(64, int(im.height * scale))
            out = im.convert("RGB").resize((nw, nh), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            out.save(buf, format="PNG")
            return buf.getvalue(), f"Resized to {nw}x{nh} ({int(scale * 100)}%)"

    if kind == "crop":
        keep = float(np.clip(params.get("keep", 0.6), 0.12, 0.95))
        pos = str(params.get("position", "center"))
        with Image.open(io.BytesIO(raw_bytes)) as im:
            w, h = im.size
            cw = max(48, int(w * keep))
            ch = max(48, int(h * keep))
            if pos == "top_left":
                x0, y0 = 0, 0
            elif pos == "bottom_right":
                x0, y0 = w - cw, h - ch
            elif pos == "top_right":
                x0, y0 = w - cw, 0
            elif pos == "bottom_left":
                x0, y0 = 0, h - ch
            else:
                x0, y0 = (w - cw) // 2, (h - ch) // 2
            out = im.convert("RGB").crop((x0, y0, x0 + cw, y0 + ch))
            buf = io.BytesIO()
            out.save(buf, format="PNG")
            return buf.getvalue(), f"Cropped to {int(keep * 100)}% ({pos}, {cw}x{ch})"

    if kind == "screenshot_frame":
        with Image.open(io.BytesIO(raw_bytes)) as im:
            photo = im.convert("RGB")
            pw, ph = photo.size
            pad = max(20, int(pw * 0.04))
            top_bar = max(68, int(ph * 0.13))
            bot_bar = max(72, int(ph * 0.14))
            cw, ch = pw + pad * 2, ph + top_bar + bot_bar
            canvas = Image.new("RGB", (cw, ch), (18, 22, 30))
            draw = ImageDraw.Draw(canvas)
            # Status bar + social post header
            f_sm = _load_font(max(14, int(cw * 0.025)))
            f_md = _load_font(max(16, int(cw * 0.03)))
            draw.text((pad, int(top_bar * 0.16)), "9:41  •  5G", fill=(210, 218, 232), font=f_sm)
            draw.text((cw - pad - 90, int(top_bar * 0.16)), "100% ▮", fill=(210, 218, 232), font=f_sm)
            draw.ellipse([pad, int(top_bar * 0.48), pad + 26, int(top_bar * 0.48) + 26], fill=(64, 156, 255))
            draw.text((pad + 36, int(top_bar * 0.5)), "@forwarded_chat  •  2m ago", fill=(240, 244, 250), font=f_md)
            canvas.paste(photo, (pad, top_bar))
            # Action footer
            draw.text((pad, top_bar + ph + int(bot_bar * 0.3)), "♡ 4.2k     💬 318     ↗ Forwarded many times", fill=(180, 192, 210), font=f_sm)
            buf = io.BytesIO()
            canvas.save(buf, format="PNG")
            return buf.getvalue(), "Wrapped inside simulated phone/social screenshot UI"

    if kind == "perspective_tilt":
        angle = float(np.clip(params.get("angle", 14.0), 4.0, 48.0))
        with Image.open(io.BytesIO(raw_bytes)) as im:
            bgr = pil_to_bgr(im)
            h, w = bgr.shape[:2]
            frac = np.tan(np.deg2rad(angle)) * 0.38
            src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
            dst = np.float32([
                [w * frac * 0.85, h * frac * 0.45],
                [w * (1.0 - frac * 0.25), h * frac * 0.15],
                [w * (1.0 - frac * 0.65), h * (1.0 - frac * 0.35)],
                [w * frac * 0.2, h * (1.0 - frac * 0.15)],
            ])
            M = cv2.getPerspectiveTransform(src, dst)
            warped = cv2.warpPerspective(bgr, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(15, 18, 24))
            # Subtle screen glare gradient + faint moiré ripple
            yy, xx = np.mgrid[0:h, 0:w]
            glare = np.exp(-(((xx - w * 0.28) ** 2 + (yy - h * 0.22) ** 2) / (2 * (max(w, h) * 0.45) ** 2)))
            moire = 3.5 * np.sin(xx * 0.55) * np.sin(yy * 0.55)
            out = np.clip(warped.astype(np.float32) + glare[:, :, None] * 26.0 + moire[:, :, None], 0, 255).astype(np.uint8)
            buf = io.BytesIO()
            bgr_to_pil(out).save(buf, format="PNG")
            return buf.getvalue(), f"Simulated screen-filming ({angle:.0f}° tilt + subtle glare & moiré)"

    if kind == "rotate":
        angle = float(np.clip(params.get("angle", 6.0), -45.0, 45.0))
        with Image.open(io.BytesIO(raw_bytes)) as im:
            out = im.convert("RGB").rotate(angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=(20, 24, 30))
            buf = io.BytesIO()
            out.save(buf, format="PNG")
            return buf.getvalue(), f"Rotated by {angle:.1f}°"

    if kind == "brightness_contrast":
        b = float(np.clip(params.get("brightness", 1.18), 0.4, 1.8))
        c = float(np.clip(params.get("contrast", 1.15), 0.4, 1.8))
        with Image.open(io.BytesIO(raw_bytes)) as im:
            out = ImageEnhance.Brightness(im.convert("RGB")).enhance(b)
            out = ImageEnhance.Contrast(out).enhance(c)
            buf = io.BytesIO()
            out.save(buf, format="PNG")
            return buf.getvalue(), f"Adjusted brightness={b:.2f}x, contrast={c:.2f}x"

    if kind == "blur":
        radius = float(np.clip(params.get("radius", 1.4), 0.3, 12.0))
        with Image.open(io.BytesIO(raw_bytes)) as im:
            out = im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=radius))
            buf = io.BytesIO()
            out.save(buf, format="PNG")
            return buf.getvalue(), f"Applied Gaussian blur (radius={radius:.1f}px)"

    if kind == "add_text_overlay":
        text = str(params.get("text", "BREAKING: FAKE CLAIM"))
        with Image.open(io.BytesIO(raw_bytes)) as im:
            out = im.convert("RGB")
            draw = ImageDraw.Draw(out)
            w, h = out.size
            bar_h = max(44, int(h * 0.14))
            y0 = int(h * 0.43)
            draw.rectangle([int(w * 0.06), y0, int(w * 0.94), y0 + bar_h], fill=(210, 32, 39))
            font = _load_font(max(18, int(bar_h * 0.48)))
            draw.text((int(w * 0.1), y0 + int(bar_h * 0.24)), text, fill=(255, 255, 255), font=font)
            buf = io.BytesIO()
            out.save(buf, format="PNG")
            return buf.getvalue(), f'Added manipulated banner: "{text}"'

    if kind == "splice_patch":
        with Image.open(io.BytesIO(raw_bytes)) as im:
            out = im.convert("RGB")
            draw = ImageDraw.Draw(out)
            w, h = out.size
            cx, cy = int(w * 0.68), int(h * 0.56)
            rw, rh = int(w * 0.20), int(h * 0.22)
            draw.rounded_rectangle([cx - rw // 2, cy - rh // 2, cx + rw // 2, cy + rh // 2], radius=12, fill=(38, 175, 92), outline=(255, 255, 255), width=4)
            font = _load_font(max(16, int(rh * 0.3)))
            draw.text((cx - rw // 3, cy - int(rh * 0.16)), "SPLICED", fill=(255, 255, 255), font=font)
            buf = io.BytesIO()
            out.save(buf, format="PNG")
            return buf.getvalue(), "Spliced an unauthorized object/patch into the scene"

    if kind == "corrupt_signature":
        manifest = read_png_manifest(raw_bytes)
        with Image.open(io.BytesIO(raw_bytes)) as im:
            bgr = pil_to_bgr(im)
        if manifest is None:
            manifest = {"version": "1.0", "manifest_id": "pa_forged", "signature": "ed25519:CORRUPTED==="}
        else:
            sig = manifest.get("signature", "ed25519:XXXX")
            manifest["signature"] = sig[:-6] + "BADSIG"
        return encode_png_with_manifest(bgr, manifest), "Corrupted Ed25519 signature inside embedded manifest"

    return raw_bytes, f"Skipped unknown transform: {kind}"


def apply_transform_chain(raw_bytes: bytes, steps: list[dict[str, Any]]) -> dict[str, Any]:
    current = raw_bytes
    history: list[dict[str, Any]] = []
    for idx, step in enumerate(steps):
        before_len = len(current)
        current, note = apply_single_transform(current, step)
        with Image.open(io.BytesIO(current)) as im:
            w, h = im.size
        history.append({
            "step": idx + 1,
            "type": step.get("type"),
            "note": note,
            "dims": [w, h],
            "bytes_before": before_len,
            "bytes_after": len(current),
        })
    return {"bytes": current, "history": history}


def transplant_watermark_and_metadata(
    target_bytes: bytes,
    source_watermark_id: int,
    source_manifest: dict[str, Any] | None = None,
    include_metadata: bool = True,
) -> bytes:
    """Attack simulator: steal an authentic photo's watermark (+ optional manifest) and inject onto a fake image."""
    with Image.open(io.BytesIO(target_bytes)) as im:
        bgr = pil_to_bgr(im)
    attacked_bgr, _ = embed_watermark(bgr, source_watermark_id, strength=5.5)
    return encode_png_with_manifest(attacked_bgr, source_manifest if include_metadata else None)
