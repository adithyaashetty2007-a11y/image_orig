"""Pixel-level & metadata forensic analyzers (EXIF/XMP/C2PA, Wavelet HH1 noise, Bayer CFA trace, Double-JPEG & ELA).

Designed to run fast on CPU using Pillow, NumPy, SciPy, OpenCV, and PyWavelets.
All outputs are supporting forensic indicators—never standalone mathematical proof.
"""

from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
import pywt
from PIL import ExifTags, Image

AI_OR_EDITOR_KEYWORDS = (
    "photoshop",
    "gimp",
    "lightroom",
    "snapseed",
    "canva",
    "picsart",
    "remini",
    "midjourney",
    "dall-e",
    "dalle",
    "stable diffusion",
    "automatic1111",
    "comfyui",
    "gemini",
    "imagen",
    "firefly",
    "generative",
    "ai edited",
    "adobe",
    "paint",
    "pixelmator",
    "affinity",
)


def analyze_metadata_forensics(raw_bytes: bytes) -> dict[str, Any]:
    """Inspect EXIF camera optics tags, software tags, PNG text chunks, and AI/C2PA hints."""
    camera_fields: dict[str, str] = {}
    software = ""
    editor_hits: list[str] = []
    ai_hint = False
    c2pa_hint = False
    exif_count = 0
    text_chunks: list[str] = []

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            fmt = (im.format or "").upper()
            info = im.info or {}
            for k, v in info.items():
                ks = str(k)
                vs = str(v)[:400]
                if ks.lower() in ("software", "comment", "description", "xml:com.adobe.xmp", "parameters", "prompt"):
                    text_chunks.append(f"{ks}: {vs[:120]}")
                low = (ks + " " + vs).lower()
                for kw in AI_OR_EDITOR_KEYWORDS:
                    if kw in low and kw not in editor_hits:
                        editor_hits.append(kw)
                if any(ak in low for ak in ("ai_generated", "trainedalgorithmicmedia", "midjourney", "dall-e", "imagen", "gemini", "stable diffusion", "synthetic")):
                    ai_hint = True
                if "c2pa" in low or "jumbf" in low:
                    c2pa_hint = True

            exif = im.getexif()
            if exif:
                exif_count = len(exif)
                tag_map = {ExifTags.TAGS.get(k, str(k)): v for k, v in exif.items()}
                # Also inspect ExifIFD sub-tags (ExposureTime, FNumber, ISOSpeedRatings, LensModel)
                try:
                    sub = exif.get_ifd(0x8769)
                    for k, v in sub.items():
                        tag_map[ExifTags.TAGS.get(k, str(k))] = v
                except Exception:
                    pass

                for field in ("Make", "Model", "LensModel", "ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength", "DateTimeOriginal"):
                    if field in tag_map and str(tag_map[field]).strip():
                        camera_fields[field] = str(tag_map[field])[:60]

                sw = str(tag_map.get("Software", "")).strip()
                if sw:
                    software = sw[:80]
                    low_sw = sw.lower()
                    for kw in AI_OR_EDITOR_KEYWORDS:
                        if kw in low_sw and kw not in editor_hits:
                            editor_hits.append(kw)
                    if any(ak in low_sw for ak in ("midjourney", "dall-e", "imagen", "gemini", "stable diffusion", "firefly")):
                        ai_hint = True
    except Exception:
        fmt = "UNKNOWN"

    # Also scan raw byte header/tail for XMP / JUMBF / Google/Adobe AI markers
    head_tail = (raw_bytes[:65536] + raw_bytes[-32768:]).lower()
    if b"c2pa" in head_tail or b"jumb" in head_tail:
        c2pa_hint = True
    if b"trainedalgorithmicmedia" in head_tail or b"made with google ai" in head_tail or b"adobe firefly" in head_tail:
        ai_hint = True
        if "ai_marker" not in editor_hits:
            editor_hits.append("ai_marker")

    # Authentic camera score: requires Make/Model + exposure optics AND no editor/AI software flag
    optics_hits = sum(1 for k in ("Make", "Model", "ExposureTime", "FNumber", "ISOSpeedRatings", "FocalLength") if k in camera_fields)
    has_camera_exif = ("Make" in camera_fields or "Model" in camera_fields) and optics_hits >= 3

    return {
        "format": fmt,
        "exif_count": exif_count,
        "has_camera_exif": has_camera_exif,
        "optics_tags": optics_hits,
        "camera_fields": camera_fields,
        "software": software,
        "editor_hits": editor_hits,
        "ai_hint": ai_hint,
        "c2pa_hint": c2pa_hint,
        "text_chunks": text_chunks[:4],
    }


def analyze_wavelet_and_cfa(img_bgr: np.ndarray) -> dict[str, Any]:
    """Extract PyWavelets (db2 HH1) micro-noise stats + 2x2 Bayer CFA periodicity trace."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape

    # 1. Wavelet HH1 diagonal subband (captures high-freq sensor/shot noise cleanly)
    _, (_, _, hh1) = pywt.dwt2(gray, "db2")
    hh_abs = np.abs(hh1)
    # Robust noise sigma estimator (MAD / 0.6745)
    hh_sigma = float(np.median(hh_abs) / 0.6745)
    hh_mean = float(np.mean(hh_abs))
    # Kurtosis-like tail ratio: real sensor noise is more Gaussian; edited/blurred regions spike tails
    hh_tail_ratio = float(np.percentile(hh_abs, 95) / max(np.median(hh_abs), 1e-3))

    # 2. 2x2 Bayer CFA periodicity trace on green channel prediction residual
    green = img_bgr[:, :, 1].astype(np.float32)
    if h >= 32 and w >= 32:
        # Predict each pixel from its 4 axial neighbors (bilinear CFA green predictor)
        pred = (
            np.roll(green, 1, axis=0)
            + np.roll(green, -1, axis=0)
            + np.roll(green, 1, axis=1)
            + np.roll(green, -1, axis=1)
        ) * 0.25
        err = (green - pred)[2:-2, 2:-2]
        # Suppress strong edges so smooth/textured photo interior dominates
        gx = cv2.Sobel(green, cv2.CV_32F, 1, 0, ksize=3)[2:-2, 2:-2]
        gy = cv2.Sobel(green, cv2.CV_32F, 0, 1, ksize=3)[2:-2, 2:-2]
        smooth = (gx * gx + gy * gy) < 400.0
        # Compare variance at (even+odd) vs (even+even) Bayer quincunx positions
        yy, xx = np.ogrid[: err.shape[0], : err.shape[1]]
        quincunx_a = ((yy + xx) % 2 == 0) & smooth
        quincunx_b = ((yy + xx) % 2 == 1) & smooth
        if int(np.sum(quincunx_a)) > 200 and int(np.sum(quincunx_b)) > 200:
            va = float(np.var(err[quincunx_a]))
            vb = float(np.var(err[quincunx_b]))
            cfa_asymmetry = round(abs(va - vb) / max(va + vb, 1e-3), 4)
        else:
            cfa_asymmetry = 0.0
    else:
        cfa_asymmetry = 0.0

    return {
        "wavelet_hh_sigma": round(hh_sigma, 3),
        "wavelet_hh_mean": round(hh_mean, 3),
        "wavelet_tail_ratio": round(hh_tail_ratio, 2),
        "cfa_periodicity": cfa_asymmetry,
    }


def analyze_in_region_ela_and_wavelet(
    img_a: np.ndarray,
    img_b: np.ndarray,
    H_b_to_a: np.ndarray,
) -> dict[str, Any]:
    """Compare ELA & Wavelet HH1 noise consistency inside differing regions vs clean background."""
    ah, aw = img_a.shape[:2]
    bh, bw = img_b.shape[:2]
    warped_b = cv2.warpPerspective(img_b, H_b_to_a, (aw, ah))
    valid_m = (
        cv2.warpPerspective(np.full((bh, bw), 255, dtype=np.uint8), H_b_to_a, (aw, ah), flags=cv2.INTER_NEAREST) > 0
    )

    ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gb = cv2.cvtColor(warped_b, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff_m = (np.abs(cv2.GaussianBlur(ga, (5, 5), 0) - cv2.GaussianBlur(gb, (5, 5), 0)) > 22.0) & valid_m
    bg_m = (~diff_m) & valid_m

    if int(np.sum(diff_m)) < 150 or int(np.sum(bg_m)) < 500:
        return {"ela_suspect": None, "wavelet_suspect": None}

    # ELA map on both A and warped B at Q90
    def _ela_map(bgr: np.ndarray) -> np.ndarray:
        buf = io.BytesIO()
        Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).save(buf, format="JPEG", quality=90)
        with Image.open(buf) as im:
            re_bgr = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
        return np.mean(np.abs(bgr.astype(np.float32) - re_bgr.astype(np.float32)), axis=2)

    ela_a = _ela_map(img_a)
    ela_b = _ela_map(warped_b)

    ela_shift_a = abs(float(np.mean(ela_a[diff_m])) - float(np.mean(ela_a[bg_m]))) / max(float(np.std(ela_a[bg_m])), 0.5)
    ela_shift_b = abs(float(np.mean(ela_b[diff_m])) - float(np.mean(ela_b[bg_m]))) / max(float(np.std(ela_b[bg_m])), 0.5)

    ela_suspect = None
    if ela_shift_b > ela_shift_a + 0.45 and ela_shift_b >= 0.75:
        ela_suspect = "image_B"
    elif ela_shift_a > ela_shift_b + 0.45 and ela_shift_a >= 0.75:
        ela_suspect = "image_A"

    # Wavelet HH1 upsampled noise shift
    _, (_, _, hh_a) = pywt.dwt2(ga, "db2")
    _, (_, _, hh_b) = pywt.dwt2(gb, "db2")
    wh_a = cv2.resize(np.abs(hh_a), (aw, ah), interpolation=cv2.INTER_NEAREST)
    wh_b = cv2.resize(np.abs(hh_b), (aw, ah), interpolation=cv2.INTER_NEAREST)

    wv_shift_a = abs(float(np.median(wh_a[diff_m])) - float(np.median(wh_a[bg_m]))) / max(float(np.median(wh_a[bg_m])), 0.5)
    wv_shift_b = abs(float(np.median(wh_b[diff_m])) - float(np.median(wh_b[bg_m]))) / max(float(np.median(wh_b[bg_m])), 0.5)

    wavelet_suspect = None
    if wv_shift_b > wv_shift_a + 0.25 and wv_shift_b >= 0.35:
        wavelet_suspect = "image_B"
    elif wv_shift_a > wv_shift_b + 0.25 and wv_shift_a >= 0.35:
        wavelet_suspect = "image_A"

    return {
        "ela_suspect": ela_suspect,
        "ela_shift_a": round(ela_shift_a, 3),
        "ela_shift_b": round(ela_shift_b, 3),
        "wavelet_suspect": wavelet_suspect,
        "wavelet_shift_a": round(wv_shift_a, 3),
        "wavelet_shift_b": round(wv_shift_b, 3),
    }
