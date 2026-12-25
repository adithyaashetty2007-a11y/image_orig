"""Lightweight camera-origin forensic helper (RAW/DNG detection + bilateral PRNU residual NCC).

Note: Sensor noise residual correlation is a supporting forensic indicator, not
cryptographic proof of camera ownership.
"""

from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from PIL import Image

RAW_EXTENSIONS = {".dng", ".cr2", ".cr3", ".nef", ".arw", ".orf", ".raf", ".rw2", ".pef"}


def detect_raw_format(raw_bytes: bytes, filename: str = "") -> dict[str, Any]:
    """Check if uploaded bytes carry a TIFF-based camera RAW / DNG signature."""
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    is_tiff_le = raw_bytes[:4] == b"II*\x00"
    is_tiff_be = raw_bytes[:4] == b"MM\x00*"
    is_cr2 = raw_bytes[:4] == b"II*\x00" and raw_bytes[8:10] == b"CR"
    is_raf = raw_bytes.startswith(b"FUJIFILMCCD-RAW")
    looks_raw = (ext in RAW_EXTENSIONS) or is_cr2 or is_raf or ((is_tiff_le or is_tiff_be) and ext == ".dng")
    return {
        "is_raw_container": bool(looks_raw),
        "extension": ext or "unknown",
        "detail": (
            f"Detected camera RAW/DNG container ({ext or 'TIFF-RAW'})."
            if looks_raw
            else "Standard raster image (JPEG/PNG/WebP), not an unrendered camera RAW/DNG file."
        ),
    }


def extract_noise_residual(img_bgr: np.ndarray, size: int = 512) -> np.ndarray:
    """Extract zero-mean high-pass sensor noise residual via edge-preserving bilateral denoising."""
    h, w = img_bgr.shape[:2]
    # Center square crop at consistent resolution so noise patterns align when same camera/aspect
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    crop = img_bgr[y0 : y0 + side, x0 : x0 + side]
    resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    denoised = cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=25)
    residual = gray - denoised
    # Zero-mean & suppress strong structural edges so scene content doesn't dominate correlation
    residual = residual - float(np.mean(residual))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_weight = 1.0 / (1.0 + 0.05 * np.sqrt(gx * gx + gy * gy))
    weighted = residual * edge_weight
    weighted -= float(np.mean(weighted))
    return weighted


def compare_prnu_residuals(img_a_bgr: np.ndarray, img_b_bgr: np.ndarray) -> dict[str, Any]:
    """Compare high-pass sensor noise residuals between two images (e.g. disputed vs sister photo)."""
    res_a = extract_noise_residual(img_a_bgr)
    res_b = extract_noise_residual(img_b_bgr)
    denom = float(np.linalg.norm(res_a) * np.linalg.norm(res_b)) + 1e-8
    ncc = float(np.sum(res_a * res_b) / denom)
    # Also compute peak cross-correlation across small ±4px shifts in case of minor crop offset
    best_ncc = ncc
    for dy in (-2, 0, 2):
        for dx in (-2, 0, 2):
            if dy == 0 and dx == 0:
                continue
            shifted = np.roll(res_b, shift=(dy, dx), axis=(0, 1))
            val = float(np.sum(res_a * shifted) / denom)
            if val > best_ncc:
                best_ncc = val

    if best_ncc >= 0.12:
        strength = "Moderate-Strong"
        note = f"Noise residuals show positive correlation (NCC={best_ncc:.3f}), consistent with a shared camera sensor or capture pipeline."
    elif best_ncc >= 0.04:
        strength = "Weak"
        note = f"Slight positive residual correlation (NCC={best_ncc:.3f}), inconclusive on its own due to compression or framing offset."
    else:
        strength = "None / Inconclusive"
        note = f"No significant sensor noise correlation found (NCC={best_ncc:.3f}). Re-encoding, resizing, or different cameras break PRNU alignment."

    return {
        "ncc": round(best_ncc, 4),
        "strength": strength,
        "note": note,
    }


def decode_bytes_or_none(raw_bytes: bytes) -> np.ndarray | None:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rgb = np.asarray(im.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None
