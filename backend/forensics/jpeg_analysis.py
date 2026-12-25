"""Stage 1 — JPEG quantization, blockiness, Error Level Analysis (ELA) & metadata compression clues."""

from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from PIL import Image

from pixel_forensics import analyze_metadata_forensics
from transforms import pil_to_bgr


def _jpeg_header_info(raw_bytes: bytes) -> dict[str, Any]:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            fmt = (im.format or "").upper()
            qtables = getattr(im, "quantization", None) or {}
            q_mean = None
            if qtables:
                first_tbl = next(iter(qtables.values()))
                if first_tbl:
                    q_mean = round(float(np.mean(first_tbl)), 2)
            return {"format": fmt, "has_qtables": bool(qtables), "qtable_mean": q_mean}
    except Exception:
        return {"format": "UNKNOWN", "has_qtables": False, "qtable_mean": None}


def _blockiness_score(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    if h < 32 or w < 32:
        return 0.0
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    bx_idx = np.arange(7, dx.shape[1], 8)
    by_idx = np.arange(7, dy.shape[0], 8)
    mask_x = np.ones(dx.shape[1], dtype=bool)
    mask_x[bx_idx] = False
    mask_y = np.ones(dy.shape[0], dtype=bool)
    mask_y[by_idx] = False
    b_energy = (float(np.mean(dx[:, bx_idx])) + float(np.mean(dy[by_idx, :]))) * 0.5
    i_energy = (float(np.mean(dx[:, mask_x])) + float(np.mean(dy[mask_y, :]))) * 0.5
    return round(b_energy / max(i_energy, 1e-3), 3)


def _ela_stats(img_bgr: np.ndarray, quality: int = 90) -> dict[str, float | int]:
    rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    with Image.open(buf) as re_im:
        re_bgr = pil_to_bgr(re_im)
    ela_gray = np.mean(np.abs(img_bgr.astype(np.float32) - re_bgr.astype(np.float32)), axis=2)
    mean_ela = float(np.mean(ela_gray))
    std_ela = float(np.std(ela_gray))

    h, w = ela_gray.shape
    gh, gw = max(16, h // 8), max(16, w // 8)
    blocks = [
        float(np.mean(ela_gray[y : y + gh, x : x + gw]))
        for y in range(0, h - gh + 1, gh)
        for x in range(0, w - gw + 1, gw)
    ]
    bm = np.asarray(blocks, dtype=np.float32) if blocks else np.array([mean_ela], dtype=np.float32)
    med = float(np.median(bm))
    mad = float(np.median(np.abs(bm - med))) + 1e-3
    outliers = int(np.sum((bm - med) > max(2.5, 4.5 * mad)))
    return {
        "mean_ela": round(mean_ela, 3),
        "std_ela": round(std_ela, 3),
        "ela_outlier_blocks": outliers,
    }


def run_jpeg_analysis(
    raw_1: bytes,
    img_1: np.ndarray,
    raw_2: bytes,
    img_2: np.ndarray,
) -> dict[str, Any]:
    """Compare JPEG quantization, 8x8 blockiness, ELA stats, and EXIF/container metadata."""
    j1 = _jpeg_header_info(raw_1)
    j2 = _jpeg_header_info(raw_2)
    b1 = _blockiness_score(img_1)
    b2 = _blockiness_score(img_2)
    e1 = _ela_stats(img_1)
    e2 = _ela_stats(img_2)
    m1 = analyze_metadata_forensics(raw_1)
    m2 = analyze_metadata_forensics(raw_2)

    cleaner = None
    findings: list[str] = []
    score = 0.0

    if j1["qtable_mean"] is not None and j2["qtable_mean"] is not None:
        if j1["qtable_mean"] < j2["qtable_mean"] * 0.92:
            cleaner = "image_1"
            score = max(score, 0.55)
            findings.append(f"Image 1 uses finer JPEG quantization (mean Q-table {j1['qtable_mean']} vs {j2['qtable_mean']}).")
        elif j2["qtable_mean"] < j1["qtable_mean"] * 0.92:
            cleaner = "image_2"
            score = max(score, 0.55)
            findings.append(f"Image 2 uses finer JPEG quantization (mean Q-table {j2['qtable_mean']} vs {j1['qtable_mean']}).")

    if b1 > b2 + 0.08 and b1 >= 1.16 and (j1["format"] == "JPEG" or b1 >= 1.22):
        cleaner = cleaner or "image_2"
        score = max(score, 0.6)
        findings.append(f"Image 1 exhibits stronger 8x8 JPEG blocking artifacts ({b1} vs {b2}).")
    elif b2 > b1 + 0.08 and b2 >= 1.16 and (j2["format"] == "JPEG" or b2 >= 1.22):
        cleaner = cleaner or "image_1"
        score = max(score, 0.6)
        findings.append(f"Image 2 exhibits stronger 8x8 JPEG blocking artifacts ({b2} vs {b1}).")
    elif j1["format"] == "PNG" and j2["format"] == "JPEG" and (j2["qtable_mean"] or 0) > 8.0:
        cleaner = cleaner or "image_1"
        score = max(score, 0.5)
        findings.append(f"Image 1 is lossless PNG while Image 2 is lossy JPEG (Q-table mean {j2['qtable_mean']}).")
    elif j2["format"] == "PNG" and j1["format"] == "JPEG" and (j1["qtable_mean"] or 0) > 8.0:
        cleaner = cleaner or "image_2"
        score = max(score, 0.5)
        findings.append(f"Image 2 is lossless PNG while Image 1 is lossy JPEG (Q-table mean {j1['qtable_mean']}).")

    if not findings:
        findings.append("No significant JPEG quantization or 8x8 blockiness difference detected.")

    return {
        "module": "jpeg_analysis",
        "status": "success",
        "cleaner_image": cleaner,
        "findings": findings,
        "evidence_score": round(score, 3),
        "metrics": {
            "image_1": {**j1, "blockiness": b1, **e1, "metadata": m1},
            "image_2": {**j2, "blockiness": b2, **e2, "metadata": m2},
        },
    }
