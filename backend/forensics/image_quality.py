"""Stage 1 — Overlap-scoped image quality, FFT, Laplacian sharpness, SSIM, overlay & noise checks."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from diff_forensics import _fft_high_freq_energy, compute_forensic_diff
from pixel_forensics import analyze_in_region_ela_and_wavelet, analyze_wavelet_and_cfa


def _upscale_and_freq(img_bgr: np.ndarray) -> dict[str, Any]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    fft_high = _fft_high_freq_energy(gray)
    suspected_upscale = bool(max(h, w) >= 700 and fft_high < 0.015 and lap < 60.0)
    return {
        "dims": [w, h],
        "pixels": w * h,
        "laplacian_var": round(lap, 2),
        "fft_high_energy": fft_high,
        "suspected_upscale": suspected_upscale,
    }


def run_image_quality_and_diff(
    img_1: np.ndarray,
    img_2: np.ndarray,
    crop_res: dict[str, Any],
) -> dict[str, Any]:
    """Compare aligned resolution, sharpness, FFT energy, SSIM, overlays, CFA, and Wavelet HH1 noise."""
    q1 = _upscale_and_freq(img_1)
    q2 = _upscale_and_freq(img_2)
    wc1 = analyze_wavelet_and_cfa(img_1)
    wc2 = analyze_wavelet_and_cfa(img_2)

    internal = crop_res.get("_internal") or {}
    m_1_to_2 = internal.get("m_1_to_2") or {}
    m_2_to_1 = internal.get("m_2_to_1") or {}

    res_ratio_2_over_1 = 1.0
    sharp_ratio_2_over_1 = round(q2["laplacian_var"] / max(q1["laplacian_var"], 1.0), 2)
    fft_ratio_2_over_1 = round(q2["fft_high_energy"] / max(q1["fft_high_energy"], 1e-6), 2)

    diff_12 = None
    diff_21 = None
    region_ela_wv: dict[str, Any] = {"ela_suspect": None, "wavelet_suspect": None}

    if crop_res.get("matched"):
        if m_2_to_1.get("matched"):
            diff_12 = compute_forensic_diff(
                img_1, img_2, m_2_to_1["homography"],
                inlier_box=m_2_to_1.get("inlier_box"), proj_corners=m_2_to_1.get("proj_corners"),
            )
            H = m_2_to_1["homography"]
            h1, w1 = img_1.shape[:2]
            h2, w2 = img_2.shape[:2]
            try:
                H_inv = np.linalg.inv(H)
                in_2 = cv2.warpPerspective(np.full((h1, w1), 255, np.uint8), H_inv, (w2, h2), flags=cv2.INTER_NEAREST) > 0
                in_1 = cv2.warpPerspective(np.full((h2, w2), 255, np.uint8), H, (w1, h1), flags=cv2.INTER_NEAREST) > 0
                a2, a1 = float(np.sum(in_2)), float(np.sum(in_1))
                res_ratio_2_over_1 = round(a2 / max(a1, 1.0), 2)
                if int(a1) > 400 and int(a2) > 400:
                    g1 = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY)
                    g2 = cv2.cvtColor(img_2, cv2.COLOR_BGR2GRAY)
                    l1 = float(np.var(cv2.Laplacian(g1, cv2.CV_64F)[in_1]))
                    l2 = float(np.var(cv2.Laplacian(g2, cv2.CV_64F)[in_2]))
                    sharp_ratio_2_over_1 = round(l2 / max(l1, 1.0), 2)
                    f1 = _fft_high_freq_energy(g1, in_1)
                    f2 = _fft_high_freq_energy(g2, in_2)
                    fft_ratio_2_over_1 = round(f2 / max(f1, 1e-6), 2)
            except np.linalg.LinAlgError:
                pass

        if m_1_to_2.get("matched"):
            diff_21 = compute_forensic_diff(
                img_2, img_1, m_1_to_2["homography"],
                inlier_box=m_1_to_2.get("inlier_box"), proj_corners=m_1_to_2.get("proj_corners"),
            )

        primary = diff_12 or diff_21
        if primary and primary.get("edit_detected") and m_2_to_1.get("matched"):
            region_ela_wv = analyze_in_region_ela_and_wavelet(img_1, img_2, m_2_to_1["homography"])

    higher_detail = None
    findings: list[str] = []
    if not q2["suspected_upscale"] and (res_ratio_2_over_1 >= 1.18 or (sharp_ratio_2_over_1 >= 1.18 and fft_ratio_2_over_1 >= 1.08)):
        higher_detail = "image_2"
        findings.append(
            f"Image 2 retains higher aligned detail (overlap area={res_ratio_2_over_1}x, sharpness={sharp_ratio_2_over_1}x, FFT={fft_ratio_2_over_1}x)."
        )
    elif not q1["suspected_upscale"] and (res_ratio_2_over_1 <= 0.84 or (sharp_ratio_2_over_1 <= 0.85 and fft_ratio_2_over_1 <= 0.92)):
        higher_detail = "image_1"
        findings.append(
            f"Image 1 retains higher aligned detail (image_2/image_1: area={res_ratio_2_over_1}x, sharpness={sharp_ratio_2_over_1}x, FFT={fft_ratio_2_over_1}x)."
        )

    overlay_owner = None
    if diff_12 and diff_12.get("ref_looks_altered"):
        overlay_owner = "image_1"
        findings.append("Image 1 contains synthetic painted overlay/banner regions over natural texture present in Image 2.")
    elif diff_21 and diff_21.get("ref_looks_altered"):
        overlay_owner = "image_2"
        findings.append("Image 2 contains synthetic painted overlay/banner regions over natural texture present in Image 1.")

    primary_diff = diff_12 or diff_21
    edit_detected = bool(primary_diff and primary_diff.get("edit_detected"))
    if edit_detected and overlay_owner is None:
        findings.append(
            f"Localized pixel differences detected ({primary_diff.get('changed_area_pct', 0)}% of overlap, SSIM={primary_diff.get('global_ssim', 1.0)})."
        )

    return {
        "module": "image_quality",
        "status": "success",
        "higher_detail_image": higher_detail,
        "overlay_owner": overlay_owner,
        "edit_detected": edit_detected,
        "changed_area_pct": primary_diff.get("changed_area_pct", 0.0) if primary_diff else 0.0,
        "global_ssim": primary_diff.get("global_ssim", 1.0) if primary_diff else 1.0,
        "findings": findings or ["Comparable resolution, sharpness, and structural detail."],
        "evidence_score": 0.7 if (higher_detail or overlay_owner) else 0.0,
        "metrics": {
            "image_1": {**q1, **wc1},
            "image_2": {**q2, **wc2},
            "overlap_res_ratio_2_over_1": res_ratio_2_over_1,
            "sharpness_ratio_2_over_1": sharp_ratio_2_over_1,
            "fft_ratio_2_over_1": fft_ratio_2_over_1,
            "in_region_ela_wavelet": region_ela_wv,
        },
        "visuals": {
            "heatmap_data_url": primary_diff.get("heatmap_data_url") if primary_diff else None,
            "crop_map_data_url": primary_diff.get("crop_map_data_url") if primary_diff else None,
            "aligned_1_url": primary_diff.get("aligned_ref_url") if primary_diff else None,
            "aligned_2_url": primary_diff.get("aligned_suspect_url") if primary_diff else None,
        },
    }
