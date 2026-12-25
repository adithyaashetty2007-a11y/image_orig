"""Stage 3 — Noiseprint++ learned forensic noise residual analysis (via GRIP-UNINA DnCNN)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def _noiseprint_stats(npp: np.ndarray) -> dict[str, Any]:
    """Summarize spatial homogeneity and anomaly spikes in a Noiseprint++ residual map."""
    arr = npp.astype(np.float32)
    h, w = arr.shape[:2]
    gh, gw = max(16, h // 8), max(16, w // 8)
    block_stds = [
        float(np.std(arr[y : y + gh, x : x + gw]))
        for y in range(0, h - gh + 1, gh)
        for x in range(0, w - gw + 1, gw)
    ]
    if len(block_stds) < 4:
        return {"mean_std": 0.0, "std_cv": 0.0, "outlier_blocks": 0}
    bs = np.asarray(block_stds, dtype=np.float32)
    med = float(np.median(bs))
    mad = float(np.median(np.abs(bs - med))) + 1e-5
    outliers = int(np.sum(np.abs(bs - med) > max(0.08, 4.0 * mad)))
    return {
        "mean_std": round(med, 4),
        "std_cv": round(float(np.std(bs) / max(med, 1e-5)), 3),
        "outlier_blocks": outliers,
    }


def _in_region_npp_shift(
    img_1: np.ndarray,
    img_2: np.ndarray,
    npp_1: np.ndarray,
    npp_2: np.ndarray,
    H_2_to_1: np.ndarray,
) -> tuple[float, float]:
    h1, w1 = img_1.shape[:2]
    h2, w2 = img_2.shape[:2]
    warped_2 = cv2.warpPerspective(img_2, H_2_to_1, (w1, h1))
    valid_m = cv2.warpPerspective(np.full((h2, w2), 255, np.uint8), H_2_to_1, (w1, h1), flags=cv2.INTER_NEAREST) > 0

    g1 = cv2.cvtColor(img_1, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g2 = cv2.cvtColor(warped_2, cv2.COLOR_BGR2GRAY).astype(np.float32)
    diff_u8 = ((np.abs(cv2.GaussianBlur(g1, (5, 5), 0) - cv2.GaussianBlur(g2, (5, 5), 0)) > 22.0) & valid_m).astype(np.uint8) * 255
    # Remove isolated 1-2px JPEG/alignment jitter edges so high-SSIM pairs don't spike falsely
    morph_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    diff_u8 = cv2.morphologyEx(diff_u8, cv2.MORPH_OPEN, morph_k)
    diff_m = diff_u8 > 0
    bg_m = (~diff_m) & valid_m
    min_region = max(400, int(np.sum(valid_m) * 0.005))
    if int(np.sum(diff_m)) < min_region or int(np.sum(bg_m)) < 600:
        return 0.0, 0.0

    n1_up = cv2.resize(npp_1, (w1, h1), interpolation=cv2.INTER_LINEAR)
    n2_raw = cv2.resize(npp_2, (w2, h2), interpolation=cv2.INTER_LINEAR)
    n2_up = cv2.warpPerspective(n2_raw, H_2_to_1, (w1, h1))

    s1 = abs(float(np.std(n1_up[diff_m])) - float(np.std(n1_up[bg_m]))) / max(float(np.std(n1_up[bg_m])), 1e-4)
    s2 = abs(float(np.std(n2_up[diff_m])) - float(np.std(n2_up[bg_m]))) / max(float(np.std(n2_up[bg_m])), 1e-4)
    return round(s1, 3), round(s2, 3)


def run_noiseprint(
    img_1: np.ndarray,
    img_2: np.ndarray,
    trufor_res: dict[str, Any],
    crop_res: dict[str, Any],
) -> dict[str, Any]:
    """Analyze learned Noiseprint++ residuals extracted from the official GRIP-UNINA DnCNN."""
    npp_dict = trufor_res.get("_npp") or {}
    npp_1 = npp_dict.get("npp_1")
    npp_2 = npp_dict.get("npp_2")

    if npp_1 is None or npp_2 is None:
        return {
            "module": "noiseprint",
            "status": "unavailable",
            "anomaly_image": None,
            "findings": ["Noiseprint++ residual unavailable because TruFor/DnCNN model did not run."],
            "evidence_score": 0.0,
            "metrics": {},
        }

    st1 = _noiseprint_stats(npp_1)
    st2 = _noiseprint_stats(npp_2)
    shift_1, shift_2 = 0.0, 0.0

    m_2_to_1 = (crop_res.get("_internal") or {}).get("m_2_to_1") or {}
    if crop_res.get("matched") and m_2_to_1.get("matched"):
        try:
            shift_1, shift_2 = _in_region_npp_shift(img_1, img_2, npp_1, npp_2, m_2_to_1["homography"])
        except Exception:
            shift_1, shift_2 = 0.0, 0.0

    anomaly_image = None
    findings: list[str] = []
    score = 0.0

    if shift_1 > shift_2 + 0.25 and shift_1 >= 0.35:
        anomaly_image = "image_1"
        score = round(float(np.clip(shift_1 * 0.8, 0.45, 0.85)), 3)
        findings.append(
            f"Noiseprint++ residual shifts sharply inside the differing region of Image 1 (shift={shift_1} vs {shift_2})."
        )
    elif shift_2 > shift_1 + 0.25 and shift_2 >= 0.35:
        anomaly_image = "image_2"
        score = round(float(np.clip(shift_2 * 0.8, 0.45, 0.85)), 3)
        findings.append(
            f"Noiseprint++ residual shifts sharply inside the differing region of Image 2 (shift={shift_2} vs {shift_1})."
        )
    elif st1["outlier_blocks"] >= st2["outlier_blocks"] + 3:
        anomaly_image = "image_1"
        score = 0.5
        findings.append(
            f"Noiseprint++ shows more spatial noise-pattern outlier blocks in Image 1 ({st1['outlier_blocks']} vs {st2['outlier_blocks']})."
        )
    elif st2["outlier_blocks"] >= st1["outlier_blocks"] + 3:
        anomaly_image = "image_2"
        score = 0.5
        findings.append(
            f"Noiseprint++ shows more spatial noise-pattern outlier blocks in Image 2 ({st2['outlier_blocks']} vs {st1['outlier_blocks']})."
        )
    else:
        findings.append("Noiseprint++ spatial noise patterns are consistent across both images.")

    return {
        "module": "noiseprint",
        "status": "success",
        "anomaly_image": anomaly_image,
        "findings": findings,
        "evidence_score": score,
        "metrics": {
            "image_1": {**st1, "in_region_shift": shift_1},
            "image_2": {**st2, "in_region_shift": shift_2},
        },
    }
