"""Stage 4 — Optional camera sensor PRNU & RAW/DNG forensic analysis module."""

from __future__ import annotations

from typing import Any

import numpy as np

from prnu_check import compare_prnu_residuals, decode_bytes_or_none, detect_raw_format


def run_prnu_analysis(
    img_1: np.ndarray,
    img_2: np.ndarray,
    raw_1: bytes,
    raw_2: bytes,
    filename_1: str = "image_1",
    filename_2: str = "image_2",
    reference_bytes: bytes | None = None,
    reference_filename: str = "",
) -> dict[str, Any]:
    """Check optional RAW/DNG containers and PRNU correlation when a sensor reference photo is given."""
    r1 = detect_raw_format(raw_1, filename_1)
    r2 = detect_raw_format(raw_2, filename_2)
    findings: list[str] = []
    favors = None
    score = 0.0
    prnu_1 = None
    prnu_2 = None
    ref_raw = None

    if r1["is_raw_container"] and not r2["is_raw_container"]:
        favors = "image_1"
        score = 0.75
        findings.append(f"Image 1 is an unrendered camera RAW/DNG container ({r1['extension']}).")
    elif r2["is_raw_container"] and not r1["is_raw_container"]:
        favors = "image_2"
        score = 0.75
        findings.append(f"Image 2 is an unrendered camera RAW/DNG container ({r2['extension']}).")

    if reference_bytes:
        ref_raw = detect_raw_format(reference_bytes, reference_filename)
        ref_bgr = decode_bytes_or_none(reference_bytes)
        if ref_bgr is None:
            return {
                "module": "prnu",
                "status": "error",
                "favors": favors,
                "findings": findings + ["Could not decode the supplied reference image for PRNU analysis."],
                "evidence_score": score,
                "metrics": {"image_1_raw": r1, "image_2_raw": r2},
            }
        prnu_1 = compare_prnu_residuals(img_1, ref_bgr)
        prnu_2 = compare_prnu_residuals(img_2, ref_bgr)
        if prnu_1["ncc"] >= 0.10 and prnu_1["ncc"] > prnu_2["ncc"] + 0.05:
            favors = favors or "image_1"
            score = max(score, 0.7)
            findings.append(f"PRNU sensor residual correlates more strongly with Image 1 (NCC={prnu_1['ncc']} vs {prnu_2['ncc']}).")
        elif prnu_2["ncc"] >= 0.10 and prnu_2["ncc"] > prnu_1["ncc"] + 0.05:
            favors = favors or "image_2"
            score = max(score, 0.7)
            findings.append(f"PRNU sensor residual correlates more strongly with Image 2 (NCC={prnu_2['ncc']} vs {prnu_1['ncc']}).")
        else:
            findings.append(
                f"PRNU sensor correlation was inconclusive (NCC image_1={prnu_1['ncc']}, image_2={prnu_2['ncc']})."
            )
    elif not findings:
        return {
            "module": "prnu",
            "status": "unavailable",
            "favors": None,
            "findings": ["No camera reference image or RAW/DNG file was supplied; optional PRNU comparison skipped."],
            "evidence_score": 0.0,
            "metrics": {"image_1_raw": r1, "image_2_raw": r2},
        }

    return {
        "module": "prnu",
        "status": "success",
        "favors": favors,
        "findings": findings,
        "evidence_score": round(score, 3),
        "metrics": {
            "image_1_raw": r1,
            "image_2_raw": r2,
            "reference_raw": ref_raw,
            "prnu_vs_image_1": prnu_1,
            "prnu_vs_image_2": prnu_2,
        },
    }
