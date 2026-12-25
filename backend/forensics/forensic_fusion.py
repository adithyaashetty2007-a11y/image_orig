"""Stage 5 — Calibrated multi-family forensic evidence fusion engine."""

from __future__ import annotations

from typing import Any


def _detect_transformations(
    crop_res: dict[str, Any],
    quality_res: dict[str, Any],
    jpeg_res: dict[str, Any],
    trufor_res: dict[str, Any],
    noise_res: dict[str, Any],
) -> list[str]:
    transforms: list[str] = []
    if crop_res.get("wider_image"):
        transforms.append("cropping")
    if crop_res.get("ui_frame_image"):
        transforms.append("screenshot_frame")
    if crop_res.get("perspective_warp"):
        transforms.append("perspective_recapture")

    qm = quality_res.get("metrics") or {}
    res_r = float(qm.get("overlap_res_ratio_2_over_1", 1.0))
    sharp_r = float(qm.get("sharpness_ratio_2_over_1", 1.0))
    fft_r = float(qm.get("fft_ratio_2_over_1", 1.0))

    if res_r >= 1.18 or res_r <= 0.84:
        transforms.append("resizing")
    if sharp_r >= 1.25 or sharp_r <= 0.78 or fft_r >= 1.15 or fft_r <= 0.86:
        transforms.append("blurring_or_detail_loss")

    if jpeg_res.get("cleaner_image"):
        transforms.append("recompression")

    if quality_res.get("overlay_owner"):
        transforms.append("overlay_or_banner")
    elif quality_res.get("edit_detected"):
        transforms.append("local_manipulation")

    if (
        (trufor_res.get("status") == "success" and trufor_res.get("higher_manipulation_image"))
        or (noise_res.get("status") == "success" and noise_res.get("anomaly_image"))
    ) and "local_manipulation" not in transforms:
        transforms.append("local_manipulation")

    return transforms


def fuse_forensic_evidence(
    *,
    crop_res: dict[str, Any],
    quality_res: dict[str, Any],
    jpeg_res: dict[str, Any],
    trufor_res: dict[str, Any],
    noise_res: dict[str, Any],
    catnet_res: dict[str, Any],
    prnu_res: dict[str, Any],
    first_registered: str | None = None,  # "image_1" | "image_2" | None
    capture_tier_1: str | None = None,
    capture_tier_2: str | None = None,
) -> dict[str, Any]:
    """Combine independent forensic evidence families with correlation-aware calibration."""
    if not crop_res.get("matched"):
        return {
            "verdict": "UNRELATED_IMAGES",
            "likely_original": None,
            "likely_derived": None,
            "confidence": "INCONCLUSIVE",
            "first_registered": first_registered,
            "capture_authentication": (
                "ESTABLISHED_TIER_C"
                if (capture_tier_1 == "hardware_attested" or capture_tier_2 == "hardware_attested")
                else "NOT_ESTABLISHED"
            ),
            "transformations_detected": [],
            "evidence": crop_res.get("findings", []),
            "limitations": [
                "Images do not share enough matching SIFT keypoints under RANSAC to establish a visual relationship."
            ],
            "family_scores": {"image_1": 0.0, "image_2": 0.0},
        }

    score_1 = 0.0
    score_2 = 0.0
    families_1 = 0
    families_2 = 0
    evidence: list[str] = []

    # ── Family 1: Geometry / Framing (SIFT + RANSAC) ─────────────────────────
    fam1_1 = 0.0
    fam1_2 = 0.0
    if crop_res.get("wider_image") == "image_1":
        fam1_1 += 2.2
        evidence.append(crop_res["findings"][0])
    elif crop_res.get("wider_image") == "image_2":
        fam1_2 += 2.2
        evidence.append(crop_res["findings"][0])

    if crop_res.get("ui_frame_image") == "image_1":
        fam1_2 += 1.6
        evidence.append("Image 1 wraps Image 2 inside a UI/screenshot border.")
    elif crop_res.get("ui_frame_image") == "image_2":
        fam1_1 += 1.6
        evidence.append("Image 2 wraps Image 1 inside a UI/screenshot border.")

    score_1 += min(2.4, fam1_1)
    score_2 += min(2.4, fam1_2)
    if fam1_1 > fam1_2:
        families_1 += 1
    elif fam1_2 > fam1_1:
        families_2 += 1

    # ── Family 2: Learned Manipulation & Noise (TruFor + Noiseprint++) ───────
    # Note: TruFor already incorporates Noiseprint++ internally, so this family is capped at 2.1
    fam2_1 = 0.0
    fam2_2 = 0.0
    if trufor_res.get("status") == "success":
        if trufor_res.get("higher_manipulation_image") == "image_1":
            fam2_2 += 1.5
            evidence.extend(trufor_res["findings"])
        elif trufor_res.get("higher_manipulation_image") == "image_2":
            fam2_1 += 1.5
            evidence.extend(trufor_res["findings"])

    if noise_res.get("status") == "success":
        if noise_res.get("anomaly_image") == "image_1":
            fam2_2 += 0.7
            evidence.extend(noise_res["findings"])
        elif noise_res.get("anomaly_image") == "image_2":
            fam2_1 += 0.7
            evidence.extend(noise_res["findings"])

    score_1 += min(2.1, fam2_1)
    score_2 += min(2.1, fam2_2)
    if fam2_1 > fam2_2:
        families_1 += 1
    elif fam2_2 > fam2_1:
        families_2 += 1

    # ── Family 3: Signal Fidelity, Overlays, Compression & ELA ───────────────
    fam3_1 = 0.0
    fam3_2 = 0.0
    qm = quality_res.get("metrics") or {}
    q1_m = qm.get("image_1") or {}
    q2_m = qm.get("image_2") or {}

    if quality_res.get("higher_detail_image") == "image_1":
        fam3_1 += 1.2
        evidence.extend([f for f in quality_res["findings"] if "detail" in f])
    elif quality_res.get("higher_detail_image") == "image_2":
        fam3_2 += 1.2
        evidence.extend([f for f in quality_res["findings"] if "detail" in f])

    if quality_res.get("overlay_owner") == "image_1":
        fam3_2 += 1.7
        evidence.append("Image 1 contains painted overlay/banner regions over clean background in Image 2.")
    elif quality_res.get("overlay_owner") == "image_2":
        fam3_1 += 1.7
        evidence.append("Image 2 contains painted overlay/banner regions over clean background in Image 1.")

    ela_wv = qm.get("in_region_ela_wavelet") or {}
    if ela_wv.get("ela_suspect") == "image_1":
        fam3_2 += 1.0
        evidence.append("Error Level Analysis (ELA) indicates inconsistent re-compression inside an edited region of Image 1.")
    elif ela_wv.get("ela_suspect") == "image_2":
        fam3_1 += 1.0
        evidence.append("Error Level Analysis (ELA) indicates inconsistent re-compression inside an edited region of Image 2.")

    if ela_wv.get("wavelet_suspect") == "image_1":
        fam3_2 += 0.9
        evidence.append("Wavelet micro-noise (HH1) shifts abnormally inside the differing region of Image 1.")
    elif ela_wv.get("wavelet_suspect") == "image_2":
        fam3_1 += 0.9
        evidence.append("Wavelet micro-noise (HH1) shifts abnormally inside the differing region of Image 2.")

    jm = jpeg_res.get("metrics") or {}
    b1 = (jm.get("image_1") or {}).get("blockiness", 0.0)
    b2 = (jm.get("image_2") or {}).get("blockiness", 0.0)
    if jpeg_res.get("cleaner_image") == "image_1":
        fam3_1 += 0.9
        evidence.extend(jpeg_res["findings"])
    elif jpeg_res.get("cleaner_image") == "image_2":
        fam3_2 += 0.9
        evidence.extend(jpeg_res["findings"])

    # Subtle CFA + Wavelet retention (calibrated to avoid noise false positives)
    cfa1, cfa2 = q1_m.get("cfa_periodicity", 0.0), q2_m.get("cfa_periodicity", 0.0)
    if cfa1 >= 0.008 and cfa1 >= cfa2 * 1.8:
        fam3_1 += 0.65
        evidence.append(f"Image 1 preserves stronger 2x2 camera color-filter (CFA) pixel traces ({cfa1} vs {cfa2}).")
    elif cfa2 >= 0.008 and cfa2 >= cfa1 * 1.8:
        fam3_2 += 0.65
        evidence.append(f"Image 2 preserves stronger 2x2 camera color-filter (CFA) pixel traces ({cfa2} vs {cfa1}).")

    w1, w2 = q1_m.get("wavelet_hh_sigma", 0.0), q2_m.get("wavelet_hh_sigma", 0.0)
    if not q1_m.get("suspected_upscale") and w1 >= 0.08 and w1 >= w2 * 1.10 and b1 <= b2 + 0.04:
        fam3_1 += 0.65
        evidence.append(f"Image 1 retains finer high-frequency wavelet noise (σ={w1} vs {w2}).")
    elif not q2_m.get("suspected_upscale") and w2 >= 0.08 and w2 >= w1 * 1.10 and b2 <= b1 + 0.04:
        fam3_2 += 0.65
        evidence.append(f"Image 2 retains finer high-frequency wavelet noise (σ={w2} vs {w1}).")

    if catnet_res.get("status") == "success":
        if catnet_res.get("higher_anomaly_image") == "image_1":
            fam3_2 += 0.9
            evidence.extend(catnet_res["findings"])
        elif catnet_res.get("higher_anomaly_image") == "image_2":
            fam3_1 += 0.9
            evidence.extend(catnet_res["findings"])

    score_1 += min(2.6, fam3_1)
    score_2 += min(2.6, fam3_2)
    if fam3_1 > fam3_2:
        families_1 += 1
    elif fam3_2 > fam3_1:
        families_2 += 1

    # ── Family 4: Camera Origin & Metadata (PRNU + RAW + EXIF) ───────────────
    fam4_1 = 0.0
    fam4_2 = 0.0
    if prnu_res.get("status") == "success":
        if prnu_res.get("favors") == "image_1":
            fam4_1 += 1.4
            evidence.extend(prnu_res["findings"])
        elif prnu_res.get("favors") == "image_2":
            fam4_2 += 1.4
            evidence.extend(prnu_res["findings"])

    m1 = (jm.get("image_1") or {}).get("metadata") or {}
    m2 = (jm.get("image_2") or {}).get("metadata") or {}
    if m1.get("ai_hint") and not m2.get("ai_hint"):
        fam4_2 += 1.4
        evidence.append("Image 1 metadata carries AI generation/editing markers absent in Image 2.")
    elif m2.get("ai_hint") and not m1.get("ai_hint"):
        fam4_1 += 1.4
        evidence.append("Image 2 metadata carries AI generation/editing markers absent in Image 1.")
    elif m1.get("editor_hits") and not m2.get("editor_hits"):
        fam4_2 += 1.0
        evidence.append(f"Image 1 metadata references editing software ({', '.join(m1['editor_hits'])}).")
    elif m2.get("editor_hits") and not m1.get("editor_hits"):
        fam4_1 += 1.0
        evidence.append(f"Image 2 metadata references editing software ({', '.join(m2['editor_hits'])}).")
    elif m1.get("has_camera_exif") and not m1.get("editor_hits") and not m2.get("has_camera_exif"):
        fam4_1 += 1.0
        evidence.append("Image 1 retains camera optics EXIF metadata while Image 2's camera metadata is missing.")
    elif m2.get("has_camera_exif") and not m2.get("editor_hits") and not m1.get("has_camera_exif"):
        fam4_2 += 1.0
        evidence.append("Image 2 retains camera optics EXIF metadata while Image 1's camera metadata is missing.")

    score_1 += min(1.8, fam4_1)
    score_2 += min(1.8, fam4_2)
    if fam4_1 > fam4_2:
        families_1 += 1
    elif fam4_2 > fam4_1:
        families_2 += 1

    # ── Decision & Confidence Calibration ────────────────────────────────────
    margin = abs(score_1 - score_2)
    has_conflict = (score_1 >= 1.2 and score_2 >= 1.2 and margin < 1.0)

    likely_orig = None
    likely_deriv = None
    winner_families = 0
    if not has_conflict and margin >= 0.9:
        if score_1 > score_2:
            likely_orig, likely_deriv = "image_1", "image_2"
            winner_families = families_1
        else:
            likely_orig, likely_deriv = "image_2", "image_1"
            winner_families = families_2

    if has_conflict:
        verdict = "DISPUTED_ORIGIN"
        confidence = "LOW"
        evidence.append("Conflicting forensic indicators point in opposite directions between Image 1 and Image 2.")
    elif likely_orig is not None and first_registered and first_registered != likely_orig:
        verdict = "DISPUTED_ORIGIN"
        confidence = "HIGH" if (winner_families >= 2 and margin >= 2.0) else ("MODERATE" if margin >= 1.35 else "LOW")
    elif likely_orig == "image_1":
        verdict = "LIKELY_ORIGINAL"
        confidence = "HIGH" if (winner_families >= 2 and margin >= 2.0) else ("MODERATE" if margin >= 1.35 else "LOW")
    elif likely_orig == "image_2":
        verdict = "LIKELY_DERIVED"
        confidence = "HIGH" if (winner_families >= 2 and margin >= 2.0) else ("MODERATE" if margin >= 1.35 else "LOW")
    else:
        verdict = "INCONCLUSIVE"
        confidence = "INCONCLUSIVE"

    hw_ok = capture_tier_1 == "hardware_attested" or capture_tier_2 == "hardware_attested"
    capture_auth = "ESTABLISHED_TIER_C" if hw_ok else "NOT_ESTABLISHED"

    limitations = [
        "Forensic indicators (TruFor, Noiseprint++, SIFT/RANSAC, FFT, ELA) provide supporting evidence, not mathematical certainty.",
    ]
    if not hw_ok:
        limitations.append("Capture-time authenticity is not established (no shutter-time Tier C hardware signature).")
    if trufor_res.get("status") != "success":
        limitations.append("TruFor pretrained neural model did not run; verdict relies on classical CV & signal forensics.")
    if catnet_res.get("status") != "success":
        limitations.append("CAT-Net neural JPEG model is unavailable; compression analysis used quantization tables, blockiness, and ELA.")
    if prnu_res.get("status") != "success":
        limitations.append("No same-sensor sister reference image or RAW/DNG file was provided for PRNU camera verification.")

    if not evidence:
        evidence.append("Both images have nearly identical framing, noise, and compression without clear directional asymmetry.")

    transformations = _detect_transformations(crop_res, quality_res, jpeg_res, trufor_res, noise_res)

    return {
        "verdict": verdict,
        "likely_original": likely_orig,
        "likely_derived": likely_deriv,
        "confidence": confidence,
        "first_registered": first_registered,
        "capture_authentication": capture_auth,
        "transformations_detected": transformations,
        "evidence": evidence,
        "limitations": limitations,
        "family_scores": {"image_1": round(score_1, 2), "image_2": round(score_2, 2)},
    }
