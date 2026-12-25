"""Original vs Derived Image Detection Engine (image_ancestry.py).

Implements six independent classical computer vision & digital image forensics modules:
  A. Crop Detection (SIFT + RANSAC bidirectional homography & outer-scene check)
  B. Resolution & Detail Analysis (dimensions, Laplacian variance, 2D FFT, upscaling check)
  C. Compression & ELA Analysis (JPEG quantization tables, 8x8 blockiness, Error Level Analysis)
  D. Overlay Detection (text banners, painted boxes, screenshot UI frames, texture continuity)
  E. Splicing & Noise Analysis (local block noise variance + ELA inconsistency + SSIM residuals)
  F. Camera Evidence (RAW/DNG container detection + optional PRNU sensor correlation)

Design principles:
- Upload order / timestamps NEVER determine original authorship.
- No single indicator is treated as conclusive proof.
- Reports confidence + transparent forensic limitations instead of claiming certainty.
"""

from __future__ import annotations

import io
from typing import Any

import cv2
import numpy as np
from PIL import Image

from diff_forensics import _fft_high_freq_energy, bgr_to_data_url, compute_forensic_diff
from fingerprint import extract_local_features, match_and_align
from pixel_forensics import (
    analyze_in_region_ela_and_wavelet,
    analyze_metadata_forensics,
    analyze_wavelet_and_cfa,
)
from prnu_check import compare_prnu_residuals, detect_raw_format
from transforms import pil_to_bgr


def _decode_bytes(raw_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        return pil_to_bgr(im)


def _jpeg_info(raw_bytes: bytes) -> dict[str, Any]:
    """Inspect JPEG header & quantization tables if image is JPEG."""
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
    """Measure 8x8 JPEG block-boundary gradient discontinuity relative to interior pixels."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    if h < 32 or w < 32:
        return 0.0
    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))
    # Boundaries sit at indices 7, 15, 23...
    bx_idx = np.arange(7, dx.shape[1], 8)
    by_idx = np.arange(7, dy.shape[0], 8)
    mask_x = np.ones(dx.shape[1], dtype=bool)
    mask_x[bx_idx] = False
    mask_y = np.ones(dy.shape[0], dtype=bool)
    mask_y[by_idx] = False

    b_energy = (float(np.mean(dx[:, bx_idx])) + float(np.mean(dy[by_idx, :]))) * 0.5
    i_energy = (float(np.mean(dx[:, mask_x])) + float(np.mean(dy[mask_y, :]))) * 0.5
    # > 1.0 indicates visible 8x8 block boundaries
    return round(b_energy / max(i_energy, 1e-3), 3)


def _compute_ela_stats(img_bgr: np.ndarray, quality: int = 90) -> dict[str, Any]:
    """Compute Error Level Analysis (ELA) statistics via JPEG re-save at Q90."""
    rgb = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    with Image.open(buf) as re_im:
        re_bgr = pil_to_bgr(re_im)
    diff = np.abs(img_bgr.astype(np.float32) - re_bgr.astype(np.float32))
    ela_gray = np.mean(diff, axis=2)
    mean_ela = float(np.mean(ela_gray))
    std_ela = float(np.std(ela_gray))

    # Grid-level ELA variance spikes highlight localized pasted/overlaid regions
    h, w = ela_gray.shape
    gh, gw = max(16, h // 8), max(16, w // 8)
    block_means = []
    for y in range(0, h - gh + 1, gh):
        for x in range(0, w - gw + 1, gw):
            block_means.append(float(np.mean(ela_gray[y : y + gh, x : x + gw])))
    bm = np.asarray(block_means, dtype=np.float32) if block_means else np.array([mean_ela], dtype=np.float32)
    med_b = float(np.median(bm))
    mad_b = float(np.median(np.abs(bm - med_b))) + 1e-3
    outlier_blocks = int(np.sum((bm - med_b) > max(2.5, 4.5 * mad_b)))

    return {
        "mean_ela": round(mean_ela, 3),
        "std_ela": round(std_ela, 3),
        "outlier_blocks": outlier_blocks,
        "ela_gray": ela_gray,
    }


def _block_noise_inconsistency(img_bgr: np.ndarray) -> dict[str, Any]:
    """Module E helper: estimate local high-pass noise variance across 8x8 spatial blocks."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    noise = gray - denoised
    h, w = noise.shape
    bh, bw = max(24, h // 8), max(24, w // 8)
    stds = []
    for y in range(0, h - bh + 1, bh):
        for x in range(0, w - bw + 1, bw):
            patch_g = gray[y : y + bh, x : x + bw]
            # Skip near-flat sky/solid margins from natural noise-floor estimate
            if float(np.std(patch_g)) > 4.0:
                stds.append(float(np.std(noise[y : y + bh, x : x + bw])))
    if len(stds) < 4:
        return {"noise_median": 0.0, "noise_cv": 0.0, "outlier_count": 0}
    arr = np.asarray(stds, dtype=np.float32)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) + 1e-3
    outliers = int(np.sum(np.abs(arr - med) > max(1.5, 4.0 * mad)))
    cv_val = float(np.std(arr) / max(med, 1e-3))
    return {
        "noise_median": round(med, 3),
        "noise_cv": round(cv_val, 3),
        "outlier_count": outliers,
    }


def _upscaling_artifact_check(img_bgr: np.ndarray) -> dict[str, Any]:
    """Detect whether an image looks artificially upscaled or over-sharpened.

    Upscaled images have large pixel dimensions but severely depleted high-frequency FFT energy
    relative to mid-frequency energy, whereas over-sharpened images show excessive overshoot.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    fft_high = _fft_high_freq_energy(gray)
    # Also inspect very-high ring (r >= 64 on 256x256 FFT)
    norm_p = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    norm_p -= float(np.mean(norm_p))
    mag = np.abs(np.fft.fftshift(np.fft.fft2(norm_p))) ** 2
    yy, xx = np.ogrid[:256, :256]
    dist = np.sqrt((yy - 128) ** 2 + (xx - 128) ** 2)
    tot = float(np.sum(mag)) + 1e-8
    very_high = float(np.sum(mag[dist >= 64.0])) / tot

    suspected_upscale = (max(h, w) >= 700 and fft_high < 0.015 and lap_var < 60.0)
    return {
        "dims": [w, h],
        "pixels": w * h,
        "laplacian_var": round(lap_var, 2),
        "fft_high_energy": fft_high,
        "fft_very_high_energy": round(very_high, 5),
        "suspected_upscale": bool(suspected_upscale),
    }


def _exterior_scene_stats(
    outer_bgr: np.ndarray,
    inner_bgr: np.ndarray,
    H_inner_to_outer: np.ndarray,
    outer_pts: np.ndarray,
) -> dict[str, Any]:
    """Measure how much genuine scene lies outside `inner` inside `outer`."""
    oh, ow = outer_bgr.shape[:2]
    ih, iw = inner_bgr.shape[:2]
    inner_ones = np.full((ih, iw), 255, dtype=np.uint8)
    inner_in_outer = cv2.warpPerspective(inner_ones, H_inner_to_outer, (ow, oh), flags=cv2.INTER_NEAREST)
    outside = inner_in_outer == 0
    outside_pct = round(100.0 * float(np.sum(outside)) / max(ow * oh, 1), 1)

    # How much of inner fits inside outer?
    try:
        H_outer_to_inner = np.linalg.inv(H_inner_to_outer)
        outer_ones = np.full((oh, ow), 255, dtype=np.uint8)
        outer_in_inner = cv2.warpPerspective(outer_ones, H_outer_to_inner, (iw, ih), flags=cv2.INTER_NEAREST)
        inner_covered_pct = round(100.0 * float(np.sum(outer_in_inner > 0)) / max(iw * ih, 1), 1)
    except np.linalg.LinAlgError:
        inner_covered_pct = 0.0

    ext_dom = 1.0
    ext_kp_frac = 0.0
    if int(np.sum(outside)) > 400:
        pix = outer_bgr[outside].astype(np.float32)
        med = np.median(pix, axis=0)
        ext_dom = round(float(np.mean(np.linalg.norm(pix - med, axis=1) < 28.0)), 3)
        if len(outer_pts) > 0:
            xs = np.clip(np.round(outer_pts[:, 0]).astype(int), 0, ow - 1)
            ys = np.clip(np.round(outer_pts[:, 1]).astype(int), 0, oh - 1)
            ext_kp_frac = round(float(np.sum(outside[ys, xs])) / len(outer_pts), 3)

    is_genuine_superset = (
        outside_pct >= 14.0
        and inner_covered_pct >= 80.0
        and ext_kp_frac >= 0.08
        and ext_dom <= 0.58
    )
    is_ui_padding = outside_pct >= 12.0 and ext_dom > 0.68
    return {
        "outside_pct": outside_pct,
        "inner_covered_pct": inner_covered_pct,
        "exterior_dom_pct": ext_dom,
        "exterior_kp_frac": ext_kp_frac,
        "is_genuine_superset": bool(is_genuine_superset),
        "is_ui_padding": bool(is_ui_padding),
    }


def analyze_crop_relationship(
    img_a: np.ndarray,
    feat_a: dict[str, Any],
    img_b: np.ndarray,
    feat_b: dict[str, Any],
) -> dict[str, Any]:
    """Module A: Bidirectional SIFT + RANSAC crop & containment analysis."""
    sh_a, sh_b = img_a.shape[:2], img_b.shape[:2]
    b_to_a = match_and_align(feat_b, feat_a, sh_b, sh_a)
    a_to_b = match_and_align(feat_a, feat_b, sh_a, sh_b)

    if not b_to_a["matched"] and not a_to_b["matched"]:
        return {
            "matched": False,
            "wider_image": None,
            "confidence": 0.0,
            "detail": "Images did not achieve SIFT + RANSAC geometric consensus.",
        }

    ext_a = (
        _exterior_scene_stats(img_a, img_b, b_to_a["homography"], feat_a["pts"])
        if b_to_a["matched"]
        else {"is_genuine_superset": False, "outside_pct": 0.0, "is_ui_padding": False}
    )
    ext_b = (
        _exterior_scene_stats(img_b, img_a, a_to_b["homography"], feat_b["pts"])
        if a_to_b["matched"]
        else {"is_genuine_superset": False, "outside_pct": 0.0, "is_ui_padding": False}
    )

    wider = None
    conf = 0.0
    if ext_a["is_genuine_superset"] and not ext_b["is_genuine_superset"]:
        wider = "image_A"
        conf = round(float(np.clip(ext_a["outside_pct"] / 60.0 * 0.7 + ext_a["exterior_kp_frac"], 0.45, 0.96)), 2)
        detail = f"Image A contains {ext_a['outside_pct']}% wider natural scene outside Image B's frame."
    elif ext_b["is_genuine_superset"] and not ext_a["is_genuine_superset"]:
        wider = "image_B"
        conf = round(float(np.clip(ext_b["outside_pct"] / 60.0 * 0.7 + ext_b["exterior_kp_frac"], 0.45, 0.96)), 2)
        detail = f"Image B contains {ext_b['outside_pct']}% wider natural scene outside Image A's frame."
    else:
        detail = "Both images cover approximately the same field of view."

    return {
        "matched": True,
        "wider_image": wider,
        "confidence": conf,
        "inliers_a_to_b": a_to_b["inliers"],
        "inliers_b_to_a": b_to_a["inliers"],
        "a_exterior": {k: v for k, v in ext_a.items()},
        "b_exterior": {k: v for k, v in ext_b.items()},
        "a_to_b": a_to_b,
        "b_to_a": b_to_a,
        "detail": detail,
    }


def analyze_resolution_and_detail(
    img_a: np.ndarray,
    img_b: np.ndarray,
    crop_res: dict[str, Any],
) -> dict[str, Any]:
    """Module B: Resolution, Laplacian variance, 2D FFT high-frequency energy & upscale detection."""
    up_a = _upscaling_artifact_check(img_a)
    up_b = _upscaling_artifact_check(img_b)

    # Compare overlapping effective detail strictly inside the aligned overlap region!
    res_ratio_b_over_a = 1.0
    sharp_ratio_b_over_a = round(up_b["laplacian_var"] / max(up_a["laplacian_var"], 1.0), 2)
    fft_ratio_b_over_a = round(up_b["fft_high_energy"] / max(up_a["fft_high_energy"], 1e-6), 2)

    if crop_res.get("matched") and crop_res.get("b_to_a", {}).get("matched"):
        H = crop_res["b_to_a"]["homography"]
        ah, aw = img_a.shape[:2]
        bh, bw = img_b.shape[:2]
        try:
            H_inv = np.linalg.inv(H)
            a_in_b = cv2.warpPerspective(np.full((ah, aw), 255, np.uint8), H_inv, (bw, bh), flags=cv2.INTER_NEAREST) > 0
            b_in_a = cv2.warpPerspective(np.full((bh, bw), 255, np.uint8), H, (aw, ah), flags=cv2.INTER_NEAREST) > 0
            area_in_b = float(np.sum(a_in_b))
            area_in_a = float(np.sum(b_in_a))
            res_ratio_b_over_a = round(area_in_b / max(area_in_a, 1.0), 2)
            if int(area_in_a) > 400 and int(area_in_b) > 400:
                ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
                gb = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
                lap_a = float(np.var(cv2.Laplacian(ga, cv2.CV_64F)[b_in_a]))
                lap_b = float(np.var(cv2.Laplacian(gb, cv2.CV_64F)[a_in_b]))
                sharp_ratio_b_over_a = round(lap_b / max(lap_a, 1.0), 2)
                fft_a = _fft_high_freq_energy(ga, b_in_a)
                fft_b = _fft_high_freq_energy(gb, a_in_b)
                fft_ratio_b_over_a = round(fft_b / max(fft_a, 1e-6), 2)
        except np.linalg.LinAlgError:
            pass

    higher_detail = None
    if not up_b["suspected_upscale"] and (res_ratio_b_over_a >= 1.18 or (sharp_ratio_b_over_a >= 1.18 and fft_ratio_b_over_a >= 1.08)):
        higher_detail = "image_B"
    elif not up_a["suspected_upscale"] and (res_ratio_b_over_a <= 0.84 or (sharp_ratio_b_over_a <= 0.85 and fft_ratio_b_over_a <= 0.92)):
        higher_detail = "image_A"

    return {
        "image_A": up_a,
        "image_B": up_b,
        "overlap_res_ratio_b_over_a": res_ratio_b_over_a,
        "sharpness_ratio_b_over_a": sharp_ratio_b_over_a,
        "fft_ratio_b_over_a": fft_ratio_b_over_a,
        "higher_detail_image": higher_detail,
    }


def analyze_compression_and_ela(
    raw_a: bytes,
    img_a: np.ndarray,
    raw_b: bytes,
    img_b: np.ndarray,
) -> dict[str, Any]:
    """Module C: JPEG quantization tables, 8x8 blockiness, and Error Level Analysis."""
    ja = _jpeg_info(raw_a)
    jb = _jpeg_info(raw_b)
    ba = _blockiness_score(img_a)
    bb = _blockiness_score(img_b)
    ela_a = _compute_ela_stats(img_a)
    ela_b = _compute_ela_stats(img_b)

    cleaner = None
    notes: list[str] = []
    if ja["qtable_mean"] is not None and jb["qtable_mean"] is not None:
        if ja["qtable_mean"] < jb["qtable_mean"] * 0.92:
            cleaner = "image_A"
            notes.append(f"Image A JPEG quantization is finer (mean Q-table {ja['qtable_mean']} vs {jb['qtable_mean']}).")
        elif jb["qtable_mean"] < ja["qtable_mean"] * 0.92:
            cleaner = "image_B"
            notes.append(f"Image B JPEG quantization is finer (mean Q-table {jb['qtable_mean']} vs {ja['qtable_mean']}).")

    if ba > bb + 0.08:
        cleaner = cleaner or "image_B"
        notes.append(f"Image A shows stronger 8x8 JPEG block artifacts ({ba} vs {bb}).")
    elif bb > ba + 0.08:
        cleaner = cleaner or "image_A"
        notes.append(f"Image B shows stronger 8x8 JPEG block artifacts ({bb} vs {ba}).")
    elif ja["format"] == "PNG" and jb["format"] == "JPEG" and (jb["qtable_mean"] or 0) > 8.0:
        cleaner = cleaner or "image_A"
        notes.append(f"Image A is lossless PNG while Image B is lossy JPEG (Q-table mean {jb['qtable_mean']}).")
    elif jb["format"] == "PNG" and ja["format"] == "JPEG" and (ja["qtable_mean"] or 0) > 8.0:
        cleaner = cleaner or "image_B"
        notes.append(f"Image B is lossless PNG while Image A is lossy JPEG (Q-table mean {ja['qtable_mean']}).")

    return {
        "image_A": {**ja, "blockiness": ba, "mean_ela": ela_a["mean_ela"], "std_ela": ela_a["std_ela"], "ela_outlier_blocks": ela_a["outlier_blocks"]},
        "image_B": {**jb, "blockiness": bb, "mean_ela": ela_b["mean_ela"], "std_ela": ela_b["std_ela"], "ela_outlier_blocks": ela_b["outlier_blocks"]},
        "cleaner_compression_image": cleaner,
        "notes": notes,
    }


def analyze_overlays_and_splicing(
    img_a: np.ndarray,
    img_b: np.ndarray,
    crop_res: dict[str, Any],
) -> dict[str, Any]:
    """Modules D & E: Overlay detection, screenshot UI borders, splicing & noise consistency."""
    noise_a = _block_noise_inconsistency(img_a)
    noise_b = _block_noise_inconsistency(img_b)

    if not crop_res.get("matched"):
        return {
            "edit_detected": False,
            "overlay_owner": None,
            "noise_a": noise_a,
            "noise_b": noise_b,
            "diff": None,
        }

    # Check A as reference vs B, and B as reference vs A
    b_to_a = crop_res["b_to_a"]
    a_to_b = crop_res["a_to_b"]
    diff_ab = None
    diff_ba = None
    if b_to_a["matched"]:
        diff_ab = compute_forensic_diff(
            img_a, img_b, b_to_a["homography"],
            inlier_box=b_to_a.get("inlier_box"), proj_corners=b_to_a.get("proj_corners"),
        )
    if a_to_b["matched"]:
        diff_ba = compute_forensic_diff(
            img_b, img_a, a_to_b["homography"],
            inlier_box=a_to_b.get("inlier_box"), proj_corners=a_to_b.get("proj_corners"),
        )

    overlay_owner = None
    splice_suspect = None
    if diff_ab and diff_ab.get("ref_looks_altered"):
        overlay_owner = "image_A"
    elif diff_ba and diff_ba.get("ref_looks_altered"):
        overlay_owner = "image_B"
    elif crop_res.get("a_exterior", {}).get("is_ui_padding") and not crop_res.get("b_exterior", {}).get("is_ui_padding"):
        overlay_owner = "image_A"
    elif crop_res.get("b_exterior", {}).get("is_ui_padding") and not crop_res.get("a_exterior", {}).get("is_ui_padding"):
        overlay_owner = "image_B"

    # If localized edit exists without a flat overlay, compare local noise & ELA inside differing region vs background
    primary_diff = diff_ab or diff_ba
    if overlay_owner is None and primary_diff and primary_diff.get("edit_detected"):
        if b_to_a["matched"]:
            try:
                ah, aw = img_a.shape[:2]
                bh, bw = img_b.shape[:2]
                warped_b = cv2.warpPerspective(img_b, b_to_a["homography"], (aw, ah))
                valid_m = cv2.warpPerspective(np.full((bh, bw), 255, np.uint8), b_to_a["homography"], (aw, ah), flags=cv2.INTER_NEAREST) > 0
                ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY).astype(np.float32)
                gb = cv2.cvtColor(warped_b, cv2.COLOR_BGR2GRAY).astype(np.float32)
                diff_m = (np.abs(cv2.GaussianBlur(ga, (5, 5), 0) - cv2.GaussianBlur(gb, (5, 5), 0)) > 22.0) & valid_m
                bg_m = (~diff_m) & valid_m
                if int(np.sum(diff_m)) > 150 and int(np.sum(bg_m)) > 400:
                    na = ga - cv2.GaussianBlur(ga, (5, 5), 0)
                    nb = gb - cv2.GaussianBlur(gb, (5, 5), 0)
                    # Relative noise shift inside edited zone vs image's own clean background
                    shift_a = abs(float(np.std(na[diff_m])) - float(np.std(na[bg_m]))) / max(float(np.std(na[bg_m])), 1.0)
                    shift_b = abs(float(np.std(nb[diff_m])) - float(np.std(nb[bg_m]))) / max(float(np.std(nb[bg_m])), 1.0)
                    if shift_b > shift_a + 0.25:
                        splice_suspect = "image_B"
                    elif shift_a > shift_b + 0.25:
                        splice_suspect = "image_A"
            except Exception:
                pass
        if splice_suspect is None:
            if noise_a["outlier_count"] >= noise_b["outlier_count"] + 2 or noise_a["noise_cv"] > noise_b["noise_cv"] + 0.25:
                splice_suspect = "image_A"
            elif noise_b["outlier_count"] >= noise_a["outlier_count"] + 2 or noise_b["noise_cv"] > noise_a["noise_cv"] + 0.25:
                splice_suspect = "image_B"

    return {
        "edit_detected": bool(primary_diff and primary_diff.get("edit_detected")),
        "changed_area_pct": primary_diff.get("changed_area_pct", 0.0) if primary_diff else 0.0,
        "global_ssim": primary_diff.get("global_ssim", 1.0) if primary_diff else 1.0,
        "overlay_owner": overlay_owner,
        "splice_suspect": splice_suspect,
        "a_has_ui_frame": bool(crop_res.get("a_exterior", {}).get("is_ui_padding")),
        "b_has_ui_frame": bool(crop_res.get("b_exterior", {}).get("is_ui_padding")),
        "noise_a": noise_a,
        "noise_b": noise_b,
        "heatmap_data_url": primary_diff.get("heatmap_data_url") if primary_diff else None,
        "crop_map_data_url": primary_diff.get("crop_map_data_url") if primary_diff else None,
        "aligned_a_url": primary_diff.get("aligned_ref_url") if primary_diff else None,
        "aligned_b_url": primary_diff.get("aligned_suspect_url") if primary_diff else None,
    }


def analyze_camera_evidence(
    img_a: np.ndarray,
    img_b: np.ndarray,
    raw_a: bytes,
    raw_b: bytes,
    filename_a: str = "",
    filename_b: str = "",
    camera_ref_bytes: bytes | None = None,
    camera_ref_filename: str = "",
) -> dict[str, Any]:
    """Module F: Optional RAW/DNG header checks and PRNU correlation with a sister camera photo."""
    raw_info_a = detect_raw_format(raw_a, filename_a)
    raw_info_b = detect_raw_format(raw_b, filename_b)
    prnu_a = None
    prnu_b = None
    ref_raw_info = None
    favors = None

    if camera_ref_bytes:
        ref_raw_info = detect_raw_format(camera_ref_bytes, camera_ref_filename)
        try:
            ref_bgr = _decode_bytes(camera_ref_bytes)
            prnu_a = compare_prnu_residuals(img_a, ref_bgr)
            prnu_b = compare_prnu_residuals(img_b, ref_bgr)
            if prnu_a["ncc"] >= 0.10 and prnu_a["ncc"] > prnu_b["ncc"] + 0.05:
                favors = "image_A"
            elif prnu_b["ncc"] >= 0.10 and prnu_b["ncc"] > prnu_a["ncc"] + 0.05:
                favors = "image_B"
        except Exception:
            pass

    if raw_info_a["is_raw_container"] and not raw_info_b["is_raw_container"]:
        favors = favors or "image_A"
    elif raw_info_b["is_raw_container"] and not raw_info_a["is_raw_container"]:
        favors = favors or "image_B"

    return {
        "image_A_raw": raw_info_a,
        "image_B_raw": raw_info_b,
        "camera_ref_raw": ref_raw_info,
        "prnu_vs_image_A": prnu_a,
        "prnu_vs_image_B": prnu_b,
        "favors": favors,
    }


def investigate_image_ancestry(
    raw_a: bytes,
    raw_b: bytes,
    *,
    filename_a: str = "image_A",
    filename_b: str = "image_B",
    first_registered: str | None = None,  # "image_A" | "image_B" | None
    capture_tier_a: str | None = None,
    capture_tier_b: str | None = None,
    camera_ref_bytes: bytes | None = None,
    camera_ref_filename: str = "",
    precomputed_a: tuple[np.ndarray, dict[str, Any]] | None = None,
    precomputed_b: tuple[np.ndarray, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Full order-independent Original vs. Derived forensic investigation on two images."""
    img_a, feat_a = precomputed_a if precomputed_a is not None else (_decode_bytes(raw_a), None)
    if feat_a is None:
        feat_a = extract_local_features(img_a)
    img_b, feat_b = precomputed_b if precomputed_b is not None else (_decode_bytes(raw_b), None)
    if feat_b is None:
        feat_b = extract_local_features(img_b)

    mod_crop = analyze_crop_relationship(img_a, feat_a, img_b, feat_b)
    mod_detail = analyze_resolution_and_detail(img_a, img_b, mod_crop)
    mod_comp = analyze_compression_and_ela(raw_a, img_a, raw_b, img_b)
    mod_overlay = analyze_overlays_and_splicing(img_a, img_b, mod_crop)
    mod_cam = analyze_camera_evidence(
        img_a, img_b, raw_a, raw_b,
        filename_a=filename_a, filename_b=filename_b,
        camera_ref_bytes=camera_ref_bytes, camera_ref_filename=camera_ref_filename,
    )
    meta_a = analyze_metadata_forensics(raw_a)
    meta_b = analyze_metadata_forensics(raw_b)
    pix_a = analyze_wavelet_and_cfa(img_a)
    pix_b = analyze_wavelet_and_cfa(img_b)
    region_ela_wv = (
        analyze_in_region_ela_and_wavelet(img_a, img_b, mod_crop["b_to_a"]["homography"])
        if (mod_crop.get("matched") and mod_overlay.get("edit_detected") and mod_crop.get("b_to_a", {}).get("matched"))
        else {"ela_suspect": None, "wavelet_suspect": None}
    )
    mod_pixel_meta = {
        "metadata_A": meta_a,
        "metadata_B": meta_b,
        "wavelet_cfa_A": pix_a,
        "wavelet_cfa_B": pix_b,
        "in_region_ela_wavelet": region_ela_wv,
    }

    if not mod_crop["matched"]:
        return {
            "verdict": "UNRELATED",
            "likely_original": None,
            "likely_derived": None,
            "confidence": "INCONCLUSIVE",
            "evidence": ["Images do not share enough matching geometric features to establish ancestry."],
            "first_registered": first_registered,
            "capture_authentication": (
                "ESTABLISHED_TIER_C"
                if (capture_tier_a == "hardware_attested" or capture_tier_b == "hardware_attested")
                else "NOT_ESTABLISHED"
            ),
            "limitations": [
                "Extreme cropping, heavy blur, or unrelated scenes cannot be linked via RANSAC."
            ],
            "modules": {
                "crop_detection": {k: v for k, v in mod_crop.items() if k not in ("a_to_b", "b_to_a")},
                "resolution_detail": mod_detail,
                "compression_ela": mod_comp,
                "overlay_detection": mod_overlay,
                "camera_evidence": mod_cam,
                "pixel_and_metadata": mod_pixel_meta,
            },
        }

    # Combine independent forensic evidence (upload timestamps are NEVER weighted!)
    score_a = 0.0
    score_b = 0.0
    evidence: list[str] = []
    signals_for_a = 0
    signals_for_b = 0

    # 1. Crop / superset evidence
    if mod_crop["wider_image"] == "image_A":
        score_a += 2.2
        signals_for_a += 1
        evidence.append("Image A contains a wider matching natural scene outside Image B's borders.")
    elif mod_crop["wider_image"] == "image_B":
        score_b += 2.2
        signals_for_b += 1
        evidence.append("Image B contains a wider matching natural scene outside Image A's borders.")

    # 2. Resolution / detail / FFT evidence
    if mod_detail["higher_detail_image"] == "image_A":
        score_a += 1.4
        signals_for_a += 1
        evidence.append("Image A retains higher native detail and high-frequency energy than Image B.")
    elif mod_detail["higher_detail_image"] == "image_B":
        score_b += 1.4
        signals_for_b += 1
        evidence.append("Image B retains higher native detail and high-frequency energy than Image A.")

    # 3. Compression / JPEG quantization / blockiness evidence
    if mod_comp["cleaner_compression_image"] == "image_A":
        score_a += 1.0
        signals_for_a += 1
        evidence.extend(mod_comp["notes"])
    elif mod_comp["cleaner_compression_image"] == "image_B":
        score_b += 1.0
        signals_for_b += 1
        evidence.extend(mod_comp["notes"])

    # 4. Overlay / screenshot UI / splicing asymmetry evidence
    if mod_overlay["overlay_owner"] == "image_A":
        score_b += 1.8
        signals_for_b += 1
        evidence.append("Image A contains added overlay/banner regions or screenshot UI framing not present in Image B.")
    elif mod_overlay["overlay_owner"] == "image_B":
        score_a += 1.8
        signals_for_a += 1
        evidence.append("Image B contains added overlay/banner regions or screenshot UI framing not present in Image A.")
    elif mod_overlay.get("splice_suspect") == "image_A":
        score_b += 1.3
        signals_for_b += 1
        evidence.append("Image A exhibits stronger local noise inconsistency across the altered region.")
    elif mod_overlay.get("splice_suspect") == "image_B":
        score_a += 1.3
        signals_for_a += 1
        evidence.append("Image B exhibits stronger local noise inconsistency across the altered region.")

    # 5. In-region ELA & Wavelet HH1 splicing/manipulation checks
    if region_ela_wv.get("ela_suspect") == "image_A":
        score_b += 1.4
        signals_for_b += 1
        evidence.append("Error Level Analysis (ELA) shows inconsistent re-compression inside an altered region of Image A.")
    elif region_ela_wv.get("ela_suspect") == "image_B":
        score_a += 1.4
        signals_for_a += 1
        evidence.append("Error Level Analysis (ELA) shows inconsistent re-compression inside an altered region of Image B.")

    if region_ela_wv.get("wavelet_suspect") == "image_A":
        score_b += 1.3
        signals_for_b += 1
        evidence.append("Wavelet high-frequency noise (HH1) shifts sharply inside the differing region of Image A.")
    elif region_ela_wv.get("wavelet_suspect") == "image_B":
        score_a += 1.3
        signals_for_a += 1
        evidence.append("Wavelet high-frequency noise (HH1) shifts sharply inside the differing region of Image B.")

    # 6. Bayer CFA camera demosaicing trace + Wavelet micro-noise retention (subtle re-encode / smoothing clues)
    if pix_a["cfa_periodicity"] >= 0.008 and pix_a["cfa_periodicity"] >= pix_b["cfa_periodicity"] * 1.8:
        pts = 1.0 if pix_a["cfa_periodicity"] >= 0.035 else 0.65
        score_a += pts
        signals_for_a += 1
        evidence.append(
            f"Image A preserves a stronger 2x2 camera color-filter (CFA) pixel trace ({pix_a['cfa_periodicity']} vs {pix_b['cfa_periodicity']})."
        )
    elif pix_b["cfa_periodicity"] >= 0.008 and pix_b["cfa_periodicity"] >= pix_a["cfa_periodicity"] * 1.8:
        pts = 1.0 if pix_b["cfa_periodicity"] >= 0.035 else 0.65
        score_b += pts
        signals_for_b += 1
        evidence.append(
            f"Image B preserves a stronger 2x2 camera color-filter (CFA) pixel trace ({pix_b['cfa_periodicity']} vs {pix_a['cfa_periodicity']})."
        )

    up_a = mod_detail["image_A"]
    up_b = mod_detail["image_B"]
    if (
        not up_a["suspected_upscale"]
        and pix_a["wavelet_hh_sigma"] >= 0.08
        and pix_a["wavelet_hh_sigma"] >= pix_b["wavelet_hh_sigma"] * 1.10
        and mod_comp["image_A"]["blockiness"] <= mod_comp["image_B"]["blockiness"] + 0.04
    ):
        score_a += 0.65
        signals_for_a += 1
        evidence.append(
            f"Image A retains finer high-frequency wavelet sensor noise (σ={pix_a['wavelet_hh_sigma']} vs {pix_b['wavelet_hh_sigma']})."
        )
    elif (
        not up_b["suspected_upscale"]
        and pix_b["wavelet_hh_sigma"] >= 0.08
        and pix_b["wavelet_hh_sigma"] >= pix_a["wavelet_hh_sigma"] * 1.10
        and mod_comp["image_B"]["blockiness"] <= mod_comp["image_A"]["blockiness"] + 0.04
    ):
        score_b += 0.65
        signals_for_b += 1
        evidence.append(
            f"Image B retains finer high-frequency wavelet sensor noise (σ={pix_b['wavelet_hh_sigma']} vs {pix_a['wavelet_hh_sigma']})."
        )

    # 7. Metadata forensics (camera optics EXIF vs stripped or AI/editor software footprints)
    if meta_a["ai_hint"] and not meta_b["ai_hint"]:
        score_b += 1.5
        signals_for_b += 1
        evidence.append("Image A metadata contains AI generation/editing markers not present in Image B.")
    elif meta_b["ai_hint"] and not meta_a["ai_hint"]:
        score_a += 1.5
        signals_for_a += 1
        evidence.append("Image B metadata contains AI generation/editing markers not present in Image A.")
    elif meta_a["editor_hits"] and not meta_b["editor_hits"]:
        score_b += 1.1
        signals_for_b += 1
        evidence.append(f"Image A metadata references editing software ({', '.join(meta_a['editor_hits'])}).")
    elif meta_b["editor_hits"] and not meta_a["editor_hits"]:
        score_a += 1.1
        signals_for_a += 1
        evidence.append(f"Image B metadata references editing software ({', '.join(meta_b['editor_hits'])}).")
    elif meta_a["has_camera_exif"] and not meta_a["editor_hits"] and not meta_b["has_camera_exif"]:
        score_a += 1.1
        signals_for_a += 1
        cam_name = f"{meta_a['camera_fields'].get('Make', '')} {meta_a['camera_fields'].get('Model', '')}".strip()
        evidence.append(f"Image A retains original camera EXIF metadata ({cam_name or 'optics tags'}), while Image B's camera metadata is missing.")
    elif meta_b["has_camera_exif"] and not meta_b["editor_hits"] and not meta_a["has_camera_exif"]:
        score_b += 1.1
        signals_for_b += 1
        cam_name = f"{meta_b['camera_fields'].get('Make', '')} {meta_b['camera_fields'].get('Model', '')}".strip()
        evidence.append(f"Image B retains original camera EXIF metadata ({cam_name or 'optics tags'}), while Image A's camera metadata is missing.")

    # 8. Optional camera evidence (RAW / PRNU)
    if mod_cam["favors"] == "image_A":
        score_a += 1.5
        signals_for_a += 1
        evidence.append("Camera-origin evidence (RAW container / PRNU residual) favors Image A.")
    elif mod_cam["favors"] == "image_B":
        score_b += 1.5
        signals_for_b += 1
        evidence.append("Camera-origin evidence (RAW container / PRNU residual) favors Image B.")

    # Determine likely original vs derived without suppressing clear single-module findings
    margin = abs(score_a - score_b)
    likely_orig = None
    likely_deriv = None
    if score_a > score_b and margin >= 0.9:
        likely_orig, likely_deriv = "image_A", "image_B"
        winner_signals = signals_for_a
    elif score_b > score_a and margin >= 0.9:
        likely_orig, likely_deriv = "image_B", "image_A"
        winner_signals = signals_for_b
    else:
        winner_signals = 0

    if likely_orig is None:
        confidence = "INCONCLUSIVE"
    elif winner_signals >= 2 and margin >= 2.2:
        confidence = "HIGH"
    elif margin >= 1.4:
        confidence = "MODERATE"
    else:
        confidence = "LOW"

    # Verdict selection: DISPUTED_ORIGIN when first_registered conflicts with likely_original!
    if likely_orig is not None and first_registered and first_registered != likely_orig:
        verdict = "DISPUTED_ORIGIN"
    elif likely_orig is not None:
        verdict = "DERIVED_CONFIRMED"
    else:
        verdict = "INDETERMINATE"

    hw_ok = capture_tier_a == "hardware_attested" or capture_tier_b == "hardware_attested"
    capture_auth = "ESTABLISHED_TIER_C" if hw_ok else "NOT_ESTABLISHED"

    limitations = [
        "RANSAC, FFT, ELA, and overlay checks are forensic indicators—not mathematical proof of ancestry.",
    ]
    if not hw_ok:
        limitations.append("Original camera capture cannot be cryptographically established without shutter-time hardware signing (Tier C).")
    if not camera_ref_bytes and not mod_cam["image_A_raw"]["is_raw_container"] and not mod_cam["image_B_raw"]["is_raw_container"]:
        limitations.append("No RAW/DNG file or same-sensor sister photo was supplied for PRNU camera verification.")

    if not evidence:
        evidence.append("Both images have nearly identical framing, compression, and texture without clear directional asymmetry.")

    return {
        "verdict": verdict,
        "likely_original": likely_orig,
        "likely_derived": likely_deriv,
        "confidence": confidence,
        "evidence": evidence,
        "first_registered": first_registered,
        "capture_authentication": capture_auth,
        "limitations": limitations,
        "scores": {"image_A": round(score_a, 2), "image_B": round(score_b, 2)},
        "modules": {
            "crop_detection": {k: v for k, v in mod_crop.items() if k not in ("a_to_b", "b_to_a")},
            "resolution_detail": mod_detail,
            "compression_ela": mod_comp,
            "overlay_detection": mod_overlay,
            "camera_evidence": mod_cam,
            "pixel_and_metadata": mod_pixel_meta,
        },
    }
