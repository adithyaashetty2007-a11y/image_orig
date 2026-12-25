"""Layer 4: Geometric alignment, structural edit localization & origin-dispute asymmetry forensics."""

from __future__ import annotations

import base64
from typing import Any

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim


def bgr_to_data_url(img_bgr: np.ndarray, fmt: str = ".jpg", quality: int = 86) -> str:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if fmt == ".jpg" else []
    ok, buf = cv2.imencode(fmt, img_bgr, params)
    if not ok:
        raise RuntimeError("Failed to encode image preview")
    mime = "image/jpeg" if fmt == ".jpg" else "image/png"
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _fit_luminance_gain_bias(src_gray: np.ndarray, ref_gray: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """Robustly normalize linear brightness/contrast shifts (screens, exposure edits)."""
    vals_s = src_gray[valid_mask].astype(np.float32)
    vals_r = ref_gray[valid_mask].astype(np.float32)
    if vals_s.size < 200:
        return src_gray.astype(np.float32)
    ms = float(np.median(vals_s))
    mr = float(np.median(vals_r))
    iqr_s = float(np.percentile(vals_s, 75) - np.percentile(vals_s, 25))
    iqr_r = float(np.percentile(vals_r, 75) - np.percentile(vals_r, 25))
    gain = np.clip(iqr_r / max(iqr_s, 4.0), 0.45, 2.2)
    aligned = (src_gray.astype(np.float32) - ms) * gain + mr
    return np.clip(aligned, 0, 255)


def _synthetic_overlay_score(patch_bgr: np.ndarray) -> float:
    """Measure how much a region looks like an added graphic/banner/box vs natural photo texture.

    Synthetic overlays (solid banners, pasted boxes, text bars) have:
    - large pockets of very low local pixel variance (flat solid fills), AND
    - sharp, high-contrast rectangular/text edges separating flat fills.
    """
    if patch_bgr.size == 0 or min(patch_bgr.shape[:2]) < 8:
        return 0.0
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Local 5x5 std dev: flat graphic fills have near-zero std dev
    mean = cv2.boxFilter(gray, -1, (5, 5))
    sq_mean = cv2.boxFilter(gray * gray, -1, (5, 5))
    local_std = np.sqrt(np.maximum(0.0, sq_mean - mean * mean))
    flat_frac = float(np.mean(local_std < 3.5))
    # High-contrast sharp edges (text/box borders)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    sharp_edge_frac = float(np.mean(grad > 75.0))
    return round(flat_frac * 0.75 + sharp_edge_frac * 1.1, 4)


def _fft_high_freq_energy(gray_u8: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Measure normalized high-frequency spectral energy (2D FFT) on a fixed 256x256 crop."""
    if mask is not None and int(np.sum(mask)) > 400:
        ys, xs = np.where(mask)
        y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
        x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
        patch = gray_u8[y0:y1, x0:x1]
    else:
        patch = gray_u8
    if patch.size == 0 or min(patch.shape[:2]) < 16:
        return 0.0
    norm_patch = cv2.resize(patch, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    norm_patch -= float(np.mean(norm_patch))
    f = np.fft.fftshift(np.fft.fft2(norm_patch))
    mag = np.abs(f) ** 2
    yy, xx = np.ogrid[:256, :256]
    dist = np.sqrt((yy - 128) ** 2 + (xx - 128) ** 2)
    total_e = float(np.sum(mag)) + 1e-8
    high_e = float(np.sum(mag[dist >= 32.0]))
    return round(high_e / total_e, 5)


def _assess_superset_and_detail(
    ref_bgr: np.ndarray,
    suspect_bgr: np.ndarray,
    H_suspect_to_ref: np.ndarray,
    suspect_pts: np.ndarray | None,
) -> dict[str, Any]:
    """Check whether the uploaded suspect image is actually a wider/higher-detail ancestor of ref."""
    r_h, r_w = ref_bgr.shape[:2]
    s_h, s_w = suspect_bgr.shape[:2]

    try:
        H_ref_to_suspect = np.linalg.inv(H_suspect_to_ref)
    except np.linalg.LinAlgError:
        return {
            "is_wider_superset": False,
            "outside_ref_pct": 0.0,
            "ref_covered_pct": 0.0,
            "exterior_textured_pct": 0.0,
            "res_ratio": 1.0,
            "sharpness_ratio": 1.0,
        }

    # Map reference mask into suspect coordinates to see how much real scene lies OUTSIDE ref
    ref_ones = np.full((r_h, r_w), 255, dtype=np.uint8)
    ref_in_suspect = cv2.warpPerspective(ref_ones, H_ref_to_suspect, (s_w, s_h), flags=cv2.INTER_NEAREST)

    inside_mask = ref_in_suspect > 0
    outside_mask = ~inside_mask
    outside_ref_pct = round(100.0 * float(np.sum(outside_mask)) / max(s_w * s_h, 1), 1)

    # Check how much of the reference image itself is contained inside suspect
    suspect_ones = np.full((s_h, s_w), 255, dtype=np.uint8)
    suspect_in_ref = cv2.warpPerspective(suspect_ones, H_suspect_to_ref, (r_w, r_h), flags=cv2.INTER_NEAREST)
    ref_covered_pct = round(100.0 * float(np.sum(suspect_in_ref > 0)) / max(r_w * r_h, 1), 1)

    # Distinguish real wider scene (diverse natural colors & keypoints) from solid UI screenshot frames
    exterior_textured_pct = 0.0
    exterior_kp_frac = 0.0
    exterior_dom_pct = 1.0
    if int(np.sum(outside_mask)) > 500:
        s_gray = cv2.cvtColor(suspect_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mean = cv2.boxFilter(s_gray, -1, (7, 7))
        sq_mean = cv2.boxFilter(s_gray * s_gray, -1, (7, 7))
        local_std = np.sqrt(np.maximum(0.0, sq_mean - mean * mean))
        exterior_textured_pct = round(100.0 * float(np.mean(local_std[outside_mask] > 6.0)), 1)

        ext_pix = suspect_bgr[outside_mask].astype(np.float32)
        ext_med = np.median(ext_pix, axis=0)
        exterior_dom_pct = round(float(np.mean(np.linalg.norm(ext_pix - ext_med, axis=1) < 28.0)), 3)

        if suspect_pts is not None and len(suspect_pts) > 0:
            xs = np.clip(np.round(suspect_pts[:, 0]).astype(int), 0, s_w - 1)
            ys = np.clip(np.round(suspect_pts[:, 1]).astype(int), 0, s_h - 1)
            ext_kps = int(np.sum(outside_mask[ys, xs]))
            exterior_kp_frac = round(ext_kps / max(len(suspect_pts), 1), 3)

    # True wider-scene superset: suspect extends noticeably outside ref, covers almost all of ref,
    # contains significant exterior keypoints, and is NOT a single solid-color screenshot border.
    is_wider_superset = (
        outside_ref_pct >= 14.0
        and ref_covered_pct >= 80.0
        and exterior_kp_frac >= 0.08
        and exterior_dom_pct <= 0.58
    )

    # Compare native resolution & sharpness inside the overlapping region
    overlap_area_in_s = float(np.sum(inside_mask))
    overlap_area_in_r = float(np.sum(suspect_in_ref > 0))
    res_ratio = round(overlap_area_in_s / max(overlap_area_in_r, 1.0), 2)

    # Compare native Laplacian sharpness & 2D FFT high-frequency energy inside overlapping region
    ref_gray_u8 = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    sus_gray_u8 = cv2.cvtColor(suspect_bgr, cv2.COLOR_BGR2GRAY)
    s_lap = float(np.var(cv2.Laplacian(sus_gray_u8, cv2.CV_64F)[inside_mask])) if np.sum(inside_mask) > 400 else 0.0
    r_lap = float(np.var(cv2.Laplacian(ref_gray_u8, cv2.CV_64F)[suspect_in_ref > 0])) if np.sum(suspect_in_ref > 0) > 400 else 0.0
    sharpness_ratio = round(s_lap / max(r_lap, 1.0), 2)

    s_fft = _fft_high_freq_energy(sus_gray_u8, inside_mask)
    r_fft = _fft_high_freq_energy(ref_gray_u8, suspect_in_ref > 0)
    fft_ratio = round(s_fft / max(r_fft, 1e-6), 2)

    return {
        "is_wider_superset": bool(is_wider_superset),
        "outside_ref_pct": outside_ref_pct,
        "ref_covered_pct": ref_covered_pct,
        "exterior_textured_pct": exterior_textured_pct,
        "exterior_dom_pct": exterior_dom_pct,
        "exterior_kp_frac": exterior_kp_frac,
        "res_ratio": res_ratio,
        "sharpness_ratio": sharpness_ratio,
        "fft_ratio": fft_ratio,
    }


def compute_forensic_diff(
    ref_bgr: np.ndarray,
    suspect_bgr: np.ndarray,
    H_suspect_to_ref: np.ndarray,
    inlier_box: list[float] | None = None,
    proj_corners: list[list[float]] | None = None,
    suspect_pts: np.ndarray | None = None,
) -> dict[str, Any]:
    """Warp suspect onto reference frame, detect localized edits & origin-dispute asymmetries."""
    r_h, r_w = ref_bgr.shape[:2]
    s_h, s_w = suspect_bgr.shape[:2]

    asymmetry = _assess_superset_and_detail(ref_bgr, suspect_bgr, H_suspect_to_ref, suspect_pts)

    warped = cv2.warpPerspective(
        suspect_bgr, H_suspect_to_ref, (r_w, r_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    ones = np.full((s_h, s_w), 255, dtype=np.uint8)
    valid_mask_u8 = cv2.warpPerspective(ones, H_suspect_to_ref, (r_w, r_h), flags=cv2.INTER_NEAREST)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    valid_eroded = cv2.erode(valid_mask_u8, kernel, iterations=1)

    photo_area_mask = valid_eroded.copy()
    cropped_ui_detected = False
    if inlier_box is not None and proj_corners is not None:
        pts = np.asarray(proj_corners, dtype=np.float32)
        out_of_bounds = (
            np.min(pts[:, 0]) < -0.06 * r_w
            or np.min(pts[:, 1]) < -0.06 * r_h
            or np.max(pts[:, 0]) > 1.06 * r_w
            or np.max(pts[:, 1]) > 1.06 * r_h
        )
        if out_of_bounds:
            cropped_ui_detected = True
            x0, y0, x1, y1 = inlier_box
            pad_x = max(14.0, (x1 - x0) * 0.05)
            pad_y = max(14.0, (y1 - y0) * 0.05)
            bx0 = int(max(0, x0 - pad_x))
            by0 = int(max(0, y0 - pad_y))
            bx1 = int(min(r_w, x1 + pad_x))
            by1 = int(min(r_h, y1 + pad_y))
            box_mask = np.zeros_like(valid_eroded)
            box_mask[by0:by1, bx0:bx1] = 255
            if np.sum((valid_eroded > 0) & (box_mask > 0)) > 1500:
                photo_area_mask = cv2.bitwise_and(valid_eroded, box_mask)

    valid_bool = photo_area_mask > 0
    overlap_pixels = int(np.sum(valid_bool))
    overlap_pct = round(100.0 * overlap_pixels / max(r_w * r_h, 1), 1)
    is_cropped = overlap_pct < 86.0

    work_scale = min(1.0, 520.0 / max(r_w, r_h))
    ww = max(64, int(r_w * work_scale))
    wh = max(64, int(r_h * work_scale))
    ref_w_img = cv2.resize(ref_bgr, (ww, wh), interpolation=cv2.INTER_AREA)
    wrp_w_img = cv2.resize(warped, (ww, wh), interpolation=cv2.INTER_AREA)
    msk_w_u8 = cv2.resize(photo_area_mask, (ww, wh), interpolation=cv2.INTER_NEAREST)
    msk_w = msk_w_u8 > 0

    if int(np.sum(msk_w)) < 400:
        return {
            "edit_detected": False,
            "changed_area_pct": 0.0,
            "global_ssim": 0.0,
            "overlap_pct": overlap_pct,
            "is_cropped": is_cropped,
            "cropped_ui_detected": cropped_ui_detected,
            "asymmetry": asymmetry,
            "ref_looks_altered": False,
            "heatmap_data_url": None,
            "crop_map_data_url": None,
            "aligned_suspect_url": None,
            "aligned_ref_url": None,
            "anomaly_regions": 0,
            "note": "Overlap too small for reliable pixel diff",
        }

    ref_gray = cv2.GaussianBlur(cv2.cvtColor(ref_w_img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    wrp_gray_raw = cv2.GaussianBlur(cv2.cvtColor(wrp_w_img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    wrp_gray = _fit_luminance_gain_bias(wrp_gray_raw, ref_gray, msk_w).astype(np.uint8)

    _, ssim_map = ssim(ref_gray, wrp_gray, full=True, data_range=255, win_size=11)
    ssim_diff = np.clip(1.0 - ssim_map, 0.0, 1.0)
    mean_ssim = float(np.mean(ssim_map[msk_w]))

    ref_f = ref_w_img.astype(np.float32)
    wrp_f = wrp_w_img.astype(np.float32)
    for c in range(3):
        shift = float(np.median(wrp_f[:, :, c][msk_w] - ref_f[:, :, c][msk_w]))
        wrp_f[:, :, c] = np.clip(wrp_f[:, :, c] - shift, 0, 255)
    color_diff = np.mean(np.abs(cv2.GaussianBlur(ref_f, (5, 5), 0) - cv2.GaussianBlur(wrp_f, (5, 5), 0)), axis=2) / 255.0

    score_map = np.clip(0.65 * ssim_diff + 0.85 * color_diff, 0.0, 1.0)
    score_map[~msk_w] = 0.0

    valid_scores = score_map[msk_w]
    baseline_med = float(np.median(valid_scores))
    dyn_thresh = max(0.30, baseline_med + 0.24)
    anomaly_bin = ((score_map > dyn_thresh) & msk_w).astype(np.uint8) * 255

    morph_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    anomaly_bin = cv2.morphologyEx(anomaly_bin, cv2.MORPH_OPEN, morph_k)
    anomaly_bin = cv2.morphologyEx(anomaly_bin, cv2.MORPH_CLOSE, morph_k)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(anomaly_bin, connectivity=8)
    clean_anomaly = np.zeros_like(anomaly_bin)
    min_blob = max(65, int(np.sum(msk_w) * 0.008))
    regions = []
    ref_synth_total = 0.0
    sus_synth_total = 0.0
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_blob:
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            rw = int(stats[i, cv2.CC_STAT_WIDTH])
            rh = int(stats[i, cv2.CC_STAT_HEIGHT])
            clean_anomaly[labels == i] = 255
            ref_sc = _synthetic_overlay_score(ref_w_img[y : y + rh, x : x + rw])
            sus_sc = _synthetic_overlay_score(wrp_w_img[y : y + rh, x : x + rw])
            ref_synth_total += ref_sc * area
            sus_synth_total += sus_sc * area
            regions.append({
                "x": x, "y": y, "w": rw, "h": rh, "area": area,
                "ref_synthetic": ref_sc, "suspect_synthetic": sus_sc,
            })

    changed_pixels = int(np.sum(clean_anomaly > 0))
    changed_area_pct = round(100.0 * changed_pixels / max(int(np.sum(msk_w)), 1), 1)
    edit_detected = (changed_area_pct >= 1.4 and len(regions) > 0) or (mean_ssim < 0.56 and changed_area_pct >= 0.8)

    # Check edit-direction asymmetry: did the REGISTERED record contain the uniform painted overlay?
    ref_looks_altered = False
    if edit_detected and changed_pixels > 0:
        # Restrict to core color-changed pixels so 11x11 SSIM halo doesn't dilute the painted fill
        core_mask = (clean_anomaly > 0) & (color_diff > 0.14)
        if int(np.sum(core_mask)) < 40:
            core_mask = clean_anomaly > 0
        r_pix = ref_w_img[core_mask].astype(np.float32)
        s_pix = wrp_w_img[core_mask].astype(np.float32)
        r_dom = float(np.mean(np.linalg.norm(r_pix - np.median(r_pix, axis=0), axis=1) < 30.0))
        s_dom = float(np.mean(np.linalg.norm(s_pix - np.median(s_pix, axis=0), axis=1) < 30.0))
        r_std = float(np.mean(np.std(r_pix, axis=0)))
        s_std = float(np.mean(np.std(s_pix, axis=0)))
        if (r_dom >= 0.58 and (r_dom - s_dom) >= 0.15) or (r_dom > s_dom and (s_std - r_std) >= 20.0):
            ref_looks_altered = True

    heatmap_vis = ref_w_img.copy()
    outside = ~msk_w
    heatmap_vis[outside] = (heatmap_vis[outside].astype(np.float32) * 0.28 + 30).astype(np.uint8)
    contours_ok, _ = cv2.findContours(msk_w_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(heatmap_vis, contours_ok, -1, (80, 220, 120), 2)

    if edit_detected:
        red_layer = heatmap_vis.copy()
        red_layer[clean_anomaly > 0] = (40, 55, 255)
        heatmap_vis = cv2.addWeighted(red_layer, 0.58, heatmap_vis, 0.42, 0)
        contours_bad, _ = cv2.findContours(clean_anomaly, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(heatmap_vis, contours_bad, -1, (45, 70, 255), 2)

    crop_vis = ref_w_img.copy()
    crop_vis[outside] = (crop_vis[outside].astype(np.float32) * 0.30 + 25).astype(np.uint8)
    cv2.drawContours(crop_vis, contours_ok, -1, (90, 235, 130), 3)

    ys, xs = np.where(msk_w)
    y0, y1 = int(np.min(ys)), int(np.max(ys)) + 1
    x0, x1 = int(np.min(xs)), int(np.max(xs)) + 1
    aligned_ref_crop = ref_w_img[y0:y1, x0:x1]
    aligned_wrp_crop = wrp_w_img[y0:y1, x0:x1]

    return {
        "edit_detected": bool(edit_detected),
        "changed_area_pct": changed_area_pct,
        "global_ssim": round(mean_ssim, 3),
        "baseline_noise": round(baseline_med, 3),
        "overlap_pct": overlap_pct,
        "is_cropped": is_cropped,
        "cropped_ui_detected": cropped_ui_detected,
        "asymmetry": asymmetry,
        "ref_looks_altered": bool(ref_looks_altered),
        "anomaly_regions": len(regions),
        "heatmap_data_url": bgr_to_data_url(heatmap_vis, ".jpg", 85),
        "crop_map_data_url": bgr_to_data_url(crop_vis, ".jpg", 85),
        "aligned_ref_url": bgr_to_data_url(aligned_ref_crop, ".jpg", 85),
        "aligned_suspect_url": bgr_to_data_url(aligned_wrp_crop, ".jpg", 85),
        "note": (
            f"Detected {len(regions)} localized altered region(s) covering {changed_area_pct}% of visible overlap."
            if edit_detected
            else "No localized semantic alterations detected within the visible aligned area."
        ),
    }
