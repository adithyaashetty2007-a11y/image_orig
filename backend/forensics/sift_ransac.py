"""Stage 1 — Bidirectional SIFT + RANSAC geometric relationship & crop detection module."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from fingerprint import extract_local_features, match_and_align


def _exterior_stats(
    outer_bgr: np.ndarray,
    inner_bgr: np.ndarray,
    H_inner_to_outer: np.ndarray,
    outer_pts: np.ndarray,
) -> dict[str, Any]:
    oh, ow = outer_bgr.shape[:2]
    ih, iw = inner_bgr.shape[:2]
    inner_ones = np.full((ih, iw), 255, dtype=np.uint8)
    inner_in_outer = cv2.warpPerspective(inner_ones, H_inner_to_outer, (ow, oh), flags=cv2.INTER_NEAREST)
    outside = inner_in_outer == 0
    outside_pct = round(100.0 * float(np.sum(outside)) / max(ow * oh, 1), 1)

    try:
        H_inv = np.linalg.inv(H_inner_to_outer)
        outer_ones = np.full((oh, ow), 255, dtype=np.uint8)
        outer_in_inner = cv2.warpPerspective(outer_ones, H_inv, (iw, ih), flags=cv2.INTER_NEAREST)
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
        outside_pct >= 12.0
        and inner_covered_pct >= 80.0
        and ext_kp_frac >= 0.06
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


def _estimate_scale_and_tilt(H: np.ndarray | None) -> tuple[float, bool]:
    if H is None:
        return 1.0, False
    # Check projective terms & linear scale
    det = float(np.linalg.det(H[:2, :2]))
    scale = float(np.sqrt(max(abs(det), 1e-6)))
    perspective = abs(float(H[2, 0])) > 1e-4 or abs(float(H[2, 1])) > 1e-4
    return round(scale, 3), bool(perspective)


def run_sift_ransac(img_1: np.ndarray, img_2: np.ndarray) -> dict[str, Any]:
    """Perform bidirectional SIFT + RANSAC comparison between image_1 and image_2."""
    feat_1 = extract_local_features(img_1)
    feat_2 = extract_local_features(img_2)
    sh_1, sh_2 = img_1.shape[:2], img_2.shape[:2]

    m_2_to_1 = match_and_align(feat_2, feat_1, sh_2, sh_1)
    m_1_to_2 = match_and_align(feat_1, feat_2, sh_1, sh_2)

    if not m_2_to_1["matched"] and not m_1_to_2["matched"]:
        return {
            "module": "crop_detection",
            "status": "success",
            "matched": False,
            "wider_image": None,
            "ui_frame_image": None,
            "findings": ["Images do not share enough matching SIFT keypoints under RANSAC geometry."],
            "evidence_score": 0.0,
            "metrics": {
                "keypoints_image_1": int(len(feat_1["pts"])),
                "keypoints_image_2": int(len(feat_2["pts"])),
                "inliers_1_to_2": m_1_to_2["inliers"],
                "inliers_2_to_1": m_2_to_1["inliers"],
            },
            "_internal": {"feat_1": feat_1, "feat_2": feat_2, "m_1_to_2": m_1_to_2, "m_2_to_1": m_2_to_1},
        }

    ext_1 = (
        _exterior_stats(img_1, img_2, m_2_to_1["homography"], feat_1["pts"])
        if m_2_to_1["matched"]
        else {"is_genuine_superset": False, "outside_pct": 0.0, "is_ui_padding": False}
    )
    ext_2 = (
        _exterior_stats(img_2, img_1, m_1_to_2["homography"], feat_2["pts"])
        if m_1_to_2["matched"]
        else {"is_genuine_superset": False, "outside_pct": 0.0, "is_ui_padding": False}
    )

    findings: list[str] = []
    wider = None
    score = 0.0
    if ext_1["is_genuine_superset"] and not ext_2["is_genuine_superset"]:
        wider = "image_1"
        score = round(float(np.clip(ext_1["outside_pct"] / 60.0 * 0.65 + ext_1["exterior_kp_frac"], 0.55, 0.96)), 3)
        findings.append(
            f"Image 1 contains {ext_1['outside_pct']}% additional matching natural scene outside Image 2's borders."
        )
    elif ext_2["is_genuine_superset"] and not ext_1["is_genuine_superset"]:
        wider = "image_2"
        score = round(float(np.clip(ext_2["outside_pct"] / 60.0 * 0.65 + ext_2["exterior_kp_frac"], 0.55, 0.96)), 3)
        findings.append(
            f"Image 2 contains {ext_2['outside_pct']}% additional matching natural scene outside Image 1's borders."
        )
    else:
        findings.append("Both images cover approximately the same geometric field of view.")

    ui_frame_image = None
    if ext_1["is_ui_padding"] and not ext_2["is_ui_padding"]:
        ui_frame_image = "image_1"
        findings.append("Image 1 has uniform outer UI/screenshot borders surrounding Image 2.")
    elif ext_2["is_ui_padding"] and not ext_1["is_ui_padding"]:
        ui_frame_image = "image_2"
        findings.append("Image 2 has uniform outer UI/screenshot borders surrounding Image 1.")

    H_ref = m_2_to_1.get("homography")
    if H_ref is None:
        H_ref = m_1_to_2.get("homography")
    scale_2_to_1, persp = _estimate_scale_and_tilt(H_ref)
    if persp:
        findings.append("Perspective distortion detected between the two views (consistent with angled recapture/tilt).")

    return {
        "module": "crop_detection",
        "status": "success",
        "matched": True,
        "wider_image": wider,
        "ui_frame_image": ui_frame_image,
        "perspective_warp": persp,
        "relative_scale": scale_2_to_1,
        "findings": findings,
        "evidence_score": score,
        "metrics": {
            "keypoints_image_1": int(len(feat_1["pts"])),
            "keypoints_image_2": int(len(feat_2["pts"])),
            "inliers_1_to_2": m_1_to_2["inliers"],
            "inlier_ratio_1_to_2": m_1_to_2["inlier_ratio"],
            "inliers_2_to_1": m_2_to_1["inliers"],
            "inlier_ratio_2_to_1": m_2_to_1["inlier_ratio"],
            "image_1_exterior": ext_1,
            "image_2_exterior": ext_2,
        },
        "_internal": {"feat_1": feat_1, "feat_2": feat_2, "m_1_to_2": m_1_to_2, "m_2_to_1": m_2_to_1},
    }
