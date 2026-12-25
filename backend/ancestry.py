"""Ancestry & competing-origin analysis (handles "fake registered before original").

When two visually related images are both registered in the system, timestamp order
(`log_index`) alone only proves registration order—NOT creation order. This module
evaluates asymmetric geometric & forensic signals between two matched records:

1. Spatial containment (superset vs. subset crop): a wider original contains outer
   scenery that a cropped derivative lacks.
2. Native fidelity (sharpness & matched resolution in shared background).
3. Trust tier (`hardware_attested` > `verified_org` > `pseudonymous`).
4. Synthetic overlay heuristic inside localized differing regions (flat/uniform
   banners or pasted boxes vs. natural textured background).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from diff_forensics import compute_forensic_diff
from fingerprint import compute_global_fingerprints, cosine_sim, hamming_hex, load_features, match_and_align

TIER_RANK = {
    "pseudonymous": 1,
    "verified_org": 2,
    "hardware_attested": 3,
}


def _sharpness_score(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _synthetic_overlay_score(img_bgr: np.ndarray, mask_u8: np.ndarray) -> float:
    """Estimate how synthetic/flat-filled the pixels inside `mask_u8` look (0..1).

    Fake news banners, solid red bars, and pasted label boxes exhibit large pockets
    of near-zero local gradient (flat color fills) bounded by sharp edges.
    """
    if int(np.sum(mask_u8 > 0)) < 80:
        return 0.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    vals = grad[mask_u8 > 0]
    flat_frac = float(np.mean(vals < 4.0))
    sharp_frac = float(np.mean(vals > 65.0))
    # High flat interior + crisp strokes/borders -> classic synthetic overlay
    return round(float(np.clip(flat_frac * 0.7 + sharp_frac * 0.6, 0.0, 1.0)), 3)


def _count_outer_keypoints(pts: np.ndarray, box: list[float] | None, w: int, h: int) -> int:
    if box is None or len(pts) == 0:
        return 0
    x0, y0, x1, y1 = box
    pad_x = max(12.0, w * 0.03)
    pad_y = max(12.0, h * 0.03)
    outside = (
        (pts[:, 0] < x0 - pad_x)
        | (pts[:, 0] > x1 + pad_x)
        | (pts[:, 1] < y0 - pad_y)
        | (pts[:, 1] > y1 + pad_y)
    )
    return int(np.sum(outside))


def compare_pair_ancestry(
    rec_earlier: dict[str, Any],
    img_earlier: np.ndarray,
    feat_earlier: dict[str, Any],
    rec_later: dict[str, Any],
    img_later: np.ndarray,
    feat_later: dict[str, Any],
) -> dict[str, Any] | None:
    """Compare two records (earlier vs later by log_index) to infer structural ancestry & conflicts."""
    sh_e = img_earlier.shape[:2]
    sh_l = img_later.shape[:2]

    # Map later -> earlier frame, and earlier -> later frame
    l_to_e = match_and_align(feat_later, feat_earlier, sh_l, sh_e)
    e_to_l = match_and_align(feat_earlier, feat_later, sh_e, sh_l)
    if not l_to_e["matched"] and not e_to_l["matched"]:
        return None

    cov_l_in_e = float(l_to_e.get("inlier_coverage_pct") or 0.0) if l_to_e["matched"] else 0.0
    cov_e_in_l = float(e_to_l.get("inlier_coverage_pct") or 0.0) if e_to_l["matched"] else 0.0

    # Keypoints outside the matched box indicate real surrounding scenery (not blank UI bars)
    outer_pts_in_e = _count_outer_keypoints(feat_earlier["pts"], l_to_e.get("inlier_box"), sh_e[1], sh_e[0])
    outer_pts_in_l = _count_outer_keypoints(feat_later["pts"], e_to_l.get("inlier_box"), sh_l[1], sh_l[0])

    # Run structural diff in whichever direction aligned best
    diff_info: dict[str, Any] = {"edit_detected": False, "changed_area_pct": 0.0, "global_ssim": 1.0}
    if l_to_e["matched"]:
        diff_info = compute_forensic_diff(
            img_earlier,
            img_later,
            l_to_e["homography"],
            inlier_box=l_to_e.get("inlier_box"),
            proj_corners=l_to_e.get("proj_corners"),
        )
    elif e_to_l["matched"]:
        diff_info = compute_forensic_diff(
            img_later,
            img_earlier,
            e_to_l["homography"],
            inlier_box=e_to_l.get("inlier_box"),
            proj_corners=e_to_l.get("proj_corners"),
        )

    sharp_e = _sharpness_score(img_earlier)
    sharp_l = _sharpness_score(img_later)
    area_e = sh_e[0] * sh_e[1]
    area_l = sh_l[0] * sh_l[1]
    tier_e = TIER_RANK.get(rec_earlier["trust_tier"], 1)
    tier_l = TIER_RANK.get(rec_later["trust_tier"], 1)

    # 1. Check strict spatial superset vs subset (crop containment)
    # Later is broader original if earlier maps cleanly into a subset of later with real outer scene keypoints
    later_has_extra_scene = (
        e_to_l["matched"]
        and cov_e_in_l < 78.0
        and (cov_l_in_e >= 80.0 or cov_l_in_e - cov_e_in_l >= 16.0)
        and outer_pts_in_l >= 40
    )
    earlier_has_extra_scene = (
        l_to_e["matched"]
        and cov_l_in_e < 78.0
        and (cov_e_in_l >= 80.0 or cov_e_in_l - cov_l_in_e >= 16.0)
        and outer_pts_in_e >= 40
    )

    clues: list[str] = []
    if later_has_extra_scene and not earlier_has_extra_scene:
        relationship = "superset_supersedes_earlier"
        likely_root_id = rec_later["manifest_id"]
        confidence = "strong"
        clues.append(
            f"Spatial containment: {rec_later['manifest_id']} contains all of {rec_earlier['manifest_id']} "
            f"plus ~{round(100.0 - cov_e_in_l, 1)}% extra surrounding scene ({outer_pts_in_l} outer keypoints), "
            f"even though {rec_earlier['manifest_id']} was registered earlier (#{rec_earlier['log_index']} vs #{rec_later['log_index']})."
        )
        if diff_info["edit_detected"]:
            clues.append(
                f"Localized edits ({diff_info['changed_area_pct']}%) also differ within the overlapping crop."
            )
        summary = (
            f"Earlier entry {rec_earlier['manifest_id']} (#{rec_earlier['log_index']}) appears to be a CROPPED/DERIVED "
            f"copy of {rec_later['manifest_id']} (#{rec_later['log_index']}), which holds the broader scene."
        )
    elif earlier_has_extra_scene and not later_has_extra_scene:
        relationship = "derived_from_earlier"
        likely_root_id = rec_earlier["manifest_id"]
        confidence = "strong"
        clues.append(
            f"Spatial containment: {rec_earlier['manifest_id']} covers {round(100.0 - cov_l_in_e, 1)}% more outer scene "
            f"than {rec_later['manifest_id']}."
        )
        summary = (
            f"{rec_later['manifest_id']} (#{rec_later['log_index']}) appears to be derived/cropped from "
            f"earlier original {rec_earlier['manifest_id']} (#{rec_earlier['log_index']})."
        )
    elif diff_info["edit_detected"]:
        # Equal framing, localized edits! Check asymmetric cues (synthetic overlay, fidelity, trust tier)
        relationship = "competing_edited_siblings"
        score_e = 0.0
        score_l = 0.0

        # Check synthetic overlay asymmetry inside the warped diff mask if l_to_e aligned
        if l_to_e["matched"]:
            warped_l = cv2.warpPerspective(img_later, l_to_e["homography"], (sh_e[1], sh_e[0]))
            # Build approximate localized diff mask at full scale
            g_e = cv2.GaussianBlur(cv2.cvtColor(img_earlier, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
            g_l = cv2.GaussianBlur(cv2.cvtColor(warped_l, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
            valid = cv2.warpPerspective(np.full(sh_l, 255, dtype=np.uint8), l_to_e["homography"], (sh_e[1], sh_e[0]), flags=cv2.INTER_NEAREST)
            diff_m = ((np.abs(g_e - g_l) > 28.0) & (valid > 0)).astype(np.uint8) * 255
            synth_e = _synthetic_overlay_score(img_earlier, diff_m)
            synth_l = _synthetic_overlay_score(warped_l, diff_m)
            if synth_e - synth_l >= 0.14:
                score_l += 1.5
                clues.append(
                    f"Overlay heuristic: differing region in earlier #{rec_earlier['log_index']} looks synthetic/flat-filled "
                    f"(score={synth_e} vs {synth_l}), suggesting an added banner/patch on top of {rec_later['manifest_id']}'s natural scene."
                )
            elif synth_l - synth_e >= 0.14:
                score_e += 1.5
                clues.append(
                    f"Overlay heuristic: differing region in later #{rec_later['log_index']} looks synthetic/flat-filled "
                    f"(score={synth_l} vs {synth_e})."
                )

        if tier_l > tier_e:
            score_l += 1.5
            clues.append(f"Trust tier favors {rec_later['manifest_id']} ({rec_later['trust_tier']} > {rec_earlier['trust_tier']}).")
        elif tier_e > tier_l:
            score_e += 1.5
            clues.append(f"Trust tier favors {rec_earlier['manifest_id']} ({rec_earlier['trust_tier']} > {rec_later['trust_tier']}).")

        if area_l > area_e * 1.35 or sharp_l > sharp_e * 1.25:
            score_l += 1.0
            clues.append(f"Higher resolution/sharpness in {rec_later['manifest_id']} ({sh_l[1]}x{sh_l[0]}, sharp={sharp_l:.0f} vs {sharp_e:.0f}).")
        elif area_e > area_l * 1.35 or sharp_e > sharp_l * 1.25:
            score_e += 1.0
            clues.append(f"Higher resolution/sharpness in {rec_earlier['manifest_id']} ({sh_e[1]}x{sh_e[0]}, sharp={sharp_e:.0f} vs {sharp_l:.0f}).")

        if score_l > score_e + 0.4:
            likely_root_id = rec_later["manifest_id"]
            confidence = "heuristic"
            summary = (
                f"Competing edited versions! {rec_earlier['manifest_id']} (#{rec_earlier['log_index']}) was registered first, "
                f"but forensic cues favor {rec_later['manifest_id']} (#{rec_later['log_index']}) as the unedited original."
            )
        elif score_e > score_l + 0.4:
            likely_root_id = rec_earlier["manifest_id"]
            confidence = "heuristic"
            summary = (
                f"Competing edited versions: {rec_earlier['manifest_id']} (#{rec_earlier['log_index']}) appears to be the original "
                f"and {rec_later['manifest_id']} (#{rec_later['log_index']}) contains localized edits ({diff_info['changed_area_pct']}%)."
            )
        else:
            likely_root_id = None
            confidence = "ambiguous"
            clues.append(
                "Both versions share similar resolution, framing, and trust tier — software timestamps alone cannot prove "
                "which sibling was captured first without hardware-attested shutter signing."
            )
            summary = (
                f"Ambiguous competing versions: {rec_earlier['manifest_id']} (#{rec_earlier['log_index']}) and "
                f"{rec_later['manifest_id']} (#{rec_later['log_index']}) differ by {diff_info['changed_area_pct']}%."
            )
    else:
        relationship = "equivalent_duplicate"
        likely_root_id = rec_earlier["manifest_id"]
        confidence = "timestamp_only"
        clues.append(
            f"Visually equivalent unedited copies (SSIM={diff_info['global_ssim']}). Earliest log entry "
            f"#{rec_earlier['log_index']} holds registration priority."
        )
        summary = (
            f"Duplicate unedited registration of {rec_earlier['manifest_id']} (#{rec_earlier['log_index']})."
        )

    return {
        "earlier_manifest_id": rec_earlier["manifest_id"],
        "earlier_log_index": rec_earlier["log_index"],
        "earlier_label": rec_earlier["display_label"],
        "later_manifest_id": rec_later["manifest_id"],
        "later_log_index": rec_later["log_index"],
        "later_label": rec_later["display_label"],
        "relationship": relationship,
        "likely_root_id": likely_root_id,
        "confidence": confidence,
        "changed_area_pct": diff_info["changed_area_pct"],
        "cov_earlier_in_later_pct": round(cov_e_in_l, 1),
        "cov_later_in_earlier_pct": round(cov_l_in_e, 1),
        "clues": clues,
        "summary": summary,
    }


def analyze_sign_time_conflicts(
    new_record_stub: dict[str, Any],
    new_bgr: np.ndarray,
    new_feat: dict[str, Any],
    existing_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """At signing time, scan existing registry entries for visually related/conflicting ancestors."""
    if not existing_records:
        return []
    glob = compute_global_fingerprints(new_bgr)
    scored = []
    for rec in existing_records:
        if rec["revoked"]:
            continue
        hd = min(hamming_hex(glob["phash"], rec["phash"]), hamming_hex(glob["dhash"], rec["dhash"]))
        cs = cosine_sim(glob["global_vec"], rec["global_vec"])
        scored.append(((1.0 - hd / 64.0) * 0.6 + max(0.0, cs) * 0.4, rec))
    scored.sort(key=lambda x: x[0], reverse=True)

    conflicts: list[dict[str, Any]] = []
    for _, rec in scored[:6]:
        try:
            ref_bgr = cv2.imread(rec["reference_path"])
            if ref_bgr is None:
                continue
            ref_feat = load_features(Path(rec["features_path"]))
            pair = compare_pair_ancestry(rec, ref_bgr, ref_feat, new_record_stub, new_bgr, new_feat)
            if pair is not None:
                conflicts.append(pair)
        except Exception:
            continue
    return conflicts
