"""Multi-scale visual fingerprinting (Layer 3): global perceptual hashes + local SIFT + RANSAC."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import imagehash
import numpy as np
from PIL import Image

MAX_FEATURE_DIM = 900
MAX_KEYPOINTS = 900


def _resize_for_features(img_bgr: np.ndarray, max_dim: int = MAX_FEATURE_DIM) -> tuple[np.ndarray, float]:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        resized = cv2.resize(img_bgr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        return resized, scale
    return img_bgr, 1.0


def compute_global_fingerprints(img_bgr: np.ndarray) -> dict[str, Any]:
    """Compute pHash, dHash, and a compact luminance/color layout vector for fast pre-filtering."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    ph = str(imagehash.phash(pil, hash_size=8))
    dh = str(imagehash.dhash(pil, hash_size=8))

    small = cv2.resize(img_bgr, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    vec = small.ravel()
    vec = vec - float(np.mean(vec))
    norm = float(np.linalg.norm(vec)) + 1e-6
    vec = (vec / norm).tolist()
    return {"phash": ph, "dhash": dh, "global_vec": [round(float(v), 5) for v in vec]}


def hamming_hex(hex_a: str, hex_b: str) -> int:
    try:
        return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()
    except ValueError:
        return 64


def cosine_sim(vec_a: list[float], vec_b: list[float]) -> float:
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def _preprocess_gray(img_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    resized, scale = _resize_for_features(img_bgr)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    # CLAHE dramatically helps screen-filming glare, washed-out screenshots, and heavy exposure shifts
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    return enhanced, scale


def _create_detector():
    if hasattr(cv2, "SIFT_create"):
        return "SIFT", cv2.SIFT_create(nfeatures=MAX_KEYPOINTS, contrastThreshold=0.03)
    return "ORB", cv2.ORB_create(nfeatures=MAX_KEYPOINTS)


def extract_local_features(img_bgr: np.ndarray) -> dict[str, Any]:
    """Extract local keypoints (in native image coordinates) and descriptors."""
    gray, scale = _preprocess_gray(img_bgr)
    kind, detector = _create_detector()
    kps, desc = detector.detectAndCompute(gray, None)
    if not kps or desc is None or len(kps) == 0:
        return {
            "kind": kind,
            "pts": np.zeros((0, 2), dtype=np.float32),
            "desc": np.zeros((0, 128 if kind == "SIFT" else 32), dtype=np.float32 if kind == "SIFT" else np.uint8),
        }
    inv_scale = 1.0 / scale
    pts = np.array([[kp.pt[0] * inv_scale, kp.pt[1] * inv_scale] for kp in kps], dtype=np.float32)
    return {"kind": kind, "pts": pts, "desc": desc}


def save_features(path: Path, features: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, kind=np.array([features["kind"]]), pts=features["pts"], desc=features["desc"])


def load_features(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=False)
    return {
        "kind": str(data["kind"][0]),
        "pts": data["pts"],
        "desc": data["desc"],
    }


def _quad_is_sane(quad: np.ndarray, ref_w: int, ref_h: int) -> tuple[bool, float]:
    """Verify projected quad is convex and non-degenerate inside/near the reference frame."""
    pts = quad.reshape(4, 2).astype(np.float32)
    if not np.all(np.isfinite(pts)):
        return False, 0.0
    if not cv2.isContourConvex(pts):
        return False, 0.0
    area = float(abs(cv2.contourArea(pts)))
    ref_area = float(ref_w * ref_h)
    area_ratio = area / max(ref_area, 1.0)
    if area_ratio < 0.03 or area_ratio > 4.5:
        return False, area_ratio
    # Reject collapsed/extreme sliver homographies
    edges = [float(np.linalg.norm(pts[(i + 1) % 4] - pts[i])) for i in range(4)]
    if min(edges) < 12.0 or max(edges) > max(ref_w, ref_h) * 3.0:
        return False, area_ratio
    return True, area_ratio


def match_and_align(
    suspect_features: dict[str, Any],
    ref_features: dict[str, Any],
    suspect_shape: tuple[int, int],
    ref_shape: tuple[int, int],
    *,
    ratio_thresh: float = 0.76,
    ransac_reproj: float = 6.0,
    min_inliers: int = 16,
    min_inlier_ratio: float = 0.24,
) -> dict[str, Any]:
    """Match suspect image against reference using Lowe's ratio test + RANSAC homography.

    Returns homography mapping suspect coordinates -> reference coordinates, plus metrics.
    """
    s_desc, r_desc = suspect_features["desc"], ref_features["desc"]
    s_pts, r_pts = suspect_features["pts"], ref_features["pts"]
    s_h, s_w = suspect_shape
    r_h, r_w = ref_shape

    if len(s_pts) < 8 or len(r_pts) < 8 or s_desc is None or r_desc is None:
        return {"matched": False, "good_matches": 0, "inliers": 0, "inlier_ratio": 0.0, "reason": "Insufficient keypoints"}

    norm_type = cv2.NORM_L2 if suspect_features["kind"] == "SIFT" else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm_type, crossCheck=False)
    try:
        knn = matcher.knnMatch(s_desc, r_desc, k=2)
    except cv2.error:
        return {"matched": False, "good_matches": 0, "inliers": 0, "inlier_ratio": 0.0, "reason": "Descriptor mismatch"}

    good = []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < ratio_thresh * pair[1].distance:
            good.append(pair[0])

    if len(good) < 8:
        return {
            "matched": False,
            "good_matches": len(good),
            "inliers": 0,
            "inlier_ratio": 0.0,
            "reason": f"Too few ratio-test matches ({len(good)})",
        }

    src = np.float32([s_pts[m.queryIdx] for m in good]).reshape(-1, 1, 2)
    dst = np.float32([r_pts[m.trainIdx] for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransac_reproj, maxIters=3000, confidence=0.995)
    if H is None or mask is None:
        return {
            "matched": False,
            "good_matches": len(good),
            "inliers": 0,
            "inlier_ratio": 0.0,
            "reason": "RANSAC failed to estimate homography",
        }

    inlier_mask = mask.ravel().astype(bool)
    inliers = int(np.sum(inlier_mask))
    inlier_ratio = inliers / max(len(good), 1)

    # Check spatial spread of matched reference points so tiny text/logo matches don't pass globally
    matched_dst = dst[inlier_mask].reshape(-1, 2) if inliers > 0 else np.zeros((0, 2))
    spread_w = float(np.ptp(matched_dst[:, 0])) / max(r_w, 1) if len(matched_dst) else 0.0
    spread_h = float(np.ptp(matched_dst[:, 1])) / max(r_h, 1) if len(matched_dst) else 0.0

    # Project suspect image corners into reference frame to visualize exact surviving crop!
    # For screenshots containing UI chrome, the convex hull of inliers is even cleaner than outer corners.
    suspect_corners = np.float32([[0, 0], [s_w, 0], [s_w, s_h], [0, s_h]]).reshape(-1, 1, 2)
    proj_corners = cv2.perspectiveTransform(suspect_corners, H)
    quad_ok, area_ratio = _quad_is_sane(proj_corners, r_w, r_h)

    # Compute tight clipped inlier coverage box in reference coordinates
    inlier_box = None
    inlier_coverage_pct = 0.0
    if len(matched_dst) >= 4:
        x0 = float(np.clip(np.min(matched_dst[:, 0]), 0, r_w))
        y0 = float(np.clip(np.min(matched_dst[:, 1]), 0, r_h))
        x1 = float(np.clip(np.max(matched_dst[:, 0]), 0, r_w))
        y1 = float(np.clip(np.max(matched_dst[:, 1]), 0, r_h))
        inlier_box = [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)]
        inlier_coverage_pct = round(100.0 * ((x1 - x0) * (y1 - y0)) / max(r_w * r_h, 1.0), 1)

    is_match = (
        inliers >= min_inliers
        and inlier_ratio >= min_inlier_ratio
        and quad_ok
        and (spread_w >= 0.08 or spread_h >= 0.08)
    )

    return {
        "matched": bool(is_match),
        "homography": H if is_match else None,
        "good_matches": len(good),
        "inliers": inliers,
        "inlier_ratio": round(float(inlier_ratio), 3),
        "proj_corners": proj_corners.reshape(4, 2).tolist() if quad_ok else None,
        "inlier_box": inlier_box,
        "inlier_coverage_pct": inlier_coverage_pct,
        "area_ratio": round(float(area_ratio), 3),
        "spread": [round(spread_w, 3), round(spread_h, 3)],
        "reason": "Geometric consensus confirmed" if is_match else (
            "Projected geometry degenerate" if not quad_ok else f"Weak consensus ({inliers} inliers, {inlier_ratio:.0%} ratio)"
        ),
    }
