"""Full 4-layer verification orchestrator producing plain-English 5-state verdicts."""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from ancestry import compare_pair_ancestry
from image_ancestry import investigate_image_ancestry
from crypto_log import ProvenanceStore, sha256_bytes
from diff_forensics import bgr_to_data_url, compute_forensic_diff
from fingerprint import (
    compute_global_fingerprints,
    cosine_sim,
    extract_local_features,
    hamming_hex,
    load_features,
    match_and_align,
)
from transforms import pil_to_bgr, read_png_manifest
from watermark import extract_watermark


VERDICT_META = {
    "verified_unchanged": {
        "label": "Verified — Unchanged",
        "tone": "green",
        "headline": "Exact, unmodified file matching its signed provenance record.",
    },
    "verified_transformed": {
        "label": "Verified — Resaved / Cropped",
        "tone": "blue",
        "headline": "Matches a signed original after resizing, compression, cropping, or screenshot capture.",
    },
    "verified_edited": {
        "label": "Verified Origin — Edited",
        "tone": "amber",
        "headline": "Linked to a real signed original, but parts of the visible image were altered.",
    },
    "disputed_origin": {
        "label": "Disputed Origin — Earlier Record May Be Altered",
        "tone": "purple",
        "headline": "An earlier record exists in the log, but your image shows stronger original detail/framing — possible front-running or stolen crop.",
    },
    "invalid_tampered": {
        "label": "Invalid / Tampered Proof",
        "tone": "red",
        "headline": "Warning: The attached authenticity label is broken, revoked, or does not match these pixels.",
    },
    "unknown": {
        "label": "Unknown — No Proof Found",
        "tone": "gray",
        "headline": "No matching provenance record was found. This does NOT mean the image is fake.",
    },
}


TRUST_TIER_LABEL = {
    "pseudonymous": "Tier A — Pseudonymous Key (proves consistency, not real-world identity)",
    "verified_org": "Tier B — Verified Newsroom / Org (domain-bound identity)",
    "hardware_attested": "Tier C — Hardware-Attested Capture (device enclave demo)",
}


def _decode_image(raw_bytes: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(raw_bytes)) as im:
        return pil_to_bgr(im)


def _pixel_sha256(img_bgr: np.ndarray) -> str:
    return sha256_bytes(img_bgr.tobytes())


def _safe_load_ref(record: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    ref_bgr = cv2.imread(record["reference_path"])
    if ref_bgr is None:
        raise FileNotFoundError(f"Reference image missing: {record['reference_path']}")
    ref_feat = load_features(Path(record["features_path"]))
    return ref_bgr, ref_feat


def _analyze_competing_records(
    primary_record: dict[str, Any],
    primary_bgr: np.ndarray,
    primary_feat: dict[str, Any],
    other_matches: list[tuple[dict[str, Any], np.ndarray, dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Compare primary matched record against any other registered versions of the same scene."""
    conflicts: list[dict[str, Any]] = []
    for rec, ref_bgr, ref_feat in other_matches:
        if rec["manifest_id"] == primary_record["manifest_id"] or rec["revoked"]:
            continue
        if rec["log_index"] <= primary_record["log_index"]:
            pair = compare_pair_ancestry(rec, ref_bgr, ref_feat, primary_record, primary_bgr, primary_feat)
        else:
            pair = compare_pair_ancestry(primary_record, primary_bgr, primary_feat, rec, ref_bgr, ref_feat)
        if pair is not None:
            conflicts.append(pair)
    return conflicts


def verify_image(raw_bytes: bytes, store: ProvenanceStore) -> dict[str, Any]:
    t0 = time.perf_counter()
    steps: list[dict[str, Any]] = []
    suspect_bgr = _decode_image(raw_bytes)
    s_h, s_w = suspect_bgr.shape[:2]
    pixel_hash = _pixel_sha256(suspect_bgr)

    # ── Tier 0: Embedded C2PA-style manifest ──────────────────────────────────
    embedded_manifest = read_png_manifest(raw_bytes)
    claimed_manifest_id: str | None = None
    sig_failed_reason: str | None = None
    revoked_record: dict[str, Any] | None = None

    if embedded_manifest is not None:
        claimed_manifest_id = embedded_manifest.get("manifest_id")
        sig_ok, sig_msg = store.verify_manifest_signature(embedded_manifest)
        log_ok, log_msg = (False, "Skipped due to invalid signature")
        if sig_ok and claimed_manifest_id:
            log_ok, log_msg = store.verify_transparency_entry(claimed_manifest_id, embedded_manifest)
        steps.append({
            "layer": "Layer 1 • Embedded Manifest",
            "status": "pass" if (sig_ok and log_ok) else "fail",
            "detail": f"Manifest {claimed_manifest_id} found — {sig_msg}; {log_msg}",
        })

        if not sig_ok:
            sig_failed_reason = f"Broken embedded Ed25519 signature ({sig_msg})."
        elif not log_ok:
            sig_failed_reason = f"Transparency log check failed ({log_msg})."
        elif claimed_manifest_id:
            rec = store.get_record(claimed_manifest_id)
            if rec and rec["revoked"]:
                revoked_record = rec
            elif rec and rec["hard_sha256"] == pixel_hash:
                # Exact byte-level pixel match + valid signature + valid transparency log!
                # Still check if competing versions of this scene exist in the registry
                all_recs = [r for r in store.list_records() if r["manifest_id"] != rec["manifest_id"] and not r["revoked"]]
                competing: list[dict[str, Any]] = []
                if all_recs:
                    try:
                        rec_bgr, rec_feat = _safe_load_ref(rec)
                        glob_exact = compute_global_fingerprints(rec_bgr)
                        scored_other = []
                        for other in all_recs:
                            hd = min(hamming_hex(glob_exact["phash"], other["phash"]), hamming_hex(glob_exact["dhash"], other["dhash"]))
                            cs = cosine_sim(glob_exact["global_vec"], other["global_vec"])
                            scored_other.append(((1.0 - hd / 64.0) * 0.6 + max(0.0, cs) * 0.4, other))
                        scored_other.sort(key=lambda x: x[0], reverse=True)
                        loaded_others = []
                        for _, other in scored_other[:5]:
                            try:
                                ob, of = _safe_load_ref(other)
                                loaded_others.append((other, ob, of))
                            except Exception:
                                continue
                        competing = _analyze_competing_records(rec, rec_bgr, rec_feat, loaded_others)
                    except Exception:
                        competing = []

                derived_or_disputed = [
                    c for c in competing
                    if c["relationship"] in ("superset_supersedes_earlier", "derived_from_earlier", "competing_edited_siblings")
                ]
                superseded_by = [
                    c for c in derived_or_disputed
                    if c["likely_root_id"] and c["likely_root_id"] != rec["manifest_id"]
                ]
                ambiguous_conflict = [
                    c for c in derived_or_disputed if c["likely_root_id"] is None
                ]

                extra_steps = [
                    {"layer": "Layer 1 • Hard Pixel Hash", "status": "pass", "detail": "Exact SHA-256 pixel match with signed original."}
                ]
                can_list = [
                    f"Signed by {rec['display_label']} ({TRUST_TIER_LABEL.get(rec['trust_tier'], rec['trust_tier'])}).",
                    f"Zero pixel changes since {rec['created_at']}.",
                    f"Anchored in append-only transparency log at index #{rec['log_index']}.",
                ]
                cannot_list = [
                    "Whether the real-world scene itself was staged or photographed off another screen (the 'analog hole').",
                    *(["The signer's legal identity (pseudonymous key used for privacy)."] if rec["trust_tier"] == "pseudonymous" else []),
                ]
                final_verdict = "verified_unchanged"

                if superseded_by:
                    c0 = superseded_by[0]
                    final_verdict = "verified_edited"
                    extra_steps.append({
                        "layer": "Layer 3c • Registry Ancestry Check",
                        "status": "warn",
                        "detail": c0["summary"],
                    })
                    can_list.append(
                        f"Competing origin alert: even though {rec['manifest_id']} was signed intact, "
                        f"{c0['likely_root_id']} appears to be the broader/unedited root ({c0['confidence']} evidence)."
                    )
                    cannot_list.append(
                        "Software registration timestamps alone cannot prove who captured the scene first when an edited/cropped copy was registered before the original."
                    )
                elif ambiguous_conflict:
                    c0 = ambiguous_conflict[0]
                    final_verdict = "verified_edited"
                    extra_steps.append({
                        "layer": "Layer 3c • Registry Ancestry Check",
                        "status": "warn",
                        "detail": c0["summary"],
                    })
                    cannot_list.append(
                        "Two equally-framed versions with localized edits exist in the registry; without hardware-attested shutter signing, creation order cannot be proven."
                    )
                elif derived_or_disputed:
                    c0 = derived_or_disputed[0]
                    extra_steps.append({
                        "layer": "Layer 3c • Registry Ancestry Check",
                        "status": "warn",
                        "detail": c0["summary"],
                    })
                    can_list.append(
                        f"Earlier/conflicting registry entry detected, and geometric/forensic cues favor {rec['manifest_id']} as the unedited root ({c0['confidence']} evidence)."
                    )
                    cannot_list.append(
                        "Because another version of this scene was registered separately in the log, creation order cannot be 100% cryptographically proven without shutter-time hardware attestation."
                    )

                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                return _build_response(
                    verdict=final_verdict,
                    record=rec,
                    steps=steps + extra_steps,
                    elapsed_ms=elapsed_ms,
                    dims=[s_w, s_h],
                    suspect_url=bgr_to_data_url(suspect_bgr, ".jpg", 85),
                    competing_origins=competing,
                    can_prove=can_list,
                    cannot_prove=cannot_list,
                )
    else:
        steps.append({
            "layer": "Layer 1 • Embedded Manifest",
            "status": "warn",
            "detail": "Metadata missing / stripped (normal for screenshots, WhatsApp, or social re-uploads).",
        })

    # If signature was explicitly corrupted inside metadata, immediately flag tampered!
    if sig_failed_reason is not None:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return _build_response(
            verdict="invalid_tampered",
            record=store.get_record(claimed_manifest_id) if claimed_manifest_id else None,
            steps=steps,
            elapsed_ms=elapsed_ms,
            dims=[s_w, s_h],
            suspect_url=bgr_to_data_url(suspect_bgr, ".jpg", 85),
            can_prove=[
                sig_failed_reason,
                "The attached provenance claim cannot be trusted.",
            ],
            cannot_prove=[
                "Who corrupted or altered the provenance label.",
                "Whether the underlying pixels might independently match a different signed source.",
            ],
        )

    # ── Layer 2: Invisible DCT Watermark (Offline Lookup Pointer) ─────────────
    wm = extract_watermark(suspect_bgr)
    wm_record = store.get_by_watermark_id(wm["watermark_id"]) if wm["found"] else None
    if wm["found"]:
        steps.append({
            "layer": "Layer 2 • Invisible Watermark",
            "status": "pass" if wm_record else "warn",
            "detail": (
                f"Decoded payload {wm['watermark_id_hex']} (CRC-12 valid, confidence={wm['confidence']:.0%}, z={wm['median_z']})."
                + (" Matched registry pointer." if wm_record else " Pointer not found in local registry.")
            ),
        })
    else:
        steps.append({
            "layer": "Layer 2 • Invisible Watermark",
            "status": "warn",
            "detail": f"No intact watermark decoded (CRC={wm['crc_valid']}, SNR={wm['snr']}). Falling back to visual fingerprinting.",
        })

    # ── Layer 3: Global Hash Pre-filter + Local SIFT / RANSAC Alignment ───────
    records = store.list_records()
    if not records:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return _build_response(
            verdict="unknown",
            record=None,
            steps=steps + [{"layer": "Layer 3 • Soft-Binding Registry", "status": "info", "detail": "Registry is currently empty."}],
            elapsed_ms=elapsed_ms,
            dims=[s_w, s_h],
            suspect_url=bgr_to_data_url(suspect_bgr, ".jpg", 85),
            can_prove=["Only that no signed provenance records exist in the lookup registry yet."],
            cannot_prove=["Whether this image is authentic, AI-generated, or manipulated."],
        )

    glob = compute_global_fingerprints(suspect_bgr)
    scored_candidates: list[tuple[float, dict[str, Any], int, float]] = []
    for rec in records:
        hd = min(hamming_hex(glob["phash"], rec["phash"]), hamming_hex(glob["dhash"], rec["dhash"]))
        cs = cosine_sim(glob["global_vec"], rec["global_vec"])
        priority = (1.0 - hd / 64.0) * 0.6 + max(0.0, cs) * 0.4
        if wm_record and rec["manifest_id"] == wm_record["manifest_id"]:
            priority += 2.0
        if claimed_manifest_id and rec["manifest_id"] == claimed_manifest_id:
            priority += 2.0
        scored_candidates.append((priority, rec, hd, cs))

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    top_rec = scored_candidates[0]
    steps.append({
        "layer": "Layer 3a • Global Fingerprint",
        "status": "info",
        "detail": (
            f"Scanned {len(records)} registered record(s). Closest global match: "
            f"{top_rec[1]['manifest_id']} (min hash dist={top_rec[2]}/64, cosine={top_rec[3]:.2f})."
        ),
    })

    # Extract local features once and verify against top candidates (up to 6 for hackathon speed)
    suspect_feat = extract_local_features(suspect_bgr)
    best_match: dict[str, Any] | None = None
    best_record: dict[str, Any] | None = None
    best_ref_bgr: np.ndarray | None = None
    best_ref_feat: dict[str, Any] | None = None
    matched_pool: list[tuple[dict[str, Any], np.ndarray, dict[str, Any], dict[str, Any]]] = []
    for _, rec, _, _ in scored_candidates[:6]:
        try:
            ref_bgr, ref_feat = _safe_load_ref(rec)
        except Exception:
            continue
        res = match_and_align(suspect_feat, ref_feat, (s_h, s_w), ref_bgr.shape[:2])
        if res["matched"]:
            matched_pool.append((rec, ref_bgr, ref_feat, res))
            if best_match is None or res["inliers"] > best_match["inliers"]:
                best_match = res
                best_record = rec
                best_ref_bgr = ref_bgr
                best_ref_feat = ref_feat

    # Check if an explicit claim (embedded manifest OR decoded watermark) failed to match the pixels!
    # That is the signature of a WATERMARK / METADATA TRANSPLANT ATTACK.
    explicit_claim_rec = None
    claim_source = None
    if claimed_manifest_id:
        explicit_claim_rec = store.get_record(claimed_manifest_id)
        claim_source = "embedded manifest"
    if explicit_claim_rec is None and wm_record is not None:
        explicit_claim_rec = wm_record
        claim_source = f"invisible watermark ({wm['watermark_id_hex']})"

    if explicit_claim_rec is not None and (
        best_record is None or best_record["manifest_id"] != explicit_claim_rec["manifest_id"]
    ):
        # Verify specifically against the claimed record so we report exact inlier evidence
        try:
            ref_bgr, ref_feat = _safe_load_ref(explicit_claim_rec)
            claim_check = match_and_align(suspect_feat, ref_feat, (s_h, s_w), ref_bgr.shape[:2])
        except Exception:
            claim_check = {"inliers": 0, "inlier_ratio": 0.0, "reason": "Could not load reference"}

        steps.append({
            "layer": "Layer 3b • Geometric Alignment (RANSAC)",
            "status": "fail",
            "detail": (
                f"TRANSPLANT / MISMATCH DETECTED! Claimed {claim_source} points to "
                f"{explicit_claim_rec['manifest_id']} ({explicit_claim_rec['display_label']}), "
                f"but pixels failed geometric match ({claim_check['inliers']} inliers, "
                f"ratio={claim_check['inlier_ratio']:.0%})."
            ),
        })
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return _build_response(
            verdict="invalid_tampered",
            record=explicit_claim_rec,
            steps=steps,
            elapsed_ms=elapsed_ms,
            dims=[s_w, s_h],
            suspect_url=bgr_to_data_url(suspect_bgr, ".jpg", 85),
            alignment=claim_check,
            can_prove=[
                f"This file carries a {claim_source} pointing to {explicit_claim_rec['manifest_id']}, but its visual content does NOT match that signed original.",
                "Consistent with a watermark/metadata transplant attack (stealing a real credential for a fake image).",
            ],
            cannot_prove=[
                "Who transplanted the credential.",
                "Where these unrelated pixels actually came from.",
            ],
        )

    # No claim AND no geometric match -> Honest UNKNOWN (NOT "Fake"!)
    if best_match is None or best_record is None or best_ref_bgr is None:
        low_res_note = min(s_w, s_h) < 220
        steps.append({
            "layer": "Layer 3b • Geometric Alignment (RANSAC)",
            "status": "warn",
            "detail": (
                f"No candidate achieved geometric consensus ({len(suspect_feat['pts'])} keypoints extracted in {s_w}x{s_h} image)."
                + (" Resolution is very low, which limits matching." if low_res_note else "")
            ),
        })
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        cannot = [
            "Whether this image is real, AI-generated, or edited.",
            "Missing provenance is common online and is NEVER proof that an image is fake.",
        ]
        if low_res_note or len(suspect_feat["pts"]) < 90:
            cannot.append("Image has low resolution or sparse texture (e.g., extreme crop, blur, or flat sky), which falls below reliable matching thresholds.")
        return _build_response(
            verdict="unknown",
            record=None,
            steps=steps,
            elapsed_ms=elapsed_ms,
            dims=[s_w, s_h],
            suspect_url=bgr_to_data_url(suspect_bgr, ".jpg", 85),
            can_prove=[
                "No embedded manifest, valid watermark, or visual fingerprint match was found in the ProofAnchor registry.",
            ],
            cannot_prove=cannot,
        )

    # Key revoked? Flag INVALID even if pixels match!
    if best_record["revoked"] or revoked_record is not None:
        rec_rev = best_record if best_record["revoked"] else revoked_record
        steps.append({
            "layer": "Layer 1 • Key Revocation Check",
            "status": "fail",
            "detail": f"Signing key for {rec_rev['manifest_id']} was REVOKED: {rec_rev.get('revoked_reason') or 'Compromised key'}.",
        })
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return _build_response(
            verdict="invalid_tampered",
            record=rec_rev,
            steps=steps,
            elapsed_ms=elapsed_ms,
            dims=[s_w, s_h],
            suspect_url=bgr_to_data_url(suspect_bgr, ".jpg", 85),
            alignment=best_match,
            can_prove=[
                f"Pixels match record {rec_rev['manifest_id']}, but its signing key has been REVOKED in the transparency log.",
                f"Revocation reason: {rec_rev.get('revoked_reason') or 'Compromised key'}.",
            ],
            cannot_prove=[
                "Whether this specific copy was created before or after the key compromise.",
            ],
        )

    # Record geometric alignment success!
    steps.append({
        "layer": "Layer 3b • Geometric Alignment (RANSAC)",
        "status": "pass",
        "detail": (
            f"Aligned to {best_record['manifest_id']} ({best_match['inliers']} inliers, "
            f"{best_match['inlier_ratio']:.0%} consensus, ~{best_match['inlier_coverage_pct']}% frame covered)."
        ),
    })

    # ── Layer 4: Structural Diff & Edit Localization ──────────────────────────
    diff = compute_forensic_diff(
        best_ref_bgr,
        suspect_bgr,
        best_match["homography"],
        inlier_box=best_match["inlier_box"],
        proj_corners=best_match["proj_corners"],
        suspect_pts=suspect_feat["pts"],
    )
    asym = diff.get("asymmetry") or {}
    dispute_reasons: list[str] = []
    if best_record["trust_tier"] != "hardware_attested":
        if asym.get("is_wider_superset"):
            dispute_reasons.append(
                f"Your image contains {asym['outside_ref_pct']}% wider natural scene outside the registered record's borders (crops cannot un-crop real scene detail)."
            )
        if diff.get("ref_looks_altered"):
            dispute_reasons.append(
                "The earlier registered record contains synthetic overlay/banner regions over clean natural background present in your image."
            )
        if (
            asym.get("res_ratio", 1.0) >= 1.35
            and asym.get("sharpness_ratio", 1.0) >= 1.25
            and not (diff["edit_detected"] and not diff.get("ref_looks_altered"))
        ):
            dispute_reasons.append(
                f"Your image preserves higher native resolution ({asym['res_ratio']}x overlap area) and sharpness ({asym['sharpness_ratio']}x) than the earlier registered copy."
            )

    steps.append({
        "layer": "Layer 4 • Forensic Diff & Dispute Check",
        "status": "warn" if (diff["edit_detected"] or dispute_reasons) else "pass",
        "detail": (
            "; ".join(dispute_reasons)
            if dispute_reasons
            else diff["note"] + f" (overlap={diff['overlap_pct']}%, SSIM={diff['global_ssim']})"
        ),
    })

    # Strip non-JSONable homography before sending
    alignment_clean = {k: v for k, v in best_match.items() if k != "homography"}

    # Check if multiple competing versions of this scene exist in the registry
    competing: list[dict[str, Any]] = []
    if best_ref_feat is not None and len(matched_pool) > 1:
        others = [(r, rb, rf) for (r, rb, rf, _) in matched_pool if r["manifest_id"] != best_record["manifest_id"]]
        competing = _analyze_competing_records(best_record, best_ref_bgr, best_ref_feat, others)

    disputed = [
        c for c in competing
        if c["relationship"] in ("superset_supersedes_earlier", "derived_from_earlier", "competing_edited_siblings")
    ]
    superseded_by = [c for c in disputed if c["likely_root_id"] and c["likely_root_id"] != best_record["manifest_id"]]
    ambiguous_conflict = [c for c in disputed if c["likely_root_id"] is None]

    if disputed:
        steps.append({
            "layer": "Layer 3c • Registry Ancestry Check",
            "status": "warn",
            "detail": disputed[0]["summary"],
        })

    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    common_cannot = [
        "Whether the original scene was staged or photographed off another display ('analog hole').",
    ]
    if best_record["trust_tier"] == "pseudonymous":
        common_cannot.append("The photographer's real-world identity (protected by pseudonymous key).")
    if diff["is_cropped"]:
        common_cannot.append(
            f"Context outside the surviving {diff['overlap_pct']}% region — cropping alone can change a photo's meaning."
        )
    if min(s_w, s_h) < 340:
        common_cannot.append("Subtle micro-edits (like a single altered digit) may fall below the noise floor at this low resolution.")
    # Check sharpness (Laplacian variance) so heavy blur is transparently surfaced
    blur_var = float(cv2.Laplacian(cv2.cvtColor(suspect_bgr, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    if blur_var < 35.0:
        common_cannot.append(
            f"Heavy image blur detected (sharpness score={blur_var:.1f}), which can cause false-positive diff spikes near lost edges."
        )

    # Run full modular Original vs Derived ancestry investigation (image_A = registered record, image_B = uploaded)
    ancestry_report = None
    try:
        ref_raw_bytes = Path(best_record["reference_path"]).read_bytes()
        ancestry_report = investigate_image_ancestry(
            ref_raw_bytes,
            raw_bytes,
            filename_a=best_record["manifest_id"],
            filename_b="uploaded_image",
            first_registered="image_A",
            capture_tier_a=best_record["trust_tier"],
            precomputed_a=(best_ref_bgr, best_ref_feat),
            precomputed_b=(suspect_bgr, suspect_feat),
        )
    except Exception:
        ancestry_report = None

    # Also treat multi-signal compression/detail/ELA victory from image_ancestry as dispute trigger
    if (
        best_record["trust_tier"] != "hardware_attested"
        and ancestry_report is not None
        and ancestry_report["verdict"] == "DISPUTED_ORIGIN"
        and not dispute_reasons
        and not (diff["edit_detected"] and not diff.get("ref_looks_altered"))
    ):
        dispute_reasons.extend(ancestry_report["evidence"])

    if dispute_reasons and not (superseded_by or ambiguous_conflict):
        return _build_response(
            verdict="disputed_origin",
            record=best_record,
            steps=steps,
            elapsed_ms=elapsed_ms,
            dims=[s_w, s_h],
            suspect_url=bgr_to_data_url(suspect_bgr, ".jpg", 85),
            alignment=alignment_clean,
            diff=diff,
            watermark=wm,
            competing_origins=competing,
            ancestry_report=ancestry_report,
            can_prove=[
                f"Record {best_record['manifest_id']} was logged earlier (index #{best_record['log_index']}, {best_record['display_label']}), NOT at hardware-attested shutter time.",
                *dispute_reasons,
                "Strong forensic indication that the earlier registered record may be a cropped, compressed, or altered derivative of this image.",
            ],
            cannot_prove=[
                "Cryptographic proof of who captured the photo first before upload (neither file has a shutter-time hardware signature).",
                "Provide a camera RAW/DNG file or burst sequence in an origin challenge for stronger forensic arbitration.",
            ],
        )

    if diff["edit_detected"] or superseded_by or ambiguous_conflict:
        can_list = [
            f"Visually anchored to signed record {best_record['manifest_id']} by {best_record['display_label']} (log #{best_record['log_index']}).",
        ]
        if diff["edit_detected"]:
            can_list.append(
                f"Detected {diff['anomaly_regions']} localized altered region(s) covering {diff['changed_area_pct']}% of the visible area (highlighted in red)."
            )
        if superseded_by:
            can_list.append(
                f"Competing origin detected: {superseded_by[0]['likely_root_id']} appears to be the broader/unedited root ({superseded_by[0]['confidence']} evidence), even if registered later."
            )
            common_cannot.append(
                "Software registration timestamps alone cannot prove capture order when a cropped/edited copy was registered before the original."
            )
        elif ambiguous_conflict:
            can_list.append(
                f"Competing version conflict with {ambiguous_conflict[0]['earlier_manifest_id'] if ambiguous_conflict[0]['earlier_manifest_id'] != best_record['manifest_id'] else ambiguous_conflict[0]['later_manifest_id']}."
            )
            common_cannot.append(
                "Two equally-framed versions with localized edits exist in the registry; without shutter-time hardware attestation, creation order cannot be proven."
            )
        return _build_response(
            verdict="verified_edited",
            record=best_record,
            steps=steps,
            elapsed_ms=elapsed_ms,
            dims=[s_w, s_h],
            suspect_url=bgr_to_data_url(suspect_bgr, ".jpg", 85),
            alignment=alignment_clean,
            diff=diff,
            watermark=wm,
            competing_origins=competing,
            ancestry_report=ancestry_report,
            can_prove=can_list,
            cannot_prove=[
                "Intent behind the edits (e.g., harmless annotation vs. deliberate manipulation).",
                *common_cannot,
            ],
        )

    can_clean = [
        f"Derived from signed original {best_record['manifest_id']} by {best_record['display_label']}.",
        f"No localized semantic edits detected inside the visible {diff['overlap_pct']}% aligned area (SSIM={diff['global_ssim']}).",
        "Provenance survived metadata stripping / re-encoding via Layer 2/3 soft binding.",
        f"Origin log entry verified at index #{best_record['log_index']}.",
    ]
    if disputed:
        can_clean.append(
            f"Conflicting registry entry detected, and geometric/forensic cues favor {best_record['manifest_id']} as the root ({disputed[0]['confidence']} evidence)."
        )
        common_cannot.append(
            "Because another version of this scene was registered separately in the log, creation order cannot be 100% cryptographically proven without shutter-time hardware attestation."
        )

    return _build_response(
        verdict="verified_transformed",
        record=best_record,
        steps=steps,
        elapsed_ms=elapsed_ms,
        dims=[s_w, s_h],
        suspect_url=bgr_to_data_url(suspect_bgr, ".jpg", 85),
        alignment=alignment_clean,
        diff=diff,
        watermark=wm,
        competing_origins=competing,
        ancestry_report=ancestry_report,
        can_prove=can_clean,
        cannot_prove=common_cannot,
    )


def _build_origin_investigation(
    verdict: str,
    record: dict[str, Any] | None,
    diff: dict[str, Any] | None,
    competing: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Answer the 3 core provenance questions honestly:
    1. Who uploaded first? (Transparency log)
    2. Which image is likely the original source? (Forensic indicators, NOT certainty)
    3. Who captured the image? (Capture-time hardware binding)
    """
    if record is None:
        return {
            "who_uploaded_first": {
                "established_by": "Transparency Log",
                "summary": "No matching entry found in the transparency log.",
                "status": "unknown",
            },
            "likely_original_source": {
                "established_by": "Forensic Indicators (Not Mathematical Proof)",
                "summary": "No registered version to compare against.",
                "confidence": "None",
                "indicators": [],
            },
            "who_captured": {
                "established_by": "Capture-Time Hardware Auth (Tier C)",
                "summary": "No capture-time or upload-time cryptographic signature present.",
                "capture_attested": False,
            },
        }

    # 1. Who uploaded first?
    is_hw = record["trust_tier"] == "hardware_attested"
    who_first = {
        "established_by": "Transparency Log",
        "summary": (
            f"{record['display_label']} registered first at log #{record['log_index']} "
            f"({record['created_at']}, {record['trust_tier']})."
        ),
        "status": "logged",
    }

    # 2. Which image is likely the original source? (Forensic indicators)
    asym = (diff or {}).get("asymmetry") or {}
    indicators: list[dict[str, str]] = []

    # Superset crop indicator
    if asym.get("is_wider_superset"):
        indicators.append({
            "name": "Superset crop detection",
            "signal": "Favors your uploaded image",
            "detail": f"Your image shows {asym.get('outside_ref_pct', 0)}% wider natural scene outside the registered record's frame.",
        })
    elif diff and diff.get("is_cropped") and not diff.get("cropped_ui_detected"):
        indicators.append({
            "name": "Superset crop detection",
            "signal": "Favors earlier registered record",
            "detail": f"Your image covers {diff.get('overlap_pct', 100)}% of the registered frame.",
        })
    else:
        indicators.append({
            "name": "Superset crop detection",
            "signal": "Same framing",
            "detail": "Both images cover approximately the same field of view.",
        })

    # Resolution & FFT indicator
    res_r = asym.get("res_ratio", 1.0)
    sharp_r = asym.get("sharpness_ratio", 1.0)
    fft_r = asym.get("fft_ratio", 1.0)
    if res_r >= 1.35 or (sharp_r >= 1.25 and fft_r >= 1.15):
        indicators.append({
            "name": "Resolution & FFT detail analysis",
            "signal": "Favors your uploaded image",
            "detail": f"Higher native detail retained (area={res_r}x, sharpness={sharp_r}x, FFT high-freq={fft_r}x).",
        })
    elif res_r <= 0.78 or sharp_r <= 0.75:
        indicators.append({
            "name": "Resolution & FFT detail analysis",
            "signal": "Favors earlier registered record",
            "detail": f"Registered copy has higher detail/resolution (suspect/ref: area={res_r}x, sharpness={sharp_r}x, FFT={fft_r}x).",
        })
    else:
        indicators.append({
            "name": "Resolution & FFT detail analysis",
            "signal": "Comparable detail",
            "detail": f"Similar effective detail (area={res_r}x, sharpness={sharp_r}x, FFT={fft_r}x).",
        })

    # Overlay detection indicator
    if diff and diff.get("ref_looks_altered"):
        indicators.append({
            "name": "Overlay detection",
            "signal": "Favors your uploaded image",
            "detail": "Earlier registered record shows painted banner/overlay fills over clean background present in your image.",
        })
    elif diff and diff.get("edit_detected"):
        indicators.append({
            "name": "Overlay detection",
            "signal": "Favors earlier registered record",
            "detail": f"Uploaded image shows {diff.get('changed_area_pct', 0)}% localized edits/overlays not present in the registered copy.",
        })
    else:
        indicators.append({
            "name": "Overlay detection",
            "signal": "No added overlays detected",
            "detail": "No synthetic text banners, boxes, or spliced patches detected between the two.",
        })

    # Camera RAW / PRNU note
    indicators.append({
        "name": "RAW / PRNU camera-origin check",
        "signal": "Optional — run below to strengthen",
        "detail": "Upload a camera RAW/DNG file or a second photo from the same camera sensor to add supporting PRNU evidence.",
    })

    if verdict == "disputed_origin":
        likely_summary = (
            f"Forensic indicators suggest the earlier record ({record['manifest_id']}) may be derived from your uploaded image "
            "(indicators only — not mathematical proof)."
        )
        confidence = "Moderate-High" if (asym.get("is_wider_superset") and diff and diff.get("ref_looks_altered")) else "Moderate"
    elif verdict == "verified_unchanged":
        likely_summary = "Exact pixel match to the registered file; no forensic discrepancy."
        confidence = "High"
    elif verdict == "verified_transformed":
        likely_summary = f"Forensic indicators align with your image being a resaved/cropped copy of {record['manifest_id']}."
        confidence = "High"
    elif verdict == "verified_edited":
        likely_summary = (
            "Competing versions exist in the registry; see ancestry notes."
            if competing
            else f"Forensic indicators suggest your image was edited/annotated from {record['manifest_id']}."
        )
        confidence = "Moderate"
    else:
        likely_summary = "Signature/pixel mismatch prevents reliable source ancestry attribution."
        confidence = "Low"

    # 3. Who captured the image?
    if is_hw:
        who_captured = {
            "established_by": "Capture-Time Hardware Auth (Tier C)",
            "summary": f"Hardware-attested capture key bound to {record['display_label']} at creation time (resistant to post-upload front-running).",
            "capture_attested": True,
        }
    else:
        who_captured = {
            "established_by": "Capture-Time Hardware Auth (Tier C)",
            "summary": (
                f"NOT established — {record['manifest_id']} uses upload-time signing ({record['trust_tier']}), "
                "which cannot cryptographically prove who originally pressed the shutter."
            ),
            "capture_attested": False,
        }

    return {
        "who_uploaded_first": who_first,
        "likely_original_source": {
            "established_by": "Forensic Indicators (Not Mathematical Proof)",
            "summary": likely_summary,
            "confidence": confidence,
            "indicators": indicators,
        },
        "who_captured": who_captured,
    }


def _build_response(
    *,
    verdict: str,
    record: dict[str, Any] | None,
    steps: list[dict[str, Any]],
    elapsed_ms: int,
    dims: list[int],
    suspect_url: str,
    can_prove: list[str],
    cannot_prove: list[str],
    alignment: dict[str, Any] | None = None,
    diff: dict[str, Any] | None = None,
    watermark: dict[str, Any] | None = None,
    competing_origins: list[dict[str, Any]] | None = None,
    ancestry_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    meta = VERDICT_META[verdict]
    rec_summary = None
    if record is not None:
        m = record["manifest"]
        rec_summary = {
            "manifest_id": record["manifest_id"],
            "action": record["action"],
            "display_label": record["display_label"],
            "trust_tier": record["trust_tier"],
            "trust_tier_label": TRUST_TIER_LABEL.get(record["trust_tier"], record["trust_tier"]),
            "creator_did": record["creator_did"],
            "created_at": record["created_at"],
            "log_index": record["log_index"],
            "revoked": record["revoked"],
            "watermark_id_hex": m["bindings"]["watermark_id_hex"],
            "privacy": m["privacy"],
            "notes": m.get("notes", ""),
        }
    return {
        "verdict": verdict,
        "verdict_label": meta["label"],
        "tone": meta["tone"],
        "headline": meta["headline"],
        "elapsed_ms": elapsed_ms,
        "image_dims": dims,
        "record": rec_summary,
        "pipeline_steps": steps,
        "can_prove": can_prove,
        "cannot_prove": cannot_prove,
        "alignment": alignment,
        "diff": diff,
        "watermark": watermark,
        "competing_origins": competing_origins or [],
        "ancestry_report": ancestry_report,
        "origin_investigation": _build_origin_investigation(verdict, record, diff, competing_origins),
        "suspect_preview_url": suspect_url,
    }
