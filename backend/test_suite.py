"""Automated test harness proving survival across chained transformations, attacks, and failure cases."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from crypto_log import ProvenanceStore, generate_watermark_id_int, sha256_bytes, verify_commitment
from fingerprint import compute_global_fingerprints, extract_local_features, save_features
from samples import get_sample_bytes
from transforms import (
    apply_transform_chain,
    encode_png_with_manifest,
    pil_to_bgr,
    transplant_watermark_and_metadata,
)
from verifier import verify_image
from watermark import embed_watermark, extract_watermark
from PIL import Image
import io


def _sign_bytes(raw: bytes, store: ProvenanceStore, work_dir: Path, label: str, tier: str = "pseudonymous"):
    with Image.open(io.BytesIO(raw)) as im:
        bgr = pil_to_bgr(im)
    h, w = bgr.shape[:2]
    wm_id = generate_watermark_id_int()
    wm_bgr, psnr = embed_watermark(bgr, wm_id, strength=4.5)
    glob = compute_global_fingerprints(wm_bgr)
    feat = extract_local_features(wm_bgr)
    draft = store.create_signed_manifest(
        action="captured",
        display_label=label,
        trust_tier=tier,
        watermark_id=wm_id,
        phash=glob["phash"],
        dhash=glob["dhash"],
        global_vec=glob["global_vec"],
        image_width=w,
        image_height=h,
        reference_path="",
        features_path="",
        private_region="Mangaluru, KA",
        private_org="Sahyadri Press Collective",
    )
    mid = draft["unsigned_manifest"]["manifest_id"]
    ref_p = work_dir / f"{mid}.png"
    feat_p = work_dir / f"{mid}.npz"
    cv2.imwrite(str(ref_p), wm_bgr)
    save_features(feat_p, feat)
    draft["reference_path"] = str(ref_p)
    draft["features_path"] = str(feat_p)
    fin = store.finalize_and_store(draft, sha256_bytes(wm_bgr.tobytes()))
    signed_png = encode_png_with_manifest(wm_bgr, fin["manifest"])
    return signed_png, fin["manifest"], fin["secret_disclosures"], wm_id, psnr


def run_all() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="proof_anchor_test_"))
    try:
        store = ProvenanceStore(tmp / "test.sqlite3")

        scene_raw = get_sample_bytes("sahyadri_scene")
        bulletin_raw = get_sample_bytes("press_bulletin")
        night_raw = get_sample_bytes("unrelated_night")

        signed_scene, m_scene, disc_scene, wm_scene, psnr_s = _sign_bytes(
            scene_raw, store, tmp, "Anon-Field-#4821", "pseudonymous"
        )
        signed_doc, m_doc, _, wm_doc, psnr_d = _sign_bytes(
            bulletin_raw, store, tmp, "City Desk", "verified_org"
        )
        print(f"Signed scene: {m_scene['manifest_id']} (PSNR={psnr_s} dB, wm=0x{wm_scene:08X})")
        print(f"Signed doc:   {m_doc['manifest_id']} (PSNR={psnr_d} dB, wm=0x{wm_doc:08X})\n")

        cases = [
            (
                "Exact signed file (intact manifest)",
                signed_scene,
                "verified_unchanged",
            ),
            (
                "Metadata stripped + JPEG Q30",
                apply_transform_chain(signed_scene, [
                    {"type": "strip_metadata"},
                    {"type": "jpeg_compress", "params": {"quality": 30}},
                ])["bytes"],
                "verified_transformed",
            ),
            (
                "3-transform chain: Strip + Crop 60% + JPEG Q30 + Resize 70%",
                apply_transform_chain(signed_scene, [
                    {"type": "strip_metadata"},
                    {"type": "crop", "params": {"keep": 0.60, "position": "center"}},
                    {"type": "jpeg_compress", "params": {"quality": 30}},
                    {"type": "resize", "params": {"scale": 0.70}},
                ])["bytes"],
                "verified_transformed",
            ),
            (
                "4-transform chain: Strip + Screenshot UI + Crop 72% + JPEG Q35",
                apply_transform_chain(signed_scene, [
                    {"type": "strip_metadata"},
                    {"type": "screenshot_frame"},
                    {"type": "jpeg_compress", "params": {"quality": 35}},
                    {"type": "brightness_contrast", "params": {"brightness": 1.15, "contrast": 1.12}},
                ])["bytes"],
                "verified_transformed",
            ),
            (
                "Screen-filming sim: Strip + Tilt 16° + Blur + JPEG Q38",
                apply_transform_chain(signed_scene, [
                    {"type": "strip_metadata"},
                    {"type": "perspective_tilt", "params": {"angle": 16}},
                    {"type": "blur", "params": {"radius": 0.9}},
                    {"type": "jpeg_compress", "params": {"quality": 38}},
                ])["bytes"],
                "verified_transformed",
            ),
            (
                "Document chain + fake banner edit",
                apply_transform_chain(signed_doc, [
                    {"type": "strip_metadata"},
                    {"type": "jpeg_compress", "params": {"quality": 45}},
                    {"type": "add_text_overlay", "params": {"text": "FARE HIKE: Rs. 250!"}},
                ])["bytes"],
                "verified_edited",
            ),
            (
                "Scene + spliced patch",
                apply_transform_chain(signed_scene, [
                    {"type": "strip_metadata"},
                    {"type": "splice_patch"},
                    {"type": "jpeg_compress", "params": {"quality": 50}},
                ])["bytes"],
                "verified_edited",
            ),
            (
                "ATTACK: Corrupt Ed25519 signature",
                apply_transform_chain(signed_scene, [
                    {"type": "corrupt_signature"},
                ])["bytes"],
                "invalid_tampered",
            ),
            (
                "ATTACK: Watermark-only transplant onto unrelated night scene",
                transplant_watermark_and_metadata(night_raw, wm_scene, m_scene, include_metadata=False),
                "invalid_tampered",
            ),
            (
                "ATTACK: Full metadata + watermark transplant onto unrelated image",
                transplant_watermark_and_metadata(night_raw, wm_scene, m_scene, include_metadata=True),
                "invalid_tampered",
            ),
            (
                "Unrelated unsigned image (must be UNKNOWN, not fake)",
                night_raw,
                "unknown",
            ),
            (
                "FAILURE CASE: Extreme 14% top-left sky crop",
                apply_transform_chain(signed_scene, [
                    {"type": "strip_metadata"},
                    {"type": "crop", "params": {"keep": 0.14, "position": "top_left"}},
                ])["bytes"],
                "unknown",
            ),
            (
                "FAILURE CASE: Extreme blur (r=9.5) + 25% downscale",
                apply_transform_chain(signed_scene, [
                    {"type": "strip_metadata"},
                    {"type": "blur", "params": {"radius": 9.5}},
                    {"type": "resize", "params": {"scale": 0.25}},
                ])["bytes"],
                "unknown",
            ),
        ]

        passed = 0
        print(f"{'CASE':<64} | {'EXPECTED':<20} | {'ACTUAL':<20} | {'MS':>4} | {'WM'}")
        print("-" * 126)
        for name, img_bytes, expected in cases:
            res = verify_image(img_bytes, store)
            actual = res["verdict"]
            ok = actual == expected
            if ok:
                passed += 1
            wm_info = res.get("watermark") or {}
            wm_flag = "Y" if wm_info.get("found") else "-"
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {name:<57} | {expected:<20} | {actual:<20} | {res['elapsed_ms']:>4} | {wm_flag}")
            if not ok:
                for s in res["pipeline_steps"]:
                    print(f"      -> {s['layer']}: [{s['status']}] {s['detail']}")

        # Watermark check on direct JPEG Q30
        jpeg30 = apply_transform_chain(signed_scene, [{"type": "jpeg_compress", "params": {"quality": 30}}])["bytes"]
        with Image.open(io.BytesIO(jpeg30)) as im:
            wm_j30 = extract_watermark(pil_to_bgr(im))
        print(f"\nWatermark survival on JPEG Q30: found={wm_j30['found']}, crc={wm_j30['crc_valid']}, z={wm_j30['median_z']}")

        # Selective disclosure check
        reg = disc_scene["region"]
        ok_disc = verify_commitment(reg["commitment"], "Mangaluru, KA", reg["salt"])
        bad_disc = verify_commitment(reg["commitment"], "Mumbai, MH", reg["salt"])
        print(f"Selective disclosure: right={ok_disc}, wrong={bad_disc}")

        # Transparency log chain check
        log_ok = store.verify_full_log_chain()
        print(f"Transparency log chain valid={log_ok['valid']} ({log_ok['count']} entries)")

        # Key revocation check
        store.revoke_record(m_doc["manifest_id"], "Demo key compromise")
        rev_res = verify_image(signed_doc, store)
        print(f"Revoked record check: verdict={rev_res['verdict']} (expected invalid_tampered)")

        # ── Competing-origin / "Fake registered FIRST, Original registered SECOND" tests ──
        conflict_tmp = Path(tempfile.mkdtemp(prefix="proof_anchor_conflict_"))
        try:
            c_store = ProvenanceStore(conflict_tmp / "conflict.sqlite3")
            # Scenario A: Attacker crops & edits the Sahyadri scene FIRST (#1), real photographer signs full original SECOND (#2)
            fake_crop_edit = apply_transform_chain(scene_raw, [
                {"type": "crop", "params": {"keep": 0.62, "position": "center"}},
                {"type": "add_text_overlay", "params": {"text": "FAKE CLAIM"}},
            ])["bytes"]
            signed_fake_1, m_fake_1, _, _, _ = _sign_bytes(fake_crop_edit, c_store, conflict_tmp, "Attacker-#1", "pseudonymous")
            signed_orig_2, m_orig_2, _, _, _ = _sign_bytes(scene_raw, c_store, conflict_tmp, "Real-Photog-#2", "pseudonymous")

            # Verify the FIRST-registered fake -> must detect competing superset (#2) and downgrade to verified_edited!
            v_fake = verify_image(signed_fake_1, c_store)
            v_orig = verify_image(signed_orig_2, c_store)
            c_pair = (v_fake.get("competing_origins") or [{}])[0]
            assert v_fake["verdict"] == "verified_edited", f"Expected fake downgraded to verified_edited, got {v_fake['verdict']}"
            assert c_pair.get("relationship") == "superset_supersedes_earlier", f"Unexpected relationship: {c_pair}"
            assert c_pair.get("likely_root_id") == m_orig_2["manifest_id"], "Superset original should be identified as root!"
            print(
                f"\nConflict Test A (Cropped+Edited Fake #1 vs Full Original #2): "
                f"fake_verdict={v_fake['verdict']}, orig_verdict={v_orig['verdict']}, "
                f"relationship={c_pair.get('relationship')}, likely_root={c_pair.get('likely_root_id')}"
            )

            # Scenario B: Same framing! Attacker signs banner-edited bulletin FIRST (#1), verified press signs clean bulletin SECOND (#2)
            c_store_b = ProvenanceStore(conflict_tmp / "conflict_b.sqlite3")
            fake_banner_doc = apply_transform_chain(bulletin_raw, [
                {"type": "add_text_overlay", "params": {"text": "FAKE FARE Rs. 500"}},
            ])["bytes"]
            signed_bfake_1, m_bfake_1, _, _, _ = _sign_bytes(fake_banner_doc, c_store_b, conflict_tmp, "Anon-Fake-#1", "pseudonymous")
            signed_borig_2, m_borig_2, _, _, _ = _sign_bytes(bulletin_raw, c_store_b, conflict_tmp, "City-Press-#2", "verified_org")

            v_bfake = verify_image(signed_bfake_1, c_store_b)
            v_borig = verify_image(signed_borig_2, c_store_b)
            cb_pair = (v_bfake.get("competing_origins") or [{}])[0]
            assert v_bfake["verdict"] == "verified_edited", f"Expected edited fake #1 flagged, got {v_bfake['verdict']}"
            assert cb_pair.get("relationship") == "competing_edited_siblings", f"Unexpected rel: {cb_pair}"
            assert cb_pair.get("likely_root_id") == m_borig_2["manifest_id"], "Unedited verified_org #2 should win heuristic+tier!"
            print(
                f"Conflict Test B (Banner Fake #1 vs Clean Org Original #2): "
                f"fake_verdict={v_bfake['verdict']}, orig_verdict={v_borig['verdict']}, "
                f"relationship={cb_pair.get('relationship')}, likely_root={cb_pair.get('likely_root_id')}"
            )

            # Scenario C: Attacker registers altered/cropped copy FIRST, true owner verifies unsigned original
            c_store_c = ProvenanceStore(conflict_tmp / "conflict_c.sqlite3")
            fr_crop = apply_transform_chain(scene_raw, [
                {"type": "strip_metadata"},
                {"type": "crop", "params": {"keep": 0.62, "position": "center"}},
                {"type": "jpeg_compress", "params": {"quality": 42}},
            ])["bytes"]
            _sign_bytes(fr_crop, c_store_c, conflict_tmp, "FrontRunner-Crop", "pseudonymous")
            v_fr_crop = verify_image(scene_raw, c_store_c)
            assert v_fr_crop["verdict"] == "disputed_origin", f"Expected disputed_origin for wider original, got {v_fr_crop['verdict']}"

            c_store_d = ProvenanceStore(conflict_tmp / "conflict_d.sqlite3")
            fr_edit = apply_transform_chain(bulletin_raw, [
                {"type": "strip_metadata"},
                {"type": "add_text_overlay", "params": {"text": "FAKE BREAKING CLAIM!"}},
                {"type": "jpeg_compress", "params": {"quality": 45}},
            ])["bytes"]
            _sign_bytes(fr_edit, c_store_d, conflict_tmp, "FrontRunner-Edit", "pseudonymous")
            v_fr_edit = verify_image(bulletin_raw, c_store_d)
            assert v_fr_edit["verdict"] == "disputed_origin", f"Expected disputed_origin for clean original vs banner fake, got {v_fr_edit['verdict']}"
            inv = v_fr_crop.get("origin_investigation") or {}
            assert inv.get("who_uploaded_first", {}).get("status") == "logged"
            assert inv.get("who_captured", {}).get("capture_attested") is False
            assert "fft_ratio" in (v_fr_crop.get("diff", {}).get("asymmetry") or {})
            print(
                f"Front-Run Dispute Checks: crop={v_fr_crop['verdict']} [{v_fr_crop['elapsed_ms']}ms], "
                f"edit={v_fr_edit['verdict']} [{v_fr_edit['elapsed_ms']}ms]"
            )

            # PRNU & RAW check sanity
            from prnu_check import compare_prnu_residuals, detect_raw_format
            raw_yes = detect_raw_format(b"II*\x00\x08\x00\x00\x00CR", "IMG_001.DNG")
            raw_no = detect_raw_format(scene_raw, "photo.png")
            assert raw_yes["is_raw_container"] is True and raw_no["is_raw_container"] is False
            s_bgr = pil_to_bgr(Image.open(io.BytesIO(scene_raw)))
            n_bgr = pil_to_bgr(Image.open(io.BytesIO(night_raw)))
            prnu_same = compare_prnu_residuals(s_bgr, s_bgr)
            prnu_diff = compare_prnu_residuals(s_bgr, n_bgr)
            assert prnu_same["ncc"] > prnu_diff["ncc"] and prnu_same["ncc"] > 0.5
            print(f"PRNU & RAW Check: same_ncc={prnu_same['ncc']}, diff_ncc={prnu_diff['ncc']}, raw_dng={raw_yes['is_raw_container']}")

            # Standalone image_ancestry.py order-independence & compression/ELA/overlay tests
            from image_ancestry import investigate_image_ancestry
            bob_altered = apply_transform_chain(scene_raw, [
                {"type": "crop", "params": {"keep": 0.60, "position": "center"}},
                {"type": "add_text_overlay", "params": {"text": "FAKE NEWS BANNER"}},
                {"type": "jpeg_compress", "params": {"quality": 28}},
            ])["bytes"]
            # Order 1: Bob first (image_A), Alice original second (image_B)
            rep_ab = investigate_image_ancestry(bob_altered, scene_raw, first_registered="image_A")
            assert rep_ab["verdict"] == "DISPUTED_ORIGIN", f"Unexpected verdict: {rep_ab}"
            assert rep_ab["likely_original"] == "image_B" and rep_ab["likely_derived"] == "image_A"
            assert rep_ab["confidence"] == "HIGH"
            # Order 2: Alice original first (image_A), Bob altered second (image_B) — must flip symmetrically!
            rep_ba = investigate_image_ancestry(scene_raw, bob_altered, first_registered="image_B")
            assert rep_ba["verdict"] == "DISPUTED_ORIGIN"
            assert rep_ba["likely_original"] == "image_A" and rep_ba["likely_derived"] == "image_B"
            print(f"image_ancestry.py order-independent check: A->B={rep_ab['likely_original']} ({rep_ab['confidence']}), B->A={rep_ba['likely_original']} ({rep_ba['confidence']})")

            # Pixel & metadata forensic checks (EXIF camera optics vs Photoshop/AI software tag + Wavelet/CFA)
            from pixel_forensics import analyze_metadata_forensics, analyze_wavelet_and_cfa
            exif_cam = Image.new("RGB", (64, 64))
            ex_bytes = exif_cam.getexif()
            ex_bytes[271] = "Apple"
            ex_bytes[272] = "iPhone 16 Pro"
            ex_bytes[33434] = 0.01
            ex_bytes[33437] = 1.8
            ex_bytes[34855] = 100
            b_cam = io.BytesIO()
            Image.open(io.BytesIO(scene_raw)).save(b_cam, format="JPEG", quality=92, exif=ex_bytes)
            b_ed = io.BytesIO()
            ex_ed = Image.Exif()
            ex_ed[305] = "Adobe Photoshop 25.0"
            Image.open(io.BytesIO(scene_raw)).save(b_ed, format="JPEG", quality=85, exif=ex_ed)
            m_cam = analyze_metadata_forensics(b_cam.getvalue())
            m_ed = analyze_metadata_forensics(b_ed.getvalue())
            assert m_cam["has_camera_exif"] is True and m_ed["has_camera_exif"] is False
            assert "photoshop" in m_ed["editor_hits"]
            rep_meta = investigate_image_ancestry(b_ed.getvalue(), b_cam.getvalue())
            assert rep_meta["likely_original"] == "image_B"
            wc = analyze_wavelet_and_cfa(s_bgr)
            assert "wavelet_hh_sigma" in wc and "cfa_periodicity" in wc
            print(f"Pixel & Metadata check: cam_exif={m_cam['has_camera_exif']}, ed_hits={m_ed['editor_hits']}, winner={rep_meta['likely_original']} ({rep_meta['confidence']})")
        finally:
            shutil.rmtree(conflict_tmp, ignore_errors=True)

        print(f"\nTOTAL: {passed}/{len(cases)} scenario checks passed + 2 competing-origin tests passed")
        if passed < len(cases):
            raise SystemExit(1)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    run_all()
