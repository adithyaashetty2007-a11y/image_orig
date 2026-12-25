"""Automated 10-case forensic suite for ProofAnchor (TruFor + Noiseprint++ + SIFT/RANSAC + JPEG + PRNU)."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from forensics.image_ancestry import investigate_pair
from samples import get_sample_bytes
from transforms import apply_transform_chain, bgr_to_pil, pil_to_bgr
from watermark import embed_watermark


def _run_case(name: str, b1: bytes, b2: bytes, **kwargs) -> dict:
    res = investigate_pair(b1, b2, **kwargs)
    fr = res["forensic_results"]
    tf = fr["trufor"]
    np_mod = fr["noiseprint"]
    print(
        f"{name:<48} | verdict={res['verdict']:<16} | orig={str(res['likely_original']):<8} | "
        f"conf={res['confidence']:<12} | trufor={tf['status']} | np++={np_mod['status']} | "
        f"transforms={res['transformations_detected']}"
    )
    return res


def main() -> None:
    orig_scene = get_sample_bytes("sahyadri_scene")
    orig_doc = get_sample_bytes("press_bulletin")
    night = get_sample_bytes("unrelated_night")

    # Convert reference scene to high-quality JPEG so JPEG tests are realistic
    buf_jpg = io.BytesIO()
    Image.open(io.BytesIO(orig_scene)).convert("RGB").save(buf_jpg, format="JPEG", quality=92)
    orig_jpg92 = buf_jpg.getvalue()

    print("=== ProofAnchor 10-Case Forensics Test Suite ===")
    # TEST 1: Original first, cropped second
    cropped = apply_transform_chain(orig_scene, [
        {"type": "crop", "params": {"keep": 0.62, "position": "center"}},
        {"type": "jpeg_compress", "params": {"quality": 70}},
    ])["bytes"]
    r1 = _run_case("TEST 1: Original first, Cropped second", orig_scene, cropped)
    assert r1["likely_original"] == "image_1"

    # TEST 2: Cropped first, original second
    r2 = _run_case("TEST 2: Cropped first, Original second", cropped, orig_scene)
    assert r2["likely_original"] == "image_2"

    # TEST 3: Original vs compressed JPEG (both orders)
    comp = apply_transform_chain(orig_jpg92, [{"type": "jpeg_compress", "params": {"quality": 38}}])["bytes"]
    r3a = _run_case("TEST 3a: Original Q92 vs Compressed Q38", orig_jpg92, comp)
    r3b = _run_case("TEST 3b: Compressed Q38 vs Original Q92", comp, orig_jpg92)
    assert r3a["likely_original"] == "image_1" and r3b["likely_original"] == "image_2"

    # TEST 4: Original vs resized image (both orders)
    resized = apply_transform_chain(orig_scene, [{"type": "resize", "params": {"scale": 0.55}}])["bytes"]
    r4a = _run_case("TEST 4a: Original vs Resized 55%", orig_scene, resized)
    r4b = _run_case("TEST 4b: Resized 55% vs Original", resized, orig_scene)
    assert r4a["likely_original"] == "image_1" and r4b["likely_original"] == "image_2"

    # TEST 5: Original vs watermarked image (visible/invisible watermark test)
    bgr_sc = pil_to_bgr(Image.open(io.BytesIO(orig_scene)))
    wm_bgr, _ = embed_watermark(bgr_sc, 0x12345678, strength=5.0)
    buf_wm = io.BytesIO()
    bgr_to_pil(wm_bgr).save(buf_wm, format="PNG")
    r5 = _run_case("TEST 5: Original vs Invisible-Watermarked", orig_scene, buf_wm.getvalue())
    # Honest expectation: invisible DCT watermark intentionally preserves quality -> may be INCONCLUSIVE or subtle noise

    # TEST 6: Original vs blurred image
    blurred = apply_transform_chain(orig_scene, [{"type": "blur", "params": {"radius": 1.8}}])["bytes"]
    r6a = _run_case("TEST 6a: Original vs Blurred (r=1.8)", orig_scene, blurred)
    r6b = _run_case("TEST 6b: Blurred (r=1.8) vs Original", blurred, orig_scene)
    assert r6a["likely_original"] == "image_1" and r6b["likely_original"] == "image_2"

    # TEST 7: Original vs screenshot
    shot = apply_transform_chain(orig_scene, [
        {"type": "screenshot_frame"},
        {"type": "jpeg_compress", "params": {"quality": 55}},
    ])["bytes"]
    r7a = _run_case("TEST 7a: Original vs Screenshot", orig_scene, shot)
    r7b = _run_case("TEST 7b: Screenshot vs Original", shot, orig_scene)
    assert r7a["likely_original"] == "image_1" and r7b["likely_original"] == "image_2"

    # TEST 8: Original vs spliced/inserted object + banner (both orders)
    spliced = apply_transform_chain(orig_scene, [{"type": "splice_patch"}])["bytes"]
    r8a = _run_case("TEST 8a: Original vs Spliced Object", orig_scene, spliced)
    r8b = _run_case("TEST 8b: Spliced Object vs Original", spliced, orig_scene)
    assert r8a["likely_original"] == "image_1" and r8b["likely_original"] == "image_2"

    banner = apply_transform_chain(orig_doc, [{"type": "add_text_overlay", "params": {"text": "FAKE NOTICE"}}])["bytes"]
    r8c = _run_case("TEST 8c: Banner Edit vs Clean Original Doc", banner, orig_doc)
    assert r8c["likely_original"] == "image_2"

    # TEST 9: Two unrelated photographs
    r9 = _run_case("TEST 9: Two Unrelated Photographs", orig_scene, night)
    assert r9["verdict"] == "UNRELATED_IMAGES"

    # TEST 10: Two visually identical/insufficient-evidence images
    r10 = _run_case("TEST 10: Identical PNG Duplicates", orig_scene, orig_scene)
    assert r10["verdict"] == "INCONCLUSIVE"

    print("\nSummary of model statuses from last run:")
    for mod_name, mod_data in r8b["forensic_results"].items():
        print(f"  - {mod_name:<15}: status={mod_data.get('status')}")
    print("\nAll required assertions passed! (Test 5 watermarked result:", r5["verdict"], r5["confidence"], ")")


if __name__ == "__main__":
    main()
