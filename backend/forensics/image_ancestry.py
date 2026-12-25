"""Order-independent Original vs. Derived Image Ancestry Engine."""

from __future__ import annotations

import io
from typing import Any

from PIL import Image, ImageOps

from forensics.catnet_detector import run_catnet
from forensics.forensic_fusion import fuse_forensic_evidence
from forensics.image_quality import run_image_quality_and_diff
from forensics.jpeg_analysis import run_jpeg_analysis
from forensics.noiseprint_detector import run_noiseprint
from forensics.prnu_analysis import run_prnu_analysis
from forensics.sift_ransac import run_sift_ransac
from forensics.trufor_detector import run_trufor
from transforms import pil_to_bgr


def _decode_bgr(raw_bytes: bytes):
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im = ImageOps.exif_transpose(im)
        return pil_to_bgr(im)


def investigate_pair(
    raw_1: bytes,
    raw_2: bytes,
    *,
    filename_1: str = "image_1",
    filename_2: str = "image_2",
    first_registered: str | None = None,
    capture_tier_1: str | None = None,
    capture_tier_2: str | None = None,
    prnu_reference_bytes: bytes | None = None,
    prnu_reference_filename: str = "",
) -> dict[str, Any]:
    """Run all available forensic modules and fuse evidence without assuming upload order."""
    img_1 = _decode_bgr(raw_1)
    img_2 = _decode_bgr(raw_2)

    crop_res = run_sift_ransac(img_1, img_2)
    quality_res = run_image_quality_and_diff(img_1, img_2, crop_res)
    jpeg_res = run_jpeg_analysis(raw_1, img_1, raw_2, img_2)
    trufor_res = run_trufor(img_1, img_2)
    noise_res = run_noiseprint(img_1, img_2, trufor_res, crop_res)
    catnet_res = run_catnet(raw_1, raw_2)
    prnu_res = run_prnu_analysis(
        img_1,
        img_2,
        raw_1,
        raw_2,
        filename_1=filename_1,
        filename_2=filename_2,
        reference_bytes=prnu_reference_bytes,
        reference_filename=prnu_reference_filename,
    )

    fused = fuse_forensic_evidence(
        crop_res=crop_res,
        quality_res=quality_res,
        jpeg_res=jpeg_res,
        trufor_res=trufor_res,
        noise_res=noise_res,
        catnet_res=catnet_res,
        prnu_res=prnu_res,
        first_registered=first_registered,
        capture_tier_1=capture_tier_1,
        capture_tier_2=capture_tier_2,
    )

    # Strip internal numpy objects before returning JSON
    clean_crop = {k: v for k, v in crop_res.items() if k != "_internal"}
    clean_trufor = {k: v for k, v in trufor_res.items() if k != "_npp"}

    return {
        **fused,
        "forensic_results": {
            "crop_detection": clean_crop,
            "trufor": clean_trufor,
            "noiseprint": noise_res,
            "catnet": catnet_res,
            "jpeg_analysis": jpeg_res,
            "image_quality": quality_res,
            "prnu": prnu_res,
        },
    }
