"""FastAPI server powering ProofAnchor."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image
from pydantic import BaseModel

from ancestry import analyze_sign_time_conflicts
from crypto_log import (
    ProvenanceStore,
    generate_watermark_id_int,
    sha256_bytes,
    verify_commitment,
)
from diff_forensics import bgr_to_data_url
from fingerprint import compute_global_fingerprints, extract_local_features, save_features
from samples import SAMPLES, get_sample_bytes
from forensics.image_ancestry import investigate_pair as investigate_forensics_pair
from image_ancestry import investigate_image_ancestry
from prnu_check import compare_prnu_residuals, decode_bytes_or_none, detect_raw_format
from transforms import (
    apply_transform_chain,
    encode_png_with_manifest,
    pil_to_bgr,
    transplant_watermark_and_metadata,
)
from verifier import verify_image
from watermark import embed_watermark

BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
REFS_DIR = STORAGE_DIR / "references"
FEATS_DIR = STORAGE_DIR / "features"
DB_PATH = STORAGE_DIR / "proof_anchor.sqlite3"

for d in (STORAGE_DIR, REFS_DIR, FEATS_DIR):
    d.mkdir(parents=True, exist_ok=True)

store = ProvenanceStore(DB_PATH)

app = FastAPI(title="ProofAnchor API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _decode_data_url(data_url: str) -> bytes:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    return base64.b64decode(data_url)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": True,
        "records": len(store.list_records()),
        "log": store.verify_full_log_chain(),
    }


@app.get("/api/samples")
def list_samples() -> list[dict[str, str]]:
    return [
        {"id": sid, "title": info["title"], "description": info["description"]}
        for sid, info in SAMPLES.items()
    ]


@app.get("/api/samples/{sample_id}")
def fetch_sample(sample_id: str) -> Response:
    try:
        data = get_sample_bytes(sample_id)
        return Response(content=data, media_type="image/png")
    except KeyError:
        raise HTTPException(status_code=404, detail="Sample not found")


@app.get("/api/records")
def list_records() -> list[dict[str, Any]]:
    out = []
    for rec in store.list_records():
        ref_img = cv2.imread(rec["reference_path"])
        thumb = None
        if ref_img is not None:
            th = 160
            tw = max(1, int(ref_img.shape[1] * (th / max(ref_img.shape[0], 1))))
            thumb = bgr_to_data_url(cv2.resize(ref_img, (tw, th)), ".jpg", 78)
        out.append({
            "manifest_id": rec["manifest_id"],
            "action": rec["action"],
            "display_label": rec["display_label"],
            "trust_tier": rec["trust_tier"],
            "creator_did": rec["creator_did"],
            "watermark_id_hex": f"0x{rec['watermark_id']:08X}",
            "log_index": rec["log_index"],
            "revoked": rec["revoked"],
            "revoked_reason": rec["revoked_reason"],
            "created_at": rec["created_at"],
            "dims": [rec["image_width"], rec["image_height"]],
            "privacy": rec["manifest"]["privacy"],
            "has_disclosures": list(rec["disclosures"].keys()),
            "thumbnail_url": thumb,
        })
    return out


@app.get("/api/records/{manifest_id}/disclosures")
def get_disclosures(manifest_id: str) -> dict[str, Any]:
    """Demo helper: return the creator's private salted disclosure bundle (normally held only by creator)."""
    rec = store.get_record(manifest_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Record not found")
    return {
        "manifest_id": manifest_id,
        "commitments": rec["manifest"]["privacy"]["selective_commitments"],
        "creator_secrets": rec["disclosures"],
    }


class DisclosureCheckRequest(BaseModel):
    manifest_id: str
    field: str  # "region" or "org"
    value: str
    salt: str


@app.post("/api/disclose")
def verify_disclosure(req: DisclosureCheckRequest) -> dict[str, Any]:
    rec = store.get_record(req.manifest_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Record not found")
    key = f"{req.field}_hash"
    committed = rec["manifest"]["privacy"]["selective_commitments"].get(key)
    if not committed:
        return {"verified": False, "reason": f"No commitment stored for '{req.field}'"}
    committed_hex = committed.split("sha256:", 1)[-1]
    ok = verify_commitment(committed_hex, req.value, req.salt)
    return {
        "verified": ok,
        "field": req.field,
        "claimed_value": req.value,
        "committed_hash": committed,
        "reason": "Salted SHA-256 commitment verified without exposing other private fields." if ok else "Value or salt does not match the signed commitment.",
    }


@app.post("/api/records/{manifest_id}/revoke")
def revoke(manifest_id: str, reason: str = Form("Key reported compromised during demo")) -> dict[str, Any]:
    ok = store.revoke_record(manifest_id, reason=reason)
    if not ok:
        raise HTTPException(status_code=404, detail="Record not found")
    return {"ok": True, "manifest_id": manifest_id, "revoked": True, "reason": reason}


@app.get("/api/log/verify")
def verify_log() -> dict[str, Any]:
    return store.verify_full_log_chain()


@app.post("/api/sign")
async def sign_media(
    file: UploadFile = File(...),
    action: str = Form("captured"),
    display_label: str = Form("Anon-Reporter"),
    trust_tier: str = Form("pseudonymous"),
    private_region: str = Form(""),
    private_org: str = Form(""),
    notes: str = Form(""),
    watermark_strength: float = Form(4.5),
) -> dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            orig_exif_keys = len(im.getexif())
            bgr = pil_to_bgr(im)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image: {exc}")

    h, w = bgr.shape[:2]
    # Keep images reasonably sized for crisp fast hackathon demos
    max_side = 1280
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        h, w = bgr.shape[:2]

    wm_id = generate_watermark_id_int()
    wm_bgr, psnr_db = embed_watermark(bgr, wm_id, strength=float(watermark_strength))

    # Compute Layer 3 fingerprints on the watermarked image (exact signed deliverable)
    glob = compute_global_fingerprints(wm_bgr)
    local_feat = extract_local_features(wm_bgr)
    hard_pixel_sha256 = sha256_bytes(wm_bgr.tobytes())

    # Prepare manifest ID paths before finalizing
    temp_draft = store.create_signed_manifest(
        action=action,
        display_label=display_label.strip() or "Anon-Reporter",
        trust_tier=trust_tier,
        watermark_id=wm_id,
        phash=glob["phash"],
        dhash=glob["dhash"],
        global_vec=glob["global_vec"],
        image_width=w,
        image_height=h,
        reference_path="",
        features_path="",
        private_region=private_region.strip() or None,
        private_org=private_org.strip() or None,
        strip_exif=True,
        gps_stored=False,
        notes=notes.strip(),
    )
    mid = temp_draft["unsigned_manifest"]["manifest_id"]
    ref_path = REFS_DIR / f"{mid}.png"
    feat_path = FEATS_DIR / f"{mid}.npz"
    cv2.imwrite(str(ref_path), wm_bgr)
    save_features(feat_path, local_feat)
    temp_draft["reference_path"] = str(ref_path)
    temp_draft["features_path"] = str(feat_path)

    finalized = store.finalize_and_store(temp_draft, hard_pixel_sha256)
    manifest = finalized["manifest"]
    signed_png_bytes = encode_png_with_manifest(wm_bgr, manifest)

    # Check if visually related / conflicting records already exist in the registry
    existing = [r for r in store.list_records() if r["manifest_id"] != mid]
    new_stub = {
        "manifest_id": mid,
        "log_index": manifest["transparency_log"]["log_index"],
        "display_label": manifest["creator"]["display_label"],
        "trust_tier": manifest["creator"]["trust_tier"],
    }
    ancestry_conflicts = analyze_sign_time_conflicts(new_stub, wm_bgr, local_feat, existing)

    return {
        "manifest": manifest,
        "watermark_psnr_db": psnr_db,
        "exif_tags_stripped": orig_exif_keys,
        "keypoints_indexed": int(len(local_feat["pts"])),
        "signed_image_data_url": f"data:image/png;base64,{base64.b64encode(signed_png_bytes).decode('ascii')}",
        "signed_size_bytes": len(signed_png_bytes),
        "secret_disclosures": finalized["secret_disclosures"],
        "ancestry_conflicts": ancestry_conflicts,
    }


class TransformRequest(BaseModel):
    image_data_url: str
    steps: list[dict[str, Any]]


@app.post("/api/transform")
def transform_media(req: TransformRequest) -> dict[str, Any]:
    try:
        raw = _decode_data_url(req.image_data_url)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image data URL: {exc}")
    result = apply_transform_chain(raw, req.steps)
    out_bytes = result["bytes"]
    with Image.open(io.BytesIO(out_bytes)) as im:
        fmt = im.format or "PNG"
        dims = [im.width, im.height]
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    data_url = f"data:{mime};base64,{base64.b64encode(out_bytes).decode('ascii')}"
    return {
        "output_data_url": data_url,
        "output_format": fmt,
        "output_dims": dims,
        "output_bytes": len(out_bytes),
        "history": result["history"],
    }


class TransplantAttackRequest(BaseModel):
    source_manifest_id: str
    target_image_data_url: str
    include_metadata: bool = True


@app.post("/api/attack/front-run-demo")
def front_run_demo(mode: str = Form("crop")) -> dict[str, Any]:
    """One-click demo: attacker steals a cropped or edited copy & registers it FIRST,
    then the true owner verifies their clean uncropped original against that front-run registry."""
    import shutil
    import tempfile

    sample_id = "sahyadri_scene" if mode == "crop" else "press_bulletin"
    orig_bytes = get_sample_bytes(sample_id)
    steps = (
        [
            {"type": "strip_metadata"},
            {"type": "crop", "params": {"keep": 0.62, "position": "center"}},
            {"type": "jpeg_compress", "params": {"quality": 42}},
        ]
        if mode == "crop"
        else [
            {"type": "strip_metadata"},
            {"type": "add_text_overlay", "params": {"text": "FAKE CLAIM: CLOSED FOR 6 MONTHS"}},
            {"type": "jpeg_compress", "params": {"quality": 45}},
        ]
    )
    altered_bytes = apply_transform_chain(orig_bytes, steps)["bytes"]
    with Image.open(io.BytesIO(altered_bytes)) as im:
        bgr = pil_to_bgr(im)
    h, w = bgr.shape[:2]

    tmp_dir = Path(tempfile.mkdtemp(prefix="pa_frontrun_"))
    try:
        demo_store = ProvenanceStore(tmp_dir / "demo.sqlite3")
        wm_id = generate_watermark_id_int()
        wm_bgr, _ = embed_watermark(bgr, wm_id, strength=4.5)
        glob = compute_global_fingerprints(wm_bgr)
        local_feat = extract_local_features(wm_bgr)
        draft = demo_store.create_signed_manifest(
            action="captured",
            display_label="FrontRunner-Attacker-#99",
            trust_tier="pseudonymous",
            watermark_id=wm_id,
            phash=glob["phash"],
            dhash=glob["dhash"],
            global_vec=glob["global_vec"],
            image_width=w,
            image_height=h,
            reference_path="",
            features_path="",
            notes=f"Simulated front-runner upload ({mode}) registered BEFORE true owner.",
        )
        mid = draft["unsigned_manifest"]["manifest_id"]
        ref_path = tmp_dir / f"{mid}.png"
        feat_path = tmp_dir / f"{mid}.npz"
        cv2.imwrite(str(ref_path), wm_bgr)
        save_features(feat_path, local_feat)
        draft["reference_path"] = str(ref_path)
        draft["features_path"] = str(feat_path)
        fin = demo_store.finalize_and_store(draft, sha256_bytes(wm_bgr.tobytes()))
        verify_result = verify_image(orig_bytes, demo_store)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "attacker_manifest": fin["manifest"],
        "original_image_data_url": f"data:image/png;base64,{base64.b64encode(orig_bytes).decode('ascii')}",
        "verify_result": verify_result,
        "mode": mode,
    }


@app.post("/api/attack/transplant")
def transplant_attack(req: TransplantAttackRequest) -> dict[str, Any]:
    rec = store.get_record(req.source_manifest_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Source manifest not found")
    target_bytes = _decode_data_url(req.target_image_data_url)
    attacked = transplant_watermark_and_metadata(
        target_bytes,
        rec["watermark_id"],
        rec["manifest"],
        include_metadata=req.include_metadata,
    )
    return {
        "attacked_data_url": f"data:image/png;base64,{base64.b64encode(attacked).decode('ascii')}",
        "source_manifest_id": req.source_manifest_id,
        "stolen_watermark_hex": f"0x{rec['watermark_id']:08X}",
        "metadata_copied": req.include_metadata,
    }


@app.post("/api/verify")
async def verify_upload(file: UploadFile = File(...)) -> JSONResponse:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file")
    try:
        res = verify_image(raw, store)
        return JSONResponse(content=res)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Verification failed: {exc}")


class VerifyDataUrlRequest(BaseModel):
    image_data_url: str


@app.post("/api/verify-data-url")
def verify_data_url(req: VerifyDataUrlRequest) -> dict[str, Any]:
    raw = _decode_data_url(req.image_data_url)
    return verify_image(raw, store)


@app.post("/api/verify/camera-evidence")
async def verify_camera_evidence(
    suspect_data_url: str = Form(...),
    evidence_file: UploadFile = File(...),
) -> dict[str, Any]:
    """Optional RAW/DNG container check + PRNU noise-residual comparison with a sister camera photo."""
    suspect_bytes = _decode_data_url(suspect_data_url)
    ev_bytes = await evidence_file.read()
    raw_info = detect_raw_format(ev_bytes, evidence_file.filename or "")

    sus_bgr = decode_bytes_or_none(suspect_bytes)
    ev_bgr = decode_bytes_or_none(ev_bytes)
    prnu_res = None
    if sus_bgr is not None and ev_bgr is not None:
        prnu_res = compare_prnu_residuals(sus_bgr, ev_bgr)

    return {
        "filename": evidence_file.filename,
        "raw_check": raw_info,
        "prnu": prnu_res,
        "disclaimer": "RAW container checks and PRNU noise correlation are supporting forensic indicators, not cryptographic proof.",
    }


@app.post("/api/ancestry/investigate")
async def investigate_pair(
    image_a: UploadFile = File(...),
    image_b: UploadFile = File(...),
    first_registered: str = Form(""),
    camera_reference: UploadFile | None = File(None),
) -> dict[str, Any]:
    """Order-independent Original vs Derived forensic investigation for any two images."""
    raw_a = await image_a.read()
    raw_b = await image_b.read()
    if not raw_a or not raw_b:
        raise HTTPException(status_code=400, detail="Both Image A and Image B are required.")
    cam_bytes = await camera_reference.read() if camera_reference is not None else None
    cam_name = camera_reference.filename if camera_reference is not None else ""
    first_reg = first_registered if first_registered in ("image_A", "image_B") else None
    return investigate_image_ancestry(
        raw_a,
        raw_b,
        filename_a=image_a.filename or "image_A",
        filename_b=image_b.filename or "image_B",
        first_registered=first_reg,
        camera_ref_bytes=cam_bytes,
        camera_ref_filename=cam_name or "",
    )


@app.post("/api/forensics/compare")
async def compare_forensics(
    image_1: UploadFile = File(...),
    image_2: UploadFile = File(...),
    first_registered: str = Form(""),
    camera_reference: UploadFile | None = File(None),
) -> dict[str, Any]:
    """Compare two images using the modular TruFor + Noiseprint++ + SIFT/RANSAC + JPEG + PRNU forensic pipeline."""
    raw_1 = await image_1.read()
    raw_2 = await image_2.read()
    if not raw_1 or not raw_2:
        raise HTTPException(status_code=400, detail="Both image_1 and image_2 are required.")
    cam_bytes = await camera_reference.read() if camera_reference is not None else None
    cam_name = camera_reference.filename if camera_reference is not None else ""
    first_reg = first_registered if first_registered in ("image_1", "image_2") else None
    return investigate_forensics_pair(
        raw_1,
        raw_2,
        filename_1=image_1.filename or "image_1",
        filename_2=image_2.filename or "image_2",
        first_registered=first_reg,
        prnu_reference_bytes=cam_bytes,
        prnu_reference_filename=cam_name or "",
    )
