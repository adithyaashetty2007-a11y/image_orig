# ProofAnchor — Original vs Fake Image Detector

A full-stack digital image forensics and media provenance platform built for the **Sahyadri Hackathon ("Proof That Survives the Screenshot" by EG)**.

Combines a minimalist orange-and-white **Original vs. Derived Image Detector** UI powered by **TruFor**, **Noiseprint++**, **SIFT + RANSAC**, **Wavelet HH1 / Bayer CFA**, **JPEG quantization / ELA**, and **EXIF/XMP metadata forensics**—alongside the full 4-layer cryptographic provenance backend (`crypto_log.py`, `verifier.py`, Ed25519 signing, transparency log, and invisible DCT watermarking).

## Architecture

### Modular Forensic Engine (`backend/forensics/`)
- `sift_ransac.py` — bidirectional SIFT + RANSAC geometry, crop containment, UI screenshot border & perspective warp detection.
- `trufor_detector.py` — official `grip-unina/TruFor` pretrained neural manipulation detection & localization (MPS/CPU).
- `noiseprint_detector.py` — learned Noiseprint++ residual homogeneity & in-region shift analysis.
- `catnet_detector.py` — CAT-Net adapter (reports `unavailable` cleanly when `CAT_full_v2.pth.tar` / `jpegio` / `torch_dct` are not installed).
- `jpeg_analysis.py` — JPEG quantization tables, 8×8 blockiness, Q90 ELA, and EXIF/AI-tag metadata inspection.
- `image_quality.py` — overlap-scoped resolution, Laplacian sharpness, 2D FFT high-frequency energy, SSIM, painted overlay detection, Wavelet HH1 & Bayer CFA traces.
- `prnu_analysis.py` — optional RAW/DNG & camera sensor PRNU correlation.
- `forensic_fusion.py` — correlation-aware 4-family evidence fusion (`LIKELY_ORIGINAL`, `LIKELY_DERIVED`, `DISPUTED_ORIGIN`, `INCONCLUSIVE`, `UNRELATED_IMAGES`).
- `image_ancestry.py` — order-independent orchestrator exposed at `POST /api/forensics/compare`.

### Cryptographic Provenance (`backend/`)
- `crypto_log.py` — Ed25519 signing (`did:key`), EXIF stripping, salted SHA-256 selective disclosure, revocation, and append-only hash-chained SQLite transparency log.
- `watermark.py` — robust 8×8 mid-frequency DCT invisible watermark (`48-bit + CRC-12`).
- `verifier.py` — 4-layer verification pipeline with plain-English verdicts and competing-origin checks.

## Setup & Running Locally

### 1. Backend (FastAPI + PyTorch)
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the official **TruFor** pretrained weights (`~248 MB` zip → `trufor.pth.tar`) into `backend/weights/`:
```bash
mkdir -p weights
curl -L -o weights/TruFor_weights.zip https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip
python3 -c "import zipfile; zipfile.ZipFile('weights/TruFor_weights.zip').extractall('weights')"
rm weights/TruFor_weights.zip
```

Start the API server:
```bash
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend (Vite + React)
```bash
cd frontend
npm install
npm run dev
```
Open **http://localhost:5173** and click **COMPARE IMAGES** (or **Try a sample comparison**).

### 3. Automated Tests
```bash
cd backend
source .venv/bin/activate
python test_suite.py
python test_forensics_10.py
```

## Notes & Limitations
- `backend/storage/` (local SQLite DB, uploaded references, and private log signing key) and `backend/weights/` are excluded via `.gitignore`.
- Forensic models provide supporting indicators, not mathematical certainty. Capture-time authenticity requires hardware-attested signing at shutter time (Tier C).
- **CAT-Net** weights (`CAT_full_v2.pth.tar`) and `jpegio` / `torch_dct` are optional and not bundled; the API transparently reports `status: "unavailable"` when missing.
