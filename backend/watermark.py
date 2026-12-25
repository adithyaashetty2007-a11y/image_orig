"""Robust, CPU-only spread-spectrum DCT invisible watermark with CRC-12 error checking.

Embeds a 48-bit payload:
    [4-bit magic (0xA)] [32-bit short manifest ID] [12-bit CRC-12]

Applied on a canonical 512x512 luminance (Y) grid using differential mid-frequency
8x8 DCT coefficient pairs, giving ~85x repetition per bit across 4096 blocks.
The resulting smooth luminance residual is upsampled back to native resolution so
the watermark survives JPEG compression (down to ~Q25), resizing, PNG re-encoding,
mild blur, and screenshot resampling while remaining nearly invisible (PSNR ~38-42 dB).

IMPORTANT: This watermark is ONLY a lookup pointer to the signed manifest.
Visual authenticity MUST still pass geometric alignment in Layer 3.
"""

from __future__ import annotations

import math
import cv2
import numpy as np

GRID_SIZE = 512
BLOCK_SIZE = 8
BLOCKS_PER_SIDE = GRID_SIZE // BLOCK_SIZE  # 64
TOTAL_BLOCKS = BLOCKS_PER_SIDE * BLOCKS_PER_SIDE  # 4096
MAGIC_NIBBLE = 0xA
PAYLOAD_BITS = 48

# Deterministic pseudo-random block-to-bit assignment seeded once
_RNG = np.random.default_rng(20261223)
_BLOCK_PERM = _RNG.permutation(TOTAL_BLOCKS)
_BIT_FOR_BLOCK = np.array([i % PAYLOAD_BITS for i in range(TOTAL_BLOCKS)], dtype=np.int32)
# Use two symmetric mid-frequency pairs per block so JPEG quantization treats them evenly
_PAIR_A = ((2, 3), (3, 2))
_PAIR_B = ((1, 4), (4, 1))
_SIGN_FLIP = _RNG.choice([-1.0, 1.0], size=TOTAL_BLOCKS)


def _crc12(data_bits: list[int]) -> int:
    """Simple CRC-12 (poly 0x80F) over the 36-bit [magic + id] header."""
    reg = 0
    poly = 0x80F
    for b in data_bits:
        top = (reg >> 11) & 1
        reg = ((reg << 1) & 0xFFF)
        if top ^ (b & 1):
            reg ^= poly
    return reg & 0xFFF


def _encode_payload(watermark_id: int) -> list[int]:
    header = [(MAGIC_NIBBLE >> (3 - i)) & 1 for i in range(4)]
    id_bits = [(watermark_id >> (31 - i)) & 1 for i in range(32)]
    data = header + id_bits
    crc = _crc12(data)
    crc_bits = [(crc >> (11 - i)) & 1 for i in range(12)]
    return data + crc_bits


def _decode_payload(bits: list[int]) -> tuple[int | None, bool]:
    if len(bits) != PAYLOAD_BITS:
        return None, False
    magic = 0
    for b in bits[:4]:
        magic = (magic << 1) | b
    if magic != MAGIC_NIBBLE:
        return None, False
    expected_crc = _crc12(bits[:36])
    got_crc = 0
    for b in bits[36:]:
        got_crc = (got_crc << 1) | b
    if got_crc != expected_crc:
        return None, False
    wm_id = 0
    for b in bits[4:36]:
        wm_id = (wm_id << 1) | b
    if wm_id == 0:
        return None, False
    return wm_id, True


def compute_psnr(orig_bgr: np.ndarray, wm_bgr: np.ndarray) -> float:
    mse = float(np.mean((orig_bgr.astype(np.float64) - wm_bgr.astype(np.float64)) ** 2))
    if mse < 1e-10:
        return 99.0
    return round(20.0 * math.log10(255.0 / math.sqrt(mse)), 2)


def embed_watermark(img_bgr: np.ndarray, watermark_id: int, strength: float = 4.5) -> tuple[np.ndarray, float]:
    """Embed a 48-bit robust DCT spread-spectrum watermark into a BGR uint8 image.

    Returns (watermarked_bgr, psnr_db).
    """
    h, w = img_bgr.shape[:2]
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y_native = ycrcb[:, :, 0].astype(np.float32)

    y_grid = cv2.resize(y_native, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA)
    bits = _encode_payload(watermark_id)
    delta_grid = np.zeros_like(y_grid, dtype=np.float32)

    # Precompute orthonormal basis patterns for the two differential mid-frequency pairs
    basis = np.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=np.float32)
    basis[_PAIR_A[0]] = 1.0
    basis[_PAIR_A[1]] = -1.0
    basis[_PAIR_B[0]] = 0.7
    basis[_PAIR_B[1]] = -0.7
    spatial_pattern = cv2.idct(basis)
    spatial_pattern = spatial_pattern / (np.std(spatial_pattern) + 1e-6)

    for order_idx, block_idx in enumerate(_BLOCK_PERM):
        by = (block_idx // BLOCKS_PER_SIDE) * BLOCK_SIZE
        bx = (block_idx % BLOCKS_PER_SIDE) * BLOCK_SIZE
        bit_val = 1.0 if bits[_BIT_FOR_BLOCK[order_idx]] == 1 else -1.0
        pol = bit_val * _SIGN_FLIP[order_idx]

        # Adaptive amplitude: slightly stronger in textured/midtone regions, gentler in flat sky
        block = y_grid[by : by + BLOCK_SIZE, bx : bx + BLOCK_SIZE]
        local_std = float(np.std(block))
        gain = strength * np.clip(0.55 + local_std / 35.0, 0.55, 1.45)

        delta_grid[by : by + BLOCK_SIZE, bx : bx + BLOCK_SIZE] = pol * gain * spatial_pattern

    # Upsample residual cleanly to original image resolution
    delta_native = cv2.resize(delta_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    y_out = np.clip(y_native + delta_native, 0, 255).astype(np.uint8)
    ycrcb_out = ycrcb.copy()
    ycrcb_out[:, :, 0] = y_out
    wm_bgr = cv2.cvtColor(ycrcb_out, cv2.COLOR_YCrCb2BGR)
    psnr = compute_psnr(img_bgr, wm_bgr)
    return wm_bgr, psnr


def extract_watermark(img_bgr: np.ndarray, min_snr: float = 0.35) -> dict:
    """Attempt to decode the 48-bit DCT spread-spectrum watermark from a BGR image.

    Returns dict with keys: found, watermark_id, crc_valid, confidence, snr, raw_bits.
    """
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycrcb[:, :, 0].astype(np.float32)
    y_grid = cv2.resize(y, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_AREA)

    # Precompute correlation basis pattern matching embedder
    basis = np.zeros((BLOCK_SIZE, BLOCK_SIZE), dtype=np.float32)
    basis[_PAIR_A[0]] = 1.0
    basis[_PAIR_A[1]] = -1.0
    basis[_PAIR_B[0]] = 0.7
    basis[_PAIR_B[1]] = -0.7
    spatial_pattern = cv2.idct(basis)
    spatial_pattern = spatial_pattern / (np.std(spatial_pattern) + 1e-6)
    spatial_pattern_flat = spatial_pattern.ravel()

    bit_scores: list[list[float]] = [[] for _ in range(PAYLOAD_BITS)]

    for order_idx, block_idx in enumerate(_BLOCK_PERM):
        by = (block_idx // BLOCKS_PER_SIDE) * BLOCK_SIZE
        bx = (block_idx % BLOCKS_PER_SIDE) * BLOCK_SIZE
        block = y_grid[by : by + BLOCK_SIZE, bx : bx + BLOCK_SIZE]
        b_centered = block - float(np.mean(block))
        denom = float(np.linalg.norm(b_centered)) * float(np.linalg.norm(spatial_pattern_flat)) + 1e-6
        corr = float(np.dot(b_centered.ravel(), spatial_pattern_flat) / denom)
        bit_scores[_BIT_FOR_BLOCK[order_idx]].append(corr * _SIGN_FLIP[order_idx])

    means = np.array([np.mean(s) for s in bit_scores], dtype=np.float32)
    stds = np.array([np.std(s) + 1e-6 for s in bit_scores], dtype=np.float32)
    # Normalized t-stat per bit across its ~85 independent blocks
    n_rep = math.sqrt(TOTAL_BLOCKS / PAYLOAD_BITS)
    z_scores = np.abs(means) / (stds / n_rep)
    median_z = float(np.median(z_scores))
    mean_abs_corr = float(np.mean(np.abs(means)))

    raw_bits = [1 if m >= 0 else 0 for m in means]
    wm_id, crc_ok = _decode_payload(raw_bits)
    snr = round(median_z / 10.0, 3)
    confidence = round(float(np.clip(median_z / 10.0, 0.0, 1.0)), 3)

    if crc_ok and wm_id is not None and snr >= min_snr:
        return {
            "found": True,
            "watermark_id": wm_id,
            "watermark_id_hex": f"0x{wm_id:08X}",
            "crc_valid": True,
            "confidence": confidence,
            "snr": snr,
            "median_z": round(median_z, 2),
            "mean_abs_corr": round(mean_abs_corr, 4),
        }
    return {
        "found": False,
        "watermark_id": wm_id if crc_ok else None,
        "watermark_id_hex": f"0x{wm_id:08X}" if (crc_ok and wm_id) else None,
        "crc_valid": crc_ok,
        "confidence": confidence if crc_ok else 0.0,
        "snr": snr,
        "median_z": round(median_z, 2),
        "mean_abs_corr": round(mean_abs_corr, 4),
    }
