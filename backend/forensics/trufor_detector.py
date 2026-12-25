"""Stage 2 — Official TruFor (grip-unina/TruFor) AI manipulation detection & localization wrapper."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from diff_forensics import bgr_to_data_url

BACKEND_DIR = Path(__file__).resolve().parent.parent
VENDOR_DIR = Path(__file__).resolve().parent / "trufor_vendor"
WEIGHT_CANDIDATES = [
    BACKEND_DIR / "weights" / "trufor.pth.tar",
    BACKEND_DIR / "weights" / "weights" / "trufor.pth.tar",
    BACKEND_DIR / "weights" / "TruFor_weights" / "trufor.pth.tar",
]

_LOCK = threading.Lock()
_MODEL = None
_DEVICE = None
_LOAD_ERROR: str | None = None


def _find_weights() -> Path | None:
    for p in WEIGHT_CANDIDATES:
        if p.is_file():
            return p
    return None


def _get_model():
    global _MODEL, _DEVICE, _LOAD_ERROR
    with _LOCK:
        if _MODEL is not None:
            return _MODEL, _DEVICE, None
        weights_path = _find_weights()
        if weights_path is None:
            _LOAD_ERROR = f"TruFor weights not found (expected at {WEIGHT_CANDIDATES[0]})"
            return None, None, _LOAD_ERROR

        try:
            import torch
            from yacs.config import CfgNode as CN

            if str(VENDOR_DIR) not in sys.path:
                sys.path.insert(0, str(VENDOR_DIR))

            from config import _C as base_cfg
            from models.cmx.builder_np_conf import myEncoderDecoder

            cfg = base_cfg.clone()
            cfg.defrost()
            cfg.merge_from_file(str(VENDOR_DIR / "trufor.yaml"))
            cfg.TEST.MODEL_FILE = str(weights_path)
            cfg.freeze()

            # Prefer Apple MPS if available, else CPU
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")

            checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=False)
            model = myEncoderDecoder(cfg=cfg)
            model.load_state_dict(checkpoint["state_dict"])
            model.eval()
            model = model.to(device)

            _MODEL = model
            _DEVICE = device
            _LOAD_ERROR = None
            return _MODEL, _DEVICE, None
        except Exception as exc:
            _LOAD_ERROR = f"Failed to initialize TruFor model: {exc}"
            return None, None, _LOAD_ERROR


def _infer_single(img_bgr: np.ndarray, max_dim: int = 1024) -> dict[str, Any]:
    import torch
    from torch.nn import functional as F

    model, device, err = _get_model()
    if model is None:
        raise RuntimeError(err or "TruFor unavailable")

    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        rw = max(32, (int(w * scale) // 8) * 8)
        rh = max(32, (int(h * scale) // 8) * 8)
        rgb_in = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)
    else:
        # Ensure dims divisible by 8 cleanly for Segformer patch merging
        rw = max(32, (w // 8) * 8)
        rh = max(32, (h // 8) * 8)
        rgb_in = rgb if (rw == w and rh == h) else cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)

    tensor = torch.from_numpy(rgb_in.transpose(2, 0, 1)).float().unsqueeze(0) / 256.0

    def _forward_on(dev):
        with torch.no_grad():
            x = tensor.to(dev)
            pred, conf, det, npp = model(x)
            prob_map = F.softmax(pred.squeeze(0), dim=0)[1].detach().cpu().numpy()
            conf_map = torch.sigmoid(conf.squeeze(0))[0].detach().cpu().numpy() if conf is not None else None
            det_score = float(torch.sigmoid(det).item()) if det is not None else float(np.mean(prob_map))
            npp_np = npp.squeeze(0)[0].detach().cpu().numpy() if npp is not None else None
            return prob_map, conf_map, det_score, npp_np

    try:
        prob_map, conf_map, det_score, npp_np = _forward_on(device)
    except Exception:
        # Graceful CPU fallback if any MPS op fails on unusual input shapes
        if str(device) != "cpu":
            model_cpu = model.to("cpu")
            prob_map, conf_map, det_score, npp_np = _forward_on(torch.device("cpu"))
            model_cpu.to(device)
        else:
            raise

    tampered_pct = round(100.0 * float(np.mean(prob_map > 0.5)), 2)
    return {
        "integrity_anomaly_score": round(det_score, 4),
        "mean_map_prob": round(float(np.mean(prob_map)), 4),
        "max_map_prob": round(float(np.max(prob_map)), 4),
        "tampered_area_pct": tampered_pct,
        "mean_reliability": round(float(np.mean(conf_map)), 4) if conf_map is not None else None,
        "prob_map": prob_map,
        "npp": npp_np,
        "rgb_in": rgb_in,
    }


def _render_trufor_heatmap(rgb_in: np.ndarray, prob_map: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb_in, cv2.COLOR_RGB2BGR)
    heat_u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    alpha = np.clip(prob_map[:, :, None] * 0.65, 0.08, 0.65).astype(np.float32)
    blended = np.clip(bgr.astype(np.float32) * (1.0 - alpha) + colored.astype(np.float32) * alpha, 0, 255).astype(np.uint8)
    return bgr_to_data_url(blended, ".jpg", 84)


def run_trufor(img_1: np.ndarray, img_2: np.ndarray) -> dict[str, Any]:
    """Run official TruFor manipulation detection on both images."""
    model, device, err = _get_model()
    if model is None:
        return {
            "module": "trufor",
            "status": "unavailable",
            "higher_manipulation_image": None,
            "findings": [err or "TruFor weights or PyTorch unavailable."],
            "evidence_score": 0.0,
            "metrics": {},
            "_npp": {},
        }

    try:
        r1 = _infer_single(img_1)
        r2 = _infer_single(img_2)
    except Exception as exc:
        return {
            "module": "trufor",
            "status": "error",
            "higher_manipulation_image": None,
            "findings": [f"TruFor inference error: {exc}"],
            "evidence_score": 0.0,
            "metrics": {},
            "_npp": {},
        }

    s1 = r1["integrity_anomaly_score"]
    s2 = r2["integrity_anomaly_score"]
    findings: list[str] = []
    higher_manip = None
    score = 0.0

    # Compare TruFor integrity anomaly scores + tampered area
    diff_score = s1 - s2
    if diff_score >= 0.14 and s1 >= 0.40:
        higher_manip = "image_1"
        score = round(float(np.clip(diff_score * 1.4, 0.45, 0.92)), 3)
        findings.append(
            f"TruFor flags stronger manipulation likelihood in Image 1 (anomaly score {s1:.3f}, {r1['tampered_area_pct']}% area) vs Image 2 ({s2:.3f}, {r2['tampered_area_pct']}%)."
        )
    elif -diff_score >= 0.14 and s2 >= 0.40:
        higher_manip = "image_2"
        score = round(float(np.clip(-diff_score * 1.4, 0.45, 0.92)), 3)
        findings.append(
            f"TruFor flags stronger manipulation likelihood in Image 2 (anomaly score {s2:.3f}, {r2['tampered_area_pct']}% area) vs Image 1 ({s1:.3f}, {r1['tampered_area_pct']}%)."
        )
    elif s1 >= 0.55 and s2 >= 0.55:
        findings.append(
            f"TruFor detects elevated manipulation cues in both images (Image 1={s1:.3f}, Image 2={s2:.3f})."
        )
    else:
        findings.append(
            f"TruFor shows low manipulation anomaly across both images (Image 1={s1:.3f}, Image 2={s2:.3f})."
        )

    return {
        "module": "trufor",
        "status": "success",
        "device": str(device),
        "higher_manipulation_image": higher_manip,
        "findings": findings,
        "evidence_score": score,
        "metrics": {
            "image_1": {
                "integrity_anomaly_score": s1,
                "tampered_area_pct": r1["tampered_area_pct"],
                "mean_map_prob": r1["mean_map_prob"],
                "max_map_prob": r1["max_map_prob"],
                "mean_reliability": r1["mean_reliability"],
            },
            "image_2": {
                "integrity_anomaly_score": s2,
                "tampered_area_pct": r2["tampered_area_pct"],
                "mean_map_prob": r2["mean_map_prob"],
                "max_map_prob": r2["max_map_prob"],
                "mean_reliability": r2["mean_reliability"],
            },
        },
        "visuals": {
            "image_1_heatmap_url": _render_trufor_heatmap(r1["rgb_in"], r1["prob_map"]),
            "image_2_heatmap_url": _render_trufor_heatmap(r2["rgb_in"], r2["prob_map"]),
        },
        "_npp": {"npp_1": r1["npp"], "npp_2": r2["npp"]},
    }
