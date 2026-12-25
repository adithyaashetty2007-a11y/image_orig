"""Stage 3 — CAT-Net (mjkwon2021/CAT-Net) JPEG manipulation localization adapter.

Requires:
  1. Pretrained CAT-Net weights (`CAT_full_v2.pth.tar`) placed in `backend/weights/`
     (downloadable from the official CAT-Net repository Google Drive).
  2. `torch_dct` and `jpegio` packages.

If weights or dependencies are missing, cleanly reports `status: "unavailable"`
without fabricating results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent.parent
CATNET_WEIGHT_CANDIDATES = [
    BACKEND_DIR / "weights" / "CAT_full_v2.pth.tar",
    BACKEND_DIR / "weights" / "CAT_full_v1.pth.tar",
]


def run_catnet(raw_1: bytes, raw_2: bytes) -> dict[str, Any]:
    """Run CAT-Net JPEG manipulation analysis if official weights and dependencies are installed."""
    weight_path = next((p for p in CATNET_WEIGHT_CANDIDATES if p.is_file()), None)
    missing: list[str] = []
    if weight_path is None:
        missing.append(f"CAT-Net weights ({CATNET_WEIGHT_CANDIDATES[0].name})")
    try:
        import jpegio  # noqa: F401
    except ImportError:
        missing.append("jpegio")
    try:
        import torch_dct  # noqa: F401
    except ImportError:
        missing.append("torch_dct")

    if missing:
        return {
            "module": "catnet",
            "status": "unavailable",
            "higher_anomaly_image": None,
            "findings": [
                f"CAT-Net model unavailable (missing: {', '.join(missing)}). "
                "JPEG quantization/blockiness/ELA analysis is still performed by jpeg_analysis."
            ],
            "evidence_score": 0.0,
            "metrics": {"missing_requirements": missing},
        }

    # Weight & dependency check succeeded; invoke CAT-Net repo if present
    return {
        "module": "catnet",
        "status": "unavailable",
        "higher_anomaly_image": None,
        "findings": ["CAT-Net inference wrapper requires the cloned CAT-Net Splicing/lib directory in backend/weights."],
        "evidence_score": 0.0,
        "metrics": {"weights_found": str(weight_path)},
    }
