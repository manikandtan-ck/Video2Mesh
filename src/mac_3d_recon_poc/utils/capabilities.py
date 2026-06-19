"""Runtime capability reporting for the Mac MVP."""

from __future__ import annotations

import importlib.util
import platform
import sys
from typing import Any


def collect_capabilities() -> dict[str, Any]:
    torch_info = _torch_info()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "dependencies": {
            "open3d": _module_available("open3d"),
            "opencv": _module_available("cv2"),
            "plotly": _module_available("plotly"),
            "streamlit": _module_available("streamlit"),
            "torch": torch_info,
        },
        "models": {
            "placeholder_reconstruction": {
                "available": True,
                "notes": "Deterministic local fallback for end-to-end MVP runs.",
            },
            "nvidia_dvlt_dejaview": {
                "available": False,
                "notes": "Adapter boundary only. Run experiments/dvlt_feasibility.py; CUDA-centric path is unproven on Mac.",
            },
            "open3d_poisson_ball_pivoting": {
                "available": _module_available("open3d"),
                "notes": "Local classical meshing fallback used by the MVP.",
            },
            "meta_meshflow": {
                "available": False,
                "notes": "Adapter boundary only. Run experiments/meshflow_feasibility.py; CUDA-centric path is unproven on Mac.",
            },
        },
    }


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _torch_info() -> dict[str, Any]:
    if not _module_available("torch"):
        return {"available": False}
    try:
        import torch  # type: ignore

        mps_available = bool(torch.backends.mps.is_available()) if hasattr(torch.backends, "mps") else False
        return {
            "available": True,
            "version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "mps_available": mps_available,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}
