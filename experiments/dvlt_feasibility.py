"""Isolated DVLT/DejaView feasibility probe.

Do not import this module from the runtime pipeline. It records local platform
and torch device facts that determine whether a future NVIDIA DVLT/DejaView
experiment can move beyond the placeholder adapter.
"""

from __future__ import annotations

from pathlib import Path
import platform
import sys


def main() -> None:
    report = Path("experiments/dvlt/report.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# DVLT/DejaView Feasibility",
        "",
        f"- Python: `{sys.version.split()[0]}`",
        f"- Platform: `{platform.platform()}`",
        f"- Machine: `{platform.machine()}`",
        "- Expected model constraint: NVIDIA DVLT/DejaView is treated as CUDA-centric until proven otherwise.",
        "",
    ]
    try:
        import torch  # type: ignore

        lines.extend(
            [
                "## Torch Probe",
                "",
                f"- torch: `{torch.__version__}`",
                f"- cuda available: `{torch.cuda.is_available()}`",
                f"- mps available: `{torch.backends.mps.is_available() if hasattr(torch.backends, 'mps') else False}`",
            ]
        )
    except Exception as exc:
        lines.extend(["## Torch Probe", "", f"- torch import failed: `{exc}`"])
    lines.extend(
        [
            "",
            "## Next Manual Steps",
            "",
            "1. Clone `nv-tlabs/dvlt` outside the runtime import graph.",
            "2. Install the research extra in an isolated environment.",
            "3. Try CPU/MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`.",
            "4. Record model import, weight loading, and point cloud output results here.",
        ]
    )
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
