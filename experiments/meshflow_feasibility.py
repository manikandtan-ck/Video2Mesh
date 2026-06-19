"""Isolated MeshFlow feasibility probe.

Do not import this module from the runtime pipeline. It records local platform
and torch device facts for future Meta MeshFlow experiments.
"""

from __future__ import annotations

from pathlib import Path
import platform
import sys


def main() -> None:
    report = Path("experiments/meshflow/report.md")
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# MeshFlow Feasibility",
        "",
        f"- Python: `{sys.version.split()[0]}`",
        f"- Platform: `{platform.platform()}`",
        f"- Machine: `{platform.machine()}`",
        "- Expected model constraint: MeshFlow is treated as PyTorch/CUDA research code until proven otherwise.",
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
            "1. Clone `facebookresearch/meshflow` outside the runtime import graph.",
            "2. Install the research extra in an isolated environment.",
            "3. Feed a tiny placeholder `pointcloud.ply` as prior input if the repo supports it.",
            "4. Record model import, runtime, and mesh output results here.",
        ]
    )
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {report}")


if __name__ == "__main__":
    main()
