# Mac 3D Recon POC

Mac-first Python proof of concept for `video/images -> keyframes -> reconstruction -> point cloud -> cleanup -> mesh -> preview/export`.

The canonical implementation-ready specification is [SPEC.md](SPEC.md). Phase 2 core pipeline implementation spec: see [SPEC_PHASE2.md](SPEC_PHASE2.md).

## Quickstart

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
python scripts/make_sample.py
recon-poc run --input ./data/samples --output ./outputs/run_001
```

Phase 2 includes the runnable placeholder pipeline: image/video ingest, keyframes, deterministic placeholder reconstruction, PLY export, optional OBJ/GLB meshing, preview fallback, logs, and run summary.
