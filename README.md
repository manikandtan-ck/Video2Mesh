# Mac 3D Recon POC

Mac-first Python proof of concept for `video/images -> keyframes -> reconstruction -> point cloud -> cleanup -> mesh -> preview/export`.

The canonical implementation-ready specification is [SPEC.md](SPEC.md). The first implemented phase provides the project scaffold, configuration schema, and run metadata utilities.

## Quickstart

```bash
uv venv --python 3.11
uv pip install -e ".[dev]"
recon-poc run --input ./data/samples --output ./outputs/run_001
```

The CLI command is a stub until the pipeline milestones are implemented.
