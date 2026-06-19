# Mac 3D Recon POC

Mac-first Python proof of concept for `video/images -> keyframes -> reconstruction -> point cloud -> cleanup -> mesh -> preview/export`.

The canonical implementation-ready specification is [SPEC.md](SPEC.md). Phase 2 core pipeline implementation spec: see [SPEC_PHASE2.md](SPEC_PHASE2.md).

## Quickstart

```bash
./scripts/setup_python_env.sh
./scripts/run_sample.sh
.venv/bin/recon-poc doctor
./scripts/run_app.sh
```

Phase 2 includes the runnable placeholder pipeline: image/video ingest, keyframes, deterministic placeholder reconstruction, PLY export, optional OBJ/GLB meshing, preview fallback, logs, and run summary.

The Streamlit UI accepts either a local path or uploaded input files. Upload one video (`mp4`, `mov`, `m4v`, `avi`) or one/more images (`png`, `jpg`, `jpeg`), then run the same pipeline used by the CLI.

The UI extra adds Streamlit and Plotly:

```bash
uv pip install -e ".[ui]"
recon-poc ui
```

Useful CLI controls:

```bash
recon-poc run \
  --input ./data/samples \
  --output ./outputs/cleaned_run \
  --max-points 50000 \
  --voxel-size 0.02 \
  --keep-largest-cluster \
  --cluster-eps 0.08 \
  --min-cluster-points 20 \
  --meshing-mode poisson \
  --overwrite
```

`--mode dvlt` and `--meshing-mode meshflow` are wired as explicit research-model boundaries. On Mac, they currently record warnings and fall back to the local placeholder/Open3D path until the isolated experiments prove those models can run locally.

Clean an existing point cloud after inspecting it:

```bash
.venv/bin/recon-poc clean-pointcloud \
  --input ./outputs/run_001/pointcloud.ply \
  --output ./outputs/run_001/pointcloud.cleaned.ply \
  --keep-largest-cluster \
  --metadata ./outputs/run_001/pointcloud.cleaned.json
```

Mesh a cleaned point cloud without rerunning reconstruction:

```bash
.venv/bin/recon-poc mesh-pointcloud \
  --input ./outputs/run_001/pointcloud.cleaned.ply \
  --output-dir ./outputs/run_001/cleaned_mesh \
  --mode poisson \
  --metadata ./outputs/run_001/cleaned_mesh/mesh.cleaned.json
```

Check local capabilities at any time:

```bash
.venv/bin/recon-poc doctor --json
```

Verify the current MVP contract, including DVLT/MeshFlow fallback warnings:

```bash
./scripts/verify_mvp.sh
```

Verify the strict Phase 2 placeholder path with no research-model fallback:

```bash
./scripts/verify_phase2.sh
```

Verify that the Streamlit UI boots headlessly:

```bash
./scripts/verify_ui.sh
```
