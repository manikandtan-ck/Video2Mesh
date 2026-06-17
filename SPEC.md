# Mac 3D Recon POC Specification

> Global rule: MVP must run end-to-end with zero CUDA, zero DVLT, zero MeshFlow. Research models are isolated experiments only.

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Non-Goals](#2-non-goals)
3. [Target System and Assumptions](#3-target-system-and-assumptions)
4. [Recommended Architecture](#4-recommended-architecture)
5. [Repo Structure](#5-repo-structure)
6. [Core Pipeline Specification](#6-core-pipeline-specification)
7. [Data Contracts and File Formats](#7-data-contracts-and-file-formats)
8. [CLI Specification](#8-cli-specification)
9. [Simple UI Specification](#9-simple-ui-specification)
10. [Model Adapter Interfaces](#10-model-adapter-interfaces)
11. [DVLT Feasibility Plan](#11-dvlt-feasibility-plan)
12. [MeshFlow Feasibility Plan](#12-meshflow-feasibility-plan)
13. [Fallback Reconstruction and Meshing Strategy](#13-fallback-reconstruction-and-meshing-strategy)
14. [Recommended Dependencies](#14-recommended-dependencies)
15. [Configuration Schema](#15-configuration-schema)
16. [Testing Strategy](#16-testing-strategy)
17. [Logging, Profiling, Run Metadata](#17-logging-profiling-run-metadata)
18. [Agentic Development Plan](#18-agentic-development-plan)
19. [Acceptance Criteria for MVP](#19-acceptance-criteria-for-mvp)
20. [Risk Register](#20-risk-register)
21. [First 7-Day Build Plan](#21-first-7-day-build-plan)
22. [Final Recommendation](#22-final-recommendation)

## 1. Executive Summary

Build a Mac-first Python proof of concept for `video/images -> keyframes -> reconstruction -> point cloud -> cleanup -> mesh -> preview/export`.

The goal is end-to-end pipeline understanding and feasibility, not production reconstruction quality. The MVP must prove that the data contracts, filesystem outputs, CLI, logs, and preview/export flow work on macOS without relying on CUDA.

Treat DVLT and MeshFlow as candidate research models, not MVP dependencies. The MVP must succeed even if both fail to install, fail to run, or require unsupported CUDA-only paths.

## 2. Non-Goals

- ❌ Android app
- ❌ Mobile runtime
- ❌ Cloud backend
- ❌ User accounts/auth
- ❌ Production packaging/signing
- ❌ Advanced 3D editing
- ❌ Requirement that DVLT and MeshFlow both work
- ❌ Heavy UI frameworks such as Electron, Tauri, or Qt unless later justified by a concrete need
- ❌ Real-time or streaming capture

## 3. Target System and Assumptions

| Item | Value |
|------|-------|
| OS | macOS 13+; Sonoma/Sequoia recommended |
| Primary HW | Apple Silicon M1-M4 |
| Intel fallback | Supported through CPU-only paths; Open3D universal wheels cover x86_64 |
| Python | 3.11 preferred; support range 3.10-3.12 because Open3D caps at 3.12 |
| Package manager | `uv` preferred; `venv` + `pip` fallback |
| RAM | 16 GB minimum; 32 GB recommended for dense point clouds |
| Storage | About 5 GB for dependencies plus per-run outputs such as frames, PLY, OBJ, GLB |
| GPU | No CUDA on Mac. MPS may exist but is not assumed. Set `PYTORCH_ENABLE_MPS_FALLBACK=1` when torch is used in experiments |
| Device resolution | `auto` resolves to MPS only when available and op-safe, otherwise CPU. Default to CPU for determinism |

## 4. Recommended Architecture

| Option | Verdict |
|--------|---------|
| CLI-first pipeline | ✅ Primary: scriptable, testable, deterministic, ideal for agentic development |
| Streamlit | ✅ Chosen UI in Phase 7: minimal code, file widgets, logs, easy preview |
| Gradio | Alternative UI, good for ML demos |
| PySide6/Qt | ❌ Too heavy for POC |
| NiceGUI | ❌ Unnecessary |
| Electron/Tauri | ❌ Out of scope |

Decision: build a CLI-first pipeline where all execution logic lives in `pipeline/runner.py`. The UI must be a thin Streamlit shell that calls the same runner. This gives Codex deterministic, headless, unit-testable behavior before any GUI complexity is added.

## 5. Repo Structure

Use a src-layout Python package:

```text
.
├── pyproject.toml
├── README.md
├── SPEC.md
├── configs/
│   └── default.yaml
├── data/
│   └── samples/
├── experiments/
│   ├── dvlt_feasibility.py
│   └── meshflow_feasibility.py
├── scripts/
│   └── run_sample.sh
├── src/
│   └── mac_3d_recon_poc/
│       ├── __init__.py
│       ├── cli.py
│       ├── config.py
│       ├── pipeline/
│       │   ├── runner.py
│       │   └── stages.py
│       ├── io/
│       │   ├── video.py
│       │   ├── images.py
│       │   └── exports.py
│       ├── preprocessing/
│       │   ├── keyframes.py
│       │   └── resize.py
│       ├── reconstruction/
│       │   ├── base.py
│       │   ├── placeholder.py
│       │   ├── colmap_fallback.py
│       │   └── dvlt_adapter.py
│       ├── pointcloud/
│       │   ├── build.py
│       │   ├── filter.py
│       │   └── simplify.py
│       ├── meshing/
│       │   ├── base.py
│       │   ├── poisson.py
│       │   ├── ball_pivoting.py
│       │   └── meshflow_adapter.py
│       ├── visualization/
│       │   └── preview.py
│       ├── ui/
│       │   └── app.py
│       └── utils/
│           ├── logging.py
│           ├── profiling.py
│           └── paths.py
└── tests/
```

Responsibilities:

| Path | Responsibility |
|------|----------------|
| `cli.py` | Typer entrypoint for `run`, `preview`, `inspect`, and later `ui` |
| `config.py` | Pydantic models, YAML loader, CLI override merge |
| `pipeline/runner.py` | Orchestrates stages, owns run directory, writes summary |
| `pipeline/stages.py` | Stage registry and sequencing metadata |
| `io/` | Video ingest, image ingest, artifact exports |
| `preprocessing/` | Keyframe selection and resize/preprocess |
| `reconstruction/` | Base interface plus placeholder, COLMAP fallback, DVLT adapter |
| `pointcloud/` | Build, filter, simplify point clouds |
| `meshing/` | Base interface plus Poisson, ball pivoting, MeshFlow adapter |
| `visualization/preview.py` | Preview rendering and screenshot export |
| `ui/app.py` | Streamlit shell around the runner |
| `utils/` | Structured logging, profiling, path helpers |
| `experiments/` | Isolation sandbox for DVLT and MeshFlow; never import from `runner.py` |

## 6. Core Pipeline Specification

```mermaid
graph TD
  A[Input validation] --> B[Frame extraction / image ingest]
  B --> C[Keyframe selection]
  C --> D[Resize / preprocess]
  D --> E[Reconstruction]
  E --> F[Point cloud build]
  F --> G[Filter / simplify]
  G --> H[Meshing]
  H --> I[Mesh cleanup]
  I --> J[Preview / export]
  J --> K[Run metadata / logging]
```

| # | Stage | Input | Output | Owner | Default impl | Fallback | Errors to handle | Test expectation |
|---|-------|-------|--------|-------|--------------|----------|------------------|------------------|
| 1 | Input validation | `--input` path | validated `InputSpec` | `config.py`, `io` | detect file vs dir, mp4 vs images | none | missing path, empty dir, unsupported extension | raises clear error |
| 2 | Frame extraction / ingest | mp4 or image dir | frames PNG | `io/video.py`, `io/images.py` | OpenCV `VideoCapture` | imageio/ffmpeg | corrupt video, 0 frames | N frames written |
| 3 | Keyframe selection | frames | keyframe set + manifest | `preprocessing/keyframes.py` | uniform sampling | Laplacian sharpness + histogram scene-change | fewer frames than requested | 8-32 frames, manifest valid |
| 4 | Resize/preprocess | keyframes | resized frames | `preprocessing/resize.py` | longest-side to `resolution` | none | non-image file | dims <= resolution |
| 5 | Reconstruction | frames + config | `ReconstructionResult` | `reconstruction/*` | `PlaceholderReconstructionModel` | `ColmapFallback`/monocular depth | model unavailable | deterministic output |
| 6 | Point cloud build | recon result | `pointcloud.ply` | `pointcloud/build.py` | assemble points to PLY | synthetic cube/sphere | empty points | valid PLY readable by Open3D |
| 7 | Filter/simplify | PLY | cleaned PLY | `pointcloud/filter.py`, `simplify.py` | voxel downsample + statistical outlier removal | passthrough | NaN/inf points | point count <= `max_points` |
| 8 | Meshing | PLY | `mesh.obj`/`mesh.glb` | `meshing/*` | `PoissonMeshingModel` | ball pivoting | non-watertight, empty mesh | mesh has >0 faces |
| 9 | Mesh cleanup | mesh | cleaned mesh | `meshing/base.py` | remove degenerate/duplicate, Trimesh process | passthrough | open mesh | valid OBJ/GLB |
| 10 | Preview/export | artifacts | preview image + exports | `visualization/preview.py`, `io/exports.py` | Open3D offscreen render PNG | export-only | headless display fail | export files exist |
| 11 | Run metadata/logging | all | `run_summary.json`, `run.jsonl` | `utils/logging.py`, `profiling.py` | structured logger | none | logger path errors | summary schema valid |

Stage 5 default is the placeholder reconstruction model so the full chain runs before any real model exists.

## 7. Data Contracts and File Formats

Artifact formats:

| Artifact | Format |
|----------|--------|
| Frames | PNG |
| Keyframe manifest | JSON |
| Config | YAML |
| Poses | JSON or NPZ |
| Depth | NPZ and optional PNG visualization |
| Point cloud | PLY |
| Mesh | OBJ and GLB |
| Logs | JSONL |
| Summary | JSON |

`keyframes.json`:

```json
{
  "run_id": "run_001",
  "source": "data/samples",
  "frames": [
    {
      "index": 0,
      "source_frame": 0,
      "timestamp_s": 0.0,
      "path": "keyframes/frame_0000.png",
      "score": 1.0
    }
  ]
}
```

`run_summary.json`:

```json
{
  "run_id": "run_001",
  "config": {},
  "device": "cpu",
  "stages": [
    {"name": "input_validation", "status": "ok", "duration_s": 0.01}
  ],
  "artifacts": {
    "pointcloud": "pointcloud.ply",
    "mesh_obj": "mesh.obj",
    "mesh_glb": "mesh.glb",
    "preview": "preview.png"
  },
  "point_count": 1000,
  "mesh_faces": 2048,
  "errors": []
}
```

`reconstruction_result`:

```json
{
  "method": "placeholder",
  "poses_path": "reconstruction/poses.json",
  "depth_dir": "reconstruction/depth",
  "points_path": "reconstruction/points.npy",
  "confidence": 1.0
}
```

Point-cloud metadata:

```json
{
  "num_points": 1000,
  "bbox": {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]},
  "voxel_size": 0.01
}
```

Mesh metadata:

```json
{
  "num_vertices": 1200,
  "num_faces": 2400,
  "watertight": false,
  "formats": ["obj", "glb"]
}
```

## 8. CLI Specification

Implement `recon-poc` as a Typer app in `cli.py`.

| Command | Required | Optional defaults |
|---------|----------|-------------------|
| `run` | `--input` | `--output` auto `outputs/run_NNN`, `--keyframes` 16, `--resolution` 512, `--mode` placeholder, `--config`, `--no-mesh`, `--overwrite` false |
| `preview` | `--input` `.ply/.obj/.glb` | `--screenshot` |
| `inspect` | `--run` run dir | `--json` |

Examples:

```bash
recon-poc run --input ./data/samples --output ./outputs/run_001
recon-poc run --input ./clip.mp4 --keyframes 24 --resolution 768
recon-poc preview --input ./outputs/run_001/pointcloud.ply --screenshot ./outputs/run_001/preview.png
recon-poc inspect --run ./outputs/run_001 --json
```

Output folder contract:

```text
outputs/run_NNN/
├── frames/
├── keyframes/
├── pointcloud.ply
├── mesh.obj
├── mesh.glb
├── preview.png
├── run_summary.json
├── run.jsonl
└── config.used.yaml
```

Error surfacing: return a non-zero exit code, print a single-line human-readable error, and write the full traceback to `run.jsonl`.

## 9. Simple UI Specification

Use Streamlit in `ui/app.py`, launched via `recon-poc ui` or `streamlit run src/mac_3d_recon_poc/ui/app.py`.

Streamlit is chosen because it provides path/file widgets, numeric controls, live text areas, image preview, and download buttons with minimal code.

The UI must import and call `pipeline.runner.run_pipeline(config)`. Do not duplicate pipeline logic.

Required widgets:

| Widget | Purpose |
|--------|---------|
| Input selector | Choose local path or uploaded file |
| Output directory | Select or enter output root |
| Mode selector | `placeholder`, `colmap`, `dvlt` |
| Keyframe count | Numeric control |
| Resolution | Numeric/select control |
| Run button | Start pipeline |
| Scrolling log panel | Stream `run.jsonl` |
| Preview area | Show `preview.png`; optional `stpyvista` for interactive 3D later |
| Export/download buttons | Download PLY/OBJ/GLB |
| Debug/timing panel | Read `run_summary.json` |

Gradio remains an alternative if the UI becomes model-demo-focused.

## 10. Model Adapter Interfaces

Define reconstruction models in `reconstruction/base.py`:

```python
class ReconstructionModel(ABC):
    @abstractmethod
    def run(self, frames: list[Path], output_dir: Path, config: AppConfig) -> ReconstructionResult:
        ...
```

Define meshing models in `meshing/base.py`:

```python
class MeshingModel(ABC):
    @abstractmethod
    def run(self, pointcloud_path: Path, output_dir: Path, config: AppConfig) -> MeshResult:
        ...
```

Dataclasses:

| Dataclass | Fields |
|-----------|--------|
| `ReconstructionResult` | `method`, `poses_path`, `depth_dir`, `points_path`, `confidence` |
| `MeshResult` | `method`, `mesh_path`, `exports`, `num_vertices`, `num_faces`, `watertight` |

First implementations:

| Class | Behavior |
|-------|----------|
| `PlaceholderReconstructionModel` | Deterministic synthetic cloud from frame count and seed |
| `ColmapFallbackReconstructionModel` | Optional external COLMAP adapter |
| `DVLTAdapter` | Stub or experiment bridge only |
| `PoissonMeshingModel` | Open3D Poisson meshing |
| `BallPivotingMeshingModel` | Open3D ball pivoting fallback |
| `MeshFlowAdapter` | Stub or experiment bridge only |

Stubs must raise `ModelUnavailableError` with install instructions and a plain explanation of why the model likely fails on Mac. Do not silently crash the runner.

Provide factories:

```python
get_reconstruction_model(mode: str) -> ReconstructionModel
get_meshing_model(mode: str) -> MeshingModel
```

## 11. DVLT Feasibility Plan

DVLT facts to preserve: repository `nv-tlabs/dvlt`, PyTorch 2.5.1 + CUDA 12.4, weights on HuggingFace `nvidia/dvlt` under a non-commercial license. Input is unposed RGB images/video. Expected outputs include poses, depth, ray maps, point cloud, and confidence. It is CUDA-centric and not Mac-ready by default.

Checklist:

- [ ] Clone `nv-tlabs/dvlt` into an isolated experiment workspace.
- [ ] Confirm `torch.cuda.is_available()` is false on Mac.
- [ ] Try MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- [ ] Try CPU-only execution if code allows it.
- [ ] Obtain `nvidia/dvlt` weights only after reviewing license constraints.
- [ ] Use this project's keyframes as sample input.
- [ ] Write all device, import, op, memory, and model errors to `experiments/dvlt/report.md`.
- [ ] Keep code only in `experiments/dvlt_feasibility.py`; never import it from `pipeline/runner.py`.

| Check | Pass | Fail |
|-------|------|------|
| Install | Dependencies install in isolated env | CUDA-only dependency blocks install |
| Device | MPS/CPU path runs | CUDA-only op or `NotImplementedError` |
| Output | Loadable point cloud produced | No point cloud or unreadable artifact |
| Resource | Completes within local RAM | OOM or unusably slow CPU path |

MVP success must not depend on this plan passing.

## 12. MeshFlow Feasibility Plan

MeshFlow facts to preserve: repository `facebookresearch/meshflow`, CVPR 2026, MeshVAE plus flow diffusion transformer, PyTorch/CUDA, generative mesh model. Its output may not be a faithful surface reconstruction of an input cloud.

Checklist:

- [ ] Clone `facebookresearch/meshflow` into an isolated experiment workspace.
- [ ] Confirm CUDA is unavailable on Mac.
- [ ] Try MPS with `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- [ ] Try CPU-only execution on a very small point cloud.
- [ ] Use the placeholder PLY as minimal input where applicable.
- [ ] Write install/device/runtime/output findings to `experiments/meshflow/report.md`.
- [ ] Keep code only in `experiments/meshflow_feasibility.py`; never import it from `pipeline/runner.py`.

| Check | Pass | Fail |
|-------|------|------|
| Install | Dependencies install in isolated env | CUDA kernel or dependency conflict |
| Runtime | Minimal sample produces mesh | Diffusion runtime is too slow or unsupported |
| Output | Mesh is loadable as OBJ/GLB | Empty, corrupt, or unrelated mesh |
| Fit | Useful as optional experiment | Not faithful enough for fallback meshing |

MVP success must not depend on this plan passing.

## 13. Fallback Reconstruction and Meshing Strategy

Guaranteed working path:

1. Extract frames with OpenCV.
2. Select keyframes with uniform sampling.
3. Resize keyframes to the configured resolution.
4. Use placeholder synthetic reconstruction by default.
5. Build a PLY point cloud.
6. Apply Open3D voxel downsample and statistical outlier removal.
7. Run Open3D Poisson meshing by default; try ball pivoting as fallback.
8. Export with Trimesh/Open3D to OBJ and GLB.

Hard guarantee: the pipeline always yields at least a PLY, synthetic if needed, so end-to-end runs without any research model or GPU.

## 14. Recommended Dependencies

Minimal MVP:

| Package | Purpose | Required | Risk | Mac note |
|---------|---------|----------|------|----------|
| `typer` | CLI | yes | low | Works well on Mac |
| `pydantic` | Config schema | yes | low | Use v2 |
| `pyyaml` | YAML config | yes | low | Standard dependency |
| `numpy` | Arrays | yes | low | Pin `<2` if Open3D below 0.19 |
| `opencv-python` | Frame extraction | yes | low | Prefer headless only if GUI issues appear |
| `open3d` | Point cloud, meshing, render | yes | medium | Apple Silicon wheels; v0.19 supports NumPy 2 |
| `trimesh` | Mesh cleanup/export | yes | low | Good OBJ/GLB support |
| `pillow` | Image IO | yes | low | Stable |
| `psutil` | Memory profiling | optional | low | Useful for run summaries |
| `streamlit` | UI | optional | low | Put in `[ui]` extra |
| `pytest` | Tests | dev | low | Put in `[dev]` extra |

Optional research:

| Package/tool | Purpose | Required | Risk | Mac note |
|--------------|---------|----------|------|----------|
| `torch==2.5.1` | DVLT/MeshFlow | optional | high | MPS gaps; CUDA unavailable |
| `accelerate` | DVLT support | optional | medium | Research extra only |
| `hydra-core` | DVLT config | optional | medium | Research extra only |
| `huggingface_hub` | DVLT weights | optional | low | Respect model license |
| COLMAP | Classical reconstruction | optional external | medium | External binary, CPU path possible |
| Depth-Anything or similar | Monocular depth fallback | optional | medium | MPS/CPU performance risk |

All research dependencies belong in `[research]`; MVP installs must stay clean.

## 15. Configuration Schema

Canonical `configs/default.yaml`:

```yaml
input:
  path: null
output:
  root: outputs
  overwrite: false
preprocessing:
  keyframes: 16
  resolution: 512
  sampling: uniform
reconstruction:
  mode: placeholder
  device: cpu
  seed: 42
pointcloud:
  max_points: 200000
  voxel_size: 0.01
  remove_outliers: true
meshing:
  enabled: true
  mode: poisson
  depth: 8
  export_formats:
    - obj
    - glb
ui:
  enabled: false
debug:
  verbose: false
  keep_intermediate: true
```

Pydantic models in `config.py`:

| Model | Fields |
|-------|--------|
| `AppConfig` | `input`, `output`, `preprocessing`, `reconstruction`, `pointcloud`, `meshing`, `ui`, `debug` |
| `InputCfg` | `path` |
| `OutputCfg` | `root`, `overwrite` |
| `PreprocessingCfg` | `keyframes`, `resolution`, `sampling` |
| `ReconstructionCfg` | `mode`, `device`, `seed` |
| `PointCloudCfg` | `max_points`, `voxel_size`, `remove_outliers` |
| `MeshingCfg` | `enabled`, `mode`, `depth`, `export_formats` |
| `UiCfg` | `enabled` |
| `DebugCfg` | `verbose`, `keep_intermediate` |

Validation rules:

| Field | Rule |
|-------|------|
| `preprocessing.keyframes` | 1-500 |
| `preprocessing.resolution` | greater than 0; allow common set presets later |
| `reconstruction.mode` | `placeholder`, `colmap`, `dvlt` |
| `reconstruction.device` | `auto`, `cpu`, `mps` |
| `pointcloud.max_points` | greater than 0 |
| `pointcloud.voxel_size` | greater than 0 |
| `meshing.mode` | `poisson`, `ball_pivoting`, `meshflow` |

Precedence: CLI flags override config file values, which override defaults.

## 16. Testing Strategy

Use pytest.

| Test | Verifies |
|------|----------|
| `test_keyframes.py::test_uniform_count` | requesting N yields N keyframes |
| `test_keyframes.py::test_manifest_schema` | manifest JSON matches schema |
| `test_pipeline_smoke.py::test_end_to_end_placeholder` | full run on tiny sample produces PLY |
| `test_exports.py::test_ply_readable` | Open3D loads exported PLY |
| `test_exports.py::test_mesh_formats` | OBJ and GLB are written and faces >0 |
| `test_config.py::test_invalid_mode_rejected` | bad mode raises `ValidationError` |
| `test_cli.py::test_run_creates_run_dir` | CLI run produces output contract |
| `test_failure_modes.py::test_empty_input_dir` | clear error and non-zero exit |
| `test_adapters.py::test_dvlt_stub_raises` | DVLT stub raises `ModelUnavailableError` |

Bundle tiny synthetic frames under `data/samples/`. Mark research-model tests with `@pytest.mark.skipif`.

Add a test that the default run does not import `torch`, DVLT, or MeshFlow.

## 17. Logging, Profiling, Run Metadata

Implement early because this is the feasibility-judging instrument.

`utils/logging.py`:

- Write structured JSONL to `run.jsonl`.
- Echo concise console events.
- Include timestamp, level, stage, message, and arbitrary data.

`utils/profiling.py`:

- Time each stage with `time.perf_counter`.
- Record peak memory using `psutil` when available, otherwise `tracemalloc`.

Record in `run_summary.json`:

| Field | Meaning |
|-------|---------|
| `input_path` | Resolved input |
| `config` | Final config after overrides |
| `stages` | Stage names, status, duration |
| `started_at`, `ended_at` | UTC timestamps |
| `warnings`, `errors` | Run diagnostics |
| `peak_memory_mb` | Memory high-water mark |
| `artifacts` | Output file map |
| `point_count` | Final point count |
| `mesh_vertices`, `mesh_faces` | Final mesh stats |
| `device` | `cpu`, `mps`, `cuda`, or `unavailable` |

## 18. Agentic Development Plan

| Milestone | Goal | Files | Tasks | Acceptance | Tests | Pitfalls | Commit message |
|-----------|------|-------|-------|------------|-------|----------|----------------|
| M1 | Scaffold + config | `pyproject.toml`, `config.py`, `utils/` | Package, defaults, validation, logging/profiling | Config loads and validates | `test_config.py`, `test_utils.py` | Heavy deps blocking tests | `scaffold project config and utilities` |
| M2 | Ingestion + keyframes | `io/`, `preprocessing/` | Read video/images, sample frames, manifest | Frames and keyframes written | keyframe tests | corrupt media | `add ingestion and keyframe selection` |
| M3 | Placeholder recon | `reconstruction/`, `pipeline/runner.py` | Model interface, deterministic synthetic points | Runner reaches recon result | pipeline smoke | non-deterministic output | `add placeholder reconstruction runner` |
| M4 | Point cloud export | `pointcloud/`, `io/exports.py` | Build PLY, filter, simplify | PLY readable | export tests | empty/NaN points | `add point cloud export pipeline` |
| M5 | Open3D meshing | `meshing/` | Poisson, ball pivoting, cleanup | OBJ/GLB with faces | mesh tests | normals, empty mesh | `add open3d meshing fallback` |
| M6 | CLI | `cli.py` | Wire `run`, `preview`, `inspect` | Output contract created | CLI tests | poor error messages | `wire cli pipeline commands` |
| M7 | Streamlit UI | `ui/app.py` | Thin UI around runner | Local UI runs | smoke/manual | duplicated logic | `add streamlit runner ui` |
| M8 | Profiling summaries | `utils/profiling.py`, runner | Per-stage metadata | Summary schema valid | summary tests | missing failure records | `add run profiling summaries` |
| M9 | DVLT stub + experiment | `reconstruction/dvlt_adapter.py`, `experiments/dvlt_feasibility.py` | Stub and isolated script | Stub fails clearly | adapter tests | accidental torch import | `add dvlt feasibility stub` |
| M10 | MeshFlow stub + experiment | `meshing/meshflow_adapter.py`, `experiments/meshflow_feasibility.py` | Stub and isolated script | Stub fails clearly | adapter tests | CUDA dependency leak | `add meshflow feasibility stub` |
| M11 | README + sample run | `README.md`, `scripts/run_sample.sh` | Document and script canonical sample | User can run sample | script smoke | stale docs | `document sample pipeline run` |

Each milestone ends with green tests and a commit.

## 19. Acceptance Criteria for MVP

- [ ] Accepts image directory input.
- [ ] Accepts video input.
- [ ] Extracts frames to the run directory.
- [ ] Selects keyframes and writes a manifest.
- [ ] Runs placeholder reconstruction without CUDA, DVLT, MeshFlow, or torch.
- [ ] Produces a readable PLY point cloud.
- [ ] Filters or simplifies the point cloud to `max_points`.
- [ ] Produces OBJ and GLB mesh exports when meshing is enabled.
- [ ] Writes `preview.png` or gracefully degrades to export-only mode.
- [ ] Writes `run_summary.json` and `run.jsonl`.
- [ ] Provides clear CLI errors for missing/empty/unsupported inputs.
- [ ] End-to-end placeholder run completes in under 60 seconds on a tiny sample.
- [ ] `pytest` is green.
- [ ] Default path imports no `torch`, DVLT, or MeshFlow.

## 20. Risk Register

| Risk | Likelihood | Impact | Mitigation | Detection | Owner/module |
|------|------------|--------|------------|-----------|--------------|
| CUDA-only assumptions | High | High | Keep MVP CPU-only; isolate research | Import/runtime CUDA errors | `reconstruction/*`, `meshing/*` |
| MPS incompatibility | High | Medium | Default CPU; use `PYTORCH_ENABLE_MPS_FALLBACK=1` only in experiments | `NotImplementedError` in logs | experiments |
| Dependency conflicts | Medium | High | Minimal MVP deps; research extras | resolver failures | `pyproject.toml` |
| Excessive RAM | Medium | High | Keyframe limits, downsample, `max_points` | memory profile | `pointcloud/*` |
| Slow CPU inference | Medium | Medium | Placeholder first; optional model timeouts later | stage durations | runner |
| Poor reconstruction quality | High | Medium | Define MVP as feasibility; keep placeholder deterministic | visual and metric inspection | `reconstruction/*` |
| Oversized point cloud | Medium | Medium | voxel downsample, cap points | point count metadata | `pointcloud/simplify.py` |
| Meshing failure | Medium | High | Poisson default, ball pivoting fallback, export PLY always | mesh face count zero | `meshing/*` |
| UI complexity creep | Medium | Medium | Thin Streamlit wrapper only | duplicated pipeline logic | `ui/app.py` |
| Android portability risk | Medium | Low now | Keep adapters and serializable contracts | platform-specific imports | all modules |
| Open3D ARM wheel instability | Medium | High | Pin versions, test install separately, allow export-only fallback | import/install failure | `pyproject.toml`, `visualization/*` |

## 21. First 7-Day Build Plan

| Day | Objective | Tasks | Files | Tests | Expected artifact |
|-----|-----------|-------|-------|-------|-------------------|
| 1 | Scaffold + config | package, defaults, validation, utilities | `pyproject.toml`, `config.py`, `utils/` | config/util tests | importable package |
| 2 | Ingestion + keyframes | read images/video, write frames, manifest | `io/`, `preprocessing/` | keyframe tests | frames + `keyframes.json` |
| 3 | Placeholder recon + runner | deterministic synthetic result, stage runner | `reconstruction/`, `pipeline/runner.py` | pipeline smoke | reconstruction artifacts |
| 4 | Point cloud export | build/filter/simplify PLY | `pointcloud/`, `io/exports.py` | PLY readable | `pointcloud.ply` |
| 5 | Meshing | Poisson, ball pivoting, export OBJ/GLB | `meshing/` | mesh tests | `mesh.obj`, `mesh.glb` |
| 6 | CLI + metadata | wire commands, profiling, summary | `cli.py`, `utils/`, runner | CLI tests | complete run dir |
| 7 | UI + docs | Streamlit shell, README, sample script | `ui/app.py`, `README.md`, `scripts/run_sample.sh` | smoke/manual | working CLI before research work |

End-state: working CLI pipeline before any UI or research-model dependency is required.

## 22. Final Recommendation

Use a CLI-first modular pipeline with a thin Streamlit UI. Build the placeholder-to-PLY-to-Open3D-mesh path first. Delay DVLT and MeshFlow into isolated `experiments/` scripts gated behind `[research]` extras and stubs that raise `ModelUnavailableError`.

Keep the code mobile-friendly by using clean adapter interfaces, pure-function stages where practical, and serializable data contracts. This preserves a path to mobile later without making mobile a current requirement.

Infeasibility triggers: neither DVLT nor MeshFlow nor any classical/monocular fallback yields usable geometry on Mac, and the placeholder path cannot validate the chain. The placeholder design makes total infeasibility unlikely because it proves the pipeline mechanics independent of research model success.
