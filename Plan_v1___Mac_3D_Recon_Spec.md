I have created the following plan after thorough exploration and analysis of the codebase. Follow the below plan verbatim. Trust the files and references. Do not re-verify what's written in the plan. Explore only when absolutely necessary. First implement all the proposed file changes and then I'll review all the changes together at the end.

## Observations

- The `Video2Mesh/` workspace is completely empty — the only deliverable here is the **specification document itself**, not the pipeline code.
- Verified facts to bake into the spec: **DVLT** (`nv-tlabs/dvlt`) needs **PyTorch 2.5.1 + CUDA 12.4**, weights on HuggingFace `nvidia/dvlt` (non-commercial license); input = unposed RGB images/video, output = poses, depth, ray maps, point cloud, confidence; CUDA-centric → not Mac-ready.
- **MeshFlow** (`facebookresearch/meshflow`, CVPR 2026) = MeshVAE + flow diffusion transformer, PyTorch/CUDA, generative mesh model.
- **Open3D** ships Apple Silicon wheels (`pip install open3d`, Py 3.8–3.12, v0.19 = NumPy 2). **PyTorch MPS** has unimplemented ops; `PYTORCH_ENABLE_MPS_FALLBACK=1` routes them to CPU (slower).

## Approach

I will author a single canonical, agent-consumable spec at `SPEC.md` (root), plus a thin `README.md` pointer. The spec is doc-only (no pipeline code is written in this task), but it embeds the verified technical facts above so Codex builds against reality. It is structured into the 22 requested sections with tables, checklists, schemas, explicit file/class names, runnable commands, pass/fail criteria, and a CLI-first → fallback-first → research-model-isolated philosophy. Every section is written imperatively for an AI coding agent.

## Deliverable Files

| File | Purpose |
|------|---------|
| `SPEC.md` | The full 22-section specification (canonical source of truth for Codex). |
| `README.md` | One-screen pointer: project name, "see `SPEC.md`", quickstart command stub. |

> Author `SPEC.md` with a top Table of Contents linking to all 22 sections. Use a global rule banner near the top: *"MVP must run end-to-end with zero CUDA, zero DVLT, zero MeshFlow. Research models are isolated experiments only."*

---

## Section-by-Section Authoring Instructions for `SPEC.md`

### 1. Executive Summary
State: Mac-first Python POC for `video/images → keyframes → reconstruction → point cloud → cleanup → mesh → preview/export`. Goal = end-to-end pipeline understanding & feasibility, **not** production quality. Declare DVLT/MeshFlow as **candidate** research models, **not** MVP dependencies; MVP must succeed even if both fail to install.

### 2. Non-Goals (checklist)
Render as a checklist: ❌ Android app, ❌ mobile runtime, ❌ cloud backend, ❌ user accounts/auth, ❌ production packaging/signing, ❌ advanced 3D editing, ❌ requirement that DVLT **and** MeshFlow both work, ❌ heavy UI frameworks (Electron/Tauri/Qt) unless justified, ❌ real-time/streaming capture.

### 3. Target System and Assumptions (table)

| Item | Value |
|------|-------|
| OS | macOS 13+ (Sonoma/Sequoia recommended) |
| Primary HW | Apple Silicon (M1–M4) |
| Intel fallback | Supported, CPU-only paths only; note Open3D universal wheel covers x86_64 |
| Python | 3.11 (range 3.10–3.12; Open3D caps at 3.12) |
| Package manager | `uv` preferred (fast), `venv`+`pip` fallback |
| RAM | 16 GB min, 32 GB recommended for dense clouds |
| Storage | ~5 GB deps + per-run outputs (frames + PLY/OBJ) |
| GPU | **No CUDA on Mac.** MPS may exist but is not assumed; set `PYTORCH_ENABLE_MPS_FALLBACK=1` when torch used |
| Device resolution | `auto` → mps if available & op-safe, else cpu; default cpu for determinism |

### 4. Recommended Architecture (comparison + decision)
Provide a short comparison table, then **decide**:

| Option | Verdict |
|--------|---------|
| CLI-first pipeline | ✅ **Primary** — scriptable, testable, deterministic, ideal for agentic dev |
| Streamlit | ✅ **Chosen UI (Phase 7)** — minimal code, file widgets, logs, easy preview |
| Gradio | Alternative UI; good for ML demos |
| PySide6/Qt | ❌ too heavy for POC |
| NiceGUI | ❌ unnecessary |
| Electron/Tauri | ❌ out of scope |

Decision rationale to write: build a **CLI-first pipeline** where all logic lives in `pipeline/runner.py`; the UI is a thin Streamlit shell calling the **same** runner. Justify that CLI-first gives Codex deterministic, headless, unit-testable surfaces before any GUI complexity.

### 5. Repo Structure
Reproduce the user's tree under `mac_3d_recon_poc/` (src-layout) and add a responsibility line per module: `cli.py` (Typer entrypoint), `config.py` (Pydantic models + YAML loader), `pipeline/runner.py` (orchestrates stages, owns run dir), `pipeline/stages.py` (stage registry/sequencing), `io/` (video/images/exports), `preprocessing/` (keyframes/resize), `reconstruction/` (base interface + placeholder/colmap_fallback/dvlt_adapter), `pointcloud/` (build/filter/simplify), `meshing/` (base + poisson/ball_pivoting/meshflow_adapter), `visualization/preview.py`, `ui/app.py`, `utils/` (logging/profiling/paths). Note `experiments/` is the **isolation sandbox** for DVLT/MeshFlow scripts (kept out of the import graph of `runner.py`).

### 6. Core Pipeline Specification (one row per stage)
Author this table; include a Mermaid diagram:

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
| 1 | Input validation | `--input` path | validated `InputSpec` | `config.py`/`io` | detect file vs dir, mp4 vs images | — | missing path, empty dir, unsupported ext | raises clear error |
| 2 | Frame extraction / ingest | mp4 or img dir | frames PNG | `io/video.py`,`io/images.py` | OpenCV `VideoCapture` | imageio/ffmpeg | corrupt video, 0 frames | N frames written |
| 3 | Keyframe selection | frames | keyframe set + manifest | `preprocessing/keyframes.py` | uniform sampling | Laplacian-variance sharpness + histogram scene-change | fewer frames than requested | 8–32 frames, manifest valid |
| 4 | Resize/preprocess | keyframes | resized frames | `preprocessing/resize.py` | longest-side to `resolution` | — | non-image file | dims ≤ resolution |
| 5 | Reconstruction | frames+config | `ReconstructionResult` | `reconstruction/*` | `PlaceholderReconstructionModel` | `ColmapFallback`/monocular-depth | model unavailable | deterministic output |
| 6 | Point cloud build | recon result | `pointcloud.ply` | `pointcloud/build.py` | assemble points→PLY | synthetic cube/sphere | empty points | valid PLY readable by Open3D |
| 7 | Filter/simplify | PLY | cleaned PLY | `pointcloud/filter.py`,`simplify.py` | voxel downsample + statistical outlier removal | passthrough | NaN/inf points | point count ≤ `max_points` |
| 8 | Meshing | PLY | `mesh.obj`/`.glb` | `meshing/*` | `PoissonMeshingModel` (Open3D) | ball pivoting | non-watertight, empty mesh | mesh has >0 faces |
| 9 | Mesh cleanup | mesh | cleaned mesh | `meshing/base.py` | remove degenerate/duplicate, Trimesh process | passthrough | open mesh | valid OBJ/GLB |
| 10 | Preview/export | artifacts | preview img + exports | `visualization/preview.py`,`io/exports.py` | Open3D offscreen render PNG | export-only (no window) | headless display fail | export files exist |
| 11 | Run metadata/logging | all | `run_summary.json`,`run.jsonl` | `utils/logging.py`,`profiling.py` | structured logger | — | — | summary schema valid |

State that **Stage 5 default = placeholder**, so the full chain runs before any real model exists.

### 7. Data Contracts and File Formats
List artifact formats (frames PNG; manifest JSON; config YAML; poses JSON/NPZ; depth NPZ/PNG; point cloud PLY; mesh OBJ+GLB; logs JSONL; summary JSON) and give **concrete example schemas** (as JSON blocks) for: `keyframes.json` (run id, source, frames[] with index/source_frame/timestamp/path/score), `run_summary.json` (run_id, config, device, stages[] with name/status/duration_s, artifacts{}, point_count, mesh_faces, errors[]), `reconstruction_result` (poses path, depth dir, points path, confidence, method), point-cloud metadata (num_points, bbox, voxel_size), mesh metadata (num_vertices, num_faces, watertight, formats[]). Keep all schemas flat and minimal.

### 8. CLI Specification
Specify `recon-poc` (Typer app in `cli.py`) with subcommands and an args table:

| Command | Required | Optional (default) |
|---------|----------|--------------------|
| `run` | `--input` | `--output`(auto `outputs/run_NNN`), `--keyframes`(16), `--resolution`(512), `--mode`(placeholder), `--config`, `--no-mesh`, `--overwrite`(false) |
| `preview` | `--input` (.ply/.obj/.glb) | `--screenshot` |
| `inspect` | `--run` (run dir) | `--json` |

Include the four example invocations from the prompt. Define output-folder contract: `outputs/run_NNN/{frames/, keyframes/, pointcloud.ply, mesh.obj, mesh.glb, preview.png, run_summary.json, run.jsonl, config.used.yaml}`. State error surfacing: non-zero exit code + single-line human error + full traceback in `run.jsonl`.

### 9. Simple UI Specification
Recommend **Streamlit** (`ui/app.py`, launched via `recon-poc ui` or `streamlit run`). Justify: least code, native file/number widgets, live log area, image preview, download buttons. UI imports and calls `pipeline.runner.run_pipeline(config)` — **no duplicated logic**. List widgets: input selector (path/upload), output dir, mode selector, keyframe count, resolution, Run button, scrolling log panel (stream `run.jsonl`), preview area (show `preview.png`; optional `stpyvista` for interactive 3D as stretch), export/download buttons, debug/timing panel from `run_summary.json`. Note Gradio as alternative.

### 10. Model Adapter Interfaces
Define ABCs in `reconstruction/base.py` and `meshing/base.py`: `ReconstructionModel.run(frames, output_dir, config) -> ReconstructionResult` and `MeshingModel.run(pointcloud_path, output_dir, config) -> MeshResult`. Specify result dataclasses (fields per §7). List first implementations: `PlaceholderReconstructionModel` (deterministic synthetic cloud from frame count/seed), `ColmapFallbackReconstructionModel` (optional external COLMAP), `DVLTAdapter` (stub), `PoissonMeshingModel` + `BallPivotingMeshingModel` (Open3D), `MeshFlowAdapter` (stub). Require stubs to raise a custom `ModelUnavailableError` with **install instructions + why it likely fails on Mac**, never crash the runner silently. Include a factory (`get_reconstruction_model(mode)` / `get_meshing_model(mode)`).

### 11. DVLT Feasibility Plan
Author as a checklist + pass/fail table. Cover: clone `nv-tlabs/dvlt`; required PyTorch **2.5.1** / CUDA **12.4**; CUDA-availability check (`torch.cuda.is_available()` → expected False on Mac); MPS attempt with `PYTORCH_ENABLE_MPS_FALLBACK=1`; CPU-only attempt; obtain `nvidia/dvlt` weights (note non-commercial license); sample input = the project's keyframes; expected outputs = poses/depth/points; **success** = produces a loadable point cloud on Mac; **failure** = CUDA-only op or OOM; log torch/device/op errors to `experiments/dvlt/report.md`. Mandate isolation: code lives only in `experiments/dvlt_feasibility.py`, never imported by `runner.py`; MVP must not depend on it.

### 12. MeshFlow Feasibility Plan
Mirror §11 for `facebookresearch/meshflow`: clone + install, CUDA check, MPS attempt, CPU attempt, minimal input (a small point cloud / the placeholder PLY), expected mesh output, expected blockers (CUDA kernels, diffusion compute cost), success/failure criteria, log to `experiments/meshflow/report.md`. Note it is a **generative** mesh model (MeshVAE + flow diffusion) — clarify its output may not be a faithful surface reconstruction of the input cloud. Isolate in `experiments/meshflow_feasibility.py`; not required for MVP.

### 13. Fallback Reconstruction and Meshing Strategy
Document the guaranteed working path: OpenCV frame extraction → uniform keyframe sampling → **placeholder/synthetic point cloud** OR optional COLMAP/monocular-depth → Open3D voxel-downsample + outlier removal → Open3D Poisson (default) / ball pivoting → Trimesh export. State the hard guarantee: pipeline **always** yields at least a PLY (synthetic if needed) so end-to-end runs without any research model or GPU.

### 14. Recommended Dependencies (two tables)
**Minimal MVP** (each row: purpose / required / risk / Mac note): `typer` (CLI, req, low), `pydantic` (config, req, low), `pyyaml` (config, req, low), `numpy` (req, low; pin <2 if Open3D<0.19), `opencv-python` (frames, req, low), `open3d` (point cloud+mesh+render, req, med — experimental ARM wheels), `trimesh` (export/convert, req, low), `pillow` (images, req, low), `psutil` (memory, optional, low), `streamlit` (UI, optional, low), `pytest` (tests, dev, low).
**Optional research**: `torch==2.5.1` (DVLT/MeshFlow, optional, **high** — MPS gaps), `accelerate`/`hydra-core` (DVLT, optional, med), `huggingface_hub` (weights, optional, low), COLMAP (external binary, optional, med), monocular depth model e.g. Depth-Anything (optional, med — MPS risk). Mark all research deps as an extras group `[research]` so MVP installs stay clean.

### 15. Configuration Schema
Reproduce the user's YAML example as the canonical `configs/default.yaml`. Then give a defaults+validation table backed by **Pydantic models** in `config.py` (`AppConfig` → `InputCfg`,`OutputCfg`,`PreprocessingCfg`,`ReconstructionCfg`,`PointCloudCfg`,`MeshingCfg`,`UiCfg`,`DebugCfg`). Validation rules: `keyframes` 1–500; `resolution` in allowed set / >0; `mode` ∈ {placeholder, colmap, dvlt}; `device` ∈ {auto, cpu, mps}; `max_points`>0; `voxel_size`>0; `meshing.mode` ∈ {poisson, ball_pivoting, meshflow}; CLI flags override file values which override defaults.

### 16. Testing Strategy
Use **pytest**. Table of tests with names + assertion:

| Test | Verifies |
|------|----------|
| `test_keyframes.py::test_uniform_count` | requesting N yields N keyframes |
| `test_keyframes.py::test_manifest_schema` | manifest JSON matches schema |
| `test_pipeline_smoke.py::test_end_to_end_placeholder` | full run on tiny sample → PLY exists |
| `test_exports.py::test_ply_readable` | Open3D loads exported PLY |
| `test_exports.py::test_mesh_formats` | OBJ+GLB written, faces>0 |
| `test_config.py::test_invalid_mode_rejected` | bad mode raises ValidationError |
| `test_cli.py::test_run_creates_run_dir` | CLI run produces output contract |
| `test_failure_modes.py::test_empty_input_dir` | clear error + non-zero exit |
| `test_adapters.py::test_dvlt_stub_raises` (skipif no torch) | stub raises `ModelUnavailableError` |

Mention bundling a tiny sample (few synthetic frames) under `data/samples/`; mark research-model tests `@pytest.mark.skipif`.

### 17. Logging, Profiling, Run Metadata
Specify `utils/logging.py` (structured JSONL → `run.jsonl` + console) and `utils/profiling.py` (`time.perf_counter` per stage; peak memory via `psutil`/`tracemalloc`). Record: input path, resolved config, stages executed + per-stage duration, start/end timestamps, warnings/errors, peak memory, output files, point count, mesh vertex/face counts, device (`cpu`/`mps`/`cuda`/`unavailable`). Instruct Codex to implement this in **Milestone 1/3-early** because it is the feasibility-judging instrument.

### 18. Agentic Development Plan (11 milestones)
For each milestone give: goal · files · tasks · acceptance · tests · pitfalls · **commit message to make after**. Map: M1 scaffold+config (`pyproject.toml`,`config.py`,`utils/`), M2 ingestion+keyframes (`io/`,`preprocessing/`), M3 placeholder reconstruction (`reconstruction/base.py`,`placeholder.py`,`runner.py`), M4 point cloud export (`pointcloud/`,`io/exports.py`), M5 Open3D meshing (`meshing/`), M6 CLI run/preview/inspect (`cli.py`), M7 Streamlit UI (`ui/app.py`), M8 profiling+summaries (`utils/profiling.py`), M9 DVLT stub+`experiments/dvlt_feasibility.py`, M10 MeshFlow stub+`experiments/meshflow_feasibility.py`, M11 README+sample run (`scripts/run_sample.sh`). Note each milestone ends with green tests + a commit.

### 19. Acceptance Criteria for MVP (checklist)
Render the user's 11 bullets verbatim as a checklist, plus: end-to-end placeholder run completes < 60 s on a tiny sample; `pytest` green; no import of `torch`/DVLT/MeshFlow on the default path (assert via a test that the default run works in an env without torch).

### 20. Risk Register (table)
Columns: Risk · Likelihood · Impact · Mitigation · Detection · Owner/module. Include all 11 named risks (CUDA-only assumptions, MPS incompatibility, dependency conflicts, excessive RAM, slow CPU inference, poor reconstruction quality, oversized point cloud, meshing failure, UI complexity creep, Android portability risk) plus Open3D ARM wheel instability. Example row — *MPS incompatibility · High · Med · keep MVP CPU-only + `PYTORCH_ENABLE_MPS_FALLBACK=1` for experiments · NotImplementedError in logs · reconstruction/*.

### 21. First 7-Day Build Plan (table)
One row per day: objective · tasks · files · tests · expected artifact. Day1 scaffold+config; Day2 ingestion+keyframes; Day3 placeholder recon + runner wired; Day4 point cloud export + filter/simplify; Day5 Open3D meshing + export OBJ/GLB; Day6 CLI run/preview/inspect + profiling/summary; Day7 Streamlit UI + README + sample run. End-state = working CLI pipeline before any UI/research work.

### 22. Final Recommendation
Conclude: use **CLI-first modular pipeline** with a thin Streamlit UI; build the **placeholder→PLY→Open3D mesh** path first; **delay** DVLT/MeshFlow into isolated `experiments/` scripts gated behind `[research]` extras and stubs raising `ModelUnavailableError`; keep code mobile-friendly via clean adapter interfaces, pure-function stages, and serializable data contracts (so logic can later port to mobile). State infeasibility triggers: if neither DVLT/MeshFlow nor any classical/monocular fallback yields usable geometry on Mac **and** placeholder cannot validate the chain — but note the placeholder design makes total infeasibility unlikely.

---

## `README.md`
Short: project title, one-line goal, link to `SPEC.md`, environment quickstart (`uv venv` / `pip install -e .`), and the canonical first command `recon-poc run --input ./data/samples --output ./outputs/run_001`.