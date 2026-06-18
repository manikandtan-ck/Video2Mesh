I have created the following plan after thorough exploration and analysis of the codebase. Follow the below plan verbatim. Trust the files and references. Do not re-verify what's written in the plan. Explore only when absolutely necessary. First implement all the proposed file changes and then I'll review all the changes together at the end.

## Observations

- **Milestone 1 is complete**: `config.py` (`AppConfig` + sub-configs, `load_config` with dotted-key overrides), `utils/logging.py` (`JsonlLogger`), `utils/profiling.py` (`profile_stage`/`StageProfile`), `utils/paths.py` (`ensure_dir`/`next_run_dir`), and `cli.py` (`run`/`preview`/`inspect` **stubs** that only validate config). Tests in `tests/test_config.py`, `tests/test_utils.py` pass.
- `SPEC.md` is the canonical master spec (22 sections). `Plan_v1___Mac_3D_Recon_Spec.md` was the authoring plan for it.
- The empty modules (`io/`, `preprocessing/`, `reconstruction/`, `pointcloud/`, `meshing/`, `visualization/`, `pipeline/`) do **not** yet exist on disk; only `utils/` is populated.
- Deliverable pattern is **doc-only**: produce a spec for Codex, not code.

## Approach

Author one new implementation-ready spec document, **`SPEC_PHASE2.md`** (repo root, beside `SPEC.md`), scoping the **next phase = the core end-to-end placeholder CLI pipeline** (SPEC milestones **M2–M6 + M8 run-summary**, excluding UI/DVLT/MeshFlow/docs which are later phases). It is written against the **real symbols already in the repo** (`load_config`, `AppConfig`, `JsonlLogger`, `profile_stage`, `next_run_dir`) so Codex builds on existing conventions. Add a pointer line in `README.md`. No code is written in this task.

```mermaid
graph TD
  A[M1 done: config + utils + CLI stubs] --> B[Phase 2 spec: SPEC_PHASE2.md]
  B --> C[io ingest + preprocessing keyframes]
  C --> D[placeholder reconstruction + runner]
  D --> E[pointcloud build/filter/simplify]
  E --> F[meshing poisson + ball_pivoting + export]
  F --> G[CLI wire-up + run_summary/profiling]
```

---

## Authoring Instructions for `SPEC_PHASE2.md`

Write the document with a top banner: *"Phase 2 builds the working placeholder pipeline. Reuse Milestone-1 symbols. Zero CUDA, zero DVLT, zero MeshFlow, zero torch on the default path. No UI in this phase."* Add a Table of Contents linking the sections below.

### Section 1 — Phase Scope & Baseline
State what is **already done** (M1: `config.py`, `utils/`, CLI stubs) and what Phase 2 **delivers**: end-to-end `recon-poc run` producing `pointcloud.ply`, optional `mesh.obj`/`mesh.glb`, `preview.png` (or graceful export-only), `run_summary.json`, `run.jsonl`, `config.used.yaml`. Explicitly mark **out of scope this phase**: `ui/app.py`, `reconstruction/dvlt_adapter.py`, `meshing/meshflow_adapter.py`, `reconstruction/colmap_fallback.py`, `experiments/`, README sample (later phases). Instruct Codex to **reuse, not reinvent** `load_config(path, overrides)`, `AppConfig`, `JsonlLogger`, `profile_stage`, `StageProfile`, `ensure_dir`, `next_run_dir`.

### Section 2 — New Errors Module
Specify creating `src/mac_3d_recon_poc/errors.py` with an exception hierarchy: base `ReconPocError`, plus `IngestError`, `ReconstructionError`, `MeshingError`, `PipelineError`, and `ModelUnavailableError` (carries an install-hint + "why it likely fails on Mac" message, per SPEC §10). State all stage code raises these; the CLI maps them to non-zero exit + single-line message + full traceback in `run.jsonl`.

### Section 3 — Shared Data Types
Define lightweight dataclasses Codex must add (suggest `pipeline/types.py` or co-located): `FrameRef(index, source_frame, timestamp_s, path, score)`, `KeyframeRef` (same shape, post-selection), `ReconstructionResult(method, poses_path, depth_dir, points_path, confidence)`, `MeshResult(method, mesh_path, exports, num_vertices, num_faces, watertight)`, and a `RunSummary` structure mirroring SPEC §7 `run_summary.json`. Keep them serializable (mobile-portability requirement).

### Section 4 — Module Build Specs (the core of the document)
Author one subsection per file with **exact path, public function/class signatures, behavior, errors, determinism notes**:

| Module | Public API to specify | Key behavior |
|--------|----------------------|--------------|
| `io/__init__.py` | `detect_input_kind(path) -> Literal["video","images"]` | file+`.mp4/.mov` → video; dir → images; else `IngestError` |
| `io/video.py` | `extract_frames(video_path, out_dir, *, logger=None) -> list[FrameRef]` | `cv2.VideoCapture`, write `frames/frame_%05d.png`, capture fps→`timestamp_s`; raise `IngestError` on unopenable/0-frame |
| `io/images.py` | `ingest_images(image_dir, out_dir, *, logger=None) -> list[FrameRef]` | sorted glob of `png/jpg/jpeg`, normalize into `frames/`; empty dir → `IngestError` |
| `preprocessing/keyframes.py` | `select_keyframes(frames, count, out_dir, *, sampling, logger=None) -> list[KeyframeRef]`, `write_keyframe_manifest(keyframes, run_id, source, path)` | uniform sampling default; copy to `keyframes/frame_%04d.png`; clamp+warn when frames < count; emit `keyframes.json` per SPEC §7 |
| `preprocessing/resize.py` | `resize_keyframes(keyframes, resolution, *, logger=None) -> None` | longest-side ≤ `resolution` (PIL/cv2); skip if already smaller |
| `reconstruction/base.py` | ABC `ReconstructionModel.run(frames, output_dir, config) -> ReconstructionResult`; `get_reconstruction_model(mode) -> ReconstructionModel` | factory returns placeholder; `colmap`/`dvlt` → `ModelUnavailableError` |
| `reconstruction/placeholder.py` | `PlaceholderReconstructionModel` | **deterministic** synthetic cloud seeded by `config.reconstruction.seed` + frame count (sphere/cube surface samples + colors); write `reconstruction/points.npy` (+ optional `poses.json`); return result |
| `pointcloud/build.py` | `build_point_cloud(result, out_path, *, logger=None) -> dict` | load `points.npy` → `o3d.geometry.PointCloud` → write `pointcloud.ply`; empty → synthetic fallback; return point-cloud metadata (SPEC §7) |
| `pointcloud/filter.py` | `filter_point_cloud(pcd, *, remove_outliers=True) -> pcd` | drop NaN/inf; statistical outlier removal |
| `pointcloud/simplify.py` | `simplify_point_cloud(pcd, *, voxel_size, max_points) -> pcd` | `voxel_down_sample`; cap to `max_points` |
| `meshing/base.py` | ABC `MeshingModel.run(...) -> MeshResult`; `get_meshing_model(mode)`; `clean_mesh(mesh)` | factory: `poisson`/`ball_pivoting` real, `meshflow` → `ModelUnavailableError`; cleanup removes degenerate/duplicate |
| `meshing/poisson.py` | `PoissonMeshingModel` | estimate normals → Open3D Poisson `depth=config.meshing.depth` → bbox crop; on empty/exception signal fallback |
| `meshing/ball_pivoting.py` | `BallPivotingMeshingModel` | radii from avg NN distance; used as fallback |
| `io/exports.py` | `export_mesh(mesh, out_dir, formats) -> dict[str,Path]` | write `mesh.obj`/`mesh.glb` via Open3D/Trimesh; honor `config.meshing.export_formats` |
| `visualization/preview.py` | `render_preview(artifact_path, out_path) -> Path \| None` | Open3D `OffscreenRenderer` → PNG; on headless failure return `None` + warn (export-only graceful degrade) |

State the **default reconstruction = placeholder** so the chain runs with no real model.

### Section 5 — Pipeline Orchestration
Specify `pipeline/stages.py` (ordered `STAGE_SEQUENCE` + a `Stage(name, fn)` registry matching SPEC §6 stages 1–11) and `pipeline/runner.py` with `run_pipeline(config: AppConfig) -> RunSummary`:
1. Resolve run dir (`next_run_dir(config.output.root)` unless `--output` given; honor `output.overwrite`); create `frames/`, `keyframes/`, `reconstruction/` via `ensure_dir`.
2. Persist `config.used.yaml`; init `JsonlLogger(run_dir/"run.jsonl")`; resolve device via `resolve_device(config)` (return `cpu`/`mps`/`unavailable`).
3. Run each stage inside `profile_stage(name)`, recording `StageProfile` + status; meshing skipped when `config.meshing.enabled` is False.
4. Write `run_summary.json` (SPEC §7 schema: stages, artifacts, `point_count`, `mesh_vertices`/`mesh_faces`, device, timestamps, `peak_memory_mb`, errors).
5. On stage exception: record error, still write summary, raise `PipelineError`.

Include a sequence diagram of `run` → `run_pipeline` → stages → summary. Stress the UI requirement that this same `run_pipeline` is the single entrypoint (no duplicate logic later).

### Section 6 — CLI Wire-Up
Specify replacing the stub bodies in `cli.py`: `run` builds the existing dotted overrides → `load_config` → `run_pipeline` → echo summary path; catch `ReconPocError` → `typer.echo(err=True)` + `raise typer.Exit(1)`. `preview` calls `render_preview`/Open3D viewer for `.ply/.obj/.glb`. `inspect` reads `run_summary.json` and prints table or raw JSON when `--json`. Keep the established `--input/--output/--keyframes/--resolution/--mode/--config/--no-mesh/--overwrite` flags.

### Section 7 — Sample Data
Instruct adding `scripts/make_sample.py` (or committing tiny synthetic PNGs) that writes a handful of small frames to `data/samples/` so `recon-poc run --input ./data/samples` and the smoke test both work without external assets.

### Section 8 — Test Plan
List exact pytest files/names (extend existing suite), each with the assertion:

| Test | Verifies |
|------|----------|
| `test_keyframes.py::test_uniform_count` | requesting N yields N keyframes |
| `test_keyframes.py::test_manifest_schema` | `keyframes.json` matches SPEC §7 |
| `test_reconstruction.py::test_placeholder_deterministic` | same seed → identical points |
| `test_pipeline_smoke.py::test_end_to_end_placeholder` | full run → `pointcloud.ply` + `run_summary.json` exist |
| `test_exports.py::test_ply_readable` | Open3D loads PLY |
| `test_exports.py::test_mesh_formats` | OBJ+GLB written, faces > 0 |
| `test_cli.py::test_run_creates_run_dir` | CLI run produces output contract |
| `test_failure_modes.py::test_empty_input_dir` | clear error + non-zero exit |
| `test_imports.py::test_default_path_has_no_torch` | default run imports no `torch`/DVLT/MeshFlow |

Note: generate synthetic frames in fixtures; mark any optional path with `@pytest.mark.skipif`.

### Section 9 — Build Order, Commits, Acceptance
Reproduce the milestone ladder for this phase with **commit message after each** (from SPEC §18): M2 `add ingestion and keyframe selection` → M3 `add placeholder reconstruction runner` → M4 `add point cloud export pipeline` → M5 `add open3d meshing fallback` → M6 `wire cli pipeline commands` → run-summary integration `add run profiling summaries`. Phase-2 **acceptance** = the SPEC §19 checklist minus UI items: ingest video+images, 8–32 keyframes + manifest, placeholder recon with no torch, readable PLY capped at `max_points`, OBJ+GLB when meshing enabled, preview or export-only, summary+logs written, clear CLI errors, `pytest` green, end-to-end < 60 s on tiny sample.

### Section 10 — Pitfalls (Mac-specific)
Call out: Open3D `OffscreenRenderer` is unreliable on Apple Silicon → mandatory `None`/export-only fallback; OpenCV writes **BGR** (convert before saving color PNGs); enforce determinism via seeded `numpy` RNG; keep `numpy<2`/`open3d>=0.19` compatible (already pinned); Poisson may yield empty/non-watertight meshes → fall back to ball pivoting; always emit at least a PLY even if meshing fails.

---

## `README.md` Update
Add a one-line pointer under the existing SPEC link: *"Phase 2 (core pipeline) implementation spec: see `SPEC_PHASE2.md`."*