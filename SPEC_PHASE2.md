# Phase 2 Core Placeholder Pipeline Specification

> Phase 2 builds the working placeholder pipeline. Reuse Milestone-1 symbols. Zero CUDA, zero DVLT, zero MeshFlow, zero torch on the default path. No UI in this phase.

## Table of Contents

1. [Phase Scope and Baseline](#1-phase-scope-and-baseline)
2. [New Errors Module](#2-new-errors-module)
3. [Shared Data Types](#3-shared-data-types)
4. [Module Build Specs](#4-module-build-specs)
5. [Pipeline Orchestration](#5-pipeline-orchestration)
6. [CLI Wire-Up](#6-cli-wire-up)
7. [Sample Data](#7-sample-data)
8. [Test Plan](#8-test-plan)
9. [Build Order, Commits, Acceptance](#9-build-order-commits-acceptance)
10. [Pitfalls](#10-pitfalls)

## 1. Phase Scope and Baseline

Milestone 1 is already complete:

- `src/mac_3d_recon_poc/config.py` defines `AppConfig`, nested config models, and `load_config(path, overrides)`.
- `src/mac_3d_recon_poc/utils/logging.py` defines `JsonlLogger`.
- `src/mac_3d_recon_poc/utils/profiling.py` defines `profile_stage` and `StageProfile`.
- `src/mac_3d_recon_poc/utils/paths.py` defines `ensure_dir` and `next_run_dir`.
- `src/mac_3d_recon_poc/cli.py` contains Typer stubs for `run`, `preview`, and `inspect`.
- Existing tests cover config and utility behavior.

Phase 2 delivers an end-to-end placeholder CLI pipeline:

- `recon-poc run` accepts image directory and video input.
- The run writes `pointcloud.ply`.
- The run writes optional `mesh.obj` and `mesh.glb` when meshing is enabled.
- The run writes `preview.png` when rendering works, or gracefully degrades to export-only mode.
- The run writes `run_summary.json`, `run.jsonl`, and `config.used.yaml`.
- The default path imports no `torch`, DVLT, MeshFlow, CUDA-only packages, or research code.

Out of scope in this phase:

- `ui/app.py`
- `reconstruction/dvlt_adapter.py`
- `meshing/meshflow_adapter.py`
- `reconstruction/colmap_fallback.py`
- `experiments/`
- README sample walkthrough beyond a Phase 2 spec pointer

Reuse, do not reinvent:

- `load_config(path, overrides)`
- `AppConfig`
- `JsonlLogger`
- `profile_stage`
- `StageProfile`
- `ensure_dir`
- `next_run_dir`

## 2. New Errors Module

Create `src/mac_3d_recon_poc/errors.py`.

Exception hierarchy:

```python
class ReconPocError(Exception):
    """Base exception for expected project failures."""


class IngestError(ReconPocError):
    """Input detection, video extraction, or image ingest failed."""


class ReconstructionError(ReconPocError):
    """Reconstruction stage failed."""


class MeshingError(ReconPocError):
    """Meshing or mesh export failed."""


class PipelineError(ReconPocError):
    """Pipeline orchestration failed after writing logs/summary."""


class ModelUnavailableError(ReconPocError):
    """Requested model is unavailable on this machine."""

    def __init__(self, model: str, install_hint: str, mac_reason: str) -> None:
        ...
```

All stage code must raise these exceptions for expected failures. The CLI maps `ReconPocError` to:

- non-zero exit
- a single-line human-readable error on stderr
- full traceback written to `run.jsonl` when a run directory exists

`ModelUnavailableError` must include an install hint and why the model likely fails on Mac, matching `SPEC.md` section 10.

## 3. Shared Data Types

Create `src/mac_3d_recon_poc/pipeline/types.py`. Keep these dataclasses serializable through plain dictionaries, strings, numbers, lists, and paths converted to strings at JSON boundaries.

```python
@dataclass(slots=True)
class FrameRef:
    index: int
    source_frame: int
    timestamp_s: float
    path: Path
    score: float = 1.0


@dataclass(slots=True)
class KeyframeRef:
    index: int
    source_frame: int
    timestamp_s: float
    path: Path
    score: float = 1.0


@dataclass(slots=True)
class ReconstructionResult:
    method: str
    poses_path: Path
    depth_dir: Path
    points_path: Path
    confidence: float


@dataclass(slots=True)
class MeshResult:
    method: str
    mesh_path: Path | None
    exports: dict[str, Path]
    num_vertices: int
    num_faces: int
    watertight: bool
```

Define a `RunSummary` structure mirroring `SPEC.md` section 7:

```python
@dataclass(slots=True)
class RunSummary:
    run_id: str
    run_dir: Path
    config: dict[str, Any]
    device: str
    stages: list[dict[str, Any]]
    artifacts: dict[str, str]
    point_count: int | None = None
    mesh_vertices: int | None = None
    mesh_faces: int | None = None
    peak_memory_mb: float | None = None
    errors: list[str] = field(default_factory=list)
```

Provide helper functions such as `to_jsonable(value)` only if needed. Avoid pulling in external serialization frameworks.

## 4. Module Build Specs

### `src/mac_3d_recon_poc/io/__init__.py`

Public API:

```python
def detect_input_kind(path: str | Path) -> Literal["video", "images"]:
    ...
```

Behavior:

- File with `.mp4`, `.mov`, `.m4v`, or `.avi` returns `"video"`.
- Directory returns `"images"`.
- Missing path, unsupported file extension, or non-file/non-directory raises `IngestError`.
- Do not import OpenCV here; keep detection lightweight.

### `src/mac_3d_recon_poc/io/video.py`

Public API:

```python
def extract_frames(video_path: str | Path, out_dir: str | Path, *, logger: JsonlLogger | None = None) -> list[FrameRef]:
    ...
```

Behavior:

- Use `cv2.VideoCapture`.
- Write PNG frames as `frames/frame_%05d.png`.
- Use FPS to compute `timestamp_s`; if FPS is missing or invalid, use `0.0` then index-based seconds with fallback FPS `30.0`.
- Return `FrameRef` values with `index`, `source_frame`, `timestamp_s`, `path`, `score`.
- Raise `IngestError` when the video cannot be opened or produces zero frames.
- Log frame count and path when logger is provided.

Determinism:

- Preserve source frame order.
- Use stable filename formatting.

Pitfall:

- OpenCV images are BGR. If converting through PIL or color metadata later, convert deliberately.

### `src/mac_3d_recon_poc/io/images.py`

Public API:

```python
def ingest_images(image_dir: str | Path, out_dir: str | Path, *, logger: JsonlLogger | None = None) -> list[FrameRef]:
    ...
```

Behavior:

- Find images with `.png`, `.jpg`, `.jpeg`, `.PNG`, `.JPG`, `.JPEG`.
- Sort paths lexicographically.
- Normalize every image into `frames/frame_%05d.png`.
- Use PIL or OpenCV to validate and write PNG.
- Raise `IngestError` for missing directory, empty directory, unreadable image, or zero valid frames.
- Return `FrameRef` values with `timestamp_s=0.0` unless EXIF/time metadata is later added.

### `src/mac_3d_recon_poc/preprocessing/keyframes.py`

Public API:

```python
def select_keyframes(
    frames: Sequence[FrameRef],
    count: int,
    out_dir: str | Path,
    *,
    sampling: str,
    logger: JsonlLogger | None = None,
) -> list[KeyframeRef]:
    ...


def write_keyframe_manifest(
    keyframes: Sequence[KeyframeRef],
    run_id: str,
    source: str | Path,
    path: str | Path,
) -> Path:
    ...
```

Behavior:

- Default and Phase 2 implementation is uniform sampling.
- If `len(frames) < count`, clamp to available frames and log a warning.
- Copy selected frames to `keyframes/frame_%04d.png`.
- Preserve source frame number and timestamp.
- Emit `keyframes.json` matching `SPEC.md` section 7.
- For `sampling` values not implemented yet, warn and use uniform sampling.

Uniform sampling rule:

- For N requested from M frames, select evenly spaced indices from `[0, M-1]`.
- Avoid duplicates.
- Preserve ascending order.

### `src/mac_3d_recon_poc/preprocessing/resize.py`

Public API:

```python
def resize_keyframes(keyframes: Sequence[KeyframeRef], resolution: int, *, logger: JsonlLogger | None = None) -> None:
    ...
```

Behavior:

- Resize in place so each keyframe image's longest side is `<= resolution`.
- Skip files already smaller.
- Use high-quality downsampling.
- Raise `IngestError` for unreadable image files.
- Preserve PNG output.

### `src/mac_3d_recon_poc/reconstruction/base.py`

Public API:

```python
class ReconstructionModel(ABC):
    @abstractmethod
    def run(self, frames: Sequence[KeyframeRef], output_dir: Path, config: AppConfig) -> ReconstructionResult:
        ...


def get_reconstruction_model(mode: str) -> ReconstructionModel:
    ...
```

Behavior:

- `placeholder` returns `PlaceholderReconstructionModel`.
- `colmap` raises `ModelUnavailableError`.
- `dvlt` raises `ModelUnavailableError`.
- Unknown modes raise `ReconstructionError`.

Do not import torch, DVLT, or COLMAP code on the default path.

### `src/mac_3d_recon_poc/reconstruction/placeholder.py`

Public API:

```python
class PlaceholderReconstructionModel(ReconstructionModel):
    def run(self, frames: Sequence[KeyframeRef], output_dir: Path, config: AppConfig) -> ReconstructionResult:
        ...
```

Behavior:

- Generate a deterministic synthetic point cloud seeded by `config.reconstruction.seed` plus the keyframe count.
- Use a stable shape such as sphere surface samples plus simple color channels.
- Write `reconstruction/points.npy`.
- Store points in a NumPy array with shape `(N, 6)`: `x, y, z, r, g, b`, with RGB in `0..1`.
- Write optional `reconstruction/poses.json` containing simple camera poses around the object.
- Create `reconstruction/depth/` even if no depth maps are generated.
- Return `ReconstructionResult(method="placeholder", ...)`.

Determinism:

- Same seed and frame count must produce identical points.
- Do not use global NumPy RNG.

### `src/mac_3d_recon_poc/pointcloud/build.py`

Public API:

```python
def build_point_cloud(result: ReconstructionResult, out_path: str | Path, *, logger: JsonlLogger | None = None) -> dict[str, Any]:
    ...
```

Behavior:

- Load `points.npy`.
- Accept `(N, 3)` points or `(N, 6)` points with colors.
- Drop or reject invalid shape with `ReconstructionError`.
- Build `open3d.geometry.PointCloud`.
- Apply `filter_point_cloud` and `simplify_point_cloud` outside this function or through explicit runner sequencing. Do not hide simplification here.
- Write `pointcloud.ply` with Open3D.
- If points are empty, generate a small synthetic fallback cloud and log a warning.
- Return point-cloud metadata: `num_points`, `bbox`, `voxel_size` when known.

### `src/mac_3d_recon_poc/pointcloud/filter.py`

Public API:

```python
def filter_point_cloud(pcd: "open3d.geometry.PointCloud", *, remove_outliers: bool = True):
    ...
```

Behavior:

- Remove NaN and infinite points.
- Preserve colors for remaining points.
- When `remove_outliers` is true and enough points exist, use Open3D statistical outlier removal.
- Return a point cloud.

### `src/mac_3d_recon_poc/pointcloud/simplify.py`

Public API:

```python
def simplify_point_cloud(pcd: "open3d.geometry.PointCloud", *, voxel_size: float, max_points: int):
    ...
```

Behavior:

- Apply `voxel_down_sample` when `voxel_size > 0`.
- If point count still exceeds `max_points`, deterministically select evenly spaced points.
- Preserve colors when capping.
- Return a point cloud with `len(points) <= max_points`.

### `src/mac_3d_recon_poc/meshing/base.py`

Public API:

```python
class MeshingModel(ABC):
    @abstractmethod
    def run(self, pointcloud_path: Path, output_dir: Path, config: AppConfig) -> MeshResult:
        ...


def get_meshing_model(mode: str) -> MeshingModel:
    ...


def clean_mesh(mesh: "open3d.geometry.TriangleMesh"):
    ...
```

Behavior:

- `poisson` returns `PoissonMeshingModel`.
- `ball_pivoting` returns `BallPivotingMeshingModel`.
- `meshflow` raises `ModelUnavailableError`.
- Unknown modes raise `MeshingError`.
- `clean_mesh` removes duplicated vertices, duplicated triangles, degenerate triangles, and non-manifold edges when available.

### `src/mac_3d_recon_poc/meshing/poisson.py`

Public API:

```python
class PoissonMeshingModel(MeshingModel):
    def run(self, pointcloud_path: Path, output_dir: Path, config: AppConfig) -> MeshResult:
        ...
```

Behavior:

- Load PLY with Open3D.
- Estimate normals.
- Run Open3D Poisson with `depth=config.meshing.depth`.
- Crop result to the point cloud bounding box.
- Clean mesh.
- Export using `io.exports.export_mesh`.
- If the mesh is empty or Open3D raises, signal fallback by raising `MeshingError`.

### `src/mac_3d_recon_poc/meshing/ball_pivoting.py`

Public API:

```python
class BallPivotingMeshingModel(MeshingModel):
    def run(self, pointcloud_path: Path, output_dir: Path, config: AppConfig) -> MeshResult:
        ...
```

Behavior:

- Load PLY with Open3D.
- Estimate normals.
- Estimate average nearest-neighbor distance.
- Use radii such as `[avg_dist * 1.5, avg_dist * 3.0]`.
- Clean mesh.
- Export using `io.exports.export_mesh`.
- Raise `MeshingError` if no faces are produced.

### `src/mac_3d_recon_poc/io/exports.py`

Public API:

```python
def export_mesh(mesh: "open3d.geometry.TriangleMesh", out_dir: str | Path, formats: Sequence[str]) -> dict[str, Path]:
    ...
```

Behavior:

- Write `mesh.obj` when `obj` is requested.
- Write `mesh.glb` when `glb` is requested.
- Use Open3D first. Use Trimesh only when conversion support is needed.
- Return a format-to-path dictionary.
- Raise `MeshingError` for unsupported formats or write failures.

### `src/mac_3d_recon_poc/visualization/preview.py`

Public API:

```python
def render_preview(artifact_path: str | Path, out_path: str | Path, *, logger: JsonlLogger | None = None) -> Path | None:
    ...
```

Behavior:

- Accept `.ply`, `.obj`, and `.glb`.
- Prefer Open3D `OffscreenRenderer` to write PNG.
- On Apple Silicon/headless rendering failure, log a warning and return `None`.
- Never fail the run only because preview rendering failed.

## 5. Pipeline Orchestration

Create `src/mac_3d_recon_poc/pipeline/stages.py`.

Public API:

```python
@dataclass(frozen=True, slots=True)
class Stage:
    name: str
    description: str


STAGE_SEQUENCE: tuple[Stage, ...] = (...)
```

Use stage names matching `SPEC.md` section 6:

1. `input_validation`
2. `frame_ingest`
3. `keyframe_selection`
4. `resize_preprocess`
5. `reconstruction`
6. `pointcloud_build`
7. `pointcloud_filter_simplify`
8. `meshing`
9. `mesh_cleanup`
10. `preview_export`
11. `run_metadata_logging`

Create `src/mac_3d_recon_poc/pipeline/runner.py`.

Public API:

```python
def run_pipeline(config: AppConfig) -> RunSummary:
    ...


def resolve_device(config: AppConfig) -> str:
    ...
```

Runner behavior:

1. Resolve run directory. Use `next_run_dir(config.output.root)` unless an explicit output directory was passed through config. Honor `output.overwrite`.
2. Create `frames/`, `keyframes/`, `reconstruction/`, and any export directories with `ensure_dir`.
3. Persist `config.used.yaml`.
4. Initialize `JsonlLogger(run_dir / "run.jsonl")`.
5. Resolve device with `resolve_device(config)`, returning `cpu`, `mps`, or `unavailable`. Do not import torch on the default path. For Phase 2, `auto` should resolve to `cpu`.
6. Run every stage inside `profile_stage(name)`.
7. Record each stage status and `StageProfile`.
8. Skip meshing when `config.meshing.enabled` is false.
9. Try Poisson meshing first. If it raises `MeshingError`, log the failure and try ball pivoting. Always keep the PLY even when meshing fails.
10. Write `run_summary.json` with stages, artifacts, point counts, mesh stats, device, timestamps, peak memory, and errors.
11. On stage exception, record the error, still write summary, then raise `PipelineError`.

Sequence:

```mermaid
sequenceDiagram
  participant CLI as recon-poc run
  participant Runner as run_pipeline
  participant Stages as pipeline stages
  participant FS as run directory
  CLI->>Runner: AppConfig
  Runner->>FS: create dirs, config.used.yaml, run.jsonl
  Runner->>Stages: ingest, keyframes, resize
  Runner->>Stages: placeholder reconstruction
  Runner->>Stages: pointcloud, meshing, preview
  Runner->>FS: run_summary.json
  Runner-->>CLI: RunSummary
```

Future UI requirement: `run_pipeline(config)` remains the single execution entrypoint. Do not duplicate runner logic in the UI later.

## 6. CLI Wire-Up

Replace stub bodies in `src/mac_3d_recon_poc/cli.py`.

### `run`

Behavior:

- Keep existing flags: `--input`, `--output`, `--keyframes`, `--resolution`, `--mode`, `--config`, `--no-mesh`, `--overwrite`.
- Build dotted overrides using current conventions.
- Call `load_config(config, overrides=overrides)`.
- Call `run_pipeline(cfg)`.
- Echo the run directory and summary path.
- Catch `ReconPocError`, echo a concise error to stderr, and raise `typer.Exit(1)`.
- Let unexpected exceptions show during development only if no run directory exists; otherwise runner should have logged traceback.

### `preview`

Behavior:

- Accept `.ply`, `.obj`, `.glb`.
- Call `render_preview(input_path, screenshot or default_preview_path)`.
- Echo the written screenshot path or a graceful export-only message.

### `inspect`

Behavior:

- Read `run_summary.json` from `--run`.
- With `--json`, print raw JSON.
- Without `--json`, print a compact table of run id, device, stages, artifacts, point count, mesh faces, and errors.

## 7. Sample Data

Add `scripts/make_sample.py`.

Behavior:

- Create `data/samples/`.
- Write 6-12 small synthetic PNG frames.
- Use deterministic visual variation such as a simple colored square/circle moving across a plain background.
- Avoid external assets.
- Keep generated files small enough for tests.

The command below must work after sample generation:

```bash
recon-poc run --input ./data/samples --output ./outputs/run_001
```

Tests may generate synthetic frames in fixtures instead of relying on committed image files, but the script must exist for manual runs.

## 8. Test Plan

Extend the pytest suite.

| Test | Verifies |
|------|----------|
| `test_keyframes.py::test_uniform_count` | requesting N yields N keyframes |
| `test_keyframes.py::test_manifest_schema` | `keyframes.json` matches `SPEC.md` section 7 |
| `test_reconstruction.py::test_placeholder_deterministic` | same seed gives identical points |
| `test_pipeline_smoke.py::test_end_to_end_placeholder` | full run writes `pointcloud.ply` and `run_summary.json` |
| `test_exports.py::test_ply_readable` | Open3D loads PLY |
| `test_exports.py::test_mesh_formats` | OBJ and GLB are written with faces > 0 |
| `test_cli.py::test_run_creates_run_dir` | CLI run produces the output contract |
| `test_failure_modes.py::test_empty_input_dir` | clear error and non-zero exit |
| `test_imports.py::test_default_path_has_no_torch` | default run imports no `torch`, DVLT, or MeshFlow |

Use fixtures to generate synthetic frames. Mark optional or environment-sensitive paths with `@pytest.mark.skipif`, especially preview rendering and Open3D meshing when unavailable.

## 9. Build Order, Commits, Acceptance

Build order:

| Step | Scope | Commit message |
|------|-------|----------------|
| M2 | Ingestion and keyframe selection | `add ingestion and keyframe selection` |
| M3 | Placeholder reconstruction and runner wiring | `add placeholder reconstruction runner` |
| M4 | Point cloud export, filter, simplify | `add point cloud export pipeline` |
| M5 | Open3D meshing fallback | `add open3d meshing fallback` |
| M6 | CLI command wiring | `wire cli pipeline commands` |
| M8 early | Run summary and profiling integration | `add run profiling summaries` |

Phase 2 acceptance:

- [ ] Ingests image directories.
- [ ] Ingests videos.
- [ ] Selects 8-32 keyframes and writes `keyframes.json`.
- [ ] Runs placeholder reconstruction with no torch, CUDA, DVLT, or MeshFlow.
- [ ] Writes readable `pointcloud.ply`.
- [ ] Caps point cloud to `pointcloud.max_points`.
- [ ] Writes `mesh.obj` and `mesh.glb` when meshing is enabled.
- [ ] Writes `preview.png` or gracefully logs export-only fallback.
- [ ] Writes `run_summary.json`.
- [ ] Writes `run.jsonl`.
- [ ] Writes `config.used.yaml`.
- [ ] Returns clear CLI errors for missing, empty, or unsupported input.
- [ ] `pytest` is green.
- [ ] End-to-end placeholder run completes in under 60 seconds on a tiny sample.

## 10. Pitfalls

- Open3D `OffscreenRenderer` can be unreliable on Apple Silicon and headless sessions. `render_preview` must return `None` and log a warning instead of failing the run.
- OpenCV reads and writes BGR. Convert deliberately when moving between OpenCV, PIL, and RGB color arrays.
- Enforce determinism with a seeded NumPy `Generator`; do not use global RNG state.
- Keep NumPy/Open3D compatibility aligned. `open3d>=0.19` supports NumPy 2; older Open3D may require `numpy<2`.
- Poisson may produce empty or non-watertight meshes. Fall back to ball pivoting.
- Always emit at least a PLY even if meshing and preview fail.
- Do not import torch, DVLT, MeshFlow, or research modules in any default Phase 2 code path.
- Avoid hiding simplification inside unrelated stages; the runner should make stage outputs and metadata explicit.
