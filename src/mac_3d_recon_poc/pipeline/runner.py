"""Pipeline runner for the Phase 2 placeholder workflow."""

from __future__ import annotations

import json
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from mac_3d_recon_poc.config import AppConfig
from mac_3d_recon_poc.errors import MeshingError, ModelUnavailableError, PipelineError, ReconPocError
from mac_3d_recon_poc.io import detect_input_kind
from mac_3d_recon_poc.io.images import ingest_images
from mac_3d_recon_poc.io.video import extract_frames
from mac_3d_recon_poc.meshing.ball_pivoting import BallPivotingMeshingModel
from mac_3d_recon_poc.meshing.base import get_meshing_model
from mac_3d_recon_poc.pipeline.stages import STAGE_SEQUENCE
from mac_3d_recon_poc.pipeline.types import RunSummary, to_jsonable
from mac_3d_recon_poc.pointcloud.build import point_cloud_metadata, write_point_cloud
from mac_3d_recon_poc.pointcloud.filter import filter_point_cloud, keep_largest_cluster
from mac_3d_recon_poc.pointcloud.simplify import simplify_point_cloud
from mac_3d_recon_poc.preprocessing.keyframes import select_keyframes, write_keyframe_manifest
from mac_3d_recon_poc.preprocessing.resize import resize_keyframes
from mac_3d_recon_poc.reconstruction.base import get_reconstruction_model
from mac_3d_recon_poc.utils.logging import JsonlLogger
from mac_3d_recon_poc.utils.paths import ensure_dir, next_run_dir
from mac_3d_recon_poc.utils.profiling import profile_stage
from mac_3d_recon_poc.visualization.preview import render_preview

STAGE_ORDER = {stage.name: index for index, stage in enumerate(STAGE_SEQUENCE)}


def run_pipeline(config: AppConfig) -> RunSummary:
    run_dir = _resolve_run_dir(config)
    frames_dir = ensure_dir(run_dir / "frames")
    keyframes_dir = ensure_dir(run_dir / "keyframes")
    reconstruction_dir = ensure_dir(run_dir / "reconstruction")
    logger = JsonlLogger(run_dir / "run.jsonl")
    started_at = datetime.now(timezone.utc).isoformat()
    summary = RunSummary(
        run_id=run_dir.name,
        run_dir=run_dir,
        config=config.model_dump(mode="json"),
        device=resolve_device(config),
        stages=[],
        artifacts={},
    )
    peak_memory = 0.0

    def record_stage(name: str, fn: Callable[[], Any]) -> Any:
        nonlocal peak_memory
        _require_stage(name)
        logger.info("stage started", stage=name)
        error: Exception | None = None
        error_traceback = None
        with profile_stage(name) as profile:
            try:
                result = fn()
            except Exception as exc:
                error = exc
                error_traceback = exc.__traceback__
                result = None
        peak_memory = max(peak_memory, profile.peak_memory_mb or 0.0)
        if error is not None:
            summary.stages.append(
                {
                    "name": name,
                    "status": "error",
                    "duration_s": profile.duration_s,
                    "peak_memory_mb": profile.peak_memory_mb,
                    "error": str(error),
                }
            )
            raise error.with_traceback(error_traceback)
        summary.stages.append(_stage_status(name, "ok", profile.duration_s, profile.peak_memory_mb))
        logger.info("stage completed", stage=name, duration_s=profile.duration_s)
        return result

    def skip_stage(name: str, reason: str) -> None:
        _require_stage(name)
        logger.info(reason, stage=name)
        summary.stages.append(
            {
                "name": name,
                "status": "skipped",
                "duration_s": 0.0,
                "peak_memory_mb": None,
                "reason": reason,
            }
        )

    def write_summary() -> None:
        summary.peak_memory_mb = peak_memory or summary.peak_memory_mb
        summary.stages = _ordered_stages(summary.stages)
        payload = summary.to_dict()
        payload["started_at"] = started_at
        payload["ended_at"] = datetime.now(timezone.utc).isoformat()
        (run_dir / "run_summary.json").write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    try:
        _write_used_config(config, run_dir / "config.used.yaml")
        summary.artifacts["config"] = str(run_dir / "config.used.yaml")

        input_kind = record_stage("input_validation", lambda: detect_input_kind(_require_input(config)))

        frames = record_stage(
            "frame_ingest",
            lambda: extract_frames(config.input.path, frames_dir, logger=logger)
            if input_kind == "video"
            else ingest_images(config.input.path, frames_dir, logger=logger),
        )

        keyframes = record_stage(
            "keyframe_selection",
            lambda: select_keyframes(
                frames,
                config.preprocessing.keyframes,
                keyframes_dir,
                sampling=config.preprocessing.sampling,
                logger=logger,
            ),
        )
        manifest_path = write_keyframe_manifest(
            keyframes,
            summary.run_id,
            config.input.path or "",
            keyframes_dir / "keyframes.json",
        )
        summary.artifacts["keyframes"] = str(manifest_path)

        record_stage(
            "resize_preprocess",
            lambda: resize_keyframes(keyframes, config.preprocessing.resolution, logger=logger),
        )

        reconstruction_result = record_stage(
            "reconstruction",
            lambda: _run_reconstruction_with_fallback(
                keyframes,
                reconstruction_dir,
                config,
                logger,
                summary.warnings,
            ),
        )
        summary.artifacts["reconstruction_points"] = str(reconstruction_result.points_path)
        summary.artifacts["poses"] = str(reconstruction_result.poses_path)

        pointcloud_path = run_dir / "pointcloud.ply"
        record_stage(
            "pointcloud_build",
            lambda: _build_raw_point_cloud(reconstruction_result, pointcloud_path, logger),
        )
        pcd, point_metadata = record_stage(
            "pointcloud_filter_simplify",
            lambda: _filter_simplify_pointcloud(pointcloud_path, config, logger),
        )
        write_point_cloud(pcd, pointcloud_path, logger=logger)
        point_metadata = point_cloud_metadata(pcd, voxel_size=config.pointcloud.voxel_size)
        summary.point_count = point_metadata["num_points"]
        summary.artifacts["pointcloud"] = str(pointcloud_path)

        mesh_result = None
        if config.meshing.enabled:
            try:
                mesh_result = record_stage(
                    "meshing",
                    lambda: _run_meshing_with_fallback(pointcloud_path, run_dir, config, logger, summary.warnings),
                )
                summary.mesh_vertices = mesh_result.num_vertices
                summary.mesh_faces = mesh_result.num_faces
                for fmt, path in mesh_result.exports.items():
                    summary.artifacts[f"mesh_{fmt}"] = str(path)
            except MeshingError as exc:
                logger.warning("meshing failed; keeping point cloud output", stage="meshing", error=str(exc))
                summary.errors.append(str(exc))
        else:
            skip_stage("meshing", "meshing disabled")

        if mesh_result and mesh_result.mesh_path:
            record_stage("mesh_cleanup", lambda: None)
        else:
            skip_stage("mesh_cleanup", "mesh cleanup skipped because no mesh artifact exists")

        preview_source = mesh_result.mesh_path if mesh_result and mesh_result.mesh_path else pointcloud_path
        preview_path = record_stage(
            "preview_export",
            lambda: render_preview(preview_source, run_dir / "preview.png", logger=logger),
        )
        if preview_path:
            summary.artifacts["preview"] = str(preview_path)

        record_stage("run_metadata_logging", lambda: None)
        write_summary()
        logger.info("pipeline completed", stage="run_metadata_logging", summary=str(run_dir / "run_summary.json"))
        return summary
    except Exception as exc:
        message = str(exc)
        summary.errors.append(message)
        logger.error(
            "pipeline failed",
            stage="run_metadata_logging",
            error=message,
            traceback=traceback.format_exc(),
        )
        write_summary()
        if isinstance(exc, PipelineError):
            raise
        raise PipelineError(message) from exc


def resolve_device(config: AppConfig) -> str:
    if config.reconstruction.device == "cpu":
        return "cpu"
    if config.reconstruction.device == "mps":
        return "mps"
    return "cpu"


def _resolve_run_dir(config: AppConfig) -> Path:
    if config.output.explicit:
        run_dir = Path(config.output.root)
        if run_dir.exists() and any(run_dir.iterdir()):
            if not config.output.overwrite:
                raise PipelineError(f"output directory already exists and is not empty: {run_dir}")
            shutil.rmtree(run_dir)
        return ensure_dir(run_dir)
    return ensure_dir(next_run_dir(config.output.root))


def _require_input(config: AppConfig) -> Path:
    if config.input.path is None:
        raise PipelineError("input.path is required")
    return config.input.path


def _write_used_config(config: AppConfig, path: Path) -> None:
    path.write_text(yaml.safe_dump(to_jsonable(config.model_dump(mode="json")), sort_keys=True), encoding="utf-8")


def _build_raw_point_cloud(reconstruction_result, pointcloud_path: Path, logger: JsonlLogger) -> dict[str, Any]:
    from mac_3d_recon_poc.pointcloud.build import build_point_cloud

    return build_point_cloud(reconstruction_result, pointcloud_path, logger=logger)


def _run_reconstruction_with_fallback(
    keyframes,
    reconstruction_dir: Path,
    config: AppConfig,
    logger: JsonlLogger,
    warnings: list[str],
):
    try:
        return get_reconstruction_model(config.reconstruction.mode).run(
            keyframes,
            reconstruction_dir,
            config,
        )
    except ModelUnavailableError as exc:
        if config.reconstruction.mode != "placeholder":
            message = f"{exc}; falling back to placeholder reconstruction"
            warnings.append(message)
            logger.warning(
                "research reconstruction unavailable; falling back to placeholder",
                stage="reconstruction",
                requested_mode=config.reconstruction.mode,
                error=str(exc),
            )
            return get_reconstruction_model("placeholder").run(keyframes, reconstruction_dir, config)
        raise


def _filter_simplify_pointcloud(pointcloud_path: Path, config: AppConfig, logger: JsonlLogger):
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(pointcloud_path))
    pcd = filter_point_cloud(pcd, remove_outliers=config.pointcloud.remove_outliers)
    if config.pointcloud.keep_largest_cluster:
        pcd = keep_largest_cluster(
            pcd,
            eps=config.pointcloud.cluster_eps,
            min_points=config.pointcloud.min_cluster_points,
        )
    pcd = simplify_point_cloud(
        pcd,
        voxel_size=config.pointcloud.voxel_size,
        max_points=config.pointcloud.max_points,
    )
    metadata = point_cloud_metadata(pcd, voxel_size=config.pointcloud.voxel_size)
    logger.info("filtered and simplified point cloud", stage="pointcloud_filter_simplify", **metadata)
    return pcd, metadata


def _run_meshing_with_fallback(
    pointcloud_path: Path,
    run_dir: Path,
    config: AppConfig,
    logger: JsonlLogger,
    warnings: list[str],
):
    try:
        return get_meshing_model(config.meshing.mode).run(pointcloud_path, run_dir, config)
    except ModelUnavailableError as exc:
        if config.meshing.mode == "meshflow":
            message = f"{exc}; falling back to Open3D poisson meshing"
            warnings.append(message)
            logger.warning(
                "research meshing unavailable; falling back to Open3D poisson",
                stage="meshing",
                requested_mode=config.meshing.mode,
                error=str(exc),
            )
            try:
                return get_meshing_model("poisson").run(pointcloud_path, run_dir, config)
            except MeshingError:
                logger.warning("poisson fallback failed; trying ball pivoting", stage="meshing")
                return BallPivotingMeshingModel().run(pointcloud_path, run_dir, config)
        raise
    except MeshingError:
        if config.meshing.mode == "poisson":
            logger.warning("poisson failed; trying ball pivoting", stage="meshing")
            return BallPivotingMeshingModel().run(pointcloud_path, run_dir, config)
        raise


def _require_stage(name: str) -> None:
    if name not in STAGE_ORDER:
        raise PipelineError(f"unknown pipeline stage: {name}")


def _stage_status(
    name: str,
    status: str,
    duration_s: float,
    peak_memory_mb: float | None,
) -> dict[str, Any]:
    return {
        "name": name,
        "status": status,
        "duration_s": duration_s,
        "peak_memory_mb": peak_memory_mb,
    }


def _ordered_stages(stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(stages, key=lambda stage: STAGE_ORDER.get(str(stage.get("name")), len(STAGE_ORDER)))
