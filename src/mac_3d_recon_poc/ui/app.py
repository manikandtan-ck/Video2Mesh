"""Streamlit shell for the Mac 3D Recon POC."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import BinaryIO, Iterable

try:
    import streamlit as st
except ModuleNotFoundError:  # pragma: no cover - exercised by lightweight installs
    st = None

from mac_3d_recon_poc.config import load_config
from mac_3d_recon_poc.errors import ReconPocError
from mac_3d_recon_poc.pipeline.runner import run_pipeline
from mac_3d_recon_poc.meshing.run import mesh_point_cloud_file
from mac_3d_recon_poc.pointcloud.cleanup import clean_point_cloud_file
from mac_3d_recon_poc.utils.capabilities import collect_capabilities
from mac_3d_recon_poc.visualization.viewer import artifact_figure


def main() -> None:
    if st is None:
        raise RuntimeError("Streamlit is not installed. Install the UI extra with: pip install -e '.[ui]'")
    st.set_page_config(page_title="Mac 3D Recon POC", layout="wide")
    st.title("Mac 3D Recon POC")

    with st.sidebar:
        with st.expander("Runtime capabilities", expanded=False):
            capabilities = collect_capabilities()
            st.caption(f"Python {capabilities['python']} on {capabilities['machine']}")
            for name, value in capabilities["models"].items():
                if value["available"]:
                    st.success(f"{name}: available")
                else:
                    st.warning(f"{name}: unavailable")
        input_mode = st.radio("Input source", ["Path", "Upload"], horizontal=True)
        input_path = st.text_input("Input video or image folder", "data/samples", disabled=input_mode == "Upload")
        uploaded_files = []
        if input_mode == "Upload":
            uploaded_files = st.file_uploader(
                "Upload one video or one/more images",
                type=["mp4", "mov", "m4v", "avi", "png", "jpg", "jpeg"],
                accept_multiple_files=True,
            )
        output_path = st.text_input("Output run folder", "outputs/ui_run")
        mode = st.selectbox("Reconstruction", ["placeholder", "dvlt", "colmap"])
        meshing_mode = st.selectbox("Meshing", ["poisson", "ball_pivoting", "meshflow"])
        keyframes = st.slider("Keyframes", 1, 64, 8)
        resolution = st.select_slider("Resolution", options=[128, 256, 512, 768, 1024], value=512)
        max_points = st.number_input("Max points", min_value=100, max_value=500000, value=50000, step=1000)
        voxel_size = st.number_input("Voxel size", min_value=0.001, max_value=1.0, value=0.02, step=0.005)
        remove_outliers = st.checkbox("Remove statistical outliers", value=True)
        keep_largest = st.checkbox("Keep largest connected cluster", value=False)
        run_meshing = st.checkbox("Generate mesh", value=True)
        overwrite = st.checkbox("Overwrite output", value=True)
        run_clicked = st.button("Run pipeline", type="primary")

    if run_clicked:
        selected_input = Path(input_path)
        if input_mode == "Upload":
            try:
                selected_input = save_uploaded_inputs(uploaded_files, Path("inputs/ui_uploads"))
            except ValueError as exc:
                st.error(str(exc))
                return
        overrides = {
            "input.path": selected_input,
            "output.root": Path(output_path),
            "output.explicit": True,
            "output.overwrite": overwrite,
            "preprocessing.keyframes": keyframes,
            "preprocessing.resolution": resolution,
            "reconstruction.mode": mode,
            "pointcloud.max_points": int(max_points),
            "pointcloud.voxel_size": float(voxel_size),
            "pointcloud.remove_outliers": remove_outliers,
            "pointcloud.keep_largest_cluster": keep_largest,
            "meshing.enabled": run_meshing,
            "meshing.mode": meshing_mode,
        }
        try:
            with st.spinner("Running pipeline..."):
                summary = run_pipeline(load_config(overrides=overrides))
            st.session_state["last_run_dir"] = str(summary.run_dir)
            st.success(f"Run complete: {summary.run_dir}")
        except ReconPocError as exc:
            st.error(str(exc))

    run_dir = Path(st.session_state.get("last_run_dir", output_path))
    _render_run(run_dir)


def _render_run(run_dir: Path) -> None:
    summary_path = run_dir / "run_summary.json"
    if not summary_path.exists():
        st.info("Run the pipeline or enter an output folder containing run_summary.json.")
        return

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    st.subheader("Run Summary")
    cols = st.columns(4)
    cols[0].metric("Device", summary.get("device", "unknown"))
    cols[1].metric("Points", summary.get("point_count") or 0)
    cols[2].metric("Mesh faces", summary.get("mesh_faces") or 0)
    cols[3].metric("Peak MB", round(summary.get("peak_memory_mb") or 0, 1))
    warnings = summary.get("warnings") or []
    if warnings:
        with st.expander("Warnings", expanded=True):
            for warning in warnings:
                st.warning(warning)

    artifacts = summary.get("artifacts", {})
    tabs = st.tabs(["Point Cloud", "Mesh", "Logs", "JSON"])
    with tabs[0]:
        _render_pointcloud_tab(run_dir, artifacts.get("pointcloud"))
    with tabs[1]:
        mesh_path = artifacts.get("mesh_glb") or artifacts.get("mesh_obj")
        _plot_artifact(mesh_path, "No mesh artifact in this run.")
    with tabs[2]:
        log_path = run_dir / "run.jsonl"
        if log_path.exists():
            st.code(log_path.read_text(encoding="utf-8")[-12000:], language="json")
    with tabs[3]:
        st.json(summary)


def _plot_artifact(path_value: str | None, empty_message: str) -> None:
    if not path_value:
        st.info(empty_message)
        return
    path = Path(path_value)
    if not path.exists():
        st.warning(f"Artifact is missing: {path}")
        return
    st.plotly_chart(artifact_figure(path), use_container_width=True)
    with path.open("rb") as handle:
        st.download_button(f"Download {path.name}", handle, file_name=path.name)


def _render_pointcloud_tab(run_dir: Path, pointcloud_value: str | None) -> None:
    _plot_artifact(pointcloud_value, "No point cloud artifact in this run.")
    if not pointcloud_value:
        return
    source = Path(pointcloud_value)
    if not source.exists():
        return
    st.divider()
    st.subheader("Clean Point Cloud")
    cols = st.columns(4)
    max_points = cols[0].number_input("Cleanup max points", min_value=100, max_value=500000, value=50000, step=1000)
    voxel_size = cols[1].number_input("Cleanup voxel size", min_value=0.001, max_value=1.0, value=0.02, step=0.005)
    cluster_eps = cols[2].number_input("Cleanup cluster eps", min_value=0.001, max_value=2.0, value=0.08, step=0.005)
    min_cluster = cols[3].number_input("Min cluster points", min_value=1, max_value=1000, value=20, step=1)
    keep_largest = st.checkbox("Cleanup: keep largest connected cluster", value=True)
    remove_outliers = st.checkbox("Cleanup: remove statistical outliers", value=True)
    output_path = run_dir / "pointcloud.cleaned.ply"
    metadata_path = run_dir / "pointcloud.cleaned.json"
    if st.button("Write cleaned PLY"):
        try:
            metadata = clean_point_cloud_file(
                source,
                output_path,
                remove_outliers=remove_outliers,
                keep_largest=keep_largest,
                cluster_eps=float(cluster_eps),
                min_cluster_points=int(min_cluster),
                voxel_size=float(voxel_size),
                max_points=int(max_points),
                metadata_path=metadata_path,
            )
            st.success(f"Wrote {output_path}")
            st.json(metadata)
        except ReconPocError as exc:
            st.error(str(exc))
    if output_path.exists():
        st.plotly_chart(artifact_figure(output_path), use_container_width=True)
        with output_path.open("rb") as handle:
            st.download_button("Download cleaned PLY", handle, file_name=output_path.name)
        mesh_dir = run_dir / "cleaned_mesh"
        mesh_metadata = mesh_dir / "mesh.cleaned.json"
        mesh_mode = st.selectbox("Mesh cleaned point cloud", ["poisson", "ball_pivoting", "meshflow"])
        if st.button("Mesh cleaned PLY"):
            try:
                result = mesh_point_cloud_file(
                    output_path,
                    mesh_dir,
                    mode=mesh_mode,
                    metadata_path=mesh_metadata,
                )
                st.success(f"Wrote cleaned mesh exports to {mesh_dir}")
                st.json(result)
            except ReconPocError as exc:
                st.error(str(exc))
        cleaned_mesh = mesh_dir / "mesh.glb"
        if cleaned_mesh.exists():
            st.plotly_chart(artifact_figure(cleaned_mesh), use_container_width=True)


VIDEO_EXTENSIONS = {".mp4", ".mov", ".m4v", ".avi"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def save_uploaded_inputs(uploaded_files: Iterable[BinaryIO], upload_root: Path) -> Path:
    files = list(uploaded_files or [])
    if not files:
        raise ValueError("Upload one video or one/more images before running.")

    upload_root.mkdir(parents=True, exist_ok=True)
    safe_names = [_safe_upload_name(getattr(file, "name", f"upload_{index}")) for index, file in enumerate(files)]
    suffixes = [Path(name).suffix.lower() for name in safe_names]

    if len(files) == 1 and suffixes[0] in VIDEO_EXTENSIONS:
        destination = _unique_path(upload_root / safe_names[0])
        _write_uploaded_file(files[0], destination)
        return destination

    if all(suffix in IMAGE_EXTENSIONS for suffix in suffixes):
        destination_dir = _unique_path(upload_root / "images")
        destination_dir.mkdir(parents=True, exist_ok=False)
        for index, file in enumerate(files):
            path = destination_dir / f"{index:04d}_{safe_names[index]}"
            _write_uploaded_file(file, path)
        return destination_dir

    raise ValueError("Upload either a single video file or one/more image files, not a mix.")


def _safe_upload_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name).strip("._")
    return cleaned or "upload"


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    for index in range(1, 10_000):
        candidate = parent / f"{stem}_{index:04d}{suffix}"
        if not candidate.exists():
            return candidate
    raise ValueError(f"could not allocate upload path under {parent}")


def _write_uploaded_file(uploaded_file: BinaryIO, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    data = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    destination.write_bytes(data)


if __name__ == "__main__":
    main()
