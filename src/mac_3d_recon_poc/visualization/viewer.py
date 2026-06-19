"""Interactive Plotly viewers for point clouds and meshes."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def artifact_figure(artifact_path: str | Path, *, max_points: int = 8000):
    path = Path(artifact_path)
    suffix = path.suffix.lower()
    if suffix == ".ply":
        return pointcloud_figure(path, max_points=max_points)
    if suffix in {".obj", ".glb"}:
        return mesh_figure(path)
    raise ValueError(f"unsupported viewer artifact: {path}")


def pointcloud_figure(pointcloud_path: str | Path, *, max_points: int = 8000):
    import open3d as o3d
    import plotly.graph_objects as go

    pcd = o3d.io.read_point_cloud(str(pointcloud_path))
    points = np.asarray(pcd.points)
    if len(points) > max_points:
        indices = np.linspace(0, len(points) - 1, num=max_points, dtype=int)
        points = points[indices]
        colors = np.asarray(pcd.colors)[indices] if pcd.has_colors() else None
    else:
        colors = np.asarray(pcd.colors) if pcd.has_colors() else None

    marker: dict[str, object] = {"size": 2}
    if colors is not None and len(colors) == len(points):
        rgb = (np.clip(colors, 0.0, 1.0) * 255).astype(int)
        marker["color"] = [f"rgb({r},{g},{b})" for r, g, b in rgb]
    else:
        marker["color"] = points[:, 2] if len(points) else []
        marker["colorscale"] = "Viridis"

    figure = go.Figure(
        data=[
            go.Scatter3d(
                x=points[:, 0] if len(points) else [],
                y=points[:, 1] if len(points) else [],
                z=points[:, 2] if len(points) else [],
                mode="markers",
                marker=marker,
            )
        ]
    )
    _style_figure(figure, title=Path(pointcloud_path).name)
    return figure


def mesh_figure(mesh_path: str | Path):
    import open3d as o3d
    import plotly.graph_objects as go

    mesh = o3d.io.read_triangle_mesh(str(mesh_path))
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    figure = go.Figure()
    if len(vertices) and len(triangles):
        figure.add_trace(
            go.Mesh3d(
                x=vertices[:, 0],
                y=vertices[:, 1],
                z=vertices[:, 2],
                i=triangles[:, 0],
                j=triangles[:, 1],
                k=triangles[:, 2],
                opacity=0.85,
                color="#6aa6c8",
            )
        )
    _style_figure(figure, title=Path(mesh_path).name)
    return figure


def _style_figure(figure, *, title: str) -> None:
    figure.update_layout(
        title=title,
        margin={"l": 0, "r": 0, "t": 36, "b": 0},
        scene={
            "aspectmode": "data",
            "xaxis_title": "X",
            "yaxis_title": "Y",
            "zaxis_title": "Z",
        },
        height=560,
    )
