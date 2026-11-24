"""Convert triangular PLY meshes into fixed-size point-cloud NPZ files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh


@dataclass(frozen=True)
class SurfacePointCloud:
    """Points sampled from a mesh surface and their corresponding face normals."""

    points: np.ndarray
    normals: np.ndarray


def _load_ply_mesh(input_path: str | Path) -> trimesh.Trimesh:
    path = Path(input_path).expanduser()
    if path.suffix.lower() != ".ply":
        raise ValueError(f"Input must be a .ply file: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"PLY file does not exist: {path}")

    loaded = trimesh.load_mesh(path, process=False)
    if isinstance(loaded, trimesh.Scene):
        geometries = list(loaded.geometry.values())
        if not geometries:
            raise ValueError(f"PLY scene contains no geometry: {path}")
        loaded = trimesh.util.concatenate(geometries)

    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"PLY does not contain a triangle mesh: {path}")

    vertices = np.asarray(loaded.vertices)
    faces = np.asarray(loaded.faces)
    if vertices.size == 0 or faces.size == 0:
        raise ValueError(f"PLY mesh has no vertices or faces: {path}")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"PLY mesh must contain triangular faces: {path}")
    if not np.isfinite(vertices).all():
        raise ValueError(f"PLY mesh contains non-finite vertices: {path}")

    return loaded


def sample_mesh_surface(
    mesh: trimesh.Trimesh,
    num_points: int = 2048,
    seed: int = 7,
) -> SurfacePointCloud:
    """Sample points uniformly by triangle area without changing mesh scale."""

    if num_points <= 0:
        raise ValueError("num_points must be greater than zero")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    triangles = vertices[faces]
    cross_products = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    double_areas = np.linalg.norm(cross_products, axis=1)
    valid_faces = np.isfinite(double_areas) & (double_areas > 0.0)
    if not np.any(valid_faces):
        raise ValueError("Mesh has no non-degenerate triangular faces")

    triangles = triangles[valid_faces]
    cross_products = cross_products[valid_faces]
    double_areas = double_areas[valid_faces]

    rng = np.random.default_rng(seed)
    face_indices = rng.choice(
        len(triangles),
        size=num_points,
        replace=True,
        p=double_areas / double_areas.sum(),
    )
    sampled_triangles = triangles[face_indices]

    random_uv = rng.random((num_points, 2))
    reflected = random_uv.sum(axis=1) > 1.0
    random_uv[reflected] = 1.0 - random_uv[reflected]
    u = random_uv[:, 0:1]
    v = random_uv[:, 1:2]
    points = (
        sampled_triangles[:, 0]
        + u * (sampled_triangles[:, 1] - sampled_triangles[:, 0])
        + v * (sampled_triangles[:, 2] - sampled_triangles[:, 0])
    )

    sampled_cross_products = cross_products[face_indices]
    normals = sampled_cross_products / np.linalg.norm(
        sampled_cross_products,
        axis=1,
        keepdims=True,
    )

    return SurfacePointCloud(
        points=np.asarray(points, dtype=np.float32),
        normals=np.asarray(normals, dtype=np.float32),
    )


def convert_ply_to_npz(
    input_path: str | Path,
    output_path: str | Path,
    num_points: int = 2048,
    seed: int = 7,
) -> SurfacePointCloud:
    """Load a PLY mesh, sample its surface, and save points/normals to NPZ."""

    destination = Path(output_path).expanduser()
    if destination.suffix.lower() != ".npz":
        raise ValueError(f"Output must end with .npz: {destination}")

    mesh = _load_ply_mesh(input_path)
    point_cloud = sample_mesh_surface(mesh, num_points=num_points, seed=seed)

    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        points=point_cloud.points,
        normals=point_cloud.normals,
    )
    return point_cloud
