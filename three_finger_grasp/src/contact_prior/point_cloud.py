"""Input validation and coordinate normalization for contact inference."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PreparedPointCloud:
    points: np.ndarray
    normals: np.ndarray | None
    center: np.ndarray

    def restore_points(self, centered_points: np.ndarray) -> np.ndarray:
        return np.asarray(centered_points, dtype=np.float32) + self.center


def prepare_point_cloud(
    points: np.ndarray,
    normals: np.ndarray | None = None,
    *,
    center: bool = True,
    expected_points: int = 2048,
) -> PreparedPointCloud:
    xyz = np.asarray(points, dtype=np.float32)
    if xyz.shape != (expected_points, 3):
        raise ValueError(
            f"Expected point cloud ({expected_points},3), got {xyz.shape}. "
            "Surface sampling belongs in the upstream perception module."
        )
    if not np.isfinite(xyz).all():
        raise ValueError("Point cloud contains NaN or infinity")

    normal_array = None
    if normals is not None:
        normal_array = np.asarray(normals, dtype=np.float32)
        if normal_array.shape != xyz.shape:
            raise ValueError(f"Normals must match points; got {normal_array.shape}")
        lengths = np.linalg.norm(normal_array, axis=1, keepdims=True)
        normal_array = normal_array / np.clip(lengths, 1e-8, None)

    offset = xyz.mean(axis=0).astype(np.float32) if center else np.zeros(3, np.float32)
    return PreparedPointCloud(
        points=(xyz - offset).astype(np.float32),
        normals=normal_array,
        center=offset,
    )
