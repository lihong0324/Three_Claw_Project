"""Small public wrapper around the migrated region algorithm."""

import numpy as np

from .config import RegionConfig
from .region_extractor import build_regions_from_contact


def extract_contact_regions(
    points: np.ndarray,
    contact_scores: np.ndarray,
    normals: np.ndarray | None = None,
    *,
    config: RegionConfig | None = None,
) -> dict[str, np.ndarray]:
    cfg = config or RegionConfig()
    return build_regions_from_contact(
        obj_points=np.asarray(points, dtype=np.float32),
        contact_map=np.asarray(contact_scores, dtype=np.float32),
        obj_normals=(
            np.asarray(normals, dtype=np.float32)
            if normals is not None and cfg.use_normals
            else None
        ),
        normalized_threshold=cfg.normalized_threshold,
        max_regions=cfg.max_regions,
        min_region_size=cfg.min_region_points,
        cluster_metric=cfg.cluster_metric,
        enforce_connectivity=cfg.enforce_connectivity,
    )
