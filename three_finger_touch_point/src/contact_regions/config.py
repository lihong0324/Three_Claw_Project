"""Configuration for region proposal generation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RegionConfig:
    normalized_threshold: float = 0.5
    max_regions: int = 5
    min_region_points: int = 8
    cluster_metric: str = "geodesic"
    use_normals: bool = True
    enforce_connectivity: bool = True
