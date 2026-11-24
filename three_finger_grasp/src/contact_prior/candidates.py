"""Generate a configurable number of contact maps and geometric regions."""

from collections.abc import Iterator

import numpy as np

from contact_regions import RegionConfig, extract_contact_regions
from .point_cloud import prepare_point_cloud


def validate_sampling_options(*, num_candidates: int, seed: int) -> None:
    """Reject invalid counts or a seed sequence that exceeds the supported range."""
    if not isinstance(num_candidates, int) or num_candidates < 1:
        raise ValueError("num_candidates must be a positive integer")
    if not isinstance(seed, int) or seed < 0 or seed + num_candidates > 2**32:
        raise ValueError(
            "seed must be nonnegative and seed + num_candidates - 1 "
            "must not exceed 4294967295"
        )


def _predict(*args, **kwargs):
    # Keep preprocessing and orchestration usable without the CUDA backend.
    from .inference import predict_contact_scores

    return predict_contact_scores(*args, **kwargs)


def generate_contact_candidates(
    model,
    points: np.ndarray,
    normals: np.ndarray | None = None,
    *,
    num_candidates: int = 1,
    seed: int = 0,
    center: bool = True,
    action_text: str = "use",
    object_name: str = "query",
    guidance: float = 2.0,
    steps: int = 50,
    region_config: RegionConfig | None = None,
) -> Iterator[dict[str, np.ndarray]]:
    """Yield num_candidates samples, using consecutive seeds starting at seed.

    The caller loads the model once. Each candidate uses a fresh diffusion
    sample and independent region extraction; no ranking or deduplication is
    applied. Region geometry is expressed in the centered coordinate frame.
    """
    validate_sampling_options(num_candidates=num_candidates, seed=seed)
    cloud = prepare_point_cloud(points, normals, center=center)
    for index in range(num_candidates):
        candidate_seed = seed + index
        scores = _predict(
            model,
            cloud.points,
            action_text=action_text,
            object_name=object_name,
            guidance=guidance,
            steps=steps,
            seed=candidate_seed,
        )
        regions = extract_contact_regions(
            cloud.points, scores, cloud.normals, config=region_config,
        )
        payload = {
            "points": np.asarray(points, dtype=np.float32),
            "centered_points": cloud.points,
            "center_offset": cloud.center,
            "contact_scores": scores,
            **regions,
            "candidate_id": np.asarray(index + 1, dtype=np.int64),
            "seed": np.asarray(candidate_seed, dtype=np.int64),
        }
        if cloud.normals is not None:
            payload["normals"] = cloud.normals
        yield payload
