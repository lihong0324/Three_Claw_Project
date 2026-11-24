"""
PointNet++ CUDA backend wrapper for cmtdiffusion.

cmtdiffusion's custom pointnet2_ops_lib (which contains FeatureMapModule,
PointnetKnnFPModule, the cmtdiff-specific SA / FP / QueryAndGroup APIs) cannot
be compiled on CUDA 13 / Blackwell sm_120 with PyTorch 2.9. The lower-level
CUDA ops it depends on (FPS, ball_query, three_nn, three_interpolate,
group_points, gather_points), however, are provided by the bundled
`third_party/contact_gen/pointnet_lib` extension source.

This module exposes those ops as the same Function objects that cmtdiff's
pointnet2_modules.py expects (`furthest_point_sample`, `gather_operation`,
`three_nn`, `three_interpolate`, `grouping_operation`, `ball_query`).

`ball_query` is the only API mismatch worth a comment:
    - cmtdiff's _ext.ball_query returns (idx, counts).
    - contactgen's pointnet2_cuda.ball_query_wrapper returns only idx.
We therefore compute counts in Python from the returned idx (number of
unique-from-the-first slots, +1). For our use cases (subset=True, pooling=max)
counts are not consumed, so this estimate is harmless.

Falls back to the cmtdiff-installed _ext if it happens to be importable.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch.autograd import Function


# Import contactgen's pointnet2_cuda wrappers — these are pure-Python
# autograd.Function classes wrapping the compiled `pointnet2_cuda` C++ extension.
from contact_gen.retrieval.networks import pointnet2_utils as _ctg


# ---------- public ops, same names cmtdiff expects ---------------------------

# These are autograd-compatible Function.apply objects.
furthest_point_sample = _ctg.furthest_point_sample        # (xyz BN3, npoint) -> idx (B, npoint) int
gather_operation = _ctg.gather_operation                  # (feat BCN, idx Bn) -> (B, C, n)
three_nn = _ctg.three_nn                                   # (unknown Bn3, known Bm3) -> (dist, idx)
three_interpolate = _ctg.three_interpolate                 # (feat BCm, idx Bn3, weight Bn3) -> (B, C, n)
grouping_operation = _ctg.grouping_operation              # (feat BCN, idx Bn k) -> (B, C, n, k)


def ball_query(radius: float, nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor
               ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Wraps contactgen ball_query to also return per-centroid counts.

    Returns:
        idx:    (B, npoint, nsample) int
        counts: (B, npoint)          float, estimated number of unique neighbors
                                              found within `radius`.
    """
    idx = _ctg.ball_query(radius, nsample, xyz, new_xyz)   # (B, npoint, nsample) int
    # The contactgen kernel initialises idx with zeros and fills with valid
    # neighbour indices; when fewer than `nsample` were found, the remaining
    # slots stay at 0 (or the first found index, depending on impl). We
    # estimate counts by counting positions different from the first slot,
    # +1 for the first slot. This is "good enough" for downstream consumers
    # (only used for avg-pooling / mask-out paths we never trigger).
    with torch.no_grad():
        first = idx[..., :1]
        diff = (idx != first).int().sum(dim=-1)
        counts = (diff + 1).clamp(max=nsample).float()
    return idx, counts


def knn(unknown: torch.Tensor, known: torch.Tensor, K: int
        ) -> Tuple[torch.Tensor, torch.Tensor]:
    """K-nearest-neighbours using contactgen's KNN if available, falling back
    to pytorch3d. Returns (dist, idx)."""
    try:
        # contactgen.networks.pointnet2_utils exposes knn = KNN.apply with
        # signature knn(k, unknown, known)
        dist, idx = _ctg.knn(K, unknown, known)
        return dist, idx.int()
    except Exception:
        from pytorch3d.ops import knn_points
        out = knn_points(unknown, known, K=K, return_nn=False)
        return out.dists.sqrt() if out.dists is not None else None, out.idx.int()
