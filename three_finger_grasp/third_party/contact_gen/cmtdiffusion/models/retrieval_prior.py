"""
Geometric alignment prior for retrieval-conditioned contact diffusion.
========================================================================

Problem this solves
--------------------
The retriever returns, for each query object A, the point cloud + contact map of
one or more *different* objects B (the top-K matches). The retrieved contact map
lives on B's points, but we need a contact map on A's points. There is no point
correspondence between A and B, so the diffusion network currently has to learn
that cross-shape correspondence from scratch through a narrow cross-attention
bottleneck.

This module hands the network an explicit, geometry-based starting point: a
"prior" contact map already projected onto A's points, computed by

    1. centering + scale-normalizing both clouds (size-invariant),
    2. (optional) PCA-canonicalizing each cloud so arbitrary rotation — including
       the training-time augmentation — is removed, with a best-of-4 proper-sign
       search to resolve the PCA axis-sign ambiguity via Chamfer distance,
    3. nearest-neighbor (distance-weighted, K-NN) transfer of B's contact values
       onto A's points,
    4. fusing the K retrieved priors with softmax(retrieval_score) weights.

The result is a (B, N, 1) contact-map prior aligned to the query points, in the
same point order as `obj_verts`, value range [0, 1]. It does NOT modify any
existing model — callers use it as a soft target / loss (see
train_retrieval_prior.py) or, later, as an extra input channel.

Nothing here has learnable parameters; it is a deterministic geometric op.
"""
from __future__ import annotations

from typing import Tuple

import torch

# pytorch3d is already a hard dependency of this project (hand_object uses it).
from pytorch3d.ops import knn_points, knn_gather


# Four proper rotations (det = +1) among the 8 axis-sign flips. Used to resolve
# the sign ambiguity of PCA eigenvectors without introducing a reflection.
_PROPER_SIGNS = torch.tensor(
    [[1.0, 1.0, 1.0],
     [1.0, -1.0, -1.0],
     [-1.0, 1.0, -1.0],
     [-1.0, -1.0, 1.0]],
    dtype=torch.float32,
)


def _subsample_idx(n: int, n_sub: int, device) -> torch.Tensor:
    """Deterministic evenly-spaced indices (no RNG, so results are reproducible)."""
    n_sub = min(n_sub, n)
    return torch.linspace(0, n - 1, n_sub, device=device).long()


def _center_and_scale(pc: torch.Tensor, do_scale: bool) -> torch.Tensor:
    """pc: (M, N, 3) -> centered (and optionally RMS-radius-normalized)."""
    pc = pc - pc.mean(dim=1, keepdim=True)
    if do_scale:
        radius = pc.norm(dim=-1).mean(dim=1, keepdim=True).clamp_min(1e-6)  # (M,1)
        pc = pc / radius.unsqueeze(-1)
    return pc


def _pca_canonicalize(pc: torch.Tensor) -> torch.Tensor:
    """Project each cloud onto its own principal axes (descending eigenvalue).

    pc: (M, N, 3), assumed already centered. Returns (M, N, 3) in the PCA frame.
    """
    M, N, _ = pc.shape
    cov = pc.transpose(1, 2) @ pc / float(N)        # (M, 3, 3)
    # eigh returns ascending eigenvalues; flip columns -> principal axis first.
    _evals, evecs = torch.linalg.eigh(cov)          # evecs: (M, 3, 3)
    axes = evecs.flip(-1)                            # columns = principal axes
    return pc @ axes                                 # coordinates in PCA basis


def _best_sign_alignment(q: torch.Tensor, r: torch.Tensor, n_sub: int = 256) -> torch.Tensor:
    """Pick, per item, the proper sign-flip of `r` that best matches `q` by a
    symmetric Chamfer distance on a subsample.

    q, r: (M, N, 3) in PCA frame. Returns r aligned: (M, N, 3).
    """
    M = q.shape[0]
    device = q.device
    qi = _subsample_idx(q.shape[1], n_sub, device)
    ri = _subsample_idx(r.shape[1], n_sub, device)
    qs = q[:, qi]                                    # (M, ns, 3)
    rs = r[:, ri]                                    # (M, ns, 3)

    signs = _PROPER_SIGNS.to(device=device, dtype=q.dtype)   # (4, 3)
    rv = rs.unsqueeze(1) * signs.view(1, 4, 1, 3)            # (M, 4, ns, 3)
    qv = qs.unsqueeze(1).expand(-1, 4, -1, -1)              # (M, 4, ns, 3)

    Mf = M * 4
    rv = rv.reshape(Mf, rs.shape[1], 3).contiguous()
    qv = qv.reshape(Mf, qs.shape[1], 3).contiguous()

    d_qr, _, _ = knn_points(qv, rv, K=1)             # (Mf, ns, 1) squared dist
    d_rq, _, _ = knn_points(rv, qv, K=1)
    chamfer = d_qr.mean(dim=(1, 2)) + d_rq.mean(dim=(1, 2))  # (Mf,)
    best = chamfer.view(M, 4).argmin(dim=1)          # (M,)
    best_signs = signs[best]                         # (M, 3)
    return r * best_signs.unsqueeze(1)


def _transfer_contact_knn(
    q: torch.Tensor, r: torch.Tensor, c: torch.Tensor, knn_k: int = 3, eps: float = 1e-8
) -> torch.Tensor:
    """Distance-weighted K-NN transfer of contact values from r onto q.

    q: (M, Nq, 3)   query points (target)
    r: (M, Nr, 3)   retrieved points (source)
    c: (M, Nr, 1)   retrieved contact values
    Returns prior: (M, Nq, 1), aligned to q's point order.
    """
    knn_k = min(knn_k, r.shape[1])
    dists, idx, _ = knn_points(q, r, K=knn_k)        # dists: (M, Nq, k) squared
    w = 1.0 / (dists + eps)                          # inverse-distance weights
    w = w / w.sum(dim=-1, keepdim=True)              # (M, Nq, k)
    gathered = knn_gather(c, idx)                    # (M, Nq, k, 1)
    prior = (w.unsqueeze(-1) * gathered).sum(dim=2)  # (M, Nq, 1)
    return prior


@torch.no_grad()
def compute_alignment_prior(
    query_xyz: torch.Tensor,      # (B, N, 3)   query object points
    ret_xyz: torch.Tensor,        # (B, K, Nr, 3) retrieved object points
    ret_contact: torch.Tensor,    # (B, K, Nr, 1) retrieved contact maps in [0,1]
    scores: torch.Tensor,         # (B, K)      retrieval scores (for K-fusion)
    align: str = "pca",           # "none" | "scale" | "pca"
    knn_k: int = 3,
    temperature: float = 1.0,
    sign_n_sub: int = 256,
) -> torch.Tensor:
    """Return a contact-map prior (B, N, 1) aligned to `query_xyz`'s points.

    `align`:
        "none"  – only center; raw nearest-neighbor (assumes both already roughly
                  in the same frame; cheapest, least robust).
        "scale" – center + RMS-radius scale-normalize (size-invariant).
        "pca"   – center + scale + PCA canonicalization + best-of-4 sign search
                  (rotation-invariant; recommended, handles augmentation).
    """
    assert ret_xyz.dim() == 4 and ret_contact.dim() == 4, \
        f"expected (B,K,N,*) retrieved tensors, got {ret_xyz.shape}, {ret_contact.shape}"
    B, K, Nr, _ = ret_xyz.shape
    N = query_xyz.shape[1]
    device = query_xyz.device

    # Broadcast the query to each of its K retrievals: (B,N,3) -> (B*K, N, 3).
    q = query_xyz.unsqueeze(1).expand(-1, K, -1, -1).reshape(B * K, N, 3).contiguous().float()
    r = ret_xyz.reshape(B * K, Nr, 3).contiguous().float()
    c = ret_contact.reshape(B * K, Nr, 1).contiguous().float()

    do_scale = align in ("scale", "pca")
    q = _center_and_scale(q, do_scale)
    r = _center_and_scale(r, do_scale)

    if align == "pca":
        q = _pca_canonicalize(q)
        r = _pca_canonicalize(r)
        r = _best_sign_alignment(q, r, n_sub=sign_n_sub)
    elif align not in ("none", "scale"):
        raise ValueError(f"unknown align mode: {align!r}")

    prior = _transfer_contact_knn(q, r, c, knn_k=knn_k)   # (B*K, N, 1)
    prior = prior.view(B, K, N, 1)

    # Fuse the K priors with softmax(score) weights.
    w = torch.softmax(scores.to(prior.dtype) / max(float(temperature), 1e-6), dim=1)  # (B,K)
    prior = (prior * w.view(B, K, 1, 1)).sum(dim=1)       # (B, N, 1)
    return prior.clamp_(0.0, 1.0)
