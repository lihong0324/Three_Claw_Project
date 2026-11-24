"""
Shared DDIM sampling / retrieval-prior helpers.

Structural-refactor note (Phase 2 of the "entry script -> common module"
cleanup): `ddim_sample` was moved verbatim out of eval_retrieval.py;
`disable_clip_load`, `stub_text_features`, `compute_prior_raw`, `null_prior`,
`ddim_sample_prior` were moved verbatim out of train_retrieval_prior_input.py.
No logic was changed. Both origin files re-import these names so their
top-level namespaces — and therefore every existing `from eval_retrieval
import ddim_sample` / `from train_retrieval_prior_input import (...)` call
site — are unaffected.

demo.py's own independently-defined `ddim_sample` is intentionally NOT merged
here yet (it needs a line-by-line equivalence check first — a separate,
later phase).
"""
from __future__ import annotations

import torch

from ..models.pointnet2_with_pcld_condition import PointNet2CloudCondition
from ..models.retrieval_prior import compute_alignment_prior
from .normalization import normalize_contact


# ---------------------------------------------------------------------------
# Plain (no prior channel) DDIM sampling — originally eval_retrieval.ddim_sample
# ---------------------------------------------------------------------------

@torch.no_grad()
def ddim_sample(
    net: PointNet2CloudCondition,
    obj_verts: torch.Tensor,
    action_texts,
    obj_names,
    diffusion_hyperparams: dict,
    guidance_w: float,
    n_ddim_steps: int,
    contact_mean: float = 0.0,
    contact_std: float = 1.0,
):
    """
    obj_verts: (B, N, 3)
    Returns predicted contact map x0 of shape (B, N, 1), un-normalized back to the
    raw contact range using (contact_mean, contact_std) — must match the values the
    model was trained with (#1). Defaults (0, 1) = no normalization.
    """
    T = diffusion_hyperparams['T']
    Alpha_bar = diffusion_hyperparams['Alpha_bar']
    B, N, _ = obj_verts.shape
    device = obj_verts.device

    # Reset retrieval cache so retrieval is computed exactly once below.
    net.reset_cond_features()

    # Schedule of t indices (descending), e.g. for T=1000, n=50: [999, 979, ..., 19, 0]
    ts = torch.linspace(T - 1, 0, n_ddim_steps, dtype=torch.long, device=device)

    x = torch.randn(B, N, 1, device=device)
    retrieval_inputs = {
        "obj_verts": obj_verts,
        "action_texts": list(action_texts),
        "obj_names": list(obj_names),
    }

    for i in range(n_ddim_steps):
        t = ts[i]
        t_b = t.repeat(B)
        x_t_in = torch.cat([obj_verts, x], dim=-1)

        # Conditional branch (uses retrieval). First call computes + caches.
        eps_cond = net(
            x_t_in,
            condition=None,
            ts=t_b,
            label=None,
            language_condition=None,
            retrieval_inputs=retrieval_inputs,
            use_retained_condition_feature=True,
        )

        if guidance_w is None or float(guidance_w) == 1.0:
            eps = eps_cond
        else:
            # Unconditional branch (zero condition). Uses same cached path? No: it
            # should NOT mix with cond cache. The adapter only caches the encoder
            # output of the retrieval branch; the null branch builds its own zero
            # tensor each call (no cache pollution).
            eps_uncond = net(
                x_t_in,
                condition=None,
                ts=t_b,
                label=None,
                language_condition=None,
                retrieval_inputs=None,
                null_condition=True,
                use_retained_condition_feature=False,
            )
            w = float(guidance_w)
            eps = eps_uncond + w * (eps_cond - eps_uncond)

        # DDIM update with eta=0.
        ab_t = Alpha_bar[t]
        pred_x0 = (x - torch.sqrt(1 - ab_t) * eps) / torch.sqrt(ab_t)
        if i + 1 < n_ddim_steps:
            t_next = ts[i + 1]
            ab_s = Alpha_bar[t_next]
            x = torch.sqrt(ab_s) * pred_x0 + torch.sqrt(1 - ab_s) * eps
        else:
            x = pred_x0

    net.reset_cond_features()
    # Un-normalize back to the raw contact range the model was trained on (#1).
    x = x * contact_std + contact_mean
    return x  # (B, N, 1) predicted contact map


# ---------------------------------------------------------------------------
# Geometry-only retrieval (CLIP removed) — originally
# train_retrieval_prior_input.disable_clip_load / stub_text_features
# ---------------------------------------------------------------------------
# By default this drops the CLIP text branch of the retriever entirely:
# scores become pure geometric similarity (lambda_geo=1.0, lambda_task=0.0) and
# the ~150M-param CLIP model is never loaded. Existing files are untouched:
# we intercept clip.load before model construction and stub the text-feature
# call after it. Pass --use_clip_text to restore the original hybrid scoring.

def disable_clip_load():
    """Replace clip.load with a stub BEFORE the net is built, so
    MultiModalFeatureExtractor.__init__ skips downloading/loading CLIP.
    The stub satisfies the init-time .eval()/.parameters() calls; encode_text
    raises because extract_text_feature is stubbed out separately."""
    import clip

    class _NullCLIP(torch.nn.Module):
        def encode_text(self, tokens):
            raise RuntimeError("CLIP is disabled (geometry-only retrieval)")

    clip.load = lambda *a, **k: (_NullCLIP(), None)


def stub_text_features(net):
    """AFTER the net is built: make the task embedding a zero vector.
    F.normalize(0) = 0, so text cosine similarity is exactly 0 for every bank
    entry — combined with lambda_task=0.0 the text branch is fully inert."""
    fe = net._retrieval_adapter.feature_extractor
    device = next(net.parameters()).device
    fe.extract_text_feature = lambda text_list: torch.zeros(
        len(text_list), 512, device=device)


# ---------------------------------------------------------------------------
# Prior channel helpers — originally train_retrieval_prior_input.compute_prior_raw
# / null_prior
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_prior_raw(net, obj_verts, action_texts, obj_names,
                      align: str, knn_k: int, temperature: float,
                      exclude_self: bool) -> torch.Tensor:
    """Retrieve + geometrically align the neighbors' contact maps onto the query
    points. Returns the raw [0,1] prior (B, N, 1). `_retrieve` is stateless, so
    this never pollutes the adapter's inference cache."""
    ret_data, ret_scores = net._retrieval_adapter._retrieve(
        obj_verts, list(action_texts), list(obj_names), exclude_self=exclude_self
    )
    prior_raw = compute_alignment_prior(
        query_xyz=obj_verts,
        ret_xyz=ret_data['obj_verts'],
        ret_contact=ret_data['contact_map'],
        scores=ret_scores,
        align=align,
        knn_k=knn_k,
        temperature=temperature,
    )
    return prior_raw, ret_data, ret_scores


def null_prior(B: int, N: int, device, c_mean: float, c_std: float) -> torch.Tensor:
    """Normalized "no prior knowledge" channel (raw contact = 0), matching what
    the network sees when retrieval is dropped during training."""
    zeros = torch.zeros(B, N, 1, device=device)
    return normalize_contact(zeros, c_mean, c_std)


# ---------------------------------------------------------------------------
# Prior-aware sampling (the whole point of this variant: the prior is present
# at inference too, not just in the training loss) — originally
# train_retrieval_prior_input.ddim_sample_prior
# ---------------------------------------------------------------------------

@torch.no_grad()
def ddim_sample_prior(
    net: PointNet2CloudCondition,
    obj_verts: torch.Tensor,
    action_texts,
    obj_names,
    diffusion_hyperparams: dict,
    guidance_w: float,
    n_ddim_steps: int,
    prior_align: str = 'pca',
    prior_knn: int = 3,
    prior_temperature: float = 1.0,
    contact_mean: float = 0.0,
    contact_std: float = 1.0,
):
    """Same DDIM/CFG loop as eval_retrieval.ddim_sample, but with the aligned
    prior concatenated as the extra input channel. The conditional branch gets
    the real prior; the unconditional branch gets the null prior (mirroring the
    training-time dropout behavior). The prior depends only on the query, so it
    is computed once and reused across all steps."""
    T = diffusion_hyperparams['T']
    Alpha_bar = diffusion_hyperparams['Alpha_bar']
    B, N, _ = obj_verts.shape
    device = obj_verts.device

    # Reset retrieval cache so the in-net retrieval is computed exactly once below.
    net.reset_cond_features()

    # Prior computed once per batch (query-only dependency). eval-time retrieval
    # uses exclude_self=False, same as the adapter's own forward in eval mode.
    prior_raw, _, _ = compute_prior_raw(
        net, obj_verts, action_texts, obj_names,
        align=prior_align, knn_k=prior_knn, temperature=prior_temperature,
        exclude_self=False,
    )
    prior = normalize_contact(prior_raw, contact_mean, contact_std)
    null_p = null_prior(B, N, device, contact_mean, contact_std)

    ts = torch.linspace(T - 1, 0, n_ddim_steps, dtype=torch.long, device=device)
    x = torch.randn(B, N, 1, device=device)
    retrieval_inputs = {
        "obj_verts": obj_verts,
        "action_texts": list(action_texts),
        "obj_names": list(obj_names),
    }

    for i in range(n_ddim_steps):
        t = ts[i]
        t_b = t.repeat(B)

        eps_cond = net(
            torch.cat([obj_verts, x, prior], dim=-1),
            condition=None, ts=t_b, label=None, language_condition=None,
            retrieval_inputs=retrieval_inputs,
            use_retained_condition_feature=True,
        )

        if guidance_w is None or float(guidance_w) == 1.0:
            eps = eps_cond
        else:
            eps_uncond = net(
                torch.cat([obj_verts, x, null_p], dim=-1),
                condition=None, ts=t_b, label=None, language_condition=None,
                retrieval_inputs=None, null_condition=True,
                use_retained_condition_feature=False,
            )
            w = float(guidance_w)
            eps = eps_uncond + w * (eps_cond - eps_uncond)

        ab_t = Alpha_bar[t]
        pred_x0 = (x - torch.sqrt(1 - ab_t) * eps) / torch.sqrt(ab_t)
        if i + 1 < n_ddim_steps:
            ab_s = Alpha_bar[ts[i + 1]]
            x = torch.sqrt(ab_s) * pred_x0 + torch.sqrt(1 - ab_s) * eps
        else:
            x = pred_x0

    net.reset_cond_features()
    x = x * contact_std + contact_mean
    return x  # (B, N, 1) predicted contact map, raw range
