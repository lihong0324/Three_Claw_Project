"""
RetrievalConditionAdapter
-------------------------
Replaces the original cmtdiffusion "contact map transfer" branch.

What it does:
1. Encodes the query object into a (geo, task) embedding pair using the
   contactgen MultiModalFeatureExtractor (PointNet++ + CLIP).
2. Looks up Top-K similar samples from a pre-built memory bank via
   contactgen HybridRetriever.
3. Concatenates each retrieved (xyz, contact, xyz) into the same 7-channel
   format that cmtdiffusion's SA_modules_condition expects, batches K
   retrievals as B*K, and runs them through the SHARED SA_modules_condition.
4. Returns the bottleneck condition feature reshaped as (B, C_cond, K * N_bot)
   so cmtdiffusion's existing AttentionFusion at the bottleneck can consume
   it as a wider KV / Q context.

Notes:
- Dim conventions are dictated by cmtdiffusion's CMTDIFF.json:
    condition_net_architecture.feature_dim = [32,32,64,64,128]  -> C_cond = 128
    condition_net_architecture.npoint       = [1024,256,64,16] -> N_bot   = 16
  We do NOT compute / use the per-level condition features for FP_modules_condition;
  in retrieval mode the condition decoder is bypassed entirely.
- For classifier-free guidance, calling forward(...) with retrieval_inputs=None
  is *not* what we do; instead, use `null_condition(B, device)` which returns
  a zero tensor with the right shape.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class RetrievalConditionAdapter(nn.Module):
    def __init__(
        self,
        sa_modules_condition: nn.Module,    # share cmtdiff's existing SA_modules_condition
        memory_bank_path: str,
        contactgen_root: Optional[str] = None,
        pointnet_weights_path: Optional[str] = None,
        k: int = 3,
        lambda_geo: float = 1.0,
        lambda_task: float = 0.0,
        cond_feature_dim: int = 128,
        cond_bottleneck_npoint: int = 16,
        device: torch.device = torch.device("cuda"),
        score_temperature: float = 1.0,
        use_clip_text: bool = False,
    ):
        super().__init__()
        self.k = int(k)
        self.cond_feature_dim = int(cond_feature_dim)
        self.cond_bottleneck_npoint = int(cond_bottleneck_npoint)
        self.score_temperature = float(score_temperature)
        self.device = device

        from contact_gen.retrieval.networks.feature_extractor import MultiModalFeatureExtractor
        from contact_gen.retrieval.networks.retriever import HybridRetriever

        if pointnet_weights_path is None:
            raise ValueError(
                "pointnet_weights_path must be supplied by the project configuration"
            )
        memory_bank_path = str(Path(memory_bank_path).expanduser().resolve())
        pointnet_weights_path = str(Path(pointnet_weights_path).expanduser().resolve())
        self.feature_extractor = MultiModalFeatureExtractor(
            device=device,
            pointnet_in_dim=3,
            pointnet_weights_path=pointnet_weights_path,
            use_clip_text=use_clip_text,
        )

        self.retriever = HybridRetriever(
            device=device,
            memory_bank_path=memory_bank_path,
            k=self.k,
            lambda_geo=lambda_geo,
            lambda_task=lambda_task,
        )

        # Share the SA encoder with the parent diffusion model. We do NOT register
        # as a submodule (would double-count parameters); we hold a reference.
        # Since nn.Module would auto-register, store via __dict__.
        self.__dict__["_sa_modules_condition_ref"] = sa_modules_condition

        # Tiny MLP over (top-K cosine score) -> per-K weight, used to softly
        # weight the K retrieval tokens before reshape. Keeps things differentiable.
        self.score_mlp = nn.Sequential(
            nn.Linear(1, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

        # Inference-time cache: (cond_bottleneck, K_used)
        self._cached_cond_bottleneck: Optional[torch.Tensor] = None
        self._cached_scores: Optional[torch.Tensor] = None

    # ---------------- public utilities ----------------

    def train(self, mode: bool = True):
        """Keep feature_extractor always in eval mode.

        net.train() propagates to every registered nn.Module submodule, which
        would override the eval() calls inside MultiModalFeatureExtractor.__init__
        and switch BatchNorm to use batch statistics. But the memory bank
        embeddings were precomputed in eval mode (running statistics). If the
        feature extractor runs in train mode, query embeddings land in a
        different statistical distribution → cosine similarities become
        meaningless. Overriding train() here prevents that drift.
        """
        super().train(mode)
        self.feature_extractor.eval()
        return self

    def reset_cache(self):
        self._cached_cond_bottleneck = None
        self._cached_scores = None

    @property
    def sa_modules_condition(self) -> nn.Module:
        return self.__dict__["_sa_modules_condition_ref"]

    def null_condition(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Zero condition features at the bottleneck (used by CFG uncond branch
        and by classifier-free guidance training dropout)."""
        return torch.zeros(
            batch_size,
            self.cond_feature_dim,
            self.k * self.cond_bottleneck_npoint,
            device=device,
        )

    # ---------------- core ----------------

    def _encode_query(
        self, obj_verts: torch.Tensor, action_texts: List[str]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # MultiModalFeatureExtractor wraps no_grad internally for both
        geo_emb = self.feature_extractor.extract_object_feature(obj_verts)   # (B, 1024)
        task_emb = self.feature_extractor.extract_text_feature(action_texts) # (B, 512)
        return geo_emb, task_emb

    def _retrieve(
        self,
        obj_verts: torch.Tensor,
        action_texts: List[str],
        obj_names: Optional[List[str]],
        exclude_self: bool,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        geo_emb, task_emb = self._encode_query(obj_verts, action_texts)
        retrieved, scores = self.retriever(
            query_geo_emb=geo_emb,
            query_task_emb=task_emb,
            query_obj_names=obj_names,
            exclude_self=exclude_self,
        )
        return retrieved, scores

    def _encode_retrieved_through_sa(
        self, ret_xyz: torch.Tensor, ret_contact: torch.Tensor, record_neighbor_stats: bool
    ) -> torch.Tensor:
        """
        ret_xyz:     (B, K, N, 3)
        ret_contact: (B, K, N, 1)
        Returns bottleneck features of shape (B*K, C_cond, N_bot).
        """
        B, K, N, _ = ret_xyz.shape
        # Build the same (xyz, partial_features, xyz_attached) format that the
        # original PointNet2CloudCondition.forward constructs from `condition`.
        #   condition input to model: (B, N, 4) = [u, v, w, contact]
        #   then attach uvw_ori:      (B, N, 7) = [u, v, w, contact, u, v, w]
        #   _break_up_pc -> xyz=(B,N,3) features=(B, 4, N) = [contact, u, v, w]
        cond_in = torch.cat([ret_xyz, ret_contact, ret_xyz], dim=-1)   # (B, K, N, 7)
        cond_in = cond_in.view(B * K, N, 7).contiguous()
        xyz = cond_in[..., 0:3].contiguous()                           # (B*K, N, 3)
        features = cond_in[..., 3:].transpose(1, 2).contiguous()        # (B*K, 4, N)

        l_xyz: List[torch.Tensor] = [xyz]
        l_features: List[torch.Tensor] = [features]
        for i, sa_layer in enumerate(self.sa_modules_condition):
            li_xyz, li_features = sa_layer(
                l_xyz[i],
                l_features[i],
                t_emb=None,
                condition_emb=None,
                subset=True,
                record_neighbor_stats=record_neighbor_stats,
                pooling="max",
            )
            l_xyz.append(li_xyz)
            l_features.append(li_features)

        bottleneck = l_features[-1]  # (B*K, C_cond, N_bot)
        return bottleneck

    def _reshape_to_BKtoken(
        self, cond_bk: torch.Tensor, scores: torch.Tensor, B: int, K: int
    ) -> torch.Tensor:
        """
        cond_bk: (B*K, C, N_bot)
        scores:  (B, K)
        Returns: (B, C, K * N_bot) with per-K soft-weight applied
        """
        C, n = cond_bk.shape[1], cond_bk.shape[2]
        cond = cond_bk.view(B, K, C, n)                               # (B, K, C, n)

        # softmax over K with learned MLP gating + raw cosine score.
        # score_mlp adds a learned bias; we still anchor on raw cosine.
        gate = self.score_mlp(scores.unsqueeze(-1))                    # (B, K, 1)
        logits = (scores.unsqueeze(-1) + gate) / max(self.score_temperature, 1e-6)
        weights = torch.softmax(logits, dim=1).unsqueeze(-1)           # (B, K, 1, 1)
        cond = cond * weights * float(K)                               # keep magnitude similar

        # (B, K, C, n) -> (B, C, K*n)
        cond = cond.permute(0, 2, 1, 3).reshape(B, C, K * n).contiguous()
        return cond

    def forward(
        self,
        retrieval_inputs: Dict,
        record_neighbor_stats: bool = False,
        use_retained_condition_feature: bool = False,
        exclude_self_override: Optional[bool] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        retrieval_inputs:
            obj_verts:    (B, N, 3) torch.float
            action_texts: list[str], length B
            obj_names:    list[str] or None, length B   # for self-exclusion at training time
        Returns:
            cond_bottleneck: (B, C_cond, K * N_bot)  ready to overwrite l_cond_features[-1]
            scores:          (B, K) raw cosine-weighted retrieval scores
        """
        # Inference cache: avoid re-running retrieval and SA encoder across diffusion timesteps.
        if use_retained_condition_feature and self._cached_cond_bottleneck is not None:
            return self._cached_cond_bottleneck, self._cached_scores

        obj_verts = retrieval_inputs["obj_verts"]
        action_texts = retrieval_inputs["action_texts"]
        obj_names = retrieval_inputs.get("obj_names", None)
        exclude_self = self.training if exclude_self_override is None else bool(exclude_self_override)

        B = obj_verts.shape[0]
        retrieved, scores = self._retrieve(obj_verts, action_texts, obj_names, exclude_self)

        ret_xyz = retrieved["obj_verts"]      # (B, K, N, 3)
        ret_contact = retrieved["contact_map"]  # (B, K, N, 1)
        K = ret_xyz.shape[1]

        bottleneck = self._encode_retrieved_through_sa(
            ret_xyz=ret_xyz,
            ret_contact=ret_contact,
            record_neighbor_stats=record_neighbor_stats,
        )  # (B*K, C_cond, N_bot)

        cond_bottleneck = self._reshape_to_BKtoken(bottleneck, scores, B=B, K=K)  # (B, C_cond, K*N_bot)

        if use_retained_condition_feature:
            self._cached_cond_bottleneck = cond_bottleneck.detach()
            self._cached_scores = scores.detach()

        return cond_bottleneck, scores
