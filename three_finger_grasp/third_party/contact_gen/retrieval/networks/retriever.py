import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Tuple
import numpy as np


def safe_torch_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location)
    except TypeError:
        return torch.load(path, map_location=map_location)
    except Exception:
        return torch.load(path, map_location=map_location, weights_only=False)


class HybridRetriever(nn.Module):
    """
    score = lambda_geo * cos_sim(geo) + lambda_task * cos_sim(task)
    純 contact-prediction 版本：
    - 不使用 region
    - 支援用 obj_name 排除同物體
    """
    def __init__(self, device, memory_bank_path, k=3, lambda_geo=0.9, lambda_task=0.1):
        super().__init__()
        self.device = device
        self.k = int(k)
        self.lambda_geo = float(lambda_geo)
        self.lambda_task = float(lambda_task)

        print(f"[Retriever] Loading memory bank from {memory_bank_path}...")
        self.memory_bank = safe_torch_load(memory_bank_path, map_location="cpu")

        if not isinstance(self.memory_bank, (list, tuple)) or len(self.memory_bank) == 0:
            raise ValueError("memory_bank must be a non-empty list of dict entries")

        geo_embs = torch.stack(
            [sample["geo_embedding"].float() for sample in self.memory_bank], dim=0
        )  # [M, Dg]
        task_embs = torch.stack(
            [sample["task_embedding"].float() for sample in self.memory_bank], dim=0
        )  # [M, Dt]

        geo_embs = F.normalize(geo_embs, dim=1)
        task_embs = F.normalize(task_embs, dim=1)

        self.register_buffer("index_geo", geo_embs.to(device), persistent=False)
        self.register_buffer("index_task", task_embs.to(device), persistent=False)

        # 給 exclude_self 用
        self.bank_obj_names = np.array(
            [sample.get("obj_name", "Unknown") for sample in self.memory_bank]
        )

        # optional debug info
        self.last_debug: Dict[str, Any] = {}

        # Retrieval-relevance ablation switch. "most" (default) preserves the
        # original top-k-by-similarity behavior. "least" picks the k LEAST
        # similar bank entries instead (bottom-k by score). "random" picks k
        # uniformly random bank entries (respecting exclude_self masking).
        # Set post-construction, e.g. net._retrieval_adapter.retriever.relevance_mode = "least".
        self.relevance_mode = "most"

    @torch.no_grad()
    def forward(
        self,
        query_geo_emb: torch.Tensor,
        query_task_emb: torch.Tensor,
        query_obj_names: list = None,
        exclude_self: bool = False
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        if query_geo_emb.dim() != 2 or query_task_emb.dim() != 2:
            raise ValueError(
                f"query_geo_emb/query_task_emb must be 2D, "
                f"got {query_geo_emb.shape}, {query_task_emb.shape}"
            )

        B = query_geo_emb.shape[0]

        q_geo = F.normalize(query_geo_emb.float(), dim=1)   # [B, Dg]
        q_task = F.normalize(query_task_emb.float(), dim=1) # [B, Dt]

        sim_geo = q_geo @ self.index_geo.t()     # [B, M]
        sim_task = q_task @ self.index_task.t()  # [B, M]

        scores = self.lambda_geo * sim_geo + self.lambda_task * sim_task

        # 排除同物體
        if exclude_self:
            if query_obj_names is not None:
                q_names_np = np.array(query_obj_names)
                is_same_obj = (q_names_np[:, None] == self.bank_obj_names[None, :])
                is_same_obj_tensor = torch.from_numpy(is_same_obj).to(scores.device)
                scores = scores.masked_fill(is_same_obj_tensor, -1e4)
            else:
                # fallback：若沒有名字，就用高幾何相似當作近似 self filter
                is_self = sim_geo > 0.90
                scores = scores.masked_fill(is_self, -1e4)

        if self.relevance_mode == "least":
            topk_scores, topk_indices = torch.topk(scores, k=self.k, dim=1, largest=False)
        elif self.relevance_mode == "random":
            # Sample k indices uniformly at random per query, excluding any
            # masked-out (-1e4) entries so exclude_self is still respected.
            valid_mask = scores > -1e3  # [B, M]
            topk_indices = torch.zeros(B, self.k, dtype=torch.long, device=scores.device)
            for b in range(B):
                valid_idx = torch.nonzero(valid_mask[b], as_tuple=True)[0]
                if valid_idx.numel() == 0:
                    valid_idx = torch.arange(scores.shape[1], device=scores.device)
                perm = valid_idx[torch.randperm(valid_idx.numel(), device=scores.device)]
                pick = perm[: self.k]
                if pick.numel() < self.k:  # pad by repeating if bank smaller than k
                    pick = pick.repeat((self.k // pick.numel()) + 1)[: self.k]
                topk_indices[b] = pick
            topk_scores = torch.gather(scores, dim=1, index=topk_indices)
        else:  # "most" (default, original behavior)
            topk_scores, topk_indices = torch.topk(scores, k=self.k, dim=1)  # [B, K]

        # debug 用
        topk_sim_geo = torch.gather(sim_geo, dim=1, index=topk_indices)
        topk_sim_task = torch.gather(sim_task, dim=1, index=topk_indices)

        # gather retrieval results
        out_obj_verts = []
        out_obj_vn = []
        out_contact = []
        out_geo = []
        out_task = []

        meta: list[list[dict]] = []

        for b in range(B):
            idxs = topk_indices[b].tolist()

            verts_k, vn_k, ct_k, geo_k, task_k = [], [], [], [], []
            meta_b = []

            for idx in idxs:
                sample = self.memory_bank[idx]

                verts_k.append(sample["obj_verts"].float())
                vn_k.append(sample["obj_vn"].float())
                ct_k.append(sample["contact_map"].float())
                geo_k.append(sample["geo_embedding"].float())
                task_k.append(sample["task_embedding"].float())

                meta_b.append({
                    "idx": int(idx),
                    "task_description": sample.get("task_description", None),
                    "obj_name": sample.get("obj_name", None),
                    "obj_path": sample.get("obj_path", None),
                })

            meta.append(meta_b)

            out_obj_verts.append(torch.stack(verts_k, dim=0))  # [K, N, 3]
            out_obj_vn.append(torch.stack(vn_k, dim=0))        # [K, N, 3]
            out_contact.append(torch.stack(ct_k, dim=0))       # [K, N, 1]
            out_geo.append(torch.stack(geo_k, dim=0))          # [K, Dg]
            out_task.append(torch.stack(task_k, dim=0))        # [K, Dt]

        retrieved_data = {
            "obj_verts": torch.stack(out_obj_verts, dim=0).to(self.device),   # [B, K, N, 3]
            "obj_vn": torch.stack(out_obj_vn, dim=0).to(self.device),         # [B, K, N, 3]
            "contact_map": torch.stack(out_contact, dim=0).to(self.device),   # [B, K, N, 1]
            "geo_embedding": torch.stack(out_geo, dim=0).to(self.device),     # [B, K, Dg]
            "task_embedding": torch.stack(out_task, dim=0).to(self.device),   # [B, K, Dt]
        }

        self.last_debug = {
            "topk_indices": topk_indices.detach().cpu(),
            "topk_scores": topk_scores.detach().cpu(),
            "topk_sim_geo": topk_sim_geo.detach().cpu(),
            "topk_sim_task": topk_sim_task.detach().cpu(),
            "meta": meta,
            "lambda_geo": self.lambda_geo,
            "lambda_task": self.lambda_task,
        }

        return retrieved_data, topk_scores