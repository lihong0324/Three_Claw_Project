"""
Pure-PyTorch + contactgen-CUDA shim for cmtdiffusion's custom pointnet2 modules.

Why this exists:
    cmtdiffusion expects a CUSTOM pointnet2_ops package (its own
    pointnet2_ops_lib/) that provides:
        * PointnetSAModule / PointnetSAModuleMSG with t_emb / condition_emb
          / second_condition_emb / attention / pooling kwargs in __init__
          and forward
        * PointnetFPModule / PointnetKnnFPModule with the same flavour
        * FeatureMapModule
        * QueryAndGroup with subset / record_neighbor_stats / return_counts
          / include_abs_coordinate / include_center_coordinate / neighbor_def
    The standard pip `pointnet2_ops` package has a *different* API and does
    NOT have any of these modules. cmtdiffusion's own pointnet2_ops_lib
    cannot be compiled on CUDA 13 / Blackwell sm_120 / PyTorch 2.9.

What this file does:
    Re-implements all of cmtdiff's pointnet2 wrapper code (Python-level), and
    routes the low-level CUDA ops to the contactgen pointnet2_cuda extension
    which IS compiled and working on this machine. The Python-level logic is
    a faithful port of cmtdiffusion/pointnet2_ops_lib/pointnet2_ops/{
        pointnet2_modules.py, pointnet2_utils.py, attention.py
    } stripped of dead code paths (FeatureMapModule is reduced to a stub
    because cmtdiff's own model files only import it but never instantiate
    it).

Drop-in replacement for:
    `from pointnet2_ops.pointnet2_modules import PointnetSAModule, PointnetFPModule, PointnetKnnFPModule, FeatureMapModule`

Use:
    from models.pointnet2_modules_shim import (
        PointnetSAModule, PointnetSAModuleMSG, PointnetFPModule,
        PointnetKnnFPModule, FeatureMapModule,
    )
"""
from __future__ import annotations

import copy
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _pn2_backend as _be


# =============================================================================
# helpers (pure PyTorch, copied from cmtdiff attention.py / pointnet2_utils.py)
# =============================================================================

def _swish(x):
    return x * torch.sigmoid(x)


class Swish(nn.Module):
    def forward(self, x):
        return _swish(x)


class MyGroupNorm(nn.Module):
    """Robust GroupNorm that ignores trailing 'positional' channels."""
    def __init__(self, num_groups: int, num_channels: int):
        super().__init__()
        self.num_channels = num_channels - num_channels % num_groups
        self.num_groups = num_groups
        self.group_norm = nn.GroupNorm(self.num_groups, self.num_channels)

    def forward(self, x):
        if x.shape[1] == self.num_channels:
            return self.group_norm(x)
        x0 = x[:, :self.num_channels]
        res = x[:, self.num_channels:]
        return torch.cat([self.group_norm(x0), res], dim=1)


def count_to_mask(count: torch.Tensor, K: int) -> torch.Tensor:
    """count (B, npoint) -> mask (B, npoint, K) bool."""
    rng = torch.arange(K, device=count.device, dtype=count.dtype)
    B, npoint = count.size()
    rng = rng.repeat(B, npoint).view(B, npoint, -1)
    return rng < count.unsqueeze(-1)


def average_feature(feature: torch.Tensor, count, K: int) -> torch.Tensor:
    """feature (B, C, npoint, K), count (B, npoint) or 'all' -> (B, C, npoint)."""
    if count == 'all':
        avg = F.avg_pool2d(feature, kernel_size=[1, feature.size(3)]).squeeze(-1)
        return avg
    count = torch.clamp(count, min=1)
    mask = count_to_mask(count, K).unsqueeze(1).float()  # (B, 1, npoint, K)
    s = (feature * mask).sum(dim=-1)
    return s / count.unsqueeze(1)


def build_shared_mlp(mlp_spec: List[int], bn: bool = True,
                     bn_first: bool = False, bias: bool = False,
                     activation: str = 'relu') -> nn.Sequential:
    assert activation in ['relu', 'swish']
    layers: List[nn.Module] = []
    for i in range(1, len(mlp_spec)):
        if bn_first:
            if bn:
                layers.append(MyGroupNorm(min(32, mlp_spec[i - 1]), mlp_spec[i - 1]))
            layers.append(nn.ReLU(True) if activation == 'relu' else Swish())
        layers.append(nn.Conv2d(mlp_spec[i - 1], mlp_spec[i], kernel_size=1, bias=bias))
        if not bn_first:
            if bn:
                layers.append(MyGroupNorm(32, mlp_spec[i]))
            layers.append(nn.ReLU(True) if activation == 'relu' else Swish())
    return nn.Sequential(*layers)


class Mlp_plus_t_emb(nn.Module):
    """MLP that optionally injects time / condition / second-condition
    embeddings between layers. Faithful port of cmtdiff."""
    def __init__(self, mlp_spec, bn, t_dim=128, include_t=True,
                 bn_first=False, bias=False, first_conv=False,
                 first_conv_in_channel=0,
                 res_connect=False,
                 include_condition=False, condition_dim=128,
                 include_second_condition=False, second_condition_dim=128,
                 activation='relu'):
        super().__init__()

        self.include_t = include_t
        if include_t:
            self.fc = nn.Linear(t_dim, mlp_spec[1])

        self.include_condition = include_condition
        if include_condition:
            self.fc_condition = nn.Linear(condition_dim, mlp_spec[2])

        self.include_second_condition = include_second_condition
        if include_second_condition:
            self.fc_second_condition = nn.Linear(second_condition_dim, mlp_spec[-1])

        self.first_conv_bool = first_conv
        if first_conv:
            self.first_conv = nn.Conv2d(first_conv_in_channel, mlp_spec[0],
                                        kernel_size=1, bias=bias)

        self.res_connect_bool = res_connect
        if res_connect:
            if mlp_spec[0] == mlp_spec[-1]:
                self.res_connect = None
            else:
                self.res_connect = nn.Conv2d(mlp_spec[0], mlp_spec[-1],
                                             kernel_size=1, bias=bias)

        assert len(mlp_spec) >= 3
        if include_second_condition:
            assert len(mlp_spec) >= 4
        self.first_mlp = build_shared_mlp(mlp_spec[0:2], bn,
                                          bn_first=bn_first, bias=bias, activation=activation)
        self.second_mlp = build_shared_mlp(mlp_spec[1:3], bn,
                                           bn_first=bn_first, bias=bias, activation=activation)
        if len(mlp_spec) > 3:
            self.rest_mlp = build_shared_mlp(mlp_spec[2:], bn,
                                             bn_first=bn_first, bias=bias, activation=activation)
        else:
            self.rest_mlp = None

    def forward(self, feature, t_emb=None, condition_emb=None, second_condition_emb=None):
        if self.first_conv_bool:
            feature = self.first_conv(feature)

        h = feature
        h = self.first_mlp(h)
        if self.include_t:
            assert t_emb is not None, "Should pass t_emb to the forward function"
            h = h + self.fc(t_emb).unsqueeze(2).unsqueeze(3)
        else:
            assert t_emb is None, "This module does not include t but t_emb is given"

        h = self.second_mlp(h)
        if self.include_condition:
            assert condition_emb is not None, "Should pass condition_emb to the forward function"
            h = h + self.fc_condition(condition_emb).unsqueeze(2).unsqueeze(3)
        else:
            assert condition_emb is None, "This module does not include condition but condition_emb is given"

        if self.rest_mlp is not None:
            h = self.rest_mlp(h)
        if self.include_second_condition:
            assert second_condition_emb is not None
            h = h + self.fc_second_condition(second_condition_emb).unsqueeze(2).unsqueeze(3)
        else:
            assert second_condition_emb is None

        if self.res_connect_bool:
            if self.res_connect is not None:
                h = h + self.res_connect(feature)
            else:
                h = h + feature
        return h


def pooling_features(feature, count=None, pooling='max'):
    assert pooling in ['max', 'avg', 'avg_max', 'max_avg']
    if pooling == 'max':
        m = F.max_pool2d(feature, kernel_size=[1, feature.size(3)]).squeeze(-1)
        return m
    if pooling == 'avg':
        return average_feature(feature, count, feature.size(3))
    K = feature.size(3)
    half = feature.shape[1] // 2
    f1, f2 = feature[:, :half], feature[:, half:]
    m = F.max_pool2d(f1, kernel_size=[1, K]).squeeze(-1)
    a = average_feature(f2, count, K)
    return torch.cat([m, a], dim=1)


# =============================================================================
# Attention (pure PyTorch, copied from cmtdiff attention.py)
# =============================================================================

class AttentionModule(nn.Module):
    def __init__(self, C_in1, C_in2, C1, C2, C_out, attention_bn=True,
                 transform_grouped_feat_out=True, last_activation=True):
        super().__init__()
        C1 = max(C1, 32)
        C2 = max(C2, 32)
        self.feat_conv = nn.Conv2d(C_in1, C1, kernel_size=1)
        self.grouped_feat_conv = nn.Conv2d(C_in2, C2, kernel_size=1)

        inter_C = min(C1 + C2, C_out)
        if attention_bn:
            self.weight_conv = nn.Sequential(
                nn.ReLU(inplace=True),
                MyGroupNorm(min(32, C1 + C2), C1 + C2),
                nn.Conv2d(C1 + C2, inter_C, kernel_size=1),
                nn.ReLU(inplace=True),
                MyGroupNorm(min(32, inter_C), inter_C),
                nn.Conv2d(inter_C, C_out, kernel_size=1),
            )
        else:
            self.weight_conv = nn.Sequential(
                nn.ReLU(inplace=True),
                nn.Conv2d(C1 + C2, inter_C, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(inter_C, C_out, kernel_size=1),
            )

        self.transform_grouped_feat_out = transform_grouped_feat_out
        if transform_grouped_feat_out:
            layers = [nn.Conv2d(C_out, C_out, kernel_size=1)]
            if last_activation:
                if attention_bn:
                    layers.append(MyGroupNorm(min(32, C_out), C_out))
                layers.append(nn.ReLU(inplace=True))
            self.feat_out_conv = nn.Sequential(*layers)

    def forward(self, feat, grouped_feat, grouped_feat_out, count):
        K = grouped_feat.shape[-1]
        f1 = self.feat_conv(feat.unsqueeze(-1)).expand(-1, -1, -1, K)
        gf = self.grouped_feat_conv(grouped_feat)
        scores = self.weight_conv(torch.cat([f1, gf], dim=1))
        if count != 'all':
            count = torch.clamp(count, min=1)
            mask = count_to_mask(count, K).unsqueeze(1).float()
            scores = scores * mask + (-1e9) * (1 - mask)
        weight = F.softmax(scores, dim=-1)
        if self.transform_grouped_feat_out:
            grouped_feat_out = self.feat_out_conv(grouped_feat_out)
        return (grouped_feat_out * weight).sum(dim=-1)


class GlobalAttentionModule(nn.Module):
    def __init__(self, C, additional_dim=0, attention_bn=True, last_activation=True):
        super().__init__()
        self.key_conv = nn.Conv2d(C + additional_dim, C, kernel_size=1)
        self.query_conv = nn.Conv2d(C + additional_dim, C, kernel_size=1)
        layers = [nn.Conv2d(C + additional_dim, C, kernel_size=1)]
        if last_activation:
            if attention_bn:
                layers.append(MyGroupNorm(min(32, C), C))
            layers.append(nn.ReLU(inplace=True))
        self.value_conv = nn.Sequential(*layers)
        if attention_bn:
            self.weight_conv = nn.Sequential(
                nn.ReLU(inplace=True),
                MyGroupNorm(min(32, 2 * C), 2 * C),
                nn.Conv2d(2 * C, C, kernel_size=1),
                nn.ReLU(inplace=True),
                MyGroupNorm(min(32, C), C),
                nn.Conv2d(C, C, kernel_size=1),
            )
        else:
            self.weight_conv = nn.Sequential(
                nn.ReLU(inplace=True),
                nn.Conv2d(2 * C, C, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(C, C, kernel_size=1),
            )

    def forward(self, feat):
        _, _, N = feat.size()
        key = self.key_conv(feat.unsqueeze(-1)).squeeze(-1)
        query = self.query_conv(feat.unsqueeze(-1)).squeeze(-1)
        value = self.value_conv(feat.unsqueeze(-1)).squeeze(-1)
        key = key.unsqueeze(-2).expand(-1, -1, N, -1)
        query = query.unsqueeze(-1).expand(-1, -1, -1, N)
        score = self.weight_conv(torch.cat([query, key], dim=1))
        weight = F.softmax(score, dim=-1)
        return (value.unsqueeze(-1) * weight).sum(dim=-1)


# =============================================================================
# QueryAndGroup / GroupAll  (port of cmtdiff pointnet2_utils.py)
# =============================================================================

class QueryAndGroup(nn.Module):
    def __init__(self, radius, nsample, use_xyz=True,
                 include_abs_coordinate=False, include_center_coordinate=False,
                 neighbor_def='radius'):
        super().__init__()
        self.radius = radius
        self.nsample = nsample
        self.use_xyz = use_xyz
        self.include_abs_coordinate = include_abs_coordinate
        self.include_center_coordinate = include_center_coordinate
        self.neighbor_def = neighbor_def
        assert neighbor_def in ('radius', 'nn')
        # stats placeholders to mirror cmtdiff API
        self.neighbor_stats = None
        self.quantile = torch.tensor([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1])
        self.neighbor_num_quantile = None

    def forward(self, xyz, new_xyz, features=None, subset=True,
                record_neighbor_stats=False, return_counts=False):
        if self.neighbor_def == 'radius':
            idx, counts = _be.ball_query(self.radius, self.nsample, xyz, new_xyz)
        else:  # 'nn'
            num_neighbors = min(self.nsample, xyz.shape[1])
            _, idx_long = _be.knn(new_xyz, xyz, K=num_neighbors)
            idx = idx_long.int().contiguous()
            B, npoint, K = idx.size()
            counts = torch.full((B, npoint), float(K), device=new_xyz.device)

        xyz_trans = xyz.transpose(1, 2).contiguous()
        abs_xyz = _be.grouping_operation(xyz_trans, idx)  # (B, 3, npoint, K)
        new_xyz_trans = new_xyz.transpose(1, 2).unsqueeze(-1)  # (B, 3, npoint, 1)

        if (not subset) and self.neighbor_def == 'radius':
            have_neigh = (counts > 0).float().unsqueeze(1).unsqueeze(-1).detach()
            no_neigh = 1 - have_neigh
            abs_xyz = have_neigh * abs_xyz + no_neigh * new_xyz_trans
            relative_xyz = abs_xyz - new_xyz_trans
        else:
            relative_xyz = abs_xyz - new_xyz_trans

        if self.include_abs_coordinate:
            grouped_xyz = torch.cat([relative_xyz, abs_xyz], dim=1)
        else:
            grouped_xyz = relative_xyz
        if self.include_center_coordinate:
            grouped_xyz = torch.cat(
                [grouped_xyz, new_xyz_trans.expand(-1, -1, -1, grouped_xyz.shape[3])],
                dim=1,
            )

        if features is not None:
            grouped_features = _be.grouping_operation(features, idx)
            if (not subset) and self.neighbor_def == 'radius':
                C = features.shape[1]
                default_feat = torch.zeros(C, device=features.device).view(1, C, 1, 1)
                grouped_features = have_neigh * grouped_features + no_neigh * default_feat
            if self.use_xyz:
                new_features = torch.cat([grouped_features, grouped_xyz], dim=1)
            else:
                new_features = grouped_features
        else:
            assert self.use_xyz, "Cannot have not features and not use xyz as a feature!"
            new_features = grouped_xyz

        if record_neighbor_stats:
            with torch.no_grad():
                cf = counts.float()
                self.neighbor_stats = torch.stack([cf.min(), cf.mean(), cf.max()])
                self.neighbor_num_quantile = torch.quantile(
                    cf, self.quantile.to(cf.device)
                ).long()

        if return_counts:
            return new_features, ('all' if self.neighbor_def == 'nn' else counts)
        return new_features


class GroupAll(nn.Module):
    def __init__(self, use_xyz=True):
        super().__init__()
        self.use_xyz = use_xyz

    def forward(self, xyz, new_xyz, features=None, subset=True,
                record_neighbor_stats=False, return_counts=False):
        grouped_xyz = xyz.transpose(1, 2).unsqueeze(2)
        if features is not None:
            grouped_features = features.unsqueeze(2)
            new_features = (torch.cat([grouped_features, grouped_xyz], dim=1)
                            if self.use_xyz else grouped_features)
        else:
            new_features = grouped_xyz
        if return_counts:
            return new_features, 'all'
        return new_features


def group_knn(x, y, features_at_y, K, transpose=False):
    """Pure-PyTorch port of cmtdiff group_knn (pointnet2_utils.py:487).
    For each point in `x`, find K nearest neighbours in `y` and gather
    features. Output channels: features + dist + weight + abs_pos +
    relative_pos + x_repeat = C + 11.
    """
    if transpose:
        features_at_y_chw = features_at_y.transpose(1, 2).contiguous()  # (B, N2, C)
    else:
        features_at_y_chw = features_at_y

    # Use pytorch3d KNN (already a dep in tohgs env). Returns dist^2 and idx.
    from pytorch3d.ops import knn_points, knn_gather
    out = knn_points(x, y, K=K, return_nn=True)
    dist = out.dists.sqrt()                      # (B, N1, K)
    idx = out.idx                                 # (B, N1, K) long
    nn_abs = out.knn                              # (B, N1, K, 3)

    x_neigh = knn_gather(features_at_y_chw, idx)  # (B, N1, K, C)
    x_rep = x.unsqueeze(2).expand(-1, -1, K, -1)  # (B, N1, K, 3)
    rel = nn_abs - x_rep                          # (B, N1, K, 3)
    dist_u = dist.unsqueeze(3)                    # (B, N1, K, 1)
    dist_recip = 1.0 / (dist_u + 1e-8)
    weight = dist_recip / dist_recip.sum(dim=2, keepdim=True)

    new_features = torch.cat([x_neigh, dist_u, weight, nn_abs, rel, x_rep], dim=3)
    if transpose:
        new_features = new_features.transpose(2, 3).transpose(1, 2)  # (B, C+11, N1, K)
    return new_features


# =============================================================================
# Set Abstraction (SA) modules — cmtdiff API
# =============================================================================

class _PointnetSAModuleBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.npoint = None
        self.groupers: Optional[nn.ModuleList] = None
        self.mlps: Optional[nn.ModuleList] = None
        self.include_t = False
        self.t_dim = None
        self.include_condition = False
        self.include_second_condition = False
        self.use_attention_module = False
        self.use_global_attention_module = False
        self.attention_modules: Optional[nn.ModuleList] = None
        self.global_attention_modules: Optional[nn.ModuleList] = None

    def forward(self, xyz, features, t_emb=None, condition_emb=None,
                second_condition_emb=None, subset=True,
                record_neighbor_stats=False, pooling='max'):
        new_features_list = []

        xyz_flipped = xyz.transpose(1, 2).contiguous()  # (B, 3, N)
        assert self.npoint is not None
        idx = _be.furthest_point_sample(xyz, self.npoint)
        new_xyz = _be.gather_operation(xyz_flipped, idx).transpose(1, 2).contiguous()

        if self.use_attention_module:
            new_xyz_feat = _be.gather_operation(features, idx)

        for i in range(len(self.groupers)):
            grouped, count = self.groupers[i](
                xyz, new_xyz, features, subset=subset,
                record_neighbor_stats=record_neighbor_stats, return_counts=True,
            )
            t_arg = t_emb if self.include_t else None
            c_arg = condition_emb if self.include_condition else None
            sc_arg = second_condition_emb if self.include_second_condition else None
            out_feat = self.mlps[i](grouped, t_emb=t_arg,
                                    condition_emb=c_arg,
                                    second_condition_emb=sc_arg)
            if self.use_attention_module:
                new_features = self.attention_modules[i](new_xyz_feat, grouped, out_feat, count)
            else:
                new_features = pooling_features(out_feat, count=count, pooling=pooling)
            if self.use_global_attention_module:
                new_xyz_flipped = new_xyz.transpose(1, 2)
                new_features = torch.cat([new_features, new_xyz_flipped], dim=1)
                new_features = self.global_attention_modules[i](new_features)
            new_features_list.append(new_features)

        return new_xyz, torch.cat(new_features_list, dim=1)


class PointnetSAModuleMSG(_PointnetSAModuleBase):
    def __init__(self, npoint, radii, nsamples, mlps, bn=True, use_xyz=True,
                 t_dim=128, include_t=False, include_abs_coordinate=False,
                 include_center_coordinate=False,
                 bn_first=False, bias=False, first_conv=False,
                 first_conv_in_channel=0, res_connect=False,
                 include_condition=False, condition_dim=128,
                 include_second_condition=False, second_condition_dim=128,
                 neighbor_def='radius', activation='relu',
                 attention_setting=None, global_attention_setting=None):
        super().__init__()
        self.include_t = include_t
        self.t_dim = t_dim
        self.include_condition = include_condition
        self.condition_dim = condition_dim
        self.include_second_condition = include_second_condition
        self.second_condition_dim = second_condition_dim

        assert len(radii) == len(nsamples) == len(mlps)
        self.npoint = npoint
        self.groupers = nn.ModuleList()
        self.mlps = nn.ModuleList()

        if attention_setting is not None:
            self.use_attention_module = bool(attention_setting.get('use_attention_module', False))
        self.attention_modules = nn.ModuleList() if self.use_attention_module else None

        if global_attention_setting is not None:
            self.use_global_attention_module = bool(
                global_attention_setting.get('use_global_attention_module', False))
        self.global_attention_modules = (nn.ModuleList()
                                         if self.use_global_attention_module else None)

        for i in range(len(radii)):
            radius = radii[i]
            nsample = nsamples[i]
            mlp_spec = mlps[i]

            self.groupers.append(
                QueryAndGroup(radius, nsample, use_xyz=use_xyz,
                              include_abs_coordinate=include_abs_coordinate,
                              include_center_coordinate=include_center_coordinate,
                              neighbor_def=neighbor_def)
                if npoint is not None else GroupAll(use_xyz)
            )

            ori_first_conv_in_channel = copy.deepcopy(first_conv_in_channel)
            ori_mlp_spec0 = copy.deepcopy(mlp_spec[0])

            if first_conv:
                if use_xyz:
                    first_conv_in_channel += 3
                    if include_abs_coordinate:
                        first_conv_in_channel += 3
                    if include_center_coordinate:
                        first_conv_in_channel += 3
            else:
                if use_xyz:
                    mlp_spec[0] += 3
                    if include_abs_coordinate:
                        mlp_spec[0] += 3
                    if include_center_coordinate:
                        mlp_spec[0] += 3

            self.mlps.append(Mlp_plus_t_emb(
                mlp_spec, bn, t_dim=self.t_dim, include_t=include_t,
                bn_first=bn_first, bias=bias, first_conv=first_conv,
                first_conv_in_channel=first_conv_in_channel, res_connect=res_connect,
                include_condition=include_condition, condition_dim=condition_dim,
                include_second_condition=include_second_condition,
                second_condition_dim=second_condition_dim, activation=activation,
            ))

            if self.use_attention_module:
                C_in1 = ori_first_conv_in_channel if first_conv else ori_mlp_spec0
                C_in2 = first_conv_in_channel if first_conv else mlp_spec[0]
                self.attention_modules.append(AttentionModule(
                    C_in1, C_in2, C_in1, C_in2, mlp_spec[-1],
                    attention_bn=attention_setting['attention_bn'],
                    transform_grouped_feat_out=attention_setting['transform_grouped_feat_out'],
                    last_activation=attention_setting['last_activation'],
                ))

            if self.use_global_attention_module:
                self.global_attention_modules.append(GlobalAttentionModule(
                    mlp_spec[-1], additional_dim=3,
                    attention_bn=global_attention_setting['attention_bn'],
                    last_activation=global_attention_setting['last_activation'],
                ))


class PointnetSAModule(PointnetSAModuleMSG):
    def __init__(self, mlp, npoint=None, radius=None, nsample=None, **kw):
        super().__init__(
            mlps=[mlp], npoint=npoint, radii=[radius], nsamples=[nsample], **kw
        )


# =============================================================================
# FP modules — cmtdiff API
# =============================================================================

class PointnetFPModule(nn.Module):
    """3-NN interpolation FP module with optional grouper / time / condition."""
    def __init__(self, mlp, bn=True, t_dim=128, include_t=False,
                 bn_first=False, bias=False, first_conv=False,
                 first_conv_in_channel=0, res_connect=False,
                 include_condition=False, condition_dim=128,
                 include_second_condition=False, second_condition_dim=128,
                 include_grouper=False, radius=0, nsample=32, use_xyz=True,
                 include_abs_coordinate=True, include_center_coordinate=False,
                 neighbor_def='radius', activation='relu'):
        super().__init__()
        self.include_t = include_t
        self.t_dim = t_dim
        self.include_condition = include_condition
        self.condition_dim = condition_dim
        self.include_second_condition = include_second_condition
        self.second_condition_dim = second_condition_dim

        self.include_grouper = include_grouper
        if include_grouper:
            if first_conv:
                if use_xyz:
                    first_conv_in_channel += 3
                    if include_abs_coordinate:
                        first_conv_in_channel += 3
                    if include_center_coordinate:
                        first_conv_in_channel += 3
            else:
                if use_xyz:
                    mlp[0] += 3
                    if include_abs_coordinate:
                        mlp[0] += 3
                    if include_center_coordinate:
                        mlp[0] += 3
            self.grouper = QueryAndGroup(radius, nsample, use_xyz=use_xyz,
                                         include_abs_coordinate=include_abs_coordinate,
                                         include_center_coordinate=include_center_coordinate,
                                         neighbor_def=neighbor_def)

        self.mlp = Mlp_plus_t_emb(
            mlp, bn, t_dim=self.t_dim, include_t=include_t,
            bn_first=bn_first, bias=bias, first_conv=first_conv,
            first_conv_in_channel=first_conv_in_channel, res_connect=res_connect,
            include_condition=include_condition, condition_dim=condition_dim,
            include_second_condition=include_second_condition,
            second_condition_dim=second_condition_dim, activation=activation,
        )

    def forward(self, unknown, known, unknow_feats, known_feats, t_emb=None,
                condition_emb=None, second_condition_emb=None,
                record_neighbor_stats=False, pooling='max'):
        if known is not None:
            dist, idx = _be.three_nn(unknown, known)
            dist_recip = 1.0 / (dist + 1e-8)
            norm = dist_recip.sum(dim=2, keepdim=True)
            weight = dist_recip / norm
            interp = _be.three_interpolate(known_feats, idx, weight)
        else:
            interp = known_feats.expand(*(known_feats.size()[:2] + (unknown.size(1),)))

        if unknow_feats is not None:
            new_features = torch.cat([interp, unknow_feats], dim=1)
        else:
            new_features = interp

        if self.include_grouper:
            new_features, count = self.grouper(unknown, unknown, new_features, subset=True,
                                               record_neighbor_stats=record_neighbor_stats,
                                               return_counts=True)
        else:
            new_features = new_features.unsqueeze(-1)

        new_features = self.mlp(
            new_features,
            t_emb=t_emb if self.include_t else None,
            condition_emb=condition_emb if self.include_condition else None,
            second_condition_emb=second_condition_emb if self.include_second_condition else None,
        )

        if self.include_grouper:
            return pooling_features(new_features, count=count, pooling=pooling)
        return new_features.squeeze(-1)


class PointnetKnnFPModule(nn.Module):
    """K-NN-based FP module with two MLPs (per-neighbor + per-point), optional
    grouper / attention / global attention. Faithful port of cmtdiff."""

    def __init__(self, mlp1, mlp2, K, bn=True, t_dim=128, include_t=False,
                 bn_first=False, bias=False, first_conv=False,
                 first_conv_in_channel1=0, first_conv_in_channel2=0,
                 res_connect=False,
                 include_condition=False, condition_dim=128,
                 include_second_condition=False, second_condition_dim=128,
                 include_grouper=False, radius=0, nsample=32, use_xyz=True,
                 include_abs_coordinate=True, include_center_coordinate=False,
                 neighbor_def='radius', activation='relu',
                 attention_setting=None, global_attention_setting=None):
        super().__init__()
        self.include_t = include_t
        self.t_dim = t_dim
        self.include_condition = include_condition
        self.condition_dim = condition_dim
        self.include_second_condition = include_second_condition
        self.second_condition_dim = second_condition_dim
        self.K = K

        if first_conv:
            first_conv_in_channel1 += 11
        else:
            mlp1[0] += 11
        self.mlp1 = Mlp_plus_t_emb(
            mlp1, bn, t_dim=self.t_dim, include_t=False,
            bn_first=bn_first, bias=bias, first_conv=first_conv,
            first_conv_in_channel=first_conv_in_channel1, res_connect=res_connect,
            include_condition=include_second_condition,
            condition_dim=second_condition_dim, activation=activation,
        )

        self.use_attention_module = False
        if attention_setting is not None:
            self.use_attention_module = bool(attention_setting.get('use_attention_module', False))
        if self.use_attention_module:
            C_in1 = (first_conv_in_channel2 - mlp1[-1]) if first_conv else (mlp2[0] - mlp1[-1])
            C_in2 = first_conv_in_channel1 if first_conv else mlp1[0]
            self.attention_module = AttentionModule(
                C_in1, C_in2, C_in1, C_in2, mlp1[-1],
                attention_bn=attention_setting['attention_bn'],
                transform_grouped_feat_out=attention_setting['transform_grouped_feat_out'],
                last_activation=attention_setting['last_activation'],
            )

        self.include_grouper = include_grouper
        if include_grouper:
            if first_conv:
                if use_xyz:
                    first_conv_in_channel2 += 3
                    if include_abs_coordinate:
                        first_conv_in_channel2 += 3
                    if include_center_coordinate:
                        first_conv_in_channel2 += 3
            else:
                if use_xyz:
                    mlp2[0] += 3
                    if include_abs_coordinate:
                        mlp2[0] += 3
                    if include_center_coordinate:
                        mlp2[0] += 3
            self.grouper = QueryAndGroup(radius, nsample, use_xyz=use_xyz,
                                         include_abs_coordinate=include_abs_coordinate,
                                         include_center_coordinate=include_center_coordinate,
                                         neighbor_def=neighbor_def)
        else:
            if first_conv:
                first_conv_in_channel2 += 3
            else:
                mlp2[0] += 3

        self.mlp2 = Mlp_plus_t_emb(
            mlp2, bn, t_dim=self.t_dim, include_t=include_t,
            bn_first=bn_first, bias=bias, first_conv=first_conv,
            first_conv_in_channel=first_conv_in_channel2, res_connect=res_connect,
            include_condition=include_condition, condition_dim=condition_dim, activation=activation,
        )

        self.use_global_attention_module = False
        if global_attention_setting is not None:
            self.use_global_attention_module = bool(
                global_attention_setting.get('use_global_attention_module', False))
        if self.use_global_attention_module:
            self.global_attention_module = GlobalAttentionModule(
                mlp2[-1], additional_dim=3,
                attention_bn=global_attention_setting['attention_bn'],
                last_activation=global_attention_setting['last_activation'],
            )

    def forward(self, unknown, known, unknow_feats, known_feats, t_emb=None,
                condition_emb=None, second_condition_emb=None,
                record_neighbor_stats=False, pooling='max'):
        if self.use_attention_module or self.use_global_attention_module:
            assert known is not None
            assert unknown is not None
            if self.use_global_attention_module:
                assert not self.include_grouper

        if known is not None:
            grouped_feats = group_knn(unknown, known, known_feats, self.K, transpose=True)
            sc = second_condition_emb if self.include_second_condition else None
            grouped_feats_out = self.mlp1(grouped_feats, t_emb=None, condition_emb=sc)
            if self.use_attention_module:
                interpolated = self.attention_module(unknow_feats, grouped_feats,
                                                     grouped_feats_out, count='all')
            else:
                interpolated = pooling_features(grouped_feats_out, count='all', pooling=pooling)
        else:
            interpolated = known_feats.expand(*(known_feats.size()[:2] + (unknown.size(1),)))

        if unknow_feats is not None:
            new_features = torch.cat([interpolated, unknow_feats], dim=1)
        else:
            new_features = interpolated

        if self.include_grouper:
            new_features, count = self.grouper(unknown, unknown, new_features, subset=True,
                                               record_neighbor_stats=record_neighbor_stats,
                                               return_counts=True)
        else:
            new_features = torch.cat([new_features, unknown.transpose(1, 2)], dim=1)
            new_features = new_features.unsqueeze(-1)

        new_features = self.mlp2(
            new_features,
            t_emb=t_emb if self.include_t else None,
            condition_emb=condition_emb if self.include_condition else None,
        )

        if self.include_grouper:
            return pooling_features(new_features, count=count, pooling=pooling)
        new_features = new_features.squeeze(-1)
        if self.use_global_attention_module:
            new_features = torch.cat([new_features, unknown.transpose(1, 2)], dim=1)
            new_features = self.global_attention_module(new_features)
        return new_features


# =============================================================================
# FeatureMapModule — cmtdiff imports it but doesn't actually instantiate it in
# the model files. Provide a defensive stub so import succeeds.
# =============================================================================

class FeatureMapModule(nn.Module):
    """Stub: cmtdiffusion's model files import this but never instantiate it.
    Kept here to make the `from ... import FeatureMapModule` line succeed.
    If something does try to construct + use it, fall back to a real impl."""

    def __init__(self, mlp, radius, K, use_xyz=True, include_abs_coordinate=True,
                 include_center_coordinate=False, bn=True, bn_first=True, bias=True,
                 res_connect=True, first_conv=False, first_conv_in_channel=0,
                 neighbor_def='radius', activation='relu', attention_setting=None,
                 query_feature_dim=None):
        super().__init__()
        # Build the mapper + mlp the same way cmtdiff's real FeatureMapModule
        # does, so that if a user calls forward(...) it actually works.
        if first_conv:
            if use_xyz:
                first_conv_in_channel += 3
                if include_abs_coordinate:
                    first_conv_in_channel += 3
                if include_center_coordinate:
                    first_conv_in_channel += 3
        else:
            if use_xyz:
                mlp[0] += 3
                if include_abs_coordinate:
                    mlp[0] += 3
                if include_center_coordinate:
                    mlp[0] += 3

        self.mlp = Mlp_plus_t_emb(
            mlp, bn, include_t=False,
            bn_first=bn_first, bias=bias, first_conv=first_conv,
            first_conv_in_channel=first_conv_in_channel, res_connect=res_connect,
            include_condition=False, activation=activation,
        )
        self.mapper = QueryAndGroup(radius, K, use_xyz=use_xyz,
                                    include_abs_coordinate=include_abs_coordinate,
                                    include_center_coordinate=include_center_coordinate,
                                    neighbor_def=neighbor_def)
        self.use_attention_module = bool(
            (attention_setting or {}).get('use_attention_module', False))
        if self.use_attention_module:
            self.attention_module = AttentionModule(
                query_feature_dim,
                first_conv_in_channel if first_conv else mlp[0],
                query_feature_dim,
                first_conv_in_channel if first_conv else mlp[0],
                mlp[-1],
                attention_bn=attention_setting['attention_bn'],
                transform_grouped_feat_out=attention_setting['transform_grouped_feat_out'],
                last_activation=attention_setting['last_activation'],
            )

    def forward(self, xyz, features, new_xyz, subset=False,
                record_neighbor_stats=True, pooling='max', features_at_new_xyz=None):
        new_features, count = self.mapper(xyz, new_xyz, features, subset=subset,
                                          record_neighbor_stats=record_neighbor_stats,
                                          return_counts=True)
        out = self.mlp(new_features)
        if self.use_attention_module:
            return self.attention_module(features_at_new_xyz, new_features, out, count)
        return pooling_features(out, count=count, pooling=pooling)
